"""Canonical, transport-neutral state consumed by every full terminal UI.

Raw agent events remain the animation stream. This module owns everything a
newly attached ``OperatorApp`` needs before the next event arrives, so local and
remote terminals hydrate from the same typed facts instead of reconstructing
session semantics from the phone's deliberately capped projection.
"""

from __future__ import annotations

import copy
import itertools
import json
import logging
import math
import os
import re
import threading
import time
import uuid
import weakref
from collections import deque
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    MutableSequence,
    MutableSet,
    Sequence,
    Sized,
)
from dataclasses import dataclass
from enum import Enum, StrEnum
from json.encoder import encode_basestring_ascii as _encode_basestring_ascii
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic_core import (
    PydanticSerializationError,
    PydanticUndefined,
    to_json,
    to_jsonable_python,
)

from local_operator.harness.intent import ACTIVITY_RESPONDING, ACTIVITY_THINKING
from local_operator.harness.jobs import TRAJECTORY_SEQ_KEY as _TRAJECTORY_SEQ_KEY
from local_operator.harness.jobs import roster_expired as _roster_expired
from local_operator.harness.subagent import TRAJECTORY_CAP as _TRAJECTORY_CAP
from local_operator.harness.types import (
    AgentEndEvent,
    AgentEvent,
    AgentStartEvent,
    CompactionEndEvent,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    ModelSpec,
    ToolCallComposeEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    TurnEndEvent,
    Usage,
    _omit_unset_usage_stamp,
    decode_window_of,
)
from local_operator.mcp.grants import GRANT_SUBCOMMANDS as _GRANT_SUBCOMMANDS
from local_operator.model.costs import (
    carry_floor,
    cost_summary_by_funding,
    job_subtree_cost,
    turn_cost,
)
from local_operator.session.channel_spend import (
    ChildrenSnapshot,
    InferenceSnapshot,
    combine,
)
from local_operator.session.history_window import DisplayHistoryWindow
from local_operator.session.runtime.inline_ui_egress import (
    InlineUiEvents,
    filter_image_grid_carrier,
    filter_provider_carrier,
    fit_optional_carrier,
    strip_null_inline_ui_rows,
)
from local_operator.session.runtime.types import RUNNING_SUBAGENT_STATUSES
from local_operator.session.spend import (
    SessionSpend,
    has_reported_tokens,
    owns_total,
    serving_identity,
    usage_prices_known,
)

logger = logging.getLogger(__name__)

#: Whether the roster predicate has already reported an unreadable node list.
#: One warning per FAILING STREAK, not per tick: ``_released_predicate`` is
#: rebuilt on every roster refresh, so an intermittently unreadable graph would
#: otherwise emit one warning per refresh (up to ~20/s on the 50 ms coalescer)
#: for a single fault. Cleared on the next successful read, so a recovery
#: re-arms it and the instrument stays live rather than firing once per process.
_node_status_failure_reported = False

if TYPE_CHECKING:  # pragma: no cover - typing only
    #: The duck-typed session members this store calls when a real session is
    #: present. Named so the ``getattr`` + ``callable`` guards can be cast to a
    #: signature rather than passing ``object`` around; the guard itself is the
    #: runtime contract, and a reduced host simply has none of them. Declared
    #: AFTER the imports, not in the typing block above, because flake8 resolves
    #: a name used here against the module's import order.
    AccrueSpendFn = Callable[..., int]
    SeedSpendFn = Callable[..., SessionSpend]
    ScheduleSpendFn = Callable[[int, Any, dict[str, str]], None]
    IdentityFn = Callable[[Any], dict[str, str]]

FRONTEND_STATE_VERSION = 1
FRONTEND_CAPABILITY = "tui_state_v1"
FRONTEND_CHECKPOINT_CUSTOM_TYPE = "frontend_state_checkpoint_v1"

#: The phase names ``FrontendSessionState.activity_phase`` folds to.
#:
#: The reader matches a folded phase against the phase it DERIVED by string
#: equality, so these have to be the same words the working line's own
#: vocabulary uses rather than a private enum: `thinking` and `responding` are
#: imported from ``harness/intent.py`` (the module that owns the label words)
#: rather than restated here, and `composing`/`queued`/`running` name the states
#: the tool ledger itself uses. A rename in either place must move together or
#: the reader silently stops matching and every clock goes blank.
#:
#: ``queued`` names the ledger's third live state — announced, dictation over,
#: nothing started — and it is deliberately NOT folded here. The compose arm
#: above folds `composing` off the announcements and keeps ONE zero for a
#: batch's whole dictation, so a terminal frame leaves the folded phase where it
#: was rather than opening an edge for this one. Nothing is lost by that: the
#: working line's queued arm passes no clock at all
#: (`OperatorApp._current_activity`), because there is no instant a "waiting to
#: run" age could honestly count from — the call has not started, and the
#: dictation clock that just ended measured the model writing, not the wait.
ACTIVITY_PHASE_THINKING = ACTIVITY_THINKING
ACTIVITY_PHASE_RESPONDING = ACTIVITY_RESPONDING
ACTIVITY_PHASE_COMPOSING = "composing"
ACTIVITY_PHASE_QUEUED = "queued"
ACTIVITY_PHASE_RUNNING = "running"

#: How many per-call billing receipts ``usage_components`` retains.
#:
#: The list grows by one receipt per model call for the LIFE of a conversation
#: and is re-serialized in full on two paths that both have hard budgets: the
#: attach frame (``server._MAX_LINE_BYTES``, 1 MiB) and the turn-end checkpoint
#: appended to the transcript. Uncapped it broke both on the reference machine:
#: a 2,685-receipt session serialized a 1,052,296-byte ``frontend_sync`` — over
#: the socket's line limit, so `AttachClient` could not read it, every attach to
#: that session timed out after 15 s and silently degraded to a runtime-less
#: cold viewer. The same field was ALSO 48.2% of that session's 103 MB
#: transcript (49.8 MB across 119 checkpoint rows, each re-writing the whole
#: accumulated list) because the checkpoint stripped ``live_events`` and job
#: trajectories for exactly this reason but not this list.
#:
#: Capped HERE, at accumulation, rather than only at the wire boundary where
#: trajectories are stripped: a wire-only bound leaves the transcript growth in
#: place, and the transcript is the more expensive of the two (it is durable,
#: and it is re-parsed on every resume). The tail is what a mixed-provider
#: aggregate needs — the receipts state which call was served by which model at
#: which price — and the lifetime figures the UI actually paints
#: (``cumulative_parent_cost``, ``child_costs``, ``last_usage``) are running
#: totals maintained independently, so dropping an old receipt cannot move a
#: number on screen. 200 covers several turns of a busy multi-provider session
#: at roughly 55 KB, two orders of magnitude inside both budgets.
USAGE_COMPONENT_CAP = 200

#: Per-job free-text bounds for the ATTACH FRAME (not for the in-process store).
#:
#: ``jobs`` is the third instance of the same shape and the next one that would
#: have overflowed: the rows are unbounded in BYTES even once trajectories and
#: receipts are handled, because ``result_text`` and ``prompt`` are whole child
#: outputs. Measured on the post-fix wire path, a roster of settled children
#: carrying 4 KB in each field crosses the 1 MiB line limit at ~130 rows with no
#: receipt involved (review round 1, C4).
#:
#: Truncating on the wire loses nothing a reader cannot recover: both fields
#: live verbatim in the CHILD's own transcript, which the subagent page pages in
#: lazily — the same argument ``_load_subagent_roster``'s docstring already makes
#: for dropping them from the roster sidecar, and the same one the mobile
#: projection makes for ``SUBAGENT_OUTCOME_CHARS`` / ``SUBAGENT_PROMPT_PREVIEW_CHARS``.
#: The bounds mirror that surface so two frontends do not disagree about how much
#: of a child's output is "the preview".
#:
#: ``error_text`` is deliberately far more generous and matches
#: ``session._ROSTER_ERROR_CAP``: it is NOT in the child transcript (it is
#: ``str(exc)`` from the parent's runner), so the wire value is the only copy the
#: reader will ever see of why a child failed.
JOB_RESULT_WIRE_CHARS = 2_000
JOB_PROMPT_WIRE_CHARS = 1_000
JOB_ERROR_WIRE_CHARS = 2_000

#: Aggregate budget for all per-job free text in one frame, and the floor a
#: single row's share may not go below.
#:
#: A PER-ROW cap alone does not close the class, it only moves the threshold: the
#: frame still grows linearly with roster depth, so "bounded per row, unbounded
#: in total" is the same defect one level up. The budget is therefore shared —
#: each row gets ``BUDGET // len(jobs)``, clamped to the per-field caps above —
#: so a deep roster spends the same total bytes on text as a shallow one, with
#: each child described more briefly.
#:
#: Rows are never DROPPED to make space, at any depth. A missing child reads as
#: "this never ran", which is a lie the reader cannot detect; a short preview is
#: visibly short and the full text is one page-open away in the child's own
#: transcript. The floor keeps every row's preview legible for that reason.
#:
#: This does not make the frame unconditionally bounded — each row still carries
#: irreducible identity (id, label, status, folded usage: ~600 B), so the frame
#: is bounded by roster COUNT alone at roughly 1,400 children. That is stated
#: rather than engineered away: the deepest roster observed across every session
#: on the reference machine is 19.
#:
#: Reduced from 120,000 by the 128 bytes that `history_generation` and its
#: sibling window fields add to every frame. The socket line limit is fixed at
#: 1 MiB, so a new session-level field has to be PAID FOR out of an elastic
#: budget rather than shrinking the guard's margin: at the worst case the size
#: guard asserts, the frame had 13 bytes of headroom and the new field costs
#: 25. Per-row text is the right place to take it from — it is already shared,
#: already floored at a legible preview, and 128 chars spread across a roster
#: is invisible, whereas an over-limit frame cannot be sent at all.
#:
#: Reduced again, 119,872 → 119,360, by the UNION of the two per-frame consumers
#: that arrived either side of a rebase: this branch's attention payload
#: (``reason`` at :data:`local_operator.session.attention.REASON_WIRE_CHARS`
#: plus ``cause``, 714 B on every frame) and upstream's ``live_tool_started_at``
#: (8 concurrently executing calls × 52 B = 416 B). Each fits alone on its own
#: base — upstream's tree had 147 B of headroom, this branch's 83 B — and the
#: pair does not, which is what put the ``ran all year`` worst case 416 bytes
#: over the line. The same shelf pays, for the same reasons: the budget is
#: elastic, shared, and floored at a legible preview, so 512 chars spread across
#: a 200-row roster is 3 characters off each row's 599 — invisible — where an
#: over-limit frame cannot be sent at all.
#:
#: Mind the GRANULARITY, because it is why this is a round 512 rather than the
#: 416 the union overshot by: a row's share is ``BUDGET // len(jobs)``, so a
#: reduction lands on whole characters per row and no value buys exactly 416.
#: At the guard's 200 rows, 512 chars moves the share 599 → 596, and three
#: fields × 3 chars × 200 rows is 1,800 bytes off the frame's FIXED content —
#: past the overshoot by a margin rather than flush against it, which is the
#: distinction the 13-byte precedent above did not make. Measure the guard, not
#: this paragraph, for what the LINE then does: ``_bound_model_catalogue_in_place``
#: is a RESIDUAL budget, so it spends most of that back on real catalogue rows
#: (the fixture's frame lands at 1,048,408 of 1,048,576 — the GOAL-LESS shape;
#: the live MEMBER arm leaves 73 B — measured on the guard's own ``_line_bytes``,
#: with the four judged-goal keys present — so treat 168 B as headroom on a shape
#: no goal-carrying turn sends. Re-derive it by capturing the member arm at the
#: head under review, never by quoting this line.
#: the catalogue grown from its 50-row floor to 54). The number that matters is
#: the one the overshoot was about — whether the FLOOR fits: with the catalogue
#: held at its floor the frame now has 1,384 B of line where it had 416 B too
#: little. It is not slack: it bought two fields, and the next per-frame field is
#: paid for out of here too.
JOB_TEXT_FRAME_BUDGET_CHARS = 119_360
JOB_TEXT_FLOOR_CHARS = 200

#: Byte budget for the trajectory deltas one relayed ``frontend_update`` may carry,
#: shared across the jobs that connection is watching.
#:
#: WHY THIS EXISTS. :data:`TRAJECTORY_CAP` bounds a job's retained trajectory by
#: ROW COUNT and says nothing about bytes, so a burst of rows that are each
#: individually reasonable — a tool result at the 8 KiB wire cap, one long
#: streamed answer — adds up past the 1 MiB socket line limit. Measured on the
#: operator's machine: 44,681 oversized ``frontend_update`` frames, median
#: 1.29 MB, p90 3.02 MB, max 4.51 MB, each of which cost that viewer its live
#: update (the relay substitutes a degraded placeholder and the viewer recovers
#: through ``frontend_sync`` plus durable history). Re-measured against the real
#: producer at 500 retained rows: 1,922,210 B for one streamed answer and
#: 4,390,839 B for 500 tool results, both over the limit on ``job trajectory``
#: alone. Bounding the delta is what keeps the live path live.
#:
#: A quarter of the line limit, not all of it: the same frame carries the roster
#: rows, todos and usage, and :data:`JOB_TEXT_FRAME_BUDGET_CHARS` already claims
#: ~119 KB of it for row text. Choosing a budget that ignored them would trade
#: one overflow for another.
#:
#: Measured with :func:`_live_row_cost`, like the live-event budget, so a row
#: whose payload rides a key this module has never heard of is still counted.
JOB_TRAJECTORY_FRAME_BUDGET_BYTES = 262_144

#: Smallest newest-row set worth shipping for one job. A deep roster divides the
#: frame budget, and without a floor a job's share can fall below one row's cost,
#: which would ship it an empty window while its own newest event is exactly what
#: an operator opened the page for. The floor is a slice, not an entitlement: it
#: still cannot let the frame exceed :data:`JOB_TRAJECTORY_FRAME_BUDGET_BYTES`.
JOB_TRAJECTORY_ROW_FLOOR_BYTES = 8_192

#: Fields :meth:`FrontendStateStore.read_field` may serve without the
#: whole-state deep copy — see that method for the measurement that motivates
#: it.
#:
#: The membership test is the SAFETY ARGUMENT, not a convenience list, and the
#: bar is DEEP IMMUTABILITY OF THE HANDED-OUT VALUE — not "the reducer replaces
#: it".
#:
#: An earlier version of this set admitted `selected_model`, `effective_model`
#: and `last_usage` on the reducer-replacement argument. That argument is
#: wrong, and review round 2 (Q6/F4) demonstrated it: `ModelSpec` and `Usage`
#: are ordinary NON-FROZEN pydantic models, so `read_field` handed out the
#: store's own instance and a caller writing `spec.model_id = ...` or
#: `usage.input_tokens += n` rewrote canonical session state in place. Nothing
#: shipped did that — but this codebase accumulates `Usage` with `+=` in
#: `harness/jobs.py` and `harness/subagent.py`, so it was one ordinary edit
#: from silent corruption, and `state` DOES protect those fields by returning a
#: fresh object per read. Admitting them removed an existing invariant.
#:
#: They are therefore back on the copying path. Freezing the two models was the
#: alternative and was rejected here: 13 in-place mutation sites across the
#: harness rely on them being writable, which is a refactor well outside the
#: change that introduced this accessor. The measured saving is nearly all in
#: the scalars regardless (a per-read `model_copy` costs ~0.0075 ms against
#: ~0.0001 ms shared, versus ~0.15 ms for the whole-state clone at a 19-job
#: roster), so the fast path keeps the reads that are genuinely free.
#:
#: What remains admitted satisfies both requirements:
#:
#: 1. DEEPLY IMMUTABLE. Every entry is a `str`, `bool`, `int`, `float` or
#:    `None`. A caller cannot mutate any of them, so sharing the value cannot
#:    reach the store at all.
#: 2. NOT A MUTABLE CONTAINER. `jobs`, `usage_components`, `child_costs`,
#:    `attention`, `context_breakdown` and `todos` are excluded even though
#:    single-field readers exist for some: a `dict`/`list` handed out unguarded
#:    can be mutated by its caller, which is exactly what `state`'s deep copy
#:    exists to prevent. Those reads keep paying for it.
#:
#: `test_shareable_state_fields_are_real_and_immutable` asserts both properties
#: against `model_fields`, so neither a renamed field nor a newly mutable type
#: can silently re-enter this set.
#: Derived properties :meth:`FrontendStateStore.read_label` may serve.
#:
#: SEPARATE FROM :data:`_SHAREABLE_STATE_FIELDS` because the safety argument is
#: a different one, and conflating them would weaken both. That set admits
#: FIELDS whose stored value is handed out directly, so its bar is deep
#: immutability of the store's own object. These are PROPERTIES that build a
#: new ``str`` on every read, so nothing of the store's is shared at all — the
#: models they read (``selected_model``, ``effective_model``) stay inside and
#: remain excluded from the field allow-list, which is what keeps review round
#: 2's Q6/F4 invariant intact.
#:
#: Every entry must therefore return a FRESHLY CONSTRUCTED immutable value. A
#: property that returned one of the state's own mutable objects would share it
#: exactly as a field read would, with none of the field allow-list's scrutiny;
#: ``test_derived_state_labels_are_real_and_immutable`` asserts the shape
#: against the model so such a property cannot join this set unnoticed.
_DERIVED_STATE_LABELS = frozenset(
    {
        "model_label",
        "effective_model_label",
    }
)

_SHAREABLE_STATE_FIELDS = frozenset(
    {
        "streaming",
        "session_id",
        "epoch",
        "sequence",
        "history_generation",
        "conversation_title",
        "goal",
        "active_agent",
        "active_team",
        "context_tokens",
        "context_window",
        "context_is_estimate",
        "cumulative_parent_cost",
        # The spend scalars join on the set's own two tests (``str``/``float``/
        # ``None``): the phone's per-event refresh reads them beside the
        # context fields above, and ``child_costs`` — the one spend member that
        # is a mutable mapping — is served by ``spend_context_copy`` instead.
        "subagent_cost",
        "subagent_cost_knowledge",
        "cost_knowledge",
        # The working line's phase and its zero are read PER EVENT that moves the
        # turn (`OperatorApp._current_activity`), which is far too hot for the
        # whole-state clone. Both are admitted on the set's own two tests: a
        # `str` and a `float | None`, so nothing of the store's can be reached
        # through them.
        "activity_phase",
        "activity_phase_started_at",
    }
)
#: Wire budget for the in-flight seed's retained tool results.
#:
#: ``live_events`` used to bound itself: every ``tool_execution_end`` ERASED its
#: call's row, so a turn of completed calls left zero rows behind and the field
#: could not grow. Retaining the end (so a viewer that reconnects mid-turn can
#: settle a card for work that finished while it was away) removed that bound
#: and made the field accumulate one whole tool result per completed call —
#: measured at 2,028,680 B over 100 calls, putting the ``frontend_sync`` frame
#: at 2,029,839 B against the socket's 1,048,576-byte line limit. Overflow
#: began at ~18 completed calls returning 60 KB each, which is an ordinary
#: heavy turn rather than a pathological one.
#:
#: This is the third instance of the shape :func:`sync_wire_payload` documents
#: after trajectories and ``usage_components``, and the consequence is the one
#: ``server.py`` records: an oversized sync is UNREADABLE rather than merely
#: large, so the viewer waits out its sync timeout and degrades to a cold
#: session with no roster and no todos.
#:
#: Bounded by TRUNCATING result text rather than by dropping rows, because the
#: seed's job is to say WHICH calls ended and HOW — ``on_tool_ended`` needs
#: ``tool_call_id``, ``is_error`` and a first line to settle the card, and
#: dropping a row would strand the card live and re-open the very
#: ``⊘ interrupted`` artefact the retention exists to close. The full result is
#: never lost: it is in the durable transcript, and the live relay delivers it
#: untouched to a viewer that stayed connected. Only the RECONNECT seed is
#: clipped, and only its text.
#:
#: A shared frame budget rather than a per-row cap, for the reason
#: :data:`JOB_TEXT_FRAME_BUDGET_CHARS` gives: "bounded per row, unbounded in
#: total" is the same defect one level up, and call count per turn has no cap.
#: The floor keeps every retained end legible — a card that says how it ended
#: is what stops the retirement pass marking it interrupted.
#:
#: The budget is spent against each row's MEASURED serialized size, not against
#: the length of the fields this module happens to know about. The first cut of
#: this bound clipped ``content[].text`` and so was blind to every payload that
#: carries no ``text`` key: an ``ImageContent`` block holds base64 in ``data``
#: (one permitted image is ~1.4 MB encoded — larger than the whole line limit
#: by itself, and 3 image ``read`` calls measured a 1,524,116-byte frame), and
#: ``result.details`` holds the MCP bridge's full ``server_result`` dump (50
#: calls measured 2,619,443 B). Both sailed through a bound that was looking at
#: a different key. Measuring the row is what makes the NEXT payload-bearing
#: field bounded on the day it is added rather than on the day it overflows.
#:
#: The value is 60,000 less the clock a retained end now carries. The fold
#: stamps every settled end with its call's own ``started_at_epoch`` (see
#: ``_fold_live_event``), which is 40 B on the row's ENVELOPE — outside the
#: ``result`` this budget clips — so the only thing in this field that can give
#: those bytes back is the text share itself: 60,000 - 40 x
#: :data:`LIVE_EVENT_END_ROWS_MAX` (100) = 56,000. The per-row figure is the
#: stamp's cost at the WIDEST epoch the producer emits, not at a typical
#: sample: the only producer is ``time.time()`` (``harness/loop.py``), whose
#: 10-integer-digit values at this magnitude carry six or seven fractional
#: digits, so ``json.dumps`` writes an 18-character number —
#: ``1789696914.5158982`` — for a large share of a run and never more than 18.
#: Charging anything short of that maximum instead would leave the guard — the
#: mechanism whose whole job is to catch the NEXT field's growth — reporting
#: headroom the real frame does not have.
#:
#: Without the pay-down the field's own worst case grows past the frame it has
#: to coexist with, and the class guard is where that lands: with every other
#: field at its own maximum the all-year fixture measures 1,051,200 B against
#: the 1,048,576-byte line — 2,624 B over. That is not the full 4,000 B because
#: ``model_catalogue``, the frame's slack absorber, reclaims 1,208 B of what the
#: text cut releases: it sits on its 50-row floor at the larger text share
#: (15,080 B) and grows to 54 rows at the smaller one (16,288 B). Paid here
#: instead the same fixture measures 1,048,408 B on the goal-less shape (under
#: ~110 B of real slack at this head) — and 8 of
#: those bytes are not the stamp's: the fixture's own 8-entry
#: ``live_tool_started_at`` map now carries the real epoch's width too, and that
#: map exists on the released build. Measured, the frame is 1,048,400 B — the
#: figure the released fixture signed off — when that one literal keeps its old
#: width, and 1,048,408 B when it does not. Either way the stamp costs the frame
#: nothing, the seed keeps its row cap, its fixture and its ~99 KB worst case,
#: and the give-back is 40 characters off a preview the field already truncates —
#: spent in the order the retention rule already ranks (identity and outcome
#: first, then preview text, then ``details``).
LIVE_EVENT_TEXT_FRAME_BUDGET_CHARS = 56_000
LIVE_EVENT_TEXT_FLOOR_CHARS = 200

#: Placeholder for a result block too big to ride the reconnect seed.
#:
#: A dropped block still leaves the card settleable — ``on_tool_ended`` needs
#: the id and outcome, not the payload — but a block that VANISHES reads as a
#: tool that returned nothing. The stand-in keeps the block's own shape (a
#: valid ``TextContent``) so the viewer renders it as an ordinary row, and says
#: what happened, because "the reconnect dropped this" and "the tool returned
#: nothing" are different facts and only one of them is about the tool.
#:
#: The full payload is never lost: it is in the durable transcript, and a
#: viewer that stayed connected received it untouched over the live relay.
#:
#: ``ToolResult.text`` joins content blocks with ``""``
#: (``harness/types.py``), so a marker following a caption renders as
#: ``screenshot of the page[dropped from the reconnect snapshot…]`` — the two
#: run together and the marker reads as part of what the tool said. The
#: separator is therefore carried by the marker itself, prepended only when an
#: earlier block already contributed text (see
#: :data:`LIVE_EVENT_BLOCK_ELIDED_SEPARATOR`); as the first block it would
#: otherwise open the card with a blank line.
#:
#: Fixed here rather than at the join because ``ToolResult.text`` is a shared
#: API with other consumers, and widening its separator to suit this one
#: caller would change how every existing multi-block result renders. A marker
#: this module injects is this module's to make well-formed.
LIVE_EVENT_BLOCK_ELIDED_PLACEHOLDER = "[dropped from the reconnect snapshot — see the transcript]"

#: Separates the elided-block marker from a preceding block's text.
LIVE_EVENT_BLOCK_ELIDED_SEPARATOR = "\n"

#: Cap on retained ``tool_execution_end`` rows in the seed, newest kept.
#:
#: The text budget above bounds what a row COSTS; it does not bound how many
#: rows there are, and "bounded per row, unbounded in total" is exactly the
#: defect the budget exists to answer. The floor makes that gap reachable: at
#: :data:`LIVE_EVENT_TEXT_FLOOR_CHARS` every row still costs ~500 B, and even
#: stripped to bare identity a row is ~300 B, so 5,000 completed calls in one
#: turn measured 2,528,943 B — back over the line limit with the text budget
#: fully applied. A cap is the only thing that closes it.
#:
#: 100 holds the field's worst case to ~71 KB — the same order as
#: ``usage_components`` (69 KB), and a fair share of a frame whose roster alone
#: can run to 620 KB. The all-year fixture is what set the number, and it had
#: to be set twice: at 400 the seed took 255 KB and at 150 it took 107 KB, both
#: of which put the frame back over the limit once stacked on that roster. With
#: every other field at its own maximum the fixture leaves ~99 KB here, so
#: "bounded" is not sufficient on its own — the bound has to be small enough to
#: COEXIST. A viewer needs the seed only for the CURRENT turn's unsettled
#: cards, and 100 completed calls in one turn is already far beyond that.
#:
#: Dropping OLDEST-first is what makes the cap safe: the newest calls are the
#: ones most likely to still be on screen unsettled, and a dropped row costs
#: nothing durable — the transcript replay repaints those cards regardless.
#:
#: Raising this cap is not a change to this constant alone. Each added row
#: carries the settled end's own clock, and that clock's bytes come out of
#: :data:`LIVE_EVENT_TEXT_FRAME_BUDGET_CHARS` — 40 B a row at the widest epoch
#: ``time.time()`` emits — so a new cap obliges the text budget to give back
#: ``40 x (new cap - 100)`` characters, or the frame guard above fails.
LIVE_EVENT_END_ROWS_MAX = 100

#: Smallest catalogue the wire will clip to, however little the frame has left.
#:
#: ``model_catalogue`` is the same shape as the job text above — one row per
#: offerable model, bounded by "whatever the provider lists" rather than by
#: anything in this process — but it CANNOT take the same fixed budget, and the
#: arithmetic is worth recording because the obvious fix is the wrong one.
#:
#: A production row is 11 keys and ~267 B (see :meth:`refresh_model_catalogue`).
#: Real providers already list ~600 models and one QA backend published 1,410,
#: so honouring the real catalogue needs ~392 KB. But the frame guard's
#: pathological session (a 200-child roster, every collection field maxed) is
#: already ~981 KB with an EMPTY catalogue, leaving only ~67 KB of the 1 MiB
#: socket line — about 241 rows. No constant satisfies both: a budget big
#: enough for a real provider overflows that frame, and one small enough to fit
#: it hides two thirds of OpenRouter from the picker to satisfy a fixture.
#:
#: So the budget is RESIDUAL rather than constant: the catalogue is measured
#: against what the socket line actually has left once every other field has
#: been bounded, which is the only quantity that answers both cases. An
#: ordinary session — the deepest roster ever observed on the reference machine
#: is 19, and 1,410 models there serialize to ~442 KB against a 1 MiB cap —
#: has hundreds of kilobytes spare and is never touched. Only the pathological
#: combination clips, which is the case the socket cannot carry anyway.
#:
#: Clipping keeps the FIRST rows in the runtime's existing sort order (best/most
#: relevant first, the order the picker already renders) rather than dropping
#: from the middle, and sets ``model_catalogue_truncated`` so the reader can
#: say the list is partial instead of presenting it as the whole set.
#:
#: The floor is what stops a frame that is over budget for OTHER reasons from
#: emptying the picker: an empty catalogue reads as "this session can switch to
#: nothing", which is a lie the reader cannot detect, exactly the reasoning
#: :data:`JOB_TEXT_FRAME_BUDGET_CHARS` gives for never dropping a job row.
MODEL_CATALOGUE_FLOOR_ROWS = 50

#: The control socket's line limit, mirrored rather than imported.
#:
#: ``runtime.server`` imports THIS module (``FRONTEND_CAPABILITY``), so
#: importing ``_MAX_LINE_BYTES`` back would close a cycle. The value is pinned
#: to the reader's by ``test_the_catalogue_budget_tracks_the_socket_line_limit``
#: — the same "mirror it and pin it" discipline ``settings_io`` uses for
#: ``tools.builtin.BASH_SHELL_PATH``, and for the same reason: the consumer
#: must stay cheap to import.
_MODEL_CATALOGUE_LINE_LIMIT = 1 << 20

#: Wire bounds for the launch-row reconciliation identities (see
#: :func:`_wire_launch_prompts`).
#:
#: ``launch_prompts`` is a dict of PROMPTS — free text, one entry per resume
#: attempt #314 collapsed into a record — so putting it on the wire verbatim
#: would be the fourth instance of the unbounded-field shape the three caps
#: above exist to close, and the one that grows with RESUME DEPTH rather than
#: with roster depth. It is bounded at CONSTRUCTION (``_with_lineage``) rather
#: than at the wire boundary like ``prompt``/``result_text``, because the delta
#: stream serializes job rows through :func:`_job_summary`, which never passes
#: through :func:`sync_wire_payload` — a wire-boundary-only bound would hold for
#: the attach snapshot and leak on every subsequent frame.
#:
#: The entry cap keeps the NEWEST attempts: durable history pages from the tail,
#: so the most recently collapsed launch rows are the ones a reader loads first
#: and the oldest are the least likely to be on screen at all.
#:
#: The emitted value is at most ``cap + 1`` characters: the ellipsis is appended
#: after the slice, exactly as the neighbouring text bounds do it (round-1
#: finding 4). The budget arithmetic below is computed against the cap itself,
#: which is why the one extra marker character is called out rather than folded
#: into the constant.
#:
#: 200 chars is the same "legible preview" floor :data:`JOB_TEXT_FLOOR_CHARS`
#: sets, and it is sufficient for what this field is FOR: the viewer replaces
#: the durable row wholesale, so a truncated concise prompt still prevents the
#: preamble leak completely and only costs informational richness. Worst case
#: is ~1.9 KB per job before the roster budget below, and the common case is
#: zero entries — a child that was never resumed has no collapsed attempts.
JOB_LAUNCH_PROMPT_WIRE_CHARS = 200
JOB_LAUNCH_PROMPTS_MAX = 8

#: Aggregate budget for collapsed-attempt prompt text across ONE frame.
#:
#: The per-row caps above bound a row; they do not bound a FRAME, and "bounded
#: per row, unbounded in total" is the same defect one level up — the argument
#: :data:`JOB_TEXT_FRAME_BUDGET_CHARS` already makes for ``prompt``/
#: ``result_text``. Measured without this: a 200-row roster of resumed children
#: at the per-row cap adds 392 KB to a 1 MiB frame, and 1,000 rows adds 1.9 MB,
#: so roster depth alone would put the frame back over the socket's line limit.
#:
#: Shared across the rows that actually carry collapsed attempts rather than
#: across the whole roster, because the common row contributes nothing and
#: dividing by it would starve the few rows that do. A starved row keeps its
#: KEYS and loses only their text (see
#: :data:`LAUNCH_PROMPT_ELIDED_PLACEHOLDER`), so reconciliation still fires for
#: every collapsed attempt at any roster depth. 20,000 chars is ~2% of the line
#: limit and covers 100 collapsed attempts at the per-entry cap — two orders of
#: 2,000 chars is deliberately SMALL, and it can be: the budget governs only how
#: much concise prompt TEXT rides, never whether a row reconciles. A starved row
#: keeps its keys (tier 2) or has them rebuilt from ``attempt_aliases`` (tier 3),
#: so the duplicate-preamble fix holds at every depth and the budget trades only
#: informational richness. It is sized to the frame's REAL residual headroom:
#: the ``ran all year`` guard passes with 3,316 bytes spare over 200 rows, i.e.
#: ~16 B/row for anything new, and a budget that ignored that would reintroduce
#: the round-1 blocker in a different field.
JOB_LAUNCH_PROMPTS_FRAME_BUDGET_CHARS = 2_000

#: Aggregate budget for launch IDENTITIES that cannot be elided, per frame.
#:
#: Round-1 blocker, second half. ``launch_message_id`` is normally omitted
#: because it derives from the job id, but a row whose recorded identity belongs
#: to an EARLIER attempt (rebuilt from a persisted comms row) has to carry the
#: literal string, and nothing bounded how many such rows a frame could hold.
#: The guard's worst case — 200 rows of non-derivable ids — measured 5,600 B
#: against a frame with 3,316 B of headroom.
#:
#: A row past this budget drops the string and keeps NOTHING, because unlike the
#: prompts map there is no alias to rebuild from: the whole point of a literal
#: id is that it is not reconstructible. Such a row falls back to exactly the
#: pre-#681 behaviour — the synthetic head plus an unreconciled durable row —
#: which is a bounded, visible degradation rather than an unopenable session.
#:
#: 600 chars covers ~16 non-derivable rows, against a realistic roster where the
#: count is ZERO: every producer verified (launch, #314 resume-fold, and the
#: persist/restore round trip) emits the derivable form, which costs nothing.
#: Sized to the same residual headroom as the prompts budget above.
JOB_LAUNCH_IDS_FRAME_BUDGET_CHARS = 600

#: What a starved row's collapsed-attempt prompts are replaced WITH.
#:
#: Round-1 review MAJOR, reproduced independently by QA on a realistic 45-child
#: roster: emptying a starved row's map re-introduced the exact duplicate this
#: change exists to remove. The original reasoning ("the view re-derives the
#: current launch from ``prompt``") held only for the CURRENT attempt — a
#: COLLAPSED PRIOR attempt has no other source, so its durable row fell back to
#: a plain user row carrying the full role/team/system preamble.
#:
#: Keeping the key with a placeholder reconciles that row to a bare ellipsis
#: instead. It MUST be a visible character: ``SubagentView.show`` drops an entry
#: whose text is falsy after ``strip_control_sequences(...).strip()``, so an
#: empty string would be discarded and leak exactly as before.
#:
#: It also cuts a starved entry from ~249 to ~49 bytes, which is why this and
#: the identity bound are one change: the cheaper entry buys back part of the
#: frame headroom the blocker needed.
LAUNCH_PROMPT_ELIDED_PLACEHOLDER = "…"


#: Fold bucket identity: provider, model, price mode, basis, funding, long
#: context flag and service tier.
_FoldKey = tuple[str, str, str, str | None, str | None, bool, str | None]


def _nonneg_count(value: Any) -> int:
    """One token count floored at zero, mirroring ``_usage_field``'s coercion."""
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _folded_components(components: Sequence[Any]) -> list[Any]:
    """Collapse receipts that share a serving identity, without moving money.

    The per-JOB twin of :data:`USAGE_COMPONENT_CAP`, and it may not use the
    same mechanism. A tail cap is safe for the session-level list because the
    figures it feeds are running totals maintained elsewhere — but a job's
    ``usage.cost_components`` IS the input to :func:`job_cost`, so dropping a
    receipt there would silently undercount a child's spend. Money must not be
    truncated to fit a socket.

    Folding is the alternative, and it only holds if summing before pricing
    equals pricing before summing. ``cost_for_usage`` prices each receipt
    independently and the caller sums, so the fold has to reproduce that
    exactly. Two things in the pricing path do NOT commute with summation and
    both are handled here rather than assumed away (review round 1, C1):

    * **The reported/estimated split.** ``cost_for_usage`` returns
      ``usd_cost`` verbatim when ``_usage_cost`` ACCEPTS it, and falls back to
      the token estimate when it does not — and ``_usage_cost`` rejects
      negative and non-finite values. Keying the bucket on
      ``usd_cost is not None`` therefore put a rejected receipt in the
      reported bucket, where its poison value was summed into a total that
      ``_usage_cost`` then accepted: two independently-estimated receipts
      became one wrongly-reported one. The key is the ACCEPTED price, so a
      receipt lands in the bucket matching the branch it would really take.
    * **The per-receipt floors.** ``_usage_field`` floors each count at zero
      (a provider spelling "unknown" as ``-1``), and for OpenAI-shaped wires
      ``cost_for_usage`` computes ``max(0, input - read - write)`` per receipt.
      ``max(0, a) + max(0, b) != max(0, a + b)``, so the counts are normalised
      through the same floors BEFORE they are summed. The folded receipt then
      carries counts the pricing path will not floor again, and the two orders
      of operation agree.

    The result is bounded by the number of distinct serving identities a child
    actually used (one or two in practice) rather than by how many calls it
    made, which is what makes it scale with a deep roster.

    Ordering is preserved by first appearance so the newest identity does not
    jump the list, and a component that carries no identity is passed through
    untouched rather than folded into a bucket it may not belong in — pricing
    would resolve it against the caller's default label, which differs per
    call site, so it is not foldable in the first place.
    """
    from local_operator.model.configure import (
        _accepted_cost,
        _cache_tokens_are_inside_input,
        _usage_cost,
        _usage_field,
    )

    folded: dict[_FoldKey, dict[str, Any]] = {}
    order: list[_FoldKey] = []
    passthrough: list[Any] = []
    # Provider wire shape is pure per provider id; a long child has hundreds
    # of receipts from one provider, so cache the registry-backed answer.
    inside_input: dict[str, bool] = {}
    count = _nonneg_count
    for raw_component in components:
        if isinstance(raw_component, BaseModel):
            # Pydantic Usage rows are the hot path (every wire/checkpoint fold
            # passes validated models). Reading their populated ``__dict__``
            # directly skips a duck-typed accessor call + Mapping ABC check per
            # field — thousands of them on a 300-receipt child.
            fields = raw_component.__dict__
            provider = str(fields.get("provider") or "")
            model_id = str(fields.get("model_id") or "")
            accepted = _accepted_cost(fields.get("usd_cost"))
            estimated = _accepted_cost(fields.get("estimated_usd_cost"))
            plain = count(fields.get("input_tokens", 0))
            read = count(fields.get("cache_read_tokens", 0))
            written = count(fields.get("cache_write_tokens", 0))
            write_5m = count(fields.get("cache_write_5m_tokens", 0))
            write_1h_raw = count(fields.get("cache_write_1h_tokens", 0))
            output = count(fields.get("output_tokens", 0))
            reasoning = count(fields.get("reasoning_tokens", 0))
            reasoning_reported = bool(fields.get("reasoning_tokens_reported", False))
            billing_basis = fields.get("billing_basis")
            funding = fields.get("funding")
            long_context = bool(fields.get("openai_long_context", False))
            service_tier = fields.get("openai_service_tier")
            context_tokens = fields.get("context_tokens")
            account_ref = fields.get("account_ref")
        else:
            fields = None
            provider = str(getattr(raw_component, "provider", "") or "")
            model_id = str(getattr(raw_component, "model_id", "") or "")
            accepted = _usage_cost(raw_component)
            estimated = _accepted_cost(getattr(raw_component, "estimated_usd_cost", None))
            plain = _usage_field(raw_component, "input_tokens")
            read = _usage_field(raw_component, "cache_read_tokens")
            written = _usage_field(raw_component, "cache_write_tokens")
            write_5m = _usage_field(raw_component, "cache_write_5m_tokens")
            write_1h_raw = _usage_field(raw_component, "cache_write_1h_tokens")
            output = _usage_field(raw_component, "output_tokens")
            reasoning = _usage_field(raw_component, "reasoning_tokens")
            reasoning_reported = bool(getattr(raw_component, "reasoning_tokens_reported", False))
            billing_basis = getattr(raw_component, "billing_basis", None)
            funding = getattr(raw_component, "funding", None)
            long_context = raw_component.openai_long_context
            service_tier = raw_component.openai_service_tier
            context_tokens = getattr(raw_component, "context_tokens", None)
            account_ref = getattr(raw_component, "account_ref", None)
        if not provider and not model_id:
            # No identity to fold on: pricing would resolve it against the
            # caller's default label, which differs per call site.
            passthrough.append(raw_component)
            continue
        cache_inside = inside_input.get(provider)
        if cache_inside is None:
            cache_inside = _cache_tokens_are_inside_input(provider)
            inside_input[provider] = cache_inside
        if cache_inside:
            # Floor the subtraction HERE, per receipt, then re-add the cache
            # buckets so the stored count keeps this wire's "cached tokens are
            # a SUBSET of input" convention. Pricing the folded receipt runs
            # the same subtraction a second time and recovers exactly
            # ``sum(max(0, input_i - read_i - write_i))`` — the per-receipt
            # floors are already baked in, so the second pass cannot floor a
            # sum that a single malformed row drove negative.
            plain = max(0, plain - read - written) + read + written
        # A malformed TTL subset must be capped per receipt, before folding;
        # clamping the sum lets it consume another call's 5m writes and changes
        # the billed amount.
        write_1h = min(written, write_1h_raw)
        mode = (
            "reported"
            if accepted is not None
            else "estimated" if estimated is not None else "unknown"
        )
        # A retained job row must not relabel API-key cash as plan money (or
        # vice versa) merely because both calls used the same serving model.
        # Never apply a per-call threshold to a sum: keep long and short
        # receipts in distinct bounded buckets before any later pricing.
        key = (
            provider,
            model_id,
            mode,
            billing_basis,
            funding,
            long_context,
            service_tier,
        )
        state = folded.get(key)
        if state is None:
            # ONE per-bucket base copy. The old shape built a normalised copy
            # of EVERY component (hundreds per long-running child) and then
            # another copy per merge; the arithmetic only needs the normalised
            # scalars, so the base is built once and sums accumulate in plain
            # Python values until finalisation below.
            component = raw_component.model_copy(
                update={
                    "input_tokens": plain,
                    "cache_read_tokens": read,
                    "cache_write_tokens": written,
                    "cache_write_5m_tokens": write_5m,
                    "cache_write_1h_tokens": write_1h,
                    "output_tokens": output,
                    "reasoning_tokens": reasoning,
                    # A rejected price must not survive into the folded receipt:
                    # it would be re-summed and could become acceptable.
                    "usd_cost": accepted,
                    "estimated_usd_cost": estimated,
                }
            )
            folded[key] = {
                "base": component.model_copy(deep=True),
                "merged": False,
                "input": plain,
                "output": output,
                "read": read,
                "written": written,
                "write_5m": write_5m,
                "write_1h": write_1h,
                "reasoning": reasoning,
                "reasoning_reported": reasoning_reported,
                "usd": accepted,
                "est": estimated,
                "context": context_tokens,
                "account": account_ref,
            }
            order.append(key)
            continue
        state["merged"] = True
        state["input"] += plain
        state["output"] += output
        state["read"] += read
        state["written"] += written
        state["write_5m"] += write_5m
        state["write_1h"] += write_1h
        state["reasoning"] += reasoning
        state["reasoning_reported"] = bool(state["reasoning_reported"] and reasoning_reported)
        usd = state["usd"]
        state["usd"] = None if usd is None else usd + (accepted or 0.0)
        state["est"] = None if estimated is None else (state["est"] or 0.0) + estimated
        # Occupancy is a level, not a sum: the newest reading wins, the same
        # rule ``_aggregate_usage`` applies.
        if context_tokens is not None:
            state["context"] = context_tokens
        # The key does not split on account, so a bucket names one only while
        # every call folded into it came from it.
        if state["account"] != account_ref:
            state["account"] = None
    results: list[Any] = []
    for key in order:
        state = folded[key]
        base = state["base"]
        if not state["merged"]:
            results.append(base)
            continue
        results.append(
            base.model_copy(
                update={
                    "input_tokens": state["input"],
                    "output_tokens": state["output"],
                    "cache_read_tokens": state["read"],
                    "cache_write_tokens": state["written"],
                    "cache_write_5m_tokens": state["write_5m"],
                    "cache_write_1h_tokens": state["write_1h"],
                    "reasoning_tokens": state["reasoning"],
                    "reasoning_tokens_reported": state["reasoning_reported"],
                    "usd_cost": state["usd"],
                    "estimated_usd_cost": state["est"],
                    "context_tokens": state["context"],
                    "account_ref": state["account"],
                    # Nested components are already folded into the buckets
                    # above; keeping them would double-count on the next fold.
                    "cost_components": [],
                }
            )
        )
    return results + passthrough


def _capped_components(components: Sequence[Any]) -> list[Any]:
    """The newest :data:`USAGE_COMPONENT_CAP` receipts, oldest evicted first.

    Mirrors ``AsyncJob.trajectory``'s eviction discipline (newest-wins, drop
    from the front) so the two unbounded-per-turn lists in this module behave
    the same way. Returns a new list; callers rebuild rather than mutate,
    because ``FrontendSessionState`` is replaced wholesale by ``mutate``.
    """
    values = list(components)
    if len(values) <= USAGE_COMPONENT_CAP:
        return values
    return values[len(values) - USAGE_COMPONENT_CAP :]


#: State fields whose value can only GROW while a conversation is worked in, so a
#: closing row takes the larger of the runtime's own reading and the durable row's.
#: Money and tokens are the two the reviewer measured going backwards when the row
#: was not refreshed: a cold open painted ``context_tokens: 51000`` from a row
#: written by the FIRST runtime while the journal's own receipts said 121000.
#: State fields that only ever accumulate, so the larger of two readings wins.
#: ``active_duration_s`` is the SUMMED DURATION OF THE TURNS this conversation ran
#: (the figure the TUI's status line renders); review round 2 (F8) put it here
#: rather than keeping the durable figure, because a runtime's own turn time is
#: real elapsed duration either way and the larger value can never lower what a
#: surface recorded.
_MONOTONIC_STATE_FIELDS = ("cumulative_parent_cost", "subagent_cost", "active_duration_s")


def closing_state_overrides(live: Any, durable: Any) -> dict[str, Any]:
    """What a closing checkpoint must carry over from the durable row it read.

    WHY THIS EXISTS. A closing row is REPLACEMENT state for every reader that
    takes the newest row, so a runtime whose own view is poorer than the row it
    restored would LOWER the conversation's durable state — the N1 defect
    (``test_headless_turn_preserves_a_rich_frontend_checkpoint``), which review
    round 1 (F1) required be fixed by MERGING rather than by writing once and
    stopping. The rules, field by field, are the ones that test demands and the
    ones the staleness probe demands:

    * **Money and time never go backwards** (:data:`_MONOTONIC_STATE_FIELDS`):
      the larger of the two wins, whoever wrote it — the cost fields and
      ``active_duration_s``, the summed duration of the turns that ran, only ever
      accumulate. Review round 2 (F8) folded the duration field into this rule and
      removed the ``attached`` special case it used to need.
    * **``context_tokens`` IS NOT MONOTONIC** (review round 2, F7): a compaction
      SHRINKS it, so "the larger of the two wins" would pin a pre-compaction
      reading over the runtime's own post-compaction one for the rest of the
      conversation. The durable row supplies it only when this runtime has no
      reading of its own — the N1 case, where a headless restore never saw a
      provider receipt at all.
    * **A blank field never overwrites a set one** — the title
      (``conversation_title`` with its ``user_set``/``forked`` companions) and the
      todo list. A headless runtime has no title of its own and reported ``""``,
      which is how the TUI's title was lost; the title belongs to the
      CONVERSATION, not to the runtime that happens to be closing it.
    * **Identity stays this runtime's**: ``session_id``, ``epoch``,
      ``checkpoint_id`` and ``jobs`` are never taken from the durable row. A
      closing row names the runtime that wrote it — for a FORK, whose fixups
      deliberately clear the parent's id and child list, inheriting them back
      would smuggle another session's children into this transcript (the #573
      shape ``_inherited_identity_fixups`` documents).

    Everything else is the runtime's own current view, which is what a status row
    is FOR.
    """
    overrides: dict[str, Any] = {}
    for field in _MONOTONIC_STATE_FIELDS:
        ours = getattr(live, field, None)
        theirs = getattr(durable, field, None)
        if theirs is not None and (ours is None or theirs > ours):
            overrides[field] = theirs
    if not getattr(live, "conversation_title", "") and getattr(durable, "conversation_title", ""):
        overrides["conversation_title"] = durable.conversation_title
        overrides["conversation_title_user_set"] = bool(
            getattr(durable, "conversation_title_user_set", False)
        )
        overrides["conversation_title_forked"] = bool(
            getattr(durable, "conversation_title_forked", False)
        )
    if not getattr(live, "todos", None) and getattr(durable, "todos", None):
        overrides["todos"] = durable.todos
    # NEITHER THE LATCH NOR THE GOAL IS CARRIED OVER (review round 3, F13). Round 2
    # added two "a blank never overwrites a set one" branches here, for the title
    # latch and for ``goal``, and both were the wrong rule for the same reason
    # ``context_tokens`` was wrong in F7: these fields legitimately go BACKWARDS,
    # because the user can release them. ``/goal --clear`` (``set_goal("")`` ->
    # ``delete_goal``) and ``/title refresh`` (``release_user_set``) are real
    # actions, and both produce exactly the shape the branches overruled — a blank
    # live field against a set durable one — so the merge resurrected a goal the
    # user cleared and re-set a latch the user released, in every later closing row.
    # What makes that shape unambiguous is that the runtime's own view is the only
    # one that has OBSERVED the release: a runtime that was merely restored carries
    # the durable values as its own (the checkpoint restore seeds them), so a blank
    # live field means someone cleared it.
    # ``context_tokens`` has its own rule (see the docstring): taken from the
    # durable row only when this runtime has NO reading of its own, because a
    # compaction legitimately lowers it and the larger-of-two rule would hold the
    # stale figure above the current one forever.
    live_tokens = getattr(live, "context_tokens", None)
    durable_tokens = getattr(durable, "context_tokens", None)
    if not live_tokens and durable_tokens:
        overrides["context_tokens"] = durable_tokens
    return overrides


def _restored_model_field(value: Any) -> Any:
    """One live spec, in the restored field's own type.

    ``model_copy`` does not validate, so the ``ModelSpec``-to-wire validator on
    ``selected_model``/``effective_model`` does not run on this path — the same
    reason the receipt fixup beside the call site has to hand over a validated
    object rather than a dump. The dump is therefore re-validated into
    ``FrontendModelSpec`` HERE, which is the shape ``refresh_from_session``'s
    constructor call lands on the live path, so both stores hold the same type
    and not merely the same values.
    """
    if isinstance(value, ModelSpec):
        return FrontendModelSpec.model_validate(value.model_dump(mode="json"))
    return value


def _reading_pair(
    configured: FrontendModelSpec | None, stored: FrontendModelSpec | None
) -> tuple[FrontendModelSpec, FrontendModelSpec] | None:
    """The two specs a restored context reading is only meaningful between, or ``None``.

    A token count is interpretable only against the window it was measured
    against, so a reading may cross a restore only while BOTH sides name the
    same model: the stored ``context_tokens`` were measured on the stored
    spec's model, and the window about to divide them is the configured
    spec's. Two different models have no honest conversion between them — the
    user switched models since the checkpoint was written — so the reading is
    DROPPED rather than recomputed.

    ONE RULE, TWO CONSUMERS, IN TWO MODULES. ``attached.AttachedSession._restored_pair``
    asks it for the COLD viewer (may this process adopt the checkpoint's
    numerator and denominator?), and ``_live_model_updates`` asks it for the
    first frame a restarted OWNER publishes (may it carry the checkpoint's
    reading under a spec that names another model?). Those were two spellings
    of the same comparison, and they drifted in exactly the way a duplicated
    rule does: the viewer refused a cross-model reading while the owner's first
    frame kept one (review round 1, M1 = QA round 1, Q2). A third consumer must
    call this rather than restate the comparison.
    """
    if configured is None or stored is None:
        return None
    if configured.provider != stored.provider or configured.model_id != stored.model_id:
        return None
    return configured, stored


def _live_model_updates(
    session: Any, checkpoint_model: FrontendModelSpec | None = None
) -> dict[str, Any]:
    """The model pair a restored checkpoint must NOT be allowed to keep.

    ``checkpoint_model`` is the spec the ROW's reading was measured on, which is
    the row's ``effective_model`` — its SELECTED slot names the model the user
    chose, and in a fallback session the two differ while only one of them
    served the requests the tokens came from. Callers pass
    ``effective_model or selected_model``, the same slot pair
    ``refresh_from_session`` resolves (QA round 2, Q3).

    A checkpoint is written at a turn end, so its ``selected_model`` /
    ``effective_model`` describe the runtime that WROTE it. They were the one
    live field ``_restored_state`` left standing, so a headless owner's FIRST
    frame named the level the PREVIOUS runtime ran while ``session.model`` — the
    level its requests, every later frame and the effort picker's entity list
    read — named the one it had actually restored: the desktop chip painted
    "High" over a session running "medium" until some unrelated refresh
    happened to republish the pair (Defect B, session ddd673e63db8).

    The checkpoint's spec is stale for exactly the reason its ``cwd`` is (see
    the call site): a successor's own spec is authoritative for what it runs.
    The projection is ``refresh_from_session``'s — ``session.model``, and
    ``effective_model or selected`` — so the first frame a restarted owner
    publishes and every frame after it cannot disagree about the running level.

    An empty dict for a host that exposes no model at all: a reduced facade and
    a test double have none, and there the checkpoint's spec is still the only
    answer available (the fallback the ``cwd`` fixup documents).

    THE CONTEXT READING IS THE MODEL'S TOO, and the pair above is what decides
    it: ``context_tokens`` was measured on the model the row's ``effective_model``
    NAMES — the one that served those calls — so when the restore lands on a
    different ``(provider, model_id)`` that numerator and its window describe a
    model that is not about to run. Left in place they made
    the first frame name one model and divide another model's reading by its
    window — the ``attached.py`` cold pair refused exactly this pairing while
    this path published it (review round 1, M1 = QA round 1, Q2). The reading is
    therefore DROPPED, not converted: no token count is known on the new model,
    so ``context_tokens`` and its estimate flag go unset (the same honest
    degradation the band already renders as ``—`` / the mobile meter as
    ``no-reading``), and the window is the LIVE spec's own — the field
    ``refresh_from_session`` publishes, so the first frame and every frame after
    it divide by the same number. A SAME-model restore keeps the checkpoint's
    pair exactly as it did, because that is the reading the conversation was
    actually measured at; identity, not a window mismatch, is the gate.

    THE PAIR'S OWN DERIVED FIELD MOVES WITH IT. ``effort_displacement`` (#2658)
    is a fact ABOUT ``selected``/``effective`` — computed from them and the
    conversation's ``chosen_effort`` — so re-stamping the pair without it
    published a frame that contradicted itself: the pair named the level the
    successor runs while the note still narrated the checkpoint's. Reproduced by
    review round 4 (m1): a checkpoint written while ``minimal`` was clamped to
    ``low``, a later ``/effort high``, and the successor's FIRST frame carried
    ``high/high`` beside ``Effort: low on anthropic/claude-opus-5; you chose
    minimal.`` until some unrelated refresh recomputed it. Same call and same
    arguments as ``refresh_from_session``'s, deliberately: a second spelling of
    the rule is how a derived field and its input drift apart.
    """
    selected = getattr(session, "model", None)
    if selected is None:
        return {}
    effective = getattr(session, "effective_model", None) or selected
    updates: dict[str, Any] = {
        "selected_model": _restored_model_field(selected),
        "effective_model": _restored_model_field(effective),
        "effort_displacement": effort_displacement(
            selected, effective, getattr(session, "chosen_effort", None)
        ),
    }
    if _reading_pair(effective, checkpoint_model) is None:
        updates.update(
            {
                "context_tokens": None,
                "context_is_estimate": None,
                "context_window": getattr(effective, "context_window", None),
            }
        )
    return updates


def _fresh_usage() -> dict[str, Any]:
    """Reset the whole accounting snapshot, not the conversation's occupancy.

    In particular a last receipt or child ledger can re-seed a cleared scalar
    on refresh. A copied live timer must not run until the fork's first end.
    """
    return {
        "last_usage": None,
        "usage_components": [],
        "cumulative_parent_cost": None,
        "cost_knowledge": CostKnowledge.UNKNOWN,
        "child_costs": {},
        "subagent_cost": None,
        "subagent_cost_knowledge": None,
        "subagent_basis_micro": None,
        "subagent_funding_micro": None,
        "spend_channels": None,
        "active_duration_s": 0.0,
        "current_turn_accrued_cost": 0.0,
        "activity_started_at": None,
        "activity_phase": "",
        "activity_phase_started_at": None,
        "live_tool_started_at": {},
    }


def _inherited_identity_fixups(
    state: Any, session_id: str, *, reset_usage: bool = False
) -> dict[str, Any]:
    """Fields a restored checkpoint must NOT be allowed to carry across a fork.

    A fork copies ``transcript.jsonl`` verbatim (``fork.py``), and every
    ``frontend_state_checkpoint_v1`` row in it was written by the PARENT — so
    the newest checkpoint a fork restores is stamped with the parent's
    identity, and down a fork chain with whatever the previous hop was
    already serving (the grandparent's, observed in #573). The directory a
    session runs in is authoritative for who it is; a status row it inherited
    is not. Without this the fork's runtime served the parent's ``session_id``
    in every ``frontend_sync``, ``AttachedSession._install_frontend`` refused
    the frame ("frontend state belongs to another session"), and the fork was
    permanently un-attachable: the switched-to fork's own viewer never got a
    state install, so ``/model`` appeared to do nothing and the band never
    painted its context (#573).

    ``session_id`` is always re-stamped. For someone else's checkpoint, clear
    its receipts and clocks as well as the two identity-bearing fields. This
    applies even on the first saved preview, before a runtime has opened:

    * ``checkpoint_id`` names the parent's last status row. It self-heals on
      the fork's first turn end, but until then a reconciling reader would
      match it against a row this transcript did write for the parent.
    * ``jobs`` are the parent's children. ``subagent-roster.v1.json`` is on
      ``fork.EXCLUDED_SIDECARS`` precisely so a fork does not list children it
      cannot address (their comms registry belongs to the parent's process),
      and the checkpoint smuggled equivalent rows past that exclusion.
    """
    fixups: dict[str, Any] = {"session_id": session_id}
    inherited = str(getattr(state, "session_id", "") or "")
    if inherited and inherited != session_id:
        fixups["checkpoint_id"] = None
        fixups["jobs"] = []
        reset_usage = True
    if reset_usage:
        fixups.update(_fresh_usage())
    return fixups


# Commands whose effect belongs to the process drawing the widgets. Every other
# advertised slash is routed to the authoritative runtime; keeping this a
# complement means adding a command without classification fails the test rather
# than silently acquiring follower-local behavior.
_FRONTEND_LOCAL_SLASHES = {
    "help",
    # The legend describes THIS terminal's keyboard and is painted by THIS
    # frontend: routed to a runtime it would describe a keyboard nobody is at,
    # on a host with no terminal to draw it on. Same rule `/copy` and `/links`
    # state for their own surfaces — and the one the registry's docstring for
    # the command names at its `desktop_destination` omission.
    "keys",
    "exit",
    "clear",
    "sidebar",
    # The clipboard is the machine the USER IS SITTING AT, and every part of
    # this command is already here: the transcript it reads is painted by this
    # frontend, the picker it opens is painted by this frontend, and the OSC 52
    # write goes out this terminal. Routed to the runtime it would draw a chooser
    # on a screen nobody is looking at and copy onto a host nobody is at, which
    # is the same argument `/theme` and `/settings` make about config.yml.
    "copy",
    # Preview reads the invoking machine's filesystem and paints this TUI.
    # It must not bind or route to an authoritative runtime on another host.
    "view",
    # The same three facts as `/copy` above, one step further out: the transcript
    # it reads is painted by this frontend, the picker is painted by this
    # frontend, and the BROWSER is on the machine the user is sitting at. Routed
    # to an authoritative runtime it would open a page on the runtime's host,
    # where nobody is looking, for a transcript this frontend owns.
    "links",
    "new",
    "reload",
    "update",
    "resume",
    # The picker draws on THIS terminal, its suggestions are read from THIS
    # machine's session records and wake index, and the directory a user means
    # is one on the machine they are sitting at — the same argument `/settings`
    # and `/theme` make about config.yml. Routed to the runtime it would offer a
    # remote host's directories to someone who cannot see them, and move a
    # session into a path that may not exist here at all.
    #
    # The MOBILITY form (`/move … --to <peer|local>`) is frontend-local for a
    # second reason of its own: it runs `lop sessions move` against THIS device's
    # relay, and the session it moves is often the one this terminal must first
    # LEAVE (an attached viewer blocks the owner's exclusive retire). Routed to
    # the runtime it would ask the session to move itself out from under the
    # socket carrying the request.
    "move",
    # A fork opens a window on THIS machine and reads THIS machine's config.yml
    # for where to put it — the same argument `/settings` and `/theme` make. On a
    # follower attached to a remote runtime, forking must open a window here, not
    # on the runtime's host where nobody is sitting.
    "fork",
    "theme",
    # The transcript layout is a standing preference written to THIS machine's
    # config.yml (`display.transcript_display`) and painted by THIS terminal, so
    # it is `/theme`'s rule exactly: routed to a runtime it would persist a
    # default governing a host the user is not sitting at, and the fold it
    # changes is drawn here. (Slice 1 registered the command and the setting but
    # left the scope at the default, which advertised it as authoritative and
    # made the runtime's dispatcher the one thing expected to answer it —
    # `test_the_runtime_dispatches_every_slash_command_it_advertises` caught it.)
    "transcript",
    # The settings page reads and writes THIS machine's config.yml, exactly
    # like `/theme` and `/search` above it. Routed to the runtime it would open
    # against the runtime's config and persist a default governing a machine the
    # user is not sitting at — the same rule `/model default` states explicitly
    # when it refuses to run on a follower.
    "settings",
    # Reads THIS machine's foreign source stores and writes THIS machine's
    # config/session root; a follower routed here would inspect and import on
    # the owner's host instead. Same rule `/settings` states for config.yml.
    "import",
    # Reads THIS machine's derived code-request index and fetch cache, which
    # live under the config root the PAGE reads. Routed to the runtime it would
    # list the runtime host's PR ledger while the user is looking at this
    # screen — `/import`'s wrong-machine answer, with nothing written.
    "review",
    # `/ask` moves the ask list THIS terminal is drawing — it puts that list's
    # cursor on a row, drops the fleet scope for this conversation's, switches
    # the All filter, and paints the receipt beside it. There is no equivalent
    # on the runtime: routed there it would move a cursor in a list nobody is
    # looking at and answer with a notice on a screen that has no terminal
    # under it. Same argument `/keys` and `/view` make — the surface is here,
    # so the command is here.
    "ask",
    # Reads and WRITES THIS process's live wake scheduler: the rows are the
    # ones this terminal's runtime armed, and `set_wake_schedules` re-arms them
    # here. Routed to a follower's runtime it would list and rewrite wakes on
    # the host the runtime lives on while the user watches this screen — the
    # wrong-machine answer `/settings` and `/import` refuse, with a mutation
    # attached. The machine-wide wake index (the desktop's schedules page) is a
    # different subject and is deliberately not what this page reads.
    "schedule",
    # The Library page reads THIS machine's derived asset catalog and writes
    # THIS machine's metadata database, both under the config root the page
    # opens. Routed to an authoritative runtime it would paint the runtime
    # host's catalog while the user is looking at this screen — `/import`'s
    # wrong-machine answer, with user-edited names and tags attached.
    "library",
    # The Librarian's pause/resume/run hooks read and write THIS machine's
    # state, and `open` switches THIS terminal onto the pinned conversation
    # (`/resume`'s local half). A follower routed here would pause or organize
    # the host's library and then try to attach a session nobody is at.
    "librarian",
    "provider",
    "search",
    "accounts",
    # Reads config.yml and the local credential COUNTS, and compares the
    # frontend's own effective model — all of it available on a follower, so
    # routing it to the runtime would only add a hop.
    "failovers",
    "usage",
    "analytics",
    # Like analytics, reads the shared local ledger for the mirrored current
    # session ID. No runtime RPC or new transport payload is needed.
    "session",
    # Everything /info reports is a fact about the process DRAWING the screen:
    # its install prefix and resolved import path, its pid and control port, the
    # session registry on this host, this frontend's terminal and theme. Routed
    # to the runtime it would describe the runtime's machine while the header names
    # this one — the wrong-machine answer on the one screen whose entire job is
    # "which code am I actually running". Same argument as `/theme`, `/settings`
    # and the `desktop_destination` this command deliberately omits.
    "info",
    "skills",
    "login",
    "logout",
    # Remote access is enrolled using this frontend computer's OAuth store and
    # service manager; routing to the runtime would expose another host.
    "mobile",
    # FRONTEND-LOCAL because BOTH halves are facts about this machine: the
    # unread completions it lists come from the store this frontend's own
    # sidebar paints from (`config_dir()/attention.db`), and the receipt it
    # writes clears the marks on the screen the user is looking at. Routed to
    # the runtime it would list and clear the RUNTIME host's marks while the
    # sidebar beside it kept showing this one's -- the same wrong-machine split
    # `/info` and `/settings` refuse. This is also what keeps it out of
    # `session/runtime/serving.py::_slash_result`: every registry entry NOT in
    # this set is advertised `authoritative_session`, and that advertisement
    # FAILS `tests/unit/session/runtime/test_capability_surface.py` unless the
    # runtime dispatches it.
    "notifications",
    "unread",  # Same host-local completion receipt store under its renamed command.
    # FRONTEND-LOCAL because the command hosts a MASKED PASTE, and the user is
    # sitting at this terminal — routing the whole command would raise the
    # paste prompt on the runtime host's screen, which nobody is looking at. This is
    # the same split bare ``/model`` makes: the interaction is hosted here, the
    # effect lands on the runtime.
    #
    # The STORE is emphatically NOT local. ``VariableStore._credentials`` is an
    # in-memory per-process dict, and the reader is ``credential_env()`` inside
    # the `bash` tool, which runs in the runtime's process. A viewer that stored
    # locally would hold a secret no tool could ever read while telling the
    # model the key exists — a silent failure whose workaround is pasting the
    # secret into the chat, which is the exact leak this feature prevents. So
    # ``_cmd_credential`` keeps the prompt here and routes every store/forget
    # over the dedicated ``credential`` op to the runtime's store.
    "credential",
    # The overlay is local UI; its provider request crosses the authoritative
    # complete_aside operation on AttachedSession.
    "btw",
    # The same argument `/btw` and `/settings` make: the hub-links PANEL is an
    # overlay THIS terminal draws and holds focus on, and the policy it writes
    # is a fact about THIS machine's config root (``config.yml``'s
    # ``hub.links``, the store this terminal's own service reads). Routed to a
    # runtime's dispatcher there is no panel to open and the write would land on
    # the runtime's config, so the command is not advertised
    # `authoritative_session` and the phone's sheet does not offer it (the
    # surface it needs is a terminal overlay). This is also what keeps it out
    # of ``session/runtime/serving.py::_slash_result``.
    "hub",
    # The kill switch is the one session command that must act from THIS
    # process even on a follower: bare /stop ends the session the viewer is
    # looking at (the attached runtime via the direct stop op, not a routed
    # slash), `/stop <target>` and `/stop all` enumerate THIS machine's
    # registry — a different machine's registry than the runtime's is exactly
    # the point of stopping from here. Routing it to the runtime would stop the
    # RUNTIME's neighbours, not the viewer's.
    "stop",
    # ARCHIVE AND DELETE ARE FACTS ABOUT THIS MACHINE'S SESSION STORE, and the
    # store they write is `config_dir()/archived-sessions.json` — the very file
    # THIS terminal's sidebar and picker read. Routed to the runtime they would
    # land on the runtime's config root while the receipt promises "hidden from
    # /resume, the sidebar and search" about the screen in front of the user:
    # the wrong-machine split `/notifications` states above ("the store this
    # frontend's own sidebar paints from"), with a durable file rather than a
    # mark.
    #
    # AND THEY ARE THE TWO COMMANDS A VIEWER MUST BE ABLE TO RUN ON ITSELF.
    # `/delete` acts on the conversation the viewer is standing in, and that
    # conversation is — by construction — the one with a live owner: it holds
    # both `.session.pid` and `.execution-lease`, so the owner-side delete is
    # refused by the guard it shares with every other session ("open in a
    # running session"). Answering it HERE is what makes the remedy real: the
    # frontend answers `/delete` in the state a viewer reaches after `/stop`
    # (a cold facade whose owner has exited and released both markers) instead
    # of routing it into the stopped-facade pre-route answer, which exists for
    # commands that genuinely need the owner and used to swallow this one.
    #
    # A follower on ANOTHER HOST keeps the same property in the other
    # direction: the store and the session are this terminal's, so the delete
    # removes the directory the sidebar is listing, and the archive hides the
    # row the sidebar is painting.
    "archive",
    "unarchive",
    "delete",
    # FRONTEND-LOCAL because every verb in the family is a fact about THIS
    # device's own mesh state: which networks it holds, which members it has
    # paired with, its own relay's install state, and the identity keypair in
    # this machine's config root. `lop network` is a client of THIS device's own
    # relay (`network/cli.py`: every act asks this device's relay, and the relay
    # asks the peer), so routing the command to an authoritative runtime would
    # answer about the runtime host's networks while the receipt named this one
    # -- the wrong-machine split `/info` and `/notifications` refuse.
    #
    # AND IT MUST BE ANSWERABLE WITH NO RUNTIME AT ALL. The whole point of the
    # family is a device that cannot reach its peers (invite, join, doctor,
    # status, the incident verbs), so a classification that waited for an
    # authoritative runtime would withhold the diagnosis exactly when the user
    # needs it. Nothing here reads the model or the conversation, which is what
    # makes the local answer complete rather than partial.
    #
    # This is also what keeps it out of `serving.py::_slash_result`: every
    # registry entry NOT in this set is advertised `authoritative_session`, and
    # that advertisement fails `test_capability_surface.py` unless the runtime
    # dispatches it. A runtime-side `/network` would act on another machine's
    # mesh, which is why it is not there.
    "network",
    # The notification sound is THIS machine's: `config.yml`'s
    # `notifications.sound.*`, the custom store under `config_dir()/sounds`,
    # and the speakers a preview plays on. Routed to a runtime it would audition
    # a sound on another computer and edit another machine's selection.
    "sound",
    # The projects page and its store are THIS machine's: `config_dir()/projects`
    # is the row store, `config_dir()/sessions/` is what the page's linked
    # sessions resolve against, and the run records its runtime state reads are
    # this machine's too — the same argument `/settings` and `/delete` make
    # about config.yml and the session store. Routed to a runtime it would show
    # a viewer a page about the runtime's sessions while the receipt and the
    # composer it is typed into belong to this terminal.
    #
    # KNOWN LIMITATION, stated in the design and kept: on a remote-attached
    # session the completion check still runs in the session's OWN process (its
    # machine's store), so a follower's page reads a store its session does not
    # write. v2 is single-machine; serving the owner's project view over the
    # control protocol is a follow-up.
    "project",
    # `/temporary on|off|status` writes and reads THIS machine's
    # `config_dir()/sessions/<id>/temporary.json`, the per-session sidecar the
    # sidebar, the band and this machine's sweeper read -- the `/archive`
    # argument, one file over. Routed to the runtime it fell through to the
    # owner's generic "reads this machine's configuration" refusal (core QA
    # round 1, Q1), so the command did nothing on every attached viewer.
    "temporary",
    # The tag store is THIS machine's: `config_dir()/tags` holds the registry and
    # the per-session assignment files the sidebar's bucket map reads, exactly
    # the argument `/archive` makes about `archived-sessions.json`. Routed to the
    # runtime, a `/tag` write would land on the runtime host's config root while
    # the picker and the sidebar beside it paint this one — and `/tags on|off`
    # would persist a presentation mode governing a list this terminal draws.
    # Both commands are frontend-local for the store they share, which is also
    # what keeps them out of `serving.py::_slash_result`.
    "tag",
    "tags",
    # Memory inspection is this frontend's synced store, like /project. A
    # follower without registry identity can inspect only session/global; it
    # never guesses the remote owner's agent/team identity from a role name.
    "memory",
    # HER WHOLE FAMILY IS LOCAL, for the `/resume` and `/settings` reasons at
    # once. Opening her conversation is a transition THIS frontend performs
    # (the `/new`/`/resume` argument: the session it lands on is opened on this
    # machine, and a viewer's own conversation is not something a runtime can
    # switch), and pause/resume/status read and write THIS machine's
    # config.yml and wake index — the very files `/settings` argues about,
    # read by the engine the command steers. The desktop has its own
    # destination for the same word (`desktop_destination="aida.open"`,
    # answered by `server/routes/desktop_aida.py`), which is the shape this set
    # describes: each frontend answers `/aida` against its own root. This is
    # also what keeps it out of `serving.py::_slash_result`, exactly as the
    # `/notifications` clause above states the rule.
    "aida",
    # FRONTEND-LOCAL because `/guard` is a MODAL SCREEN this terminal draws and
    # answers (consent prompt, draft-report send/discard, the Team card), and
    # every fact on it is read from THIS machine's config root
    # (`guard.surface.org_states(config_dir())`, `GuardReports(root)`). Routed to
    # a runtime there is no screen to open, and it would describe the runtime
    # host's consent state while the badge beside the composer paints this one.
    # The BACKEND enforces consent regardless of surface; the desktop and phone
    # reach the same state through the settings API (the desktop's entry is the
    # approvals panel), so withholding the command from the phone's sheet loses
    # no capability. Also what keeps it out of `serving.py::_slash_result`: an
    # entry not in this set is advertised `authoritative_session`, which
    # `test_capability_surface.py` fails unless the runtime dispatches it.
    "guard",
}
# Bare ``/mcp`` renders the canonical server list locally, but its grant
# subcommands mutate OAuth state that lives on the authoritative runtime — the
# follower's MCP facade is a read-only snapshot with no config accessor, so
# routing the mutation (not faking it locally) is the only non-crashing,
# non-divergent answer. The dispatch splits the two shapes by argument.
#
# Aliased from the module that IMPLEMENTS these verbs rather than restated:
# two literal copies of the set is how a fourth verb ends up routed by one
# half of the dispatch and refused by the other.
_MCP_GRANT_SUBCOMMANDS = frozenset(_GRANT_SUBCOMMANDS)
#: Every verb ``/mcp`` accepts, in the order the refusal offers them. Canonical
#: HERE rather than on `OperatorApp` because both the terminal and the detached
#: runtime validate against it, and a runtime that knew a shorter list silently
#: swallowed `add`/`remove` as a server listing (round 5, U15).
MCP_SUBCOMMANDS = ("list", "add", "remove", "login", "logout", "reauth")
_IMAGE_SLASHES = {"agent", "team"}


class CommandScope(StrEnum):
    """Where one advertised slash command executes."""

    FRONTEND_LOCAL = "frontend_local"
    AUTHORITATIVE_SESSION = "authoritative_session"
    UNAVAILABLE = "unavailable"


class CostKnowledge(StrEnum):
    """How confidently the cumulative dollar amount is known."""

    UNKNOWN = "unknown"
    EXACT = "exact"
    PARTIAL = "partial"
    FLOOR = "floor"


class FrontendSpendChannelRow(BaseModel):
    """One aggregated row of the published ``spend_channels`` object.

    Money is INTEGER micro-USD, like every other money field on this wire; a
    UI formats it with its own dollar ladder rather than receiving preformatted
    text (design §5.1). ``amount_micro=None`` means the row's money could not
    be stated — it is NEVER a zero (the accumulator's own rule), and the row's
    ``knowledge`` says how to read it.

    ``label`` is the inference by-identity bucket key (``provider/model``, or
    ``other`` for the cap's remainder, or ``unattributed`` for money that is
    real but belongs to no single call). Channel rows leave it empty.
    """

    model_config = ConfigDict(extra="allow")

    channel: str
    provider: str = ""
    model: str = ""
    label: str = ""
    #: ``None`` means NO unit count was recorded (a legacy row recovered
    #: without one) — the same refusal of a fabricated zero the money fields
    #: keep, and the panel omits its units note rather than printing ``0``
    #: (QA round 1, Q6).
    units: float | None = None
    unit: str = ""
    amount_micro: int | None = None
    knowledge: CostKnowledge = CostKnowledge.UNKNOWN
    basis: list[str] = Field(default_factory=list)
    price_versions: list[str] = Field(default_factory=list)


class FrontendSpendChildren(BaseModel):
    """The subagent/forked-children contribution inside the published total.

    For PR-1 this is the children's INFERENCE ledger (the figure the band has
    always included through ``subagent_cost``/``child_costs``). Relayed channel
    records from child sessions join it in the follow-up; until then this is
    exactly the money the total contains for children, no more.
    """

    model_config = ConfigDict(extra="allow")

    total_micro: int = 0
    knowledge: CostKnowledge = CostKnowledge.UNKNOWN
    #: Wire-visible reason for a degraded ``knowledge``: a resumed parent whose
    #: earlier children's channel journals are not re-readable says so here
    #: rather than presenting an undercount as exact (review m4/Q9). ``None``
    #: (absent on the wire), never an empty string: a producer with nothing to
    #: say must not grow every frame by a key, the same shape ``asks_truncated``
    #: uses on the state model above.
    reason: str | None = None
    by_basis: dict[str, int] | None = None

    @model_serializer(mode="wrap")
    def _serialize_reason(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        payload = handler(self)
        if self.reason is None:
            payload.pop("reason", None)
        if self.by_basis is None:
            payload.pop("by_basis", None)
        return payload


class FrontendSpendBreakdownEntry(BaseModel):
    """One category of a ``breakdown`` partition (design §4.2, wire v1).

    ``amount_micro`` is the entry's STATED micro-USD sum; ``None`` (never 0)
    when nothing in it was sized, with ``unstated_records`` counting the
    records that could not be sized. ``bases`` lists the distinct basis
    spellings inside the entry; the display words for them ride the object's
    ``vocabulary`` section, so a surface prints core's words rather than
    carrying its own copy.
    """

    model_config = ConfigDict(extra="allow")

    id: str
    label: str = ""
    amount_micro: int | None = None
    knowledge: CostKnowledge = CostKnowledge.UNKNOWN
    unstated_records: int = 0
    bases: list[str] = Field(default_factory=list)


class FrontendSpendBreakdown(BaseModel):
    """The two reconcilable partitions of the published total (design §4.1).

    ``by_agent`` is parent vs subagents; ``by_source`` is per channel,
    tree-wide. Each partition's stated amounts sum to ``total_micro`` on its
    own — and a reader must never ADD the two together: they are two views of
    one total, which is exactly what makes each independently reconcilable.
    """

    model_config = ConfigDict(extra="allow")

    by_agent: list[FrontendSpendBreakdownEntry] = Field(default_factory=list)
    by_source: list[FrontendSpendBreakdownEntry] = Field(default_factory=list)


class FrontendSpendChannelWord(BaseModel):
    """The published display word for one channel id (design §5.2)."""

    model_config = ConfigDict(extra="allow")

    label: str = ""


class FrontendSpendBasisMeta(BaseModel):
    """The published words and funding class for one billing basis spelling.

    ``source_class`` is ``paygo`` | ``subscription`` | ``unknown`` — a property
    of the basis VALUE, not of a provider; a subscription-class basis is the
    only one that carries a ``note``. ``note`` is omitted entirely when there
    is nothing to explain (the ``children.reason`` precedent above), so a
    pay-as-you-go session's frames carry no subscription prose.
    """

    model_config = ConfigDict(extra="allow")

    label: str = ""
    source_class: str = "unknown"
    marker: str = ""
    note: str | None = None

    @model_serializer(mode="wrap")
    def _serialize_note(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        payload = handler(self)
        if self.note is None:
            payload.pop("note", None)
        return payload


class FrontendSpendVocabulary(BaseModel):
    """The display vocabulary for the ids and bases this object carries.

    Derived per object (only values present), so the section stays small and
    its absence on an old producer is clean: a surface reads a word here first
    and falls back to its legacy maps only when the whole section is absent.
    A new channel or basis therefore renders from this section with zero UI
    edits.
    """

    model_config = ConfigDict(extra="allow")

    channels: dict[str, FrontendSpendChannelWord] = Field(default_factory=dict)
    bases: dict[str, FrontendSpendBasisMeta] = Field(default_factory=dict)


class FrontendToolSpend(BaseModel):
    """Tree-wide non-inference subtotal, already included in total_micro."""

    amount_micro: int | None
    knowledge: CostKnowledge


class FrontendSpendChannels(BaseModel):
    """The session's published per-channel spend (``spend_channels``).

    ONE object every surface renders, so surfaces cannot disagree: the TUI
    band, ``/session``, the phone and the Electron strip all read
    ``total_micro``/``knowledge``/``rows`` from here instead of summing
    locally (design §5.1). ``total_micro`` is the grand total across the
    session's own inference, its channel records and its children. It is
    ``None``-free by construction: absence of the whole object is the "this
    build does not publish it" state an old UI renders legacy-style.
    """

    model_config = ConfigDict(extra="allow")

    version: int = 1
    #: False for a session whose journal carries no channel ``start`` marker —
    #: a pre-feature conversation. Its totals are inference-only and every
    #: surface must say "channels not tracked" rather than implying $0 of
    #: channel spend (no fabricated zeros).
    tracked: bool = False
    total_micro: int = 0
    knowledge: CostKnowledge = CostKnowledge.UNKNOWN
    #: Money per billing basis: ``billed``/``subscription_api_equivalent``/
    #: ``estimated`` are micro-USD SUMS, ``not_tracked_micro`` is the money
    #: whose basis is not tracked yet (this session's own inference plus the
    #: children bundle), and ``not_tracked_calls`` is a COUNT of rows whose
    #: amount could not be stated at all. The three money buckets plus
    #: ``not_tracked_micro`` equal ``total_micro`` — the buckets reconcile
    #: rather than describing a subset (design round 1, D1). Subscription
    #: dollars stay in their own bucket — never added into ``billed``.
    #: ``not_tracked_micro`` is ADDITIVE on the v1 wire: an old producer omits
    #: it and a reader treats absence as 0 (UI round-2 request: the backend
    #: publishes the amount so no UI ever re-sums inference rows for it).
    by_basis: dict[str, int] = Field(default_factory=dict)
    # A sparse money-only partition; absent on frames from older writers.
    by_funding: dict[str, int] | None = None
    tools: FrontendToolSpend | None = None
    rows: list[FrontendSpendChannelRow] = Field(default_factory=list)
    children: FrontendSpendChildren = Field(default_factory=FrontendSpendChildren)
    #: ADDITIVE sections (design §4/§5): the two reconcilable partitions of
    #: ``total_micro`` and the display words for the ids and bases above. Both
    #: are omitted from the wire when unset — absence is exactly what an old
    #: producer looks like — so an unset section costs no bytes and needs no
    #: sentinel (the ``children.reason`` precedent).
    breakdown: FrontendSpendBreakdown | None = None
    vocabulary: FrontendSpendVocabulary | None = None
    #: ADDITIVE on the v1 wire, and present ONLY when the session knows of
    #: voice records that exist (in analytics) but are not in the fold — the
    #: §4.2 return-path fallback: ``{"voice": "pending_owner_append",
    #: "calls": N, "reason": "..."}``. Their money is NOT in ``total_micro``
    #: (the same total shows everywhere); this key is how a surface says why.
    #: Absent for every other session, so the golden fixture and every legacy
    #: reader keep the exact key set they always had.
    pending: dict[str, Any] | None = None

    #: ONE wrap serializer for the optional keys: pydantic allows one
    #: ``model_serializer`` per model, and the merge-time rule these keys
    #: share is the same — an unset key is POPPED, never emitted as null.
    @model_serializer(mode="wrap")
    def _serialize_optional_sections(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        payload = handler(self)
        for key in ("breakdown", "vocabulary", "pending", "by_funding", "tools"):
            if payload.get(key) is None:
                payload.pop(key, None)
        return payload


class SlashCapability(BaseModel):
    model_config = ConfigDict(extra="allow")

    command: str
    scope: CommandScope
    operation: str | None = None
    reason: str | None = None
    supports_images: bool = False


class SlashResult(BaseModel):
    """The typed outcome of one slash command run on the authoritative runtime.

    The v5 replacement for the synthetic ``ran /…`` receipt: the runtime runs a
    shared slash command and returns WHAT happened as data, so the terminal
    that asked renders it locally instead of the answer painting in another
    process's transcript. Every product-facing string is produced by the
    standard handlers, so a follower's ``/goal``, ``/rename``, ``/mcp login``
    or ``/context`` says exactly what a local session would — there is no
    attach-specific vocabulary anywhere in the fields.

    ``kind`` is one of ``notice`` (the invoker prints ``text`` through the
    normal notice path), ``block`` (``data`` is a renderable payload the
    follower builds its standard block from), or ``noop`` (nothing to print —
    e.g. a picker the invoker opens itself).
    """

    model_config = ConfigDict(extra="allow")

    kind: str = "notice"
    text: str = ""
    style: str = "info"
    data: dict[str, Any] = Field(default_factory=dict)


class TodoItemState(BaseModel):
    model_config = ConfigDict(extra="allow")

    text: str
    status: str = "pending"
    reason: str | None = None


class TodoPhaseState(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = "Todos"
    items: list[TodoItemState] = Field(default_factory=list)


class WakeState(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    message: str
    next_due_at: int
    created_at: int = 0
    every_ms: int | None = None
    remaining: int | None = None


class MonitorState(BaseModel):
    """One armed monitor as the wire carries it (design §12, “Session
    frontend state”): the spec's identity plus the row's health counters, the
    same field set the derived index row carries (§10.2).

    ``extra="allow"`` matches :class:`WakeState`: a viewer that predates a
    field still parses a newer row, and a consumer that knows the whole spec
    (``arguments``, ``ignore``, …) reads it from the same payload without a
    second model.
    """

    model_config = ConfigDict(extra="allow")

    id: str
    name: str
    tool: str = ""
    every_ms: int | None = None
    until_at: int | None = None
    description: str = ""
    next_due_at: int | None = None
    last_check_at: int = 0
    checks: int = 0
    deliveries: int = 0
    consecutive_failures: int = 0
    disabled: bool = False
    disabled_reason: str = ""
    # The two fields the health surfaces derive from (§D6): an unavailable
    # episode's start, and the last failure text. Carried on the wire so a
    # viewer never has to open the counters file to explain a stalled watch.
    unavailable_since: int = 0
    last_error: str = ""


class McpServerState(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    status: str
    error: str | None = None
    tool_count: int | None = None


class SettingsResultState(BaseModel):
    """The landed outcome of ONE identified settings switch (model/effort/fast).

    WHY IT EXISTS. A switch frame sent with ``defer_ok`` is ALWAYS answered
    ``queued`` before it lands: the runtime's control lane acks before the
    switch body runs, idle or busy (``server._run_deferrable_switch``), so the
    reply can never carry the outcome. This field is where the
    outcome goes instead, on the ordinary state push, so every viewer (desktop,
    TUI, phone) learns the same result whether or not the socket that asked is
    still open.

    Written ONLY for a switch that carried a ``request_id``: an unidentified
    switch is answered by its own reply as it always was, and a field naming no
    request would give a client nothing to correlate. Last writer wins — a
    client matches ``request_id`` against the one it sent and ignores the rest.

    ``code`` is a stable machine token (``applied``, or the refusal's class such
    as ``model_unknown``/``invalid``) for a client to localise; ``message`` is
    the owner's English sentence, kept for logs and for clients without a
    translation of ``code``.
    """

    model_config = ConfigDict(extra="allow")

    request_id: str
    ok: bool
    code: str = ""
    message: str = ""


class PendingGateState(BaseModel):
    model_config = ConfigDict(extra="allow")

    request_id: str
    kind: str
    title: str
    detail: str = ""
    options: list[dict[str, Any]] = Field(default_factory=list)
    secret: bool = False
    question_index: int = 0
    question_total: int = 1
    #: The conversation's name, for a surface that renders this card as a
    #: NOTIFICATION rather than in the session it belongs to. A desktop banner
    #: saying only "Waiting for approval" cannot be triaged: with several
    #: sessions open the user cannot tell which run is being held hostage
    #: without opening each one (design round 1, D3).
    #:
    #: EMPTY when ``display.notification_session_name`` is off, and the
    #: emptiness is decided in the BACKEND for the same reason every other
    #: notification fact is: only the backend can read that setting, and a
    #: renderer re-deriving the privacy rule is a renderer that can get it
    #: wrong in a signed binary the user updates on their own schedule.
    #:
    #: ADDITIVE AND DEFAULTED, in both skew directions. An old viewer reading a
    #: new payload ignores a key it does not know; a new viewer reading an old
    #: payload gets ``""`` and falls back to the anonymous card it already
    #: renders. Gates deliberately keep travelling on THIS path rather than
    #: gaining a ``notification`` frame of their own — a second channel for a
    #: card the app already receives is how one question becomes two banners.
    session_name: str = ""
    #: The approval rule in force and its provenance, for a viewer that shows
    #: the policy beside the pending question. Defaulted for the same skew
    #: reason as ``session_name``: an old payload has neither key and must read
    #: as "not stated", never as a mode the runtime did not stamp. See
    #: ``mobile.types.PendingRequest`` for the vocabulary.
    approval_mode: str = ""
    approval_provenance: str = ""
    #: The machine default the mode outranks; ``""`` when not stated. See
    #: ``mobile.types.PendingRequest`` for why it is not derivable.
    approval_global_mode: str = ""
    #: Team Bridge flags (``mobile.types.PendingRequest``): a latched card is
    #: person-only on every client path.
    taint_raised: bool = False
    bridge_latched: bool = False
    #: Canonical gate descriptors from ``harness.approval.GATE_SPECS``.
    #: ``person_only`` carries the gate's inherent policy (not the session's
    #: Team Bridge latch) so clients can distinguish natively person-only gates
    #: from ordinary tools temporarily latched by Team Bridge content.
    person_only: bool = False
    plain_text_detail: bool = False
    detail_review_required: bool = False
    #: Exact Team Bridge notice line when ``bridge_latched=True``; the legacy
    #: S-46 prefix also remains on ``detail`` for older clients.
    bridge_notice: str = ""
    #: Host-bound proposal ids this approval gate decides (never model input).
    #: ``None`` unless non-empty; ``stamp_gate_payload`` fills the default so
    #: no-op refreshes compare equal against ``model_dump(mode="json")``.
    profile_proposal_ids: list[str] | None = None


class PendingAskState(BaseModel):
    """One queued ask on the wire (design ``docs/design/ask-nonblocking.md`` §4).

    The FROZEN contract, shared by the frontend state, the mobile projection and
    the aggregate index — one shape, three readers, so a surface cannot be told
    about an ask in words only it understands.

    ``questions`` stays a list of DICTS rather than a nested model on purpose:
    the log stores plain dicts (``asks/store.py`` is stdlib-only) and the wire
    deliberately carries the FULL question — options, ``multi``, ``secret``,
    ``persist``, ``recommended`` — because a surface that can only see an id
    cannot draw a picker and would have to re-derive the ask from the model's
    tool call. ``extra="allow"`` matches the sibling gate model: a newer writer
    adding a key must not be a validation error on an older reader.

    ``answers`` holds SECRET ANSWERS AS KEYS ONLY (``[<key>]``): the value never
    leaves the session's memory store, so it can never ride this field.
    """

    model_config = ConfigDict(extra="allow")

    ask_id: str
    created_at: int = 0
    expires_at: int = 0
    timeout_s: int = 0
    urgent: bool = False
    status: str = "open"
    delivered: bool = False
    questions: list[dict[str, Any]] = Field(default_factory=list)
    answers: dict[str, list[str]] | None = None
    answered_by: dict[str, Any] | None = None
    answered_at: int | None = None
    #: REFS to the images attached to the answer, ``{question_id: [{"attachment":
    #: digest, "mime_type", "bytes"}]}`` -- never bytes (the log is one-line
    #: appends and this row rides every frame). ``None`` for every ask that never
    #: carried one. That is the SAME convention as ``answers``/``answered_by``/
    #: ``answered_at`` just above: this model serialises its ``None`` fields, so a
    #: text-only row on the attach snapshot/delta carries ``"attachments": null``
    #: (an added key, NOT a byte-identical row -- the ``pending_row`` projection and
    #: the phone's ``PendingAskWire`` DO omit it when there is none). It is harmless
    #: to a reader built before the field: the UI row type is open-ended and an
    #: unknown key is ignored (``extra="allow"``).
    attachments: dict[str, list[dict[str, Any]]] | None = None
    #: THE ASK CARD'S CONTEXT LINE (SA-D7, design §15): how many operator messages
    #: were admitted after this ask was raised, and when the latest one was (ms).
    #: The pair the card renders as "3 messages from you since this was asked (last
    #: 19:36)", carried on the ROW because the desktop reads rows, not sessions.
    #:
    #: ``None`` means the writing runtime COULD NOT COUNT IT — an older runtime, an
    #: ask older than its retained window, or a session that has admitted no
    #: operator message — and every surface renders no line at all for it. That is
    #: why these are nullable rather than defaulted to zero: a zero is a fact (the
    #: ask is newer than every message), and absence must not be spelled as one.
    #: The same added-key trade-off as ``attachments`` above: this model serialises
    #: its ``None`` fields, so a snapshot carries ``null`` here where
    #: ``pending_row`` and the phone's ``PendingAskWire`` simply omit the key.
    user_messages_since: int | None = None
    last_user_message_at: int | None = None
    #: THE DISMISSAL'S OWN PAIR (SA-D8, design §17): when the ask was put away and
    #: the operator's reason for it. ``None`` for every status but ``dismissed``,
    #: and for a dismissal written by a build before the keys existed — which is
    #: also the row the surfaces hide, so absence never reads as a reason.
    #:
    #: DOCUMENTATION PLUS TYPING rather than validation (``extra="allow"`` above),
    #: but not optional bookkeeping: the phone's projection filters a row against
    #: its own field list before the client ever sees it, and the two models are
    #: the same frozen shape, so a key missing heading here is a key the phone
    #: would have to grow a second vocabulary for.
    dismissed_at: int | None = None
    dismissed_reason: str | None = None


class _FrozenSequence(tuple[Any, ...]):
    """Tuple-backed sequence with list-compatible equality and wire shape."""

    __slots__ = ()

    def __new__(cls, values: Iterable[Any]) -> "_FrozenSequence":
        return tuple.__new__(cls, tuple(values))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Sequence):
            return tuple(self) == tuple(other)
        return False

    def __hash__(self) -> int:
        return tuple.__hash__(self)

    def __copy__(self) -> "_FrozenSequence":
        return self

    def __deepcopy__(self, _memo: dict[int, Any]) -> "_FrozenSequence":
        return self

    def __reduce__(self) -> tuple[type["_FrozenSequence"], tuple[tuple[Any, ...]]]:
        return type(self), (tuple(self),)


class _FrozenMapping(tuple[tuple[str, Any], ...]):
    """Tuple-of-pairs mapping with no writable or rebindable backing storage."""

    __slots__ = ()

    def __new__(cls, values: Mapping[str, Any] | Iterable[tuple[str, Any]]) -> "_FrozenMapping":
        items = values.items() if isinstance(values, Mapping) else values
        return tuple.__new__(cls, tuple(items))

    def __getitem__(self, key: str) -> Any:  # type: ignore[override]
        for candidate, value in tuple.__iter__(self):
            if candidate == key:
                return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:  # type: ignore[override]
        return (key for key, _value in tuple.__iter__(self))

    def __len__(self) -> int:
        return tuple.__len__(self)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def keys(self) -> Iterator[str]:
        return self.__iter__()

    def values(self) -> Iterator[Any]:
        return (value for _key, value in tuple.__iter__(self))

    def items(self) -> Iterator[tuple[str, Any]]:
        return tuple.__iter__(self)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _FrozenMapping):
            return tuple(tuple.__iter__(self)) == tuple(tuple.__iter__(other))
        if isinstance(other, Mapping):
            return dict(self.items()) == {key: other[key] for key in other}
        return False

    def __hash__(self) -> int:
        return tuple.__hash__(self)

    def __copy__(self) -> "_FrozenMapping":
        return self

    def __deepcopy__(self, _memo: dict[int, Any]) -> "_FrozenMapping":
        return self

    def __reduce__(self) -> tuple[type["_FrozenMapping"], tuple[tuple[tuple[str, Any], ...]]]:
        return type(self), (tuple(tuple.__iter__(self)),)


# Virtual registration keeps the runtime mapping contract without inheriting a
# second, incompatible Collection generic beside tuple's pair iteration.
Mapping.register(_FrozenMapping)  # type: ignore[attr-defined]

#: Singletons for the EMPTY frozen containers. ``_freeze_value`` runs over
#: every job row of every restored/warm state, and a fresh empty
#: ``_FrozenSequence``/``_FrozenMapping`` per absent list/dict field is a
#: collector-visible object per row: measured 2-3 per frozen job (empty
#: trajectory, attempt_aliases, cost_components, launch_prompts). Both types
#: are immutable, so one shared instance per kind is exact.
_EMPTY_FROZEN_SEQUENCE: Final[_FrozenSequence] = _FrozenSequence(())
_EMPTY_FROZEN_MAPPING: Final[_FrozenMapping] = _FrozenMapping(())


# Fast-path exact-type sets for recursive freezing/thawing/detaching. Checking
# `type(v) in ...` avoids expensive `abc.__subclasscheck__` walks on every
# primitive/dict/list inside busy 200-job / 5,000-row attach frames.
_ATOMIC_FREEZE_TYPES: Final[frozenset[type[Any]]] = frozenset({str, int, float, bool, bytes})
_LIVE_ROW_COST_ENCODER = json.JSONEncoder(default=str).encode
_ASCII_JSON_ESCAPE_RE = re.compile(r'[\x00-\x1f\x7f"\\]')


def _freeze_value(value: Any) -> Any:
    value_type = type(value)
    if value is None or value_type in _ATOMIC_FREEZE_TYPES:
        return value
    if (
        value_type is _FrozenSequence
        or value_type is _FrozenMapping
        or value_type is _FrozenUsage
        or value_type is _FrozenFrontendUsage
    ):
        return value
    if value_type is dict:
        if not value:
            return _EMPTY_FROZEN_MAPPING
        if all(type(key) is str for key in value):
            return tuple.__new__(
                _FrozenMapping, tuple((key, _freeze_value(item)) for key, item in value.items())
            )
        return _FrozenMapping({str(key): _freeze_value(item) for key, item in value.items()})
    if value_type is list:
        if not value:
            return _EMPTY_FROZEN_SEQUENCE
        return tuple.__new__(_FrozenSequence, tuple(_freeze_value(item) for item in value))
    if value_type is tuple:
        return tuple(_freeze_value(item) for item in value)
    if value_type is FrontendUsage:
        return _freeze_frontend_usage(value)
    if value_type is Usage:
        return _freeze_usage(value)
    if isinstance(value, (str, int, float, bool, bytes)):
        return value
    if isinstance(value, (_FrozenSequence, _FrozenMapping)):
        return value
    if isinstance(value, FrontendUsage):
        return _freeze_frontend_usage(value)
    if isinstance(value, Usage):
        return _freeze_usage(value)
    if isinstance(value, BaseModel):
        # Unknown future job extras have no stable attribute contract. Preserve
        # all their data as a recursively immutable mapping rather than sharing
        # a mutable model the older follower cannot know how to freeze safely.
        return _freeze_value(value.model_dump(mode="python"))
    if isinstance(value, MutableMapping):
        return _FrozenMapping({str(key): _freeze_value(item) for key, item in value.items()})
    if isinstance(value, bytearray):
        # bytearray is the remaining built-in mutable container accepted by an
        # unconstrained extra; bytes preserves its Pydantic JSON string shape.
        return bytes(value)
    if isinstance(value, memoryview):
        return bytes(value)
    if isinstance(value, (MutableSequence, deque)):
        return _FrozenSequence(_freeze_value(item) for item in value)
    if isinstance(value, MutableSet):
        # ``frozenset`` preserves set equality/membership and Pydantic's JSON
        # serializer emits the same array shape as a mutable set. Nested values
        # are frozen first so a hashable mutable wrapper cannot retain an alias.
        return frozenset(_freeze_value(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, frozenset):
        return frozenset(_freeze_value(item) for item in value)
    # Closed boundary: Pydantic is the wire serializer, so anything beyond the
    # known fast paths is admitted only if that serializer can reduce it to JSON
    # values. Dataclasses/namedtuples become mappings/lists; datetime/path/enums
    # become scalars. Arbitrary __dict__/slots objects are rejected rather than
    # shared into canonical state with an unknowable mutation surface.
    try:
        serialized = to_jsonable_python(value)
    except PydanticSerializationError as exc:
        raise TypeError(
            f"unsupported canonical frontend value: {type(value).__qualname__}"
        ) from exc
    if serialized is value:
        raise TypeError(f"unsupported canonical frontend value: {type(value).__qualname__}")
    return _freeze_value(serialized)


def _freeze_detached_value(value: Any) -> Any:
    """Like :func:`_freeze_value`, but always clones owning Pydantic usage shells.

    Kept separate from :func:`_freeze_value` so the module-global 1-arg
    ``_freeze_value`` / ``_freeze_usage`` contracts (and their test spies) stay
    unchanged.
    """
    value_type = type(value)
    if (
        value is None
        or value_type in _ATOMIC_FREEZE_TYPES
        or value_type is _FrozenSequence
        or value_type is _FrozenMapping
    ):
        return value
    if value_type is _FrozenUsage:
        return _clone_frozen_usage(value, _FrozenUsage, detach=True, preserve_private=True)
    if value_type is _FrozenFrontendUsage:
        return _clone_frozen_usage(value, _FrozenFrontendUsage, detach=True, preserve_private=True)
    if value_type is dict:
        if not value:
            return _EMPTY_FROZEN_MAPPING
        if all(type(key) is str for key in value):
            return tuple.__new__(
                _FrozenMapping,
                tuple((key, _freeze_detached_value(item)) for key, item in value.items()),
            )
        return _FrozenMapping(
            {str(key): _freeze_detached_value(item) for key, item in value.items()}
        )
    if value_type is list:
        if not value:
            return _EMPTY_FROZEN_SEQUENCE
        return tuple.__new__(_FrozenSequence, tuple(_freeze_detached_value(item) for item in value))
    if value_type is tuple:
        return tuple(_freeze_detached_value(item) for item in value)
    if value_type is FrontendUsage:
        return _freeze_detached_frontend_usage(value)
    if value_type is Usage:
        return _freeze_detached_usage(value)
    if isinstance(value, (str, int, float, bool, bytes)):
        return value
    if isinstance(value, (_FrozenSequence, _FrozenMapping)):
        return value
    if isinstance(value, FrontendUsage):
        return _freeze_detached_frontend_usage(value)
    if isinstance(value, Usage):
        return _freeze_detached_usage(value)
    if isinstance(value, BaseModel):
        return _freeze_detached_value(value.model_dump(mode="python"))
    if isinstance(value, MutableMapping):
        return _FrozenMapping(
            {str(key): _freeze_detached_value(item) for key, item in value.items()}
        )
    if isinstance(value, bytearray):
        return bytes(value)
    if isinstance(value, memoryview):
        return bytes(value)
    if isinstance(value, (MutableSequence, deque)):
        return _FrozenSequence(_freeze_detached_value(item) for item in value)
    if isinstance(value, MutableSet):
        return frozenset(_freeze_detached_value(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze_detached_value(item) for item in value)
    if isinstance(value, frozenset):
        return frozenset(_freeze_detached_value(item) for item in value)
    return _freeze_value(value)


def _is_frozen_value(value: Any) -> bool:
    if isinstance(value, (_FrozenSequence, _FrozenMapping, _FrozenUsage, _FrozenFrontendUsage)):
        return True
    if isinstance(value, (str, int, float, bool, bytes, type(None), frozenset)):
        return True
    if isinstance(value, tuple):
        return all(_is_frozen_value(item) for item in value)
    return False


def _trajectory_row_seq(row: Any) -> int | None:
    """One retained row's append stamp, or ``None`` when it carries none.

    ``_FrozenMapping`` rows read like a mapping here, so the same call serves the
    raw rows coming off a job and the frozen rows already in canonical state.
    """
    if not isinstance(row, Mapping):
        return None
    value = row.get(_TRAJECTORY_SEQ_KEY)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _last_trajectory_seq(rows: Any) -> int | None:
    """One retained window's newest relay stamp, or ``None`` when it has none.

    REDUNDANT WITH THE LENGTH FOR ANYTHING A RELEASED ROW PROJECTS, and kept
    anyway as the defensive half of the pair (review round 2, R2). An earlier
    revision of this docstring justified it with the at-cap rotation — an append
    that evicts the front, leaving ``len()`` unmoved — which is :func:`_capped_overlap_tail`'s
    problem, not this one: :func:`_released_row` sheds the window entirely and
    keeps only ``trajectory_length``, a value that is invariant under
    append-plus-evict by construction. So the element moves the mark on that
    rotation, the memo rebuilds, and the rebuild is value-equal, so ``mutate``
    discards it and installs the old row: no observable cost and no observable
    benefit. It stays because a future projection of the window would need it
    and because ``len()`` alone cannot, on its own, distinguish a rotation from
    a no-op. O(1): a length and one index.
    """
    try:
        return _trajectory_row_seq(rows[-1]) if len(rows) else None
    except Exception:  # noqa: BLE001 — an unindexable window is "no stamp"
        return None


def _plan_shape(node: Any) -> tuple[bool, int] | None:
    """The SHAPE of a child's plan, cheaply, for ``_ReleasedRows._fingerprint``.

    ``todos`` is stamped onto the row by :func:`_with_lineage` out of
    ``TODO_STORE``, not read off the node, so no node field covers it. The phase
    count is what THIS keys; the contents are left to the row, because dumping
    every phase per tick is the cost the memo exists to remove — and the
    consequence is that a same-count edit to a plan does not move the mark
    (review round 3, T1).
    """
    if node is None:
        return None
    session_id = getattr(node, "session_id", None)
    if not session_id:
        return None
    try:
        from local_operator.tools.builtin import TODO_STORE

        return (bool(getattr(node, "live", False)), len(TODO_STORE.get(session_id) or ()))
    except Exception:  # noqa: BLE001 — an unreadable store is "no plan"
        return None


def _todos_fingerprint(
    session_id: str | None, live: bool, *, todo_store: Mapping[str, Any] | None = None
) -> Any:
    """Exact cheap fingerprint of ``TODO_STORE[session_id]`` without Pydantic.

    Matches :func:`_with_lineage`'s ``has_plan`` rule (``None`` when no plan,
    ``()`` for an empty live/registered plan, tuple of phase/item values
    otherwise) so unchanged live and comms-only rows keep frozen identity
    across 50 ms roster ticks while any in-place todo mutation invalidates.
    """
    if not session_id:
        return None
    if todo_store is None:
        try:
            from local_operator.tools.builtin import TODO_STORE

            todo_store = TODO_STORE
        except Exception:  # noqa: BLE001 — an unreadable store is "no plan"
            return () if live else None
    raw = todo_store.get(session_id)
    if raw is None:
        return () if live else None
    if not raw:
        return ()
    parts: list[Any] = []
    for entry in raw:
        if isinstance(entry, dict) and "items" in entry:
            items = tuple(
                (
                    tuple(
                        (
                            k,
                            v if type(v) in _IMMUTABLE_JOB_SCALARS else _freeze_value(v),
                        )
                        for k, v in sorted(item.items())
                    )
                    if isinstance(item, dict)
                    else item
                )
                for item in (entry.get("items") or ())
            )
            extras = tuple(
                (k, v if type(v) in _IMMUTABLE_JOB_SCALARS else _freeze_value(v))
                for k, v in sorted(entry.items())
                if k not in {"name", "items"}
            )
            parts.append((entry.get("name"), items, extras))
        elif isinstance(entry, dict):
            parts.append(
                tuple(
                    (k, v if type(v) in _IMMUTABLE_JOB_SCALARS else _freeze_value(v))
                    for k, v in sorted(entry.items())
                )
            )
        else:
            parts.append(entry)
    return tuple(parts)


def _lineage_fingerprint(
    job_id: str,
    job_launch_message_id: str,
    comms: Any,
    *,
    job_for_facts: Any,
    todo_store: Mapping[str, Any] | None = None,
) -> tuple[Any, ...] | None:
    """Structural fingerprint of every field :func:`_with_lineage` stamps.

    Returns ``None`` when ``comms`` has no node for ``job_id`` (in which case
    ``_with_lineage`` returns the job unchanged).
    """
    try:
        node = comms.node(job_id)
    except Exception:  # noqa: BLE001
        node = None
    if node is None:
        return None
    session_id = getattr(node, "session_id", None)
    session_dir = getattr(node, "session_dir", None)
    live = bool(getattr(node, "live", False))
    facts_of = getattr(comms, "composer_facts", None)
    facts: dict[str, Any] = {}
    if callable(facts_of):
        try:
            facts = dict(
                cast(Callable[..., dict[str, Any]], facts_of)(job_id, job=job_for_facts) or {}
            )
        except Exception:  # noqa: BLE001
            facts = {}
    raw_prompts = getattr(node, "launch_prompts", None)
    prompts_fp: tuple[tuple[Any, Any], ...] | None
    if isinstance(raw_prompts, Mapping):
        prompts_fp = tuple(
            (k, v if type(v) in _IMMUTABLE_JOB_SCALARS else _freeze_value(v))
            for k, v in raw_prompts.items()
        )
    else:
        prompts_fp = None
    return (
        getattr(node, "parent_job_id", None),
        session_id,
        str(session_dir) if session_dir is not None else None,
        bool(facts.get("streaming", False)),
        int(facts.get("queued_steers", 0) or 0),
        bool(facts.get("input_ready", False)),
        bool(facts.get("paused", False)),
        str(getattr(node, "launch_message_id", "") or job_launch_message_id or ""),
        prompts_fp,
        tuple(getattr(node, "attempt_aliases", ()) or ()),
        _todos_fingerprint(session_id, live, todo_store=todo_store),
    )


def _freeze_row(row: Any) -> Any:
    """Freeze ONE retained trajectory row into canonical immutable containers.

    Mirrors ``JobState.from_job``'s materialisation — a model row is dumped to
    JSON first — minus that method's ``deepcopy`` of a dict row:
    :func:`_freeze_value` rebuilds every mutable container it meets and passes
    through only immutables, so copying a row first is work whose result is
    immediately copied again and dropped. That copy is also what made a roster
    tick cost O(retained rows) instead of the delta.
    """
    if hasattr(row, "model_dump"):
        row = row.model_dump(mode="json")
    return _freeze_value(row)


def _is_retained_row(event: Any) -> bool:
    """Whether ``event`` is a row canonical state may hold.

    THE one definition of what a retained row IS. :func:`_retained_row` materialises
    exactly what this accepts, and BOTH readers (``JobState.from_job`` and the
    retained-window memo) decide through these two functions rather than restating
    the test: a second spelling would drift, and the drift lands in canonical state,
    where ``FrontendUpdate(job_trajectory_appends=...)`` rejects a non-dict and the
    ``ValidationError`` escapes ``refresh_jobs`` -- and, on the roster path, the
    pump's bare ``call_later`` callback.
    """
    return hasattr(event, "model_dump") or isinstance(event, dict)


def _retained_row(event: Any) -> Any | None:
    """``event`` as a row ready for canonical state, or ``None`` when it is not one."""
    if not _is_retained_row(event):
        return None
    if hasattr(event, "model_dump"):
        return event.model_dump(mode="json")
    return copy.deepcopy(event)


def _row_items(rows: list[Any]) -> list[Any]:
    """``rows`` ITSELF when every item is a row, else only the items that are rows.

    WHY. The memo's fast path freezes what a ``list`` holds, while
    ``JobState.from_job`` keeps only rows -- so a list carrying anything else was
    served by the memo as a row the one-off reader drops, and canonical state then
    handed the appends writer a non-dict for it. The merge-base answered 0 rows
    quietly for that shape; a window that differs from what a plain rebuild would
    hold is the one thing a memo may never produce, in either direction.

    COST. An all-rows list comes back BY IDENTITY, so nothing is rebuilt and the
    scan is one ``hasattr``/``isinstance`` per item with no copy -- and it is only
    reached on a tick that was going to freeze anyway, because the O(1) memo HIT
    returns before this. A tick whose window did not move never runs it.
    """
    for item in rows:
        if not _is_retained_row(item):
            return [row for row in (_retained_row(item) for item in rows) if row is not None]
    return rows


def _freeze_rows(rows: Iterable[Any]) -> _FrozenSequence:
    return _FrozenSequence(_freeze_row(row) for row in rows)


def _wire_value(value: Any) -> Any:
    """Return ordinary JSON containers at the serialization boundary only."""
    value_type = type(value)
    if value is None or value_type in _ATOMIC_FREEZE_TYPES:
        return value
    if value_type is _FrozenSequence:
        return [_wire_value(item) for item in value]
    if value_type is _FrozenMapping:
        return {key: _wire_value(item) for key, item in tuple.__iter__(value)}
    if value_type is tuple:
        return [_wire_value(item) for item in value]
    if isinstance(value, _FrozenSequence):
        return [_wire_value(item) for item in value]
    if isinstance(value, _FrozenMapping):
        return {key: _wire_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_wire_value(item) for item in value]
    if isinstance(value, frozenset):
        return [_wire_value(item) for item in value]
    if isinstance(value, BaseModel):
        return _thaw_model(value)
    return value


def _job_summary(job: "JobState", *, fold_usage: bool = False) -> dict[str, Any]:
    """Serialize one roster row without visiting its retained trajectory.

    ``fold_usage`` is the MUTATE summary only: it leaves ``usage`` and
    ``descendant_usage`` as the frozen model values while every other field is
    wired, lets :func:`_fold_job_usage_in_place` fold their receipt lists on
    the model side, and only then serializes the (one or two bucket) result.
    The old order serialized every receipt to JSON and re-validated it back
    into ``Usage`` just to fold — ~10 ms of the mutate reducer on a 6-child
    tick with 320 receipts each. The follower's carried-row rebuild keeps the
    canonical unfurled row body, which is a state input rather than a frame.
    """
    values: dict[str, Any] = {}
    for name, value in job.__dict__.items():
        if name in {"trajectory", "todos"}:
            continue
        if fold_usage and name in {"usage", "descendant_usage"}:
            values[name] = value
        else:
            values[name] = _wire_value(value)
    values.update({name: _wire_value(value) for name, value in (job.model_extra or {}).items()})
    if fold_usage:
        _fold_job_usage_in_place(values)
        for name in ("usage", "descendant_usage"):
            if name in values:
                values[name] = _wire_value(values[name])
    return to_jsonable_python(values)


def _bound_launch_prompts_across_jobs(jobs: list[Any]) -> None:
    """Spend one frame's collapsed-attempt text budget across the roster.

    See :data:`JOB_LAUNCH_PROMPTS_FRAME_BUDGET_CHARS`. Rows are served in roster
    order until the budget is gone, then later rows keep every KEY and replace
    its text with :data:`LAUNCH_PROMPT_ELIDED_PLACEHOLDER`.

    Keeping the keys is load-bearing, not tidiness. Emptying the map was the
    round-1 MAJOR: reconciliation matches a durable row BY KEY, so a starved
    row's collapsed attempts fell back to plain user rows carrying the full
    preamble — the very duplicate this change exists to remove. The CURRENT
    launch survived either way, because the view re-derives it from the job's
    own ``prompt``, which is exactly why the original reasoning looked sound and
    the defect only appeared on a resumed child.

    A whole row's map is elided rather than part of it: a half-served map would
    reconcile some of a child's collapsed attempts and leak the others' preamble,
    which reads as a bug rather than as a bounded preview.
    """
    spent = 0
    # Degradation is MONOTONIC: once the budget cannot afford a row's full text,
    # no later row gets full text either. Deciding each row independently let a
    # cheap row after an expensive one pass at tier 1 while its predecessors
    # were elided, so two children with the same history rendered differently
    # depending on roster position — and, because a tier-3 row frees no budget,
    # a starved row could be followed by an unstarved one. Order-independence
    # matters more than squeezing the last row in.
    degraded = False
    for job in jobs:
        if not isinstance(job, dict):
            continue
        prompts = job.get("launch_prompts")
        if not isinstance(prompts, dict) or not prompts:
            continue
        # Re-bounded HERE as well as in ``_with_lineage``. A ``JobState`` can be
        # built directly — a restored reader row, a test, a runtime that never
        # went through the comms path — so the wire boundary cannot assume the
        # construction-time bound ran. Cheap: the common row has no entries.
        prompts = _wire_launch_prompts(prompts)
        if not prompts:
            job["launch_prompts"] = {}
            continue
        job["launch_prompts"] = prompts
        cost = sum(len(str(key)) + len(str(value)) for key, value in prompts.items())
        if not degraded and spent + cost <= JOB_LAUNCH_PROMPTS_FRAME_BUDGET_CHARS:
            spent += cost
            continue
        degraded = True
        # Tier 2: keep the KEYS, elide the text. This is what preserves
        # reconciliation for collapsed attempts (the round-1 MAJOR), and it is
        # ~49 bytes an entry rather than ~249.
        elided = dict.fromkeys(prompts, LAUNCH_PROMPT_ELIDED_PLACEHOLDER)
        elided_cost = sum(len(str(key)) + len(LAUNCH_PROMPT_ELIDED_PLACEHOLDER) for key in elided)
        if spent + elided_cost <= JOB_LAUNCH_PROMPTS_FRAME_BUDGET_CHARS:
            job["launch_prompts"] = elided
            # Charged, because keys are not free: leaving an elided map
            # unbilled would let a long tail of starved rows spend unbounded key
            # bytes after the budget is nominally gone — the same "bounded per
            # row, unbounded in total" defect one level down.
            spent += elided_cost
            continue
        # Tier 3: not even the keys fit, so the map goes — but WITHOUT losing
        # reconciliation, because the keys are themselves derivable. Every
        # collapsed attempt's identity is ``subagent-launch:<alias>`` over
        # ``attempt_aliases``, which already rides this row and is already
        # bounded (one short id per attempt). The follower rebuilds the elided
        # entries from it in ``SnapshotSubagentComms._node_for``, so a tier-3
        # row still folds every attempt to a placeholder rather than leaking the
        # preamble. Dropping the map here therefore costs presentation detail,
        # never the fix.
        job["launch_prompts"] = {}


#: The deterministic launch-row identity ``run_subagent`` mints for a child.
#:
#: ``harness/subagent.py`` builds BOTH the recorded ``job.launch_message_id``
#: and the ``message_id`` it prompts the child under from this one f-string, so
#: for every child launched by this runtime the identity is a pure function of
#: the job id.
LAUNCH_MESSAGE_ID_PREFIX = "subagent-launch:"


def _derived_launch_message_id(job_id: str) -> str:
    """The launch identity a job id implies, or ``""`` without one."""
    return f"{LAUNCH_MESSAGE_ID_PREFIX}{job_id}" if job_id else ""


def _restore_elided_launch_prompts(job: JobState) -> dict[str, str]:
    """A follower's launch map, with budget-elided attempts restored.

    The wire map is authoritative for everything it carries. What it may be
    missing is whole ENTRIES for collapsed attempts, dropped when the roster's
    shared text budget could not even afford their keys
    (:func:`_bound_launch_prompts_across_jobs`, tier 3).

    Those keys are recoverable rather than lost: an attempt's launch identity is
    ``subagent-launch:<its job id>``, and ``attempt_aliases`` — already on this
    row, already bounded at one short id per attempt — lists exactly the ids
    #314 collapsed into this record. Rebuilding them keeps reconciliation
    matching every durable launch row, which is the whole point of the mapping:
    a missing key renders that attempt's full role/team/system preamble.

    The value is the same placeholder tier 2 sends, because the text really is
    gone; only the identity is reconstructible. The current launch is not
    handled here — ``SubagentView.show`` re-derives it from the job's own
    ``prompt``, which is richer than a placeholder.
    """
    restored = dict(job.launch_prompts or {})
    for alias in job.attempt_aliases:
        identity = _derived_launch_message_id(str(alias or ""))
        # Never overwrite: a wire entry carries real text, this only fills gaps.
        if identity and identity not in restored:
            restored[identity] = LAUNCH_PROMPT_ELIDED_PLACEHOLDER
    return restored


def _bound_launch_ids_across_jobs(jobs: list[Any]) -> None:
    """Spend one frame's non-derivable-identity budget across the roster.

    Run AFTER :func:`_elide_derivable_launch_id_in_place`, so it only ever sees
    the ids that genuinely have to ride the wire. See
    :data:`JOB_LAUNCH_IDS_FRAME_BUDGET_CHARS`: the derivable case is free, but
    the literal case was unbounded, and a per-row scalar times roster depth is
    what cost 43 rows of attach headroom in round 1.

    Truncation is not an option — a clipped identity matches no durable row and
    silently stops reconciling — so a row past the budget loses the field
    entirely and degrades to pre-#681 behaviour for that one child.
    """
    spent = 0
    for job in jobs:
        if not isinstance(job, dict):
            continue
        value = job.get("launch_message_id")
        if not isinstance(value, str) or not value:
            continue
        if spent + len(value) > JOB_LAUNCH_IDS_FRAME_BUDGET_CHARS:
            del job["launch_message_id"]
            continue
        spent += len(value)


def _elide_derivable_launch_id_in_place(job: dict[str, Any]) -> None:
    """Drop ``launch_message_id`` when the job id already implies it.

    Round-1 BLOCKER. Unlike the prompts, this field is a per-row SCALAR that
    every task child carries, so nothing bounded it and nothing could: an
    identity must never be truncated — a clipped key matches no durable row and
    would silently stop reconciling. QA measured the cost at 46.7 B/row, which
    dropped the maximum attachable roster from 812 rows on v0.49.2 to 769 on the
    first version of this change: a session that attaches on the shipped release
    and does not attach here, which is the exact failure the wire stripping
    exists to prevent.

    Omission rather than truncation is what makes it safe. The value is
    reconstructible (:func:`_derived_launch_message_id`), so the follower
    rebuilds the identical string in :meth:`SnapshotSubagentComms._node_for` and
    reconciliation is byte-for-byte unchanged — this trades ~47 bytes a row for
    one f-string per node rebuild.

    Only an EQUAL value is dropped. A row whose id is not the derived one — a
    resumed child rebuilt from a persisted comms row, where the recorded
    identity belongs to an earlier attempt — keeps its literal value, because
    there the id genuinely carries information the job id does not.
    """
    value = job.get("launch_message_id")
    if isinstance(value, str) and value == _derived_launch_message_id(str(job.get("id") or "")):
        # Deleted outright, with NO replacement marker. An earlier revision
        # stamped a ``launch_id_derived`` bool here so the follower could tell
        # "elided" from "never had one" — but that bool was itself 28 B on every
        # row, which is the same per-row cost the elision exists to remove, and
        # it cost 17 rows of attach ceiling.
        #
        # The distinction is already free: only ``type == "task"`` jobs ever get
        # a launch turn (``run_subagent`` is the sole minting site; bash and
        # eval jobs register as ``"bash"``), so the follower re-derives for task
        # rows only and a bash row keeps the empty string it always had.
        del job["launch_message_id"]


def _usage_with_decode_window(usage: Usage) -> dict[str, Any]:
    """Dump a usage, materialising the decode window the seam stamped privately.

    THE ONLY place the pair becomes a wire field, and it is deliberately called
    for ``last_usage`` alone. The window rides a private attribute, which pydantic
    keeps out of ``model_dump`` — that is what makes the channel free (measured:
    +0 B with the private pair on all 201 objects of the guard's roster shape). It
    has to be materialised HERE because ``last_usage`` is a ``FrontendUsage`` built
    from a DUMP (``extra="allow"``), so the value has to be in the dict; validation
    alone would drop a private attribute silently.

    NOT for ``usage_components``: that list is ``list[FrontendUsage]``, whose
    ``extra="allow"`` WOULD carry the pair, and 200 of those is the 201-object cost
    this shape exists to avoid (design §9.3, the two falsified routes). The
    receipts are safe only because they are dumped from live usages that were never
    stamped — do not route them through here.
    """
    payload = usage.model_dump(mode="json")
    window = decode_window_of(usage)
    if window is not None:
        payload["decode_us"], payload["decode_tokens"] = window
    return payload


def _elide_row_facts_in_place(job: dict[str, Any]) -> None:
    """Drop the per-row keys that must not ride the wire.

    Two KINDS of drop live here, and they are different arguments that happen to
    share a boundary. One is a byte saving on values that are EMPTY; the other is
    a key the session keeps INTERNALLY and deliberately never publishes on the
    wire. Both are applied at BOTH wire boundaries — the delta assembly in
    ``mutate`` and the attach snapshot in :func:`sync_wire_payload` — because the
    two serialize job rows by different routes and a saving in one does not reach
    the other.

    EMPTY-VALUED, because an absent fact must not buy wire bytes.
    ``launch_message_id`` and ``launch_prompts`` are empty on every bash job and
    on every child that was never resumed, and at roster scale the empty values
    alone were measured at ~9 KB of the 1 MiB line budget — enough to push the
    ``ran all year`` class guard over the limit on their own, with no information
    in them at all. ``cut_off_cause`` joins them for the same reason, measured
    the same way: it is empty on every row that was not restored from a roster
    record, and one key's worth of JSON on each of 200 rows was enough to push
    the same class guard 4 KB over the line on its own. Its non-empty value is a
    single token from ``incidents.CUT_OFF_CAUSES``, so the field costs nothing at
    rest and tens of bytes on the handful of rows that carry it.
    ``requested_model_label`` is the same shape again — None on every row whose
    launch resolved no pin (every bash job, every unpinned child: the great
    majority of any roster) and one short selector on a role-pinned child — and
    landed with the same measurement: the ``ran all year`` guard sat 4,951 bytes
    over the line with the null riding on its 200 rows, and dropping it puts the
    ceiling back within reach while the pin that MATTERS still travels.

    Omission is exactly equivalent to sending those empty values: ``JobState``
    defaults all three, a delta rebuilds each row by revalidating the raw dict
    rather than merging it onto the prior row (``apply_update``), and a follower
    reading none of them takes the same degrade path as one attached to a runtime
    that predates the fields. So that half is a pure byte saving, not a semantic
    one.

    ``roster_released`` is NOT that shape, and this paragraph is the one to read
    before touching it (QA round 1, Q1). Eliding only its ``false`` value was the
    first idea and it does not fit: the key is 25 bytes on every row that
    actually carries it (``"roster_released":true,`` plus its separator, measured
    against the ``ran all year`` guard), and the certified worst case has 168
    bytes of slack across a 200-row roster, so SEVEN released rows exhaust it.
    An oversized ``frontend_sync`` is worse than a dropped line here rather than
    merely large: it is the one frame family whose substitute is an ``error``
    frame FOLLOWED BY A DISCONNECT. Which arm a frame lands on is NOT a single
    rule (review round 5, W2), so by arm, in ``session/runtime/server.py``'s
    ``_readable_frame``: it SUBSTITUTES the welcome (the identity-only projection
    a connect sends) and the ``result``/any-``req`` replies (an ``error`` frame
    carrying the request id); it RE-DEGRADES ``event``/``frontend_update``
    (fitted already at ``_enqueue_client_frame``); and it DROPS, with no
    substitute and no close, a ``projection`` repaint arriving after connect (the
    phone-stops-updating-live case whose residual ``_readable_frame`` documents)
    and any unknown op. It closes ONLY on an unsendable ``frontend_sync`` PUSH
    (the no-``req`` form, where there is nobody to tell), because a viewer left on
    a base that never comes applies no delta and reports the owner as
    unresponsive. That push has no fit pass either: the
    :func:`fit_frame_for_wire` chokepoint lives in ``_enqueue_client_frame``,
    which only the two relay families reach. So it is answered with an ``error``
    frame and then a disconnect, at ERROR, with no re-send.

    So the key does not travel ON THE WIRE at all until something reads it there,
    and NOTHING in the tree does: the only writer is :func:`_released_row`, the
    only reader is ``_ReleasedRows.adopt_from``'s in-process gate, and outside
    those two the name appears in this module and two test modules. The perf win
    is entirely owner-side, no part of the memoisation consults the wire, and a
    per-row key with no consumer is a per-row cost with nothing to pay for.

    THE ONE ROUTE THAT KEEPS IT, named because the claim above is about the
    SOCKET and "never serialized" would be false (review round 4, V1):
    :meth:`FrontendStateStore.checkpoint` dumps the CANONICAL state — the one
    that keeps the flag — into the session transcript
    (``FRONTEND_CHECKPOINT_CUSTOM_TYPE``), once per turn end for any session with
    a UI or an attach subscriber, and ``_restored_state`` reads it back in a
    later process. That stays, deliberately. The checkpoint is the store's record
    of its OWN canonical state rather than a frame for a peer; nothing on the
    durable route reads the flag, and ``_jobs`` re-derives it on the first
    refresh after a restore (``JobState.from_job`` never sets it,
    :func:`_released_row` re-stamps it), so a ``True`` released by a previous
    process is overwritten before anything can consult it. Both halves are pinned
    by ``test_the_durable_checkpoint_carries_the_flag_and_a_restore_rederives_it``.
    Eliding the durable copy too is a SEPARATE change with its own measurement —
    it would save ~24 B/row per checkpoint, in a row the code rewrites IN FULL at
    every turn end, and it is not this PR's certified attach ceiling.

    WHEN A CONSUMER LANDS, the wire form is a STATE-LEVEL enumeration rather
    than this per-row key, and the measured options are recorded here so nobody
    re-derives them. At the guard's 200 released rows: a ``"1"``-per-row bit
    string costs 221 B, the same string hex-packed 71 B, an id list 1,912 B
    (9.6 B/ROW — a per-row cost wearing a state-level name, and a FAIL), and the
    whole budget for any new cost is 1,208 B (the 168 bytes free plus four
    catalogue rows of the residual bound's travel to
    :data:`MODEL_CATALOGUE_FLOOR_ROWS`). The wire form returns with its reader.
    """
    if not job.get("launch_message_id"):
        job.pop("launch_message_id", None)
    if not job.get("launch_prompts"):
        job.pop("launch_prompts", None)
    if not job.get("cut_off_cause"):
        job.pop("cut_off_cause", None)
    if not job.get("requested_model_label"):
        job.pop("requested_model_label", None)
    # Unconditional, unlike the three above: an ABSENT fact is dropped to save
    # bytes, this one is dropped because no reader exists for it. ``true`` is the
    # informative value and it is exactly the value that costs 25 B/row, so
    # keeping it and eliding only ``false`` buys nothing. See the docstring.
    job.pop("roster_released", None)


def _clear_node_status_failure() -> None:
    """Re-arm the one-shot node-status warning after a successful read."""
    global _node_status_failure_reported
    _node_status_failure_reported = False


def _released_predicate(manager: Any, comms: Any) -> Callable[[Any], bool]:
    """ "Has the roster window released this row?", bound to the live manager.

    Returns a callable rather than a bool so the window, the clock and the
    paused set are read ONCE per tick instead of once per job — this runs on
    the session loop under a 50 ms coalescer.

    Reads its window from ``manager.retention_ms`` and its intent from the
    comms records, the same two sources ``tui/app.py``'s owner-side filter
    uses, and applies the shared :func:`roster_expired` predicate rather than
    re-deriving one. ``bool`` is rejected the way that filter rejects it
    (``isinstance(True, int)`` is true, and a stray ``True`` would impose a
    1 ms window that released the whole roster).

    Total and silent: an unreadable manager, a host that supplies no window, or
    a row of an unexpected shape answers "not released". Failing closed here
    only costs the old per-tick work; failing OPEN would stamp a live child as
    released and stop publishing its trajectory, which is a correctness bug.

    WHICH CLOCK, AND WHY THIS ONE. The rule is the dock's — it is the same
    :func:`roster_expired` call — but the STAMP is not, and the difference is
    deliberate rather than an oversight (review round 1, S2). ``tui/app.py``'s
    ``_within_roster_window`` passes ``settled_at=_bucketed_stamp_of(job,
    window)`` because it coalesces a display: rounding a stamp UP makes a batch
    that settled together leave the dock in one repaint. This publisher applies
    the TRUE stamp, which is the clock the execution ledger sweeps on, so the
    canonical roster and the ledger agree and only the dock's presentation is
    quantised. The observable consequence is bounded and one-directional: the
    dock keeps a row for up to one bucket (15 s at the default window) after
    this flag turns true, never the other way, so no consumer is shown a row
    the dock has already dropped. A consumer that FILTERED on
    ``roster_released`` would therefore hide such a row up to one bucket before
    the owner's own dock does; that is the price of the publisher staying on the
    exact clock, and adopting the reader's rounded one here would move the
    canonical roster OFF the ledger's clock to fix a cosmetic disagreement. No
    consumer filters on it today, and none can until a wire form exists: the
    flag reaches no wire frame (see :func:`_elide_row_facts_in_place`).
    """
    retention_ms = getattr(manager, "retention_ms", None)
    if isinstance(retention_ms, bool) or not isinstance(retention_ms, (int, float)):
        return lambda _job: False
    window = float(retention_ms)
    now = time.time()
    # Same projection ``paused_child_ids`` reads for the dock: a pause is
    # recorded on ``_ChildRecord.paused`` and surfaces as ``node.status ==
    # "paused"``. Read through the public ``nodes()`` view rather than the
    # records, so this stays a consumer of that projection rather than a second
    # interpretation of the record. (Not imported from the panel: that is a TUI
    # widget, and the session layer must not depend on it.)
    paused_ids: set[str] = set()
    nodes = getattr(comms, "nodes", None)
    try:
        rows: Any = nodes() if callable(nodes) else ()
        for node in rows if isinstance(rows, Iterable) else ():
            if str(getattr(node, "status", "")) == "paused":
                paused_ids.add(str(getattr(node, "job_id", "") or ""))
    except Exception:  # noqa: BLE001 — see below; this arm must fail CLOSED
        global _node_status_failure_reported
        # NOT ``paused_ids = set()``, which is the OPEN direction and the
        # opposite of what the docstring promises (review round 1, S5): an
        # empty paused set removes ``roster_expired``'s pause exemption, so a
        # child the user paused precisely to come back to — the row
        # ``harness/jobs.py`` calls load-bearing — becomes releasable and stops
        # publishing its trajectory. Releasing nothing this tick costs the old
        # per-tick work and nothing else. Logged rather than silent: a
        # permanent failure that says nothing is undiagnosable (the dock's own
        # equivalent logs for the same reason).
        if not _node_status_failure_reported:
            _node_status_failure_reported = True
            logger.warning("subagent roster: node statuses unreadable; releasing nothing this tick")
        else:
            logger.debug("subagent roster: node statuses still unreadable; releasing nothing")
        return lambda _job: False

    _clear_node_status_failure()

    def released(job: Any) -> bool:
        try:
            return _roster_expired(
                job,
                window,
                paused=str(getattr(job, "id", "") or "") in paused_ids,
                now=now,
            )
        except Exception:  # noqa: BLE001 — see the docstring: fail closed
            return False

    return released


#: Fields a RELEASED row keeps. Identity, lineage, terminal outcome and
#: accounting — everything a viewer needs to resolve the child's page, price it
#: and say how it ended.
#:
#: WHAT IS SHED, and each for its own reason (review round 1, S4 — the drop is
#: named here rather than left implicit, because :attr:`JobState.roster_released`
#: promises a viewer of THIS process's roster — the dock and the TUI read the
#: store directly, not the socket — that it loses nothing it could see before):
#:
#: * ``trajectory`` — a released child is settled and its rows are on disk in
#:   its own transcript, which is what the subagent page reads. The in-memory
#:   window is the whole cost this projection exists to stop paying per tick.
#: * ``output_tail`` / ``output_seq`` — the live-output window and its cursor,
#:   the same class of per-tick cost as ``trajectory``.
#: * ``cut_off_cause`` — unreachable on a released row rather than dropped: its
#:   only writer stamps ``restored=True`` rows, and ``retention_expired``
#:   exempts those permanently, so such a row is never released.
#:
#: ``latest_details`` is NOT shed, deliberately: the last progress payload has
#: live consumers (``tui/widgets/subagent_panel.py``, ``tui/app.py``,
#: ``mobile/projection.py``) and dropping it would be exactly the silent
#: regression the docstring above rules out.
#:
#: ``registrant_id`` / ``agent_id`` were in an earlier revision and are gone:
#: they are not declared on ``JobState``, so they landed in ``model_extra`` on
#: released rows ONLY — a wire shape that differed by membership state, carrying
#: an execution-ledger fact into a presentation DTO, at 61 bytes per row on the
#: very rows whose saving this change is about, and read by nothing.
_RELEASED_ROW_FIELDS = (
    "id",
    "type",
    "status",
    "queued",
    "label",
    "error_text",
    "result_text",
    "latest_details",
    "model_label",
    "context_window",
    "start_time",
    "started_at",
    "settled_at",
    "session_id",
    "parent_job_id",
    "agent_role",
    "effort",
    "prompt",
    "restored",
    "attempt_aliases",
    "launch_message_id",
)


def _released_row(job: Any) -> "JobState":
    """One roster row for a child the window has released — identity, no window.

    Built field by field rather than through :meth:`JobState.from_job` because
    ``from_job``'s cost IS the retained window, and skipping that is the point.
    Usage travels through the same helpers a normal row uses so a released
    child's spend still prices identically.

    Callers on the tick path go through :class:`_ReleasedRows`, which memoises
    the result — this function is the builder, not the hot path.
    """
    values: dict[str, Any] = {"roster_released": True}
    for name in _RELEASED_ROW_FIELDS:
        value = getattr(job, name, None)
        if value is not None:
            values[name] = value
    # Stated explicitly BECAUSE the window is shed: ``_derive_trajectory_length``
    # defaults the count from the rows present, which is zero here, and a page
    # that reads zero says "no activity" for a child whose transcript is intact.
    # The count is the one thing about the window a released row must keep.
    retained = getattr(job, "trajectory", None)
    values["trajectory_length"] = len(retained) if isinstance(retained, Sized) else 0
    usage = getattr(job, "usage", None)
    if isinstance(usage, dict):
        usage = Usage.model_validate(usage)
    if usage is not None:
        values["usage"] = usage
    descendants = []
    for component in list(getattr(job, "descendant_usage", None) or []):
        if isinstance(component, dict):
            descendants.append(FrontendUsage.model_validate(component))
        elif isinstance(component, Usage):
            descendants.append(FrontendUsage.model_validate(component.model_dump(mode="json")))
        elif isinstance(component, FrontendUsage):
            descendants.append(component)
    values["descendant_usage"] = descendants
    row_cost, unknown = job_subtree_cost(
        job, default_model_label=str(getattr(job, "model_label", None) or "")
    )
    values["direct_cost"] = row_cost
    values["direct_cost_knowledge"] = _cost_knowledge(row_cost, unknown)
    return _freeze_job(JobState.model_validate(values))


class _LiveRows:
    """Immutable base rows keyed by an owner's explicit source revision.

    Lineage and derived pricing are deliberately outside this memo: comms,
    todos and paint-safe pricing have independent writers/clocks. Sources
    without a revision remain on the rebuilding path.
    A source mutation invalidates before its observers run; elapsed time never
    participates, so there is no interval in which stale accounting is allowed.
    """

    def __init__(self, epoch: str) -> None:
        self._epoch = epoch
        self._rows: dict[str, tuple[Any, int, Any, JobState]] = {}
        # Lineage-stamped ALREADY-FROZEN rows keyed by job_id ->
        # ``(base_frozen, lineage_fingerprint, stamped_frozen)`` so unchanged
        # live jobs preserve object identity across ``_with_lineage()`` on
        # every 50 ms tick (hitting ``item is prev_jobs[idx]`` in O(1)).
        self._lined: dict[str, tuple[JobState, tuple[Any, ...], JobState]] = {}

    def rebind(self, epoch: str) -> None:
        if epoch != self._epoch:
            self._epoch = epoch
            self.clear()

    def clear(self) -> None:
        self._rows.clear()
        self._lined.clear()

    def retain(self, ids: set[str]) -> None:
        for key in self._rows.keys() - ids:
            del self._rows[key]
        for key in self._lined.keys() - ids:
            del self._lined[key]

    def adopt_from(self, jobs: Iterable[Any]) -> None:
        """Point each cached entry at the canonical frozen row in ``_state.jobs``."""
        for job in jobs:
            if getattr(job, "roster_released", False):
                continue
            job_id = getattr(job, "id", "")
            lined = self._lined.get(job_id)
            if lined is not None:
                if lined[2] is not job:
                    self._lined[job_id] = (lined[0], lined[1], _freeze_job(job))
                continue
            entry = self._rows.get(job_id)
            if entry is not None and entry[3] is not job:
                self._rows[job_id] = (entry[0], entry[1], entry[2], _freeze_job(job))

    def row(
        self,
        job: Any,
        window: _FrozenSequence | None,
        comms: Any = None,
        *,
        todo_store: Mapping[str, Any] | None = None,
    ) -> "JobState":
        revision = getattr(job, "projection_revision", None)
        job_id = str(getattr(job, "id", "") or "")
        previous = self._rows.get(job_id)
        if (
            type(revision) is int
            and previous is not None
            and previous[0] is job
            and previous[1] == revision
            and previous[2] is window
        ):
            base = previous[3]
            # Pricing has an independent clock: a cold paint memo can warm, or
            # an unstamped aggregate can cross a pricing window without a job
            # mutation. Cache immutable structure, never that derived money.
            cost, unknown = job_subtree_cost(
                job, default_model_label=str(getattr(job, "model_label", None) or "")
            )
            knowledge = _cost_knowledge(cost, unknown)
            if cost != base.direct_cost or knowledge != base.direct_cost_knowledge:
                base = base.model_copy(
                    update={"direct_cost": cost, "direct_cost_knowledge": knowledge}
                )
                _mark_frozen_job(base)
                self._rows[job_id] = (job, revision, window, base)
        else:
            base = _freeze_job(JobState.from_job(job, window=window))
            if type(revision) is int:
                self._rows[job_id] = (job, revision, window, base)
            else:
                self._rows.pop(job_id, None)
                self._lined.pop(job_id, None)
                return _freeze_job(_with_lineage(base, comms)) if comms is not None else base
        if comms is None:
            self._lined.pop(job_id, None)
            return base
        lineage_fp = _lineage_fingerprint(
            job_id,
            str(getattr(base, "launch_message_id", "") or ""),
            comms,
            job_for_facts=base,
            todo_store=todo_store,
        )
        if lineage_fp is None:
            self._lined.pop(job_id, None)
            return base
        prev_lined = self._lined.get(job_id)
        if prev_lined is not None and prev_lined[0] is base and prev_lined[1] == lineage_fp:
            return prev_lined[2]
        stamped = _freeze_job(_with_lineage(base, comms))
        self._lined[job_id] = (base, lineage_fp, stamped)
        return stamped


class _ReleasedRows:
    """Per-job memo of a RELEASED child's row, so a tick stops rebuilding it.

    WHY THIS EXISTS, and why it is the half that actually bounds the tick.
    Dropping a released child's retained window (:func:`_released_row`) removes
    the per-ROW cost, but the per-JOB cost remained: ``_jobs`` runs on a 50 ms
    coalescer and was still validating and freezing a fresh ``JobState`` for
    every settled child on every tick. Measured on a 100-row roster that is the
    entire residual — ``_freeze_job`` plus ``model_copy`` plus
    ``model_validate``, none of which the child can influence any more.

    THE INVARIANT, and why the memo is sound rather than a bet. A released row
    is one the roster window has let go: it is SETTLED (``retention_expired``
    refuses a ``running`` row outright) and its window has already elapsed, so
    no writer will touch it again — its status, outcome text and accounting are
    final. Retention only ever moves forward, so a row cannot come BACK from
    released; the one path that revives a child id is a resume, which registers
    a NEW job whose identity the fingerprint below does not match.

    The fingerprint is therefore not a guess about equality, it is a statement
    of what a released row is made of: the fields :data:`_RELEASED_ROW_FIELDS`
    projects that could differ between two rows sharing an id. A resumed
    attempt changes ``start_time``/``settled_at``; a re-registered id changes
    ``status`` or the terminal text. Any mismatch rebuilds rather than reuses.

    Entries are dropped for jobs that leave the roster (:meth:`retain`) and on
    an epoch change (:meth:`rebind`), for the same reasons
    :class:`_TrajectoryWindows` does both: a memo that outlives its subject
    pins it, and a new lineage may reuse an id.
    """

    __slots__ = ("_by_job", "_epoch")

    def __init__(self, epoch: str) -> None:
        self._by_job: dict[str, tuple[tuple[Any, ...], JobState]] = {}
        self._epoch = epoch

    def rebind(self, epoch: str) -> None:
        """Bind to the store's current lineage, dropping the previous one's rows."""
        if epoch != self._epoch:
            self._epoch = epoch
            self._by_job.clear()

    def clear(self) -> None:
        """Forget every row; the next tick rebuilds each released child once."""
        self._by_job.clear()

    def retain(self, job_ids: Iterable[str]) -> None:
        """Drop every entry for a job no longer on the roster, so none is pinned."""
        live = set(job_ids)
        for job_id in [key for key in self._by_job if key not in live]:
            del self._by_job[job_id]

    @staticmethod
    def _fingerprint(job: Any, comms: Any) -> tuple[Any, ...]:
        """Every mutable input of a released row, so a change cannot be missed.

        THE CLAIM IS "EVERY WRITER-REACHABLE INPUT", NOT "EVERY FIELD", and the
        three boundaries below are the difference (review round 3, T1 and T2 —
        earlier revisions of this docstring said "everything" in three separate
        sentences while the body said otherwise two paragraphs down).

        The job half is the terminal facts :data:`_RELEASED_ROW_FIELDS` projects
        that HAVE A WRITER, plus a cheap change discriminator for each
        projection the row DERIVES rather than copies. The comms half is what
        :func:`_with_lineage` stamps on top — it reads the NODE, not the job, so
        a fingerprint over the job alone would serve a stale row when the graph
        moves (a resume folding attempts, a child's plan appearing).

        WHY THE DERIVED PROJECTIONS ARE KEYED AT ALL (review round 1, S1). An
        earlier revision keyed status/stamps/terminal text and the node half
        only, and rested the rest on "a released row is settled, so no writer
        will touch it again". That is an assumption about ANOTHER subsystem's
        writers, and the guard that would have caught it going wrong was exactly
        the one omitting the fields: :func:`_released_row` derives ``usage``,
        ``descendant_usage``, ``direct_cost``, ``trajectory_length`` and
        ``model_label``, so a tick after any of them moved served the SAME object
        for ever — no later tick can repair it, because the mark never moves
        again. Every element added below is O(1) (a ``len``, a tuple of counters,
        a monotone stamp), so closing the gap does not put the per-tick cost
        back.

        WHAT IS STILL OUTSIDE THE KEY, named rather than implied, because an
        earlier revision of this paragraph said "the one projection" and
        "everything a writer can reach is keyed", and neither was true (review
        round 2, R1 and R3):

        * ``latest_details`` — its only writer is ``_progress_fn.report``, driven
          by each runner's own ``report_progress``, which cannot fire once the
          runner has returned. Keying a progress payload would mean hashing it
          on every tick, the cost this class exists to remove.
        * the plan's CONTENT — :func:`_plan_shape` keys its SHAPE (the phase
          count, plus ``node.live``), because ``_with_lineage`` re-stamps
          ``todos`` from ``TODO_STORE`` on every tick and a content fingerprint
          is O(items) per tick. A same-count edit to a plan therefore does not
          move the mark.

        * the CONTENTS of three containers the row projects by value while the
          key covers only their COUNT — ``descendant_usage`` components,
          ``usage``'s sub-fields beyond the six counters above, and
          ``launch_prompts`` text. A same-count replacement of a descendant list
          (which is what ``detach_child_manager`` installs — a fresh deep copy,
          so the count is not guaranteed to move) or a mutation of an unkeyed
          ``Usage`` sub-field therefore does not move the mark. Keying them is
          O(items) or O(fields) per released job per tick, which is the cost this
          class exists to remove; the writers all run inside the child's own
          run, so none lands after the window.

        All three boundaries are content-blind on cost grounds, taken
        deliberately AND STATED. Everything else a writer can reach after the
        runner returns is keyed.
        """
        node = None
        try:
            node = comms.node(job_id) if (job_id := str(getattr(job, "id", "") or "")) else None
        except Exception:  # noqa: BLE001 — a graph that cannot answer is "no lineage"
            node = None
        trajectory = getattr(job, "trajectory", None)
        usage = getattr(job, "usage", None)
        descendants = getattr(job, "descendant_usage", None)
        return (
            str(getattr(job, "status", "") or ""),
            getattr(job, "settled_at", None),
            getattr(job, "start_time", None),
            getattr(job, "started_at", None),
            str(getattr(job, "error_text", "") or ""),
            str(getattr(job, "result_text", "") or ""),
            bool(getattr(job, "restored", False)),
            # BOTH of the fields the relay's ``ModelChangeEvent`` arm writes,
            # not just the one that prices the row (review round 2, R1):
            # ``subagent.py`` sets ``model_label`` and ``context_window`` on
            # consecutive lines of the same block, so keying one and projecting
            # both is exactly the asymmetry this key exists to prevent. The row
            # reads ``context_window`` straight off the job.
            getattr(job, "model_label", None),
            getattr(job, "context_window", None),
            # The retained window: ``len`` catches an append or a truncation, and
            # the newest relay stamp catches the at-cap rotation where an append
            # evicts the front and the length does not move.
            len(trajectory) if isinstance(trajectory, Sized) else 0,
            _last_trajectory_seq(trajectory),
            # Accounting, as the counters the row prices from. ``usage`` is
            # accumulated IN PLACE, so an identity check on it would never fire.
            (
                None
                if usage is None
                else (
                    getattr(usage, "input_tokens", 0),
                    getattr(usage, "output_tokens", 0),
                    getattr(usage, "cache_read_tokens", 0),
                    getattr(usage, "cache_write_tokens", 0),
                    getattr(usage, "context_tokens", None),
                    len(getattr(usage, "cost_components", ()) or ()),
                )
            ),
            len(descendants) if isinstance(descendants, Sized) else 0,
            getattr(node, "parent_job_id", None),
            getattr(node, "session_id", None),
            str(getattr(node, "session_dir", "") or ""),
            str(getattr(node, "launch_message_id", "") or ""),
            tuple(getattr(node, "attempt_aliases", ()) or ()),
            bool(getattr(node, "live", False)),
            len(getattr(node, "launch_prompts", ()) or ()),
            # The plan rides onto the row from ``TODO_STORE`` inside
            # ``_with_lineage``, so the node half above cannot cover it.
            _plan_shape(node),
        )

    def adopt_from(self, jobs: Iterable[Any]) -> None:
        """Point each entry at the row canonical state holds for that job.

        The same move :meth:`_TrajectoryWindows.adopt_from` makes, for the same
        reason. ``mutate`` does not necessarily install the object this memo
        handed out: when ``_jobs_equal`` proves the roster unchanged it keeps
        the STATE's existing rows, so the memo would go on serving an equal but
        DISTINCT object and every downstream identity check would fail. Once
        the reducer has decided, the state's row for a released job is provably
        the current one, so adopting it makes the next tick's reuse an identity.

        The adopted row is put through ``_freeze_job`` rather than merely
        marked. Every row reaching canonical state on this path has already
        been frozen, so in practice this is the early return — but MARKING an
        unfrozen row would record it as frozen without doing the walk, and
        ``_freeze_job``'s early return would then make that permanent. The
        asymmetry matters: freezing something already frozen costs an identity
        check, while marking something unfrozen is an invariant violation that
        never heals. Take the cheap side.

        Gated on the row still being released, so a row that went back to being
        rebuilt in full is left alone rather than silently adopted.
        """
        for job in jobs:
            entry = self._by_job.get(getattr(job, "id", ""))
            if entry is None or entry[1] is job:
                continue
            if not getattr(job, "roster_released", False):
                continue
            self._by_job[job.id] = (entry[0], _freeze_job(job))

    def row(self, job_id: str, job: Any, comms: Any = None) -> "JobState":
        """The released row for ``job``, rebuilt only when its fingerprint moves.

        Lineage is applied INSIDE the memo rather than by the caller: stamping it
        afterwards would rebuild the row on every tick and give back exactly the
        cost this class exists to remove.
        """
        mark = self._fingerprint(job, comms)
        entry = self._by_job.get(job_id)
        if entry is not None and entry[0] == mark:
            return entry[1]
        built = _released_row(job)
        if comms is not None:
            # FREEZE the result, never merely mark it. ``_with_lineage`` stamps
            # through ``model_copy`` and the values it takes off the comms node
            # are raw containers -- ``launch_prompts`` a ``dict``,
            # ``attempt_aliases`` and ``todos`` ``list``s -- so the row it hands
            # back is NOT frozen however frozen its input was. Marking it here
            # (an earlier version of this line did) recorded it as frozen
            # without doing the walk, and because ``_freeze_job`` early-returns
            # on a marked row the under-frozen containers then survived every
            # later tick: mutable state shared straight out of ``_public_job``,
            # and a row that raises ``TypeError`` on ``hash()``.
            #
            # Re-freezing is cheap and self-marking: every value already frozen
            # comes back by identity through ``_freeze_value``, so this costs
            # the handful of fields lineage actually restamped.
            built = _freeze_job(_with_lineage(built, comms))
        self._by_job[job_id] = (mark, built)
        return built


class _CommsNodeRows:
    """Per-job memo of comms-only durable records (historical graph nodes).

    After a cold restart or on a long-running manager with hundreds of durable
    subagent graph records not present in live ``jobs.list()``, ``_jobs`` used
    to instantiate a fresh ``JobState``, call ``_with_lineage`` (``model_copy``
    with raw containers), and force ``mutate`` to freeze and value-compare all
    200+ rows on every 50 ms tick. Caching the ALREADY-FROZEN lineage-stamped
    ``JobState`` keyed by structural fingerprint and adopting canonical rows
    from ``_state.jobs`` lets every unchanged durable row hit
    ``item is prev_jobs[idx]`` in O(1).
    """

    __slots__ = ("_by_job", "_epoch")

    def __init__(self, epoch: str) -> None:
        self._by_job: dict[str, tuple[tuple[Any, ...], JobState]] = {}
        self._epoch = epoch

    def rebind(self, epoch: str) -> None:
        if epoch != self._epoch:
            self._epoch = epoch
            self._by_job.clear()

    def clear(self) -> None:
        self._by_job.clear()

    def retain(self, job_ids: Iterable[str]) -> None:
        live = set(job_ids)
        for job_id in [key for key in self._by_job if key not in live]:
            del self._by_job[job_id]

    def adopt_from(self, jobs: Iterable[Any]) -> None:
        for job in jobs:
            if getattr(job, "roster_released", False):
                continue
            entry = self._by_job.get(getattr(job, "id", ""))
            if entry is None or entry[1] is job:
                continue
            if not getattr(job, "restored", False):
                continue
            self._by_job[job.id] = (entry[0], _freeze_job(job))

    def row(
        self, node: Any, comms: Any, *, todo_store: Mapping[str, Any] | None = None
    ) -> "JobState":
        job_id = str(getattr(node, "job_id", "") or "")
        label = node.label
        status = getattr(node, "status", "gone")
        prompt = getattr(node, "prompt", "")
        agent_role = getattr(node, "agent_role", "")
        effort = getattr(node, "effort", "")
        result_text = getattr(node, "result_text", "")
        error_text = getattr(node, "error_text", "")
        lineage_fp = _lineage_fingerprint(
            job_id, "", comms, job_for_facts=node, todo_store=todo_store
        )
        mark = (
            label,
            status,
            prompt,
            agent_role,
            effort,
            result_text,
            error_text,
            lineage_fp,
        )
        entry = self._by_job.get(job_id)
        if entry is not None and entry[0] == mark:
            return entry[1]
        row = JobState(
            id=job_id,
            type="task",
            label=label,
            status=status,
            restored=True,
            prompt=prompt,
            agent_role=agent_role,
            effort=effort,
            result_text=result_text,
            error_text=error_text,
        )
        built = _freeze_job(_with_lineage(row, comms))
        self._by_job[job_id] = (mark, built)
        return built


def _jobs_equal(current: Sequence["JobState"], candidate: Sequence["JobState"]) -> bool:
    """Compare changed rows only; stable refreshes reuse frozen job identities."""
    return len(current) == len(candidate) and all(
        old is new or old == new for old, new in zip(current, candidate)
    )


def _capped_overlap_tail(old: Sequence[Any], trajectory: Sequence[Any]) -> list[Any] | None:
    """The appended tail when ``trajectory`` is ``old`` with rows evicted from the front.

    THE second half of the append/replacement decision, and the one that decides
    whether a long-running child costs one row per frame or five hundred. The
    writer keeps a bounded window: it appends one row and deletes the oldest past
    ``TRAJECTORY_CAP`` (``harness/subagent.py``, ``relay``). A prefix test cannot
    see that -- eviction breaks ``new[:len(old)] == old`` on EVERY append once the
    window is full -- so the old classifier called a full-cap rotation a
    "replacement" and shipped all 500 rows per job per frame (measured: ~634 KB
    per frame against 6.5 KB for the uncapped shape, on 6 children).

    WHY THE RESULT IS EXACT RATHER THAN APPROXIMATE. The receiver's rule is
    already ``(old + tail)[-CAP:]``, for the plain append branch and this one
    alike. So if ``old`` and ``trajectory`` share a NONEMPTY overlap of ``k`` rows
    at the front of ``trajectory``/back of ``old``, and ``trajectory`` is exactly
    ``CAP`` long, then ``len(old) + len(tail) - CAP == len(old) - k``: the
    receiver's own trim drops precisely the rows before the overlap and lands on
    ``trajectory``. No new wire field, no capability handshake, and an older
    receiver that already trims at the cap reconstructs it without knowing the
    owner evicted anything.

    WHY A STAMP IS ONLY A CANDIDATE. ``_lo_seq`` counts RELAYS, so it locates an
    overlap cheaply but cannot establish one: a restart can reissue stamps, two
    rows can be equal, and an interior edit can leave both endpoints agreeing.
    Every returned tail is therefore backed by one full element-wise comparison of
    the proposed overlap, and an unprovable input returns ``None`` so the caller
    keeps the replacement it has always sent. That is the conservative direction
    on purpose -- a wrong tail ships the WRONG ROWS to a viewer, which is worse
    than shipping too many.

    Refused deliberately, each for its own reason: a window shorter than the cap
    (a front deletion cannot be reconstructed by append+trim, even when every
    surviving row is an equal suffix), an empty or over-cap prior, a zero-length
    or full-length overlap (nothing to append), and a non-integer or non-monotone
    stamp pair. Those all fall back to the existing full replacement.
    """
    if len(trajectory) != _TRAJECTORY_CAP or not 0 < len(old) <= _TRAJECTORY_CAP:
        return None
    tail_start = _trajectory_row_seq(old[-1])
    head_start = _trajectory_row_seq(trajectory[0])
    if tail_start is None or head_start is None:
        return None
    # The stamp distance between the two windows IS the overlap: at the cap the
    # stamps advance by one per retained row, so the row that was last in ``old``
    # sits exactly that far into ``trajectory``.
    overlap = tail_start - head_start + 1
    if not 0 < overlap < len(trajectory) or overlap > len(old):
        return None
    start = len(old) - overlap
    if not (
        all(old[start + i] is trajectory[i] for i in range(overlap))
        or list(old[start:]) == list(trajectory[:overlap])
    ):
        return None
    return list(trajectory[overlap:])


#: Job rows this module has already frozen, by object identity.
#:
#: ``_freeze_job`` is not identity-stable — it always returns a fresh
#: ``model_copy`` — so a row that is already frozen is rebuilt every time it
#: passes through. That is invisible for a row built once per tick, and it is
#: the whole cost for a RELEASED row that :class:`_ReleasedRows` memoised
#: precisely so it would NOT be rebuilt: ``mutate`` re-froze it on the way in
#: and threw the memo's work away.
#:
#: Keyed by ``id()`` and held through a weak VALUE reference, for two reasons
#: that both bite. ``JobState`` is ``frozen=True``, so pydantic gives it a
#: value-based ``__hash__`` that raises ``TypeError`` on a row whose fields
#: include a list (``trajectory``, ``descendant_usage``) — a ``WeakSet`` is not
#: available at all. And identity is what this needs to answer anyway: the
#: question is "is this the very object I froze", not "does it equal one".
#:
#: The weak reference is what makes ``id()`` safe. A raw id set would be a
#: correctness bug, not just a leak: ids are reused after collection, so a
#: fresh unfrozen row could land on a dead entry's id and be waved through
#: unfrozen. Holding a weakref and comparing the REFERENT closes that — a
#: recycled id finds a dead (or different) referent and rebuilds.
#:
#: Not a flag on the model: stamping one would need a real field (wire
#: surface, follower compatibility) or a mutation ``frozen=True`` forbids.
#: A ``WeakValueDictionary`` rather than a plain ``{id: weakref}`` map: its
#: entries share ONE removal callback, where a per-entry ``weakref.ref(job,
#: _release)`` closure allocated a function object (plus its ``__annotate__``
#: on 3.14) FOR EVERY FROZEN JOB. Those closures are GC-tracked and were the
#: third-largest object species in a warm serve heap's canonical state graph
#: (2,000-job fixture: 6,000 objects for 2,000 rows).
_FROZEN_JOBS: "weakref.WeakValueDictionary[int, JobState]" = weakref.WeakValueDictionary()


def _is_frozen_job(job: "JobState") -> bool:
    """Whether THIS object is one :func:`_freeze_job` produced."""
    return _FROZEN_JOBS.get(id(job)) is job


def _mark_frozen_job(job: "JobState") -> None:
    """Record ``job`` as frozen, and drop the entry when it is collected."""
    try:
        _FROZEN_JOBS[id(job)] = job
    except TypeError:  # pragma: no cover — a model that cannot be weak-referenced
        pass


_IMMUTABLE_JOB_SCALARS = (str, int, float, bool, type(None))


def _slim_frozen_job(frozen: "JobState", source: "JobState") -> "JobState":
    """Shrink a frozen row's Pydantic bookkeeping to what it semantically needs.

    ``model_copy(update=values)`` marks EVERY field as set (41 names on
    ``JobState``) — a collector-visible set the full-heap pass CPython runs
    every few minutes walks on every frozen job, and a warm serve holds
    thousands of these rows (8 prewarmed facades). Restoring the SOURCE row's
    ``__pydantic_fields_set__`` keeps ``exclude_unset`` semantics identical to
    the row that was frozen while dropping the set from 41 names to the handful
    the producer set. Separately (a per-row MEMORY saving, not a traversal
    cost: the empty dict is not a tracked traversal in CPython 3.14), an empty
    ``__pydantic_extra__`` dict materialised by ``model_copy`` becomes ``None``
    exactly as on a non-``extra='allow'`` model; a non-empty one is kept
    untouched.
    """
    object.__setattr__(frozen, "__pydantic_fields_set__", set(source.__pydantic_fields_set__))
    if not source.model_extra:
        object.__setattr__(frozen, "__pydantic_extra__", None)
    return frozen


def _freeze_job(job: "JobState") -> "JobState":
    """Detach the owning model and freeze every nested canonical value.

    Returns an already-frozen row UNCHANGED, by identity. Re-freezing one is a
    no-op in effect — every nested value hits ``_freeze_value``'s
    ``_FrozenSequence``/``_FrozenMapping`` arm and comes back as itself — so the
    only thing the rebuild produced was a new shell and the garbage to collect
    it. Skipping it is what lets a memoised released row survive ``mutate``
    with its identity intact, which in turn is what makes ``_jobs_equal``
    recognise an unchanged tick without walking the row.
    """
    if _is_frozen_job(job):
        return job
    values: dict[str, Any] = {}
    for name, value in job.__dict__.items():
        if name in {"usage", "descendant_usage"}:
            continue
        if type(value) in _IMMUTABLE_JOB_SCALARS:
            values[name] = value
        else:
            values[name] = _freeze_value(value)
    values["usage"] = _freeze_usage(job.usage) if job.usage is not None else None
    values["descendant_usage"] = (
        _FrozenSequence(_freeze_frontend_usage(component) for component in job.descendant_usage)
        if job.descendant_usage
        else _EMPTY_FROZEN_SEQUENCE
    )
    for name, value in (job.model_extra or {}).items():
        values[name] = value if type(value) in _IMMUTABLE_JOB_SCALARS else _freeze_value(value)
    frozen = _slim_frozen_job(job.model_copy(update=values), job)
    _mark_frozen_job(frozen)
    return frozen


def freeze_raw_jobs(items: Sequence[Any]) -> tuple["JobState", ...]:
    """Validate and freeze a batch of raw job dicts / ``JobState`` rows.

    Thread-safe and pure with respect to store state so bulk rosters (>32 rows)
    can be validated and frozen off the event loop before being passed to
    ``FrontendStateStore.mutate(jobs=...)`` (where already-frozen ``JobState``
    elements are accepted in O(1) without re-validation or re-freezing).
    """
    frozen: list[JobState] = []
    for item in items:
        if isinstance(item, JobState):
            frozen.append(_freeze_job(item))
        else:
            frozen.append(_freeze_job(JobState.model_validate(item)))
    return tuple(frozen)


def _freeze_detached_job(job: "JobState") -> "JobState":
    """Freeze ``job`` into canonical form while guaranteeing brand-new Pydantic shells.

    Used by :func:`freeze_new_store_state` (and ``FrontendStateStore._freeze_for_install``)
    so installing a caller-owned state — including one derived from ``store.state`` or
    carrying already-frozen ``JobState`` / ``_FrozenUsage`` shells — never shares an
    owning Pydantic instance with the caller, while still sharing immutable retained
    trajectory wrappers.
    """
    if _is_frozen_job(job):
        detached = _public_job(job)
        _mark_frozen_job(detached)
        return detached
    values = {
        name: _freeze_detached_value(value)
        for name, value in job.__dict__.items()
        if name not in {"usage", "descendant_usage"}
    }
    values["usage"] = _freeze_detached_usage(job.usage) if job.usage is not None else None
    values["descendant_usage"] = (
        tuple.__new__(
            _FrozenSequence,
            tuple(_freeze_detached_frontend_usage(component) for component in job.descendant_usage),
        )
        if job.descendant_usage
        else _EMPTY_FROZEN_SEQUENCE
    )
    for name, value in (job.model_extra or {}).items():
        values[name] = _freeze_detached_value(value)
    frozen = _slim_frozen_job(job.model_copy(update=values), job)
    _mark_frozen_job(frozen)
    return frozen


#: Context key for the sync-frame dump, read by
#: :meth:`JobState._serialize_frozen_values`: its presence serves the retained
#: trajectory as an empty list instead of thawing it. A serialization context is
#: the one channel that reaches a nested model's serializer without changing the
#: model's declared shape, and nothing else in this module reads one. See
#: :func:`sync_wire_payload` for the bytes it must not change.
_SYNC_OMIT_TRAJECTORY_KEY: Final[str] = "omit_retained_trajectory"

#: Context key for desktop sync frames (``sync_wire_payload(..., desktop=True)``):
#: omits per-job ``descendant_usage`` and ``usage.cost_components`` during the
#: dump because desktop's ``slim_desktop_job_row`` drops both immediately after
#: (keeping only ``usage.context_tokens`` and ``usage.input_tokens``). Skipping
#: them here avoids thawing/dumping thousands of nested ``Usage`` receipts and
#: keeps unfolded receipts from inflating ``_frame_line_bytes`` on desktop.
_SYNC_OMIT_JOB_USAGE_BREAKDOWN_KEY: Final[str] = "omit_job_usage_breakdown"


class JobState(BaseModel):
    """Read-only job shape used by the existing job widgets.

    ``extra='allow'`` is intentional: retained trajectory fields can grow without
    forcing an older follower to reject a newer runtime. Unknowns stay attached to
    the DTO and survive a round trip rather than being discarded.
    """

    model_config = ConfigDict(extra="allow", frozen=True)

    id: str
    type: str
    status: str = "running"
    queued: bool = False
    label: str = ""
    agent: str = ""
    intent: str = ""
    latest_details: dict[str, Any] | str | None = None
    error_text: str = ""
    result_text: str = ""
    #: Why a restored row reads ``interrupted`` — added with the cut-off
    #: taxonomy (design §4, D3) so the subagent panel can say what stopped the
    #: child rather than only that it stopped. Additive with a ``""`` default,
    #: so an older runtime's row validates and the panel's existing spellings
    #: stay valid; the value is a token from ``incidents.CUT_OFF_CAUSES``.
    cut_off_cause: str = ""
    model_label: str | None = None
    #: The pin the launch resolved, when one did (``None``/``""`` when no pin
    #: chose the child). Carried to follow the runtime's stamp (``AsyncJob``): a
    #: viewer attached to another process builds its rows here, and without
    #: this the band under the child's page could only show the effective
    #: label — exactly the silent substitution the pair exists to render.
    #: ``Optional`` like ``model_label``: the sidecar row of an unpinned child
    #: carries ``None``, and a strict reader must not reject it.
    requested_model_label: str | None = None
    context_window: int | None = None
    usage: Usage | None = None
    # None knowledge marks old runtimes, which still need the legacy pricing path.
    # Explicit UNKNOWN forbids viewers from discovering/pricing independently.
    #
    # THE ROW'S WHOLE-SUBTREE FIGURE, despite the name: its own calls plus every
    # descendant, settled or still running (``harness.jobs.job_subtree_components``,
    # the same rollup the session ledger uses). The name predates nested
    # accounting and stays because it is on the wire and in two shipped clients;
    # a row that showed only the parent's own cents while its scouts spent dollars
    # disagreed with the footer total (session 3463fc25dade: $0.02 on the row,
    # ~$5.5 of Sonnet scouts beneath it). ``direct_cost_knowledge`` is PARTIAL when
    # any part of the subtree is unpriced, so the figure is then a lower bound.
    direct_cost: float | None = None
    direct_cost_knowledge: CostKnowledge | None = None
    start_time: float = 0.0
    started_at: float | None = None
    settled_at: float | None = None
    trajectory: list[dict[str, Any]] = Field(default_factory=list)
    #: How many events the RUNTIME retains for this job, independent of how many
    #: ride this particular frame. The attach snapshot omits trajectories
    #: entirely (see :func:`_job_roster_row`) because a busy session's retained
    #: events exceed the socket's ``_MAX_LINE_BYTES`` and made the session
    #: unopenable; a viewer therefore needs the COUNT before it has the rows,
    #: to say "loading 500 events" rather than "no activity". Runtime-side this
    #: is always ``len(trajectory)``; follower-side it stays the runtime's number
    #: even while the local list is empty or a partial page.
    trajectory_length: int = 0
    # Nested spend (#297): a finished grandchild's usage folds into its root's
    # row here. Without carrying it, follower-side child-cost pricing counted
    # only the direct child while the runtime priced the whole subtree.
    descendant_usage: list[FrontendUsage] = Field(default_factory=list)
    prompt: str | None = None
    agent_role: str | None = None
    effort: str | None = None
    output_tail: str = ""
    output_seq: int = 0
    restored: bool = False
    #: Whether the roster window has RELEASED this row — identity only, no
    #: longer a current roster member.
    #:
    #: THE IDENTITY-VS-MEMBERSHIP SPLIT, deferred on PR #732 and closed here.
    #: ``_jobs`` resolves rows through ``comms.job_rows()``, which hands back
    #: ``_ChildRecord.job_ref`` for children the execution ledger already
    #: swept. That is CORRECT and deliberate — the publish is a viewer's only
    #: handle on a swept child, and simply filtering those rows out drops the
    #: viewer to zero rows and breaks its transcript page (measured by QA on
    #: #732, which is why the owner-side filter in ``tui/app.py`` was never
    #: mirrored here).
    #:
    #: So the row keeps travelling and says what it is instead. A consumer that
    #: needs MEMBERSHIP ("what is on the roster right now") reads this flag; a
    #: consumer that needs IDENTITY ("resolve this child's page") ignores it and
    #: still finds the row.
    #:
    #: NEVER ON THE WIRE: this flag is not serialized into any frame (QA round 1,
    #: Q1 — see :func:`_elide_row_facts_in_place` for the measurement that decided
    #: it, and for the state-level shapes to use when a wire consumer finally needs
    #: it). The ONE writer is :func:`_released_row`; the ONE reader is
    #: ``_ReleasedRows.adopt_from``'s reuse gate, and both are owner-side and
    #: in-process. The perf win this flag was added for is entirely owner-side too
    #: — nothing in the memoisation consults the wire — so a per-row wire key has
    #: nothing to pay for and 25 bytes of a certified ceiling to pay with.
    #:
    #: "On the wire" is exact rather than a hedge, because the flag IS serialized
    #: somewhere (review round 4, V1). :meth:`FrontendStateStore.checkpoint` writes
    #: the canonical state — this flag included — to the session transcript at
    #: every turn end, and ``_restored_state`` reads it back in a later process.
    #: That route deliberately keeps it: it is the store's record of its own
    #: canonical state, not a frame for a peer. Nothing reads the flag there, and
    #: ``_jobs`` re-derives it from ``from_job``/``_released_row`` on the first
    #: refresh after a restore, so a stale ``True`` carried across the process
    #: boundary is overwritten before anything can consult it. Eliding the durable
    #: copy as well is a separate change with its own measurement — see
    #: :func:`_elide_row_facts_in_place`. Both facts are pinned by
    #: ``test_the_durable_checkpoint_carries_the_flag_and_a_restore_rederives_it``.
    #:
    #: WHAT A VIEWER LOSES, exhaustively, because "nothing is hidden" would be
    #: the easier sentence and it is not true (review round 1, S4). Identity,
    #: lineage, terminal outcome, the last progress payload and the accounting
    #: all still travel. What does NOT is the retained window itself
    #: (``trajectory``, keeping only its ``trajectory_length``) and the
    #: live-output tail and its cursor (``output_tail``/``output_seq``) — the
    #: per-tick cost this projection exists to stop paying for a child that is
    #: settled and whose rows are on disk in its own transcript. The signed
    #: ``_RELEASED_ROW_FIELDS`` comment is the authoritative list.
    #:
    #: It is also what makes a long session's tick cost bounded: a released row
    #: is settled and can never emit again, so ``_jobs`` stops rebuilding and
    #: re-freezing it every tick (see ``_RELEASED_ROW_FIELDS``). Without that a
    #: 42-hour session accumulated 48 rows whose retained windows were re-frozen
    #: on a 50 ms coalescer until the loop could not keep up.
    #:
    #: The flag is absent from every WIRE frame — no runtime puts it on the socket
    #: — so a reader looking for it there takes the ``False`` default: the same
    #: path a follower of a runtime that predates it took (``extra='allow'``).
    #: Nothing reads it, so nothing degrades.
    roster_released: bool = False
    # Canonical lineage (U5): the runtime's subagent-comms tree is not itself
    # serializable, but its one fact — who launched whom — is. Stamping the
    # parent's job id (and the child's session/role for the page header) lets
    # a follower rebuild the full parent/peer/child graph from ``state.jobs``
    # alone, so the hierarchy keys navigate the authoritative structure rather
    # than silently doing nothing.
    parent_job_id: str | None = None
    session_id: str | None = None
    #: The child's durable session directory, as a string (``Path`` is not
    #: JSON-native). Projected here for the same reason ``session_id`` is:
    #: the runtime's ``SubagentComms`` registry never crosses the socket, and
    #: the full-page view lazy-loads the child's ``transcript.jsonl`` through
    #: ``comms.session_dir_of(job_id)``. A follower with no directory treated
    #: every child as "no saved transcript" and could show only the 500-event
    #: in-memory trajectory window of a child that had hours of history on
    #: disk. ``None`` from a runtime that predates this field is tolerated —
    #: ``SnapshotSubagentComms`` derives the path from ``session_id`` then.
    session_dir: str | None = None
    #: The deterministic ``subagent-launch:<job_id>`` id of the CURRENT launch
    #: turn, and every launch identity in this lineage mapped to its concise
    #: authored prompt.
    #:
    #: These ride for the same reason ``session_dir`` does, and they are only
    #: load-bearing BECAUSE it does. The full-page view folds the durable launch
    #: turn into the synthetic prompt head by matching a durable row's key
    #: against these (``SubagentView._chronological_entries``); with them empty
    #: it cannot correlate the two and renders BOTH — and the durable copy is
    #: the full role/team/system preamble, not a short line. That was inert
    #: until a follower loaded durable history at all, which is what #669
    #: shipped, so the visible duplicate arrived with it (its review Q1 /
    #: round-1 item 6, deferred there and fixed here).
    #:
    #: ``launch_prompts`` is bounded before it is stamped — see
    #: :data:`JOB_LAUNCH_PROMPT_WIRE_CHARS` for why the bound cannot live at the
    #: wire boundary. It stays a MAPPING rather than collapsing to the current
    #: id: a resumed child's transcript holds one launch turn per collapsed
    #: attempt, and reconciling only the newest leaks every earlier attempt's
    #: preamble (the exact defect runtime-side review round 4 R4-1 fixed).
    #:
    #: Both are absent from a runtime that predates them (``extra='allow'``), and
    #: a follower missing them degrades to rendering the synthetic head plus the
    #: unreconciled durable row — today's behaviour, not a crash.
    launch_message_id: str = ""
    launch_prompts: dict[str, str] = Field(default_factory=dict)
    attempt_aliases: list[str] = Field(default_factory=list)
    # Child plans are detail payloads, not roster metadata. None is unavailable;
    # an empty list is an authoritative clear and must never restore a stale plan.
    todos: list[dict[str, Any]] | None = None
    #: The subagent composer's live facts (docs/SUBAGENT_COMPOSER.md §3.5):
    #: whether the child is mid-provider-call, how many operator/parent steers
    #: sit on its queue, whether a send lands WITHOUT ``resume`` (live or
    #: pending), and whether it is paused (resumable). Three booleans and one
    #: int per row — measured +3,850 B for 50 rows (77 B/row; the whole 50-row
    #: roster is 41.5 kB, 3.96% of the 1 MiB socket line).
    #: Stamped by ``_with_lineage`` from comms; a runtime that predates them
    #: leaves the defaults, which read as "not accepting input".
    streaming: bool = False
    queued_steers: int = 0
    input_ready: bool = False
    paused: bool = False

    @model_validator(mode="before")
    @classmethod
    def _derive_trajectory_length(cls, data: Any) -> Any:
        """Default the retained-event COUNT to the rows the job was built with.

        Only when the caller supplied none. An explicit value is always kept,
        because on a FOLLOWER the two legitimately disagree: the wire snapshot
        carries the runtime's count with an empty list (the rows do not fit the
        frame), and a watched job accumulates only the appends seen since its
        page opened. Deriving unconditionally would replace the runtime's real
        number with the length of whatever partial window happens to be local.
        """
        if isinstance(data, dict) and "trajectory_length" not in data:
            trajectory = data.get("trajectory")
            if isinstance(trajectory, Sequence) and not isinstance(trajectory, (str, bytes)):
                data = {**data, "trajectory_length": len(trajectory)}
        return data

    @model_serializer(mode="wrap")
    def _serialize_frozen_values(
        self, handler: SerializerFunctionWrapHandler, info: SerializationInfo
    ) -> dict[str, Any]:
        # Pydantic's field serializers expect concrete lists/dicts. Thaw only
        # the ephemeral wire copy; canonical state keeps the immutable wrappers.
        #
        # ``_SYNC_OMIT_TRAJECTORY_KEY`` says skip the thaw for the retained
        # trajectory, serving it empty instead: it is the one field here whose size is
        # unbounded (``TRAJECTORY_CAP`` rows, each holding a whole tool result)
        # and the sync-frame builder discards it immediately after the dump. The
        # field keeps both its key and its position, so the frame's bytes are
        # unchanged — see :func:`sync_wire_payload`.
        ctx = info.context or {}
        omit = bool(ctx.get(_SYNC_OMIT_TRAJECTORY_KEY))
        omit_usage_breakdown = bool(ctx.get(_SYNC_OMIT_JOB_USAGE_BREAKDOWN_KEY))
        updates: dict[str, Any] = {}
        for name, value in self.__dict__.items():
            if omit and name == "trajectory":
                updates[name] = []
            elif omit_usage_breakdown and name == "descendant_usage":
                updates[name] = []
            elif (
                omit_usage_breakdown
                and name == "usage"
                and isinstance(value, Usage)
                and value.cost_components
            ):
                # Desktop strips ``cost_components`` immediately after the dump;
                # dropping them before thawing skips walking nested receipts.
                updates[name] = _thaw_model(value.model_copy(update={"cost_components": []}))
            else:
                updates[name] = _wire_value(value)
        mutable = self.model_copy(update=updates)
        if self.model_extra:
            mutable.__pydantic_extra__ = {
                name: _wire_value(value) for name, value in self.model_extra.items()
            }
        return handler(mutable)

    @classmethod
    def from_job(cls, job: Any, *, window: _FrozenSequence | None = None) -> "JobState":
        """Build one roster row, reusing an already-frozen retained row window.

        ``window`` is the caller's frozen retained rows (:class:`_TrajectoryWindows`)
        and it MUST describe this job's current rows — proving that is the caller's
        job, not this one's. Supplying it skips both the per-row copy below and
        ``_freeze_job``'s re-freeze of the same rows, which is what makes a roster
        tick cost the delta rather than the retained window; omitting it keeps the
        full rebuild a one-off reader wants.
        """
        trajectory = []
        if window is None:
            for event in list(getattr(job, "trajectory", None) or []):
                row = _retained_row(event)
                if row is not None:
                    trajectory.append(row)
        details = getattr(job, "latest_details", None)
        if isinstance(details, dict):
            details = copy.deepcopy(details)
        elif details is not None and not isinstance(details, str):
            details = {"progress": str(details)}
        usage = getattr(job, "usage", None)
        if isinstance(usage, dict):
            usage = Usage.model_validate(usage)
        # The row's figure covers its WHOLE subtree, not only its own calls; see
        # the ``JobState.direct_cost`` note for why the wire name is kept.
        row_cost, unknown = job_subtree_cost(
            job, default_model_label=str(getattr(job, "model_label", None) or "")
        )
        descendants = []
        for component in list(getattr(job, "descendant_usage", None) or []):
            if isinstance(component, dict):
                descendants.append(FrontendUsage.model_validate(component))
            elif isinstance(component, Usage):
                descendants.append(FrontendUsage.model_validate(component.model_dump(mode="json")))
        value = cls(
            id=str(getattr(job, "id", "") or ""),
            type=str(getattr(job, "type", "") or ""),
            status=str(getattr(job, "status", "running") or "running"),
            queued=bool(getattr(job, "queued", False)),
            label=str(getattr(job, "label", "") or getattr(job, "agent", "") or ""),
            agent=str(getattr(job, "agent", "") or ""),
            intent=str(getattr(job, "intent", "") or ""),
            latest_details=details,
            error_text=str(getattr(job, "error_text", "") or getattr(job, "error", "") or ""),
            result_text=str(getattr(job, "result_text", "") or getattr(job, "result", "") or ""),
            model_label=getattr(job, "model_label", None),
            requested_model_label=getattr(job, "requested_model_label", None),
            context_window=getattr(job, "context_window", None),
            usage=usage,
            direct_cost=row_cost,
            direct_cost_knowledge=_cost_knowledge(row_cost, unknown),
            start_time=float(
                getattr(job, "start_time", 0.0)
                or getattr(job, "started_at", 0.0)
                or getattr(job, "created_at", 0.0)
                or 0.0
            ),
            started_at=getattr(job, "started_at", None),
            settled_at=getattr(job, "settled_at", None) or getattr(job, "finished_at", None),
            trajectory=trajectory,
            trajectory_length=len(trajectory) if window is None else len(window),
            descendant_usage=descendants,
            prompt=getattr(job, "prompt", None),
            # Recorded on the job at registration beside ``prompt``
            # (``harness/subagent.py``), so it survives for a child whose comms
            # record has been swept: ``_with_lineage`` can then stamp nothing,
            # and this is the only copy of the launch identity left. That is
            # enough on its own for a never-resumed child — the view derives
            # ``{launch_message_id: prompt}`` itself in ``SubagentView.show``.
            launch_message_id=str(getattr(job, "launch_message_id", "") or ""),
            agent_role=getattr(job, "agent_role", None),
            effort=getattr(job, "effort", None),
            output_tail=str(getattr(job, "output_tail", "") or ""),
            output_seq=int(getattr(job, "output_seq", 0) or 0),
            restored=bool(getattr(job, "restored", False)),
            # Carried, not re-derived here: the resolver that sets it
            # (``session/restored_rows.py``) is the one place that knows whether
            # a restored row's outcome came from a record, from the child's own
            # journal, or from nothing at all. Dropping it on the way to the
            # wire is what left the dock unable to say WHY a restored child
            # stopped — and, for a child whose record reads ``completed``, was
            # how the whole resolved row disappeared within a second of the
            # session opening (UX review round 1, U2).
            cut_off_cause=str(getattr(job, "cut_off_cause", "") or ""),
        )
        if window is None:
            return value
        # Attached WITHOUT validation, deliberately. ``trajectory`` is declared
        # ``list[dict[str, Any]]`` and the window is already frozen canonical data
        # (a ``_FrozenSequence`` of ``_FrozenMapping`` rows), so validating it here
        # would re-coerce every row into a fresh dict — measured as the difference
        # between 11.0 ms and 0.09 ms per idle roster tick — and it would hand
        # ``_jobs_equal`` a new object to compare instead of the SAME one, which is
        # what lets an unchanged tick cost nothing to detect.
        return value.model_copy(update={"trajectory": window})


class FrontendModelSpec(ModelSpec):
    """Wire model spec that preserves fields introduced by newer runtimes."""

    model_config = ConfigDict(extra="allow")


class FrontendModelAccess(BaseModel):
    """Whether the session's selected model can actually run on its host.

    ADDITIVE and published by the host that knows the credentials, because the
    truth of it is a fact about a CREDENTIAL STORE, not about the conversation:
    the same session resumed on a machine without the sign-in is genuinely not
    runnable there, and the field must therefore be recomputed by whichever
    host publishes state rather than restored from a checkpoint (see the
    checker's durable fold). ``None`` on the wire means NO CLAIM is made —
    either the host does not compute it, or its credential store could not be
    read, in which case "signed_out" would be an accusation the app failed to
    establish (the same reason ``picker_rows(usable=None)`` shows everything).
    """

    model_config = ConfigDict(extra="allow")

    #: ``ok`` — the selected provider is usable here; ``signed_out`` — it is
    #: not (no stored row, no env key). One word, so a renderer branches on a
    #: value rather than parsing a sentence.
    state: Literal["ok", "signed_out", "temporarily_unavailable"]
    #: Additive native-access vocabulary. Older clients keep reading ``state``;
    #: updated clients distinguish borrow convergence/refusal from local logout.
    #: No holder row alone can produce ``effective_borrow``.
    effective_state: (
        Literal[
            "local",
            "eligible_borrow_unverified",
            "effective_borrow",
            "expired",
            "pending",
            "owner_unavailable",
            "withdrawn",
            "device_bound",
            "absent",
        ]
        | None
    ) = None

    @field_validator("effective_state", mode="before")
    @classmethod
    def _public_borrow_phase(cls, value: Any) -> Any:
        # Current AND released readers understand effective_borrow, not a new
        # held phase. Internal policy retains the distinction and original lease
        # timestamps; the public claim is only that this grant remains usable.
        if value == "awaiting_handback":
            # The OWNER waiting for a renewing node to hand back a lent login
            # (mesh-credential-renewal R4). Released readers know no such phase;
            # the nearest honest one is "not usable until another device answers",
            # and ``owner_label`` carries that device's name.
            return "owner_unavailable"
        return "effective_borrow" if value == "held_offline" else value

    #: Keyless borrow context, explicitly historical. A failed/expired reading
    #: retains the last successful grant's bound but NEVER marks it usable.
    #: Epoch seconds; None means this process has not observed that fact.
    owner_device: str = ""
    owner_label: str = ""
    observed_at: float | None = None
    last_grant_at: float | None = None
    last_grant_expires_at: float | None = None
    #: The selected model's provider id (``anthropic``), not a display name.
    provider: str
    #: The provider's human name for the band's sentence ("Not signed in to
    #: Anthropic"). Carried rather than looked up client-side because the wire
    #: has no provider registry, and a client inventing one is how the two
    #: surfaces start describing one situation with two vocabularies.
    label: str


def model_access_claim(
    selector: str | None,
    usable: Collection[str] | None,
    *,
    saved: Collection[str] | None = None,
) -> FrontendModelAccess | None:
    """The claim a host publishes for ``selector``, or ``None`` for "no claim".

    ONE spelling of the mapping, shared by every publishing host, so the TUI and
    a serve-side runtime cannot describe the same store with two answers: the
    inputs are the session's selector (``provider/model_id``) and the WIDE
    usable-providers set (``ProviderController.usable_providers`` — keyless
    locals included, because that is the set the pickers filter by).

    ``None`` in either input is "cannot tell": a selectorless session has no
    model to speak about, and an unreadable store must not present as
    ``signed_out`` (an accusation nobody established).
    """
    if not selector or usable is None:
        return None
    from local_operator.providers.registry import get_provider_definition

    provider = selector.partition("/")[0]
    definition = get_provider_definition(provider)
    return FrontendModelAccess(
        state=(
            "ok"
            if provider in usable
            else (
                "temporarily_unavailable"
                if saved is not None and provider in saved
                else "signed_out"
            )
        ),
        provider=provider,
        label=definition.name if definition is not None else provider,
    )


class FrontendUsage(Usage):
    """Lossless wire usage, including future cost component metadata."""

    model_config = ConfigDict(extra="allow")


_RECEIPT_SCALARS = frozenset({str, int, bool, type(None)})


def _receipt_key(row: Any) -> bytes | None:
    """Exact detached key for a flat wire receipt; validate everything else as usual.

    The follower receives the rolling usage window on every accounting tick. A
    Python dict comparison conflates 1, True and 1.0 in future fields, and the
    producer or a subscriber can mutate the input dict after publication. Only
    key values that JSON represents losslessly, including empty component lists.
    """
    if type(row) is not dict:
        return None
    for name, value in row.items():
        if type(name) is not str:
            return None
        kind = type(value)
        if kind in _RECEIPT_SCALARS or (kind is list and not value):
            continue
        if kind is not float or not math.isfinite(value):
            return None
    try:
        return to_json(row)
    except (ValueError, OverflowError):
        return None


class _FrozenUsage(Usage):
    """Usage-compatible immutable value retained inside a shared job snapshot."""

    model_config = ConfigDict(extra="allow", frozen=True)

    @model_serializer(mode="wrap")
    def _serialize_frozen_values(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # Through the base helper: a subclass serializer REPLACES ``Usage``'s own
        # rather than composing with it, so the unset ``at_ms`` would come back as
        # a null on every frozen usage — which is the shape the attach frame's
        # worst case is made of.
        return _omit_unset_usage_stamp(handler(_thaw_model(self)))


class _FrozenFrontendUsage(FrontendUsage):
    """FrontendUsage-compatible immutable descendant accounting value."""

    model_config = ConfigDict(extra="allow", frozen=True)

    @model_serializer(mode="wrap")
    def _serialize_frozen_values(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # Same reason as ``_FrozenUsage`` above.
        return _omit_unset_usage_stamp(handler(_thaw_model(self)))


def _thaw_model(value: BaseModel) -> BaseModel:
    updates: dict[str, Any] = {}
    for name, item in value.__dict__.items():
        wired = _wire_value(item)
        if wired is not item:
            updates[name] = wired
    extra = value.model_extra
    new_extra: dict[str, Any] | None = None
    if extra:
        changed_extra = False
        candidate_extra: dict[str, Any] = {}
        for name, item in extra.items():
            wired = _wire_value(item)
            if wired is not item:
                changed_extra = True
            candidate_extra[name] = wired
        if changed_extra:
            new_extra = candidate_extra
    if not updates and new_extra is None:
        return value
    mutable = value.model_copy(update=updates)
    if new_extra is not None:
        mutable.__pydantic_extra__ = new_extra
    return mutable


_FROZEN_USAGE_ALL_ATOMIC_PRIVATES: Final[bool] = all(
    attr.default_factory is None
    and (attr.default is None or type(attr.default) in _ATOMIC_FREEZE_TYPES)
    for cls in (_FrozenUsage, _FrozenFrontendUsage)
    for attr in cls.__private_attributes__.values()
)
_FROZEN_USAGE_PRIVATE_DEFAULTS: Final[
    dict[type[_FrozenUsage] | type[_FrozenFrontendUsage], dict[str, Any]]
] = (
    {
        cls: {name: attr.default for name, attr in cls.__private_attributes__.items()}
        for cls in (_FrozenUsage, _FrozenFrontendUsage)
    }
    if _FROZEN_USAGE_ALL_ATOMIC_PRIVATES
    else {}
)


def _clone_frozen_usage(
    value: Usage,
    target_cls: type[_FrozenUsage] | type[_FrozenFrontendUsage],
    *,
    detach: bool = False,
    preserve_private: bool = False,
) -> Any:
    """Fast exact-type constructor for ``_FrozenUsage`` / ``_FrozenFrontendUsage``.

    Avoids Pydantic's ``model_validate`` / ``model_construct`` +
    ``init_private_attributes`` overhead across tens of thousands of receipt
    components while freezing every non-atomic field and preserving
    ``model_fields_set`` and private-attribute defaults identically.
    """
    obj = object.__new__(target_cls)
    src_dict = value.__dict__
    new_dict = src_dict.copy()
    freeze_item = _freeze_detached_value if detach else _freeze_value
    for name, item in src_dict.items():
        if item is not None and type(item) not in _ATOMIC_FREEZE_TYPES:
            if name == "cost_components":
                if not item:
                    new_dict[name] = _EMPTY_FROZEN_SEQUENCE
                elif detach:
                    new_dict[name] = tuple.__new__(
                        _FrozenSequence,
                        tuple(_freeze_detached_value(component) for component in item),
                    )
                else:
                    new_dict[name] = _freeze_value(item)
            else:
                new_dict[name] = freeze_item(item)
    object.__setattr__(obj, "__dict__", new_dict)
    extras = value.__pydantic_extra__
    object.__setattr__(
        obj,
        "__pydantic_extra__",
        {name: freeze_item(item) for name, item in extras.items()} if extras else None,
    )
    object.__setattr__(obj, "__pydantic_fields_set__", set(value.__pydantic_fields_set__))
    if preserve_private:
        priv = value.__pydantic_private__
        object.__setattr__(
            obj,
            "__pydantic_private__",
            {name: _detach_safe(item) for name, item in priv.items()} if priv is not None else None,
        )
    elif _FROZEN_USAGE_ALL_ATOMIC_PRIVATES:
        object.__setattr__(
            obj, "__pydantic_private__", _FROZEN_USAGE_PRIVATE_DEFAULTS[target_cls].copy()
        )
    else:  # pragma: no cover — fallback if a future PrivateAttr uses default_factory/no default
        priv_defaults: dict[str, Any] = {}
        for name, attr in target_cls.__private_attributes__.items():
            if attr.default_factory is not None:
                priv_defaults[name] = attr.default_factory()  # type: ignore[call-arg]
            elif attr.default is not PydanticUndefined:
                priv_defaults[name] = copy.deepcopy(attr.default)
        object.__setattr__(obj, "__pydantic_private__", priv_defaults)
    return obj


def _clone_frozen_usage_shell(value: _FrozenUsage | _FrozenFrontendUsage) -> Any:
    """Clone an already-frozen usage shell without sharing owning models or mutable values."""
    obj = object.__new__(type(value))
    new_dict: dict[str, Any] = {}
    for name, item in value.__dict__.items():
        item_type = type(item)
        if item is None or item_type in _ATOMIC_FREEZE_TYPES or item_type is _FrozenMapping:
            new_dict[name] = item
        elif item_type is _FrozenSequence:
            if name == "cost_components" and item:
                new_dict[name] = tuple.__new__(
                    _FrozenSequence,
                    tuple(_detach_value(component) for component in item),
                )
            else:
                new_dict[name] = item
        else:
            new_dict[name] = _detach_value(item)
    object.__setattr__(obj, "__dict__", new_dict)
    extras = value.__pydantic_extra__
    object.__setattr__(
        obj,
        "__pydantic_extra__",
        {name: _detach_value(item) for name, item in extras.items()} if extras else None,
    )
    object.__setattr__(obj, "__pydantic_fields_set__", set(value.__pydantic_fields_set__))
    priv = value.__pydantic_private__
    object.__setattr__(
        obj,
        "__pydantic_private__",
        {name: _detach_value(item) for name, item in priv.items()} if priv is not None else None,
    )
    return obj


def _freeze_usage(value: Usage) -> _FrozenUsage:
    if isinstance(value, _FrozenUsage):
        return value
    if type(value) is Usage:
        return _clone_frozen_usage(value, _FrozenUsage)
    frozen = _FrozenUsage.model_validate(value.model_dump(mode="python"))
    updates = {name: _freeze_value(item) for name, item in frozen.__dict__.items()}
    for name, item in (frozen.model_extra or {}).items():
        updates[name] = _freeze_value(item)
    return _slim_frozen_usage_extra(frozen.model_copy(update=updates))


def _freeze_detached_usage(value: Usage) -> _FrozenUsage:
    if type(value) is _FrozenUsage:
        return _clone_frozen_usage(value, _FrozenUsage, detach=True, preserve_private=True)
    if isinstance(value, _FrozenUsage):
        return copy.deepcopy(value)
    if type(value) is Usage:
        return _clone_frozen_usage(value, _FrozenUsage, detach=True)
    frozen = _FrozenUsage.model_validate(value.model_dump(mode="python"))
    updates = {name: _freeze_detached_value(item) for name, item in frozen.__dict__.items()}
    for name, item in (frozen.model_extra or {}).items():
        updates[name] = _freeze_detached_value(item)
    return _slim_frozen_usage_extra(frozen.model_copy(update=updates))


def _slim_frozen_usage_extra(value: Any) -> Any:
    """Drop the empty ``__pydantic_extra__`` dict Pydantic materialises for ``extra='allow'`` shells."""
    if not getattr(value, "__pydantic_extra__", None):
        object.__setattr__(value, "__pydantic_extra__", None)
    return value


def _freeze_frontend_usage(value: FrontendUsage) -> _FrozenFrontendUsage:
    if isinstance(value, _FrozenFrontendUsage):
        return value
    if type(value) is FrontendUsage:
        return _clone_frozen_usage(value, _FrozenFrontendUsage)
    frozen = _FrozenFrontendUsage.model_validate(value.model_dump(mode="python"))
    updates = {name: _freeze_value(item) for name, item in frozen.__dict__.items()}
    for name, item in (frozen.model_extra or {}).items():
        updates[name] = _freeze_value(item)
    return _slim_frozen_usage_extra(frozen.model_copy(update=updates))


def _freeze_detached_frontend_usage(value: FrontendUsage) -> _FrozenFrontendUsage:
    if type(value) is _FrozenFrontendUsage:
        return _clone_frozen_usage(value, _FrozenFrontendUsage, detach=True, preserve_private=True)
    if isinstance(value, _FrozenFrontendUsage):
        return copy.deepcopy(value)
    if type(value) is FrontendUsage:
        return _clone_frozen_usage(value, _FrozenFrontendUsage, detach=True)
    frozen = _FrozenFrontendUsage.model_validate(value.model_dump(mode="python"))
    updates = {name: _freeze_detached_value(item) for name, item in frozen.__dict__.items()}
    for name, item in (frozen.model_extra or {}).items():
        updates[name] = _freeze_detached_value(item)
    return _slim_frozen_usage_extra(frozen.model_copy(update=updates))


def effective_identity_for(
    *, active_agent: str, team: str, manager: str = "", team_in_force: bool | None = None
) -> dict[str, str]:
    """WHO is answering this session, from its two slots — THE rule (#2014).

    One implementation for every producer of the field: the live session
    (:attr:`Session.effective_identity`, ``local_operator/session/session.py``)
    and the OWNERLESS paths that have no runtime to ask — ``AttachedSession``'s
    cold constructors and ``cold_model.synthesise_cold_state``. Two copies of
    this rule is the disease issue #2014 cures, and a cold pane answering
    differently from the warm session it is about to attach to is the same
    confusion one frame later.

    ``team_in_force`` is the AUTHORITY, and it is a bool rather than the name on
    purpose (design round 1, D7): a team whose name reads ``""`` — a reduced
    double, a malformed registry row — is still a team in force, and deciding on
    the name would publish it as a plain profile attach while ``/agent`` is
    still refused. ``None`` means "the caller only has the name" and falls back
    to ``bool(team)``; the live session and the cold restore both pass the bool.
    ``team`` is the name of that team in force, never merely a name on disk: a
    carried unresolved team name is deliberately not passed, because it is not a
    team anything is speaking as (the sentinel that means "a host older than
    this field" is the empty dict, which no producer here emits).

    ``manager`` is the team's manager role, and may be empty — a nameless team,
    or a cold open whose registry lookup was best-effort — in which case the
    TEAM names itself as the speaker rather than nothing naming it.

    ``role_of_speaker`` is ``"manager"`` exactly when a team is in force, so it
    is the key a client reads to tell a team's manager from an attached profile;
    nothing attached is the explicit empty statement.
    """
    in_force = bool(team) if team_in_force is None else team_in_force
    if in_force:
        return {"speaker": manager or team, "team": team, "role_of_speaker": "manager"}
    return {"speaker": active_agent, "team": "", "role_of_speaker": ""}


def effort_displacement(selected: Any, effective: Any, chosen: str | None = None) -> dict[str, str]:
    """The chosen reasoning level that is NOT in force on the serving model.

    A fallback may serve at a level other than the one the conversation chose,
    for two different reasons that read identically on a status band and must
    not be silent either way: the chain entry pins a level of its own (the
    operator's config says the rescue route runs at ``high``), or the target's
    ladder cannot express the choice and ``spec_for_target`` clamps it. In both
    cases the band's effort segment correctly names the level IN FORCE — that
    is its job — so the divergence has to be stated somewhere else or the user
    watches ``max`` become ``high`` with no explanation.

    ``chosen`` is the CONVERSATION's choice (``Session.chosen_effort``), passed
    separately because the selected spec may be a route that cannot express it
    and then carries ``None``/a clamp itself. ``None`` means "read it off the
    selected spec", which is the honest answer for an ownerless frame (a cold
    catalogue row) that has no session to ask.

    Returns ``{}`` when there is nothing to report: no level was chosen (a
    model's seed is not a choice), or the serving spec is on exactly the chosen
    level. Otherwise a five-key statement, all short strings:

    * ``chosen`` — the level the conversation owns;
    * ``effective`` — the level in force on the serving spec, ``""`` when that
      spec exposes no level (the provider's own default, or no effort knob);
    * ``selected`` / ``serving`` — ``provider/model_id`` labels for the two;
    * ``note`` — the sentence a surface renders, composed HERE so the TUI, the
      desktop strip and any other client cannot word one fact three ways.

    The sentence names the level in force first and then the level that comes
    back, which is the pair a user needs to decide whether to wait or re-pick:
    ``Effort: high on anthropic/claude-sonnet-5-5; max resumes on
    deepseek/deepseek-flash.`` Design review round 1 (D1) preferred this to the
    first wording's ``returns with``, whose missing subject left the reader to
    infer that the MODEL returns rather than the effort. A same-model route
    (the quota walk can pin one model at a lower level) reads ``Effort: medium
    on openai/gpt-6.1-sol; you chose high.``
    """

    def _level(spec: Any) -> str:
        return str(getattr(spec, "reasoning_effort", "") or "").strip().lower()

    def _label(spec: Any) -> str:
        provider = str(getattr(spec, "provider", "") or "")
        model_id = str(getattr(spec, "model_id", "") or "")
        return f"{provider}/{model_id}" if provider and model_id else model_id

    # ``in_force`` is the LEVEL; the ``effective`` SPEC stays the parameter —
    # shadowing it with its own level was a real bug here (the first draft
    # reassigned it before ``_label`` read the spec and composed an empty
    # serving label, so every displacement answered "nothing to report").
    in_force = _level(effective)
    if chosen is None:
        chosen_level = _level(selected)
        # A SEED IS NOT A CHOICE. ``build_model_spec`` sets both fields to the
        # same value and they diverge only when a level is picked (the
        # documented contract ``_carried_effort`` reads as "a choice"). Without
        # this guard a fallback would report the boot model's own seed as a
        # preference the user never expressed — inventing a level and then
        # mourning it.
        chosen_default = (
            str(getattr(selected, "reasoning_default_effort", "") or "").strip().lower()
        )
        if not chosen_level or chosen_level == chosen_default:
            return {}
    else:
        # Callers that hold the session's own choice (the journal-backed
        # ``Session.chosen_effort``) have already done that discrimination; an
        # explicit empty value is "nothing chosen", never "read the spec".
        chosen_level = str(chosen).strip().lower()
        if not chosen_level:
            return {}
    if chosen_level == in_force:
        return {}
    selected_label = _label(selected)
    serving_label = _label(effective)
    if not serving_label:
        return {}
    level_in_force = in_force or "the model's own default"
    if serving_label != selected_label:
        note = (
            f"Effort: {level_in_force} on {serving_label}; "
            f"{chosen_level} resumes on {selected_label}."
        )
    else:
        note = f"Effort: {level_in_force} on {serving_label}; you chose {chosen_level}."
    return {
        "chosen": chosen_level,
        "effective": in_force,
        "selected": selected_label,
        "serving": serving_label,
        "note": note,
    }


#: ``AttentionStore`` state keys that never ride the attach frame: ADR 0009's
#: per-run routing facts, read only by surfaces that query ``attention.db``
#: themselves. See ``FrontendSessionState._attention_wire``.
ATTACH_FRAME_ATTENTION_OMITTED_KEYS: frozenset[str] = frozenset({"origin", "needs_user"})


def attach_frame_attention(value: Any) -> Any:
    """``value`` minus :data:`ATTACH_FRAME_ATTENTION_OMITTED_KEYS` — the attach projection.

    ONE function every attach write path calls, because no single pydantic hook
    covers them all: construction and the follower ``apply`` run the
    ``FrontendSessionState`` field validator, but the publisher's live refresh
    (``FrontendStateStore.mutate``) validates per field through a bare
    ``TypeAdapter`` and installs with ``model_copy`` — neither runs the model
    validator — and the desktop bridge builds its local frames from raw
    ``AttentionStore.state`` (review round 3, R3-1/R3-2). Why the keys stay off:
    ``FrontendSessionState._attention_wire``. Non-dicts and dicts without the
    keys come back as the same object, so the common path allocates nothing.
    """
    if isinstance(value, dict) and any(key in value for key in ATTACH_FRAME_ATTENTION_OMITTED_KEYS):
        return {
            key: item
            for key, item in value.items()
            if key not in ATTACH_FRAME_ATTENTION_OMITTED_KEYS
        }
    return value


@dataclass(frozen=True, slots=True)
class _LiveText:
    """One immutable extent of the current answer, not a string rebuilt per token.

    Only the owning store appends. A worker serializing an earlier capture
    reads at most its end, even if the same message has continued or ended.
    """

    message_id: str
    parts: list[str]
    end: int

    def append(self, delta: str) -> _LiveText:
        if not delta:
            return self
        self.parts.append(delta)
        return _LiveText(self.message_id, self.parts, self.end + 1)

    def __deepcopy__(self, memo: dict[int, Any]) -> _LiveText:
        # A public clone owns its storage and can never inspect a later token.
        return _LiveText(self.message_id, self.parts[: self.end], self.end)


def _resume_live_text(live: list[dict[str, Any]], message_id: str) -> _LiveText | None:
    """Recover a desktop relay's first append basis from the owner's seed."""
    for item in reversed(live):
        kind = item.get("type")
        if kind not in {"message_start", "message_update"}:
            continue
        message = item.get("message") or {}
        if message.get("id") != message_id:
            return None
        if kind == "message_start":
            return _LiveText(message_id, [], 0)
        body = "".join(
            block["text"]
            for block in message.get("content", [])
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
        if body:
            return _LiveText(message_id, [body], 1).append(item.get("delta", ""))
        envelope = item.get("inline_ui")
        rows = envelope.get("messages") if isinstance(envelope, dict) else None
        overlay = rows.get(message_id) if isinstance(rows, dict) else None
        delta = item.get("delta")
        if isinstance(overlay, dict) and isinstance(delta, str) and overlay.get("text") == delta:
            # A marked owner can attest even an empty projected widget basis.
            return _LiveText(message_id, [delta], 1)
        # Legacy owners keep a start AND just the last delta. Neither their
        # chunk nor anything appended to it can attest the missing prefix.
        return None
    return None


def _base_live_inline_ui(sidecar: dict[str, Any] | None) -> dict[str, Any] | None:
    """Keep local ``_live_inline_ui`` free of optional placements and null-only rows."""
    if sidecar is None:
        return None
    filtered = filter_image_grid_carrier(
        filter_provider_carrier({"inline_ui": sidecar}, capable=False), capable=False
    )
    return strip_null_inline_ui_rows(filtered.get("inline_ui"))


class FrontendSessionState(BaseModel):
    """Versioned JSON-safe source of truth for one standard terminal UI."""

    model_config = ConfigDict(extra="allow")

    # Owned by the same immutable cut as live_events; never in a generic dump.
    # ``_live_inline_ui`` is base-only (no ``provider-login`` placements or
    # null-only rows) for local consumers such as TUI reconnect seeds;
    # ``_live_inline_ui_provider`` keeps the full provider-bearing seed for
    # :func:`sync_wire_payload` when serving negotiated wire viewers.
    _live_inline_ui: dict[str, Any] | None = PrivateAttr(default=None)
    _live_inline_ui_provider: dict[str, Any] | None = PrivateAttr(default=None)
    _live_text: _LiveText | None = PrivateAttr(default=None)
    _live_ordinal: int = PrivateAttr(default=0)

    state_version: int = FRONTEND_STATE_VERSION
    session_id: str
    epoch: str
    sequence: int = 0
    checkpoint_id: str | None = None
    cwd: str = ""
    conversation_title: str = ""
    conversation_title_user_set: bool = False
    #: True while the session is a FORK still wearing its parent's title. The
    #: band/tab tag rides on the SAME refresh as the name so a rename that
    #: clears the session flag reaches every frontend in the same frame —
    #: without it a follower's snapshot could not heal a stale `[fork]` tab
    #: (review round 1, R1). `extra="allow"` keeps older readers tolerant of
    #: the new field, and `getattr` at the source keeps a reduced facade
    #: (embedded SDK, test double) from failing the whole refresh.
    conversation_title_forked: bool = False
    goal: str = ""
    #: NEW. "" (none) | "active" | "done". `done` coexists with a non-empty
    #: `goal` ONLY between the judge's ACHIEVED verdict and the chip's dismissal:
    #: the pairing is what lets a surface strike the objective it is still
    #: showing, rather than having to forget it to stop displaying it.
    goal_status: str = ""
    #: Optimistic concurrency, NOT authority. An old or read-only owner cannot
    #: offer in-place editing, even if it publishes the goal lifecycle.
    goal_edit_revision: str | None = None
    #: A live owner that implements guarded lifecycle commands publishes the
    #: current slot even when empty or done. Never infer this from goal text.
    goal_control_revision: str | None = None
    #: NEW. The live judge's state (see `GoalJudgeState.to_wire`).
    #:
    #: Annotated with a SUBSCRIPTED ``dict[str, Any]`` ON PURPOSE, and the reason
    #: is the guard rather than the type: the attach-frame guard derives the
    #: field set it polices from the ANNOTATION STRING (`_collection_fields`),
    #: so a bare ``dict | None`` would make this field invisible to the check
    #: that exists to stop exactly this class of field — while its bytes would
    #: still ride the frame. The subscript is what forces the explicit
    #: size-policy review `attention`'s own comment asks for.
    goal_judge: dict[str, Any] | None = None
    #: NEW. Settled goals, newest first, at most `GOAL_HISTORY_MAX` entries —
    #: bounded at ENTRY by the record and yielded at the WIRE by
    #: `_bound_goal_record_in_place` when the frame it would ride is full.
    goal_history: list[dict[str, Any]] = Field(default_factory=list)
    #: NEW. The entries were dropped by the WIRE bound, not absent. Mirrors
    #: `model_catalogue_truncated`, which exists for this exact lie: a pane that
    #: silently under-reports the history reads as "no completed goals", which
    #: is the bug the flag exists to prevent.
    goal_history_truncated: bool = False
    active_agent: str = ""
    active_team: str = ""
    #: WHO is answering, as ONE statement (issue #2014):
    #: ``{"speaker", "team", "role_of_speaker"}``. The two fields above are
    #: the state a client can see; this is the rule applied to it, produced by
    #: ``Session.effective_identity`` so a surface can paint "who you are
    #: talking to" without re-deriving that an attached team outranks an
    #: attached profile. A dict rather than three scalars because the three
    #: halves are one fact and a client should not be able to see two of them
    #: disagree; ``{}`` means a host that predates the field (the pre-#2014
    #: mixed state), never "nobody".
    #:
    #: Bounded by its own shape: three short identifiers, replaced (never
    #: appended) on every refresh, so it cannot grow with conversation length
    #: or child count — the classification this frame guard asks for.
    #:
    #: ONE CAVEAT a client must read rather than infer (design round 1, D9): the
    #: session CATALOGUE row (``cold_model.synthesise_cold_state``) publishes the
    #: empty statement deliberately, because that frame reports no attachment at
    #: all — it sets neither ``active_team`` nor ``active_agent``. A client that
    #: needs the stored binding before a runtime engages reads the row's own
    #: ``team``/``agent`` pair, then switches to this field on the first frame
    #: from a session (attached or cold-pane), which always carries all three
    #: keys.
    effective_identity: dict[str, str] = Field(default_factory=dict)
    #: Published ONLY after Layer-1 location consent is granted and ONLY for remote
    #: mobile/web capture; local Mac GPS never writes here. Never contains lat/lng.
    location_prompt: dict[str, Any] | None = None
    selected_model: FrontendModelSpec | None = None
    effective_model: FrontendModelSpec | None = None
    #: The chosen reasoning level a fallback is NOT honouring, or ``{}``.
    #:
    #: ADDITIVE, and the sibling of ``selected_model``/``effective_model``
    #: rather than a fourth way to read them: the two specs already carry the
    #: two levels, and this field exists because the DIFFERENCE is the fact a
    #: user needs and no client could state it honestly without re-deriving
    #: which of the two is a choice (see :func:`effort_displacement`). The
    #: sentence is composed server-side so every surface says one thing.
    #:
    #: Bounded by its shape: five short strings, replaced (never appended) on
    #: every refresh — the same classification ``effective_identity`` carries.
    #: ``{}`` is the ordinary value and also what an older backend omits.
    effort_displacement: dict[str, str] = Field(default_factory=dict)
    #: "Can the model this session is on actually run here" — see
    #: :class:`FrontendModelAccess`. ``None`` = no claim (a host that does not
    #: publish it, or one whose store could not be read); old clients ignore
    #: the key, and this client renders nothing for ``None``.
    model_access: "FrontendModelAccess | None" = None
    #: Whether Saver is ON for this session — the session's own state.
    #:
    #: Declared rather than left to ``extra="allow"``: a follower cannot inspect
    #: the owner's session, its settings or its Radient credential, so a badge
    #: derived locally would be a second, divergent answer. ``False`` is the
    #: ordinary value and also what an older backend publishes by omitting it.
    #:
    #: This is NOT "the next request will splice": that needs the account's
    #: balance, which is a per-request network fact read at enable and on the
    #: turn. Reporting it here made the badge claim ON for a request the gate
    #: refused and OFF for one it served (review M3 / UX U3), so the field now
    #: carries the setting the user sees, from ``command.saver_state``.
    saver_on: bool = False
    #: The LIVE tool-approval gate of the owning runtime: ``"auto"``, ``"ask"``,
    #: or ``""`` when no runtime gate has stated one (a facade with no serving
    #: handle, an old owner). Canonical rather than derived because the gate
    #: (``ServingSessionHandle._auto_approve``) lives in the owner process: the
    #: desktop's ``/approvals`` picker and composer mode chip read it through
    #: ``command-entities?command=approvals`` and had nothing to show (PR #4558
    #: review X1). Published from the handle's ``_notify`` seam, which follows
    #: every gate mutation, so it cannot lag a switch. Empty means UNKNOWN —
    #: never read it as ``ask``.
    approval_mode: str = ""
    #: The session's own tri-state override (``None`` follows the global setting
    #: and the agent's pin), so a surface can say WHY Saver is on or off.
    last_usage: FrontendUsage | None = None
    usage_components: list[FrontendUsage] = Field(default_factory=list)
    context_tokens: int | None = None
    context_is_estimate: bool | None = None
    context_window: int | None = None
    context_breakdown: dict[str, int] | None = None
    cumulative_parent_cost: float | None = None
    child_costs: dict[str, float] = Field(default_factory=dict)
    # Whole manager ledger, not a sum of visible rows: live descendants, folded
    # attempts and retained-away jobs all belong here exactly once. Optional
    # knowledge distinguishes legacy checkpoints from an explicitly empty ledger.
    # Same ledger walk as subagent_cost; retain across parent-only refreshes.
    subagent_basis_micro: dict[str, int] | None = None
    subagent_funding_micro: dict[str, int] | None = None
    subagent_cost: float | None = None
    subagent_cost_knowledge: CostKnowledge | None = None
    cost_knowledge: CostKnowledge = CostKnowledge.UNKNOWN
    #: The published per-channel spend object (design §5.1): what every surface
    #: reads for channel money. Additive and optional — absent on an old
    #: runtime, and an old reader ignores it (``extra="allow"``), keeping this
    #: wire change safe in both directions.
    spend_channels: FrontendSpendChannels | None = None
    streaming: bool = False
    generation: int = 0
    #: How the last logical turn ended, for a viewer that dropped mid-turn and
    #: rebinds after it settled. ``live_events`` is emptied at ``agent_end``, so
    #: the real end is not in the snapshot; without this a rebind cannot tell
    #: aborted from completed and would synthesise ``aborted=True`` (today's
    #: false "interrupted"). ``""`` is the wire default and the old-runtime
    #: value — treat as aborted. Additive; extra="allow" keeps older readers
    #: tolerant. One value per user prompt, not per compaction continuation.
    last_turn_outcome: Literal["completed", "aborted", "error", ""] = ""
    #: The rendered reason for a cut-off last turn, mirrored beside
    #: ``last_turn_outcome`` for the same reason that field exists: a viewer
    #: that dropped mid-turn rebinds after the real end is gone from
    #: ``live_events``, and without this it can only synthesise the CLASS
    #: placeholder ``"turn failed"`` (or blame the user for a cancel they never
    #: made). Additive; ``""`` is the old-runtime value and means "no reason
    #: was recorded", which is exactly what it is.
    last_turn_cut_off: str = ""
    activity_started_at: float | None = None
    #: Which kind of work the working line is naming, and when that kind began.
    #:
    #: The terminal's band and the phone's working line both key their elapsed
    #: number to the PHASE (`thinking`/`responding`/`composing`/`running`) rather
    #: than to the label, because a batch shedding a call or a tool name arriving
    #: in fragments must not restart a clock that answers "has this been stuck".
    #: That phase zero lived only in whoever built the widget, so a frontend that
    #: joined mid-turn counted from its own arrival — the operator's report
    #: names the thinking indicator as well as the tool row, which a per-call
    #: stamp alone cannot fix. `running` is folded here too, but its clock is
    #: still taken from the live cards themselves (the oldest of their starts),
    #: which is a finer anchor than any phase edge.
    #:
    #: ``""`` is "no phase": the turn has not started, or has ended, and a
    #: frontend must not match it against anything it derives.
    activity_phase: str = ""
    activity_phase_started_at: float | None = None
    #: ``tool_call_id -> started_at_epoch`` for the calls executing RIGHT NOW.
    #:
    #: Folded from ``ToolExecutionStartEvent.started_at_epoch`` so a frontend
    #: that attaches mid-turn can seed a live row's clock from the call's true
    #: age instead of its own arrival. Keyed by call rather than as one scalar
    #: because a batch has several: the row and the band must agree on ONE
    #: anchor, and only the per-call map can tell them what the oldest live
    #: call's age actually is.
    #:
    #: TRANSIENT by construction and bounded by the live batch: an entry is
    #: popped by the call's own end and the whole map is cleared at
    #: ``agent_start``/``agent_end``, so it neither grows with the conversation
    #: nor outlives the turn. A call whose producer sent no epoch is present
    #: with ``None`` rather than stamped with the fold instant — see
    #: ``_fold_live_tool_starts``. It is stripped from the durable checkpoint
    #: for the same reason ``live_events`` is: there is nothing to restore.
    #:
    #: ``float | None``, and the ``None`` is load-bearing rather than sloppy:
    #: this map is asked TWO different questions — "when did this call start"
    #: (a float, or nothing to count from) and "has this call started at all"
    #: (membership). Answering the second by absence conflated a call queued
    #: behind a sibling with one executing under a producer too old to stamp an
    #: epoch, and a replayed row for the first was painted as though it were the
    #: second — `running`, with no clock, on a call nothing had run. Membership
    #: is now the start fact and the value its instant, which is what the replay
    #: paths read.
    live_tool_started_at: dict[str, float | None] = Field(default_factory=dict)
    active_duration_s: float = 0.0
    current_turn_accrued_cost: float = 0.0
    queued_steering: list[dict[str, Any]] = Field(default_factory=list)
    # Bounded transient seed for a frontend that joins mid-turn. Existing
    # frontends consume raw events; only the atomic snapshot needs this fold.
    live_events: list[dict[str, Any]] = Field(default_factory=list)
    # Additive display proof, never tool/model state. Absent on the unchanged
    # direct/raw-only path; checkpoints retain bounded archive refs, not bodies.
    peer_cycle_display: dict[str, Any] | None = None
    jobs: list[JobState] = Field(default_factory=list)
    todos: list[TodoPhaseState] = Field(default_factory=list)
    wakes: list[WakeState] = Field(default_factory=list)
    #: The session's armed monitors, the ``wakes`` sibling (design §12). The
    #: desktop sidebar reads this field for its monitor rows; a viewer that
    #: predates monitors ignores it.
    monitors: list[MonitorState] = Field(default_factory=list)
    mcp_servers: list[McpServerState] = Field(default_factory=list)
    mcp_startup: dict[str, Any] | None = None
    loop: dict[str, Any] | None = None
    pending_gate: PendingGateState | None = None
    #: The session's live blocking gate queue in FIFO order, excluding any
    #: queued-ask legacy mirror fronted on ``pending_gate``. Presence (even
    #: ``[]``) is the capability proxy for queued-gate support; ``None`` marks
    #: an older publisher or a snapshot that yielded the queue for line room.
    pending_gates: list[PendingGateState] | None = None
    pending_gates_total: int | None = None
    #: True when ``pending_gates`` is a prefix of the live blocking queue
    #: because wire bounds dropped tail rows; absent (``None``) otherwise.
    pending_gates_truncated: bool | None = None
    #: The outcome of the last identified settings switch — see
    #: :class:`SettingsResultState`. ``None`` until a switch with a
    #: ``request_id`` lands; a viewer that predates it ignores the field.
    settings_result: SettingsResultState | None = None
    #: The latest identified outcome PER KIND (``model``/``effort``/``fast``).
    #: ``settings_result`` alone is last-writer-wins across kinds, so a viewer
    #: that redials (or misses a push) after a model refusal and an effort
    #: success saw only the effort and lost the refusal (PR #3697 review
    #: R1-m2). Per kind is the natural bound: settings are last-wins, so an
    #: older outcome of the same kind is moot once a newer one lands. Kept
    #: BESIDE ``settings_result`` (not replacing it) because the desktop's
    #: durable-intent bridge already reads that field.
    settings_results: dict[str, SettingsResultState] = Field(default_factory=dict)
    #: The session's queued asks, newest first with the OPEN ones in front, and
    #: how many of them are still OUTSTANDING — ``open`` asks, the ones still
    #: waiting on the user (the rule lives in ``asks.store.OUTSTANDING_STATUSES``).
    #: A ``timed_out`` ask is settled (#2388): its row rides ``asks`` as a
    #: dismissible receipt, but the tally does not count it, so a queue of
    #: nothing but timed-out asks publishes rows beside ``asks_open: 0``.
    #:
    #: PRESENCE IS THE CAPABILITY PROXY (design §4/N2, and the UI contract's own
    #: rule, amended by the WIRE FIX): a client may take "``asks`` OR
    #: ``asks_open`` is on the frame" as "this runtime runs the queued-ask
    #: engine" and render the new surfaces. The two fields divide the work:
    #: ``asks`` is the row LIST and is ABSENT whenever there is no list to carry
    #: (nothing folded, or the wire bound dropped every row) — old clients read
    #: only it and keep seeing today's view — while ``asks_open`` is the TALLY
    #: and rides whenever the queue is LIVE, ``0`` included, so a live-but-empty
    #: engine is distinguishable from a blocking one (a client deciding how to
    #: paint an ask row needs exactly that bit). BOTH fields are absent only for
    #: a runtime that cannot answer — flag off, no host, an unreadable queue —
    #: and a frame that truly cannot afford its keys may still yield them (see
    #: ``_yield_asks_when_the_frame_has_no_room``, the documented residual).
    #: Emitting the fields while the server default is still blocking is exactly
    #: the false proxy the rule exists to prevent, which is why the absence is
    #: enforced at the SERIALIZER (`_serialize_frozen_jobs`) rather than by
    #: convention: a declared field with a default would ride every frame
    #: whether or not the feature is on.
    #:
    #: ``pending_gate``/``pending``/``pending_count`` keep meaning BLOCKING
    #: things. For one release a queued ask is ALSO mirrored onto
    #: ``pending_gate`` as today's per-question card (see
    #: ``asks/render.mirror_card``) so an old client can still answer it; a
    #: client that sees ``asks`` must ignore a ``pending_gate`` whose
    #: ``kind == "ask"`` (client rule N3), and approvals are unaffected either
    #: way.
    asks: list[PendingAskState] | None = None
    asks_open: int | None = None
    #: True when ``asks`` is a PREFIX of this session's ask list rather than all
    #: of it — the wire bound dropped rows that did not fit the frame (see
    #: ``bound_ask_rows``). Absent, not False, when nothing was dropped, so a
    #: client reads absence as "complete" and never has to compare a count
    #: against the rows it drew. ``model_catalogue_truncated``'s shape.
    asks_truncated: bool | None = None
    slash_capabilities: list[SlashCapability] = Field(default_factory=list)
    # The runtime's provider-catalogue rows, so an attached terminal's bare
    # ``/model`` picker lists the models the SESSION can actually switch to
    # (runtime credentials/aggregators), never the follower's own possibly-
    # credential-less registry (D3, review round 2). Bounded to the direct
    # (non-aggregator) rows; a follower's current model and its own live
    # refresh stay authoritative for their own rows.
    model_catalogue: list[dict[str, Any]] = Field(default_factory=list)
    #: True when the frame could not carry every catalogue row and
    #: ``model_catalogue`` is a prefix of the runtime's list rather than all of
    #: it (see :data:`MODEL_CATALOGUE_FLOOR_ROWS`).
    #:
    #: Set at the WIRE boundary, not at accumulation: the runtime's state holds
    #: the whole catalogue and only a frame that cannot fit clips, so this
    #: describes the copy the reader was actually sent. A reader that shows a
    #: clipped list as if it were complete is the failure this exists to
    #: prevent — the picker would say "these are your models" while silently
    #: omitting hundreds of them.
    model_catalogue_truncated: bool = False
    history_cursor: str | None = None
    history_generation: int = 0
    attachment_root: str | None = None
    # Durable receipts are independent of the runtime epoch and pending action gates.
    #: The store's state MINUS :data:`ATTACH_FRAME_ATTENTION_OMITTED_KEYS` —
    #: see :meth:`_attention_wire` for why the routing facts stay off the frame.
    attention: dict[str, Any] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def _serialize_frozen_jobs(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        mutable = self.model_copy(update={"jobs": list(self.jobs)})
        payload = handler(mutable)
        if mutable.subagent_basis_micro is None:
            payload.pop("subagent_basis_micro", None)
        if mutable.subagent_funding_micro is None:
            payload.pop("subagent_funding_micro", None)
        # N2: the ask fields are present on the frame ONLY while the feature is
        # live in this process. Popped here rather than left to the writer,
        # because every consumer of this state — the install snapshot, every
        # delta, the sync payload, the durable checkpoint — serializes through
        # this one seam, and a rule that held on one of them would make the
        # capability proxy true for exactly the client that read the other.
        # The two ask fields pop INDEPENDENTLY (the WIRE FIX): ``asks`` is
        # absent whenever there is no row list to carry, while ``asks_open``
        # rides whenever the queue is live — ``0`` included — so the pair's
        # presence is the capability read a renderer keys its ask paint on.
        if mutable.peer_cycle_display is None:
            payload.pop("peer_cycle_display", None)
        if mutable.pending_gates is None:
            payload.pop("pending_gates", None)
        if mutable.pending_gates_total is None:
            payload.pop("pending_gates_total", None)
        if mutable.pending_gates_truncated is None:
            payload.pop("pending_gates_truncated", None)
        if mutable.asks is None:
            payload.pop("asks", None)
        if mutable.asks_open is None:
            payload.pop("asks_open", None)
        if mutable.asks_truncated is None:
            payload.pop("asks_truncated", None)
        # An IDLE claim costs the frame its null (``, "model_access": null`` —
        # 22 bytes), and the attach frame has no slack: the class guard in
        # tests/unit/session/test_attach_frame_size.py sat 2,177 bytes under
        # the 1 MiB line without the field and 22 bytes over with it (QA round
        # 1, Q3). Absence already means "no claim" for every consumer — the
        # field defaults to None and the durable fold writes None for the same
        # reason — so the null is spent only when a claim EXISTS. A live claim
        # serializes normally; the delta that CLEARS one still carries an
        # explicit null (this seam shapes snapshots, not change sets), which
        # is what lets a follower tell "cleared" from "never said".
        if mutable.model_access is None:
            payload.pop("model_access", None)
        return payload

    @field_validator("selected_model", "effective_model", mode="before")
    @classmethod
    def _model_wire(cls, value: Any) -> Any:
        return value.model_dump(mode="json") if isinstance(value, ModelSpec) else value

    @field_validator("attention", mode="before")
    @classmethod
    def _attention_wire(cls, value: Any) -> Any:
        """Drop the ADR 0009 routing facts from the attach frame's attention copy.

        WHY: ``AttentionStore.state`` grew ``origin``/``needs_user`` so the
        surfaces that ROUTE a completion (push worker, desktop feed banner,
        ``serving._announce_completion``) can decide who hears about a run.
        Every one of those reads ``attention.db`` directly; no attach reader
        (the phone, the desktop app, the attached TUI) renders or routes on
        them. Carrying them anyway would put an UNCAPPED string on every frame
        — ``origin`` is replayed verbatim from the transcript's outcome marker
        (``_import_transcript_outcome``), with no wire cap like ``reason``'s —
        on a frame whose released arm already sits at its measured ceiling
        (``test_attach_frame_size``). So the frame projection stays the
        pre-ADR-0009 shape; a future surface that needs them over attach must
        add them back here, with a cap and a size-policy review.

        This validator covers construction, ``model_validate`` (the initial
        refresh) and the follower ``apply``. Paths that bypass model validation
        — ``FrontendStateStore.mutate`` (the publisher's live refresh) and the
        desktop bridge's local attention frames — call
        :func:`attach_frame_attention` themselves; see its docstring.
        """
        return attach_frame_attention(value)

    @field_validator("last_usage", mode="before")
    @classmethod
    def _usage_wire(cls, value: Any) -> Any:
        return _usage_with_decode_window(value) if isinstance(value, Usage) else value

    @field_validator("usage_components", mode="before")
    @classmethod
    def _usage_components_wire(cls, value: Any) -> Any:
        return [
            item.model_dump(mode="json") if isinstance(item, Usage) else item
            for item in value or []
        ]

    @property
    def cumulative_cost(self) -> float | None:
        children = (
            self.subagent_cost
            if self.subagent_cost_knowledge is not None
            else sum(self.child_costs.values()) if self.child_costs else None
        )
        if self.cumulative_parent_cost is None and children is None:
            return None
        return float(self.cumulative_parent_cost or 0.0) + (children or 0.0)

    @property
    def cumulative_cost_knowledge(self) -> CostKnowledge:
        if self.cost_knowledge in {CostKnowledge.PARTIAL, CostKnowledge.FLOOR}:
            return self.cost_knowledge
        if self.subagent_cost_knowledge == CostKnowledge.PARTIAL:
            return CostKnowledge.PARTIAL
        if self.subagent_cost_knowledge == CostKnowledge.UNKNOWN and self.child_costs:
            return CostKnowledge.PARTIAL
        return self.cost_knowledge

    @property
    def model_label(self) -> str:
        spec = self.selected_model
        return f"{spec.provider}/{spec.model_id}" if spec is not None else ""

    @property
    def effective_model_label(self) -> str:
        spec = self.effective_model or self.selected_model
        return f"{spec.provider}/{spec.model_id}" if spec is not None else ""


def _freeze_state_jobs(
    state: FrontendSessionState, *, jobs_are_canonical: bool = False
) -> FrontendSessionState:
    """Detach the incoming owning models, or preserve already-owned jobs on scalar updates."""
    if jobs_are_canonical and type(state.jobs) is _FrozenSequence:
        return state
    jobs = state.jobs if jobs_are_canonical else (_freeze_job(job) for job in state.jobs)
    return state.model_copy(update={"jobs": _FrozenSequence(jobs)})


def _detach_value(value: Any) -> Any:
    """Fast deep-copy for JSON-like containers and Usage models without memo overhead.

    Preserves exact caller-mutation isolation (identical to ``copy.deepcopy``)
    while avoiding Python's generic memo/``id()``/``_keep_alive`` bookkeeping
    across thousands of primitives, catalogue dicts, and ``FrontendUsage`` rows.
    """
    value_type = type(value)
    if (
        value is None
        or value_type in _ATOMIC_FREEZE_TYPES
        or value_type is _FrozenSequence
        or value_type is _FrozenMapping
    ):
        return value
    if value_type is _FrozenUsage or value_type is _FrozenFrontendUsage:
        return _clone_frozen_usage_shell(value)
    if value_type is dict:
        return {
            (key if type(key) is str else _detach_value(key)): _detach_value(item)
            for key, item in value.items()
        }
    if value_type is list:
        return [_detach_value(item) for item in value]
    if value_type is tuple:
        return tuple(_detach_value(item) for item in value)
    if value_type is FrontendUsage or value_type is Usage:
        copied = object.__new__(value_type)
        object.__setattr__(
            copied,
            "__dict__",
            {name: _detach_value(item) for name, item in value.__dict__.items()},
        )
        extras = value.__pydantic_extra__
        object.__setattr__(
            copied,
            "__pydantic_extra__",
            _detach_value(extras) if extras is not None else None,
        )
        object.__setattr__(copied, "__pydantic_fields_set__", set(value.__pydantic_fields_set__))
        priv = value.__pydantic_private__
        object.__setattr__(
            copied,
            "__pydantic_private__",
            _detach_value(priv) if priv is not None else None,
        )
        return copied
    return copy.deepcopy(value)


def _detach_safe(value: Any) -> Any:
    """Detach ``value`` fast, falling back to ``copy.deepcopy`` on cyclic graphs."""
    try:
        return _detach_value(value)
    except RecursionError:
        return copy.deepcopy(value)


def _detach_state_with_jobs(
    state: FrontendSessionState, *, jobs: _FrozenSequence
) -> FrontendSessionState:
    """Deep-copy all non-``jobs`` fields of ``state`` and install ``jobs`` in one pass.

    Preserves ``state.__pydantic_fields_set__`` (plus ``"jobs"``, matching
    ``state.model_copy(deep=True).model_copy(update={"jobs": jobs})``) so
    ``model_dump(exclude_unset=True)`` stays identical.
    """
    detached_fields: dict[str, Any] = {}
    for name, item in state.__dict__.items():
        if name == "jobs":
            detached_fields["jobs"] = jobs
        else:
            detached_fields[name] = _detach_safe(item)
    copied = object.__new__(type(state))
    object.__setattr__(copied, "__dict__", detached_fields)
    extras = state.__pydantic_extra__
    object.__setattr__(
        copied,
        "__pydantic_extra__",
        _detach_safe(extras) if extras is not None else None,
    )
    object.__setattr__(
        copied, "__pydantic_fields_set__", set(state.__pydantic_fields_set__) | {"jobs"}
    )
    priv = state.__pydantic_private__
    object.__setattr__(
        copied,
        "__pydantic_private__",
        _detach_safe(priv) if priv is not None else None,
    )
    return copied


def freeze_new_store_state(state: FrontendSessionState) -> FrontendSessionState:
    """The canonical object a NEW :class:`FrontendStateStore` holds for ``state``.

    A pure function of ``state``: it deep-copies and freezes, and writes nothing
    shared. That is what lets a caller pay it on a worker thread and hand the
    result to ``FrontendStateStore(state, frozen=...)``, provided nothing else
    holds ``state`` while the worker reads it (the desktop's cold open builds
    ``state`` locally and publishes nothing until the store exists).

    ``jobs`` is frozen and detached in a single pass rather than deep-copied
    first and re-frozen immediately afterward, and JSON/``Usage`` collections
    use fast type-dispatched detaching rather than generic ``copy.deepcopy``.
    """
    return _detach_state_with_jobs(
        state,
        jobs=tuple.__new__(_FrozenSequence, tuple(_freeze_detached_job(job) for job in state.jobs)),
    )


def _freeze_retained_rows(rows: Iterable[Any]) -> _FrozenSequence:
    """Freeze one job's retained window into the immutable rows canonical state holds.

    This is the per-ROW half of a ``jobs`` delta — the only part of it that
    scales with the retained WINDOW rather than with the delta — and it is the
    same work the payload rebuild always did, just reached directly: every row
    goes through :func:`_freeze_value` exactly as it did when the rebuilt
    ``trajectory`` was validated by pydantic and then frozen by
    :func:`_freeze_job`. An already-frozen row comes back BY IDENTITY (the
    ``_FrozenSequence``/``_FrozenMapping`` arm of that function), which is what
    lets a proven prefix be reused without walking it again.
    """
    return _FrozenSequence(_freeze_value(row) for row in rows)


def _extend_retained_window(retained: _FrozenSequence, appends: Iterable[Any]) -> _FrozenSequence:
    """The next retained window from a PROVEN prefix plus this delta's appended rows.

    ``retained`` must already have been proven unchanged by
    :meth:`_FollowerTrajectoryWindows.prove`; this function's only job is to add
    the delta's rows and honour the cap, so its cost is the APPENDED rows rather
    than the window they land in.

    Returns ``retained`` ITSELF when the delta appended nothing. That identity is
    load-bearing rather than an optimisation: a roster tick that changed only
    scalars must leave the canonical job holding the very object the memo
    describes, or the next tick's proof fails and every delta after it pays a
    full re-freeze.

    The cap is EXPRESSED here rather than refused, and the equivalence is exact:
    the rebuild path this replaces applied ``del rows[: len(rows) - CAP]`` to
    ``list(prior.trajectory) + appends`` before freezing, so the surviving rows
    are the same objects in the same order, re-frozen the same way. Dropping the
    memo instead would cost the whole window on every delta of exactly the shape
    this work was measured against (a window sitting AT the cap), which is the
    residual PR #1123 documents on the producer side.
    """
    frozen = [_freeze_value(row) for row in appends]
    if not frozen:
        return retained
    combined = (*retained, *frozen)
    if len(combined) > _TRAJECTORY_CAP:
        combined = combined[len(combined) - _TRAJECTORY_CAP :]
    return _FrozenSequence(combined)


@dataclass(frozen=True)
class _FollowerRowWindow:
    """One job's frozen retained window, as this follower's canonical state holds it.

    ``rows`` is held by REFERENCE and is the whole proof — see
    :class:`_FollowerTrajectoryWindows`. ``tail`` is the same window's last row,
    also by reference, as a second witness of the same fact.
    """

    rows: _FrozenSequence
    tail: Any


class _FollowerTrajectoryWindows:
    """Per-job memo of a FOLLOWER's frozen retained window, so a delta costs the delta.

    WHY THIS EXISTS. ``FrontendStateStore.apply_update`` is the follower's whole
    reducer: it runs on the event loop of every attached viewer, once per
    canonical delta per session (``AttachedSession._on_frontend_update``). For a
    ``jobs`` delta it used to rebuild every job from scratch — ``list(prior
    .trajectory)`` per job extended with ``job_trajectory_appends``, then
    ``FrontendSessionState.model_validate`` re-validating every retained row,
    then ``_freeze_state_jobs`` re-freezing every row — which the coupling audit
    measured at 6.8-9.3 ms per delta on a 6-child roster at a 500-row retained
    window, i.e. 14-19 % of a core per attached session streaming at the
    producer's 20/s cadence. The retained window is the one part of that work the
    delta does not change, so it is frozen once and reused.

    THE PROOF, and why it is a proof rather than a heuristic. The memo records
    the ``_FrozenSequence`` object the reducer INSTALLED as a job's trajectory.
    A reuse is granted only when the PREVIOUS canonical job's ``trajectory`` IS
    that exact object. Two properties make that conclusive here:

    * ``_FrozenSequence`` is an immutable tuple subclass and every row it holds
      is a ``_FrozenMapping`` (or a scalar), so a window that has not been
      replaced cannot have changed — the identity is not a cache key standing in
      for the content, it IS the content, and the memo holds the only other
      reference to it.
    * the reducer is the only writer of ``_state``, and it installs windows with
      ``model_copy(update=...)`` (no re-coercion) and freezes through
      ``_freeze_value``'s already-frozen arm (identity), so the installed object
      is the memo's object and not an equal copy of it.

    A ``(count, last_seq)`` fingerprint would NOT be sufficient, and the reason
    is recorded in the open producer-side PR #1123: a child's second attempt
    rebinds the row list and restarts the row stamps at zero, so count and stamp
    range can describe two different attempts. Counting has a second failure on
    this side specifically — the follower's window is a bounded PAGE, so its
    length is not even a function of the runtime's roster history.

    EVERY PATH THAT REFUSES A REUSE, enumerated because a stale window would ship
    the WRONG ROWS to a viewer, which is this cache's whole risk. Each of these is
    exercised by a test in ``tests/unit/session/test_follower_row_window.py``:

    * ``job_trajectory_replacements`` -- the runtime itself says the window is a
      replacement, not a suffix. Checked before the memo is consulted.
    * a job ENTERING the roster (no prior canonical job) or one whose canonical
      trajectory is a different object than the recorded window -- a
      ``seed_job_trajectory`` page installs a freshly frozen window, a
      ``replace()``/``replace_and_notify()`` re-seat clears the memo outright,
      and a job whose rows arrive any other way simply misses.
    * a job LEAVING the roster (``retain``), so an entry cannot outlive its job
      and pin that job's rows for the life of the store.
    * an EPOCH move (``prove``'s ``epoch`` argument), i.e. the follower is now
      reading a different lineage's state.
    * a window whose recorded TAIL row is no longer the previous window's last
      row. On today's reducer the immutable container already settles this, so
      the witness cannot disagree through ``apply_update``; it is kept as an O(1)
      guard against a future reducer that installs a MUTABLE row container, where
      the container identity alone would stop being a proof.
    * the DEGRADED path, which drops the memo (see ``apply_update``).

    The ``_TRAJECTORY_CAP`` front-trim is deliberately NOT in that list: it is
    expressed by :func:`_extend_retained_window` and proven equal to the rebuild
    path it replaces, for the reason recorded there.
    """

    __slots__ = ("_by_job", "_epoch")

    def __init__(self, epoch: str) -> None:
        self._by_job: dict[str, _FollowerRowWindow] = {}
        self._epoch = epoch

    def reset(self, epoch: str) -> None:
        """Bind to ``epoch`` and forget every window.

        Called by the two paths that re-seat canonical state from a PAYLOAD
        (``replace``/``replace_and_notify``, and the degraded delta that ends in
        one): those rebuild rows instead of extending them, so no identity proof
        can cross them.
        """
        self._by_job.clear()
        self._epoch = epoch

    def forget(self, job_id: str) -> None:
        """Drop ``job_id``'s entry; the next delta for it pays a full freeze."""
        self._by_job.pop(job_id, None)

    def retain(self, job_ids: Iterable[str]) -> None:
        """Drop every entry for a job that is no longer on the roster."""
        live = set(job_ids)
        for job_id in [key for key in self._by_job if key not in live]:
            del self._by_job[job_id]

    def prove(self, job_id: str, prior: Any, *, epoch: str) -> _FrozenSequence | None:
        """The frozen window for ``prior``, or ``None`` when it cannot be proven.

        Returns the entry's own object, so the caller installs the window the
        memo describes rather than an equal copy of it — that is what keeps the
        next delta's proof an identity check.
        """
        if epoch != self._epoch:
            self.reset(epoch)
            return None
        entry = self._by_job.get(job_id)
        if entry is None:
            return None
        # A job that has just appeared has no previous window to extend, and an
        # entry surviving from an earlier roster would be exactly the stale
        # window this memo must never ship.
        if prior is None:
            self.forget(job_id)
            return None
        if prior.trajectory is not entry.rows:
            self.forget(job_id)
            return None
        rows = entry.rows
        if rows and rows[-1] is not entry.tail:
            self.forget(job_id)
            return None
        return rows

    def remember(self, job_id: str, rows: _FrozenSequence) -> None:
        """Record the window canonical state now holds for ``job_id``.

        A window with no rows is not remembered: there is nothing to reuse, and
        an entry for it could only ever produce a hit that proves nothing.
        """
        if not rows:
            self.forget(job_id)
            return
        tail = rows[-1]
        existing = self._by_job.get(job_id)
        if existing is not None and existing.rows is rows and existing.tail is tail:
            return
        self._by_job[job_id] = _FollowerRowWindow(rows, tail)


def _clone_public_model(value: Any) -> Any:
    value_type = type(value)
    if value_type is _FrozenUsage or value_type is _FrozenFrontendUsage:
        return _detach_safe(value)
    if isinstance(value, BaseModel):
        return copy.deepcopy(value)
    return value


def _public_job(job: JobState) -> JobState:
    """Detach every owning model while sharing immutable retained payloads."""
    values = {
        name: _clone_public_model(value)
        for name, value in job.__dict__.items()
        if name != "descendant_usage"
    }
    values["descendant_usage"] = (
        tuple.__new__(
            _FrozenSequence,
            tuple(_clone_public_model(component) for component in job.descendant_usage),
        )
        if job.descendant_usage
        else _EMPTY_FROZEN_SEQUENCE
    )
    detached = _slim_frozen_job(job.model_copy(update=values), job)
    if job.model_extra:
        detached.__pydantic_extra__ = {
            name: _clone_public_model(value) for name, value in job.model_extra.items()
        }
    return detached


class FrontendSync(BaseModel):
    model_config = ConfigDict(extra="allow")

    state_version: int = FRONTEND_STATE_VERSION
    epoch: str
    sequence: int
    snapshot: FrontendSessionState
    live_cursor: str | None = None
    display_history: DisplayHistoryWindow | None = None
    #: The SAME cut's bounded page (``history_window.bounded_display_message``),
    #: present only when ``display_history`` escalated to ``full_required``. A
    #: PRIVATE attribute so it never serializes: the runtime swaps it into the
    #: frame only for a non-local viewer, which cannot perform the local replay
    #: ``full_required`` asks for; a local viewer's frame is unchanged.
    _peer_display_history: DisplayHistoryWindow | None = PrivateAttr(default=None)


class FrontendUpdate(BaseModel):
    """One typed field delta in the canonical stream.

    Deltas and raw events share one ordered transport queue. A sequence is
    consumed only when canonical fields actually change, so any missing number
    is a real transport gap and forces a fresh snapshot rather than being
    mistaken for intentional coalescing.

    A DEGRADED delta is the one case where the body is absent by design. The
    runtime's ``relay_frame_or_degraded`` sheds an oversized payload and keeps
    only the sequencing fields, because killing the socket over one delta costs
    the session while dropping the delta costs one animation step. That frame
    still has to VALIDATE here: ``changes`` was required, so the follower's
    ``model_validate`` raised and ``AttachClient._pump``'s catch-all tore the
    connection down anyway — the guard defeated one layer below itself.

    ``degraded`` is an explicit field rather than an inference from an empty
    ``changes`` because downstream code must be able to ASK whether a body was
    shed. The two are NOT equivalent: an empty change set means "nothing moved"
    and is safe to apply, while a shed body means canonical state has genuinely
    drifted and the follower owes itself a fresh ``frontend_sync``. Collapsing
    them would leave a follower permanently stale with a gap check that stays
    happy forever, since the sequence number was consumed either way.

    ``changes`` is therefore OPTIONAL ON A DEGRADED FRAME AND REQUIRED ON EVERY
    OTHER ONE, enforced by ``_changes_required_unless_degraded`` below. Relaxing
    it unconditionally would have re-created the very defect this class is being
    fixed for: a frame that misspells the key (``chnages``) — the model allows
    extras — would validate as an empty change set, apply as "nothing moved",
    consume a sequence and keep the gap check satisfied forever, with no log and
    no ``degraded`` flag to ask about. That is silent drift from a different
    cause, which is a strictly worse failure than the loud one it replaces.

    THE ROSTER HAS ITS OWN DELTA FORM: ``job_deltas``. ``changes["jobs"]`` is a
    REPLACEMENT — the whole roster — and that is what a snapshot and an attach
    seed carry, so an old follower that has never heard of ``job_deltas`` keeps
    working against a new runtime. A live roster tick is a MERGE instead:
    ``job_deltas.upserted`` carries only rows that changed or appeared, and
    ``job_deltas.removed`` the ids that left, because a 185-row roster made a
    383,608-byte delta on every 50 ms tick while one row had moved. An old
    reader ignores the additive key and keeps its last snapshot, which is safe:
    the next ``frontend_sync`` is authoritative. A new reader merges (see
    ``FrontendStateStore.apply_update``).

    Refusing a malformed frame is NOT the same as tearing down the socket over
    a degraded one. The degrade path now labels its own frame, so the frame this
    validator rejects is one claiming to be a complete delta while carrying no
    body — which no correct runtime emits. The receiver refuses it and re-syncs
    (``AttachedSession._on_frontend_update``), which is the recovery the transport
    already has for a gap. Staying loud is what keeps that recovery reachable.
    """

    model_config = ConfigDict(extra="allow")

    epoch: str
    sequence: int
    changes: dict[str, Any] = Field(default_factory=dict)
    #: The runtime shed this delta's body to keep the line under the socket limit.
    #: Sequencing is still authoritative; the FIELDS are not, so a receiver must
    #: re-snapshot rather than treat the empty body as "nothing changed".
    #:
    #: A degraded frame also carries ``paused`` (additive), and the relay's notice
    #: event adds ``action: "reload"``. ``paused`` says the stream is no longer
    #: describing canonical state; it CLEARS on the next complete frame — a
    #: ``frontend_sync`` (which carries the whole snapshot) or the next
    #: non-degraded ``frontend_update`` — so no new frame op is needed for the
    #: clear. A client that ignores both keys still behaves as it always did: it
    #: re-syncs through the gap/degrade path.
    degraded: bool = False
    degraded_reason: str = ""
    #: The per-ROW form of ``changes["jobs"]``: ``{"upserted": [row, ...],
    #: "removed": [job_id, ...], "order": [job_id, ...], "roster_size": N}``.
    #: Additive and optional; a frame may carry either form but not both
    #: (``changes["jobs"]`` wins if it does, because a full roster is always the
    #: more complete statement). ``order`` is present only when the id-keyed
    #: merge cannot derive the roster order; ``roster_size`` is the divisor the
    #: rows were bounded against, so a re-bounding consumer does not have to
    #: rebuild the snapshot to count rows. Rows are the same bounded summaries a
    #: snapshot row is, so all the roster bounds (text share, usage fold, launch
    #: ids, elided facts) apply to every changed row here too.
    job_deltas: dict[str, Any] = Field(default_factory=dict)
    job_trajectory_appends: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    # Jobs whose appended events are a REPLACEMENT, not a suffix. The runtime's
    # ``AsyncJob.trajectory`` evicts oldest past ``subagent.TRAJECTORY_CAP``, so
    # once a child crosses the cap the prefix check can never hold again;
    # without this marker a follower would extend forever (500 → 1000 → 1500…)
    # while duplicating rows in its click-through view.
    job_trajectory_replacements: list[str] = Field(default_factory=list)
    job_todo_updates: dict[str, list[dict[str, Any]] | None] = Field(default_factory=dict)

    @field_validator("job_deltas", mode="before")
    @classmethod
    def _job_deltas_wire(cls, value: Any) -> Any:
        """Reject a malformed delta before it can be mistaken for an empty one.

        Same reason the degradation flag is explicit: an empty delta means
        "nothing moved" and is safe to apply, so a malformed one that coerced to
        ``{}`` — or whose ``upserted``/``removed`` arms were the wrong SHAPE and
        got filtered to nothing downstream — would consume a sequence and leave
        the follower stale forever with a gap check that stays happy. Raising
        here refuses the frame instead, and the receiver's gap path re-syncs —
        the recovery the transport already has.

        The check is structural, not semantic: each arm is validated for its
        WIRE shape (a list of rows; lists of job-id strings; an integer) and
        left otherwise opaque. A row's own fields are the reducer's business,
        and every reader already treats an unknown extra key as ignorable.
        """
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("job_deltas must be an object with 'upserted'/'removed'")
        upserted = value.get("upserted")
        if upserted is not None and not isinstance(upserted, list):
            raise ValueError("job_deltas.upserted must be a list of roster rows")
        for arm in ("removed", "order"):
            ids = value.get(arm)
            if ids is None:
                continue
            if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
                raise ValueError(f"job_deltas.{arm} must be a list of job ids")
        roster_size = value.get("roster_size")
        # ``bool`` is an ``int`` subclass, and a delta whose divisor is ``True``
        # is a producer bug rather than a one-row roster.
        if roster_size is not None and (
            not isinstance(roster_size, int) or isinstance(roster_size, bool)
        ):
            raise ValueError("job_deltas.roster_size must be an integer")
        return value

    @model_validator(mode="before")
    @classmethod
    def _changes_required_unless_degraded(cls, data: Any) -> Any:
        """Only a DEGRADED frame may omit its body.

        Scoped rather than blanket-permissive: ``model_config`` allows extras,
        so without this a typo'd key silently becomes an empty change set that
        consumes a sequence and drifts the follower — the same shape as the
        defect this class is being fixed for. A normal delta always carries
        ``changes`` (``mutate`` returns ``None`` rather than emitting an empty
        one), so requiring it here rejects only frames no correct runtime sends.
        """
        if isinstance(data, dict) and "changes" not in data and not data.get("degraded"):
            raise ValueError(
                "frontend update omits 'changes' without the 'degraded' flag; "
                "only a degraded frame may shed its body"
            )
        return data


# One watched plan must not take down the 1 MiB control stream. Larger plans
# remain authoritative on the runtime and are explicitly unavailable on a follower,
# never silently truncated into what looks like a complete task list.
JOB_TODOS_WIRE_BYTES = 128 * 1024


def job_todos_wire_value(todos: Any) -> list[dict[str, Any]] | None:
    if todos is None:
        return None
    value = _wire_value(todos)
    if len(json.dumps(value).encode("utf-8")) > JOB_TODOS_WIRE_BYTES:
        return None
    return value


def job_trajectory_wire_value(rows: Any) -> list[dict[str, Any]]:
    """One job's retained rows as ordinary JSON containers, for a wire reply.

    Canonical state holds them FROZEN — a ``_FrozenSequence`` of
    ``_FrozenMapping``, a ``tuple`` subclass with ``keys``/``items``/``get``
    that is deliberately not a ``Mapping`` and is not serializable as a JSON
    object. A caller that put the rows straight onto a response model would
    either fail validation or ship every row as a list of pairs, and each row
    carries whole tool results, so the mangling would be expensive to notice.
    ``_wire_value`` is the ONE converter that knows the frozen shapes; it is
    named here rather than imported from the desktop adapter so that the
    snapshot path, the todos wire value beside it and the child reader's seed
    all reach the wire through the same function.

    The rows are NOT re-stamped, re-ordered or trimmed: ``_lo_seq`` is the
    reader's identity for a row (see :data:`~local_operator.harness.jobs.
    TRAJECTORY_SEQ_KEY`), so a seed that altered the stamps or the order would
    break the one rule that makes the live stream safe to merge with it.
    """
    return [_wire_value(row) for row in (rows or ())]


def sync_wire_payload(
    sync: FrontendSync,
    *,
    inline_ui_capable: bool = False,
    inline_ui_provider_login: bool = False,
    inline_ui_image_grid: bool = False,
    desktop: bool = False,
) -> dict[str, Any]:
    """Serialize one attach snapshot with job trajectories left OUT.

    The runtime's socket refuses a line over ``server._MAX_LINE_BYTES`` (1 MiB),
    and a retained trajectory is unbounded in bytes while bounded only in COUNT
    (``TRAJECTORY_CAP`` = 500 events, each holding a whole tool result). Ten
    children at the cap serialize to ~3.1 MB, so before this the first frame of
    a busy session could not be sent at all and the session simply could not be
    attached to — 12 of 17 sessions on the reference machine.

    Stripping happens HERE, at the wire boundary, rather than in
    :class:`FrontendStateStore`: a front end in the runtime's process subscribes to the same
    store and still wants its rows, and the follower re-acquires them per job
    through the ``job_trajectory`` op once a reader actually opens that child's
    page. ``trajectory_length`` survives so the viewer can say how many events
    it is about to load instead of rendering the child as empty.

    Two more per-turn lists are bounded here for the same reason, because the
    trajectory fix addressed one instance of the shape rather than the shape
    itself and the next unbounded field grew past the same cap on its own:

    * ``snapshot.usage_components`` — capped at accumulation
      (:data:`USAGE_COMPONENT_CAP`), and capped AGAIN here because a runtime
      that restored a pre-cap checkpoint holds the uncapped list in memory for
      the life of that process.
    * each job's ``usage.cost_components`` and ``descendant_usage`` — the
      per-job twins of the same list, measured at 29 KB for ONE job on the
      reference machine, which is what made 18 stripped-trajectory jobs still
      serialize to 196 KB. FOLDED by serving identity rather than capped:
      these price the child's spend (``job_cost``), so dropping rows would
      undercount money, while folding is lossless. See
      :func:`_folded_components`.

    * ``snapshot.live_events`` — the in-flight seed. It bounded itself while a
      ``tool_execution_end`` erased its call's row; once the end is RETAINED so
      a reconnecting viewer can settle the card, one whole tool result per
      completed call accumulates for the turn. See
      :data:`LIVE_EVENT_TEXT_FRAME_BUDGET_CHARS`.

    :func:`assert_frame_fits` is the guard that fails CI when a THIRD such
    field appears.

    The rows are left out of the DUMP rather than stripped out of its result
    (``_SYNC_OMIT_TRAJECTORY_KEY``): serializing them first walked ~100 MiB of
    retained tool results to ship a 16.7 KiB payload, because thawing a row walks
    its whole tool result — measured at 108 ms per frame on a 22-job roster on
    the machine this was fixed on, and 460-491 ms on the reference host under
    heavier load (see ``scripts/bench_roster_tick.py``). The strip
    below stays as the boundary's own guarantee — no retained rows leave this
    function whatever the dump was told — and costs nothing now that the field
    arrives empty.
    """
    dump_context: dict[str, Any] = {_SYNC_OMIT_TRAJECTORY_KEY: True}
    if desktop:
        dump_context[_SYNC_OMIT_JOB_USAGE_BREAKDOWN_KEY] = True
    payload = sync.model_dump(mode="json", context=dump_context)
    snapshot = payload.get("snapshot")
    if isinstance(snapshot, dict):
        components = snapshot.get("usage_components")
        if isinstance(components, list) and len(components) > USAGE_COMPONENT_CAP:
            snapshot["usage_components"] = _capped_components(components)
        _bound_live_events_in_place(snapshot)
        for event in snapshot.get("live_events", []):
            if isinstance(event, dict) and event.get("type") == "notice":
                from local_operator.i18n.messages import localize_notice_payload

                localize_notice_payload(event)
        _bound_pending_gates_in_place(snapshot)
        _bound_asks_in_place(snapshot)
        _bound_spend_channels_in_place(snapshot)
        # Charge the proof's independent byte cap before residual consumers
        # spend room on it; the final call below can also yield a crowded frame.
        _bound_peer_cycle_display_in_place(snapshot)
        # The goal record is bounded at ENTRY by `GoalState` (a swept history, a
        # clipped judge reason) and yielded HERE at the wire, because an entry
        # cap is not a wire bound: the frame this field rides is the one the
        # socket refuses, so it is the field that gives way when the frame it
        # would ride is over the line. Before the per-job pass and therefore
        # before the catalogue's residual search, so the bytes it yields are
        # available to the fields below rather than spent twice.
        #
        # It is the ONLY conditional bound before the per-job pass, so only a
        # frame that actually carries a goal record is measured here (the same
        # presence check the helper makes). Ordinary sessions have no goal
        # record and pay only the one measurement after the per-job pass.
        has_goal_record = bool(snapshot.get("goal_history")) or isinstance(
            snapshot.get("goal_judge"), dict
        )
        if has_goal_record and _frame_exceeds_limit(payload):
            # Already measured over the line: hand that verdict in so the
            # helper does not serialise the same frame a second time.
            _bound_goal_record_in_place(payload, snapshot, over_limit=True)
        jobs = snapshot.get("jobs")
        if isinstance(jobs, list):
            # Share one text budget across the roster so the frame does not grow
            # linearly with depth (see JOB_TEXT_FRAME_BUDGET_CHARS). Floored so
            # every child keeps a legible preview however deep the roster is.
            text_share = max(JOB_TEXT_FLOOR_CHARS, JOB_TEXT_FRAME_BUDGET_CHARS // max(1, len(jobs)))
            for job in jobs:
                if not isinstance(job, dict):
                    continue
                if job.get("trajectory"):
                    # ``trajectory_length`` already states the count (derived at
                    # construction, see JobState), so dropping the rows here
                    # loses nothing the viewer needs to describe the job.
                    job["trajectory"] = []
                job["todos"] = None
                if not desktop:
                    # Desktop drops ``usage.cost_components`` and
                    # ``descendant_usage`` right after this boundary, so folding
                    # per-job receipt lists only adds pure-Python validation CPU
                    # with zero wire effect on desktop. TUI/runtime socket
                    # frames (``desktop=False``) stay byte-identical.
                    _fold_job_usage_in_place(job)
                _bound_job_text_in_place(job, share=text_share)
            # After the per-row pass: this budget is spent ACROSS rows, so it
            # needs the whole roster rather than one row at a time.
            _bound_launch_prompts_across_jobs(jobs)
            for job in jobs:
                if isinstance(job, dict):
                    _elide_derivable_launch_id_in_place(job)
            # After elision, so only ids that must ride the wire are charged.
            _bound_launch_ids_across_jobs(jobs)
            for job in jobs:
                if isinstance(job, dict):
                    _elide_row_facts_in_place(job)
        # ONE measurement decides whether ANY residual bound below can do
        # anything. Each is a no-op while the frame is under the line, and each
        # re-serialises the whole payload to discover that — up to seven full
        # ``json.dumps`` calls of an up-to-1-MiB attach frame on the ordinary
        # fit path. It must come AFTER the per-job pass, which is NOT guaranteed
        # byte-non-increasing: clipping a string appends "\u2026" (six wire
        # bytes under the default ``ensure_ascii``) and the launch-prompt
        # placeholder can be longer than the tiny text it replaces. So a frame
        # that fit before that pass can be over the line after it; only the
        # post-pass frame is safe to decide the residual bounds on. Over the
        # line, the full ordered sequence below still runs unchanged.
        if _frame_exceeds_limit(payload):
            # LAST, after every other field has been bounded: this budget is
            # what the socket line has LEFT, so it can only be measured once
            # nothing else will shrink. See MODEL_CATALOGUE_FLOOR_ROWS for why
            # the catalogue takes a residual budget where jobs take a fixed one.
            # The verdict above is this helper's entry check: hand it in so the
            # same over-limit frame is not serialised twice.
            _bound_model_catalogue_in_place(payload, snapshot, over_limit=True)
            _bound_peer_cycle_display_in_place(snapshot, payload=payload)
            _yield_spend_channels_when_the_frame_has_no_room(payload, snapshot)
            # The diagnostic receipt tail gives way BEFORE the ask list, never
            # after it: the receipts are a capped newest-wins diagnostic copy
            # whose authoritative totals live elsewhere, while an ask is the
            # one thing on this frame the user must act on. The trim was
            # appended after the ask yield when it was added (#3251) and that
            # order dropped a ~1.5 KB ask to save bytes the receipt tail then
            # gave up anyway: a busy owner's frame (315 jobs, a 257 KB display
            # page, a 58 KB in-flight seed) shipped with `asks`/`asks_open`
            # yielded beside the ask-kind `pending_gate` mirror, so the desktop
            # drew the legacy dock for a remote ask instead of the Asks panel.
            _bound_usage_diagnostics_in_place(payload, snapshot)
            _yield_pending_gates_when_the_frame_has_no_room(snapshot, payload)
            _yield_asks_when_the_frame_has_no_room(snapshot, payload)
        wire_sidecar = (
            sync.snapshot._live_inline_ui_provider
            if sync.snapshot._live_inline_ui_provider is not None
            else sync.snapshot._live_inline_ui
        )
        # Only desktop treats a body as a replacement. Other consumers append
        # the delta even on rebind, so their seed must not change underneath them.
        if desktop and sync.snapshot._live_text is not None:
            _restore_desktop_text(
                payload,
                snapshot,
                sync.snapshot._live_text,
                (
                    wire_sidecar
                    if inline_ui_capable and inline_ui_provider_login
                    else sync.snapshot._live_inline_ui
                ),
            )
        # The inline UI sidecar attaches LAST, after every yield above: it is
        # an optional enrichment of a live row whose prose already rides the
        # frame, so it may only spend the room the frame has left. Attaching it
        # before the ask yield would let a widget payload push an ask the user
        # must answer off the frame. If it does not fit, it is dropped and the
        # client renders the prose fallback until the final message carries it.
        sidecar = wire_sidecar if inline_ui_capable else None
        if sidecar:
            candidate = payload
            candidate_snapshot = candidate.get("snapshot", {})
            message_id = ""
            attached = False
            for event in candidate_snapshot.get("live_events", []):
                if (
                    isinstance(event, dict)
                    and event.get("type") == "message_update"
                    and isinstance(message := event.get("message"), dict)
                    and isinstance(message_id := message.get("id"), str)
                    and message_id in sidecar["messages"]
                ):
                    event["inline_ui"] = copy.deepcopy(sidecar)
                    attached = True
                    break
            if attached:

                def fit_base(base: dict[str, Any]) -> dict[str, Any]:
                    # This is exactly the old base-only attachment rule, with
                    # null-only rows stripped so a provider-only live seed never
                    # ships a synthetic ``{msg_id: None}`` tombstone to base
                    # viewers. Only after base fits may a provider spend the
                    # remaining room.
                    for event in base.get("snapshot", {}).get("live_events", []):
                        if not isinstance(event, dict) or event.get("type") != "message_update":
                            continue
                        message = event.get("message") or {}
                        if message.get("id") == message_id:
                            cleaned = strip_null_inline_ui_rows(event.get("inline_ui"))
                            if cleaned is None:
                                event.pop("inline_ui", None)
                            else:
                                event["inline_ui"] = cleaned
                                if _frame_exceeds_limit(base):
                                    event.pop("inline_ui", None)
                            break
                    return base

                payload = fit_optional_carrier(
                    candidate,
                    provider_login=inline_ui_capable and inline_ui_provider_login,
                    image_grid=inline_ui_capable and inline_ui_image_grid,
                    fit_base=fit_base,
                    fits=lambda frame: not _frame_exceeds_limit(frame),
                )
    return payload


def _restore_desktop_text(
    payload: dict[str, Any],
    snapshot: dict[str, Any],
    cut: _LiveText,
    sidecar: dict[str, Any] | None,
) -> None:
    live_events = snapshot.get("live_events", [])
    for index, event in enumerate(live_events):
        if event.get("type") != "message_update":
            continue
        message = event.get("message") or {}
        if message.get("id") != cut.message_id:
            continue
        # This is the caller-owned dump. The projected text already includes
        # the last delta, so the desktop's body + delta rule counts it once.
        text = "".join(cut.parts[: cut.end])
        content = message.get("content", [])
        delta = event.get("delta", "")
        message["content"] = [block for block in content if block.get("type") != "text"]
        if text:
            message["content"].append({"type": "text", "text": text})
        elif not message["content"] and not sidecar:
            # No prose yet (e.g. a still-open widget fence). A start alone
            # keeps the empty prefix authoritative for the first visible beat.
            del live_events[index]
            return
        event["delta"] = ""
        if _frame_exceeds_limit(payload):
            # Never truncate a BODY: it is proof of a complete prefix. Fall
            # back to the honest delta-only shape, without an exact overlay.
            message["content"] = []
            event.pop("inline_ui", None)
            event["delta"] = delta
            if _frame_exceeds_limit(payload):
                event["delta"] = delta[-1:]
        return


def _bound_usage_diagnostics_in_place(payload: dict[str, Any], snapshot: dict[str, Any]) -> None:
    """Yield the oldest diagnostic receipts only when the complete frame overflows.

    Session usage components are already a capped newest-wins diagnostic tail;
    authoritative parent/basis totals and per-job accounting live elsewhere. The
    detached projection may be shortened, never the source state or job receipts.
    If even an empty tail cannot fit, the existing oversize guard still refuses it.
    """
    components = snapshot.get("usage_components")
    if not isinstance(components, list) or not components:
        return
    excess = _frame_line_bytes(payload) - _MODEL_CATALOGUE_LINE_LIMIT + 1
    if excess <= 0:
        return
    dropped = 0
    for index, item in enumerate(components):
        # The final item has no trailing comma-space when the list empties.
        excess -= len(json.dumps(item).encode()) + (2 if index + 1 < len(components) else 0)
        dropped += 1
        if excess <= 0:
            break
    snapshot["usage_components"] = components[dropped:]


def bound_usage_delta_in_place(payload: dict[str, Any]) -> None:
    """Apply the snapshot's two usage-receipt bounds to a FRONTEND delta.

    ``sync_wire_payload`` caps ``snapshot.usage_components`` at
    :data:`USAGE_COMPONENT_CAP` and, if the complete frame is still over the
    model-catalogue line limit, yields the oldest receipts via
    :func:`_bound_usage_diagnostics_in_place`. The desktop bridge used to roll a
    whole ``self.state()["snapshot"]`` to get those bound bytes for a
    ``changes["usage_components"]`` delta — measured 17 ms at 100 desktop jobs,
    44 ms at 300 and 95 ms at 600 for the same ~22 KB usage delta (the 600-job
    full-snapshot path even dropped all 30 receipts, leaving a 279-byte frame),
    plus a full roster clone/serialize on the event loop.

    Reproduce the same two bounds on the delta list and the delta's own
    complete payload; no state, roster or other snapshot field is touched.
    A non-list value is left for the caller's legacy full-snapshot path.
    """
    changes = payload.get("changes")
    if not isinstance(changes, dict):
        return
    components = changes.get("usage_components")
    if not isinstance(components, list):
        return
    capped = _capped_components(components)
    # Install the capped list BEFORE measuring: the trim's excess is computed
    # from the complete frame, exactly as it is for a snapshot.
    changes["usage_components"] = capped
    holder = {"usage_components": capped}
    _bound_usage_diagnostics_in_place(payload, holder)
    changes["usage_components"] = holder["usage_components"]


def _yield_pending_gates_when_the_frame_has_no_room(
    snapshot: dict[str, Any], payload: dict[str, Any]
) -> None:
    """Drop queued gate tail rows, then queue metadata, when the frame is full.

    Runs BEFORE :func:`_yield_asks_when_the_frame_has_no_room`: ``pending_gate``
    still carries the head blocking card unconditionally, so yielding the
    multi-gate queue metadata recovers bytes ahead of asks without ever
    yielding ``pending_gate`` itself.
    """
    if not any(
        key in snapshot
        for key in ("pending_gates", "pending_gates_total", "pending_gates_truncated")
    ):
        return
    if _frame_line_bytes(payload) <= _MODEL_CATALOGUE_LINE_LIMIT:
        return
    rows = snapshot.get("pending_gates")
    if isinstance(rows, list) and len(rows) > 1:
        snapshot["pending_gates"] = rows[:1]
        snapshot["pending_gates_truncated"] = True
        if _frame_line_bytes(payload) <= _MODEL_CATALOGUE_LINE_LIMIT:
            return
    snapshot.pop("pending_gates", None)
    snapshot.pop("pending_gates_total", None)
    snapshot.pop("pending_gates_truncated", None)


def _yield_asks_when_the_frame_has_no_room(
    snapshot: dict[str, Any], payload: dict[str, Any]
) -> None:
    """Drop ask rows — tails, then the head — when the frame it rides is already
    full, and the ``asks_open`` tally only if even that cannot pay.

    THE LAST-RESORT YIELD, and the reason it is needed rather than a smaller
    constant: the attach frame has essentially no slack at the all-maximum shape
    the class guard measures (1,048,576-byte line; the fixture sat ~100 B under
    it before this field existed), so there is NO ask budget, however small, that
    both carries a question and fits that frame. A field that overflowed the
    socket while carrying a question would be worse than one that says nothing.

    It measures the REAL payload — the dict the socket actually writes, which is
    the same shape ``_frame_line_bytes`` charges for — and that is a fix rather
    than a style note: the first revision rebuilt a ``{"op": "frontend_sync",
    …}`` envelope from the snapshot, omitting ``epoch``/``sequence``/
    ``live_cursor`` and using the PUSH shape where the cap uses the RPC reply
    shape, under-counting by ~220 B against ~110 B of slack. The branch could
    therefore fail to fire and the WHOLE frame would degrade to fit instead of
    this one field yielding.

    It runs AFTER ``_bound_model_catalogue_in_place`` deliberately: the
    catalogue's budget is the frame's residual, so it has already taken
    everything available, and this is the last field to give way — the same
    ordering rule the goal record follows, one step further down.

    IT YIELDS IN STEPS, SMALLEST LOSS FIRST, re-measuring after each, because
    the ask the user must answer is worth more than any byte the frame could
    otherwise keep and an all-or-nothing yield threw the head ask away to save
    the tail's bytes:

    1. the TAIL goes and the HEAD row stays whole (``asks_truncated`` says the
       list is a prefix) — the rule :func:`bound_ask_rows` applies to the
       text budget, extended to the frame. Unlike that bound, the head does
       NOT always survive here: a lone head that cannot fit goes at step 2
       (with one row, step 1 has no tail to drop). While a row rides, an
       ask-kind ``pending_gate`` mirror is suppressed by the client in
       favour of the Asks panel, which is the surface that can answer a
       remote ask;
    2. the rows go and the TALLY stays — the same absence form
       :func:`_bound_asks_in_place` ships (``asks_open`` is the capability
       signal; ``asks_truncated`` goes with the rows it describes).
       RESIDUAL BAND, not covered by this step: ``asks_open`` is core's
       capability signal, but the shipped desktop client suppresses the
       ask-kind ``pending_gate`` mirror on the ROWS only (local-operator-ui
       ``ask-queue.ts`` ``sessionAsks`` returns null unless ``asks`` is an
       array), so a frame that lands here still draws the legacy dock, which
       cannot answer a remote ask. Because the receipt tail is trimmed first,
       this band is only a frame over the line by MORE than the whole tail
       can pay (~60 KB at the 200-row ``USAGE_COMPONENT_CAP``). Core cannot
       close it alone — popping the mirror with the rows would leave the ask
       with no answering surface — so the fix is UI-side: suppress on rows OR
       tally and render from the aggregate ``GET /v1/desktop/asks``;
    3. only then the tally goes too.

    STEP 3 IS THE ONE PLACE THE TALLY YIELDS WITH THE ROWS (the WIRE FIX's
    documented residual): every earlier bound keeps ``asks_open`` even when it
    drops every row, and this step is reserved for the frame that cannot
    afford even the ~20 B tally — the all-maximum shape the line cap refuses.
    A client losing the capability signal HERE loses it to a frame that cannot
    carry anything (a re-sync restores it), and it is NOT a claim about the
    FEATURE: ``N2``'s gate is the publisher's (the flag and a host that can
    show an ask), and the cross-session aggregate route carries the view that a
    frame this full cannot.
    """
    rows = snapshot.get("asks")
    if not rows:
        return
    if _frame_line_bytes(payload) <= _MODEL_CATALOGUE_LINE_LIMIT:
        return
    if isinstance(rows, list) and len(rows) > 1:
        # Step 1. Rows arrive in the fold's order (open first), so the head is
        # the ask the surface must answer; it is never cut inside (a partial
        # row is one the queue refuses to accept an answer for).
        snapshot["asks"] = rows[:1]
        snapshot["asks_truncated"] = True
        if _frame_line_bytes(payload) <= _MODEL_CATALOGUE_LINE_LIMIT:
            return
    # Step 2. The flag goes with the rows it describes: a frame carrying no list
    # must not claim one was clipped.
    snapshot.pop("asks", None)
    snapshot.pop("asks_truncated", None)
    if _frame_line_bytes(payload) <= _MODEL_CATALOGUE_LINE_LIMIT:
        return
    # Step 3, the documented residual.
    snapshot.pop("asks_open", None)


def _bound_model_catalogue_in_place(
    payload: dict[str, Any],
    snapshot: dict[str, Any],
    *,
    over_limit: bool | None = None,
) -> None:
    """Clip ``model_catalogue`` to whatever the frame has left, honestly.

    Measures the frame as it will actually be sent and spends the remainder on
    catalogue rows, so an ordinary session keeps every model and only a frame
    that could not be transmitted at all is clipped. See
    :data:`MODEL_CATALOGUE_FLOOR_ROWS` for the arithmetic and for why this
    budget is residual rather than a constant like the job-text one.

    The flag is set BEFORE the search so every measurement pays for the key
    that actually ships, then CLEARED again when the search kept every row --
    clearing can only shrink the line, so a frame that fit with the flag still
    fits without it. What the reader sees is therefore true in both
    directions: ``model_catalogue_truncated`` is set exactly when rows were
    dropped. A silently short catalogue is the failure mode this closes, and a
    complete list that claims to be partial is the same lie inverted -- it
    sends the user hunting for a model that was never omitted.

    ``over_limit`` lets ``sync_wire_payload`` hand in the post-job-pass
    measurement it already took to decide whether to enter the residual
    bounds at all, so this helper does not serialise the same over-limit
    frame a second time before starting its binary search. Omitting it
    measures here, for direct callers and tests.
    """
    rows = snapshot.get("model_catalogue")
    if not isinstance(rows, list) or not rows:
        return
    # The whole frame is measured as it will actually be written, rather than
    # summing per-row estimates against a budget. Estimating was tried and was
    # quietly wrong by 22 bytes on a full frame: the envelope, the flag's own
    # key and JSON's separators are all paid for by the LINE, not by the rows,
    # so any arithmetic that reconstructs the total from its parts is a second
    # model of the serializer that drifts from the real one. The size of the
    # thing being sent is the only quantity the socket cares about.
    if over_limit is None:
        over_limit = _frame_line_bytes(payload) > _MODEL_CATALOGUE_LINE_LIMIT
    if not over_limit:
        return
    # Binary search for the longest prefix that fits. The runtime's order is the
    # picker's order, so a prefix keeps the most relevant rows rather than an
    # arbitrary slice, and the flag below stops the short list from reading as
    # a complete one (MODEL_CATALOGUE_FLOOR_ROWS).
    #
    # O(log n) serializations of a frame that is already ~1 MB, on the ONLY
    # path that overflows: an ordinary session returns above without ever
    # serializing twice.
    snapshot["model_catalogue_truncated"] = True
    low, high = MODEL_CATALOGUE_FLOOR_ROWS, len(rows)
    while low < high:
        middle = (low + high + 1) // 2
        snapshot["model_catalogue"] = rows[:middle]
        if _frame_line_bytes(payload) <= _MODEL_CATALOGUE_LINE_LIMIT:
            low = middle
        else:
            high = middle - 1
    # The floor wins even when it does not fit: an empty picker claims the
    # session can switch to nothing, which is a lie the reader cannot detect,
    # and a frame this large is unsendable for reasons the catalogue cannot fix.
    snapshot["model_catalogue"] = rows[:low]
    # An oversized frame does not imply a clipped catalogue. When the overflow
    # comes from other fields and the catalogue is already at or below the
    # floor, the search keeps every row -- and the flag set above would then
    # tell the reader models are missing when none are. Withdraw it.
    if low >= len(rows):
        snapshot.pop("model_catalogue_truncated", None)


#: Fixed byte overhead of ``_frame_line_bytes``'s RPC envelope + trailing ``\n``
#: around ``json.dumps(payload)`` (``{"op": "result", "req": 9999999999, "data": }\n``).
_FRAME_ENVELOPE_OVERHEAD: Final = (
    len(json.dumps({"op": "result", "req": 9_999_999_999, "data": 0})) + 1 - 1
)


def _estimate_json_bytes_upper(obj: Any, *, limit: int) -> int:
    """Provable upper bound on ``len(json.dumps(obj))`` (ASCII), short-circuiting past ``limit``.

    Because default ``json.dumps`` uses ``ensure_ascii=True`` and ``(", ", ": ")``
    separators (strictly >= compact ``(",", ":")``), an estimate ``<= limit``
    proves BOTH the default and compact serialized wire lengths are ``<= limit``
    without allocating a throwaway full-payload JSON string.

    Worst-case character expansions accounted for:
    - ASCII strings ``<= 1024`` chars: ``6x`` (covers ``\\u00XX`` control escapes)
      plus 2 quotes, O(1) via ``str.isascii()``.
    - Non-ASCII strings ``<= 1024`` chars: ``12x`` (covers UTF-16 surrogate pairs
      ``\\uXXXX\\uYYYY`` for astral code points ``U+10000..U+10FFFF``) plus 2 quotes.
    - Large strings ``> 1024`` chars: exact zero-alloc length for printable ASCII
      (``len + count('"') + count('\\\\') + 2``), else C ``encode_basestring_ascii``
      so a single ellipsis ``…`` in a 50 KiB block never inflates 12x.
    - ``int``: ``bit_length // 3 + 2`` (provably ``>= len(str(n))`` for all ``n``).
    - ``float``: ``26`` (provably ``>= len(repr(x))`` for all IEEE-754 doubles).
    - Unknown / subclass types: immediately return ``limit + 1`` to force exact
      ``json.dumps`` measurement.
    """
    if limit < 0:
        return 1
    total = 0
    stack: list[Any] = [obj]
    pop = stack.pop
    append = stack.append
    extend = stack.extend
    _str, _dict, _list, _tuple, _int, _float, _bool = str, dict, list, tuple, int, float, bool
    while stack:
        val = pop()
        t = type(val)
        if t is _str:
            n = len(val)
            if n <= 1024:
                total += n * (6 if val.isascii() else 12) + 2
            elif val.isascii() and val.isprintable():
                total += n + val.count('"') + val.count("\\") + 2
            else:
                total += len(_encode_basestring_ascii(val))
        elif t is _dict:
            k = len(val)
            total += 4 * k if k else 2
            if total > limit:
                return total
            for key, item in val.items():
                kt = type(key)
                if kt is _str:
                    kn = len(key)
                    if kn <= 1024:
                        total += kn * (6 if key.isascii() else 12) + 2
                    elif key.isascii() and key.isprintable():
                        total += kn + key.count('"') + key.count("\\") + 2
                    else:
                        total += len(_encode_basestring_ascii(key))
                elif key is None:
                    total += 6
                elif kt is _bool:
                    total += 7
                elif kt is _int:
                    total += (key.bit_length() // 3) + 4
                elif kt is _float:
                    total += 28
                else:
                    return limit + 1
                vt = type(item)
                if vt is _str:
                    n = len(item)
                    if n <= 1024:
                        total += n * (6 if item.isascii() else 12) + 2
                    elif item.isascii() and item.isprintable():
                        total += n + item.count('"') + item.count("\\") + 2
                    else:
                        total += len(_encode_basestring_ascii(item))
                elif item is None:
                    total += 4
                elif vt is _bool:
                    total += 5
                elif vt is _int:
                    total += (item.bit_length() // 3) + 2
                elif vt is _float:
                    total += 26
                elif vt is _dict or vt is _list or vt is _tuple:
                    append(item)
                else:
                    return limit + 1
            if total > limit:
                return total
        elif t is _list or t is _tuple:
            k = len(val)
            total += 2 * k if k else 2
            if total > limit:
                return total
            extend(val)
        elif val is None:
            total += 4
        elif t is _bool:
            total += 5
        elif t is _int:
            total += (val.bit_length() // 3) + 2
        elif t is _float:
            total += 26
        else:
            return limit + 1
        if total > limit:
            return total
    return total


def _frame_exceeds_limit(payload: dict[str, Any], limit: int | None = None) -> bool:
    """Return ``_frame_line_bytes(payload) > limit``, skipping ``json.dumps`` when provably under.

    Reads :data:`_MODEL_CATALOGUE_LINE_LIMIT` dynamically when ``limit`` is
    omitted so test monkeypatches continue to take effect. Whenever the
    conservative upper bound crosses ``limit``, falls back to exact
    :func:`_frame_line_bytes` so trimming behavior stays 100% bit-for-bit
    identical.
    """
    cap = _MODEL_CATALOGUE_LINE_LIMIT if limit is None else limit
    if (
        _FRAME_ENVELOPE_OVERHEAD
        + _estimate_json_bytes_upper(payload, limit=cap - _FRAME_ENVELOPE_OVERHEAD)
        <= cap
    ):
        return False
    return _frame_line_bytes(payload) > cap


def _frame_line_bytes(payload: dict[str, Any]) -> int:
    """Bytes the writer will put on the wire for this payload, delimiter included.

    Mirrors the transport exactly — default ``json.dumps`` separators plus the
    newline the writer appends — because a budget measured any other way is a
    budget for a line nobody sends. One payload leaves through TWO envelopes:
    the attach push frame ``{"op": "frontend_sync", "data": ...}``, and the
    ``frontend_sync`` RPC's reply ``{"op": "result", "req": <seq>, "data":
    ...}`` whose ``req`` integer outgrows the op-name saving by one byte per
    digit. Measuring only the push frame let the catalogue binary search park
    the line within that envelope delta of the cap, so the RPC reply measured
    OVER it and the handler paid the difference by degrading a perfectly good
    display page to ``full_required`` — bytes the envelope added, not the page.
    Surfaced when a wire-key rename moved the page size by two bytes and a
    boundary-parked fixture flipped sides; the overshoot was always reachable.
    The reply's ``req`` is a per-connection int sequence, so a 10-digit id
    bounds any attach that will outlive this reserve.

    The ``len`` is a CHARACTER count, which is exactly the UTF-8 byte count
    because the default ``json.dumps`` (``ensure_ascii=True``) escapes every
    non-ASCII code point to an ASCII ``\\uXXXX`` sequence. Do not pass
    ``ensure_ascii=False`` here without restoring ``.encode()``.
    """
    return len(json.dumps({"op": "result", "req": 9_999_999_999, "data": payload})) + 1


# A hot proof is optional display acceleration, not the original transcript.
# Sixteen 64-KiB UTF-8 records can exceed the ENTIRE 1-MiB socket frame once
# JSON escapes non-ASCII child payloads. Charge actual wire bytes, in aggregate,
# and keep the full attestations in the existing indexed archive/store instead.
PEER_CYCLE_DISPLAY_WIRE_BUDGET_BYTES = 64 * 1024


def _bound_peer_cycle_display_in_place(
    fields: dict[str, Any], *, payload: dict[str, Any] | None = None
) -> None:
    """Yield complete proof, never truncated proof that could grant ownership.

    A metadata-budget marker is withholding, NOT proof refutation. Updated
    history readers can obtain complete records from the indexed archive; other
    readers keep the original rows visible. Only the wire copy is changed; the
    authoritative store and indexed archive retain all the source facts. Like the
    money-table yield, a snapshot with no residual room omits this OPTIONAL
    accelerator altogether rather than preventing attach. Absence grants no
    grouping authority and is already valid for legacy/non-capable owners.
    """
    value = fields.get("peer_cycle_display")
    if not isinstance(value, dict):
        return
    if _live_row_cost(value) > PEER_CYCLE_DISPLAY_WIRE_BUDGET_BYTES:
        from local_operator.harness.peer_cycle_display import HOT_RECORDS

        refs = value.get("refs")
        # Budgeted DTO absence must not revoke a previously validated same-
        # owner graph. `unavailable` is the consumer's HARD-refusal vocabulary;
        # only source/validation conflicts, never this byte cap, belong there.
        # Use the archive/page metadata-budget and remaining-ID vocabulary.
        budgeted: dict[str, Any] = {"records": [], "status": "metadata_budget"}
        if (
            isinstance(refs, list)
            and len(refs) <= HOT_RECORDS
            and all(isinstance(ref, str) and ref for ref in refs)
        ):
            budgeted["refs"] = list(refs)
            budgeted["remaining"] = list(refs)
        if _live_row_cost(budgeted) > PEER_CYCLE_DISPLAY_WIRE_BUDGET_BYTES:
            budgeted = {
                "records": [],
                "status": "metadata_budget",
                "remaining_count": len(budgeted.get("remaining", ())),
            }
        fields["peer_cycle_display"] = budgeted
    if payload is not None and _frame_line_bytes(payload) > _MODEL_CATALOGUE_LINE_LIMIT:
        fields.pop("peer_cycle_display", None)


def _bound_goal_record_in_place(
    payload: dict[str, Any],
    snapshot: dict[str, Any],
    *,
    over_limit: bool | None = None,
) -> None:
    """Yield the goal record's PAYLOAD when the frame it would ride is over the line.

    ``goal_history`` is bounded at ENTRY by the record (a swept list of clipped
    entries), and that is still not a wire bound: the entry cap says how big the
    list may get, not that the frame carrying it fits. A frame that has none to
    give would therefore be refused by the socket, which is the failure this
    field must never be the cause of — so when the frame is over, the record
    becomes its KEY SKELETON and nothing else:

    * the HISTORY is dropped entirely and ``goal_history_truncated`` is set — the
      flag is what keeps a reader from reading an empty list as "no completed
      goals", the lie ``model_catalogue_truncated`` exists to prevent;
    * the JUDGE is yielded to ``None``.

    The whole payload yields rather than a clipped share of it, and the reason is
    the measured price of the alternative: keeping the judge's four keys with its
    reason clipped to 200 characters costs **287 B** of a frame that has none to
    give, to render one tooltip line — against 20 B for the key alone. The judge
    is also the one part of this record that is a LIVE projection rather than
    accumulated data: the next frame rebuilds it from the session, while the
    fields this frame is over for are the bounded ones whose budgets are already
    spent. ``None`` is a shape the contract already defines (the field is
    ``dict[str, Any] | None`` and a reader must tolerate its absence), so this
    degrades the tooltip rather than lying about anything.

    Neither ``goal``, ``goal_status`` nor any count is touched: the ACTIVE goal
    and whether it is DONE are the two things on this frame a user is looking at,
    and they are the whole reason the skeleton is kept.

    Measured the way the neighbouring bounds measure — :func:`_frame_line_bytes`
    over the frame as it will actually be sent, not arithmetic over parts —
    because a budget measured any other way is a budget for a frame nobody sends.
    It runs BEFORE the per-job text pass and therefore before the catalogue's
    residual search (which must stay LAST, so it can spend what nothing else
    will): the bytes this yields are then available to those passes rather than
    being freed after they have already settled. The trade that ordering makes,
    stated so a later editor does not "fix" it: on a frame that is over the line
    for reasons this record cannot fix (a roster past every cap), the record
    yields even though the frame still would not fit. The alternative — yielding
    it after the catalogue has fitted itself — clips the catalogue to make room
    for a record that is then thrown away, which loses both.

    ``over_limit`` lets ``sync_wire_payload`` hand in the verdict of the
    measurement it already took to decide whether to call this at all — the
    helper then does not serialise the same frame a second time. Omitting it
    measures here, which is what direct callers and the tests do.
    """
    history = snapshot.get("goal_history")
    judge = snapshot.get("goal_judge")
    if not history and not isinstance(judge, dict):
        return
    if over_limit is None:
        over_limit = _frame_line_bytes(payload) > _MODEL_CATALOGUE_LINE_LIMIT
    if not over_limit:
        return
    if isinstance(history, list) and history:
        snapshot["goal_history"] = []
        snapshot["goal_history_truncated"] = True
    if isinstance(judge, dict):
        snapshot["goal_judge"] = None


#: Bounds on the ask wire: what the field may carry, and why they are COUNTS.
#:
#: The fold caps the LIST (``asks.policy.PROJECTION_CAP``, 20 rows, open first),
#: and that is a bound on count — not on bytes. A question, its option labels and
#: the consequences under them are all model-authored free text, so twenty rows
#: of it measured 28 KB on the class guard's all-maximum fixture: a field that
#: could push the attach frame through the socket line on its own, which is the
#: shape this module's wire bounds exist to close. The frame had ~110 B of slack
#: at this head, so the ask list's share has to be small and stated.
#:
#: WHAT A CAP MAY BOUND, AND WHAT IT MUST NOT. The first revision clipped the
#: question to 200 characters, every option LABEL to 60 and every description to
#: 80, each marked with an ellipsis. That spent the wrong currency, because two
#: of those fields are not display text:
#:
#: * the option LABEL is the ANSWER. The answering surface keys the selection on
#:   the label string and submits it verbatim — local-operator-ui's
#:   ``ask-panel.tsx`` does ``selected.includes(option.label)``,
#:   ``data-ask-option={option.label}`` and ``onSelect(option.label)`` — and the
#:   ledger records exactly that string (``asks.jsonl``). A clipped label is a
#:   clipped ANSWER, not a shortened sentence. Measured on the operator's own
#:   store, in ``sessions/439818272d84/asks.jsonl``: an ask whose label is
#:   "Amend the clause: grade on client latency, record depth beside it" was
#:   recorded as "Amend the clause: grade on client latency, record depth besi…"
#:   — ``label[:60] + "…"``, byte for byte. The option the operator actually
#:   picked is where the collision landed (a 65-character label, and its two
#:   siblings are 68 and 63), which makes this the common case rather than the
#:   edge one: any label past 60 characters is a corrupted answer.
#: * the QUESTION and the DESCRIPTION are what the human reads to choose between
#:   the options. Truncating them leaves the reader deciding from a fragment, and
#:   the ellipsis is the only signal that anything is missing.
#:
#: So the rule here, and the constraint a later editor must keep: on the
#: ANSWERING surface a bound may bound the NUMBER of asks carried, never the
#: LENGTH of a field the user must read or act on. A truncated LIST is
#: recoverable — ``dropped`` marks it (``asks_truncated`` on the wire), the true
#: count still rides (``asks_open``), and the aggregate routes
#: (``GET /v1/desktop/asks``, ``GET /api/asks``) carry the rest; a truncated
#: ANSWER is not recoverable at all, and a truncated question is a decision made
#: on a fragment. What is forbidden is cutting a field THIS surface shows and
#: the answer then carries.
#:
#: LENGTH CLIPPING IS STILL RIGHT WHERE A FRAGMENT CANNOT BE AN ANSWER, and the
#: rule above deliberately does not reach those: ``asks.render._clip`` cuts
#: question text to 200 characters in the TIMEOUT NOTICE, a summarised
#: notification the user acts on through the ask list rather than through the
#: notice, and the TUI picker keeps its labels whole instead of cutting them
#: (``ask_picker._labels_must_all_fit``). Neither is this surface.
#:
#: The same rule one level up: A BOUND MAY DROP WHOLE ROWS, NEVER PART OF ONE.
#: An ask is answered atomically — ``AskQueue.respond`` refuses an answer that
#: leaves any question out (``_partial_answer_error``) — so a row missing a
#: question is a row nobody can submit, and a row missing an option is a choice
#: the reader never saw. Earlier revisions capped each row at 12 questions and
#: 10 options; a live 16-question ask then rendered 12, the card answered those
#: 12, and the queue refused every submit ("every question must be answered at
#: once: … has no entry"). A row-level drop is recoverable (``dropped`` /
#: ``asks_truncated``, and the aggregate routes carry the rest); a partial row
#: is not. What bounds the BYTES of one huge head row is the frame, not this
#: function, and each route has its own backstop. On the attach snapshot,
#: ``_yield_asks_when_the_frame_has_no_room`` yields in steps (tail rows, then
#: the head row, and the ``asks_open`` tally only last) and says so. On the
#: delta route nothing yields the field alone: ``fit_frame_for_wire`` →
#: ``relay_frame_or_degraded`` sheds the WHOLE ``frontend_update`` body —
#: every other change in that delta with it — as a sequenced ``degraded``
#: placeholder, and the viewer re-syncs. Either way the
#: ask stays answerable through the aggregate ``GET /v1/desktop/asks``.
#:
#: The ask field's text budget, and the allowance for the TAIL only. Spent in the
#: fold's own order (open first) so the rows that survive are the ones a user
#: must answer; a row that would push the field past it is left out WHOLE
#: (``dropped``), never clipped. The FIRST row is exempt from the budget as well
#: as from the drop — the surface must have the head ask to answer, and its
#: bytes must not spend the allowance the tail answers with (see
#: :func:`bound_ask_rows`). A frame that genuinely cannot carry the list at all
#: is handled by ``_yield_asks_when_the_frame_has_no_room``, which drops whole
#: rows (the head last) and says so rather than shipping something corrupt.
#: Maximum blocking gates carried on one wire frame; matches the ask fold cap.
PENDING_GATES_WIRE_CAP = 20
#: Tail text budget (chars) for ``pending_gates`` on the wire. The head row
#: always survives whole and does not spend this allowance, and no row's
#: ``detail`` is ever clipped — whole tail rows drop instead.
PENDING_GATES_WIRE_TEXT_BUDGET_CHARS = 6_000


def bound_pending_gate_rows(
    rows: Any,
    *,
    cap: int = PENDING_GATES_WIRE_CAP,
    budget: int = PENDING_GATES_WIRE_TEXT_BUDGET_CHARS,
) -> tuple[list[dict[str, Any]], bool]:
    """``(rows, dropped)``: bound ``pending_gates`` by count and tail text budget.

    Shared by :func:`sync_wire_payload` (attach snapshot) and
    ``FrontendStateStore.mutate`` (live deltas). The head row always survives
    whole and never spends the tail budget; tail rows drop whole so a gate's
    ``detail`` is never clipped.
    """
    if not isinstance(rows, list):
        return [], False
    kept: list[dict[str, Any]] = []
    spent = 0
    dropped = False
    for row in rows:
        if not isinstance(row, dict):
            continue
        raw_options = [o for o in (row.get("options") or []) if isinstance(o, dict)]
        options = [dict(option) for option in raw_options]
        charge = (
            len(str(row.get("title") or ""))
            + len(str(row.get("detail") or ""))
            + len(str(row.get("bridge_notice") or ""))
            + len(str(row.get("session_name") or ""))
            + sum(
                len(str(option.get("label") or "")) + len(str(option.get("description") or ""))
                for option in options
            )
        )
        if kept and (len(kept) >= cap or spent + charge > budget):
            dropped = True
            break
        kept.append({**row, "options": options})
        if len(kept) > 1:
            spent += charge
    return kept, dropped


def _pending_gates_is_truncated(
    *,
    kept_count: int,
    dropped: bool,
    total: Any,
    already_truncated: Any,
) -> bool:
    """Whether ``pending_gates`` is a prefix of the live blocking queue."""
    return (
        dropped
        or already_truncated is True
        or (isinstance(total, int) and not isinstance(total, bool) and kept_count < total)
    )


def _bound_pending_gates_in_place(snapshot: dict[str, Any]) -> None:
    """Clip ``pending_gates`` to its wire bound on the attach snapshot route.

    Unlike ``asks``, an empty list ``[]`` is kept in place because presence of
    ``pending_gates`` (even ``[]``) is the capability proxy for queued gates.
    Preserves ``pending_gates_truncated: True`` when re-serializing a follower
    snapshot whose rows were already bounded by the owner.
    """
    rows = snapshot.get("pending_gates")
    if not isinstance(rows, list):
        return
    kept, dropped = bound_pending_gate_rows(rows)
    snapshot["pending_gates"] = kept
    if _pending_gates_is_truncated(
        kept_count=len(kept),
        dropped=dropped,
        total=snapshot.get("pending_gates_total"),
        already_truncated=snapshot.get("pending_gates_truncated"),
    ):
        snapshot["pending_gates_truncated"] = True
    else:
        snapshot.pop("pending_gates_truncated", None)


ASK_WIRE_TEXT_BUDGET_CHARS = 6_000


def bound_ask_rows(
    rows: Any, *, budget: int = ASK_WIRE_TEXT_BUDGET_CHARS
) -> tuple[list[dict[str, Any]], bool]:
    """``(rows, dropped)``: the ask list bounded to what this field may carry.

    ONE implementation for BOTH routes that serialize asks — the attach snapshot
    in :func:`sync_wire_payload` and the delta in ``FrontendStateStore.mutate`` —
    because a bound applied on one route only is the leak this file records twice
    for jobs ("a bound placed only at the snapshot boundary holds for the first
    frame and leaks on every one after it").

    NOTHING INSIDE A ROW IS CUT (see the comment block above for the measured
    corruption that clipping text, and capping question counts, caused): the
    bound drops whole ROWS past the budget and nothing else, so every question,
    every option and every string a surface shows — and the label an answer
    records — is what the model wrote, and the ask a surface shows is one it
    can submit.

    The FIRST row always survives whole, and it does NOT spend the tail's
    allowance: it is the ask the user must answer, so charging its bytes into
    the budget would leave the field already over and drop every later row — an
    over-budget head ask silently taking the tail asks off the wire is the
    opposite of what the exemption is for (review round 1, MAJOR-1).
    ``dropped`` says whether anything was left out, so a client can be told the
    list is a prefix instead of inferring it from a count.
    """
    if not isinstance(rows, list):
        return [], False
    kept: list[dict[str, Any]] = []
    spent = 0
    dropped = False
    for row in rows:
        if not isinstance(row, dict):
            continue
        raw_questions = [q for q in (row.get("questions") or []) if isinstance(q, dict)]
        questions: list[dict[str, Any]] = []
        charge = 0
        for question in raw_questions:
            raw_options = [o for o in (question.get("options") or []) if isinstance(o, dict)]
            # ``dict(option)`` rather than a rebuilt pair: the whole option rides,
            # and any key a later schema adds rides with it instead of being
            # dropped by a two-key reconstruction.
            options = [dict(option) for option in raw_options]
            questions.append({**question, "options": options})
            charge += len(str(question.get("question") or ""))
            # The suggested terminal command (`AskQuestion.command`, up to 500
            # chars) rides the same frame, so it spends the same budget: an
            # uncharged field would let a tail of command-bearing rows outgrow
            # the bound this function exists to keep.
            charge += len(str(question.get("command") or ""))
            charge += sum(
                len(str(option.get("label") or "")) + len(str(option.get("description") or ""))
                for option in options
            )
        if kept and spent + charge > budget:
            # The TAIL gives way, whole rows at a time — the same "the cap keeps
            # what the reader loads first" rule the effort lineage uses, applied
            # to rows rather than to characters.
            dropped = True
            break
        kept.append({**row, "questions": questions})
        if len(kept) > 1:
            # The HEAD row is exempt from the budget, so it must not SPEND it
            # (review round 1, MAJOR-1): charging its bytes into ``spent`` left
            # the field already past budget and dropped every row after it, so
            # one over-budget head ask took three answerable tail asks off the
            # wire. Only rows the budget actually governs are charged.
            spent += charge
    return kept, dropped


def bound_ask_snapshot_in_place(snapshot: dict[str, Any]) -> None:
    """The wire's ask bound, for a caller that replaces the rows AFTER serialization.

    The desktop's COLD override (``server/utils/desktop_sessions._cold_ask_rows``)
    serves a facade's ask rows from the durable index, and it does so on the
    already-serialized snapshot — i.e. after :func:`sync_wire_payload` bounded the
    facade's OWN list. Re-binding here is what keeps one policy for both: a frame
    must not carry rows past ``ASK_WIRE_TEXT_BUDGET_CHARS`` just because they came
    from the index, and ``asks_truncated`` must describe the rows it ships beside.
    A second spelling of this policy at the call site is the leak this module
    records twice for jobs ("a bound placed only at the snapshot boundary holds
    for the first frame and leaks on every one after it").
    """
    _bound_asks_in_place(snapshot)


def _bound_asks_in_place(snapshot: dict[str, Any]) -> None:
    """Clip the queued-ask list to its wire bound on the SNAPSHOT route.

    The rows themselves are bounded by :func:`bound_ask_rows`; this function is
    the wire boundary's policy: ship the prefix, and say so when rows were left
    out. A list that will not fit at all ships ABSENCE for the ROW KEY (see the
    constants above for the measured reason) — but the TALLY STAYS, because it
    is the capability signal now (the WIRE FIX): a frame that cannot afford
    rows it did not have room for must still say the queued engine is live,
    and the ~30 B tally is what says it. Only the last-resort yield
    (``_yield_asks_when_the_frame_has_no_room``, which runs when the WHOLE
    frame is at the line cap) may drop the tally too; that is the documented
    bounded-frame residual.
    """
    rows = snapshot.get("asks")
    if not isinstance(rows, list):
        return
    kept, dropped = bound_ask_rows(rows)
    if not kept:
        snapshot.pop("asks", None)
        # ``asks_open`` deliberately stays: the rows are absent, the
        # capability signal rides. ``asks_truncated`` goes with the rows it
        # describes (a frame with no list must not claim one was clipped).
        snapshot.pop("asks_truncated", None)
        return
    snapshot["asks"] = kept
    if dropped:
        # ``asks_open`` keeps its meaning (how many of the session's asks are
        # still OUTSTANDING — the open ones, #2388); this says the
        # frame could not carry every row. Present only when true, so absence
        # reads as "nothing was dropped" — the additive-defaulted shape the rest
        # of this payload uses. The catalogue's ``model_catalogue_truncated`` is
        # the precedent, and QA's reproduction (20 long asks shipped as 9 rows
        # beside ``asks_open: 20``) is why it exists.
        snapshot["asks_truncated"] = True


#: Rows a serialized ``spend_channels`` object may carry before the remainder
#: is GROUPED into one aggregate row.
#:
#: The row list is the one part of the object that scales with the session's
#: own history: one row per serving identity (the inference split) plus one per
#: metered channel/provider/model, and every row costs ~200 bytes of JSON. The
#: attach frame's all-maximum shape has ~24 bytes of margin, so a list bounded
#: only by the session can never be a wire bound. Twelve covers every shape a
#: normal session produces (the worst real session measured on this host had
#: 9); bytes past that are bought for a table no surface shows at once.
SPEND_CHANNEL_ROW_CAP = 12


def _cap_spend_channel_rows_in_place(channels: Any) -> None:
    """Bound ONE serialized ``spend_channels`` row list, grouping the remainder.

    Rows past :data:`SPEND_CHANNEL_ROW_CAP` are GROUPED, not dropped: their
    stated money is summed into one ``other`` row whose ``knowledge`` is the
    worst of theirs, so the table's parts still sum to the published total —
    the invariant ``combine`` exists to keep — and a reader can see that more
    channels exist. The ``by_basis`` buckets are computed over every record and
    are NOT touched by the grouping, so the headline and the basis line stay
    exact even for a clipped table.

    Shared by both routes on purpose: the object rides the attach snapshot AND
    every refresh delta, and a bound placed only at the snapshot boundary holds
    for the first frame and leaks on every one after it (the rule this file
    records for the job fields). The phone's own read
    (``FrontendStateStore.spend_channels_copy``) reuses this bound as well, so
    the mobile projection and the desktop frame cap the same list the same way
    instead of agreeing by inspection.
    """
    if not isinstance(channels, dict):
        return
    rows = channels.get("rows")
    if not isinstance(rows, list) or len(rows) <= SPEND_CHANNEL_ROW_CAP:
        return
    # NAMED CHANNELS WIN THE BUDGET. Rows arrive in display order with the
    # inference split first — up to ``IDENTITY_CAP`` (32) rows of ONE channel —
    # so a plain "first twelve" cap would let inference filler push every
    # image/tts/stt/search row into the aggregate and the panel could not name
    # a single metered channel (review round 2, m2). Selection is
    # deterministic: every non-inference row keeps its place up to the cap
    # (wire order among those), inference rows take what is left; anything
    # still over is the aggregate. The final list preserves wire order, so the
    # table's hierarchy is unchanged.
    named = [row for row in rows if row.get("channel") != "inference"]
    inference = [row for row in rows if row.get("channel") == "inference"]
    kept_named = named[:SPEND_CHANNEL_ROW_CAP]
    kept_inference = inference[: max(0, SPEND_CHANNEL_ROW_CAP - len(kept_named))]
    kept_ids = {id(row) for row in kept_named} | {id(row) for row in kept_inference}
    kept = [row for row in rows if id(row) in kept_ids]
    dropped = [row for row in rows if id(row) not in kept_ids and isinstance(row, dict)]
    stated = [
        int(row["amount_micro"])
        for row in dropped
        if isinstance(row.get("amount_micro"), int)
        and not isinstance(row.get("amount_micro"), bool)
    ]
    degraded = any(
        row.get("amount_micro") is None
        or str(row.get("knowledge") or "") in {"partial", "floor", "unknown"}
        for row in dropped
    )
    channels["rows"] = kept + [
        {
            # ``other`` is the closed set's own overflow channel (see
            # ``channel_spend.CHANNELS``), and the panel's rank order already
            # sorts it last — the aggregate cannot displace a named row.
            "channel": "other",
            "provider": "",
            "model": "",
            "label": f"other channels ({len(dropped)})",
            # No unit count: the aggregate mixes channels, so any number would
            # be a fabricated one (the same rule that keeps ``units`` null on a
            # row whose count was never recorded).
            "units": None,
            "unit": "",
            "amount_micro": sum(stated) if stated else None,
            "knowledge": "partial" if degraded else "exact",
            "basis": [],
            "price_versions": [],
        }
    ]


def _bound_spend_channels_in_place(snapshot: dict[str, Any]) -> None:
    """Omit the null form of ``spend_channels`` and cap its row list.

    WHY THE NULL IS OMITTED: on the attach frame's all-maximum fixture the key
    costs exactly 24 bytes (``,"spend_channels": null``) and that fixture's
    entire remaining margin was 24 bytes, so an object that is NOT published
    must cost nothing on the wire. Absent and null mean the same thing here
    (``None`` is "this build publishes no channel ledger"), which is why
    dropping the key loses nothing a reader can act on.
    """
    channels = snapshot.get("spend_channels")
    if channels is None:
        snapshot.pop("spend_channels", None)
        return
    _cap_spend_channel_rows_in_place(channels)


def _yield_spend_channels_when_the_frame_has_no_room(
    payload: dict[str, Any], snapshot: dict[str, Any]
) -> None:
    """Drop the channel object when the frame it would ride cannot be sent.

    THE LAST-RESORT YIELD for the money table, and it runs BEFORE the ask yield
    deliberately: an object that gives way here is re-published by the next
    money event or refresh (the field is read from the store and rebuilt from
    the journal), while a dropped ask has no second route on this frame. It
    measures the REAL payload the socket writes — the same shape
    ``_frame_line_bytes`` charges for, so the branch cannot fail to fire the way
    the ask yield's first revision could — and it runs after every other bound
    so the residual budgets have already accounted for what they can.
    """
    if not isinstance(snapshot.get("spend_channels"), dict):
        return
    if _frame_line_bytes(payload) <= _MODEL_CATALOGUE_LINE_LIMIT:
        return
    snapshot.pop("spend_channels", None)


def _bound_live_events_in_place(snapshot: dict[str, Any]) -> None:
    """Clip the in-flight seed's retained tool results to their wire bound.

    See :data:`LIVE_EVENT_TEXT_FRAME_BUDGET_CHARS` for why the seed grew a
    bound at all and why it clips TEXT instead of dropping rows: every retained
    end must survive as a row, because the row is what settles the card.

    The budget is shared only across the rows that actually carry result text,
    for the reason :func:`_bound_job_text_in_place` gives — the common row
    contributes nothing, and dividing by it would starve the few that do. The
    floor wins over an arithmetically smaller share so a turn with very many
    calls still hands each card a legible line rather than an empty one; that
    trades an exactly-proportional budget for a guarantee the card can settle,
    which is the property this field exists to provide.

    Truncation is marked with an ellipsis, as the neighbouring text bounds do
    it, so a reader can tell a clipped preview from a tool that really did
    return that little.
    """
    events = snapshot.get("live_events")
    if not isinstance(events, list):
        return
    # Row COUNT first, then per-row text: see :data:`LIVE_EVENT_END_ROWS_MAX`
    # for why the text budget alone leaves the frame reachable.
    #
    # An evicted end takes its START with it. Evicting the end alone would
    # leave the start behind as a card the viewer paints LIVE and can never
    # settle — a stranded spinner, and then an `⊘ interrupted` at retirement on
    # a call that succeeded. That is the precise artefact this retention was
    # added to remove, so the cap must not reintroduce it by the back door.
    # A start with no end is a call still RUNNING and is always kept: that card
    # is the one the viewer most needs.
    end_positions = [
        index
        for index, item in enumerate(events)
        if isinstance(item, dict) and item.get("type") == "tool_execution_end"
    ]
    if len(end_positions) > LIVE_EVENT_END_ROWS_MAX:
        evicted_ends = end_positions[: len(end_positions) - LIVE_EVENT_END_ROWS_MAX]
        evicted = set(evicted_ends)
        settled = {
            str(events[index].get("tool_call_id") or "")
            for index in evicted_ends
            if events[index].get("tool_call_id")
        }
        for index, item in enumerate(events):
            if (
                isinstance(item, dict)
                and item.get("type") == "tool_execution_start"
                and str(item.get("tool_call_id") or "") in settled
            ):
                evicted.add(index)
        events = [item for index, item in enumerate(events) if index not in evicted]
        snapshot["live_events"] = events
    # Only ``tool_execution_end`` retains a payload; starts and message rows
    # are already small and are folded by phase, so they are not counted into
    # the share they would otherwise dilute.
    results = [
        result
        for item in events
        if isinstance(item, dict) and item.get("type") == "tool_execution_end"
        if isinstance(result := item.get("result"), dict)
    ]
    if not results:
        return
    share = max(LIVE_EVENT_TEXT_FLOOR_CHARS, LIVE_EVENT_TEXT_FRAME_BUDGET_CHARS // len(results))
    for result in results:
        _bound_live_result_in_place(result, share=share)


def _lower_bound_serialized_exceeds(value: Any, limit: int) -> bool:
    """Return True only when ``len(json.dumps(value, default=str)) > limit`` is certain.

    A pure lower bound: JSON serialization can never shorten a ``str`` (quotes
    plus any escapes add >= 2 chars), a ``dict`` (braces + keys + colons +
    separators), or a ``list`` (brackets + elements). Returning True short-
    circuits serializing multi-hundred-KB payloads whose size already exceeds
    the target budget; returning False always falls through to exact
    :func:`_live_row_cost`.
    """
    if limit < 0:
        return True
    total = 0
    stack: list[Any] = [value]
    while stack:
        cur = stack.pop()
        cur_type = type(cur)
        if cur_type is str:
            total += len(cur) + 2
        elif cur_type is dict:
            total += 2
            n_items = len(cur)
            if n_items > 1:
                total += (n_items - 1) * 2
            for key, item in cur.items():
                if type(key) is str:
                    total += len(key) + 4
                else:
                    total += 4
                if total > limit:
                    return True
                stack.append(item)
        elif cur_type is list or cur_type is tuple:
            total += 2
            n_items = len(cur)
            if n_items > 1:
                total += (n_items - 1) * 2
            if total > limit:
                return True
            stack.extend(cur)
        elif cur is None or cur is True:
            total += 4
        elif cur is False:
            total += 5
        elif cur_type is int or cur_type is float:
            total += 1
        if total > limit:
            return True
    return False


def _live_row_cost_exact(value: Any) -> int | None:
    """Return exact ``len(json.dumps(value, default=str))`` or ``None`` on failure."""
    try:
        return len(json.dumps(value))
    except TypeError:
        try:
            return len(_LIVE_ROW_COST_ENCODER(value))
        except Exception:  # noqa: BLE001 - see _live_row_cost contract
            return None
    except Exception:  # noqa: BLE001 - see _live_row_cost contract
        return None


def _live_row_cost(value: Any) -> int:
    """Serialized size of one payload, which is the only honest unit here.

    ``len(str)`` was the round-3 defect: it measures the fields this module
    thought to look at, so a payload under a different key was not "small", it
    was UNMEASURED. Serializing is what makes the budget total.
    """
    exact = _live_row_cost_exact(value)
    if exact is not None:
        return exact
    # A payload that will not serialize cannot be sized, so it is treated
    # as too big to keep rather than waved through unmeasured — the exact
    # mistake this function exists to stop making.
    #
    # Deliberately EVERY exception, not the `TypeError`/`ValueError` that
    # `json.dumps` documents. `default=str` calls `str()` on whatever it
    # does not recognise, so the failure mode is the payload's own
    # `__str__`, which may raise anything at all; a narrower clause lets
    # that propagate out of `sync_wire_payload` and fail the whole attach
    # over one unmeasurable block. Unreachable today — rows are built from
    # `event.model_dump(mode="json")` and are JSON-safe by construction —
    # but this function's entire contract is that nothing passes it
    # unmeasured, and a contract with a gap for "raised something
    # unexpected" is not that contract (round-4 MINOR-1).
    return LIVE_EVENT_TEXT_FRAME_BUDGET_CHARS + 1


def _live_block_cost(block: dict[str, Any]) -> int:
    """Exact ``_live_row_cost(block)``, avoiding JSON-encoding long plain ASCII text."""
    text = block.get("text")
    if (
        type(text) is str
        and len(text) > 128
        and text.isascii()
        and _ASCII_JSON_ESCAPE_RE.search(text) is None
    ):
        probe = dict(block)
        probe["text"] = ""
        base_cost = _live_row_cost_exact(probe)
        if base_cost is not None:
            return base_cost + len(text)
        return LIVE_EVENT_TEXT_FRAME_BUDGET_CHARS + 1
    return _live_row_cost(block)


def _bound_live_result_in_place(
    result: dict[str, Any],
    *,
    share: int,
    placeholder: str = LIVE_EVENT_BLOCK_ELIDED_PLACEHOLDER,
) -> None:
    """Spend one retained end's share across everything it actually carries.

    ``placeholder`` is the stand-in for a block this bound cannot clip (an
    image's base64, or any future payload under a key this module has never
    heard of). It is a parameter because this bound is now spent on a second
    frame with a different reader — an ``agent_end`` conversation frame bounded
    for the wire (``harness/wire.py``) — and a row elided from THAT frame must
    not tell the reader it was dropped from a reconnect snapshot it never rode.

    Driven by MEASURED cost rather than by key names, so a payload-bearing
    field cannot escape by not being a string (see
    :data:`LIVE_EVENT_TEXT_FRAME_BUDGET_CHARS` for the two that did).

    Order matters and is deliberate. ``details`` goes first: it is machine
    detail for a card the viewer is only settling, so it is the cheapest thing
    to lose and dropping it often buys the whole share back. Text is clipped
    next, because a clipped preview still tells the user what the tool said.
    Whole blocks are dropped last and only when they still do not fit, since a
    dropped block is the biggest loss of the three.

    Every branch keeps the row itself, and the row is what settles the card —
    dropping the row would strand the card live and re-open the
    ``⊘ interrupted`` artefact this retention exists to close.
    """
    if not _lower_bound_serialized_exceeds(result, share) and _live_row_cost(result) <= share:
        return
    # ``details`` is not rendered on the card at all (``on_tool_ended`` reads
    # it only for the write/edit counters), so an oversized one is pure weight
    # on a frame that must fit. The MCP bridge's ``server_result`` dump reached
    # 2.6 MB across 50 calls.
    details = result.get("details")
    details_cap = share // 4
    if details is not None and (
        _lower_bound_serialized_exceeds(details, details_cap)
        or _live_row_cost(details) > details_cap
    ):
        result["details"] = None
    blocks = [block for block in (result.get("content") or []) if isinstance(block, dict)]
    remaining = share
    # Per ROW, not per block: a result of many blocks would otherwise multiply
    # its own share and reinstate the unbounded shape one level further down.
    # The floor is a promise that the CARD stays legible, so it is spent once —
    # granting it to every block turns a shared ceiling into a per-block
    # entitlement, and N blocks then cost N x floor with no ceiling at all.
    # Measured when this guard was briefly lost in a rewrite: at the 100-row
    # cap the crossover was 42 text blocks per row, 1,102,743 B against a
    # 1,048,576 B limit, while the per-row form stays flat. ``content`` is
    # typed ``list[dict[str, Any]]`` and this module deliberately does not
    # enumerate what rides in it, so COUNT has to be bounded here for the same
    # reason SIZE is — a producer emitting many blocks is a change in data,
    # not a change in this file.
    floor_spent = False
    # Whether any block so far put text on the card, which is what a marker
    # needs to know to separate itself from it.
    emitted_text = False
    for block in blocks:
        text = block.get("text")
        if not isinstance(text, str) and _lower_bound_serialized_exceeds(block, remaining):
            cost = remaining + 1
        else:
            cost = _live_block_cost(block)
        if cost <= remaining:
            remaining -= cost
            # Tracked on the UNCLIPPED path too: the common shape is a small
            # caption that fits, followed by an image that does not, and it is
            # exactly that caption a marker must separate itself from.
            emitted_text = emitted_text or bool(block.get("text"))
            continue
        if isinstance(text, str):
            # Clip in CHARACTERS against the remaining budget, less the fixed
            # overhead of the block's own envelope, so a clipped block lands
            # under the share rather than merely smaller than it was.
            envelope = cost - len(text)
            allowance = remaining - envelope
            if not floor_spent:
                allowance = max(LIVE_EVENT_TEXT_FLOOR_CHARS, allowance)
                floor_spent = True
            allowance = max(0, allowance)
            if len(text) > allowance:
                block["text"] = text[:allowance] + "…"
        else:
            # No text to clip — an image's base64, or any future block whose
            # payload lives under a key this function has never heard of. It is
            # replaced rather than emptied so the row still reads as a block.
            #
            # The marker separates itself from whatever precedes it, because
            # ``ToolResult.text`` concatenates blocks with no delimiter and a
            # caption would otherwise run straight into it (round-4 Q4-2). Led
            # by the text ALREADY EMITTED rather than by block position: a
            # marker after an image-only block has nothing to separate from,
            # and would open the card with a blank line.
            block.clear()
            block["type"] = "text"
            block["text"] = (
                LIVE_EVENT_BLOCK_ELIDED_SEPARATOR + placeholder if emitted_text else placeholder
            )
        emitted_text = emitted_text or bool(block.get("text"))
        remaining = max(0, remaining - _live_block_cost(block))


def _bound_job_text_in_place(job: dict[str, Any], *, share: int) -> None:
    """Clip one serialized job row's free text to its wire bounds.

    See :data:`JOB_RESULT_WIRE_CHARS` for why these are safe to truncate and
    why ``error_text`` is treated differently, and
    :data:`JOB_TEXT_FRAME_BUDGET_CHARS` for why ``share`` exists: the per-field
    caps bound one ROW, and the share is this row's slice of the whole frame's
    text budget, so a deep roster cannot spend linearly more than a shallow one.
    The effective cap is the tighter of the two.

    Truncation is marked with an ellipsis so a reader can tell a clipped preview
    from a child that really did return that little — an unmarked cut reads as
    the whole answer.
    """
    for key, cap in (
        ("result_text", JOB_RESULT_WIRE_CHARS),
        ("prompt", JOB_PROMPT_WIRE_CHARS),
        ("error_text", JOB_ERROR_WIRE_CHARS),
    ):
        value = job.get(key)
        limit = min(cap, share)
        if isinstance(value, str) and len(value) > limit:
            job[key] = value[:limit] + "…"


def _fold_serialized_usage_rows_in_place(container: dict[str, Any], key: str) -> None:
    """Fold a serialized row's JSON receipt list (the wire-boundary shape)."""
    rows = container.get(key)
    # One row cannot fold into anything, so the common case costs a length
    # check and no validation.
    if not isinstance(rows, list) or len(rows) <= 1:
        return
    try:
        folded = _folded_components([Usage.model_validate(row) for row in rows])
    except Exception:  # noqa: BLE001 — odd accounting must not refuse an attach
        return
    container[key] = [item.model_dump(mode="json") for item in folded]


#: Weakref-safe caches for folded wire usage dicts/lists keyed by frozen usage
#: object identity. Every entry holds weak references (cleaned by ONE shared
#: callback per cache, never a per-entry closure) and verifies referent identity
#: on lookup so GC frees entries automatically and recycled ``id()`` addresses
#: can never collide.
_FOLDED_USAGE_CACHE_MAX: Final[int] = 2048
_FOLDED_USAGE_CACHE_LOCK = threading.RLock()
_FOLDED_USAGE_CACHE: dict[int, tuple[weakref.ReferenceType[_FrozenUsage], dict[str, Any]]] = {}
_FOLDED_DESCENDANT_CACHE: dict[
    tuple[int, ...],
    tuple[tuple[weakref.ReferenceType[_FrozenFrontendUsage], ...], list[dict[str, Any]]],
] = {}


def _clone_wire_value(value: Any) -> Any:
    """Clone plain JSON wire containers."""
    value_type = type(value)
    if value_type is dict:
        return {key: _clone_wire_value(item) for key, item in value.items()}
    if value_type is list:
        return [_clone_wire_value(item) for item in value]
    return value


#: Per-entry cleanup used to register a fresh ``weakref.ref(..., _release)``
#: closure for every cached usage/descendant — a tracked function object (and
#: its 3.14 ``__annotate__``) per cache entry, on the hottest frozen-state wire
#: path. Instead each dead weakref maps back to its cache key through a small
#: registry and ONE shared module-level callback cleans the entry, keeping the
#: immediate-eviction contract with zero per-entry Python callables.
_FOLDED_USAGE_REF_KEYS: dict[int, int] = {}
_FOLDED_DESCENDANT_REF_KEYS: dict[int, tuple[int, ...]] = {}


def _release_folded_usage(dead_ref: Any) -> None:
    key = _FOLDED_USAGE_REF_KEYS.pop(id(dead_ref), None)
    if key is None:
        return
    with _FOLDED_USAGE_CACHE_LOCK:
        entry = _FOLDED_USAGE_CACHE.get(key)
        if entry is not None and entry[0] is dead_ref:
            _FOLDED_USAGE_CACHE.pop(key, None)


def _release_folded_descendant(dead_ref: Any) -> None:
    key = _FOLDED_DESCENDANT_REF_KEYS.pop(id(dead_ref), None)
    if key is None:
        return
    with _FOLDED_USAGE_CACHE_LOCK:
        entry = _FOLDED_DESCENDANT_CACHE.get(key)
        if entry is not None and any(ref is dead_ref for ref in entry[0]):
            _FOLDED_DESCENDANT_CACHE.pop(key, None)
            for ref in entry[0]:
                _FOLDED_DESCENDANT_REF_KEYS.pop(id(ref), None)


def _drop_folded_usage_entry(key: int) -> None:
    """Remove one cache entry and its weakref-key registration. Caller holds the lock."""
    entry = _FOLDED_USAGE_CACHE.pop(key, None)
    if entry is not None:
        _FOLDED_USAGE_REF_KEYS.pop(id(entry[0]), None)


def _drop_folded_descendant_entry(key: tuple[int, ...]) -> None:
    """Remove one descendant cache entry and its weakref-key registrations. Caller holds the lock."""
    entry = _FOLDED_DESCENDANT_CACHE.pop(key, None)
    if entry is not None:
        for ref in entry[0]:
            _FOLDED_DESCENDANT_REF_KEYS.pop(id(ref), None)


def _get_cached_folded_usage(usage: "_FrozenUsage") -> dict[str, Any] | None:
    with _FOLDED_USAGE_CACHE_LOCK:
        entry = _FOLDED_USAGE_CACHE.get(id(usage))
        if entry is None or entry[0]() is not usage:
            if entry is not None:
                _drop_folded_usage_entry(id(usage))
            return None
        wire = entry[1]
    return cast("dict[str, Any]", _clone_wire_value(wire))


def _put_cached_folded_usage(usage: "_FrozenUsage", wire: dict[str, Any]) -> None:
    key = id(usage)
    try:
        ref = weakref.ref(usage, _release_folded_usage)
    except TypeError:  # pragma: no cover
        return
    with _FOLDED_USAGE_CACHE_LOCK:
        # get->compute->put is not atomic: two threads folding the same usage
        # both miss and put. Drop the existing entry's registration FIRST so
        # the replaced weakref cannot die with its registry row still behind.
        _drop_folded_usage_entry(key)
        if len(_FOLDED_USAGE_CACHE) >= _FOLDED_USAGE_CACHE_MAX:
            _drop_folded_usage_entry(next(iter(_FOLDED_USAGE_CACHE)))
        _FOLDED_USAGE_REF_KEYS[id(ref)] = key
        _FOLDED_USAGE_CACHE[key] = (ref, wire)


def _get_cached_folded_descendants(
    descendants: "_FrozenSequence",
) -> tuple[tuple[int, ...], list[dict[str, Any]] | None]:
    key = tuple(id(item) for item in descendants)
    with _FOLDED_USAGE_CACHE_LOCK:
        entry = _FOLDED_DESCENDANT_CACHE.get(key)
        if entry is None:
            return key, None
        refs, wire = entry
        if len(refs) != len(descendants) or not all(
            ref() is item for ref, item in zip(refs, descendants)
        ):
            _drop_folded_descendant_entry(key)
            return key, None
    return key, cast("list[dict[str, Any]]", _clone_wire_value(wire))


def _put_cached_folded_descendants(
    key: tuple[int, ...],
    descendants: "_FrozenSequence",
    wire: list[dict[str, Any]],
) -> None:
    try:
        refs = tuple(weakref.ref(item, _release_folded_descendant) for item in descendants)
    except TypeError:  # pragma: no cover
        return
    with _FOLDED_USAGE_CACHE_LOCK:
        # Same overwrite race as _put_cached_folded_usage: replace-and-unregister
        # atomically under the lock so the old weakrefs cannot leak registrations.
        _drop_folded_descendant_entry(key)
        if len(_FOLDED_DESCENDANT_CACHE) >= _FOLDED_USAGE_CACHE_MAX:
            _drop_folded_descendant_entry(next(iter(_FOLDED_DESCENDANT_CACHE)))
        for ref in refs:
            _FOLDED_DESCENDANT_REF_KEYS[id(ref)] = key
        _FOLDED_DESCENDANT_CACHE[key] = (refs, wire)


def _fold_job_usage_in_place(job: dict[str, Any]) -> None:
    """Fold one job row's receipt lists, losslessly (see above).

    Accepts BOTH shapes the two callers hand it: an already-serialized row
    (attach snapshot / desktop bridge, whose JSON receipts are re-validated as
    ``Usage``) and — on the mutate summary — the still-model-valued ``usage`` /
    ``descendant_usage`` entries, folded before serialization so hundreds of
    receipts are never dumped and parsed back. A malformed row simply stays as
    it is rather than failing the whole frame: an attach must not be refused
    because one job's accounting is odd.
    """
    # ``usage`` may be absent (a bash job, a child that has not reported a turn)
    # — the two lists live on different objects, so each is checked in turn.
    usage = job.get("usage")
    if isinstance(usage, BaseModel):
        components = getattr(usage, "cost_components", None)
        if components is not None and len(components) > 1:
            frozen_usage = usage if isinstance(usage, _FrozenUsage) else None
            if frozen_usage is not None:
                cached_usage = _get_cached_folded_usage(frozen_usage)
                if cached_usage is not None:
                    job["usage"] = cached_usage
                    usage = None
            if usage is not None:
                if any(getattr(component, "__pydantic_extra__", None) for component in components):
                    # The serialized fold re-validates every receipt as ``Usage``,
                    # whose schema has no ``extra="allow"``; that route drops
                    # unknown receipt fields. Preserve the exact wire shape here
                    # instead of folding the model, which would retain them.
                    serialized = to_jsonable_python(_wire_value(usage))
                    if isinstance(serialized, dict):
                        _fold_serialized_usage_rows_in_place(serialized, "cost_components")
                        if frozen_usage is not None:
                            _put_cached_folded_usage(frozen_usage, _clone_wire_value(serialized))
                        job["usage"] = serialized
                else:
                    try:
                        folded = _folded_components(list(components))
                    except Exception:  # noqa: BLE001 — odd accounting must not refuse a frame
                        pass
                    else:
                        folded_model = usage.model_copy(update={"cost_components": folded})
                        if frozen_usage is not None:
                            wire_usage = to_jsonable_python(_wire_value(folded_model))
                            if isinstance(wire_usage, dict):
                                _put_cached_folded_usage(frozen_usage, wire_usage)
                                job["usage"] = _clone_wire_value(wire_usage)
                            else:
                                job["usage"] = folded_model
                        else:
                            job["usage"] = folded_model
    elif isinstance(usage, dict):
        _fold_serialized_usage_rows_in_place(usage, "cost_components")

    descendants = job.get("descendant_usage")
    if isinstance(descendants, (list, _FrozenSequence)) and len(descendants) > 1:
        first = descendants[0]
        if isinstance(first, BaseModel):
            frozen_descendants = (
                descendants
                if isinstance(descendants, _FrozenSequence)
                and all(isinstance(component, _FrozenFrontendUsage) for component in descendants)
                else None
            )
            desc_key: tuple[int, ...] = ()
            if frozen_descendants is not None:
                desc_key, cached_desc = _get_cached_folded_descendants(frozen_descendants)
                if cached_desc is not None:
                    job["descendant_usage"] = cached_desc
                    return
            if any(getattr(component, "__pydantic_extra__", None) for component in descendants):
                # Same rule as the usage container: the wire-bound fold drops
                # extras because it re-validates each receipt as ``Usage``.
                rows = [to_jsonable_python(_wire_value(component)) for component in descendants]
                try:
                    folded = _folded_components([Usage.model_validate(row) for row in rows])
                except Exception:  # noqa: BLE001 — odd accounting must not refuse a frame
                    return
                wire_desc = [item.model_dump(mode="json") for item in folded]
                if frozen_descendants is not None:
                    _put_cached_folded_descendants(desc_key, frozen_descendants, wire_desc)
                    job["descendant_usage"] = _clone_wire_value(wire_desc)
                else:
                    job["descendant_usage"] = wire_desc
            else:
                try:
                    folded = _folded_components(list(descendants))
                except Exception:  # noqa: BLE001 — odd accounting must not refuse a frame
                    return
                wire_desc = [item.model_dump(mode="json") for item in folded]
                if frozen_descendants is not None:
                    _put_cached_folded_descendants(desc_key, frozen_descendants, wire_desc)
                    job["descendant_usage"] = _clone_wire_value(wire_desc)
                else:
                    job["descendant_usage"] = wire_desc
        elif isinstance(first, dict):
            _fold_serialized_usage_rows_in_place(job, "descendant_usage")


def _launch_prompts_are_clean(value: dict[Any, Any]) -> bool:
    """True when ``value`` is already a clean wire ``launch_prompts`` dict.

    Matches :func:`_wire_launch_prompts` exactly: at most
    ``JOB_LAUNCH_PROMPTS_MAX`` entries, every key and value is a non-empty
    already-stripped ``str``, and every value fits ``JOB_LAUNCH_PROMPT_WIRE_CHARS``
    (or was already ellipsis-truncated to ``JOB_LAUNCH_PROMPT_WIRE_CHARS + 1``).
    Zero allocations on clean input.
    """
    if len(value) > JOB_LAUNCH_PROMPTS_MAX:
        return False
    for key, prompt in value.items():
        if type(key) is not str or type(prompt) is not str:
            return False
        if not key or not prompt or key != key.strip() or prompt != prompt.strip():
            return False
        if len(prompt) > JOB_LAUNCH_PROMPT_WIRE_CHARS and not (
            len(prompt) == JOB_LAUNCH_PROMPT_WIRE_CHARS + 1 and prompt.endswith("\u2026")
        ):
            return False
    return True


def _delta_rows_already_bounded(rows: Sequence[Any], *, roster_size: int | None = None) -> bool:
    """True when :func:`bound_delta_rows_in_place` would leave every row unchanged.

    Pure O(rows) zero-allocation check so the desktop bridge's hot delta path
    skips redundant bounding passes on rows the runtime already bounded, while
    still running the full bounding pipeline byte-identically on legacy
    runtimes and synthetic oversized fixtures (even when ``roster_size`` is set).
    """
    if not rows:
        return True
    effective_roster = max(1, roster_size if roster_size is not None else len(rows))
    text_share = max(JOB_TEXT_FLOOR_CHARS, JOB_TEXT_FRAME_BUDGET_CHARS // effective_roster)
    result_limit = min(JOB_RESULT_WIRE_CHARS, text_share)
    prompt_limit = min(JOB_PROMPT_WIRE_CHARS, text_share)
    error_limit = min(JOB_ERROR_WIRE_CHARS, text_share)
    prefix_len = len(LAUNCH_MESSAGE_ID_PREFIX)

    spent_prompts = 0
    spent_launch_ids = 0

    for job in rows:
        if not isinstance(job, dict):
            return False

        # (e) Elidable fact keys (always popped or popped when falsy).
        if "roster_released" in job:
            return False
        if "cut_off_cause" in job and not job["cut_off_cause"]:
            return False
        if "requested_model_label" in job and not job["requested_model_label"]:
            return False

        # (a) launch_prompts: absent or clean dict within per-prompt and frame budgets.
        if "launch_prompts" in job:
            prompts = job["launch_prompts"]
            if not prompts:
                return False
            if isinstance(prompts, dict):
                if type(prompts) is not dict or not _launch_prompts_are_clean(prompts):
                    return False
                for key, prompt in prompts.items():
                    spent_prompts += len(key) + len(prompt)
                if spent_prompts > JOB_LAUNCH_PROMPTS_FRAME_BUDGET_CHARS:
                    return False

        # (b) usage.cost_components / descendant_usage: absent or <= 1 entry (already folded).
        usage = job.get("usage")
        if isinstance(usage, BaseModel):
            components = getattr(usage, "cost_components", None)
            if components is not None and len(components) > 1:
                return False
        elif isinstance(usage, dict):
            components = usage.get("cost_components")
            if isinstance(components, list) and len(components) > 1:
                return False

        descendants = job.get("descendant_usage")
        if isinstance(descendants, (list, _FrozenSequence)) and len(descendants) > 1:
            return False

        # (c) Free text fields within text_share (allowing producer ellipsis-truncation
        # of length ``limit + 1`` ending in ``\u2026``, where re-clipping is a no-op).
        result_text = job.get("result_text")
        if (
            isinstance(result_text, str)
            and len(result_text) > result_limit
            and not (len(result_text) == result_limit + 1 and result_text.endswith("\u2026"))
        ):
            return False
        prompt_text = job.get("prompt")
        if (
            isinstance(prompt_text, str)
            and len(prompt_text) > prompt_limit
            and not (len(prompt_text) == prompt_limit + 1 and prompt_text.endswith("\u2026"))
        ):
            return False
        error_text = job.get("error_text")
        if (
            isinstance(error_text, str)
            and len(error_text) > error_limit
            and not (len(error_text) == error_limit + 1 and error_text.endswith("\u2026"))
        ):
            return False

        # (d) launch_message_id: absent or non-empty non-derivable str within frame budget.
        if "launch_message_id" in job:
            launch_id = job["launch_message_id"]
            if not launch_id:
                return False
            if isinstance(launch_id, str):
                job_id = job.get("id")
                if type(job_id) is str and job_id:
                    if (
                        len(launch_id) == prefix_len + len(job_id)
                        and launch_id.startswith(LAUNCH_MESSAGE_ID_PREFIX)
                        and launch_id.endswith(job_id)
                    ):
                        return False
                elif job_id:
                    if launch_id == _derived_launch_message_id(str(job_id)):
                        return False
                spent_launch_ids += len(launch_id)
                if spent_launch_ids > JOB_LAUNCH_IDS_FRAME_BUDGET_CHARS:
                    return False

    return True


def bound_delta_rows_in_place(rows: list[Any], *, roster_size: int) -> None:
    """Apply the roster bounds to the rows of a PER-ROW job delta.

    ONE definition, because two routes build these rows: ``mutate`` (the
    runtime's own live tick, which then relays them over the socket) and the
    desktop bridge's ``_frontend`` (which republishes them to a renderer).

    ``roster_size`` scopes the TEXT share, and ONLY that: ``text_share`` is
    computed exactly as the attach snapshot computes it, off the same budget and
    floor, so a child's live preview is the one its seed would show. On a
    one-row delta that is a STRICTER share than dividing by one, never a looser
    one.

    The launch-prompt and launch-id budgets are PER-FRAME, deliberately: they
    are frame budgets (``JOB_LAUNCH_PROMPTS_FRAME_BUDGET_CHARS`` and the launch
    id twin), and a changed-row delta is a much smaller frame than the seed — so
    a row the snapshot starves may keep its launch text on a live tick. That is
    safe rather than inconsistent: both functions keep every KEY and replace
    only TEXT (or a derivable id) with a documented placeholder, so
    reconciliation and identity are untouched, and the seed remains the bounded
    floor a reconnect lands on.

    Order matters and is the snapshot's: collapsed-attempt prompts first (they
    free budget without changing any row's shape), then the per-job receipt fold,
    then free text, launch ids, and derivable facts.
    """
    if not rows:
        return
    if _delta_rows_already_bounded(rows, roster_size=roster_size):
        return
    _bound_launch_prompts_across_jobs(rows)
    for summary in rows:
        _fold_job_usage_in_place(summary)
    text_share = max(JOB_TEXT_FLOOR_CHARS, JOB_TEXT_FRAME_BUDGET_CHARS // max(1, roster_size))
    for summary in rows:
        _bound_job_text_in_place(summary, share=text_share)
    for summary in rows:
        _elide_derivable_launch_id_in_place(summary)
    _bound_launch_ids_across_jobs(rows)
    for summary in rows:
        _elide_row_facts_in_place(summary)


def largest_frame_fields(frame: dict[str, Any], *, limit: int = 3) -> str:
    """The biggest payload fields of a frame the wire cannot carry, biggest first.

    Attribution has to cover the whole ``data`` map, not one known wrapper:

    * ``frontend_sync`` carries a canonical ``snapshot`` and ``frontend_update``
      carries ``changes``, so those wrappers are unwrapped and their children
      ranked as peers — the granularity the connect-time report already prints
      (``cwd=1,049B``) and the unit a producer bounds;
    * every other key of ``data`` is ranked alongside them, because the bulk of a
      real oversized frame measured on the operator's machine sat in
      ``data.job_trajectory_appends``, a SIBLING of ``changes``. Ranking only the
      wrapper's children printed ``largest fields: jobs=588B`` for a 2.9 MB
      frame — a wrong field name, which is worse than none, because it aims the
      fix at a bystander.

    A wrapper is skipped once unwrapped: its own total would otherwise always
    outrank the single child that blew the limit, hiding the answer inside the
    sum. Empty string when there is nothing to attribute, so a caller can say so
    rather than invent one.
    """
    data = frame.get("data")
    if not isinstance(data, dict):
        return ""
    # A key can arrive twice: once as a child of an unwrapped wrapper and once as
    # a sibling of it (the update's own keys and the state's fields do not
    # intersect today, but a future field named in both would be silently lost by
    # a first-writer-wins merge). Keep the LARGER of the two, because the frame's
    # size is the sum and the larger entry is the one worth naming.
    candidates: dict[str, tuple[int, Any]] = {}

    def offer(key: str, value: Any) -> None:
        size = len(json.dumps(value).encode())
        previous = candidates.get(key)
        if previous is None or size > previous[0]:
            candidates[key] = (size, value)

    for key, value in data.items():
        if key in ("snapshot", "changes") and isinstance(value, dict):
            for inner_key, inner_value in value.items():
                offer(inner_key, inner_value)
        else:
            offer(key, value)
    if not candidates:
        return ""
    sizes = sorted(candidates.items(), key=lambda row: row[1][0], reverse=True)[:limit]
    return ", ".join(
        f"{key}={size:,}B" + (f", n={len(value)}" if isinstance(value, (list, dict)) else "")
        for key, (size, value) in sizes
    )


def oversized_frame_report(frame: dict[str, Any], cap_bytes: int) -> str | None:
    """Diagnose a frame that will not fit ``cap_bytes``, or ``None`` if it fits.

    The failure this describes is silent by construction: an oversized line
    makes the reader's ``readline`` raise ``LimitOverrunError``, which killed
    the client's pump task, which left the viewer waiting out its full 15 s
    sync timeout and then degrading to a runtime-less cold session. A hard bug
    therefore wore the costume of a slow/absent runtime, and diagnosing it took a
    profiling session rather than a log line.

    So the report names the size, the cap, and the biggest contributors by
    field — because the actionable question is always "which unbounded list
    grew this time", and that is exactly what a bare "frame too large" does not
    answer. Cheap: it serializes only when the frame is already known not to
    fit, so the common path pays one length check.
    """
    # ``json.dumps``'s default ``ensure_ascii=True`` makes the serialized string
    # pure ASCII, so its character count IS its UTF-8 byte count; no ``.encode``
    # is allocated just to take the length. The +1 is the socket's "\n".
    encoded = len(json.dumps(frame)) + 1
    if encoded <= cap_bytes:
        return None
    fields = largest_frame_fields(frame)
    detail = f" largest fields: {fields}" if fields else ""
    return (
        f"{frame.get('op', 'frame')} is {encoded:,} bytes, over the "
        f"{cap_bytes:,}-byte socket line limit; it cannot be sent and the "
        f"client cannot read it.{detail}"
    )


#: The one delta field this filter replaces outright, excluded when measuring how
#: much of the frame the rest of the payload already costs.
#:
#: Deliberately just this one. ``job_trajectory_replacements`` and
#: ``job_todo_updates`` ride the same frame and nothing in this module bounds them,
#: so both are measured: excluding them overstated the room by exactly the payload
#: that ships — including the producer's own markers for watched jobs that have no
#: rows in this delta, which no charge inside the bound would ever see.
_APPENDS_FIELD = "job_trajectory_appends"

#: Room reserved for the frame's own envelope — the ``{"op": "frontend_update",
#: "data": …}`` wrapper — and for round-off, when the ceiling is derived from the
#: socket's line limit. The wrapper plus the field name measure 111 B on a
#: single-job frame (review measured that identity on this path, where the relay
#: writes default JSON separators, so the row costs are exact rather than an
#: over-estimate); the rest is round-off. It is NOT the accounting for the appends
#: object's keys or the marker ids — those are charged explicitly against the room
#: before any row spends it, because a reservation that silently absorbs them stops
#: binding once a roster is deep enough.
TRAJECTORY_FRAME_ENVELOPE_BYTES = 4_096


def _bound_trajectory_appends_in_place(
    appends: dict[str, list[dict[str, Any]]],
    replacements: list[str],
    *,
    budget_bytes: int = JOB_TRAJECTORY_FRAME_BUDGET_BYTES,
    floor_bytes: int = JOB_TRAJECTORY_ROW_FLOOR_BYTES,
    ceiling_bytes: int | None = None,
) -> bool:
    """Trim one connection's trajectory deltas to a byte budget, newest rows kept.

    Returns whether any row was dropped. See
    :data:`JOB_TRAJECTORY_FRAME_BUDGET_BYTES` for the frames this exists to stop.

    Rows are dropped OLDEST first, and a job that loses any row is added to
    ``replacements``. That marker is not decoration: appends EXTEND the viewer's
    local list, so shipping a short suffix would leave a hole in the middle of a
    transcript the viewer believes is complete. A replacement resets the list to
    exactly what rides here, which is the same signal the runtime already sends
    when its retention rotated past a follower's copy — the viewer ends up with a
    shorter, truthful window and can fetch the full one on demand through
    ``load_job_trajectory``.

    No row's text is clipped here, deliberately. The live-event bounds clip
    because a stranded card is worse than a shortened result, but a trajectory
    row is page detail with an on-demand fetch behind it, and an unmarked cut in
    a transcript reads as the whole answer.

    Two limits, and the second one is why the first can be conservative. The
    budget is the SHARE the frame hands this connection's deltas, deliberately
    well under the line limit so the roster, todos and usage still fit beside it.
    ``ceiling_bytes`` is the measured room left under the real line limit once the
    rest of this frame is counted, and it is the HARD one in both directions: when
    it is smaller than the budget it caps the spend outright (a frame carrying a
    near-limit roster leaves little room, and dropping rows entirely still beats
    the degraded placeholder an overflow produces — measured: 800,014 B of
    non-trajectory payload plus one 250 KB row shipped a 1,050,435-byte frame
    under a 1,048,576-byte limit), and when it is larger it is what admits a job's
    NEWEST row past its share (one 342 KB tool result fits a 1 MiB line, so
    shipping that job an empty window would hide an event the socket could have
    carried — the first cut of this bound did exactly that). A row larger than the
    whole room has nowhere to ride; that job gets an empty window and the fetch
    path.

    The budget is spent newest-first per job, and unspent budget is offered back
    to jobs that were cut short, so a child with a small delta cannot starve a
    sibling's larger one by arriving first.
    """
    job_ids = [job_id for job_id, rows in appends.items() if rows]
    if not job_ids:
        return False
    room = budget_bytes if ceiling_bytes is None else max(0, ceiling_bytes)
    # The rows are not the only thing this object costs. Every job that keeps rows
    # contributes its own KEY to the appends object and every job the trim marks
    # contributes an id to the marker list, and both ride the same JSON; so do the
    # separators between rows. Measured by QA on a 200-job roster: those keys and
    # markers alone were 5,197 B, the difference between a frame that fit and one the
    # wire pass repaired by EMPTYING the rows it had just kept — the silent cut this
    # module exists to prevent. Review then measured the first version of this charge
    # to be 8 B per job short at the runtime's 12-char ids, which is what the
    # 2 * len(id) + 12 covers: `"<id>":[` for the key and `"<id>",` for the marker,
    # with their punctuation, plus 2 B per row for its separator. Charged before any
    # row spends room, so the reservation stays round-off rather than accounting.
    overhead = sum(2 * len(str(job_id)) + 12 + 2 * len(appends[job_id]) for job_id in job_ids)
    room = max(0, room - overhead)
    costs = {job_id: [_live_row_cost(row) for row in appends[job_id]] for job_id in job_ids}
    counts = {job_id: 0 for job_id in job_ids}
    budget_left = min(budget_bytes, room)
    spent = 0
    jobs_left = len(job_ids)
    for job_id in job_ids:
        newest_first = list(reversed(costs[job_id]))
        allowance = min(max(floor_bytes, budget_left // max(1, jobs_left)), budget_left)
        used = 0
        for cost in newest_first:
            if used + cost <= allowance:
                pass
            elif used == 0 and spent + cost <= room:
                # The newest row, past its slice but inside the frame's room.
                allowance = cost
            else:
                break
            used += cost
            counts[job_id] += 1
        budget_left = max(0, budget_left - used)
        spent += used
        jobs_left -= 1
    if budget_left > 0:
        for job_id in job_ids:
            newest_first = list(reversed(costs[job_id]))
            while counts[job_id] < len(newest_first):
                cost = newest_first[counts[job_id]]
                if cost > budget_left:
                    break
                budget_left -= cost
                counts[job_id] += 1
    dropped = False
    for job_id in job_ids:
        rows = appends[job_id]
        keep = counts[job_id]
        if keep == len(rows):
            continue
        appends[job_id] = rows[len(rows) - keep :]
        if job_id not in replacements:
            replacements.append(job_id)
        dropped = True
    return dropped


def filter_update_trajectories(
    payload: dict[str, Any],
    watched: Callable[[str], bool],
    *,
    line_limit_bytes: int | None = None,
) -> dict[str, Any]:
    """Drop trajectory deltas for jobs this connection has not subscribed to, and
    bound the ones it has to a byte budget.

    Same budget as :func:`sync_wire_payload` applied to the delta stream: a
    viewer that never opens a child's page must not pay for its events, and a
    500-event burst on an unwatched job is exactly the frame that overflows the
    line limit mid-turn. The row COUNT still rides along (``trajectory_length``
    on the job summary), so an unwatched page opened later fetches the whole
    window on demand rather than resuming from a hole.

    Scope is only half of it, and the half that could not stop the measured
    overflow: a WATCHED job's own burst is what produced the 44,681 oversized
    frames (:data:`JOB_TRAJECTORY_FRAME_BUDGET_BYTES`), because the page a viewer
    is reading is precisely the page whose deltas are allowed through. The kept
    rows are therefore also bounded by measured size, newest kept, with a
    replacement marker for any job that loses rows.

    Returns the input unchanged when nothing needs dropping, so the common
    no-trajectory delta costs one dict lookup and no copy.
    """
    appends = payload.get("job_trajectory_appends")
    replacements = payload.get("job_trajectory_replacements")
    todos = payload.get("job_todo_updates")
    has_todos = isinstance(todos, dict) and todos
    has_appends = isinstance(appends, dict) and appends
    has_replacements = isinstance(replacements, list) and replacements
    if not has_appends and not has_replacements and not has_todos:
        return payload
    kept_appends = (
        {job_id: rows for job_id, rows in appends.items() if watched(str(job_id))}
        if isinstance(appends, dict)
        else {}
    )
    kept_replacements = (
        [job_id for job_id in replacements if watched(str(job_id))]
        if isinstance(replacements, list)
        else []
    )
    kept_todos = (
        {job_id: rows for job_id, rows in todos.items() if watched(str(job_id))}
        if isinstance(todos, dict)
        else {}
    )
    # ...and what is left is bounded in BYTES as well as by scope. Watching a job
    # is what lets its deltas through at all, and it is exactly the watched job
    # whose burst of rows can overflow the line: the scope filter bounds how many
    # jobs pay for their trajectory, never how much one job's trajectory costs.
    #
    # The ceiling is measured against this frame rather than assumed: the caller
    # owns the socket limit, and what is left of it after the roster, todos and
    # usage is the honest room for rows — which is what lets a job whose newest
    # row exceeds the soft budget still ship it when the line can carry it.
    ceiling: int | None = None
    if line_limit_bytes is not None:
        others = _live_row_cost(
            {key: value for key, value in payload.items() if key != _APPENDS_FIELD}
        )
        ceiling = line_limit_bytes - others - TRAJECTORY_FRAME_ENVELOPE_BYTES
    dropped = _bound_trajectory_appends_in_place(
        kept_appends, kept_replacements, ceiling_bytes=ceiling
    )
    if (
        not dropped
        and len(kept_appends) == (len(appends) if isinstance(appends, dict) else 0)
        and len(kept_replacements) == (len(replacements) if isinstance(replacements, list) else 0)
        and len(kept_todos) == (len(todos) if isinstance(todos, dict) else 0)
    ):
        return payload
    filtered = dict(payload)
    filtered["job_trajectory_appends"] = kept_appends
    filtered["job_trajectory_replacements"] = kept_replacements
    filtered["job_todo_updates"] = kept_todos
    return filtered


@dataclass(frozen=True, slots=True)
class FrontendSubscription:
    sync: FrontendSync
    unsubscribe: Callable[[], None]


class SnapshotJobs:
    """Small manager facade preserving the existing widgets' one renderer."""

    def __init__(self, values: Iterable[JobState] = ()) -> None:
        self.replace(values)

    @staticmethod
    def detach(values: Iterable[JobState]) -> dict[int, tuple[JobState, JobState]]:
        """No-op backwards-compatibility shim.

        Canonical frozen rows are now retained directly in :attr:`_values` and
        detached lazily by :meth:`list`/:meth:`get`, avoiding eager 2x-3x
        ``JobState`` / ``Usage`` duplication across idle/desktop facades.
        """
        del values
        return {}

    def prime(self, detached: dict[int, tuple[JobState, JobState]]) -> None:
        """No-op backwards-compatibility shim (see :meth:`detach`)."""
        del detached

    def replace(self, values: Iterable[JobState]) -> None:
        # Retain canonical frozen ``JobState`` instances directly rather than
        # eagerly copying every row via ``_public_job``: ``list()`` and ``get()``
        # already return fresh detached copies on every read, and desktop
        # facades never call ``list()``/``get()`` at all. Unfrozen caller/test
        # inputs are frozen once on entry so external mutation cannot poison
        # ``_values``.
        self._values: list[JobState] = [
            value if _is_frozen_job(value) else _freeze_job(value) for value in values
        ]
        # Roster rendering asks get() once per row. A linear lookup made one
        # paint quadratic in the number of children; retain the first duplicate
        # ID to preserve the old next(...) behaviour for malformed extensions.
        self._by_id: dict[str, JobState] = {}
        for value in self._values:
            self._by_id.setdefault(value.id, value)

    def list(self) -> list[JobState]:
        return [_public_job(value) for value in self._values]

    def get(self, job_id: str) -> JobState | None:
        value = self._by_id.get(job_id)
        return _public_job(value) if value is not None else None


class SnapshotWakeScheduler:
    def __init__(self, values: Iterable[WakeState] = ()) -> None:
        self.replace(values)

    def replace(self, values: Iterable[WakeState]) -> None:
        self.schedules = [SimpleNamespace(**value.model_dump()) for value in values]


class SnapshotMonitorScheduler:
    """An armed-monitor reader rebuilt from a viewer's canonical ``monitors``.

    The runtime's ``MonitorScheduler`` is IN-PROCESS only (monitor contract
    §10.4) and cannot cross a socket, yet every fact the TUI band's monitor half
    paints is already on the wire: canonical state carries ``monitors`` straight
    from ``MonitorScheduler.index_rows()`` — the spec's identity joined with its
    health counters (§10.2) — which is the same projection the live object is
    read through. So this facade answers the SAME two reads by name
    (``.monitors``, ``.runtime(id).counters``), which is what lets a viewer's
    band paint monitor rows instead of finding no scheduler at all and
    collapsing the whole band as if the session held no watches.

    A row the snapshot does not hold gets ``None`` from :meth:`runtime`, exactly
    as the live scheduler answers for an unknown id: inventing counters here
    would let a viewer paint health the owner never reported.

    ``clocks_are_published`` is the second half of that honesty, and it is the
    fix for agent review round 1's MAJOR: a reader must not judge these rows
    against its own clock. The owner republishes a row only on a change event
    (§10.2 — a 30 s monitor would otherwise rewrite the index 2,880×/day), so
    ``next_due_at``, ``checks`` and ``last_check_at`` here are the values as of
    that event, while the viewer's clock keeps moving. Comparing them to ``now``
    once called a healthy quiet watch ``idle`` in warning ink minutes after
    arming, and could raise a ``never checked`` the owner never reported.
    """

    #: TRUE: every row this facade serves is a PUBLISHED copy, so a deadline in
    #: it is the last statement the owner made rather than something this
    #: process can compare to ``now``. Declared as a capability on the facade
    #: (not inferred from the class name) so the band's reader asks the object
    #: that knows; see ``WakePanel._monitor_rows``.
    clocks_are_published = True

    def __init__(self, values: Iterable[MonitorState] = ()) -> None:
        self.replace(values)

    def replace(self, values: Iterable[MonitorState]) -> None:
        # The row IS spec-plus-counters, so the dump doubles as the ``counters``
        # mapping a band reader merges OVER the spec's own fields
        # (``WakePanel._monitor_fingerprint``). A narrower dict would silently
        # drop the health keys — ``blind``, ``consecutive_failures`` — that live
        # only in counters, turning a stalled watch into a quiet one.
        #
        # AN ID-LESS ROW IS DROPPED rather than painted: the paint path keys on
        # ``id`` (``- <id> …``), and keying ``_rows`` by the empty string would
        # let one such row answer ``runtime()`` for another (agent review round
        # 1, NIT-1). The arm path cannot produce one; a future field shape
        # could.
        rows = [row for row in (value.model_dump() for value in values) if str(row.get("id", ""))]
        self._rows: dict[str, dict[str, Any]] = {str(row["id"]): row for row in rows}
        self.monitors = [SimpleNamespace(**row) for row in rows]

    def runtime(self, monitor_id: str) -> Any | None:
        row = self._rows.get(str(monitor_id))
        return None if row is None else SimpleNamespace(counters=dict(row))


class SnapshotSubagentComms:
    """A follower's read-only job-graph facade, rebuilt from canonical jobs.

    The runtime's ``SubagentComms`` is a live registry of running children and
    cannot cross the socket, but every navigation the full-page view needs —
    parent/peer/child, ancestors, the node's session/role — is pure graph over
    ``(job_id, parent_job_id, label, session_id, prompt, agent_role, effort)``,
    all of which ``JobState`` now carries. This facade answers the SAME methods
    the app calls on ``_subagent_comms`` from ``state.jobs``, so the hierarchy
    keys work identically on a follower (U5) with no attach-specific code path.

    ``session_dir_of`` is the one method whose answer is not pure graph: it is
    a filesystem path the view reads durable history from. It is answered
    from the projected ``session_dir``/``session_id`` (see
    :func:`_snapshot_session_dir`) because the alternative — fetching the
    child's history over the socket — would put an hour-long transcript on
    the wire that a same-machine follower can page straight off disk.
    """

    def __init__(self, jobs: Iterable[JobState] = ()) -> None:
        self.replace(jobs)

    def replace(self, jobs: Iterable[JobState]) -> None:
        rows = list(jobs)
        # A row the last replace saw keeps its node, for the same reason and on
        # the same identity proof as ``SnapshotJobs.replace``: the node is built
        # from that (frozen) row, so an identical row builds an equal node.
        #
        # EXCEPT where the node also reads the DISK: a row with a ``session_id``
        # but no wire ``session_dir`` has its directory derived and proven
        # against an origin marker the child may not have written yet, and a
        # later frame re-projecting the node is how a still-starting child
        # becomes openable (``test_a_missing_marker_is_not_memoised_as_a_verdict``).
        # Those rows are rebuilt every time, exactly as before.
        previous = getattr(self, "_node_sources", {})
        sources: dict[str, tuple[JobState, Any]] = {}
        for job in rows:
            kept = previous.get(job.id)
            pure = bool(job.session_dir) or not job.session_id
            sources[job.id] = (
                kept if pure and kept is not None and kept[0] is job else (job, self._node_for(job))
            )
        self._node_sources = sources
        self._nodes = {job.id: sources[job.id][1] for job in rows}
        self._aliases = {alias: job.id for job in rows for alias in job.attempt_aliases}

    @staticmethod
    def _node_for(job: JobState) -> Any:
        return SimpleNamespace(
            job_id=job.id,
            label=job.label or job.agent or job.id,
            parent_job_id=job.parent_job_id,
            session_id=job.session_id,
            session_dir=_snapshot_session_dir(job),
            prompt=job.prompt or "",
            agent_role=job.agent_role or "",
            effort=job.effort or "",
            # The LIFECYCLE fields, not merely the graph ones. Every consumer
            # that asks "what is running" reads these off the node through a
            # defaulted ``getattr`` — ``info.collect``'s tally and
            # ``build_subagent_tree``'s status column both do — so omitting
            # them does not raise, it silently answers "0 running" over a
            # roster of live children and renders every row as ``unknown``.
            # That is a wrong number that passes a "the tree appears now"
            # check, which is why the projection carries them even though the
            # hierarchy navigation this facade was built for never asked.
            #
            # ``queued`` has to be folded IN rather than read alongside: a
            # queued child's ``JobState.status`` is still ``"running"`` and the
            # distinction lives in the separate ``queued`` flag, so projecting
            # the raw status counts a child that has not started as one that is
            # spending tokens. The runtime reconstructs the same split in
            # ``SubagentComms._describe``; this is that derivation, on the
            # follower's side of the wire, so a follower and the runtime looking
            # at the same child agree on its word.
            status=_snapshot_status(job),
            # Derived from the RESULTING status, not from the raw one, so a
            # queued child is never stamped live. Note this ``live`` means
            # "counts as a running trajectory", which on the runtime is
            # ``record.child is not None`` (child attached) — the two coincide
            # for every state either side can report, but they are not the same
            # question, and a future divergence belongs in one of these two
            # comments rather than being discovered from a wrong total.
            live=_snapshot_status(job) in RUNNING_SUBAGENT_STATUSES,
            # Launch-row reconciliation, read off the node by
            # ``_refresh_subagent_view`` exactly as it is on the runtime. Defaulted
            # rather than conditional: an older runtime sends neither field, and
            # the empty values are what the view already tolerates (it keeps the
            # synthetic head and leaves the durable row unreconciled).
            #
            # RE-DERIVED only when the runtime SAID it elided a derivable value
            # (``launch_id_derived``). At 46.7 B on every task row the literal
            # string cost 43 rows of attach headroom, and an identity cannot be
            # truncated, so it is omitted where it is reconstructible instead.
            #
            # Gated on the job TYPE rather than on a marker field: only a
            # ``task`` row can have a launch turn at all (``run_subagent`` is
            # the sole minting site; bash and eval jobs register as ``"bash"``),
            # so a bash row keeps the empty string it always had and no marker
            # has to ride the wire to say so. A v0.49.2 runtime's task rows are
            # derived here too — the id is right whenever the child was launched
            # by this runtime, and a wrong-shaped guess simply matches no
            # durable row, which is the pre-#681 behaviour.
            launch_message_id=(
                job.launch_message_id
                or (_derived_launch_message_id(job.id) if job.type == "task" else "")
            ),
            # Copied out of the (possibly frozen) wire value into a plain dict:
            # the view iterates and indexes it, and a follower must never be
            # handed a container whose identity is shared with canonical state.
            #
            # Backfilled from ``attempt_aliases`` for any collapsed attempt the
            # frame budget elided (tier 3). Reconciliation matches BY KEY, so a
            # missing key means that attempt's durable row renders its full
            # preamble; the alias list names exactly those attempts and is
            # already on the row, so the entry is rebuilt with the same
            # placeholder tier 2 would have sent.
            launch_prompts=_restore_elided_launch_prompts(job),
        )

    def nodes(self) -> list[Any]:
        """The complete roster, matching ``SubagentComms.nodes()``.

        The facade's docstring claims it answers the SAME methods the app calls
        on ``_subagent_comms``, and this one was missing — the hierarchy view it
        was built for always starts from a known job id, so nothing needed a
        roster until ``/info`` asked one for its tally. Its absence was not a
        crash but a fabricated zero: ``collect_live`` skipped the whole branch
        and a follower window reported "no subagents" for a session that had
        several, with nothing named as degraded.

        One flat list including nested descendants, like the runtime's: the
        canonical jobs stream carries every depth tagged with its true
        ``parent_job_id``, so consumers count with ``len()`` over a filter and
        never a recursive walk.
        """
        return list(self._nodes.values())

    def node(self, job_id: str) -> Any | None:
        return self._nodes.get(self._aliases.get(job_id, job_id))

    def job(self, job_id: str) -> Any | None:
        # The page reads live job fields from the jobs facade, not here; the
        # comms lookup exists on the runtime for a manager cross-reference the
        # follower resolves through its own SnapshotJobs instead.
        return None

    def parent(self, job_id: str) -> Any | None:
        node = self.node(job_id)
        if node is None or not node.parent_job_id:
            return None
        return self.node(node.parent_job_id)

    def children(self, job_id: str | None) -> list[Any]:
        parent_id = self._aliases.get(job_id, job_id) if job_id else None
        return [node for node in self._nodes.values() if node.parent_job_id == parent_id]

    def peers(self, job_id: str) -> list[Any]:
        node = self._nodes.get(job_id)
        if node is None:
            return []
        return [peer for peer in self.children(node.parent_job_id) if peer.job_id != job_id]

    def ancestors(self, job_id: str) -> list[Any]:
        rows: list[Any] = []
        seen = {job_id}
        current = self.parent(job_id)
        while current is not None and current.job_id not in seen:
            seen.add(current.job_id)
            rows.append(current)
            current = self.parent(current.job_id)
        rows.reverse()
        return rows

    def session_dir_of(self, job_id: str) -> Path | None:
        """Where the child's durable transcript lives, for lazy history paging.

        The runtime answers this from its live registry; a follower answers it
        from the projected job (see :func:`_snapshot_session_dir`). Existence
        is deliberately NOT checked here: the view already re-probes a
        directory whose ``transcript.jsonl`` is missing on every refresh
        (``SubagentView._reconsider_missing_history``), and a path that never
        materialises on this machine degrades to the same "no saved
        transcript" note a missing file does.
        """
        node = self.node(job_id)
        return getattr(node, "session_dir", None) if node is not None else None


#: Memoised ownership verdicts for DERIVED child directories, keyed by
#: ``(path, label, agent_role)`` — the exact question asked, so a second job
#: cannot reuse a first job's answer. The value is the verdict alone.
#:
#: A cache rather than a per-call read because ``session_dir_of`` sits on the
#: page's 1 Hz refresh: QA measured this path at 1.08 stats/s and 0 page reads
#: over 5.6 s idle, and an ``origin.json`` read per tick would regress exactly
#: that. Safe to memoise because the marker is written ONCE by whoever creates
#: the directory (``mark_session_origin``) and never rewritten — unlike the
#: transcript's presence, which the view deliberately re-probes because it can
#: appear later.
#:
#: Only facts about well-formed CONTENT are cached. A read that failed
#: (``OSError`` — a transient EMFILE, a volume blip) or a marker that did not
#: parse (the truncate-then-write window of ``mark_session_origin``, reachable
#: while a child is still starting) is a fact about the MOMENT and yields no
#: entry, so it is re-asked on the next frame instead of pinning a wrong
#: verdict for the life of the process — the same distinction
#: ``resume._session_origin_read`` draws with its ``readable`` flag.
#:
#: A node that never resolves therefore re-reads once per frame. That is the
#: honest cost of not deciding early, it is bounded by one stat, and it is not
#: a regression: before this check the same node simply resolved to ``None``
#: without reading at all.
_DERIVED_OWNERSHIP: dict[tuple[str, str, str], bool] = {}

#: Cap on the memo above. Generous beside the 256 live records a roster may
#: hold, because the point is only to stop unbounded growth across a long
#: session, never to keep the working set small.
_DERIVED_OWNERSHIP_MAX = 2048


def _derived_dir_belongs_to(directory: Path, label: str, agent_role: str) -> bool:
    """Whether a DERIVED directory really is this child's session.

    The derivation below turns a ``session_id`` into a path by construction,
    and a 48-bit truncated uuid is not an ownership proof: any local session
    with that id answers to it. Worse, the id space is per-config-root while
    the derivation reads the PROCESS-GLOBAL ``config_dir()`` — so a follower
    attached with a different ``config_dir`` still resolves against this
    process's root, and an unrelated local session's transcript could render
    under a remote child's page (review round 1, M2; QA reproduced the
    config-root half of it directly).

    ``origin.json`` is the proof already on disk: ``run_subagent`` stamps it
    with ``{"origin": "subagent", "label": ..., "agent": ...}`` at creation.
    The predicate is "this is a subagent session AND the marker POSITIVELY
    identifies the child the node describes": origin must be ``subagent``, and
    the marker's label and agent must both be present and both equal the
    node's.

    **An absent identity field means NOT PROVEN, never proven** (review round
    2, R2-1). The earlier "match only the fields present" rule degenerated to
    ``True`` for a marker carrying neither, and such markers are real rather
    than hypothetical: ``resume.backfill_session_origins`` stamps
    ``{"origin": "subagent", "backfilled": true}`` — no label, no agent — over
    the operator's existing store at startup, so one of those would have
    authorised ANY child's derived path. The same hole let a label-only marker
    ignore an agent mismatch, and let a node with no identity of its own match
    every marker.

    That refuses genuinely backfilled OLD sessions, and refusing them is the
    right trade: a marker that cannot say WHICH child it belongs to cannot
    discharge the only question being asked. Those sessions degrade to the
    existing "no saved transcript" note — exactly what a follower saw before
    this derivation existed — whereas trusting them renders somebody else's
    conversation under this child's name. Nothing is lost that the wire path
    does not already cover: a runtime that stamps ``session_dir`` never reaches
    this check at all.

    Neither is a missing, unreadable, or malformed marker ownership, and the
    two failure kinds are cached differently — see the call below.
    """
    from local_operator.resume import ORIGIN_NAME, ORIGIN_SUBAGENT

    key = (str(directory), label, agent_role)
    cached = _DERIVED_OWNERSHIP.get(key)
    if cached is not None:
        return cached
    try:
        raw = (directory / ORIGIN_NAME).read_text(encoding="utf-8", errors="replace")
    except OSError:
        # A fact about this MOMENT, not about the file: do not memoise it.
        return False
    try:
        payload = json.loads(raw)
    except ValueError:
        # Also a fact about the moment, for a reason that is easy to miss:
        # ``mark_session_origin`` writes with ``write_text``, which TRUNCATES
        # and then writes, so a reader that lands between the two sees an
        # empty or half-written file. That window is reachable for a child
        # that is still starting — between ``claim_session`` and the stamp —
        # which is precisely the case the memo must not decide early. Caching
        # this ``False`` pinned a starting child as unusable for the life of
        # the process (review round 2, R2-2). Same distinction the ``OSError``
        # arm above draws, and the one ``resume._session_origin_read`` draws
        # with its ``readable`` flag: only facts about CONTENT are memoised.
        return False
    verdict = False
    if isinstance(payload, dict) and payload.get("origin") == ORIGIN_SUBAGENT:
        marked_label = payload.get("label")
        marked_agent = payload.get("agent")
        # Both sides must be non-empty and equal. A node missing its own
        # identity cannot be proven to own anything either, so it is refused
        # by the same conjunction rather than by a separate branch.
        verdict = bool(
            label
            and agent_role
            and isinstance(marked_label, str)
            and isinstance(marked_agent, str)
            and marked_label == label
            and marked_agent == agent_role
        )
    # Only a decided verdict about well-formed CONTENT reaches the memo.
    #
    # Bounded explicitly rather than leaning on the roster's own cap. The live
    # roster is capped (``SubagentComms.MAX_RECORDS`` = 256) but that bounds it
    # at an INSTANT: eviction there does not clear entries here, so over a long
    # session the key space is the number of distinct (directory, label, agent)
    # triples ever SEEN, which keeps growing. The cap is generous next to 256
    # live records — a session would have to churn through eight full rosters
    # to evict anything — and re-deciding an evicted entry costs one stat.
    if len(_DERIVED_OWNERSHIP) >= _DERIVED_OWNERSHIP_MAX:
        # First-seen insertion order, so the oldest verdict goes first.
        _DERIVED_OWNERSHIP.pop(next(iter(_DERIVED_OWNERSHIP)))
    _DERIVED_OWNERSHIP[key] = verdict
    return verdict


def _snapshot_status(job: JobState) -> str:
    """The projected job's status in the ROSTER vocabulary a follower renders.

    ``JobState.status`` is the job manager's word, and it does not distinguish a
    child parked behind the capacity gate from one that is spending tokens:
    both carry ``"running"``, with the difference held in the separate
    ``queued`` flag. Every "what is running" surface wants them apart — a queued
    child is delegated, not working — so the split is reconstructed here exactly
    as the runtime reconstructs it in ``SubagentComms._describe``.

    Kept as a named function rather than an inline expression because it is the
    follower's half of a derivation whose two halves must agree; a reader
    changing one needs to be able to find the other.
    """
    if job.queued and job.status == "running":
        return "queued"
    return job.status


def _snapshot_session_dir(job: JobState) -> Path | None:
    """Resolve a projected job's child session directory on a follower.

    Two sources, in order of authority:

    1. The wire ``session_dir`` the runtime stamped (``_with_lineage``). This is
       the runtime's own ``Path`` and is right by construction, so it is trusted
       as-is — the runtime knows where it put the child.
    2. ``config_dir() / "sessions" / session_id`` when the runtime sent only a
       ``session_id``. Children are always created there
       (``harness/subagent.py``: ``session_id`` IS ``session_dir.name``), and a
       TUI attached to a daemon on the same machine reads the same config
       root. The derivation exists so an already-running daemon from before
       ``session_dir`` rode the wire — the exact situation an operator is in
       when they upgrade the viewer under a long-lived runtime — gets history
       without a restart, rather than only after the runtime is relaunched. It
       is also what rescues a child rebuilt from the comms graph after a
       restart, which carries a ``session_id`` and never had a wire directory.

    Only the GUESS is verified (:func:`_derived_dir_belongs_to`): a path this
    function invented must prove it is the right child's session before the
    page reads it, because the id alone is not an ownership proof.

    A follower on ANOTHER machine (the mobile daemon relaying a remote
    session) derives a path that does not exist locally, and now also one that
    cannot prove ownership. Both degrade to ``None``: the view treats that as
    "no saved transcript" and keeps painting the live trajectory, which is
    exactly the behaviour every follower had before this field existed, so the
    fallback can only add history, never take a page away or show the wrong
    one.
    """
    wire = job.session_dir
    if wire:
        return Path(str(wire))
    if job.session_id:
        from local_operator.paths import config_dir

        derived = config_dir() / "sessions" / str(job.session_id)
        if _derived_dir_belongs_to(derived, job.label or job.agent or "", job.agent_role or ""):
            return derived
    return None


class SnapshotMcpManager:
    """Read-only manager API used by status and ``/mcp`` reporting."""

    def __init__(self, values: Iterable[McpServerState] = ()) -> None:
        self.replace(values)
        self._callback: Callable[..., Any] | None = None

    def replace(self, values: Iterable[McpServerState]) -> None:
        self._values = [value.model_copy(deep=True) for value in values]

    def get_all_server_names(self) -> list[str]:
        return sorted(value.name for value in self._values)

    def get_connected_servers(self) -> list[str]:
        return sorted(value.name for value in self._values if value.status == "connected")

    def get_connection_status(self, name: str) -> str:
        match = next((value for value in self._values if value.name == name), None)
        return match.status if match is not None else "disconnected"

    def set_on_tools_changed(self, callback: Callable[..., Any]) -> None:
        self._callback = callback

    @property
    def on_tools_changed(self) -> Callable[..., Any] | None:
        return self._callback


#: The empty retained-row window, shared by every job that retains no rows.
_EMPTY_WINDOW = _FrozenSequence(())


class _TrajectoryWindow(NamedTuple):
    """One job's frozen retained rows and the fingerprint that proves them."""

    epoch: str
    #: The raw row list this window was frozen from, held by REFERENCE: a job that
    #: starts a fresh attempt rebinds ``job.trajectory`` to a new list
    #: (``subagent.runner``) and restarts the stamp counter at 0, so a matching
    #: count and stamp range can describe two different attempts' rows.
    source: list[Any]
    #: ``row_count``, not ``count``: a NamedTuple's fields are tuple attributes and
    #: ``count`` is one of tuple's own methods.
    row_count: int
    first_seq: int
    last_seq: int
    #: The raw dict object at the window's end, by reference: the same list can be
    #: emptied and refilled with a fresh counter, which no stamp comparison can
    #: see. A row is never revised, so this object stays the window's last row for
    #: as long as the window is a prefix of ``source``.
    tail: Any
    rows: _FrozenSequence


class _TrajectoryWindows:
    """Per-job memo of the frozen retained-row window, so a roster tick costs the delta.

    WHY THIS EXISTS. ``FrontendStateStore.refresh_jobs`` is driven by
    ``Session._schedule_frontend_jobs`` on a 50 ms coalescer while a turn runs, and
    it rebuilds every job's ``JobState`` and freezes it. Before this memo the cost
    was O(retained rows) per tick: ``JobState.from_job`` copied every row,
    ``_freeze_job`` rebuilt every row's frozen containers, and ``_jobs_equal``
    then deep-compared them -- measured at ~50-57 ms per tick on a 5-child roster
    at the 500-row cap, with ~87 GC collections per tick, on the loop that also
    drives the record's heartbeat (see
    ``scripts/bench_roster_tick.py``). The retained window is the one
    part of that work that does not change tick to tick, so it is frozen once and
    reused, and only the appended tail is paid for.

    THE INVARIANT THIS RESTS ON, and why it is a proof rather than a heuristic.
    The writer (``harness.subagent._make_relay``) stamps every retained row with
    :data:`_TRAJECTORY_SEQ_KEY` BEFORE appending it, never revises a row, and
    trims the window from the FRONT past ``TRAJECTORY_CAP``. Its stamp is a single
    counter that increments once per append, so a job's retained rows are a
    contiguous run of stamps whose last value only ever moves forward, and
    ``(count, first stamp, last stamp)`` therefore identifies the row SET: no two
    different windows share that triple, a moved last stamp can only mean rows
    were appended at the end, and rows leaving the front can only leave from the
    front. That is what makes "freeze the rows past the cached last stamp, drop
    the same number of rows from the front" exact rather than a guess, and every
    check below exists to REJECT the reconstruction instead of trusting it when
    the raw rows do not fit that shape.

    The stamps ALONE are not enough, which is why an entry also holds the raw row
    list and its last row BY REFERENCE. ``subagent.runner`` REPLACES
    ``job.trajectory`` with a fresh list when a child starts an attempt, and the
    new attempt's relay counts from 0 again — so a count and stamp range that
    matches the previous attempt is not evidence that the rows do. The list
    object identity is what separates the two attempts, and the tail object
    identity is what catches the same list emptied and refilled. Both are O(1)
    checks on a path that has already walked the appended suffix.

    EVERY PATH THAT INVALIDATES AN ENTRY, enumerated because a stale window would
    ship the WRONG ROWS to a viewer -- the whole risk of this cache:

    * a row with no stamp (an older release, a restored roster, a hand-built
      fixture) -- there is no identity to match on, so no entry is kept;
    * a rebuild: a replaced or refilled row list, or a stamp range that did not
      move forward (:meth:`window` falls back to a full freeze);
    * the state lineage moving, i.e. an epoch change (:meth:`rebind`). Pinned by
      a test against this class rather than through the store, because every
      public path that moves the store's epoch also clears the memo outright --
      so the guard is defence in depth today, and a store-level test would stay
      green with it deleted;
    * ``replace()`` and ``refresh_from_session(initial=True)`` -- the two paths
      that re-seat canonical state from a PAYLOAD rather than by rebuilding it
      from the session, where rows may be rebuilt instead of appended;
    * a job leaving the roster (:meth:`retain`), so the memo cannot outlive it.

    Each of those has a test in ``tests/unit/session/test_frontend_row_window.py``,
    as does the WRITER invariant itself -- the one thing no check here can catch
    is a retained row revised in place, which the single writer does not do.

    A sequence that is not a ``list`` is never memoised: with no list identity to
    hold and no comparable tail, nothing about it can be proved next tick, so it
    takes the full freeze ``JobState.from_job`` always did -- through the same row
    predicate ``from_job`` uses (:func:`_retained_row`), so a sequence holding
    something other than rows gets the same answer it always got. Emptied is the
    one answer the rows of a real sequence must never get -- that is a job whose
    rows are silently gone.

    Nor is a ``list`` whose ITEMS are not rows (:func:`_row_items`): the fingerprint
    reads a list's identity, length and end stamps, so it cannot see that an item in
    the middle is not a row at all. Both readers must agree on what a row is, in
    both directions -- the memo may not keep a row a plain rebuild drops, and it may
    not drop one a plain rebuild keeps.
    """

    __slots__ = ("_by_job", "_epoch")

    def __init__(self, epoch: str) -> None:
        self._by_job: dict[str, _TrajectoryWindow] = {}
        self._epoch = epoch

    def rebind(self, epoch: str) -> None:
        """Bind to the store's current lineage, dropping the previous one's rows."""
        if epoch != self._epoch:
            self._epoch = epoch
            self._by_job.clear()

    def clear(self) -> None:
        """Forget every window; the next tick pays one full freeze per job."""
        self._by_job.clear()

    def retain(self, job_ids: Iterable[str]) -> None:
        """Drop every entry for a job that is no longer on the roster.

        The memo holds the raw row list by reference, so an entry kept for a job
        that has left the roster would pin that job's rows for the life of the
        store.
        """
        live = set(job_ids)
        for job_id in [key for key in self._by_job if key not in live]:
            del self._by_job[job_id]

    def adopt_from(self, jobs: Iterable[Any]) -> None:
        """Point each entry at the window canonical state holds for that job.

        WHY: ``mutate`` keeps the STATE's own job objects when a refresh proves the
        roster unchanged (``_jobs_equal``), so the window this memo hands out and
        the window the state holds are equal but DISTINCT objects -- and the next
        tick then has to prove them equal again, which walks the whole window. Once
        a refresh has run, the state's rows are provably the current rows: they
        were either adopted from this tick's candidate or deep-compared equal to
        it. Handing that same object back turns the next tick's proof into an
        identity check.

        Gated on the entry's own fingerprint: a window of a different length, or
        one whose end stamps are not the ones this entry describes, is not the
        rows it was frozen from and is left alone (a reader-only graph-node row
        for the same id carries no rows at all, for instance).
        """
        for job in jobs:
            entry = self._by_job.get(job.id)
            if entry is None:
                continue
            window = getattr(job, "trajectory", None)
            if not isinstance(window, _FrozenSequence) or window is entry.rows:
                continue
            if len(window) != entry.row_count:
                continue
            if (
                _trajectory_row_seq(window[0]) != entry.first_seq
                or _trajectory_row_seq(window[-1]) != entry.last_seq
            ):
                continue
            self._by_job[job.id] = entry._replace(rows=window)

    def window(self, job_id: str, rows: Any) -> _FrozenSequence:
        """The frozen window for ``rows``, reused when its fingerprint matches.

        Returns the cached object ITSELF on a hit -- callers attach it without
        re-validating, which is both what makes the reuse cheap and what lets
        ``_jobs_equal`` recognise an unchanged tick by identity.
        """
        if not rows:
            # Nothing retained (``None`` included): there is no window to reuse,
            # and keeping an entry for a window that no longer exists is only a
            # way to be wrong later.
            self._by_job.pop(job_id, None)
            return _EMPTY_WINDOW
        if not isinstance(rows, list):
            # A sequence this memo cannot fingerprint: it has no stable list
            # identity to hold and no tail the next tick could compare against, so
            # nothing about it can be PROVED -- but what cannot be proved must
            # still be materialised, never emptied, because ``from_job`` accepts
            # any iterable and dropping its rows silently loses them (round 1, F1).
            # It is frozen through ``_retained_row`` -- the SAME predicate
            # ``from_job`` uses -- rather than item by item: a mapping, a string or
            # a tuple of non-rows holds no rows, so the pre-change answer for that
            # shape is an empty window, and freezing its items instead would put
            # non-rows into canonical state for the appends writer to reject
            # (round 2, F6/Q5).
            self._by_job.pop(job_id, None)
            kept: list[Any] = []
            for event in rows:
                row = _retained_row(event)
                if row is not None:
                    kept.append(row)
            return _freeze_rows(kept)
        count = len(rows)
        first_seq = _trajectory_row_seq(rows[0])
        last_seq = _trajectory_row_seq(rows[-1])
        entry = self._by_job.get(job_id)
        if entry is not None and entry.epoch != self._epoch:
            self._by_job.pop(job_id, None)
            entry = None
        if entry is not None and self._matches(entry, rows, count, first_seq, last_seq):
            return entry.rows
        filtered = _row_items(rows)
        if filtered is not rows:
            # See ``_row_items``: a list whose ITEMS are not rows is never memoised
            # and never extended -- how many of its items are rows is a fact about
            # the list's CONTENT, which the fingerprint (identity, count, end stamps)
            # cannot see. Extended naively, ``[row, row, row, "x"]`` would reuse a
            # two-row window while a plain rebuild materialises three.
            self._by_job.pop(job_id, None)
            return _freeze_rows(filtered)
        if entry is not None and first_seq is not None and last_seq is not None:
            extended = self._extended(entry, rows, count, first_seq, last_seq)
            if extended is not None:
                self._store(job_id, rows, count, first_seq, last_seq, extended)
                return extended
        frozen = _freeze_rows(rows)
        if first_seq is None or last_seq is None:
            # An unstamped row cannot be matched next tick, so caching this
            # window would only ever produce a hit that proves nothing.
            self._by_job.pop(job_id, None)
            return frozen
        self._store(job_id, rows, count, first_seq, last_seq, frozen)
        return frozen

    def _store(
        self,
        job_id: str,
        rows: list[Any],
        count: int,
        first_seq: int,
        last_seq: int,
        window: _FrozenSequence,
    ) -> None:
        self._by_job[job_id] = _TrajectoryWindow(
            self._epoch, rows, count, first_seq, last_seq, rows[-1], window
        )

    @staticmethod
    def _matches(
        entry: _TrajectoryWindow,
        rows: list[Any],
        count: int,
        first_seq: int | None,
        last_seq: int | None,
    ) -> bool:
        """Whether ``entry`` describes ``rows`` exactly, with nothing to re-freeze."""
        return (
            entry.source is rows
            and entry.row_count == count
            and entry.first_seq == first_seq
            and entry.last_seq == last_seq
            and entry.tail is rows[-1]
        )

    def _extended(
        self,
        entry: _TrajectoryWindow,
        rows: list[Any],
        count: int,
        first_seq: int,
        last_seq: int,
    ) -> _FrozenSequence | None:
        """Freeze only the rows appended since ``entry``; ``None`` means freeze all.

        ``None`` is the honest answer whenever ``rows`` cannot be PROVED to be
        ``entry``'s window plus a suffix of newer rows, which is the only change
        the writer can make -- see the class docstring. Every rejection here pays
        one full freeze; a wrong acceptance ships wrong rows.
        """
        if entry.source is not rows:
            # A fresh row list: another attempt at the same job id, or a rebuilt
            # window. Its stamps may restart, so nothing here is comparable.
            return None
        # Walk back over the appended suffix: O(appends), not O(window). Walking
        # from the END is what keeps a one-row tick at one row of work.
        start = count
        while start > 0:
            seq = _trajectory_row_seq(rows[start - 1])
            if seq is None or seq <= entry.last_seq:
                break
            start -= 1
        if start == 0:
            # Every retained row is newer than the cache: the whole window turned
            # over between ticks (a burst of appends past the cap), so there is
            # nothing left to reuse.
            return None
        if rows[start - 1] is not entry.tail:
            # The row before the suffix is not the row the cache ended on, so the
            # rows in between are not the ones already frozen -- the list was
            # emptied and refilled, or an unstamped row sits at the boundary.
            return None
        dropped = entry.row_count - start
        if dropped < 0 or first_seq != entry.first_seq + dropped:
            # Front trimming moves the first row forward by exactly as many rows
            # as were evicted, because the writer's stamp is one counter that
            # increments once per append. A first row that does not sit where that
            # arithmetic puts it means the raw window's front is not the cached
            # front moved forward, and the reconstruction would be a guess.
            return None
        return _FrozenSequence(itertools.chain(entry.rows[dropped:], _freeze_rows(rows[start:])))


def _fold_goal_status(session: Any) -> str:
    """The goal's status, with the migration default for pre-lifecycle sessions.

    THE one place that default lives. A session restored from a build that
    predates the judged-goal record has a ``goal`` text and no status at all,
    and the only act that could have put that text there was the user typing
    ``/goal <text>`` — the one act that expresses "pursue this". Reading it as
    absent would silently un-set a standing objective the user still expects to
    be pursued, which is the one direction of this migration that loses work, so
    it reads as ACTIVE. The consequence is bounded and inspectable: a restored
    active goal is judged at the next turn end, and the re-arm rule refuses to
    start one by itself, so a stale restored goal spends nothing until the user
    does something.

    Reading it in the FOLD rather than in each reader is deliberate: `/goal`, the
    status band and the desktop chip all read this one projection, so there is no
    second place for the two to disagree.
    """
    from local_operator.session.goal import goal_status_for

    return goal_status_for(
        str(getattr(session, "goal", "") or ""), str(getattr(session, "goal_status", "") or "")
    )


class PublicStateView:
    """One canonical state, cloned field by field as it is READ.

    WHY IT EXISTS. :attr:`FrontendStateStore.state` clones the WHOLE state —
    every job shell (``_public_job``), ``usage_components``, ``child_costs``,
    the slash catalogue — and :meth:`FrontendStateStore.apply_update` returned
    that clone for every delta. Its one production caller,
    ``AttachedSession._on_frontend_update``, runs on the serve event loop and
    reads about a dozen fields, re-reading ``jobs`` only when the roster moved.
    Measured 2026-11-14 on a store seeded from a live orchestrator's newest
    checkpoint (346 jobs, 10 running children with 200 tool rows each, 3.16 MB
    of state JSON): a scalar delta cost 14.3 ms p50 / 43.4 ms p95 CPU, of which
    the clone was 13.6 / 42.4 ms and the reducer 0.7 / 1.1 ms. With ~13 live
    conversations streaming at token cadence that clone is what the loop
    watchdog caught the serve thread inside (``copy.deepcopy`` under
    ``_public_state``) during 23-37 s stalls, while sidebar opens waited.

    THE GUARANTEES ARE THE ONES ``_public_state`` GIVES, per field:

    * ONE reference. The canonical object is captured once, so every field read
      through the view describes the same published state, never a mix of two —
      the same point ``_public_state``'s docstring makes. Canonical states are
      replaced by ``_install``, never mutated in place, so holding the
      reference is a snapshot.
    * No shared owning instance. A field on :data:`_SHAREABLE_STATE_FIELDS`
      (deeply immutable scalars) is returned as is; ``jobs`` is detached with
      ``_public_job`` exactly as ``state`` does; anything else is deep-copied.
      A caller mutating what it read cannot reach the store.
    * Stable per view. Each field is cloned at most once and cached, so two
      reads of ``view.selected_model`` return the same caller-owned object, as
      two reads of one ``state`` snapshot did.

    Only model fields and wire extras are served; methods and properties of the
    model (``model_dump``, ``model_label``) are refused rather than bound to the
    canonical instance, where they could hand out its own objects. A caller
    that needs the whole model asks :meth:`materialize` (the full clone).
    """

    __slots__ = ("_canonical", "_cloned")

    def __init__(self, canonical: "FrontendSessionState") -> None:
        self._canonical = canonical
        self._cloned: dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        # Only reached for names that are not slots, so ``_canonical`` and
        # ``_cloned`` never recurse here once ``__init__`` has run.
        cloned = self._cloned
        if name in cloned:
            return cloned[name]
        canonical = self._canonical
        if name in _SHAREABLE_STATE_FIELDS:
            return getattr(canonical, name)
        if name not in type(canonical).model_fields and name not in (canonical.model_extra or {}):
            raise AttributeError(
                f"{name!r} is not a state field; PublicStateView serves fields only "
                "(call materialize() for the whole model)"
            )
        if name == "jobs":
            value: Any = _FrozenSequence(_public_job(job) for job in canonical.jobs)
        else:
            value = copy.deepcopy(getattr(canonical, name))
        cloned[name] = value
        return value

    def canonical_jobs_for_facades(self) -> Sequence[JobState]:
        """The store's OWN frozen job rows, for the two facades that detach them.

        The one deliberate exception to "no shared owning instance", and it is
        narrow: ``SnapshotJobs.replace`` and ``SnapshotSubagentComms.replace``
        were written to receive CANONICAL rows. Both keep a per-row memo keyed
        on the row's identity (``_reusable_job`` keeps every unchanged row's
        object across deltas), ``SnapshotJobs`` detaches with ``_public_job``
        before anything leaves it, and the comms facade projects scalars into
        its nodes. Fed the detached ``jobs`` instead, every row is a fresh
        object, the memo never hits, and a roster tick detaches the whole
        roster twice more — measured 9.3 ms p50 per roster delta at 346 jobs
        where the reducer itself is ~2 ms. Any other reader uses ``jobs``.
        """
        return self._canonical.jobs

    def materialize(self) -> "FrontendSessionState":
        """The whole caller-owned state, as :attr:`FrontendStateStore.state` builds it."""
        return FrontendStateStore._public_state(self._canonical)


class FrontendRevision(NamedTuple):
    """What :meth:`FrontendStateStore.revision` returns; compare for equality.

    ``lifecycle`` moves only when a child appears, leaves, or changes status or
    queued-ness -- the subset of a roster change a coalescing reader must apply
    at once rather than on its next spaced pass.
    """

    epoch: str
    jobs: int
    todos: int
    wakes: int
    monitors: int
    lifecycle: int


def _job_lifecycle(jobs: Sequence[JobState]) -> tuple[tuple[str, str, bool], ...]:
    """The roster reduced to what makes a child start, settle or leave."""
    return tuple((job.id, job.status, job.queued) for job in jobs)


def _resolve_process_cpu_clock(clock: Any = time) -> Callable[[], float]:
    """The process-CPU-seconds reader for the slow-apply diagnostic's wall-vs-CPU split.

    Prefers ``clock_gettime(CLOCK_PROCESS_CPUTIME_ID)`` because the read is paid
    on EVERY apply, slow or not: on this macOS host (load ~60)
    ``process_time`` measured ~2.2 us a read against ~0.9 us for the
    ``clock_gettime`` form (best of 5 x 200k). Both ``clock_gettime`` and the
    constant are Unix-only (absent on Windows CPython), so this falls back to
    :func:`time.process_time` -- the same quantity -- rather than raising on
    every apply there (review R1-B1). Resolved once at import, like the guards
    in ``network/credentials/client.py`` and ``session/runtime/boot_cost.py``,
    so the per-apply cost stays a single call. ``clock`` is injectable only so
    a test can resolve against a Windows-shaped ``time`` module.
    """
    clock_id = getattr(clock, "CLOCK_PROCESS_CPUTIME_ID", None)
    if clock_id is None or not hasattr(clock, "clock_gettime"):
        return cast("Callable[[], float]", clock.process_time)
    gettime = clock.clock_gettime
    return lambda: gettime(clock_id)


_process_cpu_s: Callable[[], float] = _resolve_process_cpu_clock()


class PendingFrontendPublish:
    """The subscriber fan-out of ONE applied update, held until the loop can run it.

    ``FrontendStateStore._apply_update`` does the payload-proportional work —
    reduce, row validation, freeze, install — and returns this handle so the
    caller decides WHERE the delivery runs. The inline paths (``apply_update``,
    ``apply_update_view``) call :meth:`publish` immediately; a viewer that
    reduces off its loop (``AttachedSession``'s serial frontend applier) carries
    the handle to the loop thread, because subscriber callbacks are loop-affine
    (the desktop bridge subscribes there) — the reduce moves, the delivery order
    does not.

    ``subscribers`` is the audience ``_install`` captured under
    ``_publish_lock`` together with the installed state. A joiner admitted
    after that install is in the NEXT update's list, never this one, so the
    fan-out keeps the exact-once, in-sequence guarantee ``_join`` documents.
    ``started``/``cpu_started`` are the readings taken when the reduce began, so
    the slow-apply diagnostic still reports the whole wall (reduce + fan-out)
    and process CPU even when the two halves ran on different threads.
    """

    __slots__ = ("_store", "_subscribers", "_update", "_started", "_cpu_started", "_site")

    def __init__(
        self,
        store: "FrontendStateStore",
        subscribers: list[Callable[[FrontendUpdate], None]],
        update: FrontendUpdate,
        started: float,
        cpu_started: float,
        site: str,
    ) -> None:
        self._store = store
        self._subscribers = subscribers
        self._update = update
        self._started = started
        self._cpu_started = cpu_started
        self._site = site

    def publish(self) -> None:
        """Deliver the installed update to the audience captured with it."""
        self._store._fan_out(
            self._subscribers, self._update, self._started, self._cpu_started, self._site
        )


class FrontendStateStore:
    """Atomic snapshot/update store shared by local and remote sessions.

    Initial joins receive one immutable snapshot. Later mutations publish only
    typed field deltas, keeping high-frequency transport bounded while preserving
    one reducer and a strict sequence suitable for gap detection.
    """

    def __init__(
        self, state: FrontendSessionState, *, frozen: FrontendSessionState | None = None
    ) -> None:
        # The ONE assignment outside ``_install``: nothing else can see this
        # store yet, so there is no race to take the lock against.
        #
        # ``frozen`` is :func:`freeze_new_store_state` of ``state``, already
        # paid by the caller -- on a worker thread, for the desktop's cold open
        # of a large session, where this copy-and-freeze of a 2,000-job roster
        # was ~0.5 s held on the serving loop (PR #4012, QA round 1, Q1).
        self._state = frozen if frozen is not None else freeze_new_store_state(state)
        self._inline_ui_seed = InlineUiEvents(sidecars=True, provider_login=True, image_grid=True)
        self._peer_display_fold: Any = None
        self._peer_display_pending: list[dict[str, Any]] = []
        self._subscribers: list[Callable[[FrontendUpdate], None]] = []
        #: Callbacks that OBSERVE publications for the harness's own bookkeeping
        #: (the phone display fold) without being a VIEWER. ``has_subscribers``
        #: is read as "is a frontend attached", and it gates work that exists
        #: FOR a frontend: the turn-end checkpoint write and the per-token fold.
        #: An internal observer must not flip it. Symptom it caused: a headless
        #: runtime whose only "subscriber" was the display observer wrote a
        #: turn-end checkpoint a viewer-less runtime otherwise skips, and that
        #: row embedded a raw transcript row id as ``history_cursor`` — the
        #: durable-journal invariant the desktop ask-images e2e pins.
        self._internal_subscribers: set[Callable[[FrontendUpdate], None]] = set()
        #: Guards the ONE O(1) critical section that makes registration and
        #: publication a single step across threads: a publish assigns ``_state``
        #: and takes its subscriber list (``_install``); a subscribe appends
        #: itself and takes the state reference (``_join``).
        #:
        #: EVERYTHING PROPORTIONAL TO THE STATE HAPPENS OUTSIDE IT — the deep
        #: copy and freeze (``_freeze_for_install``), the caller-owned clone, the
        #: fan-out. That is not tidiness: ``subscribe_threadsafe`` takes this lock
        #: synchronously on the SERVING loop, so any state-sized work in the
        #: section is the serving plane waiting on the session plane's state
        #: size — the coupling the off-loop path exists to remove. A freeze in
        #: here measured p50 24.7 ms / max 51.5 ms for one cold 20-job x 400-row
        #: payload, with a joining thread waiting up to 65.7 ms behind it,
        #: against p50 0.3 ms / max 0.6 ms for the same install holding only the
        #: assign. (Review round 1 measured the same defect independently at
        #: 45.6 ms held and 89.4 ms worst joiner wait, on its own fixture.)
        #:
        #: It does NOT make the store multi-writer, and the state a publish
        #: installs is still built from a single read of ``_state``: one writer
        #: per store is the contract (the session loop for the producer, the
        #: follower's own loop for a viewer). What the lock closes is the JOIN
        #: race, which is the only one a second thread introduces.
        #:
        #: It exists because a SUBSCRIBER no longer has to be on the session's
        #: loop (``subscribe_threadsafe``): a viewer dialling a busy owner was
        #: parked on the session loop for the length of whatever synchronous
        #: step the turn was inside (measured: 15.0 s and a failed control
        #: attach). The single loop used to BE the atomicity mechanism; this
        #: lock is that mechanism now, and it is the only thing that changed.
        self._publish_lock = threading.Lock()
        self._todo_sequences: dict[str, int] = {}
        self._todo_seed_floor = state.sequence
        #: The follower's per-job memo of the frozen retained windows it has
        #: installed, so a ``jobs`` delta costs the appended rows rather than the
        #: window they land in. Deliberately NOT named for the producer-side memo
        #: in flight on this class: see ``_FollowerTrajectoryWindows`` for the
        #: proof, the refusals, and why the two caches cannot share one.
        self._follower_windows = _FollowerTrajectoryWindows(state.epoch)
        #: The accumulator for a host whose session exposes none (a reduced
        #: facade, a test double). ONE arithmetic site still: this is the same
        #: ``SessionSpend``, not a second sum computed here.
        self._local_spend: SessionSpend | None = None
        #: Call indices accrued in the turn currently being reconciled. A
        #: per-call CORRECTION has to move ``current_turn_accrued_cost`` (review
        #: R1-1), and the index is what says whether it belongs to this turn: a
        #: correction that lands after its turn closed must NOT be charged to the
        #: next turn's remainder, because the closed turn's aggregate was priced
        #: over the same calls and the delta on top of it IS the right total.
        self._turn_spend_calls: set[int] = set()
        #: The last CLOSED turn's reconciliation, as integer micro-USD: what the
        #: turn had accrued (paint prices plus any corrections mirrored while it
        #: was open) and the aggregate price it was billed at. A correction that
        #: outlives its turn is clamped against these so the total does not depend
        #: on WHEN it landed (review R2-2): the turn-end remainder makes the
        #: aggregate a FLOOR for the turn, so a re-price may only move the total
        #: to the extent it lifts the turn above that floor. ``None`` before any
        #: turn has closed, when the delta stands on its own.
        self._closed_turn_accrued_micro: int | None = None
        self._closed_turn_agg_micro: int | None = None
        #: Memo of each job's frozen retained-row window -- see
        #: :class:`_TrajectoryWindows` for the invariant it rests on and for the
        #: paths that invalidate it. Owned here rather than by the job manager
        #: because it is a property of what this store last froze.
        self._trajectory_windows = _TrajectoryWindows(self._state.epoch)
        #: Memo of each RELEASED child's row -- see :class:`_ReleasedRows`. Kept
        #: beside the window memo and invalidated on exactly the same paths,
        #: because it answers the other half of one question: what a roster tick
        #: must rebuild.
        self._released_rows = _ReleasedRows(self._state.epoch)
        self._live_rows = _LiveRows(self._state.epoch)
        self._comms_node_rows = _CommsNodeRows(self._state.epoch)
        #: The FOLLOWER's last wire body per job, as received (before the reducer
        #: rewrites ``trajectory``/``todos`` on it), so a ``jobs`` delta can keep
        #: the canonical row of every child whose body did not move -- see
        #: :meth:`_reusable_job`. Owned beside ``_follower_windows`` and reset on
        #: exactly the same paths, because it describes the same installed rows.
        self._follower_job_bodies: dict[str, tuple[dict[str, Any], JobState]] = {}
        self._receipt_keys: list[bytes | None] = []
        self._receipt_window: list[FrontendUsage] | None = None

    @property
    def state(self) -> FrontendSessionState:
        return self._public_state(self._state)

    def state_reference(self) -> FrontendSessionState:
        """The CANONICAL state object itself, O(1), for a read-only caller.

        WHY THIS EXISTS: ``state`` deep-copies every job and usage row ON THE
        CALLER'S THREAD, and the desktop snapshot route called it on the serving
        event loop, then serialized the clone there too. On a large session that
        was 70-195 s with the loop held (``serve-stall-5183.log``, 2026-11-15:
        ``_public_state`` and ``sync_wire_payload`` -> ``model_dump`` on MAIN),
        so ``/health`` timed out and the watchdog restarted ``lop serve``.

        WHY HANDING OUT THE OWNING OBJECT IS SAFE HERE, when ``read_field``
        refuses anything but scalars: every caller treats it as READ-ONLY. The
        desktop snapshot (``server/utils/desktop_sessions._wire_state_of``) only
        serializes it on a worker thread; the attachment facade uses it for
        ``runtime_idle`` and ``load_job_trajectory`` — the latter holds the
        reference across an await and re-checks epoch/identity before seeding —
        and passes it to the frontend facades, whose documented contract accepts
        the canonical frozen rows. No caller mutates it or returns it to a host
        that might. Every write to this store INSTALLS A NEW OBJECT (``_install``;
        ``_fold_live_event`` and the other shallow arms copy the lists they
        change) and nothing assigns into ``self._state`` in place, so the object
        returned here never changes after it is read. Taken under
        ``_publish_lock`` for the same reason :meth:`_join` takes its reference
        there: one consistent object, never a field-by-field mix of two states.
        """
        with self._publish_lock:
            return self._state

    def running_task_count(self) -> int:
        """Running, un-queued ``task`` children, without cloning the state.

        The sibling of :meth:`has_running_job`, for the same measured reason: a
        viewer's ``running_subagents`` asked this through ``state`` -- a deep copy
        of every job for one integer -- once per retention check and per stop
        ladder, and at a 252-row roster that clone is ~2.5 ms of the viewer's
        loop each time. A read-only scan of the already-frozen rows is safe to
        share and returns only an ``int``.
        """
        return sum(
            1
            for job in self._state.jobs
            if job.type == "task" and job.status == "running" and not job.queued
        )

    def continue_live_message(self, incoming: FrontendSessionState) -> FrontendSessionState:
        """Refresh everything except a desktop socket's uninterrupted message stream."""
        previous = self._state
        kinds = {"message_start", "message_update"}
        live = [event for event in incoming.live_events if event.get("type") not in kinds]
        # An ended or rotated message must not be resurrected if the history
        # read filters its now-durable end out of the buffered suffix.
        active = {
            event["message"]["id"]
            for event in incoming.live_events
            if event.get("type") in kinds and (event.get("message") or {}).get("id")
        }
        retained = [
            event
            for event in previous.live_events
            if event.get("type") in kinds and (event.get("message") or {}).get("id") in active
        ]
        state = incoming.model_copy(update={"live_events": live + retained})
        if retained:
            state._live_text = previous._live_text
            state._live_inline_ui = previous._live_inline_ui
            state._live_inline_ui_provider = previous._live_inline_ui_provider
        return state

    def live_events_copy(self) -> list[Any]:
        """A caller-owned copy of ``live_events`` alone, without the whole-state clone.

        The sibling of :meth:`attention_copy`, for the same reason: the facade's
        ``_finish_sync`` read ``state.live_events`` through ``state`` -- a deep
        copy of every job and usage row -- once per bind, and on the desktop's
        cold open of a 2,000-job session that clone was ~0.27 s on the serving
        loop (PR #4012, QA round 1, Q1). The deep copy is the same one
        ``_public_state`` gives this field, so a caller sees identical values.
        """
        return copy.deepcopy(list(self._state.live_events))

    def attention_copy(self) -> dict[str, Any]:
        """A caller-owned copy of ``attention`` alone, without the whole-state clone.

        ``attention`` is a mutable ``dict`` and so is refused by
        :meth:`read_field`'s allow-list; this pays the deep copy that protects it
        for THAT field only, instead of for every job on the roster as ``state``
        does. Polled about once a second by the TUI's completion-receipt check.
        """
        return copy.deepcopy(dict(self._state.attention))

    @staticmethod
    def _public_state(state: FrontendSessionState) -> FrontendSessionState:
        """A caller-owned clone of ONE canonical state object.

        Takes the object rather than reading ``self._state`` twice, and that is
        a correctness point rather than tidiness: with ``subscribe_threadsafe``
        a publish can land between two reads of the attribute, and a snapshot
        whose ``jobs`` came from a LATER state than its shells would describe a
        roster that never existed. Reading one reference once also makes the
        off-loop capture exact — the reference is taken under ``_publish_lock``
        and this clone is built outside it.

        Never share an owning Pydantic instance. Clone the small state/job/usage
        shells while immutable retained payload wrappers remain shared.
        """
        return _detach_state_with_jobs(
            state,
            jobs=tuple.__new__(_FrozenSequence, tuple(_public_job(job) for job in state.jobs)),
        )

    def read_field(self, name: str) -> Any:
        """One field of the state, WITHOUT cloning the whole state.

        The general sibling of :attr:`pending_gate`, and it exists for the same
        measured reason: `state` deep-copies every job, usage component and
        trajectory row so no caller can mutate the store's instance, and the
        per-frame accessors that read a SINGLE field were paying that clone
        each time. Profiling one cold sidebar navigation measured 37 `state`
        reads and ~25,000 `deepcopy` calls, ~30 ms of a 135 ms frame, almost
        all of it from single-field reads like `model_label` and
        `effective_model`.

        RESTRICTED TO DEEPLY IMMUTABLE FIELDS, and the restriction is enforced
        rather than documented. The value is the store's OWN object, so the bar
        is that a caller cannot mutate it at all — every admitted field is a
        `str`/`bool`/`int`/`float`/`None`. Model-valued fields and mutable
        collections are deliberately absent: reading those still goes through
        `state` and still pays for the deep copy that protects them. See
        :data:`_SHAREABLE_STATE_FIELDS` for why "the reducer replaces it" was
        NOT a sufficient bar.
        """
        if name not in _SHAREABLE_STATE_FIELDS:
            raise KeyError(
                f"{name!r} is not a copy-free state field; read it through `state` "
                "so the caller cannot mutate the store's own instance"
            )
        return getattr(self._state, name)

    def live_tool_start_epochs(self) -> dict[str, float | None]:
        """A COPY of the live-call start map, without cloning the whole state.

        The sibling of :meth:`read_field`, which cannot serve this one: that
        allow-list is restricted to deeply immutable scalars precisely because
        it hands out the store's OWN object, and this is a mutable mapping.

        Copying is what the per-call caller can afford, and asking for ``state``
        instead is what it cannot: ``state`` deep-copies every job, usage
        component and trajectory row, which profiling one sidebar navigation
        measured at ~30 ms of a 135 ms frame. This is read once per tool start
        and once per switch, so the copy is a handful of floats.

        Read BOTH halves of an entry: membership is "this call has STARTED"
        (which a replay needs to tell a queued call from an executing one) and
        the value is the instant to count from, ``None`` when the producer sent
        no epoch and the row must therefore stay clockless.
        """
        return dict(self._state.live_tool_started_at)

    def activity_phase_clock(self) -> tuple[str, float | None]:
        """The working line's folded phase and when it began, read cheaply.

        One call rather than two :meth:`read_field` reads because the pair is
        only ever consumed together — the reader compares the phase and uses
        the instant in the same expression — and a caller that could read them
        apart could pair a phase with the previous phase's zero.
        """
        return (
            self.read_field("activity_phase"),
            self.read_field("activity_phase_started_at"),
        )

    def spend_context_copy(self) -> tuple[dict[str, float], dict[str, int]]:
        """COPIES of the spend members ``read_field`` cannot serve, cheaply.

        The sibling of :meth:`live_tool_start_epochs`, for the same reason: the
        allow-list hands out the store's OWN objects, so it admits only deeply
        immutable scalars — ``child_costs`` is a mutable mapping and
        ``last_usage`` is a model. Both are read once per folded event by the
        phone's refresh paths (``serving``/``tui_handle`` ``_refresh_state``),
        which cannot afford :meth:`state`'s whole-state deep copy for two small
        values. Each call builds fresh objects, so the caller owns what it
        keeps.

        The second half is the LAST receipt's input/output token pair, and it
        is ``{}`` only when no receipt has arrived — the read that separates
        "billed at a price we cannot resolve" (``None`` cost plus billed
        tokens → the phone's ``$—``) from "nothing spent yet". A plain dict
        because that is the shape the projection carries.
        """
        state = self._state
        usage = state.last_usage
        pair: dict[str, int] = {}
        if usage is not None:
            pair = {
                "input_tokens": int(usage.input_tokens),
                "output_tokens": int(usage.output_tokens),
            }
        return dict(state.child_costs), pair

    def spend_channels_copy(self) -> dict[str, Any] | None:
        """A fresh SERIALISED copy of the published ``spend_channels`` object.

        The second sibling of :meth:`spend_context_copy`, for the same reason
        it exists: the phone's per-event refresh (``serving``/``tui_handle``
        ``_refresh_state``) cannot read this field through ``read_field`` — the
        allow-list admits only deeply immutable scalars, and this is a model —
        and cannot afford :meth:`state`'s whole-state deep copy per folded
        event. The dump is taken with ``mode="json"``, the same serialisation
        the desktop sync frame uses (``sync_wire_payload``), and runs through
        the SAME row cap (``_cap_spend_channel_rows_in_place``) so the phone
        and the desktop see one bounded shape rather than two spellings of it;
        the cap GROUPS the remainder into an ``other`` row and leaves
        ``by_basis``/``total_micro`` exact, so nothing is lost by it.

        ``None`` (not an empty dict) when the store publishes no object: the
        projection's field then stays absent on the wire, which its consumers
        read as "this runtime publishes no channel ledger" — the same absence
        the desktop frame's dropped key means.
        """
        channels = self._state.spend_channels
        if channels is None:
            return None
        dumped = channels.model_dump(mode="json")
        _cap_spend_channel_rows_in_place(dumped)
        return dumped

    def read_label(self, name: str) -> str:
        """One DERIVED label of the state, WITHOUT cloning the whole state.

        The sibling of :meth:`read_field` for values that are COMPUTED rather
        than stored, and it exists because the allow-list cannot reach them.
        ``model_label`` and ``effective_model_label`` are formatted from
        ``selected_model``/``effective_model``, which are non-frozen models
        deliberately kept OFF :data:`_SHAREABLE_STATE_FIELDS` (review round 2,
        Q6/F4: sharing the store's spec let a caller rewrite canonical state).
        So no widening of that set can serve these two, and widening it to try
        would reintroduce exactly the invariant that was restored.

        The safety argument is different from ``read_field``'s and stronger.
        ``read_field`` shares the store's own object and relies on the value
        being deeply immutable; this returns a str the property JUST BUILT, so
        the model it was derived from never leaves the store at all. A caller
        cannot reach the spec through the label under any mutation.

        Restricted to :data:`_DERIVED_STATE_LABELS` for the same reason
        ``read_field`` is restricted: an enforced membership test rather than a
        documented convention, so a later property that happens to return a
        mutable object cannot be served here by accident.

        Measured, at a 120-job roster on a loaded host: the band's per-paint
        label reads cost ~1.8 ms each through ``state`` (4,214 deepcopy calls
        for a representative frame) against ~0.0003 ms here, and the cost grows
        with everything the session accumulates — which is the mechanism behind
        a TUI that degrades over a long session.
        """
        if name not in _DERIVED_STATE_LABELS:
            raise KeyError(
                f"{name!r} is not a copy-free derived label; read it through `state` "
                "so the caller cannot reach the store's own instance"
            )
        # ENFORCED, not coerced, per the finding on review round 1: a `str()`
        # here would silently stringify a label property whose return type
        # drifted — a tuple-shaped label would render "(a, b)" and pass —
        # masking the contract instead of upholding it. `str()` always builds
        # a fresh string so it can never share state; the failure it hides is
        # the CONTRACT one (a non-str is exactly the shape the allow-list's
        # closure test exists to catch, and this is the boundary where a drift
        # it missed must stop). `TypeError` at the boundary is the label
        # sibling of `read_field`'s `KeyError` on a non-allowlisted name: the
        # gate raises rather than papering over the input.
        value = getattr(self._state, name)
        if not isinstance(value, str):
            raise TypeError(
                f"{name!r} is not a copy-free derived label: expected a freshly built "
                f"str, got {type(value).__name__!r}. The value may be one of the "
                "store's own objects rather than a derived label, so it must not "
                "leave the store through this path."
            )
        return value

    def has_running_job(self) -> bool:
        """Whether any canonical job is still RUNNING, without cloning the state.

        The sibling of :attr:`pending_gate`, and it exists for the same measured
        reason: ``state`` deep-copies every job, usage component and trajectory
        row so no caller can mutate the store's instance, and the retention
        predicate that asks this question read it through ``state`` for a
        boolean. The audit measured that clone at 0.19-0.58 ms per call, ~90 % of
        a whole scalar delta, on a path every owner delta of every leased source
        walks (``SessionInteraction.retained_for_auto_work``).

        ``self._state.jobs`` is already frozen — an immutable row sequence of
        frozen job models — so a read-only scan of it is safe to share, unlike
        the model-valued fields ``read_field``'s allow-list excludes. This is a
        PREDICATE rather than a ``read_jobs`` accessor on purpose: handing the
        job shells out would let a caller reach ``__pydantic_extra__``, which is
        a mutable mapping on an otherwise frozen model, and not sharing that is
        exactly the invariant ``state``'s clone protects.
        """
        return any(getattr(job, "status", "") == "running" for job in self._state.jobs)

    @property
    def pending_gate(self) -> "PendingGateState | None":
        """The pending gate alone, WITHOUT cloning the whole state.

        ``state`` deep-copies every job, usage and trajectory row so no caller
        can mutate the store's instance. A per-frame readiness check only needs
        this one immutable field, and paying that clone on every display cost
        ~23 ms of the cold sidebar frame — the single largest item in its
        profile. ``PendingGateState`` is never mutated in place by the reducer
        (it is replaced), so sharing the instance is safe here.
        """
        return self._state.pending_gate

    @property
    def pending_gates(self) -> "tuple[PendingGateState, ...] | None":
        """The blocking pending-gate queue without cloning the whole state.

        Preserves ``None`` when the producer has not published the queue and
        returns an immutable tuple (including ``()`` when live-but-empty) once
        published. Kept off :data:`_SHAREABLE_STATE_FIELDS` because the model
        stores a mutable list.
        """
        gates = self._state.pending_gates
        return None if gates is None else tuple(gates)

    @property
    def queued_engine_live(self) -> bool:
        """Whether this runtime runs the queued-ask engine, WITHOUT cloning the state.

        The capability read the wire documents: a well-formed ``asks`` list, or
        the presence of ``asks_open`` (``desktop-session-contract.ts``'s
        "presence of ``asks``/``asks_open`` IS the capability flag"). While it is
        true, an ask-kind :attr:`pending_gate` is only the legacy mirror of a
        QUEUED ask (``asks/render.mirror_card``) -- the agent is continuing, so
        the ask parks nothing -- and a reader asking "is something blocking
        this turn?" must not count it. Under ``LOP_ASK_NONBLOCKING=0`` neither
        field is published and the same gate IS a parked card.
        """
        state = self._state
        return state.asks is not None or state.asks_open is not None

    @property
    def has_subscribers(self) -> bool:
        """Whether a FRONTEND is attached.

        Internal observers (see ``_internal_subscribers``) receive publications
        but are not viewers, so they must not make an unobserved runtime look
        attended: that would turn on work reserved for an attached frontend.
        """
        # Read from the CALLBACK set, never a parallel counter: a counter can
        # drift from the set (the same callable registered as viewer and then
        # as an internal observer left it reading as an attached frontend), and
        # then this property lies about whether work reserved for a viewer is
        # owed. O(number of registered callbacks), the same order the publish
        # fan-out already pays on every update.
        return any(callback not in self._internal_subscribers for callback in self._subscribers)

    def _freeze_for_install(self, state: FrontendSessionState) -> FrontendSessionState:
        """The frozen object an install publishes. Call OUTSIDE ``_publish_lock``.

        WHY THE FREEZE IS NOT IN THE SECTION. ``model_copy(deep=True)`` plus
        ``_freeze_state_jobs`` is proportional to the state — measured at p50
        24.7 ms / max 51.5 ms for one cold 20-job x 400-row payload and p50
        0.17 ms for re-installing a state that is already frozen — and the
        object is private to the call that built it until ``_install`` assigns
        it, so building it outside the lock costs nothing and keeps the serving
        plane off the session plane's state size.

        Sites whose install is deliberately SHALLOW (``_fold_live_event``, the
        sequence-only arms) do not come through here: their whole point is to
        share the frozen sub-objects rather than re-clone them per delta.
        """
        return freeze_new_store_state(state)

    def _install(self, state: FrontendSessionState) -> list[Callable[[FrontendUpdate], None]]:
        """Make a FROZEN state canonical and take its audience: the only lock.

        THE ONE THING ``_publish_lock`` GUARDS, and it is O(1) — an assignment
        and a list copy, nothing proportional to the state. That is what the
        ordering proof needs: "install this object" and "become visible to the
        next publisher" have to be one step as seen by a joiner, so a callback is
        in the returned list XOR after the sequence it captured, never both.

        Returns the audience rather than notifying, so every notifying path takes
        it from the same section that installed the state and fans out OUTSIDE
        it. No subscriber callback ever runs holding this lock.
        """
        # Outside the section: one writer per store (see ``_publish_lock``), so
        # reading the outgoing state here cannot race, and the row walk is
        # proportional to the roster, which the section must never be.
        # A canonical clear may arrive without the matching raw end (e.g.
        # a refresh after disconnect). Retire that message's private extent
        # too; a late orphan cannot use it as evidence of a complete prefix.
        if not state.live_events and self._state.live_events:
            state._live_text = None
            state._live_inline_ui = None
            state._live_inline_ui_provider = None
        # The bumped counters are built OUTSIDE the section too (same reason:
        # proportional to the roster) and published in the SAME section as the
        # swap, so a concurrent ``revision()`` read sees the old state with the
        # old counters or the new state with the new ones, never the new
        # counters pinned to the old state.
        revisions = self._bumped_revisions(self._state, state)
        with self._publish_lock:
            self._state = state
            self.__dict__["_revisions"] = revisions
            return list(self._subscribers)

    #: The collections :meth:`revision` counts, i.e. what the TUI's dock band is
    #: painted from (the subagent, todo, wake and monitor rows).
    _REVISED_COLLECTIONS: Final = ("jobs", "todos", "wakes", "monitors")

    def _bumped_revisions(
        self, before: FrontendSessionState, after: FrontendSessionState
    ) -> dict[str, int]:
        """The next :meth:`revision` counters: a fresh copy advanced for what moved.

        By IDENTITY, which is exact here rather than approximate: canonical
        collections are replaced, never edited in place, and a ``jobs`` delta
        keeps the row object of every child whose body did not change (see
        :meth:`_reusable_job`). So "every row is the same object" means "nothing a
        reader can see moved", and anything else is a new revision. A scalar
        delta re-wraps the SAME rows in a fresh sequence, hence the row walk
        rather than a comparison of the sequence objects.

        ``lifecycle`` is the narrower question a coalescing reader must never
        wait on: did a child appear, leave, start, settle or get admitted from
        the queue. Only asked when the roster moved at all.

        Returns a COPY instead of mutating the live mapping: the caller
        publishes it in the same ``_publish_lock`` section that swaps
        ``_state`` (``_install``), so a loop-side :meth:`revision` read can never
        pair the new counters with the old state's epoch. Call OUTSIDE the lock.
        """
        previous: dict[str, int] | None = self.__dict__.get("_revisions")
        keys: tuple[str, ...] = (*self._REVISED_COLLECTIONS, "lifecycle")
        revisions: dict[str, int] = (
            dict(previous) if previous is not None else dict.fromkeys(keys, 0)
        )
        for name in self._REVISED_COLLECTIONS:
            old, new = getattr(before, name), getattr(after, name)
            if old is new:
                continue
            if name == "jobs":
                if len(old) == len(new):
                    any_changed = False
                    lifecycle_changed = False
                    for a, b in zip(old, new, strict=True):
                        if a is b:
                            continue
                        any_changed = True
                        if not lifecycle_changed and (
                            a.id != b.id or a.status != b.status or a.queued != b.queued
                        ):
                            lifecycle_changed = True
                    if not any_changed:
                        continue
                    if lifecycle_changed:
                        revisions["lifecycle"] += 1
                elif _job_lifecycle(old) != _job_lifecycle(new):
                    revisions["lifecycle"] += 1
            revisions[name] += 1
        return revisions

    def revision(self) -> "FrontendRevision":
        """A token that moves whenever ``jobs``, ``todos``, ``wakes`` or
        ``monitors`` move.

        Lets a reader skip re-deriving a view it already painted from those
        collections -- the TUI's dock band was re-projecting a 252-row roster on
        every canonical delta, including the token-cadence scalar ones that
        cannot change a row. Compare for equality only; the counters carry no
        other meaning. Carries the epoch, because a re-seated store continues
        its counters across a lineage change.
        """
        with self._publish_lock:
            epoch = self._state.epoch
            revisions = self.__dict__.get("_revisions") or {}
        return FrontendRevision(
            epoch=epoch,
            jobs=revisions.get("jobs", 0),
            todos=revisions.get("todos", 0),
            wakes=revisions.get("wakes", 0),
            monitors=revisions.get("monitors", 0),
            lifecycle=revisions.get("lifecycle", 0),
        )

    def _rebuild_derived(self, state: FrontendSessionState) -> None:
        """Drop every cache a re-seated state invalidates.

        Call OUTSIDE ``_publish_lock``: these memos are read only by the thread
        that writes them (the producer's on its session loop, the follower's on
        its own), so they need no cross-thread exclusion, and the lock is
        reserved for the one section a subscriber can race.
        """
        self._todo_sequences.clear()
        self._todo_seed_floor = state.sequence
        # BOTH memos die here, and for the same reason from two directions.
        # Canonical state is re-seated from a PAYLOAD rather than extended from
        # the jobs already present, so the rows either cache describes may be
        # gone or rewritten, and the windows a snapshot installs are freshly
        # parsed objects that merely LOOK like the ones being described.
        #
        # The producer's memo (#1123) keys on the SESSION's list identity; the
        # follower's keys on the rows canonical state itself holds. A store is
        # only ever one of the two, but `replace` is shared, so both are cleared
        # here rather than in two conditioned branches.
        self._trajectory_windows.clear()
        self._released_rows.clear()
        self._live_rows.clear()
        self._comms_node_rows.clear()
        self._follower_windows.reset(state.epoch)
        self._receipt_keys = []
        self._receipt_window = None
        # Same lineage argument as the window memo: a re-seated state's rows are
        # freshly parsed objects, so no body recorded against the old ones may
        # vouch for them.
        self._follower_job_bodies = {}

    #: Strict scalar whitelist for :meth:`patch_scalars`. Only immutable scalar
    #: fields belong here — container/roster fields must go through ``mutate``,
    #: ``apply_update``, or ``replace`` so freezing and derived caches stay valid.
    _PATCHABLE_SCALAR_FIELDS: Final[frozenset[str]] = frozenset({"streaming", "cwd"})

    def patch_scalars(self, *, notify: bool = False, **updates: Any) -> bool:
        """Update whitelisted scalar fields in O(1) without cloning or re-freezing.

        WHY: ``replace(store.state.model_copy(update=...))`` deep-copies the
        entire roster/usage state TWICE (``_public_state`` + ``_freeze_for_install``)
        and resets every derived cache (``_rebuild_derived``). On a large session
        that stalled ``MainThread`` for tens of seconds just to clear ``streaming``
        or update ``cwd``. Because canonical containers on ``self._state`` are
        already frozen and untouched by scalar changes, an O(1) shallow
        ``model_copy`` preserves the exact sequence-preserving silent-vs-notify
        contract with zero container copies and zero cache resets.
        """
        if not updates:
            return False
        invalid = sorted(key for key in updates if key not in self._PATCHABLE_SCALAR_FIELDS)
        if invalid:
            raise ValueError(
                f"patch_scalars only permits scalar fields "
                f"{sorted(self._PATCHABLE_SCALAR_FIELDS)}, got {invalid}"
            )
        started = time.perf_counter() if notify else 0.0
        cpu_started = _process_cpu_s() if notify else 0.0
        with self._publish_lock:
            current = self._state
            if all(getattr(current, key) == value for key, value in updates.items()):
                return False
            updated = current.model_copy(update=updates)
            self._state = updated
            subscribers = list(self._subscribers) if notify else []
        if notify and subscribers:
            self._fan_out_snapshot(updated, subscribers, started, cpu_started)
        return True

    def replace(self, state: FrontendSessionState) -> None:
        self._install(self._freeze_for_install(state))
        self._rebuild_derived(state)

    def replace_and_notify(self, state: FrontendSessionState) -> None:
        """Install a proven wire snapshot without reaching into subscribers.

        The install and the subscriber list are taken in ONE critical section,
        and that is the ordering proof rather than symmetry with the other
        publishes: a snapshot install can jump the sequence, so a joiner
        admitted between the install and the fan-out would capture the installed
        state as its own sync AND receive that same state as an update — which
        its exact-``+1`` check reads as a gap. Admitted under the lock it is in
        one list or the other, never both.

        The state handed in is frozen BEFORE that section
        (``_freeze_for_install``): a wire-snapshot install is the coldest one
        there is — a restored 20-job payload measures tens of milliseconds to
        freeze — and the section is taken on the serving loop by every joiner in
        that window.
        """
        started, cpu_started = time.perf_counter(), _process_cpu_s()
        frozen = self._freeze_for_install(state)
        subscribers = self._install(frozen)
        self._rebuild_derived(state)
        if subscribers:
            self._fan_out_snapshot(state, subscribers, started, cpu_started)

    def notify_current_snapshot(self) -> None:
        """Finish a deferred viewer rollover without cloning or reinstalling state.

        The owner may have advanced during history load. Capture the immutable
        state and its audience together, then serialize outside the join lock.
        Reinstalling even the current state would reset the follower's caches.
        """
        started, cpu_started = time.perf_counter(), _process_cpu_s()
        with self._publish_lock:
            state, subscribers = self._state, list(self._subscribers)
        if subscribers:
            self._fan_out_snapshot(state, subscribers, started, cpu_started)

    def _fan_out_snapshot(
        self,
        state: FrontendSessionState,
        subscribers: list[Callable[[FrontendUpdate], None]],
        started: float,
        cpu_started: float,
    ) -> None:
        update = FrontendUpdate(
            epoch=state.epoch,
            sequence=state.sequence,
            changes=state.model_dump(mode="json"),
        )
        self._fan_out(subscribers, update, started, cpu_started, "replace")

    # --- Slow-apply diagnostic -------------------------------------------------
    #
    # WHY: the 2026-11-15 delta fan-out study (lop-performance
    # docs/2026-11-15-delta-fanout/report.md) found a freeze-once fan-out POC
    # cut roster-replacement CPU from 91 ms to 13 ms at 8 subscribers, but it
    # was NO-SHIP because the LIVE subscriber count per store is unknown, and
    # the multi-second stalls it measured tracked host contention (wall
    # 1,724 ms vs CPU 91 ms) rather than work. Its step 1 is "instrument
    # first": this line records, only for a slow apply, how many subscribers
    # the fan-out paid for and how wall time splits from process CPU, so the
    # next decision rests on production numbers instead of a synthetic bench.
    #
    # CONSTRAINTS: zero behaviour change and no extra copies -- the timing
    # wraps the existing loop and reads only names and counts off the update.
    # The under-threshold cost is the clock reads alone (perf_counter at start,
    # before and after the fan-out, plus one process-CPU read at start; ~1.1 us
    # total, see ``_process_cpu_s``). The line carries changed-field NAMES and
    # counts only, never values: changes hold conversation content. (lop's
    # own tool-output view may mask ``key=value``-shaped text such as this
    # line when an agent reads it; the product log file is written unmasked.)
    # Rate-limited per store so a stalled
    # host emitting a slow delta every tick yields one line per window with a
    # suppressed count, not a log flood. Class attributes rather than
    # ``__init__`` assignments so the first instance write shadows them and
    # construction is untouched.
    _SLOW_APPLY_THRESHOLD_S: Final[float] = 0.050
    _SLOW_APPLY_LOG_INTERVAL_S: Final[float] = 5.0
    _slow_apply_logged_at: float = float("-inf")
    _slow_apply_suppressed: int = 0

    def _fan_out(
        self,
        subscribers: list[Callable[[FrontendUpdate], None]],
        update: FrontendUpdate,
        started: float,
        cpu_started: float,
        site: str,
    ) -> None:
        """Deliver ``update`` to ``subscribers`` and log the apply if it was slow.

        ``started``/``cpu_started`` are the ``perf_counter``/``_process_cpu_s``
        readings taken when the caller's apply began, so "reducer" below is
        everything from there to the fan-out (reduce, freeze, install) and
        "fan-out" is the per-subscriber copy and callback loop.
        """
        fanout_started = time.perf_counter()
        # Share the freshly built update object across read-only subscribers
        # when frozen/single-subscriber instead of running deep model_copy per
        # listener on every streamed delta.
        count = len(subscribers)
        for idx, subscriber in enumerate(subscribers):
            if count == 1 or getattr(update.model_config, "get", lambda *_: False)("frozen"):
                subscriber(update)
            else:
                # Preserve isolation only if FrontendUpdate is mutable and has
                # multiple subscribers — currently subscribers are read-only,
                # so avoid copying the final subscriber at minimum.
                subscriber(update if idx == count - 1 else update.model_copy(deep=False))
        finished = time.perf_counter()
        if finished - started > self._SLOW_APPLY_THRESHOLD_S:
            self._log_slow_apply(
                update,
                site,
                len(subscribers),
                reducer_s=fanout_started - started,
                fanout_s=finished - fanout_started,
                cpu_s=_process_cpu_s() - cpu_started,
                now=finished,
            )

    def _log_slow_apply(
        self,
        update: FrontendUpdate,
        site: str,
        subscriber_count: int,
        *,
        reducer_s: float,
        fanout_s: float,
        cpu_s: float,
        now: float,
    ) -> None:
        if now - self._slow_apply_logged_at < self._SLOW_APPLY_LOG_INTERVAL_S:
            self._slow_apply_suppressed += 1
            return
        suppressed, self._slow_apply_suppressed = self._slow_apply_suppressed, 0
        self._slow_apply_logged_at = now
        # Developer diagnostic, English and i18n-exempt (AGENTS.md: log lines
        # are not user-visible copy). ``changes`` keys are logged only when they
        # are declared ``FrontendSessionState`` fields: ``apply_update`` takes
        # any key off the wire, so an undeclared one is counted
        # (``fields_other``), never named, keeping "names only" a local
        # guarantee rather than a trust in the leader (review R1-m1).
        # ``job_deltas`` is ``{"upserted": [rows], "removed": [ids],
        # "roster_size": n, "order": [ids]}``; the count is the job ROWS it
        # moves (upserted + removed), the roster-size dimension the reducer cost
        # scales with -- not its 1-4 dict keys (review R1-M1). Job ids are
        # counted, never listed.
        declared = FrontendSessionState.model_fields
        field_names = sorted(key for key in update.changes if key in declared)
        logger.warning(
            "frontend state: slow apply site=%s session=%s subscribers=%d "
            "fields=%s fields_other=%d job_deltas=%d appends=%d degraded=%s "
            "wall_ms=%.1f reducer_ms=%.1f fanout_ms=%.1f cpu_ms=%.1f suppressed=%d",
            site,
            self._state.session_id,
            subscriber_count,
            ",".join(field_names) or "-",
            len(update.changes) - len(field_names),
            len(update.job_deltas.get("upserted") or ())
            + len(update.job_deltas.get("removed") or ()),
            sum(len(rows) for rows in update.job_trajectory_appends.values()),
            update.degraded,
            (reducer_s + fanout_s) * 1000,
            reducer_s * 1000,
            fanout_s * 1000,
            cpu_s * 1000,
            suppressed,
        )

    def apply_update(self, update: FrontendUpdate) -> FrontendSessionState:
        """Apply ``update`` and return a whole caller-owned clone of the result.

        Pays the full ``state`` clone on every call; a per-delta caller on the
        event loop wants :meth:`apply_update_view` (see :class:`PublicStateView`
        for the measured cost).
        """
        self._apply_update(update)
        return self.state

    def apply_update_view(self, update: FrontendUpdate, *, publish: bool = True) -> PublicStateView:
        """Apply ``update`` and return the result cloned lazily, field by field.

        ``publish=False`` folds a delta into a pending full rollover. Only the
        fan-out is deferred: the same reducer and strict sequence check still
        run, and the caller still sees the updated view and any resync debt.
        """
        self._apply_update(update, publish=publish)
        return PublicStateView(self._state)

    def apply_update_for_publish(
        self, update: FrontendUpdate
    ) -> tuple[PublicStateView, "PendingFrontendPublish"]:
        """Apply ``update`` WITHOUT fanning out; return the view and the publish handle.

        THE SEPARABLE STEP an off-loop applier needs. Everything proportional to
        the payload — the reduce, the validation of moved rows and the freeze +
        install — runs on the calling thread, while the fan-out itself stays
        loop-affine and ordered: the caller invokes
        :meth:`PendingFrontendPublish.publish` on the store's loop thread, once
        per applied update, in install order. ``apply_update_view`` keeps the
        inline path unchanged (reduce and fan-out in one call).
        """
        pending = self._apply_update(update, publish=False)
        return PublicStateView(self._state), pending

    def _apply_update(
        self, update: FrontendUpdate, *, publish: bool = True
    ) -> "PendingFrontendPublish":
        """Apply one already-validated ordered delta from the runtime.

        A DEGRADED delta advances the sequence and touches nothing else. The
        runtime shed the body to keep the line under the socket limit, so the
        fields it carried are unknown here — not unchanged. Rebuilding the
        payload from an empty ``changes`` would be indistinguishable from a
        no-op delta and would leave the store quietly wrong, so the only honest
        local action is to keep what we have and let the sequence advance in
        step with the runtime's.

        The sequence MUST still advance: the runtime consumed that number, and
        refusing it here would desynchronise this store from the transport's
        gap check and refuse every later delta. Recovering the shed fields is
        the SUBSCRIBER's job — ``AttachedSession`` forces a fresh ``frontend_sync``
        off the same flag. An established stream still receives the degraded
        delta. During a deferred bind the facade sees the flag directly, so a
        missing body triggers the same resync without publishing ahead of the
        first full snapshot.
        """
        started, cpu_started = time.perf_counter(), _process_cpu_s()
        if update.epoch != self._state.epoch or update.sequence != self._state.sequence + 1:
            raise ValueError("frontend update is not the next state sequence")
        if update.degraded:
            # The window proof is a statement about THIS follower's objects, not
            # about them being COMPLETE, so a shed body does not make it wrong —
            # the local window is simply missing the rows that frame carried,
            # exactly as it was before this memo existed. The memo is dropped
            # anyway, because this arm ends in a resync that re-seats state from
            # a snapshot: one full re-freeze on a path that already pays a socket
            # round trip buys the certainty that no window survives a lineage the
            # follower has just declared untrustworthy.
            self._follower_windows.reset(self._state.epoch)
            # A shed body means the next full delta may describe rows this store
            # never saw, so nothing recorded before it may vouch for a row.
            self._follower_job_bodies = {}
            # Sequence-only install, and SHALLOW on purpose: the body was shed,
            # so what this publish carries is unknown rather than unchanged, and
            # the object it installs is the previous one with a new sequence
            # number. Only the assign needs the section.
            subscribers = self._install(
                self._state.model_copy(update={"sequence": update.sequence})
            )
            pending = PendingFrontendPublish(
                self, subscribers, update, started, cpu_started, "apply-degraded"
            )
            if publish:
                pending.publish()
            return pending
        # The roster is copied PER ROW below, and only for rows that changed: a
        # whole-``changes`` deep copy was ~2.5 ms of a 252-row delta on its own,
        # almost all of it rows the delta merely repeated.
        raw_changes = {key: value for key, value in update.changes.items() if key != "jobs"}
        receipts = raw_changes.get("usage_components")
        receipt_keys: list[bytes | None] = []
        receipt_plan: list[FrontendUsage | int] = []
        if type(receipts) is list and 0 < len(receipts) <= USAGE_COMPONENT_CAP:
            # A long-running session repeats up to 199 of 200 validated receipts
            # per tick, on the same event loop that accepts sends and opens. Reuse
            # only our own canonical rows, once each, even for duplicate receipts.
            prior_rows: dict[bytes, list[FrontendUsage]] = {}
            if self._receipt_window is self._state.usage_components:
                for fingerprint, component in zip(
                    self._receipt_keys, self._state.usage_components, strict=True
                ):
                    if fingerprint is not None:
                        prior_rows.setdefault(fingerprint, []).append(component)
            unseen: list[Any] = []
            for receipt in receipts:
                fingerprint = _receipt_key(receipt)
                receipt_keys.append(fingerprint)
                matches = prior_rows.get(fingerprint) if fingerprint is not None else None
                if matches:
                    receipt_plan.append(matches.pop())
                else:
                    receipt_plan.append(len(unseen))
                    unseen.append(receipt)
            raw_changes["usage_components"] = unseen
        changes = _detach_safe(raw_changes) if raw_changes else {}
        # A malformed field later in a jobs delta must not advance a plan's
        # watermark: validation either installs the entire update or nothing.
        todo_sequences = dict(self._todo_sequences)
        # The frozen window each job will carry, positionally aligned with the
        # ROSTER (``plan``), reused and rebuilt rows alike. Built here, installed
        # AFTER validation.
        windows: list[_FrozenSequence] = []
        #: Per roster position, either the canonical row kept by identity or the
        #: index of its body in ``rebuilt`` (the part pydantic validates).
        plan: list[JobState | int] = []
        #: The windows of the rows that go through validation, aligned with it.
        rebuilt_windows: list[_FrozenSequence] = []
        bodies: dict[str, dict[str, Any]] = {}
        # A per-ROW roster delta, as opposed to a full-roster replacement in
        # ``changes["jobs"]``. ``changes["jobs"]`` still WINS when both arrive:
        # a replacement is the more complete statement, and that is also the
        # form every older runtime sends, so the legacy path stays byte-for-byte
        # what it was.
        job_delta = bool(update.job_deltas) and "jobs" not in update.changes
        rebuilt: list[Any] = []
        if "jobs" in update.changes or job_delta:
            previous = {job.id: job for job in self._state.jobs}
            replacements = set(update.job_trajectory_replacements)
            if job_delta:
                upserts = [
                    row
                    for row in (update.job_deltas.get("upserted") or [])
                    if isinstance(row, Mapping)
                ]
                removed = {str(item) for item in (update.job_deltas.get("removed") or [])}
                by_id = {str(row.get("id", "")): row for row in upserts}
                sources: list[Any] = []
                for job in self._state.jobs:
                    if job.id in removed:
                        continue
                    row = by_id.pop(job.id, None)
                    if row is None and (
                        job.id in update.job_trajectory_appends
                        or job.id in replacements
                        or job.id in update.job_todo_updates
                    ):
                        # The reducer merges these three from OUTSIDE the row
                        # body, so a carried row would silently drop them. Give
                        # such a row its own last sent body and let the rebuild
                        # path apply them, rather than inventing a fourth path.
                        row = _job_summary(job)
                    sources.append(job if row is None else row)
                # New ids append in delta order, unless the sender had to say
                # otherwise: see ``mutate``'s order arm. A receiver that gets
                # ``order`` re-sequences below instead of guessing.
                sources.extend(by_id.values())
                order = update.job_deltas.get("order")
                if isinstance(order, list) and order:
                    indexed: dict[str, Any] = {}
                    for source in sources:
                        key = (
                            source.id if isinstance(source, JobState) else str(source.get("id", ""))
                        )
                        indexed[key] = source
                    sources = [
                        indexed.pop(str(job_id)) for job_id in order if str(job_id) in indexed
                    ] + list(indexed.values())
            else:
                sources = list(update.changes["jobs"])
            for received in sources:
                if isinstance(received, JobState):
                    # CARRIED BY IDENTITY, and that is the delta path's win: no
                    # deep copy, no pydantic pass, no window rebuild for a row
                    # the runtime did not mention. ``windows`` still gets this
                    # row's window because it is aligned with the ROSTER.
                    plan.append(received)
                    windows.append(cast(_FrozenSequence, received.trajectory))
                    continue
                job_id = str(received.get("id", "")) if isinstance(received, Mapping) else ""
                prior = previous.get(job_id)
                kept = self._reusable_job(job_id, prior, received, update)
                if kept is not None:
                    plan.append(kept)
                    windows.append(cast(_FrozenSequence, kept.trajectory))
                    bodies[job_id] = self._follower_job_bodies[job_id][0]
                    continue
                # The wire body is KEPT and the reducer works on a copy of it
                # (one deep copy per rebuilt row, not two): what the next delta
                # must be compared against is what the runtime sent, before the
                # window/todo merges below rewrite it.
                raw = cast(dict[str, Any], _detach_safe(received))
                if isinstance(raw, dict) and job_id:
                    bodies[job_id], raw = cast(dict[str, Any], received), raw
                # A runtime that says "this is a replacement" has told us the
                # window is not a suffix, so the memo is not consulted at all.
                window = None
                if job_id not in replacements:
                    proven = self._follower_windows.prove(job_id, prior, epoch=update.epoch)
                    if proven is not None:
                        window = _extend_retained_window(
                            proven, update.job_trajectory_appends.get(job_id, ())
                        )
                if window is None:
                    # The unproven path, unchanged: rebuild the window and freeze
                    # every one of its rows.
                    trajectory = (
                        []
                        if job_id in replacements
                        else list(prior.trajectory if prior is not None else [])
                    )
                    trajectory.extend(update.job_trajectory_appends.get(job_id, []))
                    # Defensive mirror of the runtime-side eviction: even a
                    # misbehaving runtime cannot grow a follower without bound.
                    if len(trajectory) > _TRAJECTORY_CAP:
                        del trajectory[: len(trajectory) - _TRAJECTORY_CAP]
                    window = _freeze_retained_rows(trajectory)
                # The reducer has always OVERWRITTEN any trajectory a caller put
                # in the payload with this reconstruction, so dropping it from the
                # validated body changes nothing a caller could observe — except
                # that pydantic no longer walks the retained window its result was
                # about to be discarded from.
                raw.pop("trajectory", None)
                # ``JobState``'s before-validator derives ``trajectory_length``
                # from the payload's own rows when — and only when — the caller
                # supplied no count. The payload no longer carries rows here, so
                # the same derivation is done from the window that will actually
                # be installed. Keyed on PRESENCE, like the validator: an
                # explicit-but-invalid count must still reach pydantic and be
                # refused rather than be quietly replaced by a local length.
                if "trajectory_length" not in raw:
                    raw["trajectory_length"] = len(window)
                raw["todos"] = _wire_value(prior.todos) if prior is not None else None
                if job_id in update.job_todo_updates and update.sequence > todo_sequences.get(
                    job_id, -1
                ):
                    raw["todos"] = update.job_todo_updates[job_id]
                    todo_sequences[job_id] = update.sequence
                windows.append(window)
                rebuilt_windows.append(window)
                plan.append(len(rebuilt))
                rebuilt.append(raw)
            # The VALIDATION input for both forms: the legacy path installs it
            # as the whole roster, the delta path validates these rows and then
            # overrides ``normalized["jobs"]`` with the merged plan below. It is
            # never installed as a replacement on the delta path.
            changes["jobs"] = rebuilt
            retained = {
                job.id if isinstance(job, JobState) else str(rebuilt[job]["id"]) for job in plan
            }
            todo_sequences = {key: seq for key, seq in todo_sequences.items() if key in retained}
            # A job that left the roster takes its window's entry with it, or the
            # memo would pin that job's rows for the life of the store.
            self._follower_windows.retain(retained)
        if not raw_changes and (windows or job_delta):
            # Jobs-only delta fast path: ``FrontendSessionState`` has no
            # model_validator touching ``jobs``, so validating only the rebuilt
            # ``JobState`` rows directly avoids instantiating ~60 unrelated
            # default fields on every single-row roster tick.
            validated_jobs = [JobState.model_validate(row) for row in rebuilt]
            normalized: dict[str, Any] = {
                "epoch": update.epoch,
                "sequence": update.sequence,
            }
        else:
            # Validate only the supplied fields, through the MODEL rather than a
            # bare TypeAdapter: its before-validators normalize Usage/ModelSpec,
            # and extra='allow' preserves fields introduced by a newer runtime.
            # Defaults fill this ephemeral model but are never installed. Dumping
            # the previous state here serialized every child's retained trajectory
            # for each scalar streaming edge, blocking the viewer's keyboard loop.
            patch = FrontendSessionState.model_validate(
                {
                    "session_id": self._state.session_id,
                    **changes,
                    "epoch": update.epoch,
                    "sequence": update.sequence,
                }
            )
            # Unknown wire names may collide with our properties or BaseModel
            # methods (e.g. model_dump). Attribute lookup would substitute the
            # property/method for the accepted JSON value and poison later exports.
            # Read validated storage instead; extras have their own owning mapping.
            normalized = {
                name: patch.__dict__[name]
                for name in patch.model_fields_set
                if name in FrontendSessionState.model_fields
            }
            normalized.update(patch.model_extra or {})
            if receipt_plan:
                normalized["usage_components"] = [
                    patch.usage_components[item] if isinstance(item, int) else item
                    for item in receipt_plan
                ]
            validated_jobs = list(patch.jobs)
        if windows or job_delta:
            # ``model_copy`` does not re-coerce (so the retained rows survive as
            # the objects they already were) and ``_freeze_value`` returns an
            # already-frozen window unchanged, which is what keeps the memo's
            # object and canonical state's object the same one.
            #
            # ``zip(strict=True)`` because the two lists are the same roster read
            # twice — ``rebuilt`` and the model validated from it — and a
            # misalignment would install one child's rows on another. Naming that
            # here is cheaper than trusting an ordering invariant to survive the
            # next edit to this method.
            validated = [
                _freeze_job(job.model_copy(update={"trajectory": window}))
                for job, window in zip(validated_jobs, rebuilt_windows, strict=True)
            ]
            normalized["jobs"] = tuple.__new__(
                _FrozenSequence,
                tuple(step if isinstance(step, JobState) else validated[step] for step in plan),
            )
        candidate = self._state.model_copy(update=normalized)
        # ``jobs_are_canonical`` is now true on the jobs path too: the windows
        # above are frozen and the shells around them are frozen here, so the
        # whole-roster re-freeze this flag used to force on every jobs delta is
        # the cost this change removes. The flag's remaining job is the OTHER
        # case — a delta that did not touch the roster, whose jobs are the ones
        # canonical state already holds.
        subscribers = self._install(_freeze_state_jobs(candidate, jobs_are_canonical=True))
        if "usage_components" in changes:
            self._receipt_keys = receipt_keys
            self._receipt_window = self._state.usage_components if receipt_keys else None
        # Record what canonical state now HOLDS, so the next delta can prove
        # those windows by identity. Done after the install rather than beside
        # the loop above: a delta that fails validation never reaches here, and a
        # memo describing a window no state holds is a stale entry waiting to be
        # refused. The unproven path records too — a rebuild produces a window
        # the next delta inherits.
        if windows:
            for job, window in zip(self._state.jobs, windows, strict=True):
                self._follower_windows.remember(job.id, window)
        if "jobs" in update.changes or job_delta:
            # Same place and same reason as the window memo: only a body whose
            # row canonical state now HOLDS is recorded, paired with that row.
            # A delta records the rows it rebuilt and KEEPS the record of every
            # row it carried, but only while that record still points at the
            # very object canonical state holds — an original row object that a
            # later full-roster frame replaces must not linger here and be
            # handed back as "unchanged" for a row that moved.
            recorded = self._follower_job_bodies
            if bodies or recorded:
                self._follower_job_bodies = {
                    job.id: ((bodies[job.id], job) if job.id in bodies else recorded[job.id])
                    for job in self._state.jobs
                    if job.id in bodies or (job.id in recorded and recorded[job.id][1] is job)
                }
        self._todo_sequences = todo_sequences
        pending = PendingFrontendPublish(self, subscribers, update, started, cpu_started, "apply")
        if publish:
            pending.publish()
        return pending

    def _reusable_job(
        self, job_id: str, prior: JobState | None, received: Any, update: FrontendUpdate
    ) -> JobState | None:
        """The canonical row to KEEP for ``received``, or ``None`` to rebuild it.

        WHY. A ``jobs`` delta carries the WHOLE roster, and a loaded parent sends
        one per roster tick: measured at 12 stepping lanes plus 240 settled
        children, every delta repeated 252 rows (~410 KB) while 1-12 of them had
        moved, and rebuilding all 252 -- deep copy, pydantic validation, freeze --
        cost the viewer ~11 ms p50 per delta on its UI loop. It also handed every
        downstream reader 252 new objects, so nothing further along could tell
        what had actually changed.

        THE PROOF. A row is kept only when all of these hold, and together they
        say the rebuild would produce a row equal to the one already installed:

        * the recorded body is paired with ``prior`` BY IDENTITY, so the row is
          the very one that body built -- not one a ``seed_job_*`` call, a
          snapshot install or a degraded-delta reset has since replaced (each of
          those drops or bypasses the record);
        * the body the runtime sent now EQUALS the body it sent then, so every
          field pydantic would validate is unchanged;
        * the delta names no trajectory append or replacement and no todo update
          for this job -- the three things the reducer merges in from OUTSIDE the
          body -- so the window and the plan the row carries are still current.

        Anything else rebuilds exactly as before, which is always correct and
        only slower.
        """
        if prior is None or not job_id or not isinstance(received, dict):
            return None
        if (
            job_id in update.job_trajectory_appends
            or job_id in update.job_trajectory_replacements
            or job_id in update.job_todo_updates
        ):
            return None
        recorded = self._follower_job_bodies.get(job_id)
        if recorded is None or recorded[1] is not prior:
            return None
        return prior if recorded[0] == received else None

    def seed_job_trajectory(self, job_id: str, rows: Sequence[dict[str, Any]]) -> bool:
        """Install rows a FOLLOWER fetched on demand for one child's page.

        The attach snapshot ships job rows with empty trajectories — a busy
        session's would exceed the socket's line limit — so the viewer pulls
        one child's window over ``job_trajectory`` and seeds it here.

        It goes into the canonical state rather than a cache beside it because
        ``apply_update`` extends each job's trajectory from the PREVIOUS
        canonical value: a second store would make the delta stream and the
        fetched window two accumulators of the same list, and the page would
        show whichever won. Seeding is deliberately NOT a sequence-bearing
        mutation — no delta is published and the sequence does not move, since
        this changes what this follower has locally, not what the runtime said.

        Returns False when the job is no longer on the roster (it settled and
        was swept while the fetch was in flight), so the caller can leave the
        page's "no longer on the ledger" state alone.
        """
        jobs = list(self._state.jobs)
        for index, job in enumerate(jobs):
            if job.id != job_id:
                continue
            jobs[index] = _freeze_job(
                job.model_copy(
                    update={"trajectory": list(rows), "trajectory_length": max(len(rows), 0)}
                )
            )
            # Silent (no delta, no sequence move): freeze only the seeded row
            # rather than walking the entire canonical roster, matching
            # ``seed_job_todos``.
            self._install(
                self._state.model_copy(update={"jobs": tuple.__new__(_FrozenSequence, tuple(jobs))})
            )
            return True
        return False

    def seed_job_todos(
        self,
        job_id: str,
        todos: list[dict[str, Any]] | None,
        *,
        epoch: str,
        sequence: int,
        session_id: str | None,
    ) -> bool:
        """Join an on-demand snapshot with deltas without rolling a plan back.

        The request reply and the ordered stream race in both directions. Keep a
        per-job watermark: a newer fetched snapshot also fences older deltas
        still queued on the wire, without consuming their global sequence.
        """
        if epoch != self._state.epoch or sequence < max(
            self._todo_seed_floor, self._todo_sequences.get(job_id, -1)
        ):
            return False
        jobs = list(self._state.jobs)
        for index, job in enumerate(jobs):
            if job.id != job_id or job.session_id != session_id:
                continue
            jobs[index] = _freeze_job(job.model_copy(update={"todos": todos}))
            # Silent replacement, as in ``seed_job_trajectory``, and shallow for
            # the same reason: the roster is already frozen and only this
            # follower's local copy of it moves.
            self._install(self._state.model_copy(update={"jobs": _FrozenSequence(jobs)}))
            self._todo_sequences[job_id] = sequence
            return True
        return False

    def mutate(self, **changes: Any) -> FrontendUpdate | None:
        started, cpu_started = time.perf_counter(), _process_cpu_s()
        normalized: dict[str, Any] = {}
        wire_changes: dict[str, Any] = {}
        trajectory_appends: dict[str, list[dict[str, Any]]] = {}
        trajectory_replacements: list[str] = []
        todo_updates: dict[str, list[dict[str, Any]] | None] = {}
        job_deltas: dict[str, Any] = {}
        prev_jobs_by_id: dict[str, JobState] | None = None
        for key, value in changes.items():
            if key == "jobs":
                prev_jobs = self._state.jobs
                if value is prev_jobs:
                    continue
                # Fast-path per-item identity before calling _freeze_job so
                # unchanged frozen JobState instances pay zero copy/validation,
                # and track ``jobs_changed`` inline so we avoid a redundant
                # second full-roster ``_jobs_equal`` pass afterward.
                prev_len = len(prev_jobs)
                prev_by_id: dict[str, JobState] | None = None
                candidate_jobs: list[JobState] = []
                jobs_changed = False
                for idx, item in enumerate(value):
                    if idx < prev_len and item is prev_jobs[idx]:
                        candidate_jobs.append(item)
                        continue
                    if isinstance(item, JobState):
                        if prev_by_id is None:
                            prev_by_id = {job.id: job for job in prev_jobs}
                        prior = prev_by_id.get(item.id)
                        if prior is item:
                            candidate_jobs.append(item)
                            if idx >= prev_len or prev_jobs[idx] is not item:
                                jobs_changed = True
                            continue
                        frozen_item = item if _is_frozen_job(item) else _freeze_job(item)
                        if prior is not None and prior == frozen_item:
                            candidate_jobs.append(prior)
                            if idx >= prev_len or prev_jobs[idx] is not prior:
                                jobs_changed = True
                            continue
                        candidate_jobs.append(frozen_item)
                        jobs_changed = True
                    else:
                        frozen_item = _freeze_job(JobState.model_validate(item))
                        if prev_by_id is None:
                            prev_by_id = {job.id: job for job in prev_jobs}
                        prior = prev_by_id.get(frozen_item.id)
                        if prior is not None and prior == frozen_item:
                            candidate_jobs.append(prior)
                            if idx >= prev_len or prev_jobs[idx] is not prior:
                                jobs_changed = True
                            continue
                        candidate_jobs.append(frozen_item)
                        jobs_changed = True
                if not jobs_changed and len(candidate_jobs) == prev_len:
                    continue
                frozen_seq = tuple.__new__(_FrozenSequence, tuple(candidate_jobs))
                normalized[key] = frozen_seq
                wire_changes[key] = frozen_seq
                prev_jobs_by_id = prev_by_id
                continue
            current_attr = getattr(self._state, key)
            if key != "attention" and _field_unchanged_fast(value, current_attr):
                continue
            candidate = _json_value(value)
            if key == "attention":
                # ``_validate_state_field`` and ``model_copy`` below never run the
                # model's attention validator, so the attach projection is applied
                # HERE — before the equality check, so a change confined to the
                # omitted keys is no change at all, and before ``wire_changes``,
                # so the update frame matches the installed state (R3-1).
                candidate = attach_frame_attention(candidate)
            # Serialize only fields the caller proposes changing. Dumping the
            # complete state here cloned every retained trajectory even for a
            # one-bit streaming update, turning unrelated UI reads into stalls.
            current_value = _json_value(current_attr)
            if current_value != candidate:
                normalized[key] = _validate_state_field(key, candidate)
                wire_changes[key] = candidate
        if "jobs" in wire_changes:
            previous = (
                prev_jobs_by_id
                if prev_jobs_by_id is not None
                else {job.id: job for job in self._state.jobs}
            )
            # The ROSTER size, not the number of changed rows: ``text_share`` is
            # the same value the attach snapshot divides by, and keeping the
            # divisor identical is what makes a child's live preview byte-for-byte
            # the one its seed showed. A delta whose rows are FEWER than the
            # roster therefore spends at most what the snapshot spends.
            roster_size = len(wire_changes["jobs"])
            summaries = []
            seen: set[str] = set()
            for job in wire_changes["jobs"]:
                job_id = job.id
                seen.add(job_id)
                prior = previous.get(job_id)
                # Canonicalization above already mapped every equal row back to
                # ``prior`` by identity, so a pointer check avoids a 3rd full
                # ``JobState.__eq__`` walk per row.
                if prior is job:
                    # NOTHING ABOUT THIS ROW MOVED. Skipping it is the whole
                    # point of ``job_deltas``: a 185-row roster that ships every
                    # row on every 50 ms tick measured 383,608 bytes for a
                    # one-row change. The expensive per-row work below (the
                    # trajectory prefix test, the deepcopy of appended rows, the
                    # summary serialisation) is paid for changed rows only.
                    continue
                trajectory = job.trajectory
                if prior is None or prior.todos != job.todos:
                    todo_updates[job_id] = job_todos_wire_value(job.todos)
                old = prior.trajectory if prior is not None else ()
                old_len = len(old)
                # THREE arms, in order of cost, and the middle one is what keeps
                # a long-running child cheap. See `_capped_overlap_tail` for the
                # algebra and the refusals. Fast-path elementwise identity first
                # so reused frozen rows avoid slicing and value-comparing 500
                # event dicts on every append.
                appended: Sequence[Any] | None = None
                if len(trajectory) >= old_len and (
                    all(old[i] is trajectory[i] for i in range(old_len))
                    or trajectory[:old_len] == old
                ):
                    appended = trajectory[old_len:]
                else:
                    # The window rotated past its cap (or was rebuilt). Recover
                    # the appended tail when the rotation is provable, so a full
                    # window costs one row per frame rather than all 500; only a
                    # genuinely unprovable difference pays a replacement.
                    appended = _capped_overlap_tail(old, trajectory)
                if appended is None:
                    # The runtime's list rotated past its cap (or was rebuilt):
                    # a suffix no longer exists, so ship a replacement once
                    # rather than the whole list disguised as appends forever.
                    appended = trajectory
                    trajectory_replacements.append(job_id)
                if appended:
                    # Unlike the job snapshot, this delta does not pass through
                    # JobState's serializer. Pydantic validates the outer event
                    # dict but leaves its Any-valued args/message/result frozen;
                    # JSON then turns their tuple-backed mappings into arrays of
                    # pairs. The viewer loses tool details until a fresh history
                    # fetch. Thaw at this wire boundary, just as snapshots do.
                    trajectory_appends[job_id] = [_wire_value(event) for event in appended]
                summaries.append(_job_summary(job, fold_usage=True))
            # Every roster bound (launch prompts, receipt fold, free text,
            # launch ids, derivable facts) runs on these rows only — a delta
            # re-serializes job rows by its own route, and a bound placed only at
            # the snapshot boundary holds for the first frame and leaks on every
            # one after it. The measurements that made each one load-bearing are
            # on ``bound_delta_rows_in_place`` and the functions it calls.
            bound_delta_rows_in_place(summaries, roster_size=roster_size)
            # PER-ROW, not a replacement. ``changes["jobs"]`` stays reserved for
            # the snapshot/seed path, where a replacement is exactly right and an
            # old follower only understands that form. The roster ORDER is
            # derived by the receiver's id-keyed merge whenever it can be, and
            # spelled out only on the ticks where it cannot (see below).
            candidate_order = [job.id for job in wire_changes["jobs"]]
            del wire_changes["jobs"]
            job_deltas["upserted"] = summaries
            # The ROSTER SIZE the rows were bounded against, as a scalar. A
            # consumer that re-bounds the rows (the desktop bridge does, for a
            # renderer that may be several versions behind) needs the same
            # divisor the producer used — and deriving it by rebuilding the
            # whole snapshot per tick is the very cost this delta exists to
            # remove. One int, so it is not worth a second frame shape.
            job_deltas["roster_size"] = roster_size
            removed = [job_id for job_id in previous if job_id not in seen]
            if removed:
                job_deltas["removed"] = removed
            # ORDER IS SENT ONLY WHEN THE MERGE CANNOT DERIVE IT. A delta's
            # natural merge order is "rows I already hold, unchanged, then new
            # ids in arrival order", which is the roster order for every tick
            # except one that re-adds a job in a position other than the end —
            # a returning child, a moved row. Sending the id list on every tick
            # would cost ~7 bytes per roster row (1.3 KB at 185 rows) for a fact
            # the receiver can usually derive; sending it only on divergence
            # keeps the common frame at changed-rows cost and still makes the
            # follower's order exact when it cannot.
            expected_order = [job_id for job_id in previous if job_id in seen] + [
                job_id for job_id in candidate_order if job_id not in previous
            ]
            if candidate_order != expected_order:
                job_deltas["order"] = candidate_order
        if "peer_cycle_display" in wire_changes:
            # A live delta bypasses the attach serializer. Bound its independent
            # wire copy too; normalized store/archive proof stays complete.
            _bound_peer_cycle_display_in_place(wire_changes)
        if "spend_channels" in wire_changes:
            # The object rides every refresh's DELTA as well (the band's own
            # publish path), so the cap runs on this route too — a bound placed
            # only at the snapshot boundary holds for the first frame and leaks
            # on every one after it, the rule this file records for the job
            # fields.
            _cap_spend_channel_rows_in_place(wire_changes["spend_channels"])
        if "asks" in wire_changes:
            # THE DELTA ROUTE IS BOUNDED TOO. ``_bound_asks_in_place`` runs on the
            # attach SNAPSHOT, and the queue's own change path drives the DELTA
            # (``Session.publish_ask_state`` -> ``mutate``) — so a bound placed
            # only at the snapshot boundary would hold for the first frame and
            # leak on every one after it, which is exactly what this file records
            # for the job fields. Same function, both routes.
            kept, dropped = bound_ask_rows(wire_changes["asks"])
            # ``None`` rather than ``[]`` when nothing survives: absence is what a
            # frame that cannot carry the list says, and the client's model reads
            # both as "no ask list on this frame" (see ``FrontendSessionState.asks``).
            # The TALLY is left alone by design (the WIRE FIX): when it rides in
            # ``wire_changes`` it survives the rows' yield, because it is the
            # live-engine signal — only the last-resort yield drops it.
            wire_changes["asks"] = kept or None
            wire_changes["asks_truncated"] = True if dropped else None
            # ``normalized`` keeps the VALIDATED candidate (the whole fold) and
            # only the WIRE copy is clipped — the jobs rule, and the reason is
            # concrete: storing the clipped dicts here would put plain dicts in a
            # ``list[PendingAskState]`` field (pydantic warns on every serialize)
            # and would make the next identical mutation look like a change
            # against the fuller list it would then re-emit.
        if "pending_gates" in wire_changes and isinstance(wire_changes["pending_gates"], list):
            # Apply the same count + tail text bound on live deltas as on attach
            # snapshots, while keeping the full validated list in ``normalized``.
            # Preserve truncation when a follower or relay re-publishes a
            # pre-bounded slice alongside ``pending_gates_total > len(kept)`` or
            # ``pending_gates_truncated=True``.
            kept_gates, dropped_gates = bound_pending_gate_rows(wire_changes["pending_gates"])
            total_gates = (
                normalized["pending_gates_total"]
                if "pending_gates_total" in normalized
                else self._state.pending_gates_total
            )
            state_truncated = (
                normalized["pending_gates_truncated"]
                if "pending_gates_truncated" in normalized
                else self._state.pending_gates_truncated
            )
            truncated_gates = _pending_gates_is_truncated(
                kept_count=len(kept_gates),
                dropped=dropped_gates,
                total=total_gates,
                already_truncated=state_truncated,
            )
            wire_changes["pending_gates"] = kept_gates
            wire_changes["pending_gates_truncated"] = True if truncated_gates else None
        if not normalized:
            return None
        # Unchanged fields are immutable snapshot components and can be shared.
        # Every job in ``normalized["jobs"]`` is already frozen inside a
        # ``_FrozenSequence`` above, and scalar mutations reuse the canonical
        # ``_FrozenSequence`` from ``current``, so ``jobs_are_canonical=True``
        # always avoids a redundant O(N) roster re-freeze + second model_copy.
        current = self._state
        frozen = _freeze_state_jobs(
            current.model_copy(update={**normalized, "sequence": current.sequence + 1}),
            jobs_are_canonical=True,
        )
        subscribers = self._install(frozen)
        update = FrontendUpdate(
            epoch=frozen.epoch,
            sequence=frozen.sequence,
            changes=wire_changes,
            job_deltas=job_deltas,
            job_trajectory_appends=trajectory_appends,
            job_trajectory_replacements=trajectory_replacements,
            job_todo_updates=todo_updates,
        )
        self._fan_out(subscribers, update, started, cpu_started, "mutate")
        return update

    def subscribe(self, callback: Callable[[FrontendUpdate], None]) -> FrontendSubscription:
        """Register a callback and capture the sequence it starts from.

        Registration and the captured sequence happen in ONE critical section
        of ``_publish_lock``, which is the atomic boundary: no update can fit
        between the sequence a joiner captures and its becoming visible to
        publishers. The caller-owned clone is built OUTSIDE that section — it is
        milliseconds of work, and a publisher must never wait on it.
        """
        return self._join(callback)

    def subscribe_threadsafe(
        self, callback: Callable[[FrontendUpdate], None]
    ) -> FrontendSubscription:
        """``subscribe`` from a thread that is NOT the session's own loop.

        WHY THIS EXISTS. ``ServingSessionHandle.subscribe_frontend`` marshals to
        the loop that owns the session, and that is what makes a control attach
        wait on the owner's own turn: a session inside a synchronous step holds
        the loop, so the viewer's bind is parked for the length of the step
        (measured: 15.0 s, then ``RuntimeUnresponsiveError``). Only a PUBLISHER
        has to be on that loop; a subscriber can be admitted from anywhere,
        which is exactly what ``_publish_lock`` makes true.

        The snapshot returned is the state as of this instant and every published
        update after it, each exactly once and in order — the callback and the
        captured reference were admitted together, so this joiner is in the
        publisher's list XOR after the sequence it captured, never both.

        Same admit path as ``subscribe``; the two cannot disagree about what a
        joiner sees.
        """
        return self._join(callback)

    def subscribe_internal_threadsafe(
        self, callback: Callable[[FrontendUpdate], None]
    ) -> FrontendSubscription:
        """``subscribe_threadsafe`` for the harness's OWN observer.

        Same admit path and the same publications, but the joiner is not a
        VIEWER: ``has_subscribers`` stays False while it is the only one, so an
        unattended runtime does not start doing viewer-only work (the turn-end
        checkpoint write). Used by the phone display fold, which must keep
        observing publications without making a headless session look attended.
        """
        return self._join(callback, internal=True)

    def subscribe_updates(
        self, callback: Callable[[FrontendUpdate], None], *, internal: bool = False
    ) -> Callable[[], None]:
        """``subscribe`` for a caller that never reads the joining snapshot.

        Returns only the unsubscribe. The desktop bridge subscribes to relay
        UPDATES and paints its first frame from its own off-loop snapshot
        (``DesktopSessionBridge.snapshot``), so the caller-owned clone ``_join``
        builds for ``sync`` was thrown away -- ~0.28 s on the serving loop for
        a 2,000-job roster on every cold open (PR #4012, QA round 1, Q1).
        Same admit step under ``_publish_lock``, so delivery is unchanged: every
        update installed after registration, exactly once, in order. Internal
        observers, like the phone's projection fold, are not counted as viewers.
        """
        _state_ref, unsubscribe = self._register(callback, internal=internal)
        return unsubscribe

    def _join(
        self, callback: Callable[[FrontendUpdate], None], *, internal: bool = False
    ) -> FrontendSubscription:
        state_ref, unsubscribe = self._register(callback, internal=internal)
        state = self._public_state(state_ref)
        sync = FrontendSync(
            epoch=state.epoch,
            sequence=state.sequence,
            snapshot=state,
            live_cursor=state.history_cursor,
        )
        return FrontendSubscription(sync=sync, unsubscribe=unsubscribe)

    def _register(
        self, callback: Callable[[FrontendUpdate], None], *, internal: bool
    ) -> tuple[FrontendSessionState, Callable[[], None]]:
        """The atomic admit: append ``callback`` and take the state reference together."""
        with self._publish_lock:
            self._subscribers.append(callback)
            if internal:
                self._internal_subscribers.add(callback)
            state_ref = self._state

        def unsubscribe() -> None:
            with self._publish_lock:
                try:
                    self._subscribers.remove(callback)
                except ValueError:
                    pass
                else:
                    if internal:
                        self._internal_subscribers.discard(callback)

        return state_ref, unsubscribe

    @classmethod
    def from_session(cls, session: Any) -> "FrontendStateStore":
        store = cls(cls._restored_state(session))
        store.refresh_from_session(session, initial=True)
        return store

    @classmethod
    def from_checkpoint(cls, session: Any) -> "FrontendStateStore":
        """Headless construction: durable restore only, no live source scan.

        A headless host (scheduler, owned session, exec CLI) must stay cheap —
        ``refresh_from_session`` walks jobs/todos/MCP and imports the TUI
        registry — but its turn-end checkpoint is unconditional, so the store
        MUST begin from the richest durable state or a single headless turn
        would persist a bare checkpoint over the TUI's spend/duration/title.

        The restored ``spend_channels`` is REBUILT from the session's journal
        fold rather than trusted from the checkpoint. The checkpoint is written
        at turn end, so anything that landed after it — the common shape being
        a quote→settled upgrade observed between turns — is in the journal and
        the fold but NOT in the checkpointed object; publishing the stale copy
        made a headless resume disagree with the live owner by exactly that
        delta (QA round 1, Q1: checkpoint 63000, fold 71000). The fold is
        already materialised on the session at construction, so this is one
        pure re-derivation, not a disk read. A pre-feature checkpoint has no
        object at all, and this lands the fold's object (``tracked=false``,
        partial) where ``None`` used to sit.
        """
        state = cls._restored_state(session)
        # A fork can already have a local ledger but only an inherited status
        # row (e.g. restart before checkpointing, or a legacy rebuild). A
        # compaction may have removed the last receipt's eligibility as well.
        spend = getattr(session, "spend", None)
        if (
            state.cumulative_parent_cost is None
            and getattr(session, "_spend_recorded", False)
            and isinstance(spend, SessionSpend)
            and (spend.has_money or spend.unknown_money)
        ):
            state = state.model_copy(
                update={
                    "cumulative_parent_cost": spend.published_usd(),
                    "cost_knowledge": spend.knowledge(),
                }
            )
        ledger = {
            "subagent_cost": state.subagent_cost,
            "subagent_cost_knowledge": state.subagent_cost_knowledge,
            "subagent_basis_micro": state.subagent_basis_micro,
            "subagent_funding_micro": state.subagent_funding_micro,
        }
        payload = _spend_channels_payload(
            session, ledger, state.child_costs, getattr(session, "spend", None)
        )
        if payload is not None:
            state = state.model_copy(update={"spend_channels": payload})
        # OCCUPANCY IS RECONCILED HERE FOR THE SAME REASON THE MONEY ABOVE IS.
        # The checkpoint is written at a turn end, and a headless host between
        # turns is exactly the case it lags: the runtime keeps serving (and the
        # pane keeps painting) receipts that the journal has not yet taken, so
        # restoring the row's ``context_tokens`` verbatim starts the runtime on a
        # reading the conversation has already passed. The desktop host's adopt
        # edge re-materializes the pair before it serves a frame
        # (``runtime/serving.py``), but every other headless host constructs the
        # store HERE, and the first frame it publishes must not disagree with
        # the journal's own newest receipt. ``_replayed_context_change`` is the
        # one rule both replay sites already share: an equal or absent receipt
        # moves nothing (a settled post-compaction estimate stands), a different
        # one is a newer call and wins.
        restore = getattr(session, "restored_usage", None)
        usage = restore() if callable(restore) else None
        if isinstance(usage, Usage):
            # THE PAIR MOVES TOGETHER, AND ONLY WHEN THE RECEIPT CARRIES A
            # READING. ``refresh_restored_usage`` is the sibling seam and it
            # republishes ``last_usage`` beside the occupancy: an advanced
            # ``context_tokens`` beside the checkpoint's older receipt would
            # state one reading two ways, and the next replay compares those two
            # fields against each other (review round 1, R1-1).
            #
            # The receipt is replaced ONLY in that case. A wire that reported
            # input/output and no context number says nothing about occupancy,
            # so the shared rule's answer is ``{}`` — and installing its receipt
            # anyway would blank the pair AND disarm the equal-receipt guard: the
            # next replay would see a different receipt and revert a settled
            # post-compaction estimate (review round 2, R2-1).
            #
            # AND ONLY WHEN THE CHECKPOINT HAS A PAIR TO MOVE. A row written
            # before the pair existed restores ``last_usage: None`` and the
            # serving host RE-MATERIALIZES it at adopt (``refresh_frontend_usage``,
            # pinned by ``test_serving``'s "restored checkpoint must lack the
            # pair"); installing one here would take that seam's job and change
            # the first-frame contract other hosts assert. The numerator still
            # advances — it is the count the conversation actually has.
            changes = _replayed_context_change(state, usage.context_tokens)
            if changes and state.last_usage is not None:
                # Through the wire form and back, as every other writer of this
                # field does: ``model_copy`` does not validate, so the receipt
                # has to be a ``FrontendUsage`` rather than the dump itself
                # (``_seed_cold_usage``'s own comment).
                changes["last_usage"] = FrontendUsage.model_validate(
                    _usage_with_decode_window(usage)
                )
            state = state.model_copy(update=changes)
        return cls(state)

    @staticmethod
    def _restored_state(session: Any) -> FrontendSessionState:
        transcript = getattr(session, "_transcript", None)
        checkpoint = (
            transcript.latest_custom(FRONTEND_CHECKPOINT_CUSTOM_TYPE) if transcript else None
        )
        restored = None
        if isinstance(checkpoint, dict):
            raw = checkpoint.get("state")
            try:
                restored = (
                    FrontendSessionState.model_validate(raw) if isinstance(raw, dict) else None
                )
            except Exception:
                restored = None
        epoch = uuid.uuid4().hex
        session_id = str(session.session_id)
        # The one rule ``refresh_from_session`` uses for the live state, so the
        # FIRST frame a runtime publishes and every frame after it agree.
        session_cwd = str(getattr(session, "cwd", "") or getattr(session, "_cwd", "") or "")
        state = restored or FrontendSessionState(session_id=session_id, epoch=epoch)
        reset = not owns_total(checkpoint, session_id, getattr(transcript, "spend_boundary", None))
        inherited = getattr(session, "_inherited_usage", None)
        # No status checkpoint is required to inherit a real occupancy reading.
        # Apply it before clearing the old receipt so equal readings still
        # respect a settled post-compaction estimate.
        occupancy = (
            _replayed_context_change(state, inherited.context_tokens)
            if isinstance(inherited, Usage)
            else {}
        )
        # A new runtime epoch invalidates stale wire updates while preserving the
        # durable checkpoint identity used to reconcile takeover without addition.
        #
        # The receipt cap is applied to the RESTORED value, not just to fresh
        # accumulation: every transcript written before the cap carries the full
        # uncapped list (958 KB in the largest observed row), so a runtime that
        # resumed one would emit an oversized attach frame and re-persist the fat
        # list forever despite the cap above. Capping on the way in is what makes
        # an existing session heal on its first resume rather than staying broken.
        return state.model_copy(
            update={
                "epoch": epoch,
                "sequence": 0,
                # WHERE THIS RUNTIME WORKS IS NOT THE CHECKPOINT'S TO DECIDE.
                # ``cwd`` describes the runtime that WROTE the row, and a
                # session's directory can move after that row was written
                # (``/move``, and the desktop's move route): a successor that
                # restored the old value published a ``frontend.cwd`` naming
                # the directory the session had LEFT, while its own tools, its
                # system prompt and its skills all used the new one (QA on the
                # desktop move: the receipt and the marker said one thing and
                # the stream said another). The owner's own directory is
                # authoritative for this, resolved exactly as
                # ``refresh_from_session`` resolves it, and the checkpoint's
                # value stays the fallback for a host that exposes neither
                # attribute.
                "cwd": session_cwd or state.cwd,
                # A busy owner's off-loop bind serves this snapshot before
                # refresh_from_session can run. Viewers treat every owner
                # snapshot as live, so restore only THIS owner's MCP round
                # here. Cold viewers read the checkpoint itself as history.
                "mcp_startup": _json_value(getattr(session, "mcp_startup", None)),
                "usage_components": _capped_components(state.usage_components),
                # The checkpoint describes a previous runtime, not a scheduler
                # to restart. Keep its progress visible without claiming an
                # iteration still runs (or replaying a possibly costly turn).
                "loop": (
                    {
                        **state.loop,
                        "status": "interrupted",
                        "reason": "Owner restarted; iterations were not replayed",
                    }
                    if state.loop and state.loop.get("status") in {"running", "judging"}
                    else state.loop
                ),
                **_inherited_identity_fixups(state, session_id, reset_usage=reset),
                # WHAT THIS RUNTIME RUNS IS NOT THE CHECKPOINT'S TO DECIDE
                # either, and this pair is the field the rule above was still
                # missing: the row names the model the previous runtime ran, and
                # the owner's own spec is the one its requests use. The
                # comparison slot is the row's EFFECTIVE model, not its
                # selected one: that is the model the row's ``context_tokens``
                # were measured on, so gating on ``selected_model`` dropped a
                # still-serving model's reading whenever a fallback had been in
                # force when the row was written (QA round 2, Q3).
                **_live_model_updates(session, state.effective_model or state.selected_model),
                **occupancy,
            }
        )

    def refresh_from_session(self, session: Any, *, initial: bool = False) -> FrontendSessionState:
        current = self._state
        if initial:
            # A full rescan is the one refresh whose job rows may be REBUILT
            # rather than appended -- a restored roster, a resumed child -- so it
            # starts from no memo at all. Cleared BEFORE the rows are read below,
            # or the payload it installs could be built from a reused window.
            self._trajectory_windows.clear()
            self._released_rows.clear()
            self._live_rows.clear()
            self._comms_node_rows.clear()
        selected = getattr(session, "model", None)
        effective = getattr(session, "effective_model", None) or selected
        last_usage = None
        restore = getattr(session, "restored_usage", None)
        if callable(restore):
            try:
                last_usage = restore()
            except Exception:
                last_usage = None
        jobs = self._jobs(
            session,
            self._retained_windows(),
            self._released_memo(),
            self._live_memo(),
            self._comms_node_memo(),
        )
        child_costs: dict[str, float] = dict(current.child_costs)
        for job in jobs:
            _carry_child_cost(child_costs, job, default_model_label=_label(selected))
        parent_cost = current.cumulative_parent_cost
        knowledge = current.cost_knowledge
        # The record is the durable money and it is newer than the checkpoint's
        # turn-end copy, so it wins when it exists at all. A pre-ledger session
        # has no record, so its best legacy figure is SEEDED into the accumulator
        # here and read back from it below -- which is what keeps the total
        # continuous when the first live call lands (the per-call branch adds to
        # the same number instead of replacing it).
        self._seed_legacy_spend(session, last_usage if isinstance(last_usage, Usage) else None)
        spend = self._spend_of(session)
        if spend is not None and (spend.has_money or spend.unknown_money):
            # The MONEY decides, not the call counts (QA round 2, Q3), and it is
            # ``published_usd`` that says whether the record holds a figure we can
            # state at all: ``None`` reaches the band as ``$—`` instead of the
            # ``0.0`` this gate used to publish for an unpriceable sum, which the
            # band's zero policy then dropped (Q1's in-process half). A record
            # holding a turn-end remainder has ``calls == 0`` and real money.
            parent_cost = spend.published_usd()
            knowledge = spend.knowledge()
        elif parent_cost is None and last_usage is not None:
            cost = turn_cost(_label(effective), last_usage)
            if cost is not None:
                parent_cost = cost
                knowledge = CostKnowledge.FLOOR
        title_state = getattr(session, "conversation_name_state", None)
        title = str(getattr(session, "conversation_name", "") or "")
        todos = _todo_state(str(getattr(session, "session_id", current.session_id)))
        wakes = _wake_state(getattr(session, "wake_scheduler", None))
        monitors = _monitor_state(getattr(session, "monitor_scheduler", None))
        mcp_servers = _mcp_state(
            getattr(session, "mcp_manager", None), getattr(session, "mcp_startup", None)
        )
        mcp_startup = _json_value(getattr(session, "mcp_startup", None))
        queued = []
        try:
            for message in session.queued_steering():
                content = list(getattr(message, "content", ()) or ())
                text = str(getattr(message, "text", "") or "")
                if not text:
                    # Not everything on the steering queue is a plain user
                    # Message: a busy-path wake and a busy-path peer steer
                    # queue their CustomMessage, which carries no ``text``
                    # property or ``content`` blocks — only ``details``.
                    # Without this a follower saw those entries as
                    # ``{"text": ""}`` and a renderer would paint a blank
                    # queued row. ``body`` is the raw human-facing text a
                    # peer row keeps for the UIs, preferred over ``text``
                    # (the model-facing provenance envelope); a wake only has
                    # ``text``, which IS its human-facing message.
                    details = getattr(message, "details", None)
                    if isinstance(details, dict):
                        text = str(details.get("body") or details.get("text") or "")
                queued.append(
                    {
                        "id": str(getattr(message, "id", "") or ""),
                        "text": text,
                        "image_count": sum(
                            1 for block in content if block.__class__.__name__ == "ImageContent"
                        ),
                        "status": "queued",
                    }
                )
        except Exception:
            pass
        history_cursor = None
        transcript = getattr(session, "_transcript", None)
        if transcript is not None:
            try:
                from local_operator.session.transcript import resident_entries

                # Only the newest id is read: never a full-history re-read.
                entries = resident_entries(transcript)
                history_cursor = entries[-1].id if entries else None
            except Exception:
                pass
        # `/context` remains an on-demand operation. Computing its schema
        # breakdown on every unrelated mutation would serialize the unbounded
        # tool inventory on the session loop.
        context_breakdown = current.context_breakdown
        # A compaction creates a newer occupancy estimate than the last provider
        # receipt while that receipt remains authoritative for billing. Generic
        # source refreshes run after `agent_end`; replaying the unchanged receipt
        # there caused every frontend to paint `tokens_after` and then rebound to
        # the pre-pass level. Only a genuinely newer receipt may supersede it --
        # and "newer" is decidable BECAUSE the session's own reading advances
        # with the receipts the store folds (see ``Session._emit``). The rule and
        # its measured cases live in ``_replayed_context_change``, shared with
        # the spend republish path so the two cannot drift.
        receipt_context = getattr(last_usage, "context_tokens", None) if last_usage else None
        # Computed ONCE here because two consumers need the same fresh figures:
        # the state's ``subagent_cost*`` fields below, and the channel payload's
        # children section. Two calls could not disagree (it is a pure read of
        # the manager's ledger), but one call is what keeps them provably the
        # same number.
        ledger = _ledger_cost(session)
        from local_operator.saver.command import published_saver_on

        changes = dict(
            # Canonical because a follower cannot inspect the owner's session or
            # its credentials; the badge otherwise goes stale after a routed slash.
            # The REQUEST answer, not the setting (review round 2, M2-1): after a
            # zero-balance read the choice still says on while the turn refuses to
            # splice, and a field named "on" must not describe a state the next
            # request contradicts.
            saver_on=published_saver_on(session),
            # NO tri-state here: the badge and `/saver status` read the published
            # ON, which is the request answer. A second field carrying the raw
            # setting had no reader and spent ~36 B of the 1 MiB attach frame,
            # which is at zero slack by test — a later surface that needs the
            # choice can add it back deliberately, with its own budget.
            attention=dict(getattr(session, "_attention", {}) or {}),
            cwd=str(getattr(session, "cwd", "") or getattr(session, "_cwd", "") or os.getcwd()),
            # A BLANK TITLE NEVER OVERWRITES A SET ONE (review round 1, F1). The
            # title belongs to the conversation, and the store is usually the only
            # holder of it: a headless runtime whose own title lookup came up
            # empty reported "" and the next reader lost the title a TUI had set
            # (the N1 fixture, and QA-Q4's probe of a closing row over a row whose
            # ``state.checkpoint_id`` was null). A title the user CLEARS is a
            # different event and carries ``user_set``, so it still lands.
            conversation_title=title
            or (
                ""
                if getattr(title_state, "user_set", False)
                else (current.conversation_title or "")
            ),
            conversation_title_user_set=bool(getattr(title_state, "user_set", False)),
            conversation_title_forked=bool(getattr(session, "wears_inherited_title", False)),
            goal=str(getattr(session, "goal", "") or ""),
            # The migration default for a restored pre-lifecycle goal lives in
            # `_fold_goal_status` (the `getattr(..., default)` shape here is the
            # same reduced-facade convention `conversation_title_forked`
            # documents above: an embedded SDK or a test double has no record).
            goal_status=_fold_goal_status(session),
            goal_edit_revision=(
                getattr(session, "goal_token", None) or None
                if _fold_goal_status(session) == "active"
                and callable(getattr(session, "edit_goal", None))
                else None
            ),
            goal_control_revision=(
                getattr(session, "goal_control_revision", None)
                if callable(getattr(session, "edit_goal", None))
                else None
            ),
            goal_judge=getattr(session, "goal_judge", None),
            goal_history=getattr(session, "goal_history", []),
            active_agent=str(getattr(session, "active_agent", "") or ""),
            active_team=str(getattr(session, "active_team_name", "") or ""),
            # The rule, applied HERE rather than left to the client (issue
            # #2014). A reduced facade (an embedded SDK or a test double) has
            # no ``effective_identity``; the empty dict is the documented
            # "host predates the field" value, not a claim that nobody speaks.
            effective_identity=dict(getattr(session, "effective_identity", None) or {}),
            selected_model=(
                selected.model_dump(mode="json") if isinstance(selected, ModelSpec) else selected
            ),
            effective_model=(
                effective.model_dump(mode="json") if isinstance(effective, ModelSpec) else effective
            ),
            # The DIFFERENCE between those two, stated once and in words.
            # Both specs are already on the state, so this is not a second
            # source of truth: it is the answer to "is the level the user
            # chose the level now serving", which a client could only derive
            # by knowing that ``reasoning_effort != reasoning_default_effort``
            # is this codebase's test for a CHOICE (see ``_carried_effort``).
            # That knowledge belongs here, not in three renderers.
            effort_displacement=effort_displacement(
                selected, effective, getattr(session, "chosen_effort", None)
            ),
            # A fallback delta must not carry the former primary's accusation.
            # The owner access publisher will replace it with the serving claim.
            model_access=(
                current.model_access
                if current.model_access is None
                or current.model_access.provider == getattr(effective, "provider", None)
                else None
            ),
            # THROUGH THE HELPER, and this site is the one that made the whole
            # channel look broken (review round 2): ``refresh_from_session`` runs
            # from ``observe_event`` at the END of both the message and the turn,
            # i.e. AFTER the two branches that set the window, so a plain dump here
            # OVERWRITES the materialised pair with a payload that cannot carry a
            # private attribute — measured: after MessageEndEvent and after
            # AgentEndEvent, ``last_usage.decode_us`` was absent while the ledger
            # held the call's window. The no-op rule keeps it safe for an unstamped
            # usage (``decode_window_of`` answers None).
            last_usage=(
                _usage_with_decode_window(last_usage)
                if isinstance(last_usage, Usage)
                else last_usage
            ),
            **_replayed_context_change(current, receipt_context),
            context_window=(
                getattr(effective, "context_window", None) if effective is not None else None
            ),
            context_breakdown=context_breakdown,
            cumulative_parent_cost=parent_cost,
            child_costs=child_costs,
            **ledger,
            cost_knowledge=knowledge,
            # The published channel object is rebuilt from the SESSION's fold
            # and the fresh children figures, in one place, so every surface
            # reading this state sees one total. ``None`` for a host with no
            # fold keeps the legacy shape an old surface renders today.
            spend_channels=_spend_channels_payload(session, ledger, child_costs, spend),
            streaming=bool(getattr(session, "is_streaming", False)),
            # The generation the turn EVENTS carry, not the raw per-run counter:
            # a post-compaction continuation re-enters ``_run_turn`` and bumps
            # ``_generation`` while staying the same turn, and a snapshot that
            # said N+1 while that turn's ``agent_end`` said N made every viewer
            # guard comparing the two drop the turn's own end (review R7-M1). A
            # host without the attribute keeps the raw counter it always had.
            generation=int(
                getattr(session, "_turn_generation", None)
                or getattr(session, "_generation", current.generation)
                or 0
            ),
            last_turn_outcome=_last_turn_outcome_from(session, current.last_turn_outcome),
            last_turn_cut_off=_last_turn_cut_off_from(session, current.last_turn_cut_off),
            activity_started_at=(
                current.activity_started_at
                if bool(getattr(session, "is_streaming", False))
                else None
            ),
            # The live-batch anchor is carried on the same gate as the turn's
            # own start instant, and for the same reason: both answer "how long
            # has the work in flight been going", and neither means anything
            # once the turn is over. See ``_fold_live_tool_starts``.
            live_tool_started_at=(
                current.live_tool_started_at
                if bool(getattr(session, "is_streaming", False))
                else {}
            ),
            # The working line's phase and its zero ride the same gate. A
            # non-streaming session has no phase, and leaving a stale one in
            # place would let a frontend that has just settled match it and
            # count from a zero belonging to a turn that is over.
            activity_phase=(
                current.activity_phase if bool(getattr(session, "is_streaming", False)) else ""
            ),
            activity_phase_started_at=(
                current.activity_phase_started_at
                if bool(getattr(session, "is_streaming", False))
                else None
            ),
            queued_steering=queued,
            jobs=jobs,
            todos=todos,
            wakes=wakes,
            monitors=monitors,
            mcp_servers=mcp_servers,
            mcp_startup=mcp_startup,
            history_cursor=history_cursor,
            history_generation=int(getattr(transcript, "_history_generation", 0)),
            attachment_root=str(getattr(transcript, "directory", "") or "") or None,
            slash_capabilities=_slash_capabilities(),
        )
        # The ask fold rides every source refresh as well as the queue's own
        # change path (``Session.publish_ask_state``): a runtime that BOOTED with
        # asks already on its log publishes them on its first snapshot, which is
        # what makes an ask survive a restart on the wire (design §2.2).
        ask_rows, ask_open = ask_wire(session)
        changes["asks"] = ask_rows
        changes["asks_open"] = ask_open
        if not bool(getattr(session, "is_streaming", False)) and current.live_events:
            # The in-flight seed is cleared by the same rule its three
            # neighbours above are gated on: its whole contract is "a
            # frontend that joins MID-TURN", so a session with no turn in
            # flight must publish NO seed.
            #
            # A stale one is not cosmetic. The fold that clears it lives on the
            # event path, which is gated in turn (``Session._emit``), so a
            # runtime with no UI and no attached client could carry an ENDED
            # turn's ``tool_execution_end`` rows in its state indefinitely —
            # and every later snapshot handed them to a viewer opening a
            # conversation that had settled hours earlier, which folded them
            # after its own durable history page and painted old tool rows
            # BELOW the final assistant message (local-operator-ui#215 is the
            # renderer's half of that report; this is the half that stops
            # SERVING a seed for a turn that is over).
            #
            # Spelled as a conditional INSERT rather than as another
            # ``x if streaming else y`` entry beside its neighbours ON PURPOSE:
            # the field is the one in this dict that can hold megabytes (up to
            # ``LIVE_EVENT_END_ROWS_MAX`` settled calls, each with a whole tool
            # result), and ``mutate`` decides "changed" by deep-copying both
            # sides through ``_json_value``. Keeping the current value in
            # ``changes`` would put that copy on EVERY boundary refresh of a
            # live turn to conclude what omission already states — the same
            # clone the ``_emit`` history-generation read above exists to
            # avoid. ``current.live_events`` being empty needs no delta either.
            #
            # Read from the SESSION, not from the store's own ``streaming``:
            # ``is_streaming`` is the flag the turn itself ends on.
            changes["live_events"] = []
        if initial:
            payload = current.model_dump()
            payload.update(changes)
            self._install(_freeze_state_jobs(FrontendSessionState.model_validate(payload)))
            self._trajectory_windows.adopt_from(self._state.jobs)
            self._released_rows.adopt_from(self._state.jobs)
            self._live_rows.adopt_from(self._state.jobs)
            self._comms_node_rows.adopt_from(self._state.jobs)
        else:
            self.mutate(**changes)
            self._trajectory_windows.adopt_from(self._state.jobs)
            self._released_rows.adopt_from(self._state.jobs)
            self._live_rows.adopt_from(self._state.jobs)
            self._comms_node_rows.adopt_from(self._state.jobs)
        return self.state

    def _spend_of(self, session: Any) -> SessionSpend:
        """The session's spend accumulator, or one owned by this store.

        The fallback exists for hosts that expose no session accumulator (a
        reduced facade or a test double). It is the SAME value object, so the
        money still has exactly one arithmetic site; only its owner differs.
        """
        spend = getattr(session, "spend", None)
        if isinstance(spend, SessionSpend):
            return spend
        if self._local_spend is None:
            self._local_spend = SessionSpend()
        return self._local_spend

    def _accrue_call(self, session: Any, usage: Usage, paint_cost: float | None) -> SessionSpend:
        """Count ONE provider call and hand its price off the loop.

        Called from both per-call accrual sites (the event stream and detached
        leaf calls) so a call is billed once whichever path saw it. The paint
        cost is the optimistic figure the band paints this tick; the session's
        off-loop pricer converges it to the full resolver's answer, which is the
        only one that can price the models the paint resolver cannot (§2.4).
        """
        spend = self._spend_of(session)
        identity_of = getattr(session, "spend_identity", None)
        identity = (
            cast("IdentityFn", identity_of)(usage)
            if callable(identity_of)
            else serving_identity(usage, getattr(session, "effective_model", None))
        )
        # A store whose state already carries a cost (a restored checkpoint, or
        # a host holding one outside the accumulator) must not lose it the
        # moment the first live call lands: seed the accumulator from it first,
        # so the addition below builds on that number rather than replacing it.
        #
        # ``usage=None`` deliberately: THIS call's receipt is not legacy state,
        # and letting the seed price it would bill the call twice.
        self._seed_legacy_spend(session, None)
        micro = int(round(paint_cost * 1_000_000)) if paint_cost is not None else None
        # The call's billing basis (PR-3): the SAME decision the analytics
        # record takes, from the SAME raw usage stamps AND the same unstamped
        # fallback (the effective model), so the wire's basis array and the
        # ledger's basis column cannot disagree about one call.
        basis = _usage_billing_basis(usage, getattr(session, "effective_model", None))
        # ``cast`` rather than a bare call: these are duck-typed members on a
        # session facade (a reduced host may not have them at all), so pyright
        # sees ``object`` where the runtime contract is the call signature
        # below. The ``callable`` guard IS the runtime contract.
        funding = getattr(usage, "funding", None)
        accrue = getattr(session, "accrue_spend", None)
        if callable(accrue):
            index = int(
                cast("AccrueSpendFn", accrue)(micro, identity, basis=basis, funding=funding)
            )
        else:
            index = spend.accrue(micro, identity, basis=basis, funding=funding)
        schedule = getattr(session, "schedule_spend_price", None)
        if callable(schedule) and not usage_prices_known(usage):
            # A provider receipt is already the exact bill; nothing to converge.
            self._turn_spend_calls.add(index)
            cast("ScheduleSpendFn", schedule)(index, usage, identity)
        return spend

    def note_spend_correction(self, session: Any, index: int, delta_micro: int) -> None:
        """Move the turn's already-accrued figure with a call's re-price.

        The turn-end remainder is ``max(0, aggregate_price - accrued_this_turn)``
        and ``accrued_this_turn`` is fed by the PAINT prices, so a correction
        that moved the durable accumulator without moving that counter made the
        remainder re-bill the whole correction: paint $1.00, corrected $2.00,
        aggregate $2.00 persisted **$3.00** and published as EXACT (review
        R1-1). The two numbers exist for different reasons — one is money, the
        other is "what the turn's aggregate price has already been charged" — so
        they are moved together rather than merged.

        Scoped to the turn by ``index``. For a call the current turn did not
        accrue (the correction outlived its turn), the delta is clamped against
        the CLOSED turn's snapshot instead: the remainder made that turn's
        aggregate a floor (``accrued + remainder == max(accrued, aggregate)``),
        so the re-price may only move the total as far as it lifts the turn above
        that floor. Without this the persisted total depended on WHEN the
        correction landed — paint $2.00, re-priced $1.00, aggregate $2.00 gave
        $2.00 mid-turn and $1.00 after the turn closed (review R2-2). Both
        orderings now take the same branch of the same formula, and a correction
        that raises the true cost above the aggregate still counts in full.
        """
        if not delta_micro:
            return
        if index in self._turn_spend_calls:
            state = self._state
            accrued_now = state.current_turn_accrued_cost + delta_micro / 1_000_000.0
            self.mutate(current_turn_accrued_cost=accrued_now)
            return
        accrued = self._closed_turn_accrued_micro
        aggregate = self._closed_turn_agg_micro
        if accrued is None or aggregate is None:
            # No turn has closed here, so there is no floor to clamp against and
            # the authoritative re-price stands on its own.
            return
        applied = max(accrued + delta_micro, aggregate) - max(accrued, aggregate)
        self._closed_turn_accrued_micro = accrued + delta_micro
        # ``Session.correct_spend`` has already moved the accumulator by the full
        # delta; this undoes the part the closed turn's floor absorbs. Negative
        # adjustments are legal: the clamp can also hold a DOWNWARD re-price back.
        if applied != delta_micro:
            self._spend_remainder(session, (applied - delta_micro) / 1_000_000.0)

    def _spend_remainder(self, session: Any, remainder: float) -> SessionSpend:
        """Apply a turn-end remainder to the accumulator, if it is worth one."""
        self._seed_legacy_spend(session, None)
        spend = self._spend_of(session)
        delta = int(round(remainder * 1_000_000))
        adjust = getattr(session, "adjust_spend", None)
        if callable(adjust):
            adjust(delta)
        else:
            spend.adjust(delta)
        return spend

    def _seed_legacy_spend(self, session: Any, usage: Any) -> SessionSpend | None:
        """Start a pre-record session's accumulator from its best legacy figure.

        The best available source, in order: the store's own restored cost (a
        checkpoint's whole accumulator, 7.7% of the real store), then the one
        restored receipt priced on its own serving identity. Both are FACTS
        about money this session spent; neither is this accumulator's own sum,
        which is why the seed carries ``≥``.

        Returns ``None`` for a host with no session accumulator (a reduced
        facade), which then keeps the plain float path it always had.
        """
        spend = self._spend_of(session)
        # "Already has state" is a NONZERO TOTAL as well as a call count: a
        # turn-end remainder can put money in the accumulator with no per-call
        # accrual (an AgentEndEvent whose calls were never seen individually),
        # and seeding over it would bill the turn twice.
        if spend.calls or spend.micro:
            return spend
        legacy = self._state.cumulative_parent_cost
        knowledge = self._state.cost_knowledge
        if not legacy and isinstance(usage, Usage):
            cost = turn_cost(_label(getattr(session, "effective_model", None)), usage)
            if cost:
                legacy = cost
                knowledge = CostKnowledge.FLOOR
        if not legacy:
            return None
        identity_of = getattr(session, "spend_identity", None)
        identity = (
            cast("IdentityFn", identity_of)(usage)
            if callable(identity_of)
            else serving_identity(usage, getattr(session, "effective_model", None))
        )
        micro = int(round(float(legacy) * 1_000_000))
        seed = getattr(session, "seed_spend_floor", None)
        if callable(seed):
            return cast("SeedSpendFn", seed)(
                micro, identity, floor=knowledge is not CostKnowledge.EXACT
            )
        # No session accumulator at all (a reduced facade or a test double): the
        # store's own accumulator still has to continue from the state it was
        # handed, or the first live call would replace that money instead of
        # adding to it. Same value object, one arithmetic site.
        spend.accrue(micro, identity)
        spend.floor = knowledge is not CostKnowledge.EXACT
        return spend

    def refresh_restored_usage(self, session: Any) -> FrontendUpdate | None:
        """Publish the restored point-in-time reading and the durable spend.

        The spend comes from the RECORD — the accumulator the session recalled
        in O(1) — and only falls back to a seated legacy figure when the session
        has no accumulator to speak for it (a pre-ledger session). That fallback
        is today's behaviour, kept exactly: a session with no record must not
        silently lose its ``≥``, and it must not lose the money either.

        The channel object is republished HERE too (see ``_channels_change``):
        this is the adopt seam AND the off-loop re-price's landing point, and a
        published total that lags the fold by a settled delta is the surface
        disagreement the whole feature removes (review round 1, M1).
        """
        restore = getattr(session, "restored_usage", None)
        usage = restore() if callable(restore) else None
        if not isinstance(usage, Usage):
            # Still republish the channels: a session with no restored usage
            # can hold channel money, and adopt is the only seam it is
            # guaranteed to pass (QA round 1, Q1).
            change = self._channels_change(session)
            # Spend survives a compaction even when its context seed does not.
            spend = self._spend_of(session)
            if getattr(session, "_spend_recorded", False) and (
                spend.has_money or spend.unknown_money
            ):
                change.update(
                    cumulative_parent_cost=spend.published_usd(), cost_knowledge=spend.knowledge()
                )
            return self.mutate(**change) if change else None
        state = self._state
        changes: dict[str, Any] = {
            "last_usage": _usage_with_decode_window(usage),
            # Occupancy goes through the shared replay rule -- NOT a bare
            # assignment: this path republishes on spend corrections and on
            # session adopt, and the pre-compaction receipt it replayed here
            # used to overwrite a settled post-pass estimate (and, on a wire
            # with no context number, blank the reading outright).
            **_replayed_context_change(state, usage.context_tokens),
        }
        self._seed_legacy_spend(session, usage)
        spend = self._spend_of(session)
        if spend is not None:
            # The RECORD speaks for the money, not its call counts (QA round 2,
            # Q3): ``published_usd`` is the one derivation the cold seed, this
            # path and the band all read, and it answers ``None`` for a record
            # holding money we cannot state — which is what makes the band's
            # ``$—`` branch reachable here instead of an unreachable zero.
            changes["cumulative_parent_cost"] = spend.published_usd()
            changes["cost_knowledge"] = spend.knowledge()
        changes.update(self._channels_change(session))
        return self.mutate(**changes)

    def _channels_change(
        self,
        session: Any,
        *,
        ledger: Mapping[str, Any] | None = None,
        child_costs: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        """``{"spend_channels": payload}`` for a refresh's change set, or ``{}``.

        EVERY writer that moves money must merge this. The published object is
        what the band and the panels render, so a writer that updates the
        cumulative figure or the children ledger WITHOUT republishing the
        channels object leaves the surfaces disagreeing by exactly that delta —
        the defect this project exists to remove (review round 1, M1: the
        re-price, the aside accrual and the 50 ms child refresh each moved money
        the published total never saw). ``{}`` when this host publishes no
        ledger, in which case the field keeps whatever it had.

        ``ledger``/``child_costs`` are the caller's FRESH reads when it has
        them; the state's current values are the fallback, so a writer that
        does not rescan jobs still republishes against the best figures known.
        """
        state = self._state
        if ledger is None:
            ledger = {
                "subagent_cost": state.subagent_cost,
                "subagent_cost_knowledge": state.subagent_cost_knowledge,
                "subagent_basis_micro": state.subagent_basis_micro,
                "subagent_funding_micro": state.subagent_funding_micro,
            }
        if child_costs is None:
            child_costs = state.child_costs
        payload = _spend_channels_payload(session, ledger, child_costs, self._spend_of(session))
        return {"spend_channels": payload} if payload is not None else {}

    def refresh_spend_channels(self, session: Any) -> FrontendUpdate | None:
        """Publish the session's channel ledger, ALONE and cheaply.

        The ingest seam's publish step (``Session.record_channel_spend``): a
        channel record arrives several times a turn at most, and the full
        :meth:`refresh_from_session` re-reads the job roster and the transcript
        cursor — far more than a search or an image needs to reach the band.
        This rebuilds exactly the one object from the session's fold plus the
        children figures the state already holds.

        ``None`` (no update) when the host has no fold: nothing to publish is
        not the same as publishing a zero, and the field keeps whatever it had.
        """
        ledger = _ledger_cost(session)
        state = self._state
        payload = _spend_channels_payload(
            session,
            (
                ledger
                if ledger
                else {
                    "subagent_cost": state.subagent_cost,
                    "subagent_cost_knowledge": state.subagent_cost_knowledge,
                    "subagent_basis_micro": state.subagent_basis_micro,
                    "subagent_funding_micro": state.subagent_funding_micro,
                }
            ),
            state.child_costs,
            self._spend_of(session),
        )
        if payload is None:
            return None
        return self.mutate(spend_channels=payload)

    def accrue_usage(self, session: Any, usage: Usage) -> FrontendUpdate | None:
        """Accrue a provider call outside the ordinary agent event stream.

        The session's OWN reading advances with the store's here — the two are
        compared against each other by the reconciliation refreshes
        (``restored_usage()`` vs ``state.last_usage``), and a session left
        holding an older receipt hands the next replay a reading it then
        installs (agent review round 1, R1-1: an aside's accrual was the one
        writer that could still resurrect a pre-compaction count). Guarded like
        the store's other session reads, so a test double without the method
        still accrues.
        """
        adopt = getattr(session, "_adopt_off_record_usage", None)
        if callable(adopt):
            adopt(usage)
        state = self._state
        cost = turn_cost(_label(getattr(session, "effective_model", None)), usage)
        changes: dict[str, Any] = {
            "last_usage": _usage_with_decode_window(usage),
            "context_tokens": usage.context_tokens or usage.input_tokens or state.context_tokens,
            "context_is_estimate": False,
        }
        if cost is not None or has_reported_tokens(usage):
            spend = self._accrue_call(session, usage, cost)
            changes.update(
                # Off-record calls must publish the SAME nullable reading as
                # refresh/restoration: raw zero hides an entirely unpriceable
                # receipt. The shared predicate also retains cache-only and
                # stamped all-zero receipts without inventing spend for an
                # unused host. Known zero and mixed lower bounds stay numeric.
                cumulative_parent_cost=spend.published_usd(),
                cost_knowledge=spend.knowledge(),
                usage_components=_capped_components(
                    list(state.usage_components) + list(usage.cost_components or [usage])
                ),
            )
        # Inference money moved: republish the channels object beside it, or the
        # band (which reads the published total) never sees the accrual
        # (review round 1, M1).
        changes.update(self._channels_change(session))
        return self.mutate(**changes)

    def refresh_observed_monitors(self, scheduler: Any) -> FrontendUpdate | None:
        """Advance quiet check status only when a frontend is consuming it.

        A later viewer takes a fresh session snapshot on attach; internal
        transport observers alone do not justify projecting or serializing
        every quiet check. For attached viewers, use the regular sequence
        and field revision rather than silently editing the snapshot.
        """
        if not self.has_subscribers:
            return None
        return self.mutate(monitors=_monitor_state(scheduler))

    def refresh_jobs(self, session: Any) -> FrontendUpdate | None:
        """Publish the job roster without rescanning unrelated session state.

        Canonical lineage (parent/child identity) is folded in HERE rather than
        in ``refresh_from_session``: the comms lookup is per-job, and the
        per-event refresh runs on the session loop for every streaming edge —
        folding there stalled concurrent children by over a second. The jobs
        roster is republished on a 50 ms coalesce, so lineage lands on the same
        cadence the page that needs it already refreshes on, at a fraction of
        the cost.
        """
        jobs = self._jobs(
            session,
            self._retained_windows(),
            self._released_memo(),
            self._live_memo(),
            self._comms_node_memo(),
        )
        current_child_costs = self._state.child_costs
        child_costs: dict[str, float] | None = None
        selected = getattr(session, "model", None)
        default_label = _label(selected)
        for job in jobs:
            existing = (
                child_costs.get(job.id)
                if child_costs is not None
                else current_child_costs.get(job.id)
            )
            stored = _carry_child_cost_value(existing, job, default_model_label=default_label)
            if stored is not None and stored != existing:
                if child_costs is None:
                    child_costs = dict(current_child_costs)
                child_costs[job.id] = stored
        effective_child_costs = current_child_costs if child_costs is None else child_costs
        ledger = _ledger_cost(session)
        changes: dict[str, Any] = {"jobs": jobs, **ledger}
        if child_costs is not None:
            changes["child_costs"] = child_costs
        # Live child spend moves the published total on this same cadence;
        # without this the band reads a stale object until the next turn
        # event while the ledger itself has already moved (review M1). Omit
        # when unchanged so ``mutate`` never deep-dumps ``spend_channels`` on
        # steady-state ticks.
        channels_change = self._channels_change(
            session, ledger=ledger, child_costs=effective_child_costs
        )
        if channels_change:
            candidate_channels = channels_change["spend_channels"]
            if (
                type(candidate_channels) is not type(self._state.spend_channels)
                or candidate_channels != self._state.spend_channels
            ):
                changes["spend_channels"] = candidate_channels
        update = self.mutate(**changes)
        # After the reducer has decided, so the memos hand back the object the
        # state actually holds -- see :meth:`_TrajectoryWindows.adopt_from`.
        self._trajectory_windows.adopt_from(self._state.jobs)
        self._released_rows.adopt_from(self._state.jobs)
        self._live_rows.adopt_from(self._state.jobs)
        self._comms_node_rows.adopt_from(self._state.jobs)
        return update

    def refresh_model_selection(self, session: Any) -> FrontendUpdate | None:
        """Publish ONLY the fields a model or effort switch moves.

        WHY NOT ``refresh_from_session``. A switch changes the selected spec,
        the serving spec, the chosen level and the window, and nothing else.
        The full refresh rebuilds every job row, re-reads todos, wakes,
        monitors, asks and the spend ledger as well, which on a long manager
        costs time proportional to its roster: measured with
        ``scripts/bench_model_switch.py`` (a 1,000-child roster),
        ``refresh_from_session`` took 19 ms p50 / 133 ms max per call on the
        session loop, and a genuine switch paid it twice (once directly, once
        through the tier-tool rebuild). This one reads a constant number of
        session fields; the ``mutate`` still fans its diff out to every
        subscriber, which is O(fields changed), not O(roster).

        The fields and their derivations are exactly the ones
        :meth:`refresh_from_session` writes for them, so the two cannot
        disagree; keep them in step if one changes.
        """
        current = self._state
        selected = getattr(session, "model", None)
        effective = getattr(session, "effective_model", None) or selected
        return self.mutate(
            selected_model=(
                selected.model_dump(mode="json") if isinstance(selected, ModelSpec) else selected
            ),
            effective_model=(
                effective.model_dump(mode="json") if isinstance(effective, ModelSpec) else effective
            ),
            effort_displacement=effort_displacement(
                selected, effective, getattr(session, "chosen_effort", None)
            ),
            # Same guard as the full refresh: a claim about a provider that is
            # no longer serving is withdrawn until the owner republishes it.
            model_access=(
                current.model_access
                if current.model_access is None
                or current.model_access.provider == getattr(effective, "provider", None)
                else None
            ),
            context_window=(
                getattr(effective, "context_window", None) if effective is not None else None
            ),
        )

    def refresh_model_access(self, access: "FrontendModelAccess | None") -> FrontendUpdate | None:
        """Publish whether the session's selected model can run on this host.

        Owner-side, and called by the same edges that republish the model
        catalogue (adoption, a login, a model switch) rather than by
        ``refresh_from_session``: that method runs on every streaming edge of
        the session loop, and reading a credential store there would put a
        SQLite read on that path for a field that changes on credential
        timescales. The caller owns the credential knowledge
        (``ProviderController.usable_providers``); this is only the wire.
        """
        # Dumped to the wire shape rather than stored as the model, matching
        # ``refresh_model_catalogue``'s rows: this store is JSON in and JSON
        # out, and a store holding a live pydantic instance would share a
        # mutable object through ``read_field``.
        value = access.model_dump(mode="json") if access is not None else None
        return self.mutate(model_access=value)

    def refresh_model_catalogue(self, entries: Iterable[Any]) -> FrontendUpdate | None:
        """Publish the runtime's offerable model rows as canonical state.

        The catalogue answers one question — which models may this SESSION
        switch to — and only the runtime's provider controller knows it (the
        runtime's credentials, its aggregators, its registry). Kept out of
        ``refresh_from_session`` because that runs on the session loop for
        every streaming edge; the catalogue changes on credential/registry
        timescales, so the TUI publishes it on adoption and after login-style
        mutations instead.
        """
        rows: list[dict[str, Any]] = []
        for entry in entries:
            rows.append(
                {
                    "provider": str(getattr(entry, "provider", "") or ""),
                    "model_id": str(getattr(entry, "model_id", "") or ""),
                    "label": str(getattr(entry, "label", "") or ""),
                    "context_window": int(getattr(entry, "context_window", 0) or 0),
                    "default_context_window": getattr(entry, "default_context_window", None),
                    "max_context_window": getattr(entry, "max_context_window", None),
                    "input_price": float(getattr(entry, "input_price", 0.0) or 0.0),
                    "output_price": float(getattr(entry, "output_price", 0.0) or 0.0),
                    "connected": bool(getattr(entry, "connected", False)),
                    "aggregated": bool(getattr(entry, "aggregated", False)),
                    # Carried so the round-trip stays faithful to
                    # ``CatalogueEntry`` rather than silently defaulting a
                    # field the reader knows about. ``getattr`` with a default
                    # for the same reason every key above uses one: this takes
                    # ``Any``, and a duck-typed entry from an embedding host
                    # need not have the attribute.
                    "routed": bool(getattr(entry, "routed", False)),
                    # Optional native facts must survive canonical adoption too;
                    # otherwise desktop live rows are rich while a session's
                    # own first-frame/completion projection drops the details.
                    **{
                        field: getattr(entry, field, None)
                        for field in (
                            "max_output_tokens",
                            "supports_tools",
                            "supports_images",
                            "supports_audio_input",
                            "reasoning",
                            "reasoning_efforts",
                            "reasoning_default_effort",
                            "family",
                            "release_date",
                            "modalities",
                            "variants",
                        )
                        if getattr(entry, field, None) is not None
                    },
                    # The row's time-of-use schedule, carried for the same reason
                    # as ``routed`` above and left out of the original round trip
                    # by oversight (review round 1, MINOR 1): without it an
                    # attached session rendered a tariffed row at its stored PEAK
                    # price with no window tag while the owner's own picker showed
                    # the rate in force — the two-surface disagreement the shared
                    # renderer exists to prevent. Absent from an owner running an
                    # older build, which reads back as ``None``: "this row's
                    # prices do not vary by time of day", which is exactly what an
                    # older build knew.
                    "time_of_use": getattr(entry, "time_of_use", None),
                }
            )
        return self.mutate(model_catalogue=rows)

    def _fold_live_tool_starts(self, event: AgentEvent[Any]) -> dict[str, Any]:
        """Track the start epoch of every call executing RIGHT NOW.

        The map a mid-turn joiner seeds a live row's clock from. The producer
        stamped the instant on its own ``tool_execution_start`` (see
        ``ToolExecutionStartEvent.started_at_epoch``); this keeps those stamps
        keyed by call so the row and the band can share one anchor, and drops
        them the moment the call ends so nothing about a finished call is
        offered as a start.

        Two deliberate omissions, both of which keep this from becoming an
        invention:

        * a ``tool_execution_start`` carrying NO epoch still contributes an
          entry — with ``None``. The tempting default for its VALUE is the
          fold's own ``now``, and that is precisely the fabricated zero this
          whole path exists to refuse: for an attached viewer it is its arrival
          instant dressed as the call's start, and it would print a plausible
          wrong age where the widget's blank column currently tells the truth.
          ``None`` records the fact the event does carry — the call STARTED —
          without inventing the instant, so a replay can tell a clockless
          running call from one that never started at all.
        * the map is cleared at BOTH ends of the turn (``agent_start`` and
          ``agent_end``) rather than left to the individual ends. A turn that
          dies without emitting every ``tool_execution_end`` is exactly the
          case that leaves a stale entry, and a stale entry is worse than none:
          a later turn's row would seed from it.
        """
        state = self._state
        if isinstance(event, (AgentStartEvent, AgentEndEvent)):
            return {"live_tool_started_at": {}} if state.live_tool_started_at else {}
        if isinstance(event, ToolExecutionStartEvent):
            epoch = getattr(event, "started_at_epoch", None)
            live = dict(state.live_tool_started_at)
            live[event.tool_call_id] = float(epoch) if isinstance(epoch, (int, float)) else None
            return {"live_tool_started_at": live}
        if isinstance(event, ToolExecutionEndEvent):
            if event.tool_call_id not in state.live_tool_started_at:
                return {}
            live = dict(state.live_tool_started_at)
            del live[event.tool_call_id]
            return {"live_tool_started_at": live}
        return {}

    def _fold_activity_phase(self, event: AgentEvent[Any], now: float) -> dict[str, Any]:
        """Fold the PHASE the working line is in, and when that phase began.

        The band's clock is keyed to the phase, not to the label — a batch
        shedding a call, a tool name arriving in fragments and an intent being
        revised all change the label without the agent having changed what it
        is doing — and the phase's zero used to exist only inside whichever
        widget happened to be constructed. A frontend that joins mid-turn was
        therefore always at zero: the operator's report names the thinking
        indicator restarting alongside the tool row, and a per-call stamp
        cannot answer that one because there is no call behind it.

        The rule is the phone projection's (``mobile/projection.py``
        ``_derive_activity``) for the PHASES it names, because both surfaces
        draw the same row and a second rule would be a second answer. It is
        deliberately narrow: a phase RESTARTS the zero only when it begins a
        kind of work, never when it merely relabels one — the composed batch
        is the case that shows the difference, since it announces a call per
        fragment and all of them belong to one dictation.

        It is one rule in two PLACES, not one shared implementation, and the
        ``tool_execution_end`` arm below is where they part: the fold restarts
        only when the batch has no siblings left (D9 — a narrowed label must
        not report a shed sibling's age), while the phone projection restarts
        unconditionally. The divergence is deliberate and is the TUI's D9
        reading; it is recorded here rather than left for someone to find by
        diffing the two files, and a change to either side has to be checked
        against the other.

        The ``running`` phase is folded so the end rule can tell a batch that
        still has siblings from one that has just lost its last call. Its
        clock does NOT come from here: a running batch is measured from the
        OLDEST live card's own start, which is finer than any phase edge and is
        what keeps a narrowed label from reporting a shed sibling's age.

        Any mismatch between this phase and the one the app derives is handled
        at the reader (``OperatorApp._current_activity``), which withholds the
        clock rather than passing a zero that does not belong: a facade with no
        fold, a legacy producer and a compaction fallback all stay blank
        instead of inventing an age.
        """
        state = self._state
        phase = state.activity_phase

        def into(new_phase: str) -> dict[str, Any]:
            return {"activity_phase": new_phase, "activity_phase_started_at": now}

        if isinstance(event, (AgentStartEvent, TurnEndEvent)):
            # A turn boundary and a per-model-turn boundary are both the start
            # of waiting on a model call: between two tool batches, and before
            # the first, that IS what the turn is doing.
            return into(ACTIVITY_PHASE_THINKING)
        if isinstance(event, AgentEndEvent):
            return {"activity_phase": "", "activity_phase_started_at": None}
        if isinstance(event, ToolCallComposeEvent):
            # One batch, one zero: a three-call batch announces three calls in
            # one dictation, and restarting per announcement would show the
            # same "still composing" state counting from zero three times.
            return {} if phase == ACTIVITY_PHASE_COMPOSING else into(ACTIVITY_PHASE_COMPOSING)
        if isinstance(event, ToolExecutionStartEvent):
            return into(ACTIVITY_PHASE_RUNNING)
        if isinstance(event, ToolExecutionEndEvent):
            # Waiting on the model again — but only once the batch is done. A
            # batch that still has a sibling executing is still `running`, and
            # restarting there would reset the number the surviving row's
            # label still claims.
            remaining = set(state.live_tool_started_at) - {event.tool_call_id}
            return into(ACTIVITY_PHASE_THINKING) if not remaining else {}
        if isinstance(event, MessageStartEvent):
            # A model call in flight with nothing streamed yet. The loop yields
            # this from a placeholder at the top of EVERY provider call, so
            # keying prose here would claim text for a tool-only turn; the
            # first non-empty delta below is the transition to `responding`.
            if str(getattr(event.message, "role", "") or "") == "assistant":
                return into(ACTIVITY_PHASE_THINKING)
            return {}
        if isinstance(event, MessageUpdateEvent):
            # The newest edge wins even if a queue merged the last text into
            # it. Neither repeated boundaries nor a tool in flight reset a clock.
            if event.prose_ended and getattr(event.message, "role", None) == "assistant":
                return into(ACTIVITY_PHASE_THINKING) if phase == ACTIVITY_PHASE_RESPONDING else {}
            if event.delta and phase == ACTIVITY_PHASE_THINKING:
                return into(ACTIVITY_PHASE_RESPONDING)
            return {}
        if isinstance(event, MessageEndEvent):
            # Ends the PROSE phase only. For a tool-calling turn this arrives
            # after the compose events, and the composed call is still what
            # the turn is doing, so anything but `responding` is left alone.
            if (
                str(getattr(event.message, "role", "") or "") == "assistant"
                and phase == ACTIVITY_PHASE_RESPONDING
            ):
                return into(ACTIVITY_PHASE_THINKING)
            return {}
        return {}

    def observe_event(self, session: Any, event: AgentEvent[Any]) -> FrontendUpdate | None:
        now = time.time()
        state = self._state
        changes: dict[str, Any] = {}
        self._observe_peer_cycle_display(session, event)
        self._fold_live_event(event)
        changes.update(self._fold_live_tool_starts(event))
        changes.update(self._fold_activity_phase(event, now))
        if isinstance(event, AgentStartEvent):
            changes.update(
                streaming=True,
                generation=int(event.generation or state.generation + 1),
                activity_started_at=now,
            )
        elif isinstance(event, AgentEndEvent):
            duration = state.active_duration_s
            # The turn is over, so no later correction may claim a place in its
            # reconciliation (``note_spend_correction`` reads this set). Cleared
            # here rather than at each reset site because both branches below
            # end the same turn.
            self._turn_spend_calls.clear()
            if state.activity_started_at is not None:
                duration += max(0.0, now - state.activity_started_at)
            if event.error:
                outcome: Literal["completed", "aborted", "error", ""] = "error"
            elif event.aborted:
                outcome = "aborted"
            else:
                outcome = "completed"
            changes.update(
                streaming=False,
                activity_started_at=None,
                active_duration_s=duration,
                last_turn_outcome=outcome,
                # Empty for every non-cut-off end, which is what clears a
                # previous turn's reason as the new outcome lands.
                last_turn_cut_off=str(getattr(event, "cut_off", "") or ""),
            )
            # Reconcile the whole turn once. Per-call receipts are retained so a
            # mixed-provider aggregate never loses which call owned which price.
            usages = [
                usage
                for message in (event.messages or [])
                if isinstance((usage := getattr(message, "usage", None)), Usage)
            ]
            if usages:
                aggregate = _aggregate_usage(usages)
                total = turn_cost(_label(getattr(session, "effective_model", None)), aggregate)
                if total is not None:
                    remainder = max(0.0, total - state.current_turn_accrued_cost)
                    # Snapshot what this turn accrued and what it is being billed
                    # at, BEFORE the remainder moves the accumulator: a correction
                    # for one of these calls that lands after the turn closed must
                    # be clamped against the same pair the open turn would have
                    # used, or the persisted total depends on the race (R2-2).
                    self._closed_turn_accrued_micro = int(
                        round(state.current_turn_accrued_cost * 1_000_000)
                    )
                    self._closed_turn_agg_micro = int(round(total * 1_000_000))
                    # The remainder is MONEY, not another provider call: it
                    # reconciles the aggregate's price with the sum of its
                    # calls' prices, so it moves the total without moving the
                    # call count the knowledge state is derived from.
                    spend = self._spend_remainder(session, remainder)
                    changes.update(
                        cumulative_parent_cost=spend.usd,
                        current_turn_accrued_cost=0.0,
                        usage_components=_capped_components(
                            list(state.usage_components)
                            if state.current_turn_accrued_cost > 0
                            else list(state.usage_components) + list(aggregate.cost_components)
                        ),
                        cost_knowledge=spend.knowledge(),
                    )
                elif any(u.input_tokens or u.output_tokens for u in usages):
                    changes["cost_knowledge"] = self._spend_of(session).knowledge()
                    changes["current_turn_accrued_cost"] = 0.0
                # `messages` remain the billing authority even when a post-turn
                # compaction invalidates their occupancy. The session stamps the
                # settled level separately so this late boundary cannot rebound a
                # frontend to the provider reading from before the rewrite.
                settled_context = event.context_tokens or aggregate.context_tokens
                changes.update(
                    last_usage=_usage_with_decode_window(aggregate),
                    context_tokens=settled_context,
                    context_is_estimate=(
                        True
                        if event.context_tokens is not None
                        else False if aggregate.context_tokens else state.context_is_estimate
                    ),
                )
        elif (
            isinstance(event, MessageEndEvent) and getattr(event.message, "usage", None) is not None
        ):
            usage = getattr(event.message, "usage", None)
            if not isinstance(usage, Usage):
                return
            # Occupancy is a level. Cost accrues per call so arbitrary joins see
            # the same lifetime figure; AgentEnd adds only the final remainder.
            # The ADDITION happens in the session's accumulator (one arithmetic
            # site, design §5.1) and the per-turn sum stays here as turn state,
            # which is what the remainder below is computed against.
            call_cost = turn_cost(_label(getattr(session, "effective_model", None)), usage)
            changes.update(
                last_usage=_usage_with_decode_window(usage),
                context_tokens=usage.context_tokens or usage.input_tokens or state.context_tokens,
                context_is_estimate=False,
            )
            if call_cost is not None or usage.input_tokens or usage.output_tokens:
                spend = self._accrue_call(session, usage, call_cost)
                if call_cost is not None:
                    changes.update(
                        cumulative_parent_cost=spend.usd,
                        current_turn_accrued_cost=state.current_turn_accrued_cost + call_cost,
                        usage_components=_capped_components(
                            list(state.usage_components) + list(usage.cost_components or [usage])
                        ),
                    )
                changes["cost_knowledge"] = spend.knowledge()
        elif isinstance(event, CompactionEndEvent) and event.success:
            changes.update(
                context_tokens=event.tokens_after or None,
                context_is_estimate=True,
            )
        update = self.mutate(**changes) if changes else None
        # Expensive source snapshots are explicit mutation hooks. Turn edges and
        # tool/result boundaries are the defensive fallback; token deltas never
        # rescan transcript/jobs or publish replacement state. Subagent progress
        # is excluded too: the job manager already coalesces that live row onto
        # ``refresh_jobs`` within 50 ms. Re-scanning the entire session here
        # published a duplicate frame for every child boundary and made remote
        # followers pay a second wire update for the same activity string.
        kind = str(getattr(event, "type", ""))
        if kind == "model_change":
            # A model edge (a deliberate switch, a fallback, a recovery) moves
            # the selection fields and nothing else, so it publishes them alone.
            # The full rescan here was the roster-sized pass every ``/model``
            # still paid whenever a viewer was subscribed (PR #3053 review
            # round 1, R1-1): the switch had already published its selection,
            # and the event re-ran ``refresh_from_session`` on the loop anyway.
            selection = self.refresh_model_selection(session)
            return selection if update is None else update
        if isinstance(event, (AgentEndEvent, MessageEndEvent)) or kind in {
            "tool_execution_end",
            "subagent_end",
        }:
            before = self._state.sequence
            self.refresh_from_session(session)
            if self._state.sequence != before:
                update = None
        return update

    def _fold_live_event(self, event: AgentEvent[Any]) -> None:
        """Maintain only the bounded in-flight seed, without publishing deltas.

        Connected frontends already receive the raw event. Updating this local
        snapshot before event fan-out makes a join at that exact boundary see
        the accumulated assistant/tool state without flooding every peer with a
        second frame for every token.
        """
        data = self._inline_ui_seed.dump(event, reconnect_seed=True)
        sidecar = data.pop("inline_ui", None)
        kind = str(data.get("type", ""))
        live = list(self._state.live_events)
        text = self._state._live_text
        if kind in {"agent_start", "agent_end"}:
            text = None
            live = []
        elif kind == "message_start":
            message = data.get("message") or {}
            if message.get("role") != "user":
                text = None
                live = [
                    item
                    for item in live
                    if item.get("type") not in {"message_start", "message_update"}
                ]
                live.append(data)
        elif kind == "message_update":
            message = data.get("message") or {}
            message_id = message.get("id")
            if not message_id or message.get("role") != "assistant":
                text = None
            elif getattr(getattr(event, "message", None), "_inline_ui_source_version", None) == 1:
                # The marked projector already produced the WHOLE safe prose.
                # Never buffer provider source or concatenate these snapshots.
                text = _LiveText(message_id, [data["delta"]], 1)
            else:
                if text is None or text.message_id != message_id:
                    text = _resume_live_text(live, message_id)
                if text is not None:
                    text = text.append(data["delta"])
            live = [item for item in live if item.get("type") != "message_update"]
            live.append(data)
        elif kind == "message_end":
            text = None
            live = [
                item for item in live if item.get("type") not in {"message_start", "message_update"}
            ]
        elif kind in {"tool_call_compose", "tool_execution_start"}:
            call_id = str(data.get("tool_call_id") or "")
            # A compose frame may announce that the call's real id has just
            # arrived and that the row previously seeded under an index-derived
            # placeholder is the SAME call. Drop the superseded entry with it,
            # or the seed keeps BOTH id spaces: a joiner is then handed a
            # composing row keyed by the placeholder that no later
            # ``tool_execution_start``/``_end`` can ever match, and turn-end
            # retirement paints it ``⊘ interrupted`` on a call that SUCCEEDED.
            #
            # Keyed on the announcement rather than on a rule like *any start
            # clears the composing entries*: with several calls in flight
            # nothing else can tell WHICH composing entry a start belongs to,
            # so the broad rule would drop rows for calls still being dictated.
            #
            # The falsy guard keeps an OLDER runtime working: it never sets the
            # field, so ``superseded`` is empty and this is exactly today's
            # behaviour.
            superseded = str(data.get("supersedes_tool_call_id") or "")
            drop = {call_id, superseded} if superseded else {call_id}
            live = [item for item in live if str(item.get("tool_call_id") or "") not in drop]
            live.append(data)
        elif kind == "notice" and data.get("attention") == "user_action":
            call_id = data.get("tool_call_id")
            # Reconnecting viewers need the browser instruction only while the
            # exact call is running. Ordinary info notices stay live-only. The
            # tool-end fold below removes both this notice and its start.
            if call_id and any(
                item.get("type") == "tool_execution_start" and item.get("tool_call_id") == call_id
                for item in live
            ):
                live = [
                    item
                    for item in live
                    if not (item.get("type") == "notice" and item.get("tool_call_id") == call_id)
                ]
                live.append(data)
        elif kind == "tool_execution_end":
            call_id = str(data.get("tool_call_id") or "")
            # The END REPLACES the start rather than erasing the call. A
            # frontend that joins mid-turn needs to learn the outcome of a
            # call that finished while it was away: dropping the row left the
            # viewer holding a card it had painted live with no way to settle
            # it, so ``_retire_live_tool_cards`` marked it ``⊘ interrupted``
            # at turn end — on a call that had SUCCEEDED (QA round 1, Q2).
            # A joiner that never saw the start still renders correctly: the
            # app buffers an unmatched end in ``_pending_tool_ends``.
            #
            # The end is also the only frame of the PAIR that states no time,
            # and the line below is what drops the one that did: the start
            # carried ``started_at_epoch`` and the end REPLACES it, so a viewer
            # joining mid-turn is handed a settled row with no clock on the
            # wire at all. A client cannot invent one — the renderer refuses to
            # date a frame at its own arrival instant — so that row would paint
            # unplaced, and naming nothing that ran, until a durable page
            # reached it, on a runtime whose TUI has had the row in its true
            # position since the call ran. Carry the call's own start instant
            # onto the retained end instead.
            #
            # The value is readable ONLY at this statement, and that is the
            # constraint the line rests on: the anchor lives in
            # ``live_tool_started_at``, and ``_fold_live_tool_starts`` — which
            # pops the entry on this very event — runs AFTER this method, so
            # ``observe_event`` folds the seed first and no later point in the
            # turn can read the start back.
            #
            # A call whose start was never seen contributes NO KEY rather than a
            # placeholder: ``live_tool_started_at`` is empty for it, and the
            # tempting substitutes — this fold's own ``now``, or a zero — are
            # precisely the arrival-instant-dressed-as-a-start that
            # ``_fold_live_tool_starts`` refuses for the same reason. The ABSENT
            # key is the wire's "states no time", which leaves the client's own
            # rule in charge of withholding the row; a fabricated instant would
            # print a plausible wrong age where the client's blank column is the
            # truth.
            #
            # COMPATIBILITY, both directions, with no ``PROTOCOL_VERSION`` move
            # — the same story ``AgentEndEvent.cut_off`` records: the seed entry
            # is an untyped dict on the wire, and this key name is one clients
            # ALREADY read on the sibling ``tool_execution_start`` (it is the
            # value their clock helper keys on). An older client ignores an
            # unknown key on a seed entry; an older runtime simply never stamps,
            # and the client refuses the row exactly as it does today.
            started_at = self._state.live_tool_started_at.get(call_id)
            if started_at is not None:
                data["started_at_epoch"] = started_at
            live = [item for item in live if str(item.get("tool_call_id") or "") != call_id]
            live.append(data)
        # Shallow copy on purpose: this runs per streaming delta on the session
        # loop, and a deep copy re-clones a 500-event trajectory each token.
        # ``live`` is freshly built above, and every other field is replaced
        # (never mutated in place) by ``mutate``/``apply_update``.
        #
        # Silent replacement: no delta and no sequence move, so only the pointer
        # needs installing against a reader.
        state = self._state.model_copy(update={"live_events": live})
        state._live_text = text
        if kind in {"agent_start", "agent_end", "message_start", "message_update", "message_end"}:
            # Unlike frontend.sequence, this moves on every text beat. Keep
            # the mark on the event itself until its (possibly late) relay.
            state._live_ordinal = self._state._live_ordinal + 1
            event._live_ordinal = state._live_ordinal
            if kind == "message_update":
                state._live_inline_ui = _base_live_inline_ui(sidecar)
                state._live_inline_ui_provider = sidecar
            else:
                state._live_inline_ui = None
                state._live_inline_ui_provider = None
        self._install(state)

    def _refuse_peer_cycle_display(
        self, error: Exception, stage: str, event_type: str = ""
    ) -> None:
        # Display evidence is optional; its failure must not abort the agent or
        # hide a real final. Report a structured body-free refusal, retire the
        # candidate, and preserve previously sealed facts. Never log payloads or
        # a validation exception's potentially secret-bearing repr.
        self._peer_display_fold = None
        self._peer_display_pending = []
        logger.warning(
            "peer display proof refused at %s (%s)",
            stage,
            type(error).__name__,
            extra={
                "peer_display_refusal": {
                    "stage": stage,
                    "event_type": event_type,
                    "error_type": type(error).__name__,
                }
            },
        )

    def _observe_peer_cycle_display(self, session: Any, event: AgentEvent[Any]) -> None:
        from local_operator.harness.peer_cycle_display import DisplayCycleAccumulator

        state = self._state
        try:
            if (
                self._peer_display_fold is None
                or self._peer_display_fold.session_id != state.session_id
                or self._peer_display_fold.epoch != state.epoch
            ):
                self._peer_display_fold = DisplayCycleAccumulator(
                    state.session_id,
                    state.epoch,
                    getattr(session, "_redact_tool_result_text", None),
                )
                self._peer_display_pending = []
            record = self._peer_display_fold.observe(event)
            if record is not None:
                self._peer_display_pending.append(record)
        except Exception as error:
            self._refuse_peer_cycle_display(error, "observe", event.type)

    async def persist_peer_cycle_display(self, transcript: Any) -> None:
        """Publish proof after an acknowledged specialized append, not at idle.

        The enclosing raw result may persist later through its normal path.
        Cold readers independently require those actual parents/outcomes; an
        orphan display record is not proof of crash durability.
        """
        from local_operator.harness.peer_cycle_display import (
            HOT_RECORDS,
            persist_record,
        )

        pending, self._peer_display_pending = self._peer_display_pending, []
        for record in pending:
            try:
                if not await persist_record(transcript, record):
                    logger.warning(
                        "peer display archive collision/unavailable: %s",
                        record["id"],
                        extra={
                            "peer_display_refusal": {
                                "stage": "archive",
                                "reason": "collision_or_unavailable",
                            }
                        },
                    )
                    continue
                previous = self._state.peer_cycle_display or {}
                records = [
                    item for item in previous.get("records", []) if item.get("id") != record["id"]
                ]
                records = [*records, record][-HOT_RECORDS:]
                self.mutate(
                    peer_cycle_display={
                        "refs": [item["id"] for item in records],
                        "records": records,
                    }
                )
            except Exception as error:
                self._refuse_peer_cycle_display(error, "archive")
                break

    async def checkpoint(self, transcript: Any, *, preserve_mtime: bool = False) -> None:
        """Append the durable turn-end (or closing) status row.

        ``preserve_mtime`` is for the CLOSING checkpoint a runtime leaves at
        teardown (see ``Session._write_closing_checkpoint``): that row is a
        record ABOUT the session written after the user's last turn, so it must
        not re-rank the session as freshly worked in ``retention.session_activity``
        (the one clock the picker and ``session.cleanup`` share). It is a
        REQUEST the transcript layer validates — honoured only for a whole batch
        of :data:`~local_operator.session.transcript.BOOKKEEPING_CUSTOM_TYPES`,
        which this type is a member of — so a caller cannot use it to hide work.
        """
        state = self.state
        checkpoint_id = uuid.uuid4().hex
        state.checkpoint_id = checkpoint_id
        self.replace(state)
        # Trajectories are reconstructable from durable child transcripts and
        # live_events are transient by definition; persisting them appended
        # ~71 KiB per busy child to the transcript at EVERY turn end.
        #
        # The per-job receipt lists are folded for the same reason and by the
        # same measurement: this row is rewritten IN FULL on every turn end, so
        # anything that grows with the conversation is paid for once per turn
        # forever. On the reference machine the checkpoint rows were 64.3% of a
        # 103 MB transcript. The fold is lossless for cost (see
        # ``_folded_components``), so the restored spend is unchanged — which
        # is the only property the durable copy owes anyone.
        durable = state.model_copy(
            update={
                "live_events": [],
                "peer_cycle_display": (
                    {"refs": list((state.peer_cycle_display or {}).get("refs", []))}
                    if state.peer_cycle_display is not None
                    else None
                ),
                # The live-batch anchor is transient by construction, exactly
                # like the seed above: it describes calls executing RIGHT NOW
                # in this process, and there is nothing for a later reader to
                # restore from it — a resumed conversation's in-flight call is
                # re-stamped by the producer that is still running it. Its
                # scalar neighbours (`activity_started_at`, `activity_phase`)
                # are deliberately NOT stripped: they are O(1) values the
                # turn-end fold and the non-streaming gate already clear, so
                # there is nothing here to make durable or to withhold.
                "live_tool_started_at": {},
                # The ask fold is live state for the same reason the two above
                # are, with one difference that decides the treatment: it is
                # reconstructable from a DURABLE source the checkpoint is not
                # (``asks.jsonl``), so persisting it would be a second copy of a
                # record that can fold forward — and a copy that goes stale the
                # moment a deadline passes while nothing is running. The resumed
                # session republishes it from the log on its first refresh.
                # ``None`` rather than ``[]`` so the absence survives the
                # checkpoint round trip (the capability proxy, N2).
                "asks": None,
                "asks_open": None,
                "asks_truncated": None,
                # Blocking gate queues are transient in-memory futures of a live
                # process; omit them from durable checkpoints just like ``asks``.
                "pending_gates": None,
                "pending_gates_total": None,
                "pending_gates_truncated": None,
                # A claim about THIS host's credential store, not about the
                # conversation: a checkpoint reopened on a machine without the
                # sign-in would otherwise serve a stale ``ok``, and one that
                # gained credentials would keep a stale ``signed_out``. The
                # publishing host recomputes it (``refresh_model_access``), so
                # the durable copy deliberately carries no claim.
                "model_access": None,
                "jobs": [
                    job.model_copy(
                        update={
                            "trajectory": [],
                            "todos": None,
                            "usage": (
                                job.usage.model_copy(
                                    update={
                                        "cost_components": _folded_components(
                                            job.usage.cost_components
                                        )
                                    }
                                )
                                if job.usage is not None
                                else None
                            ),
                            "descendant_usage": _folded_components(job.descendant_usage),
                        }
                    )
                    for job in state.jobs
                ],
            }
        )
        details = {"checkpoint_id": checkpoint_id, "state": durable.model_dump(mode="json")}
        if getattr(transcript, "spend_boundary", None) is not None:
            details["spend_session_id"] = state.session_id
        await transcript.append_custom(
            FRONTEND_CHECKPOINT_CUSTOM_TYPE,
            details,
            preserve_mtime=preserve_mtime,
        )

    def _retained_windows(self) -> _TrajectoryWindows:
        """The retained-row memo, bound to the store's CURRENT state lineage.

        Rebinding on the way in is what makes an epoch change invalidate without
        every writer having to remember to: a new epoch may reuse a job id, and a
        window frozen for the previous lineage must not be matched against it.
        """
        self._trajectory_windows.rebind(self._state.epoch)
        return self._trajectory_windows

    def _released_memo(self) -> _ReleasedRows:
        """The released-row memo, bound to the store's CURRENT state lineage.

        Rebound on the way out for the same reason as :meth:`_retained_windows`:
        a new epoch may reuse a job id, and a row built for the previous lineage
        must not be handed back for it.
        """
        self._released_rows.rebind(self._state.epoch)
        return self._released_rows

    def _live_memo(self) -> _LiveRows:
        self._live_rows.rebind(self._state.epoch)
        return self._live_rows

    def _comms_node_memo(self) -> _CommsNodeRows:
        self._comms_node_rows.rebind(self._state.epoch)
        return self._comms_node_rows

    @staticmethod
    def _jobs(
        session: Any,
        windows: _TrajectoryWindows | None = None,
        released: "_ReleasedRows | None" = None,
        live: "_LiveRows | None" = None,
        comms_nodes: "_CommsNodeRows | None" = None,
    ) -> list[JobState]:
        """One roster row per job, reusing frozen retained windows when given a memo.

        ``windows`` is the caller's :class:`_TrajectoryWindows`; omitting it keeps
        the plain rebuild (every row copied and frozen) that a one-off reader
        wants. The two refresh paths pass it, which is what makes a roster tick
        cost the delta rather than the retained window.

        Rows the roster window has RELEASED are stamped ``roster_released`` and
        projected without their retained trajectory (:func:`_released_row`), so
        a long session's tick cost stops growing with the children it has
        already finished. They keep travelling — see
        :attr:`JobState.roster_released` for why dropping them is not an option.
        The stamp reaches no wire frame: it is elided at every wire boundary
        (:func:`_elide_row_facts_in_place`). It DOES survive into the durable
        checkpoint, which records this store's own canonical state rather than a
        frame for a peer — see :attr:`JobState.roster_released` for why that route
        keeps it and why nothing reads it there.
        """
        manager = getattr(session, "jobs", None)
        try:
            rows = manager.list() if manager else []
        except Exception:
            return []
        # Execution stays local to each manager; presentation follows the shared
        # graph. Snapshot its ledgers once, without per-node scans or disk reads.
        comms = getattr(session, "_subagent_comms", None)
        # A CHILD session shares its root's comms registry, so an unscoped read
        # below would project the whole fan-out -- every sibling's retained
        # trajectory re-frozen at each of this child's boundaries, O(N) per
        # child and O(N^2) across N children on the one shared loop (see
        # ``SubagentComms.descendant_ids``). A child's roster is its own
        # subtree; ``None`` means "this is the root, keep the whole graph".
        scope = _child_scope(session, comms)
        # ONE registry pass for the whole tick. ``_with_lineage``, the released
        # memo's fingerprint and ``_released_predicate`` each ask the registry
        # about one job at a time, and every such ``comms.node``/``nodes`` call
        # builds a fresh ``RosterPass`` -- a walk of every record plus a
        # snapshot of every manager. Over an N-job roster that was N passes per
        # tick, O(N^2) on the parent's 50 ms coalescer (measured: 16 children
        # spent more time building passes than projecting rows). The view below
        # answers those reads from a single pass; see ``_TickComms``.
        if comms is not None and callable(getattr(comms, "roster_pass", None)):
            comms = _TickComms(comms)
        # The session's OWN ledger always stays (a child's bash jobs are not
        # graph records). Keyed by object identity: the graph hands back the
        # same job objects, and model equality would compare trajectories.
        own = {id(job) for job in rows} if scope is not None else set()
        graph_jobs = getattr(comms, "job_rows", None)
        if callable(graph_jobs):
            graph_rows = graph_jobs()
            if isinstance(graph_rows, Sequence):
                rows = (
                    graph_rows
                    if scope is None
                    else [
                        job
                        for job in graph_rows
                        if str(getattr(job, "id", "") or "") in scope or id(job) in own
                    ]
                )
        # The window and the paused set come from the LIVE manager and the comms
        # record, exactly as ``tui/app.py``'s owner-side filter reads them: one
        # source for the rule, so the dock and the canonical roster cannot drift
        # into two answers about the same child.
        released_of = _released_predicate(manager, comms)
        # Resolve TODO_STORE once per tick rather than acquiring the import lock
        # once per roster row (250+ times every 50 ms).
        todo_store: Mapping[str, Any] | None = None
        if comms is not None:
            try:
                from local_operator.tools.builtin import TODO_STORE

                todo_store = TODO_STORE
            except Exception:  # noqa: BLE001
                todo_store = None
        values: list[JobState] = []
        seen: set[str] = set()
        released_seen: set[str] = set()
        for job in rows:
            try:
                job_id = str(getattr(job, "id", "") or "")
                if released_of(job):
                    # Settled and out of the window: it can never emit again, so
                    # neither its retained rows nor its row itself are rebuilt.
                    # Lineage is stamped INSIDE the memo, not skipped: a swept
                    # child's ``session_id``/``session_dir`` are the only route
                    # its page has to a transcript that outlives the process
                    # (``test_a_swept_child_keeps_its_durable_identity_on_the_roster``).
                    seen.add(job_id)
                    released_seen.add(job_id)
                    values.append(
                        # FROZEN on both arms. ``_with_lineage`` re-stamps
                        # ``launch_prompts``/``attempt_aliases``/``todos`` off
                        # the comms node as RAW containers, so an unfrozen
                        # result is a row whose containers are mutable and
                        # unhashable (review round 1, N1). Both production
                        # callers pass the memo, so the ``None`` arm is a
                        # one-off reader — it still may not hand out a shape
                        # the tick path is forbidden to.
                        _freeze_job(
                            released.row(job_id, job, comms)
                            if released is not None
                            else _with_lineage(_released_row(job), comms)
                        )
                    )
                    continue
                window = (
                    None
                    if windows is None
                    else windows.window(job_id, getattr(job, "trajectory", None))
                )
                if live is not None:
                    value = live.row(job, window, comms, todo_store=todo_store)
                else:
                    raw_value = JobState.from_job(job, window=window)
                    value = _with_lineage(raw_value, comms) if comms is not None else raw_value
                # Marked SEEN only once the row is built: a job whose row raises is
                # skipped from ``values``, so keeping it in ``seen`` would keep its
                # memo entry -- and that entry pins the job's raw row list, which
                # is exactly what ``retain`` exists to release.
                seen.add(job_id)
                values.append(value)
            except Exception:
                # One malformed extension row cannot erase unrelated jobs.
                continue
        if windows is not None:
            windows.retain(seen)
        if live is not None:
            live.retain(seen - released_seen)
        if released is not None:
            # Only the RELEASED ids: a row that went back to being rebuilt in
            # full (or left the roster) must not keep a memo entry pinning it.
            released.retain(released_seen)
        nodes = getattr(comms, "nodes", None)
        comms_node_seen: set[str] = set()
        if callable(nodes):
            known = {job.id for job in values}
            graph_nodes = nodes()
            for node in graph_nodes if isinstance(graph_nodes, Sequence) else []:
                if node.job_id in known:
                    continue
                if scope is not None and node.job_id not in scope:
                    continue
                comms_node_seen.add(node.job_id)
                if comms_nodes is not None:
                    values.append(comms_nodes.row(node, comms, todo_store=todo_store))
                    continue
                # After a cold restart nested execution ledgers no longer exist,
                # but the shared durable graph still does. These are reader rows
                # only: never register a fake runnable job or invent a trajectory.
                row = JobState(
                    id=node.job_id,
                    type="task",
                    label=node.label,
                    status=getattr(node, "status", "gone"),
                    restored=True,
                    prompt=getattr(node, "prompt", ""),
                    agent_role=getattr(node, "agent_role", ""),
                    effort=getattr(node, "effort", ""),
                    result_text=getattr(node, "result_text", ""),
                    error_text=getattr(node, "error_text", ""),
                )
                values.append(_with_lineage(row, comms))
        if comms_nodes is not None:
            comms_nodes.retain(comms_node_seen)
        return values


def format_context_tokens(tokens: int) -> str:
    """Compact context estimate: ``12.4k`` / ``1.2m`` style, plain under 1k.

    Lives HERE rather than in `tui/widgets/status_line.py` because both a TUI
    and a headless runtime render `/context` rows now, and importing the
    widget module to reach it costs 478 ms and drags all of Textual into a
    detached runtime that has no terminal (round 4, R2/U13). `status_line`
    re-exports it, so the two surfaces cannot drift into two different
    roundings of the same number.
    """
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.1f}m"
    if tokens >= 1_000:
        return f"{tokens / 1_000:.1f}k"
    return str(tokens)


def format_window(window: int) -> str:
    """Abbreviate a context window for the denominator: ``1M``, ``200k``.

    Capital ``M`` and lower-case ``k`` are the conventional units for model
    windows, and a whole window renders without a decimal (``1M``, not
    ``1.0M``) — the denominator is a label, not a measurement.
    """
    if window >= 1_000_000:
        scaled = window / 1_000_000
        return f"{scaled:.0f}M" if scaled == int(scaled) else f"{scaled:.1f}M"
    if window >= 1_000:
        scaled = window / 1_000
        return f"{scaled:.0f}k" if scaled == int(scaled) else f"{scaled:.1f}k"
    return str(window)


def context_block_numbers(data: dict[str, int], total: int) -> dict[str, int]:
    """The unformatted figures behind the ``/context`` block's rows.

    The rows are PRE-FORMATTED strings (``~12.3k``), which is right for a
    terminal and useless to a panel that wants to draw a proportion bar: a
    client parsing them would move its chart whenever a formatter changed. So
    the numbers the rows were built from ride beside them on the block's
    ``data``.

    ADDITIVE: nothing reads this today, and a client that does not find
    ``numbers`` renders the rows with no bars — it MUST NOT recover the figures
    by parsing ``items``.

    Lives HERE, beside the formatters that consume the same dict, for the reason
    ``format_context_tokens`` states: this block is built by BOTH hosts — the
    detached runtime (``session/runtime/serving.py``) and the TUI owner
    (``tui/app.py::_context_slash_result``) — so one definition is what stops the
    two surfaces answering the same command with different numbers. ``.get``
    mirrors the rows' own defensive read, so a breakdown missing a key costs
    that one figure rather than failing the command, and ``total`` is passed in
    from the caller's computation rather than re-summed here.
    """
    numbers = {
        key: int(data.get(key, 0))
        for key in (
            "instructions",
            "tool_inventory",
            "tool_schemas",
            "environment",
            "knowledge_mcp_goal",
            "messages",
            "context_window",
            "cache_read",
        )
    }
    numbers["total"] = total
    return numbers


def slash_capabilities() -> list[SlashCapability]:
    """The capability table, as a PUBLIC seam for callers outside this module.

    ``frontend_state`` owns the one classification of every advertised slash
    command (``FRONTEND_LOCAL`` vs ``AUTHORITATIVE_SESSION``), and other modules
    need it to answer "can this surface run that command?" — the phone's sheet,
    which offers only the routed set (issue #1869). They must not reach for the
    private name to do it: a leading underscore is a promise the next refactor of
    THIS module is free to break, and the phone's catalogue is not this module's
    to keep in step (review round 1, R1-5). A thin delegate rather than a second
    implementation, so there is still exactly one rule.
    """
    return _slash_capabilities()


def _slash_capabilities() -> list[SlashCapability]:
    # Imported lazily so module import remains headless-safe; a full frontend
    # store needs the authoritative registry rather than a duplicated name list.
    from local_operator.slash_commands import SLASH_COMMANDS

    values = []
    for command in SLASH_COMMANDS:
        scope = (
            CommandScope.FRONTEND_LOCAL
            if command.name in _FRONTEND_LOCAL_SLASHES
            else CommandScope.AUTHORITATIVE_SESSION
        )
        values.append(
            SlashCapability(
                command=command.name,
                scope=scope,
                operation=(None if scope is CommandScope.FRONTEND_LOCAL else "slash"),
                supports_images=command.name in _IMAGE_SLASHES,
            )
        )
    # ``/mcp`` is advertised once but its scope is argument-dependent: bare it
    # is a local listing, with a grant subcommand it is authoritative. The
    # capability records the authoritative shape (the one that needs routing);
    # the follower's dispatch keeps the bare listing local by inspecting args.
    for capability in values:
        if capability.command == "mcp":
            capability.scope = CommandScope.AUTHORITATIVE_SESSION
            capability.operation = "slash"
    return values


def _wire_launch_prompts(value: Any) -> dict[str, str]:
    """Bound the launch-identity map before it is stamped onto a job row.

    See :data:`JOB_LAUNCH_PROMPT_WIRE_CHARS` for the budget and for why the
    bound is applied HERE rather than in :func:`sync_wire_payload` beside the
    other text caps: :func:`_job_summary` serializes the delta stream directly
    off the model, so anything left unbounded on ``JobState`` rides every
    subsequent frame however well the attach snapshot is trimmed.

    Truncation is marked with an ellipsis for the same reason the other text
    bounds mark theirs — a silent cut reads as the whole instruction — and the
    newest entries are kept because durable history pages from the tail.
    """
    if not isinstance(value, Mapping):
        return {}
    if type(value) is dict and _launch_prompts_are_clean(value):
        return value
    bounded: dict[str, str] = {}
    # Insertion order is launch order (``prior_launch_prompts`` merges oldest
    # first, then the current attempt), so the tail is the newest attempts.
    items = list(value.items())
    for key, prompt in items[-JOB_LAUNCH_PROMPTS_MAX:]:
        identity = str(key or "").strip()
        # Stripped before the falsy check, like ``identity`` above (round-1
        # finding 3): a whitespace-only prompt otherwise rode the wire verbatim
        # and was then discarded by the view's own strip, spending bytes for an
        # entry that could never reconcile. The drop decision belongs here,
        # runtime-side, where it is made once.
        text = str(prompt or "").strip()
        if not identity or not text:
            continue
        if len(text) > JOB_LAUNCH_PROMPT_WIRE_CHARS:
            text = text[:JOB_LAUNCH_PROMPT_WIRE_CHARS] + "\u2026"
        bounded[identity] = text
    return bounded


class _TickComms:
    """A comms registry view that answers node reads from ONE roster pass.

    Built per ``FrontendStateStore._jobs`` call and dropped at its end, so it is
    exactly as fresh as the tick that made it -- the same guarantee a
    ``RosterPass`` documents ("a SNAPSHOT, deliberately never retained across
    calls"). Only the READ methods the projection uses are served from the
    pass (``node``, ``nodes``); everything else is forwarded to the live
    registry unchanged, so no write or lifecycle call can see a stale view.

    The pass is built lazily, on the first read, so a tick over a roster with
    no comms records pays nothing.
    """

    __slots__ = ("_comms", "_pass", "_nodes", "_by_id")

    def __init__(self, comms: Any) -> None:
        self._comms = comms
        self._pass: Any = None
        self._nodes: list[Any] | None = None
        self._by_id: dict[str, Any] = {}

    def _roster(self) -> Any:
        if self._pass is None:
            self._pass = self._comms.roster_pass()
        return self._pass

    def nodes(self) -> list[Any]:
        if self._nodes is None:
            self._nodes = list(self._roster().nodes())
        return list(self._nodes)

    def node(self, job_id: str) -> Any:
        # Resolved through the pass's own ``node_for`` so alias handling (an
        # attempt id that resolves to its durable record) is the registry's,
        # not a second implementation of it.
        if job_id not in self._by_id:
            self._by_id[job_id] = self._roster().node_for(job_id)
        return self._by_id[job_id]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._comms, name)


def _child_scope(session: Any, comms: Any) -> set[str] | None:
    """The job ids a CHILD session's roster may project, or ``None`` for a root.

    A session is a child when it carries a ``_job_id`` its (shared) comms
    registry knows. Such a session sees exactly its own descendants -- what a
    viewer of that child can navigate to -- instead of the root's whole graph;
    see ``SubagentComms.descendant_ids`` for the measured cost of the unscoped
    read. Total and fail-open to the OLD behaviour: a registry without the
    method, or one that raises, keeps the full graph (``None``), because an
    over-wide roster is only slow, while an empty one would hide real rows.
    """
    job_id = getattr(session, "_job_id", None)
    if not job_id or comms is None:
        return None
    is_child = getattr(comms, "is_child", None)
    descendant_ids = getattr(comms, "descendant_ids", None)
    if not callable(is_child) or not callable(descendant_ids):
        return None
    try:
        if not is_child(job_id):
            return None
        ids = descendant_ids(job_id)
        return {str(item) for item in ids} if isinstance(ids, Iterable) else None
    except Exception:  # noqa: BLE001 - scoping is an optimisation, never a gate
        logger.debug("child roster scope unavailable for %s", job_id, exc_info=True)
        return None


def _with_lineage(job: JobState, comms: Any) -> JobState:
    """Stamp one job's canonical parent/child identity from the comms tree.

    The comms registry — not the job manager — knows who launched whom, so the
    lineage is merged here at snapshot time rather than carried on the job
    itself. Read defensively: a job with no comms record (a bash job, a swept
    child) keeps ``parent_job_id=None`` and simply has no navigation targets.
    """
    try:
        node = comms.node(job.id)
    except Exception:
        node = None
    if node is None:
        return job
    from local_operator.tools.builtin import TODO_STORE

    child_id = getattr(node, "session_id", None)
    has_plan = bool(child_id) and (bool(getattr(node, "live", False)) or child_id in TODO_STORE)
    # Stringified: the wire is JSON and ``Path`` is not. A follower's
    # ``SnapshotSubagentComms`` turns it back into a ``Path``; the runtime-side
    # view never reads this field, it asks the live registry directly.
    session_dir = getattr(node, "session_dir", None)
    # The composer facts ride the same stamp (§3.5): comms is the only reader
    # of the live child's streaming flag and steering queue.
    facts_of = getattr(comms, "composer_facts", None)
    facts: dict[str, Any] = {}
    if callable(facts_of):
        try:
            # The roster row IS the resolved job (``status`` is all the
            # pending test reads), so no second ledger lookup per tick.
            facts = dict(cast(Callable[..., dict[str, Any]], facts_of)(job.id, job=job) or {})
        except Exception:  # noqa: BLE001 — a dead probe keeps the row's defaults
            facts = {}
    return job.model_copy(
        update={
            "parent_job_id": getattr(node, "parent_job_id", None),
            "session_id": getattr(node, "session_id", None),
            "session_dir": str(session_dir) if session_dir is not None else None,
            "streaming": bool(facts.get("streaming", False)),
            "queued_steers": int(facts.get("queued_steers", 0) or 0),
            "input_ready": bool(facts.get("input_ready", False)),
            "paused": bool(facts.get("paused", False)),
            # Launch-row reconciliation identity. From the NODE, not the job
            # row: a live job knows only its own attempt, while the node
            # carries every attempt #314 collapsed into this record. The job's
            # own ``launch_message_id`` is the fallback for a node that has
            # none, mirroring how the runtime-side view reads the two.
            "launch_message_id": str(
                getattr(node, "launch_message_id", "")
                or getattr(job, "launch_message_id", "")
                or ""
            ),
            "launch_prompts": _wire_launch_prompts(getattr(node, "launch_prompts", None)),
            "attempt_aliases": list(getattr(node, "attempt_aliases", ())),
            "todos": (
                [phase.model_dump(mode="json") for phase in _todo_state(node.session_id)]
                if has_plan
                else None
            ),
        }
    )


def _cost_knowledge(cost: float | None, unknown: bool) -> CostKnowledge:
    if cost is None:
        return CostKnowledge.UNKNOWN
    return CostKnowledge.PARTIAL if unknown else CostKnowledge.EXACT


def _ledger_cost(session: Any) -> dict[str, Any]:
    manager = getattr(session, "jobs", None)
    accounting = getattr(manager, "accounting_components", None)
    if not callable(accounting):
        return {}
    components = accounting()
    cost, unknown, bases, funding = cost_summary_by_funding(components)
    return {
        "subagent_cost": cost,
        "subagent_basis_micro": bases,
        "subagent_funding_micro": funding or None,
        # An empty ledger has no missing bills; an unknown-only nonempty ledger
        # does. PARTIAL keeps that distinction when parent spend is known.
        "subagent_cost_knowledge": (CostKnowledge.PARTIAL if unknown else CostKnowledge.EXACT),
    }


def _children_snapshot(
    ledger: Mapping[str, Any],
    child_costs: Mapping[str, float],
    *,
    predates_process: bool = False,
) -> ChildrenSnapshot:
    """The children contribution to the published total, in micro-USD.

    The SAME rule the cumulative total has always used for children, restated
    once so the band's number and the channel object's ``children`` section can
    never disagree: the whole-manager ledger (``subagent_cost``) wins when its
    knowledge exists, the compatibility ``child_costs`` rows are the fallback
    (their sum is a true LOWER bound — only priced rows are in the map, so a
    child the price resolver could not size is missing from it), and a session
    with no children at all is a stated zero.

    ``predates_process`` is the resumed-parent case (review round 2, m4/Q9): the
    session carries job rows from an EARLIER process, whose children's channel
    records were relayed to that process and are not re-readable here. The
    children block then degrades to ``partial`` with a stated reason — an
    undercount must never be presented as exact, and the full re-scan of
    descendant journals is deferred to the follow-up (PR-thread note).
    """
    knowledge = ledger.get("subagent_cost_knowledge")
    if knowledge is not None:
        cost = ledger.get("subagent_cost")
        snapshot = ChildrenSnapshot(
            total_micro=_usd_to_micro(cost),
            knowledge=str(knowledge),
            by_basis=ledger.get("subagent_basis_micro"),
            funding=ledger.get("subagent_funding_micro"),
        )
    elif child_costs:
        snapshot = ChildrenSnapshot(
            total_micro=_usd_to_micro(sum(float(value) for value in child_costs.values())),
            knowledge="floor",
        )
    else:
        snapshot = ChildrenSnapshot(total_micro=0, knowledge="exact")
    if predates_process and snapshot.knowledge in ("exact", "unknown"):
        return ChildrenSnapshot(
            total_micro=snapshot.total_micro,
            by_basis=snapshot.by_basis,
            funding=snapshot.funding,
            knowledge="partial",
            reason="subagent spend from earlier processes is not re-readable here",
        )
    return snapshot


def _usd_to_micro(value: Any) -> int:
    """A USD float (or ``None``) as integer micro-USD, never raising."""
    try:
        return int(round(float(value or 0.0) * 1_000_000))
    except (TypeError, ValueError, OverflowError):
        return 0


def _usage_billing_basis(usage: Any, effective_model: Any = None) -> str | None:
    """The billing basis label for ONE usage, or ``None`` when unscorable.

    The same :func:`~local_operator.session.spend.inference_billing_labels`
    the analytics record uses, read from the SAME raw stamps — the usage's
    pre-collapse serving provider (falling back to the effective model for an
    UNSTAMPED usage, the :func:`serving_identity` rule both sides share) and
    its receipt — so the wire's basis array and the ledger's basis column
    cannot disagree about one call. The fallback is load-bearing: the
    analytics label reads ``usage.provider or request.model.provider``, and
    without the same elbow here a truly-unstamped call served by a
    subscription flavour would read ``billed`` on the wire and
    ``subscription_api_equivalent`` in ``calls`` (review round 1, MINOR 4).
    Never raises: a label is not worth a broken frame, and a missing one reads
    as ``not_tracked`` — the state the wire has always shown for money with no
    recorded basis.
    """
    try:
        from local_operator.session.channel_spend import BASIS_VALUES
        from local_operator.session.spend import inference_billing_labels

        basis = getattr(usage, "billing_basis", None)
        if basis in BASIS_VALUES:
            return basis
        provider = str(getattr(usage, "provider", "") or "")
        if not provider:
            provider = str(getattr(effective_model, "provider", "") or "")
        return inference_billing_labels(provider, getattr(usage, "usd_cost", None))[0]
    except Exception:  # noqa: BLE001 — an unlabelable call is not a broken frame
        return None


def _pending_channels(session: Any) -> list[dict[str, Any]]:
    """The §4.2 fallback markers this session's fold does not hold, or ``[]``.

    A host without the reader (a reduced facade, a test double) has no pending
    state to publish, and a reader that faults degrades to the same answer: a
    marker is never worth a broken refresh. A reader returning a non-sequence
    is the same class of answer — the ``isinstance`` is the runtime contract,
    not a typing formality (the callable narrowing above it is what pyright
    sees; a reduced facade's answer is not guaranteed to be a list).
    """
    reader = getattr(session, "pending_channel_records", None)
    if not callable(reader):
        return []
    try:
        entries = reader()
    except Exception:  # noqa: BLE001 — a marker read is not worth a broken refresh
        return []
    if not isinstance(entries, Iterable):
        return []
    return [dict(entry) for entry in entries if isinstance(entry, Mapping)]


def _spend_channels_payload(
    session: Any,
    ledger: Mapping[str, Any],
    child_costs: Mapping[str, float],
    spend: Any,
) -> FrontendSpendChannels | None:
    """The published ``spend_channels`` object for one refresh, or ``None``.

    ``None`` means this host publishes no channel ledger (a reduced facade, a
    test double, an embedded host) — it NEVER means "no money", and a surface
    must keep its legacy rendering rather than paint a zero. The object itself
    is built by :func:`local_operator.session.channel_spend.combine`, the one
    place that sums, so every reader agrees to the micro-USD.

    ``child_records`` carries the LIVE children's channel records (design
    §5.1): they land in the children block of the total, never in ``rows``,
    and the fold's ``record_id`` rule is what makes a tree count each record
    once (QA round 1, Q2).
    """
    fold = getattr(session, "channels", None)
    if fold is None or not hasattr(fold, "rows"):
        return None
    child_fold = getattr(session, "_child_channel_spend", None)
    child_records = (
        child_fold.rows() if child_fold is not None and hasattr(child_fold, "rows") else ()
    )
    inference = InferenceSnapshot(
        micro=int(getattr(spend, "micro", 0) or 0),
        calls=int(getattr(spend, "calls", 0) or 0),
        priced_calls=int(getattr(spend, "priced_calls", 0) or 0),
        knowledge=(str(spend.knowledge()) if isinstance(spend, SessionSpend) else "unknown"),
        by_identity=getattr(spend, "by_identity", None),
    )
    try:
        payload = combine(
            fold.rows(),
            inference=inference,
            children=_children_snapshot(
                ledger,
                child_costs,
                predates_process=bool(getattr(session, "_child_channels_predate_process", False)),
            ),
            child_records=child_records,
            tracked=bool(
                getattr(session, "channels_tracked", getattr(session, "channels_started", False))
            ),
            lost=bool(getattr(session, "channels_lost", False)),
            pending=_pending_channels(session),
        )
    except Exception:  # noqa: BLE001 — a publish must never break a refresh
        logger.debug("spend_channels payload failed", exc_info=True)
        return None
    try:
        return FrontendSpendChannels.model_validate(payload)
    except Exception:  # noqa: BLE001 — an unbuildable object degrades to absent
        logger.debug("spend_channels payload did not validate", exc_info=True)
        return None


def _carry_child_cost_value(
    existing: float | None, job: Any, *, default_model_label: str
) -> float | None:
    """Compute the carried floor cost for ``job`` without mutating any dict."""
    knowledge = getattr(job, "direct_cost_knowledge", None)
    if knowledge is not None:
        # The runtime already priced this row's subtree when it built the row
        # (``JobState.from_job``, on the loop that owns the live managers), and a
        # frozen row has no live manager left to read: use its figure, do not
        # reprice it in a viewer that may lack the credentials or the memo.
        cost = getattr(job, "direct_cost", None)
        lower_bound = knowledge in {CostKnowledge.PARTIAL, CostKnowledge.FLOOR}
    elif isinstance(job, JobState) and job.usage is None and not job.descendant_usage:
        # Durable comms-only / unpriced ``JobState`` rows carry no live manager
        # and no usage receipts, so ``job_subtree_cost`` always answers
        # ``(None, False)``; skip the subtree walk.
        return existing
    else:
        cost, lower_bound = job_subtree_cost(job, default_model_label=default_model_label)
    return carry_floor(existing, cost, lower_bound)


def _carry_child_cost(child_costs: dict[str, float], job: Any, *, default_model_label: str) -> None:
    """Record one root row's whole-subtree spend in the compatibility ``child_costs`` map.

    The rollup is the ledger's own (:func:`job_subtree_cost`), so each component
    is priced at ITS OWN serving identity, never the parent's rate, and a running
    parent includes its live children. A partly-unpriced subtree never lowers a
    figure already shown (:func:`carry_floor`) — the same retain-the-prior rule
    the legacy harvest applied.
    """
    stored = _carry_child_cost_value(
        child_costs.get(job.id), job, default_model_label=default_model_label
    )
    if stored is not None:
        child_costs[job.id] = stored


def _last_turn_outcome_from(session: Any, current: str) -> str:
    """Prefer the session's published outcome; keep the store's if it has none.

    ``observe_event`` writes ``last_turn_outcome`` onto the store from the
    emitted ``AgentEndEvent``. ``refresh_from_session`` then copies the
    session's fields over the store — and a reduced test double (or a
    runtime that has not yet grown the attribute) would wipe a just-written
    value back to ``""``, which a rebinding viewer treats as aborted.
    """
    if not hasattr(session, "_last_turn_outcome"):
        return current if current in ("completed", "aborted", "error") else ""
    raw = str(getattr(session, "_last_turn_outcome", "") or "")
    return raw if raw in ("completed", "aborted", "error") else ""


def _last_turn_cut_off_from(session: Any, current: str) -> str:
    """The session's published cut-off reason, or the store's, or ``""``.

    The twin of :func:`_last_turn_outcome_from`, and needed for the same reason:
    ``refresh_from_session`` copies the session's fields over the store, and a
    reduced test double (or an older runtime) without the attribute would
    otherwise wipe a reason ``observe_event`` had just written — leaving a
    rebinding viewer to synthesise a cause it could have named.
    """
    if not hasattr(session, "_last_turn_cut_off"):
        return current
    return str(getattr(session, "_last_turn_cut_off", "") or "")


def _label(spec: Any) -> str:
    if spec is None:
        return ""
    return f"{getattr(spec, 'provider', '')}/{getattr(spec, 'model_id', '')}".strip("/")


_STATE_FIELD_ADAPTERS: dict[str, TypeAdapter[Any]] = {}


def _validate_state_field(key: str, value: Any) -> Any:
    """Validate one changed field without rebuilding the unrelated state."""
    field = FrontendSessionState.model_fields.get(key)
    if field is None:
        raise ValueError(f"unknown frontend state field: {key}")
    adapter = _STATE_FIELD_ADAPTERS.get(key)
    if adapter is None:
        # The key space is the model's finite field set, so this cache is
        # intrinsically bounded and avoids rebuilding pydantic schemas per delta.
        annotation = field.annotation
        if annotation is None:
            # ``model_fields`` entries are built from class annotations, so a
            # field reaching here always carries one; the check narrows
            # ``FieldInfo.annotation``'s ``TypeForm[Any] | None`` (pydantic
            # 2.14) for the checker and refuses a field without one loudly,
            # rather than caching a NoneType adapter that rejects every value.
            raise ValueError(f"frontend state field has no annotation: {key}")
        adapter = _STATE_FIELD_ADAPTERS[key] = TypeAdapter(annotation)
    return adapter.validate_python(value)


def _field_unchanged_fast(value: Any, current: Any) -> bool:
    """Return True when ``value`` and ``current`` are provably JSON-equal.

    Avoids double ``_json_value()`` deep-conversions on unchanged scalar, Enum,
    flat scalar-dict, empty-list, and ``FrontendSpendChannels`` fields during
    ``mutate()``. Conservative on mixed types and models with custom/private
    serializers (e.g. ``Usage``) so any ambiguous case falls back to
    ``_json_value()``.
    """
    if value is current:
        return True
    val_type = type(value)
    if val_type is not type(current):
        return False
    if val_type in _IMMUTABLE_JOB_SCALARS or isinstance(value, Enum):
        return bool(value == current)
    if val_type is dict:
        if len(value) != len(current):
            return False
        for key, item in value.items():
            if key not in current:
                return False
            cur_item = current[key]
            if item is cur_item:
                continue
            item_type = type(item)
            if (
                item_type is not type(cur_item)
                or item_type not in _IMMUTABLE_JOB_SCALARS
                or item != cur_item
            ):
                return False
        return True
    if val_type is list:
        return len(value) == 0 and len(current) == 0
    if val_type is FrontendSpendChannels:
        return bool(value == current)
    return False


def _json_value(value: Any) -> Any:
    """Fully JSON-shape a candidate so equality against dumped state is real.

    ``mutate`` decides "changed" by comparing this against the state's
    ``model_dump(mode="json")``. A list of pydantic models (jobs, capabilities)
    left as model instances can NEVER equal its dict form, which made change
    detection constant-true and published a sequence-consuming frame on every
    no-op refresh — so recurse into containers, not just the top level.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if hasattr(value, "__dict__"):
        return copy.deepcopy(value.__dict__)
    return copy.deepcopy(value)


def ask_wire(session: Any) -> tuple[list[dict[str, Any]] | None, int | None]:
    """The session's queued asks on the wire: ``(rows | None, tally | None)``.

    A live-but-empty queue is ``(None, 0)`` — rows absent, tally present — and
    a runtime that cannot answer at all is ``(None, None)``; the split is the
    WIRE FIX's capability contract, spelled out below.

    Both conversation publishers (``Session.publish_ask_state`` and the runtime
    projection refresh) use the same fold. The durable index is a separate view:
    native Team Bridge requests stay available to the Requests inbox without
    becoming conversation cards or contributing to ``asks_open`` here.

    THE TALLY IS THE OUTSTANDING SET, which is ``open`` alone: an ask settles
    once the agent is told — by its deadline (``timed_out``, #2388) or by an
    answer — and a settled row still rides the rows (a timed-out one as a
    dismissible receipt) without being counted. The queue still attributes a
    late answer, but no surface offers one (D10). The statuses live in ONE
    place (``asks.store.OUTSTANDING_STATUSES``) precisely because four surfaces
    read this rule; see that constant for why a second spelling is what
    produced a wrong count here.

    Returns ABSENCE — ``None`` — for the ROWS whenever they are not there, and
    the TALLY is the capability signal: a live queue with nothing to fold returns
    ``(None, 0)`` (rows absent, ``asks_open: 0`` present), while a runtime that
    cannot answer at all returns ``(None, None)``. The capability proxy is the
    presence of ``asks`` OR ``asks_open`` (the WIRE FIX, the cross-repo contract
    with the desktop live-trace companion in ``local-operator-ui``): a client
    deciding how to paint an ask row must be able to tell a live queued engine
    from a blocking one EVEN WHEN the queue is empty, and a row list that is
    absent whenever it is empty cannot say that. ``ask_queue()`` is the one
    authority on the liveness question (the flag AND a host that can show the
    ask), and it is asked rather than re-derived: a second spelling of the gate
    is how the wire would ship the field while the enqueue path still blocked.
    """
    from local_operator.asks import policy, store

    if not policy.enabled():
        return None, None
    factory = getattr(session, "ask_queue", None)
    if not callable(factory):
        return None, None
    try:
        queue = factory()
    except Exception:  # noqa: BLE001 — an unreadable queue publishes absence
        logger.debug("ask: could not resolve the queue for the wire", exc_info=True)
        return None, None
    if queue is None:
        return None, None
    # ``queue`` came from a duck-typed factory, so its own surface is probed the
    # same way: a host whose queue cannot fold is "nothing to say" rather than an
    # AttributeError on a per-frame path.
    folder = getattr(queue, "projection", None)
    if not callable(folder):
        return None, None
    try:
        # ``folder`` is a getattr result, so its return type is not statically
        # known to be iterable; the codebase's spelling for that is a cast.
        #
        # ``drafts=True``: the WIRE view carries the legacy path's in-flight
        # partial answers (design §4, A2 addendum) so the mirrored card advances
        # between an old client's taps. The derived INDEX deliberately does not
        # (``asks/queue._refresh``) — a durable cross-session view must not show
        # an answer that a runtime death would erase. A queue that predates the
        # parameter answers the plain call, which is the log-only view.
        #
        # ``lapsed_visible_ms``: the ``asks.lapsed_visible_for`` window
        # (decisions D8/D9), read per publish so a changed setting reaches the
        # rows AND the tally below together — no surface may count an ask it no
        # longer shows. Read off the queue, because the queue knows the config
        # directory its log lives under.
        window = getattr(queue, "lapsed_visible_ms", None)
        options: dict[str, Any] = {"drafts": True}
        if callable(window):
            options["lapsed_visible_ms"] = window()
        try:
            rows = [dict(row) for row in cast("Any", folder(**options, conversation_only=True))]
        except TypeError:
            # A pre-flag queue may still support drafts and the lapsed window.
            # Its fold may already be capped, but never publish its native rows.
            try:
                legacy_rows = folder(**options)
            except TypeError:
                legacy_rows = folder()
            rows = [dict(row) for row in cast("Any", legacy_rows)]
            rows = [row for row in rows if not store.is_native_bridge_request(row)]
    except Exception:  # noqa: BLE001 — the same rule: absence, never a false zero
        logger.debug("ask: could not fold the queue for the wire", exc_info=True)
        return None, None
    if not rows:
        # THE TALLY RIDES EVEN WITH NOTHING TO FOLD (the WIRE FIX). A live queue
        # whose log folds to zero rows publishes ``asks_open: 0`` and keeps
        # ``asks`` absent: the rows stay ABSENT both because an empty list costs
        # a key with no content to carry and because old clients read only
        # ``asks`` and must keep seeing today's view — while the ~30 B tally is
        # what a new client reads as "the queued engine is live here", the
        # signal that decides its settle-only ask-row paint. Only a runtime
        # that CANNOT answer (every branch above: flag off, no host, an
        # unreadable queue) publishes neither field, which is the distinction
        # this return keeps.
        return None, 0
    outstanding = sum(1 for row in rows if store.is_outstanding(row.get("status")))
    return rows, outstanding


def _todo_state(session_id: str) -> list[TodoPhaseState]:
    try:
        from local_operator.tools.builtin import todo_snapshot

        raw = todo_snapshot(session_id)
    except Exception:
        return []
    phases: list[TodoPhaseState] = []
    for phase in raw or []:
        if "items" in phase:
            phases.append(TodoPhaseState.model_validate(phase))
        else:
            phases.append(TodoPhaseState(name="Todos", items=[TodoItemState.model_validate(phase)]))
    return phases


def _wake_state(scheduler: Any) -> list[WakeState]:
    """The session's VISIBLE wake rows.

    The scheduler owns both kinds; patience waits are hidden internal timers
    and must never reach a frontend (§8.2.2 item 5). The desktop renders
    exactly this list — ``canonical.frontend.wakes`` drives the composer wake
    chip AND the run pane's Wakes section — so filtering here is what keeps
    "no badge, no listing" true on a routable surface (agent review round 1,
    R1). One shared filter with every other human surface
    (``wakes.store.scheduled_rows``).
    """
    try:
        from local_operator.wakes.store import scheduled_rows

        return [
            WakeState.model_validate(schedule.model_dump())
            for schedule in scheduled_rows(list(getattr(scheduler, "schedules", None) or ()))
        ]
    except Exception:
        return []


def _monitor_state(scheduler: Any) -> list[MonitorState]:
    """The scheduler's rows through its OWN index projection.

    ``index_rows()`` is the one place the spec and its health counters are
    joined for a derived reader (§10.2), and the index file a cold process
    reads is written from it — so the live payload and the on-disk row cannot
    disagree about a monitor's shape. Unreadable is empty, like ``_wake_state``:
    a status surface must not be able to take the state build down.
    """
    try:
        return [MonitorState.model_validate(row) for row in scheduler.index_rows()]
    except Exception:
        return []


def _mcp_state(manager: Any, startup: Any) -> list[McpServerState]:
    names: set[str] = set()
    failures = dict(getattr(startup, "failures", {}) or {})
    if manager is not None:
        try:
            names.update(manager.get_all_server_names())
        except Exception:
            pass
    names.update(getattr(startup, "configured", ()) or ())
    values = []
    for name in sorted(names):
        status = "failed" if name in failures else "disconnected"
        if manager is not None:
            try:
                status = str(manager.get_connection_status(name) or status)
            except Exception:
                pass
        values.append(McpServerState(name=name, status=status, error=failures.get(name)))
    return values


def _aggregate_usage(usages: list[Usage]) -> Usage:
    last_context = next(
        (u.context_tokens for u in reversed(usages) if u.context_tokens is not None), None
    )
    components: list[Usage] = []
    for usage in usages:
        components.extend(
            component.model_copy(deep=True) for component in (usage.cost_components or [usage])
        )
    return Usage(
        input_tokens=sum(u.input_tokens for u in usages),
        output_tokens=sum(u.output_tokens for u in usages),
        cache_read_tokens=sum(u.cache_read_tokens for u in usages),
        cache_write_tokens=sum(u.cache_write_tokens for u in usages),
        # Same contract as ``cache_write_tokens`` above: the TTL split folds
        # wherever the write count does, or the frontend's split would read
        # as the first call's value only (see ``Usage.cache_write_1h_tokens``).
        cache_write_5m_tokens=sum(u.cache_write_5m_tokens for u in usages),
        cache_write_1h_tokens=sum(u.cache_write_1h_tokens for u in usages),
        reasoning_tokens=sum(u.reasoning_tokens for u in usages),
        reasoning_tokens_reported=bool(usages) and all(u.reasoning_tokens_reported for u in usages),
        context_tokens=last_context,
        cost_components=components,
        billing_basis=(
            components[0].billing_basis
            if components
            and all(c.billing_basis == components[0].billing_basis for c in components)
            else None
        ),
        funding=(
            components[0].funding
            if components and all(c.funding == components[0].funding for c in components)
            else None
        ),
        account_ref=(
            components[0].account_ref
            if components and all(c.account_ref == components[0].account_ref for c in components)
            else None
        ),
    )


def _replayed_context_change(
    state: FrontendSessionState, receipt_context: int | None
) -> dict[str, Any]:
    """The occupancy change a REPLAYED session receipt may make, or ``{}``.

    Both replay sites (``refresh_from_session``'s generic refresh and
    ``refresh_restored_usage``'s spend republish) used to install
    ``restored_usage()``'s context figure with their own arithmetic; the second
    had no guard at all. This is that rule, in one place, and it is deliberately
    NOT "copy the receipt":

    * A receipt equal to the one ``state.last_usage`` already holds carries no
      information: the reading is already at that receipt's own value, or
      ABOVE it at a settled compaction estimate that must stand until a call
      that knows about the pass reports. Installing it anyway is how a
      spend-correction republish repainted the pre-compaction count (404.9k)
      over the settled post-pass one (148.0k), and how every message boundary
      reverted the fresh receipt the event fold had just painted to the older
      one the session held. The session's ``_last_usage`` advances in step
      with the folded receipts (see ``Session._emit``) and with off-record
      accruals (``Session._adopt_off_record_usage``), so a DIFFERENT receipt
      here genuinely is newer.
    * A receipt with no context number says nothing about occupancy (a wire
      that reported only input/output), so it may not blank or move the
      reading.
    * A different receipt is a newer call and wins outright, with
      ``context_is_estimate=False``.
    """
    if not receipt_context:
        return {}
    current_receipt = state.last_usage.context_tokens if state.last_usage is not None else None
    if receipt_context == current_receipt:
        return {}
    return {"context_tokens": receipt_context, "context_is_estimate": False}
