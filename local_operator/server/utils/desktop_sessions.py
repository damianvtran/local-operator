"""HTTP viewers of canonical runtimes, never a second execution host.

One bridge is shared by concurrent HTTP operations and event subscribers. Its
receipt sequence is deliberately independent of the runtime's frontend revision:
a snapshot covers paint state, not semantic receipts such as steering delivery.
The last reader detaches; neither socket disposal nor HTTP shutdown stops work.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import contextlib
import copy
import functools
import json
import logging
import math
import os
import re
import sqlite3
import sys
import tempfile
import threading
import time
import uuid
import weakref
from collections import OrderedDict, deque
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Final, Literal, TypeVar, cast

from anyio import CancelScope
from fastapi import HTTPException
from pydantic import BaseModel
from pydantic_core import to_jsonable_python as _pydantic_to_jsonable

from local_operator import resume as _resume_mod
from local_operator.agent_avatar import session_row_fields
from local_operator.fork import fork_instant
from local_operator.harness.jobs import TRAJECTORY_SEQ_KEY

# The row-visibility predicate lives in ``harness/rows.py`` beside the three row
# predicates it composes, because a SECOND caller arrived with the peer-stored
# history read: the owner's relay serves those rows over ``net_session_history``
# and must drop the same three classes, and the network layer must not import this
# HTTP-layer module to do it. Imported here and re-exported under its old name so
# every existing caller and test stays put; there is ONE definition, in the
# host-free module (see its docstring).
from local_operator.harness.rows import visible_transcript_rows  # noqa: F401
from local_operator.harness.rows import is_internal_transcript_notice
from local_operator.harness.types import (
    HistoryDeltaEvent,
    ModelSpec,
    SupplementProgressEvent,
    Usage,
)
from local_operator.i18n.keys import wire_errors_desktop as _wd
from local_operator.resume import (
    GOAL_SIDECAR_NAME,
    ORIGIN_AGENT_CONFIG,
    ORIGIN_COMPUTER_COPILOT,
    ORIGIN_SUBAGENT,
    SessionRow,
    bind_session_attachment,
    is_user_session,
    mark_session_origin,
    read_session_attachment,
    session_origin,
    session_preview,
)
from local_operator.server.models.desktop_sessions import AdmissionStatus, MoveReceipt
from local_operator.server.retire import RETIRING_MESSAGE, DaemonRetiring
from local_operator.server.serve_qos import prioritize_worker_thread
from local_operator.server.utils.attention_coordinator import (
    AUTHORITATIVE_INTERVAL_S,
    AttentionCoordinator,
)
from local_operator.server.utils.executors import (
    run_background,
    run_interactive,
    run_mesh,
    run_open_meta,
    run_search,
    run_snapshot,
)

# The derived per-session index behind the checkpoint rail (design D1/D8/D9):
# one module owns the scan, its cache and its invalidation, and this adapter is
# only the door. Imported as a module so tests can drive its decision paths off
# the bridge without a second seam.
from local_operator.session import compression, index_read_model, open_io, open_trace
from local_operator.session import row_clip as _row_clip
from local_operator.session import transcript_find, transcript_index

# The pin store is the sidebar's OWN module, reused rather than re-implemented —
# for the reason the `move_targets` import above cites, which is also that
# module's stated model: it imports no Textual, so a non-Textual frontend can
# read the pins without a terminal. A second pin format here would be two
# surfaces disagreeing about which conversations are pinned, and the file would
# have two writers with two sets of rules for the cap and the prune.
# `tests/unit/test_import_graph.py` pins the absence of `textual`/`rich` on this
# module's own import graph, so the reuse cannot quietly start costing the
# server a terminal stack.
#
# ``set_pin`` is aliased only because this adapter's own method of that name is
# the caller's entry point; the store function stays the single writer.
from local_operator.session.archived import ARCHIVED_FILE
from local_operator.session.archived import set_archived as set_session_archived
from local_operator.session.attached import (
    DESKTOP_CONTROL_ATTACH_S,
    READ_ATTACH_BUDGET_S,
    READ_FIRST_FRAME_GRACE_S,
    AttachedSession,
)
from local_operator.session.attachments import ATTACHMENTS_DIRNAME, AttachmentStore
from local_operator.session.attention import (
    BULK_RECEIPT_SESSION_ID_RE,
    AttentionStore,
    ReceiptTarget,
    acknowledge_session_receipt,
)
from local_operator.session.catalog import (
    CATALOGUE_SORT_ACTIVITY,
    DECORATION_ATTENTION,
    CatalogueScope,
    ScopeCensus,
)
from local_operator.session.catalog import (
    _memoized_binding as _catalog_memoized_binding,
)
from local_operator.session.catalog import catalogue_page
from local_operator.session.cleanup import delete_session
from local_operator.session.cold_model import resolve_birth_effort
from local_operator.session.condensed_page_cache import (
    CondensedPageMeta,
    condensed_page_cache,
    size_condensed_page,
)
from local_operator.session.condensed_reader import (
    CONDENSED_DEFAULT_LIMIT,
    CONDENSED_HISTORY_MAX_WIRE_BYTES,
    CONDENSED_MAX_LIMIT,
    CONDENSED_SNAPSHOT_MAX_WIRE_BYTES,
    SPAN_DEFAULT_LIMIT,
    SPAN_DEFAULT_MAX_BYTES,
    read_condensed_page,
    read_history_span,
)

# The merge taxonomy the subscriber fold shares with the runtime's own queue
# fold. Imported from the zero-import leaf module rather than re-spelled here:
# two spellings of "which frames are one stream" is exactly how the two folds
# would drift apart (see ``session/delta_merge.py``).
from local_operator.session.delta_merge import (
    mergeable_delta_key,
    mergeable_snapshot_key,
)
from local_operator.session.errors import TEAM_RESTORE_NOTICE_CODES, MoveIndeterminate
from local_operator.session.frontend_state import (
    _MODEL_CATALOGUE_LINE_LIMIT,
    JOB_TEXT_FLOOR_CHARS,
    JOB_TEXT_FRAME_BUDGET_CHARS,
    FrontendSync,
    FrontendUpdate,
    JobState,
    _bound_goal_record_in_place,
    _bound_job_text_in_place,
    _bound_launch_ids_across_jobs,
    _bound_launch_prompts_across_jobs,
    _bound_model_catalogue_in_place,
    _bound_peer_cycle_display_in_place,
    _bound_usage_diagnostics_in_place,
    _elide_derivable_launch_id_in_place,
    _elide_row_facts_in_place,
    _frame_line_bytes,
    _FrozenMapping,
    _FrozenSequence,
    _wire_value,
    _yield_asks_when_the_frame_has_no_room,
    _yield_pending_gates_when_the_frame_has_no_room,
    _yield_spend_channels_when_the_frame_has_no_room,
    attach_frame_attention,
    bound_ask_snapshot_in_place,
    bound_delta_rows_in_place,
    bound_usage_delta_in_place,
    job_trajectory_wire_value,
    sync_wire_payload,
)
from local_operator.session.inline_ui import (
    inline_ui_image_grid_opt_in,
    inline_ui_opt_in,
    inline_ui_provider_login_opt_in,
)
from local_operator.session.last_user import last_user_at
from local_operator.session.list_signal import session_list_epoch_path
from local_operator.session.model_selection import session_uses_test_hosting
from local_operator.session.open_frame import (
    OPEN_FRAME_MAX_BYTES,
    OPEN_FRAME_MAX_EXTRA_ROWS,
    OPEN_FRAME_MAX_RAW_PAGES,
    OPEN_FRAME_MAX_ROWS,
    OPEN_FRAME_SNAPSHOT_BUDGET_S,
    StripMemo,
    align_page,
    attention_started_info,
    build_frame,
    find_preceding_job_result_index,
    find_preceding_job_result_match,
    invocation_boundary_action,
    late_index_stop,
    page_seq_bounds,
    paintable,
    served_bytes,
    stamp_invocation_starts,
    strip_entry,
    tail_head_reachable,
)
from local_operator.session.page_cache import load_transcript_page

# The ownership stamp and the local default: read once per row to publish the
# mesh's placement fields, and imported at module level because this module
# already carries the whole desktop bridge (mesh-session-mobility.md §9.2).
from local_operator.session.placement import local_placement, read_stamp
from local_operator.session.restored_rows import record_field
from local_operator.session.retention import (
    ATTACHMENT_SIDECAR_FILENAME,
    COMPUTER_SHAPE,
    DESKTOP_MARKER_NAME,
    DESKTOP_PURPOSE_KEY,
    DESKTOP_SHAPE_KEY,
    read_desktop_purpose,
    read_desktop_shape,
    session_activity,
)
from local_operator.session.roster_sidecar import SUBAGENT_ROSTER_SIDECAR
from local_operator.session.row_clip import (
    bound_history_entries,
    canonical_row_bytes,
    clip_row,
    resolve_ref,
    row_range,
)
from local_operator.session.runtime import registry
from local_operator.session.runtime.inline_ui_egress import (
    _MAX_SIDECAR_BYTES as _MAX_INLINE_UI_SIDECAR_BYTES,
)
from local_operator.session.runtime.inline_ui_egress import (
    InlineUiEvents,
    attach_journal_inline_ui,
    filter_desktop_image_grid,
    filter_desktop_provider_login,
    fit_optional_carrier,
    journal_inline_ui,
    partition_optional_carrier,
    restore_optional_carrier,
    strip_durable_inline_ui_nulls,
    without_desktop_inline_ui,
)
from local_operator.session.runtime.types import JOURNAL_ORDER_EVENT, SERVE_RUN_DIRNAME
from local_operator.session.session_search import SessionMatch, search_store
from local_operator.session.temporary import CHANGES_NAME as _TEMPORARY_CHANGES_NAME
from local_operator.session.temporary import STATE_NAME as _TEMPORARY_STATE_NAME
from local_operator.session.temporary import (
    TOMBSTONES_NAME as _TEMPORARY_TOMBSTONES_NAME,
)
from local_operator.session.temporary import RowProjector as _TemporaryRows
from local_operator.session.transcript import (
    ENTRY_MESSAGE,
    TRANSCRIPT_FILENAME,
    _entry_to_message,
    _page_source_signature,
    custom_type_proven_absent,
    read_appended_entries_since,
    read_entry_by_id,
    read_latest_custom,
    validate_page_request,
)
from local_operator.supplements.contract import supplement_read_options

# The move shares the TUI's own `/move` machinery rather than a second resolver:
# `expand_path` resolves a relative target against the SESSION's directory and
# keeps symlinks, which is the rule a move must follow (`resolve_working_directory`
# below deliberately resolves against THIS process's cwd, which is right for
# `sessions.create`, whose session does not exist yet, and wrong for a move).
# The module is widget-free by design, so a non-Textual frontend can reuse it.
from local_operator.tui.move_targets import (
    expand_path,
    format_label,
    remember_recent,
    validate_target,
)
from local_operator.tui.sidebar_pins import PINS_FILE, read_pins
from local_operator.tui.sidebar_pins import set_pin as set_sidebar_pin

_DEFAULT_READ_SESSION_ATTACHMENT = read_session_attachment

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    # Import-time only, so the server module's own import graph gains nothing at
    # runtime: the class is needed to NAME what the trajectory count is taken on
    # (see ``DesktopSessionBridge._owner_connection``), and ``AttachedSession``
    # already reaches this module's graph through ``session.attached``.
    from local_operator.mobile.attach_client import AttachClient
    from local_operator.tools.diff_archive import DiffBindingReadOptions

#: The page ceiling one child read may ask for, in ONE place. The route declares
#: it on the wire (FastAPI answers a bigger ``limit`` with 422 before the
#: handler runs) and the adapter refuses a direct caller the same way, so the
#: sentence and the number cannot drift apart (review round 1, R1-6).
CHILD_PAGE_LIMIT = 500

SESSION_ID = re.compile(r"^[a-f0-9]{12}$")

#: A JOB id. Byte-identical to :data:`SESSION_ID` on purpose rather than by
#: coincidence — the job manager mints ids as ``uuid.uuid4().hex[:12]`` — and
#: kept as its own NAME so the two questions stay legible at the call site:
#: "is this a session directory" and "is this a job row" are different
#: questions, and the child reader's route asks the second one.
JOB_ID = SESSION_ID

#: The job type whose children record a trajectory (``harness/subagent.py``
#: materialises ``job.trajectory`` for exactly these) and therefore the only
#: type the child reader's live window can follow. Named rather than inlined
#: because the desktop side asks the question in two places — the route adapter
#: and the ``unsupported`` answer — and a second spelling would let them
#: disagree about which jobs are followable.
SUBAGENT_JOB_TYPE = "task"
REPLAY_COUNT = 256
REPLAY_BYTES = 8 * 1024 * 1024

#: The internal frame type ``publish`` queues IN PLACE OF a frame no subscriber
#: queue can carry (wire size above :data:`REPLAY_BYTES`). Never sent as such:
#: ``events`` turns it into an in-band ``gap`` followed by a fresh ``snapshot``
#: on the SAME connection.
#:
#: WHY A RESYNC AND NOT THE FRAME. A frame larger than the whole per-subscriber
#: budget can never be queued, so the old path disconnected EVERY opened viewer
#: at once (QA Q2 on #4012: one ~37 MB ``history_delta`` cut all three streams
#: with ``subscriber overflow``), and the desktop relay would cut the stream on it anyway
#: (``MAX_FRAME_BYTES``, 8 MiB, ``local-operator-ui`` ``src/main/desktop-stream.ts``).
#: The snapshot already restates the state such a frame carries -- the bounded
#: history page plus ``frontend`` -- and the paged history route serves the rest.
#:
#: WHY THE CURRENT APP NEEDS NO CHANGE: the renderer's ``gap`` arm
#: (``use-canonical-session.ts``) clears the receipt mark and the painted frontend
#: and shows "reconnecting" while keeping the transcript's rows; the ``snapshot``
#: that follows is then accepted on the cleared mark and sets the pane ``live``.
#: That is exactly the pair a reconnect after an overflow delivers, minus the
#: ``open`` frame (which only re-states the subscription id this connection still
#: holds) -- and without dropping presence, the dwell or the connection.
RESYNC_MARKER = "resync"

#: The largest frame a subscriber-queue fold may produce. A MERGE THAT WOULD
#: NOT FIT IS REFUSED (both frames stay, in order), because a frame
#: past this ceiling stops being one the stream's consumers are built to carry:
#: the runtime's own compaction refuses above its ``_MAX_LINE_BYTES`` (1 MiB,
#: the same value here) and the desktop relay silently drops anything past
#: ``MAX_FRAME_BYTES`` (8 MiB, ``local-operator-ui`` ``src/main/desktop-stream.ts``)
#: -- a silent drop would strand the client's receipt cursor, which is the one
#: failure both folds exist to avoid. Deliberately far under that ceiling.
MERGE_CAP_BYTES = 1 << 20
SUBSCRIBER_COUNT = 32
BRIDGE_COUNT = 64
#: Evicted bridges that may still be closing before an open waits for one of them.
#: They sit outside ``BRIDGE_COUNT``, so without a bound a client opening many
#: conversations while closes are slow piles up facades with no limit. Real
#: switching was never seen with more than one closing at a time (PR #5647 review,
#: 12 concurrent switchers), so an ordinary open does not reach this.
RETIRING_BRIDGE_MAX = 8
#: How long a BACKGROUND read that would cold-build a bridge yields to an
#: interactive ``/events`` open still building its first frame, before it runs
#: anyway. See :meth:`DesktopSessions.hold_interactive_open` for the measurement.
#: The bound exists so a nonstop run of clicks (or a leaked hold) can only
#: DELAY a background reader, never starve it: the 12 traced opens on v0.113.1
#: took 7-2889 ms entry->snapshot (median 643), so 2 s covers all but the one
#: open that was itself stretched by the contention this removes.
INTERACTIVE_ADMISSION_WAIT_S = 2.0

#: How long a READ waits for its attach when the conversation is ANOTHER DEVICE'S.
#:
#: ``AttachedSession.READ_FIRST_FRAME_GRACE_S`` (50 ms) is the right envelope for a
#: LOCAL session and the wrong one for a remote one, which is why this exists
#: beside it rather than replacing it: a local read has already answered from the
#: journal on this disk, so waiting buys nothing, while a peer's transcript has no
#: local copy at all — 50 ms there is a first paint with nothing in it, and the
#: renderer pays a second round trip (``/history``) to reconcile. Sized to the read
#: attempt's own budget (``READ_ATTACH_BUDGET_S``): the same envelope the attempt
#: lives inside, so a snapshot waits at most as long as the dial it is waiting for.
#: A peer that does not answer inside it gets the cold paint and the ``attaching``
#: flag exactly as before.
REMOTE_READ_FIRST_FRAME_GRACE_S = READ_ATTACH_BUDGET_S

#: How long ``POST /warm`` will wait for the owner to ANSWER before it declines
#: to call the session warm (``DesktopSessionBridge.warm``).
#:
#: WHY THIS EXISTS AT ALL. The receipt used to be ``if not remote.is_cold: return
#: "warm"``, and ``is_cold`` is a purely LOCAL predicate
#: (``session/attached.py``): a viewer whose socket is still open reads live even
#: when the owner is frozen, because a SIGSTOPped process sends no FIN and
#: nothing the viewer can read locally changes. Measured on the in-tree rig with
#: the owner SIGSTOPped, 4/4 rows answered ``200 {"state": "warm"}`` while the
#: truth took a ``POST /messages`` and 15.0-15.6 s to surface. A fast wrong answer
#: is worse than a slow honest one, because the slowness at least signals that
#: something is wrong.
#:
#: ONE SECOND, not the 15 s an ack would otherwise allow. A healthy owner answers
#: ``ping`` synchronously — the op is exempt from the runtime's op chain
#: precisely so a health probe is not queued behind mutations
#: (``session/runtime/server.py`` ``_UNCHAINED_OPS``) — so the honest case costs
#: a round trip on loopback and the dishonest case is bounded well inside the two
#: seconds the not-stale contract requires a viewer to learn the truth in. A
#: budget near ``ACK_TIMEOUT_S`` would turn every stopped-owner warm into a
#: 15 s hang on the first keystroke, which is the failure mode this route's
#: "first keystroke must feel instant" design is built to avoid.
WARM_VERIFY_BUDGET_S = 1.0

#: How many recent one-shot announcements a bridge remembers by correlation id
#: (see ``DesktopSessionBridge.publish_once``). Sized like the other bounded
#: memories on this path rather than derived from a measurement: the window only
#: has to outlast a client's retry of ONE submit, and the cost of being wrong is a
#: duplicate NOTICE, never a duplicate turn — the turn's own at-most-once guard is
#: the receipt journal and the runtime's ``command_id`` reservation.
ANNOUNCED_ADMISSION_HISTORY = 64

#: The two session-stream frames that BOOKEND a submit's admission, published by
#: ``DesktopSessions.announce_admission`` / ``announce_admission_failure``. They
#: live here, beside the other frames this layer composes (``attention``,
#: ``notification``, ``frontend.replace``), because the pool is what gives them
#: their one property: a session-scoped frame delivered to whatever viewer is
#: attached, acquired without a bridge and so without spawning anything.
#:
#: THE PAIR IS THE POINT. ``admission.accepted`` is emitted BEFORE the engage,
#: so every refusal that follows — an unreachable runtime, an owner that leaves
#: mid-admission, a daemon that latches — lands with an acknowledgement already
#: on the viewer's stream; a viewer (or a second viewer, from the replay) that
#: never receives the outcome holds a promise that does not resolve. Both frames
#: carry the caller's own ``request_id``, so a renderer correlates them with each
#: other and with the HTTP receipt.
#:
#: WHAT ``admission.accepted`` CLAIMS, EXACTLY, because a frame a renderer paints
#: as success must not overstate: this host has RECORDED the request and has
#: started engaging a runtime for it. It is NOT the runtime's acknowledgement —
#: that is the HTTP receipt (``status: admitted``), which may be seconds away —
#: and it does not promise the turn ran.
#:
#: BOTH ARE DELIVERED THROUGH THE BRIDGE rather than as a bespoke write, which is
#: what makes them idempotent on reconnect: each takes the bridge's own monotone
#: ``seq`` and enters its replay buffer, so a viewer that reconnects with the
#: epoch and cursor of the connection it lost receives each exactly once instead
#: of not at all. (A FRESH attach replays nothing by design — ``events`` gaps a
#: subscriber that supplies no epoch — and gets the snapshot instead; these frames
#: are about a reconnect mid-admission, which is exactly the case the replay
#: covers.)
#:
#: AND EACH IS BOUNDED, in two ways a reader should not have to reverse-engineer:
#: at most once per request id PER BRIDGE (``publish_once``,
#: ``ANNOUNCED_ADMISSION_HISTORY``), and only for the life of the attachment —
#: the bridge's replay is cleared on an epoch change, so a viewer that arrives
#: after the session went cold reads the durable transcript and the receipt
#: instead. Neither is a durable record of anything.
ADMISSION_ACCEPTED_FRAME = "admission.accepted"
ADMISSION_FAILED_FRAME = "admission.failed"
FAILED_ADMISSION_STATUS: AdmissionStatus = "failed"

#: The BRIDGE's subscription lease: what the renderer renews with a heartbeat,
#: and how long a bridge-backed warm intent lives with no beat behind it.
#:
#: NOT the runtime's lifetime, which is the runtime-side
#: ``DESKTOP_WATCH_LEASE_S`` (``session/runtime/types.py``), read a third time by
#: the dial (``attached.py::_dial``). The two are 45 s by agreement rather than by
#: construction, and since a live visible lease now CREATES the runtime, a
#: mismatch is not cosmetic: if this one were raised alone the bridge would keep
#: a lease it calls live while the reaper had already stopped counting the
#: viewer, so the warmed runtime would idle out under a window still waiting to
#: use it. Change them together, or make one derive from the other (review round
#: 1: the architect's cross-reference nit on these two constants).
WATCH_TTL = 45.0

#: How long a bridge outlives its last viewer's transport, in seconds.
#:
#: THE PROBLEM IT SOLVES: the desktop stream is the bridge's only reference
#: (``DesktopSessions.session`` acquires before the headers and releases in its
#: ``finally``), so a transport break is a detach, and a detach disposes the
#: facade and rotates the epoch -- i.e. a full repaint on a reconnect the client
#: makes ~500 ms later. This window keeps the bridge working ACROSS that break,
#: which is what turns the reopen's ``gap:false`` into a statement the replay can
#: actually honour instead of a promise the bridge cannot keep.
#:
#: SIZED AGAINST THE CLIENT'S OWN BUDGET, not chosen: the renderer retries at
#: 500, 1000, 2000, 4000, 8000, 8000 ms (``local-operator-ui``
#: ``use-canonical-session.ts``), and 20 s covers its first five attempts
#: (cumulatively 15.5 s) with margin while staying strictly inside ``WATCH_TTL``
#: below -- one presence assertion carries the whole window, so a dwell longer
#: than the lease would let presence lapse mid-window.
#:
#: ZERO MEANS "NO DWELL", AND IT IS CONTRACT RATHER THAN A TEST HOOK. At zero the
#: subscription is popped and the last release detaches, in the same call, byte
#: for byte the old behaviour -- no task is created, ``dwelling`` is never set,
#: and there is no window in which ``_evictable`` says no. Every existing test
#: that asserts "the last release detaches" is written against this value, and
#: ``tests/unit/server/test_desktop_stream_dwell.py`` is what makes it a contract
#: rather than a convention.
RECONNECT_DWELL_S = 20.0

#: Bounded passive live bridge residency for switched-away LOCAL sessions whose
#: runtime is already attached (``not remote.is_cold``).
#:
#: After ``RECONNECT_DWELL_S`` expires, the dwelling subscription is popped and
#: ``refresh_watch()`` drops ``visible`` and ``can_notify`` to ``False`` so the
#: bridge NEVER holds the desktop watch lease or pins an idle runtime alive.
#: Retaining the passive ``AttachedSession`` socket and bridge epoch for up to
#: 5 minutes lets tab revisits reuse the live state and replay ring buffer
#: (enabling zero-snapshot ``delta_resume=1``) while staying evictable under
#: ``BRIDGE_COUNT`` LRU pressure. Disabled whenever ``RECONNECT_DWELL_S <= 0``.
PASSIVE_LIVE_DWELL_S = 300.0

#: How many idle cold desktop facades the pool keeps built AHEAD of the next
#: open (bounded LRU, most-recently-relevant first). A cold facade is the
#: single largest stage of a cold open's preheader (``facade_ms`` 475-1,170 ms
#: in the field), so building the likely-next sessions in the background moves
#: that work off the click. Bounded because each warm facade holds its
#: restored frontend state; an entry is dropped (and its facade disposed) as
#: soon as a viewer acquires it, and a candidate may replace a lower-priority
#: entry at this cap. The head is bounded: the sidebar's pin store holds up to
#: ``PINS_LIMIT`` (50) rows and the candidate window is
#: ``WARM_FACADE_CANDIDATE_LIMIT`` (16), so this covers the first bounded
#: pinned/visible slice, not an unbounded pin list.
WARM_FACADE_LIMIT = 8

#: How many vacant warm slots may be PROTECTED for user-action focus entries
#: (last-viewed / cold click). Half the LRU always stays available to
#: sidebar-list candidates: without this cap, viewing enough sessions fills
#: every slot with protected focus entries and silently starves the list.
WARM_FACADE_FOCUS_LIMIT = WARM_FACADE_LIMIT // 2

#: How long after becoming focus-protected a warm entry keeps that priority.
#: Older viewed entries are demoted to list priority (still warm, now
#: evictable by a current list candidate) instead of pinning the slot forever.
WARM_FACADE_FOCUS_TTL_S = 120.0

#: How many ordered session ids one schedule request may contribute (the warm
#: LRU's capacity plus a bounded look-ahead so resident/running rows skipped by
#: the queue do not starve the rows behind them). Both the list route and the
#: queue use this cap, so no poll can grow the candidate pool without bound.
WARM_FACADE_CANDIDATE_LIMIT = WARM_FACADE_LIMIT * 2

#: Settle delay before a background prewarm builds: the sidebar list response
#: and the detaching stream that scheduled it must land first, and the first
#: paint must stay uncontested.
WARM_FACADE_DELAY_S = 0.25

#: How long after an interactive ``/events`` view's stream ENDED a session
#: still counts as recently viewed for the after-detach warm rebuild. Stamped
#: at stream end (not only at open: a long-lived stream would otherwise age
#: out before its own detach) and sized to cover the passive live dwell
#: (``PASSIVE_LIVE_DWELL_S``) plus the reconnect dwell with room for a slow
#: teardown.
WARM_FACADE_VIEW_WINDOW_S = PASSIVE_LIVE_DWELL_S + RECONNECT_DWELL_S + 60.0

#: Maximum unread journal suffix scanned to bridge a ``[cold_snapshot, bind]``
#: gap or same-inode append during snapshot assembly.
COLD_GAP_MAX_BYTES: Final = 4 * 1024 * 1024

#: Cache-key suffix for a stale-witness condensed page kept in the append slot.
#: Its witness is the journal signature in the page's own append anchor, so the
#: next stale read of the same request can reuse or extend it across an append.
_APPEND_CACHE_KEY: Final = "__condensed-append__"

#: How often the dwell re-reads the module clock before it lets go.
#:
#: The dwell is deadline-driven rather than one ``asyncio.sleep`` precisely so
#: its expiry is observable from an INJECTED clock: the desktop-session tests
#: already replace ``module.time`` with a stub, and that is the switch a test
#: uses to move a dwell into the past instead of waiting one out. Shrinking this
#: constant with it keeps such a test to a few milliseconds.
DWELL_TICK_S = 0.25

#: Pace of the lease-driven warm, in three parts, because a warm that cannot
#: succeed must not become a spawn per heartbeat.
#:
#: A heartbeat is 15 s and a lease is 45 s, so an attempt left on that cadence
#: is a child spawn every beat for a session whose runtime cannot start
#: (provider credential gone, an MCP hang, an unwritable config dir). That is
#: not a latency optimisation any more, it is an unattended loop, so a FAILED
#: attempt — one that really did try to spawn and left the viewer cold — waits
#: out ``_LEASE_WARM_BACKOFF_S`` and doubles from there to the ceiling. The
#: honest cost of the doubling is that a transient failure is not retried for
#: 30 s; the fallback is the cold bind that shipped before this feature, while
#: the alternative is a machine running out of RAM because a window is open.
#: The ceiling is not a give-up point: the loop keeps re-asking at 120 s for as
#: long as the lease lives, because that is the same intent the beat expressed,
#: at 1/120 of the rate — and it is logged, since a bind that cannot start has
#: no other surface on this path.
#:
#: An attempt that did NO WORK (the facade was in owner recovery, or an engage
#: was already in flight) is explicitly not a failure and does not spend the
#: backoff: it is retried at ``_LEASE_WARM_POLL_S``, which is what carries the
#: intent across the ~8 s recovery window that used to swallow a warm until the
#: next beat. Keep it well under a heartbeat: a click inside that window pays
#: the cold bind this feature exists to remove.
_LEASE_WARM_BACKOFF_S = 30.0
_LEASE_WARM_BACKOFF_CAP_S = 120.0
_LEASE_WARM_POLL_S = 1.0

#: How long a snapshot waits for the attention store before it answers with the
#: last known receipt state (B-F6). An uncontended read of ``attention.db``
#: is ~1 ms, so this is only ever spent against a writer holding the lock; the
#: refresh keeps going and publishes an ``attention`` frame when it lands.
ATTENTION_SNAPSHOT_WAIT_S = 0.05

#: How old a store-confirmed attention value may be and still answer the
#: snapshot's first frame without starting another read (``_attention_fresh``).
#: One authoritative poll interval: the shared coordinator confirms the store
#: on every tick (``POLL_INTERVAL_S``, 1 s) and re-checks it against the stat
#: fingerprint authoritatively every ``AUTHORITATIVE_INTERVAL_S``, and the
#: standalone poll loop re-reads the revision at the same 1 s cadence. The
#: window lets a late tick still count, while a poll that has stopped
#: confirming for longer leaves the snapshot on its own bounded read exactly
#: as before.
ATTENTION_SNAPSHOT_FRESH_S = AUTHORITATIVE_INTERVAL_S

#: One metadata observation, not a second tail read. Give a contended executor
#: a small slice of the first-frame budget; when it misses, use the ordinary
#: cursorless repair rather than holding this or any other pane on filesystem IO.
#: The slice is counted from the moment the concurrent wire build FINISHES, not
#: from when both start (``_OpeningHistoryCut.settle``): it bounds how long the
#: probe may delay the frame, never how long the build may take.
OPENING_CUT_WAIT_S = 0.035

#: Worker threads that build desktop snapshot frames (the canonical-state clone
#: plus ``sync_wire_payload``) OFF the serving event loop.
#:
#: WHY A DEDICATED, SMALL POOL rather than ``asyncio.to_thread``: the build is
#: proportional to the session (seconds for a 30 MB history with a large frozen
#: roster), and N viewers opening one huge session would otherwise park N of the
#: default executor's threads behind it -- the same pool every other route's
#: short ``to_thread`` read (attention, asks, store reads) queues on. Two
#: workers keep two different sessions' opens independent while bounding the
#: GIL share a burst of opens can take from the loop; opens of the SAME state
#: coalesce onto one build (``DesktopSessionBridge._wire_state_off_loop``).
SNAPSHOT_BUILD_WORKERS: Final = 4
_snapshot_executor: concurrent.futures.ThreadPoolExecutor | None = None


def _snapshot_pool() -> concurrent.futures.ThreadPoolExecutor:
    """The process-wide snapshot build pool, created on first use.

    Lazy so importing this module (every ``lop`` command that touches the
    desktop plane) starts no threads. The workers are NOT daemon threads: the
    interpreter joins them at exit after any queued work, so the serve's own
    stop calls :func:`shutdown_snapshot_pool`, which drops queued builds and
    lets only a running one finish (review round 1, R1-n1).
    """
    global _snapshot_executor
    if _snapshot_executor is None:
        _snapshot_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=SNAPSHOT_BUILD_WORKERS,
            thread_name_prefix="lop-desktop-snapshot",
            initializer=prioritize_worker_thread,
        )
    return _snapshot_executor


def shutdown_snapshot_pool(*, wait: bool = False) -> None:
    """Stop the snapshot pool, dropping builds still queued on it.

    Called when the desktop session host closes (``lop serve`` stopping), so
    builds nobody will read do not delay the exit; ``wait=True`` also joins the
    workers (tests use it so no pool thread outlives them). A later
    :func:`_snapshot_pool` call starts a fresh pool.
    """
    global _snapshot_executor
    executor, _snapshot_executor = _snapshot_executor, None
    if executor is not None:
        executor.shutdown(wait=wait, cancel_futures=True)


class OpenFrameTiming:
    """Monotonic stage marks for one ``/events`` open's first snapshot frame.

    WHY ALWAYS ON. ``LOP_OPEN_TRACE`` is read once at import and the desktop
    spawns the backend without it, so a live slow open has no attribution
    (``local_operator/session/open_trace.py``). This carrier is a handful of
    ``time.monotonic`` reads and float writes on a path already paying for the
    snapshot; the route logs ONE warning line from it only when the open
    crosses its slow threshold. Fields are seconds; ``None`` means the stage
    ran nowhere on this open.

    The preheader split is ``locate_s`` (session context enter -> bridge
    acquire: pool lock, cold lookup flight, cwd confirmation hop, retired-bridge
    wait), ``bridge_lock_s`` (waiting on the bridge's own lock in ``acquire``),
    ``facade_s`` (``_ensure_facade``), ``attach_s`` (the read-attach attempt
    from ``_start_read_attach`` through its grant wait) and ``subscribe_s``
    (``bridge.subscribe`` in the route). The history split is ``fork_s``
    (``_fork_metadata``), ``header_s`` (index header + companion stat),
    ``offload_queue_s`` (page-read submission -> worker start),
    ``history_worker_s`` (worker execution) and ``history_resume_s`` (worker
    completion -> coroutine resume on the loop).
    """

    __slots__ = (
        "route_at",
        "preheader_s",
        "pool_queue_s",
        "attention_s",
        "history_s",
        "snap_total_s",
        "gen_snapshot_s",
        "encode_s",
        "chars",
        "locate_s",
        "bridge_lock_s",
        "facade_s",
        "facade_cold_open",
        "attach_s",
        "subscribe_s",
        "fork_s",
        "header_s",
        "offload_queue_s",
        "history_worker_s",
        "history_resume_s",
        "history_read_s",
        "history_size_s",
        "condensed_state",
        "history_select_s",
        "history_assemble_s",
        "history_stream_s",
    )

    def __init__(self, route_at: float) -> None:
        self.route_at = route_at
        self.preheader_s: float | None = None
        self.pool_queue_s: float | None = None
        self.attention_s: float | None = None
        self.history_s: float | None = None
        self.snap_total_s: float | None = None
        self.gen_snapshot_s: float | None = None
        self.encode_s: float | None = None
        self.chars: int | None = None
        self.locate_s: float | None = None
        self.bridge_lock_s: float | None = None
        self.facade_s: float | None = None
        #: True when this open had to build (or stale-rebuild) its facade, so
        #: the route can queue the cold-click follow-up prewarm. Not a wire or
        #: ``[open-slow]`` field: internal decision input only.
        self.facade_cold_open: bool = False
        self.attach_s: float | None = None
        self.subscribe_s: float | None = None
        self.fork_s: float | None = None
        self.header_s: float | None = None
        self.offload_queue_s: float | None = None
        self.history_worker_s: float | None = None
        self.history_resume_s: float | None = None
        self.history_read_s: float | None = None
        self.history_size_s: float | None = None
        #: ``condensed_state`` of the page the open actually used (indexed /
        #: streaming), known on cache hits too, and the read's phase split.
        self.condensed_state: str | None = None
        self.history_select_s: float | None = None
        self.history_assemble_s: float | None = None
        self.history_stream_s: float | None = None


@dataclass(slots=True)
class _WireBuild:
    """One in-flight snapshot build and how many opens are awaiting it.

    ``work`` is the pool's own future (cancellable only while queued);
    ``future`` is its loop-side wrapper the waiters shield. ``waiters`` is only
    touched on the serving loop, so it needs no lock. ``queue_wait`` holds one
    element once a worker starts the build (seconds from pool submission to
    the worker picking it up), written on the worker thread and read on the
    loop after the awaited future resolves.
    """

    capture: "_WireCapture"
    work: concurrent.futures.Future[dict[str, Any]]
    future: asyncio.Future[dict[str, Any]]
    waiters: int = 0
    queue_wait: list[float] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _WireCapture:
    """Everything a snapshot frame's ``frontend`` is built from, read on the loop.

    ``reference`` is the store's canonical (never-mutated) state object; a test
    double without a store hands over its already caller-owned
    ``frontend_state``. ``attention`` is a private copy, so a receipt landing on
    the loop mid-build cannot change the dict a worker is serializing.
    """

    reference: Any
    attention: dict[str, Any]


@dataclass(slots=True)
class _ColdSnapshotCut:
    """Durable transcript watermark captured when a cold snapshot is served.

    When the local facade later finishes binding (``cold: true -> false``), the
    bridge reads only ``[offset, EOF)`` on the same inode (bounded by
    :data:`COLD_GAP_MAX_BYTES`) so rows persisted during ``[cold_snapshot, bind]``
    are emitted once as a ``HistoryDeltaEvent`` instead of silently dropped.
    """

    ino: int | None
    offset: int
    painted_ids: set[str] = field(default_factory=set)
    # Subset of ``painted_ids`` that THIS bridge seeded into
    # ``remote._message_events``. Tracked separately so intersecting a second
    # viewer's cold snapshot removes any ID no longer common to all waiting
    # cold viewers without touching IDs emitted by live events.
    seeded_ids: set[str] = field(default_factory=set)


def _read_condensed_sized(
    directory: Any,
    *,
    want_size: bool,
    phase_out: list[float] | None = None,
    phases_out: list[Any] | None = None,
    **kwargs: Any,
) -> tuple[Any, int | None]:
    """Read one condensed page in a worker and size it there for the page cache.

    Sizing a page walks its reachable objects (milliseconds on a large page), so
    keep it off the event loop just like ``page_cache._read_and_publish``.
    ``read_condensed_page`` is resolved from this module's globals so a test spy
    patching it still observes the real call. ``phase_out`` (when given) gets
    one monotonic mark after the page read so the open's worker stage can split
    the read itself from the cache-sizing walk that follows it; ``phases_out``
    receives the reader's select/assemble/stream split and answering state.
    """
    result = read_condensed_page(directory, **kwargs, phases_out=phases_out)
    if phase_out is not None:
        phase_out.append(time.monotonic())
    if want_size and result is not kwargs.get("append_previous"):
        return result, size_condensed_page(result)
    return result, None


@dataclass(slots=True)
class _OpeningHistoryCut:
    """Request-local source of the page, never a bridge cache or a wire field."""

    signature: tuple[int, int, float] | None = None
    source_is_plain: bool | None = None
    archive_generation: compression.ArchiveGeneration | None = None
    attempted: bool = False
    absent: bool = False
    appended_size: int | None = None

    def invalidated(self, directory: Path) -> bool:
        """Recheck the winning source without resolving or reading a journal."""
        is_plain = self.source_is_plain is True
        if not (self.signature if is_plain else self.archive_generation or self.absent):
            return True  # A raced reader can't certify any returned bodies.
        try:
            observed = compression.observe_transcript_source(directory, plain_only=is_plain)
        except OSError:
            return True
        if observed is None:
            return not self.absent
        name, current = observed
        if is_plain:
            assert self.signature is not None
            prev_ino, prev_size, _prev_mtime = self.signature
            if _page_source_signature(current) == self.signature:
                self.appended_size = None
                return False
            # Same-inode append-only growth leaves the read prefix valid; avoid
            # wiping active streaming panes to ``entries: [], cursor_missing: True``.
            # Inode swap (atomic replace/compaction), truncation, and same-size
            # mtime shifts still invalidate fully.
            if current.st_ino == prev_ino and current.st_size > prev_size:
                self.appended_size = current.st_size
                return False
            return True
        # A restored plain file or newly preferred codec invalidates the archive.
        return (name, compression.journal_file_stamp(current)) != self.archive_generation

    def start(self, directory: Path, executors: Any) -> asyncio.Task[bool]:
        """Begin the off-loop recheck; :meth:`settle` bounds the wait for it."""
        return asyncio.create_task(run_background(executors, self.invalidated, directory))

    @staticmethod
    async def settle(probe: asyncio.Task[bool]) -> bool:
        """The probe's verdict, or invalidated when it misses its slice.

        WHY THE CLOCK STARTS HERE, AFTER THE WIRE BUILD. The probe runs beside
        ``_wire_state_off_loop``, whose dump holds the GIL for hundreds of ms on
        a large roster (~343 ms at 2,000 jobs, ``_wire_state_of``). A deadline
        started with the build starved the few-ms stat behind it, so every open
        of a big session discarded a valid page (``test_desktop_slim_job_rows``
        open-record cells: ``invalidated`` False, ``check`` timed out). Counting
        ``OPENING_CUT_WAIT_S`` from the build's end keeps the original bound --
        the probe never delays the frame by more than that -- without making the
        verdict depend on roster size. A genuinely stalled probe still falls
        back (``test_slow_opening_cut_does_not_hold_a_sibling_snapshot``).
        """
        try:
            async with asyncio.timeout(OPENING_CUT_WAIT_S):
                return await probe
        except TimeoutError:
            return True


#: Bounded LRU caching base slim desktop job dicts by canonical frozen
#: ``JobState`` object identity. Each entry stores ``(weakref.ref(job), base)``
#: and verifies ``ref() is job`` on lookup so GC'd jobs are never pinned and
#: Python ``id()`` address reuse can never match a different instance.
_SLIM_JOB_CACHE_MAX: Final[int] = 4096
_SLIM_JOB_CACHE_LOCK = threading.Lock()
_SLIM_JOB_CACHE: OrderedDict[int, tuple[weakref.ref[Any], dict[str, Any]]] = OrderedDict()


def _fast_json_value(value: Any) -> Any:
    """Thaw frozen job containers to plain JSON-compatible Python values.

    Matches Pydantic's ``model_dump(mode="json")`` for common JSON containers
    and primitives without running ``SchemaSerializer``, falling back to
    ``model_dump`` / ``to_jsonable_python`` for exotic values (``BaseModel``,
    ``Enum``, ``datetime``, ``Path``, non-string keys, etc.).
    """
    value_type = type(value)
    if value is None or value_type is str or value_type is int or value_type is bool:
        return value
    if value_type is float:
        return value if math.isfinite(value) else None
    if value_type is _FrozenMapping:
        out: dict[str, Any] = {}
        for k, v in tuple.__iter__(value):
            if type(k) is not str:
                return _pydantic_to_jsonable(dict(tuple.__iter__(value)))
            out[k] = _fast_json_value(v)
        return out
    if value_type is dict:
        out = {}
        for k, v in value.items():
            if type(k) is not str:
                return _pydantic_to_jsonable(value)
            out[k] = _fast_json_value(v)
        return out
    if value_type is _FrozenSequence or value_type is list or value_type is tuple:
        return [_fast_json_value(item) for item in value]
    if value_type is frozenset or value_type is set:
        return [_fast_json_value(item) for item in value]
    if isinstance(value, _FrozenMapping):
        out = {}
        for k, v in value.items():
            if type(k) is not str:
                return _pydantic_to_jsonable(dict(value.items()))
            out[k] = _fast_json_value(v)
        return out
    if isinstance(value, _FrozenSequence):
        return [_fast_json_value(item) for item in value]
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return _pydantic_to_jsonable(_wire_value(value))


def _is_cacheable_slim_job(job: Any) -> bool:
    """True when ``job``'s projected fields carry only immutable/frozen values."""
    if type(job) is not JobState:
        return False
    details = job.latest_details
    if type(details) is dict:
        # An unfrozen mutable dict on ``latest_details`` could be mutated in
        # place by external code; still skip caching only when open/kept.
        settled = (
            job.queued is not True
            and job.type != "music"
            and str(job.status or "").lower() in _DESKTOP_SETTLED_JOB_STATUSES
        )
        if not settled:
            return False
    prompts = job.launch_prompts
    if type(prompts) is dict and prompts:
        return False
    return True


def _base_slim_job_dict(job: Any) -> dict[str, Any]:
    """Project one ``JobState`` directly to its pre-roster-budget slim desktop dict.

    Emits keys in exact ``JobState.model_fields`` order matching
    ``sync_wire_payload`` + ``slim_desktop_job_row`` without invoking Pydantic
    ``SchemaSerializer`` over dropped fields (``trajectory``, ``todos``,
    ``descendant_usage``, ``usage.cost_components``, ``attempt_aliases``, etc.).
    """
    if not isinstance(job, JobState):
        if isinstance(job, dict):
            return slim_desktop_job_row(job)
        dumped = _fast_json_value(job)
        return slim_desktop_job_row(dumped) if isinstance(dumped, dict) else dumped

    job_id = job.id
    job_type = job.type
    status = job.status
    queued = job.queued
    slim: dict[str, Any] = {
        "id": job_id,
        "type": job_type,
        "status": status,
    }
    if queued is True:
        slim["queued"] = True
    label = job.label
    if label:
        slim["label"] = label

    details = job.latest_details
    if details is not None:
        settled_drop = (
            queued is not True
            and job_type != "music"
            and str(status or "").lower() in _DESKTOP_SETTLED_JOB_STATUSES
        )
        if not settled_drop:
            thawed_details = _fast_json_value(details)
            if not _empty_wire_value(thawed_details):
                slim["latest_details"] = thawed_details

    error_text = job.error_text
    if error_text:
        slim["error_text"] = error_text
    result_text = job.result_text
    if result_text:
        slim["result_text"] = result_text
    model_label = job.model_label
    if model_label:
        slim["model_label"] = model_label
    context_window = job.context_window
    if context_window is not None:
        slim["context_window"] = context_window

    usage = job.usage
    if usage is not None:
        if isinstance(usage, Usage):
            slim["usage"] = {
                "input_tokens": usage.input_tokens,
                "context_tokens": usage.context_tokens,
            }
        elif isinstance(usage, (Mapping, _FrozenMapping)):
            raw_usage = _fast_json_value(usage)
            if isinstance(raw_usage, dict) and raw_usage:
                slim["usage"] = {k: v for k, v in raw_usage.items() if k in DESKTOP_JOB_USAGE_KEYS}

    direct_cost = job.direct_cost
    if direct_cost is not None:
        cost_val = _fast_json_value(direct_cost)
        if cost_val is not None:
            slim["direct_cost"] = cost_val
    start_time = job.start_time
    if start_time is not None:
        start_val = _fast_json_value(start_time)
        if start_val is not None:
            slim["start_time"] = start_val
    settled_at = job.settled_at
    if settled_at is not None:
        settled_val = _fast_json_value(settled_at)
        if settled_val is not None:
            slim["settled_at"] = settled_val
    prompt = job.prompt
    if prompt:
        slim["prompt"] = prompt
    agent_role = job.agent_role
    if agent_role:
        slim["agent_role"] = agent_role
    parent_job_id = job.parent_job_id
    if parent_job_id:
        slim["parent_job_id"] = parent_job_id
    session_id = job.session_id
    if session_id:
        slim["session_id"] = session_id

    launch_message_id = job.launch_message_id
    if launch_message_id and launch_message_id != (f"subagent-launch:{job_id}" if job_id else ""):
        slim["launch_message_id"] = launch_message_id

    launch_prompts = job.launch_prompts
    if launch_prompts:
        thawed_prompts = _fast_json_value(launch_prompts)
        if isinstance(thawed_prompts, dict) and thawed_prompts:
            slim["launch_prompts"] = thawed_prompts

    if job.streaming is True:
        slim["streaming"] = True
    queued_steers = job.queued_steers
    if queued_steers is not None:
        slim["queued_steers"] = queued_steers
    if job.input_ready is True:
        slim["input_ready"] = True
    if job.paused is True:
        slim["paused"] = True
    return slim


def _clone_base_slim_job(base: dict[str, Any]) -> dict[str, Any]:
    """Return a mutator-safe copy of one cached base slim desktop job dict."""
    row = dict(base)
    usage = row.get("usage")
    if isinstance(usage, dict):
        row["usage"] = dict(usage)
    prompts = row.get("launch_prompts")
    if isinstance(prompts, dict):
        row["launch_prompts"] = dict(prompts)
    details = row.get("latest_details")
    if isinstance(details, (dict, list)):
        row["latest_details"] = copy.deepcopy(details)
    return row


def _project_desktop_slim_jobs(raw_jobs: Sequence[Any]) -> list[Any]:
    """Build bounded slim desktop job rows directly from canonical ``JobState``s.

    Reuses cached base projections per frozen ``JobState`` identity (1 lock
    acquisition per roster), shallow-clones each row for mutator isolation, and
    applies the exact roster-wide bounds from ``sync_wire_payload``.
    """
    n = len(raw_jobs)
    bases: list[dict[str, Any] | None] = [None] * n
    miss_indices: list[int] = []
    with _SLIM_JOB_CACHE_LOCK:
        for idx, job in enumerate(raw_jobs):
            job_key = id(job)
            cached = _SLIM_JOB_CACHE.get(job_key)
            if cached is not None and cached[0]() is job:
                _SLIM_JOB_CACHE.move_to_end(job_key)
                bases[idx] = cached[1]
            else:
                miss_indices.append(idx)

    to_store: list[tuple[int, weakref.ref[Any], dict[str, Any]]] = []
    for idx in miss_indices:
        job = raw_jobs[idx]
        base = _base_slim_job_dict(job)
        bases[idx] = base
        if _is_cacheable_slim_job(job):
            try:
                ref = weakref.ref(job)
            except TypeError:
                ref = None
            if ref is not None:
                to_store.append((id(job), ref, base))

    if to_store:
        with _SLIM_JOB_CACHE_LOCK:
            for job_key, ref, base in to_store:
                _SLIM_JOB_CACHE[job_key] = (ref, base)
                _SLIM_JOB_CACHE.move_to_end(job_key)
            while len(_SLIM_JOB_CACHE) > _SLIM_JOB_CACHE_MAX:
                _SLIM_JOB_CACHE.popitem(last=False)

    rows: list[Any] = [
        _clone_base_slim_job(base) if isinstance(base, dict) else base for base in bases
    ]
    text_share = max(JOB_TEXT_FLOOR_CHARS, JOB_TEXT_FRAME_BUDGET_CHARS // max(1, n))
    has_prompts = False
    has_launch_ids = False
    for row in rows:
        if not isinstance(row, dict):
            continue
        if "result_text" in row or "prompt" in row or "error_text" in row:
            _bound_job_text_in_place(row, share=text_share)
        if "launch_prompts" in row:
            has_prompts = True
        if "launch_message_id" in row:
            has_launch_ids = True

    if has_prompts:
        _bound_launch_prompts_across_jobs(rows)
    if has_launch_ids:
        for row in rows:
            if isinstance(row, dict) and "launch_message_id" in row:
                _elide_derivable_launch_id_in_place(row)
        _bound_launch_ids_across_jobs(rows)
    if has_prompts or has_launch_ids:
        for row in rows:
            if isinstance(row, dict):
                _elide_row_facts_in_place(row)
    return rows


def _rebound_desktop_payload_in_place(
    payload: dict[str, Any], snapshot: dict[str, Any], reference: Any
) -> None:
    """Re-apply ``sync_wire_payload``'s residual size bounds after attaching slim jobs."""
    has_goal_record = bool(snapshot.get("goal_history")) or isinstance(
        snapshot.get("goal_judge"), dict
    )
    if has_goal_record:
        _bound_goal_record_in_place(payload, snapshot, over_limit=True)
    if _frame_line_bytes(payload) > _MODEL_CATALOGUE_LINE_LIMIT:
        _bound_model_catalogue_in_place(payload, snapshot, over_limit=True)
        _bound_peer_cycle_display_in_place(snapshot, payload=payload)
        _yield_spend_channels_when_the_frame_has_no_room(payload, snapshot)
        _bound_usage_diagnostics_in_place(payload, snapshot)
        _yield_pending_gates_when_the_frame_has_no_room(snapshot, payload)
        _yield_asks_when_the_frame_has_no_room(snapshot, payload)
    if _frame_line_bytes(payload) > _MODEL_CATALOGUE_LINE_LIMIT:
        live_events = snapshot.get("live_events")
        if isinstance(live_events, list):
            for event in live_events:
                if isinstance(event, dict) and "inline_ui" in event:
                    event.pop("inline_ui", None)
    live_text = getattr(reference, "_live_text", None)
    if live_text is not None and _frame_line_bytes(payload) > _MODEL_CATALOGUE_LINE_LIMIT:
        live_events = snapshot.get("live_events")
        if isinstance(live_events, list):
            for event in live_events:
                if not isinstance(event, dict) or event.get("type") != "message_update":
                    continue
                message = event.get("message")
                if isinstance(message, dict) and message.get("id") == live_text.message_id:
                    message["content"] = []
                    event.pop("inline_ui", None)
                    delta = event.get("delta", "")
                    if isinstance(delta, str) and _frame_line_bytes(payload) > (
                        _MODEL_CATALOGUE_LINE_LIMIT
                    ):
                        event["delta"] = delta[-1:]
                    break


def _wire_state_of(capture: _WireCapture) -> dict[str, Any]:
    """Build the bounded ``FrontendSync`` wire payload from one capture.

    Thread-safe by construction: it reads only the capture (an immutable state
    object and private copies) and writes only objects it creates. The single
    spelling of the build, used inline by ``state()`` and off-loop by the
    snapshot, so the two can never serve different bytes.
    """
    # Serialize all non-job fields through ``sync_wire_payload`` with ``jobs=()``
    # so Pydantic never dumps ~20 dropped fields + ``cost_components`` across
    # hundreds of settled jobs only for ``slim_desktop_job_rows_in_place`` to
    # discard them. Slim desktop jobs are projected directly (with per-JobState
    # caching) and attached onto ``snapshot["jobs"]``, followed by the exact
    # residual line-limit check when the assembled frame exceeds 1 MiB.
    raw_jobs = capture.reference.jobs
    if raw_jobs:
        state = capture.reference.model_copy(update={"attention": capture.attention, "jobs": ()})
    else:
        state = capture.reference.model_copy(update={"attention": capture.attention})
    payload = sync_wire_payload(
        FrontendSync(
            epoch=state.epoch,
            sequence=state.sequence,
            snapshot=state,
            live_cursor=state.history_cursor,
        ),
        desktop=True,
        inline_ui_capable=True,
    )
    snapshot = payload.get("snapshot")
    if isinstance(snapshot, dict) and raw_jobs:
        snapshot["jobs"] = _project_desktop_slim_jobs(raw_jobs)
        if _frame_line_bytes(payload) > _MODEL_CATALOGUE_LINE_LIMIT:
            _rebound_desktop_payload_in_place(payload, snapshot, capture.reference)
    return payload


#: The job-row keys the desktop renderer reads, and the ONLY ones a desktop
#: snapshot's roster rows keep (``slim_desktop_job_rows_in_place``).
#:
#: WHY AN ALLOWLIST. The desktop relay ends the stream on any record over 8 MiB
#: (``MAX_FRAME_BYTES``, ``local-operator-ui`` ``src/main/desktop-stream.ts``),
#: and the roster was the part of the open snapshot that grew with the session:
#: ~3.3 KB per job, ~6.6 MB at 2,000 jobs, so a long-lived orchestrator was a
#: few thousand jobs away from a conversation that could never open. Most of a
#: row is data only the TUI and the runtime socket read (``descendant_usage``,
#: ``session_dir``, ``trajectory_length``, the per-call ``usage`` receipt,
#: ``attempt_aliases``...). An allowlist rather than a denylist so a field a
#: future runtime adds to ``JobState`` costs the desktop nothing until the app
#: is taught to read it -- and then it is added HERE, deliberately.
#:
#: WHERE THE LIST COMES FROM: the renderer's raw-row readers on
#: ``local-operator-ui`` main -- ``deriveChild`` (``run-detail-model.ts``), the
#: one reader of a row's fields; ``settled-job-rows.ts`` and ``job-deltas.ts``,
#: which read only ``id``/``status``. Session cost comes from
#: ``frontend.child_costs``/``cumulative_cost``, never a job's ``usage``.
#:
#: WHY IT IS SAFE TO DROP A FIELD: a job delta (``job_deltas.upserted``) still
#: carries the FULL bounded row, and the app REPLACES the row it holds with it
#: (``job-deltas.ts``), so the first change to a row restores every field. A
#: settled row never changes again, and it renders nothing from what was dropped.
#:
#: SCOPE: the desktop plane only. ``sync_wire_payload`` itself is shared with the
#: runtime socket and the TUI followers, which DO read the dropped fields; this
#: runs after it, on the bridge's own copy.
DESKTOP_JOB_ROW_KEYS: Final = frozenset(
    {
        "id",
        "type",
        "label",
        "agent_role",
        "status",
        "queued",
        "start_time",
        "settled_at",
        "usage",
        "context_window",
        "direct_cost",
        "latest_details",
        "error_text",
        "result_text",
        "session_id",
        "parent_job_id",
        "model_label",
        "prompt",
        "launch_prompts",
        "launch_message_id",
        # The subagent composer's four row facts (docs/SUBAGENT_COMPOSER.md
        # §3.5), read by the child reader's composer (busy spinner, queued
        # count, send-vs-resume, paused). The ``frontend.update`` delta rows
        # keep every key (``bound_delta_rows_in_place``), so without these the
        # OPEN snapshot read ``queued_steers: 0 / input_ready: false`` until a
        # row's first delta (review round 1, M2). ``_empty_wire_value`` omits
        # ``False`` (never ``0``): the app reads an absent ``streaming`` /
        # ``input_ready`` / ``paused`` as false, exactly like ``queued``.
        "streaming",
        "queued_steers",
        "input_ready",
        "paused",
    }
)

#: The two ``usage`` readings the row draws: ``deriveChild``'s context label is
#: ``context_tokens``, falling back to ``input_tokens``. The rest of the receipt
#: (``cost_components``, cache and reasoning splits, provider ids) is the
#: priced breakdown the TUI's spend view reads, and the bulk of a usage dict.
DESKTOP_JOB_USAGE_KEYS: Final = frozenset({"context_tokens", "input_tokens"})

#: Raw statuses the renderer folds to a SETTLED state (``foldStatus`` /
#: ``isOpenChildStatus``): a settled row's activity line is null, so its
#: ``latest_details`` is never drawn. Explicit rather than "not running" so a
#: status word the app has not been taught keeps its details.
_DESKTOP_SETTLED_JOB_STATUSES: Final = frozenset(
    {"completed", "done", "failed", "cancelled", "canceled", "interrupted", "gone"}
)


#: Keys every slim row carries even when empty: the row's identity and the two
#: words the roster partitions and folds on.
_DESKTOP_JOB_ROW_ALWAYS: Final = frozenset({"id", "type", "status"})
_SETTINGS_WAKE_FIELDS: Final = frozenset(
    {
        "selected_model",
        "effective_model",
        "reasoning_effort",
        "fast_mode",
        "settings_result",
        "settings_results",
    }
)


def _empty_wire_value(value: Any) -> bool:
    # ``False`` is checked by identity: ``0`` (a zero cost, a zero token count)
    # is a reading the row draws, not an absent one.
    return value is None or value is False or value == "" or value == {} or value == []


def slim_desktop_job_row(row: dict[str, Any]) -> dict[str, Any]:
    """One roster row reduced to what the desktop app renders (a new dict).

    See :data:`DESKTOP_JOB_ROW_KEYS`. ``latest_details`` is kept on an open row
    (its activity line) and on every ``music`` row, settled or not: the music
    card reads ``latest_details.music`` (tracks, stage) to state how a cancelled
    or failed generation ended.

    EMPTY VALUES ARE OMITTED (``None``, ``""``, ``False``, ``{}``, ``[]``): every
    reader in ``deriveChild`` treats an absent key exactly like its empty value
    (``wireText`` -> ``""``, ``wireNumber`` -> ``null``, ``toWireStringMap`` ->
    ``{}``, ``queued === true``, ``isRecord(latest_details)``), and a settled
    roster is mostly empty ``error_text``/``parent_job_id``/``queued`` -- ~60
    bytes a row, which is what keeps 10,000 jobs inside the relay's 8 MiB.
    """
    slim = {
        key: value
        for key, value in row.items()
        if key in DESKTOP_JOB_ROW_KEYS
        and (key in _DESKTOP_JOB_ROW_ALWAYS or not _empty_wire_value(value))
    }
    usage = slim.get("usage")
    if isinstance(usage, dict):
        slim["usage"] = {k: v for k, v in usage.items() if k in DESKTOP_JOB_USAGE_KEYS}
    if (
        slim.get("latest_details") is not None
        and slim.get("queued") is not True
        and slim.get("type") != "music"
        and str(slim.get("status") or "").lower() in _DESKTOP_SETTLED_JOB_STATUSES
    ):
        del slim["latest_details"]
    return slim


def slim_desktop_job_rows_in_place(snapshot: dict[str, Any]) -> None:
    """Replace ``snapshot["jobs"]`` with slim rows (:func:`slim_desktop_job_row`).

    Builds new row dicts rather than deleting keys: the rows may be shared with
    a coalesced build another viewer is reading.
    """
    jobs = snapshot.get("jobs")
    if isinstance(jobs, list):
        snapshot["jobs"] = [
            slim_desktop_job_row(row) if isinstance(row, dict) else row for row in jobs
        ]


def _wire_entries(entries: Sequence[Any]) -> list[dict[str, Any]]:
    """A local journal page's rows as wire dicts (``history``); thread-safe.

    Reads only the page's rows, which the page cache shares read-only, and
    builds new dicts.
    """
    return stamp_invocation_starts(
        visible_transcript_rows(
            [{**json.loads(row.to_json()), "ts_source": "entry"} for row in entries]
        )
    )


def _bounded_page(
    entries: Sequence[Any], session_id: str, anchor_id: str | None = None
) -> tuple[list[Mapping[str, Any]], bool, bool]:
    """A bare page's rows clipped and bounded, for the event loop's thread.

    ``_wire_entries`` is the expensive half (a JSON round trip per row, tens of
    ms on a fat page), so both it and the clip stay off the loop.
    """
    return bound_history_entries(_wire_entries(entries), session_id=session_id, anchor_id=anchor_id)


def _own_wire_state(shared: dict[str, Any]) -> dict[str, Any]:
    """A caller-owned view of a (possibly coalesced) wire payload.

    Copies the two levels the snapshot's callers write -- the cold-ask override
    sets and pops TOP-LEVEL keys of ``snapshot`` only (``asks``, ``asks_open``,
    ``asks_truncated``) -- so two viewers sharing one build cannot see each
    other's overrides. Everything deeper is read-only after the build.
    """
    owned = dict(shared)
    snapshot = owned.get("snapshot")
    if isinstance(snapshot, dict):
        owned["snapshot"] = dict(snapshot)
    return owned


#: The completion kinds the DESKTOP BRIDGE may put on the wire as a
#: ``notification`` frame. Narrower than ``NotificationKind`` on purpose.
#:
#: ``ask``/``approval`` are absent because they already reach the desktop as
#: ``pending_gate`` in the snapshot and update frames, and a second channel for
#: the same card is the duplicate this whole contract exists to prevent.
#:
#: ``interrupted`` is absent because the user pressed Ctrl+C or Esc a moment
#: ago and already knows — telling them their own stop worked is the definition
#: of a notification nobody wants, which is the same call the TUI already
#: makes. The counter-argument (on the desktop an interruption can come from
#: another surface) is real but undecidable here: ``AgentEndEvent`` carries
#: ``aborted`` with no actor. One frozenset entry away if that ever changes.
#:
#: ``retired`` JOINS (retire-for-build arm, 2026-09-29; seed 7e797aaaf6e7): a
#: turn was cut for an update and the user needs to know — the whole point of
#: that arm is that the transition is announced truthfully, in warning ink,
#: rather than framed as a failure or quietly dropped.
BRIDGE_NOTIFIABLE_KINDS = frozenset({"complete", "error", "retired"})


async def _no_takeover() -> None:
    raise RuntimeError("Desktop viewers cannot own a runtime")


def _log_abandoned_frame_read(task: asyncio.Future[Any]) -> None:
    """Retrieve, and log at debug, the outcome of a bounded open-frame index read.

    WHY: ``_bounded_frame_read`` stops waiting for an ``index_read_model`` worker
    hop (``summary`` or ``frame_facts``) at the first frame's deadline but never
    cancels it mid-I/O -- a thread cannot be interrupted, and the SQLite read is
    side-effect free, so letting it finish is cheaper than any abort. Nobody
    else awaits an abandoned read, so without this its failure would surface
    only as "Task exception was never retrieved" at garbage collection. Same
    contract as ``_log_abandoned_proof_read``; a read awaited normally re-raises
    to its caller as well.
    """
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.debug(
            "Open-frame index read failed (abandoned at the open-frame deadline or "
            "by a cancelled request; the frame answered runs_state='building')",
            exc_info=exc,
        )


# Bound to the wrapped method's signature so decorators keep the coroutine
# return type visible to callers (a plain ``Callable[..., Awaitable[Any]]``
# erases it and makes every ``await bridge.history(...)`` a type error).
_F = TypeVar("_F", bound=Callable[..., Awaitable[Any]])


def _open_io_lane(method: _F) -> _F:
    """Lend this bridge's snapshot lane to every ``open_io.offload`` inside a page read.

    WHY. ``DesktopSessions.session`` binds the lane only across ``acquire`` and
    deliberately not across the route body, so a page read reached through
    ``/history`` ran its ``open_io.offload(read_condensed_page, ...)`` with no
    worker bound -- on the asyncio default executor, one full journal
    ``json.loads`` per request sharing the GIL with the event loop (see
    ``session.open_io``). These three reads ARE the heavy page reads the
    snapshot route already runs on that lane; binding it here gives the
    ``/history`` route the same bounded workers.

    A PEER'S conversation is answered by the owner over the wire, so its reads
    keep the fallback lane instead (same rule as the ``acquire`` binding).

    CONTEXTVAR LEAKAGE: ``use_worker`` sets a ContextVar, and every task created
    inside this decorated route (``asyncio.create_task`` / an executor hop) copies
    the context -- so a task the route spawns and leaves behind keeps this lane
    binding after the ``with`` block exits (see ``open_io.use_worker``). Fine for
    the bounded reads these three routes start; do not spawn long-lived
    background work from inside them.
    """

    @functools.wraps(method)
    async def on_lane(self: "DesktopSessionBridge", /, *args: Any, **kwargs: Any) -> Any:
        worker = self._open_worker if self.remote_row is None else None
        with open_io.use_worker(worker):
            return await method(self, *args, **kwargs)

    return cast(_F, on_lane)


async def _bounded_frame_read(
    deadline: float | None, func: Any, /, *args: Any, executors: Any = None, **kwargs: Any
) -> tuple[bool, Any]:
    """Run ``func`` on a worker thread, waiting at most until ``deadline``.

    Returns ``(True, value)`` when the read finished in time and ``(False, None)``
    when the deadline was already spent or passed while waiting. ``deadline=None``
    (a standalone ``/history`` read) waits for the whole read: that request is
    the follow-up the degraded first frame points the client at, so it must
    carry the facts. Exceptions from a read that finished in time propagate
    exactly as the bare ``asyncio.to_thread`` call did.
    """
    if deadline is None:
        return True, await open_io.offload(func, *args, **kwargs)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        # Spent before the read began: starting a worker only to discard it
        # would queue one more hop ahead of the next open.
        return False, None
    read = asyncio.create_task(run_background(executors, func, *args, **kwargs))
    # Attached BEFORE the wait so a request cancelled mid-wait (the viewer
    # clicked elsewhere) also retrieves the abandoned read's exception.
    read.add_done_callback(_log_abandoned_frame_read)
    done, _pending = await asyncio.wait({read}, timeout=remaining)
    if read not in done:
        return False, None
    return True, read.result()


class _OpenFrameSteps:
    """Per-step ``open_trace`` marks for the open-frame page (``a.hist.<step>``).

    WHY: ``a.snap.history`` measures the whole frame read, and on the operator's
    desktop it ran >10x past ``OPEN_FRAME_SNAPSHOT_BUDGET_S`` while its own
    ``page.read`` rows were small, so the overrun lives in a later await. Each
    call marks the time since the previous one, so the top-level ``a.hist.*``
    rows sum to the read. ``_frame_source`` keeps its own instance, so its
    ``frame_source.*`` rows are a split INSIDE whichever top-level step called it
    (``pages`` or ``frame_source``), not additional time: never add them in.
    Inert (one module-level ``None`` check) unless ``LOP_OPEN_TRACE`` is set.
    """

    __slots__ = ("_last", "_session_id")

    def __init__(self, session_id: str) -> None:
        self._session_id = session_id
        self._last = time.monotonic()

    def __call__(self, name: str, **fields: object) -> None:
        if not open_trace.enabled():
            return
        now = time.monotonic()
        open_trace.mark(
            f"a.hist.{name}", (now - self._last) * 1000, session=self._session_id, **fields
        )
        self._last = now


def _log_abandoned_proof_read(task: asyncio.Future[Any]) -> None:
    """Retrieve, and log at debug, the outcome of a bounded proof-join read.

    WHY: ``_with_peer_cycle_records`` stops waiting for its ``discover_records``
    worker hop at the first frame's deadline (or when the request is cancelled),
    but deliberately never cancels it mid-I/O. Such an abandoned read has no
    other awaiter, so without this its failure would vanish -- or surface only as
    asyncio's "Task exception was never retrieved" at garbage collection, with
    no request context. A read that is awaited normally re-raises to its caller
    and is retrieved there too; logging it here once more at debug is harmless.
    """
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.debug(
            "Display-only proof join read failed (abandoned at the open-frame deadline "
            "or by a cancelled request; the frame answered 'unavailable')",
            exc_info=exc,
        )


def _never_retiring() -> bool:
    """The default admission probe: a host with no retirement watching it.

    Returning False is the whole of the contract — a ``DesktopSessions`` built
    by a test or a reduced app (there are many) must behave exactly as it did
    before this probe existed, and only the daemon's lifespan wires the real
    one (``routes/desktop_sessions.py::host``).
    """
    return False


def resolve_working_directory(cwd: str) -> Path:
    """The directory ``cwd`` names, or ``ValueError`` (→ 409) if it is not one.

    Shared by ``DesktopSessions.create`` and the desktop's draft preview, so the
    SAME body gets the same answer from either route. A working directory that
    does not exist cannot start a session, so a strip describing one would be
    reporting readings for a session that could never be created — which is
    exactly what the preview's own contract refuses for an unresolvable profile.
    """
    directory = Path(cwd).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError("Choose an existing working directory")
    return directory


#: The ``desktop.json`` key carrying the model a draft was CREATED on. Additive
#: on purpose: a marker written before this key existed (``{"version": 1,
#: "cwd": ...}``) must keep loading exactly as it did, and every other reader of
#: the marker (``session.catalog``, ``DesktopSessionBridge``'s cwd lookup) reads
#: the keys it knows and ignores the rest.
DRAFT_MODEL_KEY = "model"


#: The fields the draft selection travels with, on the HTTP wire and inside the
#: marker: the same shape the canonical frontend state publishes for a
#: conversation's model, so the picker's row can be handed back unmodified.
#:
#: ``fast_mode`` is the OPTIONAL member (ui#1265) — see the writer, which omits
#: it when the call did not name one so a client that never sends the field
#: still gets the document the pre-fast-mode build wrote.
DRAFT_MODEL_FIELDS = ("provider", "model_id", "reasoning_effort", "fast_mode")


def _checkpoint_proven_absent(path: Path) -> bool:
    """Whether ``path``'s journal provably carries NO frontend checkpoint row.

    Lets ``_locate`` skip the backward walk that, for a journal with no such row,
    parses the whole file. The evidence is ``tail_anchor``'s absence record (written
    by core-start prewarm, never here), re-validated by ``validate_anchor``: same
    inode, not shrunk, the boundary row's digest, and a needle scan of every byte
    appended since the record.

    THE SAME-SIZE REWRITE GUARD (review round 1 on #2941). ``validate_anchor``
    trusts the bytes BELOW the recorded size. An in-place rewrite that keeps the
    length, the inode and the final row (reproduced with ``r+b``) could plant a
    checkpoint row there, and ``_locate`` would answer the fallback cwd where the
    walk answers the row's. So when the journal has NOT grown past the record, its
    ``st_ctime_ns`` (not settable by ``utime``) must not be newer than the record's
    own ``st_mtime_ns``: a journal untouched since the proof was published passes,
    a rewritten one falls back to the walk. A journal that HAS grown is the append
    path; its ctime moves by construction, so it keeps the suffix scan as its proof
    — the fast path for a live, appended-to journal is preserved.

    THE COMPARISON IS ``>=``, NOT ``>``, AND THAT IS A CORRECTNESS REQUIREMENT
    (CI, #2941 shard test(3.12,2)). Where the journal and the record land in the
    same timestamp tick — a filesystem with coarse ctime/mtime granularity — a
    rewrite's ctime comes out EQUAL to the record's mtime. ``>`` read that as "not
    rewritten" and answered the fallback cwd where the walk answers the planted
    row's: a wrong answer, not merely a slow one. So the fast path is taken only
    when the record is STRICTLY newer than the journal's last metadata change
    (``ctime < mtime``); equality means "cannot tell", and "cannot tell" refuses.
    ``index_prewarm._rewritten_since_record`` carries the SAME predicate — the two
    are one decision seen from the reader's and the rebuilder's side, and if they
    disagree the record is either trusted when it should not be or rebuilt
    forever.

    RESIDUAL, stated rather than hidden: a middle rewrite FOLLOWED by an append, or
    one landing between the prewarm scan and the record's publication, is not
    caught. Nothing in this repo writes a journal that way (it is append-only;
    rollback truncates, which the shrink guard refuses), the replay reader already
    trusts this record identically, and closing it fully means hashing the file —
    the cost this record exists to avoid.
    """
    from local_operator.session.frontend_state import FRONTEND_CHECKPOINT_CUSTOM_TYPE
    from local_operator.session.tail_anchor import (
        ANCHOR_CUSTOM_TYPE,
        anchor_path,
        read_anchor,
        validate_anchor,
    )

    if ANCHOR_CUSTOM_TYPE != FRONTEND_CHECKPOINT_CUSTOM_TYPE:
        return False
    anchor = validate_anchor(path, read_anchor(path))
    # ``validate_anchor`` already refuses a record that is not an absence proof
    # (a selection-only record from the ledger carries ``checkpoint_absent=False``);
    # re-stated here so this reader's condition does not depend on that.
    if anchor is None or not anchor.checkpoint_absent:
        return False
    try:
        journal = os.stat(path / TRANSCRIPT_FILENAME)
        record = os.stat(anchor_path(path))
    except OSError:
        return False
    # ``>=``: equal ticks cannot distinguish a rewrite from an untouched journal,
    # so equality refuses and the walk answers (see the docstring).
    if journal.st_size == anchor.size and journal.st_ctime_ns >= record.st_mtime_ns:
        return False
    return True


def _door_may_open(path: Path) -> bool:
    """Whether the desktop door may open the session directory ``path``.

    THE DOOR's admission predicate, factored out of ``locate`` so the widening
    below is stated once and can be asserted on its own (the pairing of "a run is
    reachable" with "a subagent is still refused" is the whole safety of it).

    ``is_user_session`` is the historical rule and stays the first arm. The second
    arm is the ONE-ORIGIN WIDENING a configuration run needs: its origin is
    deliberately kept out of ``USER_ORIGINS`` (so it is absent from every listing,
    the attention feed, the phone and the first-run scan), and the desktop door is
    the one place where "hidden" must mean "unlisted" rather than "unreachable" —
    the run is a real session the page watches by id.

    IT MUST NOT GENERALISE, and that is a property of its SHAPE rather than of a
    list someone has to maintain: the arm names exactly one origin, so
    ``subagent``, ``agent-shell`` and every future hidden value are refused by
    construction. A rewrite to ``session_origin(path) not in HIDDEN`` or any
    "hidden but reachable" catch-all would silently admit every machine-made
    session in the store, which is why the equality is spelled out here rather
    than expressed as a negation.
    """
    if is_user_session(path):
        return True
    origin = session_origin(path)
    return origin == ORIGIN_AGENT_CONFIG or origin == ORIGIN_COMPUTER_COPILOT


def read_desktop_marker(session_dir: Path) -> dict[str, Any] | None:
    """Parse ``desktop.json``, or ``None`` when it is absent or unusable.

    Tolerant on the same terms as :func:`local_operator.resume.read_session_attachment`
    and for the same reason: this file is written by a process that can be killed
    mid-write, and a marker that cannot be read must cost the caller the value it
    was after — never the session. A caller that has no use for an unreadable
    marker (a cwd lookup) falls back exactly as it did when the file was missing.
    """
    try:
        raw = (session_dir / DESKTOP_MARKER_NAME).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    try:
        payload = json.loads(raw)
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def stored_draft_model(marker: dict[str, Any] | None) -> dict[str, Any] | None:
    """The draft selection a marker carries, or ``None`` when it carries none.

    Every field is re-checked here rather than trusted: the marker is a plain
    JSON document that a hand edit, an interrupted write or an older build can
    shape arbitrarily, and the value this feeds (a model the child runtime will
    run on) must not depend on it having been written by this code.
    """
    choice = (marker or {}).get(DRAFT_MODEL_KEY)
    if not isinstance(choice, dict):
        return None
    provider = choice.get("provider")
    model_id = choice.get("model_id")
    if not isinstance(provider, str) or not provider:
        return None
    if not isinstance(model_id, str) or not model_id:
        return None
    effort = choice.get("reasoning_effort")
    stored: dict[str, Any] = {
        "provider": provider,
        "model_id": model_id,
        "reasoning_effort": effort if isinstance(effort, str) and effort else None,
    }
    # Only a real ``true`` is evidence. A hand-edited ``"fast_mode": "yes"`` must
    # read as "no claim" rather than as ON: the value ends up gating a wire key
    # that costs the user money at premium pricing.
    if choice.get("fast_mode") is True:
        stored["fast_mode"] = True
    return stored


def draft_birth_selection(root: Path, session_id: str) -> ModelSpec | None:
    """The selection a session was CREATED on, or ``None`` to use today's answer.

    This is the ONE place the birth choice is turned into a spec, and it returns
    ``None`` — meaning "no seed, resolve from config/journal exactly as before" —
    in every case where seeding would be wrong or impossible:

    * the marker carries no selection (every session created by an older build,
      by the TUI, or by a desktop create that omitted ``model``): the launch is
      then byte-for-byte today's;
    * the session's own journal already owns a selection. ``read_model_selection``
      is consulted here rather than left to :func:`cold_model.resolve_conversation_model`
      because the birth seed travels with ``model_selection_override``, and an
      override applied to a conversation that later switched models would drag it
      back to its birth model on the next open. The journal's precedence is only
      real if the override is never set in the first place;
    * the stored provider is gone from the registry, or the stored model id is no
      longer served by that provider's catalogue: a vanished pair must degrade to
      the configured default, never fail a resume or 400 the first turn;
    * the pair cannot be resolved into a spec at all (metadata is best-effort by
      contract, and a missing window is not worth a failed open).

    A stored level of ``null`` is the one case that seeds the PAIR and the
    machine's CONFIGURED level: the marker records a model the user picked and no
    choice about its reasoning effort, so the level is the one every launch that
    named no level resolves (R1). The marker itself keeps the ``null`` — the
    reading here is what the first turn will RUN at, not a choice that was made.

    Runs OFF the event loop: it reads the marker, the journal and — for an
    unshipped model — the provider's cached listing. The journal scan is guarded
    by the marker check above, so a session that carries no birth choice (the
    overwhelming majority) pays nothing for this.
    """
    choice = stored_draft_model(read_desktop_marker(root / "sessions" / session_id))
    if choice is None:
        return None
    from local_operator.providers.registry import get_provider_definition

    provider = str(choice["provider"])
    model_id = str(choice["model_id"])
    if get_provider_definition(provider) is None:
        logger.info("draft birth model names an unknown provider; using the default")
        return None
    from local_operator.providers.registry import is_decision_only

    if is_decision_only(provider):
        # Same door as the pick boundary and the journal validator, for the same
        # reason: a marker written before this build refused the pair names a model
        # that rejects ``chat/completions``, so adopting it as the birth model would
        # open the pane on a session that cannot answer. ``None`` here means "fall
        # back to the default", which is what every other unusable marker does.
        logger.info("draft birth model names a decision-only provider; using the default")
        return None
    from local_operator.model.discovery import offered_model_ids

    known = offered_model_ids(provider)
    if known is not None and model_id not in known:
        logger.info("draft birth model is no longer served; using the default")
        return None
    from local_operator.session.model_selection import read_model_selection

    if read_model_selection(root / "sessions" / session_id) is not None:
        return None
    from local_operator.model.configure import build_model_spec

    try:
        spec = build_model_spec(provider, model_id)
    except Exception:  # noqa: BLE001 — metadata is never worth a failed open
        logger.debug("draft birth model could not be resolved", exc_info=True)
        return None
    # The level the first turn will RUN at: the stored choice clipped to today's
    # ladder, or — for a marker that stored ``null`` ("this model, no level") — the
    # machine's configured level, and the model's own seed only when the config has
    # no opinion. See :func:`session.cold_model.resolve_birth_effort` — the ONE
    # resolver, which the preview answers through the same synthesis, so the pane and
    # the first cold frame cannot disagree.
    #
    # ``spec`` still carries its SEED here (it is ``build_model_spec``'s result),
    # which that function's third case requires.
    resolved = resolve_birth_effort(spec, choice["reasoning_effort"], root)
    if resolved != spec.reasoning_effort:
        spec = spec.model_copy(update={"reasoning_effort": resolved})
    # The FAST dial, clamped by the ROUTE's own answer exactly as the journal
    # restore is (``Session._restore_selected_model``): a marker can outlive the
    # model table that wrote it, and putting the speed key on a route that
    # rejects it is a 400 on the first turn this seed exists to open. Objecting
    # is not silent either — the pick that wrote a ``true`` here was validated at
    # the create boundary, so a marker whose tier vanished is an old build's
    # document, not a client this plane accepted.
    if choice.get("fast_mode") is True and spec.supports_fast_mode:
        spec = spec.model_copy(update={"fast_mode": True})
    return spec


def write_desktop_marker(
    path: Path,
    directory: Path,
    *,
    model: dict[str, Any] | None = None,
    purpose: str | None = None,
    shape: str | None = None,
) -> None:
    """Write the desktop draft marker in the session directory ``path``.

    ONE WRITER FUNCTION, TWO CALLERS, and that is why it exists as a function.
    ``catalog.py`` justifies skipping a stat in its scan with "``desktop.json``
    has exactly ONE writer — ``DesktopSessions.create``"; a move is the second
    CALLER, and what keeps that scan's saving sound is that no other module ever
    writes this file. Factoring the write out keeps the claim true in the form
    the scan can still benefit from — and the comment there now states it that
    way, because a stale "exactly one writer" is a lie the next reader believes.

    Synchronous, because both callers already hop to a worker thread for it
    (``asyncio.to_thread``): the desktop route is on the event loop and this is
    a filesystem write. The bytes are the contract ``locate()`` reads back
    (``{"version": 1, "cwd": …}``) and 0600 is its permission — a directory
    name is the user's data like any other.

    ``model`` is the DRAFT's chosen model (:data:`DRAFT_MODEL_KEY`), written only
    when the caller has one. A move has no opinion about the model and passes the
    one it read back, because ``cwd`` is the only field it is changing: a writer
    that reproduced the whole document from its own arguments would silently drop
    the choice the window made, which is the failure the additive-key comment on
    :data:`DRAFT_MODEL_KEY` exists to prevent.
    """
    marker = path / DESKTOP_MARKER_NAME
    payload: dict[str, Any] = {"version": 1, "cwd": str(directory)}
    if model is not None:
        chosen = {field: model.get(field) for field in DRAFT_MODEL_FIELDS}
        # Absence, not ``null``: ``reasoning_effort: null`` IS the choice "this
        # model, no level", while a dial nobody named is simply not a key. Writing
        # it as null would change the bytes an older client's create produces,
        # which is the additivity contract ``DRAFT_MODEL_KEY`` states.
        if chosen.get("fast_mode") is None:
            chosen.pop("fast_mode", None)
        payload[DRAFT_MODEL_KEY] = chosen
    if purpose is not None:
        # ADDITIVE, exactly like the model above: a marker written without it is
        # the document every earlier build wrote, and the marker's readers take
        # the keys they know. This is the key the RUNTIME reads to learn that it
        # is a configuration run (`retention.read_desktop_purpose`), and it
        # travels here rather than through the spawn environment because the
        # document outlives the request: a run resumed hours later, or booted by
        # a successor daemon, is shaped identically without anyone having to
        # remember to pass a flag.
        payload[DESKTOP_PURPOSE_KEY] = purpose
    if shape is not None:
        # Additive and independent of purpose: omitting shape retains the exact
        # ordinary-session document, while Computer's ensure route can publish
        # its copilot shape without claiming the agent-config origin semantics.
        payload[DESKTOP_SHAPE_KEY] = shape
    # ATOMIC, and the mode is applied BEFORE publication (review R2). The old
    # ``write_text`` then ``chmod`` truncated the authoritative file in place,
    # so a failure between the two left a world-readable marker and a crash
    # mid-write left it torn; and because the truncate happens first, a reader
    # racing the write sees an empty document rather than either answer.
    _stage_and_replace(marker, json.dumps(payload).encode())


def write_desktop_marker_bytes(marker: Path, data: bytes) -> None:
    """Atomically replace ``marker`` with already-rendered bytes, mode 0600.

    The ROLLBACK half of the marker contract, and a function rather than two
    lines inline because the ordering it enforces is the same one
    :func:`write_desktop_marker` needs (they share
    :func:`_stage_and_replace`): stage in the SAME directory, apply 0600 BEFORE
    publication, then ``os.replace``. A rollback that truncated the live marker
    and then chmodded it would leave a window where the authoritative file is
    empty or world-readable — and the rollback is exactly the moment nothing
    else is watching (review R2 / QA Q2).
    """
    _stage_and_replace(marker, data)


def _stage_and_replace(marker: Path, data: bytes) -> None:
    """Publish ``data`` at ``marker`` atomically, 0600, temp in the SAME dir.

    The one writer both halves of the marker contract go through, so the
    ordering is stated once: write the whole document to a unique staging file
    in the marker's own directory (``os.replace`` is only atomic within a
    filesystem), ``flush`` and ``fsync`` it so the rename cannot be ordered
    ahead of the bytes on a crash, apply 0600 BEFORE the file is reachable
    under the authoritative name, replace, then fsync the directory itself so
    the rename survives a power loss — the discipline ``config.py`` states for
    its own file. The directory fsync is best-effort: it is a durability
    upgrade attempted after the replacement ALREADY succeeded, so a filesystem
    that refuses ``O_RDONLY`` on a directory must not turn a good write into a
    failure.

    A stage that fails is removed rather than left behind: it is ours and
    unreferenced, it would otherwise accumulate in the session directory, and
    the marker name it is prefixed with is one a reader globs for.
    """
    staged = marker.parent / f".{marker.name}.{uuid.uuid4().hex}.tmp"
    try:
        # CREATED 0600, not chmodded afterwards (review round 2, N5): ``open``
        # applies the umask, so the staging file was briefly group/other
        # readable and its content is this session's working directory. The
        # exclusive create also cannot collide with a concurrent writer's stage.
        descriptor = os.open(staged, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staged, marker)
    except BaseException:
        with contextlib.suppress(OSError):
            staged.unlink(missing_ok=True)
        raise
    try:
        directory_fd = os.open(str(marker.parent), os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except OSError:
        pass


def _same_directory(left: str, right: str) -> bool:
    """Whether two paths name the SAME DIRECTORY, symlinks and all.

    A move to where the session already is must be a no-op, and comparing the
    spellings alone misses the case that matters on macOS: ``/tmp/x`` and
    ``/private/tmp/x`` are one directory, so a user who types the other spelling
    got a full retire-and-respawn — a ~1-3 s rebuild of a runtime that had not
    moved anywhere (QA round 1, Q3 on the shared move route). The fast path stays
    a string compare because that is the common case and it costs nothing; the
    identity check is ``os.path.samefile``, which is the filesystem's own answer
    rather than a second path-normalisation rule to keep in step with
    ``expand_path``'s deliberate symlink preservation.

    Both paths are directories that exist by the time this is asked (the target
    is validated first, the session's own is where it works), but ``samefile``
    raises ``OSError`` when one of them has vanished underneath us — in which
    case the honest answer is "not the same": the move proceeds and its own
    validation decides.
    """
    if not left or not right:
        return False
    if os.path.normpath(left) == os.path.normpath(right):
        return True
    try:
        return os.path.samefile(left, right)
    except OSError:
        return False


def _live_owner_cwd(root: Path, session_id: str) -> str | None:
    """The directory the LIVE owner of ``session_id`` reports, or ``None``.

    Discovery IS the owner's own account of where it works: ``SessionRecord.cwd``
    is written by the runtime process at publish and carried on every heartbeat,
    so it is not a value this server wrote about itself. That is exactly why the
    settlement below asks it — the copies a failed operation leaves behind are
    all its own, and comparing them to each other can only ever confirm its own
    belief (review round 2, N1).

    A record whose pid is gone is dropped as stale, and a wedged owner still
    holds its control socket and its directory, so it counts: the question is
    "which directory is this session working in", not "is it healthy".
    """
    for record, state in registry.scan(root):
        if state != "stale" and record.session_id == session_id:
            return str(getattr(record, "cwd", "") or "")
    return None


def _cwd_is_unconfirmed(root: Path, session_id: str, marker_cwd: str | None, resolved: str) -> bool:
    """Whether a bridge being BUILT must treat ``resolved`` as unconfirmed.

    WHY THIS EXISTS AT ALL (review round 3, MAJOR-1). The doubt used to live
    only in the bridge that watched the unknown outcome fail, and that is a copy
    in one process's memory: an eviction at ``BRIDGE_COUNT`` or a plain server
    restart rebuilt the bridge from the MARKER — the very copy the failed
    operation wrote — so the doubt was discarded on exactly the path the finding
    named, and the next move resolved a relative target against it and rewrote
    the durable marker from that base. A successor could then be engaged in a
    directory no party confirmed, while the docs promised the doubt was settled
    against the owner.

    The signature of a half-applied move is durable and readable here: a marker
    that names a DIFFERENT directory from the one the session's LIVE owner
    reports in its own record (``registry.scan``; not a value this server wrote).
    An owner still running in ``before`` while the marker says ``after`` can only
    mean the move did not take — a move is honoured by retiring the owner, and a
    definite refusal restores every copy — so the marker is a failed write and
    the bridge must reconcile before it acts on it.

    Deliberately NARROW, because a false positive costs a move: the doubt is only
    reconstructed when a marker exists and carries a cwd, and when a live owner
    disagrees with the resolved directory. A cold session (no record), a settled
    session (record == marker) and a checkpoint-only directory (no marker to
    doubt) all stay confirmed. The one conservative direction is an owner in the
    seconds of its own retirement: the outgoing record can still name the old
    directory while the successor has not published yet, which flags the doubt
    for that window. That refuses the next move with a reconcile sentence instead
    of acting on a possibly-stale copy, and it clears as soon as the successor's
    own record lands — the safe side of the line this finding is about.

    No separate read is needed for the two arguments: ``marker_cwd`` is the
    cwd the caller already got from the marker (``None`` when the directory came
    from the checkpoint fallback), and ``resolved`` is the directory the bridge
    will run with, so this asks only the question the marker cannot answer.
    """
    if not marker_cwd:
        return False
    owner = _live_owner_cwd(root, session_id)
    return bool(owner) and not _same_directory(owner, resolved)


async def _settle_unconfirmed_move(
    bridge: DesktopSessionBridge, marker_dir: Path, read_marker: Callable[[], bytes | None]
) -> None:
    """Settle which directory is in force after an UNKNOWN or half-applied move.

    Contract §A: an outcome whose answer never came back, or a rollback that
    could not run, is NEITHER a refusal nor a success, so the next operation must
    finish that reconciliation under the move lock instead of acting on an
    optimistic ``_cwd``.

    WHY THE OWNER IS ASKED, AND WHY COMPARING OUR OWN COPIES WAS NOT ENOUGH. The
    durable marker and ``bridge.cwd`` are BOTH written by the same failed
    operation from the same ``resolved`` value, so they agree by construction —
    a guard comparing only those two always reads "settled" and never sees the
    divergence it exists for. The facade is the second self-written copy, but it
    is the one that carries the OWNER'S answer (a definite refusal restores it to
    the directory the owner kept), so it disagrees far more often than the marker
    does. The authoritative account of where a live session works is the owner's
    own record, which is what :func:`_live_owner_cwd` reads.

    Three outcomes, and every one of them acts only on what a party confirms:

    * **The live owner confirms the facade, and the durable copy is the odd one
      out.** A move is honoured only by retiring the owner, so an owner that is
      still live — and whose own record names the directory the facade rolled
      back to — never accepted it. Both parties agree against the marker, which
      is therefore PROVABLY stale: it is repaired to the owner's directory, under
      the move lock, through the same atomic writer the move path uses, and the
      move proceeds. This is the case that used to leave a restart or a bridge
      eviction spawning a successor in a directory the move was REFUSED for.
    * **Every party agrees.** The durable target governs the successor and the
      base a relative new target resolves against; the doubt is settled and the
      flag clears.
    * **Anything else** — a live owner that disagrees with the marker while the
      facade also disagrees, an unreadable payload, an owner-side observation
      that matches neither copy — is genuinely unresolved. It is REPORTED for the
      caller to reconcile (503, the indeterminate class) and never resolved by
      preferring one copy, which is how the previous behaviour overwrote a
      committed move with a stale one.

    The three readbacks are logged at the refusal, so the state that needed
    reconciling is recorded rather than reconstructed later.
    """
    if not bridge.cwd_unconfirmed:
        return
    raw = await run_interactive(bridge, read_marker)
    durable = ""
    if raw is not None:
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            durable = str(payload.get("cwd", ""))
    remote = bridge.remote
    facade = str(getattr(remote, "cwd", "") or "") if remote is not None else ""
    owner = await run_interactive(bridge, _live_owner_cwd, bridge.root, bridge.session_id)
    observed = f"marker={durable!r} bridge={bridge.cwd!r} facade={facade!r} owner={owner!r}"

    if owner and owner == facade and owner != durable:
        # The write is wrapped because this branch is entered PRECISELY when the
        # same file could not be written a moment ago: a second failure escaped
        # as a raw ``OSError`` out of the route, which answers 500 in a ladder
        # where every neighbour is a mapped 409/503 and the route's own contract
        # is that the failure classes below are the ladder's (review round 3,
        # MINOR-1). The state is unresolved either way, so it is reported as
        # such — never as a refusal, which would tell the client to act on a
        # directory nobody confirmed.
        try:
            await run_interactive(
                bridge,
                write_desktop_marker,
                marker_dir,
                Path(owner),
                model=stored_draft_model(read_desktop_marker(marker_dir)),
                shape=read_desktop_shape(marker_dir) or None,
            )
        except OSError as error:
            logger.error(
                "could not repair the unconfirmed move for %s in %s: %s",
                bridge.session_id,
                marker_dir,
                observed,
                exc_info=True,
            )
            raise MoveIndeterminate(observed) from error
        bridge.cwd = owner
        bridge.cwd_unconfirmed = False
        logger.warning(
            "unconfirmed move settled from the live owner's own record for %s: %s",
            bridge.session_id,
            observed,
        )
        return

    if (
        bool(durable)
        and all(copy == durable for copy in (bridge.cwd, facade))
        and (owner is None or owner == durable)
    ):
        bridge.cwd_unconfirmed = False
        return

    logger.error("unconfirmed move left unresolved for %s: %s", bridge.session_id, observed)
    raise MoveIndeterminate(
        observed,
        message=(
            "The session's working directory could not be confirmed after an "
            "interrupted move. Reconnect, then reconcile it before moving again."
        ),
    )


async def move_session(bridge: DesktopSessionBridge, requested: str) -> MoveReceipt:
    # The facade's bind lock does not cover the marker write or its rollback.
    # Serialize the whole transaction so a refused request cannot restore its
    # old marker over a different request's successful move.
    async with bridge.move_lock:
        # THE FENCE'S LIFETIME IS THE TRANSACTION'S (contract §C): set before the
        # first mutation and cleared only after the publication below, so a
        # legacy viewer can neither mount across the replacement frame nor be
        # admitted behind the precondition check that refused the move.
        bridge.move_in_progress = True
        try:
            return await _move_session(bridge, requested)
        finally:
            bridge.move_in_progress = False


async def _move_session(bridge: DesktopSessionBridge, requested: str) -> MoveReceipt:
    """Point a desktop session at ``requested``; own every side effect of doing so.

    Validation, durability and the retire are ONE ordering, which is why this is
    a function rather than three calls in the route. The order is the rule
    :meth:`AttachedSession.set_working_directory` already states for ``_cwd``
    ("the field is set FIRST, before joining… so the successor cannot be engaged
    before the field it reads is set") applied to the two other copies of that
    field: the session's durable marker and the bridge's own ``cwd``. A
    successor spawned mid-move reads the marker when this bridge has been
    evicted and the bridge field when it has not, so both must be set before the
    retire makes either reachable.

    The three copies are kept AGREEING, and the previous bytes are what makes
    that possible: a DEFINITE refusal (a turn that arrived during the retire, a
    runtime too old to move, a missing capability) restores the marker and the
    bridge field, so a failure leaves the session working where it did rather
    than half moved. An UNKNOWN owner outcome is deliberately the other case —
    the owner may already have accepted, so nothing is restored and the bridge
    is marked unconfirmed for the next operation to reconcile (contract §A).
    """
    remote = bridge.remote
    assert remote is not None, "a move runs against an acquired bridge"
    # DURABILITY FIRST, the marker before the bridge field, and both before the
    # retire. `locate()` prefers the marker over the canonical checkpoint when
    # this bridge has been evicted or the HTTP server restarted; the bridge field
    # is what a re-``acquire()`` on THIS bridge passes to ``cold(cwd=…)``.
    # Defined ABOVE the resolution base below because an unconfirmed previous
    # move has to be settled before anything reads the optimistic cwd.
    marker_dir = bridge.root / "sessions" / bridge.session_id
    marker_path = marker_dir / DESKTOP_MARKER_NAME

    def read_marker() -> bytes | None:
        """The existing marker bytes, or ``None`` ONLY when it is not there.

        ``FileNotFoundError`` is the sole "absent" answer (contract §A). Every
        other read failure is raised with its real cause: the previous
        ``except OSError`` treated an unreadable or permission-denied marker as
        absence, so the rollback below would then DELETE the authoritative
        record of where the session works (review R2 / QA Q2).
        """
        try:
            return marker_path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError as error:
            raise HTTPException(
                409, _wd.cwd_marker_read_failed(error=str(error)).envelope()
            ) from None

    def restore_marker(previous_bytes: bytes | None) -> None:
        """Put the marker back atomically, and REPORT a failure to do so.

        A rollback that cannot run is not a log line beside an ordinary refusal:
        the durable copy would then name a directory the session is not in, so
        the caller turns this into an explicit indeterminate-state error rather
        than a warning followed by a confident-looking refusal (contract §A).
        ``MoveIndeterminate`` is the honest class: the filesystem and the owner
        now disagree and only a reconciliation settles which one is in force.
        """
        try:
            if previous_bytes is None:
                marker_path.unlink(missing_ok=True)
                return
            write_desktop_marker_bytes(marker_path, previous_bytes)
        except OSError as error:
            # LOGGED HERE, where the errno and the path still exist as a cause:
            # the class keeps the detail off the wire (it names directories), so
            # without this the operator sees a generic "reconcile" and no trace
            # of a failed rollback (review round 2, N3).
            logger.error(
                "could not restore the working-directory marker for %s: %s",
                bridge.session_id,
                error,
                exc_info=True,
            )
            raise MoveIndeterminate(
                f"could not restore the working-directory marker for {bridge.session_id}: {error}"
            ) from error

    await _settle_unconfirmed_move(bridge, marker_dir, lambda: read_marker())
    # The VIEWER's live value, not ``bridge.cwd``: the bridge field is written by
    # THIS function and read at `acquire()`, so after a first move it is the
    # older of the two and a relative path resolved from it would name the wrong
    # sibling.
    previous = remote.cwd
    try:
        directory = validate_target(expand_path(requested, cwd=previous))
    except OSError as error:
        # A path on an unmounted volume, or a symlink loop. The TUI answers this
        # class of case in the same words (``_apply_move``), and it is NOT left to
        # the route's ``errors()`` ladder: that ladder's ``OSError`` arm claims
        # ONLY the disk-full errnos (ENOSPC/EDQUOT) and re-raises the rest, so
        # this one would reach the user as a 500 rather than as the path it is.
        raise HTTPException(
            409, _wd.move_failed(requested=requested, error=str(error)).envelope()
        ) from None

    resolved = str(directory)
    if _same_directory(resolved, previous):
        # NOTHING is written and nothing is retired. This is the TUI's "already in
        # ~/x", and it is also what makes a retried move idempotent: the receipt
        # journal admits a second POST with the same request id, and a move that
        # had already landed must not retire the runtime a second time.
        # ``will_wait`` is False rather than sampled: no transition is about to
        # happen, so there is no wait for it to have been a hint about.
        #
        # The receipt reports the SESSION's own spelling and label, not the
        # typed one: for a no-op through a symlink those are two names for one
        # directory, and the stream the renderer reconciles against reports the
        # session's. The TUI's symlink-PRESERVING spelling is still what a real
        # move is labelled with, below — this is only what "you are already
        # here" answers with.
        return MoveReceipt(
            cwd=previous,
            label=format_label(previous),
            outcome="unchanged",
            will_wait=False,
        )

    # Sampled BEFORE the call, exactly as ``_apply_move`` does, because after it
    # the answer is about a transition that has already happened — and this is a
    # HINT for an operator reading a receipt, never a gate.
    will_wait = remote.move_will_wait()
    # The TUI's own home-aware rendering of the directory being moved TO, kept
    # symlink-preserving on purpose: a user who moved into `~/current-project`
    # means the symlink, and printing its target back at them would read as the
    # move having gone somewhere else.
    label = format_label(directory)

    # PRECONDITIONS, BEFORE ANY MUTATION (contract §A). Both refuse while the
    # durable copy and the owner are still untouched, so a refusal costs the user
    # a sentence and never a half-applied move:
    #
    # * the OWNER must advertise the exclusivity fence, or it would ignore the
    #   flag and retire unguarded while a sibling facade is attached (review R3);
    # * no MOUNTED desktop viewer may predate ``frontend.replace``, because that
    #   frame is the only thing that repaints an already-mounted widget (review
    #   R4).
    if not remote.supports_exclusive_move:
        raise RuntimeError("this session's runtime is too old to be moved; /reload first")
    bridge.refuse_if_incompatible_subscribers()

    # The draft's stored model is CARRIED ACROSS, never re-derived: a move
    # changes ``cwd`` and nothing else, and the model key is the window's choice
    # for a conversation that has not run yet (``draft_birth_selection``). Read
    # through the same helpers every other marker reader uses, so a marker this
    # route could not parse degrades here exactly as it does there.
    #
    # ``purpose`` IS CARRIED FOR THE SAME REASON AND AT HIGHER STAKES. This is the
    # marker's SECOND writer (the create site is the first), and the purpose key is
    # what tells the runtime child that a session is a configuration run — the run's
    # tool declaration and preamble are keyed on it. A move that dropped it would
    # leave a session that is still HIDDEN from every listing (its ``origin.json`` is
    # untouched) and no longer BOUNDED: the next boot would build the full builtin
    # inventory, shell and file tools included, with nothing anywhere saying so.
    # The bytes are the contract the two writers share; a field only one of them
    # knows about is a field the other silently erases.
    previous_model = await run_interactive(
        bridge, lambda: stored_draft_model(read_desktop_marker(marker_dir))
    )
    previous_purpose = await run_interactive(bridge, read_desktop_purpose, marker_dir)
    previous_shape = await run_interactive(bridge, read_desktop_shape, marker_dir)
    previous_marker = await run_interactive(bridge, read_marker)
    try:
        await run_interactive(
            bridge,
            write_desktop_marker,
            marker_dir,
            directory,
            model=previous_model,
            purpose=previous_purpose or None,
            shape=previous_shape or None,
        )
    except OSError as error:
        # THE FIRST MUTATION REFUSES WITH ITS REAL CAUSE, and there is nothing
        # to roll back (review R2). ``_stage_and_replace`` writes the whole
        # document to a staging file and only then replaces the marker, so the
        # authoritative bytes are never partially written and a failed write
        # cannot have changed them; the stage is removed on the way out. That
        # is exactly why this is a 409 refusal carrying the filesystem's own
        # message rather than a 500: the user's session is intact and the
        # actionable fact is that the marker could not be written. It is
        # deliberately NOT ``MoveIndeterminate`` either — nothing reached an
        # owner and no state is in doubt.
        raise HTTPException(409, _wd.cwd_marker_write_failed(error=str(error)).envelope()) from None
    bridge.cwd = resolved
    try:
        # The receipt's ``outcome`` IS this call's return vocabulary: the facade
        # documents exactly ``"cold"`` and ``"rebound"`` and nothing else, and
        # ``MoveReceipt`` spells the same two words plus the route-level
        # ``"unchanged"`` above. The cast narrows a ``str`` the protocol cannot
        # express (``RemoteSession.set_working_directory -> str``) to the Literal
        # the wire model owns, rather than the model being widened to ``str`` and
        # losing the fact a renderer switches on.
        #
        # ``exclusive=True`` is the desktop's endorsement of the owner fence
        # checked above: this call is what makes the move REFUSE while another
        # actual attach is registered rather than racing it.
        outcome = cast(
            Literal["cold", "rebound"],
            await remote.set_working_directory(resolved, exclusive=True),
        )
    except MoveIndeterminate:
        # NO ROLLBACK, and that is the whole point of the class: the owner may
        # already have accepted the move, so restoring the previous bytes would
        # overwrite a committed move with a stale one and the successor could
        # then spawn in the old path while the receipt said otherwise. The
        # marker deliberately stays at the accepted target and the route answers
        # "reconcile" (contract §A).
        #
        # The bridge is marked UNCONFIRMED rather than being trusted: the next
        # operation reconciles the durable copy against this belief under the
        # move lock before it resolves anything against it.
        bridge.cwd_unconfirmed = True
        raise
    except BaseException:
        # BaseException, not Exception: a CANCELLED move is the same hazard as a
        # refused one — the retire may already be in flight while this call's
        # caller went away — and `set_working_directory` rolls its own field back
        # on the same terms (review MINOR-2 there). Restoring the OTHER two copies
        # is this function's half of that invariant. A cancelled HTTP waiter no
        # longer reaches here at all (the route owns and joins this operation),
        # so this is the shutdown path.
        try:
            await run_interactive(bridge, restore_marker, previous_marker)
        except MoveIndeterminate:
            # The rollback could not run, so the durable copy and this bridge
            # now disagree about where the session works. That is the same
            # reconcile-before-acting state the unknown owner outcome produces,
            # and the next move settles it the same way.
            bridge.cwd_unconfirmed = True
            raise
        bridge.cwd = previous
        raise

    # Best effort by contract, and off the loop because it is a read, a write and
    # an atomic replace. Sharing the recents list with the TUI is a bonus of
    # sharing the file, not the point of writing it here.
    await run_interactive(bridge, remember_recent, bridge.root, directory)

    # A DEFINITE accepted move is itself the reconciliation: both the durable
    # copy and this bridge now name one directory, so any earlier doubt is
    # settled.
    bridge.cwd_unconfirmed = False
    return MoveReceipt(cwd=resolved, label=label, outcome=outcome, will_wait=will_wait)


class LegacySubscriberDuringMove(Exception):
    """A legacy viewer tried to mount during a move; see ``subscribe``.

    Its own class rather than a ``ValueError`` because the events route must
    answer it differently: a full subscriber table is a 404-shaped "no room",
    while this is "your build cannot follow a move in flight" — a 409 the
    renderer can act on by updating rather than by retrying blindly.
    """


#: The live family the supplements lane gates PER VIEWER (memo §2.7): a viewer that did
#: not send ``?supplements=1`` must never receive a ``supplement_progress`` frame, because
#: an older renderer would paint the unknown family visibly. Taken from the event CLASS
#: rather than re-spelled, so the gate and the event cannot drift.
SUPPLEMENT_EVENT_TYPE: Final = SupplementProgressEvent.model_fields["type"].default


def supplement_event_frame(frame: Mapping[str, Any]) -> bool:
    """Whether one bridge frame is the supplement family's live beat.

    The frame shape is ``{"type": "event", "payload": <event dump>}``; the family is
    named on the PAYLOAD. One predicate for both places the bridge hands frames to a
    viewer (live ``publish`` and the ``events`` replay), so the gate cannot hold on one
    path and leak on the other.
    """
    if frame.get("type") != "event":
        return False
    payload = frame.get("payload")
    return isinstance(payload, Mapping) and payload.get("type") == SUPPLEMENT_EVENT_TYPE


#: The complete peer-source family a recovery history delta may carry. Named
#: ONCE so the live gate, the replay projection and the tests all speak of the
#: same keys. ``journal_generation`` is ALSO a wake payload's legitimate key,
#: which is why both helpers are scoped to ``history_delta`` payloads and never
#: key-match across events.
HISTORY_DELTA_FAMILY_KEYS = ("journal_generation", "journal_ordinals", "entry_times")


def history_delta_family_frame(frame: Mapping[str, Any]) -> bool:
    """Whether one bridge frame is a history delta carrying any family key."""
    if frame.get("type") != "event":
        return False
    payload = frame.get("payload")
    if not isinstance(payload, Mapping) or payload.get("type") != "history_delta":
        return False
    return any(key in payload for key in HISTORY_DELTA_FAMILY_KEYS)


def strip_history_delta_family(frame: dict[str, Any]) -> dict[str, Any]:
    """The same frame with the family keys removed FROM THE PAYLOAD ONLY.

    A non-declaring subscriber's build predates the negotiation and must not
    meet the family at all; the pre-negotiation frame is exactly this frame
    without the keys, so the stripped variant IS the legacy bytes.
    """
    payload = {
        key: value
        for key, value in frame["payload"].items()
        if key not in HISTORY_DELTA_FAMILY_KEYS
    }
    return {**frame, "payload": payload}


class PreEncodedFrame(dict[str, Any]):
    """A dict frame paired with its pre-encoded ASCII SSE wire payload.

    Subclasses ``dict`` so every replay consumer and test that inspects frame
    keys or compares against plain dicts keeps working unchanged while
    ``_sse_data()`` emits ``sse_chunk`` in O(1) without serializing once per
    subscriber.
    """

    __slots__ = (
        "sse_chunk",
        "byte_len",
        "_without_inline_ui",
        "_without_provider_login",
        "_with_provider_login",
        "_inline_ui_variants",
    )

    def __init__(self, frame: Mapping[str, Any]) -> None:
        super().__init__(frame)
        encoded = _row_clip.wire_json(frame)
        self.sse_chunk: str = "data: " + encoded + "\n\n"
        # ``wire_json`` uses ``json.dumps(..., separators=(",", ":"))`` with
        # default ``ensure_ascii=True``, so ``len(encoded)`` is the exact UTF-8
        # byte length on the wire.
        self.byte_len: int = len(encoded)
        self._without_inline_ui: PreEncodedFrame | None = None
        self._without_provider_login: PreEncodedFrame | None = None
        self._with_provider_login: PreEncodedFrame | None = None
        self._inline_ui_variants: dict[tuple[bool, bool], PreEncodedFrame] = {}

    @property
    def encoded_json(self) -> str:
        return self.sse_chunk[6:-2]

    def without_inline_ui(self) -> PreEncodedFrame:
        """Return a lazily cached frame with desktop ``inline_ui`` stripped."""
        cached = self._without_inline_ui
        if cached is not None:
            return cached
        stripped = without_desktop_inline_ui(self)
        if stripped is self:
            self._without_inline_ui = self
        else:
            self._without_inline_ui = PreEncodedFrame(stripped)
        return self._without_inline_ui

    def with_provider_login(self, capable: bool) -> PreEncodedFrame:
        """Return the independently encoded variant for one viewer capability."""
        cached = self._with_provider_login if capable else self._without_provider_login
        if cached is not None:
            return cached
        filtered = filter_desktop_provider_login(self, capable=capable)
        variant = self if filtered is self else PreEncodedFrame(filtered)
        if capable:
            self._with_provider_login = variant
        else:
            self._without_provider_login = variant
        return variant

    def for_inline_ui(self, *, provider_login: bool, image_grid: bool) -> PreEncodedFrame:
        """Return the cached combined variant for one viewer's opt-ins.

        Filters only remove optional placements, so applying both filters is
        idempotent and each (provider, grid) pair serializes at most once per
        published frame.
        """
        key = (bool(provider_login), bool(image_grid))
        cached = self._inline_ui_variants.get(key)
        if cached is not None:
            return cached
        filtered = filter_desktop_image_grid(
            filter_desktop_provider_login(self, capable=key[0]), capable=key[1]
        )
        variant = self if filtered is self else PreEncodedFrame(filtered)
        self._inline_ui_variants[key] = variant
        return variant

    def __copy__(self) -> dict[str, Any]:
        return dict(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, Any]:
        return copy.deepcopy(dict(self), memo)


@dataclass(frozen=True, slots=True)
class _DetachWork:
    """The resources one :meth:`DesktopSessionBridge._quiesce_detach_locked` mark detached.

    One teardown generation: :meth:`DesktopSessionBridge._finish_detach` owns
    exactly these handles and touches no bridge field, so a new facade
    generation may be installed on the bridge while they are still being
    cancelled or disposed.
    """

    facade_task: asyncio.Task[Any] | None
    frontend_drain: asyncio.Task[Any] | None
    settle_task: asyncio.Task[Any] | None
    watch_task: asyncio.Task[Any] | None
    refresh_watch_task: asyncio.Task[Any] | None
    lease_warm_task: asyncio.Task[Any] | None
    read_attach_task: asyncio.Task[Any] | None
    warm_task: asyncio.Task[Any] | None
    unsubscribers: list[Callable[[], None]]
    remote: AttachedSession | None
    disposals: tuple[asyncio.Task[Any], ...]
    attention_task: asyncio.Task[Any] | None
    attention_refresh: asyncio.Task[Any] | None
    #: Whether this detach may schedule a bounded warm rebuild for a recently
    #: viewed session (false for a warm-eviction discard: that must not loop).
    allow_rewarm: bool = False


@dataclass(eq=False)
class DesktopSubscription:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    queue: asyncio.Queue[tuple[dict[str, Any], int] | None] = field(
        default_factory=lambda: asyncio.Queue(maxsize=REPLAY_COUNT)
    )
    queued_bytes: int = 0
    visible: bool = False
    can_notify: bool = False
    #: Whether this subscriber's renderer can consume ``frontend.replace``.
    #: False for every existing caller, which is what makes the move path
    #: refuse rather than silently leave a mounted viewer stale.
    frontend_replace: bool = False
    #: Whether this subscriber negotiated ``supplements-v1`` (the events route's
    #: ``?supplements=1``, memo §2.7): only then does the bridge hand it
    #: ``supplement_progress`` frames -- live or from replay. False for every
    #: caller that does not know the flag, which is what keeps an older renderer
    #: from meeting an event family it would paint as unknown (the same two-half
    #: negotiation the runtime's attach gate runs, with the query parameter as
    #: this transport's half).
    supplements: bool = False
    #: Whether this subscriber declared ``?diff_bindings=1`` (QA F5 on #3762):
    #: only then does its initial snapshot frame carry nested write/edit
    #: binding rows. Default False keeps an older renderer's rows unchanged.
    diff_bindings: bool = False
    journal_order: bool = False
    #: Whether this subscriber negotiated the COMPLETE peer-source contract
    #: (the events route's ``?peer_journal_source=1``): only then does the
    #: bridge hand it peer-origin ``journal_order_ready`` wakes. False for
    #: every caller that does not know the flag — the installed UI sends
    #: ``journal_order`` without it and must never meet a wake for a peer
    #: session whose complete read it never declared.
    peer_journal_source: bool = False
    #: Base inline UI and the authenticated provider capability are selected
    #: before queue admission, so each subscriber pays only for its own wire form.
    inline_ui: bool = False
    inline_ui_provider_login: bool = False
    inline_ui_image_grid: bool = False
    #: Raw viewer request, retained so a cold attach can be revalidated before
    #: the first replay/snapshot admission. None preserves reduced test callers.
    inline_ui_provider_login_requested: bool | None = None
    inline_ui_image_grid_requested: bool | None = None
    expires: float = 0.0
    overflow: bool = False
    #: False until ``events`` has finished the OPEN handshake -- i.e. until the
    #: snapshot, and the frames published after its watermark, have been handed
    #: to the transport. Before that the queue holds only frames the snapshot
    #: supersedes, so a full queue is EVICTION, not failure (see ``publish``).
    opened: bool = False
    #: True once the snapshot this subscriber waits for has CAPTURED its state
    #: and watermark but is still being built off the loop (``snapshot``'s
    #: ``on_capture``). Frames published from here on are ABOVE that watermark
    #: -- not superseded -- so ``publish`` must treat a full queue as it does
    #: for an opened reader (fold, else gap), never evict them. ``events``
    #: empties the queue of the superseded frames at that same instant, so the
    #: build starts with the whole queue budget free.
    captured: bool = False
    #: True once this subscription has lost its transport but is still holding
    #: the bridge open (see ``_arm_dwell``). A dwelling subscription has no
    #: reader, so ``publish`` skips it, it keeps its place in ``subscribers``
    #: (it is what ``refresh_watch`` asserts residency from), and it can yield
    #: that slot to an incoming reader if the table fills.
    dwelling: bool = False
    #: When the dwell lets go, on the module's own clock (``time.monotonic()``
    #: offset). Carried on the subscription rather than inside the task so the
    #: deadline is INSPECTABLE: a test asserts it and moves it past, instead of
    #: waiting ``RECONNECT_DWELL_S`` out.
    dwell_until: float = 0.0
    #: True while an in-band RESYNC marker sits in this subscriber's queue (see
    #: :data:`RESYNC_MARKER`). One pending marker covers every oversized frame
    #: published before ``events`` dequeues it, because the snapshot it triggers
    #: is captured only then -- so further markers would only repeat that work.
    resync_pending: bool = False
    #: This viewer's base is not the facade's own state: it opened while the
    #: owner's stream was down, or the owner ended the view since. Frames are
    #: withheld (they apply to a base it does not have) until the stream is live,
    #: and then ONE resync snapshot brings it up to date. What it has on screen
    #: stays there meanwhile. Only ever set on a peer's conversation.
    awaiting_live: bool = False


def _inline_ui_frame_for_subscription(
    frame: dict[str, Any],
    sub: DesktopSubscription,
    *,
    provider_login_capable: bool | None = None,
    image_grid_capable: bool | None = None,
) -> PreEncodedFrame:
    encoded = frame if isinstance(frame, PreEncodedFrame) else PreEncodedFrame(frame)
    if not sub.inline_ui:
        return encoded.without_inline_ui()
    pl_cap = (
        sub.inline_ui_provider_login if provider_login_capable is None else provider_login_capable
    )
    ig_cap = sub.inline_ui_image_grid if image_grid_capable is None else image_grid_capable
    return encoded.for_inline_ui(provider_login=pl_cap, image_grid=bool(ig_cap))


def _json_copy(value: Any) -> Any:
    """A fresh copy of a JSON value, equal to ``json.loads(json.dumps(value))``.

    WHY NOT THE ROUND TRIP (conversation-first-paint R5, 2026-10-27). The open
    frame's ``_wire_rows`` used ``json.loads(entry.to_json())`` per row to copy
    a cached page's payload before the frame steps edit it: 12 ms for a 200-row
    page of the 51.7 MB fixture, on the event loop, before the snapshot. This
    walks the same tree in ~3 ms.

    WHY A COPY AT ALL: the page cache SHARES pages between requests
    (``page_cache.TranscriptPageCache.get``), so a wire row must never alias the
    cached entry. ``copy.deepcopy`` measured the same 12 ms as the round trip.

    IDENTICAL TO THE ROUND TRIP, NOT MERELY CLOSE. A page payload comes from
    ``json.loads`` of a journal line, so it is ``dict`` (str keys) / ``list`` /
    scalars, and those are copied directly; a float is the same object, so its
    ``repr`` (the wire spelling) cannot change. Anything else — a tuple, a
    non-``str`` key, a subclass — is what the round trip NORMALISES, so that
    subtree takes the round trip itself and keeps its exact old spelling.
    """
    kind = type(value)
    if kind is dict:
        out: dict[str, Any] = {}
        for key, item in value.items():
            if type(key) is not str:
                return json.loads(json.dumps(value))
            out[key] = _json_copy(item)
        return out
    if kind is list:
        return [_json_copy(item) for item in value]
    if kind is str or kind is int or kind is float or kind is bool or value is None:
        return value
    return json.loads(json.dumps(value))


def _start_index_refresh(
    root: Path,
    session_id: str,
    *,
    snapshot_budget: bool = False,
    executors: Any = None,
) -> Any:
    """Start a session's background index refresh from an open's read path.

    PRICED AGAINST THE BUDGET THAT IS ACTUALLY WAITING. ``transcript_index``
    defers a refresh whose hydration + rederivation cannot land inside its
    first-paint wait (``_FIRST_PAINT_WAIT_S``, the manifest's 200 ms). The
    desktop open frame's snapshot budget is its own, shorter one
    (``OPEN_FRAME_SNAPSHOT_BUDGET_S``, 120 ms), and a live paint hold is by
    definition that frame being built (the events route holds it from entry
    until the snapshot is written). So a refresh started here while a hold is
    live -- or by the frame's own ``_frame_index`` -- is priced against the
    snapshot's budget: a stale index whose decode cannot land inside it is
    deferred until the frame is out instead of starting its GIL-holding JSON
    step beside the frame, and ``refresh_paused_for_paint`` (asked with the
    same budget) tells the frame not to spend its budget awaiting it. Outside a
    hold the plain two-argument call is made unchanged, so substituted
    refreshers keep their signature.
    """
    from local_operator.session import transcript_index

    token = transcript_index._REFRESH_EXECUTORS.set(executors)
    try:
        if snapshot_budget or transcript_index.paint_hold_live(root, session_id):
            return transcript_index.start_refresh(
                root, session_id, wait_s=OPEN_FRAME_SNAPSHOT_BUDGET_S
            )
        return transcript_index.start_refresh(root, session_id)
    finally:
        transcript_index._REFRESH_EXECUTORS.reset(token)


@functools.lru_cache(maxsize=None)
def _local_build_advertises(feature_key: str) -> bool:
    """Whether THIS build's ``GET /v1/capabilities`` advertises ``feature_key``.

    The same map the renderer negotiates against (``server/features.py``),
    read as the build fact it is: a build that stops advertising an inline-UI
    family stops serving it on the local cold-inline-UI path with it, and no
    second constant can drift from that map.
    """
    from local_operator.server.features import static_feature_flags

    return int(static_feature_flags().get(feature_key, 0) or 0) >= 1


class DesktopSessionBridge:
    def __init__(
        self,
        root: Path,
        session_id: str,
        cwd: str,
        *,
        retiring: Callable[[], bool] | None = None,
        cwd_unconfirmed: bool = False,
        remote_row: SessionRow | None = None,
        draft: _Draft | None = None,
        executors: Any = None,
        attention_coordinator: AttentionCoordinator | None = None,
        on_computer_escalation: Callable[[dict[str, Any]], None] | None = None,
        on_facade_detached: Callable[[str], None] | None = None,
    ) -> None:
        self.root, self.session_id, self.cwd = root, session_id, cwd
        # Attention, companion facts and the opening-cut check can outlive their
        # deadlines: cancelling an await cannot stop a running thread. Use the
        # background lane for these so even two stuck reads leave snapshot
        # workers free to load history and serialize the fallback SSE frames.
        self._executors = executors
        self._open_worker = functools.partial(run_snapshot, executors)
        self._attention_coordinator: AttentionCoordinator | None = attention_coordinator
        self._on_computer_escalation = on_computer_escalation
        #: Pool hook told when this bridge's facade finishes detaching with
        #: ``allow_rewarm`` (see ``_DetachWork``). ``None`` for direct bridge
        #: constructions (tests, reduced apps) — they schedule no prewarm.
        self._on_facade_detached = on_facade_detached
        #: Whether the installed cold facade was built AHEAD of a viewer by
        #: :meth:`prewarm_facade` (so the next acquire must validate it against
        #: the journal/marker it was built from before serving it).
        self._facade_prewarmed: bool = False
        #: The source fingerprint captured when the current facade build
        #: STARTED (before it read anything). Compared at first real acquire
        #: so a prewarmed facade can never serve a journal that moved since.
        self._facade_source_sig: tuple[Any, ...] | None = None
        #: Set by :meth:`discard_idle_facade` so the detach it triggers (pool
        #: LRU eviction of a warm entry) never schedules another prewarm.
        self._warm_discarding: bool = False
        self._refresh_watch_task: asyncio.Task[None] | None = None
        self._refresh_watch_pending: bool = False
        #: A ``resume.SessionRow`` when ANOTHER DEVICE holds this conversation,
        #: ``None`` for one on this disk. THE ONE FACT THAT MAKES THIS BRIDGE
        #: REMOTE, and it is read twice below: the facade it builds (a viewer whose
        #: owner is the peer — never a second writer here, INV-1) and the two reads
        #: that must NOT be answered from this device's disk (progress receipts and
        #: the durable transcript).
        #:
        #: Taken as the ROW rather than a device id, because the row is what the
        #: viewer needs seeded: the peer's name for the conversation, its model and
        #: its cwd come from this one read, and a second lookup would be a second
        #: chance for the two to disagree.
        self.remote_row = remote_row
        # Why this bridge must not start a runtime, asked of the daemon's own
        # state rather than cached: the flag flips ONCE, mid-life, when the
        # retirement poll runs (``server/retire.py``), and a bridge built before
        # that must see it too. Defaulted so every direct construction — the
        # tests', a reduced app's — is an ordinary admitting bridge.
        self.retiring_probe = retiring or _never_retiring
        self.remote: AttachedSession | None = None
        #: A peer facade's state as built, before any stream delivered to it: the
        #: listing's name and nothing more. It is what a viewer that arrives while
        #: the owner's stream is down is shown (:meth:`_view_is_retained`).
        self._unattached_state: Any | None = None
        #: A viewer of this epoch was opened on less than the owner's stream holds,
        #: so a cursor alone no longer proves what its holder has on screen.
        self._opened_on_less = False
        #: Facades being disposed after :meth:`_forget_remote_view`; asyncio keeps
        #: only a weak reference to a bare task.
        self._disposals: set[asyncio.Task[None]] = set()
        #: The one off-loop snapshot build in flight, keyed by what it was
        #: built from (see ``_wire_state_off_loop``).
        self._wire_inflight: _WireBuild | None = None
        self.epoch = uuid.uuid4().hex
        self.sequence = 0
        self.replay: deque[tuple[dict[str, Any], int]] = deque()
        self.replay_bytes = 0
        #: Recent one-shot announcements (see :meth:`publish_once`), oldest first.
        #: Cleared with the replay on every epoch change, because a new epoch is a
        #: connection whose cursor cannot reach the old frames anyway.
        self.announced: deque[str] = deque()
        self.subscribers: dict[str, DesktopSubscription] = {}
        #: The in-flight dwell timers, keyed by subscription id (see
        #: ``_arm_dwell``). Held so teardown can cancel them: a forgotten bridge
        #: must leave no task asserting presence on its behalf.
        self._dwell_tasks: dict[str, asyncio.Task[None]] = {}
        #: Bounded passive live residency timer (see :data:`PASSIVE_LIVE_DWELL_S`).
        self._passive_dwell_task: asyncio.Task[None] | None = None
        self._passive_dwell_until: float = 0.0
        #: When the last subscriber STREAM ended, and whether the bridge itself
        #: revoked that stream (overflow). The dwell's policy evaluated from a
        #: TIMESTAMP rather than from a generator's ``finally`` -- see
        #: ``note_stream_ended`` and ``_within_stream_grace``. ``None`` until a
        #: stream has ended, which is what keeps a response that was never
        #: consumed (the route's ``BackgroundTask`` path) detaching immediately.
        self.stream_ended_at: float | None = None
        self.stream_ended_overflowed = False
        self.users = 0
        #: Count of active server-side resident pins holding this bridge alive.
        self._resident_pins_count: int = 0
        #: Whether :meth:`close` has run for this bridge. Read only by the
        #: subscriber-stream end log (C5), to name "bridge dispose" instead of
        #: the "client disconnect" every ordinary SSE teardown would report:
        #: ``close`` ends every subscriber through the same ``_disconnect`` a
        #: slow-client overflow uses, so the cause is not recoverable from the
        #: subscription alone. No behaviour reads it.
        self._closing = False
        self._order_pending: dict[str, tuple[dict[str, Any], tuple[int, int, float] | None]] = {}
        self._order_correction: asyncio.Task[Any] | None = None
        #: THE PEER SOURCE-AVAILABILITY FLIGHT (complete peer-source contract):
        #: ONE coalesced wait per debt wave, started when a complete-negotiated
        #: stored read finds the owner's index ``building``. Its outcome is a
        #: metadata-only ``journal_order_ready`` wake (or the explicit
        #: reconcile correction), published only after rechecking this bridge.
        self._source_wait_task: asyncio.Task[Any] | None = None
        #: Whether the LAST flight failed for the current wave. A failed wait
        #: is not retried on every sweep. A current ``ready`` read recovers it;
        #: source/connection changes or lost negotiation invalidate the old
        #: wave rather than handing its failure to another source. A build
        #: beyond the lane's bound answers ``unavailable`` on explicit retry
        #: until actual readiness, never a dead promise of another wake.
        self._source_wait_failed = False
        # A failed wave belongs to one source/connection, not the session ID:
        # placement and attach reconnects can change while a stored hop awaits.
        self._source_wait_owner = ""
        self._source_wait_client: AttachClient | None = None
        self._source_wait_wave = 0
        self.touched = time.monotonic()
        self.lock = asyncio.Lock()
        self.watch_lock = asyncio.Lock()
        self.move_lock = asyncio.Lock()
        #: The single-flight cold facade build, if one is in progress (see
        #: :meth:`_start_facade_build_locked`). Awaited OUTSIDE ``self.lock`` so a
        #: same-session open arriving during the build joins the build instead of
        #: queueing behind the bridge lock every other operation needs.
        self._facade_task: asyncio.Task[AttachedSession] | None = None
        #: Teardowns currently running OUTSIDE ``self.lock`` (see
        #: :meth:`_start_detach_locked`). Tracked so :meth:`close` can await any
        #: teardown still in flight, including one for an earlier facade generation.
        self._teardown_tasks: set[asyncio.Task[None]] = set()
        self.unsubscribers: list[Any] = []
        #: Per-JOB reference count of the trajectory subscriptions this bridge
        #: holds on its owner connection — the desktop child reader's live path
        #: (see :meth:`watch_trajectory` and :meth:`load_child_trajectory`).
        #:
        #: WHY REFCOUNTED, AND WHY IT LIVES HERE. One bridge is shared by every
        #: window, tab and feed watching this session (``self.subscribers``, all
        #: reading ONE attach connection), so the owner-side ``watch_job`` is not
        #: something a caller can own alone. An un-refcounted unload has a
        #: failure mode that is silent and invisible on screen: window A closes
        #: the reader, the unload releases the subscription, and window B's page
        #: simply stops growing. Every row B already holds stays correct, so
        #: nothing says anything is wrong until someone notices the child did
        #: work that never appeared. The count is what makes A's close a no-op
        #: for B — the single most likely regression in this feature.
        #:
        #: Keyed by JOB id rather than by the child's session id: the retained
        #: window lives on the job, and a child with a superseded attempt has
        #: two job ids over one session directory, one of which the reader
        #: holds.
        #:
        #: COUNTS BELONG TO A CONNECTION, which is what
        #: :attr:`_trajectory_watch_client` records: a reconnect rebinds this
        #: bridge's owner IN PLACE (the same facade, the same store, a new
        #: ``_client``), and the connection that carried the ``watch_job`` calls
        #: away takes their counts with it. See
        #: :meth:`_drop_counts_from_a_replaced_connection`.
        self._trajectory_watches: dict[str, int] = {}
        #: The owner connection (:attr:`_owner_connection`) the counts above
        #: were taken on, or ``None`` before the first one. Compared by OBJECT
        #: IDENTITY because that is the only handle this side has on "the
        #: connection I subscribed on": ``AttachedSession`` exposes no epoch for
        #: the attach socket, and it builds a fresh ``AttachClient`` per connect.
        self._trajectory_watch_client: AttachClient | None = None
        self.watch_task: asyncio.Task[None] | None = None
        #: The in-flight speculative engage started by :meth:`warm`, held so
        #: the event loop keeps a strong reference to it. A bare
        #: ``create_task`` with no referent may be garbage collected mid-flight
        #: (asyncio only holds a weak reference), which would make the warm
        #: silently do nothing on an arbitrary subset of requests — the worst
        #: possible failure for a latency optimisation, because the slow path
        #: it leaves behind is the correct one.
        self.warm_task: asyncio.Task[None] | None = None
        #: The lease-driven warm's retry loop (see :meth:`_lease_warm_loop`).
        #: Separate from ``warm_task`` because it outlives one engage: it holds
        #: the LEASE's intent across attempts, while ``warm_task`` is the single
        #: engage it (or the ``/warm`` route) has in flight at any moment.
        self.lease_warm_task: asyncio.Task[None] | None = None
        #: The READ envelope's attach attempt, single-flight per bridge and run
        #: OUTSIDE ``self.lock`` (see :meth:`acquire`). Held for the same reason
        #: ``warm_task`` is: asyncio keeps only a weak reference to a bare task.
        self.read_attach_task: asyncio.Task[bool] | None = None
        #: The attempts some read ANSWERED ahead of, i.e. painted the cold facade
        #: an attempt may be about to replace. Only those attempts owe a
        #: ``frontend.replace`` when they settle (see :meth:`_read_attach_settled`):
        #: an attach that landed inside the grace was already in the frame that
        #: read served.
        #:
        #: KEYED BY ATTEMPT, NOT A BRIDGE FLAG (review round 1, F3). One flag reset
        #: by every new attempt lost a correction: reader A outruns T1, T1 settles
        #: with its done-callback still queued, reader B finds T1 done and starts
        #: T2 (clearing the flag), and T1's callback then saw nothing to publish,
        #: leaving A's pane on the cold view with no transition. An attempt's own
        #: membership here cannot be cleared by a later one.
        self.read_attach_outran: set[asyncio.Task[bool]] = set()
        #: The read-attach task this bridge started for an ownerless cold facade
        #: and deliberately did not await (see :meth:`acquire`). While it is the
        #: live task, ``_cold_fields`` does not report it as an ``attaching``
        #: dial in flight and its settle publishes no redundant cold
        #: ``frontend.replace``.
        self._read_attach_ownerless_task: asyncio.Task[bool] | None = None
        #: Pending read-attach grace waits for opens that carry an
        #: ``OpenFrameTiming`` (the ``/events`` first frame). ``acquire`` starts
        #: the bounded wait as its own task and the open's first ``snapshot``
        #: joins it inside the parallel-read gather, so the grace overlaps the
        #: history/attention reads instead of running serially before them (see
        #: :meth:`_await_open_attach_gate`). Keyed by the request's own timing
        #: carrier, so concurrent opens on one bridge never await each other's
        #: grace; the entry is dropped when the gate finishes.
        self._open_attach_gates: dict[OpenFrameTiming, asyncio.Task[None]] = {}
        #: Durable watermark of the earliest cold local snapshot served before
        #: the current facade finished binding; drained into a single bounded
        #: ``HistoryDeltaEvent`` on ``cold: true -> false``.
        self._cold_snapshot_cut: _ColdSnapshotCut | None = None
        #: Off-loop settle task handling cold-gap delta emission and coalesced
        #: ``frontend.replace`` frames without calling ``self.state()`` on the loop.
        self._settle_publish_task: asyncio.Task[None] | None = None
        self._settle_replace_pending: bool = False
        #: The runtime pid the lease-driven warm last left the viewer BOUND to, so
        #: the next cold period can ask how that runtime ended before it decides
        #: whether to pace (see :meth:`_lease_warm_loop`). ``None`` is "unknown",
        #: which is charged, never excused.
        self.warm_served_pid: int | None = None
        #: Whether a warm has been SERVED on this intent. Distinct from the pid,
        #: which may legitimately be unknown for a served attempt.
        self.warm_served = False
        #: The served pid whose exit was already probed, so the probe runs once
        #: per served runtime rather than once per pacing pass (see
        #: :meth:`_probe_served_runtime`).
        self.warm_probed_pid: int | None = None
        #: The in-flight attention read shared by the snapshot and the poll loop,
        #: so a contended store is asked once rather than once per caller.
        self.attention_refresh: asyncio.Task[dict[str, Any]] | None = None
        #: Whether a snapshot went out with attention state it could not confirm
        #: in time, so the refresh that lands afterwards must publish the
        #: ``attention`` frame even when this bridge had no baseline before.
        self.attention_served_stale = False
        #: Monotonic count incremented synchronously whenever
        #: :meth:`refresh_attention` commits a fresh read via
        #: :meth:`_apply_attention_state`, so :meth:`snapshot` can tell at
        #: capture time whether its shielded refresh landed before capture
        #: without letting unrelated coordinator polls mask a still-blocked read.
        self._attention_applied_seq = 0
        #: Monotonic time ``self.attention`` was last CONFIRMED against the store:
        #: a read landed (this bridge's own refresh -- the only source for a
        #: peer's conversation -- or a poll push carrying a ``state_many`` read).
        #: The shared coordinator's ticks confirm every subscribed session's
        #: held state again through :meth:`AttentionCoordinator.confirmed_at`
        #: without writing back to the bridge. A snapshot inside
        #: ``ATTENTION_SNAPSHOT_FRESH_S`` of a confirmation answers from the value
        #: in hand instead of paying for another read (see ``_attention_fresh``).
        self._attention_confirmed_at = 0.0
        #: Pace for the next lease-driven attempt, valid only between an attempt
        #: that failed and the retry it earned; ``warm_not_before`` is the
        #: monotonic deadline, ``warm_backoff_s`` the value it was set from so
        #: the next failure can double it. Both reset when the intent is served
        #: or the bridge detaches, so a fresh intent starts from the base.
        self.warm_backoff_s = 0.0
        self.warm_not_before = 0.0
        self.attention_task: asyncio.Task[None] | None = None
        self.attention: dict[str, Any] = {}
        self.attention_poll_key: tuple[Any, bool] | None = None
        #: Set for the duration of ``_move_session`` (contract §C). Read by
        #: :meth:`subscribe` so a legacy viewer can neither be left stale by an
        #: in-flight move nor admitted behind its precondition check.
        self.move_in_progress = False
        #: Set when a move ended with an UNKNOWN owner outcome (contract §A), so
        #: the next operation settles which directory is in force before it
        #: resolves anything against this bridge: see
        #: :func:`_settle_unconfirmed_move`. Never a retry token — the receipt
        #: journal is what makes the request at-most-once.
        #:
        #: ALSO RECONSTRUCTED AT CONSTRUCTION by the pool, from the durable
        #: evidence (``marker != the live owner's record``, see
        #: :func:`_cwd_is_unconfirmed`), because a doubt that lives only in the
        #: bridge that watched the failure is discarded by the eviction and
        #: restart paths this flag exists to cover (review round 3, MAJOR-1).
        self.cwd_unconfirmed = cwd_unconfirmed
        #: Off-loop ``_cwd_is_unconfirmed`` probe handed over by the pool when
        #: the bridge was built; settled inside ``acquire`` beside the facade
        #: build so it never sits on the cold-open locate stage.
        self._pending_unconfirmed_task: asyncio.Task[bool] | None = None
        #: Re-runnable probe factory kept for the life of an unresolved cold
        #: open's cwd doubt, so a failed probe is retried by the next acquire
        #: instead of leaving the bridge resident with ``cwd_unconfirmed=False``.
        self._unconfirmed_probe: Callable[[], Coroutine[Any, Any, bool]] | None = None
        #: The registered draft this bridge was built for, or ``None`` for a
        #: session resolved from its own directory (spec §1.3). Read ONLY by
        #: :meth:`_ensure_facade`, for the birth selection: a draft has no marker
        #: yet — ``create`` writes it later — so the spec MINTED with, which
        #: ``create`` is about to persist, is what the first engage must be born
        #: on. Scoped to this bridge's life: a later bridge for the same id
        #: resolves through the marker create wrote.
        self.draft = draft

    def has_legacy_subscriber(self) -> bool:
        """Whether any LIVE subscriber cannot consume ``frontend.replace``."""
        return any(not sub.frontend_replace for sub in self.subscribers.values())

    def refuse_if_incompatible_subscribers(self) -> None:
        """Refuse a move, before it mutates, if a mounted viewer cannot repaint.

        The replacement frame is the ONLY thing that carries the accepted
        directory to an already-mounted desktop viewer in the COLD case — there
        is no successor runtime to publish it — so moving with such a subscriber
        attached would leave it showing the old directory while the receipt
        claimed success (review R4). Refusing is the honest answer, and the
        sentence names the action.
        """
        if self.has_legacy_subscriber():
            raise RuntimeError(
                "This session is open in an older desktop window. Update the desktop "
                "app, then move again."
            )

    def publish_frontend_replace(self) -> None:
        """Publish this bridge's CURRENT frontend projection as a replacement.

        Desktop-only, and NOT an ordinary ``frontend.update`` — that is the whole
        point (review R4). A local move installs state without touching the
        owner's clock, so a delta would carry the owner's UNCHANGED epoch and
        sequence, and the shipped renderer rejects a same-sequence update as
        stale (measured against the real reducer, which drops it and leaves a
        cold viewer on the old directory forever). This frame is ordered by the
        BRIDGE's own outer cursor instead, and the renderer consumes it as the
        authoritative projection. It carries no history field, so it neither
        creates a gap nor invalidates a history cursor.
        """
        if self.remote is None:
            return
        self.publish(
            # The whole bounded ``FrontendSync`` from ``state()``, not just its
            # ``snapshot``: the consumer needs the owner's epoch alongside the
            # state, and sending the sync payload keeps this frame's ``frontend``
            # field the same shape as the bootstrap snapshot's.
            "frontend.replace",
            {"frontend": self.state(), **self._cold_fields()},
        )

    def _cold_fields(self) -> dict[str, Any]:
        """The cold contract as the wire states it — see ``docs/DESKTOP_API.md``.

        ``cold`` is the boolean every existing renderer reads; ``cold_reason`` is
        the TOKEN that says which of the three cases it is, and ``attaching`` says
        an authenticated dial is retained and its canonical state has not arrived
        yet. Computed together, deliberately, so no frame can state one and
        contradict another — a frame claiming ``cold: false`` while a dial sat
        unsynced is the exact conflation these tokens exist to remove.

        Three facts the bridge can actually establish, and no copy: the token is
        the contract and the sentence belongs to the surface (the same discipline
        the routes' error ``code`` already follows). ``no-runtime`` for a facade
        with no remote at all; otherwise the facade classifies it (see
        ``AttachedSession.cold_reason``), defaulting to ``no-runtime`` for a cold
        facade no read has classified — which is what makes the field safely
        ADDITIVE for a reader that predates it, since
        ``cold ? "no-runtime" : null`` is the documented fallback.
        """
        remote = self.remote
        if remote is None:
            return {"cold": True, "cold_reason": "no-runtime", "attaching": False}
        # An attach that is IN FLIGHT behind a served read is ``attaching`` too:
        # the frame that answered first is cold only because the paint did not
        # wait for it, and the frame the attempt publishes when it settles
        # (``_read_attach_settled``) carries the verdict. Reporting ``False``
        # there would say "nothing is coming" over an attach that is.
        in_flight_task = self.read_attach_task
        in_flight = (
            in_flight_task is not None
            and not in_flight_task.done()
            and in_flight_task is not self._read_attach_ownerless_task
        )
        verified_at = remote.verified_at
        if remote.is_cold or verified_at is None:
            # NOTHING REPORTS LIVE WITHOUT AN ANSWERED ROUND TRIP (§6 rule 1).
            # ``is_cold`` alone cannot carry that claim: it is three local
            # disjuncts with no round trip in it, so a facade whose owner has
            # been SIGSTOPped reads live for as long as its socket stays open —
            # the measured false-live this rule exists to remove.
            #
            # ``owner-silent`` is the closed-vocabulary token for exactly this
            # state and the docstring above already defines it: "a pid DOES hold
            # the lease ... and did not deliver canonical state inside the
            # read's budget". ``remote.cold_reason`` returns ``None`` on a
            # non-cold facade (it is derived from ``is_cold``), so this branch
            # supplies the token rather than publishing a null reason with a
            # cold verdict.
            #
            # ``attaching`` is True here even when ``is_cold`` is False — a dial
            # exists and its state is not verified — which keeps §6 rule 4
            # (``cold: false`` and ``attaching: true`` mutually exclusive) true
            # by construction rather than by inspection.
            return {
                "cold": True,
                "cold_reason": remote.cold_reason or "owner-silent",
                "attaching": remote.attaching or in_flight or not remote.is_cold,
            }
        return {
            "cold": False,
            "cold_reason": None,
            "attaching": False,
            # Published ONLY with the live half, so "a cold facade never carries
            # ``verified_at``" is a property of the frame rather than a hope, and
            # a reader that needs "now" has the stamp it must age itself (§6
            # rule 2: age is the reader's, never the writer's).
            #
            # WHAT THIS STAMP DOES NOT YET DO, and the next reader of this
            # function is the one who needs it: **no shipped client reads
            # ``verified_at``** — `git grep verified_at origin/main` in
            # `local-operator-ui` returns nothing, and so does a search for
            # ``"(warm|warming)"`` — so nothing ages this stamp in the field.
            # A frozen owner therefore still yields a live frame, and it was
            # measured: a frame served **21.0/21.1 s** after the owner was
            # SIGSTOPped still carried `cold:false, cold_reason:null,
            # attaching:false, verified_at=<the old stamp>`, with nothing
            # degrading it. The rule this site enforces is "no live claim
            # WITHOUT an answered round trip", which holds; "no live claim on a
            # STALE round trip" is the passive-frame aging budget (R10) and is
            # deliberately not here. Until R10 lands, a passive frame can still
            # show a frozen owner as live. The reader's own budget, when one
            # exists, is ``session/runtime/types.py``'s
            # ``LIVE_FRESHNESS_BUDGET_S``; the control route does not wait for
            # that budget — ``DesktopSessionBridge.warm`` asks and bounds the
            # ask at ``WARM_VERIFY_BUDGET_S``.
            "verified_at": verified_at,
        }

    def _start_facade_build_locked(
        self,
        *,
        phase_times: dict[str, float] | None = None,
        trace_span: str | None = None,
    ) -> asyncio.Task[AttachedSession]:
        """Start (or join) this bridge's single-flight cold facade build.

        Called under ``self.lock``; the build itself is awaited OUTSIDE it (see
        :meth:`acquire`). ``_ensure_facade`` awaits ``open_remote_viewer`` or
        ``AttachedSession.cold`` — a journal read and model synthesis that can
        run seconds on a large session — and holding the bridge lock across it
        made every same-session open (a second tab, a reconnect, a /watch
        lease) wait the whole build: the defect already fixed for
        ``attach_existing``, one level up. One flight per bridge: a caller that
        arrives while the build is running awaits the same task instead of
        constructing a second facade. A failed build settles the task and the
        next attempt starts fresh.
        """
        running = self._facade_task
        if running is not None and not running.done():
            return running
        # Captured BEFORE the build reads anything: a journal that changes
        # while the build runs must be seen as a mismatch at the next validate
        # (never masked), so a prewarmed facade can be rebuilt rather than
        # serving state that predates the change.
        self._facade_source_sig = _facade_source_signature(self.root, self.session_id)
        coro = (
            self._ensure_facade(phase_times=phase_times, trace_span=trace_span)
            if phase_times is not None
            else self._ensure_facade()
        )
        task = asyncio.create_task(coro)
        self._facade_task = task

        def settle(settled: asyncio.Task[AttachedSession]) -> None:
            if self._facade_task is settled:
                self._facade_task = None
            # Retrieve the outcome so a cancelled waiter (or a teardown that
            # cancelled the orphaned build) never leaves an unretrieved task
            # exception on the loop; waiters that remain still see it.
            if not settled.cancelled():
                settled.exception()

        task.add_done_callback(settle)
        return task

    async def prewarm_facade(self) -> AttachedSession | None:
        """Build (or join) this bridge's cold facade ahead of any viewer.

        The AHEAD-OF-TIME half of the F3 prewarm: the heavy work runs where the
        cold path already runs it (``_ensure_facade`` off the event loop in
        its own tasks), the single-flight ``_facade_task`` is the SAME task a
        racing click's ``acquire`` joins via ``_start_facade_build_locked``, so
        a click during the build never constructs a second facade. This does
        NOT take a user reference and does NOT bound an owner: a prewarmed
        facade is the ordinary cold one, only built earlier. ``_facade_prewarmed``
        marks it so the first real acquire validates the source fingerprint
        before serving it.
        """
        async with self.lock:
            if self._closing:
                return None
            if self.remote is not None:
                return self.remote
            running = self._facade_task
            if running is not None and not running.done():
                task = running
            else:
                self._facade_prewarmed = True
                task = self._start_facade_build_locked()
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled():
                # The single-flight build was cancelled by this bridge's own
                # teardown (close/eviction): not our caller asking to stop, so
                # the prewarm queue keeps its next candidates.
                return None
            raise
        except Exception:  # noqa: BLE001 — a failed prewarm is just a cold open later
            logger.debug("facade prewarm failed for %s", self.session_id, exc_info=True)
            return None

    async def discard_idle_facade(self) -> None:
        """Drop a prewarmed facade from an idle bridge (pool LRU eviction).

        Runs the same lock-free detach the ordinary teardown uses and marks
        ``_warm_discarding`` so the detach's completion hook does not schedule
        another prewarm for the entry just evicted.
        """
        detach_task: asyncio.Task[None] | None = None
        async with self.lock:
            if self._closing or self.users > 0 or self.dwelling or self.remote is None:
                return
            self._facade_prewarmed = False
            self._warm_discarding = True
            detach_task = self._start_detach_locked()
        if detach_task is not None:
            await asyncio.shield(detach_task)

    def _facade_signature_current(self) -> bool:
        """Whether the current facade was built from what is on disk NOW."""
        return self._facade_source_sig == _facade_source_signature(self.root, self.session_id)

    def _start_detach_locked(self) -> asyncio.Task[None]:
        """Quiesce the bridge state under the lock and start its teardown task.

        Called under ``self.lock``. THE STATE MARK HAPPENS HERE, SYNCHRONOUSLY:
        every handle the teardown must cancel or await (facade build, dwells,
        frontend drain, watch/warm loops, read attach, attention pollers), the
        subscriber unsubscribers and the facade itself are captured and
        detached from ``self`` before this returns. The teardown BODY then runs
        in its own task OUTSIDE ``self.lock`` and touches only those captured
        references — it awaits cancellation and owner-connection disposal that
        can take seconds on a loaded host, and a same-session open arriving
        meanwhile sees the already-cleared state and may build a fresh facade
        immediately instead of waiting the whole teardown. Previously
        ``release``, dwell expiry and ``close`` held the bridge lock across
        ``_detach``, so every same-session open arriving at that moment queued
        behind the full disposal.

        The task is tracked in ``_teardown_tasks`` so ``close`` can await any
        teardown still in flight (including one started for an earlier facade
        generation) before the bridge is considered gone.
        """
        work = self._quiesce_detach_locked()
        task = asyncio.create_task(self._finish_detach(work))
        self._teardown_tasks.add(task)

        def settle(settled: asyncio.Task[None]) -> None:
            self._teardown_tasks.discard(settled)
            # Retrieve the outcome so a teardown nobody awaits (its caller
            # cancelled at the shield) never leaves an unretrieved task
            # exception on the loop; waiters that remain still see it.
            if not settled.cancelled():
                settled.exception()

        task.add_done_callback(settle)
        return task

    async def acquire(
        self,
        *,
        read: bool = False,
        control_only: bool = False,
        join_warm: bool = False,
        ingress_trace: open_trace.DesktopEventsIngressTrace | None = None,
        open_timing: OpenFrameTiming | None = None,
    ) -> AttachedSession:
        """Take one reference on this bridge, binding the owner if it is cold.

        ``control_only`` reserves the same reference without binding display
        state. Durable ask controls own their authenticated one-shot connection;
        transient epoch-bound gates must keep the normal acquisition path.

        ``read`` is the READ envelope, and it is a property of the ROUTE rather
        than of the facade: reading state must never be able to fail because an
        existing runtime was too busy to answer, because the durable answer is on
        disk in the same process (``snapshot``/``history``). Read mode therefore
        bounds its one attempt at ``READ_ATTACH_BUDGET_S`` and answers cold when
        it does not land, keeping the authenticated dial for the rollover. The
        CONTROL envelope (the default) is one attempt bounded at
        ``DESKTOP_CONTROL_ATTACH_S``, and a raise the route ladder turns into a
        named refusal — a write that was not admitted must say so rather than be
        reported as a served read.

        THE ATTACH RUNS OUTSIDE ``self.lock``, in both envelopes, and that is
        the fix for the reported 17-20 s reads. The lock now orders only what it
        has to — the reference count, which single-flight task owns a facade
        build or a teardown, the epoch/replay reset and the read-attach
        registration — and is no longer held across the cold facade build
        (``_start_facade_build_locked``), ``attach_existing`` or ``_detach``
        (``_start_detach_locked``). It used to be held across all three, so a
        same-session open queued behind another caller's 15 s control attach
        (measured with a SIGSTOPped owner: 16.9-20.0 s, which the renderer's
        20 s deadline cut into "the backend could not complete this request")
        or behind a cold build / teardown in progress. Holding a reference is
        what makes leaving the lock safe: ``_detach`` runs only at ``users == 0``
        (or from ``close``), so the facade cannot be disposed under a caller
        that is still attaching it, ``attach_existing`` serialises dials on the
        facade's own ``_bind_lock``, and a teardown marks its state synchronously
        under the lock before disposing outside it (``_quiesce_detach_locked``),
        so an ``acquire`` arriving during a teardown sees the cleared state and
        builds a fresh facade without waiting for the old disposal.

        A READ DOES NOT WAIT FOR ITS ATTACH beyond ``READ_FIRST_FRAME_GRACE_S``.
        The attempt is a single-flight task (``read_attach_task``): a healthy
        owner lands inside the grace, so its first frame is live exactly as
        before, and a busy one answers cold at once while the attach carries on
        behind the paint and announces its outcome as a ``frontend.replace``
        (see :meth:`_read_attach_settled`).

        For the ``/events`` open (the caller that passes ``open_timing``) that
        bounded wait runs as the bridge's gate task and ``snapshot`` joins it
        inside its parallel-read gather, so it overlaps the history/attention
        reads instead of preceding them serially; the frame is still captured
        only after the gate (or the attach) settles, so the grace and the
        live-first-frame property are unchanged. Traced opens and every other
        read route keep the inline wait.
        """
        tracing = open_trace.enabled()
        trace_id = uuid.uuid4().hex if tracing else None
        owner_lookup_trace = (
            open_trace.ReadAttachOwnerLookupTrace(trace_id)
            if read and ingress_trace is not None and trace_id is not None
            else None
        )
        if ingress_trace is not None:
            # Join the existing acquisition diagnostics without copying their
            # session field into the new, payload-free request trace. Keep this
            # extra write outside the existing acquire/witness duration.
            ingress_trace.mark("desktop.events.acquire", acquire_id=trace_id)
        trace_at = time.monotonic() if tracing else 0.0
        # Nested spans, not additive: birth/cold belong to facade, facade to
        # held. Missing fields mean the phase was skipped or did not finish.
        # Pass this call's metadata explicitly; readers share the bridge/task.
        phases: dict[str, float] | None = {} if tracing else None
        loop_handle: asyncio.Handle | None = None
        loop_delay_ms: float | None = None
        if tracing:
            # A single queued callback witnesses loop scheduling delay, not owner
            # responsiveness. No heartbeat, bridge state, or work when disabled.
            def witness() -> None:
                nonlocal loop_delay_ms
                loop_delay_ms = (time.monotonic() - trace_at) * 1000

            loop_handle = asyncio.get_running_loop().call_soon(witness)
            open_trace.mark("a.acquire.start", session=self.session_id, acquire_id=trace_id)
        task: asyncio.Task[bool] | None = None
        draft_bridge: bool | None = None
        attach_landed: bool | None = None
        built_cold_here = False
        completed = False
        try:
            lock_wait_at = time.monotonic() if phases is not None else 0.0
            timing_lock_at = time.monotonic() if open_timing is not None else 0.0
            facade_task: asyncio.Task[AttachedSession] | None = None
            remote: AttachedSession | None = None
            built_facade_here = False
            warm_hit = False
            prewarm_stale = False
            joined_prewarm = False
            session_missing = False
            async with self.lock:
                if open_timing is not None:
                    open_timing.bridge_lock_s = time.monotonic() - timing_lock_at
                lock_at = time.monotonic() if phases is not None else 0.0
                if phases is not None:
                    phases["lock_wait_ms"] = (lock_at - lock_wait_at) * 1000
                # A TEARDOWN NEVER HOLDS THIS LOCK. Its state mark already ran
                # synchronously under it (see ``_quiesce_detach_locked``): every
                # handle, subscription list and the previous facade were detached
                # from ``self`` before the slow disposal task continued outside
                # the lock. So a reference taken here may build a new facade
                # immediately, while the old generation's disposal finishes.
                self.users += 1
                self.touched = time.monotonic()
                self._cancel_passive_dwell()
                self._warm_discarding = False
                built_facade_here = self.remote is None
                if not built_facade_here and self._facade_prewarmed:
                    if (
                        self.remote_row is None
                        and not (self.root / "sessions" / self.session_id).is_dir()
                    ):
                        # EXTERNALLY DELETED: fail closed exactly as the cold
                        # path's directory re-check does, rather than rebuilding
                        # an empty facade over the missing directory. Raised
                        # after the lock so the reference is still released.
                        self._facade_prewarmed = False
                        self._start_detach_locked()
                        session_missing = True
                    elif self._facade_signature_current():
                        # PREWARM HIT: the facade built ahead of the click is
                        # still built from exactly what is on disk now. It is
                        # claimed by this real open (no longer a warm entry) and
                        # the open's facade stage is the (microsecond) handoff.
                        warm_hit = True
                        self._facade_prewarmed = False
                    else:
                        # STALE WARM FACADE: the journal, marker or a folded
                        # sidecar moved after the prewarm read it. Discard it
                        # exactly as a teardown would and rebuild cold from
                        # today's bytes, so the open is byte-identical to a
                        # cold one (facade_ms real).
                        prewarm_stale = True
                        self._facade_prewarmed = False
                        self._start_detach_locked()
                        remote = None
                        built_facade_here = True
                if built_facade_here:
                    # THE FACADE BUILD IS SINGLE-FLIGHT AND RUNS OUTSIDE THIS
                    # LOCK (awaited below): holding the bridge lock across a cold
                    # build made every same-session open wait the whole build.
                    # A click that races a prewarm JOINS the prewarm's task here:
                    # record that so it is a prewarm hit/wait, not a cold miss.
                    joined_prewarm = (
                        self._facade_prewarmed
                        and self._facade_task is not None
                        and not self._facade_task.done()
                    )
                    self._facade_prewarmed = False
                    facade_task = self._start_facade_build_locked(
                        phase_times=phases, trace_span=trace_id
                    )
                else:
                    remote = self.remote
                if phases is not None:
                    phases["lock_held_ms"] = (time.monotonic() - lock_at) * 1000
            try:
                if session_missing:
                    raise KeyError("Unknown session")
                facade_at = time.monotonic() if phases is not None else 0.0
                timing_facade_at = time.monotonic() if open_timing is not None else 0.0
                if facade_task is not None:
                    remote = await asyncio.shield(facade_task)
                    if phases is not None:
                        phases["facade_ms"] = (time.monotonic() - facade_at) * 1000
                    if open_timing is not None:
                        open_timing.facade_s = time.monotonic() - timing_facade_at
                elif warm_hit:
                    # A prewarmed facade answered this open: the build happened
                    # ahead of the click, so the open's own facade stage is the
                    # handoff (near zero). The field is still emitted with its
                    # real near-zero work; a cold build still reports all of it.
                    if phases is not None:
                        phases["facade_ms"] = max(0.0, (time.monotonic() - facade_at) * 1000)
                    if open_timing is not None:
                        open_timing.facade_s = max(0.0, time.monotonic() - timing_facade_at)
                pending_unconfirmed = self._pending_unconfirmed_task
                if pending_unconfirmed is not None or self._unconfirmed_probe is not None:
                    # The pool's cold-open path started this probe before the
                    # bridge was built; every acquirer joins it HERE beside the
                    # facade build. The task stays on the bridge until it
                    # resolves so a second concurrent acquirer cannot skip the
                    # doubt as settled; a failure clears it but keeps the probe
                    # factory, so the next acquire retries rather than reading
                    # the lost doubt as confirmed.
                    while True:
                        if pending_unconfirmed is None:
                            probe = self._unconfirmed_probe
                            if probe is None:
                                break
                            pending_unconfirmed = asyncio.create_task(probe())
                            self._pending_unconfirmed_task = pending_unconfirmed
                        try:
                            self.cwd_unconfirmed = bool(await asyncio.shield(pending_unconfirmed))
                        except asyncio.CancelledError:
                            raise
                        except BaseException:
                            if self._pending_unconfirmed_task is pending_unconfirmed:
                                self._pending_unconfirmed_task = None
                            raise
                        if self._pending_unconfirmed_task is pending_unconfirmed:
                            self._pending_unconfirmed_task = None
                        self._unconfirmed_probe = None
                        break
                if open_timing is not None:
                    # One cheap diagnostic line per interactive open so the
                    # prewarm hit rate is trackable live (the ``[open-slow]``
                    # line only fires on slow opens, which a warm hit never
                    # is). Numbers and ids only, never conversation content.
                    # A click that joined an IN-FLIGHT prewarm is a prewarm
                    # hit/wait, not a cold miss, and queues no cold-click
                    # follow-up (the facade is already being warmed for it).
                    open_timing.facade_cold_open = facade_task is not None and not joined_prewarm
                    # WARNING, not INFO: the desktop sets no LOG_LEVEL, so its
                    # serve root drops INFO and the diagnostic would be
                    # invisible in production (same level as ``[open-slow]``).
                    if warm_hit:
                        logger.warning(
                            "[facade-prewarm] decision=hit reason=prewarm session=%s",
                            self.session_id,
                        )
                    elif joined_prewarm:
                        logger.warning(
                            "[facade-prewarm] decision=hit reason=prewarm-join session=%s",
                            self.session_id,
                        )
                    elif prewarm_stale:
                        logger.warning(
                            "[facade-prewarm] decision=stale reason=fingerprint session=%s",
                            self.session_id,
                        )
                    elif facade_task is not None:
                        logger.warning(
                            "[facade-prewarm] decision=miss reason=cold session=%s",
                            self.session_id,
                        )
                    else:
                        logger.warning(
                            "[facade-prewarm] decision=hit reason=resident session=%s",
                            self.session_id,
                        )
                assert remote is not None
                built_cold_here = built_facade_here and bool(getattr(remote, "is_cold", False))
                warm_cold_here = warm_hit and bool(getattr(remote, "is_cold", False))
                timing_attach_at = time.monotonic() if (read and open_timing is not None) else 0.0
                deferred_grace = False
                if read:
                    # A SHORT lock section only to register the single-flight
                    # read-attach task (``_start_read_attach`` needs the lock so
                    # two readers cannot both find none).
                    async with self.lock:
                        attach_lock_at = time.monotonic() if phases is not None else 0.0
                        if owner_lookup_trace is not None:
                            # Materialization can clear this marker after we yield
                            # to the flight; report the bridge scope at scheduling.
                            draft_bridge = self.draft is not None
                            task = self._start_read_attach(
                                remote, owner_lookup_trace=owner_lookup_trace
                            )
                        else:
                            task = self._start_read_attach(remote)
                        if phases is not None:
                            phases["lock_held_ms"] = (
                                phases.get("lock_held_ms", 0.0)
                                + (time.monotonic() - attach_lock_at) * 1000
                            )
                if read:
                    if task is not None:
                        # ``asyncio.wait`` rather than ``wait_for``: this caller stops
                        # WAITING at the grace, while the attempt belongs to the bridge
                        # and must not be cancelled with the request that started it
                        # (``wait`` never cancels what it waits on; a cancelled request
                        # leaves the task running for the other readers and the
                        # stream).
                        #
                        # A PEER'S CONVERSATION GETS A LONGER GRACE, and the reason is
                        # that the grace exists for the OPPOSITE situation. 50 ms is
                        # right when the durable answer is already on this disk: the
                        # paint cannot be improved by waiting, because the journal was
                        # read synchronously a moment ago. For a conversation on
                        # another device there IS no local durable answer -- the wire
                        # is the only source -- so a first paint that stops waiting at
                        # 50 ms is a first paint with NOTHING IN IT, and the renderer
                        # then spends a second round trip reconciling through
                        # ``/history``. Waiting up to the read attempt's own budget
                        # buys the whole transcript in the frame the click asked for,
                        # and a peer that does not answer inside it still gets the cold
                        # paint and its ``attaching`` flag exactly as before.
                        grace = (
                            REMOTE_READ_FIRST_FRAME_GRACE_S
                            if self.remote_row is not None
                            else READ_FIRST_FRAME_GRACE_S
                        )
                        # A COLD FACADE THIS ACQUIRE BUILT WITH NO OWNER CLAIM
                        # MIRROR HAS NOTHING TO WAIT FOR. ``LocalOwner.locate``
                        # answers ``(None, None)`` from the absent
                        # ``.session.pid`` mirror without scanning or dialling,
                        # so the attempt cannot land or classify anything the
                        # cold frame does not already say; waiting would only
                        # spend up to ``READ_FIRST_FRAME_GRACE_S`` (e.g. behind
                        # a busy blocking lane) on an answer that cannot change
                        # the frame. The attempt still runs single-flight (it
                        # arms the no-owner memo) and is tracked as ownerless so
                        # the frame does not report a dial in flight. An
                        # EXISTING owner (claim mirror present) and the peer
                        # envelope keep the grace unchanged: a healthy owner's
                        # attach must still land in the first frame.
                        skip_grace = (
                            (built_cold_here or warm_cold_here)
                            and self.remote_row is None
                            and not self._local_owner_claim_possible()
                        )
                        if skip_grace:
                            if phases is not None:
                                phases["selected_grace_ms"] = 0.0
                                phases["grace_elapsed_ms"] = 0.0
                                phases["grace_skipped"] = True
                            attach_landed = False
                            if owner_lookup_trace is not None:
                                # The acquire trace freezes the owner lookup
                                # result at acquire exit. Give the lookup that
                                # justified the skip a bounded chance to land
                                # (up to the grace this traced request would
                                # otherwise have spent) so a fast lookup is
                                # still attributed (none/record/pid_only) and a
                                # slow or blocked one stays unknown; the
                                # untraced open keeps the zero-wait skip.
                                await owner_lookup_trace.wait_recorded(grace)
                            if task.done():
                                attach_landed = (
                                    not task.cancelled()
                                    and task.exception() is None
                                    and bool(task.result())
                                )
                            else:
                                self.read_attach_outran.add(task)
                                self._read_attach_ownerless_task = task
                        elif open_timing is not None and not tracing:
                            # THE GRACE WAIT RUNS AS ITS OWN TASK, so the
                            # first snapshot's parallel reads (history,
                            # attention, cold asks, title) start now and run
                            # ALONGSIDE it: same bounded grace, same
                            # single-flight attempt, same first-frame outcome
                            # (``snapshot`` joins this gate in its gather
                            # before capturing state, so an attach landing
                            # inside the grace is still in the frame). Only
                            # the ordering changes: the wait no longer
                            # precedes those reads serially. Traced opens and
                            # every caller without ``open_timing`` (all other
                            # read routes) keep the inline wait unchanged.
                            gate = asyncio.create_task(
                                self._await_open_attach_gate(
                                    task,
                                    grace=grace,
                                    timing_attach_at=timing_attach_at,
                                    open_timing=open_timing,
                                )
                            )
                            self._open_attach_gates[open_timing] = gate
                            gate.add_done_callback(
                                lambda _done, timing=open_timing: self._open_attach_gates.pop(
                                    timing, None
                                )
                            )
                            deferred_grace = True
                        else:
                            if phases is not None:
                                phases["selected_grace_ms"] = grace * 1000
                            wait_at = time.monotonic() if phases is not None else 0.0
                            done, _ = await asyncio.wait({task}, timeout=grace)
                            if phases is not None:
                                phases["grace_elapsed_ms"] = (time.monotonic() - wait_at) * 1000
                            attach_landed = bool(done)
                            if not done:
                                self.read_attach_outran.add(task)
                    if open_timing is not None and not deferred_grace:
                        open_timing.attach_s = time.monotonic() - timing_attach_at
                elif not control_only:
                    # Only skip the bounded ``attach_existing`` probe when an
                    # active warm/engage is spawning a brand-new local runtime
                    # (no live owner record or pid exists yet). If an owner
                    # already exists — including a live-but-silent/SIGSTOPped
                    # owner — we MUST run ``attach_existing(control_budget=...)``
                    # so the 3.0 s desktop control envelope always holds.
                    # ``lease_warm_task`` is intentionally excluded because it
                    # stays alive sleeping in backoff for the entire lifetime of
                    # a visible ``/watch`` subscription.
                    warm_in_flight = (
                        join_warm
                        and remote.is_cold
                        and self.remote_row is None
                        and (
                            (self.warm_task is not None and not self.warm_task.done())
                            or remote.engage_in_flight
                        )
                    )
                    skip_existing_attach = False
                    if warm_in_flight:
                        from local_operator.mobile import attach_client

                        record, owner_pid = await open_io.offload(
                            attach_client.find_runtime_record, self.root, self.session_id
                        )
                        skip_existing_attach = record is None and owner_pid is None
                    if not skip_existing_attach:
                        # A durable ask is validated by ID at its owner, independently
                        # of display epochs. Do not require a canonical snapshot before
                        # delivering it: older owners can exceed the snapshot line cap
                        # while their control socket remains fully operational.
                        await remote.attach_existing(control_budget=DESKTOP_CONTROL_ATTACH_S)
            except BaseException:
                # SHIELDED, the shape the routes' ``_give_the_bridge_back`` settled in
                # review rounds 2 and 3 (review round 1 of this change, F4).
                # ``release`` awaits the bridge lock, which every other route on this
                # session contends, and ``_detach`` awaits the owner connection's
                # tear-down; a cancellation delivered at either await propagates into
                # an unshielded release and leaves ``users`` incremented for good —
                # ``release`` is the only thing that drops it, and eviction only ever
                # considers ``users == 0``. Shielded, the request unwinds promptly
                # while the release runs to completion exactly once; shield's own
                # callback retrieves the release's failure when nobody is left to
                # raise it to.
                await asyncio.shield(self.release())
                raise
            if self.attention_task is None:
                self.attention_task = asyncio.create_task(self._poll_attention())
            completed = True
            return remote
        finally:
            if loop_handle is not None:
                loop_handle.cancel()
                # Keep attach_landed's historical completion meaning. Never read
                # task.result(): failure/cancellation belongs to the existing path.
                lookup_fields: dict[str, object] = {}
                if owner_lookup_trace is not None:
                    # This cutoff is acquire exit, not first snapshot. Missing,
                    # shared, skipped, or cancelled attempts stay unknown here.
                    lookup_result = owner_lookup_trace.finish_acquire()
                    if not completed or (task is not None and task.cancelled()):
                        lookup_result = open_trace.OwnerLookupResult.UNKNOWN
                    lookup_fields = {
                        "owner_lookup_result_at_acquire": lookup_result,
                        "draft_bridge": draft_bridge,
                    }
                open_trace.mark(
                    "a.acquire",
                    (time.monotonic() - trace_at) * 1000,
                    session=self.session_id,
                    acquire_id=trace_id,
                    read=read,
                    completed=completed,
                    attach_started=task is not None,
                    attach_landed=attach_landed,
                    attach_task_completed=task.done() if task is not None else None,
                    remote_branch=self.remote_row is not None,
                    loop_witness_ran=loop_delay_ms is not None,
                    loop_queue_delay_ms=loop_delay_ms,
                    **(phases or {}),
                    **lookup_fields,
                )

    def _start_read_attach(
        self,
        remote: AttachedSession,
        *,
        owner_lookup_trace: open_trace.ReadAttachOwnerLookupTrace | None = None,
    ) -> asyncio.Task[bool] | None:
        """The bridge's one read-envelope attach attempt, started if none is live.

        ``None`` when the facade is already attached. If an attempt is
        already running, the second reader joins it without lending it a new
        trace identity or dialling again. Called under ``self.lock`` so two
        readers cannot both find no task.
        """
        running = self.read_attach_task
        if running is not None and not running.done():
            return running
        if not remote.is_cold:
            return None
        attach = (
            remote.attach_existing(
                budget=READ_ATTACH_BUDGET_S, _owner_lookup_trace=owner_lookup_trace
            )
            if owner_lookup_trace is not None
            else remote.attach_existing(budget=READ_ATTACH_BUDGET_S)
        )
        task = asyncio.create_task(attach)
        self.read_attach_task = task
        self._read_attach_ownerless_task = None
        task.add_done_callback(lambda settled: self._read_attach_settled(remote, settled))
        return task

    async def _await_open_attach_gate(
        self,
        task: asyncio.Task[bool],
        *,
        grace: float,
        timing_attach_at: float,
        open_timing: OpenFrameTiming,
    ) -> None:
        """Bound the first-frame read-attach wait as its own task (see ``acquire``).

        The same boundary and bookkeeping as the inline wait it replaces for an
        ``/events`` open: wait up to ``grace`` for the bridge's single-flight
        attempt, and if it did not land record it as outrun so a later settle
        owes its ``frontend.replace``. Running it as a task lets ``snapshot``
        join it inside the parallel-read gather, so the durable reads proceed
        DURING the grace instead of after it while the frame still waits for the
        same bound and stays live when the attach lands inside it. ``attach_s``
        is stamped when the wait ends, so ``attach_ms`` reports the real wait.
        """
        try:
            done, _ = await asyncio.wait({task}, timeout=grace)
            if not done:
                self.read_attach_outran.add(task)
        except asyncio.CancelledError:
            # The bridge detached (or the loop is closing): its teardown already
            # cancelled the attach attempt and cleared the outran ledger.
            pass
        finally:
            open_timing.attach_s = time.monotonic() - timing_attach_at

    def _local_owner_claim_possible(self) -> bool:
        """Whether a local runtime could hold this session's claim mirror.

        ``LocalOwner.locate`` (``find_runtime_record`` -> ``live_runtime_pid``)
        reads ``<session dir>/.session.pid`` and answers ``(None, None)``
        without scanning the registry when the mirror is absent, so an absent
        mirror means a read attach has nothing to find or dial. Anything
        unexpected (a stat error) answers ``True`` and keeps the existing
        grace.
        """
        try:
            os.stat(self.root / "sessions" / self.session_id / ".session.pid")
        except FileNotFoundError:
            return False
        except OSError:
            return True
        return True

    def _read_attach_settled(self, remote: AttachedSession, task: asyncio.Task[bool]) -> None:
        """Tell the stream how an attach that outlived its read ended.

        ``frontend.replace`` IN ADDITION to the owner's rollover
        ``frontend.update`` (which ``AttachedSession._bind_to`` now publishes
        after the sync finishes, so it too says ``cold: false``): the shipped
        renderer takes ``cold`` from the snapshot and from this frame only, and
        applies a rollover update's fields without it. The replace is ordered by
        the bridge's own cursor, carries the whole bounded projection plus the
        cold triple, and is the frame the
        renderer already applies as authoritative (contract §C) — so an attach
        that lands after the first paint moves the panel to live, and one that
        fails moves it from ``attaching`` to its classified ``cold_reason``.

        Published only when a read actually answered during the flight: an
        attach inside the grace was already in the frame that read served.
        """
        if task.cancelled():
            return
        if task.exception() is not None:
            # ``attach_existing`` absorbs every failure in read mode; anything
            # that still escapes is a bug to log, never a crash of the loop.
            logger.debug("read attach for %s failed", self.session_id, exc_info=task.exception())
        # Membership is THIS attempt's own fact: a later attempt cannot clear it
        # (see ``read_attach_outran``), and discarding it here is what makes the
        # correction exactly once per attempt.
        outran = task in self.read_attach_outran
        self.read_attach_outran.discard(task)
        ownerless = self._read_attach_ownerless_task is task
        if ownerless:
            self._read_attach_ownerless_task = None
            attached = task.exception() is None and bool(task.result())
            # A skipped ownerless read attach (no claim mirror at acquire) did
            # not bind the facade. A LIVE facade at settle time is therefore a
            # rollover this attempt did not cause, which the owner's own update
            # already carries; treating it as "this attempt landed" published a
            # redundant cold frontend.replace and bumped the bridge cursor
            # (test_single_phase_live_open.py::test_m2_...). An unchanged
            # default cold verdict is already what the frame carried; only a
            # classified cold reason that arrived meanwhile, or an attempt that
            # actually attached (an owner appeared in between), falls through
            # to the normal rollover/correction below.
            if not attached and (not remote.is_cold or remote.cold_reason == "no-runtime"):
                return
        if self.remote is not remote or not outran:
            if self.remote is remote and not remote.is_cold and self._cold_snapshot_cut is not None:
                self._schedule_settle_publish(remote, emit_replace=False)
            return
        # PUBLISHED FOR A RETAINED DIAL TOO. The served frame may predate the
        # attempt's CLASSIFICATION, not only its outcome: under load the
        # registry read that decides ``owner-silent``/``owner-leaving`` runs in a
        # worker thread that can outlast the grace, so the first frame carries
        # the documented unclassified default (``no-runtime`` with
        # ``attaching: true``). This frame is the correction; a retained dial's
        # own late rollover still follows if the owner answers.
        custom_replace = (
            "publish_frontend_replace" in self.__dict__
            or type(self).publish_frontend_replace
            is not DesktopSessionBridge.publish_frontend_replace
        )
        if not remote.is_cold:
            # ``_publish_read_rollover`` already published ``frontend.update``
            # with ``cold: false``. Avoid synchronous ``self.state()`` on the
            # event loop: only emit ``frontend.replace`` when a subscriber
            # negotiated it (or a test double overrides the method), and build
            # its payload off-loop via ``_wire_state_off_loop`` after draining
            # any ``[cold_snapshot, bind]`` durable delta.
            if custom_replace:
                if self._cold_snapshot_cut is not None:
                    self._schedule_settle_publish(remote, emit_replace=False)
                self.publish_frontend_replace()
                return
            wants_replace = any(s.frontend_replace for s in self.subscribers.values())
            if wants_replace or self._cold_snapshot_cut is not None:
                self._schedule_settle_publish(remote, emit_replace=wants_replace)
            return
        if custom_replace:
            self.publish_frontend_replace()
            return
        if any(s.frontend_replace for s in self.subscribers.values()):
            self._schedule_settle_publish(remote, emit_replace=True)

    def _record_cold_snapshot_cut(
        self,
        *,
        ino: int | None,
        offset: int,
        entries: Sequence[Any],
    ) -> None:
        """Remember the earliest cold snapshot watermark awaiting live bind."""
        if self.remote_row is not None:
            return
        painted = {str(row["id"]) for row in entries if isinstance(row, Mapping) and row.get("id")}
        remote = self.remote
        msg_events = getattr(remote, "_message_events", None) if remote is not None else None
        existing = self._cold_snapshot_cut
        if existing is None:
            newly_seeded: set[str] = set()
            if isinstance(msg_events, set) and painted:
                newly_seeded = painted - msg_events
                msg_events.update(newly_seeded)
            self._cold_snapshot_cut = _ColdSnapshotCut(
                ino=ino,
                offset=offset,
                painted_ids=painted,
                seeded_ids=newly_seeded,
            )
            return
        if existing.ino == ino and offset < existing.offset:
            existing.offset = offset
        elif existing.ino != ino:
            # Inode changed across concurrent cold viewers: force a resync on
            # bind rather than reading the wrong offset from a new inode.
            existing.ino = -1
            existing.offset = 0
        # Keep ONLY the intersection of IDs painted by every waiting cold
        # viewer, and do NOT add Viewer 2's newer rows into shared
        # ``remote._message_events`` (that hid Viewer 2's new rows from Viewer 1
        # in the post-cold gap delta). Remove any previously seeded ID that fell
        # out of the intersection (later viewers dedupe by message id).
        existing.painted_ids &= painted
        if isinstance(msg_events, set) and existing.seeded_ids:
            dropped = existing.seeded_ids - existing.painted_ids
            if dropped:
                msg_events.difference_update(dropped)
                existing.seeded_ids.difference_update(dropped)

    def _request_all_resync(self) -> None:
        """Invalidate replay cursor and queue in-band resync for active viewers.

        Used when a bounded suffix read cannot cover a gap (``> COLD_GAP_MAX_BYTES``,
        inode swap, truncation, torn line boundary, or archive-only session) so
        both connected streams and reconnecting ``delta_resume=1`` callers
        receive a fresh authoritative snapshot without emitting multi-MB deltas.
        """
        self.sequence += 1
        self.replay.clear()
        self.replay_bytes = 0
        for sub in list(self.subscribers.values()):
            if not sub.overflow:
                self._request_resync(sub, self.sequence)

    def _schedule_settle_publish(self, remote: AttachedSession, *, emit_replace: bool) -> None:
        """Coalesce off-loop cold-gap delta emission and ``frontend.replace``."""
        if emit_replace:
            self._settle_replace_pending = True
        running = self._settle_publish_task
        if running is not None and not running.done():
            return
        self._settle_publish_task = asyncio.create_task(self._run_settle_publish(remote))

    async def _run_settle_publish(self, remote: AttachedSession) -> None:
        try:
            while self.remote is remote and not self._closing:
                cut = None
                if not remote.is_cold and self._cold_snapshot_cut is not None:
                    cut, self._cold_snapshot_cut = self._cold_snapshot_cut, None
                want_replace, self._settle_replace_pending = self._settle_replace_pending, False
                if cut is None and not want_replace:
                    break
                if cut is not None and self.remote_row is None:
                    delta_result = await run_snapshot(
                        self._executors,
                        read_appended_entries_since,
                        self.root / "sessions" / self.session_id,
                        expected_ino=cut.ino,
                        offset=cut.offset,
                        max_bytes=COLD_GAP_MAX_BYTES,
                    )
                    if self.remote is not remote or self._closing:
                        break
                    if delta_result is not None:
                        raw_gap_entries, _ino, _new_offset = delta_result
                        stamped_gap = stamp_invocation_starts(
                            self._wire_rows(raw_gap_entries, copy=False)
                        )
                        inv_start_ids = {
                            str(row.get("id") or "")
                            for row in stamped_gap
                            if row.get("invocation_start") is True and row.get("id")
                        }
                        messages = [
                            msg
                            for entry in raw_gap_entries
                            if entry.type == ENTRY_MESSAGE
                            and (msg := _entry_to_message(entry)) is not None
                        ]
                        msg_events = getattr(remote, "_message_events", None)
                        already_known = (
                            cut.painted_ids | msg_events
                            if isinstance(msg_events, set)
                            else set(cut.painted_ids)
                        )
                        gap_rows = []
                        claimed: list[str] = []
                        for message in messages:
                            mid = str(getattr(message, "id", "") or "")
                            if not mid or mid in already_known:
                                continue
                            claimed.append(mid)
                            already_known.add(mid)
                            gap_rows.append(message)
                        if gap_rows:
                            if isinstance(msg_events, set):
                                msg_events.update(claimed)
                            self._event(
                                HistoryDeltaEvent(messages=gap_rows),
                                invocation_start_ids=inv_start_ids or None,
                            )
                    else:
                        # Gap exceeded COLD_GAP_MAX_BYTES, inode changed, or
                        # watermark sat on a torn trailing line: signal resync
                        # so connected and reconnecting viewers never miss rows.
                        self._request_all_resync()
                if want_replace and self.remote is remote and not self._closing:
                    for _attempt in range(3):
                        captured_seq = self.sequence
                        capture = self._capture_wire_state()
                        cold_fields = self._cold_fields()
                        state = await self._wire_state_off_loop(capture)
                        if self.remote is not remote or self._closing:
                            break
                        cur_cold = self._cold_fields()
                        stale = (
                            self.sequence != captured_seq
                            or cur_cold != cold_fields
                            or self._canonical_state() is not capture.reference
                        )
                        if stale:
                            # Never publish a superseded off-loop build at a
                            # higher outer sequence: a stale ``cold: True``
                            # replace must be dropped immediately once a live
                            # rollover has landed. When still cold (e.g. an
                            # unrelated ``attention`` frame bumped ``sequence``)
                            # or still live, rebuild briefly (bounded).
                            if cold_fields.get("cold") and not cur_cold.get("cold"):
                                break
                            continue
                        self.publish("frontend.replace", {"frontend": state, **cold_fields})
                        await self._settle_awaiting_viewers()
                        break
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — never leak unhandled task error on loop
            logger.debug("settle publish failed for %s", self.session_id, exc_info=True)
        finally:
            if self._settle_publish_task is asyncio.current_task():
                self._settle_publish_task = None

    async def _settle_awaiting_viewers(self) -> None:
        """Tell viewers held back by :meth:`publish` how an attach attempt ended.

        They opened on ``attaching`` over the unattached state, so that is the
        state the settled cold reason is published with, to each of them alone.
        """
        if not self._view_is_retained():
            return
        state = await self._wire_state_off_loop(self._capture_wire_state(arriving=True))
        payload = {"frontend": state, **self._cold_fields()}
        for sub in list(self.subscribers.values()):
            if sub.awaiting_live and sub.frontend_replace:
                self.publish_to_subscription("frontend.replace", payload, subscription_id=sub.id)

    def _view_is_retained(self) -> bool:
        """Whether this facade holds a peer's content from a stream that has ended.

        THE ONE RULE FOR A PEER'S CONTENT: what its stream delivered is shown to a
        viewer who arrives later only while that stream is live, because the open
        stream is what says the owner shares it with this device today. Otherwise
        the viewer is served as on a bridge that never attached: the owner's own
        answer, or the owner-unavailable one. The state itself is KEPT, so windows
        already open and a successful re-attach carry on where they were.

        False for a local session, for a live stream, and for a facade nothing was
        ever delivered to (an idle peer conversation has no stream to wait for).

        READ OFF THE CONTENT ITSELF, never off a mark some path had to remember to
        leave: anything but the state the facade was built with, any row, or a
        facade that cannot say, counts as delivered. That errs towards asking the
        owner, which is only ever a slower correct answer.
        """
        remote = self.remote
        if remote is None or not self.awaits_owner:
            return False
        try:
            return self._canonical_state() is not self._unattached_state or bool(remote.history())
        except Exception:  # noqa: BLE001 — unreadable is not the same as empty
            return True

    @property
    def awaits_owner(self) -> bool:
        """Whether a viewer arriving now is served by asking a peer, not from here."""
        remote = self.remote
        return self.remote_row is not None and (
            remote is None or not getattr(remote, "owner_stream_live", not remote.is_cold)
        )

    def _may_serve(self, remote: AttachedSession | None) -> bool:
        """Whether what a read took from ``remote`` may still go to a new viewer.

        Asked again after every await that follows the reading: the stream can end
        in one, and a refusal replaces the facade outright.
        """
        return self.remote is remote and not self._view_is_retained()

    def _owner_view_changed(self, live: bool) -> None:
        """The facade's report: its stream is synced, or the owner refused it."""
        if not live:
            self._forget_remote_view()
            return
        waiting = [sub for sub in self.subscribers.values() if sub.awaiting_live]
        if not waiting:
            return
        # Past every waiting viewer's cutoff, or ``events`` would skip the marker.
        self.sequence += 1
        for sub in waiting:
            sub.awaiting_live = False
            self._request_resync(sub, self.sequence)

    def _forget_remote_view(self) -> None:
        """Drop everything the owner's stream left here, once the owner refuses view.

        THE FACADE GOES WHOLE rather than field by field: rows, frontend state,
        child trajectories and queued asks all live in it, and the next read
        builds a new one, which is also how access that comes back is picked up
        without a restart. Windows already open keep their stream and their screen
        and are sent nothing more until a stream is live again.

        Unconditional, whatever the facade is thought to hold: the owner's answer
        is not weighed against this device's own bookkeeping.
        """
        remote = self.remote
        if self.remote_row is None or remote is None:
            return
        self.remote = None
        self._unattached_state = None
        for unsubscribe in self.unsubscribers:
            unsubscribe()
        self.unsubscribers.clear()
        for name in (
            "_settle_publish_task",
            "_order_correction",
            "_source_wait_task",
            "lease_warm_task",
            "warm_task",
        ):
            task: asyncio.Task[Any] | None = getattr(self, name)
            setattr(self, name, None)
            if task is not None and task is not asyncio.current_task():
                task.cancel()
        self._settle_replace_pending = False
        self._cancel_frontend_drain()
        self._wire_inflight = None
        self._order_pending.clear()
        self.attention, self.attention_poll_key = {}, None
        self.epoch, self._opened_on_less = uuid.uuid4().hex, False
        self.replay.clear()
        self.replay_bytes = 0
        self.announced.clear()
        for sub in self.subscribers.values():
            sub.awaiting_live = True
        disposal = asyncio.create_task(remote.dispose())
        self._disposals.add(disposal)
        disposal.add_done_callback(self._disposals.discard)

    async def _ensure_facade(
        self, *, phase_times: dict[str, float] | None = None, trace_span: str | None = None
    ) -> AttachedSession:
        """This bridge's facade, constructed cold on first use.

        Runs single-flight OUTSIDE ``self.lock`` (see
        :meth:`_start_facade_build_locked`); it installs ``self.remote`` and the
        epoch/replay reset as one synchronous step once the build resolves.
        """
        if self.remote is None:
            if self.remote_row is not None:
                # A PEER'S CONVERSATION IS OPENED AS ITS VIEWER, through the ONE
                # seam that turns a peer row into a facade
                # (``session.remote_open.open_remote_viewer``) — the same call the
                # TUI's sidebar pick, its ``/resume`` and the shared session
                # factory make, so the desktop does not get a second spelling of
                # "another device's session, opened here" that can drift from the
                # one the mesh tests already drive.
                #
                # COLD, WHICH IS THE WHOLE CONTRACT: nothing runs on the peer
                # until this device does something. The first act that needs a
                # runtime binds it through the remote owner, and the desktop's own
                # watch lease is what warms it — never this construction.
                #
                # THE THREE THINGS THIS FACADE MUST NOT DO, all of which follow
                # from the owner being the peer and not this process:
                # ``cwd=""``, because a directory here means nothing there and an
                # empty cwd is what lets the peer default to its own; a
                # ``takeover`` that refuses, because a remote owner sets
                # ``_can_go_cold`` so owner loss leaves the viewer cold rather
                # than making this device a SECOND WRITER of somebody else's
                # transcript (INV-1); and no local transcript read, because a
                # directory on this disk is at best absent and at worst a
                # DIFFERENT conversation wearing the same id
                # (``mesh-session-mobility.md`` §3.4).
                from local_operator.session.remote_open import open_remote_viewer

                remote_viewer = await open_remote_viewer(
                    self.session_id,
                    config_dir=self.root,
                    takeover=_no_takeover,
                    row=self.remote_row,
                    surface="desktop",
                )
                if remote_viewer is None:
                    # The row was resolved a moment ago and the projection has
                    # moved on since (a move home, a peer that stopped listing
                    # it). Naming that is the honest answer; the alternative —
                    # a local facade for an id this device does not hold — is the
                    # two-writer case the seam exists to prevent.
                    raise ConnectionError(
                        f"{self.session_id} is no longer listed on the device that held it"
                    )
                remote = remote_viewer
            else:
                # The birth selection this draft was created with, and the
                # deliberate override that makes the child PIN it (a config
                # edit must not re-select a conversation the user chose a
                # model for). Both are ``None``/``False`` for every session
                # that carries no stored choice, which is every session an
                # older build created — and for one whose own journal already
                # owns a selection, so a switched conversation is never
                # dragged back to the model it was born on (see
                # :func:`draft_birth_selection`).
                #
                # FOR A DRAFT the marker this read would consult does not exist
                # yet (``create`` has not run), so the spec minted WITH the draft
                # is the answer: the exact value create will persist into the
                # marker, validated at the mint by the same authority. Reading
                # ``session_id`` here instead would birth the first turn on the
                # configured default — the one outcome the draft's model pick
                # exists to avoid.
                birth_at = time.monotonic() if phase_times is not None else 0.0
                if self.draft is not None:
                    birth = self.draft.model
                else:
                    birth = await run_open_meta(
                        self._executors, draft_birth_selection, self.root, self.session_id
                    )
                if phase_times is not None:
                    phase_times["birth_await_ms"] = (time.monotonic() - birth_at) * 1000
                cold_at = time.monotonic() if phase_times is not None else 0.0
                remote = await AttachedSession.cold(
                    self.session_id,
                    config_dir=self.root,
                    cwd=self.cwd,
                    takeover_factory=_no_takeover,
                    surface="desktop",
                    initial_model=birth,
                    model_selection_override=birth is not None,
                    # THE ONE CALLER OF THE DEFERRED OPT-IN (`AttachedSession.
                    # cold`'s docstring names the contract). This surface's
                    # first frame paints its transcript from
                    # ``load_transcript_page`` in ``_open_frame_history``, never
                    # from this facade's message list, so a durable metadata
                    # record for an unchanged journal can restore the same
                    # durable details while leaving the message list unread
                    # until the bind actually needs it — the parse that dominates
                    # a cold desktop open (1,619 / 533 / 685 ms of backend CPU on
                    # 8 / 30 / 100 MB journals) is skipped for a repeat open.
                    #
                    # NOT A BRIDGE FLAG AND NOT A SECOND MODE: the TUI, peer
                    # viewers, mobile, resume, new sessions and the sidebar's
                    # saved preview all construct their facades without this
                    # argument and stay eager, because each of them paints or
                    # folds ``history()`` and none has a page reader behind it.
                    deferred_history=True,
                    # Local desktop NEVER reads ``remote.history()`` (it uses
                    # ``load_transcript_page`` / ``read_condensed_page``), so
                    # skip both full-journal replays on live bind.
                    skip_local_history_replay=True,
                    _trace_span=trace_span,
                )
                if phase_times is not None:
                    phase_times["cold_ms"] = (time.monotonic() - cold_at) * 1000
            self.remote = remote
            # A detached interval has no receipt feed. A new epoch makes
            # that gap explicit even when the runtime itself never died.
            self.epoch = uuid.uuid4().hex
            self._opened_on_less = False
            if not self.subscribers:
                # A viewer that outlived the last facade compares against its own
                # cursor, so the count may not run backwards under it.
                self.sequence = 0
            self.replay.clear()
            self.replay_bytes = 0
            # The same argument as the replay's: a reconnecting client's
            # cursor cannot address the old epoch's announcements, so
            # holding the ids would only suppress a notice the new
            # connection has never seen.
            self.announced.clear()
            # The engage's refresh hook, installed HERE because this is the only
            # seam that owns this facade for its whole life.
            #
            # WHY IT IS NEEDED AT ALL: `retiring` means "a successor is owed,
            # engage one" — the frame a move ends with, and a client-side build
            # refresh too — and the facade answers it with `_go_cold(refresh=True)`,
            # which fires this callback. The TUI installs one
            # (`_on_runtime_refreshed`); without one the desktop viewer simply sat
            # cold until the user's next send engaged, so a moved session's chip
            # stayed on the OLD directory with nothing to settle it. (A
            # WHOLE-DAEMON retirement is a different case with its own mechanism,
            # `server/retire.py`: the callback still fires there and declines in
            # `_schedule_warm`, because the daemon leaving needs no successor
            # spawned inside it.) Nothing else can take this job:
            # `attach_existing()` only adopts an EXISTING owner record (there is
            # none after a retire), and warm()/prompt()/command only re-engage when
            # the user next acts.
            #
            # WHY THE CALLBACK AND NOT "warm() after the move route returns": at
            # the moment `set_working_directory` returns, the outgoing client is
            # usually STILL connected (`retire_now` is acked before the EOF), so an
            # engage issued there samples `is_cold` as False and returns without
            # doing anything — silently. This callback runs on the exact frame
            # that flips the viewer cold, which is the only moment that is not a
            # race. It fires from `_on_disconnected` inside the client's pump, i.e.
            # on the event loop, so `_schedule_warm` may create its task directly.
            remote.set_refresh_callback(self._on_runtime_retired)
            # THE LOCAL REPLACEMENT SEAM (contract §C). A move installs an
            # accepted directory on the facade WITHOUT the owner's
            # epoch/sequence moving, so telling desktop subscribers as an
            # ordinary ``frontend.update`` would present a same-sequence
            # delta the renderer discards — the frame is published here
            # instead, through the bridge's own outer cursor.
            remote.set_local_cwd_callback(lambda _cwd: self.publish_frontend_replace())
            resync_setter = getattr(remote, "_set_history_resync_callback", None)
            if callable(resync_setter):
                resync_setter(self._request_all_resync)
            if self.remote_row is not None:
                self._unattached_state = self._canonical_state()
                view_setter = getattr(remote, "set_owner_view_callback", None)
                if callable(view_setter):
                    view_setter(self._owner_view_changed)
            self.unsubscribers = [
                remote.subscribe(self._event),
                self._subscribe_frontend_updates(remote),
            ]
        assert self.remote is not None
        return self.remote

    async def prepare_peer_images(self, images: list[dict[str, str]]) -> list[dict[str, str]]:
        """What a PEER-bound prompt must SEND, having staged the same bytes here.

        WHY THE DEVICE THAT SENDS MUST ALSO HOLD. A turn's images are
        content-addressed: the row the OWNER journals references
        ``{"attachment": <digest>}`` (``transcript._externalize_attachments``),
        and the only store ``attachment()`` reads on this side is this device's
        own. A peer-bound prompt's bytes therefore existed nowhere this device
        can reach — the peer's runtime is another process on another machine and
        externalises into ITS config dir (``attachments.store_for_transcript_dir``
        states that rule) — so the conversation the user is LOOKING AT painted a
        placeholder over the picture they had just sent, one 200 saying
        ``prompt admitted`` later.

        THE CALLER MUST SEND WHAT THIS RETURNS, not the body it passed in, and
        that is the whole contract: the owner journals the digest of what it
        RECEIVES, so the bytes staged here and the bytes sent have to be the same
        bytes. See :func:`prepare_images_for_owner` for the transform and the
        invariant it rests on.

        NOTHING HAPPENS FOR A LOCAL SESSION, and the list comes back untouched:
        this device's runtime externalises into this very store, so bounding here
        would be work whose only effect is to change bytes the owner was going to
        bound anyway. Identity rather than ``[]`` so a caller cannot lose an
        attachment by forgetting which branch it took.

        Runs off the loop: it decodes and re-encodes each image (the same work
        the owner's ingest does, once per pass) and writes one file per image.
        """
        if self.remote_row is None or not images:
            return images
        return await run_interactive(self._executors, prepare_images_for_owner, self.root, images)

    async def stage_ingested_images(self, payloads: list[dict[str, str]]) -> None:
        """Stage payloads that are ALREADY the owner's ingest output.

        The third door (``/command``, ``routes/desktop_sessions.py``) does not
        hand the owner a composer body: it decodes the images with
        ``decode_images`` — ``image_blocks`` itself — and sends THOSE, so they
        are already a fixed point and re-running the ingest over them would be a
        second decode for an answer we hold. Only the write is owed.

        Gated exactly like its sibling: a local conversation's runtime writes this
        store itself.
        """
        if self.remote_row is None or not payloads:
            return
        await run_interactive(self._executors, stage_images_in_store, self.root, payloads)

    def note_stream_ended(self, sub: DesktopSubscription) -> None:
        """Record that ``sub``'s stream just ended, for the order-independent guard.

        CALLED BY THE ROUTE'S WRAPPER, NOT BY ``events``'s ``finally``, and the
        placement is the point (F-B). The route's ``finally`` is the one that
        always runs -- it is the frame that owes the pool a release, so a
        cancellation cannot skip it -- whereas the generator's ``finally`` is at
        the mercy of a finalizer that can be late, skipped, or destroyed. This
        method is therefore the bridge's own record of "a stream ended here, just
        now", and ``release``/``_end_dwell`` consult ``_within_stream_grace`` to
        refuse the detach that would rotate the epoch under a reconnecting client.

        WITHOUT THE LOCK, deliberately: it writes two scalars and awaits nothing,
        so there is no suspension point for a reader to interleave with. Taking
        ``self.lock`` here would mean the release it is meant to precede could
        queue behind a detach already in progress, which is the ordering this
        exists to remove.
        """
        self.stream_ended_at = time.monotonic()
        self.stream_ended_overflowed = sub.overflow

    def _within_stream_grace(self) -> bool:
        """Whether the dwell window still covers this bridge, read from the clock.

        F-B, and the belt to F-A's braces. ``release``/``_end_dwell`` ask this
        before detaching at ``users == 0``, so the policy survives a generator
        finalizer that never runs -- the failure mode that produced 31 epochs from
        35 opens, where the dwell armed *after* the release had already detached.

        FOUR BOUNDS, each of which is a detach that must still happen:

        * **Zero disables it**, exactly as ``RECONNECT_DWELL_S == 0`` disables the
          dwell: no window, no grace, detach immediately. Contract, not a hook.
        * **An overflowed end is excluded.** Reusing the same ``sub.overflow`` the
          dwell arm uses, because an overflowing subscriber is one the BRIDGE
          revoked -- it must still be disconnected, and holding the bridge alive
          for it would invert the relief valve.
        * **``close()`` beats the window**, structurally rather than by a check:
          ``close`` calls ``_detach`` directly and neither consults this, so a
          session delete or a plane shutdown detaches even if the last stream
          ended a millisecond ago.
        * **It is a release-time policy, never a property of the bridge.** Nothing
          in ``_evictable``, ``_live_leases`` or ``in_flight_reason`` reads it, so
          a 20 s timestamp can never pin a build update or reserve a pool slot
          against an ordinary idle bridge.
        """
        if RECONNECT_DWELL_S <= 0 or self.stream_ended_at is None:
            return False
        if self.stream_ended_overflowed:
            return False
        return time.monotonic() - self.stream_ended_at < RECONNECT_DWELL_S

    async def release(self) -> None:
        detach_task: asyncio.Task[None] | None = None
        async with self.lock:
            self.users -= 1
            self.touched = time.monotonic()
            # NOT WHILE A DWELL HOLDS THE BRIDGE. A dwelling subscription has
            # already lost its transport and is still holding the facade, the
            # presence assertion and the runtime on the viewer's behalf; a
            # detach here would dispose exactly what the dwell exists to keep.
            # See RECONNECT_DWELL_S.
            #
            # AND NOT WITHIN THE WINDOW OF A STREAM THAT JUST ENDED, even when no
            # dwell flag was ever armed. This is the order-independent half: the
            # generator's ``finally`` may not have run yet (or at all) when a
            # cancelled teardown releases, and the detach it would cause rotates
            # the epoch under a client that is reconnecting this second. See
            # ``note_stream_ended``.
            if self.users == 0 and not self.dwelling and not self._within_stream_grace():
                if self._should_retain_passive_live():
                    self._arm_passive_dwell()
                else:
                    # THE TEARDOWN RUNS IN ITS OWN TASK, OUTSIDE THIS LOCK, and
                    # this caller still awaits it below: holding the bridge lock
                    # across ``_detach``'s owner-connection disposal made every
                    # same-session open arriving at that moment wait the whole
                    # teardown (up to seconds on a loaded host).
                    detach_task = self._start_detach_locked()
        if detach_task is not None:
            await asyncio.shield(detach_task)

    def _should_retain_passive_live(self) -> bool:
        """Whether an already-attached local bridge may stay passively warm.

        Only applies after a real SSE stream ended cleanly (never for one-shot
        REST calls, overflowed disconnects, remote/peer bridges, cold facades,
        or when ``RECONNECT_DWELL_S <= 0``). Never holds a watch lease and stays
        evictable under ``BRIDGE_COUNT`` LRU pressure.
        """
        if RECONNECT_DWELL_S <= 0 or PASSIVE_LIVE_DWELL_S <= 0:
            return False
        if self._closing or self.stream_ended_at is None or self.stream_ended_overflowed:
            return False
        if self.remote_row is not None:
            return False
        remote = self.remote
        if remote is None or getattr(remote, "is_cold", True):
            return False
        return (time.monotonic() - self.stream_ended_at) < PASSIVE_LIVE_DWELL_S

    def _arm_passive_dwell(self) -> None:
        if self.stream_ended_at is None:
            return
        self._passive_dwell_until = self.stream_ended_at + PASSIVE_LIVE_DWELL_S
        running = self._passive_dwell_task
        if running is not None and not running.done():
            return
        self._passive_dwell_task = asyncio.create_task(self._end_passive_dwell())

    def _cancel_passive_dwell(self) -> None:
        task = self._passive_dwell_task
        self._passive_dwell_task = None
        self._passive_dwell_until = 0.0
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    def _schedule_passive_detach(self) -> None:
        """Detach a passively retained bridge once its runtime retires."""
        self._cancel_passive_dwell()

        async def _detach_if_idle() -> None:
            try:
                detach_task: asyncio.Task[None] | None = None
                async with self.lock:
                    if (
                        self.users == 0
                        and not self.dwelling
                        and not self._within_stream_grace()
                        and self.remote is not None
                    ):
                        detach_task = self._start_detach_locked()
                if detach_task is not None:
                    await asyncio.shield(detach_task)
            finally:
                if self._passive_dwell_task is asyncio.current_task():
                    self._passive_dwell_task = None
                    self._passive_dwell_until = 0.0

        self._passive_dwell_task = asyncio.create_task(_detach_if_idle())

    async def _end_passive_dwell(self) -> None:
        """Detach a passively retained local live bridge once its bound expires."""
        try:
            while True:
                remote = self.remote
                if (
                    self._closing
                    or self.users > 0
                    or self.dwelling
                    or remote is None
                    or getattr(remote, "is_cold", True)
                ):
                    break
                remaining = self._passive_dwell_until - time.monotonic()
                if remaining <= 0:
                    break
                await asyncio.sleep(min(remaining, DWELL_TICK_S))
            detach_task: asyncio.Task[None] | None = None
            async with self.lock:
                if (
                    self.users == 0
                    and not self.dwelling
                    and not self._within_stream_grace()
                    and self.remote is not None
                ):
                    detach_task = self._start_detach_locked()
            if detach_task is not None:
                await asyncio.shield(detach_task)
        finally:
            if self._passive_dwell_task is asyncio.current_task():
                self._passive_dwell_task = None
                self._passive_dwell_until = 0.0

    async def _arm_dwell(self, sub: DesktopSubscription) -> None:
        """Hold the bridge open across one viewer's lost transport.

        Called from ``events``'s ``finally`` when the generator ends for a
        subscription the bridge did NOT revoke -- a dropped socket, a cancelled
        ASGI scope, a relay watchdog. See ``RECONNECT_DWELL_S`` for why the
        window exists and why zero disables it.
        """
        sub.dwell_until = time.monotonic() + RECONNECT_DWELL_S
        self._dwell_tasks[sub.id] = asyncio.create_task(self._end_dwell(sub))

    async def _end_dwell(self, sub: DesktopSubscription) -> None:
        """Let go when the deadline passes, and detach if nobody came back."""
        try:
            # DEADLINE-DRIVEN, ON THE MODULE CLOCK, so an injected clock moves
            # the expiry instead of a test sleeping the window out: the tick is
            # what makes ``sub.dwell_until`` observable rather than a private
            # sleep's business. See DWELL_TICK_S.
            while True:
                remaining = sub.dwell_until - time.monotonic()
                if remaining <= 0:
                    break
                await asyncio.sleep(min(remaining, DWELL_TICK_S))
            async with self.lock:
                # Identity, not membership: a re-acquire inside the window keeps
                # the SAME subscription registered (the viewer returned), and a
                # pop by id would then evict a live viewer's own subscription.
                if self.subscribers.get(sub.id) is sub:
                    self.subscribers.pop(sub.id, None)
                # The same two refusals as ``release``, and they are NOT equally
                # load-bearing. ``not self.dwelling`` is the one that decides
                # here: a second viewer that arrived inside this window armed its
                # own dwell, so it is still held. The grace term is DEFENSIVE and
                # is not independently reachable as a decider -- at every wake the
                # grace has already expired for the stream that armed THIS dwell,
                # because the stamp is taken before the close and therefore before
                # the deadline it is compared with (see the route's ``stream``),
                # and any LATER stream end either armed its own dwell or was an
                # overflow, which this term excludes as well. It is kept because
                # the refusal it makes is the correct one if that ordering ever
                # changes, and MEASURED as unpinned: deleting it fails no case in
                # ``tests/unit/server/test_desktop_stream_teardown.py``, which is
                # recorded in the PR body rather than implied by this comment.
                entered_passive = False
                passive_remote: AttachedSession | None = None
                detach_task: asyncio.Task[None] | None = None
                if self.users == 0 and not self.dwelling and not self._within_stream_grace():
                    if self._should_retain_passive_live():
                        self._arm_passive_dwell()
                        entered_passive = True
                        passive_remote = self.remote
                    else:
                        detach_task = self._start_detach_locked()
            if detach_task is not None:
                await asyncio.shield(detach_task)
            with contextlib.suppress(ConnectionError, RuntimeError):
                if (
                    entered_passive
                    and passive_remote is not None
                    and sub.expires <= time.monotonic()
                ):
                    # No unexpired 45 s /watch lease (e.g. /watch was never sent
                    # or already lapsed): withdraw rather than sending a
                    # ``(False, False)`` beat that would create/extend
                    # ``_desktop_attach_seen`` for another 45 s.
                    withdraw = getattr(passive_remote, "withdraw_desktop_watch", None)
                    if callable(withdraw):
                        await cast(Callable[[], Any], withdraw)()
                    else:
                        await self.refresh_watch()
                else:
                    await self.refresh_watch()
        finally:
            self._dwell_tasks.pop(sub.id, None)

    async def _detach(self) -> None:
        """Tear the facade down inline, outside ``self.lock``.

        Direct callers only (tests and legacy paths). The bridge's own paths go
        through :meth:`_start_detach_locked`, which marks the same state under
        the lock and runs :meth:`_finish_detach` in its own task so the lock is
        never held across disposal. Must not be called with ``self.lock`` held.
        """
        await self._finish_detach(self._quiesce_detach_locked())

    def _quiesce_detach_locked(self) -> "_DetachWork":
        """Synchronously mark this bridge detached; return what teardown owns.

        THE LOCK-FREE TEARDOWN'S MARK HALF. Called under ``self.lock`` (or by
        the direct ``_detach`` path) and awaits NOTHING: every captured task is
        cancelled, every handle and list is detached from ``self`` in one step,
        so a concurrent ``acquire`` after this point sees ``self.remote is
        None`` and a clean state it can build a fresh facade over while the
        previous generation's tasks, subscriptions and facade are disposed
        outside the lock. Whatever is captured here is owned by the returned
        record; :meth:`_finish_detach` must touch no ``self`` state.
        """
        # A FACADE BUILD IN FLIGHT IS PART OF THE FACADE. Its task would install
        # ``self.remote`` (and the epoch/replay reset) when it finished, so it is
        # cancelled with the rest and awaited before disposal: an uncancelled
        # build could otherwise install a facade over the generation that
        # replaced it. ``_ensure_facade`` installs state synchronously after its
        # last await, so a task that had already finished did so before this
        # mark and its facade is the captured ``self.remote`` below.
        facade_task = self._facade_task
        self._facade_task = None
        current = asyncio.current_task()
        if facade_task is not None and not facade_task.done() and facade_task is not current:
            facade_task.cancel()
        # A DWELL CANNOT OUTLIVE THE FACADE IT WAS HOLDING. Every dwell task is
        # cancelled before anything is disposed, because a surviving one would
        # wake on a bridge that no longer holds a runtime, pop a subscription
        # from a pool entry a later open has rebuilt, and assert presence for a
        # viewer nobody can reach. `close()` routes through here too.
        self._cancel_dwells()
        cancelled_frontend_drain = self._cancel_frontend_drain()
        # ``_cancel_dwells`` already cancelled any passive dwell task and cleared
        # these two fields; they are reset again for the direct-caller path.
        self._passive_dwell_task = None
        self._passive_dwell_until = 0.0
        settle_task = self._settle_publish_task
        self._settle_publish_task = None
        self._settle_replace_pending = False
        self._cold_snapshot_cut = None
        if settle_task is not None and settle_task is not current and not settle_task.done():
            settle_task.cancel()
        watch_task = self.watch_task
        self.watch_task = None
        if watch_task is not None and watch_task is not current and not watch_task.done():
            watch_task.cancel()
        refresh_watch_task = self._refresh_watch_task
        self._refresh_watch_task = None
        self._refresh_watch_pending = False
        if (
            refresh_watch_task is not None
            and refresh_watch_task is not current
            and not refresh_watch_task.done()
        ):
            refresh_watch_task.cancel()
        # THE LOOP GOES FIRST, before the engage it may be awaiting. Cancelling
        # the engage alone would resume the loop on a cancellation it did not
        # ask for and leave it to interpret that; cancelling the observer first
        # removes the question. `BaseException` rather than `CancelledError`
        # because awaiting a task that already died re-raises its exception, and
        # neither shape may abort teardown midway.
        #
        # Its backoff is forgotten here too: the facade it was armed against is
        # being disposed, so the next life of this bridge starts a fresh intent
        # from the base pace rather than inheriting a dead viewer's.
        lease_warm_task = self.lease_warm_task
        self.lease_warm_task = None
        if (
            lease_warm_task is not None
            and lease_warm_task is not current
            and not lease_warm_task.done()
        ):
            lease_warm_task.cancel()
        self._clear_warm_backoff()
        # The read attach goes with the facade it was dialling for: a dial that
        # lands after ``dispose()`` is refused by the facade anyway, but a task
        # left running would still hold a socket until it noticed.
        read_attach_task = self.read_attach_task
        self.read_attach_task = None
        if (
            read_attach_task is not None
            and read_attach_task is not current
            and not read_attach_task.done()
        ):
            read_attach_task.cancel()
        # Pending first-frame grace gates belong to the same teardown: they
        # only wait on the attempt cancelled above and stamp a dead request's
        # timing carrier, so cancel them with it rather than leave a task
        # outliving the facade (the gate swallows its own cancellation).
        open_attach_gates = tuple(self._open_attach_gates.values())
        self._open_attach_gates.clear()
        for gate in open_attach_gates:
            if gate is not current and not gate.done():
                gate.cancel()
        self.read_attach_outran.clear()
        self._read_attach_ownerless_task = None
        # BEFORE `dispose()`, and suppressing the task's own failure as well as
        # the cancellation: an engage that lands after the facade is gone would
        # otherwise hold a freshly spawned runtime resident with no viewer to
        # release it. The facade already refuses a disposed bind and closes a
        # client that arrives late, so this is belt-and-braces — but the TUI
        # needed exactly this cancel for exactly this reason (a swap's engage
        # landing afterwards kept the old runtime up for the process's life),
        # and a bridge detaching mid-warm is the same shape by a different
        # route.
        #
        # KNOWN COST, not fixable from here (review round 1, MINOR-2). A
        # cancel that lands mid-engage leaks the spawn's capture tempfile
        # (``lop-runtime-*.log``): ``engage_runtime`` unlinks it on every
        # normal exit but has no ``finally``, and the path is a local of that
        # function -- nothing outside it can see, let alone unlink, the file.
        # The mechanism is pre-existing and its own docstring names it ("a
        # cancelled task would leak that tempfile"); the TUI's engage cancel
        # is the other trigger. Closing it means a ``try/finally`` inside the
        # shared launch loop, which would fix both surfaces at once -- and is
        # deliberately NOT done from this PR's new path, because a partial fix
        # here would be a second unlink site that disagrees with the first.
        # Bounded to one small file per navigate-away-during-warm, never a
        # live process (the spawned child is left to the residency drain).
        warm_task = self.warm_task
        self.warm_task = None
        if warm_task is not None and warm_task is not current and not warm_task.done():
            warm_task.cancel()
        unsubscribers = list(self.unsubscribers)
        self.unsubscribers = []
        remote = self.remote
        self.remote = None
        # A VIEWED FACADE GOING IDLE IS THE "LAST VIEWED" PREWARM TRIGGER: the
        # pool is told once the disposal below finishes so it can rebuild a
        # bounded warm entry for a session the user just switched away from.
        # A warm-eviction discard (``discard_idle_facade``) sets
        # ``_warm_discarding``: that detach must not schedule its own rebuild.
        allow_rewarm = (
            remote is not None
            and self.stream_ended_at is not None
            and not self._warm_discarding
            and not self._closing
        )
        self._warm_discarding = False
        self._facade_prewarmed = False
        disposals = tuple(self._disposals)
        attention_task = self.attention_task
        self.attention_task = None
        if (
            attention_task is not None
            and attention_task is not current
            and not attention_task.done()
        ):
            attention_task.cancel()
        attention_refresh = self.attention_refresh
        self.attention_refresh = None
        if (
            attention_refresh is not None
            and attention_refresh is not current
            and not attention_refresh.done()
        ):
            attention_refresh.cancel()
        self.attention_served_stale = False
        return _DetachWork(
            facade_task=facade_task,
            frontend_drain=cancelled_frontend_drain,
            settle_task=settle_task,
            watch_task=watch_task,
            refresh_watch_task=refresh_watch_task,
            lease_warm_task=lease_warm_task,
            read_attach_task=read_attach_task,
            warm_task=warm_task,
            unsubscribers=unsubscribers,
            remote=remote,
            disposals=disposals,
            attention_task=attention_task,
            attention_refresh=attention_refresh,
            allow_rewarm=allow_rewarm,
        )

    async def _finish_detach(self, work: "_DetachWork") -> None:
        """Await the resources a :meth:`_quiesce_detach_locked` mark detached.

        Touches ONLY the captured record: a later facade generation installed on
        this bridge while this runs is not observable from here and is not
        disturbed. Cancellation is per task, suppressed, and in the order the
        facade teardown depends on (the warm loop before the engage, the engage
        before the facade disposal, attention last).
        """
        current = asyncio.current_task()
        if work.facade_task is not None and work.facade_task is not current:
            with contextlib.suppress(BaseException):
                await work.facade_task
        if work.frontend_drain is not None and work.frontend_drain is not current:
            with contextlib.suppress(BaseException):
                await work.frontend_drain
        if work.settle_task is not None and work.settle_task is not current:
            with contextlib.suppress(BaseException):
                await work.settle_task
        if work.watch_task is not None and work.watch_task is not current:
            with contextlib.suppress(asyncio.CancelledError):
                await work.watch_task
        if work.refresh_watch_task is not None and work.refresh_watch_task is not current:
            with contextlib.suppress(BaseException):
                await work.refresh_watch_task
        if work.lease_warm_task is not None and work.lease_warm_task is not current:
            with contextlib.suppress(BaseException):
                await work.lease_warm_task
        if work.read_attach_task is not None and work.read_attach_task is not current:
            with contextlib.suppress(BaseException):
                await work.read_attach_task
        if work.warm_task is not None and work.warm_task is not current:
            with contextlib.suppress(BaseException):
                await work.warm_task
        for unsubscribe in work.unsubscribers:
            unsubscribe()
        if work.remote is not None:
            await work.remote.dispose()
        if work.disposals:
            await asyncio.gather(*work.disposals, return_exceptions=True)
        # LAST, and suppressing the task's OWN failure rather than only
        # CancelledError: awaiting a task that already died re-raises its
        # exception, and with this block ahead of `dispose()` a store error
        # aborted teardown midway -- leaking the runtime's session and its
        # subscriptions while `users` had already reached 0, so a later
        # `acquire()` reused a half-torn bridge. A read receipt must never
        # strand a session runtime.
        if work.attention_task is not None and work.attention_task is not current:
            with contextlib.suppress(BaseException):
                await work.attention_task
        # The shared refresh a snapshot stopped waiting on is this bridge's too:
        # it runs in a worker thread that cannot be interrupted, so cancelling
        # only drops the result, and a publish from a detached bridge is moot.
        if work.attention_refresh is not None and work.attention_refresh is not current:
            with contextlib.suppress(BaseException):
                await work.attention_refresh
        if work.allow_rewarm:
            # The facade is fully disposed now, so the bounded warm rebuild the
            # pool may schedule cannot double-hold it. Best-effort: a hook
            # failure must never fail a teardown.
            detached = self._on_facade_detached
            if detached is not None:
                with contextlib.suppress(Exception):
                    detached(self.session_id)

    async def close(self, *, terminal_frame: tuple[str, dict[str, Any]] | None = None) -> None:
        self._closing = True
        pending_unconfirmed = self._pending_unconfirmed_task
        self._pending_unconfirmed_task = None
        self._unconfirmed_probe = None
        if pending_unconfirmed is not None and not pending_unconfirmed.done():
            pending_unconfirmed.cancel()
        cancelled_frontend_drain = self._cancel_frontend_drain()
        self._order_pending.clear()
        if self._order_correction is not None:
            self._order_correction.cancel()
        if self._source_wait_task is not None:
            self._source_wait_task.cancel()
        encoded_terminal: PreEncodedFrame | None = None
        if terminal_frame is not None:
            kind, payload = terminal_frame
            self.sequence += 1
            encoded_terminal = PreEncodedFrame(
                {
                    "session_id": self.session_id,
                    "epoch": self.epoch,
                    "seq": self.sequence,
                    "type": kind,
                    "payload": payload,
                }
            )
        for sub in self.subscribers.values():
            self._disconnect(sub, terminal=encoded_terminal)
        self._cancel_dwells()
        if cancelled_frontend_drain is not None:
            with contextlib.suppress(BaseException):
                await cancelled_frontend_drain
        async with self.lock:
            detach_task = self._start_detach_locked()
        await asyncio.shield(detach_task)
        # A teardown of an EARLIER facade generation may still be in flight (a
        # release started it outside the lock and a reopen built a new facade
        # before it finished). Closing the bridge means it is gone: wait those
        # out too, never the current task itself.
        current = asyncio.current_task()
        others = [
            task for task in self._teardown_tasks if task is not detach_task and task is not current
        ]
        if others:
            await asyncio.gather(*others, return_exceptions=True)

    def _cold_local_owner_unanswered(self) -> bool:
        """A LOCAL session whose owner facade has no connected capability answer yet.

        Reads for a local session are projected by THIS server process out of
        the journal (``journal_inline_ui``, ``_attach_page_inline_ui``, the
        condensed reader), so before an authenticated owner connection exists --
        the ordinary cold or still-attaching open -- the authority for what may
        be projected is this build's ``GET /v1/capabilities`` advertisement, not
        the dial-time negotiation of a connection that never answered.

        Once a client is connected and synced (``is_cold`` is False, or the
        connected client is mid-resync) its negotiated answer is authoritative,
        including a "no". A peer-owned session never qualifies: the peer serves
        the read and its build is known only from the negotiated connection.
        """
        if self.remote_row is not None:
            return False
        remote = self.remote
        if remote is None or not bool(getattr(remote, "is_cold", False)):
            return False
        connection = self._owner_connection()
        return connection is None or not bool(getattr(connection, "connected", False))

    @property
    def inline_ui_provider_login_capable(self) -> bool:
        """Whether reads here may carry inline-UI provider-login placements.

        A connected owner's negotiated answer (viewer declaration AND owner
        record advertisement) is authoritative. A cold/attaching LOCAL facade
        resolves from this build's advertisement instead, because the desktop
        server itself projects the overlay for the read. Callers still require
        the viewer's own opt-in, so no client gains a card it never requested.
        """
        remote = self.remote
        if remote is not None and getattr(remote, "inline_ui_provider_login_capable", False):
            return True
        return self._cold_local_owner_unanswered() and _local_build_advertises(
            "inline_ui_provider_login"
        )

    def _sub_provider_login_capable(self, sub: DesktopSubscription) -> bool:
        """Resolve a subscriber's effective provider-login capability live.

        Route-created subscriptions retain ``inline_ui_provider_login_requested``
        so cold-to-warm runtime attaches upgrade live delivery and capable-to-
        uncapable owner transitions revoke it immediately. Direct unit callers
        leave ``requested`` as ``None`` and keep their explicit flag.
        """
        if sub.inline_ui_provider_login_requested is not None:
            return bool(
                sub.inline_ui
                and sub.inline_ui_provider_login_requested
                and self.inline_ui_provider_login_capable
            )
        return bool(sub.inline_ui and sub.inline_ui_provider_login)

    @property
    def inline_ui_image_grid_capable(self) -> bool:
        """Whether reads here may carry inline-UI image_grid placements.

        Resolved like ``inline_ui_provider_login_capable``: a connected owner's
        negotiated answer first, this build's advertisement for a cold or
        attaching local facade, never for a peer-owned session. Resolving from
        the live connection alone dropped the widget from every cold open's
        first page (the transcript painted the Markdown fallback images and
        snapped to the grid once the runtime attached).
        """
        remote = self.remote
        if remote is not None and getattr(remote, "inline_ui_image_grid_capable", False):
            return True
        return self._cold_local_owner_unanswered() and _local_build_advertises(
            "inline_ui_image_grid"
        )

    def _sub_image_grid_capable(self, sub: DesktopSubscription) -> bool:
        """Resolve a subscriber's effective image-grid capability live.

        Mirrors ``_sub_provider_login_capable``: cold attach revalidates the raw
        request against the owner once warm; direct unit callers keep ``sub``.
        """
        if sub.inline_ui_image_grid_requested is not None:
            return bool(
                sub.inline_ui
                and sub.inline_ui_image_grid_requested
                and self.inline_ui_image_grid_capable
            )
        return bool(sub.inline_ui and sub.inline_ui_image_grid)

    @property
    def dwelling(self) -> bool:
        """Whether any subscription is holding this bridge across a lost transport.

        Read by ``release``/``acquire`` (do not detach under a dwell) and by
        ``DesktopSessions._evictable`` (a dwelling bridge is the LAST resort, see
        ``_evict_one``). False whenever the dwell is disabled, because nothing
        ever sets the flag at ``RECONNECT_DWELL_S == 0``.
        """
        return any(sub.dwelling for sub in self.subscribers.values())

    @property
    def is_resident(self) -> bool:
        """Whether at least one TTL-bounded server-side resident pin holds this bridge."""
        return self._resident_pins_count > 0

    def _cancel_dwells(self) -> None:
        """Drop every dwelling subscription and cancel its timer.

        Called by teardown (``close`` / ``_start_detach_locked`` / ``_detach``).
        A bridge being disposed must leave nothing asserting presence on its
        behalf, and a dwell task outliving the teardown would re-pop a
        subscription from a pool a later open has already rebuilt.

        THE TASK CALLING THIS IS NEVER CANCELLED. A dwell expiry that decides to
        detach (``_end_dwell``) runs the teardown mark from inside its own dwell
        task; cancelling that task here left it cancelled at its next await
        (``await asyncio.shield(detach_task)``), so the task died with a
        CancelledError instead of completing normally -- and any waiter of the
        dwell task saw the teardown as a cancellation. Symmetric with
        ``_cancel_passive_dwell``, which already skips the current task.
        """
        try:
            current = asyncio.current_task()
        except RuntimeError:  # pragma: no cover - defensive, callers are async
            current = None
        for task in self._dwell_tasks.values():
            if task is not current:
                task.cancel()
        self._dwell_tasks.clear()
        for sub_id in [s.id for s in self.subscribers.values() if s.dwelling]:
            self.subscribers.pop(sub_id, None)
        self._cancel_passive_dwell()

    def _disconnect(
        self, sub: DesktopSubscription, *, terminal: PreEncodedFrame | None = None
    ) -> None:
        sub.overflow = True
        sub.visible = sub.can_notify = False
        while not sub.queue.empty():
            sub.queue.get_nowait()
        sub.queued_bytes = 0
        if terminal is not None:
            sub.queue.put_nowait((terminal, terminal.byte_len))
        sub.queue.put_nowait(None)

    def _evict_oldest(self, sub: DesktopSubscription) -> None:
        """Drop the OLDEST frame from ``sub``'s queue, freeing its bytes.

        The pre-open half of the overflow policy: every frame such a subscriber
        holds is at or below the watermark the snapshot it is still waiting for
        will carry, so the oldest one is SUPERSEDED rather than lost. It can
        never meet the ``None`` sentinel -- a disconnected subscriber has
        ``overflow = True`` and is skipped by the caller.
        """
        item = sub.queue.get_nowait()
        # The `None` sentinel cannot reach here -- a disconnected subscriber has
        # `overflow = True` and the caller skips it -- but the queue's item type
        # admits it, so the guard is written where the reader can see it rather
        # than left to the comment above.
        assert item is not None
        _, size = item
        sub.queued_bytes -= size

    def _compact_subscriber_queue(self, sub: DesktopSubscription, incoming_size: int) -> bool:
        """Fold ``sub``'s queued delta runs to try to make room for one frame.

        THE SECOND CHANCE BEFORE THE RELIEF VALVE. A viewer is disconnected
        when its queue cannot take a frame, and the families that in fact
        overflow a viewer's queue are the delta-grade streaming bursts --
        measured, a reasoning burst reaches the count arm holding ~62-150 KB of
        the 8 MiB budget, while frame sizes for those families sit at 243-583 B.
        The three families fold under their own contracts: ``message_update``
        and ``reasoning_delta`` CONCATENATE (a later update already carries the
        earlier text; fragments are append-only), while
        ``tool_execution_update`` and ``supplement_progress`` KEEP THE NEWEST --
        a tool frame re-sends the tool's current live view (a bounded tail for
        ``bash``, a bounded display for ``eval``, never the whole transcript),
        and the family's self-replacing contract is that the newest frame
        supersedes the earlier ones, with the settled result riding
        ``tool_execution_end``; a supplement beat re-sends the job's current
        state and its durable copy is the journal row (memo §2.7, §3.1 row 14),
        so the newest beat supersedes the ones it already carries. This is
        the same fold the runtime already runs on its own attach FIFO
        (``session/runtime/server.py::_compact_event_queue``) and for the same
        reason: without it a stalled viewer's queue fills with incompressible
        fragments. Only when folding cannot make room is the subscriber
        disconnected, so a genuinely slow reader on non-foldable frames keeps
        the documented relief-valve path.

        THE HEAD OF A FOLDED RUN KEEPS THE LATER FRAME'S ``seq``. The client
        tracks its receipt cursor by ``seq``; giving the merged content the
        earlier seq would leave the cursor behind every subsequent frame, and
        nothing folded is ever re-delivered by replay (replay is untouched and
        keeps the ORIGINAL, unfolded frames). With the later seq riding, a
        client that received the merge is already past everything folded into
        it.

        A merge is refused when the result would pass ``MERGE_CAP_BYTES``
        (both frames stay, in order), and a refusal that leaves no room falls
        through to the valve. Running sizes are computed as
        ``encoded(incoming) + escaped_bytes(prior accumulated delta)`` -- exact
        while the incoming ``delta`` is a ``str`` (both delta families publish
        ``delta: str`` from their event models, so no real producer can break
        it; a hand-built non-``str`` delta would drift the stored size) --
        because JSON escaping is per-character and replacing a string value
        changes only its escaped bytes. No merge ever re-dumps an accumulated
        frame; measuring the whole frame per merge is what made the runtime's
        pass quadratic before it split the measurement. Every size stored here
        is the frame's exact encoded length, because ``events`` subtracts that
        stored size on dequeue.

        CUT-1 SCOPE, STATED SO "THE STREAMING FAMILIES" IS NOT READ AS
        EXHAUSTIVE: the two residual families the runtime folds on its own wire
        -- ``aside_delta`` (keyed by its ``req``) and the keep-newest
        ``tool_call_compose`` -- are NOT in this fold, so a queue full of them
        still rides the count arm and still takes the valve; extending the fold
        to them needs its own measurement and review round. Folding is also
        ADJACENT-ONLY: distinct streams interleaved at short run lengths are
        rescued far less -- measured, two interleaved reasoning streams at runs
        of two are still cut, at ~512 frames rather than ~260 with the fold
        off -- so this is relief for bursts, not a guarantee for arbitrarily
        interleaved traffic.

        SYNC ON THE EVENT LOOP, like every other queue mutation in this file:
        drain and re-put happen with no awaits between them, so the reader (an
        ``events`` generator pacing on ``await queue.get()``) cannot see a
        half-compacted queue. The ``None`` sentinel cannot be present for a
        non-overflowed subscriber -- see :meth:`_evict_oldest` for the same
        guard -- so the drain asserts instead of handling it.

        Returns whether ``sub`` can take a frame of ``incoming_size`` bytes
        afterwards; ``False`` means the valve, exactly as before this fold
        existed.
        """
        drained: list[tuple[dict[str, Any], int]] = []
        while True:
            try:
                item = sub.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            # The `None` sentinel cannot reach here -- a disconnected
            # subscriber has `overflow = True` and the caller skips it -- but
            # the queue's item type admits it, so the guard is written where
            # the reader can see it (mirroring ``_evict_oldest``).
            assert item is not None
            drained.append(item)

        compacted: list[tuple[dict[str, Any], int]] = []
        #: Merge key of ``compacted[-1]``, or ``None`` when that frame's family
        #: is not foldable. Keys come from ``session/delta_merge`` -- the one
        #: spelling this fold shares with the runtime's.
        head_keys: list[str | None] = []
        #: Escaped bytes of the delta ``compacted[-1]`` currently carries,
        #: excluding its quotes. Grows with every accepted concat, and the next
        #: candidate's encoded size is this value plus the incoming frame's own
        #: -- seeding it with the head's own delta, then ACCUMULATING, is what
        #: keeps the arithmetic exact past the second merge of a run.
        head_delta_esc: list[int] = []

        for frame, size in drained:
            payload = frame.get("payload") or {}
            key = mergeable_delta_key(payload)
            snapshot = False
            if key is None:
                key = mergeable_snapshot_key(payload)
                snapshot = key is not None
            if compacted and key is not None and key == head_keys[-1]:
                if snapshot:
                    # The newer frame REPLACES the run outright: the family
                    # re-sends its current live view, and by contract the newest
                    # frame supersedes the earlier ones; its seq is the one the
                    # cursor must advance to.
                    compacted[-1] = (frame, size)
                    continue
                own_delta = str(payload.get("delta", ""))
                candidate = size + head_delta_esc[-1]
                if candidate <= MERGE_CAP_BYTES:
                    prior_payload = compacted[-1][0].get("payload") or {}
                    merged_payload = dict(payload)
                    merged_payload["delta"] = str(prior_payload.get("delta", "")) + own_delta
                    compacted[-1] = ({**frame, "payload": merged_payload}, candidate)
                    head_delta_esc[-1] += len(json.dumps(own_delta).encode()) - 2
                    continue
                # A MERGE THAT WOULD NOT FIT IS REFUSED: above the cap the
                # frame stops being one the stream's consumers carry, and the
                # refusal keeps both frames -- the incoming one becomes a new
                # head below, order preserved.
            compacted.append((frame, size))
            head_keys.append(key)
            head_delta_esc.append(len(json.dumps(str(payload.get("delta", ""))).encode()) - 2)

        sub.queued_bytes = 0
        for frame, size in compacted:
            sub.queue.put_nowait((frame, size))
            sub.queued_bytes += size
        return not sub.queue.full() and sub.queued_bytes + incoming_size <= REPLAY_BYTES

    def publish(self, kind: str, payload: dict[str, Any], *, replay: bool = True) -> None:
        """Put one frame on every live subscriber, and normally into replay.

        ``replay=False`` publishes LIVE ONLY. For example, the ``notification``
        frame's whole value is timeliness: replaying it on reconnect toasts
        the user about a turn that finished while their laptop lid was shut,
        possibly hours later. The durable signal for "you missed something" is
        not lost — the ``attention`` frame and the sidebar's unseen mark both
        survive a reconnect and are the right surface for it.

        THE SEQUENCE STILL ADVANCES for a non-replayed frame, and that is
        load-bearing rather than incidental. :meth:`events` computes ``gap``
        from ``after_seq < first - 1`` where ``first`` is the oldest RETAINED
        frame's seq, so a skipped seq simply never becomes ``first`` and a
        client reconnecting at the notification's own cursor still satisfies
        the test against the next retained frame. Not incrementing would
        instead make ``seq`` non-monotonic across the two paths and break the
        receipt cursor every renderer keeps.
        """
        self.sequence += 1
        if not replay and not self.subscribers:
            # Nothing to observe or retain.
            return
        frame: dict[str, Any] = PreEncodedFrame(
            {
                "session_id": self.session_id,
                "epoch": self.epoch,
                "seq": self.sequence,
                "type": kind,
                "payload": payload,
            }
        )
        # Replay retention is charged to the base form first. Optional provider
        # bytes cannot evict a sibling frame that an old viewer could replay.
        replay_size = cast(PreEncodedFrame, frame).with_provider_login(False).byte_len
        if replay and replay_size > REPLAY_BYTES:
            # A FRAME LARGER THAN THE WHOLE REPLAY BUDGET IS NEVER RETAINED.
            # Appending it evicted every retained frame and then itself, so the
            # observable result was already an empty replay; this states it
            # without holding tens of MB for the length of the loop. An empty
            # replay is what keeps reconnect honest: ``events`` computes
            # ``first`` as ``sequence + 1``, so any cursor below this frame's
            # seq is answered with ``gap`` and a snapshot, never a silent skip.
            self.replay.clear()
            self.replay_bytes = 0
        elif replay:
            self.replay.append((frame, replay_size))
            self.replay_bytes += replay_size
            while self.replay and (
                len(self.replay) > REPLAY_COUNT or self.replay_bytes > REPLAY_BYTES
            ):
                _, removed = self.replay.popleft()
                self.replay_bytes -= removed
        # A NON-DECLARING SUBSCRIBER MUST NOT MEET THE COMPLETE-SOURCE FAMILY
        # (the recovery delta's generation/ordinals/entry-times keys), and ITS
        # frame is the family's absence — the bytes this bridge produced before
        # the family existed. Built at most ONCE per frame for the whole
        # fan-out, and only a frame that actually carries a key pays for it.
        stripped_frame: PreEncodedFrame | None = None
        for sub in self.subscribers.values():
            if sub.overflow or sub.dwelling or sub.awaiting_live:
                continue
            # PER-VIEWER NEGOTIATION, and it gates LIVE and REPLAY alike because
            # every frame either path can hand out passes through here first (the
            # replay list is filtered again in ``events`` for frames published
            # before this subscription existed). A viewer that never declared
            # ``supplements`` must not meet the family at all: an older renderer
            # would paint the unknown event visibly (memo §2.7).
            if not sub.supplements and supplement_event_frame(frame):
                continue
            if (
                not sub.journal_order
                and frame.get("type") == "event"
                and frame.get("payload", {}).get("type") == JOURNAL_ORDER_EVENT
            ):
                continue
            # PEER-ORIGIN WAKES ARE THEIR OWN NEGOTIATION: a complete peer read
            # is the only thing that can start them, but the wake must still
            # reach only subscribers that declared the complete contract --
            # a legacy subscriber sweeping on it would hold debt the
            # unnegotiated peer read can never settle.
            if (
                not sub.peer_journal_source
                and frame.get("type") == "event"
                and frame.get("payload", {}).get("peer_source") is True
            ):
                continue
            wire_frame = frame
            if not sub.peer_journal_source and history_delta_family_frame(frame):
                if stripped_frame is None:
                    stripped_frame = PreEncodedFrame(strip_history_delta_family(frame))
                wire_frame = stripped_frame
            wire_frame = _inline_ui_frame_for_subscription(
                wire_frame,
                sub,
                provider_login_capable=self._sub_provider_login_capable(sub),
                image_grid_capable=self._sub_image_grid_capable(sub),
            )
            wire_size = wire_frame.byte_len
            if wire_size > REPLAY_BYTES:
                # No queue can ever hold this frame, so it is never queued and
                # never cuts the stream: the subscriber resyncs in band instead
                # (see ``RESYNC_MARKER``). Per subscriber, because the stripped
                # wire form may fit where the full one does not.
                self._request_resync(sub, self.sequence)
                continue
            if sub.queue.full() or sub.queued_bytes + wire_size > REPLAY_BYTES:
                # ``captured``: the snapshot's watermark is already read and its
                # frame is being built off the loop, so this queue now holds
                # frames ABOVE it -- evicting one would lose it, not supersede it.
                if sub.opened or sub.captured:
                    # A READER that is behind: first try to FOLD the queued
                    # delta runs (``_compact_subscriber_queue``) -- the
                    # families that in fact overflow this queue fold under
                    # their own contracts, so a cut is for a reader that
                    # folding cannot help. Then the relief valve, unchanged:
                    # closing forces an authoritative gap snapshot on
                    # reconnect, and revokes presence -- which is why a
                    # subscription the bridge revoked this way must never
                    # dwell (see ``events``).
                    if self._compact_subscriber_queue(sub, wire_size):
                        sub.queue.put_nowait((wire_frame, wire_size))
                        sub.queued_bytes += wire_size
                    else:
                        self._disconnect(sub)
                else:
                    # A subscriber still waiting for its OPEN handshake. Every
                    # frame it holds is at or below the watermark that snapshot
                    # will carry, because ``snapshot()`` reads its state and its
                    # sequence with nothing awaiting between them -- so the
                    # oldest frame here is SUPERSEDED by the snapshot, not a
                    # semantic event this policy silently discards.
                    #
                    # WITHOUT THIS, A COLD ENGAGE KILLS ITS OWN STREAM: the
                    # subscriber is registered before the response headers exist
                    # and nothing reads its queue until the handshake has built
                    # its snapshot, so the engage's burst (hundreds to thousands
                    # of frames) fills a 256-slot queue that has no reader, the
                    # server disconnects, and the client's reconnect pays a fresh
                    # cold engage that publishes the next burst.
                    self._evict_oldest(sub)
                    sub.queue.put_nowait((wire_frame, wire_size))
                    sub.queued_bytes += wire_size
            else:
                sub.queue.put_nowait((wire_frame, wire_size))
                sub.queued_bytes += wire_size

    def _request_resync(self, sub: DesktopSubscription, seq: int) -> None:
        """Queue ONE small resync marker for ``sub`` in place of an unqueueable frame.

        ORDER IS KEPT because the marker takes the oversized frame's own slot in
        this subscriber's FIFO: everything published before it is delivered
        first, and ``events`` captures the resync snapshot only when it reaches
        the marker, so that snapshot's watermark is at or above ``seq`` and
        frames queued behind the marker are split exactly as at open --
        superseded at or below the watermark, delivered after it above.

        ISOLATION IS KEPT because the marker is a few dozen bytes on THIS
        subscriber's queue under the same fit test as any frame: a viewer whose
        queue is already full of unfoldable frames meets the relief valve it
        always met, and no other viewer waits on it.
        """
        if sub.resync_pending:
            return
        if not (sub.opened or sub.captured):
            # The snapshot this subscriber is still waiting for has not read its
            # watermark yet, so it will carry this frame's state: superseded,
            # exactly like the pre-open eviction in ``publish``.
            return
        marker = {
            "session_id": self.session_id,
            "epoch": self.epoch,
            "seq": seq,
            "type": RESYNC_MARKER,
            "payload": {},
        }
        size = len(json.dumps(marker, separators=(",", ":")).encode())
        if (
            sub.queue.full() or sub.queued_bytes + size > REPLAY_BYTES
        ) and not self._compact_subscriber_queue(sub, size):
            self._disconnect(sub)
            return
        sub.queue.put_nowait((marker, size))
        sub.queued_bytes += size
        sub.resync_pending = True

    def publish_to_subscription(
        self, kind: str, payload: dict[str, Any], *, subscription_id: str
    ) -> bool:
        """Put one LIVE-ONLY frame on ONE subscriber's FIFO, and on no other.

        WHY THIS EXISTS BESIDE :meth:`publish`. The aside's ``aside_delta``
        frames are the one family on this bridge that is PRIVATE TO THE VIEWER
        THAT ASKED: the exchange they describe is off the record, and the
        runtime seam already refuses to fan an aside out (``_aside_delta_sink``
        — "the frame goes to the CONNECTION THAT ASKED"). Routing them through
        :meth:`publish` undid that one hop later: every other window's stream on
        the same session received another viewer's aside text, and paid for it
        in its own queue and byte budget. A viewer is not a subscriber of an
        aside it did not ask for, so the fan-out is not a wider delivery — it is
        a leak. The frame is addressed by ``aside_id`` on top of that, so this
        is a second lock rather than the only one.

        NEVER REPLAYED, for the reason :meth:`publish` gives for its own
        ``replay=False`` path (and the reason the aside is live-only end to
        end): a delta replayed on reconnect repaints progress for a request the
        client already has the settled answer to. The SEQUENCE still advances —
        the cursor argument in :meth:`publish` applies unchanged, and ``events``
        computes ``gap`` from retained frames only, so the skipped seq is simply
        never ``first``. Immaterial for this family, since a caller that missed
        a delta already has the whole answer in the POST's ``text``.

        Returns whether the named subscription was live and took the frame. A
        false answer is NOT an error to the caller — the aside is already being
        answered for it by the POST — which is why this returns rather than
        raising (see the asides route).
        """
        sub = self.subscribers.get(subscription_id)
        if sub is None or sub.overflow:
            return False
        self.sequence += 1
        frame = PreEncodedFrame(
            {
                "session_id": self.session_id,
                "epoch": self.epoch,
                "seq": self.sequence,
                "type": kind,
                "payload": payload,
            }
        )
        frame = _inline_ui_frame_for_subscription(
            frame,
            sub,
            provider_login_capable=self._sub_provider_login_capable(sub),
            image_grid_capable=self._sub_image_grid_capable(sub),
        )
        size = frame.byte_len
        if sub.queue.full() or sub.queued_bytes + size > REPLAY_BYTES:
            # The SAME relief valve every other publication in this file uses,
            # on the same accounting: a subscriber that cannot take the frame is
            # disconnected so its reconnect reconciles, rather than being fed a
            # queue whose bytes this method stopped counting. The fold runs
            # first, exactly as in ``publish`` — and only for an OPENED
            # subscriber, because before the handshake the queue's policy is
            # eviction, not folding (see ``publish``). This frame is not itself
            # a foldable family, but the queue it lands on may hold runs that
            # are, so the attempt is the same one.
            if (sub.opened or sub.captured) and self._compact_subscriber_queue(sub, size):
                sub.queue.put_nowait((frame, size))
                sub.queued_bytes += size
                return True
            self._disconnect(sub)
            return False
        sub.queue.put_nowait((frame, size))
        sub.queued_bytes += size
        return True

    def publish_once(self, kind: str, payload: dict[str, Any], *, dedupe_key: str) -> bool:
        """Publish ``kind`` unless this bridge already announced ``dedupe_key``.

        THE EXACTLY-ONCE HALF of an announcement published OUTSIDE the receipt
        that admits the work. A submit's acknowledgement has to leave before the
        bridge is even ACQUIRED (see :meth:`DesktopSessions.announce` for the
        measured second that waits there), which puts it ahead of the receipt
        journal's own at-most-once guard — so the guard has to exist here too, or
        a retried submit would be announced twice for one turn.

        ``dedupe_key`` is the caller's correlation id (the request id), never the
        payload: two DIFFERENT requests that happen to carry the same text are
        two announcements, and only a repeated ID is one.

        Bounded, deliberately: this is a memory of what the CURRENT connection
        has already been told, not a ledger. History older than
        ``ANNOUNCED_ADMISSION_HISTORY`` announces again rather than growing
        without bound — by then the client's own cursor has moved past it, and a
        duplicate notice is a smaller wrong than an unbounded map on the hottest
        path in the app.
        """
        if dedupe_key in self.announced:
            return False
        self.announced.append(dedupe_key)
        while len(self.announced) > ANNOUNCED_ADMISSION_HISTORY:
            self.announced.popleft()
        self.publish(kind, payload)
        return True

    def _event(
        self,
        event: Any,
        *,
        invocation_start_ids: set[str] | frozenset[str] | None = None,
    ) -> None:
        if isinstance(event, HistoryDeltaEvent):
            # The facade can synthesize a catch-up delta from the journal in
            # this process, bypassing the owner's already projected event relay.
            # Gate provider-login projection on the authenticated owner here;
            # ``publish`` still filters per subscriber before queue admission.
            payload = InlineUiEvents(
                sidecars=True,
                provider_login=self.inline_ui_provider_login_capable,
                image_grid=True,
            ).dump(event)
            raw_msgs = payload.get("messages")
            if isinstance(raw_msgs, list):
                # Catch-up can come from an older owner. Filter only the human
                # wire copy, before observers can count or paint the warning.
                kept: list[Any] = []
                hidden_ids: set[str] = set()
                for row in raw_msgs:
                    if isinstance(row, dict) and is_internal_transcript_notice(
                        row.get("custom_type")
                    ):
                        hidden_ids.add(str(row.get("id", "")))
                    else:
                        kept.append(row)
                if hidden_ids:
                    if not kept and not event.reset:
                        return
                    payload["messages"] = kept
                    for fact_name in ("journal_ordinals", "entry_times"):
                        facts = payload.get(fact_name)
                        if isinstance(facts, dict):
                            payload[fact_name] = {
                                key: val for key, val in facts.items() if key not in hidden_ids
                            }
                if invocation_start_ids:
                    for msg_row in kept:
                        if isinstance(msg_row, dict) and msg_row.get("id") in invocation_start_ids:
                            msg_row["invocation_start"] = True
        else:
            payload = event.model_dump(mode="json")
        # Same-session subscribers see ephemeral events live, but a later cursor
        # must not recover stale HUD chrome or team-restore refusals from replay.
        event_type = payload.get("type")
        ephemeral_event = event_type in {
            "computer_hud_display",
            "computer_turn_settled",
            "computer_worker_escalation",
            "computer_worker_escalation_resolved",
        } or (event_type == "notice" and payload.get("code") in TEAM_RESTORE_NOTICE_CODES)
        self.publish("event", payload, replay=not ephemeral_event)
        if (
            event_type in {"computer_worker_escalation", "computer_worker_escalation_resolved"}
            and self._on_computer_escalation is not None
        ):
            try:
                self._on_computer_escalation(payload)
            except Exception:  # noqa: BLE001 — never disrupt session event stream
                logger.debug("computer escalation announce hook failed", exc_info=True)

    @property
    def watched_trajectory_jobs(self) -> frozenset[str]:
        """Job ids whose trajectory deltas this bridge's connection follows.

        The set :meth:`_frontend` filters against, exposed so a caller (and a
        test) can ask what this bridge is following without reaching into the
        count. Read-only: the count is owned by the two methods below.
        """
        self._drop_counts_from_a_replaced_connection()
        return frozenset(self._trajectory_watches)

    def _owner_connection(self) -> AttachClient | None:
        """The attach connection this bridge's trajectory counts would be taken on now.

        An IDENTITY rather than a flag, because a reconnect rebinds the facade
        in place: ``AttachedSession`` keeps the same object and the same store
        and swaps ``self._client`` under it (``session/attached.py``, in the
        block that re-asserts the parking mute across a reconnect), and it keeps
        no record of the jobs it has watched (``watch_job`` appears once, inside
        :meth:`AttachedSession.load_job_trajectory`). So nothing on this side can
        be TOLD that the owner it subscribed on has been replaced, and a count
        taken on the old connection describes a subscription that went with it.
        """
        return getattr(self.remote, "_client", None)

    def _drop_counts_from_a_replaced_connection(self) -> None:
        """Discard counts taken on an owner connection this bridge no longer holds.

        WHY THIS IS NEEDED AT ALL. ``watch_trajectory`` short-circuits on a
        non-zero count, so a count left behind after a rebind is not merely
        stale bookkeeping: the re-open neither re-subscribes nor re-fetches, and
        the reader gets ``available: true`` over a window that has stopped
        growing — the failure the count's own docstring names as this feature's
        most likely regression, reached here by the RECONNECT path rather than
        by an unload. The new connection's watcher set is empty, so treating the
        old counts as ZERO is the safe direction: the next load re-subscribes
        and re-seeds, and a release finds nothing to release (it must not reach
        an owner it no longer holds).

        Called from every path that reads or writes the count rather than from a
        reconnect hook, for two reasons: there is no such hook on this side, and
        the check itself is a comparison against the current client — cheap
        enough for the frame filter, which is the path that matters most because
        it is where a stale count would keep passing rows nobody subscribed to.
        """
        client = self._owner_connection()
        if client is not self._trajectory_watch_client:
            self._trajectory_watches.clear()
            self._trajectory_watch_client = client

    async def _release_owner_watch(self, job_id: str) -> None:
        """Best-effort owner-side release for a count this bridge has given back.

        ``AttachedSession.load_job_trajectory`` issues ``watch_job`` BEFORE it
        pages the window (deliberately: subscribing first means events emitted
        during the fetch are relayed rather than lost), so a load that fails
        after that point — a dropped socket, a cancellation, an eviction — has
        already armed a subscription on the owner while this bridge holds no
        count for it. The runtime keeps that job in its ``watched_jobs``
        (computing and relaying rows this side then drops, because the count is
        what passes them), which no user can observe but which is cost with no
        reader and a docstring that would not be true.

        Owner-side op only, and best effort by construction: the subscription is
        not the work, so a release that cannot land must not raise into a caller
        already handling a failed load.
        """
        client = self._owner_connection()
        if client is None:
            return
        try:
            await client.unwatch_job(job_id)
        except (ConnectionError, RuntimeError):
            pass

    def roster_jobs(self) -> tuple[Any, ...]:
        """This follower's canonical roster rows, or ``()`` before its first sync.

        An UNSYNCHRONIZED facade has no roster rather than an empty one, and both
        the containment proof and the seed reply read through here so the two
        cannot disagree about a bridge that is merely cold. Reads the canonical
        frozen reference via :meth:`_canonical_state` rather than deep-copying
        the roster through ``frontend_state``; all callers treat rows read-only.
        """
        if self.remote is None:
            return ()
        try:
            return tuple(getattr(self._canonical_state(), "jobs", ()) or ())
        except RuntimeError:
            # "frontend state has not synchronized" — a cold facade, not a fault.
            return ()

    def trajectory_window(self, job_id: str) -> dict[str, Any] | None:
        """The window this follower HOLDS for one job, in the reply's own shape.

        Read back OUT of canonical state rather than kept from the fetch, and
        that is the point rather than a convenience: ``load_job_trajectory``
        seeds the fetched page INTO the state the live append stream extends, so
        what this returns is the very list the deltas will grow — one
        accumulator, never two. ``base_seq`` is the identity stamp of the first
        row, which is what lets a reader merge an append that overtook this
        reply without splicing it twice.

        ``None`` when the job is no longer on the roster (it settled and was
        swept while the fetch was in flight), which the caller answers rather
        than reporting an empty window as a successful seed.
        """
        for job in self.roster_jobs():
            if job.id != job_id:
                continue
            rows = _first_occurrence_window(job_trajectory_wire_value(job.trajectory))
            first = rows[0] if rows else None
            base_seq = first.get(TRAJECTORY_SEQ_KEY) if isinstance(first, dict) else None
            # ``trajectory_length`` is what the runtime retains, floored by what
            # this reply carries — see the class docstring for why the floor is
            # the honest direction rather than a decoration: a roster row's own
            # count is the follower's copy of the runtime's number and can lag
            # the window this call just read, and a reply that published the
            # stale number reported a count matching neither its rows nor the
            # runtime's (measured).
            # BOTH COUNTS ARE ABOUT THIS REPLY, and the roster row's own
            # ``trajectory_length`` is deliberately NOT reused — it is the
            # follower's copy of the runtime's number rather than a reading of the
            # rows in hand, and it drifts in both directions: it lags the window
            # this call just read, and it is INFLATED by the very duplicated rows
            # :func:`_first_occurrence_window` drops (measured: a reply that
            # published it reported a count matching neither its rows nor the
            # runtime's, in a window that was over-full rather than partial).
            # The reply is the whole retained window — the pager loops to the end
            # of it — so the two numbers answer the same question here, and a
            # client that wants the runtime's own figure reads the roster row.
            count = len(rows)
            return {
                "rows": rows,
                "base_seq": base_seq if isinstance(base_seq, int) else None,
                "total": count,
                "trajectory_length": count,
            }
        return None

    async def watch_trajectory(self, job_id: str) -> int:
        """Load one job's retained window AND subscribe to its appends.

        Returns the number of readers holding this job's subscription once the
        call returns, and ``0`` when nothing was subscribed — the caller's
        ``no-owner`` answer. The count is what lets a reply say whether an open
        OPENED the window or merely JOINED a live one, which is the only way a
        client can see a reference it did not mean to leave behind (a re-seed on
        rotation, a double mount).

        The count is taken BEFORE the load, with no ``await`` between the read
        and the write — so the pair is atomic on the loop — because the seed is
        not the only thing carrying this child's events: the owner starts
        relaying the moment ``watch_job`` lands, and a delta that arrived while
        the page fetch was in flight would be dropped by :meth:`_frontend`'s
        pass-through if the count were still zero. (``AttachedSession
        .load_job_trajectory`` issues the subscribe before the read for the same
        reason, from the other end.)

        A failed load gives the count back AND releases whatever the failed
        attempt had already armed (see :meth:`_release_owner_watch`): a caller
        that retries — the reader does, on its pulse — must not be refused by a
        count left behind for a watch that never armed, and must not leave the
        owner relaying a window nobody will read.
        """
        remote = self.remote
        if remote is None:
            return 0
        self._drop_counts_from_a_replaced_connection()
        if self._trajectory_watches.get(job_id, 0) == 0:
            self._trajectory_watches[job_id] = 1
            try:
                loaded = await remote.load_job_trajectory(job_id)
            except BaseException:
                # Including a CANCELLED request: the count must not outlive the
                # attempt that took it, or the count is a promise this bridge is
                # still reading a window it never subscribed to.
                self._trajectory_watches.pop(job_id, None)
                try:
                    await self._release_owner_watch(job_id)
                except BaseException:
                    # A cancelled request delivers its cancellation again at this
                    # await. The release is best effort; the exception being
                    # handled is the one that must reach the caller.
                    pass
                raise
            if not loaded:
                self._trajectory_watches.pop(job_id, None)
                await self._release_owner_watch(job_id)
                return 0
            return 1
        self._trajectory_watches[job_id] += 1
        return self._trajectory_watches[job_id]

    async def unwatch_trajectory(self, job_id: str) -> int:
        """Release ONE caller's subscription; return the count still held.

        Only the last release reaches the owner, which is what keeps another
        window's stream alive (see ``self._trajectory_watches``). Even then the
        rows stay cached on both sides — reopening the same page is common and
        the next open re-seeds anyway — and nothing about the CHILD changes: a
        viewer is not load-bearing on a child's execution, unlike the desktop
        visibility lease.

        A count of zero is an ordinary answer rather than an error: the release
        is what a client sends on unmount, and a reopen after a bridge eviction
        legitimately reaches here with nothing to give back.

        A count taken on a REPLACED owner connection is not this bridge's to
        release either: the identity check at the top (
        :meth:`_drop_counts_from_a_replaced_connection`) drops it, and the answer
        is the same zero — the owner the subscription was taken on is gone, and
        the connection in its place has that job in no watcher set at all.
        """
        self._drop_counts_from_a_replaced_connection()
        held = self._trajectory_watches.get(job_id, 0)
        if held == 0:
            return 0
        if held > 1:
            self._trajectory_watches[job_id] = held - 1
            return held - 1
        del self._trajectory_watches[job_id]
        remote = self.remote
        if remote is not None:
            await remote.unload_job_trajectory(job_id)
        return 0

    async def load_child_trajectory(self, child_id: str) -> dict[str, Any]:
        """Seed AND SUBSCRIBE to one child JOB's live trajectory window.

        The child reader's live half (design § 1). ``child_id`` is a JOB id, not
        the child's session id: the retained window lives on the job, every
        lookup path beneath this method is job-keyed, and a child that ran more
        than one attempt has several job ids over one directory — the reader
        holds one of them. The reply IS the seed (see
        :class:`~local_operator.server.models.desktop_sessions
        .ChildTrajectoryWindow`), because a client that had to fetch and then
        subscribe would lose whatever landed between the two calls.

        The subscription this opens must be closed by the ``DELETE`` of the same
        path, and the reply says what this open did to the count: ``watchers``
        is how many readers hold this child's window after the call (``1`` for an
        open, more when it joined one a sibling window already had live) and
        ``joined`` is its boolean form. Every POST increments and one DELETE
        releases one, so a client that re-seeds without unmounting accumulates a
        reference; stating the count is what makes that observable instead of
        invisible.

        THE CALLER HAS ALREADY TAKEN THIS BRIDGE, in the read envelope, and that
        split is deliberate: a subscribe is not work, so a cold conversation must
        not be STARTED by someone opening a child's page, and a busy owner must
        not fail the read. The envelope therefore belongs to the route that owns
        the door, while everything below it — the containment proof, the job-type
        question and the seed — needs a bridge and reads it here.

        THE REFERENCE IS COUNTED PER JOB ON THIS BRIDGE (see
        :meth:`watch_trajectory`): one bridge is shared by every window watching
        the session, so an unload that was not counted would silently freeze
        another window's reader. The matching release is the ``DELETE`` route.

        A CONTAINMENT PROOF RUNS FOR EVERY CHILD JOB (:func:`_contained_child_job`),
        so a job id that is not one of this conversation's own children is refused
        rather than subscribed: the route takes ids and never a path, and the
        proof — not the caller — decides that this job belongs to this parent. It
        sits behind the job-type question below, which is a different question
        rather than a way around it.

        Three answers, and the distinctions are load-bearing:

        * a refusal (404 ``child_not_found``) for an id that does not name one of
          this conversation's child jobs;
        * ``available: false, reason: "unsupported"`` for a job type that records
          no trajectory at all — the reader stops asking;
        * ``available: false, reason: "no-owner"`` when there is nothing live to
          read the window from — no owner is attached, the owner is too old for
          the subscription op, or the connection dropped mid-fetch. Retryable, so
          the reader keeps its pulse.
        """
        roster = self.roster_jobs()
        if not roster:
            # NO CANONICAL STATE YET, so membership cannot be proved and there is
            # nothing to subscribe to. The ids are still checked, because a
            # crafted value must be refused here exactly as it is below; the
            # "parent is the user's own conversation" clause is NOT repeated for
            # the same reason the child routes do not repeat it — the session
            # door resolved this id to a real conversation before this bridge
            # existed, and it refuses a subagent or a fork there. What the empty
            # roster costs is the MEMBERSHIP clause, which is the one no
            # roster-free reader can answer.
            if not SESSION_ID.fullmatch(self.session_id) or not JOB_ID.fullmatch(child_id):
                raise SubagentChildUnavailable()
            return _unavailable_child_trajectory("no-owner")
        row = next((job for job in roster if str(getattr(job, "id", "")) == child_id), None)
        if row is None:
            # Not a job of this conversation at all: the containment refusal,
            # which is the same answer every other child route gives for a pair
            # this conversation never named.
            raise SubagentChildUnavailable()
        if str(getattr(row, "type", "") or "") != SUBAGENT_JOB_TYPE:
            # A job type that records no trajectory: ``AsyncJob.trajectory`` is
            # ``None`` for it and only a ``task`` child's is a list. The wire
            # cannot state that distinction — the roster row's ``trajectory`` is
            # a list on both sides, and its ``trajectory_length`` is 0 for "none"
            # and "none yet" alike — so this job's TYPE is the only signal the
            # follower has, read from the owner's own roster row rather than
            # guessed from a request.
            #
            # ASKED BEFORE CONTAINMENT, deliberately, and it is not a shortcut
            # around it: a background ``bash`` job of this conversation's own
            # session has no child directory to contain, so the child proof could
            # only refuse it — turning "this job type has nothing to follow" into
            # "this job is not yours", which is the one answer the reader must
            # not act on. Nothing is handed over here, and the row is one the
            # caller may already read through ``/snapshot``.
            return _unavailable_child_trajectory("unsupported")
        await run_interactive(
            self._executors, _contained_child_job, self.root, self.session_id, child_id, roster
        )
        watchers = await self.watch_trajectory(child_id)
        if watchers == 0:
            return _unavailable_child_trajectory("no-owner")
        window = self.trajectory_window(child_id)
        if window is None:
            # The job left the roster between the load and this read — it settled
            # and was swept. Give the reference back so the count cannot outlive
            # the job it described, and tell the reader the same thing the next
            # open will see.
            await self.unwatch_trajectory(child_id)
            return _unavailable_child_trajectory("no-owner")
        return {
            "available": True,
            "reason": None,
            # What this open did to the count, stated so a client can SEE an
            # accumulation rather than infer it from a release it never sent:
            # ``watchers`` is the count after this call and ``joined`` says
            # whether it opened the window or joined a live one. A repeat POST
            # without an unmount is legitimate (a re-seed on rotation) but it is
            # also the shape that leaks a reference — every POST increments and
            # one DELETE releases one — and a reply that said nothing left that
            # invisible until the job settled.
            "watchers": watchers,
            "joined": watchers > 1,
            **window,
        }

    def _subscribe_frontend_updates(self, remote: Any) -> Callable[[], None]:
        """Relay ``remote``'s frontend updates to ``_frontend``; returns the unsubscribe.

        Update-only where the facade offers it: this bridge paints every first
        frame from its own off-loop snapshot and never read the joining
        snapshot ``subscribe_frontend`` clones, which on a 2,000-job roster was
        ~0.28 s of every cold open on the serving loop (PR #4012, QA round 1,
        Q1). A facade without the method (peer viewers' doubles in tests) keeps
        the original call.
        """
        updates = getattr(remote, "subscribe_frontend_updates", None)
        if updates is not None:
            return cast(Callable[[], None], updates(self._frontend))
        return cast(Callable[[], None], remote.subscribe_frontend(self._frontend).unsubscribe)

    #: Full-roster rollovers above this size offload ``update.model_dump`` and
    #: snapshot bounding to ``executors.snapshot`` via a per-bridge FIFO queue
    #: so large rosters never stall MainThread while preserving frame ordering.
    _FRONTEND_OFFLOAD_JOB_THRESHOLD = 32

    def _cancel_frontend_drain(self) -> asyncio.Task[None] | None:
        """Clear queued frontend rollovers and cancel any active drain task."""
        pending: deque[Any] | None = getattr(self, "_frontend_pending", None)
        if pending is not None:
            pending.clear()
        task: asyncio.Task[None] | None = getattr(self, "_frontend_drain_task", None)
        self._frontend_drain_task = None
        if task is not None and not task.done():
            try:
                current = asyncio.current_task()
            except RuntimeError:
                current = None
            if task is not current:
                task.cancel()
                return task
        return None

    def _frontend(self, update: FrontendUpdate) -> None:
        if self._closing:
            return
        # Keep the runtime's field deltas, not a full snapshot per streamed token.
        # Large roster/usage fields still pass through the shared wire budget; the
        # two trajectory fields below are the exception and are handled there.
        #
        # Capture lightweight loop-thread metadata at arrival time so an
        # offloaded rollover still reflects this exact point on the bridge.
        cold_fields = self._cold_fields()
        self._drop_counts_from_a_replaced_connection()
        watched_jobs = frozenset(self._trajectory_watches)
        raw_jobs = update.changes.get("jobs") if "jobs" in update.changes else None
        raw_upserted = (
            update.job_deltas.get("upserted") if isinstance(update.job_deltas, dict) else None
        )
        raw_usage = update.changes.get("usage_components")
        is_large_jobs_rollover = (
            "jobs" in update.changes
            and not update.job_deltas
            and isinstance(raw_jobs, (list, tuple))
            and len(raw_jobs) > self._FRONTEND_OFFLOAD_JOB_THRESHOLD
        )
        is_large_delta = (
            (
                isinstance(raw_upserted, (list, tuple))
                and len(raw_upserted) > self._FRONTEND_OFFLOAD_JOB_THRESHOLD
            )
            or (
                isinstance(raw_jobs, (list, tuple))
                and len(raw_jobs) > self._FRONTEND_OFFLOAD_JOB_THRESHOLD
            )
            or (isinstance(raw_usage, (list, tuple)) and len(raw_usage) > 64)
        )
        off_loop = is_large_jobs_rollover or is_large_delta
        pending: (
            deque[tuple[FrontendUpdate, dict[str, Any], frozenset[str], Any, bool, str]] | None
        ) = getattr(self, "_frontend_pending", None)
        drain_task: asyncio.Task[None] | None = getattr(self, "_frontend_drain_task", None)
        has_queued = bool(pending) or (drain_task is not None and not drain_task.done())
        if off_loop or has_queued:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                # Capture full wire state ONLY for rollover updates that need
                # the bounded snapshot, never for ``job_deltas`` offloads.
                needs_wire_capture = is_large_jobs_rollover or (
                    off_loop and "jobs" in update.changes and not update.job_deltas
                )
                wire_capture = self._capture_wire_state() if needs_wire_capture else None
                if pending is None:
                    pending = deque()
                    self._frontend_pending = pending
                pending.append(
                    (
                        update,
                        cold_fields,
                        watched_jobs,
                        wire_capture,
                        off_loop,
                        self.epoch,
                    )
                )
                if drain_task is None or drain_task.done():
                    self._frontend_drain_task = loop.create_task(self._drain_frontend_updates())
                return
        payload = self._build_frontend_payload(
            update,
            cold_fields=cold_fields,
            watched_jobs=watched_jobs,
            wire_capture=None,
        )
        self._emit_frontend_payload(payload)

    def _build_frontend_payload(
        self,
        update: FrontendUpdate,
        *,
        cold_fields: dict[str, Any],
        watched_jobs: frozenset[str],
        wire_capture: _WireCapture | None,
    ) -> dict[str, Any]:
        payload = update.model_dump(mode="json")
        # THE COLD PAIR RIDES THIS FRAME TOO, and it is the frame that makes the
        # difference: a read that attached cold and retained its dial learns the
        # owner came back through the ROLLOVER this store publishes on
        # ``_install_frontend(..., publish=True)`` (a new epoch, full changes). A
        # renderer told only by the opening snapshot would keep painting the
        # cold/attaching row over a live conversation for the rest of its life.
        # Additive: the same three fields the snapshot carries, so a renderer that
        # knows the pair reads it here and one that does not ignores them.
        payload.update(cold_fields)
        # Receipt revisions outlive a runtime epoch. Only the independent durable
        # projection below may update them; a delayed runtime delta must not undo
        # a read made through another process while this stream stays mounted.
        payload["changes"].pop("attention", None)
        # THE CHILD READER'S HALF OF THIS FRAME, and the only change to it. Both
        # fields are OPT-IN PER JOB: they pass through for the jobs THIS bridge
        # has loaded and are empty otherwise, so a frame from a session nobody is
        # reading stays byte-identical to the one this bridge has always
        # published — the unconditional emptiness was a deliberate guarantee and
        # it survives as a filter rather than as a constant.
        watched = watched_jobs.__contains__
        payload["job_trajectory_appends"] = {
            job_id: rows
            for job_id, rows in (payload.get("job_trajectory_appends") or {}).items()
            if watched(job_id)
        }
        payload["job_trajectory_replacements"] = [
            job_id
            for job_id in (payload.get("job_trajectory_replacements") or [])
            if watched(job_id)
        ]
        job_deltas = payload.get("job_deltas")
        bounded_changed_jobs: list[Any] | None = None
        same_job_rows = False
        if "jobs" in update.changes:
            if isinstance(job_deltas, dict) and job_deltas:
                # Non-rollover update with ``job_deltas`` already present:
                # never rebuild ``self.state()["snapshot"]`` on MainThread.
                changed_jobs = payload["changes"].get("jobs")
                upserted_rows = job_deltas.get("upserted")
                if isinstance(changed_jobs, list) and changed_jobs:
                    if isinstance(upserted_rows, list) and upserted_rows:
                        raw_upserted_in = (
                            update.job_deltas.get("upserted")
                            if isinstance(update.job_deltas, dict)
                            else None
                        )
                        same_job_rows = (
                            changed_jobs is upserted_rows
                            or update.changes.get("jobs") is raw_upserted_in
                            or (
                                len(changed_jobs) == len(upserted_rows)
                                and changed_jobs == upserted_rows
                            )
                        )
                    roster_size = job_deltas.get("roster_size")
                    if not isinstance(roster_size, int) or roster_size < 1:
                        if self.remote is not None:
                            roster_size = len(getattr(self._canonical_state(), "jobs", None) or ())
                        else:
                            roster_size = len(self.state()["snapshot"].get("jobs") or ())
                        roster_size = roster_size or len(changed_jobs)
                    bound_delta_rows_in_place(changed_jobs, roster_size=roster_size)
                    bounded_changed_jobs = changed_jobs
                    if same_job_rows and upserted_rows is not changed_jobs:
                        job_deltas["upserted"] = [
                            dict(row) if isinstance(row, dict) else row for row in changed_jobs
                        ]
                if "usage_components" in payload["changes"] and isinstance(
                    payload["changes"].get("usage_components"), list
                ):
                    bound_usage_delta_in_place(payload)
            else:
                bounded = (
                    _wire_state_of(wire_capture)["snapshot"]
                    if wire_capture is not None
                    else self.state()["snapshot"]
                )
                for key in ("jobs", "usage_components"):
                    if key in payload["changes"]:
                        payload["changes"][key] = bounded[key]
        elif "usage_components" in update.changes:
            # A usage-only delta needs the same two bounds the snapshot applies
            # to ``usage_components`` — capping and (only when the complete
            # frame is over the line) dropping the oldest receipts. It does NOT
            # need ``self.state()``'s clone/slim/serialize of the entire roster:
            # that costs 17-95 ms at 100-600 jobs for the same ~22 KB delta. The
            # helper handles the list; a non-list value falls back to the
            # snapshot exactly as before.
            if isinstance(payload["changes"].get("usage_components"), list):
                bound_usage_delta_in_place(payload)
            else:
                payload["changes"]["usage_components"] = self.state()["snapshot"][
                    "usage_components"
                ]
        # A PER-ROW DELTA IS NOT RE-INFLATED. Bound the CHANGED ROWS instead,
        # with the same roster share the snapshot and the runtime use, so an
        # older runtime's unbounded rows still leave here bounded.
        if isinstance(job_deltas, dict) and not same_job_rows:
            upserted = job_deltas.get("upserted")
            if isinstance(upserted, list) and upserted and upserted is not bounded_changed_jobs:
                # The producer sends the divisor as a scalar. When absent on an
                # older runtime, read ``len(jobs)`` by reference instead of
                # cloning and serializing ``self.state()["snapshot"]``.
                roster_size = job_deltas.get("roster_size")
                if not isinstance(roster_size, int) or roster_size < 1:
                    if self.remote is not None:
                        roster_size = len(getattr(self._canonical_state(), "jobs", None) or ())
                    else:
                        roster_size = len(self.state()["snapshot"].get("jobs") or ())
                bound_delta_rows_in_place(upserted, roster_size=roster_size)
        return payload

    def _emit_frontend_payload(self, payload: dict[str, Any]) -> None:
        self.publish("frontend.update", payload)
        # If a cold snapshot was served earlier and this rollover flipped the
        # local facade live (e.g. retained late sync or warm/engage), flush any
        # durable rows written during ``[cold_snapshot, bind]`` off-loop.
        if (
            self._cold_snapshot_cut is not None
            and self.remote_row is None
            and self.remote is not None
            and not self.remote.is_cold
        ):
            self._schedule_settle_publish(self.remote, emit_replace=False)
        # Push-wake any active SettingsApplier waiting to confirm a queued
        # model/effort/fast intent on this session instead of waiting CONFIRM_POLL_S.
        changes_map = payload.get("changes")
        if isinstance(changes_map, dict) and (_SETTINGS_WAKE_FIELDS & changes_map.keys()):
            from local_operator.server.utils.settings_intents import (
                notify_active_appliers,
            )

            sr = changes_map.get("settings_result")
            srs = changes_map.get("settings_results")
            notify_active_appliers(
                self.root,
                self.session_id,
                sr if isinstance(sr, dict) else None,
                settings_results=srs if isinstance(srs, dict) else None,
            )

    async def _drain_frontend_updates(self) -> None:
        pending: (
            deque[tuple[FrontendUpdate, dict[str, Any], frozenset[str], Any, bool, str]] | None
        ) = getattr(self, "_frontend_pending", None)
        current = asyncio.current_task()
        try:
            while pending:
                if self._closing:
                    pending.clear()
                    break
                update, cold_fields, watched_jobs, wire_capture, off_loop, item_epoch = (
                    pending.popleft()
                )
                if item_epoch != self.epoch:
                    continue
                try:
                    if off_loop:
                        payload = await run_snapshot(
                            self._executors,
                            self._build_frontend_payload,
                            update,
                            cold_fields=cold_fields,
                            watched_jobs=watched_jobs,
                            wire_capture=wire_capture,
                        )
                    else:
                        payload = self._build_frontend_payload(
                            update,
                            cold_fields=cold_fields,
                            watched_jobs=watched_jobs,
                            wire_capture=None,
                        )
                    if self._closing:
                        pending.clear()
                        break
                    if item_epoch != self.epoch:
                        continue
                    self._emit_frontend_payload(payload)
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001 — one bad update must not stall later frames
                    logger.warning(
                        "desktop bridge failed to publish frontend update for %s",
                        self.session_id,
                        exc_info=True,
                    )
        finally:
            if getattr(self, "_frontend_drain_task", None) is current:
                self._frontend_drain_task = None

    async def refresh_attention(self) -> dict[str, Any]:
        state = await self._read_attention()
        return await self._apply_attention_state(state, from_refresh=True)

    async def _apply_attention_state(
        self, state: dict[str, Any], *, from_refresh: bool = False, confirmed: bool = False
    ) -> dict[str, Any]:
        remote = self.remote
        state["supported"] = bool(
            remote is not None
            and (remote.is_cold or getattr(remote, "supports_completion_ack", False))
        )
        changed = state != self.attention
        if confirmed or from_refresh:
            # A read carried this state (this bridge's own refresh, or the
            # coordinator's ``state_many`` push): it confirms what the bridge
            # holds against the store as of now, which is what lets the next
            # snapshot answer from the value instead of reading again
            # (``_attention_fresh``). The supported-flip re-apply is NOT one.
            self._attention_confirmed_at = time.monotonic()
        # The initial snapshot owns the baseline; later changes have their
        # own receipt clock rather than borrowing a runtime sequence. A
        # snapshot that went out WITHOUT confirmed attention (the store was
        # contended past ``ATTENTION_SNAPSHOT_WAIT_S``) did not own one, so
        # the read that lands afterwards must publish its confirmation even if
        # ``self.attention`` already held the same value from an earlier poll.
        stale, self.attention_served_stale = self.attention_served_stale, False
        previous = self.attention
        if changed or stale:
            self.attention = state
        if from_refresh:
            self._attention_applied_seq += 1
        if (changed or stale) and (previous or stale):
            # The frame carries the attach projection; ``self.attention`` and
            # the notification edge below keep the full store state (R3-2).
            self.publish("attention", attach_frame_attention(state))
            if changed:
                # THE NOTIFICATION EDGE, published AFTER the attention frame so
                # a reader that toasts already holds the receipt state that
                # explains the toast. The same `previous` baseline rule governs
                # both: a bridge's FIRST read is the session's history, not
                # news, and opening a conversation must not announce the
                # completion it ended on last week.
                await self._maybe_publish_notification(previous, state)
        return state

    async def _read_attention(self) -> dict[str, Any]:
        """This conversation's completion receipts, from whichever device owns it.

        A PEER'S RECEIPTS COME OFF THE WIRE, and the reason is not symmetry: the
        local store is keyed ``session/<id>`` on THIS disk, so for a conversation
        another device holds it is empty by construction -- and publishing that
        empty read as the session's attention claims "nothing unseen here" about a
        completion that arrived on the peer, which is exactly the claim the push
        path is built on. The owner's own state travels in the frontend sync
        (``FrontendSessionState.attention``), so that is what this bridge reports.
        Nothing is written to a receipt store here either: ``/seen`` answers a
        peer's id with the ordinary 404, because acknowledging a peer's completion
        on this device would clear a mark the peer still holds.
        """
        if self.remote_row is not None:
            remote = self.remote
            if remote is None:
                return {}
            # The canonical object, not ``frontend_state`` (a clone of the whole
            # roster, on the loop, once per attention poll): see
            # ``_canonical_state``. Deep-copied because the caller owns the result.
            return copy.deepcopy(dict(getattr(self._canonical_state(), "attention", {}) or {}))
        return await run_background(
            self._executors,
            AttentionStore(self.root / "attention.db").state,
            f"session/{self.session_id}",
        )

    async def _maybe_publish_notification(
        self, previous: dict[str, Any], state: dict[str, Any]
    ) -> None:
        """Turn a newly published, unseen completion into one notification frame.

        THE AUTHORITY IS THE ATTENTION PUBLICATION, not any engine event. A
        `completions` row exists only because ``Session._publish_attention_
        outcome`` decided the turn produced a notifiable outcome — in the
        process that owns the job manager, using the same delegated-children
        check the TUI uses (``job.type == "task" and job.status == "running"``).
        A delegating parent's premature ``agent_end`` writes an ``eligible:
        False`` marker and publishes nothing, so there is simply no row for the
        bridge to see, and each settled child re-enters as a fresh turn whose
        own completion publishes normally.

        That is why this method asks no questions about jobs, ``agent_end`` or
        ``turn_end``: reconstructing the decision here would mean making it
        again in a process with less information, which is how a frontend ends
        up disagreeing with the TUI about whether a turn finished. The bridge
        OBSERVES the decision; it does not judge it.

        NO CLAIM IS TAKEN HERE. ``claim_delivery`` is claim-then-deliver, and
        the claimant must be the deliverer — between this frame and an OS
        banner lie an SSE socket, the Electron main process, a support check
        and a focus gate. A claim taken here that the renderer then suppresses
        would mark the completion delivered while nobody was told, for good. A
        frame is an OFFER; the renderer claims through ``POST /notified``
        immediately before it shows the banner.

        NO OFFER IS MADE FROM A SILENCED PROCESS EITHER, and the swap is
        deliberate: a frame nobody may raise is worth neither the compose nor
        the round trip, and the renderer's own banner is what the operator
        complains about. Same two questions as the machine-wide feed (see
        ``desktop_feed._emit_notifications``): the process switch settles
        whether THIS backend may notify, the per-session read settles whether
        the conversation was ever run on the mock — the case here being a
        session a rig left in a store this backend serves.

        THE IDENTITY TEST IS ASKED HERE TOO, for the reason it is asked on the
        feed: this frame becomes a banner under the ATTACHED APP's identity, so
        a backend running under a redirected ``HOME`` must not extend the offer
        at all (``desktop_belongs_to_this_process``).

        §14's origin-aware flag is read the same way and from the same read:
        the SESSION computed it once per run and the row carries it
        (``state["notify"]``), so a quiet wake/monitor completion is offered to
        nobody without this method knowing what a wake is. The ``.get``
        default keeps an older runtime's rows — and an older remote state —
        exactly as loud as they were.

        Guarded end to end: a notification is chrome, and this runs inside the
        1 s attention poll whose loop already treats a store error as costing
        one tick rather than the feature.
        """
        from local_operator.tui.notify import (
            desktop_belongs_to_this_process,
            notifications_enabled,
        )

        if not notifications_enabled():
            return
        if not desktop_belongs_to_this_process():
            return
        token = state.get("completion_token")
        if (
            not token
            or token == previous.get("completion_token")
            or not state.get("unseen")
            or state.get("kind") not in BRIDGE_NOTIFIABLE_KINDS
            or not state.get("notify", True)
        ):
            return
        # Keep child attention/approval frames on its own stream, but don't
        # offer a banner that opens a canvas-only fork as a sidebar session.
        from local_operator.session.side_conversations import is_side

        if self.remote_row is None and await run_background(
            self._executors, is_side, self.root / "sessions" / self.session_id
        ):
            return
        # OFF THE LOOP, like every neighbouring store read in this method's poll
        # loop: the journal walk is 57-745 ms on this operator's largest
        # sessions (`session_uses_test_hosting`'s docstring carries the
        # measurements), and it is memoised on `(mtime_ns, size)` so only a miss
        # pays it.
        if await run_background(
            self._executors, session_uses_test_hosting, self.root / "sessions" / self.session_id
        ):
            return
        try:
            # The payload builder calls the PUBLIC composer
            # (`notifications.compose`), which is the seam T-B13 patches, so a
            # composer that raises is caught here and costs the BANNER — never
            # the attention frame published above, which is the sync this bridge
            # exists for.
            from local_operator.notifications import notification_payload

            # The LIVE name wins over the sidecar: a rename reaches frontend
            # state before it reaches `title.json`, and `compose` falls back to
            # the stored title on its own when this is empty (a cold bridge has
            # no runtime to ask).
            remote = self.remote
            session_name = ""
            if remote is not None:
                session_name = getattr(self._canonical_state(), "conversation_title", "") or ""
            # `compose` reads up to 128 KiB for the title and 64 KB for the
            # preview, and `refresh_attention` runs on the event loop. Off-loop
            # for the same reason the store read above is.
            #
            # THE PAYLOAD IS BUILT BY THE SHARED BUILDER, not inline. The feed
            # ships the same payload for the same completion and the desktop
            # collapses the pair on `dedupe_key`; two dict literals would be one
            # field away from two banners for one turn. The bridge takes the
            # default `focus_policy` (`when_unfocused`) because this stream
            # exists only while an app is DISPLAYING the session — the card is
            # on screen already, so a banner on top of it is the interruption
            # the policy exists to prevent. The feed derives `always` instead:
            # its frames are about sessions nobody is looking at.
            payload = await run_background(
                self._executors,
                notification_payload,
                state["kind"],
                session_dir=self.root / "sessions" / self.session_id,
                token=token,
                session_id=self.session_id,
                session_name=session_name,
            )
            self.publish("notification", payload, replay=False)
        except Exception:  # noqa: BLE001 — chrome must not cost the attention poll
            logger.debug("notification compose failed for %s", self.session_id, exc_info=True)

    async def _poll_attention(self) -> None:
        coordinator = self._attention_coordinator
        if coordinator is not None and self.remote_row is None:
            await self._poll_attention_coordinated(coordinator)
            if self.remote_row is None:
                return
        await self._poll_attention_standalone()

    async def _poll_attention_coordinated(self, coordinator: AttentionCoordinator) -> None:
        """Zero-I/O local attention waiter driven by the pool's shared coordinator.

        Keeps ``bridge.attention_task`` and ``bridge.attention_poll_key`` intact
        while delegating all SQLite reads to the pool's single 1 Hz coordinator.
        """
        sub = coordinator.register(self.session_id)
        failing = 0
        try:
            while True:
                if self.remote_row is not None:
                    # Bridge switched to a peer conversation dynamically; drop the
                    # local SQLite registration and fall through to the remote path.
                    return
                try:
                    await asyncio.wait_for(sub.event.wait(), timeout=1.0)
                except TimeoutError:
                    if self.remote_row is not None:
                        return
                    # Pure in-memory check for ``supported`` flips (runtime attaching
                    # or going cold) while ``attention.db`` stays quiet.
                    remote = self.remote
                    supported = bool(
                        remote is not None
                        and (remote.is_cold or getattr(remote, "supports_completion_ack", False))
                    )
                    if (
                        self.attention_poll_key is not None
                        and self.attention_poll_key[1] != supported
                        and self.attention
                    ):
                        try:
                            await self._apply_attention_state(dict(self.attention))
                            self.attention_poll_key = (self.attention_poll_key[0], supported)
                        except Exception as error:
                            failing += 1
                            self.attention_poll_key = None
                            if failing == 1:
                                logger.warning(
                                    "attention poll failed for %s (further failures quiet "
                                    "until it recovers): %s",
                                    self.session_id,
                                    error,
                                )
                    continue
                sub.event.clear()
                if self.remote_row is not None:
                    return
                try:
                    if sub.error is not None:
                        raise sub.error
                    remote = self.remote
                    supported = bool(
                        remote is not None
                        and (remote.is_cold or getattr(remote, "supports_completion_ack", False))
                    )
                    key = sub.revision
                    if (key, supported) != self.attention_poll_key:
                        if sub.state is not None:
                            await self._apply_attention_state(
                                copy.deepcopy(sub.state), confirmed=True
                            )
                        else:
                            await self._shared_attention_refresh()
                        self.attention_poll_key = (key, supported)
                    if failing:
                        logger.info(
                            "attention poll recovered for %s after %d failure(s)",
                            self.session_id,
                            failing,
                        )
                        failing = 0
                except Exception as error:
                    failing += 1
                    self.attention_poll_key = None
                    if failing == 1:
                        logger.warning(
                            "attention poll failed for %s (further failures quiet "
                            "until it recovers): %s",
                            self.session_id,
                            error,
                        )
        finally:
            coordinator.unregister(sub)

    async def _poll_attention_standalone(self) -> None:
        # Read-only polling is shared by every subscriber of this bridge and
        # independent of watch leases. It also works while no runtime is running.
        #
        # The body is guarded because this store has other writers: a `database
        # is locked` that outlives its 2 s timeout is routine contention, and
        # letting it end the loop stopped cross-process read sync for the life
        # of the bridge -- the phone and the TUI would clear an unread
        # completion while the desktop kept showing it, silently and forever.
        # A transient store error must cost one poll, not the feature. Matches
        # the suppression `_expire_watches` already uses for the same reason.
        store = AttentionStore(self.root / "attention.db")
        failing = 0
        while True:
            try:
                # `revision()` exists for exactly this loop and is far cheaper
                # than the full per-conversation read; the steady state is a
                # store nothing has written since the last tick.
                #
                # The runtime's own state is part of the key because `supported`
                # is derived from it, not from the store: a runtime starting or
                # going cold changes that answer while the store is untouched,
                # so gating on the revision alone would pin `supported` to
                # whatever happened to be true when the bridge attached.
                remote = self.remote
                supported = bool(
                    remote is not None
                    and (remote.is_cold or getattr(remote, "supports_completion_ack", False))
                )
                key: Any
                if self.remote_row is not None:
                    # A PEER'S KEY IS THE STATE ITSELF, not this device's store
                    # revision. The revision is a cheap change-token for a CONTENDED
                    # SQLite sidecar (whose read can spend 10.8 s of retries), and for
                    # a remote bridge the read is a dict already in memory -- keying
                    # on the revision would pay a store read every second to learn
                    # nothing about the peer.
                    key = json.dumps(await self._read_attention(), sort_keys=True, default=str)
                else:
                    key = await run_background(self._executors, store.revision)
                if (key, supported) != self.attention_poll_key:
                    await self._shared_attention_refresh()
                    self.attention_poll_key = (key, supported)
                else:
                    # The store still answers the revision (or, for a peer, the
                    # state) this bridge's ``attention`` was read at: that poll
                    # IS a confirmation, and keeps the value fresh for the
                    # snapshot's open path (``_attention_fresh``).
                    self._attention_confirmed_at = time.monotonic()
                if failing:
                    logger.info(
                        "attention poll recovered for %s after %d failure(s)",
                        self.session_id,
                        failing,
                    )
                    failing = 0
            except Exception as error:
                # Log the TRANSITION, not the tick. A transient error costs one
                # line, but a persistent one (corrupt schema, permissions, full
                # disk) would otherwise write ~3,600 identical warnings an hour
                # per bridge, across up to BRIDGE_COUNT bridges, burying
                # whatever else the operator needs to read. Recovery is logged
                # too, so the pair brackets the outage rather than leaving a
                # single warning of unknown duration.
                failing += 1
                # FORGET THE COMPARISON KEY, KEEP THE VISIBLE ATTENTION. A caught
                # failure means the store may have been unreadable, dropped or
                # recreated while we were blind, and `revision()` is a counter
                # DERIVED FROM THE ROWS: a rebuilt store that publishes one
                # completion reads `(1, 0, 0)` -- exactly what the cached key
                # holds for the OLD store -- so the equality check would call the
                # new body "unchanged" and keep showing the old completion until
                # some later mutation moved the counters. Clearing the key makes
                # the first SUCCESSFUL read after an error refresh once.
                # `self.attention` is deliberately untouched, so a flapping store
                # never blanks an unread mark. Only the failure path clears it:
                # an unchanged revision with no error still costs nothing. A
                # store-generation id in `revision()` would ALSO detect a
                # replacement that never raised, but it was rejected as the wider
                # change (it grows the cross-process token every caller compares).
                # Known limit: a replacement with no failed poll between is not
                # covered by this invalidate-on-failure fix.
                self.attention_poll_key = None
                if failing == 1:
                    logger.warning(
                        "attention poll failed for %s (further failures quiet "
                        "until it recovers): %s",
                        self.session_id,
                        error,
                    )
            await asyncio.sleep(1)

    def state(self) -> dict[str, Any]:
        return _wire_state_of(self._capture_wire_state())

    def _canonical_state(self) -> Any:
        """The facade's current state for reading a FEW FIELDS, without the clone.

        ``AttachedSession.frontend_state`` deep-copies every job and usage row
        so a caller can keep and mutate it; a reader of one immutable field
        (a cursor, a title) or one it copies itself (attention) pays that for
        nothing, on the serving loop. The canonical object is never mutated in
        place (``FrontendStateStore.state_reference``), so reading a field off
        it is safe; a caller that needs a mutable sub-object must copy it.
        A remote without the accessor (test doubles) answers as before.
        """
        remote = facade_of(self)
        reader: Any = getattr(remote, "frontend_state_reference", None)
        if reader is not None:
            return reader()[1]
        return remote.frontend_state

    def _capture_wire_state(self, *, arriving: bool = False) -> _WireCapture:
        """What ``state()`` serializes, read now, without the clone or the dump.

        ``arriving`` is a viewer that does not hold this state yet: it is given
        the unattached state while the facade's own is only retained
        (:meth:`_view_is_retained`).

        O(attention) on the caller's thread: the canonical state is taken by
        REFERENCE (``AttachedSession.frontend_state_reference``), so a caller on
        the serving loop can read it in the same synchronous step as the bridge's
        sequence watermark and leave the work proportional to the session to
        :func:`_wire_state_of` on a worker.
        """
        remote = facade_of(self)
        reader: Any = getattr(remote, "frontend_state_reference", None)
        if arriving and self._view_is_retained():
            reference = self._unattached_state
        elif reader is not None:
            _store, reference = reader()
        else:
            # A remote with no store accessor (test doubles) already hands out a
            # caller-owned clone; serialize that as before.
            reference = remote.frontend_state
        # A PEER'S ATTENTION IS THE OWNER'S, NOT THIS DEVICE'S LAST READ. The
        # override below publishes the RECEIPT state, and for a remote conversation
        # the author of that state is the peer's runtime: this bridge's own
        # ``attention`` copy is only ever the wire's value echoed back (see
        # ``_read_attention``), so reading it through would be a copy of a copy --
        # one sync behind at the exact moment a completion moves it, which is the
        # moment the renderer paints its unread mark.
        #
        # Deep-copied either way: the worker serializes it later, and the
        # bridge's own ``attention`` is replaced by receipt reads on the loop.
        # A local read is raw ``AttentionStore.state`` and ``model_copy`` at the
        # snapshot build skips the model validator, so the attach projection is
        # applied here (R3-2); a peer's copy is already projected by its store.
        attention = attach_frame_attention(
            copy.deepcopy(
                dict(getattr(reference, "attention", {}) or {})
                if self.remote_row is not None
                else self.attention
            )
        )
        return _WireCapture(reference=reference, attention=attention)

    async def _wire_state_off_loop(
        self, capture: _WireCapture, *, timing: OpenFrameTiming | None = None
    ) -> dict[str, Any]:
        """:func:`_wire_state_of` on the snapshot pool, coalesced per state.

        Opens that captured the SAME canonical object and the same attention
        share one build (a reconnect storm or several windows on one huge
        session would otherwise each pay the whole clone and dump); each gets
        its own top two levels (:func:`_own_wire_state`). Shielded, so one
        viewer disconnecting mid-build cannot cancel the build another viewer
        is waiting on.

        ABANDONED BUILDS ARE WITHDRAWN (review round 1, R1-m1). Each build
        counts its waiters; when the LAST one leaves (the viewer disconnected or
        the open was cancelled) a build still QUEUED on the pool is cancelled,
        because nobody will read it and a busy session installs a new state on
        almost every event, so successive opens rarely coalesce -- in a
        reconnect storm a live viewer's open otherwise waited behind several
        abandoned multi-second builds (repro: 6 cancelled opens left 4 queued).
        A build already RUNNING is let finish: a pool thread cannot be
        interrupted, and the entry stays coalescable for the next open of the
        same state meanwhile.
        """
        inflight = self._wire_inflight
        if (
            inflight is not None
            and not inflight.future.done()
            # A withdrawn build settles its loop-side wrapper one callback
            # later; joining it in that window would hand this open a
            # CancelledError it never asked for.
            and not inflight.work.cancelled()
            and inflight.capture.reference is capture.reference
            and inflight.capture.attention == capture.attention
        ):
            entry = inflight
            future = entry.future
        else:
            submitted_at = time.monotonic()
            queue_wait: list[float] = []

            def build() -> dict[str, Any]:
                # Recorded where the wait actually ends: on the worker thread
                # when it picks the submitted build up, not on the loop.
                queue_wait.append(time.monotonic() - submitted_at)
                return _wire_state_of(capture)

            work = _snapshot_pool().submit(build)
            future = asyncio.wrap_future(work)
            entry = _WireBuild(capture=capture, work=work, future=future, queue_wait=queue_wait)
            self._wire_inflight = entry

            def settled(done: asyncio.Future[dict[str, Any]]) -> None:
                # Drop the entry so a finished build does not pin a large state
                # object (and its payload) on the bridge until the next open.
                if self._wire_inflight is entry:
                    self._wire_inflight = None
                # A build nobody awaits any more must not log "exception never
                # retrieved".
                if not done.cancelled():
                    done.exception()

            future.add_done_callback(settled)
        entry.waiters += 1
        try:
            built = await asyncio.shield(future)
        finally:
            entry.waiters -= 1
            if entry.waiters == 0 and not future.done():
                # ``Future.cancel`` on the pool's own future succeeds only while
                # the item is still queued; ``wrap_future`` then cancels
                # ``future`` and ``settled`` drops the entry. A running build
                # refuses and finishes normally.
                entry.work.cancel()
        if timing is not None and entry.queue_wait:
            timing.pool_queue_s = entry.queue_wait[0]
        return _own_wire_state(built)

    def _cold_verdict(self) -> bool:
        """Whether this bridge's facade is COLD, read now, with no I/O.

        ONE spelling of the override's own gate, asked twice: before the index
        read (so a warm owner pays nothing) and again immediately before the rows
        are applied (so a facade that resynced during the await cannot have index
        rows laid over its live fold — review round 1, m1). Three local reads, no
        round trip, which is what makes the second ask free.

        ``remote is None`` is "no facade yet", not cold: there is nothing to
        override and ``state()`` would raise.
        """
        remote = self.remote
        return remote is not None and self.remote_row is None and remote.is_cold

    async def _cold_ask_rows(self) -> tuple[list[dict[str, Any]] | None, int] | None:
        """This conversation's ask rows from the DERIVED INDEX, or ``None``.

        ``None`` means "do not override": a live owner's own frame is
        authoritative (it carries the drafts the index deliberately does not), and
        a PEER's rows are the peer's to serve. The gate is :meth:`_cold_verdict`,
        re-asked by the caller before it applies — so a frame can neither claim to
        be cold while serving a live owner's stale rows, nor serve index rows over
        a facade that warmed up while this read was in flight.

        A cold facade that ATTACHED and is mid-resync (``is_cold`` while its
        owner still answers) also lands here. That is not a regression: the
        runtime writes this index on every ask change (``AskQueue._refresh``), so
        the rows are the same ones its next frame will carry.

        Off the loop: one small file read per cold snapshot, on the route that
        already reads a journal page off it.

        AN INDEX WITH NO ENTRY IS NOT AN EMPTY QUEUE (QA round 1, Q1): the caller
        leaves the facade's own values alone, because absence of the file means
        "this conversation has no queued-ask entry" — including the case QA named,
        where the TTL sweep has removed an entry whose rows are all terminal and
        past the horizon while a retained fold still carries them.
        """
        if not self._cold_verdict():
            return None
        from local_operator.asks import store
        from local_operator.asks.visibility import lapsed_visible_ms

        root = self.root
        try:
            entry = await open_io.offload(store.read_entry, root, self.session_id)
            if entry is None:
                return None
            # The same window the aggregate route applies (``asks.lapsed_visible_for``,
            # decision D8), polled on the loop with its listener fan-out.
            window = lapsed_visible_ms(root, poll_now=True)
            rows = await open_io.offload(
                store.session_asks,
                root,
                self.session_id,
                lapsed_visible_ms=window,
                conversation_only=True,
            )
        except Exception:  # noqa: BLE001 — a read of derived data never fails a paint
            logger.debug("cold ask rows unavailable for %s", self.session_id, exc_info=True)
            return None
        # ``None`` rows beside a count is the wire's LIVE-BUT-EMPTY shape: the
        # tally is the capability signal, and this conversation plainly has the
        # engine (its index entry exists) while showing nothing.
        return (rows or None), sum(1 for row in rows if store.is_outstanding(row.get("status")))

    def _attention_fresh(self) -> bool:
        """Whether ``self.attention`` answers a snapshot without another read.

        THE VALUE IN HAND MAY ALREADY BE THE ANSWER. ``self.attention`` is
        read from the store by this bridge's own refresh and by the shared
        coordinator's ``state_many`` push; ``_attention_confirmed_at`` is the
        time a read landed, and the coordinator confirms every subscribed
        session's state on each successful tick (``confirmed_at`` -- a write to
        some other conversation moves the revision but not this session's
        state, and a changed tick's ``state_many`` re-reads all of them).
        While a confirmation is within ``ATTENTION_SNAPSHOT_FRESH_S`` the
        snapshot serves the value it holds instead of starting a fresh SQLite
        read inside the ``ATTENTION_SNAPSHOT_WAIT_S`` window: under load that
        read is regularly not dispatched before the window closes, so the
        frame would go out stale (``attention_served_stale``) and the refresh
        would publish an ``attention`` frame after it for a value the bridge
        already had. A store write the poll has not seen yet moves the revision
        on its next tick, fails this check, and still publishes its
        ``attention`` frame through the ordinary changed path.

        A bridge the coordinator does not poll (a peer's conversation, whose
        read is its own in-memory state) is answered by the confirmation the
        standalone poll stamps when the remote state it re-read equals the one
        applied.
        """
        state = self.attention
        if not state:
            return False
        # A capability answer that moved since the stored state was applied (a
        # runtime attached or went cold) is not something a cached value can
        # carry: let the read re-apply it.
        remote = self.remote
        supported_now = bool(
            remote is not None
            and (remote.is_cold or getattr(remote, "supports_completion_ack", False))
        )
        if bool(state.get("supported")) != supported_now:
            return False
        confirmed_at = self._attention_confirmed_at
        coordinator = self._attention_coordinator
        if coordinator is not None:
            # ``supported`` is this bridge's attach projection; what the
            # coordinator confirmed is the store state it read.
            store_state = {k: v for k, v in state.items() if k != "supported"}
            confirmed_at = max(confirmed_at, coordinator.confirmed_at(self.session_id, store_state))
        return (time.monotonic() - confirmed_at) <= ATTENTION_SNAPSHOT_FRESH_S

    def _shared_attention_refresh(self) -> asyncio.Task[dict[str, Any]]:
        """The one in-flight attention read, started if none is running.

        Shared by the snapshot and the poll loop so a contended store is asked
        once per bridge rather than once per caller — each read can spend the
        store's whole retry window (``_BUSY_TIMEOUT_MS`` x 2 attempts, 10.8 s
        measured worst case) and N readers stacking N of them is what turns a
        busy sidecar into a slow machine. The task's own failure is retrieved
        here so a snapshot that stopped waiting does not leave it unobserved.
        """
        running = self.attention_refresh
        if running is not None and not running.done():
            return running
        task = asyncio.create_task(self.refresh_attention())
        task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        self.attention_refresh = task
        return task

    async def snapshot(
        self,
        *,
        entry_times: bool = False,
        open_frame: bool = False,
        condensed: bool = False,
        display_mode: Literal["by-turn", "by-response"] = "by-turn",
        hide_cross_session: bool = False,
        journal_order: bool = False,
        order_ids: list[str] | None = None,
        peer_journal_source: bool = False,
        supplements: bool = False,
        diff_bindings: bool = False,
        on_capture: Callable[[int], None] | None = None,
        inline_ui: bool = False,
        inline_ui_provider_login: bool = False,
        inline_ui_image_grid: bool = False,
        trace_open_id: str | None = None,
        open_timing: OpenFrameTiming | None = None,
    ) -> dict[str, Any]:
        """The authoritative snapshot frame.

        ``on_capture`` is called with the frame's ``seq`` the instant the state
        and watermark are captured, BEFORE the off-loop build (see the capture
        comment below); ``events`` uses it to stop evicting a pre-open queue.

        PARALLEL OFF-LOOP READS BEFORE ATOMIC CAPTURE. Attention refresh,
        history page read, cold-ask index read, and stored title fallback are
        independent read-only off-loop operations. Running them concurrently via
        ``asyncio.gather`` eliminates their serial latency sum before the
        synchronous, zero-await ``_capture_wire_state()`` + ``(sequence, epoch)``
        + ``on_capture(seq)`` watermark step.
        """
        started = time.monotonic()
        trace_fields = {} if trace_open_id is None else {"open_id": trace_open_id}
        remote = self.remote

        async def wire_state(capture_obj: _WireCapture) -> dict[str, Any]:
            # Keep the one-argument call shape when no open timing rides along
            # (other snapshot callers and existing test doubles).
            if open_timing is None:
                return await self._wire_state_off_loop(capture_obj)
            return await self._wire_state_off_loop(capture_obj, timing=open_timing)

        # Whether anything below may have come from a peer's live stream, and so
        # has to be read again if that stream ends before this frame is built.
        from_stream = False

        def note_stream() -> None:
            nonlocal from_stream
            from_stream |= self.remote_row is not None and not self._view_is_retained()

        note_stream()
        cursor = self._canonical_state().history_cursor if remote is not None else None
        want_history = bool(
            journal_order
            or cursor
            or (remote is not None and (remote.is_cold or self.remote_row is not None))
        )
        opening_cut = (
            _OpeningHistoryCut()
            if want_history and self.remote_row is None and (open_frame or condensed)
            else None
        )

        attention_applied_before = self._attention_applied_seq
        attention_timed_out = False

        async def _wait_attention() -> float:
            nonlocal attention_timed_out
            if self._attention_fresh():
                # Confirmed already: there is no read to wait for, so the
                # snapshot answers from the value in hand at once.
                return (time.monotonic() - started) * 1000
            refresh = self._shared_attention_refresh()
            try:
                await asyncio.wait_for(asyncio.shield(refresh), timeout=ATTENTION_SNAPSHOT_WAIT_S)
            except TimeoutError:
                attention_timed_out = True
            except (sqlite3.Error, OSError):
                pass
            return (time.monotonic() - started) * 1000

        pre_read_cold_stat: tuple[int | None, int] | None = None

        async def _read_history() -> tuple[dict[str, Any], float | None]:
            nonlocal pre_read_cold_stat
            if not want_history:
                empty = {"entries": [], "has_more": False, "cursor_missing": False}
                return {**empty, **await self._fork_metadata()}, None
            if (
                opening_cut is None
                and self.remote_row is None
                and remote is not None
                and getattr(remote, "is_cold", False)
            ):
                observed = await open_io.offload(
                    compression.observe_transcript_source,
                    self.root / "sessions" / self.session_id,
                    plain_only=True,
                )
                if observed is None:
                    pre_read_cold_stat = (None, 0)
                else:
                    pre_read_cold_stat = (observed[1].st_ino, observed[1].st_size)
            page = await self.history(
                limit=None,
                entry_times=entry_times,
                open_frame=open_frame,
                condensed=condensed,
                display_mode=display_mode,
                hide_cross_session=hide_cross_session,
                snapshot_budget=True,
                **({"journal_order": True, "order_ids": order_ids} if journal_order else {}),
                peer_journal_source=peer_journal_source,
                **supplement_read_options(supplements),
                **cast("DiffBindingReadOptions", {"diff_bindings": True} if diff_bindings else {}),
                deadline=started + OPEN_FRAME_SNAPSHOT_BUDGET_S,
                _opening_cut=opening_cut,
                open_timing=open_timing,
                **inline_ui_opt_in(inline_ui),
                **inline_ui_provider_login_opt_in(inline_ui_provider_login),
                **inline_ui_image_grid_opt_in(inline_ui_image_grid),
            )
            # A stream that came up since the start is what this page was read off,
            # and it can end again before the reads beside this one have finished.
            note_stream()
            return page, (time.monotonic() - started) * 1000

        async def _wait_open_attach() -> float:
            # THE FIRST-FRAME GRACE, JOINED HERE TO OVERLAP THE READS BELOW.
            # ``acquire`` starts the bounded read-attach wait as a task for an
            # ``/events`` open (``_await_open_attach_gate``) and this gather
            # joins it beside the history/attention/cold-ask/title reads, so
            # the grace no longer runs serially before them. The snapshot is
            # captured only after the gate finishes, so an attach that lands
            # inside the grace is still in this frame exactly as before; a
            # gate already finished has popped itself and needs no wait.
            gate = self._open_attach_gates.get(open_timing) if open_timing is not None else None
            if gate is not None:
                # Shielded: a cancelled snapshot (client gone) must not cancel
                # the bridge's gate, whose settle bookkeeping runs regardless.
                await asyncio.shield(gate)
            return (time.monotonic() - started) * 1000

        with open_io.use_worker(self._open_worker):
            _, attention_ms, (history, history_ms), cold_asks, stored_title = await asyncio.gather(
                _wait_open_attach(),
                _wait_attention(),
                _read_history(),
                self._cold_ask_rows(),
                self._stored_title_fallback(),
            )
        # Emit stage marks in canonical order after parallel gather completes:
        # each coroutine records its own elapsed ms from ``started`` while running
        # concurrently, and emitting here keeps open_trace stage order deterministic
        # regardless of which off-loop read finished first.
        if open_timing is not None:
            open_timing.attention_s = attention_ms / 1000.0
            if history_ms is not None:
                open_timing.history_s = history_ms / 1000.0
        if open_trace.enabled():
            open_trace.mark(
                "a.snap.attention",
                attention_ms,
                session=self.session_id,
                **trace_fields,
            )
            if history_ms is not None:
                open_trace.mark(
                    "a.snap.history",
                    history_ms,
                    session=self.session_id,
                    **trace_fields,
                )
        # ATOMIC WATERMARK CAPTURE: zero awaits between stale-flag decision,
        # state capture, cold verdict, (sequence, epoch) read, and
        # ``on_capture(seq)``. Only mark attention stale if the shielded
        # refresh STILL has not applied by capture time; marking it early inside
        # ``_wait_attention`` races with ``_read_history`` and lets a refresh
        # that completes during the same gather publish a redundant ``attention``
        # frame (bumping ``self.sequence``) before this snapshot even captures.
        if attention_timed_out and self._attention_applied_seq == attention_applied_before:
            self.attention_served_stale = True
        capture = self._capture_wire_state(arriving=True)
        # THE VERDICT IS ASKED AGAIN HERE, not carried over (review round 1, m1).
        # The read above yields the loop twice, and a facade can finish a resync
        # in that window; applying rows judged "cold" a moment ago would then lay
        # index rows OVER a live owner's own fold — and a delta at or below this
        # frame's watermark would be dropped as superseded while the frame carried
        # the older rows. The verdict is three local reads, so it is cheap to ask
        # again, and it is asked AT THE CAPTURE, with the cold fields, so the
        # verdict describes the captured state rather than whatever the facade
        # became while the build ran off the loop.
        apply_cold_asks = cold_asks is not None and self._cold_verdict()
        cold_fields = self._cold_fields()
        note_stream()
        seq, epoch = self.sequence, self.epoch
        if on_capture is not None:
            on_capture(seq)
        # The watermark can supersede events committed after the history read.
        # Verify AFTER the atomic capture and in parallel with wire assembly:
        # a later mutation may conservatively cost a repair, but a metadata
        # stall must never block this loop or move the captured seq/epoch.
        if opening_cut is not None and opening_cut.attempted and self.remote_row is None:
            probe = opening_cut.start(self.root / "sessions" / self.session_id, self._executors)
            try:
                state = await wire_state(capture)
            except BaseException:
                probe.cancel()  # Nobody will read the verdict; don't leak the task.
                raise
            # A failed cut invalidates rows, not the conversation's origin.
            missing: dict[str, Any] = {"entries": [], "has_more": False, "cursor_missing": True}
            if "forked_at" in history:
                missing["forked_at"] = history["forked_at"]
            if await opening_cut.settle(probe):
                opening_cut.appended_size = None
                history = missing
            elif opening_cut.appended_size is not None and opening_cut.signature is not None:
                # Same-inode append-only growth during snapshot assembly: splice
                # only when bounded (<= COLD_GAP_MAX_BYTES), clean line boundary,
                # non-structural, and projected through the exact negotiated
                # stripping/clipping/visibility rules; otherwise fail closed so
                # no row is ever dropped or leaked across capability gates.
                prev_ino, prev_size, _prev_mtime = opening_cut.signature
                session_dir = self.root / "sessions" / self.session_id
                appended = await self._open_worker(
                    read_appended_entries_since,
                    session_dir,
                    expected_ino=prev_ino,
                    offset=prev_size,
                    max_bytes=COLD_GAP_MAX_BYTES,
                )
                if appended is None:
                    opening_cut.appended_size = None
                    history = missing
                else:
                    new_entries, _ino, new_offset = appended
                    spliced = self._splice_appended_snapshot_entries(
                        history,
                        new_entries,
                        open_frame=open_frame,
                        condensed=condensed,
                        hide_cross_session=hide_cross_session,
                        supplements=supplements,
                        diff_bindings=diff_bindings,
                        inline_ui=inline_ui,
                        inline_ui_provider_login=inline_ui_provider_login,
                        inline_ui_image_grid=inline_ui_image_grid,
                    )
                    if spliced is None:
                        opening_cut.appended_size = None
                        history = missing
                    else:
                        opening_cut.appended_size = new_offset
                        history = spliced
        else:
            state = await wire_state(capture)
            # THE STREAM ENDED WHILE THIS WAS BEING READ. Every await above is a
            # place that can happen, so the one check is here, after the last of
            # them: a page or a state taken while it was live is not handed to a
            # viewer arriving after it ended.
            while from_stream and not self._may_serve(remote):
                history, _ = await _read_history()
                remote = self.remote
                capture = self._capture_wire_state(arriving=True)
                from_stream = not self._view_is_retained()
                cold_fields = self._cold_fields()
                seq, epoch = self.sequence, self.epoch
                if on_capture is not None:
                    on_capture(seq)
                state = await wire_state(capture)
        if (
            cold_fields.get("cold")
            and self.remote_row is None
            and not history.get("cursor_missing")
        ):
            entries_for_cut = history.get("entries")
            entry_seq = entries_for_cut if isinstance(entries_for_cut, list) else ()
            if opening_cut is not None and opening_cut.attempted:
                if opening_cut.absent:
                    self._record_cold_snapshot_cut(ino=None, offset=0, entries=entry_seq)
                elif opening_cut.source_is_plain and opening_cut.signature is not None:
                    cut_offset = (
                        opening_cut.appended_size
                        if opening_cut.appended_size is not None
                        else opening_cut.signature[1]
                    )
                    self._record_cold_snapshot_cut(
                        ino=opening_cut.signature[0], offset=cut_offset, entries=entry_seq
                    )
            elif pre_read_cold_stat is not None:
                self._record_cold_snapshot_cut(
                    ino=pre_read_cold_stat[0], offset=pre_read_cold_stat[1], entries=entry_seq
                )
        if apply_cold_asks and cold_asks is not None:
            rows, open_count = cold_asks
            snapshot = state.get("snapshot")
            if isinstance(snapshot, dict):
                if rows is None:
                    snapshot.pop("asks", None)
                else:
                    snapshot["asks"] = rows
                # ``asks_open`` counts OUTSTANDING rows over the WHOLE list, taken
                # before the bound — the live path's own rule (a capped frame
                # states the real tally, not the prefix's).
                snapshot["asks_open"] = open_count
                # THE WIRE'S OWN BOUND, on THESE rows (review m2). This override
                # runs after ``sync_wire_payload`` bounded the FACADE's list, so
                # without it a cold frame could ship every fat index row past the
                # budget while ``asks_truncated`` still described the facade's
                # list — the "bound on one route only" leak that file records
                # twice. The flag is cleared first so it can only ever describe
                # the rows this frame carries.
                snapshot.pop("asks_truncated", None)
                bound_ask_snapshot_in_place(snapshot)
        # THE LIVE TITLE WINS; THE STORED ONE FILLS A BLANK (UI #2099 Q1C-F1).
        # Applied to the BUILT frame, not the canonical state: the canonical
        # object is never mutated (``FrontendStateStore.state_reference``), and
        # a blank there is the runtime's honest "I have no name", which only
        # this frame needs to paper over. Re-checked against the captured
        # state because a rename may have landed between the read and the
        # capture -- the live name is the newer one (it reaches frontend state
        # before ``title.json``).
        if stored_title:
            snapshot = state.get("snapshot")
            if isinstance(snapshot, dict) and not snapshot.get("conversation_title"):
                snapshot["conversation_title"] = stored_title
        if open_timing is not None or open_trace.enabled():
            snap_elapsed_s = time.monotonic() - started
            if open_timing is not None:
                open_timing.snap_total_s = snap_elapsed_s
            if open_trace.enabled():
                open_trace.mark(
                    "a.snap.total",
                    snap_elapsed_s * 1000,
                    session=self.session_id,
                    **trace_fields,
                )
        if self.remote_row is not None and (
            history.get("cursor_missing") or self._view_is_retained()
        ):
            self._opened_on_less = True
        frame = {
            "session_id": self.session_id,
            "epoch": epoch,
            "seq": seq,
            "type": "snapshot",
            "payload": {
                "frontend": state,
                "history": history,
                **cold_fields,
            },
        }
        if not inline_ui:
            return without_desktop_inline_ui(frame)
        return filter_desktop_image_grid(
            filter_desktop_provider_login(frame, capable=inline_ui_provider_login),
            capable=inline_ui_image_grid,
        )

    async def _stored_title_fallback(self) -> str:
        """The persisted title, for a frame whose state carries none; else ``""``.

        WHY (UI #2099 Q1C-F1): a session that is not running and was not
        restored with a durable checkpoint title (an older session, or one never
        on a loaded catalogue page) opens on a facade whose
        ``conversation_title`` is ``""``. The desktop header and tab read that
        field, so they said "Untitled chat" / "New chat" while the sidebar row
        for the SAME session showed its name.

        THE CATALOGUE'S RESOLVER, not a second one: the row title comes from
        ``resume.session_name``, whose stored-title half is
        ``stored_session_title`` (``title.json`` first, then the journalled
        ``conversation_name`` rows), so list and snapshot agree by
        construction. Deliberately NOT ``session_name`` itself: its last
        fallback is the opening message, which is a row LABEL, not a title --
        putting it in ``conversation_title`` would tell the client the
        conversation has been named when it has not.

        Skipped when the live state already has a title (the common, attached
        case costs nothing), and run off the loop because a miss on the
        stat-keyed memo scans two transcript windows. Best-effort: a title is
        decoration and must never cost the open.
        """
        remote = self.remote
        if remote is not None:
            try:
                if getattr(self._canonical_state(), "conversation_title", ""):
                    return ""
            except Exception:  # noqa: BLE001 -- fall through to the stored read
                pass
        from local_operator.resume import stored_session_title

        try:
            return await open_io.offload(
                stored_session_title, self.root / "sessions" / self.session_id
            )
        except Exception:  # noqa: BLE001 -- decoration must not cost the open
            logger.debug("stored title read failed for %s", self.session_id, exc_info=True)
            return ""

    def _can_paint_supplements(self, declared: bool) -> bool:
        """Cold history has no attach socket; negotiate its reader, not another viewer.

        Match the runtime's reader-method capability advertisement. If a facade
        is bound to a specific owner, its actual record must advertise the family;
        a disconnected current reader can still paint durable stored graphs.
        """
        from local_operator.supplements.contract import SUPPLEMENTS_READ_OP, negotiated

        if declared is not True or not callable(getattr(self.remote, SUPPLEMENTS_READ_OP, None)):
            return False
        record = getattr(self.remote, "_runtime_record", None)
        return record is None or negotiated(record.capabilities, True)

    def _splice_appended_snapshot_entries(
        self,
        history: dict[str, Any],
        new_entries: Sequence[Any],
        *,
        open_frame: bool,
        condensed: bool,
        hide_cross_session: bool,
        supplements: bool,
        diff_bindings: bool,
        inline_ui: bool,
        inline_ui_provider_login: bool,
        inline_ui_image_grid: bool = False,
    ) -> dict[str, Any] | None:
        """Project and append same-inode tail entries, or return ``None`` to fail closed."""
        if not new_entries:
            return history
        for entry in new_entries:
            if getattr(entry, "type", None) in ("compaction", "prune"):
                # Structural rewrite markers alter earlier turns; re-read instead.
                return None
        existing_entries = history.get("entries")
        if not isinstance(existing_entries, list):
            return None
        wire_new = self._wire_rows(new_entries)
        if not wire_new:
            # Bookkeeping-only append (checkpoints, spend, wake snapshots): no
            # visible rows changed, so the read page stays exact.
            return history
        allow_supplements = self._can_paint_supplements(supplements)
        binding_view = self.session_id if diff_bindings else None
        seen_ids = {
            row.get("id") for row in existing_entries if isinstance(row, Mapping) and row.get("id")
        }
        clip_reason: Literal["open_frame_cap", "history_cap"] = (
            "open_frame_cap" if open_frame else "history_cap"
        )
        fresh: list[dict[str, Any]] = []
        pending_invocation_start = False
        for raw_row in wire_new:
            att = attention_started_info(raw_row)
            if att is not None:
                opener, input_count = att
                if opener == "job_result":
                    target, matched, reached_start = find_preceding_job_result_match(
                        fresh, max_back=input_count
                    )
                    remaining = max(1, input_count) - matched
                    if (
                        reached_start
                        and remaining > 0
                        and find_preceding_job_result_index(existing_entries, max_back=remaining)
                        is not None
                    ):
                        # Preceding job_result (or earlier member of a batched
                        # job_result) lives in the cached page; fail closed so a
                        # fresh read stamps the earliest row cleanly without
                        # mutating cached entries in place.
                        return None
                    if target is not None:
                        fresh[target] = {**fresh[target], "invocation_start": True}
                        pending_invocation_start = False
                    else:
                        pending_invocation_start = True
                else:
                    pending_invocation_start = True
                continue
            rid = raw_row.get("id")
            if rid in seen_ids:
                continue
            # Apply the exact shared surface projection (filters unnegotiated
            # supplement_v1, diff_bindings, binding notices, and replay metadata).
            stripped = strip_entry(
                raw_row,
                supplements=allow_supplements,
                diff_bindings=binding_view,
            )
            if stripped is None:
                continue
            if pending_invocation_start:
                action = invocation_boundary_action(stripped)
                if action == "stamp":
                    stripped = {**stripped, "invocation_start": True}
                    pending_invocation_start = False
                elif action == "clear":
                    pending_invocation_start = False
            payload = stripped.get("payload")
            payload_map = payload if isinstance(payload, Mapping) else {}
            role = str(payload_map.get("role") or "")
            etype = str(stripped.get("type") or "")
            is_plain_dialogue = (
                etype == "message"
                and role in ("user", "assistant")
                and not payload_map.get("tool_calls")
                and not payload_map.get("injected")
                and not payload_map.get("sender")
                and payload_map.get("kind") != "custom"
                and not payload_map.get("custom_type")
            )
            if condensed and not is_plain_dialogue:
                # Tool calls, tool results, custom rows, or injected/cross-session
                # messages affect condensed segment collapsing; fail closed so
                # ``read_condensed_page`` projects the updated tail cleanly.
                return None
            if hide_cross_session and not is_plain_dialogue:
                # Avoid duplicating cross-session tool/receipt classification in a
                # second place: fail closed so the canonical reader filters it.
                return None
            clipped = dict(
                clip_row(
                    stripped,
                    full=raw_row,
                    session_id=self.session_id,
                    reason=clip_reason,
                )
            )
            if rid:
                seen_ids.add(rid)
            fresh.append(clipped)
        if pending_invocation_start:
            # An unconsumed ``attention_started`` sits at end-of-append (e.g.
            # solo ``[attention_started]`` or ``[attention_started, empty_assistant]``).
            # Fail closed so ``_cold_snapshot_cut.offset`` never advances past the
            # marker before its opening row lands.
            return None
        if not fresh:
            return history
        combined = [*existing_entries, *fresh]
        if served_bytes(combined) > OPEN_FRAME_MAX_BYTES:
            return None
        updated = {**history, "entries": combined}
        if updated.get("journal_order_state") == "ready":
            ordinals = updated.get("journal_ordinals")
            if not isinstance(ordinals, Mapping) or any(
                row.get("id") not in ordinals for row in fresh if row.get("id")
            ):
                updated["journal_order_state"] = "building"
        if inline_ui:
            fresh_ids = {
                row["id"]
                for row in fresh
                if isinstance(row.get("id"), str) and not row.get("truncated")
            }
            new_sidecar = journal_inline_ui(
                new_entries,
                fresh_ids,
                provider_login=inline_ui_provider_login,
                image_grid=inline_ui_image_grid,
            )
            if new_sidecar:
                prev_sidecar = history.get("inline_ui")
                if isinstance(prev_sidecar, Mapping):
                    prev_msgs = prev_sidecar.get("messages")
                    new_msgs = new_sidecar.get("messages")
                    prev_ver = prev_sidecar.get("version", 1)
                    new_ver = new_sidecar.get("version", prev_ver)
                    if (
                        not isinstance(prev_msgs, Mapping)
                        or not isinstance(new_msgs, Mapping)
                        or prev_ver != new_ver
                    ):
                        return None
                    updated["inline_ui"] = {
                        "version": new_ver,
                        "messages": {**prev_msgs, **new_msgs},
                    }
                else:
                    updated["inline_ui"] = new_sidecar
        if inline_ui:
            # Fit the merged base sidecar first. A reread is required only when
            # the base itself is too large, never just because a provider is big.
            # Strip synthetic null rows so durable history never emits tombstones.
            base_updated = strip_durable_inline_ui_nulls(partition_optional_carrier(updated)[0])
            base_sidecar = base_updated.get("inline_ui")
            if (
                base_sidecar is not None
                and len(json.dumps(base_sidecar, separators=(",", ":")))
                > _MAX_INLINE_UI_SIDECAR_BYTES
            ):
                return None
            return strip_durable_inline_ui_nulls(
                restore_optional_carrier(
                    base_updated,
                    updated,
                    provider_login=inline_ui_provider_login,
                    image_grid=inline_ui_image_grid,
                    fits=lambda candidate: (
                        candidate.get("inline_ui") is None
                        or len(json.dumps(candidate.get("inline_ui"), separators=(",", ":")))
                        <= _MAX_INLINE_UI_SIDECAR_BYTES
                    ),
                )
            )
        return updated

    def _cold_runtime_is_busy(self) -> bool:
        """Best-effort O(1) busy check for a cold local bridge's live owner."""
        if self.remote_row is not None:
            return False
        # Do NOT trust cached ``remote._runtime_record`` while cold: ``_go_cold``
        # retains the previous owner's record, so a dead busy runtime would
        # otherwise report ``busy=True`` indefinitely. Query the O(1) live
        # record directly instead (verifies PID signal-0 + fresh heartbeat).
        try:
            from local_operator.mobile.attach_client import find_runtime_record

            found, _pid = find_runtime_record(
                self.root, self.session_id, check_zombie=False, full_scan=False
            )
            return bool(found is not None and getattr(found, "busy", False))
        except Exception:  # noqa: BLE001 — fallback hint must never fail history reads
            return False

    def _is_tail_live(self) -> bool:
        """Whether this session currently has an active/unsettled tail run.

        When True, condensed reads leave the newest run raw (uncondensed) so
        streaming, waiting, or parked ask/approval rows never collapse.
        """
        remote = self.remote
        if remote is None:
            return False
        if getattr(remote, "is_cold", False):
            # While cold during an in-flight attach, check the local runtime
            # record's ``busy`` flag so condensed reads keep the active tail
            # uncollapsed and hit ``condensed_reader``'s O(suffix) fast path.
            return self._cold_runtime_is_busy()
        try:
            st = self._canonical_state()
        except Exception:  # noqa: BLE001
            return False
        if bool(getattr(st, "streaming", False)):
            return True
        if getattr(st, "pending_gate", None) is not None:
            return True
        asks = getattr(st, "asks", None)
        if isinstance(asks, list) and any(
            getattr(a, "status", None) in ("open", "pending") for a in asks
        ):
            return True
        return False

    async def _fork_metadata(self) -> dict[str, float]:
        # Origin belongs to the viewed session, not its cached transcript rows.
        # A peer's id may also exist on this disk; never consult that copy.
        if self.remote_row is not None:
            return {}
        instant = await run_open_meta(
            self._executors, fork_instant, self.root / "sessions" / self.session_id
        )
        return {"forked_at": instant} if instant is not None else {}

    async def _condensed_history(
        self,
        *,
        before_id: str | None,
        around_id: str | None,
        limit: int,
        open_frame: bool,
        display_mode: Literal["by-turn", "by-response"],
        hide_cross_session: bool,
        journal_order: bool,
        order_ids: list[str] | None,
        supplements: bool,
        diff_bindings: bool,
        inline_ui: bool,
        inline_ui_provider_login: bool = False,
        inline_ui_image_grid: bool = False,
        snapshot_budget: bool,
        opening_cut: _OpeningHistoryCut | None,
        open_timing: OpenFrameTiming | None = None,
    ) -> dict[str, Any]:
        """Serve one condensed page via ``session.condensed_reader.read_condensed_page``.

        Schedules background index refresh whenever the read took the cold
        streaming fallback or an append-prefix hybrid; ``transcript_index``
        automatically defers that refresh past any active ``hold_paint``. When
        ``journal_order`` is requested and the cold read returns ``building``,
        routes served entries, collapsed-segment ``span_start_id``s, and extra
        ``order_ids`` through :meth:`_schedule_order_correction` so SSE clients
        receive ``journal_order_ready`` once the index lands.
        """
        remote = self.remote
        is_cold = remote is not None and getattr(remote, "is_cold", False)
        tail_live_local = False if is_cold else self._is_tail_live()
        fork_overridden = (
            type(self)._fork_metadata is not DesktopSessionBridge._fork_metadata
            or "_fork_metadata" in self.__dict__
        )
        session_dir = self.root / "sessions" / self.session_id
        want_timing = open_timing is not None

        def _probe_open_meta() -> tuple[
            bool,
            dict[str, float],
            Any,
            os.stat_result | None,
            Any,
            Any,
            float,
            float,
        ]:
            # Collapse all cold-open metadata probes (cold runtime busy check,
            # fork instant, index header, companion stat, and transcript source
            # stat) into ONE ``run_open_meta`` worker call so MainThread pays
            # zero disk I/O and at most one thread-pool hop per open.
            probed_tail_live = self._is_tail_live() if is_cold else tail_live_local
            fork_t0 = time.monotonic() if want_timing else 0.0
            probed_origin: dict[str, float] = {}
            if not fork_overridden and self.remote_row is None:
                instant = fork_instant(session_dir)
                if instant is not None:
                    probed_origin = {"forked_at": instant}
            fork_elapsed = (time.monotonic() - fork_t0) if want_timing else 0.0

            header_t0 = time.monotonic() if want_timing else 0.0
            probed_head = index_read_model.header(self.root, self.session_id)
            probed_companion: os.stat_result | None = None
            if probed_head.state == "ready":
                try:
                    probed_companion = os.stat(probed_head.value.path)
                except OSError:
                    probed_companion = None
            probed_observed_source: Any = None
            probed_raw_source: Any = None
            if probed_companion is None:
                try:
                    probed_observed_source = compression.observe_transcript_source(
                        session_dir, plain_only=True
                    )
                except OSError:
                    probed_observed_source = None
                if not (
                    probed_observed_source is not None
                    and isinstance(probed_observed_source[1], os.stat_result)
                ):
                    try:
                        probed_raw_source = compression.observe_transcript_source(
                            session_dir, plain_only=False
                        )
                    except OSError:
                        probed_raw_source = None
            header_elapsed = (time.monotonic() - header_t0) if want_timing else 0.0
            return (
                probed_tail_live,
                probed_origin,
                probed_head,
                probed_companion,
                probed_observed_source,
                probed_raw_source,
                fork_elapsed,
                header_elapsed,
            )

        (
            tail_live,
            origin,
            head,
            companion,
            observed_source,
            raw_source,
            fork_elapsed,
            header_elapsed,
        ) = await run_open_meta(self._executors, _probe_open_meta)
        if fork_overridden:
            fork_at = time.monotonic() if open_timing is not None else 0.0
            origin = await self._fork_metadata()
            if open_timing is not None:
                fork_elapsed = time.monotonic() - fork_at
        if open_timing is not None:
            open_timing.fork_s = fork_elapsed
            open_timing.header_s = header_elapsed
        # Condensed reads bound the *whole* page. Reserve the added field and
        # its comma, not the two braces of a standalone object.
        budget = None
        if origin:
            cap = (
                CONDENSED_SNAPSHOT_MAX_WIRE_BYTES
                if snapshot_budget
                else CONDENSED_HISTORY_MAX_WIRE_BYTES
            )
            budget = cap - (_row_clip.wire_size(origin) - 1)
        effective_supplements = self._can_paint_supplements(supplements)
        limit_turns = min(limit, CONDENSED_MAX_LIMIT)
        # A QUIET RE-OPEN COSTS A DICT LOOKUP: the same request over the same
        # journal + publication identity (the cache key's own witness, see
        # ``condensed_page_cache``) returns the assembled page instead of
        # decoding/stripping/bounding it again. Any append, compaction or new
        # companion changes the witness and misses; an APPEND-ONLY miss can
        # reuse the cached page's older runs (``append_candidate`` ->
        # ``CondensedAppendBase``) and rebuild only the newest run(s).
        cache = condensed_page_cache()
        request_key = (
            str(self.root),
            self.session_id,
            before_id,
            around_id,
            limit_turns,
            display_mode,
            hide_cross_session,
            tail_live,
            journal_order,
            tuple(order_ids) if order_ids is not None else None,
            effective_supplements,
            diff_bindings,
            inline_ui,
            inline_ui_provider_login,
            inline_ui_image_grid,
            snapshot_budget,
            budget,
        )
        cache_key: tuple[Any, ...] | None = None
        publication_signature: tuple[int, int, float] | None = None
        if head.state == "ready":
            pub = head.value
            publication_signature = pub.signature
            if companion is not None:
                cache_key = request_key + (
                    pub.signature,
                    pub.token_id,
                    pub.identity,
                    (
                        companion.st_dev,
                        companion.st_ino,
                        companion.st_size,
                        companion.st_mtime_ns,
                    ),
                )
        # A STREAMING PAGE HAS A WITNESS TOO: the streamed fallback (and the
        # append-prefix bailout that lands there) used to be recomputed on
        # every open while the journal was unchanged and no companion was
        # published/usable, because only ``condensed_state == "indexed"`` pages
        # were cached. Key the streaming result by the same request arguments
        # plus the plain journal's file identity and the head state/identity it
        # was served under: an append changes the stat, a published companion
        # changes the head state/token, so a cached streaming answer can never
        # mask an indexed one or a grown journal.
        streaming_key: tuple[Any, ...] | None = None
        stream_observed_stat: os.stat_result | None = None
        if cache_key is None:
            if observed_source is not None and isinstance(observed_source[1], os.stat_result):
                source_name, observed_stat = observed_source
                stream_observed_stat = observed_stat
                stream_witness: tuple[Any, ...] = (
                    "stream",
                    source_name,
                    observed_stat.st_ino,
                    observed_stat.st_size,
                    observed_stat.st_mtime_ns,
                    head.state,
                )
                if head.state == "stale":
                    stale_pub = head.value
                    stream_witness = stream_witness + (
                        stale_pub.signature,
                        stale_pub.token_id,
                        stale_pub.identity,
                    )
                streaming_key = request_key + stream_witness
        result = cache.get(cache_key) if cache_key is not None else None
        if result is None and streaming_key is not None:
            result = cache.get(streaming_key)
        result_size: int | None = None
        # A cache hit runs no worker this open, so every worker-only timing
        # field keeps its documented None ("the stage ran nowhere on this
        # open") contract; the stage-level history_s is still measured around
        # this method by the snapshot path.
        if result is None:
            # ONE WORKER READ PER IDENTICAL PAGE. Two switches asking for the
            # same page at once (an aborted open's retry, the snapshot and the
            # SSE open frame) are the same question: share the in-flight read
            # instead of queueing a duplicate on the bounded lane, and let the
            # shared read die when its last awaiter leaves (see
            # ``open_io.offload_coalesced``). The flight key is the cache key
            # the page would be stored under -- its request arguments plus the
            # source witness -- so differing witnesses never merge.
            raw_witness: tuple[Any, ...] | None = None
            if cache_key is None and streaming_key is None and raw_source is not None:
                # An archive-only session (no plain transcript.jsonl) has no
                # streaming witness, but its archive can still be replaced:
                # observe the resolved source (plain or archive) so two
                # identical opens cannot coalesce ACROSS a replacement.
                raw_name, raw_stat = raw_source
                raw_witness = (
                    raw_name,
                    raw_stat.st_ino,
                    raw_stat.st_size,
                    raw_stat.st_mtime_ns,
                    head.state,
                )
                if head.state == "stale":
                    raw_stale_pub = head.value
                    raw_witness = raw_witness + (
                        raw_stale_pub.signature,
                        raw_stale_pub.token_id,
                        raw_stale_pub.identity,
                    )
            flight_key: tuple[Any, ...] = (
                ("condensed-indexed", cache_key)
                if cache_key is not None
                else (
                    ("condensed-streaming", streaming_key)
                    if streaming_key is not None
                    else ("condensed-raw", request_key, raw_witness)
                )
            )
            candidate: tuple[Any, CondensedPageMeta] | None = None
            if cache_key is None and head.state == "stale":
                candidate = cache.append_candidate(request_key)
            previous = candidate[0] if candidate is not None else None
            candidate_base = candidate[1].append_base if candidate is not None else None
            submitted_at = time.monotonic()
            timing_marks: list[float] = []
            read_marks: list[float] = []
            phase_marks: list[Any] = []

            def _read_worker() -> (
                tuple[Any, int | None, Any, list[float], list[float], float, list[Any]]
            ):
                # Worker-side stamp of the page-read start, so the slow-open
                # line separates the shared-lane queue wait from the read. The
                # marks ride the shared result: a coalesced joiner reports the
                # same worker execution against its OWN submission time.
                timing_marks.append(time.monotonic() - submitted_at)
                try:
                    base_out: list[Any] = []
                    read_result, read_size = _read_condensed_sized(
                        self.root / "sessions" / self.session_id,
                        want_size=True,
                        phase_out=read_marks,
                        phases_out=phase_marks,
                        before_id=before_id,
                        around_id=around_id,
                        limit_turns=limit_turns,
                        display_mode=display_mode,
                        hide_cross_session=hide_cross_session,
                        live=tail_live,
                        session_id=self.session_id,
                        journal_order=journal_order,
                        order_ids=order_ids,
                        supplements=effective_supplements,
                        diff_bindings=diff_bindings,
                        inline_ui=inline_ui,
                        inline_ui_provider_login=inline_ui_provider_login,
                        inline_ui_image_grid=inline_ui_image_grid,
                        snapshot_budget=snapshot_budget,
                        max_wire_bytes=budget,
                        append_base_out=base_out,
                        **(
                            {"append_base": candidate_base, "append_previous": previous}
                            if candidate_base is not None
                            else {}
                        ),
                    )
                    return (
                        read_result,
                        read_size,
                        base_out[0] if base_out else None,
                        timing_marks,
                        read_marks,
                        submitted_at,
                        phase_marks,
                    )
                finally:
                    timing_marks.append(time.monotonic())

            (
                result,
                result_size,
                result_base,
                shared_marks,
                shared_read_marks,
                shared_submitted_at,
                shared_phase_marks,
            ) = await open_io.offload_coalesced(flight_key, _read_worker)
            resumed_at = time.monotonic()
            # A COALESCED JOINER STILL REPORTS A REAL WORKER READ. It shared
            # the flight's worker execution, so the worker fields are filled
            # from the SHARED marks against this open's own submission -- queue
            # wait is 0 when the worker had already started -- while a cache
            # hit still leaves every worker-only field None (the worker ran
            # nowhere on that open).
            if open_timing is not None and len(shared_marks) >= 2:
                # ``shared_marks[0]`` is an offset from the leader's submission;
                # ``shared_marks[1]`` and ``shared_read_marks[0]`` are absolute
                # monotonic stamps (the worker-side ones).
                worker_started = shared_submitted_at + shared_marks[0]
                worker_ended = shared_marks[1]
                open_timing.offload_queue_s = max(0.0, worker_started - submitted_at)
                open_timing.history_worker_s = max(0.0, worker_ended - worker_started)
                open_timing.history_resume_s = max(0.0, resumed_at - worker_ended)
                if shared_read_marks:
                    open_timing.history_read_s = max(0.0, shared_read_marks[0] - worker_started)
                    open_timing.history_size_s = max(0.0, worker_ended - shared_read_marks[0])
                if shared_phase_marks:
                    phases = shared_phase_marks[0]
                    open_timing.history_select_s = max(0.0, phases.select_s)
                    open_timing.history_assemble_s = max(0.0, phases.assemble_s)
                    open_timing.history_stream_s = max(0.0, phases.stream_s)
                    if phases.state:
                        open_timing.condensed_state = phases.state
            if (
                result is not previous
                and result_size is not None
                and result.condensed_state == "indexed"
                and result.source_is_plain is True
                and result.source_signature is not None
            ):
                base_meta = CondensedPageMeta(request_key=request_key, append_base=result_base)
                if (
                    cache_key is not None
                    and not result.needs_index_refresh
                    and publication_signature is not None
                    and result.source_signature == publication_signature
                ):
                    cache.put_sized(cache_key, result, result_size, meta=base_meta)
                elif result_base is not None:
                    # A stale-witness page (append-prefix or extension result)
                    # is cached in the request's append slot keyed by its own
                    # verified source anchor, so the next stale read is a hit
                    # and the next append extends from these runs.
                    cache.put_sized(
                        request_key + (_APPEND_CACHE_KEY,), result, result_size, meta=base_meta
                    )
            elif (
                streaming_key is not None
                and stream_observed_stat is not None
                and result_size is not None
                and result.condensed_state == "streaming"
                # A wall-clock-truncated page varies with host speed for the
                # same witness; never latch it in the cache (needs_index_refresh
                # still drives the index refresh that supersedes it).
                and not result.wall_budget_hit
                and result.source_is_plain is True
                and result.source_signature is not None
                and result.source_signature
                == (
                    stream_observed_stat.st_ino,
                    stream_observed_stat.st_size,
                    stream_observed_stat.st_mtime,
                )
            ):
                # Streaming result for an unchanged plain journal: reuse it on
                # the next open instead of re-reading/streaming the tail while
                # nothing moved (the background refresh still runs via
                # ``needs_index_refresh`` and a publish changes the key).
                cache.put_sized(
                    streaming_key,
                    result,
                    result_size,
                    meta=CondensedPageMeta(request_key=request_key),
                )
        if open_timing is not None:
            # Includes cache hits (no worker ran): the state that answered is
            # still the fact the slow-open row needs.
            open_timing.condensed_state = result.condensed_state
        if opening_cut is not None:
            opening_cut.attempted = True
            opening_cut.absent = result.source_absent
            opening_cut.source_is_plain = result.source_is_plain
            opening_cut.signature = result.source_signature
            opening_cut.archive_generation = result.archive_generation
        answer: dict[str, Any] = {
            **origin,
            "entries": result.entries,
            "has_more": result.has_more,
            "cursor_missing": result.cursor_missing,
            "has_newer": result.has_newer,
            "condensed": True,
            "condensed_state": result.condensed_state,
            "collapsed_segments": result.collapsed_segments,
            "next_before_id": result.next_before_id,
        }
        if open_frame:
            answer["runs"] = []
            answer["runs_state"] = "ready" if result.condensed_state == "indexed" else "building"
            answer["head_cut"] = False
        scheduled_correction = False
        if journal_order:
            state = result.journal_order_state or "building"
            answer["journal_order_state"] = state
            if result.journal_generation is not None:
                answer["journal_generation"] = result.journal_generation
            if result.journal_ordinals is not None:
                answer["journal_ordinals"] = result.journal_ordinals
            if result.journal_missing_ids is not None:
                answer["journal_missing_ids"] = result.journal_missing_ids
            if state == "building":
                if result.source_absent or result.source_is_plain is False:
                    # A draft session with no transcript yet or a compressed
                    # archive (no plain ``transcript.jsonl`` on disk) cannot be
                    # indexed by ``transcript_index``; match raw ``history()``
                    # by skipping correction so opening one cannot loop on
                    # ``reconcile: True``.
                    answer["journal_order_state"] = "unavailable"
                else:
                    # Cold condensed pages arrive without ``journal_seq`` on
                    # entries or ``first_seq`` on collapsed segments. Queue
                    # both served entries and every segment's ``span_start_id``
                    # (plus any requested ``order_ids``) on the same coalesced
                    # correction path raw ``_journal_page`` uses, so SSE
                    # clients receive ``journal_order_ready`` once the
                    # background refresh lands instead of staying stuck in
                    # ``building``.
                    extra_ids: list[str] = [
                        seg["span_start_id"]
                        for seg in result.collapsed_segments
                        if isinstance(seg, Mapping)
                        and isinstance(seg.get("span_start_id"), str)
                        and seg["span_start_id"]
                    ]
                    if order_ids:
                        extra_ids.extend(id_ for id_ in order_ids if isinstance(id_, str) and id_)
                    scheduled_correction = self._schedule_order_correction(
                        answer,
                        source=result.source_signature,
                        extra_ids=extra_ids,
                    )
        # Warm the index when the reader requested a refresh on a plain journal
        # and no ``_order_correction`` flight already owns it (e.g.
        # ``journal_order`` is False, an append-prefix hybrid already answered
        # ``ready``, or an overflow cleared ``_order_pending`` and asked the
        # client to reconcile). ``arm_refresh`` attaches a done callback so a
        # failed fire-and-forget refresh never logs ``Task exception was never
        # retrieved`` at GC.
        if (
            result.needs_index_refresh
            and result.source_is_plain is not False
            and not scheduled_correction
            and not self._closing
        ):
            transcript_index.arm_refresh(self.root, self.session_id)
        if result.inline_ui is not None:
            answer["inline_ui"] = result.inline_ui
        return answer

    @_open_io_lane
    async def history_span(
        self,
        *,
        from_id: str,
        to_id: str,
        after_id: str | None = None,
        limit: int = SPAN_DEFAULT_LIMIT,
        max_bytes: int = SPAN_DEFAULT_MAX_BYTES,
        journal_order: bool = False,
        supplements: bool = False,
        diff_bindings: bool = False,
        inline_ui: bool = False,
        inline_ui_provider_login: bool = False,
        inline_ui_image_grid: bool = False,
    ) -> dict[str, Any]:
        """Bounded forward slice of raw rows in ``[from_id..to_id]`` for lazy bar expand."""
        if self.remote_row is not None:
            raise ValueError("history spans are served for local sessions only")
        result = await open_io.offload(
            read_history_span,
            self.root / "sessions" / self.session_id,
            from_id=from_id,
            to_id=to_id,
            after_id=after_id,
            limit=limit,
            max_bytes=max_bytes,
            session_id=self.session_id,
            journal_order=journal_order,
            supplements=self._can_paint_supplements(supplements),
            diff_bindings=diff_bindings,
            inline_ui=inline_ui,
            inline_ui_provider_login=inline_ui_provider_login,
            inline_ui_image_grid=inline_ui_image_grid,
        )
        answer: dict[str, Any] = {
            "entries": result.entries,
            "has_more_in_span": result.has_more_in_span,
            "next_after_id": result.next_after_id,
            "remaining_rows": result.remaining_rows,
        }
        if journal_order and result.journal_order_state is not None:
            answer["journal_order_state"] = result.journal_order_state
            if result.journal_generation is not None:
                answer["journal_generation"] = result.journal_generation
        if result.inline_ui is not None:
            answer["inline_ui"] = result.inline_ui
        return answer

    @_open_io_lane
    async def history(
        self,
        *,
        before_id: str | None = None,
        through_id: str | None = None,
        around_id: str | None = None,
        before: int | None = None,
        after: int | None = None,
        limit: int | None = None,
        entry_times: bool = False,
        open_frame: bool = False,
        condensed: bool = False,
        display_mode: Literal["by-turn", "by-response"] = "by-turn",
        hide_cross_session: bool = False,
        snapshot_budget: bool = False,
        journal_order: bool = False,
        order_ids: list[str] | None = None,
        peer_journal_source: bool = False,
        source_read: str | None = None,
        expected_journal_generation: str | None = None,
        supplements: bool = False,
        diff_bindings: bool = False,
        deadline: float | None = None,
        inline_ui: bool = False,
        inline_ui_provider_login: bool = False,
        inline_ui_image_grid: bool = False,
        _opening_cut: _OpeningHistoryCut | None = None,
        open_timing: OpenFrameTiming | None = None,
    ) -> dict[str, Any]:
        """One page of the durable journal.

        ``through_id`` is the transcript-level inclusive cut and stays part of
        this method's contract, but NO DESKTOP CALLER PASSES IT ANY MORE: the
        snapshot used to bind the page to the paired frontend ``history_cursor``
        and that bound was the defect (a state watermark is not a visibility
        boundary over the journal -- see :meth:`snapshot`). Do not restore it
        here without that argument; a page that stops short of the journal loses
        rows silently, because the bound row is still on disk so
        ``read_transcript_page`` cannot report them missing. ``before_id``
        backward paging and this cut's direct use by
        ``read_transcript_page``'s own tests are what keep the parameter alive.

        ``around_id`` is the anchored mode (design §D4): one page centred on an
        entry id, ``before`` rows older and ``after`` newer, for the renderer's
        far jump. It is the READER's mode, not a second implementation here —
        the same page cache, the same single-flight, the same reconciliation
        rules — and the response gains ``has_newer`` with it, because the
        anchored page is the only read whose contract bounds its newer edge
        (see ``HistoryPage``).

        Through ``load_transcript_page`` rather than a bare ``to_thread`` around
        the reader: the SSE open frame asks for THIS read seconds after this
        method already did (see ``events``), and the renderer's reconcile walk
        asks again for pages it has, so the second request for unchanged rows
        should cost a dict lookup rather than a second decode of the same bytes.
        The reader's contract, its special returns and its ``FileNotFoundError``
        are unchanged; only who pays for the read is.

        A PEER'S CONVERSATION TAKES A DIFFERENT READER (see
        :meth:`_remote_history`), and it is a different reader rather than a
        branch inside this one because the two answer from different places: the
        journal here, the wire there. The contract above -- ``entries``,
        ``has_more``, ``cursor_missing``, a backward ``before_id`` -- is the same
        on both, so no caller changes.

        THE PRECONDITIONS ARE CHECKED BEFORE EITHER READER IS CHOSEN (remediation
        round 1, R1-1): the remote reader validates nothing itself, so without
        this a malformed combination (before/after with no anchor, an anchor
        named with a cursor) would answer 409 on a local session and 200 on a
        peer — the same request failing two ways depending only on where the
        conversation happens to live. The local path validates again inside
        ``load_transcript_page``; that duplicate is deliberate, because the
        façade is a door other callers reach directly and its own contract must
        not depend on this method having run first.

        ``open_frame`` IS THE RENDERER'S DECLARATION that it paints from the
        page in the unit the page is READ in — see
        :meth:`_open_frame_history`. It changes three things at once (the unit of
        ``limit``, the row cut, and the bytes), so it is asked for as ONE flag
        rather than three: a client that took the stripped bytes without the
        run-aligned cut would paint fewer rows than it asked for with nothing
        stating why. False — every existing client — serves today's page
        byte-for-byte.

        ``entry_times`` IS THE RENDERER'S DECLARATION that it can consume the
        per-row ``ts_source`` vocabulary (``docs/DESKTOP_API.md``), threaded from
        the ``entry_ts`` request flag. It changes the WIRE reader's answer only:
        a LOCAL page is journal rows, whose ``ts`` is the entry time by
        construction, so it always reads ``entry``. False — an older renderer —
        leaves the wire reader exactly as it was, serve-stamp included.
        """
        eff_raw_limit = 100 if limit is None else limit
        eff_cond_limit = CONDENSED_DEFAULT_LIMIT if limit is None else limit
        validate_page_request(
            before_id,
            through_id,
            around_id,
            before,
            after,
            eff_cond_limit if condensed else eff_raw_limit,
        )
        if order_ids is not None and (
            len(order_ids) > 512
            or any(not isinstance(id_, str) or not 1 <= len(id_) <= 128 for id_ in order_ids)
        ):
            raise ValueError("order_ids must contain at most 512 entry ids of 1..128 characters")
        if source_read is not None:
            # THE TYPED SOURCE PURPOSES ARE A PEER CONTRACT (docs/DESKTOP_API.md
            # "Complete peer-source contract"): a LOCAL session's source facts
            # already ride its ordinary page read (the #2274 negotiation), so a
            # purpose against one is refused by name rather than answered with
            # a second local dialect. The shape checks repeat the relay's own
            # shared validators so a malformed request never spends a hop.
            from local_operator.network.relay import SOURCE_READ_PURPOSES

            if source_read not in SOURCE_READ_PURPOSES:
                raise ValueError(
                    f"source_read must be one of {', '.join(sorted(SOURCE_READ_PURPOSES))}"
                )
            if not peer_journal_source:
                raise ValueError("source_read requires peer_journal_source")
            if source_read == "payload" and (not order_ids or expected_journal_generation is None):
                raise ValueError("payload requires order_ids and expected_journal_generation")
            if self.remote_row is None:
                raise ValueError("source_read purposes are served for peer sessions only")
            return await self._peer_source_read(
                source_read=source_read,
                order_ids=order_ids or [],
                expected_generation=expected_journal_generation,
            )
        if condensed:
            if self.remote_row is not None or through_id is not None:
                # Peer sessions do not serve condensed spans in Phase 1, and
                # ``through_id`` is a raw-page inclusive upper bound not modeled
                # by condensed turn windows: fall back cleanly to the raw page
                # restoring the raw default limit (100 when caller omitted
                # ``limit``) and signal ``condensed_state="unsupported"``.
                fallback_page = await self.history(
                    before_id=before_id,
                    through_id=through_id,
                    around_id=around_id,
                    before=before,
                    after=after,
                    limit=eff_raw_limit,
                    entry_times=entry_times,
                    open_frame=open_frame,
                    journal_order=journal_order,
                    order_ids=order_ids,
                    peer_journal_source=peer_journal_source,
                    supplements=supplements,
                    diff_bindings=diff_bindings,
                    deadline=deadline,
                    inline_ui=inline_ui,
                    inline_ui_provider_login=inline_ui_provider_login,
                    inline_ui_image_grid=inline_ui_image_grid,
                )
                return {**fallback_page, "condensed": False, "condensed_state": "unsupported"}
            return await self._condensed_history(
                before_id=before_id,
                around_id=around_id,
                limit=eff_cond_limit,
                open_frame=open_frame,
                display_mode=display_mode,
                hide_cross_session=hide_cross_session,
                journal_order=journal_order,
                order_ids=order_ids,
                supplements=supplements,
                diff_bindings=diff_bindings,
                inline_ui=inline_ui,
                inline_ui_provider_login=inline_ui_provider_login,
                inline_ui_image_grid=inline_ui_image_grid,
                snapshot_budget=snapshot_budget,
                opening_cut=_opening_cut,
                open_timing=open_timing,
            )
        if open_frame:
            # A PEER'S FRAME IS BUILT BY ITS OWNER, AND THE FLAG NOW TRAVELS WITH
            # THE REQUEST (docs/DESKTOP_API.md §"The open frame"): the stored
            # read (``_remote_history`` -> ``_peer_stored_history`` ->
            # ``net_session_history``) is the owner's own build, so its
            # ``runs``/``runs_state``/``head_cut`` are carried back here; an
            # owner older than the facts half answers today's page and the
            # fields default to the unsupported triple, which is exactly what a
            # client must already tolerate (absent ``runs`` and ``unsupported``
            # are one behaviour).
            if self.remote_row is not None:
                # ``remote_row`` IS THE PEER MARKER. The one arm that still
                # answers ``unsupported`` in its own right is the live wire
                # window inside ``_remote_history`` — see it for why that is a
                # decision rather than an omission.
                if around_id is not None:
                    # V1 CANNOT ANCHOR A PEER'S WINDOW (design §D4) — the same
                    # empty answer this method's plain arm gives for the same
                    # request, with the frame's fields on it.
                    return {
                        "entries": [],
                        "has_more": False,
                        "cursor_missing": True,
                        "has_newer": None,
                        "runs": [],
                        "runs_state": "unsupported",
                        "head_cut": False,
                        **({"journal_order_state": "unsupported"} if journal_order else {}),
                    }
                return await self._remote_history(
                    before_id=before_id,
                    through_id=through_id,
                    limit=eff_raw_limit,
                    entry_times=entry_times,
                    **({"journal_order": True, "order_ids": order_ids} if journal_order else {}),
                    peer_journal_source=peer_journal_source,
                    open_frame=True,
                )
            # A LOCAL ID WITH NO FACADE YET (a draft, an id whose runtime never
            # started): today's page, and the unsupported triple — unchanged
            # from before the flag crossed the mesh. ``self.remote`` is this
            # device's own facade and must NOT be read as "a peer" — it is
            # present for every local session the bridge has touched, which is
            # exactly the case this frame is built for.
            if self.remote is None:
                page = await self.history(
                    before_id=before_id,
                    through_id=through_id,
                    around_id=around_id,
                    before=before,
                    after=after,
                    limit=eff_raw_limit,
                    entry_times=entry_times,
                    **({"journal_order": True, "order_ids": order_ids} if journal_order else {}),
                    **inline_ui_opt_in(inline_ui),
                    **inline_ui_provider_login_opt_in(inline_ui_provider_login),
                    **inline_ui_image_grid_opt_in(inline_ui_image_grid),
                )
                return {**page, "runs": [], "runs_state": "unsupported", "head_cut": False}
            frame = await self._open_frame_history(
                before_id=before_id,
                through_id=through_id,
                around_id=around_id,
                before=before,
                after=after,
                limit=eff_raw_limit,
                entry_times=entry_times,
                journal_order=journal_order,
                order_ids=order_ids,
                supplements=self._can_paint_supplements(supplements),
                # No runtime capability gate: the binding is durable host data
                # the strip re-validates against THIS session; the viewer's
                # declaration is the only input.
                diff_bindings=diff_bindings,
                inline_ui=inline_ui,
                inline_ui_provider_login=inline_ui_provider_login,
                inline_ui_image_grid=inline_ui_image_grid,
                opening_cut=_opening_cut,
                # ONLY A CALLER-SUPPLIED DEADLINE bounds the display-only proof
                # join: that is the snapshot's first frame. A standalone
                # ``/history`` page keeps waiting for the join, because it is
                # the follow-up read the degraded first frame's ``unavailable``
                # partition points the reader at.
                paint_deadline=deadline,
                deadline=(
                    deadline
                    if deadline is not None
                    # A request that arrives on its own route carries its own
                    # budget from this point; the snapshot threads its earlier
                    # one through so a page embedded in it cannot buy time the
                    # client did not agree to.
                    else time.monotonic() + OPEN_FRAME_SNAPSHOT_BUDGET_S
                ),
            )
            return {**frame, **await self._fork_metadata()}
        if self.remote_row is not None:
            if around_id is not None:
                # V1 CANNOT ANCHOR A PEER'S WINDOW (design §D4; the exact remote
                # behaviour is pinned by spike S2). The wire carries messages,
                # not journal rows, so there is no row to locate by id and no
                # forward half to read — and the empty page is the contract's
                # existing word for "this request cannot be satisfied here" (the
                # same answer ``_remote_history`` gives a ``before_id`` the
                # window no longer holds). Serving some OTHER window instead is
                # the one thing forbidden. ``cursor_missing`` is True rather than
                # the remote reader's usual False so an empty page cannot be
                # misread as "the conversation is empty"; ``has_newer`` stays
                # None — the question was never answered.
                return {
                    "entries": [],
                    "has_more": False,
                    "cursor_missing": True,
                    "has_newer": None,
                    **({"journal_order_state": "unsupported"} if journal_order else {}),
                }
            return await self._remote_history(
                before_id=before_id,
                through_id=through_id,
                limit=eff_raw_limit,
                entry_times=entry_times,
                **({"journal_order": True, "order_ids": order_ids} if journal_order else {}),
                peer_journal_source=peer_journal_source,
            )
        origin = await self._fork_metadata()
        try:
            page = await load_transcript_page(
                self.root / "sessions" / self.session_id,
                before_id=before_id,
                through_id=through_id,
                around_id=around_id,
                before=before,
                after=after,
                limit=eff_raw_limit,
                visible_only=True,
            )
        except FileNotFoundError:
            return {
                **origin,
                "entries": [],
                "has_more": False,
                "cursor_missing": bool(before_id or through_id or around_id),
            }
        # THE BARE PAGE IS BOUNDED TOO (``session.row_clip``): it is what the
        # snapshot embeds when the renderer did not ask for ``open_frame``, and
        # what every in-band resync re-reads, and it used to serve rows whole —
        # one 10.59 MB ``frontend_state_checkpoint_v1`` row made a 12.13 MB
        # snapshot the renderer's 8 MiB per-record cap refused. Each row is
        # clipped to 1.5 MiB (a checkpoint is withheld, not cut) and the page
        # to 4 MiB (wire bytes), newest rows first — or outward from
        # ``around_id``, which is always kept; the full rows stay one ref away.
        entries, capped_older, capped_newer = await open_io.offload(
            _bounded_page, page.entries, self.session_id, around_id
        )
        answer = {
            **origin,
            # EVERY ROW HERE IS A JOURNAL ENTRY, so its ``ts`` is the entry time by
            # construction — the ``entry`` value of the closed vocabulary, and the
            # reason a LOCAL page needs no negotiation to be honest. Stamped here
            # rather than left to a model default so the wire says so on every row
            # a consumer might branch on.
            # Encoded in a thread: a page of fat rows (whole tool results) is
            # tens of ms of JSON round trip, and the snapshot asks for one on
            # every open (serve stall, 2026-11-15 real-path sampler).
            "entries": entries,
            # A cap that left rows out on a side means there is more on that
            # side even when the journal page itself reached its end.
            "has_more": page.has_more or capped_older,
            "cursor_missing": page.reconciled,
            "has_newer": True if capped_newer else page.has_newer,
        }
        if inline_ui:
            attach_journal_inline_ui(
                answer,
                page.entries,
                provider_login=inline_ui_provider_login,
                image_grid=inline_ui_image_grid,
            )
        answer = await self._with_peer_cycle_records(answer, [page])
        return (
            await self._journal_order_page(answer, [page], order_ids or [])
            if journal_order
            else answer
        )

    @_open_io_lane
    async def history_row(self, *, ref: str, offset: int, limit: int) -> dict[str, Any]:
        """One byte range of the FULL row a clipped ``truncated.ref`` names.

        The content is the row's desktop wire form (:meth:`_wire_rows`, the one
        spelling every local read serves) in ``row_clip.canonical_row_bytes``,
        so the ranges reassemble to exactly ``truncated.bytes_total`` bytes.

        THREAT MODEL (``session.row_clip.row_ref``): the caller already passed
        the same door ``/history`` uses (bearer auth, session placement, read
        admission), so the ref only has to stop a CROSS-SESSION read. A ref
        that is malformed, minted for another session, or minted by an earlier
        serve process answers ``KeyError`` — the route's ordinary 404, the same
        answer as a row that no longer exists, so the status is no oracle for
        which of those it was. A peer session's rows live on its owner and
        this device has no mesh lane that fetches one, so refs are never minted
        for them (the owner's frame clips with no ref) and this refuses.
        """
        row_id = resolve_ref(self.session_id, ref)
        if row_id is None:
            raise KeyError(ref)
        if self.remote_row is not None:
            raise ValueError("full rows are served for local sessions only")
        try:
            page = await load_transcript_page(
                self.root / "sessions" / self.session_id,
                around_id=row_id,
                before=0,
                after=0,
                limit=1,
            )
        except FileNotFoundError:
            raise KeyError(ref) from None
        rows = [row for row in self._wire_rows(page.entries) if row.get("id") == row_id]
        if not rows:
            raise KeyError(ref)
        content = await open_io.offload(canonical_row_bytes, rows[0])
        return row_range(content, offset=offset, limit=limit)

    async def _open_frame_history(
        self,
        *,
        before_id: str | None,
        through_id: str | None,
        around_id: str | None,
        before: int | None,
        after: int | None,
        limit: int,
        entry_times: bool,
        deadline: float,
        journal_order: bool = False,
        order_ids: list[str] | None = None,
        supplements: bool = False,
        diff_bindings: bool = False,
        paint_deadline: float | None = None,
        inline_ui: bool = False,
        inline_ui_provider_login: bool = False,
        inline_ui_image_grid: bool = False,
        opening_cut: _OpeningHistoryCut | None = None,
    ) -> dict[str, Any]:
        """The paint-only, run-aligned page of ``docs/DESKTOP_API.md`` §"The open frame".

        THE UNIT OF ``limit`` IS THE PAINTABLE ROW, and that is the whole point of
        this flag: counting journal entries let a 349 KB checkpoint row and a
        716 KB compaction take window slots from rows a reader can see (1,480 of
        3,999 served rows on this machine's real tail pages were bookkeeping or
        compaction rows). The row count is taken AFTER ``open_frame.strip_entry``,
        so ``limit`` means what a client thinks it means.

        THE CUT EXTENDS BACK TO A USER ROW. A page that ends mid-run is what makes
        a client condense a partial turn and re-condense it as pages land — the
        align walk this contract exists to retire — so the read keeps pulling
        older pages while the OLDEST row on the page is not a user message row,
        bounded by ``OPEN_FRAME_MAX_RAW_PAGES``, ``OPEN_FRAME_MAX_ROWS`` and
        ``OPEN_FRAME_MAX_BYTES``. A user row is the client's own run opener
        (``walkTurns``), so the rule is stated in rows rather than in the index's
        turns: it holds for a conversation whose index has never been built, and
        it is a fact about the page the client will paint.

        ``head_cut`` IS THE HONEST HALF. When a cap (or the journal's own start)
        stops the extension with a non-user row still at the page's head, the page
        says so: the client then knows its oldest run is a fragment and that
        ``runs`` — never the page — is where that run's true size lives. A page
        that reached a user row, or that had no room to extend because the journal
        begins above it, reports ``False``: nothing was cut.

        THE ANCHORED MODE KEEPS ITS OWN CONTRACT. ``around_id`` is the renderer's
        FAR JUMP (design §D4): its ``before``/``after`` counts stay journal rows
        and its window is the reader's, because the client asked for a POSITION,
        not for a page — re-centring it on paintable rows would move the row the
        client jumped to. The strip still applies (the bytes are the bytes), and
        the runs intersecting the window are still published.

        ``entry_times`` IS UNUSED HERE AND THAT IS NOT AN OVERSIGHT: every row on
        a local page is a journal entry, so ``ts`` is the entry time by
        construction and this page stamps ``entry`` whatever the flag says. It
        stays in the signature because the snapshot threads one request's flags
        through one call, and splitting the parameter list per flag is how the two
        pages would come to disagree about the same rows.
        """
        # The strip scopes binding rows to the VIEWED session id, never a row's
        # own claim; ``None`` keeps the pre-flag allow-list exactly.
        binding_view = self.session_id if diff_bindings else None
        directory = self.root / "sessions" / self.session_id
        if around_id is not None:
            try:
                page = await load_transcript_page(
                    directory,
                    around_id=around_id,
                    before=before,
                    after=after,
                    limit=limit,
                    visible_only=True,
                )
            except FileNotFoundError:
                return {
                    "entries": [],
                    "has_more": False,
                    "cursor_missing": True,
                    "has_newer": None,
                    "runs": [],
                    "runs_state": "unsupported",
                    "head_cut": False,
                }
            anchored = self._wire_rows(page.entries, copy=False)
            anchored_index = await self._frame_source(
                deadline, [page], paint_deadline=paint_deadline
            )
            anchored_index, facts = await self._resolve_frame_source(
                anchored_index,
                anchored,
                [page],
                order_ids or [],
                False,
                deadline,
                paint_deadline=paint_deadline,
            )
            result = build_frame(
                anchored,
                session_id=self.session_id,
                supplements=supplements,
                diff_bindings=binding_view,
                memo=StripMemo(supplements=supplements, diff_bindings=binding_view),
                index=anchored_index,
                resolved_runs=facts.runs if facts is not None else None,
                runs_state="building",
                has_more=page.has_more,
                cursor_missing=page.reconciled,
                has_newer=page.has_newer,
                # THE ANCHOR IS THE PAGE'S REASON TO EXIST (review round 1, F1).
                # Without it the cap cut the jump target away — a client asked for
                # a position and got a window that no longer contained it — and
                # ``capped`` was not folded into the flags either, so ``has_more``
                # said the conversation began at the cut and the older rows became
                # unreachable.
                anchor_id=around_id,
                bounds=(
                    page_seq_bounds(anchored_index, anchored, reaches_eof=False)
                    if anchored_index is not None
                    else None
                ),
            )
            answer = self._frame_answer(result)
            if inline_ui:
                attach_journal_inline_ui(
                    answer,
                    page.entries,
                    provider_login=inline_ui_provider_login,
                    image_grid=inline_ui_image_grid,
                )
                answer = strip_durable_inline_ui_nulls(
                    fit_optional_carrier(
                        answer,
                        provider_login=inline_ui_provider_login,
                        image_grid=inline_ui_image_grid,
                        fit_base=strip_durable_inline_ui_nulls,
                        fits=lambda candidate: len(json.dumps(candidate, separators=(",", ":")))
                        <= OPEN_FRAME_MAX_BYTES,
                    )
                )
            # ONLY the older side (review round 3, F15): a cut on the newer side
            # leaves older rows untouched, so folding it here made ``has_more``
            # true on a page whose oldest row is the journal's first.
            answer["has_more"] = page.has_more or result.capped_older
            # AND THE NEWER SIDE (review round 2, F10): a cap that refuses rows on
            # the newer side leaves them beyond the page, so the flag has to say
            # so — ``page.has_newer`` is the reader's pre-cap answer and cannot
            # know about the cap. Measured before this: ``around_id=u0050`` with
            # 450 rows after it served 400 and answered ``has_newer: false`` while
            # 50 newer rows sat inside the request.
            answer["has_newer"] = bool(page.has_newer) or result.capped_newer
            # AN ANCHORED PAGE NEVER CLAIMS ITS OLDEST RUN IS WHOLE: it is a jump
            # window, not a tail cut, so the only honest reading of ``head_cut``
            # here is "a cap dropped rows from this window".
            answer["head_cut"] = result.capped
            answer = await self._with_peer_cycle_records(answer, [page], deadline=paint_deadline)
            if journal_order and facts is not None and index_read_model.apply_order(answer, facts):
                return answer
            return (
                await self._journal_order_page(
                    answer, [page], order_ids or [], paint_deadline=paint_deadline
                )
                if journal_order
                else answer
            )

        collected: list[dict[str, Any]] = []
        order_pages: list[Any] = []
        has_more = False
        cursor_missing = False
        cursor = before_id
        # OPT-IN STEP MARKS (``LOP_OPEN_TRACE``): the desktop trace showed
        # ``a.snap.history`` ~1.4 s past its own ``page.read`` rows, and only a
        # per-step split can say which await spends it. Inert when unset.
        step = _OpenFrameSteps(self.session_id)
        index: Any = None
        # Per attempt: (rows prepended, that page's ``has_more``), so a late index
        # can replay where the index-backed read stops (``late_index_stop``).
        page_rows: list[tuple[int, bool]] = []
        index_at_first_page = False
        tail_read = before_id is None and through_id is None and around_id is None
        # ONE STRIP PER ROW PER OPEN (``open_frame.StripMemo``): the hunt below
        # re-cuts the whole of ``collected`` on every attempt and the final cut
        # strips it twice more. Safe because every row here is this request's own
        # row object built by ``_wire_rows`` (its payload may be shared with the
        # page cache, but the memo keys the request's own envelope dict).
        strip_memo = StripMemo(supplements=supplements, diff_bindings=binding_view)
        for attempt in range(OPEN_FRAME_MAX_RAW_PAGES):
            try:
                page = await load_transcript_page(
                    directory,
                    before_id=cursor,
                    # ``through_id`` bounds the FIRST read only: the pages pulled
                    # above it (the head hunt) are strictly older, so re-applying
                    # the bound would be a second cut over rows the caller's own
                    # bound never described.
                    through_id=through_id if not collected else None,
                    # THE PAGE PLUS ITS CONTINUATION, IN ONE READ (QA round 1,
                    # Q3): the reader's own window is sized to the request and a
                    # SMALL request is the case that suffers — at ``limit <= 20``
                    # the raw read is a few dozen rows, so the user-row hunt ran
                    # out of rows it had never asked for and the cut stopped
                    # short. Reading ``limit + OPEN_FRAME_MAX_EXTRA_ROWS`` on every
                    # page costs nothing when the hunt is unnecessary (the page
                    # still serves ``limit`` rows) and makes the bound the same
                    # number the hunt is allowed to spend.
                    limit=limit + OPEN_FRAME_MAX_EXTRA_ROWS,
                    visible_only=True,
                )
            except FileNotFoundError:
                if collected:
                    break
                if opening_cut is not None and tail_read:
                    opening_cut.attempted = opening_cut.absent = True
                # A draft's journal does not exist yet. The empty page is the
                # documented answer (see ``history``), and the frame says its
                # facts are unsupported rather than promising a scan of nothing.
                return {
                    "entries": [],
                    "has_more": False,
                    "cursor_missing": bool(before_id or through_id),
                    "runs": [],
                    "runs_state": "unsupported",
                    "head_cut": False,
                }
            if not collected:
                cursor_missing = page.reconciled
            has_more = page.has_more
            order_pages.append(page)
            rows = self._wire_rows(page.entries, copy=False)
            if not rows:
                break
            collected = rows + collected
            page_rows.append((len(rows), page.has_more))
            if not collected:
                break
            kept, reached = align_page(
                collected,
                limit,
                supplements=supplements,
                memo=strip_memo,
                diff_bindings=binding_view,
            )
            paintable_rows = paintable(
                collected, supplements=supplements, memo=strip_memo, diff_bindings=binding_view
            )
            if (
                reached
                and len(
                    paintable(
                        kept, supplements=supplements, memo=strip_memo, diff_bindings=binding_view
                    )
                )
                >= limit
            ):
                break
            # THE INDEX IS FETCHED AFTER THE FIRST PAGE, DELIBERATELY: the page is
            # what the client asked for and it must not wait behind a scan, while
            # the head hunt is the part that can be called off. With an index in
            # hand the reachability test is one subtraction (see
            # ``open_frame.tail_head_reachable``) and a run too long to reach is
            # left to ``runs`` rather than paid for in bytes.
            # F3: THE SHORTCUT STOPS THE EXTRA HUNT ONLY, AND ONLY ON A TAIL
            # READ. Two ways this was wrong: it ended the read while the page
            # still held FEWER than ``limit`` paintable rows (the ordinary shape
            # of a long live run is a ``tool`` row followed by a
            # ``session_spend.v1`` row per provider round, so one read of ``limit``
            # raw rows can hold half that many painted ones), and it asked about
            # the JOURNAL's last run even when the cursor was a ``before_id`` in
            # the middle of the conversation. A page is owed its ``limit`` rows;
            # the shortcut only decides whether to spend MORE on a head that
            # ``runs`` already describes exactly.
            if (
                attempt == 0
                and index is None
                and before_id is None
                and through_id is None
                and around_id is None
            ):
                index = await self._frame_source(
                    deadline, order_pages, paint_deadline=paint_deadline
                )
                index_at_first_page = index is not None
            if (
                index is not None
                and len(paintable_rows) >= limit
                and before_id is None
                and through_id is None
                and around_id is None
                and not tail_head_reachable(index, limit=limit)
            ):
                break
            if len(paintable_rows) >= limit + OPEN_FRAME_MAX_EXTRA_ROWS:
                # The head hunt's own budget, in ROWS and not pages: past it the
                # page is not aligned and the rows above the limit are ones the
                # cut refuses to serve anyway (see ``align_page``).
                break
            if (
                len(paintable_rows) >= OPEN_FRAME_MAX_ROWS
                or served_bytes(paintable_rows, memo=strip_memo) >= OPEN_FRAME_MAX_BYTES
            ):
                break
            if not page.has_more:
                break
            cursor = str(collected[0].get("id") or "")
            if not cursor:
                break
        step("pages", pages=len(order_pages), rows=len(collected))
        if index is None:
            index = await self._frame_source(deadline, order_pages, paint_deadline=paint_deadline)
            if tail_read and not index_at_first_page:
                # THE INDEX LANDED DURING THE HUNT (#3037 QA, O1; the relay twin
                # carries the same rule): the facts will say ``ready``, so the rows
                # must be the ones the index-backed read serves, not the blind
                # hunt's overshoot the next read takes away.
                stop = late_index_stop(
                    [rows for rows, _more in page_rows],
                    collected,
                    index=index,
                    limit=limit,
                    supplements=supplements,
                    memo=strip_memo,
                    diff_bindings=binding_view,
                )
                if stop is not None and stop < len(page_rows):
                    collected = collected[-sum(rows for rows, _more in page_rows[:stop]) :]
                    has_more = page_rows[stop - 1][1]
                    order_pages = order_pages[:stop]
        if opening_cut is not None and tail_read and order_pages:
            # The first page read EOF. Older contributors can only confirm its
            # generation. Cache copies of one archive needn't share an inode.
            opening_cut.attempted = True
            opening_cut.source_is_plain = order_pages[0].source_is_plain
            opening_cut.signature = index_read_model.page_source(order_pages)
            archive = order_pages[0].archive_generation
            if archive is not None and all(p.archive_generation == archive for p in order_pages):
                opening_cut.archive_generation = archive
        # THE CUT IS APPLIED ONCE, HERE, AND IT IS THE CONTRACT ITSELF: at least
        # ``limit`` paintable rows, starting at a user row when one is in reach,
        # and exactly ``limit`` rows with ``head_reached=False`` when none is. A
        # page whose oldest run is a fragment either way is not made better by
        # extra rows — measured on the S3 fixture, serving the overshoot was 231
        # rows and 264 KB against 100 rows and 114 KB — so the hunt that failed is
        # not paid for, and ``runs`` carries that run's true size instead.
        step("frame_source", index=type(index).__name__)
        index, facts = await self._resolve_frame_source(
            index,
            collected,
            order_pages,
            order_ids or [],
            tail_read,
            deadline,
            paint_deadline=paint_deadline,
        )
        step("resolve", facts=facts is not None)
        kept, reached = align_page(
            collected,
            limit,
            supplements=supplements,
            memo=strip_memo,
            diff_bindings=binding_view,
        )
        result = build_frame(
            kept,
            session_id=self.session_id,
            supplements=supplements,
            memo=strip_memo,
            diff_bindings=binding_view,
            index=index,
            resolved_runs=facts.runs if facts is not None else None,
            runs_state="building",
            has_more=has_more,
            cursor_missing=cursor_missing,
            has_newer=None,
            bounds=(
                page_seq_bounds(
                    index,
                    collected,
                    # A read with NO cursor is the journal's TAIL, so its newest
                    # row is the newest row there is and the run window stays
                    # open at the top — which is what lets the live tail's own
                    # run be stated rather than skipped as an edge case.
                    reaches_eof=(before_id is None and through_id is None and around_id is None),
                )
                if index is not None
                else None
            ),
        )
        answer = self._frame_answer(result)
        if inline_ui:
            attach_journal_inline_ui(
                answer,
                (entry for page in order_pages for entry in page.entries),
                provider_login=inline_ui_provider_login,
                image_grid=inline_ui_image_grid,
            )
            answer = strip_durable_inline_ui_nulls(
                fit_optional_carrier(
                    answer,
                    provider_login=inline_ui_provider_login,
                    image_grid=inline_ui_image_grid,
                    fit_base=strip_durable_inline_ui_nulls,
                    fits=lambda candidate: len(json.dumps(candidate, separators=(",", ":")))
                    <= OPEN_FRAME_MAX_BYTES,
                )
            )
        # A cut that DROPPED rows the read had already fetched still owes the
        # client a "there is more above this page": ``has_more`` describes the
        # page served, never the reads behind it, and a reader that trimmed rows
        # above the cut would otherwise be told the conversation starts there.
        trimmed = len(kept) < len(collected)
        answer["has_more"] = has_more or result.capped or trimmed
        # F2: ``head_cut`` IS COMPUTED FROM WHAT WAS SERVED, AFTER THE CAPS.
        # ``reached`` describes ``collected``, and ``build_frame`` may then have
        # dropped the oldest rows — the page's user row first — so a page could
        # report ``head_cut: false`` while its oldest run WAS cut by the cap. That
        # is the one reading a client acts on (it stops walking and condenses the
        # page's oldest run from the rows it holds), which makes the false answer
        # worse than no answer.
        answer["head_cut"] = (not reached or result.capped) and answer["has_more"]
        step("build", entries=len(answer.get("entries") or ()))
        answer = await self._with_peer_cycle_records(answer, order_pages, deadline=paint_deadline)
        step("peer_cycle", records="peer_cycle_display_records" in answer)
        if journal_order and facts is not None and index_read_model.apply_order(answer, facts):
            step("journal_order", source="facts")
            return answer
        if journal_order:
            answer = await self._journal_order_page(
                answer, order_pages, order_ids or [], paint_deadline=paint_deadline
            )
            step("journal_order", source="page", state=answer.get("journal_order_state"))
        return answer

    @staticmethod
    def _wire_rows(entries: Any, *, copy: bool = True) -> list[dict[str, Any]]:
        """Journal rows as the wire states them, oldest first.

        THE ONE SPELLING of a local row on this plane: the same
        ``{id,ts,type,payload}`` envelope plus the ``ts_source: "entry"`` stamp
        every other local read carries, filtered by the same
        :func:`visible_transcript_rows` predicate. A second reader would be a
        second vocabulary for one screen.

        ``copy=False`` IS FOR THE OPEN FRAME ONLY, and it hands back rows whose
        payloads ARE the shared page-cache objects. Its one caller strips those
        rows (``open_frame.strip_entry`` takes a ``dict(payload)`` before it
        touches a key) and deep-copies only the rows it serves, in
        :meth:`_frame_answer`. Why (openframe-cpu, 2026-10-31): copying the whole
        raw page here was 4.6 ms of a ~9 ms warm open on a 36 MB journal, because
        a ``limit=100`` open reads 200 raw rows (2.3 MB) and the strip then drops
        most of those bytes — checkpoint, compaction and replay material nobody
        paints. A caller that edits a row in place must keep the default.
        """
        return visible_transcript_rows(
            [
                {
                    "id": entry.id,
                    "ts": entry.ts,
                    "type": entry.type,
                    "payload": _json_copy(entry.payload) if copy else entry.payload,
                    "ts_source": "entry",
                }
                for entry in entries
            ]
        )

    async def _frame_source(
        self, deadline: float, pages: list[Any], *, paint_deadline: float | None = None
    ) -> Any:
        """Resident first, then witnessed tail summary; fallback keeps its wager.

        A summary only guides the head hunt. It never authorizes suppressing a
        refresh for a later failed selection or pretending the whole index exists.

        THE SUMMARY READ IS BOUNDED BY THE FIRST FRAME'S DEADLINE (``paint_deadline``,
        set only for the snapshot's embedded page). It is a SQLite read on a
        worker thread and was awaited in full: on the operator's v0.102.2
        desktop it measured up to 1,178 ms on one 3.2 s open (session
        7c8130c573dd) against a 120 ms ``OPEN_FRAME_SNAPSHOT_BUDGET_S``. Past the
        deadline the frame proceeds with no index -- the head hunt's existing
        blind path and ``runs_state='building'`` -- and the follow-up ``/history``
        (``paint_deadline=None``) waits for the summary and carries the facts.
        No refresh is started on that timeout: the summary EXISTS, it was only
        slow, and a full scan would cost far more than the read it replaces.
        """
        source = index_read_model.page_source(pages)
        resident = transcript_index.fresh_resident(self.root, self.session_id)
        if resident is not None:
            expected = (
                resident.sig.get("inode"),
                resident.sig.get("size"),
                resident.sig.get("mtime"),
            )
            return resident if source == expected else None
        step = _OpenFrameSteps(self.session_id)
        # Large journals also accept a companion the journal has grown past by
        # run-neutral rows (``index_read_model._prefix_tail``; see
        # ``_journal_order_page``'s "LARGE JOURNALS STAY ON THE COMPANION").
        finished, projected = await _bounded_frame_read(
            paint_deadline,
            index_read_model.summary,
            self.root,
            self.session_id,
            source,
            executors=self._executors,
            prefix_ok=transcript_index.companion_first(self.root, self.session_id),
        )
        if not finished:
            step("frame_source.summary", state="deadline")
            return None
        step("frame_source.summary", state=projected.state)
        if projected.state == "ready":
            return projected.value
        index = await self._frame_index(deadline)
        step("frame_source.index_wait", found=index is not None)
        return index

    async def _resolve_frame_source(
        self,
        candidate: Any,
        collected: list[dict[str, Any]],
        pages: list[Any],
        order_ids: list[str],
        reaches_eof: bool,
        deadline: float,
        *,
        paint_deadline: float | None = None,
    ) -> tuple[Any, Any]:
        """Materialize selected facts before build_frame, on an existing worker hop.

        THE ``frame_facts`` HOP IS BOUNDED BY THE FIRST FRAME'S DEADLINE, as
        ``_frame_index`` and the proof join already are. It was the one
        open-frame await with no bound: on the operator's v0.102.2 desktop
        (21 sidebar opens, ``LOP_OPEN_TRACE``) ``a.hist.resolve`` on the summary
        path measured median 88 ms and max 818 ms, against a 120 ms
        ``OPEN_FRAME_SNAPSHOT_BUDGET_S`` it was supposed to share. Past the
        deadline the frame answers with no facts -- the ``building`` shape it
        already serves for a cold index -- and the standalone ``/history``
        that follows (``paint_deadline=None``) waits for the read and carries
        them. No ``_frame_index`` wait follows a timeout: the budget is spent,
        and starting a full refresh scan for a summary that exists would cost
        more than the read it abandons.
        """
        source = index_read_model.page_source(pages)
        if isinstance(candidate, index_read_model.FrameSummary):
            finished, result = await _bounded_frame_read(
                paint_deadline,
                index_read_model.frame_facts,
                self.root,
                self.session_id,
                executors=self._executors,
                collected_ids=[row["id"] for row in collected],
                reaches_eof=reaches_eof,
                order_ids=order_ids,
                source=source,
                prefix_ok=transcript_index.companion_first(self.root, self.session_id),
            )
            if not finished:
                return None, None
            if result.state == "ready":
                return None, result.value
            # Summary success is NOT selection success. Corruption/races use the
            # original admitted wait rather than stranding a fallback joiner.
            candidate = await self._frame_index(deadline)
        if candidate is not None:
            expected = (
                candidate.sig.get("inode"),
                candidate.sig.get("size"),
                candidate.sig.get("mtime"),
            )
            if source != expected:
                candidate = None
        return candidate, None

    async def _frame_index(self, deadline: float) -> Any:
        """The index this frame's run facts come from, or ``None``.

        TWO BOUNDED STEPS, and neither of them scans unboundedly on the open path
        (docs/DESKTOP_API.md §"The open frame"):

        1. an index already RESIDENT and current for the journal's stat (two
           ``stat`` calls, no I/O);
        2. otherwise a refresh, awaited only for WHAT IS LEFT of the read's own
           deadline (``open_frame.OPEN_FRAME_SNAPSHOT_BUDGET_S``, measured from
           the request reaching the bridge). The wait is spent out of the SAME
           budget as the page read, never on top of it: the renderer still has to
           paint in the 300 ms wall, and a slow index must degrade the frame's
           facts rather than the first paint. Past the deadline the answer is
           ``building``, the refresh runs on, and the next frame — or the
           ``/history`` that follows inside the same open — carries the facts.

        The refresh task is REGISTERED either way, which makes that follow-up
        read cheap. During a desktop events open the index module's paint hold
        postpones a cold full scan that cannot fit its existing first-paint
        budget until the snapshot has been written; a deferred task -- or a
        running one paused for that same hold -- is not awaited here (it cannot
        finish while this request owns the hold). With
        no hold -- standalone history, TUI or mobile -- scheduling is unchanged.
        """
        from local_operator.session import transcript_index as index_module

        index = index_module.fresh_resident(self.root, self.session_id)
        if index is not None:
            return index
        try:
            # Priced against THIS request's budget (the snapshot budget), not the
            # manifest's longer first-paint wait: a stale index whose hydration
            # or scan cannot land inside 120 ms must not start its GIL-heavy
            # decode beside the frame being built; it waits for the paint hold
            # like any other unpayable refresh.
            task, _started = _start_index_refresh(
                self.root, self.session_id, snapshot_budget=True, executors=self._executors
            )
        except Exception:  # noqa: BLE001 — a refresh is an optimisation, not the answer
            logger.debug("open frame: refresh start failed", exc_info=True)
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        if index_module.refresh_paused_for_paint(
            self.root, self.session_id, wait_s=OPEN_FRAME_SNAPSHOT_BUDGET_S
        ):
            # A cold, unpayable scan waiting on the paint hold this very open
            # owns (``transcript_index``'s "The paint hold"), or one already
            # running that pauses for that hold ("ITS OWN OPEN TOO" -- the warm
            # re-open of a conversation still being indexed): either way it
            # cannot land before the snapshot is written, so waiting here would
            # spend the budget idle for the same ``building`` answer.
            return None
        done, _pending = await asyncio.wait({task}, timeout=remaining)
        if task not in done:
            return None
        try:
            return task.result()
        except Exception:  # noqa: BLE001 — a failed scan is an absent fact, not an error
            logger.debug("open frame: refresh failed", exc_info=True)
            return None

    @staticmethod
    def _order_descriptor(entry: dict[str, Any]) -> dict[str, Any]:
        payload = entry.get("payload") or {}
        details = payload.get("details") or {}
        return {
            "id": entry["id"],
            "type": entry.get("type"),
            "role": payload.get("role"),
            "tool_call_id": payload.get("tool_call_id"),
            "anchor": details.get("anchor") if isinstance(details, dict) else None,
        }

    def _apply_journal_order(
        self, answer: dict[str, Any], source: tuple[int, int, float] | None, ids: list[str]
    ) -> bool:
        from local_operator.session.transcript_index import apply_journal_order

        return apply_journal_order(self.root, self.session_id, answer, source, ids)

    async def _journal_order_page(
        self,
        answer: dict[str, Any],
        pages: list[Any],
        ids: list[str],
        *,
        paint_deadline: float | None = None,
    ) -> dict[str, Any]:
        """Answer ``journal_order`` from the cheapest source that can prove it.

        THREE SOURCES, IN ORDER, and the order is the contract:

        1. the RESIDENT index — the derivation authority, two stats, and the only
           source that costs nothing when the process already holds this journal;
        2. the PERSISTED companion — the projection of that same derivation, read
           in the caller's worker hop. Only opened once (1) has declined, so a
           process that already holds the index never pays for it;
        3. today's policy — a background correction and ``building``/``unavailable``
           — through :meth:`_journal_page`, which owns that answer.

        WARMTH IS THE WHOLE POINT. Before this, source (2) did not exist for this
        flag: ``journal_order=1`` without ``open_frame=1`` reached the resident
        join alone, so a renderer's FIRST paint on a session the process had not
        indexed answered ``building`` and reconciled a moment later — the
        after-paint change the capability exists to remove. Serving it from the
        companion is what makes the answer final on the first frame.

        A COMPANION ANSWER ALSO ARMS THE RESIDENT SCAN, and that is not bookkeeping.
        Source (3) started one as a side effect: a page that answered ``building``
        began the correction, so from the NEXT read on the resident join answered
        and the companion was never opened again. A page answered from (2) never
        enters that branch, so without this the poll loop opens the companion on
        every request forever — measured on a 36.5 MB journal, 25 identical reads:
        25/25 companion opens and no resident index ever, against 1/25 and a
        resident index from poll 1 once the scan is armed, which is what base
        converges onto. Same singleflight, not awaited, and only when nothing is
        resident: no scan is added to this request's latency and none is started
        twice.

        THE COMPANION READ IS BOUNDED BY THE FIRST FRAME'S DEADLINE
        (``paint_deadline``, set only for the snapshot's embedded page), exactly as
        ``_frame_source``'s summary and ``_resolve_frame_source``'s ``frame_facts``
        hops are (#3904). It was the one open-frame worker hop still awaited in
        full: on the operator's v0.106.7 desktop (13 traced sidebar opens,
        ``LOP_OPEN_TRACE``, 2026-11-17) ``a.hist.journal_order`` reached 1,547 and
        3,081 ms on a 743 MB / 134k-entry journal while the whole frame's budget is
        ``OPEN_FRAME_SNAPSHOT_BUDGET_S`` (120 ms); across 146 ``ready`` answers
        the read was median 1.7 ms, p90 34 ms, max 3,429 ms — a cheap read with a
        multi-second tail (SQLite contention, a cold page cache under swap).

        A companion that answers INSIDE what is left of the deadline is still
        used, so the common open keeps a final order on first paint. Past it the
        frame answers source (3) — ``building`` plus the existing
        ``_order_correction`` singleflight, whose ``start_refresh`` is also the
        resident scan a companion answer would have armed — and the renderer
        RECONCILES the order after first paint from the ``journal_order`` events
        that correction publishes. That after-paint change is the accepted price:
        a conversation on screen in ~100 ms that settles its order a moment later
        beats one held blank for seconds. The abandoned read keeps running on its
        worker (a thread cannot be cancelled) and ``_bounded_frame_read`` retrieves
        its outcome; it is not retried here. A standalone ``/history``
        (``paint_deadline=None``) still waits for the companion in full.

        LARGE JOURNALS STAY ON THE COMPANION (``transcript_index.companion_first``,
        ADR ``docs/design/transcript-index-off-process.md`` step 2). Two changes,
        both only above ``COMPANION_FIRST_MIN_BYTES``:

        * the companion may answer for a journal that has GROWN since it was
          published (``prefix_ok``, the append-prefix rule in
          ``index_read_model._extends``) whenever every row asked about lies in
          the covered prefix; a page reaching an appended row still falls to (3);
        * a companion answer does NOT arm the resident scan. For these journals
          that "warm" is a whole-index hydration on serve's GIL (~1.1 s for the
          808 MB anchor) that the 4-slot resident LRU evicts again as soon as the
          operator switches across more than four large conversations -- so it
          was re-paid on most opens. Re-opening the companion is the cheaper
          steady state (a page-bounded SQLite read), which is the trade the
          25/25-reopen measurement above did NOT have to weigh at 36.5 MB.
        """
        ids = list(dict.fromkeys(ids))
        source = index_read_model.page_source(pages)
        if self._apply_journal_order(answer, source, ids):
            return answer
        large = transcript_index.companion_first(self.root, self.session_id)
        finished, projected = await _bounded_frame_read(
            paint_deadline,
            index_read_model.order_facts,
            self.root,
            self.session_id,
            executors=self._executors,
            collected_ids=[row["id"] for row in answer["entries"]],
            order_ids=ids,
            source=source,
            prefix_ok=large,
        )
        if not finished:
            _OpenFrameSteps(self.session_id)("journal_order.companion", state="deadline")
            return self._journal_page(answer, pages, ids)
        if projected.state == "ready" and index_read_model.apply_order(answer, projected.value):
            if not large:
                self._warm_resident_scan()
            return answer
        # A missing, stale, corrupt or unsupported projection is NOT an error: the
        # policy below is exactly what an absent companion answered before this
        # existed, so an older store degrades to today's behaviour.
        return self._journal_page(answer, pages, ids)

    def _warm_resident_scan(self) -> None:
        """Arm the resident index a companion answer skipped, and never wait on it.

        THE SAME SINGLEFLIGHT the ``building`` branch calls from inside
        :meth:`_journal_page` (``_order_correction``): a refresh already in flight
        is joined rather than started again, and one that has already landed is
        left alone — ``fresh_resident`` answers that from its own dict, and the
        two branches are not the same thing: the lookup alone is paid only when
        the dict holds no entry, while a PRESENT entry pays the two ``stat``
        calls whether it is fresh (returned) or stale (still ``None``). It never
        scans. Nothing is awaited:
        this request's page is already complete, and the point of arming the scan
        is the NEXT request, which then answers from the resident join instead of
        reopening the companion.

        THE TASK'S FAILURE IS RETRIEVED, not swallowed. This caller owns no await
        on it — that is the whole point — and ``start_refresh``'s own wrapper
        logs and RE-RAISES, so an unobserved failure surfaces as a second,
        misleading traceback at GC (``Task exception was never retrieved``) long
        after the page that armed it. The same guard sits at this file's other
        no-wait sites (the attention refresh and the peer display's index warm);
        the ``except`` below covers only a SYNCHRONOUS refusal to start.
        """
        from local_operator.session import transcript_index

        try:
            if transcript_index.fresh_resident(self.root, self.session_id) is not None:
                return
            # Under a live paint hold (an open frame is being built right now)
            # this refresh is priced against that frame's snapshot budget; see
            # ``_start_index_refresh``. Outside one the manifest's wait still
            # applies.
            task, _started = _start_index_refresh(
                self.root, self.session_id, executors=self._executors
            )
            task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        except Exception:  # noqa: BLE001 — an optimisation, never the answer
            logger.debug("journal order: resident warm could not start", exc_info=True)

    def _journal_page(
        self,
        answer: dict[str, Any],
        pages: list[Any],
        ids: list[str],
    ) -> dict[str, Any]:
        """Opt-in source facts, from a single verified page/index view only.

        A cold/stale index starts the existing background singleflight and a
        coalesced metadata correction. No scan blocks a page or live callback.
        Extra ids name already-loaded rows outside this page, never a new read
        service; their count/string bounds cap the response and source remains
        THIS session. Missing ids are explicitly unknown.

        THE COMPANION IS NOT TRIED HERE. It is
        :meth:`_journal_order_page`'s own door, because that method must also arm
        the resident scan once a projection has served the page. This one keeps
        its own policy for what a page with no provable source answers.
        """
        ids = list(dict.fromkeys(ids))
        sources = [page.source_signature for page in pages]
        source = sources[0] if sources and all(s == sources[0] for s in sources) else None
        if self._apply_journal_order(answer, source, ids):
            return answer
        self._schedule_order_correction(answer, source=source, extra_ids=ids)
        return answer

    def _schedule_order_correction(
        self,
        answer: dict[str, Any],
        *,
        source: tuple[int, int, float] | None,
        extra_ids: Sequence[str],
    ) -> bool:
        """Set fallback ``journal_order_state`` and arm coalesced correction.

        Shared by raw :meth:`_journal_page` and condensed
        :meth:`_condensed_history` when a page cannot carry final coordinates
        on the first response. Sets ``journal_order_state`` to ``"building"``
        when ``source`` proves what was read or ``"unavailable"`` otherwise,
        queues served entries plus ``extra_ids`` under that witness, enforces
        the 4096-entry overflow bound, and starts the singleflight
        ``_order_correction`` task unless the bridge is already closing.

        Returns ``True`` when ``_order_correction`` owns the background refresh
        (newly started or already in flight), and ``False`` when no correction
        task was armed (closing or overflowed to ``reconcile: True``).
        """
        from local_operator.session import transcript_index

        answer["journal_order_state"] = "building" if source is not None else "unavailable"
        if self._closing:
            return False
        for row in answer["entries"]:
            self._order_pending[row["id"]] = (self._order_descriptor(row), source)
        for id_ in dict.fromkeys(extra_ids):
            self._order_pending.setdefault(id_, ({"id": id_}, source))
        if len(self._order_pending) > 4096:
            self._order_pending.clear()
            self.publish("event", {"type": JOURNAL_ORDER_EVENT, "reconcile": True})
            return False
        if self._order_correction is None or self._order_correction.done():

            async def correct() -> None:
                try:
                    if (
                        transcript_index.companion_first(self.root, self.session_id)
                        and await self._companion_order_correction()
                    ):
                        return
                    # Same budget rule as the resident warm: an open frame is in
                    # flight under its paint hold, so this correction's refresh
                    # must not start a GIL-heavy hydration beside that frame.
                    task, _ = _start_index_refresh(
                        self.root, self.session_id, executors=self._executors
                    )
                    await asyncio.shield(task)
                    if self._closing:
                        return
                    index = transcript_index.fresh_resident(self.root, self.session_id)
                    rows = []
                    pending, self._order_pending = self._order_pending, {}
                    if index is None or not index.journal_generation:
                        self.publish("event", {"type": JOURNAL_ORDER_EVENT, "reconcile": True})
                        return
                    expected = (
                        index.sig.get("inode"),
                        index.sig.get("size"),
                        index.sig.get("mtime"),
                    )
                    mismatch = False
                    for id_, (descriptor, original) in pending.items():
                        if original != expected:
                            mismatch = True
                            continue
                        seq = index.journal_rows.get(id_)
                        if seq is not None:
                            rows.append({**descriptor, "journal_seq": seq})
                    # Keep an assistant's newly known coordinate with its exact
                    # source opening user's coordinate. Plain 128-row slicing
                    # could put A in front of a held U (or split a pair at 127).
                    # Only the signature-verified rows above may gain this
                    # dependency; the helper does no scan/authority promotion.
                    for batch in transcript_index.journal_order_correction_batches(index, rows):
                        self.publish(
                            "event",
                            {
                                "type": JOURNAL_ORDER_EVENT,
                                "journal_generation": index.journal_generation,
                                "rows": batch,
                            },
                        )
                    if mismatch:
                        self.publish("event", {"type": JOURNAL_ORDER_EVENT, "reconcile": True})
                except Exception:  # noqa: BLE001 - source failure is no authority
                    logger.debug("desktop journal-order correction failed", exc_info=True)
                    self._order_pending.clear()
                    if not self._closing:
                        self.publish("event", {"type": JOURNAL_ORDER_EVENT, "reconcile": True})

            self._order_correction = asyncio.create_task(correct())
        return True

    async def _companion_order_correction(self) -> bool:
        """Publish the pending journal-order coordinates from the companion.

        ``True`` when every pending row was answered (events published, rows
        consumed); ``False`` leaves ``_order_pending`` untouched for base's
        resident correction, which then runs exactly as before.

        WHY, MEASURED (ADR ``docs/design/transcript-index-off-process.md`` step
        2; real-path rig on this PR, 6 x 70 MB journals at load 40-100): on a
        loaded host the 120 ms first-frame budget is spent before the companion
        reads start, so most opens of a large journal answered ``building`` and
        this correction's ``start_refresh`` re-hydrated the whole index on
        serve's GIL -- 6 ``index.refresh_start`` per six-session pass, every
        pass, because the 4-slot resident LRU evicts across the switch. The
        correction is after paint and owes no deadline, so it can afford the
        page-bounded SQLite read the frame could not.

        THE SAME ORDINALS AS THE RESIDENT PATH, NOT ALWAYS THE SAME EVENTS
        (review round 1, m2). Pending rows are grouped by the page source they
        were read under, each group is answered by
        ``index_read_model.order_selection`` under the append-prefix rule, and
        the batches come from the one existing
        ``journal_order_correction_batches``. For a group read under the
        current source the events match the resident path's. For a group read
        under an OLDER source of the same append-only journal the resident path
        publishes ``reconcile`` (its ``original != expected`` rule against one
        index) while this one publishes that group's ``journal_seq`` rows: the
        values are the ones a reconcile would re-fetch, because an append never
        renumbers a covered row. A group the companion cannot prove -- missing,
        stale past a visible append, corrupt -- fails the attempt and the
        caller falls to the resident path for what is still pending.

        ROWS ADDED WHILE THIS AWAITS ARE ANSWERED TOO (review round 1, m1). A
        page that queues pending rows while this task is in flight starts no
        task of its own (``_order_correction`` is not done), so this loops
        until a pass finds nothing new. Each pass consumes only the entries it
        answered; a later pass that cannot prove its group returns ``False``,
        leaving exactly the unanswered entries to the resident path.
        """
        answered_before = False
        while True:
            pending = dict(self._order_pending)
            if not pending:
                return answered_before
            groups: dict[Any, list[str]] = {}
            for id_, (_descriptor, original) in pending.items():
                if original is None:
                    return False
                groups.setdefault(original, []).append(id_)
            answered: list[tuple[Any, list[dict[str, Any]]]] = []
            for original, ids in groups.items():
                result = await run_background(
                    self._executors,
                    index_read_model.order_selection,
                    self.root,
                    self.session_id,
                    order_ids=ids,
                    source=original,
                    prefix_ok=True,
                )
                if result.state != "ready" or not result.value.journal_generation:
                    return False
                selection = result.value
                rows = [
                    {**pending[id_][0], "journal_seq": selection.journal_rows[id_]}
                    for id_ in ids
                    if id_ in selection.journal_rows
                ]
                answered.append((selection, rows))
            if self._closing:
                return True
            for id_, value in pending.items():
                if self._order_pending.get(id_) is value:
                    del self._order_pending[id_]
            for selection, rows in answered:
                for batch in transcript_index.journal_order_correction_batches(selection, rows):
                    self.publish(
                        "event",
                        {
                            "type": JOURNAL_ORDER_EVENT,
                            "journal_generation": selection.journal_generation,
                            "rows": batch,
                        },
                    )
            answered_before = True

    async def _peer_source_read(
        self,
        *,
        source_read: str,
        order_ids: list[str],
        expected_generation: str | None,
    ) -> dict[str, Any]:
        """One typed source purpose against the OWNER's index, through the relay.

        THE OWNER'S ANSWER IS ALREADY THE CONTRACT'S OWN SHAPE (the frozen
        four-key envelope plus source facts), so a successful reply is passed
        through whole — but only behind the per-response ACK. A reply without
        ``peer_journal_source: true`` is not a complete result: an older owner
        relay answers its familiar page, which this method must never surface
        as source facts, so it degrades to today's ``unsupported`` with no
        source keys. A ``building`` metadata answer arms the coalesced
        availability flight — the wake that settles it — exactly as on the
        page path. ``availability`` never rides this door (it is
        ``_source_availability_flight``'s own internal wait).

        BLOCKING hop, run off the loop by the caller's ``to_thread`` (this
        method awaits that thread).
        """
        from local_operator.network.projection import peer_source_read

        device_id = str(getattr(self.remote_row, "owner_device", "") or "")
        if not device_id:
            return {
                "entries": [],
                "has_more": False,
                "cursor_missing": True,
                "has_newer": None,
                "journal_order_state": "unsupported",
            }
        witness = self._source_witness()
        answer = await asyncio.to_thread(
            peer_source_read,
            self.root,
            device_id=device_id,
            session_id=self.session_id,
            purpose=source_read,
            order_ids=order_ids,
            expected_generation=expected_generation,
        )
        if (
            not self._source_witness_current(witness)
            or not isinstance(answer, dict)
            or answer.get("peer_journal_source") is not True
        ):
            if self._source_witness_current(witness):
                self._note_source_availability("unsupported")
            return {
                "entries": [],
                "has_more": False,
                "cursor_missing": True,
                "has_newer": None,
                "journal_order_state": "unsupported",
            }
        return self._source_answer(answer, witness)

    def _source_witness(self) -> tuple[str, AttachClient | None, int]:
        """Bind this wave to the current source and existing attach connection.

        A stopped owner has no attach client; its owner ID still distinguishes
        the stored source. No transport/cache is added to obtain this witness.
        """
        owner = str(getattr(self.remote_row, "owner_device", "") or "")
        client = self._owner_connection()
        if owner != self._source_wait_owner or client is not self._source_wait_client:
            self._source_wait_owner = owner
            self._source_wait_client = client
            self._stand_down_source_wave()
        return owner, client, self._source_wait_wave

    def _source_witness_current(self, witness: tuple[str, AttachClient | None, int]) -> bool:
        if self._closing:
            return False
        owner, client, wave = self._source_witness()
        return owner == witness[0] and client is witness[1] and wave == witness[2]

    def _stand_down_source_wave(self) -> None:
        # Invalidate BEFORE cancellation: to_thread may finish after cancellation,
        # and a stale success must not clear a newer source's failed-wave latch.
        self._source_wait_wave += 1
        self._source_wait_failed = False
        if (
            self._source_wait_task is not None
            and self._source_wait_task is not asyncio.current_task()
        ):
            self._source_wait_task.cancel()
        self._source_wait_task = None

    def _source_answer(
        self, answer: dict[str, Any], witness: tuple[str, AttachClient | None, int]
    ) -> dict[str, Any]:
        """Settle only the current negotiated wave, never manufacture facts.

        The timeout already emitted its ONE reconcile event. Later explicit
        reads may retry, but cannot promise progress without a live wave. Keep
        bodies/cursors/ACK/proven coordinates byte-for-byte; only building's
        availability vocabulary changes. A real ready read recovers the wave.
        """
        if not self._source_witness_current(witness):
            return answer
        state = answer.get("journal_order_state")
        if isinstance(state, str):
            self._note_source_availability(state)
        if state == "building" and self._source_wait_failed:
            return {**answer, "journal_order_state": "unavailable"}
        return answer

    def _note_source_availability(self, state: str) -> None:
        """Arm, stand down or SKIP the peer availability wait for this wave.

        ``ready`` stands the wave down (a later rewrite may arm a new one);
        ``building`` arms ONE flight — coalesced while one is in flight, and
        NOT re-armed after a failed wave until a ready answer arrives.
        ``unsupported`` invalidates negotiation and its old flight; neither it
        nor ``unavailable`` arms anything. Retrying per render would be the
        token poll this lane exists to remove.
        """
        self._source_witness()
        if self._closing:
            return
        if state in {"ready", "unsupported"}:
            self._stand_down_source_wave()
            return
        if state != "building":
            return
        if self._source_wait_task is not None and not self._source_wait_task.done():
            return
        if self._source_wait_failed:
            return
        self._source_wait_task = asyncio.create_task(self._source_availability_flight())

    async def _source_availability_flight(self) -> None:
        """One bounded wait for the owner's index, then the coalesced wake.

        The wait is the owner relay's DEFERRED availability lane: one
        dispatcher-level continuation that joins the owner's existing index
        refresh and answers when the bound expires or the index is resident.
        Nothing here holds a runtime, a lease or the shared slow workers — a
        deliberately STOPPED owner is served by the same lane, which is the
        point of a stored read.

        PUBLISHED ONLY AFTER RECHECKING THIS BRIDGE. The wait awaited, so the
        bridge may have closed and the row's placement may have moved (a
        handoff to another device); a wake then would point a renderer at a
        source it no longer reads. The subscription-level declaration
        (``peer_journal_source``) is the final gate, applied when the frame is
        handed to each reader. A READY answer publishes a METADATA-ONLY
        ``journal_order_ready`` — no rows, no generation: availability is not
        generation authority (the authoritative read mints the domain, and an
        unverified generation in a wake would be adopted by comparison rules
        that exist to stop exactly that). A timeout or failure publishes the
        explicit reconcile correction instead of leaving ``building`` with a
        dead flight, and the failed wave is not retried until the state moves.
        """
        from local_operator.network.projection import peer_source_availability

        witness = self._source_witness()
        device_id = witness[0]
        state: str | None = None
        try:
            if device_id:
                state = await asyncio.to_thread(
                    peer_source_availability,
                    self.root,
                    device_id=device_id,
                    session_id=self.session_id,
                )
        except Exception:  # noqa: BLE001 — a failed wait is an honest not-ready
            state = None
        if not device_id or not self._source_witness_current(witness):
            # Recheck BEFORE any latch write: a moved/reconnected/closed bridge,
            # or a ready read that overtook this wait, owns a different wave.
            return
        if state == "unsupported":
            # The relay rechecks grant/link/session after its wait. A refusal
            # cannot become a supported-but-unavailable source at this door.
            self._stand_down_source_wave()
            return
        self._source_wait_failed = state != "ready"
        if state == "ready":
            self.publish("event", {"type": JOURNAL_ORDER_EVENT, "peer_source": True})
        else:
            self.publish(
                "event", {"type": JOURNAL_ORDER_EVENT, "reconcile": True, "peer_source": True}
            )

    async def _with_peer_cycle_records(
        self, answer: dict[str, Any], pages: list[Any], *, deadline: float | None = None
    ) -> dict[str, Any]:
        """Join display-only proof for this selected page, never model context.

        THE READ PATH PAYS NO SCAN. This method used to build ``Transcript(self.root
        / "sessions" / self.session_id)`` purely to hand its ``directory`` to
        ``discover_records``, and then let that function ``refresh_index``: the
        first eagerly replays the WHOLE journal in its constructor (70,353 rows /
        485 MB measured at 6.6-8.9 s on the operator's store) and the second
        re-reads and re-parses the whole cache JSON (45 MB, 1.5-2.5 s), both
        synchronously on the event loop, for every snapshot and every page --
        while the two only ever needed the directory.

        Now the page's own candidates are derived FIRST from the rows this read
        already selected: a page with no ``eval``/``no_reply`` assistant tool
        call owes no proof, so it performs no journal, index or cache I/O at all.
        A page that does have candidates takes the index module's existing
        hot-path door -- ``fresh_resident`` for a CURRENT index (two stats), and
        ``start_refresh`` (single-flight, runs the build in a thread) when there
        is none. A cold read answers with the EXPLICIT empty partition naming
        those candidates ("no proof yet"), never a missing key: the key's absence
        means "this page owes none", and a client that conflated the two could
        not tell a cold index from a page with nothing to prove. The next read,
        once that build settles, carries the records. ``refresh_index`` is never
        called here, so a cold 1.5-2.5 s cache parse can no longer sit on the
        event loop. The byte budget and both overflow/refusal shapes are
        unchanged.

        ``deadline`` BOUNDS THE ARCHIVE READ ON THE FIRST FRAME (the snapshot's
        ``OPEN_FRAME_SNAPSHOT_BUDGET_S``, measured from the request). This join
        was the one await after the page read with no bound at all, so a
        snapshot whose other facts had already degraded to ``building`` could
        still sit on this display-only worker hop (seen once at 183 ms of a
        291 ms ``a.snap.history`` under synthetic backward-paging load; PR
        evidence). Past the deadline the answer is the SAME explicit
        ``unavailable`` partition a cold index gives -- the key is present, so
        "no proof yet" stays distinguishable from "owes none" -- and the
        standalone ``/history`` read (``deadline=None``) still waits and carries
        the records. The discarded read is a pure file read: it is left to
        finish and its exception retrieved, never cancelled mid-I/O.
        """
        from local_operator.harness.peer_cycle_display import (
            candidate_record_ids,
            discover_records,
        )
        from local_operator.session import transcript_index
        from local_operator.session.transcript import _entry_to_message

        selected = {row.get("id") for row in answer.get("entries", ())}
        messages = []
        seen: set[str] = set()
        for page in pages:
            for row in page.entries:
                if row.id in selected and row.id not in seen:
                    seen.add(row.id)
                    message = _entry_to_message(row)
                    if message is not None:
                        messages.append(message)
        if not messages:
            return answer
        candidates = candidate_record_ids(self.session_id, messages)
        if not candidates:
            # THE ZERO-COST DOOR: the shared derivation (``discover_records``
            # uses the same one) says this page owes no proof, so it must not
            # read a journal line or an index byte.
            return answer
        # ``fresh_resident`` is synchronous BY DESIGN and costs two ``stat``
        # calls (see its docstring), so this call needs no thread hop; it is
        # only ever a lookup, never a scan.
        index = transcript_index.fresh_resident(self.root, self.session_id)
        if index is None:
            # No current index: build it off-request and answer with the SAME
            # explicit empty partition the index-unavailable answer always used,
            # naming this page's candidates. A client can then tell "still
            # building" from "this page owes no proof" (which is the key's
            # absence), and the next read finds the resident index and carries
            # the records. The build is single-flight, so concurrent opens share
            # one scan.
            try:
                # Same budget rule as the other open-path starts: if this read
                # is an open frame under its paint hold, price the refresh
                # against the snapshot budget, not the manifest's wait.
                task, _started = _start_index_refresh(
                    self.root, self.session_id, executors=self._executors
                )
                # Retrieve a failed build's exception: this caller owns no await on
                # the task (the whole point is not to wait), and an unobserved
                # failure would surface as a second, misleading traceback at GC.
                task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
            except Exception:  # noqa: BLE001 — a refresh is an optimisation
                logger.debug("peer display: index refresh start failed", exc_info=True)
            records = {"records": [], "remaining": [], "unavailable": candidates, "bytes": 0}
        else:
            baseline = len(json.dumps(answer, ensure_ascii=False).encode())
            budget = max(0, min(512 * 1024, OPEN_FRAME_MAX_BYTES - baseline - 256))
            no_proof_yet = {"records": [], "remaining": [], "unavailable": candidates, "bytes": 0}
            remaining_s = None if deadline is None else deadline - time.monotonic()
            if remaining_s is not None and remaining_s <= 0:
                # Spent before the join began: starting a read only to discard
                # it would queue one more worker hop ahead of the next page.
                records = no_proof_yet
            else:
                # The archive read itself is bounded (<=512 ids, byte-capped) but
                # still file I/O, so it leaves the event loop.
                read = asyncio.ensure_future(
                    run_snapshot(
                        self._executors,
                        discover_records,
                        self.root / "sessions" / self.session_id,
                        messages,
                        self.session_id,
                        max_bytes=budget,
                        index=index,
                    )
                )
                # Attached BEFORE the wait, not in the timeout branch: a request
                # cancelled mid-wait (the viewer navigated away) abandons the read
                # too, and either way nobody else retrieves its exception.
                read.add_done_callback(_log_abandoned_proof_read)
                done, _pending = await asyncio.wait({read}, timeout=remaining_s)
                if read in done:
                    records = read.result()
                else:
                    records = no_proof_yet
            if records is None:
                return answer
        candidate = {**answer, "peer_cycle_display_records": records}
        if len(json.dumps(candidate, ensure_ascii=False).encode()) > OPEN_FRAME_MAX_BYTES:
            # Keep EVERY original row. If even the remaining-ID list cannot
            # fit, expose an explicit refusal/count, never a partial certificate.
            pending = set(records.get("remaining", ())) | set(records.get("unavailable", ()))
            pending.update(record["id"] for record in records.get("records", ()))
            records = {
                "records": [],
                "remaining": [],
                "unavailable": [],
                "state": "page_cap",
                "remaining_count": len(pending),
                "bytes": 0,
            }
            candidate = {**answer, "peer_cycle_display_records": records}
        return candidate

    def _frame_answer(self, result: Any) -> dict[str, Any]:
        """The frame's page as the wire states it, in the existing envelope.

        THE ONE COPY OF THE OPEN FRAME. Its rows come from ``_wire_rows(...,
        copy=False)``, so a stripped row's nested values (content blocks,
        ``details``, tool arguments) are still the page cache's shared objects.
        Copying the SERVED rows here — ``limit`` of them, already stripped —
        restores the never-alias guarantee for everything that leaves the frame,
        at a fraction of copying the raw page. ``_json_copy`` equals the JSON
        round trip, so the bytes cannot differ from the copy-first order.
        """
        return {
            "entries": [_json_copy(entry) for entry in result.entries],
            "has_more": result.has_more,
            "cursor_missing": result.cursor_missing,
            "has_newer": result.has_newer,
            "runs": result.runs,
            "runs_state": result.runs_state,
            "head_cut": result.head_cut,
        }

    async def _remote_history(
        self,
        *,
        before_id: str | None,
        through_id: str | None,
        limit: int,
        entry_times: bool = False,
        open_frame: bool = False,
        journal_order: bool = False,
        order_ids: list[str] | None = None,
        peer_journal_source: bool = False,
    ) -> dict[str, Any]:
        """One page of a PEER's transcript: the wire when it can answer, the
        owner's stored journal when it cannot.

        WHY NOT ``load_transcript_page`` ON THIS DEVICE. That reader opens
        ``<root>/sessions/<id>/transcript.jsonl`` -- which, for a conversation on
        another device, is either ABSENT or a DIFFERENT conversation wearing the
        same id, and painting either one is the single local read
        ``mesh-session-mobility.md`` §3.4 forbids by name. That prohibition is
        about the VIEWER's disk and nothing else, which is why the fallback below
        is not an exception to it: the page it serves is produced by the OWNER's
        own relay out of the OWNER's own journal -- the wire's own source, reached
        over the wire -- so no device ever reads a transcript it does not hold.
        The peer's rows are otherwise already reachable: the attach's canonical
        sync carries the newest display window and the owner serves older pages on
        request, so this projects THAT -- ``AttachedSession.history()``, the same
        list the TUI paints a remote conversation from -- through the entry shape
        the desktop contract already publishes.

        A COLD READ IS NEVER A REFUSAL, and that is the renderer's contract rather
        than leniency: the snapshot beside this page carries the
        ``cold``/``cold_reason``/``attaching`` triple that says WHY there is no live
        state, and the page is the reader's signal to reconcile through
        ``/history`` (which is this method). The attempt below is the SAME bounded
        read envelope the snapshot pays (``READ_ATTACH_BUDGET_S``), and it never
        engages: ``attach_existing`` dials an owner that already exists, so a peer
        with no runtime keeps none -- the desktop's own watch lease is what warms
        one (:meth:`refresh_watch`).

        WHEN THE WIRE CANNOT ANSWER, THE OWNER'S STORED JOURNAL DOES, and the two
        are different sources rather than two spellings of one (design
        ``docs/design/mesh-cold-read-stored-history.md``). The wire answers only
        when a runtime is actually ATTACHED (``is_cold`` false): a session that is
        idle-exited -- or DELIBERATELY STOPPED, which no engage may warm -- has rows
        on the owner's disk and nothing on the wire. Serving those is what makes a
        cold peer read mean something: an empty page then means the OWNER HAS NO
        ROWS, and a page that could not be served says so instead of pretending to
        be empty (:meth:`_peer_stored_history`). The fallback is taken on an
        UNREADABLE read -- ``rows is None``, i.e. this facade is not hydrated, which
        is a different predicate from ``is_cold`` and so also fires on a
        warm-but-unhydrated facade -- or on a COLD facade's empty read. A WARM
        runtime answering with no rows keeps the wire: that is a real answer about a
        conversation that has none.

        ``ts`` IS THE OWNER'S TRUE ENTRY TIME WHERE IT SHIPPED ONE, AND THE SERVE
        TIME ONLY AS THE LEGACY FALLBACK. The wire carries MESSAGES, not journal
        rows, and a message has no entry time of its own: decorating one here with
        the moment this device happened to read it dates the user's own message to
        whenever they opened the window, and stamping zero paints 1970. The owner
        now ships the true time as a ``{entry id: ts}`` join on the display window,
        behind the negotiated ``display-history-entry-times-v1`` capability — that
        DTO is ``extra="forbid"``, so the field may not ride to a viewer that has
        not negotiated it; ``AttachedSession.history_entry_times`` is that join as
        this bridge reads it. Every row says which case it is in ``ts_source``
        (the closed vocabulary in ``server/models/desktop_sessions``; the consumer
        contract is in ``docs/DESKTOP_API.md``):

        * the owner shipped this row's entry time — ``ts`` is that instant,
          ``ts_source: "entry"``;
        * it did not, and THIS renderer declared it reads the vocabulary
          (``entry_ts=1``) — ``ts: null``, ``ts_source: "unstated"``: a row with no
          provable instant, which a consumer orders by position/arrival and
          displays with no time rather than defaulting to zero;
        * it did not, and the renderer did NOT declare it (every older client) —
          the serve-stamp it has always received, ``ts_source: "served"``.

        STORED ROWS CARRY THEIR OWN TIMESTAMPS, and that asymmetry is the point:
        the stored page is journal rows, so ``ts`` is the time the entry was
        written rather than the time it was served — ``ts_source: "entry"`` by
        construction. It is richer than the wire
        projection (``_wire_row_payload``) because it does not have to be poorer:
        the reader merges the two sources by ``id``, and the ids match because the
        wire's message id IS the entry id (``transcript.encode_message_payload``).

        ``open_frame`` RIDES THE **STORED** SOURCE ONLY, AND THAT IS THE DECISION
        this method documents for the whole viewer path (docs/DESKTOP_API.md
        §"The open frame"): the frame's page is the OWNER's build over the
        owner's own journal (``net_session_history`` ->
        ``RelayServer._open_frame_detail``), and the stored-read fallbacks below
        are the only place this bridge speaks to it — the ask travels as the
        key's presence (``projection.peer_stored_history_page``) and the reply's
        ``runs``/``runs_state``/``head_cut`` are surfaced by
        ``_peer_stored_history``. THE LIVE WIRE WINDOW KEEPS TODAY'S SHAPE and
        answers ``runs_state: "unsupported"`` when the flag was asked for, and
        that is a decision rather than an omission: the wire carries MESSAGES,
        which the frame's strip does not even describe (its key list is
        journal-entry shaped); the run facts join a transcript INDEX over a
        journal this device does not hold, so no local derivation could stand in
        for the owner's; and the wire answer is the page the paired state is
        built from, so replacing it with an owner round trip would trade a
        locally-answered read for a hop — to publish facts the stored path
        states anyway. ``unsupported`` is honest for that source: the client
        draws today's page and keeps its own condensation, which is also what an
        owner older than the facts half produces, so no client behaviour is new.
        """
        remote = self.remote
        if remote is None:
            # NO FACADE AT ALL is the same fact as a cold one for this page's
            # purposes: nothing on this device can read the wire, so the owner's
            # stored journal is the only source -- and it does not need a facade.
            if open_trace.enabled():
                open_trace.mark(
                    "a.remote.branch", session=self.session_id, source="stored", facade=False
                )
            return await self._peer_stored_history(
                before_id=before_id,
                through_id=through_id,
                limit=limit,
                open_frame=open_frame,
                **({"journal_order": True, "order_ids": order_ids} if journal_order else {}),
                peer_journal_source=peer_journal_source,
            )
        if remote.is_cold:
            attach_at = time.monotonic()
            with contextlib.suppress(ConnectionError, OSError, TimeoutError):
                await remote.attach_existing(budget=READ_ATTACH_BUDGET_S)
            if open_trace.enabled():
                # THE SECOND ATTACH ATTEMPT (the first is ``acquire``'s): paid
                # only while the facade is still cold after the acquire, and
                # bounded by the same read envelope. Marked separately because
                # "the acquire waited" and "the snapshot waited" are different
                # stretches of the wire's first-frame gap.
                open_trace.mark(
                    "a.remote.attach2",
                    (time.monotonic() - attach_at) * 1000,
                    session=self.session_id,
                    still_cold=remote.is_cold,
                )
        # THE WIRE ANSWERS ONLY WHEN IT CAN ANSWER AT ALL, and there are TWO ways it
        # cannot (agent review round 1, R1-3 — the predicate this comment used to
        # describe was ``is_cold`` alone, which is not the predicate the code runs).
        # ``rows is None`` means the read itself was unreadable: the facade is NOT
        # HYDRATED, which is a different predicate from ``is_cold`` (``_client is
        # None or not connected or not _ready_for_events``) and therefore also fires
        # on a WARM facade whose window has not landed yet. ``cold and not rows`` is
        # the other: a COLD facade's EMPTY window is not an answer about the
        # conversation -- it never received one, and its local replay is refused for
        # a remote placement (the empty rows at §3.4's refusal) -- while a WARM one's
        # empty window IS the answer "the owner has no rows", and stays on the wire.
        # ``cold`` is read AFTER the bounded attach above, which is what keeps a
        # live-but-unattached owner -- the case the attach can still rescue -- on the
        # wire.
        cold = remote.is_cold
        # A window kept from a stream that has ended is not an answer for this
        # reader (:meth:`_view_is_retained`): unread, so the owner is asked.
        rows = (
            self._remote_rows(remote, before_id=before_id, through_id=through_id)
            if self._may_serve(remote)
            else None
        )
        stored = rows is None or (cold and not rows)
        if open_trace.enabled():
            open_trace.mark(
                "a.remote.branch",
                session=self.session_id,
                source="stored" if stored else "wire",
                cold=cold,
                rows=len(rows) if rows is not None else None,
            )
        if rows is None or (cold and not rows):
            return await self._peer_stored_history(
                before_id=before_id,
                through_id=through_id,
                limit=limit,
                open_frame=open_frame,
                **({"journal_order": True, "order_ids": order_ids} if journal_order else {}),
                peer_journal_source=peer_journal_source,
            )
        source_state: str | None = None
        source_witness = self._source_witness() if journal_order and peer_journal_source else None
        if journal_order and peer_journal_source:
            # A cold ready page installs the owner's domain in the renderer.
            # Once the facade hydrates, its uncoordinated wire window cannot
            # answer off-page repair IDs: prefer the SAME witnessed stored read
            # even while warm. Only ready owner truth may replace this window;
            # old/building/unservable owners keep the exact legacy wire page.
            #
            # THE COMPLETE DECLARATION IS THE GATE (see the projection's own
            # note): without it this preference is not taken at all — the
            # installed UI sends journal_order without the new declaration, and
            # its peer pages must stay byte-identical unsupported rather than
            # activate ordering with no negotiated wake behind it.
            ordered = await self._peer_stored_history(
                before_id=before_id,
                through_id=through_id,
                limit=limit,
                open_frame=open_frame,
                journal_order=True,
                order_ids=order_ids,
                peer_journal_source=True,
            )
            if ordered.get("journal_order_state") == "ready" and ordered.get("journal_generation"):
                return ordered
            if ordered.get("journal_order_state") == "building" or (
                ordered.get("journal_order_state") == "unavailable" and self._source_wait_failed
            ):
                # BUILDING IS SETTLEABLE UNDER THE COMPLETE CONTRACT: the
                # availability flight is the wake. The WIRE page stays the
                # answer (its rows are the live truth and only ready owner
                # truth may replace this window), but it carries the honest
                # availability state. A failed wave is unavailable until an
                # explicit read finds real readiness, not a promise of a wake.
                source_state = str(ordered["journal_order_state"])
        page, has_more = _remote_page(rows, limit=limit)
        if not has_more and remote.history_before_token:
            # ONE OLDER PAGE PER CALL, not a drain: a reader that scrolls asks
            # again with the ``before_id`` of its oldest painted row, which is the
            # same shape the TUI's backward scroll uses. Without this the page
            # would stop at the loaded window and REPORT that as the end of the
            # conversation -- rows silently unreachable, which is the defect the
            # local reader's own ``has_more`` exists to prevent.
            try:
                await remote.load_older_display_page()
            except (RuntimeError, ConnectionError, TimeoutError):
                pass
            else:
                older = self._remote_rows(remote, before_id=before_id, through_id=through_id)
                # A DEHYDRATION RACE KEEPS THE FIRST PAGE, it does not empty it. The
                # wire answered once already; a second read that comes back unreadable
                # (``None``) is not evidence that the conversation ended, so the first
                # page and its ``has_more`` stand and the reader can ask again. Falling
                # back to the stored journal here would be wrong too: this reader has
                # a LIVE window in hand, and a stored page would drop the live rows
                # the window already contributed.
                if older is not None:
                    rows = older
                    page, has_more = _remote_page(rows, limit=limit)
                    has_more = has_more or remote.history_before_token is not None
        if not page and rows and remote.history_before_token:
            # The live window from an old owner contained only typed guidance.
            # No painted live row is displaced by asking the stored source for
            # a usable page instead of reporting more with no client cursor.
            return await self._peer_stored_history(
                before_id=before_id,
                through_id=through_id,
                limit=limit,
                open_frame=open_frame,
                **({"journal_order": True, "order_ids": order_ids} if journal_order else {}),
                peer_journal_source=peer_journal_source,
            )
        if not self._may_serve(remote):
            # The stream ended during one of the awaits above, after ``rows`` was
            # read off it. Nothing below awaits, so this check holds to the return.
            return await self._peer_stored_history(
                before_id=before_id,
                through_id=through_id,
                limit=limit,
                open_frame=open_frame,
                **({"journal_order": True, "order_ids": order_ids} if journal_order else {}),
                peer_journal_source=peer_journal_source,
            )
        stamp = time.time()
        # THE OWNER'S OWN CLOCK WHERE IT SHIPPED IT, this device's clock only as a
        # legacy fallback. ``history_entry_times`` is the ``{entry id: ts}`` join
        # the OWNER put on its display page when THIS bridge's attach negotiated
        # ``display-history-entry-times-v1``. Per-row, so the vocabulary is the
        # truth about THAT row rather than a claim about the page: a row absent
        # from the join has no provable entry time (it was subtracted from the
        # owner's display replay, or it arrived live after the page).
        true_entry_times = remote.history_entry_times()
        peer_cycle_source = getattr(remote, "history_peer_cycle_display_records", None)
        peer_cycle_records = peer_cycle_source() if callable(peer_cycle_source) else None
        entries: list[dict[str, Any]] = []
        for row in page:
            row_id = str(getattr(row, "id", "") or "")
            shipped_ts = true_entry_times.get(row_id) if row_id else None
            if shipped_ts is not None:
                ts: float | None = shipped_ts
                ts_source = "entry"
            elif entry_times:
                ts = None
                ts_source = "unstated"
            else:
                ts = stamp
                ts_source = "served"
            entries.append(
                {
                    "id": row_id,
                    "ts": ts,
                    "ts_source": ts_source,
                    "type": "message",
                    "payload": _wire_row_payload(row),
                }
            )
        answer: dict[str, Any] = {
            # THE SAME FILTER AS THE STORED SOURCE (agent review round 1, R1-4). A
            # hidden wake delivery, a patience ledger row and a diverted ask's result
            # are in the journal and therefore in the owner's own display window --
            # and the client reducer has no filter of its own, so an older build
            # paints exactly what the current one hides. One method answering from
            # two sources is only "one contract" if both drop the same rows.
            "entries": visible_transcript_rows(entries),
            "has_more": has_more,
            "cursor_missing": False,
            "has_newer": None,
        }
        if peer_cycle_records is not None:
            answer["peer_cycle_display_records"] = peer_cycle_records
        if open_frame:
            # THE LIVE WINDOW IS NOT THE FRAME'S BUILDER (see this method's own
            # ``open_frame`` paragraph): the facts are the owner's build over
            # the owner's journal, and this source is messages off a wire.
            # ``unsupported`` is the honest value — it is also what an owner
            # older than the facts half yields, so a client treats both alike.
            answer["runs"] = []
            answer["runs_state"] = "unsupported"
            answer["head_cut"] = False
        if journal_order:
            if source_state is not None and source_witness is not None:
                if self._source_witness_current(source_witness):
                    answer["journal_order_state"] = (
                        "unavailable"
                        if source_state == "building" and self._source_wait_failed
                        else source_state
                    )
                else:
                    answer["journal_order_state"] = "unsupported"
            else:
                answer.setdefault("journal_order_state", "unsupported")
        return answer

    def _remote_rows(
        self, remote: AttachedSession, *, before_id: str | None, through_id: str | None
    ) -> list[Any] | None:
        """The peer's loaded rows, cut to ``before_id``/``through_id``.

        ``None`` MEANS THE WIRE WINDOW COULD NOT BE READ AT ALL -- the facade is not
        hydrated, which for a remote placement is also what the refused legacy
        replay leaves behind. It is deliberately distinct from ``[]``, which is a
        message the wire DID deliver. The caller decides which of the two a COLD
        facade's empty list is (an ``is_cold`` read that produced no rows is not an
        answer — see :meth:`_remote_history`) and sends that case to the owner's
        stored journal (:meth:`_peer_stored_history`).

        ``cursor_missing`` is answered FALSE by the wire path's caller rather than
        here: a ``before_id`` the peer's window no longer holds is a real miss, and
        the contract's word for it is the page being empty. What must NOT happen is
        the local reader's other answer for the same call -- a page cut short at a
        cursor -- because there is no local cursor to cut at.
        """
        try:
            rows = list(remote.history())
        except RuntimeError:
            # Not hydrated: a peer whose runtime has not answered yet, or one too
            # old to serve a display window at all (the facade refuses the local
            # fallback by name).
            return None
        if through_id:
            cut = next((index for index, row in enumerate(rows) if row.id == through_id), None)
            if cut is not None:
                rows = rows[: cut + 1]
        if before_id:
            cut = next((index for index, row in enumerate(rows) if row.id == before_id), None)
            rows = rows[:cut] if cut is not None else []
        return rows

    async def _peer_stored_history(
        self,
        *,
        before_id: str | None,
        through_id: str | None,
        limit: int,
        open_frame: bool = False,
        journal_order: bool = False,
        order_ids: list[str] | None = None,
        peer_journal_source: bool = False,
    ) -> dict[str, Any]:
        """A page of the OWNER'S STORED JOURNAL, or an unservable answer.

        THE COLD FALLBACK (design ``docs/design/mesh-cold-read-stored-history.md``).
        The read travels the RELAY rather than the attach socket -- that is why it
        is not a method on the facade: ``AttachedSession`` speaks one transport to
        one runtime, and this source has no runtime by definition. It needs only
        what the bridge already holds: this device's config root (where its own
        relay's control socket lives) and the peer's device id from the row the
        pool resolved. It is also why the facade may be absent or cold and this
        still works.

        ``open_frame`` THREADS TO THE OWNER'S BUILD, whose flag it asks for as
        the KEY'S PRESENCE (``projection.peer_stored_history_page``): the reply's
        optional ``runs``/``runs_state``/``head_cut`` are surfaced when the
        owner produced them — an owner newer than this change — and default to
        the contract's unsupported triple otherwise, because an owner older than
        the facts half never names the keys (docs/DESKTOP_API.md §"The open
        frame"). Per key, so a present-but-falsy value is carried rather than
        dropped by a truthiness test.

        AN UNSERVABLE PAGE IS NOT AN EMPTY ONE. When the relay is down, the peer
        refuses, the hop expires, or the answer is not a page, the answer carries
        ``cursor_missing: True`` over an empty page -- the contract's existing word
        for "this page cannot be trusted as complete", which the renderer's own
        rule (never claim exhaustion over a page whose hydration is unproven)
        already consumes. The alternative -- the open path's refusal
        (``session_is_remote``) -- would turn a missing TRANSCRIPT into a missing
        SESSION, which is a different and worse claim: the session exists, the row
        resolved, and the reader is merely unable to fetch its rows right now.

        ONE REFUSAL IS NOT UNSERVABLE BUT ANSWERED: the owner saying this device
        may not view the conversation. What the bridge kept is dropped and the
        read is refused as :class:`RemoteViewDenied`. Nothing latches: the next
        read asks again.
        """
        from local_operator.network.projection import (
            HiddenHistoryWalk,
            PeerViewDenied,
            peer_stored_history_page,
        )

        device_id = str(getattr(self.remote_row, "owner_device", "") or "")
        witness = self._source_witness() if journal_order and peer_journal_source else None
        cursor = before_id
        walk = HiddenHistoryWalk(cursor)
        while device_id:
            ask_at = time.monotonic()
            try:
                page = await asyncio.to_thread(
                    peer_stored_history_page,
                    self.root,
                    device_id=device_id,
                    session_id=self.session_id,
                    before_id=cursor,
                    limit=limit,
                    open_frame=open_frame,
                    **({"journal_order": True, "order_ids": order_ids} if journal_order else {}),
                    peer_journal_source=peer_journal_source,
                )
            except PeerViewDenied:
                self._forget_remote_view()
                raise RemoteViewDenied(self.remote_row) from None
            if open_trace.enabled():
                # THE MESH ASK, END TO END: control-socket dial, this device's
                # relay, the hop to the owner's relay, its stored read and build,
                # and every serialization on the way back. A ``None`` page is
                # still a timed answer (the ask was made; it failed).
                open_trace.mark(
                    "a.stored.ask",
                    (time.monotonic() - ask_at) * 1000,
                    session=self.session_id,
                    device=device_id,
                    limit=limit,
                    open_frame=open_frame,
                    served=page is not None,
                )
            if page is None or (witness is not None and not self._source_witness_current(witness)):
                break
            cut = self._cut_stored_page(page, before_id=cursor, through_id=through_id)
            raw = cut["entries"]
            visible = visible_transcript_rows(raw)
            if not visible and cut.get("has_more"):
                # A legacy owner's page can contain nothing the client will
                # see. Advance on the OWNER'S raw edge, never on a hidden ID
                # handed to the client or on the tail of a reconciled miss.
                cursor = None if cut.get("cursor_missing") else walk.advance(raw)
                if cursor is None:
                    break
                continue
            # ``ts_source: "entry"`` IS THIS SOURCE'S OWN FACT, and it is
            # stamped at the door rather than inside the cut so the cut stays
            # a pure bound (its own contract, and its own tests, are about
            # ``through_id``). These are JOURNAL ROWS: ``ts`` is the time the
            # entry was written, never the time it was served. Both answers
            # this door returns carry it, so a reader that pages back does not
            # see the same rows change vocabulary.
            answer = {
                **cut,
                "entries": [
                    {**row, "ts_source": "entry"} if isinstance(row, dict) else row
                    for row in visible
                ],
            }
            if open_frame:
                # THE OWNER'S FACTS, CARRIED UNCHANGED WHEN THEY EXIST — and
                # the contract's documented default when they do not (see
                # the method paragraph above). Per key, so a present-but-
                # falsy value (``head_cut: false``, an empty ``runs``) is
                # carried rather than dropped by a truthiness test.
                answer.setdefault("runs", [])
                answer.setdefault("runs_state", "unsupported")
                answer.setdefault("head_cut", False)
            if journal_order:
                # TWO NEGOTIATIONS, EACH WITH ITS OWN WHOLE ANSWER (see the
                # projection's own note). COMPLETE: the owner's state rides
                # through — ready / building / unavailable + the ACK — and a
                # building answer arms the ONE coalesced availability flight,
                # the wake that settles it; a ready answer stands the wave
                # down. LEGACY: unsupported, byte-identically to before this
                # change, so the installed UI's peer pages are untouched.
                if witness is not None and answer.get("peer_journal_source") is True:
                    answer = self._source_answer(answer, witness)
                else:
                    if witness is not None and self._source_witness_current(witness):
                        self._note_source_availability("unsupported")
                    answer["journal_order_state"] = "unsupported"
            return answer
        if witness is not None and self._source_witness_current(witness):
            self._note_source_availability("unsupported")
        answer = {
            "entries": [],
            "has_more": False,
            "cursor_missing": True,
            "has_newer": None,
        }
        if open_frame:
            # AN UNSERVABLE PAGE IS STILL AN ANSWER WITH THE FRAME'S SHAPE: the
            # caller asked for the frame, and ``unsupported`` is the value it
            # must already tolerate (the same default as the served branch).
            answer["runs"] = []
            answer["runs_state"] = "unsupported"
            answer["head_cut"] = False
        if journal_order:
            answer.setdefault("journal_order_state", "unsupported")
        return answer

    @staticmethod
    def _cut_stored_page(
        page: dict[str, Any], *, before_id: str | None, through_id: str | None
    ) -> dict[str, Any]:
        """Apply this method's cursor cut to a page the OWNER already cut.

        The op takes ``before_id`` and the owner's reader honours it exactly, so
        only ``through_id`` is left -- and it is left because the op deliberately
        does not take it (the design settles its params, and NO DESKTOP CALLER
        PASSES IT ANY MORE; see :meth:`history`). Mirroring the wire path's own
        cut is what keeps the two sources answering one request the same way for
        the caller that could still name it, rather than one of them silently
        ignoring a bound the other honours.
        """
        entries = list(page.get("entries") or [])
        if through_id:
            cut = next(
                (index for index, row in enumerate(entries) if row.get("id") == through_id),
                None,
            )
            if cut is not None:
                entries = entries[: cut + 1]
        return {**page, "entries": entries}

    async def checkpoints(self) -> dict[str, Any]:
        """The checkpoint rail's manifest (design D1/D9), derived per session.

        LOCAL sessions only, deliberately: the derivation reads THIS device's
        journal, and a peer conversation's journal is not here. v1 answers
        ``state: "unsupported"`` for a peer (D4) and the renderer falls back to
        near-jump; that is a fact about where the bytes are, not a failure.

        Everything else — the fresh read, the background build, the first-paint
        wait — lives in :mod:`local_operator.session.transcript_index`, which
        also documents the cache format and its invalidation rules. This method
        is the door, and it never blocks on a full scan: a cold or stale cache
        answers ``building`` while the refresh task runs (22 s for the
        operator's 272 MB journal, S1), so the rail's first paint is immediate.
        """
        if self.remote_row is not None:
            return {
                "session_id": self.session_id,
                "index": {"state": "unsupported"},
                "checkpoints": [],
            }
        return await transcript_index.checkpoints_view(
            self.root, self.session_id, executors=self._executors
        )

    async def checkpoints_warm(
        self, *, ids: list[str] | None = None, limit: int | None = None
    ) -> dict[str, Any]:
        """Ask the owner to buy names for this conversation's checkpoints (D2/D9).

        Generation must run where the session's provider and errand tier live
        — ``AttachedSession.complete_once`` refuses outright ("provider
        errands run on the session owner") — so this rides the same
        shared-slash seam the desktop's other owner-side calls use
        (``desktop_mcp``, ``wake``, ``fork``); the owner schedules the work as
        background tasks and answers the receipt immediately, never waiting
        on a provider call.

        A COLD conversation answers an empty acceptance rather than an error.
        There is no owner to run the errand, and starting one is not worth it
        for decoration: the rail falls back to "Turn N"/message text, and the
        next gesture after the pane's own watch-lease warm lands can try
        again. A PEER conversation answers the same empty receipt — v1 names
        on the device that holds the journal only (D4), the same fact the
        manifest beside it reports as ``unsupported``.
        """
        if self.remote_row is not None:
            return {"accepted": [], "pending": []}
        remote = self.remote
        if remote is None or not remote.owner_reachable:
            return {"accepted": [], "pending": []}
        payload = json.dumps({"ids": list(ids) if ids is not None else None, "limit": limit})
        outcome = await remote.route_shared_slash("checkpoints_warm", payload)
        data = outcome.get("data") if isinstance(outcome, Mapping) else None
        if not isinstance(data, Mapping):
            # Nothing usable came back (an older owner that does not know the
            # word, or a shape that is not a SlashResult). Not an error the
            # user should read: the rail's fallback text is the same answer.
            return {"accepted": [], "pending": []}
        return {
            "accepted": [str(item) for item in (data.get("accepted") or [])],
            "pending": [str(item) for item in (data.get("pending") or [])],
        }

    async def find(self, query: str, limit: int) -> dict[str, Any]:
        """In-thread search over THIS conversation's message docs (D3/D9).

        LOCAL sessions only, for ``checkpoints``' reason one method up: the
        index is derived from this device's journal, and a peer's journal is
        not here. A peer answers ``state: "unsupported"`` (D4) — a fact about
        where the bytes are, not a failure — and the renderer hides find for
        remote conversations.

        Everything else — the tiered pipeline and the warm/cold ladder — lives
        in :mod:`local_operator.session.transcript_find`, which reuses the
        same index view ``checkpoints`` rides: the two surfaces cannot
        disagree about whether the index is warm.
        """
        if self.remote_row is not None:
            return {
                "query": query,
                "state": "unsupported",
                "partial": False,
                "hits": [],
                "truncated": False,
            }
        return await transcript_find.find_view(self.root, self.session_id, query=query, limit=limit)

    async def watch(self, subscription_id: str, *, visible: bool, can_notify: bool) -> None:
        sub = self.subscribers.get(subscription_id)
        if sub is None or sub.overflow:
            raise KeyError("This event subscription is no longer connected")
        sub.visible, sub.can_notify = visible, can_notify
        sub.expires = time.monotonic() + WATCH_TTL
        await self.refresh_watch()
        if self.watch_task is None or self.watch_task.done():
            self.watch_task = asyncio.create_task(self._expire_watches())

    def _live_leases(self, *, include_dwelling: bool = False) -> list[DesktopSubscription]:
        """The subscriptions holding a LIVE lease. Caller holds ``watch_lock``.

        Extracted rather than inlined into :meth:`refresh_watch`, because the
        lease-driven warm's retry loop has to re-ask exactly this question on
        every pass — a second copy of the filter is how the trigger and its
        retry would come to disagree about what "a live visible lease" means.

        A DWELLING SUBSCRIPTION IS EXCLUDED BY DEFAULT, and the flag is the
        whole reason this is a question rather than a list. :meth:`refresh_watch`
        asks "who is this bridge still asserting to the owner", and during a
        dwell the answer must INCLUDE the returning viewer, or the runtime exits
        under the window the dwell exists to cover. ``in_flight_reason`` asks
        "may this daemon leave", and a viewer that has ALREADY lost its
        transport may not pin a build update for ``RECONNECT_DWELL_S``: the
        successor daemon serves the reconnect, and the announcement is what the
        client is already reacting to. Counting the dwell there would make every
        update wait the dwell out, per session — and ``server/retire.py``'s drain
        is exactly what a dwell would then be holding shut.
        """
        now = time.monotonic()
        live: list[DesktopSubscription] = []
        for sub in self.subscribers.values():
            if sub.overflow:
                continue
            if sub.dwelling:
                # A VIEWER THAT HAS LOST ITS TRANSPORT IS NOT A LIVE LEASE,
                # whatever its lease clock still says. This is why the flag is a
                # parameter rather than a filter on `expires`: a dwelling
                # subscription keeps the lease it was given while the relay was
                # up, so excluding it only once `expires` had passed would let a
                # dwell pin a build update for the REST OF THE LEASE -- up to
                # WATCH_TTL, more than twice the dwell itself.
                #
                # `tests/unit/server/test_serve_retire.py` is the end-to-end form
                # of that, and it is what caught this: a route-held relay's own
                # lease made the drain unemptiable, which is the circular valve
                # that file exists to prevent ("the record could not say let go
                # until the client had let go").
                if include_dwelling:
                    live.append(sub)
                continue
            if sub.expires > now:
                live.append(sub)
        return live

    async def refresh_watch(self) -> None:
        """Recompute the aggregate watch lease, and warm for a VISIBLE one.

        Two jobs, because they are one policy: what the owner is told about
        presence, and — for a live VISIBLE lease on a viewer with no runtime
        yet — that a runtime is created for it, off the request path. The
        second is the change argued in the branch below; the first is the
        existing contract, and the record is written on EVERY beat rather than
        only on the way into a warm (see the comment at the write).

        Two things this beat does NOT do, both of which used to be wrong: it
        creates nothing for a lease that is not live and visible (unchanged),
        and it creates nothing for a session someone deliberately STOPPED — a
        stopped session stays stopped until a user action re-opens it
        (round-2 review MAJOR-1, argued at the gate below).
        """
        async with self.watch_lock:
            live = self._live_leases(include_dwelling=True)
            remote = self.remote
            if remote is None:
                return
            # WHAT A DWELL ASSERTS, AND WHAT IT REFUSES TO CLAIM. The dwell
            # exists to keep the runtime resident across a lost transport, and
            # term 3 of the runtime's own residency rule wants a fresh lease AND
            # `desktop_visible or desktop_can_notify`. So the aggregate has to
            # come from the dwelling sub -- but claiming `visible` for a viewer
            # that has GONE would tell the notification ladder a person is
            # reading a session they have walked away from, and suppress exactly
            # the rung that matters most here: "a turn finished while my window
            # was reconnecting". `can_notify` is the half that keeps the runtime
            # alive without making that claim, and `_visible_attach_surfaces`
            # stays empty.
            visible = any(s.visible for s in live if not s.dwelling)
            can_notify = (
                any(s.can_notify for s in live if not s.dwelling)
                or any(s.dwelling for s in live)
                or self.is_resident
            )
            # RECORDED ON EVERY BEAT, COLD OR NOT, and gating only the WARM on
            # `visible` is what makes the record correct rather than sloppy.
            # `_dial` re-asserts whatever was recorded last (TTL-bounded), so a
            # cold facade that skipped the write leaves the PREVIOUS pair
            # standing: hide the window during the ~1 s a spawn takes and the
            # runtime this warm creates counts a viewer who has gone, until the
            # next beat corrects it (≤15 s) or the runtime-side lease expires
            # (≤45 s, then the 3 s drain) — one idle runtime (~82 MB) held for
            # an absent viewer. Against that, the write is a field assignment
            # while cold (its RPC half is guarded by a connected client), and it
            # keeps `_desktop_seen` fresh as well as truthful.
            # NO ``timeout`` HERE, and that is the documented envelope rather
            # than an oversight: the re-assert's bound is ``_DESKTOP_WATCH_ACK_BOUND_S``
            # (5 s), which belongs to the LEASE — its TTL is 45 s and the beat that
            # renews it is 15 s, so this hint's patience is the lease's business and
            # not a read's. A read narrows it through ``update_desktop_watch``'s
            # ``timeout`` so the hint can never lengthen a read; a BEAT is not a
            # read, and clamping it to the remainder of one request's budget would
            # make the renewal's patience depend on which request happened to
            # arrive first. ``docs/DESKTOP_API.md`` states the resulting envelope
            # (≤ 2 s attach + ≤ 5 s hint) for this one route.
            await remote.update_desktop_watch(visible=visible, can_notify=can_notify)
            if not visible:
                # NO LIVE VISIBLE LEASE, so the intent that earned any standing
                # pace is gone with it and the pace must not charge the next
                # one. Cleared HERE and not only in the loop, because the loop
                # that earned it has usually already returned by the time the
                # viewer leaves: a served attempt keeps its charge standing
                # (see `_lease_warm_loop`), and this beat — the first with no
                # live visible lease — is the moment a fresh intent can be told
                # apart from the last one's continuation (QA round 2, Q2).
                self._clear_warm_backoff()
                return
            if not remote.is_cold:
                return
            # A DELIBERATE STOP IS NOT A COLD VIEWER TO BE WARMED (review
            # round 2, MAJOR-1). `_recover_runtime` already refuses on this
            # fact, with the rationale "it is what keeps the takeover from
            # resurrecting a session a kill switch just ended"
            # (`session/attached.py`), and the desktop stop's own copy promises
            # the same thing — `/resume` reopens a stopped conversation, so
            # nothing else may. Without this guard the user stops a session in a
            # focused window, the runtime exits, and the next beat — within
            # 15 s, at ~82 MB idle — silently starts a fresh runtime for the
            # session they just ended, which also clears the `stopped_at`
            # marker the stop wrote.
            #
            # ITS LIMIT, stated so the guard is not read as complete: this is
            # "not proven stopped", not proof of life — the marker is this
            # facade's own flag, OR the durable `stopped_at` written only for a
            # session that HAS wakes (see `session_was_stopped`'s docstring). A
            # stop this facade issued is always caught; a stop from another
            # surface on a wake-less session is not. Closing that arm means
            # stamping the marker unconditionally in the stop path, which is a
            # change to the stop contract rather than to the warm.
            if await remote.session_was_stopped():
                self._clear_warm_backoff()
                return
            # A VISIBLE LEASED VIEWER CREATES RESIDENCY, it no longer only
            # preserves it, and that is the whole policy change here.
            #
            # Term 3 of `process._should_exit` already argues from "a user
            # looking at the session is about to type", and a desktop
            # viewer counts as one only while this lease is live AND the
            # window says visible (`server.py::attach_clients`). That
            # premise used to reach only a runtime that ALREADY existed, so
            # the first session-scoped action after one exited paid the
            # whole child spawn + handshake inline inside the user's click
            # (measured 1415 ms median against 119 ms warm). Warming on the
            # same lease closes that gap with the policy's own signal
            # rather than a new one: the viewer the reaper would have kept
            # alive now also causes one.
            #
            # PRESENCE IS RECORDED BEFORE THE WARM IS ARMED, and that is
            # correctness, not bookkeeping. `_ensure_bound`'s dial
            # re-asserts whatever `update_desktop_watch` last recorded, so
            # recording it here is what makes the runtime this warm is
            # about to create count the viewer from its FIRST tick.
            # `update_desktop_watch` needs no client to record it (the RPC
            # half is skipped while cold). Without it, the new runtime's
            # `attach_clients()` is 0 for the whole handshake, the 3 s idle
            # drain (`DEFAULT_GRACE_S`) runs against a viewer nothing ever
            # asserted, and the runtime exits moments after the bind
            # returns — whereupon the renderer's next 15 s heartbeat starts
            # another. A spawn/exit cycle per heartbeat is strictly worse
            # than the stall this removes, and the RAM it costs is the part
            # that actually shows up.
            #
            # BOUNDS, because "create a runtime for anyone watching" is a
            # residency change and unbounded residency is the failure mode.
            # The first two are the existing ones; the third is this trigger's
            # own, and the fourth is what keeps a failure from becoming a loop.
            #
            # * ONE RUNTIME PER SESSION, held by the EXISTING lock. Every
            #   attempt is `warm()` — the single engage path that is
            #   `_ensure_bound`, the only place a viewer creates a process — so
            #   a command arriving mid-warm and two attempts contending all
            #   serialise on `_bind_lock` and the loser returns at its own
            #   `is_cold` check. No second spawn path, and no per-subscriber
            #   multiplication: the bridge is per-session and one task per
            #   bridge is `warm()`'s own rule.
            # * THE LEASE IS THE LIFETIME, and the constant that decides it is
            #   the RUNTIME-side `DESKTOP_WATCH_LEASE_S`
            #   (`session/runtime/types.py`) — the same value as `WATCH_TTL`
            #   (45 s) by agreement today rather than by construction, read a
            #   third time by the dial (`attached.py::_dial`). `WATCH_TTL` here
            #   is the BRIDGE's subscription lease, which is what the renderer
            #   renews. Stop heartbeating — window closed, killed, navigated
            #   away — and the lease expires, the runtime falls out of term 3,
            #   and the existing drain reaps it exactly as it reaps one this
            #   change did not start; nothing here holds a process past the
            #   lease.
            # * THE AGGREGATE IS THE FOCUSED WINDOW, NOT ONE RUNTIME. One
            #   runtime per session says nothing about how many SESSIONS can be
            #   warm at once: `BRIDGE_COUNT` (64) sessions can hold a bridge
            #   while their event stream is open, and only eviction at
            #   `users == 0` bounds them. What makes "no cap" safe is that
            #   `visible` is `visibilityState === "visible" && hasFocus()` and
            #   the app mounts ONE lease-bearing chat view per focused window,
            #   so the warm is one runtime at a time — measured here at ~82 MB
            #   idle for the runtime, against the ~283 MB `process.py` budgets
            #   for one. A future that mounts several lease-bearing views at
            #   once (a split pane, a per-pane lease, a "watching" surface that
            #   asserts `visible` without focus) multiplies that by the number
            #   of panes and NEEDS a real cap; the cap today is this gate, and
            #   it is a consequence of the UI rather than of this code.
            # * AN ATTEMPT THAT FAILED IS PACED. The retry loop (see
            #   `_lease_warm_loop`) keeps a live lease's intent across attempts,
            #   but a bind that could not start — the failing-spawn shape — waits
            #   out a doubling backoff rather than re-engaging on every beat,
            #   and an attempt that was refused before doing any work is retried
            #   at the poll pace instead. Both numbers are argued on their
            #   constants.
            # * NOTHING ELSE CREATES ANYTHING. A hidden or notify-only
            #   viewer is the `not visible` return above: `can_notify` is
            #   delivery reachability, not attention, and a window nobody
            #   is looking at is not about to type. Deliberately NARROWER
            #   than term 3, which still counts `visible or can_notify` to
            #   preserve an existing runtime — that policy is untouched.
            #
            # OFF THE REQUEST PATH: `_arm_lease_warm` schedules a task and
            # returns, so `/watch` answers in the ~10 ms it always did and the
            # heartbeat never pays the engage it triggers.
            self._arm_lease_warm(remote)

    def schedule_refresh_watch(self) -> None:
        """Schedule a coalesced background :meth:`refresh_watch` off the HTTP path.

        Prompt and command admission already confirmed work on the owner;
        reasserting the watch lease happens asynchronously so HTTP 200 never
        stalls behind the 5 s watch-ack envelope. Concurrent calls coalesce
        into at most one in-flight task plus one trailing rerun, cancelled
        cleanly by :meth:`_detach`.
        """
        if self._closing or self.remote is None:
            return
        if self._refresh_watch_task is not None and not self._refresh_watch_task.done():
            self._refresh_watch_pending = True
            return
        self._refresh_watch_pending = False
        self._refresh_watch_task = asyncio.create_task(self._run_scheduled_refresh_watch())

    async def _run_scheduled_refresh_watch(self) -> None:
        try:
            while True:
                self._refresh_watch_pending = False
                with contextlib.suppress(ConnectionError, RuntimeError):
                    await self.refresh_watch()
                if not self._refresh_watch_pending or self._closing or self.remote is None:
                    return
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — background watch refresh never crashes the loop
            logger.debug("background refresh_watch failed for %s", self.session_id, exc_info=True)
        finally:
            # The pending flag belongs to THIS task's generation: a replacement
            # refresh task (or a facade built while this one was being torn
            # down) must not have its own pending rerun cleared here.
            if self._refresh_watch_task is asyncio.current_task():
                self._refresh_watch_task = None
                self._refresh_watch_pending = False

    def _arm_lease_warm(self, remote: AttachedSession) -> None:
        """Start the lease-driven warm's retry loop, unless it is already running.

        Called by :meth:`refresh_watch` while it holds ``watch_lock``. The
        ``create_task`` has no ``await`` in front of it, which is what keeps the
        heartbeat off the engage it triggers; the loop's first step engages.

        ONE TASK PER BRIDGE, AND IT OUTLIVES THE BEAT THAT ARMED IT: the intent
        it holds is the LEASE's, not the request's, so a heartbeat arriving
        while an attempt is in flight — or inside a failure's backoff — must
        leave the running task alone rather than start a second one. The
        freshness of the lease is not sampled here for the same reason: the loop
        re-asks it every pass, which is what lets a withdrawn lease end the
        retries instead of being noticed only at the next beat.
        """
        if self.lease_warm_task is not None and not self.lease_warm_task.done():
            return
        self.lease_warm_task = asyncio.create_task(self._lease_warm_loop(remote))

    def _clear_warm_backoff(self) -> None:
        """Forget the pace of an intent that is over, so the next one is fresh.

        Called when the intent is ABANDONED rather than served: the lease that
        held it lapsed or withdrew, the facade was replaced, `_detach` dropped
        the bridge, or a deliberate stop ended it. Cleared rather than left to
        expire so the NEXT intent — a fresh cold period, on the same or a new
        runtime — starts from the base backoff instead of from whatever the last
        one had grown to (QA round 2, Q2: a viewer returning 12 s into a 30 s
        pace paid the remaining 15.9 s before its first child appeared).

        DELIBERATELY NOT called when an attempt left the viewer bound. That
        charge is what bounds a runtime that boots and then dies — the
        crash-loop of review round 2 MINOR-1 — and dropping it on the way out
        would re-spawn one per heartbeat, which is the unattended loop this
        pacing exists to prevent. A beat with no live visible lease clears it
        instead (`refresh_watch`), so a viewer who genuinely leaves is not
        charged for a runtime that died while it was still looking.
        """
        self.warm_backoff_s = 0.0
        self.warm_not_before = 0.0
        self.warm_served = False
        self.warm_served_pid = None
        self.warm_probed_pid = None

    async def _probe_served_runtime(self) -> bool:
        """Whether the served runtime exited cleanly, memoising a FINAL verdict (N1).

        This sits inside the pacing loop, so an unmemoised probe runs on every
        ``_LEASE_WARM_POLL_S`` pass (a worker thread plus a ``ps`` fork). Only a
        verdict that cannot change is memoised: once the pid is gone the boot
        record decides for good, clean or not. A pid that is still ALIVE is not a
        verdict — that runtime may yet exit cleanly and must then drop the pace
        — so it is re-asked, which costs at most one probe a second and only
        while a viewer is cold over a runtime that is still running (a resync, a
        wedged socket), a state the loop leaves as soon as it binds or the lease
        lapses. The next SERVED warm records a new pid and earns a fresh probe.
        """
        verdict = await run_background(self._executors, self._served_runtime_exited_cleanly)
        if verdict is None:
            return False
        self.warm_probed_pid = self.warm_served_pid
        return verdict

    def _served_runtime_exited_cleanly(self) -> bool | None:
        """Whether the runtime the last SERVED warm bound to left through its exit path.

        A pid that is still alive has not exited at all (a viewer can go cold
        over a live runtime — a resync, a wedged socket), and an unknown pid is
        not evidence of anything. An unknown pid answers False (final) and a
        live one ``None`` (undecided, see :meth:`_probe_served_runtime`); both
        keep the pace, which is the conservative side of this question. Runs off
        the loop: it stats a file under the run directory.
        """
        pid = self.warm_served_pid
        # ``check_zombie`` IS REQUIRED HERE, not a nicety: THIS process spawned
        # the runtime (the lease warm's engage), and nothing in ``serve`` reaps
        # a detached child, so a runtime that exited cleanly sits as a zombie
        # that signal-0 reports alive. Measured over real ``serve``: after a
        # SIGTERM the served runtime's pid is ``ps`` state ``Z`` with its boot
        # record withdrawn, ``pid_alive`` answers True and only the zombie probe
        # answers False — without it every served warm still paced the next
        # cold period its full ~26 s. The probe's ``ps`` fork (~4 ms) runs off
        # the loop, only after a served warm, and once per served runtime once
        # it has exited (see :meth:`_probe_served_runtime` for the live case).
        if pid is None:
            return False
        if registry.pid_alive(pid, check_zombie=True):
            return None
        from local_operator.session.runtime import journal

        return journal.read_boot_record(pid, self.root) is None

    async def _lease_warm_loop(self, remote: AttachedSession) -> None:
        """Keep a live VISIBLE lease's warm until it is served or withdrawn.

        WHY A LOOP RATHER THAN ONE ATTEMPT PER BEAT, which is how this started.
        Two ways one attempt is silently lost, both ending in the cold bind the
        warm exists to remove:

        * **The facade cannot engage yet.** `_ensure_bound` returns at its own
          ``_recovering`` guard — no error, and no task to report it — and a
          viewer that has just lost its runtime sits there for up to
          ``COLD_FALLBACK_S`` (8 s; ~9.4 s measured end to end on this path,
          because the loop pays dial pacing on the way out). An attempt landing
          in that window does NOTHING, and the renderer's next beat is 15 s
          away while the user usually clicks first. What marks this as not a
          failure is exactly that it did no work.
        * **An engage is already in flight** (`engage_in_flight`) — the lock
          held by another subscriber's `attach_existing`, say — so `warm()`
          starts no task and, again, nothing retries for a whole beat.

        AN ATTEMPT THAT ACTUALLY RAN is the third case and is handled
        differently, because it DID work: it spawned. Retrying that on the beat
        is the spawn loop a heartbeat alone could drive, so it pays a doubling
        backoff (base and ceiling argued on the constants) and the failure is
        logged, since a bind that keeps failing has no other surface on this
        path. The charge follows the ATTEMPT, not its outcome at the post-await
        check: a runtime that comes up and then dies passes that check and would
        otherwise be re-spawned by the next beat, one failure shape over from
        the case this pacing was built for (review round 2, MINOR-1).

        NOT A SECOND SPAWN PATH: every attempt is `warm()`, the ordinary
        background engage through `_ensure_bound` and the one `_bind_lock`. This
        loop decides only WHEN to ask, never how.

        BOUNDED BY THE LEASE, WHICH IS THE POINT. It exits the moment the viewer
        is bound, the facade is replaced, no live visible lease remains, or the
        session has been deliberately stopped — and it re-asks all four on every
        pass rather than trusting the state at arm time, which is also why a
        backoff is waited out in slices rather than in one long sleep: a lease
        withdrawn during the wait ends the retries within one slice instead of
        after up to two minutes of them.

        EVERY EXIT THAT IS NOT "the viewer is bound" IS AN ABANDONED INTENT and
        drops the pace with it; the bound exit keeps its charge, for the
        crash-loop reason above.
        """
        while True:
            if self.remote is not remote:
                # A replacement viewer owns the bridge now: the intent (and its
                # pace) belonged to the facade that just left.
                self._clear_warm_backoff()
                return
            if not remote.is_cold:
                self._clear_warm_backoff()
                return
            async with self.watch_lock:
                visible = any(s.visible for s in self._live_leases())
            if not visible:
                # ABANDONED, NOT SERVED: the lease that expressed this intent
                # has lapsed or withdrawn, so the intent ends and its pace goes
                # with it — see `_clear_warm_backoff`.
                self._clear_warm_backoff()
                return
            if await remote.session_was_stopped():
                # The same question `refresh_watch` asks before it arms, where
                # the rationale and the marker's limit are written (review
                # round 2, MAJOR-1). Re-asked here because a stop can land while
                # the loop is still pacing, and a loop armed before the stop
                # must not be the thing that resurrects the stopped session.
                self._clear_warm_backoff()
                return
            if (
                self.warm_served
                and self.warm_probed_pid != self.warm_served_pid
                and await self._probe_served_runtime()
            ):
                # A SERVED WARM IS NOT A FAILURE (B-F1). The charge below stands
                # after a served attempt so a runtime that boots and then DIES is
                # paced; it used to stand for the runtime that simply finished —
                # the idle drain reaps a warmed runtime seconds after the user
                # looks away — so switching back inside 30 s waited out the rest
                # of the pace cold (reproduced: 26.2-26.8 s p95 watch->live).
                # The two are told apart by the boot record, which the runtime
                # withdraws on EVERY clean exit and which an unclean death leaves
                # behind (``process._clear_boot_record``), so the crash-loop case
                # keeps its pace exactly.
                self._clear_warm_backoff()
            remaining = self.warm_not_before - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(min(remaining, _LEASE_WARM_POLL_S))
                continue
            if remote.recovering or remote.engage_in_flight:
                # REFUSED, NOT FAILED. No task was created (or one is already
                # running that an attempt would only join) and no process was
                # started, so this does not spend the failure backoff: the poll
                # is what carries the intent across a recovery window.
                await asyncio.sleep(_LEASE_WARM_POLL_S)
                continue
            try:
                await self.warm()
            except DaemonRetiring:
                # The daemon announced its retirement while this lease was live.
                # A warm is not admissible any more and the refusal is one-way,
                # so the intent ENDS here: looping would spin a spawn attempt a
                # beat against a refusal that cannot resolve, and the retry
                # exists to serve a viewer, not to keep a dying daemon busy.
                self._clear_warm_backoff()
                return
            task = self.warm_task
            if task is not None:
                # Cancellation is deliberately NOT suppressed: `_detach` cancels
                # this loop and the engage under it, and a cancelled engage must
                # end this loop rather than be read as a settled failure.
                with contextlib.suppress(Exception):
                    await task
            # THE ATTEMPT IS CHARGED, NOT ITS OUTCOME (review round 2, MINOR-1).
            # Charging only when the post-await check finds the viewer cold let a
            # runtime that boots and then dies — a late boot failure, an OOM, a
            # build-stamp restart gone wrong — be re-spawned on every beat, with
            # `warm_backoff_s` still 0.0 (reproduced: 4 beats -> 4 attempts).
            # The pace prices the spawn that was actually made, whether or not
            # the check below happens to catch the shape. A runtime that STAYS
            # up is unaffected: this loop returns and no other arms until a beat
            # finds the viewer cold with a live visible lease, and the charge is
            # dropped by the first beat with no live visible lease
            # (`refresh_watch`), so a window that leaves and returns starts from
            # the base.
            self.warm_backoff_s = min(
                self.warm_backoff_s * 2 if self.warm_backoff_s else _LEASE_WARM_BACKOFF_S,
                _LEASE_WARM_BACKOFF_CAP_S,
            )
            self.warm_not_before = time.monotonic() + self.warm_backoff_s
            if not remote.is_cold:
                # SERVED: the runtime is up. The charge stands (above) so a
                # runtime that dies in the next few seconds is paced rather than
                # re-spawned at the next beat — and it is dropped at the next
                # cold period if that runtime turns out to have exited cleanly
                # (the check at the top of this loop).
                self.warm_served = True
                self.warm_served_pid = remote.runtime_pid
                return
            logger.debug(
                "lease-driven warm for %s left the viewer cold; next attempt in %.0fs",
                self.session_id,
                self.warm_backoff_s,
            )

    def assert_admitting(self) -> None:
        """Raise ``DaemonRetiring`` when the daemon serving this bridge has LATCHED.

        THE SAME QUESTION the pool's door asks (``DesktopSessions.session``, which
        every route comes through), kept as a bridge method for the callers that
        never arrive through a route: ``warm``'s own speculation, the lease-warm
        loop, and anything else this process starts on its own behalf. Those may
        not delegate to a route's refusals, so the question has to be askable
        here.

        The per-route history is why the DOOR, not this method, is now the
        enforcement: this check reached the three routes that called it
        (``/messages``, ``/commands``, ``/answers``) and the routes that did not
        (``/mcp``, ``/credentials``, ``/fork``, ``/asides``, ``/adopt``) reached
        ``bind_runtime()`` on a latched daemon instead (review round 2, MAJOR-1).
        The bridge-level call is a second pair of eyes, not the mechanism.

        Delegates the QUESTION to the pool's probe rather than reading a flag of
        its own, for the reason the probe exists: the answer changes once, mid-
        life, in the daemon rather than in any bridge.
        """
        if self.retiring_probe():
            raise DaemonRetiring(RETIRING_MESSAGE)

    async def warm(self) -> str:
        """Start a runtime for this session without submitting any work.

        REFUSED WHILE LATCHED, before anything else: this is the one path that
        SPAWNS a session runtime from this process (``warm_runtime`` below), and
        a daemon that is about to exit must not start a runtime whose viewer
        would follow it onto a dead address. The refusal is typed so the route
        answers a named 503 rather than a 500 (see ``DaemonRetiring``), and it
        is checked before the ``remote is None``/cold branches so a latched
        daemon refuses uniformly rather than only when it happens to be cold.
        The decision itself lives in :meth:`assert_admitting`, which this bridge
        shares with the pool's door (``DesktopSessions.session``) — the routes
        reach that door, this loop reaches this method, and both read one probe.

        Returns the state at RETURN TIME — ``"warm"``, ``"warming"`` — never the
        eventual outcome, because every caller fires this speculatively (a
        keystroke, or a live visible watch lease) and has nothing to do with an
        answer either way.

        FIRE AND FORGET, DELIBERATELY. The engage runs in a detached task so the
        HTTP response returns in the ~12-40 ms a warm send costs while the spawn
        proceeds behind it. Awaiting the engage here would not remove the
        ~1.15 s cold cost, it would only move it from the send to the warm — and
        onto a request the renderer issues while the user is still typing.

        IDEMPOTENT, AND ITS SAFETY IS THE LOCK'S, NOT THIS CHECK'S. Both early
        returns are cost avoidance: an already-bound viewer needs no task, and
        an engage already in flight needs no second one. If two warms raced past
        ``engage_in_flight`` anyway, ``_ensure_bound``'s ``_bind_lock``
        serialises them and the loser returns at its own ``is_cold`` check, so
        two warms can never spawn two runtimes. Do not "strengthen" this into a
        lock of its own: a second lock beside the one that already decides the
        question is how the two answers drift apart.

        THE ENGAGE LIVES ONLY AS LONG AS THE BRIDGE, which constrains the
        CALLER and is not visible from this method alone. A bridge is
        reference-counted; ``_detach()`` cancels the warm below so a spawn
        cannot outlive the facade it was started against. The warm request is
        itself a user of that bridge, so a warm issued while nobody else holds
        one is cancelled the instant its own request releases — correct, and
        also useless. It is not a problem for the real caller because the
        renderer warms from a composer inside a mounted session panel, which
        holds an events subscription for its whole life. A future change that
        moves the warm outside that panel, or a probe that warms with no
        subscription open, gets a warm that does nothing and a send that still
        pays the full cold engage.

        TWO CALLERS, ONE SPAWN PATH, AND ONE RETRY RULE. The renderer asks for
        it explicitly (``POST /warm``, first keystroke — a user action, so this
        path is never paced) and the lease-driven retry loop
        (:meth:`_lease_warm_loop`, armed by :meth:`refresh_watch`) asks on
        behalf of a live VISIBLE watch lease, so a session being looked at is
        warm before the first click rather than after it. Both go through the
        guards below and through ``_ensure_bound``; a third one is how two
        answers to "is a runtime needed" would drift apart. The ``done()``
        clause below is what lets the loop tell a settled attempt from a live
        one, and it is deliberately NOT where the pacing lives: a retry that
        no user is behind belongs to the loop, which owns the backoff.

        THERE IS NO ``retire_if_unused`` COUNTERPART HERE, and its absence is a
        decision rather than an oversight. The TUI offers its runtime back
        because the TUI QUITS and must hand over before its socket dies. The
        desktop app does not: a desktop attach only counts as an interactive
        viewer while its watch lease is live AND the window says visible or
        notifiable, so a warmed session the user navigates away from stops
        counting and the runtime's own residency drain reaps it seconds later.
        Calling ``retire_if_unused`` here would be a second mechanism beside a
        working one, and a strictly worse one — it answers "no runtime attached"
        whenever the client is None, which is precisely the state a bridge in
        the middle of a warm is in.
        """
        self.assert_admitting()
        remote = self.remote
        assert remote is not None
        if not remote.is_cold:
            # A RESIDENT FACADE IS NOT EVIDENCE, and this is the receipt the
            # operator's complaint turns on: with the owner SIGSTOPped a viewer's
            # socket stays open, ``is_cold`` stays False, and this route answered
            # ``200 {"state": "warm"}`` on 4/4 rows. A frozen process answers
            # nothing, so the probe is what separates "warm" from "was warm when
            # we last spoke" — and it is the SAME op the runtime already serves
            # for liveness, not a second mechanism beside it.
            #
            # ``warming`` rather than a refusal on an unanswered probe: the
            # session does have an owner and the engage is genuinely owed, so the
            # honest answer is the one the cold arm already gives. What changes is
            # that the receipt no longer claims the owner is CURRENT.
            if await remote.verify_live(WARM_VERIFY_BUDGET_S):
                return "warm"
            # ``warming`` WITHOUT scheduling an engage, and the omission is the
            # point: this facade already HAS an owner (that is what ``is_cold``
            # False means) which merely did not answer. ``_schedule_warm`` would
            # start a second engage for a session that already has a runtime —
            # trading a false "warm" for a duplicated runtime, which is worse.
            # What the receipt gives up is the CLAIM, not the dialect: the route
            # still reports a state a renderer can act on.
            return "warming"
        self._schedule_warm()
        return "warming"

    def _schedule_warm(self) -> None:
        """Start this session's speculative engage, unless one is already owed.

        THE BODY OF :meth:`warm`, factored out for its SECOND caller: the retire
        frame (:meth:`_on_runtime_retired`). Both callers need exactly the same
        guards and the same one-task discipline — a copy of them beside
        ``warm()`` is how two answers to "does this session need a runtime"
        drift apart. A method of its own rather than a flag on ``warm()``
        because a retire has no response to compose and no state to report: its
        caller is a frame handler, not a route.

        Returns nothing, deliberately. What an engage becomes is not knowable
        here (that is `warm()`'s own docstring), and the retire path has nobody
        to tell either way.

        IT ASKS :meth:`assert_admitting` ITSELF rather than relying on its
        callers, because one of them is a frame handler with no refusal to
        compose: a daemon latched for retirement must not start a session
        runtime from EITHER caller (``warm``'s own docstring states why). The
        ``DaemonRetiring`` that raises is each caller's to handle — the route
        answers its named 503, the lease loop ends its intent, and
        :meth:`_on_runtime_retired` declines, because a daemon being replaced
        owes this viewer no successor.
        """
        self.assert_admitting()
        remote = self.remote
        # ``None`` only while detached. `_detach()` clears the facade and cancels
        # any task this could have started, so a frame arriving after it must not
        # re-arm a spawn with no viewer left to release it — the leak the
        # ``warm_task`` field is spent to prevent.
        if remote is None or not remote.is_cold:
            return
        # TWO conditions, because they answer different questions and the
        # second is not implied by the first. `engage_in_flight` samples the
        # facade's bind lock; this one asks whether THIS BRIDGE already owns a
        # live warm task. A second warm arriving while the first task exists
        # but has not yet taken the lock -- a second HTTP request resumed out
        # of `acquire()` ahead of the first task's first step, which two tabs
        # make ordinary -- passes the predicate, and overwriting `warm_task`
        # would orphan the first: it escapes `_detach()`'s cancel and is left
        # to the weak-reference hazard the field's own comment names. Keeping
        # exactly one referenced task is the point; `done()` lets a settled
        # warm be retried, which matters because a failed engage leaves the
        # viewer cold and the next keystroke should be free to try again.
        if remote.engage_in_flight or (self.warm_task is not None and not self.warm_task.done()):
            return
        # A DELETED TEMPORARY CHAT IS NEVER RE-SPAWNED. A bridge resident from
        # before the temporary pass removed the directory still carries a live
        # watch lease, and its lease loop (or a retire frame) would start a
        # runtime that recreates ``sessions/<id>/`` -- which masks the tombstone
        # for good, since ``deleted_at`` answers only while the directory is
        # absent. Silent here because two of the three callers have nobody to
        # answer; the routes are refused at the pool's door instead.
        if self.deleted_temporary_at() is not None:
            return
        self.warm_task = asyncio.create_task(remote.warm_runtime())

    def deleted_temporary_at(self) -> float | None:
        """When this session was reaped as a temporary chat, or ``None``.

        One stat on the common path (the directory exists); the tombstone file
        is read only when it is gone. A draft has no directory by design and a
        peer's conversation lives on another device, so neither is ever
        answered from this machine's tombstones.
        """
        if self.draft is not None or self.remote_row is not None:
            return None
        from local_operator.session.temporary import deleted_at

        return deleted_at(self.root, self.session_id)

    def _on_runtime_retired(self) -> None:
        """The runtime retired itself; engage its successor now.

        Reached from ``AttachedSession._go_cold(refresh=True)``, i.e. from the
        ``retiring`` frame, which the runtime sends with THE SAME MEANING for a
        move and for a client-side build refresh: "a successor is owed; engage
        one". The TUI has answered it since the build-refresh work landed
        (``_on_runtime_refreshed``, installed at the same seam); the desktop had
        no callback installed at all, so a retired runtime left the viewer cold
        and the chip showing the OLD directory until the user's next send
        happened to engage — the gap this feature's own move exposed.

        A MOVE IS THE CASE THIS EXISTS FOR, AND IT IS THE ONE NOBODY ELSE
        COVERS. A whole-daemon retirement (``server/retire.py``, a build update)
        has its own mechanism and this callback deliberately declines during it:
        ``_schedule_warm`` asks ``assert_admitting`` and the daemon being
        replaced needs no successor spawned inside it. A session runtime retired
        by the VIEWER — which is exactly what a move is — has nothing else: the
        daemon is healthy, nobody is going to replace it, and the successor is
        owed by this frame alone.

        EAGER rather than lazy, for the reason the TUI is: the next prompt would
        engage anyway (``_ensure_bound``), but nothing on the desktop surface
        repaints the chip in the meantime, and the successor's own bind is what
        publishes the new ``frontend.cwd``. Deferring the engage defers the one
        event that settles the chip.

        Runs ON THE EVENT LOOP, which is what lets it create a task directly:
        it is called by the attach client's pump (`_on_disconnected` → this),
        an async method on the loop thread. Cancellation stays correct because
        the task it may create is the bridge's own ``warm_task``, which
        ``_detach()`` cancels.

        AND IT IS NEVER ONLY AN ENGAGE. The retire is the moment the served
        projection's cold facts change and the last chance to restate anything
        the owner's deltas left standing, so the honest replacement is
        published BEFORE the engage attempt and independently of it — see the
        honesty note in the comment below.
        """
        # THE HONEST PROJECTION FIRST, AND IT IS NOT THE ENGAGE'S TO DECLINE
        # (2026-10-10 incident). The facade has already corrected its canonical
        # mirror where a claim outlived its owner
        # (``AttachedSession._drop_liveness_claim``); this frame is what
        # carries that correction — plus the fresh cold triple — to every
        # mounted viewer. Published UNCONDITIONALLY and BEFORE the engage: the
        # ``DaemonRetiring`` decline below is a statement about spawning a
        # successor inside a daemon being replaced, never about what viewers
        # should be told, and session 62480a153ced served
        # ``frontend.streaming: true`` for 6+ minutes precisely because this
        # path published nothing while its only other repair (the successor's
        # snapshot) was declined away.
        try:
            self.publish_frontend_replace()
        except RuntimeError:
            # "frontend state has not synchronized": a retire frame that beat
            # this facade's first sync has no projection to repaint yet — the
            # same not-a-fault read ``roster_jobs`` makes. Its cold triple
            # rides whatever frame follows.
            logger.debug("retire frame for %s arrived before any canonical state", self.session_id)
        if self._passive_dwell_task is not None or (self.users == 0 and not self.subscribers):
            # Passively retained or viewerless bridge: keep the honest cold
            # replacement published above, but never spawn a replacement
            # runtime for an abandoned session.
            logger.debug(
                "not re-engaging %s after retire; bridge has no active viewers",
                self.session_id,
            )
            if self._passive_dwell_task is not None:
                self._schedule_passive_detach()
            return
        try:
            self._schedule_warm()
        except DaemonRetiring:
            # The DAEMON is going, not just this runtime: it latched for
            # retirement and a replacement is on its way. Engaging here would
            # spawn a runtime whose viewer follows it onto a dead address, and
            # the app reconnects to whatever replaces the daemon instead.
            logger.debug("not re-engaging %s; the daemon is retiring", self.session_id)

    async def _expire_watches(self) -> None:
        while True:
            remaining = [
                s.expires
                for s in self.subscribers.values()
                if not s.overflow and s.expires > time.monotonic()
            ]
            if not remaining:
                # LAST lease has expired. Returning here without a final
                # refresh left the runtime holding whatever presence the
                # previous pass asserted -- visible, notifiable -- for the rest
                # of the session, because nothing else recomputes it once the
                # loop is gone. The expiry that ends the loop is exactly the
                # one the runtime still needs to be told about, and since
                # round 3 it is told in the STRONGEST available form: the
                # explicit withdrawal (see ``_withdraw_last_lease``), not a
                # ``(False, False)`` renewal whose shape a transient stream
                # end also carries.
                with contextlib.suppress(ConnectionError, RuntimeError):
                    await self._withdraw_last_lease()
                return
            await asyncio.sleep(max(0, min(remaining) - time.monotonic()))
            with contextlib.suppress(ConnectionError, RuntimeError):
                await self.refresh_watch()

    async def _withdraw_last_lease(self) -> None:
        """No live lease is left: withdraw it EXPLICITLY rather than by lapse.

        THE EARLIEST MOMENT THIS LAYER CAN HONESTLY SAY "the pane left". A
        transient renderer stream end is indistinguishable from a leave at the
        stream boundary -- both close the subscriber -- and that churn is the
        very incident this fix exists for, so the withdrawal waits for the
        lease to run out: 45 s with no beat, with every beat in between keeping
        the loop alive and cancelling this outcome. Sending it at the stream
        pop instead would clear the runtime's session-scoped attach memory on
        every restart and re-open the incident (and would flap the persisted
        interactivity block on a host with no notification channel, whose live
        hidden pane beats ``(False, False)``).

        WHAT IT RECORDS OUTLIVES THE SEND: ``AttachedSession`` keeps the
        withdrawal as the desired state for the next dial, so a runtime engaged
        after the pane left starts detached instead of resurrecting a 45 s
        attachment nobody holds (``session/attached.py::_dial``). The warm
        intent is cleared here for the same reason the not-visible branch
        clears it: no live lease means no pace is owed.
        """
        self._clear_warm_backoff()
        remote = self.remote
        if remote is None:
            return
        await remote.withdraw_desktop_watch()

    def subscribe(
        self,
        *,
        frontend_replace: bool = False,
        supplements: bool = False,
        diff_bindings: bool = False,
        journal_order: bool = False,
        peer_journal_source: bool = False,
        inline_ui: bool = False,
        inline_ui_provider_login: bool = False,
        inline_ui_image_grid: bool = False,
        inline_ui_provider_login_requested: bool | None = None,
        inline_ui_image_grid_requested: bool | None = None,
    ) -> DesktopSubscription:
        """Register one event subscriber.

        ``frontend_replace`` records whether this subscriber's renderer
        understands the desktop-only ``frontend.replace`` frame. It defaults to
        False, so a caller that does not know the flag negotiates nothing and
        the move path treats it as a viewer that must not be left stale.

        ``supplements`` is the same shape for the supplements family (memo §2.7):
        the events route reads ``?supplements=1`` and passes it here, and only a
        subscriber that declared it is handed ``supplement_progress`` frames.
        """
        # A reconnect gets a fresh subscription. Reopening every 500 ms in
        # the benchmark filled all 32 slots before the first 20 s dwell expired.
        # The bridge owns the epoch and replay, so the shortest remaining
        # hold can yield its slot without losing either.
        # Never displace a reader, including one still building its snapshot.
        retiring = None
        if len(self.subscribers) >= SUBSCRIBER_COUNT:
            retiring = min(
                (s for s in self.subscribers.values() if s.dwelling),
                key=lambda s: s.dwell_until,
                default=None,
            )
            if retiring is None:
                raise ValueError("Too many event subscribers")
        if self.move_in_progress and not frontend_replace:
            # FENCE DURING A MOVE (contract §C). A legacy subscriber arriving
            # while the move is between its preconditions and its publication
            # would be mounted across the one frame that tells a viewer the
            # accepted directory, and would then be silently stale for the rest
            # of its life. Refused rather than admitted: after publication the
            # move is over and a fresh subscription gets the normal snapshot.
            raise LegacySubscriberDuringMove(
                "A working-directory move is in progress; this viewer cannot follow it. "
                "Update the desktop app, then reconnect."
            )
        sub = DesktopSubscription(
            frontend_replace=frontend_replace,
            supplements=supplements,
            diff_bindings=diff_bindings,
            journal_order=journal_order,
            peer_journal_source=peer_journal_source,
            inline_ui=inline_ui,
            inline_ui_provider_login=inline_ui_provider_login,
            inline_ui_image_grid=inline_ui_image_grid,
            inline_ui_provider_login_requested=inline_ui_provider_login_requested,
            inline_ui_image_grid_requested=inline_ui_image_grid_requested,
        )
        if retiring is not None:
            # Wait for successful admission, then transfer the slot without
            # yielding so expiry and teardown cannot see a gap between readers.
            del self.subscribers[retiring.id]
            timer = self._dwell_tasks.pop(retiring.id, None)
            if timer is not None:
                timer.cancel()
        self.subscribers[sub.id] = sub
        return sub

    async def events(
        self,
        sub: DesktopSubscription,
        *,
        epoch: str | None,
        after_seq: int,
        entry_times: bool = False,
        open_frame: bool = False,
        condensed: bool = False,
        display_mode: Literal["by-turn", "by-response"] = "by-turn",
        hide_cross_session: bool = False,
        journal_order: bool = False,
        order_ids: list[str] | None = None,
        peer_journal_source: bool = False,
        inline_ui: bool = False,
        delta_resume: bool = False,
        trace_open_id: str | None = None,
        open_timing: OpenFrameTiming | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        gen_at = time.monotonic()
        trace_fields = {} if trace_open_id is None else {"open_id": trace_open_id}
        try:
            cutoff, ring_epoch = self.sequence, self.epoch
            first = self.replay[0][0]["seq"] if self.replay else cutoff + 1
            # A cursor this bridge issued is good only while the stream those frames
            # came from is live; otherwise this viewer is a new one.
            gap = (
                self._view_is_retained()
                or epoch != self.epoch
                or after_seq < first - 1
                or after_seq > cutoff
            )
            replay: list[dict[str, Any]] = []
            if not gap:
                for retained, _base_size in self.replay:
                    if not (
                        after_seq < retained["seq"] <= cutoff
                        and (sub.supplements or not supplement_event_frame(retained))
                        and (
                            sub.journal_order
                            or retained.get("type") != "event"
                            or retained.get("payload", {}).get("type") != JOURNAL_ORDER_EVENT
                        )
                        and (
                            sub.peer_journal_source
                            or retained.get("type") != "event"
                            or retained.get("payload", {}).get("peer_source") is not True
                        )
                    ):
                        continue
                    candidate = (
                        strip_history_delta_family(retained)
                        if not sub.peer_journal_source and history_delta_family_frame(retained)
                        else retained
                    )
                    variant = _inline_ui_frame_for_subscription(
                        candidate,
                        sub,
                        provider_login_capable=self._sub_provider_login_capable(sub),
                        image_grid_capable=self._sub_image_grid_capable(sub),
                    )
                    if variant.byte_len > REPLAY_BYTES:
                        # Only this subscriber resyncs. The base-form replay
                        # retention above remains valid for every other viewer.
                        gap = True
                        replay = []
                        break
                    replay.append(variant)
            disconnected = cut_while_down = False
            # NOT `pending`: `events`'s `finally` uses that name for the
            # exception still propagating through it (main's C5 diagnostic), and
            # two different values under one name in one function is the kind of
            # trap a reader pays for later.
            pending_frames: list[dict[str, Any]] = []
            replayed_sequences = {prior["seq"] for prior in replay}

            def drain(watermark: int) -> None:
                nonlocal disconnected
                while not disconnected:
                    try:
                        item = sub.queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if item is None:  # ``close()``/``_disconnect`` ran mid-build
                        disconnected = True
                        break
                    frame, size = item
                    sub.queued_bytes -= size
                    if kept_past(frame, watermark):
                        pending_frames.append(frame)

            def kept_past(frame: dict[str, Any], watermark: int) -> bool:
                """Whether ``frame`` must still be delivered after a snapshot at ``watermark``."""
                if frame["seq"] > watermark:
                    return True
                if frame.get("type") == RESYNC_MARKER:
                    # The snapshot being cut already carries the state the
                    # oversized frame described: the marker is superseded, and
                    # the next oversized frame must be free to queue its own.
                    sub.resync_pending = False
                    return False
                # Source metadata is not folded into frontend and a bounded
                # snapshot need not carry its IDs. Preserve it through cutover
                # unless this exact frame is already in the initial replay;
                # ordinary frontend facts retain their existing supersession.
                order_fact = (
                    sub.journal_order
                    and frame.get("type") == "event"
                    and frame.get("payload", {}).get("type") == JOURNAL_ORDER_EVENT
                )
                return order_fact and frame["seq"] not in replayed_sequences

            def captured(watermark: int) -> None:
                nonlocal cut_while_down
                # THE CAPTURE INSTANT (``snapshot``'s ``on_capture``), still on the
                # loop and in the same synchronous step as the watermark read: every
                # frame queued so far is ``<= watermark`` and superseded, so drop it
                # now and stop EVICTING -- what the queue receives while the frame
                # is built off the loop is above the watermark and must be kept.
                drain(watermark)
                # A second capture for one frame (``snapshot`` re-read it) covers
                # what the first one had already set aside.
                pending_frames[:] = [f for f in pending_frames if kept_past(f, watermark)]
                sub.captured = True
                cut_while_down = sub.awaiting_live = self._view_is_retained()

            async def cut_snapshot(
                trace_id: str | None = None, *, timing: OpenFrameTiming | None = None
            ) -> dict[str, Any]:
                # ONE argument list for the open snapshot and every in-band
                # resync snapshot (``RESYNC_MARKER``), so a resync restates the
                # world in exactly the shape this subscriber negotiated at open.
                # Only the initial snapshot belongs to the first-paint trace.
                return await self.snapshot(
                    entry_times=entry_times,
                    open_frame=open_frame,
                    condensed=condensed,
                    display_mode=display_mode,
                    hide_cross_session=hide_cross_session,
                    **({"journal_order": True, "order_ids": order_ids} if journal_order else {}),
                    peer_journal_source=peer_journal_source,
                    **supplement_read_options(sub.supplements),
                    **inline_ui_opt_in(inline_ui),
                    **inline_ui_provider_login_opt_in(self._sub_provider_login_capable(sub)),
                    **inline_ui_image_grid_opt_in(self._sub_image_grid_capable(sub)),
                    **cast(
                        "DiffBindingReadOptions",
                        {"diff_bindings": True} if sub.diff_bindings else {},
                    ),
                    on_capture=captured,
                    trace_open_id=trace_id,
                    open_timing=timing,
                )

            # Opt-in snapshot-free delta resume: ONLY when the bridge is live
            # and round-trip verified (never on ``cold: True`` or
            # ``attaching: True`` / ``verified_at is None``, where out-of-band
            # durable writes would be hidden or cached frontend promoted early),
            # ``epoch`` matches, and ``after_seq`` is in-ring (``gap is False``).
            # Zero awaits occur between ``cutoff = self.sequence`` above and
            # ``sub.opened = True`` below, so the cursor split is exact.
            cold_info = self._cold_fields()
            live_remote = self.remote
            live_verified = (
                live_remote is not None
                and not getattr(live_remote, "is_cold", True)
                and getattr(live_remote, "verified_at", None) is not None
                and not cold_info.get("cold", True)
                and not cold_info.get("attaching", False)
            )
            delta_resumed = bool(
                delta_resume
                and epoch is not None
                and epoch == self.epoch
                and not gap
                and live_verified
                and not self._opened_on_less
            )
            snapshot: dict[str, Any] | None = None
            if delta_resumed:
                drain(cutoff)
                sub.captured = True
                sub.opened = True
            else:
                snapshot = await cut_snapshot(trace_open_id, timing=open_timing)
                if open_timing is not None or open_trace.enabled():
                    gen_elapsed_s = time.monotonic() - gen_at
                    if open_timing is not None:
                        open_timing.gen_snapshot_s = gen_elapsed_s
                    if open_trace.enabled():
                        open_trace.mark(
                            "a.gen.snapshot",
                            gen_elapsed_s * 1000,
                            session=self.session_id,
                            open_frame=open_frame,
                            **trace_fields,
                        )
                # THE PRE-OPEN WINDOW ENDS HERE, AND IT IS CLOSED SYNCHRONOUSLY.
                # ``snapshot()`` captures its state and sequence with nothing
                # awaiting between them, and the frames published while it then
                # built the frame off the loop carry ``seq`` above that watermark --
                # which is what makes the split below exact rather than a race:
                # everything at or below the
                # watermark is already inside ``frontend`` and is dropped as
                # superseded, and anything above it is newer than the snapshot and
                # must be delivered after it. Order corrections are the exception:
                # they are not frontend state and their IDs may be outside both the
                # bounded page and order_ids lookup; the drain below preserves them.
                #
                # The frames are drained BEFORE ``open`` is yielded. The overflow
                # policy switched to backpressure at the capture (``captured``),
                # the moment the queue started receiving frames the snapshot does
                # not contain; ``opened`` below keeps it there.
                drain(snapshot["seq"])
                sub.opened = True
                if self.remote_row is not None and (sub.awaiting_live or self.epoch != ring_epoch):
                    # The stream ended while the snapshot was read, so the frames
                    # picked from the ring above are no longer this viewer's.
                    gap, replay = True, []
            open_payload: dict[str, Any] = {
                "subscription_id": sub.id,
                "gap": gap,
                "watch_ttl_seconds": WATCH_TTL,
            }
            if delta_resumed:
                open_payload["delta_resumed"] = True
            if open_frame:
                # LIVE IS COMING, SAID ONE FRAME EARLIER (docs/DESKTOP_API.md
                # §"The open frame"). The snapshot below carries the same fact,
                # but a renderer paints its chrome from this frame — and the cue
                # it draws from a cold snapshot is "nothing is running", which
                # the attach that lands a moment later contradicts. Stating the
                # dial's existence here lets that cue start neutral instead of
                # being corrected in front of the reader.
                #
                # NO HOLD IS ADDED FOR THE DIAL, and the measurement is why: the
                # read envelope already spends READ_FIRST_FRAME_GRACE_S
                # on the attach before this generator runs. A session with no
                # runtime reports ``attaching: false``, so nothing here can delay
                # one.
                open_payload["attaching"] = bool(
                    self._cold_fields().get("attaching", False)
                    if snapshot is None
                    else (snapshot.get("payload") or {}).get("attaching", False)
                )
            if open_trace.enabled():
                open_trace.mark(
                    "a.gen.open_yield",
                    (time.monotonic() - gen_at) * 1000,
                    session=self.session_id,
                    **trace_fields,
                )
            yield {
                "session_id": self.session_id,
                "epoch": self.epoch,
                "seq": cutoff,
                "type": "open",
                "payload": open_payload,
            }
            # Replay receipts BEFORE the authoritative snapshot so cumulative
            # record updates cannot repaint newer snapshot text with old deltas.
            # The open frame is metadata, NOT permission to skip this replay.
            for frame in replay:
                yield frame
            if snapshot is not None:
                if open_trace.enabled():
                    open_trace.mark(
                        "a.gen.snapshot_yield",
                        (time.monotonic() - gen_at) * 1000,
                        session=self.session_id,
                        **trace_fields,
                    )
                yield snapshot
            # Frames still to deliver, in queue order. A deque rather than the
            # old straight iteration because an in-band resync (below) must be
            # able to drop the ones its fresh snapshot supersedes.
            outbox = deque(pending_frames)
            pending_frames.clear()
            while True:
                while outbox:
                    frame = outbox.popleft()
                    if frame.get("type") != RESYNC_MARKER:
                        yield _inline_ui_frame_for_subscription(
                            frame,
                            sub,
                            provider_login_capable=self._sub_provider_login_capable(sub),
                            image_grid_capable=self._sub_image_grid_capable(sub),
                        )
                        continue
                    # IN-BAND RESYNC (see ``RESYNC_MARKER``): a frame no queue
                    # could carry was published here. Mark the break, then cut a
                    # fresh snapshot NOW -- its watermark is at or above the
                    # marker's seq because it is read after this dequeue -- and
                    # split everything behind the marker against it exactly as
                    # the open path does.
                    sub.resync_pending = False
                    if sub.awaiting_live or self._view_is_retained():
                        # An open window keeps its screen across a drop: the resync
                        # it is owed waits for the owner's stream.
                        sub.awaiting_live = True
                        continue
                    # READ BEFORE THE BREAK IS ANNOUNCED: a client clears its rows on
                    # ``gap``, so it is sent only with the snapshot that refills them.
                    try:
                        resynced = await cut_snapshot()
                    except RemoteViewDenied:
                        # The view ended under this read. An open window keeps its
                        # screen and its stream, like every other one here.
                        outbox.clear()
                        pending_frames.clear()
                        continue
                    drain(resynced["seq"])
                    outbox = deque(
                        [prior for prior in outbox if kept_past(prior, resynced["seq"])]
                        + pending_frames
                    )
                    pending_frames.clear()
                    if cut_while_down:
                        # The stream ended while it was read, so this is a new
                        # reader's snapshot, not this window's. It is still owed
                        # one, and gets it when the stream is back.
                        continue
                    yield {"type": "gap", "session_id": self.session_id}
                    yield resynced
                if disconnected:
                    yield {"type": "gap", "session_id": self.session_id}
                    return
                try:
                    item = await asyncio.wait_for(sub.queue.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield {"type": "heartbeat", "session_id": self.session_id}
                    continue
                if item is None:
                    yield {"type": "gap", "session_id": self.session_id}
                    return
                frame, size = item
                sub.queued_bytes -= size
                if frame["seq"] > cutoff:
                    outbox.append(frame)
        except RemoteViewDenied:
            # Refused, not disconnected: there is no view for a dwell to hold.
            self.subscribers.pop(sub.id, None)
            raise
        finally:
            # ONE LINE PER ENDED SUBSCRIBER STREAM, NAMING THE REASON (C5).
            # The drop storm this fix addresses had no readable cause anywhere:
            # the runtime logged the socket dying, the app logged nothing, and
            # "who ended the stream" had to be inferred from write-only
            # bookkeeping. The reason is read from THIS frame's own state --
            # the bridge closing, a subscriber marked overflowed by
            # ``_disconnect``, or the exception (if any) still propagating
            # through this ``finally``: ``GeneratorExit``/``CancelledError``
            # are the ordinary client teardown, anything else is a relay
            # error. Instrumentation only, and the POP is the only part of the
            # cleanup this branch changed: where C5 logged and then dropped the
            # subscription, the dwell below may now HOLD it instead (see
            # RECONNECT_DWELL_S). The reason vocabulary is unchanged and still
            # says what ended the stream; what happens next is the dwell's
            # business.
            pending = sys.exc_info()[1]
            if self._closing:
                reason = "bridge dispose"
            elif sub.overflow:
                reason = "subscriber overflow"
            elif pending is not None and not isinstance(
                pending, (GeneratorExit, asyncio.CancelledError)
            ):
                reason = f"relay error: {type(pending).__name__}"
            else:
                reason = "client disconnect"
            # WARNING, NOT INFO, FOR THE REASON ``server/retire.py`` ALREADY
            # RECORDS: the daemon's console logging runs at ``LOG_LEVEL``'s
            # default WARNING, so three of these four reasons were written and
            # never captured -- measured on the operator's daemon, 0 ``[INFO]
            # local_operator`` lines in ``backend-service.log`` against 9,687
            # WARNING+ ones. A line nobody sees is not a notice, and there is no
            # second log to read: the daemon's stdout and stderr both land in that
            # one file, and ``serve-1111.log`` does not exist.
            #
            # WHY NOT THE TWO OTHER ROUTES TO IT. ``LOG_LEVEL=INFO``
            # (``local_operator/logger.py``, applied to the root logger by
            # ``configure_console_logging``) would also capture the line, at the
            # price of capturing every INFO line in the package to answer one
            # question on a machine nobody reconfigures. A switch of this module's
            # own is worse (F-C): this package has exactly one reader of the
            # desktop environment -- ``desktop.desktop_posture`` -- and
            # ``tests/unit/server/test_desktop_claim.py`` asserts it mechanically;
            # a second read beside it, even for a trace flag, is the shape that
            # guard exists to stop. Promoting the one line that carries the answer
            # is the smallest of the three.
            #
            # WHAT IT SETTLES. The stream churn has two candidate drivers and on
            # the operator's machine they are INDISTINGUISHABLE: the relief valve
            # disconnecting a viewer (``subscriber overflow``) and the
            # cancelled-teardown ordering that destroyed the facade before the
            # dwell could arm (``client disconnect`` at the storm's cadence). Both
            # rotate the epoch through the same ``_detach``, and the shipped client
            # names the SSE close cause nowhere, so neither leaves a client-side
            # trace. The words below are that discriminator, and the vocabulary is
            # deliberately unchanged -- what changes is only whether it survives to
            # a log.
            #
            # ONE LINE PER STREAM END, NEVER PER FRAME, AND DELIBERATELY NOT
            # DAMPED: the RATE is the signal here -- the answer is a count of
            # ``client disconnect`` against ``subscriber overflow`` over a window,
            # so an interval that quieted repeats would sample the ratio this line
            # exists to report. The rate is bounded by the churn itself (the
            # measured storm: ~4 stream ends a minute, 60 opens over 14.6 minutes)
            # and the file by its owner: the desktop app's log transport caps
            # ``backend-service.log`` at 10 MB and rotates the overflow to
            # ``backend-service.old.log`` (measured: 10.03 MiB beside the fresh
            # file). If a future shape ever outran that bound, the pattern to
            # reach for is the attention poll's transition damping above, not an
            # interval on this line.
            logger.warning(
                "desktop stream ended for %s (sub=%s): %s",
                self.session_id,
                sub.id[:8],
                reason,
            )
            # THE TRANSPORT IS GONE; THE BRIDGE NEED NOT BE. The stream is the
            # bridge's only reference, so before the dwell this pop WAS a detach:
            # the facade disposed, the epoch rotated and the client's ~500 ms
            # reconnect paid for a full re-engage and a mandatory gap. Holding the
            # subscription for RECONNECT_DWELL_S is what makes the reopen's
            # `gap:false` a statement the replay can honour.
            #
            # `not sub.overflow` is not tidiness: an overflowed subscription is one
            # the BRIDGE revoked -- a reader that fell behind, or a bridge closing
            # -- and dwelling on it would invert the relief valve and keep a
            # closing bridge alive. What dwells is a subscription that lost its
            # transport with nothing against it. `sub.id in self.subscribers`
            # excludes one another path already removed.
            if RECONNECT_DWELL_S > 0 and not sub.overflow and sub.id in self.subscribers:
                sub.dwelling = True
                await self._arm_dwell(sub)
            else:
                self.subscribers.pop(sub.id, None)
            # ASGI disconnect runs inside a cancelled anyio scope. Cleanup must
            # still reach the runtime; otherwise a dead renderer leaves presence
            # asserted until TTL expiry and the bridge never releases its socket.
            with CancelScope(shield=True), contextlib.suppress(ConnectionError, RuntimeError):
                await self.refresh_watch()


@dataclass(frozen=True)
class _LocatedSession:
    """What one cold lookup resolved: a LOCAL directory, or a PEER's row.

    ONE OBJECT RATHER THAN A TUPLE, because the remote case is not a second kind
    of cwd: it is a different PLACEMENT, and the two readers below must be able
    to tell them apart. A sentinel in ``marker_cwd`` (``""``, a magic string)
    would be a spelling every later reader has to know, and the first one to
    forget it is the one that starts reading a local transcript for an id whose
    conversation is on another machine — the read ``mesh-session-mobility.md``
    §3.4 forbids by name.

    ``remote_row`` is a ``resume.SessionRow`` when a peer holds the id: the row
    carries the owner device, the reachability verdict and the values the viewer
    is seeded with (name, model, cwd), so the placement and the seed come from
    ONE read rather than from two that can disagree.
    """

    cwd: str
    #: The MARKER's own cwd, or ``None`` when the directory's value came from the
    #: checkpoint fallback. Provenance, not decoration — see ``locate()``.
    marker_cwd: str | None
    #: Set when a PEER holds this conversation; ``None`` for one on this disk.
    remote_row: SessionRow | None = None


def _remote_page(rows: list[Any], *, limit: int) -> tuple[list[Any], bool]:
    """The newest ``limit`` rows of ``rows``, and whether older ones remain.

    The same shape ``read_transcript_page`` returns, expressed over the wire's
    rows: a page is the TAIL of what the caller may see, and ``has_more`` means
    "rows older than this page exist", never "this page is partial".
    """
    # The caller already resolved the raw cursor; typed guidance must not
    # consume slots in the now-bounded display window from a legacy runtime.
    visible = [
        row for row in rows if not is_internal_transcript_notice(getattr(row, "custom_type", None))
    ]
    page = visible[-limit:]
    return page, len(visible) > len(page)


def _wire_row_payload(row: Any) -> dict[str, Any]:
    """One wire row projected into the desktop's transcript-entry payload.

    THE SHAPE IS THE DURABLE ENCODER'S, not a new one: ``encode_message_payload``
    writes every local journal row's payload (``exclude_defaults``, the id left to
    the entry envelope that carries it, a ``kind`` telling a user/agent message
    from a host-authored custom row), and the renderer already projects that shape
    for both its durable pages and its wire deltas. A second spelling here would
    be a second vocabulary for one screen.

    THE IMAGE BYTES STAY INLINE, deliberately, and this is the one place the shape
    differs from a local row's: a local row externalises a large block into THIS
    device's store and leaves a digest, and this device has no digest to resolve
    for a peer's conversation (that store is on the peer). The wire carried the
    bytes inline for exactly that reason, so leaving them inline is what keeps the
    image visible instead of degrading it to the "no longer in the transcript"
    placeholder.
    """
    from local_operator.harness.types import CustomMessage
    from local_operator.session.transcript import (
        CUSTOM_KIND_CUSTOM,
        CUSTOM_KIND_MESSAGE,
    )

    kind = CUSTOM_KIND_CUSTOM if isinstance(row, CustomMessage) else CUSTOM_KIND_MESSAGE
    payload = row.model_dump(mode="json", exclude_defaults=True, exclude={"id"})
    return {"kind": kind, **payload}


class PeerSessionUnreachable(Exception):
    """A PEER holds this conversation and this device cannot reach that device.

    THE ONE CASE THE DESKTOP STILL REFUSES TO OPEN, and it is a refusal rather
    than a failure on purpose (``mesh-ui.md`` §1.3): the row is visible, the
    conversation exists, and a viewer built for it could never bind — so the
    answer names the device, the reason in words and the remedy, and the route
    maps it to the 409 ``session_is_remote`` the row already had.

    TYPED HERE RATHER THAN RAISED AS AN HTTP EXCEPTION, because the pool is not a
    route: the desktop routes, the phone daemon and the tests all reach it, and
    the status belongs to whoever is speaking HTTP. ``service/routes`` maps it;
    the sentence it carries is ``remote_open.unreachable_peer_sentence``, which is
    the SAME composer the TUI refuses this exact state with — one situation,
    one description, two surfaces.
    """

    code = "session_is_remote"

    def __init__(self, session_id: str, row: SessionRow) -> None:
        from local_operator.session.remote_open import unreachable_peer_sentence

        super().__init__(unreachable_peer_sentence(session_id, row))
        self.session_id = session_id
        self.row = row


class RemoteViewDenied(Exception):
    """The device holding a conversation does not share it with this one now.

    The owner's explicit answer to a read, never an inference from silence: a
    device that cannot be reached keeps its own answers. Not permanent, since every
    read asks the owner again. Typed here for the reason
    :class:`PeerSessionUnreachable` is; the routes map it to 403.
    """

    code = "remote_view_denied"

    def __init__(self, row: SessionRow | None) -> None:
        from local_operator.resume import UNNAMED_DEVICE

        device = (row.owner_label if row is not None else "") or UNNAMED_DEVICE
        super().__init__(
            f"{device} is not sharing this conversation with this device right now. "
            "Turn on viewing for this device there, then open it again."
        )


def facade_of(bridge: DesktopSessionBridge) -> AttachedSession:
    """The facade of an acquired bridge, for a read.

    Acquiring builds one, so a peer's bridge without it means the owner refused view
    since (:meth:`DesktopSessionBridge._forget_remote_view`): that is the answer.
    """
    remote = bridge.remote
    if remote is None and getattr(bridge, "remote_row", None) is not None:
        raise RemoteViewDenied(bridge.remote_row)
    assert remote is not None
    return remote


class PeerSessionOwnerChanged(Exception):
    """A resident remote bridge is not bound to the newly resolved placement."""

    code = "session_owner_changed"


class PeerAttachmentUnavailable(Exception):
    """A row references an attachment that lives on the PEER's disk.

    An image block in a peer's conversation references a digest in the store of
    the device that holds the conversation, and this device cannot read that
    store: the durable read here is the LOCAL content-addressed store, which is
    empty for an id no local session directory exists for. So the answer is a
    sentence rather than a traceback — a broken ``<img>`` beside a 500 tells the
    user nothing, while this names the device and the reason the bytes are not
    here.

    DISTINCT FROM THE ORDINARY 404, which stays for a digest that resolves
    nowhere at all on a LOCAL conversation: this one is about where the
    conversation lives, not about a missing file.
    """

    code = "attachment_on_peer"

    def __init__(self, session_id: str, row: SessionRow, *, owner_code: str = "") -> None:
        from local_operator.resume import UNNAMED_DEVICE

        self.device = row.owner_label or UNNAMED_DEVICE
        #: The owner's refusal, folded to the sentence's closed ``reason`` set: the
        #: owner's own code says WHY (not referenced, revoked, gone…), which is what
        #: the reader can act on (#3872 Q1-1). The envelope's ``code`` is unchanged.
        self.reason = peer_refusal_reason(owner_code)
        super().__init__(f"{self.code}:{owner_code or 'none'}")
        self.session_id = session_id
        self.row = row


#: Owner refusal codes (``network/files.py``, the authorizer) by the clause of
#: ``attachment_owner_refused`` that tells the reader what happened.
_PEER_REFUSAL_REASONS: dict[str, str] = {
    "not_referenced": "not_referenced",
    "missing": "missing",
    "not_found": "missing",
    "session_not_found": "missing",
    "not_authorised": "not_allowed",
    "not_a_member": "not_allowed",
    "phase_forbidden": "not_allowed",
    "integrity_failed": "integrity",
    "corrupt_source": "integrity",
    "stale_file": "integrity",
}


def peer_refusal_reason(owner_code: str) -> str:
    return _PEER_REFUSAL_REASONS.get(owner_code, "other")


class PeerAttachmentRetryable(Exception):
    """A peer session's bytes could not be fetched NOW; asking again may succeed.

    docs/design/remote-files-parity.md §1's status table: the owner (or this
    device's relay) is unreachable, or the pull is still running at the route's
    wait bound. Both are 504, never 503 — an undeclared 503 under ``/v1/desktop/``
    reads to the renderer as the PLANE closing — and never 409, which the renderer
    treats as permanent. ``pending`` adds ``Retry-After``: the transfer continues and
    the next ask joins it.
    """

    def __init__(
        self,
        session_id: str,
        row: SessionRow | None,
        *,
        pending: bool,
        device: str | None = None,
    ) -> None:
        from local_operator.resume import UNNAMED_DEVICE

        # ``row`` is ``None`` when the owner's row could not be read at all (it is
        # offline, so the listing has no row for it): ``device`` then names it from
        # the listing's silence (#3872 Q3-1/Q3-2).
        self.device = device or (row.owner_label if row is not None else "") or UNNAMED_DEVICE
        self.pending = pending
        self.code = "attachment_fetch_pending" if pending else "attachment_owner_unreachable"
        super().__init__(self.code)
        self.session_id = session_id
        self.row = row


class PeerAttachmentOutdated(Exception):
    """The owner predates mesh file transfer: a named update, never a fallback."""

    code = "attachment_peer_outdated"

    def __init__(self, session_id: str, row: SessionRow) -> None:
        from local_operator.resume import UNNAMED_DEVICE

        self.device = row.owner_label or UNNAMED_DEVICE
        #: The device ID for the command the sentence names: a label can be
        #: ``unnamed device`` or contain spaces, and neither runs (#3872 I1-3).
        self.peer = str(row.owner_device or "") or self.device
        super().__init__(self.code)
        self.session_id = session_id
        self.row = row


class _OnPeer:
    """A digest route's read found no local directory: the peer branch answers."""


_ON_PEER = _OnPeer()


@dataclass(frozen=True)
class PeerAttachmentFile:
    """A peer session's blob, OPENED, for a route to stream.

    Opened before the route answers so a concurrent cache eviction cannot take the
    bytes away mid-body (POSIX keeps an unlinked inode alive for its open fds).
    """

    handle: BinaryIO
    mime_type: str


async def peer_blob(
    root: Path,
    session_id: str,
    row: SessionRow,
    digest: str,
    *,
    member_id: str,
    executors: Any = None,
) -> Any:
    """``digest`` for a peer-held session: store, replica, cache, then one pull.

    docs/design/remote-files-parity.md §1's lookup order — every local step is a
    ``stat``, and only a miss on all three asks the owner, through
    ``remote_files.fetch`` (single-flight, bounded wait). ``member_id`` is the
    session whose transcript references the digest (the child for a subagent's
    image); the owner's ``_session_scope`` admits any session it owns.

    Returns a :class:`~local_operator.remote_files.cache.CachedBlob`. Raises
    :class:`PeerAttachmentUnavailable` for a permanent owner refusal (not
    referenced, view revoked…), :class:`PeerAttachmentOutdated` for an owner
    without mesh file transfer, :class:`PeerAttachmentRetryable` otherwise.
    """
    from local_operator.remote_files import cache as remote_cache

    replicas = tuple(dict.fromkeys((member_id, session_id)))
    blob = await run_interactive(executors, remote_cache.lookup, root, replicas, digest)
    if blob is not None:
        return blob
    if not row.owner_device:
        raise PeerAttachmentUnavailable(session_id, row)
    return await _fetch_peer(
        root, session_id, row, member_id, {"attachment": digest}, digest, replicas
    )


def peer_row(
    root: Path, session_id: str, *, owner: str = "", silence_owner: str = ""
) -> SessionRow:
    """The owner's row for a peer session whose bytes are NOT on this device. Blocking.

    Called only after :func:`local_peer_blob` missed: the row is what a PULL needs,
    never what a local copy needs. ``KeyError`` when every device answered and none
    holds the id (the ordinary 404). When the read missed and a device stayed
    SILENT, the owner may simply be asleep — its sessions drop out of the listing —
    so the answer is the retryable 504, never a "not found" this device cannot
    support (#3872 Q3-1/Q3-2). An indexed asset occurrence can bind ``owner``:
    a different holder of the same id is not that asset's origin. An ID-only
    caller's last-seen index entry can narrow the silence, not pick a holder.
    """
    from local_operator.resume import UNNAMED_DEVICE
    from local_operator.session.remote_open import remote_row_and_silence

    row, silent = remote_row_and_silence(session_id, root, owner_device=owner)
    if row is not None:
        return row
    if silence_owner:
        silent = tuple(peer for peer in silent if peer.device_id == silence_owner)
    if not silent:
        raise KeyError("Unknown session")
    names = dict.fromkeys(peer.name or UNNAMED_DEVICE for peer in silent)
    raise PeerAttachmentRetryable(session_id, None, pending=False, device=", ".join(names))


def indexed_owner(root: Path, session_id: str) -> str:
    """The owner device the Library index recorded for a peer session, or ``""``.

    Blocking. The index keeps a silent owner's sessions (``library/remote.py``
    ages out only devices that answered), so this is the existence proof that
    survives the owner going offline, where the listing's row does not. No index
    file means no proof; it is never created from here.
    """
    from local_operator.library.store import LibraryStore

    store = LibraryStore(root)
    if not store.path.is_file():
        return ""
    try:
        record = store.session(session_id)
    except Exception:  # noqa: BLE001 — an unreadable index proves nothing
        return ""
    return str((record or {}).get("origin_device") or "")


async def local_peer_blob(
    root: Path,
    session_id: str,
    digest: str,
    *,
    member_id: str,
    owner: str = "",
    executors: Any = None,
) -> tuple[Any, SessionRow | None]:
    """``(blob, row)`` for a digest of a session this device holds no directory for.

    THIS DEVICE'S COPIES FIRST, WITHOUT THE OWNER'S ROW (#3872 R3-2/Q3-1/Q3-2):
    store, replica, then the remote-files cache, by ``stat`` only; ``row`` is
    ``None`` for such a hit. Only a miss resolves the row (:func:`peer_row`) and
    pulls through :func:`peer_blob`. Reading the row first made a precached file
    404 exactly when the cache matters most — the owner offline — and dialled a
    listing read for bytes already here.

    The session id stays an EXISTENCE check: a row-free hit needs the id known as
    a peer's session on this device — ``owner`` (the caller's indexed origin, as
    the Library's own occurrence gives) or :func:`indexed_owner`. An id nobody
    recorded takes the row path, as before, so it cannot read the shared store or
    cache by guessing.
    """
    from local_operator.remote_files import cache as remote_cache

    known = owner or await run_interactive(executors, indexed_owner, root, session_id)
    if known:
        replicas = tuple(dict.fromkeys((member_id, session_id)))
        blob = await run_interactive(executors, remote_cache.lookup, root, replicas, digest)
        if blob is not None:
            return blob, None
    row = await run_interactive(
        executors, peer_row, root, session_id, owner=owner, silence_owner=known
    )
    return (
        await peer_blob(root, session_id, row, digest, member_id=member_id, executors=executors),
        row,
    )


async def _fetch_peer(
    root: Path,
    session_id: str,
    row: SessionRow,
    member_id: str,
    source: dict[str, str],
    key: str,
    replicas: tuple[str, ...],
) -> Any:
    """One ``remote_files.fetch``, its failure kinds mapped to the route family."""
    from local_operator.remote_files import fetch as remote_fetch

    try:
        return await remote_fetch.fetch(
            root,
            owner=row.owner_device,
            member_id=member_id,
            source=source,
            key=key,
            session_ids=replicas,
        )
    except remote_fetch.RemoteFetchError as error:
        if error.kind == "outdated":
            raise PeerAttachmentOutdated(session_id, row) from None
        if error.kind in ("unreachable", "pending"):
            raise PeerAttachmentRetryable(
                session_id, row, pending=error.kind == "pending"
            ) from None
        logger.info("peer refused %s of %s: %s", key, member_id, error.code)
        raise PeerAttachmentUnavailable(session_id, row, owner_code=error.code) from None


def _open_blob(blob: Any) -> PeerAttachmentFile:
    from local_operator.remote_files import cache as remote_cache

    handle = remote_cache.open_blob(blob)
    return PeerAttachmentFile(handle=handle, mime_type=blob.mime)


#: How many times the OWNER's own ingest may be re-applied before the bytes this
#: device sends are declared a fixed point of it.
#:
#: TWO IS THE MEASURED NORM: one pass bounds the image (``IMAGE_INGEST_MAX_EDGE``
#: / the byte cap / a baked-in EXIF rotation), the second confirms the result is
#: what the ladder returns for itself. The third is headroom for the one corner
#: that is not obviously idempotent on inspection — line art, whose edge cap is
#: ``IMAGE_MAX_EDGE`` and which could in principle come back as a JPEG that no
#: longer reads as line art. Rather than argue the corner away, the loop is
#: bounded and the corner is handled by :func:`_settle_on_the_owner_ingest`'s
#: fallback below.
_INGEST_SETTLE_PASSES = 3


def _owner_ingest_once(payload: dict[str, str]) -> dict[str, str] | None:
    """The bytes the OWNER's runtime would keep for this payload, or ``None``.

    THE ONE DEFINITION OF THE TRANSFORM, imported rather than restated, and that
    is the whole point of this function: ``session.runtime.server.image_blocks``
    is what every incoming image goes through before admission
    (``serving._image_blocks_async``), so asking IT what the owner will keep
    cannot drift from what the owner actually keeps. It is also where the mime
    comes from — the CONTENT, never the client's declared type.

    ``None`` means the owner would DISCARD this image (``image_blocks`` drops
    undecodable entries rather than failing the turn), which is a fact the caller
    needs: sending bytes the owner will throw away is an attachment the user
    watched leave and will never see again.

    Lazy import, for the reason ``routes/desktop_sessions.decode_images`` states
    about its own: the runtime's server module is a boot cost this one must not
    add for every desktop backend.
    """
    from local_operator.session.runtime.server import image_blocks

    blocks = image_blocks([{"data_b64": payload["data_b64"], "mime_type": payload["mime_type"]}])
    if not blocks:
        return None
    block = blocks[0]
    return {"data_b64": block.data, "mime_type": block.mime_type}


def _settle_on_the_owner_ingest(
    payload: dict[str, str],
) -> tuple[dict[str, str], tuple[dict[str, str], ...]] | None:
    """``(bytes to send, extra payloads to stage)`` for one image, or ``None``.

    WHY A FIXED POINT RATHER THAN ONE PASS. The invariant the read depends on is
    that the digest this device stages EQUALS the digest the owner journals, and
    the owner journals ``image_blocks(what we sent)``. So what we send must be a
    fixed point of that function: then the owner's ingest returns our bytes
    unchanged, and the two digests are the same name by CONSTRUCTION rather than
    by the coincidence that the shipped composer happens to bound at the same
    1024 px (``bound-image.ts``'s ``IMAGE_MAX_EDGE``). One pass gets most images
    there — including the 1025 px screenshot and the EXIF-rotated JPEG, whose
    re-encode bakes the rotation into the pixels — and the second pass is the
    proof rather than an assumption.

    THE FALLBACK, for the pass bound being reached: the bytes to send are still
    the last output, and the ONE payload the owner would make of them is staged
    alongside, so whichever of the two names the owner's row carries resolves
    here. It costs one blob in a corner nothing has reached, and it is strictly
    better than a read that 409s on some photos.
    """
    current = dict(payload)
    for _ in range(_INGEST_SETTLE_PASSES):
        settled = _owner_ingest_once(current)
        if settled is None:
            return None
        if settled == current:
            return current, ()
        current = settled
    return current, ((_owner_ingest_once(current) or current),)


def stage_images_in_store(root: Path | None, payloads: list[dict[str, str]]) -> None:
    """Write already-owner-shaped payloads into ``root``'s attachment store.

    THE READERS THIS IS FOR are ``DesktopSessions.attachment`` and its per-child
    twin, and neither is a decoration: they are how a transcript row that carries
    ``{"attachment": <digest>}`` becomes pixels on this device. A row written on
    a PEER carries a digest whose bytes live in the peer's store (its runtime
    externalised them into its own config dir — see
    ``attachments.store_for_transcript_dir``), so a prompt this device SENT is a
    picture this device could no longer show.

    ONLY WHAT THE OWNER WILL EXTERNALIZE, gated by the same floor the transcript's
    writer uses (``transcript._ATTACHMENT_FLOOR_BYTES``) rather than by a second
    copy of the number. Under the floor the payload stays INLINE in the row and
    every reader already has it; staging it would be a blob nothing references —
    exactly the churn that floor exists to prevent.

    Best effort, and silent: ``AttachmentStore.put`` is documented to answer
    ``None`` instead of raising for undecodable input, a read-only home or a full
    disk, and a mirror that could not be written must not fail a prompt the owner
    would have admitted. The consequence of a miss is the refusal this device
    answers with today (``PeerAttachmentUn``), never a lost turn.
    """
    from local_operator.session.transcript import _ATTACHMENT_FLOOR_BYTES

    store = AttachmentStore(Path(root) / ATTACHMENTS_DIRNAME if root is not None else None)
    for payload in payloads:
        data = payload.get("data_b64") or ""
        if not isinstance(data, str) or len(data) < _ATTACHMENT_FLOOR_BYTES:
            continue
        try:
            store.put(data, str(payload.get("mime_type") or "image/png"))
        except OSError as exc:  # noqa: PERF203 — one bad image costs that image
            logger.debug("peer image could not be staged locally: %s", exc)


def prepare_images_for_owner(
    root: Path | None, images: list[dict[str, str]]
) -> list[dict[str, str]]:
    """Bound every wire image as the OWNER will, stage that, and hand back what to send.

    THE RETURN VALUE IS THE FIX. This is not a mirror bolted beside the request —
    it is the request's images, transformed on the way out: what this returns is
    what the caller must put in the frame, and it is the same bytes that were
    staged. Staging the raw wire payload instead was the round-1 defect: the
    owner does not promise to keep what it is given, so for anything over
    ``IMAGE_INGEST_MAX_EDGE`` (1024 px) or carrying an EXIF ``Orientation`` tag it
    journals the digest of its OWN re-encode, and the device that sent the
    picture still could not read it back.

    THE INVARIANT, stated so a future reader can check it rather than trust it:
    the digest IS the content key, and the bytes we send are a fixed point of the
    owner's ingest (see :func:`_settle_on_the_owner_ingest`), so the name written
    here and the name the owner's row carries are the same name for the same
    bytes. What would break it: a reference that is not the content key (a
    per-install id, a path); a store rooted where ``attachment`` does not look;
    or the owner's ingest gaining a transform that is not a fixed point of
    itself — a new ladder rung that re-encodes what it is given — which would
    make this side's settled bytes diverge again.

    An image the owner would DISCARD is dropped here rather than sent, because
    the alternative is the same silent loss one layer down.

    ``marker`` rides along when the producer knew one, so a sender-side refusal
    still names the chip the user is looking at (``attach_client._refit_images``
    reads it). The bytes it maps to are the bounded ones, which is what the
    owner journals — the marker is a UI fact, not a payload one.
    """
    prepared: list[dict[str, str]] = []
    for image in images:
        if not isinstance(image, dict):
            continue
        data = image.get("data_b64") or image.get("data")
        if not isinstance(data, str) or not data:
            continue
        settled = _settle_on_the_owner_ingest(
            {"data_b64": data, "mime_type": str(image.get("mime_type") or "image/png")}
        )
        if settled is None:
            logger.debug("a peer-bound image was dropped: the owner's ingest refuses it")
            continue
        send, extra = settled
        stage_images_in_store(root, [send, *extra])
        if image.get("marker") is not None:
            send = {**send, "marker": image["marker"]}
        if image.get("origin_path"):
            # The origin path is display metadata, not bytes: it survives the
            # owner-ingest settle untouched (the digest keys the bytes alone).
            send = {**send, "origin_path": image["origin_path"]}
        prepared.append(send)
    return prepared


class TemporaryRefusal(ValueError):
    """A temporary-chat refusal with its wire status, code and catalogued sentence.

    One class for every temporary-chat answer the routes give (409 pin/project/
    not-user, 404 deleted, 422 peer, 500 mark failed) so the failure ladder has
    ONE arm for them and the code is never re-spelled per route. ``extra`` rides
    beside the envelope (``deleted_at`` on the tombstone 404).
    """

    _STATUS = {
        "session_temporary": 409,
        "session_pinned": 409,
        "session_in_project": 409,
        "session_not_user": 409,
        "session_temporary_deleted": 404,
        "session_not_found": 404,
        "temporary_peer_unsupported": 422,
        "temporary_mark_failed": 500,
    }

    def __init__(self, code: str, session_id: str = "", **extra: Any) -> None:
        self.code = code
        self.session_id = session_id
        self.extra = extra
        self.status = self._STATUS.get(code, 409)
        super().__init__(code)

    def envelope(self, *, locale: str | None = None) -> dict[str, Any]:
        """The wire body; ``locale`` as :meth:`Msg.envelope` (``None``: active).

        The desktop routes take the default. A caller OUTSIDE the HTTP plane
        (the relay, the TUI) names its locale, as the envelope-locale ratchet
        requires of every non-route envelope.
        """
        sid = self.session_id
        message = {
            "session_temporary": lambda: _wd.session_temporary(session_id=sid),
            "session_pinned": lambda: _wd.session_pinned(session_id=sid),
            "session_in_project": lambda: _wd.session_in_project(session_id=sid),
            "session_not_user": lambda: _wd.temporary_not_user(session_id=sid),
            "session_temporary_deleted": _wd.session_temporary_deleted,
            "session_not_found": lambda: _wd.session_not_found(session_id=sid),
            "temporary_peer_unsupported": _wd.temporary_peer_unsupported,
        }.get(self.code, lambda: _wd.temporary_mark_failed(session_id=sid))()
        body = message.envelope(code=self.code, locale=locale)
        body.update(self.extra)
        return body


def temporary_deleted_refusal(root: Path, session_id: str) -> TemporaryRefusal | None:
    """The tombstone 404 for ``session_id`` when it is a deleted temporary chat."""
    from local_operator.session.temporary import CODE_DELETED, deleted_at

    stamp = deleted_at(root, session_id)
    if stamp is None:
        return None
    return TemporaryRefusal(CODE_DELETED, session_id, deleted_at=stamp)


class SessionDeletionRefused(ValueError):
    """A hard guard refused an explicit deletion, and nothing was removed.

    A ``ValueError`` so it rides the route ladder's existing 409 arm rather than
    adding a second refusal path beside it — that arm already answers typed
    refusals with ``{"code", "message"}``, and this is one of them.

    ``code`` is the machine contract and ``message`` is the SENTENCE the store
    composed, and the two say different things on purpose: the code names the
    condition (a client keys on it, and it does not vary by which guard fired),
    while the sentence names the specific remedy — stop the session, cancel the
    wake, read the mail, or reconcile a store whose guard could not be read.
    A client that rendered the code would have to invent those four sentences
    itself; a client that rendered only a status would tell the user nothing.

    The same shape ``MoveIndeterminate`` and ``SubagentChildUnavailable`` use
    one arm up, for the same reason: the reader distinguishes conditions by a
    stable token and reads a human sentence beside it.
    """

    code = "session_delete_refused"

    def __init__(self, message: str) -> None:
        super().__init__(message)


# Family discovery lives in ``session_files.family`` (remote files parity C3: the
# relay needs it without this module's import cost); re-exported under the same names.
from local_operator.session_files.family import (  # noqa: E402,F401
    FAMILY_MAX_CHILDREN,
    FAMILY_MAX_DEPTH,
    SubagentChildUnavailable,
    _contained_child_dir,
    _persisted_children,
    _prove_child,
    contained_descendants,
)


def _diff_page(
    session_dir: Path,
    session_id: str,
    call_id: str,
    start: int,
    limit: int,
    offset: int,
    root: Path,
) -> dict[str, Any]:
    """``diff_archive.load_page`` with its refusals mapped to the host's errors.

    Not-found becomes ``KeyError`` (uniform 404 via ``errors()``); a bad page
    request stays :class:`~local_operator.tools.diff_archive.DiffPageRangeError`
    for the route to answer 422.
    """
    from local_operator.tools import diff_archive

    try:
        return diff_archive.load_page(
            session_dir,
            session_id,
            call_id,
            start=start,
            limit=limit,
            offset=offset,
            config_root=root,
        )
    except diff_archive.DiffArchiveNotFound:
        raise KeyError("Unknown tool call") from None


def _persisted_child_for_job(parent_dir: Path, job_id: str) -> str:
    """The child SESSION id the parent's own record gives for one job, or ``""``.

    The second half of the job containment proof (see
    :func:`_contained_child_job`), and it exists for exactly one case: a job row
    whose live lineage is GONE. The comms registry is where a roster row's
    ``session_id`` comes from, and a child that settled long enough ago may have
    been swept out of it while its transcript — and therefore a reader's right to
    open it — is still on disk. A row with no child id would otherwise be refused
    as unreadable, which is a false refusal about a child the parent itself
    launched and recorded.

    The record's ``session_dir`` is reduced to its NAME rather than trusted as a
    path, and the caller then resolves ``sessions/<name>`` and re-applies the
    containment and origin checks. A hand-edited record can therefore name only
    another directory inside ``sessions/`` — and a name that points at a
    non-child is refused there, by the check that is load-bearing regardless of
    which roster supplied the id.
    """
    for record in _persisted_children(parent_dir):
        if str(record_field(record, "job_id", "") or "") != job_id:
            continue
        named = str(record_field(record, "session_id", "") or "")
        if named:
            return named
        raw_dir = record_field(record, "session_dir")
        if raw_dir:
            return Path(str(raw_dir).rstrip("/")).name
    return ""


def _contained_child_job(root: Path, session_id: str, job_id: str, roster: Sequence[Any]) -> Any:
    """The roster row of ``job_id`` as a contained child JOB of ``session_id``, or refuse.

    The job-keyed sibling of :func:`_contained_child_dir`, and the two answer
    different questions: that one proves "this session directory is a child this
    conversation launched", which is what needs a page of its transcript; this
    one proves "this JOB row is one of this conversation's children", which is
    what needs a subscription to its live events. Keying the subscription on the
    child's session id instead would force the bridge to resolve "the job for
    this child" itself, and a child with a superseded attempt has TWO job ids over
    one directory — the reader holds one of them and would be shown the other
    attempt's events, silently.

    Every clause carries the weight that function's docstring states, and two of
    them differ on purpose:

    * **Membership comes from the parent's LIVE roster first** (``roster``, the
      session's own canonical job rows as its owner published them) and from the
      parent's persisted record second (:func:`_persisted_child_for_job`). The
      live half is the stronger witness where it exists — it is the running
      session's own job table, so a launch is in it the moment it is admitted,
      with no write window — and it is the only half that can answer for a child
      whose directory is not materialised yet. What the roster must never be is
      the CALLER's claim: it is read from the owner's canonical state, never from
      the request.
    * **The child's directory may be absent.** A trajectory lives on the JOB, in
      memory, so a child that has not written a directory yet is still
      followable. As in :func:`_contained_child_dir`, an ABSENT directory is not
      a refusal; what is refused is a path that exists and is not a subagent
      child.

    Deliberately does NOT read the filesystem beyond the paths above: this is the
    gate in front of a subscription, so it runs before anything is attached,
    fetched or woken.
    """
    sessions = root / "sessions"
    if not SESSION_ID.fullmatch(session_id) or not JOB_ID.fullmatch(job_id):
        raise SubagentChildUnavailable()
    parent_dir = sessions / session_id
    if not parent_dir.is_dir() or not is_user_session(parent_dir):
        raise SubagentChildUnavailable()
    row = next((job for job in roster if str(getattr(job, "id", "")) == job_id), None)
    child_id = str(getattr(row, "session_id", "") or "") if row is not None else ""
    if not SESSION_ID.fullmatch(child_id):
        child_id = _persisted_child_for_job(parent_dir, job_id)
    if not SESSION_ID.fullmatch(child_id):
        raise SubagentChildUnavailable()
    resolved_root = sessions.resolve()
    try:
        child_dir = (sessions / child_id).resolve()
    except (OSError, RuntimeError):
        # A path that cannot be resolved (a symlink loop) is not a child.
        raise SubagentChildUnavailable() from None
    if not child_dir.is_relative_to(resolved_root):
        raise SubagentChildUnavailable()
    if child_dir.exists() and (
        not child_dir.is_dir() or session_origin(child_dir) != ORIGIN_SUBAGENT
    ):
        raise SubagentChildUnavailable()
    if row is None:
        # A job only the persisted record knows cannot be followed: the live
        # roster is what carries the row a subscription is keyed on, so an
        # answer here would be a subscription nobody could read the result of.
        raise SubagentChildUnavailable()
    return row


def _absent_child_page(state: str, *, before_id: str | None = None) -> dict[str, Any]:
    """The envelope for a child with no readable rows: ``pending`` or ``gone``.

    ``cursor_missing`` mirrors ``DesktopSessionBridge.history``'s
    ``FileNotFoundError`` branch instead of being hardcoded ``False``: a caller
    that paged backwards from a cursor into a transcript that is no longer
    there is in the same position as one whose cursor a compaction replaced,
    and the envelope's documented answer to both is "re-read the tail and
    dedupe by id".
    """
    return {
        "entries": [],
        "has_more": False,
        "cursor_missing": bool(before_id),
        "state": state,
    }


def _first_occurrence_window(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One retained window with each ``_lo_seq`` kept once, at its first position.

    WHY THIS EXISTS (measured, not theorised). The seed a reader receives is read
    back out of the follower's canonical window, and that window is grown by the
    SAME attach connection that is relaying the deltas: ``watch_job`` lands
    before the page fetch, and the owner computes each delta against ITS previous
    published window, so a run of rows emitted between the owner's last publish
    and the seed's install arrives twice — once inside the seed and once as an
    append. 16 opens on a live child reproduced it on every open after the first
    (17 rows for 15 distinct stamps, ``[(12,'turn_start'), (13,'message_start'),
    (12,'turn_start'), (13,'message_start')]``), and a client that folds the rows
    as delivered paints the repeated ones twice. The row a reader cannot lose
    twice is ``message_update``: the reducer has no content-based dedupe by
    design ("the the" is legitimate text).

    FIRST OCCURRENCE WINS, and that is the whole rule: the extra copy is always
    the LATER one (the append that overtook the seed), so keeping the first
    occurrence keeps the window's own order — the seed is deduplicated, never
    re-ordered and never re-stamped. Rows WITHOUT a stamp (an older runtime, a
    restored roster row, a hand-built fixture, which readers must tolerate) are
    kept as they are: identity is what makes the rule possible, and position
    stays the documented fallback for a reader holding them.

    Only the SEED goes through this. An append may still repeat a row the seed
    already carried — the owner re-delivers from its own last published window
    and does not know what a given reader has — which is exactly why the
    documented rule is a stamp watermark rather than a position.
    """
    seen: set[int] = set()
    window: list[dict[str, Any]] = []
    for row in rows:
        stamp = row.get(TRAJECTORY_SEQ_KEY)
        if isinstance(stamp, int):
            if stamp in seen:
                continue
            seen.add(stamp)
        window.append(row)
    return window


def _unavailable_child_trajectory(reason: str) -> dict[str, Any]:
    """The reply for a child job whose live window cannot be handed over.

    One shape for both reasons, with the reason a TOKEN: the reader decides
    between "retry on the next pulse" (``no-owner``) and "stop asking"
    (``unsupported``), and a client that had to match prose would decide wrong
    the first time the copy changed.
    """
    return {
        "rows": [],
        "base_seq": None,
        "total": 0,
        "trajectory_length": 0,
        "watchers": 0,
        "joined": False,
        "available": False,
        "reason": reason,
    }


@dataclass(frozen=True)
class SessionPage:
    """One page of rows, and the pinned conversations the page does not carry.

    WHY A SECOND POPULATION EXISTS. Older than the page means unrendered, and
    a pin is the one fact in a listing that the user chose rather than the
    recency window produced: on a store bigger than the client's page — which
    is the ordinary case, not an edge one — a pin made on an older conversation
    would otherwise have no row anywhere in the app, with no count and no trace
    of it. The operator's store is the measured case: 5,267 sessions against a
    500-row page.

    The TUI reports the same FACT differently, which is why this is not simply
    the desktop half of one promise. A TUI SIDEBAR holds its whole listing and
    draws only a window of it, so an off-page pin is COUNTED there —
    ``+N more pinned — scroll`` — and reachable by scrolling; it does not draw
    its row either. A client that holds one page has no scroll to offer and no
    listing to count against, so the row itself has to come with the answer.
    (``pinned_hidden_ids``, the parameter that sentence is usually about, is the
    other axis entirely: it keeps a HIDDEN session resolvable in the entries a
    sidebar scrolls, where a hidden id is absent because the catalogue never
    built it. An off-page id IS built and is dropped by the ``limit`` slice.)

    TWO LISTS, NOT ONE, and the route concatenates them for the wire. They are
    kept apart here because they answer different questions and only the caller
    knows how it wants them framed: ``rows`` is the page a ``limit`` describes,
    ``off_page`` is the rows the catalogue appended below it because a client
    holding one page must not have to ask twice for them. The wire answer is
    their concatenation, which is also RANK ORDER — every extra ranks below
    every page row by construction — so a client that renders the two as one
    list needs no sort and no marker field.

    THE NAME IS NOT ``pinned_off_page`` ANY MORE, and that is the honest
    consequence of two populations riding one list: the catalogue appends every
    RUNNING row below the window (``CatalogEntry.running``: a
    ``session.catalog.RUNNING_STATUS_CODES`` code or ``background_work``) on
    any scope's first page, and the pinned rows the HEAD page does not carry
    (head only — a scoped answer cannot speak for the pinned set) — so a name
    that mentioned only pins would be a comment that has stopped being true. No
    wire field carries the name: it is internal, and the route concatenates the
    two lists into one ``sessions`` array.

    ``truncated`` keeps its original meaning — the ranking held more rows than
    the page — and deliberately says nothing about the extras: a client uses it
    to know whether more history exists, and an appended row is a row it may
    already be holding rather than history it has not seen.
    """

    rows: list[dict[str, Any]]
    #: Rows the catalogue appended AFTER the page: every RUNNING row below the
    #: window, plus (head answer only) the pinned rows the page does not carry.
    #: Rank order, below every page row — the route's concatenation relies on it.
    off_page: list[dict[str, Any]]
    truncated: bool
    #: The sessions OTHER devices hold, present only for a listing that asked for
    #: them (``include_peers``). A SEPARATE FIELD rather than concatenated here, and
    #: the route concatenates: ``rows`` is the page a ``limit`` describes and
    #: ``truncated`` is a verdict about it, so folding a population that no ``limit``
    #: governs into the same list would make the count mean two things — the trap
    #: ``off_page`` already documents one level up. ``truncated`` says nothing
    #: about these rows, deliberately: a peer's catalogue is not this device's history.
    remote: list[dict[str, Any]] = field(default_factory=list)
    #: The position to resume this page from, or ``None`` at the end of the scope.
    #: Defaulted rather than required so a caller that only reads ``rows`` (the
    #: existing tests and the TUI's own path) keeps constructing this unchanged.
    next_cursor: str | None = None
    #: The request carried a cursor that could not be used, so this page is the
    #: scope's FIRST one. Not an error -- see ``SessionList.cursor_missing``.
    cursor_missing: bool = False
    #: The per-group census, present only when the caller asked for it, already in
    #: the wire shape (``SessionList.counts``): the adapter owns every row's wire
    #: shape, and the counts are one more answer about the same rows.
    counts: dict[str, Any] | None = None


def _counts_payload(census: ScopeCensus | None) -> dict[str, Any] | None:
    """The census in the wire shape (``ScopeCounts``), or ``None`` if unasked.

    Mapped HERE rather than in the route, for the reason every other wire shape on
    this path lives here: the adapter owns what an answer looks like, and the
    counts are one more answer about the same rows. ``None`` stays ``None`` rather
    than becoming an empty census, so "this request did not ask" and "this store
    holds nothing" stay different answers (the second is ``total: 0``).
    """
    if census is None:
        return None
    return {
        "total": census.total,
        "active": census.active,
        "unbound": census.unbound,
        # Order is the census's own (``-total, kind, name``) and is NOT re-sorted
        # here: a second ordering authority is how two readers come to disagree
        # about what "the biggest group" is.
        "scopes": [
            {
                "kind": tally.kind,
                "name": tally.name,
                "total": tally.total,
                "active": tally.active,
            }
            for tally in census.scopes
        ],
    }


#: How long a minted draft stays resolvable, in seconds. Long enough to cover a
#: user typing a first message (the mint fires on the pane's first keystroke),
#: short enough that an abandoned pane's registry entry does not outlive the
#: runtime a warm for it started (that runtime's own idle drain is the shorter
#: clock; this is the backstop for a pane that closed before any warm).
DRAFT_TTL_S = 1800.0

#: How many registered drafts ONE daemon holds. Minting at the cap evicts the
#: OLDEST, the same "bounded, and the newest is the one in use" reasoning as
#: ``BRIDGE_COUNT`` — with the same honest cost: an evicted draft's warm is
#: wasted (its runtime drains unowned) and its ``create`` falls back to a fresh
#: id, exactly as an expired one does.
DRAFT_COUNT_MAX = 32


@dataclass
class _Draft:
    """One minted, not-yet-materialised new-chat pane; in-memory only.

    THE STATE IS DELIBERATELY MINIMAL (spec §1.2): the birth selection ``create``
    will persist into the marker, the cwd the pane's bridge opens on, and when
    it was minted. A minted but never-warmed pane costs one dict entry — no
    directory, no marker, no runtime record (mint writes no files).

    NO ``target``, AND NO ``request_id``, DELIBERATELY (round-1 review N1). The
    create body stays authoritative for ``cwd``/``target``/``model`` — the
    draft supplies the ID and the warm and nothing else (spec §1.4) — and retry
    safety is the ROUTE's receipt row (``draft:<request_id>``), which a replay
    answers without ever touching this registry. Storing either would read as
    load-bearing state that nothing loads; ``target`` is still VALIDATED by
    ``mint_draft`` (its admission is a parameter, not a stored field) because
    the mint documents the same refusals ``create`` gives.

    ``model`` is the NORMALISED spec (``_draft_model_spec``'s answer), never the
    raw wire selection: it is the same type ``draft_birth_selection`` reads back
    out of the marker after ``create`` writes it, and it is handed to the facade
    in exactly that shape.
    """

    draft_id: str
    cwd: str
    model: ModelSpec | None
    created: float


class DraftAlreadyMaterialised(ValueError):
    """``create`` named a draft id whose session already exists on disk.

    THE REFUSAL, not a fallback: minting fresh here would answer a create that
    named a conversation with a DIFFERENT, empty one, and "create onto an
    existing conversation" must never answer with someone else's id (spec
    §1.4). The draft cannot be "used" either — it was consumed by the create
    that materialised it — so the only honest answer is to say so.

    A ``ValueError`` so it rides the route ladder's refusal arms, with its own
    child of that ladder rendering it as the 422 the spec fixes; ``code`` is the
    machine contract and the sentence names the remedy (open the conversation
    the draft already became).
    """

    code = "draft_already_materialised"

    def __init__(self, message: str) -> None:
        super().__init__(message)


#: ``RUNNING_STATUS_CODES`` — the five status codes the desktop UI files under
#: RUNNING — lives in ``session.catalog`` and is imported above, because the
#: catalogue is the layer that decides a first page's membership with no client
#: present (see ``RUNNING_STATUS_CODES``'s own note there). This module reads the
#: same set for a second, narrower reason: which rows buy a ``last_user_at``
#: scan, stated at that read below.


def _copy_session_page(page: SessionPage) -> SessionPage:
    """Return a shallow copy of ``page`` so coalesced callers never alias row dicts."""
    return SessionPage(
        rows=[dict(row) for row in page.rows],
        off_page=[dict(row) for row in page.off_page],
        truncated=page.truncated,
        next_cursor=page.next_cursor,
        cursor_missing=page.cursor_missing,
        counts=copy.deepcopy(page.counts) if page.counts is not None else None,
        remote=[dict(row) for row in page.remote],
    )


RESIDENT_PIN_MIN_TTL_S: Final[float] = 15.0
RESIDENT_PIN_MAX_TTL_S: Final[float] = 300.0
RESIDENT_PIN_DEFAULT_TTL_S: Final[float] = 90.0
RESIDENT_PIN_HEARTBEAT_S: Final[float] = 15.0
#: Hard upper bound on simultaneous distinct resident pin bindings per daemon.
RESIDENT_PIN_MAX_ACTIVE: Final[int] = 2


class _CallerSearchCancelled(Exception):
    """Internal: this caller's cancel token fired while sharing a flight."""


@dataclass(slots=True)
class _SearchFlight:
    """One shared in-flight local search with refcounted cooperative cancel."""

    loop: asyncio.AbstractEventLoop
    cancel: threading.Event
    task: asyncio.Task[list[SessionMatch]]
    waiters: int = 0


@dataclass
class _ResidentPin:
    """TTL-bounded server-side residency lease holding one bridge & runtime warm."""

    binding: str
    session_id: str
    bridge: DesktopSessionBridge
    stack: contextlib.AsyncExitStack
    expires_at: float
    expires_at_wall: float
    ttl_s: float
    heartbeat_task: asyncio.Task[None] | None = None
    released: bool = False


_LIST_PAGE_CACHE_TTL_S: Final[float] = 1.5
_LIST_PAGE_CACHE_MAX: Final[int] = 8
#: Maximum on-page sessions to stat-validate per cache hit (all active/running/
#: bridged rows are always included on top of this cap).
_LIST_PAGE_WATCHED_ROWS_CAP: Final[int] = 64


@dataclass(slots=True)
class _CachedListPage:
    """Short-TTL validated sidebar base-page cache entry.

    ``page`` is always local-only (``remote=[]``) and carries the
    ``status_stamps`` captured BEFORE the producing scan began; joining callers
    and cache hits always receive those pre-scan stamps (never overwritten with
    a newer caller's revisions). ``pins`` preserves the exact pin snapshot from
    that scan so ``include_peers=True`` projects remote rows against the same
    pin set without a second ``read_pins`` call.
    """

    page: SessionPage
    pins: frozenset[str]
    cached_at: float
    base_validator: tuple[Any, ...]
    watched_sessions: tuple[str, ...]
    sessions_sig: tuple[Any, ...]
    watched_agents: tuple[str, ...]
    agents_sig: tuple[Any, ...]


class _DesktopPeerRowsRefresher:
    """Stale-while-revalidate peer listing refresher for desktop sidebar lists.

    Mirrors ``mobile/daemon.py::_PeerRowsRefresher`` while routing blocking
    ``peer_rows.read_listing(root, ttl_s=0)`` onto the dedicated ``mesh``
    executor lane (``lop-io-mesh``) so slow peer relay ``socket.recv()`` calls
    never starve ``lop-io-fast``, ``lop-io-bg``, or ``lop-io-default``.
    """

    def __init__(self, root: Path, *, executors: Any = None) -> None:
        self._root = root
        self._executors = executors
        self._flight: tuple[asyncio.AbstractEventLoop, asyncio.Task[bool]] | None = None

    def _start(self) -> asyncio.Task[bool]:
        loop = asyncio.get_running_loop()
        flight = self._flight
        if flight is not None and flight[0] is loop and not flight[1].done():
            return flight[1]

        async def _run() -> bool:
            from local_operator.session import peer_rows

            try:
                await run_mesh(self._executors, peer_rows.read_listing, self._root, ttl_s=0)
                return True
            except Exception:  # noqa: BLE001 — peer refresh is best-effort
                logger.debug("desktop list: peer listing refresh failed", exc_info=True)
                return False

        task = loop.create_task(_run(), name="desktop-peer-rows-refresh")

        def _cleanup(done: asyncio.Task[bool]) -> None:
            if self._flight is not None and self._flight[1] is done:
                self._flight = None
            if not done.cancelled():
                done.exception()

        task.add_done_callback(_cleanup)
        self._flight = (loop, task)
        return task

    def kick(self, *, force: bool = False) -> asyncio.Task[bool] | None:
        """Start one single-flight background refresh on ``mesh`` without waiting.

        When ``force`` is False (the default, used by boot warmup), returns
        ``None`` without dialling if ``peer_rows`` already holds a fresh
        listing (``age < LISTING_TTL_S``).
        """
        if not force:
            from local_operator.session import peer_rows

            age = peer_rows.listing_age_s(self._root)
            if age is not None and age < peer_rows.LISTING_TTL_S:
                return None
        try:
            return self._start()
        except RuntimeError:
            return None

    async def ensure_warm(self) -> None:
        """Ensure ``peer_rows`` cache is populated without blocking warm/stale reads.

        - Warm (``age < LISTING_TTL_S``): returns immediately (0 ms).
        - Stale (``age >= LISTING_TTL_S``): kicks ONE single-flight background
          refresh on ``mesh`` and returns immediately.
        - Cold (``age is None`` or non-finite, e.g. seeded-only entry): awaits
          the single-flight ``mesh`` refresh (shielded so a disconnecting
          caller cannot cancel a shared fan-out). Any refresh failure is
          absorbed here; callers project strictly with ``cached_only=True`` so
          the event loop never dials and any seeded row stays intact.
        """
        from local_operator.session import peer_rows

        age = peer_rows.listing_age_s(self._root)
        if age is None or not math.isfinite(age):
            with contextlib.suppress(Exception):
                await asyncio.shield(self._start())
            return
        if age >= peer_rows.LISTING_TTL_S:
            self._start()

    async def close(self) -> None:
        """Cancel and await any in-flight refresh task during shutdown."""
        flight = self._flight
        self._flight = None
        if flight is None:
            return
        _loop, task = flight
        if not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task


#: Marker size cap for the synchronous locate fast path: a desktop marker is a
#: tiny JSON document; anything larger takes the ordinary off-loop flight.
_LOCATE_FAST_MARKER_MAX_BYTES = 64 * 1024


def _stat_sig(path: Path) -> tuple[int, int, int, int] | None:
    """Cheap stat fingerprint ``(ino, mtime_ns, ctime_ns, size)``, creating nothing."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)


def _facade_source_signature(root: Path, session_id: str) -> tuple[Any, ...]:
    """Fingerprint of the durable inputs a cold facade is built from.

    The journal's PHYSICAL source (plain file or archive, resolved exactly as
    the cold reader resolves it) and the desktop marker (birth model selection)
    are what a change after a prewarm would make the built facade stale:
    a moved journal invalidates the deferred record/restored roster, a changed
    marker changes the seeded model. A few stats, no reads, no writes.
    """
    directory = root / "sessions" / session_id
    try:
        transcript, _codec = compression.transcript_source(directory)
    except OSError:
        transcript = directory / TRANSCRIPT_FILENAME
    return (
        _stat_sig(transcript),
        _stat_sig(directory / DESKTOP_MARKER_NAME),
        # Sidecars AttachedSession.cold folds into the facade state as well
        # (attachment/goal via ``_cold_goal``, roster via
        # ``_restore_cold_subagents``); an absent file is a valid state and
        # stats as ``None`` both times.
        _stat_sig(directory / ATTACHMENT_SIDECAR_FILENAME),
        _stat_sig(directory / GOAL_SIDECAR_NAME),
        _stat_sig(directory / SUBAGENT_ROSTER_SIDECAR),
    )


def _watched_sessions_sig(root: Path, session_ids: Sequence[str]) -> tuple[Any, ...]:
    """Stat signature of each watched session's directory and transcript file."""
    sessions_dir = root / "sessions"
    sigs: list[Any] = []
    for sid in session_ids:
        sdir = sessions_dir / sid
        sigs.append((sid, _stat_sig(sdir), _stat_sig(sdir / TRANSCRIPT_FILENAME)))
    return tuple(sigs)


def _watched_agents_sig(root: Path, agent_ids: Sequence[str]) -> tuple[Any, ...]:
    """Stat signature of each bound agent's ``agent.yml`` on a cached page."""
    agents_dir = root / "agents"
    return tuple((aid, _stat_sig(agents_dir / aid / "agent.yml")) for aid in agent_ids)


def listed_facade_head_ids(root: Path) -> tuple[str, ...]:
    """Derive the sidebar-head ids to prewarm at boot from the session store.

    Read-only, using the same catalogue listing the sidebar list route reads
    in the sidebar's own ACTIVITY head order (``sort=activity``): pinned local
    rows first, then the rest of the local non-archived, non-temporary rows,
    newest activity first, capped at ``WARM_FACADE_CANDIDATE_LIMIT``. Nothing
    is written (no file, no cache), so a fresh install and the desktop read
    plane stay untouched; an unreadable or missing store yields no candidates,
    never a failure.
    """
    try:
        pins = set(read_pins(root))
        page = catalogue_page(
            root,
            scope=None,
            cursor=None,
            limit=WARM_FACADE_CANDIDATE_LIMIT,
            include_archived=False,
            include_temporary=False,
            pinned_off_page=tuple(pins),
            sort=CATALOGUE_SORT_ACTIVITY,
        )
    except Exception:  # noqa: BLE001 — a prewarm hint must never fail boot
        logger.debug("desktop listed facade head unavailable", exc_info=True)
        return ()
    ids: list[str] = []
    seen: set[str] = set()
    for entry in page.entries:
        sid = entry.id
        if sid in seen or not SESSION_ID.fullmatch(sid):
            continue
        if entry.row.archived or entry.row.temporary:
            continue
        seen.add(sid)
        ids.append(sid)
    ordered = [sid for sid in ids if sid in pins] + [sid for sid in ids if sid not in pins]
    return tuple(ordered[:WARM_FACADE_CANDIDATE_LIMIT])


#: The file under ``run/serve`` carrying one serve image's HOT SET to the image
#: that replaces it (an in-place ``execve`` move keeps the pid, see
#: ``server/reload``). The leaving image writes the pool's own priority order;
#: the arriving image's boot prewarm consumes it ONCE before deriving the
#: sidebar head from the session store. One-shot and pid-scoped: an ordinary
#: stop/start gets a new pid, and a stale file is unlinked on the next boot
#: either way.
#:
#: NOT A ``.json`` NAME, DELIBERATELY: ``run/serve`` is the serve-record
#: namespace, and every reader of it (``session.runtime.registry.scan``,
#: ``server.registry``, ``update._entry_names`` / ``_serve_records_under``)
#: globs ``*.json`` and treats each one as a ``ServeRecord`` — an unparseable
#: one is reaped by a sweep and marks the namespace unreadable for install
#: pruning. ``lop update`` runs those reaping scans every 0.2 s while the moved
#: daemon boots, so a ``.json`` handoff would be deleted before the successor
#: could read it (review round 1 BLOCKER). The ``generation`` boot counter
#: beside the records lives under its own non-``.json`` name for the same
#: reason; the scanners filter on the suffix, not on the directory.
PREWARM_HANDOFF_FILENAME = "prewarm-handoff"

#: Observe-only outcome record beside the one-shot marker (same run dir, same
#: non-``.json`` basename shape for the serve-record scanner reason above):
#: rewritten by the leaving image when it stages the marker or skips it, and by
#: the arriving image when it consumes the marker. Nothing reads it to decide
#: behaviour. The marker itself is one-shot (removed on consume) and the
#: handoff's only other trace is WARNING lines on the serve's stderr, which the
#: desktop app owns as a pipe — so after a move this file is the durable answer
#: to "was the handoff written, consumed, or seeded, and with which ids?".
PREWARM_HANDOFF_RECORD_FILENAME = "prewarm-handoff-record"

#: How long a move handoff stays valid. The exec plus the next image's import
#: and lifespan is ~20-30 s on a loaded host; five minutes covers that with
#: margin and keeps a long-abandoned file from warming unrelated sessions.
PREWARM_HANDOFF_MAX_AGE_S = 300.0

#: At most the warm LRU's capacity: the arriving image can keep no more than
#: ``WARM_FACADE_LIMIT`` facades warm, and ids beyond that only churn the head
#: it just built (review round 1 BLOCKER 2).
PREWARM_HANDOFF_LIMIT = WARM_FACADE_LIMIT


def prewarm_handoff_path(config_dir: Path) -> Path:
    """Path of the one-shot pre-move warm-set handoff (creates nothing)."""
    return registry.run_dir(config_dir, SERVE_RUN_DIRNAME) / PREWARM_HANDOFF_FILENAME


def prewarm_handoff_record_path(config_dir: Path) -> Path:
    """Path of the handoff outcome record beside the marker (creates nothing)."""
    return registry.run_dir(config_dir, SERVE_RUN_DIRNAME) / PREWARM_HANDOFF_RECORD_FILENAME


def _read_prewarm_handoff_record(config_dir: Path) -> dict[str, Any]:
    """The previous outcome record as a dict, or ``{}`` — never raises."""
    try:
        payload = json.loads(prewarm_handoff_record_path(config_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_prewarm_handoff_record(config_dir: Path, payload: dict[str, Any]) -> None:
    """Atomically rewrite the outcome record; best-effort, never raises.

    Staged like the marker itself (same-directory temp file, 0600,
    ``os.replace``) so a reader sees a whole record or the previous one. Every
    failure is swallowed: the record exists to observe the handoff and must
    never break the handoff, a reload, or a boot.
    """
    try:
        registry.ensure_run_dir(config_dir, SERVE_RUN_DIRNAME)
        target = prewarm_handoff_record_path(config_dir)
        fd, tmp = tempfile.mkstemp(
            dir=target.parent, prefix=".prewarm-handoff-record.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            os.chmod(tmp, 0o600)
            os.replace(tmp, target)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except Exception:  # noqa: BLE001 — observe-only: never break the handoff
        logger.warning("[facade-prewarm] handoff record not written", exc_info=True)


def record_prewarm_handoff_skipped(config_dir: Path, reason: str) -> None:
    """Record that this move attempted a handoff and had nothing to write.

    Observe-only and best-effort (never raises): the durable "not written"
    half of the outcome record, so a post-move reader can tell a leaving image
    with an empty hot set from one that never ran the capture at all.
    """
    try:
        _write_prewarm_handoff_record(
            config_dir,
            {
                "written": None,
                "consumed": None,
                "skipped": {"at": time.time(), "pid": os.getpid(), "reason": reason},
            },
        )
    except Exception:  # noqa: BLE001 — observe-only: never break a move
        logger.warning("[facade-prewarm] handoff skipped record not written", exc_info=True)


def _written_from_marker(marker: dict[str, Any]) -> dict[str, Any]:
    """The record's ``written`` half rebuilt from a consumed marker payload."""
    written_at = marker.get("written_at")
    pid = marker.get("pid")
    values = marker.get("ids")
    ids = _clean_handoff_ids(values) if isinstance(values, list) else ()
    return {
        "at": (
            float(written_at)
            if isinstance(written_at, (int, float)) and not isinstance(written_at, bool)
            else None
        ),
        "pid": pid if isinstance(pid, int) and not isinstance(pid, bool) else None,
        "ids": list(ids),
        "count": len(ids),
    }


def _written_matches_marker(written: Any, marker: dict[str, Any]) -> bool:
    """True when the record's ``written`` snapshot IS this marker's write."""
    if not isinstance(written, dict):
        return False
    written_at = marker.get("written_at")
    return (
        isinstance(written_at, (int, float))
        and not isinstance(written_at, bool)
        and written.get("at") == float(written_at)
        and written.get("pid") == marker.get("pid")
    )


def _record_prewarm_handoff_consumed(
    config_dir: Path,
    ids: Sequence[str],
    *,
    marker: dict[str, Any] | None,
    rejection: str | None,
) -> None:
    """Rewrite the outcome record after a marker was read and removed."""
    try:
        clean = list(ids)
        consumed: dict[str, Any] = {
            "at": time.time(),
            "pid": os.getpid(),
            "seeded": len(clean),
            "first": clean[0] if clean else None,
        }
        if rejection is not None:
            consumed["reason"] = rejection
        written = _read_prewarm_handoff_record(config_dir).get("written")
        if marker is None:
            written = written if isinstance(written, dict) else None
        elif not _written_matches_marker(written, marker):
            written = _written_from_marker(marker)
        _write_prewarm_handoff_record(
            config_dir, {"written": written, "consumed": consumed, "skipped": None}
        )
    except Exception:  # noqa: BLE001 — observe-only: never break a consume
        logger.warning("[facade-prewarm] handoff record not updated", exc_info=True)


def _record_prewarm_handoff_warmed(
    config_dir: Path,
    *,
    first: str | None = None,
    first_settled: bool | None = None,
    first_ms: float | None = None,
    entries: Sequence[dict[str, Any]] | None = None,
    seen: int | None = None,
    warm: int | None = None,
    pass_ms: float | None = None,
) -> None:
    """Merge the arriving image's warm-pass outcome into the handoff record.

    Observe-only, best-effort, and the durable half of "was the carried
    conversation actually warm when the UI opened it?": the marker itself is
    gone after consume and the only other trace is the serve log's WARNING
    lines on a stderr pipe that can lose its reader. ``warmed.first_at`` is
    stamped when the first carried id's outcome is known (whether it was
    already warm or finished building), ``first_ms`` is its build time, and
    ``ids`` carries one bounded ``{id, settled, ms}`` row per carried id once
    the pass runs. Every failure is swallowed: observing the handoff must
    never break the warm pass.
    """
    try:
        record = _read_prewarm_handoff_record(config_dir)
        payload = record.get("warmed")
        warmed: dict[str, Any] = dict(payload) if isinstance(payload, dict) else {}
        now = time.time()
        if first is not None:
            warmed["first"] = first
            if first_settled is not None and "first_settled" not in warmed:
                warmed["first_settled"] = bool(first_settled)
                warmed["first_at"] = now
            if first_ms is not None and "first_ms" not in warmed:
                warmed["first_ms"] = round(float(first_ms), 1)
        if entries is not None:
            warmed["ids"] = [dict(entry) for entry in entries]
        if seen is not None:
            warmed["seen"] = int(seen)
        if warm is not None:
            warmed["warm"] = int(warm)
        if pass_ms is not None:
            warmed["ms"] = round(float(pass_ms), 1)
        warmed["updated_at"] = now
        record["warmed"] = warmed
        _write_prewarm_handoff_record(config_dir, record)
    except Exception:  # noqa: BLE001 — observe-only: never break the warm pass
        logger.warning("[facade-prewarm] handoff warmed record not updated", exc_info=True)


def _clean_handoff_ids(session_ids: Sequence[str]) -> tuple[str, ...]:
    clean: list[str] = []
    seen: set[str] = set()
    for raw in session_ids:
        if not isinstance(raw, str) or raw in seen or not SESSION_ID.fullmatch(raw):
            continue
        seen.add(raw)
        clean.append(raw)
        if len(clean) >= PREWARM_HANDOFF_LIMIT:
            break
    return tuple(clean)


def write_prewarm_handoff(config_dir: Path, session_ids: Sequence[str]) -> int:
    """Write the pre-move hot set for the image replacing this one; returns count.

    Staged (temp file in the same directory, 0600, ``os.replace``) so a reader
    sees the whole payload or none, like the serve record. ``pid`` is this
    process's, which an in-place ``execve`` keeps: a file left by an unrelated
    process is never consumed. Best-effort at the call site — a move must never
    fail because the hint could not be written.
    """
    clean = _clean_handoff_ids(session_ids)
    if not clean:
        record_prewarm_handoff_skipped(config_dir, "no valid session ids")
        return 0
    directory = registry.ensure_run_dir(config_dir, SERVE_RUN_DIRNAME)
    target = directory / PREWARM_HANDOFF_FILENAME
    payload: dict[str, Any] = {
        "pid": os.getpid(),
        "written_at": time.time(),
        "ids": list(clean),
    }
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".prewarm-handoff.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        os.chmod(tmp, 0o600)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    # Observe-only and best-effort: a new marker is a new handoff cycle, so any
    # ``consumed`` from an earlier cycle is cleared.
    _write_prewarm_handoff_record(
        config_dir,
        {
            "written": {
                "at": payload["written_at"],
                "pid": payload["pid"],
                "ids": list(clean),
                "count": len(clean),
            },
            "consumed": None,
            "skipped": None,
        },
    )
    # WARNING, not INFO: the desktop serve root runs at WARNING, and the move
    # is exactly the moment an operator needs to see the handoff existed (the
    # file itself is gone by the time anyone looks at run/serve).
    logger.warning(
        "[facade-prewarm] handoff written: %d ids, first=%s",
        len(clean),
        clean[0],
    )
    return len(clean)


def consume_prewarm_handoff(
    config_dir: Path, *, max_age_s: float = PREWARM_HANDOFF_MAX_AGE_S
) -> tuple[str, ...]:
    """Read AND remove the one-shot pre-move hot set, or ``()``.

    Valid only for the SAME pid within ``max_age_s`` — the property that makes
    a file written before an in-place exec safe to trust in the successor and
    useless after an ordinary stop/start. Every path removes the file: a stale
    or malformed handoff must not survive to be read by another boot. A marker
    that WAS present always rewrites the outcome record (best-effort) with
    ``consumed`` — ``seeded`` is the number of validated ids returned for
    seeding (0 plus a ``reason`` when the marker was rejected: ``other-pid``,
    ``stale``, ``empty`` or ``unreadable``) — so the outcome stays readable
    after the one-shot file is gone.
    """
    path = prewarm_handoff_path(config_dir)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return ()
    ids: tuple[str, ...] = ()
    marker: dict[str, Any] | None = None
    rejection: str | None = None
    try:
        payload = json.loads(raw)
        if isinstance(payload, dict):
            marker = payload
            written_at = payload.get("written_at")
            age = time.time() - float(written_at) if isinstance(written_at, (int, float)) else None
            values = payload.get("ids")
            if payload.get("pid") != os.getpid():
                rejection = "other-pid"
            elif age is None or isinstance(written_at, bool):
                rejection = "unreadable"
            elif not (-60.0 <= age <= max_age_s):
                rejection = "stale"
            elif not isinstance(values, list):
                rejection = "unreadable"
            else:
                ids = _clean_handoff_ids(values)
                if not ids:
                    rejection = "empty"
        else:
            rejection = "unreadable"
    except (ValueError, TypeError):
        ids = ()
        marker = None
        rejection = "unreadable"
    finally:
        try:
            path.unlink()
        except OSError:
            pass
    _record_prewarm_handoff_consumed(config_dir, ids, marker=marker, rejection=rejection)
    return ids


class DesktopSessions:
    """Bounded adapter cache; canonical identity lives in the session directory."""

    def __init__(
        self,
        root: Path,
        *,
        retiring: Callable[[], bool] | None = None,
        executors: Any = None,
    ) -> None:
        self.root = root
        self._executors = executors
        # Cached (canonical_root, root_key) for hot Computer session probes.
        self._canonical_root_key: tuple[Path, str] | None = None
        self.bridges: dict[str, DesktopSessionBridge] = {}
        #: Evicted bridges still closing, by session id (:meth:`_retire_bridge`).
        self._retiring_bridges: dict[str, asyncio.Task[None]] = {}
        self.lock = asyncio.Lock()
        #: Single shared 1 Hz attention coordinator for all local bridges in
        #: this pool (started lazily on first registration, closed in ``close``).
        self.attention_coordinator = AttentionCoordinator(
            AttentionStore(root / "attention.db"),
            executors=executors,
        )
        #: Monotone write epoch fencing in-flight ``list()`` coalescing so a
        #: read arriving after any mutation never joins a pre-write scan.
        self._list_mutation_epoch: int = 0
        self._inflight_lists: dict[
            tuple[Any, ...],
            tuple[int, asyncio.AbstractEventLoop, asyncio.Task[tuple[SessionPage, frozenset[str]]]],
        ] = {}
        #: Short-TTL (1.5 s, max 8 entries) validated local base-page cache for
        #: ``list()`` (shared by ``include_peers=False`` and ``include_peers=True``).
        #: Invalidated by ``_list_mutation_epoch``, filesystem doorbells/dirs/index
        #: files, ``AttentionStore`` revision, active bridges, and watched session
        #: transcripts.
        self._list_page_cache: OrderedDict[tuple[Any, ...], _CachedListPage] = OrderedDict()
        #: Stale-while-revalidate peer listing refresher on the ``mesh`` lane.
        self._peer_refresher = _DesktopPeerRowsRefresher(root, executors=executors)
        self._inflight_searches: dict[tuple[Any, ...], _SearchFlight] = {}
        #: Session ids with at least one caller inside the HANDOUT window — from
        #: the moment this pool resolves a bridge for them to the moment that
        #: caller's first ``acquire()`` returns. Eviction skips a session in this
        #: window (``_evictable``), which is what replaced "the pool lock is held
        #: across ``acquire()``, so no other caller can run evict". Counted per
        #: session rather than flagged on the bridge because a caller is in the
        #: window BEFORE its bridge exists (the cold path) and because two
        #: concurrent callers for one session must not clear each other's claim.
        #: Mutated only from the event loop, and never across an ``await``.
        self._handouts: dict[str, int] = {}
        #: The COLD LOOKUP single-flight: ``session id -> (loop, task)`` for a
        #: ``locate()`` that is already running. The task is the pool's own
        #: local lookup and peer fallback, so a second caller for the same cold
        #: session awaits the read instead of starting a second one — and, since
        #: the read is what constructs the opening ``cwd``, one session cannot be
        #: built twice. The loop is carried so an entry left behind by a torn-down
        #: test loop reads as ABSENT rather than as a future bound to a dead loop
        #: (the ``RuntimeError`` ``tests/unit/tui`` would otherwise hit
        #: intermittently); the done-callback removes the entry, which is what
        #: makes a cancelled LEADER harmless — the task itself is never cancelled
        #: by a waiter (``asyncio.shield``), so it still settles and still
        #: publishes.
        #: INTERACTIVE-FIRST ADMISSION: how many ``/events`` opens are between
        #: their route entry and their snapshot frame (see
        #: :meth:`hold_interactive_open`), plus the event set whenever that count
        #: is zero. The event is keyed with its loop, as ``_locate_flights`` is,
        #: so a torn-down test loop's event reads as absent rather than as a
        #: future bound to a dead loop. Loop-only mutation, never across an await.
        self._interactive_opens = 0
        self._interactive_idle: tuple[asyncio.AbstractEventLoop, asyncio.Event] | None = None
        self._locate_flights: dict[
            str, tuple[asyncio.AbstractEventLoop, asyncio.Task[_LocatedSession]]
        ] = {}
        #: Memoized fast-path locate results: ``session id -> (witness, located)``.
        #: The witness is the session directory + ``desktop.json`` stat signature,
        #: so a moved/deleted marker or directory misses and re-runs the lookup.
        #: Populated only for marker-present local sessions (the common open
        #: path); a markerless/checkpoint session still takes the off-loop
        #: flight because its lookup may walk the journal.
        self._locate_cache: dict[str, tuple[tuple[Any, ...], _LocatedSession]] = {}
        #: In-flight or freshly-scheduled open-frame history warms started ahead
        #: of a click (route prefetch and facade-prewarm follow-up). Bounded by
        #: construction (one per open timing, one per warmed facade); tracked so
        #: ``close()`` cancels them with the host.
        self._history_warm_tasks: set[asyncio.Task[Any]] = set()
        # Whether the DAEMON this pool serves has LATCHED against new work, asked
        # rather than cached: the answer changes once, mid-life, and both the
        # refusal (``assert_admitting``) and every bridge this pool hands out
        # must see it. Defaulted so the many reduced ``DesktopSessions(root)``
        # constructions (tests, embedded apps) behave exactly as before.
        self.retiring_probe = retiring or _never_retiring
        #: This daemon's registered DRAFTS, by draft id (spec §1.2). IN-MEMORY
        #: ONLY and lost on restart by design — a draft is a warm intent, not
        #: durable state, so the UI's stale id simply hits the "unknown" rule
        #: and its create mints fresh. Mutated only from the event loop and
        #: never across an ``await`` (mint, ``create``'s consume, TTL pruning),
        #: so every read-then-write is atomic on the loop and no lock is needed
        #: — the pool lock answers a different question (which bridges are
        #: resident), and taking it here would put a dict lookup on every
        #: ordinary door call behind it.
        self.drafts: dict[str, _Draft] = {}
        #: Ids whose create has CONSUMED the draft and not yet published the
        #: marker (added at consumption, discarded when ``persist`` returns or
        #: raises). The window is sub-millisecond-to-low-milliseconds here
        #: (round-2 review R2-1) and it exists so a door ask inside it keeps
        #: serving the pane's resident bridge: without it, ``session()``'s
        #: dead-draft branch read "entry gone, no marker" as death while the
        #: truthful reading was "create is in flight". Loop-only mutation, like
        #: ``self.drafts``.
        self._materialising: set[str] = set()
        #: Active TTL-bounded resident pins keyed by UI binding (max 1 per binding).
        self._resident_pins: dict[str, _ResidentPin] = {}
        self._resident_lock = asyncio.Lock()
        self._closed: bool = False
        #: Bounded LRU of idle cold facades kept built AHEAD of the next open
        #: (``session_id -> bridge``), most recently warmed last. An entry is
        #: only a warm CACHE: it holds no user reference, blocks no retirement
        #: (users/leases/warm tasks are all zero) and is dropped the moment a
        #: viewer acquires the bridge, a session is forgotten, or the pool
        #: needs room. Every entry's bridge is also in ``self.bridges``; the
        #: map is what bounds how many are kept warm and in what order.
        self._warm_facades: OrderedDict[str, DesktopSessionBridge] = OrderedDict()
        #: Priority of each warm entry: 0 for user-action FOCUS candidates
        #: (last-viewed / cold click), 1 for sidebar-list candidates. A list
        #: candidate never evicts a focus-warmed entry (up to
        #: ``WARM_FACADE_FOCUS_LIMIT``; older focus entries demote).
        self._warm_priorities: dict[str, int] = {}
        #: When a warm entry became focus-protected, used both to demote the
        #: oldest focus entries past ``WARM_FACADE_FOCUS_LIMIT`` and to demote
        #: any focus entry past ``WARM_FACADE_FOCUS_TTL_S``.
        self._warm_focus_at: dict[str, float] = {}
        #: Recently opened interactive ``/events`` sessions, monotonic stamp of
        #: last view. ``_note_facade_detached`` uses it to decide whether a
        #: facade that just went idle is worth rebuilding ahead of the next
        #: click (a recently viewed conversation is the likeliest switch-back).
        self._recent_views: OrderedDict[str, float] = OrderedDict()
        #: The session the UI's interactive ``/events`` stream last OPENED
        #: (``note_view_open``): what is actually in view. Distinct from
        #: ``_recent_views``, which is also stamped when a stream ENDS and so
        #: records sessions the user already left. The warm queue keeps this id
        #: sticky: warmed ahead of the list, never demoted by the focus cap/TTL,
        #: and never a victim of a cap eviction.
        self._viewed_session: str | None = None
        #: Cap-evicted warm ids and when they were evicted. A facade dropped at
        #: the cap may fill a later VACANCY but may not evict another facade
        #: for ``WARM_FACADE_FOCUS_TTL_S``: a facade that just lost its slot
        #: must not immediately take one back, or two candidate orders
        #: ping-pong the same ids (measured live: one warm + one cap evict every
        #: 10-30 s, the same two ids alternating for minutes).
        self._warm_evicted_at: OrderedDict[str, float] = OrderedDict()
        #: Pending prewarm session ids, most likely next open first.
        self._prewarm_candidates: list[str] = []
        #: Candidate ids queued by a user action (last-viewed / cold-click
        #: focus) rather than the sidebar head: kept at the front of the queue
        #: and allowed to replace list-warmed entries in the bounded LRU.
        self._prewarm_focus_ids: set[str] = set()
        #: Why each candidate was queued, for the ``[facade-prewarm]`` line.
        self._prewarm_reasons: dict[str, str] = {}
        #: Bounded recent cold-clicked sessions: a click that paid the cold
        #: facade build proves this conversation is one the user actually
        #: opens, so its next idle detach re-warms it ahead of the head.
        self._cold_open_focus: OrderedDict[str, float] = OrderedDict()
        #: The sidebar head ids last listed, remembered while no desktop feed
        #: is attached (see :meth:`note_listed_sessions`).
        self._listed_ids: tuple[str, ...] = ()
        #: Whether ``_listed_ids`` came from a COMPLETE head request. A partial
        #: page remembered before the feed attaches must never replace a larger
        #: remembered head.
        self._listed_ids_complete: bool = True
        #: The single background prewarm queue task and its settle timer.
        self._prewarm_task: asyncio.Task[None] | None = None
        self._prewarm_timer: asyncio.TimerHandle | None = None
        #: Idle-facade discards triggered by warm-LRU eviction, tracked so
        #: ``close`` awaits them and nothing drops a task mid-flight.
        self._warm_disposals: set[asyncio.Task[None]] = set()

    def bump_list_epoch(self) -> int:
        """Advance the write epoch so subsequent ``list()`` calls never join pre-write scans."""
        self._list_mutation_epoch += 1
        self._list_page_cache.clear()
        return self._list_mutation_epoch

    def _list_base_validator(
        self,
        *,
        mutation_epoch: int,
        bridges_sig: tuple[tuple[str, int], ...],
    ) -> tuple[Any, ...] | None:
        """Capture the complete invalidation vector for ``list()`` base-page caching.

        Runs in a worker thread (never on the event loop). Returns ``None`` if
        ``AttentionStore.revision()`` fails so degraded attention reads are
        never cached.
        """
        root = self.root
        try:
            attention_rev = AttentionStore(root / "attention.db").revision()
        except (sqlite3.Error, OSError):
            return None
        sessions_dir = root / "sessions"
        tags_dir = root / "tags"
        return (
            mutation_epoch,
            bridges_sig,
            # Function identities ensure test monkeypatches invalidate cache cleanly.
            id(catalogue_page),
            id(read_pins),
            id(read_session_attachment),
            id(session_preview),
            id(last_user_at),
            _stat_sig(session_list_epoch_path(root)),
            _stat_sig(sessions_dir),
            _stat_sig(registry.run_dir(root)),
            _stat_sig(root / "wakes"),
            _stat_sig(root / "monitors"),
            _stat_sig(root / "asks"),
            _stat_sig(root / "agents"),
            _stat_sig(root / PINS_FILE),
            _stat_sig(root / ARCHIVED_FILE),
            _stat_sig(tags_dir),
            _stat_sig(tags_dir / "revision"),
            _stat_sig(tags_dir / "categories.json"),
            _stat_sig(sessions_dir / _TEMPORARY_CHANGES_NAME),
            _stat_sig(sessions_dir / _TEMPORARY_STATE_NAME),
            _stat_sig(sessions_dir / _TEMPORARY_TOMBSTONES_NAME),
            _stat_sig(root / "notifications.db"),
            _stat_sig(root / "notifications.db-wal"),
            _stat_sig(root / "aida" / "state.json"),
            attention_rev,
        )

    def assert_admitting(self) -> None:
        """Raise ``DaemonRetiring`` when this daemon has LATCHED against new work.

        THE ADMISSION PATH for everything session-scoped, and the only one: this
        pool's ``session()`` — the door EVERY desktop route obtains its bridge
        through, so the whole plane is covered by construction (review round 2,
        MAJOR-1) — and ``create`` (a new session, which needs no bridge) ask this
        question, so "what does a retiring daemon refuse" has exactly one answer.
        ``DesktopSessionBridge.assert_admitting`` is the same question for the
        callers that never come through a route (``warm``'s lease loop).

        NOT raised while the daemon is merely ANNOUNCED: the announcement's only
        job is to tell an attached client to let go, and a daemon that refused
        work the instant it announced would be unusable for however long that
        client took to react. The latch follows the empty drain
        (``server/retire.py``).

        ONCE LATCHED IT REFUSES READS AS WELL, because a session-scoped request
        handed to a process that has told its readers to leave can only be served
        by the build it is leaving; the record plane (``GET /v1/desktop/sessions``,
        ``GET /health``, the record file) is a different surface and keeps
        answering until the clean exit removes it, which is what lets a reader
        observe the handover.
        """
        if self.retiring_probe():
            raise DaemonRetiring(RETIRING_MESSAGE)

    def in_flight_reason(self) -> str | None:
        """Why the DESKTOP plane is still using this daemon, or ``None``.

        Multiple terms, all things an exit would CUT rather than pause, all read
        off the live bridges:

        * **An in-flight HTTP operation** — any bridge with ``users > 0``. Every
          desktop route runs inside ``session()``, which brackets the request
          with ``acquire()``/``release()`` (``DesktopSessionBridge.acquire``),
          so a non-zero count means a client is holding this bridge open RIGHT
          NOW. For a request that is building a response that is a few tens of
          milliseconds; for the app's event stream it is the whole life of the
          view (see below), and this docstring used to claim the first while
          meaning only it.
        * **A STANDING attachment** — the same ``users`` term, held by
          ``GET /v1/desktop/sessions/{id}/events``, which acquires the bridge
          before it returns response headers and releases it only when the
          stream tears down: an unbounded, replayable relay with no turn
          boundary and no TTL. This is the term that decides the SHAPE of the
          daemon's retirement — the announcement has to precede the drain,
          because this stream is only released when the client decides to
          (``server/retire.py``'s module docstring).
        * **An open attach with a LIVE watch lease** — a window is looking at
          this session (``DesktopSessionBridge._live_leases``, renewed by
          ``watch`` and expiring after ``WATCH_TTL``, which the app renews every
          15 s): the operator's "a viewer is never pulled out from under" rule
          applied to the process that serves it. Counts whether or not the
          window is visible or focused.
        * **A runtime being started** — a bridge with a warm task still
          running (``DesktopSessionBridge.warm_task``, set by ``warm`` and by
          the lease-driven retry loop). A spawn is a handshake with a child
          process that takes ~1.2 s; exiting in the middle of one leaves the
          engage unfinished against a successor that has no idea it was
          running. Bounded by the engage's own attempt budget, and not covered
          by ``users`` — ``warm`` is fire-and-forget and answers the request
          before the handshake completes.

        Read WITHOUT ``watch_lock`` on purpose, and that is safe: this is a
        synchronous filter over an in-process dict on the event loop, so it
        cannot interleave with a mutation. The lock ``_live_leases``'s other
        callers take guards the ACTIONS they then take on the result, not the
        read itself — and taking it here would let a busy warm hold up the
        retirement poll.
        """
        for bridge in list(self.bridges.values()):
            if bridge.users:
                return f"{bridge.users} in-flight desktop request(s) on {bridge.session_id}"
            if bridge._live_leases():
                return f"a desktop window watching session {bridge.session_id}"
            if bridge.warm_task is not None and not bridge.warm_task.done():
                return f"a runtime being started for session {bridge.session_id}"
        return None

    def reload_blocker(self) -> str | None:
        """Why an in-place RELOAD should wait, or ``None``.

        DELIBERATELY NARROWER THAN :meth:`in_flight_reason`, and the difference is
        the whole reason this method exists rather than that one being reused. A
        reload keeps this process's pid, socket, cwd and environment and only
        replaces its code image, so the terms that matter are the ones a
        replacement CANNOT recover:

        * **A runtime being started** — the engage is a ~1.2 s handshake with a
          child process whose conversation, journal and first advertisement live
          in the half of it that has already happened. Both the spawn and the
          handshake are this process's, so cutting it in the middle loses work
          that a reconnect cannot rebuild.

        NOT listed, on purpose:

        * **An in-flight HTTP operation.** An ordinary desktop request is tens of
          milliseconds and a client retries it; the long ones on this plane are
          the relays, below.
        * **A standing attachment** — ``GET /v1/desktop/sessions/{id}/events``
          holds a bridge for the whole life of the view, and the watch lease
          beside it is renewed every 15 s. Those are EXACTLY what a reload is
          allowed to cut and a latch is not: the app re-opens the relay and
          re-reads history, and the turn itself is running inside the runtime,
          which never stopped. Gating on them would mean a reload that never
          fires on the only machine it exists for — an app-attached daemon is
          never idle by ``in_flight_reason``'s own definition.

        Read without ``watch_lock``, exactly as :meth:`in_flight_reason` is and
        for its reason: a synchronous filter over an in-process dict on the event
        loop, so it cannot interleave with a mutation.
        """
        for bridge in list(self.bridges.values()):
            if bridge.warm_task is not None and not bridge.warm_task.done():
                return f"a runtime being started for session {bridge.session_id}"
        return None

    async def rehome_stranded_sessions(
        self, accessible: set[str] | None, provider: str, model_id: str
    ) -> tuple[list[tuple[str, str]], list[str]]:
        """Repair the bound sessions this sign-in stranded, or ask nothing and move none.

        The pool half of the sign-in re-home (see ``server/utils/desktop_rehome``):
        a user signed in to ``provider``, and the sessions still pinned to a
        provider with no credential left are repaired onto it — but only the ones
        this process is bound to, and only under every guard below. Returns TWO
        lists: the ``(old_label, new_label)`` pairs actually moved, and the
        old labels of the busy sessions that were ASKED and refused — the
        deferrals, which the caller folds into its receipt so a sign-in where
        every session was busy is not silent (UX review U1).

        The guards, and who owns each:

        * ``provider``/``model_id`` must be the ACCESSIBLE new default
          (``accessible`` is the post-sign-in predicate computed once per
          request), or the whole pass is a no-op;
        * a bridge owned by ANOTHER DEVICE is skipped outright — its session runs
          on that device's credentials, which this machine cannot see and must not
          second-guess (the design's "never on a follower or a borrowing device");
        * a cold facade, or one whose mirror is not vouched current, is skipped:
          a snapshot read off a stale mirror is not evidence to act on at all,
          and the owner's re-check is the only thing that could rescue it;
        * the SELECTED provider must be stranded by ``model_access.is_stranded``;
        * BUSY is NOT filtered here (round 1: it used to skip the ask, which is
          how a mid-turn session ended up repaired by nothing and told nothing).
          The owner answers ``REHOME_BUSY_REPLY``, speaks the deferral sentence
          into its own conversation, and the pair is counted as deferred — the
          pool only records what the owner decided.

        Every check above is a SNAPSHOT, and that is why the owner's
        ``rehome_if_current`` re-checks all of it under its own state before it
        applies anything: between this read and that request the user can pick a
        model, send a prompt, or sign in again. This method only decides whom to
        ASK; the compare-and-set decides whether the ask lands.
        """
        from local_operator.providers.model_access import (
            REHOME_BUSY_REPLY,
            is_accessible,
            is_stranded,
        )

        moved: list[tuple[str, str]] = []
        deferred: list[str] = []
        if accessible is None or not is_accessible(provider, accessible):
            return moved, deferred

        for bridge in list(self.bridges.values()):
            if bridge.remote_row is not None:
                continue
            remote = bridge.remote
            if remote is None or remote.is_cold or not remote.canonical_current:
                continue
            state = getattr(remote, "frontend_state", None)
            selected = getattr(state, "selected_model", None) if state is not None else None
            selected_provider = str(getattr(selected, "provider", "") or "")
            selected_model = str(getattr(selected, "model_id", "") or "")
            if not selected_provider or not selected_model:
                continue
            if not is_stranded(selected_provider, accessible):
                continue
            client = bridge._owner_connection()
            ask: Any = getattr(client, "rehome_if_current", None)
            if not callable(ask):
                # Cold, or an owner too old to know the op: nothing to ask.
                continue
            expected = f"{selected_provider}/{selected_model}"
            try:
                typed_ask = cast("Callable[[str, str, str], Awaitable[str]]", ask)
                detail = str(await typed_ask(expected, provider, model_id))
            except Exception:  # noqa: BLE001 — one unreachable owner must not stop the rest
                # The sign-in already succeeded; a session that could not be
                # reached keeps its model and the picker/state surfaces are the
                # fallback (the design's lazy cross-process rule).
                logger.debug(
                    "re-home request failed for session %s", bridge.session_id, exc_info=True
                )
                continue
            if detail.startswith("rehomed: "):
                # Read the landed ID from the owner: the requested ID can be
                # omitted, and the receipt must show what actually switched.
                _, _, landed = detail.partition(" → ")
                if landed.startswith(f"{provider}/"):
                    moved.append((expected, landed))
            elif detail == REHOME_BUSY_REPLY:
                # The owner has already told the conversation itself; this is
                # the count the sign-in's receipt names.
                deferred.append(expected)
            else:
                logger.debug("re-home refused for session %s: %s", bridge.session_id, detail)
        if moved:
            self.bump_list_epoch()
        return moved, deferred

    async def acknowledge_attention(
        self, session_id: str, token: str, *, human: bool = False
    ) -> dict[str, Any]:
        """A read receipt never admits work, binds a viewer, or starts a runtime.

        Validate the same durable user-session namespace as the bridge, but do
        not enter its acquire path: a completed cold conversation is readable
        even when its runtime and the mobile daemon are both stopped.

        THE WRITE ITSELF IS SHARED (``session.attention.acknowledge_session_receipt``):
        the mesh's owner-side receipt handler runs the same function, so a
        receipt applied here and a receipt forwarded to this device cannot
        disagree about which ids are acknowledgeable or what the store records.
        """

        def acknowledge() -> dict[str, Any]:
            return acknowledge_session_receipt(self.root, session_id, token, human=human)

        result = await run_interactive(self._executors, acknowledge)
        self.bump_list_epoch()
        return result

    async def tags(self) -> dict[str, Any]:
        """Counts describe distinct assignments, never conversation deletion."""
        from local_operator.session.session_tags import read_categories, usage_counts

        def read() -> dict[str, Any]:
            counts = usage_counts(self.root)
            return {
                "tags": [
                    {**tag, "order": order, "conversations": counts.get(tag["id"], 0)}
                    for order, tag in enumerate(read_categories(self.root))
                ]
            }

        return await run_interactive(self._executors, read)

    async def replace_tags(self, desired: list[tuple[str | None, str]]) -> dict[str, Any]:
        from local_operator.session.session_tags import write_categories

        await run_interactive(self._executors, write_categories, self.root, desired)
        self.bump_list_epoch()
        return await self.tags()

    async def set_tags(
        self,
        session_id: str,
        tag_ids: list[str],
        primary: str | None,
        expected_revision: str | int | None = None,
    ) -> dict[str, Any]:
        from local_operator.session.session_tags import (
            TagRevisionConflict,
            read_categories,
            set_entity_tags,
        )

        def apply() -> dict[str, Any]:
            # Like pins, delegated runs are taggable: directory admission is
            # intentional, not the user-conversation visibility predicate.
            if (
                not SESSION_ID.fullmatch(session_id)
                or not (self.root / "sessions" / session_id).is_dir()
            ):
                raise KeyError("Unknown session")
            try:
                state = set_entity_tags(
                    self.root, "session", session_id, tag_ids, primary, expected_revision
                )
            except TagRevisionConflict as exc:
                exc.current["session_id"] = session_id
                raise
            # Keep the returned revision paired with the write's state, rather
            # than re-reading a possibly newer assignment from another caller.
            categories = read_categories(self.root)
            lookup = {tag["id"]: tag for tag in categories}
            surviving = [key for key in state["tags"] if key in lookup]
            return {
                "session_id": session_id,
                "primary": (
                    state["primary"]
                    if state["primary"] in surviving
                    else (surviving[0] if surviving else None)
                ),
                "tags": [lookup[key] for key in surviving],
                "tags_revision": str(state["revision"]),
            }

        result = await run_interactive(self._executors, apply)
        self.bump_list_epoch()
        return result

    async def set_pin(self, session_id: str, pinned: bool) -> dict[str, Any]:
        """Put a session's pin into the state the caller asked for.

        DESIRED STATE RATHER THAN A TOGGLE, which is the whole reason this takes
        a flag: this backs an HTTP route, and a toggle is not idempotent over a
        link that can drop a response and retry. A retried toggle flips the pin
        BACK, which the user reports as "the pin keeps un-pinning itself" — a bug
        in the one feature whose entire value is that the pin stays put. A retry
        of this call lands on the same state.

        VALIDATION DELIBERATELY DIFFERS FROM ``acknowledge_attention`` ABOVE,
        which is the closest neighbour and the trap here. That method requires
        ``is_user_session(path)``; this one must NOT, because the sidebar pins
        DELEGATED RUNS too — a delegated run is a HIDDEN session, and pins are
        kept resolvable across BOTH visibility axes (``pinned_hidden_ids`` for
        the hidden one, ``pinned_off_page`` for a visible session outside a
        page) — and a desktop pin the user cannot remove is the worst shape of
        bug in this feature: the remedy for an unwanted pin is the thing such a
        check would refuse. A delegated run lives in `sessions/` like every other
        session, so the id-shape check plus the is-dir check is the whole
        admission test.

        Cold like its neighbour: no bridge, no runtime, no receipt. The write is
        a small file replace, and a receipt would buy at-most-once for a call
        that is already idempotent by construction.

        Returns the answer the route publishes, whose ``pinned`` is the state the
        store settled on. Today that is always the requested state — with ONE
        exception worth naming, because the response reads as a durability claim
        and is not one: on a config root this process cannot write,
        ``_write_pins`` swallows its ``OSError`` by the never-raise contract the
        store inherits from ``toggle_pin``, so this echoes the request over a file
        that did not change and the client renders a pin the store does not hold
        until its next catalogue read settles the row. Deliberately not fixed
        here: escaping the failure would break that pinned contract, and a
        read-back would reintroduce the race between the two writers that the
        store documents as accepted. A backend whose config root is read-only
        cannot serve this feature at all, and "the state the store settled on"
        is not a claim that every ``os.replace`` succeeded.
        """

        def apply() -> dict[str, Any]:
            if not SESSION_ID.fullmatch(session_id):
                raise KeyError("Unknown session")
            if not (self.root / "sessions" / session_id).is_dir():
                raise KeyError("Unknown session")
            # A pin is a promise to keep; a temporary chat is a promise to
            # delete. Refused (409 ``session_temporary``) so the remedy — Keep
            # and pin — stays the user's act. Unpinning is always allowed.
            if pinned:
                from local_operator.session.temporary import pin_refusal

                code = pin_refusal(self.root, session_id)
                if code:
                    raise TemporaryRefusal(code, session_id)
            return {
                "session_id": session_id,
                "pinned": set_sidebar_pin(self.root, session_id, pinned),
            }

        result = await run_interactive(self._executors, apply)
        self.bump_list_epoch()
        return result

    async def set_temporary(
        self, session_id: str, on: bool, *, by: str = "desktop"
    ) -> dict[str, Any]:
        """Mark (``on``) or keep (``not on``) a conversation as temporary.

        Desired state, like pin and archive: a retry lands on the same state.
        Marking runs the admission in ``session.temporary.write_mark`` (a user
        session, not pinned, not in a project); keeping always succeeds for a
        session that exists. The reply carries the row's ``temporary`` object as
        it reads back, so the client reconciles on the store's own answer.
        """
        from local_operator.session import temporary as temp

        def apply() -> dict[str, Any]:
            # ``session_not_found`` (contract §2.3), not the ladder's generic
            # ``requested_not_found``: this route's refusals are all named
            # temporary-chat codes, and the client keys its copy off them.
            if not SESSION_ID.fullmatch(session_id):
                # Not echoed: a malformed id is caller input, not an id we know.
                raise TemporaryRefusal(temp.CODE_NOT_FOUND, "")
            if not (self.root / "sessions" / session_id).is_dir():
                gone = temporary_deleted_refusal(self.root, session_id)
                raise gone or TemporaryRefusal(temp.CODE_NOT_FOUND, session_id)
            result = temp.write_mark(self.root, session_id, on, by=by)
            if not result.ok:
                raise TemporaryRefusal(result.code, session_id)
            return {
                "session_id": session_id,
                "temporary": temp.RowProjector(self.root).info(session_id),
            }

        result = await run_interactive(self._executors, apply)
        self.bump_list_epoch()
        return result

    async def set_archived(self, session_id: str, archived: bool) -> dict[str, Any]:
        """Put a session's archive into the state the caller asked for.

        ``set_pin``'s method, field for field, because it is the same verb on
        the same address: a per-session flag the client reconciles its row on,
        idempotent by construction and therefore receipt-free.

        DESIRED STATE RATHER THAN A TOGGLE, for the reason ``set_pin`` gives: a
        toggle is not idempotent over a link that can drop a response and retry,
        and a retried toggle would flip the archive back — the user reporting
        "the archive keeps un-archiving itself".

        ADMISSION IS ID SHAPE AND IS-DIR, deliberately NOT ``is_user_session``:
        the archive is REVERSIBLE, so the cost of being permissive is a flag that
        can be unset, and the sidebar can pin a delegated run — a route that
        refused to archive one would leave a state the user can see and cannot
        change. ``/v1/desktop/sessions/{id}`` DELETE takes the stricter admission
        for exactly the opposite reason (see ``delete`` below); the asymmetry is
        deliberate and this is where it is written down.

        A no-op writes nothing (the store's own contract), so re-archiving an
        archived session does not rewrite the index — which is also what keeps a
        retry from reordering it.
        """

        def apply() -> dict[str, Any]:
            if not SESSION_ID.fullmatch(session_id):
                raise KeyError("Unknown session")
            if not (self.root / "sessions" / session_id).is_dir():
                raise KeyError("Unknown session")
            return {
                "session_id": session_id,
                "archived": set_session_archived(self.root, session_id, archived),
            }

        result = await run_interactive(self._executors, apply)
        self.bump_list_epoch()
        return result

    async def delete(self, session_id: str) -> dict[str, Any]:
        """Permanently remove ONE conversation, or refuse with a sentence.

        THREE ANSWERS, and the shape of each is the interface:

        * **200** with ``{"session_id", "deleted": True}`` when it happened.
        * **404** (``KeyError``, through the route's shared ladder) for an
          unknown or malformed id — INCLUDING a session the user did not open.
          A delegated subagent run resolves by id like anything else, but it is
          not a conversation anyone opened, so an id that is not
          ``is_user_session`` is answered as unknown rather than deleted.
          Deleting is irreversible and the user cannot see the row they are
          naming; the reversible verb above keeps the looser admission, and that
          asymmetry is the point.
        * **409** (:class:`SessionDeletionRefused`, the guard sentence) when a
          hard guard refuses: a live claim or lease, an armed wake, unread
          spooled mail, or a guard that could not be evaluated. NOT 404, because
          the conversation exists and the user can see it; NOT 500, because
          nothing failed — the machine is in a state the user can clear, and the
          sentence says which one.

        Runs the whole decision on a WORKER THREAD: the guards stat records,
        read the wake index and touch spooled mail, and the removal itself walks
        a directory — none of which may block the loop a streaming turn is using.

        Receipt-free, like ``set_pin`` and unlike the mutating routes around it.
        A receipt buys at-most-once for calls that ADMIT WORK; this one either
        removed the directory or did not, and a retry after a lost response finds
        the id gone and answers 404 — which is the truth, because the deletion is
        requested by explicit id and removing an already-removed conversation is
        the same end state the caller asked for.

        THE DAEMON FORGETS THE SESSION on the way out, and that is a consistency
        requirement rather than tidiness: this pool serves a conversation it has
        already opened from a resident bridge without re-reading the directory, so
        without the drop this process would keep answering 200 for an id a fresh
        daemon 404s (desktop QA round 2, PR #390). Only after the removal landed,
        never before — a bridge whose directory still exists is what serves its
        readers.
        """

        def apply() -> dict[str, Any]:
            outcome = delete_session(self.root, session_id, actor="desktop")
            if not outcome.found:
                raise KeyError("Unknown session")
            if outcome.refusal:
                raise SessionDeletionRefused(outcome.refusal)
            return {"session_id": session_id, "deleted": True}

        result = await run_interactive(self._executors, apply)
        self.bump_list_epoch()
        # BEST-EFFORT, and it cannot be anything else: the directory is already
        # gone, so letting a failure out of here would answer 500 for a deletion
        # that HAPPENED — telling the client the act failed when the conversation
        # is destroyed, and inviting a retry the docstring two paragraphs up says
        # must find the id gone. What a close that fails costs is one resident
        # bridge until the next delete or restart, which the log line names.
        try:
            await self.forget(
                session_id,
                terminal_frame=(
                    "session_deleted",
                    {"type": "session_deleted", "session_id": session_id},
                ),
            )
        except Exception:
            logger.exception("desktop pool could not drop the deleted session %s", session_id)
        return result

    async def acknowledge_attention_many(self, items: Sequence[ReceiptTarget]) -> dict[str, Any]:
        """Clear the unread completion marks a CLIENT enumerated, in one write.

        The machine-wide sibling of :meth:`acknowledge_attention`, and cold for
        the same reason: a read receipt never admits work, binds a viewer or
        starts a runtime, so this takes no bridge and no runtime spawn. It exists
        because the per-session route can only clear what it is told, one call at
        a time, and the desktop sidebar's pile of marks is thousands of
        conversations the user would have to open one by one.

        NOT a sweep, and the distinction is the whole safety story. The caller
        sends the completions it actually RENDERED. Each (session_id, token)
        may opt in to the retained human reply with a third element, True.
        The store's compare (:meth:`AttentionStore.acknowledge_many`) runs
        inside the write transaction against each item's CURRENT target,
        so a completion published after the client's
        render is not in the batch and stays unread. There is deliberately no
        "mark everything read" form: that would advance watermarks by the
        daemon's MAX(sequence) and silently clear results nobody saw.

        The conversation identity is DERIVED here (``session/<id>``) and never
        taken from the caller -- the client names a session id and nothing else,
        so it cannot write receipts for identities it cannot enumerate. An item
        whose id is malformed, whose directory is gone, or which is not one of
        the user's own sessions is answered ``unknown`` FOR THAT ITEM rather
        than refused for the call: one stale row in a batch of forty must not
        cost the other thirty-nine their receipt.

        Returns the three verdict buckets, in input order within each bucket::

            {"read": [state, ...], "superseded": [session_id, ...],
             "unknown": [session_id, ...]}

        ``read`` entries are the store's own post-write state dicts, which is
        what the list route already publishes per row -- the caller needs no
        second read to learn what its rows now say. ``superseded`` and
        ``unknown`` are the two verdicts that mean "not cleared", so a consumer
        can name the remainder instead of reporting a clean sweep it did not
        get.

        ONE worker hop for the whole batch, and ONE transaction inside it: the
        per-item validation is a directory stat, so doing it per item on the
        event loop would be a blocking ladder, while splitting the write would
        expose a partially applied batch. A ``sqlite3.Error`` propagates to the
        shared failure ladder (``session/store_failures``), which splits it
        by condition -- contention answers the retryable 503, an unreadable or
        corrupt store the 500 that says retrying will not help -- and the single
        transaction guarantees nothing was written on either path.
        """

        def acknowledge() -> dict[str, Any]:
            store = AttentionStore(self.root / "attention.db")
            # Every item gets a slot first, so the buckets below can be filled in
            # INPUT order -- including the items rejected before the store is
            # ever consulted, which is also the order a caller's own listing is
            # in.
            outcomes: list[tuple[str, dict[str, Any] | None]] = [("unknown", None) for _ in items]
            batched: list[int] = []
            for index, (session_id, _token, *_) in enumerate(items):
                if not BULK_RECEIPT_SESSION_ID_RE.fullmatch(session_id):
                    continue
                path = self.root / "sessions" / session_id
                if not path.is_dir() or not is_user_session(path):
                    continue
                batched.append(index)
            verdicts = store.acknowledge_many(
                [
                    (f"session/{item[0]}", item[1], len(item) == 3 and item[2] is True)
                    for item in (items[index] for index in batched)
                ]
            )
            for index, verdict in zip(batched, verdicts):
                outcomes[index] = (verdict["status"], verdict["state"])
            result: dict[str, Any] = {"read": [], "superseded": [], "unknown": []}
            for (session_id, _token, *_), (status, state) in zip(items, outcomes):
                if status == "read":
                    result["read"].append(state)
                else:
                    result[status].append(session_id)
            return result

        result = await run_interactive(self._executors, acknowledge)
        if result.get("read"):
            self.bump_list_epoch()
        return result

    def bridged_notify_sessions(self) -> set[str]:
        """The FEED's key domain for sessions whose bridge will announce them.

        REVIEW ROUND 1, R10. The feed's ``bridged`` hook compares against
        ``session/<id>`` keys, and the route used to hand it ``set(pool.bridges)``
        — bare session ids. The two never intersected, so the exclusion was
        silently dead and every bridged session got a second, machine-wide
        banner composed for it. Returning the prefixed form from HERE rather
        than letting the feed normalise is deliberate: the pool is the thing that
        knows its own keys, and a conversion at the consumer would have to be
        repeated for every future consumer that gets it wrong the same way.

        A BRIDGE ALONE IS NOT ENOUGH, and that is the second half of the finding.
        A pooled bridge can be retained after its last subscriber left — that is
        what ``BRIDGE_COUNT`` and ``bridge.users`` exist for — and such a bridge
        publishes to nobody, so excluding it would open a background-notification
        HOLE where the prefix fix had just closed a duplicate-banner one. The
        predicate is therefore a LIVE, non-overflowing subscriber that can
        actually notify: the same filter ``_live_leases`` applies, plus
        ``can_notify``. Deliberately NOT ``_live_leases`` itself — that one
        requires ``watch_lock`` and is read under it, while this runs from the
        feed's poller, which must never take a lock the runtime's watch path can
        hold.
        """
        now = time.monotonic()
        return {
            f"session/{session_id}"
            for session_id, bridge in list(self.bridges.items())
            if any(
                not sub.overflow and sub.expires > now and sub.can_notify
                for sub in list(bridge.subscribers.values())
            )
        }

    async def claim_notification(self, session_id: str, token: str) -> bool:
        """Claim the right to TOAST ``token``; exactly one surface ever wins.

        NOTIFYING IS NOT READING, and this is the boundary that keeps the two
        watermarks apart. ``claim_delivery`` writes ``deliveries`` only: the
        sidebar's unseen mark and ``receipts.acknowledged`` are untouched, so a
        session the user was merely *told about* stays unread until they
        actually open it. Routing this through :meth:`acknowledge_attention`
        instead would clear the mark for a conversation nobody looked at, which
        is the one thing ``docs/ATTENTION.md`` forbids outright.

        Cold path, exactly like :meth:`acknowledge_attention`: same session-id
        validation, no bridge acquire, no runtime spawn. A completion worth
        announcing is usually one whose owner has already exited, and a banner
        is never a reason to start a process.

        ``backend="desktop"`` names the claimant. The column is diagnostics
        only — no decision may read it, because a claim that consulted anything
        beyond the monotonic sequence would stop being clock-free — but naming
        it correctly is what makes a store dump readable when two surfaces
        disagree about who toasted.

        Returns ``False`` for an unknown or foreign token rather than raising:
        the caller's next step is "show or do not show a banner", and a
        surface that cannot claim simply stays quiet.
        """

        def claim() -> bool:
            if not SESSION_ID.fullmatch(session_id):
                raise KeyError("Unknown session")
            path = self.root / "sessions" / session_id
            if not path.is_dir() or not is_user_session(path):
                raise KeyError("Unknown session")
            return AttentionStore(self.root / "attention.db").claim_delivery(
                f"session/{session_id}", token, "desktop"
            )

        return await run_interactive(self._executors, claim)

    async def _peer_lookup(
        self, session_id: str, digest: str, *, member_id: str, child: bool = False
    ) -> tuple[Any, SessionRow | None]:
        """:func:`local_peer_blob` for this pool; a CHILD route's unknown parent keeps
        the containment refusal it always had, not the generic 404."""
        try:
            return await local_peer_blob(
                self.root,
                session_id,
                digest,
                member_id=member_id,
                executors=self._executors,
            )
        except KeyError:
            if child:
                raise SubagentChildUnavailable() from None
            raise

    async def _peer_file(
        self, session_id: str, digest: str, *, member_id: str, child: bool = False
    ) -> PeerAttachmentFile:
        """The peer branch's blob, OPENED; one re-lookup if an eviction won the race."""
        for attempt in (1, 2):
            blob, row = await self._peer_lookup(
                session_id, digest, member_id=member_id, child=child
            )
            try:
                return await run_interactive(self._executors, _open_blob, blob)
            except FileNotFoundError:
                if attempt == 2:
                    raise PeerAttachmentRetryable(session_id, row, pending=False) from None
        raise AssertionError("unreachable")  # pragma: no cover

    async def attachment(
        self, session_id: str, digest: str
    ) -> tuple[bytes, str] | PeerAttachmentFile:
        """Decoded bytes and mime type for one content-addressed attachment.

        Durable transcript rows reference images by digest, not by payload:
        ``transcript._externalize_attachments`` strips ``data`` from any block
        over 1 KiB of base64 and leaves ``{"attachment": <digest>,
        "mime_type": ...}`` behind. ``/history`` serves those rows verbatim,
        so a reading surface can see that an image WAS there and has no way to
        fetch it. This is that way.

        Deliberately outside :meth:`session`, exactly like
        :meth:`acknowledge_attention` and for the same reason: reading a
        screenshot out of a finished conversation must not start a runtime
        process. The session id is still validated against the same durable
        user-session namespace, so the route cannot be used to probe arbitrary
        directories, and the store is shared rather than per-session because
        the digest IS the content key.

        ``KeyError`` for an unknown session or an unresolvable digest — the
        store's own contract is that a miss is ordinary (an interrupted write,
        a hand-pruned store) and callers degrade to a placeholder rather than
        treating it as a fault.

        The session id is an EXISTENCE check, not a binding: it proves *a* user
        conversation by that name is on this machine, never that this digest
        belongs to it. The store is content-addressed and shared across
        conversations by design, so any valid user session id resolves any
        digest in it. The bearer already authorises the whole desktop surface,
        so this is not an escalation — but it is not per-session scoping
        either, and the URL shape reads as though it were.

        A PEER'S CONVERSATION GETS A SENTENCE, NOT A 404 (see
        :class:`PeerAttachmentUnavailable`). Its images live in the store of the
        device that HOLDS it, and the durable read here is this device's own
        store, which is empty for an id no local directory exists for — so the
        honest answer names the device and says the bytes are not here, which is
        what a broken ``<img>`` beside a 500 never did. The route still resolves
        the digest from THIS store first, because a conversation that has ever
        held a local copy (a moved session, a synced replica) serves its images
        here exactly as a local one does.
        """

        def read() -> tuple[bytes, str] | _OnPeer:
            # Both halves of this gate carry weight and neither is redundant.
            # The shape check keeps a crafted id from escaping the sessions
            # namespace through ``..`` before a path is ever built; the origin
            # check keeps this route out of SUBAGENT conversations, which are a
            # machine's delegated runs the user never opened and which the
            # desktop surface does not list. Dropping either is a one-token
            # edit, so each has a named test standing on it.
            if not SESSION_ID.fullmatch(session_id):
                raise KeyError("Unknown session")
            path = self.root / "sessions" / session_id
            if not path.is_dir():
                # THE PEER BRANCH (remote files parity §1): this device's store
                # first (a moved session still serves), then the replica, then the
                # remote cache, and only then the owner's row and one pull —
                # answered as an open file the route STREAMS, never a buffer.
                return _ON_PEER
            if not is_user_session(path):
                raise KeyError("Unknown session")
            resolved = AttachmentStore(self.root / ATTACHMENTS_DIRNAME).get(digest)
            if resolved is None:
                raise KeyError("Unknown attachment")
            data_b64, mime_type = resolved
            return base64.b64decode(data_b64), mime_type

        result = await run_interactive(self._executors, read)
        if isinstance(result, _OnPeer):
            return await self._peer_file(session_id, digest, member_id=session_id)
        return result

    async def bridge_card_body(self, session_id: str, entry_id: str) -> dict[str, Any]:
        """The admitted body behind one inbound Team Bridge card (bridge-body §4).

        Outside :meth:`session` for :meth:`attachment`'s reason: viewing a past
        card must not start a runtime. The session gate is the same durable
        user-session namespace check; the resolver then answers only for a
        ``team_bridge_message`` row in that conversation, whose validated
        receipt names the live owner (``other_account`` otherwise). A peer's
        conversation has no local journal here and reads as unknown (404) —
        the phone/desktop keep today's copy for it.

        ``KeyError`` (404) for an unknown session or a row that is not a card.
        """
        from local_operator.team_bridge.card_body import (
            CardBodyNotFound,
            resolve_card_body,
        )

        if not SESSION_ID.fullmatch(session_id):
            raise KeyError("Unknown session")
        path = self.root / "sessions" / session_id
        if not await run_open_meta(
            self._executors, lambda: path.is_dir() and is_user_session(path)
        ):
            raise KeyError("Unknown session")
        try:
            return await resolve_card_body(
                self.root, session_id, entry_id, sessions_root=self.root / "sessions"
            )
        except CardBodyNotFound as missing:
            raise KeyError("Unknown bridge card") from missing

    async def agent_notification_picture(self, session_id: str) -> tuple[bytes, str]:
        """``(picture bytes, verified sha256)`` of the agent this session is bound to.

        The source of the desktop banner composite
        (``/v1/desktop/sessions/{id}/notification-avatar``). The session gate is
        an EXISTENCE check over the LOCAL user-session namespace only: a peer
        session's agent and picture live on another device, and its banner keeps
        today's app icon rather than reaching across the mesh for decoration.
        The binding is resolved by the same resolver every listing row uses
        (``agent_avatar.session_agent_identity``), and the bytes are read
        through ``agent_avatar.read_stored`` -- metadata authority, no symlink,
        digest match -- so the sha returned is the body's own, never the
        index's possibly one-second-stale copy. Any miss (unknown session, no
        bound agent, no or invalid picture) is ``KeyError``: the route answers
        all of them with one ``not_found`` refusal, because the desktop's only
        decision is "composite or today's banner".
        """
        from local_operator import agent_avatar

        def read() -> tuple[bytes, str]:
            if not SESSION_ID.fullmatch(session_id):
                raise KeyError("Unknown session")
            path = self.root / "sessions" / session_id
            if not path.is_dir() or not is_user_session(path):
                raise KeyError("Unknown session")
            identity = agent_avatar.session_agent_identity(self.root, session_id)
            if identity is None or not identity.avatar_sha256:
                raise KeyError("No agent picture")
            try:
                data, _mime, sha = agent_avatar.read_stored(self.root, identity.agent_id)
            except agent_avatar.AvatarError as exc:
                raise KeyError("No agent picture") from exc
            return data, sha

        return await run_interactive(self._executors, read)

    async def attachment_waveform(self, session_id: str, digest: str) -> dict[str, Any]:
        """The waveform payload ``{version, bars, peaks}`` for one attachment.

        Peaks are a sidecar of the SAME content-addressed store the bytes
        live in (``<digest>.peaks.json``), normally computed at creation.
        Legacy audio gets one bounded server-side repair on a missing sidecar:
        a serialized child decoder with an input cap and deadline, off the
        event loop. Successful repairs persist; failed attempts are cached.
        No renderer decodes media. The
        session gate is :meth:`attachment`'s, verbatim: the id is an
        EXISTENCE check over the durable user-session namespace (plus the
        peer-row door), and a digest held by another device raises
        :class:`PeerAttachmentUnavailable` so the 409 branch is the same one
        the byte route answers with. A digest with no sidecar — a pre-peaks
        artifact that cannot be repaired within the recovery limits, or a
        damaged sidecar — is ``KeyError``, an ordinary 404: the surface
        draws its no-waveform state, exactly as a missing image degrades to
        a placeholder.
        """

        def read() -> dict[str, Any] | _OnPeer:
            from local_operator.audiogen.recovery import waveform_payload

            if not SESSION_ID.fullmatch(session_id):
                raise KeyError("Unknown session")
            path = self.root / "sessions" / session_id
            store = AttachmentStore(self.root / ATTACHMENTS_DIRNAME)
            if not path.is_dir():
                # The byte route's lookup order (remote files parity §1): the
                # peaks are a sidecar of whichever store holds the bytes.
                return _ON_PEER
            if not is_user_session(path):
                raise KeyError("Unknown session")
            payload = waveform_payload(store, digest)
            if payload is None:
                raise KeyError("Unknown waveform")
            return payload

        result = await run_background(self._executors, read)
        if isinstance(result, _OnPeer):
            return await self._peer_waveform(session_id, digest, member_id=session_id)
        return result

    async def _peer_waveform(
        self, session_id: str, digest: str, *, member_id: str, child: bool = False
    ) -> dict[str, Any]:
        """Peaks for a peer-held blob, computed beside wherever the bytes landed."""
        from local_operator.audiogen.recovery import waveform_payload

        blob, _row = await self._peer_lookup(session_id, digest, member_id=member_id, child=child)
        payload = await run_background(
            self._executors, waveform_payload, AttachmentStore(blob.path.parent), digest
        )
        if payload is None:
            raise KeyError("Unknown waveform")
        return payload

    async def supplement_document(self, session_id: str, digest: str) -> str:
        """The assembled HTML document of one stored supplement component.

        THE SAME STORE, A DIFFERENT FAMILY (file-serving RFC §2 D5). A supplement
        component is an agent-written DOCUMENT THAT EXECUTES in an opaque-origin
        frame, so it must never ride the general media family or the path-addressed
        ``/v1/static/html`` family; it is served by digest only, from this
        device's content-addressed store, through the one assembler
        (``supplements.document.assemble_stored_component``). The reply is
        ``{html}`` JSON -- never ``text/html`` -- because no host may navigate a
        frame to a URL (memo §4.1); the frame mounts the returned bytes at an
        opaque origin under the document's own meta CSP.

        Digest resolution is :meth:`attachment`'s, deliberately: the read is the
        store's own (``get`` verifies the digest against the bytes, so a bit-rotted
        file resolves as missing), the session id is an EXISTENCE check rather
        than a binding (the store is shared across conversations by design), and a
        PEER's conversation whose bytes are not in this device's store raises
        :class:`PeerAttachmentUnavailable` -- which the route family maps to the
        409 ``attachment_on_peer`` the memo names, so the desktop paints
        "on <peer>" rather than a 404 that would read as deleted. A local copy of
        a moved conversation still serves its bytes here.

        A missing blob and a blob that cannot assemble are the same answer --
        ``KeyError``, an ordinary 404 -- because the reader's remedy is identical
        (the frame-level "Couldn't render this graphic" line, memo §2.8), and the
        store's contract already says an unresolvable reference is ordinary. The
        caller decides nothing about the document; it may not add, strip or edit
        bytes (one assembler, memo §2.6).
        """

        from local_operator.supplements.document import assemble_stored_component

        def assemble(store: AttachmentStore) -> str:
            resolved = store.get(digest)
            if resolved is None:
                raise KeyError("Unknown supplement component")
            data_b64, _mime_type = resolved
            try:
                return assemble_stored_component(base64.b64decode(data_b64).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                # Stored bytes that do not assemble are not renderable -- the same
                # reader remedy as a missing blob, so the same ordinary 404.
                raise KeyError("Unknown supplement component") from None

        def read() -> str | _OnPeer:
            store = AttachmentStore(self.root / ATTACHMENTS_DIRNAME)
            if not SESSION_ID.fullmatch(session_id):
                raise KeyError("Unknown session")
            path = self.root / "sessions" / session_id
            if not path.is_dir():
                # The byte route's lookup order (remote files parity §1); a
                # refusal still names the device (409 attachment_on_peer).
                return _ON_PEER
            if not is_user_session(path):
                raise KeyError("Unknown session")
            return assemble(store)

        result = await run_interactive(self._executors, read)
        if isinstance(result, _OnPeer):
            blob, _row = await self._peer_lookup(session_id, digest, member_id=session_id)
            # ``get`` re-verifies the digest against the bytes, as for a local blob.
            return await run_interactive(
                self._executors, assemble, AttachmentStore(blob.path.parent)
            )
        return result

    async def child_transcript(
        self,
        session_id: str,
        child_id: str,
        *,
        before_id: str | None = None,
        limit: int = 100,
        entry_id: str | None = None,
    ) -> dict[str, Any]:
        """One page of a child's RAW transcript, in the parent's envelope.

        ``entry_id`` turns the page into a POINT READ: the envelope carries the
        one row with that id (``[]`` when absent) and ``has_more: False``. It
        exists for the run-details reader, whose tail page (100 rows) does not
        reach a busy child's launch row, while the roster only ships a 200-char
        clip of the brief (``JOB_LAUNCH_PROMPT_WIRE_CHARS``). Paging the whole
        history in to read one row would make opening a long child cost a full
        scan per page; ``read_entry_by_id`` is a backward byte scan that stops
        at the match. It is exclusive with ``before_id`` — a cursor and a point
        read are two different questions — and refuses both together.

        The rows come from ``read_transcript_page`` on the child's own
        directory and go out VERBATIM, which is what lets the renderer fold
        them through the same reducer it uses for the parent's history. Not
        ``hub op='peek'``: peek renders numbered single-string steps under a
        parent-agent context budget (``PEEK_MAX_STEPS = 50``,
        ``PEEK_STEP_CHARS = 600``) and DROPS compaction and bookkeeping rows,
        so a sidebar built on it would show neither the child's real
        conversation nor its structure (design § 9.1).

        The derived ``state`` is the only thing added, and it is derived from
        the FILESYSTEM because only the filesystem separates the two absences:
        ``pending`` (directory present, ``transcript.jsonl`` not written yet)
        is a child that may still speak, while ``gone`` (directory missing) is
        final. A row's persisted status cannot tell them apart, and a reader
        that guesses either says "gone" about a child that has not started or
        promises a transcript that will never come.

        NO bridge is acquired and no runtime is started — the containment proof
        refuses before anything else runs, and the FILESYSTEM half (containment,
        the two absence probes) still rides a worker thread because it stats
        paths. The PAGE itself now comes from ``load_transcript_page``, which
        runs the read in a worker of its own and shares the result with any other
        surface asking for the same rows — the child panel here is on a 1 Hz
        timer per open child, and re-decoding an unchanged journal sixty times a
        minute to answer the same question is what that seam exists to stop.

        ``limit`` is checked here as well as in the route's ``Query``: a route
        is not the only caller of an adapter, and a page ceiling that exists
        only in a declaration is one a second caller can walk around.
        """
        if not 1 <= limit <= CHILD_PAGE_LIMIT:
            raise ValueError(f"limit must be between 1 and {CHILD_PAGE_LIMIT}")

        def probe() -> Path | dict[str, Any]:
            child_dir = _contained_child_dir(self.root, session_id, child_id)
            if not child_dir.is_dir():
                # `gone` carries the cursor exactly as `pending` does below and
                # as `/history` does when the whole file is absent: a caller
                # that paged into a transcript which is no longer there is in
                # the same position either way, and the envelope's answer to
                # both is "re-read the tail and dedupe by id" (review round 1,
                # R1-3).
                return _absent_child_page("gone", before_id=before_id)
            from local_operator.session import compression

            if not compression.has_transcript(child_dir):
                # "pending" means the row exists but its transcript has not been
                # written YET; a compressed transcript has been written, and
                # reading it as pending made a real child look like a build in
                # flight forever.
                return _absent_child_page("pending", before_id=before_id)
            return child_dir

        if entry_id is not None and before_id is not None:
            raise ValueError("entry_id and before_id are mutually exclusive")
        child_dir = await run_open_meta(self._executors, probe)
        if isinstance(child_dir, dict):
            return child_dir
        if entry_id is not None:
            entry = await run_interactive(self._executors, read_entry_by_id, child_dir, entry_id)
            return {
                "entries": [] if entry is None else [json.loads(entry.to_json())],
                "has_more": False,
                "cursor_missing": False,
                "state": "ready",
            }
        try:
            page = await load_transcript_page(child_dir, before_id=before_id, limit=limit)
        except FileNotFoundError:
            # Vanished between the probe above and the open: the same fact as
            # "never written", and an ordinary race rather than a 500. The probe
            # is deliberately KEPT rather than left to the reader's own absent
            # answer, because it is what distinguishes `pending` from `gone`.
            return _absent_child_page("pending", before_id=before_id)
        return {
            "entries": [json.loads(row.to_json()) for row in page.entries],
            "has_more": page.has_more,
            "cursor_missing": page.reconciled,
            "state": "ready",
        }

    async def unload_child_trajectory(self, session_id: str, child_id: str) -> dict[str, Any]:
        """Release ONE reader's subscription to a child job's live window.

        A RELEASE, never an unconditional unsubscribe: the count is per job on the
        shared bridge, so another window reading the same child keeps its stream
        (see ``DesktopSessionBridge.unwatch_trajectory``). The answer states what
        is left, so a client can see that its release was not the last one.

        NO BRIDGE IS BUILT FOR THIS. A release must not be the request that
        materialises a session's bridge — that is the cost and the side effect
        (an attach, a warm task) a cleanup should never pay — and a session with
        no resident bridge has no subscriptions to release, which is already the
        release's own answer. So an unknown or evicted session answers
        ``{watching: false, watchers: 0}`` rather than being refused: the caller's
        intent is achieved either way. The id SHAPES are still checked, because a
        value that could not name a child is a refusal this surface already makes
        and not a cleanup target.

        The rows stay cached on both sides afterwards — reopening the same page is
        common and the next open re-seeds — and nothing about the CHILD changes: a
        reader was never load-bearing on its execution.
        """
        if not SESSION_ID.fullmatch(session_id) or not JOB_ID.fullmatch(child_id):
            raise SubagentChildUnavailable()
        bridge = await self._resident_bridge(session_id)
        if bridge is None:
            return {"watching": False, "watchers": 0}
        held = await bridge.unwatch_trajectory(child_id)
        return {"watching": held > 0, "watchers": held}

    async def child_attachment(
        self, session_id: str, child_id: str, digest: str
    ) -> tuple[bytes, str] | PeerAttachmentFile:
        """Decoded bytes and mime type for one attachment in a CHILD transcript.

        The mirror of :meth:`attachment`, and the same containment proof runs
        before the store is touched (:func:`_contained_child_dir`) so a child
        read cannot become a way to enumerate another conversation's media. The
        store itself is content-addressed and shared across conversations by
        design (see the parent route's docstring), so this is a membership gate,
        not a per-conversation partition: what it rejects is an unknown parent,
        a child its parent never launched, and a child that is still on disk
        without the subagent marker.
        """

        def read() -> tuple[bytes, str] | _OnPeer:
            if self._peer_parent(session_id, child_id):
                return _ON_PEER
            _contained_child_dir(self.root, session_id, child_id)
            resolved = AttachmentStore(self.root / ATTACHMENTS_DIRNAME).get(digest)
            if resolved is None:
                raise KeyError("Unknown attachment")
            data_b64, mime_type = resolved
            return base64.b64decode(data_b64), mime_type

        result = await run_interactive(self._executors, read)
        if isinstance(result, _OnPeer):
            return await self._peer_file(session_id, digest, member_id=child_id, child=True)
        return result

    def _peer_parent(self, session_id: str, child_id: str) -> bool:
        """Whether the PARENT is not on this disk, so the peer branch answers (blocking).

        The peer branch serves this device's copy first and resolves the owner's
        row only on a miss (:func:`local_peer_blob`); a parent nobody holds is
        still the containment refusal (``_peer_lookup``'s ``child``).

        The local containment proof (``_contained_child_dir``) needs the parent's
        directory on this disk, so a remote subagent's image used to be a 404. When
        no local parent exists and a peer holds it, the owner is the one that can
        prove the child is its parent's: it serves only a digest the CHILD's
        transcript references, under its own ``_session_scope``. A malformed id is
        left to ``_contained_child_dir``'s own refusal, so it never reaches a path
        or the wire and its answer is unchanged.
        """
        if not SESSION_ID.fullmatch(session_id) or not SESSION_ID.fullmatch(child_id):
            return False
        return not (self.root / "sessions" / session_id).is_dir()

    async def tool_call_diff(
        self,
        session_id: str,
        call_id: str,
        *,
        start: int = 0,
        limit: int = 200,
        offset: int = 0,
    ) -> dict[str, Any]:
        """One page of a write/edit call's complete, source-redacted diff.

        The durable read behind the tool card's "full diff" view: the inline
        preview keeps 200 rows, and the rest lives in the redacted archive
        (``tools/diff_archive``). Outside :meth:`session` for the same reason
        as :meth:`attachment` -- reading a finished conversation's evidence
        must not start a runtime. The id gate is the attachment route's (shape
        first, then a USER conversation on this device), and membership is
        then proved by ``diff_archive.load_page`` from this session's own
        transcript: the call must be a persisted write/edit row and the
        artifact header must name this session and call. Every refusal is a
        ``KeyError`` so the route's 404 cannot tell an unknown session from a
        foreign call. A peer's conversation has no local archive and refuses
        the same way.
        """

        def read() -> dict[str, Any]:
            if not SESSION_ID.fullmatch(session_id):
                raise KeyError("Unknown session")
            path = self.root / "sessions" / session_id
            if not path.is_dir() or not is_user_session(path):
                raise KeyError("Unknown session")
            return _diff_page(path, session_id, call_id, start, limit, offset, self.root)

        return await run_interactive(self._executors, read)

    async def child_tool_call_diff(
        self,
        session_id: str,
        child_id: str,
        call_id: str,
        *,
        start: int = 0,
        limit: int = 200,
        offset: int = 0,
    ) -> dict[str, Any]:
        """The child twin of :meth:`tool_call_diff`, behind the child containment proof.

        The subagent reader is where the operator reported the missing rows,
        so this is the primary door. ``_contained_child_dir`` refuses an
        unknown parent, a child the parent never launched and a non-subagent
        directory before the transcript is touched; the archive is then bound
        to the CHILD'S own session id (its directory name, which is the id its
        loop stamped on the artifact).
        """

        def read() -> dict[str, Any]:
            child_dir = _contained_child_dir(self.root, session_id, child_id)
            return _diff_page(child_dir, child_dir.name, call_id, start, limit, offset, self.root)

        return await run_interactive(self._executors, read)

    async def child_attachment_waveform(
        self, session_id: str, child_id: str, digest: str
    ) -> dict[str, Any]:
        """The waveform payload for one CHILD transcript's attachment.

        The mirror of :meth:`attachment_waveform`, and the same containment
        proof runs before the store is touched
        (:func:`_contained_child_dir`) — a child read cannot become a way to
        enumerate another conversation's media. Bounded legacy recovery and
        the 404 fallback are identical to the parent's.
        """

        def read() -> dict[str, Any] | _OnPeer:
            from local_operator.audiogen.recovery import waveform_payload

            if self._peer_parent(session_id, child_id):
                return _ON_PEER
            _contained_child_dir(self.root, session_id, child_id)
            payload = waveform_payload(AttachmentStore(self.root / ATTACHMENTS_DIRNAME), digest)
            if payload is None:
                raise KeyError("Unknown waveform")
            return payload

        result = await run_background(self._executors, read)
        if isinstance(result, _OnPeer):
            return await self._peer_waveform(session_id, digest, member_id=child_id, child=True)
        return result

    async def create(
        self,
        cwd: str,
        *,
        target: dict[str, str] | None = None,
        model: dict[str, Any] | None = None,
        draft_id: str | None = None,
        purpose: str | None = None,
        temporary: bool = False,
        shape: str | None = None,
    ) -> str:
        """Create a draft session's record, optionally materialising a warm draft.

        ``draft_id`` is the id a mint handed the pane (spec §1.4). It supplies
        the ID and the already-running warm — NOTHING else: ``cwd``/``target``/
        ``model`` stay the body's, and admissions above re-run for them exactly
        as before. Resolution is single-use with three outcomes:

        * REGISTERED (and unexpired) → the id is used and consumed HERE, before
          any write, so a second create naming it can never reuse it;
        * unknown/expired/evicted/lost → a fresh id is minted and the create
          proceeds: the warm was wasted, the send still works;
        * unregistered but already MATERIALISED (a create ran for it and its
          marker is on disk — e.g. the renderer re-sent after a daemon restart)
          → refused with :class:`DraftAlreadyMaterialised`, because both
          alternatives answer wrongly: minting fresh would answer a request
          that named a conversation with a different, empty one.

        ``model`` is the caller-validated birth selection (see the route), stored
        in the session's own marker so the FIRST turn can be born on it. It is
        additive and optional: an omitted ``model`` writes the marker byte-for-byte
        as before, which is what makes an older client's create identical.

        ``purpose`` stamps the session's HIDDEN ORIGIN and records the purpose in
        the marker, in that order (see ``persist`` below for why the order is the
        contract). It is additive in the same way ``model`` is: omitted, this
        method writes exactly the bytes it wrote before, and every existing caller
        passes nothing.
        """
        self.assert_admitting()
        directory = resolve_working_directory(cwd)
        binding = {"agent": "", "team": ""}
        if target:
            from local_operator.agents import AgentRegistry
            from local_operator.server.utils.desktop_profiles import validate_target
            from local_operator.teams import TeamRegistry

            binding[target["kind"]] = await run_interactive(
                self._executors,
                # The registries are BUILT in the worker too: both constructors walk
                # their directories, which the argument list ran on the loop.
                lambda: validate_target(
                    AgentRegistry(self.root),
                    TeamRegistry(self.root),
                    target["kind"],
                    target["name"],
                ),
            )
        session_id: str | None = None
        from_draft = False
        if draft_id is not None:
            if self._draft_for(draft_id) is not None:
                # Consumed BEFORE the write, so no later create can REUSE the id.
                # A second create racing this one on a DIFFERENT request id (the
                # same id is the receipt journal's business) sees an unregistered
                # id and mints fresh until the marker lands, when it gets the
                # typed refusal — the MARKER, not the registry entry, is what
                # makes an id materialised.
                del self.drafts[draft_id]
                session_id = draft_id
                from_draft = True
                # R2-1: the materialising window OPENS here — the entry is gone
                # but the marker is not published until ``persist`` returns,
                # and ``session()`` must not read that gap as death (see the
                # field's comment).
                self._materialising.add(draft_id)
            else:
                self.assert_draft_unmaterialised(draft_id)
        if session_id is None:
            session_id = uuid.uuid4().hex[:12]
        path = self.root / "sessions" / session_id

        def persist() -> None:
            # ``exist_ok`` ONLY for a materialising draft: the deferred engage
            # may already have written the session directory's residue
            # (``.execution-lease`` + ``.session.pid``; measured — the engage
            # boots the runtime in the draft's own directory, and the warm is
            # the entire point of the draft). The marker written below is what
            # MATERIALISES the session. A fresh id keeps today's exclusivity
            # and refuses a directory it did not expect.
            path.mkdir(parents=True, mode=0o700, exist_ok=from_draft)
            if shape == COMPUTER_SHAPE:
                if purpose is not None:
                    raise ValueError(
                        "Computer shape cannot be combined with another desktop purpose."
                    )
                # Stamp origin BEFORE desktop.json so no live feed or catalog scan
                # can observe an unmarked Computer session and memoise it as visible.
                mark_session_origin(path, ORIGIN_COMPUTER_COPILOT)
                if session_origin(path) != ORIGIN_COMPUTER_COPILOT:
                    raise ValueError(
                        "This Computer session could not be hidden from your session lists, "
                        "so it was not created. Retry after checking storage."
                    )
            if purpose is not None:
                # ORIGIN **FIRST**, AND THIS ORDER IS THE CONTRACT.
                #
                # The desktop marker is what MATERIALISES a session (see the
                # draft branch above: "the MARKER, not the registry entry, is what
                # makes an id materialised"), and the machine's listing surfaces
                # memoise the user-session verdict per id (``desktop_feed``'s
                # ``_user_cache``, the catalogue's row scan). So a session whose
                # origin is written SECOND can be classified as the operator's own
                # by a scan or a feed tick that lands in the gap — and that
                # verdict is then CACHED, which is what makes the race permanent
                # rather than self-correcting. One file below is unreadable by any
                # of them during the window; the marker is the publication.
                #
                # The stamp is best-effort by its own contract
                # (``resume.mark_session_origin``), so its RESULT is checked
                # here rather than assumed: a configuration run exists precisely
                # by being hidden, and a run that could not be stamped would be
                # listed among the operator's conversations... which is the leak
                # the whole mechanism exists to prevent. The check turns "hidden
                # failed" into a refusal instead of into a visible session. It
                # is reached only on a partial write failure (the marker write
                # below fails on the same read-only storage and refuses anyway),
                # and the refusal rides the route ladder's ValueError arm.
                mark_session_origin(path, ORIGIN_AGENT_CONFIG)
                if session_origin(path) != ORIGIN_AGENT_CONFIG:
                    raise ValueError(
                        "This run could not be hidden from your session lists, so it was "
                        "not created. Retry after checking storage."
                    )
            if target:
                # Shared with the relay's start route (``resume.bind_session_attachment``)
                # so the two creators cannot disagree on what a bound session is.
                if not bind_session_attachment(
                    path, agent=binding["agent"], team=binding["team"], root=self.root
                ):
                    # Never publish desktop.json after a best-effort writer lost
                    # the attachment. No possibly admitted work is deleted.
                    raise ValueError(
                        "The selected profile could not be saved. Retry after checking storage."
                    )
            # An explicitly created desktop draft needs an identity after an
            # HTTP restart, unlike the TUI's uncommitted welcome-screen draft.
            # The chosen model is ADDITIVE: a marker written without it is the
            # document every earlier build wrote, and every reader here reads
            # ``cwd`` by key. A stored pair is what makes the choice survive the
            # window that chose it — the record outlives the request, and the
            # first turn is born from it (``draft_birth_selection``).
            #
            # Through the shared writer, which carries the model key too, so the
            # MOVE route's second call site and this one cannot disagree about
            # the bytes, the mode or the fields.
            # THE TEMPORARY MARK, written before the desktop marker (so the
            # draft row is never listed unmarked) and VERIFIED by read-back:
            # the user asked for deletion, and silently retaining the chat
            # would break that promise, so a mark that did not land refuses
            # the create (the ``agent-config`` stamp's precedent above).
            if temporary:
                from local_operator.session.temporary import write_mark

                marked = write_mark(self.root, session_id, True, by="desktop")
                if not marked.ok:
                    raise TemporaryRefusal(marked.code, session_id)
            if shape is None:
                # Keep the ordinary call and its bytes exactly as they were.
                write_desktop_marker(path, directory, model=model, purpose=purpose)
            else:
                write_desktop_marker(path, directory, model=model, purpose=purpose, shape=shape)

        try:
            await run_interactive(self._executors, persist)
        finally:
            # The materialising window CLOSES here, on success or failure
            # (R2-1): until the marker is on disk the id is neither a draft
            # (consumed) nor a session (unmaterialised), and a door ask in
            # between keeps serving the pane's resident bridge. On failure the
            # id stays spent and NOT materialising — the next ask drops the
            # dead bridge and 404s, and a retried create mints fresh — which is
            # the correct end state for a consume that will never publish.
            if from_draft and session_id is not None:
                self._materialising.discard(session_id)
        self.bump_list_epoch()
        return session_id

    async def mint_draft(
        self,
        cwd: str,
        *,
        target: dict[str, str] | None = None,
        model: ModelSpec | None = None,
    ) -> str:
        """Register one new-chat draft; return the id a create may name.

        THE MINT WRITES NOTHING AND STARTS NOTHING (spec §0.2): the engage is the
        pane's own warm request once its events subscription holds the bridge,
        through the one lifetime that already exists. A mint that started an
        engage would need a second lifetime (pool-owned) to get right and would
        buy no latency the warm does not already buy — and it would make
        abandonment semantics a new problem instead of the existing one
        (detach cancels an in-flight warm; the runtime drains unowned).

        The admissions ``create`` applies are re-run here rather than trusted
        from the route — this callable's own contract, stated beside ``create``'s
        identical copy. ``target`` validation builds the registries ``create``
        would build anyway; the cwd check is a pure ``stat``.

        NO ``request_id`` PARAMETER, AND NO STORED COPY (round-1 review N1):
        retry safety is the ROUTE's receipt row (``draft:<request_id>``), and a
        replayed mint answers from that journal without this registry ever
        being consulted — the stored value had no reader anywhere.

        THE CWD IS STORED RESOLVED (the same value ``create`` writes into the
        marker): the bridge this draft later resolves opens on it, and the warm
        dials it. A relative path resolved against whatever cwd the daemon
        happens to hold at some later request would be a second answer to a
        question the marker already answers one way.
        """
        self.assert_admitting()
        directory = resolve_working_directory(cwd)
        if target:
            from local_operator.agents import AgentRegistry
            from local_operator.server.utils.desktop_profiles import validate_target
            from local_operator.teams import TeamRegistry

            await run_interactive(
                self._executors,
                # The registries are BUILT in the worker too: both constructors walk
                # their directories, which the argument list ran on the loop.
                lambda: validate_target(
                    AgentRegistry(self.root),
                    TeamRegistry(self.root),
                    target["kind"],
                    target["name"],
                ),
            )
        self._prune_drafts()
        while len(self.drafts) >= DRAFT_COUNT_MAX:
            oldest = min(self.drafts.values(), key=lambda draft: draft.created)
            del self.drafts[oldest.draft_id]
        draft_id = uuid.uuid4().hex[:12]
        self.drafts[draft_id] = _Draft(
            draft_id=draft_id,
            cwd=str(directory),
            model=model,
            created=time.monotonic(),
        )
        self.bump_list_epoch()
        return draft_id

    def active_config_run(self) -> str | None:
        """The live CONFIGURATION RUN for this config root, or ``None``.

        THE SINGLE-FLIGHT READ, and the answer to both questions the feature asks
        of it: a second create is refused with this id (409, so a second window
        joins the run instead of starting a rival), and a page that mounts
        mid-run asks the same question to re-attach. Nothing is persisted on the
        renderer side — the run is a real session this server owns — so this
        method is where both answers come from.

        TWO TERMS, each excluding a way of being wrong:

        * the session's ORIGIN is ``agent-config``, read through the same
          predicate the door and every listing read (``session_origin``), so this
          cannot disagree with them about which sessions are runs;
        * its owner RECORD is live and ``busy`` — a turn is in flight. Busy
          rather than merely "resident", because what a second run would race is
          a WRITE, and a runtime sitting between turns is not writing: a run whose
          turn has settled frees the flight, which is what makes the page's
          "start a new one" a real action rather than one the previous run has to
          be stopped to allow.

        Stale and absent records are skipped alike: a run whose runtime has
        exited is over. Read-only, and cheap by the standard of the sidebar's own
        poll — one registry scan plus one marker read per LIVE record (the scan
        is what the picker pays anyway).
        """
        for record, state in registry.scan(self.root):
            if state == "stale" or not record.busy:
                continue
            directory = self.root / "sessions" / record.session_id
            if session_origin(directory) == ORIGIN_AGENT_CONFIG:
                return record.session_id
        return None

    def assert_draft_unmaterialised(self, draft_id: str) -> None:
        """Refuse a ``draft_id`` that names an ALREADY-MATERIALISED session.

        READ-ONLY (no durable effect), and public for ``create``'s route: its
        pre-flight asks this BEFORE the receipt is claimed, so a refused create
        leaves no pending row behind — the route's own contract — while
        ``create`` re-asks it for any caller that reaches the pool directly.
        One predicate, so the two call sites cannot drift.

        A REGISTERED draft passes: it is unmaterialised by definition, and
        consuming it belongs to ``create`` itself — a probe must never spend a
        draft. Materialisation is read off the MARKER (``desktop.json``), not
        the directory: the engage's residue directory holds no marker (measured:
        exactly ``.execution-lease`` + ``.session.pid``), so "a directory
        exists" would refuse every warmed draft its create — the one path this
        whole feature exists to serve.
        """
        if self._draft_for(draft_id) is not None:
            return
        if (self.root / "sessions" / draft_id / DESKTOP_MARKER_NAME).is_file():
            raise DraftAlreadyMaterialised(
                "This draft already became a conversation. Open it instead of creating it again."
            )

    def _prune_drafts(self) -> None:
        """Drop every expired draft.

        Called by ``mint_draft`` BEFORE the cap does its work, so eviction only
        ever takes an entry that is still alive and the two rules cannot combine
        to drop a useable draft while a dead one sits in the registry.
        Loop-only mutation, never across an await (``self.drafts``).
        """
        deadline = time.monotonic() - DRAFT_TTL_S
        expired = [key for key, draft in self.drafts.items() if draft.created < deadline]
        for draft_id in expired:
            del self.drafts[draft_id]
        if expired:
            self.bump_list_epoch()

    async def files_target(self, session_id: str) -> tuple[str, Path | None]:
        """Where a session's FILE INDEX lives, without taking a bridge: ``(kind, directory)``.

        ``kind`` is ``"local"`` (the journal is on this disk; ``directory`` is its session
        directory), ``"draft"`` (a registered, unmaterialised draft: nothing to list, but not a
        404 either - the pane asks for it as it opens) or ``"peer"`` (another device holds the
        journal). Raises ``KeyError`` for an unknown id and ``PeerSessionUnresolved`` when a
        silent peer might hold it, exactly the door's two refusals, so the route's shared
        failure ladder answers both the way every other desktop read does.

        WHY NOT ``self.session(...)``: the index is derived from the journal on disk and lives
        outside the session directory (``session_files/ledger.py``), so answering needs no
        runtime, no attach and no warm. A bridge would also bring the door's retirement latch
        and attach grace into a read that has no use for either. The admission rule IS the
        door's (``_door_may_open``): a user session or a configuration run opens, a subagent
        directory does not - a subagent's files are reached through its PARENT's family, never
        by naming the child.
        """
        if not SESSION_ID.fullmatch(session_id):
            raise KeyError("Unknown session")
        if self._draft_for(session_id) is not None:
            return "draft", None
        path = self.root / "sessions" / session_id
        if await run_open_meta(self._executors, lambda: path.is_dir() and _door_may_open(path)):
            return "local", path
        from local_operator.session.remote_open import (
            PeerSessionUnresolved,
            remote_row_and_silence,
        )

        row, silent = await asyncio.to_thread(remote_row_and_silence, session_id, self.root)
        if row is None:
            if silent:
                raise PeerSessionUnresolved(session_id, silent)
            raise KeyError("Unknown session")
        # OPENING a remote session's Files/canvas prepares its media now (§4), and keeps
        # it in the opened LRU so later catalogue polls keep it warm whatever its age.
        from local_operator.remote_files import precache

        try:
            precache.for_root(self.root).opened_session(
                session_id,
                {
                    "id": session_id,
                    "mtime": float(getattr(row, "mtime", 0.0) or 0.0),
                    "locality": "remote",
                    "reachable": True,
                    "archived": bool(getattr(row, "archived", False)),
                    "owner_device": str(getattr(row, "owner_device", "") or ""),
                    "owner_device_name": str(getattr(row, "owner_device_name", "") or ""),
                },
            )
        except Exception:  # noqa: BLE001 — precache is an optimisation, never the answer
            logger.debug("precache trigger for %s failed", session_id, exc_info=True)
        return "peer", None

    def _draft_for(self, session_id: str) -> _Draft | None:
        """The registered, unexpired draft ``session_id`` names, or ``None``.

        EXPIRY IS ANSWERED WHERE IT IS ASKED (spec §1.2's "resolved as
        unknown"): a draft older than :data:`DRAFT_TTL_S` is dropped here rather
        than by a sweeper, so the registry ages out even when nobody mints
        again. Loop-only mutation, never across an await (``self.drafts``).
        """
        draft = self.drafts.get(session_id)
        if draft is None:
            return None
        if time.monotonic() - draft.created > DRAFT_TTL_S:
            del self.drafts[session_id]
            return None
        return draft

    def session_id_servable(self, session_id: str) -> bool:
        """Whether this daemon still has ``session_id`` to serve.

        THE REPLAY QUESTION, asked by the mint's receipt journal. A mint's
        ``draft:<request_id>`` row exists so a lost response cannot register a
        SECOND draft for one pane, and the id it records is the whole answer.
        That id is not durable: the registry entry expires after
        :data:`DRAFT_TTL_S`, and a draft that materialised can have its
        conversation deleted. Replaying either hands the client an id the
        session door answers "Unknown session" for — its ``/events`` streams
        404, and a brand-new chat paints the terminal missing state over work
        the user has not started. So a replay is conditional on exactly this.

        TWO STATES ANSWER YES, and they are the two the doors resolve as local
        (``files_target``, ``session``): a REGISTERED unexpired draft, through
        :meth:`_draft_for` so expiry is answered where it is asked rather than
        by a sweeper; and a MATERIALISED session, read off the marker
        (``desktop.json``) — the same fact ``create`` writes and
        ``assert_draft_unmaterialised`` reads, so the two cannot disagree about
        which side of materialisation an id is on.

        MARKER, NOT ``_door_may_open``, and the difference is load-bearing: a
        warmed draft's engage leaves a residue directory (``.execution-lease`` +
        ``.session.pid``, no marker, no transcript) whose origin reads as the
        user's, so the door's origin predicate alone would call it openable
        while the door itself still refuses it (M1's second leg). The marker is
        both the cheaper fact and the stricter one.

        Loop-only, like :meth:`_draft_for`: one dict lookup plus one ``is_file``
        — no registry scan, no catalogue, no peer dial. A receipt only ever
        names an id THIS daemon minted, so a peer cannot be the answer.
        """
        if self._draft_for(session_id) is not None:
            return True
        return (self.root / "sessions" / session_id / DESKTOP_MARKER_NAME).is_file()

    def _draft_listing_exclusions(self) -> set[str]:
        """Ids no listing may carry: drafts not yet materialised, however known.

        spec §1.6's "never listed" must hold for the WARM window too (QA round
        2, Q-2): the catalogue's live branch (``decorate_rows(include_live=True)``)
        appends a row for any id with a runtime record and a session directory,
        and a bound draft has both — so a bound warm was listed as "Untitled
        conversation" while the doors called the id unknown. The exclusion is
        computed HERE rather than inside the catalogue because the pool is what
        knows a draft, in two states:

        * REGISTERED entries, resolved through ``_draft_for`` so an expired one
          is not kept alive by this read (the listing is a place expiry is
          asked — the same rule the doors follow);
        * DRAFT-BORN RESIDENT BRIDGES whose marker has not appeared — the pane's
          ``/events`` hold keeps one for an id whose registry entry may already
          be gone.

        The MARKER is the one fact that says the draft became a conversation:
        once it exists the id lists by the ordinary rules, whatever a stale
        bridge reference still says. Loop-only, like every read of these two
        fields. ``list()`` calls it at the LISTING BOUNDARY and passes the set
        into ``catalogue_page``'s ranking→window step, so the exclusion and the
        scan see one moment and a page refills from behind an excluded row
        (round-2 review C1).
        """
        excluded: set[str] = set()
        for session_id in list(self.drafts):
            if self._draft_for(session_id) is not None:
                excluded.add(session_id)
        for session_id, bridge in self.bridges.items():
            if (
                bridge.draft is not None
                and not (self.root / "sessions" / session_id / DESKTOP_MARKER_NAME).is_file()
            ):
                excluded.add(session_id)
        return excluded

    async def binding(self, session_id: str) -> dict[str, str | None]:
        def read() -> dict[str, str | None]:
            stored = read_session_attachment(self.root / "sessions" / session_id)
            return {
                "agent": stored.agent or None if stored else None,
                "team": stored.team or None if stored else None,
            }

        return await run_interactive(self._executors, read)

    async def list(
        self,
        limit: int,
        status_stamps: tuple[str, dict[str, int]] | None = None,
        *,
        workspace_rest_ids: frozenset[str] = frozenset(),
        workspace_rest_epoch: str | None = None,
        include_archived: bool = False,
        include_temporary: bool = False,
        include_peers: bool = False,
        scope: CatalogueScope | None = None,
        cursor: str | None = None,
        with_counts: bool = False,
        sort: str = "",
    ) -> SessionPage:
        """One page of rows, plus the pinned rows the page does not carry.

        ``include_peers`` appends the sessions OTHER devices hold, as
        ``SessionPage.remote`` — the transport's federated catalogue
        (``session.peer_rows``, the same TTL-cached projection the sidebar's peer
        heading groups on). It is FALSE by default and the default is the contract:
        a client that did not ask for peers receives the byte-identical answer it
        always did, which is what lets a pre-mesh renderer and every existing test
        keep reading this route unchanged.

        ``limit`` IS THE PAGE SIZE and the truncation verdict is computed here,
        because the two are one question: the caller used to ask for
        ``limit + 1`` rows and slice them itself to learn whether the store held
        more, and that trick cannot survive rows that are deliberately appended
        BEYOND the page (see ``SessionPage.off_page``) — the count would
        no longer mean what it is read to mean.

        The catalogue itself refuses rather than lying when the store cannot be
        walked (``load_catalog`` is strict), so everything below is about the
        DECORATION: a row that could not have its live state or wake index read
        says so in ``degraded`` instead of presenting the defaults as verdicts.
        The field is always present and always a list, so a client can read it
        without a presence check; ``attention`` below stays sparse because it
        is a per-row fact rather than a read-level one — and when THAT read is
        the one that failed, the affected rows name it in ``degraded``, so an
        absent ``attention`` key is never published as "nothing unread".

        ``status_stamps`` is ``(epoch, {session_id: revision})`` from the desktop
        feed, and it exists because TWO writers now ship the same fact: this row's
        ``status`` and the feed's ``session_status`` frame. A response computed
        before a frame this client already applied would otherwise clobber it —
        and the in-app marker effect fires a list on exactly the transition the
        frames speed up, so the race is the normal path rather than a
        hypothetical. A row whose session the feed has never published for is
        stamped with NEITHER key, and a client reads that as "no comparison
        available, take the list's value".

        The two facts TRAVEL TOGETHER and neither may displace the other:
        ``degraded`` says which read behind a row failed, the stamps say whether
        the row predates a frame this client has already applied, and a listing
        can be fully stamped and still be degraded — the stamps are per-row and
        optional, the marker is per-row and always present.

        Additive and defaulted: nothing else that lists sessions reads it, and an
        unstamped response is byte-identical to what this returned before.
        ``SessionRow`` is ``extra="allow"``, so the two keys serialize without a
        model change.

        ``scope``/``cursor``/``with_counts`` are the SCOPED, paged half of the
        listing (``session.catalog.catalogue_page``), all three defaulted so that
        a caller that passes none of them gets byte-for-byte the answer this
        returned before: the head page, the whole visible ranking, the append-
        below-the-page pins, and no cursor and no counts.

        THE PINS ARE APPENDED ON THE HEAD ANSWER ONLY, and the running rows are
        not — the two populations the catalogue appends have different scopes.
        A pin exists because a client that holds one page cannot otherwise render
        a pin made on an older conversation, and that argument is about the
        listing as a whole — which only the head request speaks for. A scoped
        answer carrying them would be handing the client rows belonging to other
        teams under this team, and the client gates its pin facts on the head
        answer for exactly this reason. A RUNNING row is the opposite case: it is
        in the scope the caller asked about, and leaving it out is the very bug
        this change removes — so it rides the first page of every scope.
        """

        # DRAFTS ARE NEVER LISTED (spec §1.6; QA round 2's Q-2). The exclusion
        # set is computed HERE, on the loop — ``_draft_for`` prunes an expired
        # entry, which is loop-only mutation — and passed into the catalogue's
        # ranking→window step inside the worker thread below, so the exclusion
        # and the scan describe one moment.
        excluded_drafts = self._draft_listing_exclusions()

        def rows() -> tuple[SessionPage, frozenset[str]]:
            rest_fence = None
            if workspace_rest_ids and workspace_rest_epoch:
                from local_operator.server.utils.workspace_rest import (
                    capture_veto_fence,
                )

                # Capture generations, not contents, before any permissive
                # projection. Only an eligible on-page row justifies proof I/O.
                rest_fence = capture_veto_fence(self.root)

            # ONE ``read_pins`` per request, and it is read BEFORE the catalogue
            # so the catalogue can resolve the pins the page will not carry.
            # `read_pins` already applies both the store's own read-time prune
            # (an id whose directory is gone is not a pin) and the id-shape
            # rule, so neither is re-implemented here — and one read means every
            # row of one answer describes the same pin set, which two reads a
            # millisecond apart would not guarantee.
            pins = set(read_pins(self.root))
            from local_operator.session.session_tags import (
                read_categories,
                read_entity_tags,
            )

            categories = read_categories(self.root)
            tag_lookup = {tag["id"]: tag for tag in categories}

            def tags_for(session_id: str) -> dict[str, Any]:
                try:
                    state = read_entity_tags(
                        self.root, "session", session_id, categories=categories
                    )
                except ValueError:
                    # Imported legacy directory names remain listable, not taggable.
                    state = {"tags": [], "primary": None, "revision": 0}
                return {
                    "tags": [tag_lookup[key] for key in state["tags"]],
                    "primary": state["primary"],
                    "tags_revision": str(state["revision"]),
                }

            # Older conversations needing the operator (open queued asks or
            # unread high-priority notify items) ride the head page as extras
            # beside pins and running rows so they never fall off page 1.
            urgent_off_page: tuple[str, ...] = ()
            if scope is None:
                try:
                    from local_operator.notifications import items as inbox

                    open_ask_rows = inbox.open_asks(self.root)
                    ask_counts, _opened, _notified, urgent_times = (
                        inbox.session_attention_with_urgent(self.root, open_ask_rows)
                    )
                    urgent_off_page = tuple(set(ask_counts) | set(urgent_times))
                except Exception:  # noqa: BLE001 — urgent extras are best-effort
                    logger.debug(
                        "desktop listing could not read urgent attention extras",
                        exc_info=True,
                    )

            # THE CATALOGUE, SCOPED AND PAGED — one call, and the same one the
            # head page makes: `catalogue_page` with no scope, no cursor and no
            # counts IS `load_catalog` plus the truncation verdict this method
            # used to derive from a ``limit + 1`` probe. The probe now lives inside
            # the catalogue (it is a rank position there, not a second scan), so
            # the two shapes of this listing cannot drift apart.
            page = catalogue_page(
                self.root,
                scope=scope,
                cursor=cursor,
                limit=limit,
                # The order the caller asked for (``""`` = the rank order, the
                # only one that existed before this parameter). Threaded here
                # rather than re-decided: the page function owns both orders and
                # the cursor that resumes them, and this route's job is to carry
                # the request's own value to the one implementation.
                sort=sort,
                pinned_off_page=tuple(pins) if scope is None else (),
                urgent_off_page=urgent_off_page,
                # THE ARCHIVE FILTER, at the one choke point the two surfaces
                # share. ``catalogue_page`` reaches the predicate through
                # ``_scan_sessions``, so this route and the TUI sidebar cannot
                # disagree about which conversations exist to be offered — and
                # a pinned ARCHIVED conversation is filtered with the rest, so
                # it cannot come back through the off-page pinned resolution
                # below as a phantom row with no section to belong to.
                include_archived=include_archived,
                # Temporary chats (``session/temporary.py``) follow the same
                # choke point: left out unless the client asked, and a client
                # asks only when it advertises the group (``temporary_chats``).
                include_temporary=include_temporary,
                with_counts=with_counts,
                # DRAFTS ARE NEVER LISTED (spec §1.6; QA round 2's Q-2), and the
                # exclusion is handed INTO the catalogue's ranking→window step:
                # the window, the truncation verdict, ``next_cursor`` and the
                # census are all computed over the filtered list, so a page
                # REFILLS from behind an excluded row (round-2 review C1 — a
                # post-hoc filter over the assembled page answered a store with
                # 4 sessions + 1 bound draft with 1 row at ``limit=2`` and an
                # EMPTY page at ``limit=1``). A cursor stays a rank POSITION, so
                # the walk tolerates this set changing between pages exactly as
                # it already tolerated deletions.
                exclude_ids=excluded_drafts,
            )
            entries = page.entries
            page_entries = entries[:limit]
            extra_entries = entries[limit:]
            all_entries = (*page_entries, *extra_entries)
            attention: dict[str, dict[str, Any]] = {}
            # Reuse the per-session attention snapshot ``catalogue_page``
            # already fetched in ``_ranked_candidates``, querying SQLite only
            # for entries absent from ``page.attention_by_id`` (and skipping
            # entries whose catalogue read already recorded attention
            # degradation). In the common case this costs 0 extra SQLite calls.
            attention_by_id = getattr(page, "attention_by_id", None) or {}
            missing_identities: list[str] = []
            for entry in all_entries:
                cached_state = attention_by_id.get(entry.id)
                if cached_state is not None:
                    attention[f"session/{entry.id}"] = cached_state
                elif DECORATION_ATTENTION not in entry.row.degraded:
                    missing_identities.append(
                        f"session/{entry.id}"  # i18n: ignore attention store identity key
                    )
            attention_degraded = False
            if missing_identities:
                try:
                    attention.update(
                        AttentionStore(self.root / "attention.db").state_many(missing_identities)
                    )
                except (sqlite3.Error, OSError):
                    logger.warning("desktop listing could not read attention state", exc_info=True)
                    attention_degraded = True
            # ONE PROJECTION for both populations, keyed by id: a pinned row off
            # the page carries exactly the fields a page row carries -- the same
            # attention object, the same status stamps, the same binding and
            # preview -- because the client renders them side by side in one
            # list and a second projector would be a second place for them to
            # disagree. The extras are whichever rows the catalogue appended
            # after the page (``entries[limit:]``): it decides them, so a filter
            # here must not re-decide them.
            projected: dict[str, dict[str, Any]] = {}
            temporary_rows = _TemporaryRows(self.root)
            sessions_root = self.root / "sessions"
            use_fast_binding = (
                read_session_attachment is _DEFAULT_READ_SESSION_ATTACHMENT
                and _resume_mod.read_session_attachment is _DEFAULT_READ_SESSION_ATTACHMENT
                and _resume_mod._load_session_attachment_file
                is _resume_mod._DEFAULT_LOAD_SESSION_ATTACHMENT_FILE
            )
            for entry in (*page_entries, *extra_entries):
                row = entry.row._asdict()
                # ``SessionRow.team``/``agent`` carry a PEER row's binding into the
                # picker. A local row answers that question in ``binding`` below,
                # from its own attachment, so the empty top-level copies are
                # dropped rather than published as a second, contradicting answer
                # (review round 1, R1 on #2754).
                row.pop("team", None)
                row.pop("agent", None)
                # Same rule for the remote-only ``team_attached`` qualifier: a
                # local row's binding is read from its own attachment below, and
                # publishing a top-level ``null`` would change every local row.
                row.pop("team_attached", None)
                if use_fast_binding:
                    bound_team, bound_agent = _catalog_memoized_binding(sessions_root, entry.id)
                else:
                    stored = read_session_attachment(sessions_root / entry.id)
                    bound_team = stored.team if stored else ""
                    bound_agent = stored.agent if stored else ""
                # Read once per row: the ownership stamp is the durable carrier of
                # placement, and its ABSENCE is the statement "no mesh has ever
                # governed this session" — which is the value the row publishes
                # rather than a guess (§1.2).
                stamp = read_stamp(self.root, entry.id)
                row.update(
                    {
                        "active": entry.active,
                        "status": {"code": entry.status_code, "label": entry.status},
                        # The orthogonal Running fact (``SessionRow.background_work``):
                        # true while a subagent, job or parked wait runs, whatever
                        # the code above says. The counts it is derived from ride
                        # the row already, from ``_asdict``.
                        "background_work": entry.row.background_work,
                        "binding": {
                            "agent": bound_agent or None,
                            "team": bound_team or None,
                        },
                        # Picture identity for the row (see ``SessionRow.agent_id``).
                        **session_row_fields(self.root, entry.id, bound_agent),
                        "preview": session_preview(self.root / "sessions" / entry.id),
                        # WHEN THE PERSON LAST SENT THIS SESSION A MESSAGE, for
                        # the Running section's order — and computed ONLY for
                        # the rows that section will order (see
                        # ``RUNNING_STATUS_CODES``): the scan is a real read
                        # (cold: up to the module's cap; warm: the appended
                        # bytes), and paying it for a Today/Older row would buy
                        # nothing a renderer reads. The value is a fact about
                        # the transcript, so it moves when the person types and
                        # NOT when a response streams — which is the whole
                        # point: `mtime` advances on every append, so activity
                        # re-sorted the section under the cursor (9 of 47
                        # transitions on the operator's store over 235 s).
                        #
                        # EXACTLY THAT FIVE-CODE SET, not ``live_state or
                        # pending``: the latter is a strict SUPERSET (every
                        # running code implies a non-empty ``live_state`` or a
                        # pending gate, ``delegating`` through its live record)
                        # and it also covers ``attached``/``idle``, which the UI
                        # files under Today — so it would pay a scan per
                        # resident session for a value no reader consumes. Both
                        # halves (``delegating`` covered, ``idle`` excluded) are
                        # pinned in tests/unit/server/test_desktop_sessions.py.
                        #
                        # This runs in the SAME worker thread as the preview
                        # read beside it (``asyncio.to_thread`` at the bottom of
                        # this method), and after the first poll it is cheaper
                        # than that uncached preview read.
                        "last_user_at": (
                            last_user_at(self.root / "sessions" / entry.id)
                            if entry.running
                            else None
                        ),
                        # ALWAYS PRESENT, BOTH VALUES. See `SessionRow.pinned`:
                        # the renderer's merge reads an absent key as "no claim",
                        # so a `false` here is load-bearing and omitting it would
                        # let a stale optimistic pin outlive a successful unpin.
                        "pinned": entry.id in pins,
                        # Always settle optimistic client state, even empty/null.
                        **tags_for(entry.id),
                        # Same rule, second axis: `archived` is always present and
                        # carries the scan's own answer rather than a re-read, so
                        # a row cannot be filtered out of the catalogue and still
                        # claim to be un-hidden by the row it came from.
                        "archived": bool(entry.row.archived),
                        # ALWAYS PRESENT: ``null`` is the explicit "not
                        # temporary", the object carries the window and hold.
                        "temporary": temporary_rows.info(entry.id, bool(entry.row.temporary)),
                        # ``_asdict`` already carried this through as a tuple;
                        # spelled as a list here rather than left to the
                        # serializer, because JSON has one array type and a
                        # client deriving the listing-level ``degraded`` should
                        # not have to handle both.
                        "degraded": list(entry.row.degraded),
                        # -- the mesh's fields, from the session's own stamp
                        # (mesh-session-mobility.md §9.2). A device with no network
                        # writes the LOCAL answer rather than omitting them, so
                        # the shape is stable and a renderer never branches on key
                        # existence. The peer half of the federation is the
                        # transport's ``include_peers`` (§9.5); the KEYS are this
                        # document's, and they are here so a remote row needs no
                        # second shape when that lands.
                        "locality": "local",
                        # The nested block is the TRANSPORT's shape and stays for
                        # the surfaces that read it (the TUI's rows); the desktop
                        # groups from the FLAT fields below (Addendum 2 B), and a
                        # local row publishes them as the local answer rather than
                        # omitting them — for the reason ``pinned`` gives, a row
                        # that moved home must be able to UNSET a stale remote mark.
                        "peer": None,
                        "owner_device": "",
                        "owner_device_name": "",
                        "reachable": True,
                        "unreachable_reason": "",
                        "placement": (
                            stamp.placement.to_json()
                            if stamp is not None
                            else local_placement().to_json()
                        ),
                        "origin": (
                            dict(stamp.origin) if stamp is not None and stamp.origin else None
                        ),
                        "last_synced_at": None,
                    }
                )
                if attention_degraded and DECORATION_ATTENTION not in row["degraded"]:
                    # Deduped rather than appended blindly: the catalogue's own
                    # read of this store may already have named it on the row,
                    # and a source listed twice is a renderer that has to guess
                    # whether it means anything.
                    row["degraded"].append(DECORATION_ATTENTION)
                if f"session/{entry.id}" in attention:
                    row["attention"] = attention[f"session/{entry.id}"]
                if status_stamps is not None:
                    epoch, revisions = status_stamps
                    revision = revisions.get(entry.id)
                    if revision is not None:
                        row["status_epoch"] = epoch
                        row["status_revision"] = revision
                projected[entry.id] = row
            if rest_fence is not None and workspace_rest_epoch:
                from local_operator.server.utils.workspace_rest import (
                    decorate_workspace_rest,
                )

                # Probe only page rows: a caller-supplied id cannot widen the
                # existing archive, draft, scope, pagination or peer policies.
                decorate_workspace_rest(
                    self.root,
                    [
                        projected[entry.id]
                        for entry in page_entries
                        if entry.id in workspace_rest_ids
                    ],
                    workspace_rest_epoch,
                    rest_fence,
                )
            return (
                SessionPage(
                    rows=[projected[entry.id] for entry in page_entries],
                    off_page=[projected[entry.id] for entry in extra_entries],
                    # MORE ROWS THAN THE PAGE, which is the original question and is
                    # still the right one -- and it IS ``next_cursor``: the catalogue
                    # answers "is there more" once, as the position that more can be
                    # read from, because a boolean beside it would state one fact in
                    # two fields and they could then be stated two ways. What this
                    # field is for is the CLIENT's question ("has history run out?"),
                    # and the invariant the model documents ties the two together on
                    # every answer.
                    truncated=page.next_cursor is not None,
                    next_cursor=page.next_cursor,
                    cursor_missing=page.cursor_missing,
                    counts=_counts_payload(page.counts),
                    # Local scan is ALWAYS peer-free so ``include_peers=False`` and
                    # ``include_peers=True`` share one local cache and one single-
                    # flight scan; peer rows are warmed on ``mesh`` and overlaid
                    # below from the same ``pins`` snapshot.
                    remote=[],
                ),
                frozenset(pins),
            )

        # EPOCH-FENCED SINGLE-FLIGHT COALESCING + SHORT-TTL VALIDATED CACHE:
        # Decouple ``status_stamps`` per-session revisions AND ``include_peers``
        # from the local cache/flight keys so ``include_peers=False`` and
        # ``include_peers=True`` share ONE local scan and ONE validated cache
        # entry, while preserving the producing scan's pre-scan
        # ``status_stamps`` on every returned page. Only ``workspace_rest_ids``
        # bypasses the short-TTL cache.
        loop = asyncio.get_running_loop()
        start_epoch = self._list_mutation_epoch
        status_epoch = status_stamps[0] if status_stamps is not None else None
        scope_key = (scope.kind, scope.name) if scope is not None else None
        excluded_key = frozenset(excluded_drafts)
        cacheable = not workspace_rest_ids
        cache_key = (
            limit,
            status_epoch,
            bool(include_archived),
            bool(include_temporary),
            scope_key,
            cursor,
            bool(with_counts),
            sort,
            excluded_key,
        )
        list_key = (
            limit,
            status_epoch,
            frozenset(workspace_rest_ids),
            workspace_rest_epoch,
            bool(include_archived),
            bool(include_temporary),
            scope_key,
            cursor,
            bool(with_counts),
            sort,
            excluded_key,
        )
        local_task: asyncio.Task[tuple[SessionPage, frozenset[str]]] | None = None
        existing_flight = self._inflight_lists.get(list_key)
        if existing_flight is not None:
            flight_epoch, flight_loop, flight_task = existing_flight
            if flight_epoch == start_epoch and flight_loop is loop and not flight_task.done():
                local_task = flight_task

        if local_task is None:
            bridges_sig = tuple(
                (sid, bridge.sequence) for sid, bridge in sorted(self.bridges.items())
            )
            cached_candidate: _CachedListPage | None = None
            if cacheable:
                entry_cached = self._list_page_cache.get(cache_key)
                if (
                    entry_cached is not None
                    and (time.monotonic() - entry_cached.cached_at) < _LIST_PAGE_CACHE_TTL_S
                    and entry_cached.base_validator[0] == start_epoch
                    and entry_cached.base_validator[1] == bridges_sig
                ):
                    cached_candidate = entry_cached

            def rows_with_cache() -> tuple[SessionPage, frozenset[str], _CachedListPage | None]:
                if cached_candidate is not None:
                    current_base = self._list_base_validator(
                        mutation_epoch=start_epoch, bridges_sig=bridges_sig
                    )
                    if (
                        current_base is not None
                        and current_base == cached_candidate.base_validator
                        and _watched_sessions_sig(self.root, cached_candidate.watched_sessions)
                        == cached_candidate.sessions_sig
                        and _watched_agents_sig(self.root, cached_candidate.watched_agents)
                        == cached_candidate.agents_sig
                    ):
                        return cached_candidate.page, cached_candidate.pins, None

                pre_validator = (
                    self._list_base_validator(mutation_epoch=start_epoch, bridges_sig=bridges_sig)
                    if cacheable
                    else None
                )
                computed, local_pins = rows()
                if not cacheable or pre_validator is None:
                    return computed, local_pins, None
                # Never cache a degraded page so transient store errors retry immediately.
                all_rows = (*computed.rows, *computed.off_page)
                if any(row.get("degraded") for row in all_rows):
                    return computed, local_pins, None
                # Watch all active/running/bridged rows plus up to the first 64 rows
                # on the page so transcript appends or sidecar edits invalidate
                # immediately without waiting out the 1.5 s TTL.
                watched_list: list[str] = []
                seen_ids: set[str] = set()
                agent_list: list[str] = []
                seen_agents: set[str] = set()
                bridge_ids = {sid for sid, _ in bridges_sig}
                for idx, row in enumerate(all_rows):
                    sid = row.get("id")
                    if isinstance(sid, str) and sid and sid not in seen_ids:
                        is_live = (
                            bool(row.get("active"))
                            or bool(row.get("background_work"))
                            or sid in bridge_ids
                        )
                        if is_live or idx < _LIST_PAGE_WATCHED_ROWS_CAP:
                            seen_ids.add(sid)
                            watched_list.append(sid)
                    aid = row.get("agent_id")
                    if isinstance(aid, str) and aid and aid not in seen_agents:
                        seen_agents.add(aid)
                        agent_list.append(aid)
                for sid in bridge_ids:
                    if sid not in seen_ids:
                        seen_ids.add(sid)
                        watched_list.append(sid)
                watched_sessions = tuple(watched_list)
                watched_agents = tuple(agent_list)
                new_entry = _CachedListPage(
                    page=computed,
                    pins=local_pins,
                    cached_at=time.monotonic(),
                    base_validator=pre_validator,
                    watched_sessions=watched_sessions,
                    sessions_sig=_watched_sessions_sig(self.root, watched_sessions),
                    watched_agents=watched_agents,
                    agents_sig=_watched_agents_sig(self.root, watched_agents),
                )
                return computed, local_pins, new_entry

            async def _compute() -> tuple[SessionPage, frozenset[str]]:
                computed, local_pins, new_entry = await run_interactive(
                    self._executors, rows_with_cache
                )
                if cacheable and new_entry is not None and self._list_mutation_epoch == start_epoch:
                    self._list_page_cache[cache_key] = new_entry
                    self._list_page_cache.move_to_end(cache_key)
                    while len(self._list_page_cache) > _LIST_PAGE_CACHE_MAX:
                        self._list_page_cache.popitem(last=False)
                elif cacheable and cached_candidate is not None and new_entry is None:
                    # Refresh LRU position on cache hit without extending TTL.
                    if self._list_page_cache.get(cache_key) is cached_candidate:
                        self._list_page_cache.move_to_end(cache_key)
                return computed, local_pins

            local_task = loop.create_task(_compute())
            self._inflight_lists[list_key] = (start_epoch, loop, local_task)

            def _cleanup(done_task: asyncio.Task[tuple[SessionPage, frozenset[str]]]) -> None:
                current = self._inflight_lists.get(list_key)
                if current is not None and current[2] is done_task:
                    self._inflight_lists.pop(list_key, None)
                if not done_task.cancelled():
                    # Consume any unretrieved exception if every waiter cancelled.
                    done_task.exception()

            local_task.add_done_callback(_cleanup)

        if not include_peers:
            local_page, _local_pins = await asyncio.shield(local_task)
            return _copy_session_page(local_page)

        # IMPORTED HERE, not at module scope: a listing with ``include_peers=False``
        # must never import the network stack or touch any mesh socket.
        from local_operator.server.utils.desktop_mesh import (
            has_any_network,
            remote_session_rows,
        )

        if not has_any_network(self.root):
            local_page, _local_pins = await asyncio.shield(local_task)
            return _copy_session_page(local_page)

        # Run the shared local scan and the peer-cache warm concurrently on
        # separate pools (``interactive`` + ``mesh``): warm/stale listings return
        # immediately while refreshing in the background, and cold listings pay
        # max(local, remote) instead of local + remote without parking
        # ``lop-io-fast`` in blocking relay socket reads.
        (local_page, local_pins), _ = await asyncio.gather(
            asyncio.shield(local_task),
            self._peer_refresher.ensure_warm(),
        )
        # ``cached_only=True`` guarantees this event-loop projection NEVER dials
        # the relay even when a seeded ``started=-inf`` snapshot remains after a
        # failed mesh refresh or ``peer_rows._CACHE`` clears concurrently.
        remote = remote_session_rows(self.root, pins=local_pins, cached_only=True)
        copied = _copy_session_page(local_page)
        if remote:
            copied = SessionPage(
                rows=copied.rows,
                off_page=copied.off_page,
                truncated=copied.truncated,
                next_cursor=copied.next_cursor,
                cursor_missing=copied.cursor_missing,
                counts=copied.counts,
                remote=remote,
            )
            # THE PRECACHE TRIGGER (remote files parity §4): the catalogue poll already
            # holds every remote row; active ones that moved get their media prepared
            # in the background (bounded, one pull per owner, never on this request).
            from local_operator.remote_files import precache

            precache.for_root(self.root).observe(remote)
        return copied

    async def search(
        self,
        query: str,
        limit: int,
        *,
        include_archived: bool = False,
        include_peers: bool = False,
        cancel: threading.Event | None = None,
    ) -> list[dict[str, Any]]:
        """Past conversations matching ``query``, each carrying its pin state.

        Local ``search_store`` runs on the isolated ``search`` executor lane
        (``lop-io-search``) so a search storm cannot starve the ``interactive``
        pool. Identical in-flight local searches for ``(root, query, limit,
        include_archived)`` coalesce into ONE shared task; each waiter awaits it
        shielded and holds a refcount on a cooperative ``threading.Event`` that
        is set only when the last waiter leaves or ``close()`` runs, so one
        disconnecting caller never aborts work another caller still needs.

        ONE ``read_pins`` PER REQUEST in the projection step, and
        ``include_peers`` remote rows merge per caller's own flag.
        """
        loop = asyncio.get_running_loop()
        key = (str(self.root), query, limit, bool(include_archived))
        flight = self._inflight_searches.get(key)
        if flight is None or flight.loop is not loop or flight.task.done():
            flight_cancel = threading.Event()

            def local_search() -> list[SessionMatch]:
                return search_store(
                    self.root,
                    query,
                    limit=limit,
                    include_archived=include_archived,
                    cancel=flight_cancel,
                )

            task = loop.create_task(run_search(self._executors, local_search))
            flight = _SearchFlight(loop=loop, cancel=flight_cancel, task=task)
            self._inflight_searches[key] = flight

            def _cleanup(
                done_task: asyncio.Task[list[SessionMatch]],
                k: tuple[Any, ...] = key,
                fl: _SearchFlight = flight,
            ) -> None:
                if self._inflight_searches.get(k) is fl:
                    self._inflight_searches.pop(k, None)
                if not done_task.cancelled():
                    # Consume exceptions even when every waiter disconnected.
                    done_task.exception()

            task.add_done_callback(_cleanup)

        flight.waiters += 1
        watch_task: asyncio.Task[None] | None = None
        try:
            if cancel is not None and cancel.is_set():
                raise _CallerSearchCancelled
            if cancel is None:
                matches = await asyncio.shield(flight.task)
            else:

                async def _watch_caller() -> None:
                    while not cancel.is_set():
                        await asyncio.sleep(0.05)

                watch_task = loop.create_task(_watch_caller())
                await asyncio.wait(
                    {flight.task, watch_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if flight.task.done():
                    matches = flight.task.result()
                else:
                    raise _CallerSearchCancelled
        except _CallerSearchCancelled:
            return []
        finally:
            if watch_task is not None:
                watch_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watch_task
            flight.waiters -= 1
            if flight.waiters <= 0 and not flight.task.done():
                flight.cancel.set()

        def rows() -> list[dict[str, Any]]:
            # Lazy for ``list``'s reason: the mesh projection drags the network
            # package in, and a search that did not ask for peers must not pay it.
            from local_operator.server.utils.desktop_mesh import remote_session_rows

            pins = set(read_pins(self.root))
            hits = [
                {
                    "id": match.row.id,
                    "name": match.row.name,
                    "mtime": match.row.mtime,
                    "forked": match.row.forked,
                    "rank": match.rank,
                    "body_match": match.body_match,
                    # ALWAYS PRESENT, BOTH VALUES — see `SessionSearchRow.pinned`:
                    # a client synthesising a row from this answer reads an
                    # absent key as "no claim", and a pinned conversation would
                    # then render outside the Pinned section with no way back.
                    "pinned": match.row.id in pins,
                    # Same rule, and on this surface it is the ONLY way the
                    # client learns a hit is archived: the default search does
                    # not return one at all, so every hit of a default search is
                    # `false` and the key exists for the answer that is not.
                    "archived": bool(match.row.archived),
                    # Search never returns a temporary chat, so this is always
                    # ``null``; the key exists so every row shape carries it.
                    "temporary": None,
                    # THE FLAT LOCALITY FIELDS, local values included — the same
                    # six keys the catalogue carries them on, for the same merge
                    # reason: a search hit is the one row a client can SYNTHESISE
                    # the catalogue never sent, and a synthesised row with no
                    # ``locality`` would keep whatever mark the row it replaces had.
                    "locality": "local",
                    "owner_device": "",
                    "owner_device_name": "",
                    "reachable": True,
                    "unreachable_reason": "",
                }
                for match in matches
            ]
            if not include_peers:
                return hits
            # THE PEER HALF, and it is a FILTER rather than a second search: a
            # peer's transcript is not on this disk, so a remote hit can only ever
            # match by name or id (``body_match`` stays False — never a body match
            # this device cannot prove) and is ranked with the same tiers the local
            # half uses: name is rank 0, id is rank 1. Appended AFTER the local
            # hits, so every remote row sorts below every row this device searched.
            needle = query.strip().casefold()
            for row in remote_session_rows(self.root, pins=pins, query=query):
                hits.append(
                    {
                        "id": row["id"],
                        "name": row["name"],
                        "mtime": row["mtime"],
                        "rank": 0 if needle and needle in str(row["name"]).casefold() else 1,
                        "body_match": False,
                        "pinned": bool(row.get("pinned")),
                        "archived": bool(row.get("archived")),
                        "temporary": None,
                        "locality": "remote",
                        "owner_device": row.get("owner_device") or "",
                        "owner_device_name": row.get("owner_device_name") or "",
                        "reachable": bool(row.get("reachable")),
                        "unreachable_reason": row.get("unreachable_reason") or "",
                    }
                )
            return hits

        return await run_interactive(self._executors, rows)

    def _take_handout(self, session_id: str) -> None:
        """Enter this session's eviction-protected window. Call under the pool lock."""
        self._handouts[session_id] = self._handouts.get(session_id, 0) + 1

    def _end_handout(self, session_id: str) -> None:
        """Leave it. Safe to call unconditionally, including after a failed lock."""
        remaining = self._handouts.get(session_id, 1) - 1
        if remaining > 0:
            self._handouts[session_id] = remaining
        else:
            self._handouts.pop(session_id, None)

    def _evictable(self, bridge: DesktopSessionBridge, *, own_handout: int = 0) -> bool:
        """Whether eviction may take ``bridge`` — asked with the pool lock held.

        ``users == 0`` alone is not enough once the slow halves run outside the
        lock: a bridge that has been resolved and not yet acquired also has
        ``users == 0``, and evicting it hands the next request for that session a
        SECOND bridge, since the pool no longer holds the first one. The handout
        count is that window, and asking here keeps the reservation explicit
        instead of leaving it implied by lock ownership. An admission replacing
        its own obsolete binding may discount only its own handout.

        A DWELLING BRIDGE IS NOT EVICTABLE, and without that term the dwell leaks
        in the shape ``_handouts`` exists to prevent: such a bridge has
        ``users == 0``, so ``BRIDGE_COUNT`` pressure could delete it from the pool
        while the dwell still holds a facade, a presence assertion and a runtime
        that nothing can reach. See ``_evict_one`` -- a dwelling bridge is still
        the LAST resort when the pool is genuinely full, but it is taken
        deliberately, and taking it ends its dwell rather than leaking it.
        """
        return (
            bridge.users == 0
            and not bridge.dwelling
            and not bridge.is_resident
            and self._handouts.get(bridge.session_id, 0) == own_handout
        )

    def _evict_one(self) -> DesktopSessionBridge | None:
        """The bridge to drop for pool room, or ``None``. Caller holds the lock.

        TWO TIERS, and the order is the point. An ordinary idle bridge
        (``users == 0``, no handout, not dwelling) has nothing to lose. A
        DWELLING bridge is the LAST RESORT -- it is holding a runtime for a
        viewer that may be reconnecting this very second -- so it is taken only
        when nothing else is available, and taking it ENDS its dwell: the caller
        closes it, so its viewer gets one honest gap on reconnect instead of
        being refused the open outright.

        WHY THE SECOND TIER IS NOT OPTIONAL ONCE THE DWELL LANDS: before it,
        ``users == 0`` implied evictable, so a pool at the cap always had a
        victim unless ``BRIDGE_COUNT`` sessions were streaming at once. A
        dwelling bridge can now be unevictable AND idle for ``RECONNECT_DWELL_S``,
        which makes the refusal arm reachable in a state that used to be
        impossible -- the buyer of a 20 s reconnect window would become a new way
        to fail to open a conversation. This trades that refusal for one gap on a
        viewer that had already lost its transport.

        NOT THE FIX FOR THE REPORTED DEFECT, and it must not be read as one:
        measured pool occupancy is 25 of 64 at its worst and every daemon restart
        resets the pool. This closes a pre-existing leak (the plain ``del`` never
        closed the victim) and keeps this change from adding a refusal.
        """
        idle = [b for b in self.bridges.values() if self._evictable(b)]
        if not idle:
            idle = [
                b for b in self.bridges.values() if b.dwelling and not b.users and not b.is_resident
            ]
        if not idle:
            return None
        victim = min(idle, key=lambda b: b.touched)
        del self.bridges[victim.session_id]
        self._warm_facades.pop(victim.session_id, None)
        self._warm_priorities.pop(victim.session_id, None)
        self._warm_focus_at.pop(victim.session_id, None)
        return victim

    def _retire_bridge(self, victim: DesktopSessionBridge) -> None:
        """Close an evicted bridge in a tracked task. Never raises, never waits."""
        session_id = victim.session_id
        previous = self._retiring_bridges.get(session_id)

        async def close() -> None:
            if previous is not None:
                await asyncio.wait({previous})
            try:
                await victim.close()
            except (ConnectionError, RuntimeError):
                pass  # the owner went first; there is nothing left to detach
            except Exception:  # noqa: BLE001 — nobody awaits this for its result
                logger.warning("evicted bridge for %s did not close", session_id, exc_info=True)

        task = asyncio.create_task(close(), name=f"retire-bridge:{session_id}")
        self._retiring_bridges[session_id] = task

        def settled(done: asyncio.Task[None]) -> None:
            if self._retiring_bridges.get(session_id) is done:
                del self._retiring_bridges[session_id]

        task.add_done_callback(settled)

    async def _bound_retiring(self) -> None:
        """Wait until at most ``RETIRING_BRIDGE_MAX`` evicted bridges are closing."""
        while True:
            closing = [task for task in self._retiring_bridges.values() if not task.done()]
            if len(closing) <= RETIRING_BRIDGE_MAX:
                return
            # ``wait`` leaves the closes running if this caller is cancelled.
            await asyncio.wait(closing, return_when=asyncio.FIRST_COMPLETED)

    async def _await_retired(self, session_id: str) -> None:
        """Wait until no evicted bridge of ``session_id`` is still closing."""
        while (task := self._retiring_bridges.get(session_id)) is not None:
            # ``wait``, not ``await task``: a caller that gives up must not cancel
            # the close, which is owed whoever asked.
            await asyncio.wait({task})
            if self._retiring_bridges.get(session_id) is task:
                # Settled, with its done callback still queued behind this resume.
                del self._retiring_bridges[session_id]

    def _make_room(self) -> DesktopSessionBridge | None:
        """Free one bridge slot, returning the bridge it dropped for the CALLER to close.

        Caller holds the pool lock. ``_evictable`` is what makes "idle" safe to
        take (the handout window); a pool full of pinned bridges refuses with the
        ValueError its two callers already render as a refusal — the same answer
        whether the incoming bridge is an ordinary session or a draft's.

        IT RETURNS THE VICTIM RATHER THAN CLOSING IT. ``close()`` awaits the
        bridge's own lock and the owner connection's teardown, and this runs with
        the POOL lock held, so closing here would hold every other session's open
        behind one teardown — the multi-second open ``forget``'s own docstring
        exists to prevent. Both callers are arms of ``session()``, and that
        method's ``finally`` -- outside the lock -- is what closes it, on the
        success path and on a failure path alike.

        THE CHOICE IS ``_evict_one``'s, two tiers and all: an ordinary idle bridge
        first, a DWELLING bridge only as the last resort, and a dwelling victim's
        dwell ends with it. Main's version of this method made the choice inline
        and dropped the victim with a bare ``del`` that never closed it -- the
        pre-existing leak the design's §12 closes -- and with TWO callers now that
        leak would have had two doors, which is why the choice and the drop live
        in one place rather than two.
        """
        if len(self.bridges) < BRIDGE_COUNT:
            return None
        victim = self._evict_one()
        if victim is None:
            raise ValueError("Too many active desktop sessions")
        return victim

    def _locate(self, session_id: str) -> _LocatedSession | None:
        """This session's local opening directory, or None to consult the mesh.

        The marker element is provenance, not decoration: it is what
        lets the caller ask
        :func:`_cwd_is_unconfirmed` whether the directory is a
        durable claim a failed move could have written (the marker),
        or the checkpoint fallback for a pre-checkpoint transcript,
        which has no marker to doubt.

        A LOCAL ID NEVER DIALS: the
        directory is checked first, and that is the order the
        session's own durability asks for (a conversation moved home
        has a directory HERE, and the peer cache can still hold a
        listing for it for one TTL). ``remote_row_for`` is
        cache-first, so a fresh row the sidebar's poll already read is a
        tuple scan. Expiry or a miss pays ONE bounded projection read —
        which is the read the route in front of this method used to
        make on EVERY snapshot call, including the local ones. On a
        machine in no network it answers ``None`` without opening a
        socket, so an unknown id still costs one ``is_dir`` and still
        answers the shared 404.
        """
        path = self.root / "sessions" / session_id
        if path.is_dir() and _door_may_open(path):
            # Through the TOLERANT reader, not ``json.loads``: a marker this
            # code cannot parse (a hand edit, an interrupted write, a
            # directory where the document should be) is a document with no
            # cwd, and a session whose marker has no readable cwd still opens
            # here — on the checkpoint fallback below — instead of failing the
            # open with a 409/404 raised out of a parse error. Round 1 of
            # #1110 wrote the coverage for a malformed marker and found the
            # strict read behind it (R3).
            stored = read_desktop_marker(path)
            if not (path / DESKTOP_MARKER_NAME).exists() and session_activity(path) is None:
                # M1's SECOND LEG (round-1 review): a directory with NO
                # marker document at all, no transcript and no mail
                # spool must not open as a session. That is what a
                # draft's engage leaves behind (residue measured as
                # ``.execution-lease`` + ``.session.pid``, or the empty
                # directory a drained runtime leaves), and before this
                # check the checkpoint fallback below answered such a
                # directory with a phantom bridge on ``root.parent`` —
                # 200s on every door for an id no create can ever make
                # a session again (measured: ``probe_residue_locate``).
                #
                # EXISTENCE OF THE MARKER PATH, not readability: a
                # marker that is present but unreadable — garbage, an
                # interrupted write, a directory where the document
                # should be — keeps its own contract (the tolerant
                # reader answers it on the fallback below, review
                # round 1 of #1110), so only the document's total
                # ABSENCE is evidence of nothing.
                raise KeyError("Unknown session")
            marker_cwd = (stored or {}).get("cwd")
            if isinstance(marker_cwd, str) and marker_cwd:
                return _LocatedSession(marker_cwd, marker_cwd)
            # The cold facade restores cwd from the durable canonical
            # checkpoint. This fallback is only used by pre-checkpoint
            # transcripts, whose historical launch directory is unknown.
            from local_operator.session.frontend_state import (
                FRONTEND_CHECKPOINT_CUSTOM_TYPE,
            )

            # A ONE-ROW read, not a ``Transcript(path)``: constructing the
            # transcript JSON-decodes the whole journal (2059.5 ms on the
            # operator's 261 MB conversation — the A/B table in
            # ``docs/evidence/session-load-central-cache``), and this branch
            # runs on every bridge creation for a session that carries no
            # ``desktop.json`` marker. The reader answers from the tail
            # backward and never creates the directory.
            #
            # ABSENCE FIRST. For a journal with NO checkpoint row that
            # backward walk has no row to stop on and parses the whole file
            # (measured 290 ms cProfile-cum on a 32k-row journal, on every
            # fresh process's first open, cache hit or not).
            # ``_checkpoint_proven_absent`` answers from ``tail_anchor``'s
            # absence record — written by core-start prewarm, never here — and
            # re-validates it against the journal on disk (inode, boundary-row
            # digest, needle scan of every byte appended since, and the
            # same-size rewrite guard). When it says absent the walk would have
            # answered ``None`` too; anything unproven — no sidecar, a stale
            # one, a compressed journal — falls through to the walk unchanged.
            #
            # NO SIDECAR, SAME PROOF (L10). Before prewarm has written that
            # record, ``custom_type_proven_absent`` makes it on the spot: a
            # streaming scan of the plain journal for both spellings of the
            # type (~3 ms warm for 8 MB, against 81-90 ms of walk). It writes
            # nothing — publishing the sidecar stays prewarm's job — and any
            # spelling it meets, an archive, or a journal past its cap leaves
            # the walk as the answer.
            checkpoint = (
                None
                if _checkpoint_proven_absent(path)
                or custom_type_proven_absent(path, FRONTEND_CHECKPOINT_CUSTOM_TYPE)
                else read_latest_custom(path, FRONTEND_CHECKPOINT_CUSTOM_TYPE)
            )
            return _LocatedSession(
                str((checkpoint or {}).get("state", {}).get("cwd") or self.root.parent),
                None,
            )
        return None

    def _locate_peer(self, session_id: str) -> _LocatedSession:
        """Only after ruling out a local directory, resolve the id on the mesh."""
        from local_operator.session.remote_open import (
            PeerSessionUnresolved,
            remote_row_and_silence,
        )

        row, silent = remote_row_and_silence(session_id, self.root)
        if row is None:
            # A MISS IS ONLY "UNKNOWN" WHEN SOMEBODY ANSWERED.
            # ``remote_row_and_silence`` ends in a genuine read
            # (``ttl_s=0``) precisely so a just-created peer id
            # resolves; that SAME read also reports the devices
            # that did NOT reply, and this is the one place that
            # fact is turned into an answer for a route. ONE READ,
            # BOTH HALVES: the pair comes back from a single call,
            # so no second dial can be paid and no silence older
            # than the read that missed can be reported (agent
            # review round 1, R-1 — the two-call shape re-dialled
            # whenever the listing spent its own documented budget
            # and threw away the rows that read had fetched).
            #
            # WHY IT MATTERS HERE AND NOT ONLY IN THE ROUTE: the
            # shared 404 is what the renderer turns into
            # "missing" — "This conversation is no longer on this
            # machine", composer refused. That is a deletion claim
            # this device cannot support while a peer is silent,
            # so the two cases must not arrive as one KeyError
            # (mesh-wire-honesty.md §S2).
            if silent:
                raise PeerSessionUnresolved(session_id, silent)
            raise KeyError("Unknown session")
        if not row.reachable:
            # REFUSED BEFORE ANYTHING IS BUILT, and with the SAME
            # sentence the TUI refuses the same state with (the
            # composer lives in ``remote_open``): a viewer built for
            # an unreachable peer can never bind, so the honest
            # answer is the one that names the device, the reason and
            # the diagnosing command. The route maps it to the same
            # 409 ``session_is_remote`` this id answered before the
            # open path existed.
            raise PeerSessionUnreachable(session_id, row)
        # cwd="" and NOT a local path: a directory on this machine
        # means nothing on the peer, and an empty cwd is what lets the
        # peer default to its own (``RemoteOwner.engage`` forwards
        # nothing when the caller supplied nothing).
        return _LocatedSession("", None, row)

    def _locate_fast(self, session_id: str) -> _LocatedSession | None:
        """Answer a marker-present local lookup synchronously, or ``None``.

        ``None`` means \"use the off-loop single-flight lookup\" (markerless,
        oversize marker, refused door, checkpoint fallback, peer, or a write
        witnessed since the memo was filled).

        WHY. On a cold open after a serve move the ``locate`` flight is one
        thread-pool hop (two on the bridge-building path: lookup + cwd
        confirmation) whose own work is sub-millisecond marker/stat reads. Under
        the CPU+GIL pressure a fresh serve process has while its boot prewarms
        are running, every one of those hops pays the loop's scheduling delay —
        measured live as ``locate_ms`` 226-506 on a first open while the same
        lookup alone runs in 0.6 ms. The marker-present path is two small local
        reads (directory stat + ``desktop.json``) plus the origin predicate, so
        answering it here removes the hop entirely; markerless sessions (whose
        lookup may walk the journal for a checkpoint) and the peer fallback keep
        the off-loop flight unchanged.

        The memo is keyed by the directory + marker stat signature, so a move,
        an external delete or a hand edit of the marker misses and re-resolves
        through the flight (which is also what applies the refusal ladder).
        """
        path = self.root / "sessions" / session_id
        dir_sig = _stat_sig(path)
        if dir_sig is None:
            return None
        marker = path / DESKTOP_MARKER_NAME
        marker_sig = _stat_sig(marker)
        if marker_sig is None or marker_sig[3] > _LOCATE_FAST_MARKER_MAX_BYTES:
            return None
        # Ask the door BEFORE the memo: the origin predicate is one small
        # sidecar read, and a refusal must never be served from a cached entry.
        if not _door_may_open(path):
            return None
        # The origin sidecar is part of the witness because origin backfills
        # preserve the directory mtime by design (``mark_session_origin``).
        witness = (dir_sig, marker_sig, _stat_sig(path / _resume_mod.ORIGIN_NAME))
        cached = self._locate_cache.get(session_id)
        if cached is not None and cached[0] == witness:
            return cached[1]
        stored = read_desktop_marker(path)
        cwd = stored.get("cwd") if isinstance(stored, dict) else None
        if not isinstance(cwd, str) or not cwd:
            # Checkpoint fallback: may read the journal, keep it off the loop.
            return None
        located = _LocatedSession(cwd, cwd)
        self._locate_cache[session_id] = (witness, located)
        return located

    def _locate_flight(
        self, session_id: str, locate: Callable[[], _LocatedSession | None]
    ) -> asyncio.Task[_LocatedSession]:
        """The cold LOOKUP for ``session_id``, shared by every concurrent caller.

        Call under the pool lock, so two callers cannot both decide they are the
        leader. IT MUST STAY AWAIT-FREE AND NON-BLOCKING: the caller holds the
        pool-wide lock across this call, so an ``await`` or a blocking syscall
        added here would hold every other session's open behind one session's
        cold lookup — the defect this method exists to remove, reintroduced one
        level down. ``locate`` is the caller's own closure (it is defined beside
        the path it resolves), and the task is created on the RUNNING loop — an
        entry whose loop is not this one is treated as absent rather than
        awaited, see ``_locate_flights``.
        """
        loop = asyncio.get_running_loop()
        entry = self._locate_flights.get(session_id)
        if entry is not None and entry[0] is loop:
            return entry[1]

        async def resolve() -> _LocatedSession:
            # Markerless sessions can require a whole journal walk. Keep it off
            # the loop and off the shared snapshot pool (another session's page
            # build must never queue a cold lookup behind seconds of parse);
            # the open-metadata lane is for this read, and a peer lookup goes
            # to ``to_thread`` because it can block on the network.
            local = await run_open_meta(self._executors, locate)
            if local is not None:
                return local
            return await asyncio.to_thread(self._locate_peer, session_id)

        task = asyncio.create_task(resolve())
        self._locate_flights[session_id] = (loop, task)

        def forget(settled: asyncio.Task[_LocatedSession]) -> None:
            # Identity-checked: a later caller may already have replaced this
            # entry on a fresh loop, and dropping THAT one would lose its flight.
            current = self._locate_flights.get(session_id)
            if current is not None and current[1] is settled:
                del self._locate_flights[session_id]

        task.add_done_callback(forget)
        return task

    async def announce_admission(self, session_id: str, *, request_id: str, mode: str) -> bool:
        """Tell an ALREADY-ATTACHED viewer THIS HOST took a submit, before engaging.

        WHY THIS IS NOT A ROUTE THAT PUBLISHES FOR ITSELF. The honest place to
        acknowledge a submit is immediately after the receipt claims it and
        before anything is engaged — which is where this frame was first
        published. Measured on a cold session, that is ~1.0 s late, and the
        second is not the engage: it is ``DesktopSessionBridge.acquire`` waiting
        on the bind lock while a SPECULATIVE WARM from the visible ``/watch``
        lease holds it, yielding only after ``_BACKGROUND_YIELD_BUDGET_S``
        (``session/attached.py``). The user's own view is already mounted in
        exactly that case — the lease is what armed the warm — so the one person
        who most needs to be told something waits the full second for it. A
        frame that answers "did anything hear me" must not queue behind a spawn
        it does not depend on.

        SO IT TAKES NO REFERENCE AT ALL. It resolves the RESIDENT bridge under
        the pool lock and publishes on it, which is the whole mechanism:

        * No acquire, so no bind lock and nothing to wait for behind a warm.
        * No build, no lookup, no ``attach_existing``, and therefore NO SPAWN —
          a session with no runtime stays without one, which is the same
          property ``server/utils/desktop_feed.py`` is built around.
        * ``False`` when there is no resident bridge, and that is not a failure
          to report: a bridge exists exactly while something holds one (a
          route, or the ``/events`` subscription a renderer reads), so "no
          bridge" means there is no reader to tell. The caller's own request
          proceeds exactly as it would have.

        The pool lock is held only for the lookup, never across the publish:
        ``publish`` is synchronous and takes the bridge's own state, so holding
        pool state here would be the same defect ``session`` documents.
        """
        bridge = await self._resident_bridge(session_id)
        if bridge is None:
            return False
        # A LATCHED DAEMON ANNOUNCES NOTHING. The refusal itself is the DOOR's
        # (``assert_admitting`` below, which ``session`` raises), and this is the
        # same fact read rather than swallowed: a frame saying "taken" followed
        # by a 503 saying "leaving" is the one contradiction an acknowledgement
        # must never produce. Read BEFORE the publish, and only ever a decline —
        # the caller's request still reaches the door and is refused there.
        #
        # THE OUTCOME FRAME BELOW IS DELIBERATELY NOT GATED ON THIS: a daemon
        # that latches AFTER the acknowledgement is the very case the viewer
        # needs resolved, and suppressing that outcome would leave the
        # acknowledgement hanging on exactly the refusal it exists for.
        if self.retiring_probe():
            return False
        return bridge.publish_once(
            ADMISSION_ACCEPTED_FRAME,
            {"request_id": request_id, "mode": mode},
            dedupe_key=f"accepted:{request_id}",
        )

    def cached_root_key(self) -> tuple[Path, str]:
        """Return cached ``(canonical_root, root_key)`` avoiding repeat resolve+SHA256."""
        cached = self._canonical_root_key
        if cached is not None:
            return cached
        from local_operator.computer_use import session_registry

        canonical = self.root.resolve()
        key = session_registry.root_key(canonical)
        self._canonical_root_key = (canonical, key)
        return self._canonical_root_key

    async def announce_computer_worker_steered(
        self,
        session_id: str,
        *,
        worker_id: str,
        generation: int,
        request_id: str,
    ) -> bool:
        """Emit live SSE notification when an active ComputerUseWorker is steered."""
        bridge = await self._resident_bridge(session_id)
        if bridge is None:
            return False
        bridge.publish(
            "computer_worker_steered",
            {
                "type": "computer_worker_steered",
                "worker_id": worker_id,
                "generation": generation,
                "request_id": request_id,
            },
            replay=False,
        )
        return True

    async def announce_computer_worker_escalation(
        self,
        session_id: str,
        *,
        escalation_id: str,
        worker_id: str,
        generation: int,
        question: str,
        context_summary: str = "",
        current_app_id: str | None = None,
    ) -> bool:
        """Emit live SSE notification when a ComputerUseWorker escalates to the executive."""
        bridge = await self._resident_bridge(session_id)
        if bridge is None:
            return False
        bridge.publish(
            "computer_worker_escalation",
            {
                "type": "computer_worker_escalation",
                "escalation_id": escalation_id,
                "worker_id": worker_id,
                "session_id": session_id,
                "generation": generation,
                "question": question,
                "context_summary": context_summary,
                "current_app_id": current_app_id,
            },
            replay=False,
        )
        return True

    async def announce_computer_worker_escalation_resolved(
        self,
        session_id: str,
        *,
        escalation_id: str,
        worker_id: str,
        generation: int,
        status: str,
    ) -> bool:
        """Emit live SSE notification when a pending ComputerUseWorker escalation resolves."""
        bridge = await self._resident_bridge(session_id)
        if bridge is None:
            return False
        bridge.publish(
            "computer_worker_escalation_resolved",
            {
                "type": "computer_worker_escalation_resolved",
                "escalation_id": escalation_id,
                "worker_id": worker_id,
                "session_id": session_id,
                "generation": generation,
                "status": status,
            },
            replay=False,
        )
        return True

    def _schedule_computer_escalation_announce(self, payload: dict[str, Any]) -> None:
        """Forward live escalation lifecycle events through ``announce_computer_worker_*``."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        sid = str(payload.get("session_id") or "")
        eid = str(payload.get("escalation_id") or "")
        wid = str(payload.get("worker_id") or "")
        gen = int(payload.get("generation") or 0)
        if not sid or not eid or not wid:
            return
        ev_type = payload.get("type")
        if ev_type == "computer_worker_escalation":
            coro = self.announce_computer_worker_escalation(
                sid,
                escalation_id=eid,
                worker_id=wid,
                generation=gen,
                question=str(payload.get("question") or ""),
                context_summary=str(payload.get("context_summary") or ""),
                current_app_id=(
                    str(payload["current_app_id"])
                    if payload.get("current_app_id") is not None
                    else None
                ),
            )
        elif ev_type == "computer_worker_escalation_resolved":
            coro = self.announce_computer_worker_escalation_resolved(
                sid,
                escalation_id=eid,
                worker_id=wid,
                generation=gen,
                status=str(payload.get("status") or "answered"),
            )
        else:
            return
        task = loop.create_task(coro)
        bg = getattr(self, "_escalation_announce_tasks", None)
        if bg is None:
            bg = set()
            self._escalation_announce_tasks = bg
        bg.add(task)
        task.add_done_callback(bg.discard)

    async def announce_admission_failure(
        self, session_id: str, *, request_id: str, mode: str, detail: str
    ) -> bool:
        """Resolve an acknowledgement this host already made, on the same stream.

        THE OTHER HALF OF :meth:`announce_admission`, and the half whose absence
        was a defect rather than a missing nicety: the acknowledgement is
        published BEFORE the door, so every refusal that can follow it — a
        runtime that cannot be reached, an owner that leaves mid-admission, a
        daemon that latches — happens with an ``admission.accepted`` already on
        the viewer's stream. Without this frame the viewer holds a promise that
        never resolves, and a SECOND viewer of the same session inherits it from
        the replay. Published through the same reference-free path, so it works
        in the state the acknowledge failed in (the door is exactly what is
        broken) and cannot start anything.

        ``detail`` is the VETTED sentence (``_admission_failure_detail``),
        never a transport's own text — this crosses to a renderer.

        Its dedupe key is per-purpose, so publishing the outcome never consumes
        the acknowledgement's key and vice versa.
        """
        bridge = await self._resident_bridge(session_id)
        if bridge is None:
            return False
        return bridge.publish_once(
            ADMISSION_FAILED_FRAME,
            {
                "request_id": request_id,
                "mode": mode,
                "status": FAILED_ADMISSION_STATUS,
                "detail": detail,
            },
            dedupe_key=f"failed:{request_id}",
        )

    def _idle_event(self) -> asyncio.Event:
        loop = asyncio.get_running_loop()
        held = self._interactive_idle
        if held is None or held[0] is not loop:
            event = asyncio.Event()
            if self._interactive_opens == 0:
                event.set()
            held = self._interactive_idle = (loop, event)
        return held[1]

    def hold_interactive_open(self) -> Callable[[], None]:
        """Mark one interactive ``/events`` open in flight; returns its idempotent release.

        WHY (interactive-first admission, 2026-11-25). A sidebar click waited on
        a DIFFERENT session's cold build. Trace on v0.113.1 (12 real opens,
        median 643 ms, 6/12 under 500, max 2889): the worst opens overlapped a
        background ``GET .../history?limit=100`` of a non-resident 218 MB / 11 MB
        roster session -- the renderer's held-send sweep at app mount, most
        likely -- whose cold build (roster ``json.load`` on the loop, then
        ``install_prepare``'s GIL-holding copy in a thread) took 1.2-1.5 s. A
        thread does not help: the build holds the GIL, so the click's loop work
        stretches by the build's share. The paint hold
        (``transcript_index.hold_paint``) only makes index SCANS give way; a
        whole cold build started by another route did not.

        THE RULE. While any hold taken here is live, a ``read=True`` acquire that
        is not itself an ``/events`` open and whose bridge has no facade yet --
        i.e. one that would cold-build -- waits (at most
        :data:`INTERACTIVE_ADMISSION_WAIT_S`) before it builds. A resident read
        is a dict lookup plus a page and is never delayed, an ``/events`` open
        never waits on another, and writes are never delayed (a user action must
        not queue behind a paint).

        The caller (the ``/events`` route) takes this at entry and releases it
        once the snapshot frame is written, and on every other exit (refusal,
        error, disconnect, a body never iterated); the release is idempotent so
        each exit may call it, and the bounded wait caps the cost of a leak.
        """
        self._interactive_opens += 1
        self._idle_event().clear()
        released = False

        def release() -> None:
            nonlocal released
            if released:
                return
            released = True
            self._interactive_opens = max(0, self._interactive_opens - 1)
            held = self._interactive_idle
            if self._interactive_opens == 0 and held is not None:
                held[1].set()

        return release

    async def _yield_to_interactive_opens(self, session_id: str) -> None:
        """Wait (bounded) for in-flight ``/events`` opens before a cold background build.

        See :meth:`hold_interactive_open`. Asked before the pool lock, so a held
        reader holds nothing anyone else needs. "Resident" means a bridge whose
        facade is built (``remote``): a pooled bridge that detached at
        ``users == 0`` rebuilds its facade on the next acquire, which is exactly
        the cold cost this rule defers.
        """
        if self._interactive_opens <= 0:
            return
        bridge = self.bridges.get(session_id)
        if bridge is not None and bridge.remote is not None:
            return
        started = time.monotonic()
        opens = self._interactive_opens
        timed_out = False
        try:
            await asyncio.wait_for(self._idle_event().wait(), INTERACTIVE_ADMISSION_WAIT_S)
        except TimeoutError:
            timed_out = True  # proceed regardless: delay, never starve
        if open_trace.enabled():
            open_trace.mark(
                "a.admission.held",
                (time.monotonic() - started) * 1000,
                session=session_id,
                opens=opens,
                timed_out=timed_out,
            )

    async def _resident_bridge(self, session_id: str) -> DesktopSessionBridge | None:
        """The bridge this session ALREADY has, or ``None`` — never a new one.

        The shared half of the two announcements above, and the reason both can
        be called from a request that has not acquired anything: the pool lock
        is held for the lookup alone (a dict read), so no caller waits on another
        session's open and nothing is built, bound or spawned. A bridge exists
        exactly while something holds one — a route or the ``/events``
        subscription a renderer reads — so ``None`` means there is no reader, not
        that the session is unknown.
        """
        async with self.lock:
            return self.bridges.get(session_id)

    def note_viewed(self, session_id: str) -> None:
        """Record that a viewer opened ``session_id``'s stream (last viewed).

        Loop-only, no lock and no await: the map is a small bounded recency
        list read by ``_note_facade_detached`` after a view ends. Loop-only
        mutation never crosses an await, so no lock is needed.
        """
        if self._closed:
            return
        self._recent_views[session_id] = time.monotonic()
        self._recent_views.move_to_end(session_id)
        while len(self._recent_views) > 64:
            self._recent_views.popitem(last=False)

    def note_view_open(self, session_id: str) -> None:
        """Record ``session_id`` as the conversation the UI has OPEN.

        Distinct from :meth:`note_viewed`, which is also stamped when a stream
        ENDS (the after-detach warm window needs that): a stream ending names a
        session the user has already moved away from, and treating that as the
        view is how a warm pass came to read ``reason=last-viewed`` for a
        session that was not the one on screen while another was open. Only an
        actual ``/events`` open reaches this, so this id is what the warm queue
        follows: warmed ahead of the sidebar list and never evicted by a list
        pass. Loop-only, no lock and no await.
        """
        if self._closed or not SESSION_ID.fullmatch(session_id):
            return
        self._viewed_session = session_id

    def note_facade_cold_open(self, session_id: str) -> None:
        """Record that a click on ``session_id`` paid the cold facade build.

        Bounded focus marker consumed by :meth:`_note_facade_detached` when the
        viewer's bridge goes idle: the next switch back to a session the user
        just clicked must be warm even when the sidebar head ranking never
        carried it. Nothing is built while the viewer still holds the bridge.
        Loop-only, no lock and no await.
        """
        if self._closed or not SESSION_ID.fullmatch(session_id):
            return
        self._cold_open_focus[session_id] = time.monotonic()
        self._cold_open_focus.move_to_end(session_id)
        while len(self._cold_open_focus) > WARM_FACADE_CANDIDATE_LIMIT:
            self._cold_open_focus.popitem(last=False)

    def _forget_prewarm_state(self, session_id: str) -> None:
        """Drop every prewarm decision recorded for a forgotten session."""
        self._warm_facades.pop(session_id, None)
        self._locate_cache.pop(session_id, None)
        self._warm_priorities.pop(session_id, None)
        self._warm_focus_at.pop(session_id, None)
        self._recent_views.pop(session_id, None)
        self._cold_open_focus.pop(session_id, None)
        self._warm_evicted_at.pop(session_id, None)
        if self._viewed_session == session_id:
            self._viewed_session = None
        self._prewarm_reasons.pop(session_id, None)
        self._prewarm_focus_ids.discard(session_id)
        self._prewarm_candidates = [sid for sid in self._prewarm_candidates if sid != session_id]

    def note_listed_sessions(self, session_ids: Sequence[str], *, complete: bool = True) -> None:
        """Remember the sidebar head's local ids for a later prewarm.

        Called by the list route when no desktop feed is attached yet (a bare
        API/CLI read, or the app's list arriving before its feed): a read must
        not start heavy background work or its cold-cache writes for a surface
        nobody has opened. :meth:`activate_listed_facade_prewarm` consumes the
        remembered ids the moment a desktop feed subscribes — whichever of the
        list or the feed arrives first, the head is warmed once both exist.

        ``complete`` is False for a PARTIAL page (``limit`` below the bounded
        head size, e.g. the ``?limit=1`` daemon attach probe): a partial page
        is only a prefix, so it may fill an empty/smaller partial remembered
        head but never replaces a larger or complete one.
        """
        if self._closed:
            return
        clean: list[str] = []
        seen: set[str] = set()
        for raw in session_ids:
            if not isinstance(raw, str) or raw in seen or not SESSION_ID.fullmatch(raw):
                continue
            seen.add(raw)
            clean.append(raw)
            if len(clean) >= WARM_FACADE_CANDIDATE_LIMIT:
                break
        if complete:
            self._listed_ids = tuple(clean)
            self._listed_ids_complete = True
        elif len(clean) > len(self._listed_ids) and (
            not self._listed_ids or not self._listed_ids_complete
        ):
            # A partial page only fills an empty/short partial remembered head
            # and never replaces a complete one; it stays marked partial.
            self._listed_ids = tuple(clean)
            self._listed_ids_complete = False

    def prewarm_handoff_ids(self) -> tuple[str, ...]:
        """The pool's hot set in priority order, for the image replacing this one.

        Read-only, and callable OFF the loop (the loop watchdog's
        ``emergency_restart`` runs it from its own thread): every container is
        snapshotted with C-level copies before it is read, so a concurrent
        loop-thread mutation cannot raise "changed size during iteration". A
        serve move (``server/reload``) execs a new image sharing this pid and
        nothing else in memory, so the arriving image's boot prewarm only has
        the store-derived sidebar head (pinned rows first), which cannot know
        which conversations this image kept warm or the user was just on. This
        carries that order across, bounded to the warm LRU's capacity
        (``PREWARM_HANDOFF_LIMIT``): a handoff bigger than the pool can keep
        warm would evict its own head.

        ORDER IS BY WHAT THE ARRIVING IMAGE'S FIRST OPEN WILL BE, not by where
        the pool happened to keep the id. Measured after every serve move: the
        desktop re-attaches within ~1 s of the new record and immediately
        reopens the conversation that was on screen (~2 s after the record
        published), and that open paid the full cold facade because the
        handoff had filled all eight slots with idle warm entries and dropped
        the on-screen session entirely. A viewer holds its bridge for the
        whole stream (``users > 0``), so the on-screen session is NEVER in the
        idle warm LRU (whose entries must have ``users == 0``); it only
        reached the handoff through the recent-views tail, which the 8-id
        budget cut off whenever the LRU was full.

        1. On-screen conversations — bridges with a live viewer (``users >
           0``), most recently viewed first.
        2. Recently viewed sessions (``note_viewed``), most recent first — the
           navigation history the user actually just walked.
        3. Cold-click focus (a session that just paid a cold build).
        4. Idle warm facades, focus-protected first then most-recently-touched.
        5. Queued focus candidates, the rest of the queue, and the remembered
           sidebar head.
        """
        ordered: list[str] = []
        seen: set[str] = set()

        def add(raw: Any) -> None:
            if len(ordered) >= PREWARM_HANDOFF_LIMIT:
                return
            if not isinstance(raw, str) or raw in seen or not SESSION_ID.fullmatch(raw):
                return
            seen.add(raw)
            ordered.append(raw)

        try:
            warm_facades = self._warm_facades.copy()
            warm_priorities = self._warm_priorities.copy()
            bridges = self.bridges.copy()
            candidates = self._prewarm_candidates[:]
            focus_ids = self._prewarm_focus_ids.copy()
            recent_views = self._recent_views.copy()
            cold_open_focus = self._cold_open_focus.copy()
            listed_ids = self._listed_ids
            viewed_session = self._viewed_session
        except RuntimeError:
            # Caught only on an impossible CPython copy race; an empty handoff
            # is better than a failed move (the caller's fallback still warms).
            return ()

        # 1. ON-SCREEN: a bridge a viewer holds right now. The arriving image
        #    is asked to reopen exactly these the moment the desktop re-attaches
        #    (the exec cut the stream), and they are excluded from the warm LRU
        #    (``users == 0`` is required there), so they must lead the handoff.
        held = [
            sid
            for sid, bridge in bridges.items()
            if isinstance(sid, str)
            and SESSION_ID.fullmatch(sid)
            and bridge.users > 0
            and not bridge._closing
        ]
        # The conversation the UI last opened leads even when another session's
        # stream ended later (which `_recent_views` records as the newest view).
        add(viewed_session)
        held_set = set(held)
        for sid in reversed(recent_views):
            if sid in held_set:
                add(sid)
        for sid in held:
            add(sid)
        # 2. Recently viewed (the user's actual navigation history).
        for sid in reversed(recent_views):
            add(sid)
        # 3. The last cold-clicked session.
        for sid in reversed(cold_open_focus):
            add(sid)
        # 4. Idle warm facades: focus-protected first, then the most recently
        #    touched (the LRU's ordering is oldest-first).
        warm = [
            sid
            for sid, bridge in warm_facades.items()
            if bridges.get(sid) is bridge
            and bridge.remote is not None
            and bridge.users == 0
            and not bridge.dwelling
            and not bridge._closing
            and bridge._facade_prewarmed
        ]
        recent_warm = list(reversed(warm))
        for sid in recent_warm:
            if warm_priorities.get(sid) == 0:
                add(sid)
        for sid in recent_warm:
            add(sid)
        # 5. The queued prewarm candidates (focus first) and the sidebar head.
        for sid in candidates:
            if sid in focus_ids:
                add(sid)
        for sid in candidates:
            add(sid)
        for sid in listed_ids:
            add(sid)
        return tuple(ordered)

    def seed_prewarm_handoff(self, session_ids: Sequence[str]) -> int:
        """Arm the pre-move warm set FIRST and immediately (a serve move).

        Queued ahead of any sidebar head with NO settle delay: this is the
        arriving image's replacement for its first list request, and a click can
        land within the first second after readiness. Bounded to the warm LRU's
        capacity (``_clean_handoff_ids``) so a longer list can never evict the
        head it just built.

        ONLY THE FIRST ``WARM_FACADE_FOCUS_LIMIT`` IDS ARE SEEDED AS FOCUS; the
        rest of the carried set is queued at list priority. Focus protection is
        deliberately capped to half the LRU (so sidebar-list candidates are
        never starved), and ``_trim_focus_protection`` demotes the OLDEST focus
        entries — which for a batch built in handoff order is its HEAD (the
        most-hot, just-viewed sessions). Seeding all eight as focus therefore
        protected the tail and left the head evictable by the first list pass
        after the move (review round 2 MAJOR); seeding the head as focus puts
        the protected half on the ids that matter and exposes only the
        least-hot tail. Build order stays the handed-off order either way.

        THE PASS STARTS NOW, not on a zero-delay timer: this call cancels any
        pending settle timer -- the one a list/feed activation armed before
        this, or the zero-delay one the schedule above just created -- and
        starts the prewarm task directly. With the boot critical path still
        running, an extra ``call_later(0)`` turn is one more loop pass the
        handoff build waits behind, and the moving client's first open lands
        in exactly that window.
        """
        if self._closed or self.retiring_probe():
            return 0
        clean = _clean_handoff_ids(session_ids)
        if not clean:
            return 0
        head = clean[:WARM_FACADE_FOCUS_LIMIT]
        tail = clean[WARM_FACADE_FOCUS_LIMIT:]
        self.schedule_facade_prewarm(head, focus=True, delay_s=0.0, reason="handoff")
        if tail:
            self.schedule_facade_prewarm(tail, focus=False, delay_s=0.0, reason="handoff-tail")
        timer = self._prewarm_timer
        if timer is not None and (self._prewarm_task is None or self._prewarm_task.done()):
            timer.cancel()
            self._prewarm_timer = None
            self._start_facade_prewarm_task()
        return len(clean)

    def seed_listed_facade_prewarm(self, session_ids: Sequence[str]) -> None:
        """Arm the sidebar-head prewarm at boot from the store-derived ids.

        :meth:`note_listed_sessions` sanitizes the ids, then
        :meth:`activate_listed_facade_prewarm` queues them without waiting for
        a list or event feed to arrive.
        """
        if self._closed or self.retiring_probe():
            return
        self.note_listed_sessions(session_ids)
        self.activate_listed_facade_prewarm()

    def activate_listed_facade_prewarm(self) -> None:
        """Queue the remembered sidebar head now that a desktop feed exists."""
        listed = self._listed_ids
        self._listed_ids = ()
        self._listed_ids_complete = True
        if listed:
            self.schedule_facade_prewarm(listed)

    def schedule_facade_prewarm(
        self,
        session_ids: Sequence[str],
        *,
        delay_s: float | None = None,
        focus: bool = False,
        reason: str | None = None,
    ) -> None:
        """Queue bounded AHEAD-OF-TIME cold facade builds for likely next opens.

        The sidebar list calls this with its head rows (pinned first, then
        most-recently-active) and a detaching, viewed bridge calls it with its
        own session as a FOCUS candidate (``focus=True``). Focus candidates
        keep their place at the FRONT of the bounded queue across sidebar list
        polls and may replace list-warmed entries in the LRU, so a session the
        user actually clicked is never crowded out by an unchanged list head.

        Builds run one at a time on the event loop in the same offloading lanes
        the cold path uses (``_ensure_facade``), bounded by
        ``WARM_FACADE_LIMIT`` warm entries and ``WARM_FACADE_CANDIDATE_LIMIT``
        queued ids, deferred ``WARM_FACADE_DELAY_S`` so neither the list
        response nor the first paint competes with them, and the queue never
        evicts a higher-priority warm entry for a lower-priority candidate.
        """
        if self._closed or self.retiring_probe():
            return
        fresh: list[str] = []
        seen: set[str] = set()
        for raw in session_ids:
            if not isinstance(raw, str) or raw in seen or not SESSION_ID.fullmatch(raw):
                continue
            seen.add(raw)
            fresh.append(raw)
            if len(fresh) >= WARM_FACADE_CANDIDATE_LIMIT:
                break
        if not fresh:
            return
        label = reason or ("focus" if focus else "list")
        if focus:
            # A user-action candidate outranks every queued list head: put it
            # first and mark it so list schedules preserve its priority.
            for sid in fresh:
                self._prewarm_focus_ids.add(sid)
                self._prewarm_reasons[sid] = label
            merged = fresh + [sid for sid in self._prewarm_candidates if sid not in seen]
        else:
            # Keep already-queued focus candidates ahead of the fresh list head
            # so sidebar poll churn cannot displace a just-clicked/just-left
            # session before its rebuild runs.
            head = [sid for sid in self._prewarm_candidates if sid in self._prewarm_focus_ids]
            head_ids = set(head)
            rest = [
                sid
                for sid in self._prewarm_candidates
                if sid not in self._prewarm_focus_ids and sid not in seen
            ]
            fresh = [sid for sid in fresh if sid not in head_ids]
            for sid in fresh:
                if sid not in self._prewarm_reasons:
                    self._prewarm_reasons[sid] = label
            merged = head + fresh + rest
        self._prewarm_candidates = merged[:WARM_FACADE_CANDIDATE_LIMIT]
        keep = set(self._prewarm_candidates)
        self._prewarm_focus_ids.intersection_update(keep)
        self._prewarm_reasons = {
            sid: why for sid, why in self._prewarm_reasons.items() if sid in keep
        }
        if self._prewarm_task is not None and not self._prewarm_task.done():
            return
        if self._prewarm_timer is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        delay = WARM_FACADE_DELAY_S if delay_s is None else max(0.0, delay_s)
        self._prewarm_timer = loop.call_later(delay, self._start_facade_prewarm_task)

    def _start_facade_prewarm_task(self) -> None:
        self._prewarm_timer = None
        if self._closed or self.retiring_probe() or not self._prewarm_candidates:
            return
        if self._prewarm_task is not None and not self._prewarm_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._prewarm_task = loop.create_task(self._run_facade_prewarm())

    def _drop_warm_facade(self, session_id: str, *, evicted: bool = False) -> None:
        """Drop one warm entry and dispose its facade without closing its bridge.

        ``evicted`` marks a CAP eviction (room was made for another facade):
        the id is remembered so a list candidate cannot immediately re-warm it
        by evicting another facade (see ``_recently_evicted``). Consumed,
        invalidated or forgotten entries pass the default and are not marked.
        """
        bridge = self._warm_facades.pop(session_id, None)
        self._warm_priorities.pop(session_id, None)
        self._warm_focus_at.pop(session_id, None)
        if evicted and bridge is not None:
            self._note_warm_evicted(session_id)
        if bridge is not None:
            self._discard_warm_bridge(bridge)

    def _note_warm_evicted(self, session_id: str) -> None:
        """Remember a cap-evicted facade for the queue's recency window."""
        self._warm_evicted_at[session_id] = time.monotonic()
        self._warm_evicted_at.move_to_end(session_id)
        while len(self._warm_evicted_at) > WARM_FACADE_CANDIDATE_LIMIT * 4:
            self._warm_evicted_at.popitem(last=False)

    def _recently_evicted(self, session_id: str) -> bool:
        """Whether ``session_id`` was cap-evicted within the recency window.

        The window is the queue's existing recency guard
        (``WARM_FACADE_FOCUS_TTL_S``, the same time a focus entry keeps its
        protection). Inside it a list candidate may fill a VACANCY but may
        not evict another facade: a facade that just lost its slot to another
        candidate order must not take a slot back straight away, which is the
        ping-pong two list orders produced live (one warm + one cap evict
        every 10-30 s on the same two ids).
        """
        stamped = self._warm_evicted_at.get(session_id)
        if stamped is None:
            return False
        if (time.monotonic() - stamped) <= WARM_FACADE_FOCUS_TTL_S:
            return True
        self._warm_evicted_at.pop(session_id, None)
        return False

    def _mark_warm_focus(self, session_id: str) -> None:
        """Mark a warm entry focus-protected, capped and timestamped.

        Protection is bounded in COUNT (``WARM_FACADE_FOCUS_LIMIT`` keeps at
        least half the LRU reachable by list candidates) and in TIME (an entry
        older than ``WARM_FACADE_FOCUS_TTL_S`` demotes to list priority).
        """
        self._warm_priorities[session_id] = 0
        self._warm_focus_at[session_id] = time.monotonic()
        self._trim_focus_protection()

    def _trim_focus_protection(self) -> None:
        """Demote the oldest focus entries beyond ``WARM_FACADE_FOCUS_LIMIT``."""
        focus = [sid for sid in self._warm_facades if self._warm_priorities.get(sid) == 0]
        if len(focus) <= WARM_FACADE_FOCUS_LIMIT:
            return
        order = {sid: index for index, sid in enumerate(self._warm_facades)}
        # The viewed session sorts last so it is never in the demoted prefix.
        focus.sort(
            key=lambda sid: (
                sid == self._viewed_session,
                self._warm_focus_at.get(sid, 0.0),
                order.get(sid, 0),
            )
        )
        for sid in focus[: len(focus) - WARM_FACADE_FOCUS_LIMIT]:
            self._warm_priorities[sid] = 1
            self._warm_focus_at.pop(sid, None)

    def _effective_warm_priority(self, session_id: str) -> int:
        """Current priority of a warm entry, demoting an expired focus entry."""
        if session_id == self._viewed_session:
            return 0  # the open conversation is never demoted
        prio = self._warm_priorities.get(session_id, 1)
        if prio != 0:
            return prio
        stamped = self._warm_focus_at.get(session_id)
        if stamped is not None and (time.monotonic() - stamped) <= WARM_FACADE_FOCUS_TTL_S:
            return 0
        self._warm_priorities[session_id] = 1
        self._warm_focus_at.pop(session_id, None)
        return 1

    def _select_warm_victim(self, ranked: dict[str, int], current_prio: int) -> str | None:
        """Pick the warm entry a new candidate at ``current_prio`` may replace.

        Priority is 0 for user-action FOCUS candidates (last-viewed / cold
        click) and 1 for sidebar-list candidates. The session the UI has OPEN
        (``_viewed_session``) is NEVER a victim. An entry settled in this pass
        (``ranked``: already warm or built here) is never a victim either, at
        ANY priority: a pass bounds its warm set to the LRU's capacity and
        never evicts a facade it just warmed. Everything else is evictable,
        worst first: stale entries no longer queued, then queued entries
        farthest down the queue, then lower-priority entries. Ties take the
        oldest warm entry. ``None`` means the LRU is full of entries this
        candidate may not displace.
        """
        remaining = {sid: index for index, sid in enumerate(self._prewarm_candidates)}
        victim: str | None = None
        worst_key: tuple[int, int, int, int] | None = None
        for order, sid in enumerate(self._warm_facades):
            if sid == self._viewed_session:
                continue  # sticky: the conversation the UI has open
            if sid in ranked:
                # Settled in THIS pass (already warm or built here): never a
                # victim here. ``_mark_warm_focus`` caps/trims focus entries
                # mid-batch, so reading priority alone let a later candidate
                # evict the batch's own head; and a higher-priority candidate
                # arriving mid-pass could evict what the pass just warmed.
                continue
            prio = self._effective_warm_priority(sid)
            if prio < current_prio:
                continue  # a protected focus entry is never evicted by a list head
            index = remaining.get(sid)
            if index is None:
                key = (2, 1 - prio, 0, -order)
            else:
                key = (1, 1 - prio, index, -order)
            if worst_key is None or key > worst_key:
                worst_key = key
                victim = sid
        return victim

    async def _run_facade_prewarm(self) -> None:
        """Build queued cold facades one at a time, highest priority first."""
        warmed = 0
        evicted = 0
        skipped = 0
        started = time.monotonic()
        # Handoff outcome, reported once the pass drains it: how many carried
        # ids this pass saw/kept warm, and whether the FIRST one (the hottest —
        # the on-screen conversation after a move) ended up warm. WARNING for
        # the same reason as the write/consume lines: the next move's log then
        # proves whether the arriving image really warmed what it was handed.
        handoff_seen = 0
        handoff_warmed = 0
        handoff_first_warm = False
        handoff_entries: list[dict[str, Any]] = []

        def note_handoff(
            session_id: str, is_handoff: bool, *, ok: bool, ms: float | None = None
        ) -> None:
            nonlocal handoff_seen, handoff_warmed, handoff_first_warm
            if not is_handoff:
                return
            first = handoff_seen == 0
            handoff_seen += 1
            if ok:
                handoff_warmed += 1
            if first:
                handoff_first_warm = ok
            handoff_entries.append(
                {
                    "id": session_id,
                    "settled": bool(ok),
                    "ms": None if ms is None else round(float(ms), 1),
                }
            )
            # ONE early write for the first carried id (so a crash mid-pass
            # still leaves the headline "was the first warm, when, how long"
            # on disk), then one batched write at pass end -- never a record
            # rewrite per id on the boot window's event loop (review round 1,
            # NIT 1).
            if first:
                _record_prewarm_handoff_warmed(
                    self.root,
                    first=session_id,
                    first_settled=ok,
                    first_ms=ms,
                    entries=handoff_entries,
                    seen=handoff_seen,
                    warm=handoff_warmed,
                )

        try:
            #: ``session_id -> priority`` for warm entries already settled in
            #: THIS pass (already warm or built here). A candidate may only
            #: evict an entry of strictly lower priority than itself, or one
            #: not settled in this pass, so a batch ordered most-likely-first
            #: fills the LRU with its HEAD instead of cycling its tail.
            ranked: dict[str, int] = {}
            while self._prewarm_candidates:
                if self._closed or self.retiring_probe():
                    return
                # THE VIEWED SESSION FIRST: the conversation the UI has open is
                # the likeliest next warm and is preferred ahead of list order.
                viewed = self._viewed_session
                if viewed is not None and viewed in self._prewarm_candidates:
                    session_id = self._prewarm_candidates.pop(
                        self._prewarm_candidates.index(viewed)
                    )
                else:
                    session_id = self._prewarm_candidates.pop(0)
                reason = self._prewarm_reasons.pop(session_id, "list")
                is_handoff = reason in ("handoff", "handoff-tail")
                is_focus = session_id in self._prewarm_focus_ids or session_id == viewed
                self._prewarm_focus_ids.discard(session_id)
                prio = 0 if is_focus else 1
                self._prune_warm_facades()
                if session_id in self._warm_facades:
                    # Already warm: refreshing its recency also RANKS it for
                    # this pass, so a later candidate cannot treat it as stale
                    # and churn it out (and a repeat list poll builds nothing).
                    self._warm_facades.move_to_end(session_id)
                    if prio == 0:
                        self._mark_warm_focus(session_id)
                    else:
                        self._warm_priorities.setdefault(session_id, 1)
                    ranked[session_id] = prio
                    skipped += 1
                    note_handoff(session_id, is_handoff, ok=True, ms=0.0)
                    continue
                bridge = self.bridges.get(session_id)
                if bridge is not None and (
                    bridge.remote is not None
                    or bridge._facade_task is not None
                    or bridge.users > 0
                    or bridge.dwelling
                    or bridge._closing
                ):
                    skipped += 1
                    note_handoff(session_id, is_handoff, ok=False)
                    continue
                if session_id in self.drafts:
                    skipped += 1
                    note_handoff(session_id, is_handoff, ok=False)
                    continue
                victim: str | None = None
                if len(self._warm_facades) >= WARM_FACADE_LIMIT:
                    if prio != 0 and self._recently_evicted(session_id):
                        # A facade this queue evicted at the cap may fill a
                        # VACANCY (the LRU is full here, so this is not one) but
                        # never evict another facade within the recency window:
                        # re-warming it here is the ping-pong itself.
                        logger.debug(
                            "[facade-prewarm] decision=skip reason=evicted session=%s",
                            session_id,
                        )
                        skipped += 1
                        note_handoff(session_id, is_handoff, ok=False)
                        continue
                    victim = self._select_warm_victim(ranked, prio)
                    if victim is None:
                        logger.debug(
                            "[facade-prewarm] decision=skip reason=priority session=%s",
                            session_id,
                        )
                        skipped += 1
                        note_handoff(session_id, is_handoff, ok=False)
                        if (
                            prio == 0
                            and ranked
                            and any(
                                self._effective_warm_priority(sid) > 0 for sid in self._warm_facades
                            )
                        ):
                            # A user-action candidate blocked ONLY by facades
                            # this pass just settled: keep it (and only it)
                            # queued for the NEXT pass instead of evicting what
                            # this pass just warmed. The next pass starts with an
                            # empty ``ranked`` and can replace the list-priority
                            # entry this one could not.
                            self._prewarm_candidates = [session_id] + [
                                sid
                                for sid in self._prewarm_candidates
                                if sid in self._prewarm_focus_ids
                            ]
                            self._prewarm_reasons[session_id] = reason
                            if is_focus:
                                self._prewarm_focus_ids.add(session_id)
                            break
                        continue
                victim_was_warm = victim is not None and victim in self._warm_facades
                built_at = time.monotonic()
                # The victim is NOT dropped until the replacement facade is
                # built and registered: a failed build must leave the existing
                # warm LRU untouched.
                ok = await self.prewarm_facade(session_id, replace=victim)
                built_ms = (time.monotonic() - built_at) * 1000.0
                # SETTLED, not merely registered: a viewer that opened while the
                # build was in flight claims the facade (``ok`` is False because
                # it left the idle warm LRU) and is served warm all the same.
                held = self.bridges.get(session_id)
                settled = ok or (held is not None and held.remote is not None)
                note_handoff(session_id, is_handoff, ok=settled, ms=built_ms if settled else None)
                if ok:
                    warmed += 1
                    # The warmed session's first frame also reads its condensed
                    # page; fill that cache now instead of on the click. Await
                    # it so only one background page read runs at a time and
                    # the next candidate's cold build never fights it for GIL.
                    warm_task = self.warm_open_history(session_id)
                    if warm_task is not None:
                        await asyncio.shield(warm_task)
                    if victim is not None and victim_was_warm and victim not in self._warm_facades:
                        evicted += 1
                        logger.warning(
                            "[facade-prewarm] decision=evict reason=cap session=%s",
                            victim,
                        )
                    if prio == 0:
                        self._mark_warm_focus(session_id)
                    else:
                        self._warm_priorities.setdefault(session_id, 1)
                    ranked[session_id] = prio
                    logger.warning(
                        "[facade-prewarm] decision=warm reason=%s session=%s " "warm=%d/%d ms=%.1f",
                        reason,
                        session_id,
                        len(self._warm_facades),
                        WARM_FACADE_LIMIT,
                        (time.monotonic() - built_at) * 1000.0,
                    )
                else:
                    skipped += 1
                # Yield to foreground work between cold builds: each one is a
                # journal parse and state synthesis that must never run
                # back-to-back against a click or a stream frame.
                await asyncio.sleep(0)
            if handoff_seen:
                logger.warning(
                    "[facade-prewarm] handoff warmed: %d/%d ids, first=%s",
                    handoff_warmed,
                    handoff_seen,
                    "warm" if handoff_first_warm else "cold",
                )
                _record_prewarm_handoff_warmed(
                    self.root,
                    entries=handoff_entries,
                    seen=handoff_seen,
                    warm=handoff_warmed,
                    pass_ms=(time.monotonic() - started) * 1000.0,
                )
            if warmed or evicted:
                # Only a pass that actually built or evicted logs: an idle list
                # poll that finds nothing to do stays silent at default WARNING.
                logger.warning(
                    "[facade-prewarm] decision=queue warmed=%d evicted=%d skipped=%d "
                    "warm=%d/%d ms=%.1f",
                    warmed,
                    evicted,
                    skipped,
                    len(self._warm_facades),
                    WARM_FACADE_LIMIT,
                    (time.monotonic() - started) * 1000.0,
                )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — a warm-up must never be the failure
            logger.debug("desktop facade prewarm queue failed", exc_info=True)
        finally:
            if self._prewarm_task is asyncio.current_task():
                self._prewarm_task = None

    async def prewarm_facade(self, session_id: str, *, replace: str | None = None) -> bool:
        """Build and keep an idle cold facade for ``session_id`` in the warm LRU.

        Returns True only when a warm entry was registered. Never raises and
        changes no user-visible state: an unknown/refused session, a retiring
        daemon, a draft, a peer conversation or a failed build is simply no
        work for a background optimization. The build goes through the SAME
        door (``session``) and the SAME single-flight task a click would join,
        under a handout so pool eviction cannot take the bridge mid-build.
        ``replace`` names the warm entry this registration may evict at the
        cap; it is dropped only AFTER the new facade is built and ready, so a
        failed build leaves the previous warm entry in place.
        """
        if self._closed or self.retiring_probe() or not SESSION_ID.fullmatch(session_id):
            return False
        if session_id in self.drafts:
            return False
        bridge: DesktopSessionBridge | None = None
        try:
            async with self.session(session_id, prewarm=True) as opened:
                bridge = opened
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — a prewarm failure is just a cold open later
            logger.debug("desktop facade prewarm failed for %s", session_id, exc_info=True)
            return False
        if bridge is None:
            return False
        return self._register_warm_facade(session_id, bridge, replace=replace)

    #: The desktop renderer's negotiated first-paint read shape, used to warm
    #: the condensed page cache for a session ahead of its first open (the same
    #: flags ``/events`` receives from the desktop client).
    _OPEN_HISTORY_SHAPE: dict[str, Any] = {
        "open_frame": True,
        "condensed": True,
        "display_mode": "by-turn",
        "journal_order": True,
        "supplements": True,
        "diff_bindings": True,
        "inline_ui": True,
    }

    def warm_open_history(self, session_id: str) -> asyncio.Task[Any] | None:
        """Warm the desktop first-paint page for a freshly prewarmed facade.

        The facade handoff after a serve move already builds the bridge ahead of
        the click; its FIRST FRAME also reads the condensed page. Doing that
        read here (off the click) leaves the first open's history stage a cache
        hit, bounded by ``condensed_page_cache``'s own entry/byte LRU.

        Runs only after a prewarm build finished, so it never competes with an
        interactive cold acquire: the CPU is spent while nobody is clicking
        and the click pays the cache-hit path.
        """
        if self._closed or self._interactive_opens > 0:
            return None
        resident = self.bridges.get(session_id)
        if (
            resident is None
            or resident.remote is None
            or not resident._facade_prewarmed
            or resident.users > 0
        ):
            # Only a live warm-facade entry has a first paint to warm, and a
            # click already opening it owns the read.
            return None
        return self._schedule_open_history_warm(session_id, self._OPEN_HISTORY_SHAPE)

    def _schedule_open_history_warm(
        self, session_id: str, read_options: Mapping[str, Any]
    ) -> asyncio.Task[Any] | None:
        try:
            task = asyncio.create_task(
                self._warm_open_history_task(session_id, dict(read_options)),
                name=f"open-history-warm:{session_id}",
            )
        except RuntimeError:
            return None
        self._history_warm_tasks.add(task)

        def settled(done: asyncio.Task[Any]) -> None:
            self._history_warm_tasks.discard(done)
            if not done.cancelled():
                done.exception()

        task.add_done_callback(settled)
        return task

    async def _warm_open_history_task(self, session_id: str, read_options: dict[str, Any]) -> None:
        # Obtain the prewarmed bridge THROUGH THE DOOR (``session(prewarm=True)``),
        # like every other caller of a bridge in this module. The same bridge a
        # click will receive computes the request key from the same cold facade,
        # so the condensed page lands under exactly the key that click looks up,
        # and the guard's single-construction-site contract stays intact.
        try:
            async with self.session(session_id, prewarm=True) as bridge:
                if bridge.users > 0 or not bridge._facade_prewarmed:
                    # A click consumed the warm facade while this task queued:
                    # its own read is the one to run, not a duplicate.
                    return
                await bridge.history(
                    limit=None,
                    entry_times=bool(read_options.get("entry_times", False)),
                    open_frame=bool(read_options.get("open_frame", False)),
                    condensed=bool(read_options.get("condensed", False)),
                    display_mode=read_options.get("display_mode", "by-turn"),
                    hide_cross_session=bool(read_options.get("hide_cross_session", False)),
                    snapshot_budget=True,
                    journal_order=bool(read_options.get("journal_order", False)),
                    order_ids=read_options.get("order_ids"),
                    peer_journal_source=bool(read_options.get("peer_journal_source", False)),
                    supplements=bool(read_options.get("supplements", False)),
                    diff_bindings=bool(read_options.get("diff_bindings", False)),
                    inline_ui=bool(read_options.get("inline_ui", False)),
                )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — an ahead-of-time warm is only a cache fill
            logger.debug("open-history warm failed for %s", session_id, exc_info=True)

    def _register_warm_facade(
        self,
        session_id: str,
        bridge: DesktopSessionBridge,
        *,
        replace: str | None = None,
    ) -> bool:
        """Record ``bridge`` as an idle warm facade, enforcing the LRU bound."""
        if self._closed or self.retiring_probe():
            return False
        if self.bridges.get(session_id) is not bridge:
            return False
        if (
            bridge.remote is None
            or bridge.users > 0
            or bridge.dwelling
            or bridge._closing
            or not bridge._facade_prewarmed
        ):
            return False
        self._prune_warm_facades()
        if session_id in self._warm_facades:
            self._warm_facades.move_to_end(session_id)
        else:
            if replace is not None and replace != session_id:
                self._drop_warm_facade(replace, evicted=True)
            while len(self._warm_facades) >= WARM_FACADE_LIMIT:
                # Queue registrations pass the priority-selected victim; direct
                # callers fall back to the lowest-priority/oldest entry.
                victim = self._select_warm_victim({}, 1)
                if victim is None:
                    self._drop_oldest_warm_facade()
                else:
                    self._drop_warm_facade(victim, evicted=True)
                if len(self._warm_facades) >= WARM_FACADE_LIMIT:
                    return False
            self._warm_facades[session_id] = bridge
        self._warm_priorities.setdefault(session_id, 1)
        self._warm_evicted_at.pop(session_id, None)
        bridge.touched = time.monotonic()
        return True

    def _prune_warm_facades(self) -> None:
        """Drop warm entries that are no longer idle warm facades."""
        for sid in list(self._warm_facades):
            bridge = self._warm_facades[sid]
            if (
                self.bridges.get(sid) is not bridge
                or bridge.remote is None
                or bridge.users > 0
                or bridge.dwelling
                or bridge._closing
                or not bridge._facade_prewarmed
            ):
                self._warm_facades.pop(sid, None)
                self._warm_priorities.pop(sid, None)
                self._warm_focus_at.pop(sid, None)

    def _drop_oldest_warm_facade(self) -> None:
        """Drop the oldest warm entry, never the viewed session if another exists."""
        if not self._warm_facades:
            return
        sid = next(
            (key for key in self._warm_facades if key != self._viewed_session),
            next(iter(self._warm_facades)),
        )
        bridge = self._warm_facades.pop(sid)
        self._warm_priorities.pop(sid, None)
        self._warm_focus_at.pop(sid, None)
        self._note_warm_evicted(sid)
        self._discard_warm_bridge(bridge)

    def _discard_warm_bridge(self, bridge: DesktopSessionBridge) -> None:
        """Dispose an evicted warm entry's facade without closing its bridge.

        The bridge stays in ``self.bridges`` (an idle, evictable shell that
        still remembers its resolved cwd), so the next open of that session
        pays neither a locate nor a close/reopen round trip — only the cold
        build it would have paid anyway.
        """
        if bridge.users > 0 or bridge.dwelling or bridge._closing:
            return
        try:
            task = asyncio.create_task(bridge.discard_idle_facade())
        except RuntimeError:
            return

        def settled(done: asyncio.Task[None]) -> None:
            self._warm_disposals.discard(done)
            if not done.cancelled():
                done.exception()

        self._warm_disposals.add(task)
        task.add_done_callback(settled)

    def _note_facade_detached(self, session_id: str) -> None:
        """Queue a bounded warm rebuild for a viewed session gone idle.

        Called by the bridge once a facade that a real viewer had opened has
        finished detaching (dwell expiry or idle release). A cold-clicked
        session queued by :meth:`note_facade_cold_open` always qualifies (even
        after a long view or passive dwell); otherwise only recent views
        qualify (``WARM_FACADE_VIEW_WINDOW_S``, stamped at stream end). A
        session the user left long ago, or one gone from the pool, is left
        cold.
        """
        if self._closed or self.retiring_probe():
            return
        if session_id not in self.bridges:
            # Forgotten or evicted: rebuilding would resurrect a bridge the
            # pool let go of (the reason forget pops ``_recent_views`` too).
            return
        reason = ""
        if session_id in self._cold_open_focus:
            self._cold_open_focus.pop(session_id, None)
            reason = "cold-click"
        else:
            viewed_at = self._recent_views.get(session_id)
            if viewed_at is None:
                return
            if (time.monotonic() - viewed_at) > WARM_FACADE_VIEW_WINDOW_S:
                self._recent_views.pop(session_id, None)
                return
            if self._viewed_session is not None and session_id != self._viewed_session:
                # The UI has moved on: only the conversation it actually has
                # OPEN is the last-viewed rebuild target. A session it already
                # left keeps whatever the sidebar head gives it instead of
                # re-arming as focus and evicting list-warmed entries.
                return
            reason = "last-viewed"
        # INFO, not WARNING: a schedule is queued BEFORE the queue pass knows
        # whether it will build anything (the candidate may already be warm,
        # busy, or racing a click), and the default desktop WARNING level must
        # not log a scheduled prewarm that finds nothing to do. Real work is
        # reported by the gated ``warm``/``evict``/``queue`` WARNING lines.
        logger.info(
            "[facade-prewarm] decision=schedule reason=%s session=%s warm=%d/%d",
            reason,
            session_id,
            len(self._warm_facades),
            WARM_FACADE_LIMIT,
        )
        self.schedule_facade_prewarm([session_id], focus=True, reason=reason)

    @contextlib.asynccontextmanager
    async def session(
        self,
        session_id: str,
        *,
        read: bool = False,
        allow_draft: bool = False,
        control_only: bool = False,
        join_warm: bool = False,
        prewarm: bool = False,
        ingress_trace: open_trace.DesktopEventsIngressTrace | None = None,
        interactive_open: bool = False,
        timing: OpenFrameTiming | None = None,
    ) -> AsyncIterator[DesktopSessionBridge]:
        """Hand out this session's bridge — or refuse, once the daemon has LATCHED.

        ``control_only`` skips only display attachment at acquisition, not
        lookup, draft exclusion, retirement, or the bridge reference lifetime.
        The durable ask transport authenticates separately against its owner.

        ``prewarm`` is the pool's AHEAD-OF-TIME cold facade build (F3): same
        door, same single-flight build task a real open joins, but it takes no
        user reference (no ``acquire``/``release``) and skips peer sessions.
        Callers want :meth:`DesktopSessions.prewarm_facade`, not this directly.

        ``read`` says the caller is READING state (``snapshot``, ``history``,
        ``events``, the ``/watch`` presence beat), and it is threaded down to
        ``bridge.acquire(read=True)`` so the one attempt to attach to an existing
        owner is bounded and its failure is a cold answer rather than a refusal.
        It belongs to the door rather than to a flag each route sets on its own:
        the envelope is a property of WHAT THE CALLER IS DOING, and this method is
        where every desktop route already declares that.

        THE GATE IS HERE, AT THE DOOR, AND THAT IS THE WHOLE MECHANISM (review
        round 2, MAJOR-1). Every desktop route obtains its bridge here and this
        method builds every bridge the process hands out (the only
        ``DesktopSessionBridge(...)`` construction in the tree — pinned by
        ``test_serve_retire.py``'s walk), so one refusal covers every path that
        can admit or start work: the five round 1 gated, the five
        ``routes/desktop_lifecycle.py`` handlers review round 2 measured reaching
        ``bind_runtime()`` unrefused (``/mcp``, ``/credentials``, ``/fork`` and
        its child admission, ``/asides``, ``/adopt``), and every route a later
        edit adds.

        WHY THE DOOR RATHER THAN THE ROUTES. A list of gated routes is the defect
        this replaces, not the fix: ``/messages`` was gated, ``/commands`` was
        gated, and ``/mcp`` was not — three answers to one question, drifting
        apart exactly as fast as routes are added. The route-by-route
        enumeration survives only as a TEST (the refusal matrix and the walk in
        ``tests/unit/server/test_serve_retire.py``), where a new route shows up
        as a missing row instead of as a silently ungated path.

        READS ARE REFUSED TOO, and that is a deliberate narrowing of what this
        module used to claim. A session-scoped request handed to a process that
        has already told its readers to leave can only be served by the build it
        is leaving, and the typed refusal is the one answer that moves the client
        on (``DaemonRetiring``'s message says to reconnect to the successor).
        What stays readable is the RECORD plane, which is not this method and not
        this pool: ``GET /v1/desktop/sessions``, ``GET /health`` and the record
        file itself keep answering until the clean exit removes them, which is
        what lets any reader observe the handover.

        THE 404 BELONGS TO THE LOOKUP, NOT TO THE REFUSAL, so it is decided
        first: an unknown session is unknown whether or not this daemon is
        leaving, and keeping that answer stable is what makes "the 503 is the
        LATCH answering" a readable control in the evidence rather than an
        artefact of routing.

        ``allow_draft`` opts THIS CALLER into resolving a REGISTERED draft id
        (spec §1.3). Off is the default and off is the containment: an id that
        names a registered draft is refused exactly as an unknown one, so only
        the five routes that pass the flag — ``snapshot``, ``history``,
        ``watch``, ``warm`` and ``events``, the pane's own read, lease and
        engage legs — can ever see a draft. A draft id unlocks nothing else:
        every other route stays refused, ``create`` remains the only writer,
        and every refusal ladder still runs against the materialised session.
        The id is not an authorization surface.

        When the flag is on and the id IS a registered draft, the bridge is
        built from the draft's own spec instead of ``locate()``: there is no
        directory to read (mint writes none), and nothing durable to confirm
        until ``create`` materialises the id — which is also what lets the
        pane's ``/events`` subscription hold the bridge, and therefore the
        engage, across the warm.

        WHAT THE POOL LOCK DECIDES, AND WHAT IT NO LONGER DOES. ``self.lock`` is
        the pool's single answer to one question — *which bridges are resident,
        and which of them may be evicted* — and it is held only for the frames
        that read or change that: the handout reservation, the cached lookup, the
        ``BRIDGE_COUNT`` eviction and the insertion. It is deliberately NOT held
        across either slow half of opening a session. Holding it there is what let
        one conversation's open become every other conversation's wait: measured on
        the operator's live backend, a 642-byte session's snapshot answered in
        **25 ms alone but 829 ms** while the 261 MB session's open was in flight,
        and the 261 MB open itself took 32.1 s (with a 96 MB open returning 503
        after 25.4 s) because a cold open queues behind the pool. Two mechanisms
        replace the lock's old reach here, and neither is a second lock: the
        ``_handouts`` count keeps a resolved-but-not-yet-acquired bridge out of the
        eviction path (``_evictable``), and ``_locate_flights`` single-flights a
        cold session's lookup so racing callers share one journal read. The bridge
        keeps its OWN lock for its own state — that one answers a different
        question and always did.

        Reproduced in isolation against a COPY of that 261 MB journal (never the
        operator's store): the same 642-byte session's snapshot took 29 ms alone
        and **7909 ms** — the whole 7.9 s open — while the cold open ran, and
        exactly ONE request completed in that window. On this change the open
        takes 2453 ms and **24** requests complete inside it (median 70 ms, worst
        308 ms). See ``docs/evidence/session-load-central-cache``.
        """
        if ingress_trace is not None:
            ingress_trace.mark("desktop.events.pool")
        locate_at = time.monotonic() if timing is not None else 0.0
        if not SESSION_ID.fullmatch(session_id):
            raise KeyError("Unknown session")
        await self._refuse_deleted_temporary(session_id)
        # INTERACTIVE-FIRST ADMISSION (``hold_interactive_open``): a background
        # read that would cold-build yields to an /events open's first frame.
        # Keyed on ``interactive_open`` -- the flag the /events route passes --
        # never on ``ingress_trace``, which exists only when tracing is on.
        if (read or prewarm) and not interactive_open:
            await self._yield_to_interactive_opens(session_id)
        bridge: DesktopSessionBridge | None = None
        flight: asyncio.Task[_LocatedSession] | None = None
        located: _LocatedSession | None = None
        # ``taken`` rather than an unconditional release in the ``finally``: a
        # caller whose LOCK ACQUISITION is cancelled never incremented the count,
        # and decrementing anyway would release ANOTHER caller's reservation —
        # the count is per session, not per caller.
        taken = False
        # The bridge this open had to drop for pool room, closed AFTER the lock
        # below is released -- see the close site for why the ordering is not
        # negotiable. None on every path that did not hit the cap.
        evicted: DesktopSessionBridge | None = None
        try:
            async with self.lock:
                # THE HANDOUT IS TAKEN FIRST, while the pool lock is still held,
                # and it is what the eviction path reads instead of the lock
                # itself: a bridge this pool has resolved must survive until its
                # caller's first ``acquire()`` returns, even though both halves of
                # that wait — the cold lookup and the attach — now run with the
                # pool lock RELEASED. Taken inside this ``try`` for a reason the
                # review found: the WARM path's refusal (``assert_admitting``)
                # raises from inside this block, and a reservation stranded there
                # would make that session's bridge permanently unevictable and
                # turn the pool into one that can only refuse at ``BRIDGE_COUNT``.
                self._take_handout(session_id)
                taken = True
                # THE DRAFT REGISTRY IS ASKED BEFORE THE CACHED LOOKUP, and the
                # containment check gates BOTH branches below: a door that did
                # not opt in must refuse a registered draft even when its bridge
                # is already resident (the pane's /events built one), and it must
                # refuse it rather than let the cold lookup decide — a warmed
                # draft's residue directory would otherwise resolve through the
                # checkpoint fallback with the WRONG cwd. For every ordinary id
                # this is one dict lookup.
                draft = self._draft_for(session_id)
                if draft is not None and not allow_draft:
                    raise KeyError("Unknown session")
                bridge = self.bridges.get(session_id)
                doomed: DesktopSessionBridge | None = None
                if bridge is not None and draft is None and bridge.draft is not None:
                    # M1 (round-1 review): THE BRIDGE OUTLIVING ITS DRAFT. A
                    # draft-born bridge stays resident while its pane keeps the
                    # /events stream open (or a beat's lease holds it), and
                    # ``_draft_for`` DELETES the entry the moment it is expired —
                    # after which the containment above cannot fire and this
                    # branch used to serve a NON-opted caller: snapshot/history
                    # 200, commands/interrupt/working-directory 200, and ``POST
                    # messages`` reached ``_ensure_bound(foreground=True)``,
                    # i.e. a mutating route engaging a materialising draft
                    # (measured by round-1 review, repro_expired_draft_bridge.py).
                    #
                    # THE THIRD STATE, ADDED BY ROUND-2 REVIEW (R2-1): CREATE
                    # IN FLIGHT. Consumption deletes the entry a beat before the
                    # marker is published, and in that window neither fact below
                    # is true — the draft is not dead and the marker is not late
                    # — so ``_materialising`` (set at consumption, cleared when
                    # persist returns or fails) suppresses both outcomes and the
                    # ask keeps serving this bridge, which also keeps
                    # ``bridge.draft`` for the facade's birth spec until the
                    # marker can answer for it.
                    #
                    # MATERIALISED (the marker is on disk) is the opposite fact:
                    # the draft BECAME a conversation and the id is an ordinary
                    # session from here, so the dead reference is cleared and
                    # the marker is the birth source for any later facade.
                    # Otherwise the bridge is dropped with ``forget``'s own
                    # consequences — nothing may serve the id, exactly as on the
                    # expiry row — and its close runs AFTER this lock, for
                    # ``forget``'s reason (the close takes the bridge's lock).
                    if session_id not in self._materialising:
                        if (self.root / "sessions" / session_id / DESKTOP_MARKER_NAME).is_file():
                            bridge.draft = None
                        else:
                            self.bridges.pop(session_id, None)
                            self._locate_flights.pop(session_id, None)
                            doomed, bridge = bridge, None
                if doomed is not None:
                    # Refused below, where the owed close can run outside this lock.
                    pass
                elif bridge is not None:
                    if (
                        bridge.draft is None
                        and bridge.remote_row is None
                        and bridge.remote is None
                        and not (self.root / "sessions" / session_id).is_dir()
                    ):
                        # A RESIDENT SHELL WHOSE DIRECTORY IS GONE: an external
                        # delete (another process, the temporary sweep) must
                        # fail closed like the cold locate path's re-check,
                        # never rebuild an empty facade over the gap. Dropped
                        # here and closed outside the lock (``doomed``'s rule).
                        self.bridges.pop(session_id, None)
                        self._locate_flights.pop(session_id, None)
                        self._forget_prewarm_state(session_id)
                        doomed, bridge = bridge, None
                    else:
                        # Asked on the WARM path too, and that is not redundancy: the
                        # cache is a cache of the same door, so without this a refusal
                        # would be one a client could walk past by never having gone
                        # cold.
                        self.assert_admitting()
                        if bridge.remote_row is not None:
                            # This is a new ID-only admission, not a continuation
                            # of the stream already bound to the resident bridge.
                            flight = self._locate_flight(
                                session_id, functools.partial(self._locate, session_id)
                            )
                elif draft is not None:
                    # THE DRAFT'S OWN BUILD, under the pool lock and with no I/O
                    # at all: mint writes no directory, and once the engage has
                    # made its residue there is still nothing ``locate()`` could
                    # answer that the registered spec does not — the draft IS the
                    # evidence while it is registered. The bridge is ordinary
                    # from here (evictable once unheld, counted by BRIDGE_COUNT),
                    # and the engage it may start runs through the ordinary
                    # lifetime: the pane's /events subscription and /watch beats
                    # are what hold it across the warm.
                    self.assert_admitting()
                    # CAPTURED, NOT DROPPED ON THE FLOOR. This arm's victim is
                    # closed by `session()`'s own `finally`, outside the pool
                    # lock, exactly as the ordinary arm's is -- main added this
                    # second door and the close has to be behind both of them.
                    evicted = self._make_room()
                    bridge = DesktopSessionBridge(
                        self.root,
                        session_id,
                        draft.cwd,
                        retiring=self.retiring_probe,
                        draft=draft,
                        executors=self._executors,
                        attention_coordinator=self.attention_coordinator,
                        on_computer_escalation=self._schedule_computer_escalation_announce,
                        on_facade_detached=self._note_facade_detached,
                    )
                    self.bridges[session_id] = bridge
                else:
                    # THE LOOKUP FIRST, so an unknown session stays 404 on a latched
                    # daemon too: that is what lets "the 503 is the LATCH answering" be
                    # read as a control in the evidence rather than as an artefact of
                    # routing. It is also the read that parses the journal when the
                    # session has no marker, so it is SHARED rather than repeated: a
                    # second request for the same cold session awaits this one read
                    # instead of paying a second full parse, and one session therefore
                    # cannot be built twice. A marker-present local session answers
                    # synchronously here (``_locate_fast``) so the cold first open
                    # after a serve move pays no thread-pool hop for two small reads.
                    fast = self._locate_fast(session_id)
                    if fast is None:
                        flight = self._locate_flight(
                            session_id, functools.partial(self._locate, session_id)
                        )
                    else:
                        located = fast
            if doomed is not None:
                # M1's close, outside the pool lock (``forget``'s rule): the
                # draft this bridge was born of is gone and the id never became
                # a conversation, so a resident bridge nothing can reach would
                # be the leak ``forget`` exists to prevent. Refused exactly as
                # an unknown id is, on every door.
                await doomed.close()
                raise KeyError("Unknown session")
            if flight is not None:
                # THE SLOW HALVES, BOTH OUTSIDE THE POOL LOCK. This is the change
                # that stops one conversation's open from being every other
                # conversation's wait: a 25 ms request for a 642-byte session was
                # measured at 829 ms while the 261 MB session's open was in flight
                # — 33x for a read that is trivial — because the whole lookup and
                # attach held the pool-wide lock. Nothing below touches pool state
                # except in the guarded section, and the handout taken above is
                # what keeps this bridge out of the eviction path meanwhile.
                located = await asyncio.shield(flight)
                assert located is not None
                self.assert_admitting()  # THE REFUSAL, before anything is built
                # THE BRIDGE THE SHARED LOOKUP WENT ON TO BUILD, read WITHOUT the
                # pool lock — and that read is safe precisely because of the
                # handout taken above: a bridge this pool has handed out cannot
                # be evicted out from under it, so no lock is needed to keep the
                # answer true. A FOLLOWER therefore stops here: no second lookup,
                # no second confirmation read, no lock at all. Sharing the flight
                # is what buys that; sharing the lock never could.
                resident = bridge
                bridge = self.bridges.get(session_id)
                if resident is not None:
                    if bridge is not resident:
                        raise KeyError("Unknown session")  # Explicitly forgotten while resolving.
                    assert resident.remote_row is not None
                    row = located.remote_row
                    if row is None or row.owner_device != resident.remote_row.owner_device:
                        # A unique new placement is not evidence of two holders,
                        # nor permission to return the previous owner's bridge.
                        # Retire an idle binding for the next retry only; active
                        # users, other handouts and reconnect grace are untouched.
                        async with self.lock:
                            if (
                                self.bridges.get(session_id) is resident
                                and self._evictable(resident, own_handout=1)
                                and not resident._within_stream_grace()
                            ):
                                evicted = self.bridges.pop(session_id)
                        raise PeerSessionOwnerChanged
            else:
                if located is not None:
                    self.assert_admitting()
            if bridge is None:
                assert located is not None
                unconfirmed_task: asyncio.Task[bool] | None = None
                unconfirmed_probe: Callable[[], Coroutine[Any, Any, bool]] | None = None
                if located.remote_row is None:
                    # Started off-loop and settled inside ``acquire`` beside
                    # the facade build, so this probe (it scans the run-dir
                    # records) is overlapped rather than paid serially in
                    # ``locate_s``. The factory is kept on the bridge too so a
                    # failed probe is retried by the next acquire.
                    async def probe_cwd() -> bool:
                        return await run_open_meta(
                            self._executors,
                            _cwd_is_unconfirmed,
                            self.root,
                            session_id,
                            located.marker_cwd,
                            located.cwd,
                        )

                    unconfirmed_probe = probe_cwd
                    unconfirmed_task = asyncio.create_task(probe_cwd())

                    def _consume(done: asyncio.Task[bool]) -> None:
                        if not done.cancelled():
                            done.exception()

                    unconfirmed_task.add_done_callback(_consume)
                attached_unconfirmed = False
                try:
                    async with self.lock:
                        # Re-read rather than assume: two concurrent cold callers both
                        # reach here and only the first may build. The second finds the
                        # bridge and reuses it, which is what makes the single-flight a
                        # single flight rather than a single LOOKUP.
                        bridge = self.bridges.get(session_id)
                        if bridge is None:
                            # THE DIRECTORY IS RE-CHECKED HERE, at INSERT time, not
                            # at lookup time (round 3, R3-1). ``forget`` drops the
                            # resident bridge and the shared flight, but a caller
                            # already parked on that flight resumes with a result
                            # that PREDATES the delete — so without this read it
                            # re-inserts a bridge for a directory that is gone, and
                            # the removed conversation is served (and resident)
                            # again for the whole cold-open window, which this
                            # module's own evidence file puts at seconds on a large
                            # journal. One stat, inside a lock already held for
                            # bookkeeping frames only, and it asks the same question
                            # ``locate()`` asks — so a conversation RE-CREATED under
                            # the same id passes it exactly as it did the first time.
                            #
                            # A REMOTE ID HAS NO DIRECTORY TO RE-CHECK, deliberately:
                            # the peer holds it, the projection this lookup read is
                            # the only evidence there is, and a stat here would be a
                            # second, weaker answer about another device's disk. What
                            # can move in the same window is the placement itself (a
                            # ``/move`` home landing between the lookup and here),
                            # and that is a race the cache's own TTL closes with the
                            # peer's next listing — the peer is the authority on what
                            # it holds, and a session that arrives home is opened
                            # locally from the next request on.
                            if (
                                located.remote_row is None
                                and not (self.root / "sessions" / session_id).is_dir()
                            ):
                                raise KeyError("Unknown session")
                            evicted = self._make_room()
                            bridge = DesktopSessionBridge(
                                self.root,
                                session_id,
                                located.cwd,
                                retiring=self.retiring_probe,
                                cwd_unconfirmed=False,
                                remote_row=located.remote_row,
                                executors=self._executors,
                                attention_coordinator=self.attention_coordinator,
                                on_computer_escalation=self._schedule_computer_escalation_announce,
                                on_facade_detached=self._note_facade_detached,
                            )
                            if unconfirmed_task is not None and unconfirmed_probe is not None:
                                bridge._pending_unconfirmed_task = unconfirmed_task
                                bridge._unconfirmed_probe = unconfirmed_probe
                                attached_unconfirmed = True
                            self.bridges[session_id] = bridge
                finally:
                    if unconfirmed_task is not None and not attached_unconfirmed:
                        unconfirmed_task.cancel()
                        with contextlib.suppress(BaseException):
                            await unconfirmed_task
            assert bridge is not None  # resolved above: either found or built
            # Between building and attaching, so it covers both arms that build:
            # this conversation's PREVIOUS bridge may have been evicted a moment
            # ago, and two facades must never drive one session. The handout taken
            # above keeps THIS bridge from being evicted while we wait.
            await self._await_retired(session_id)
            # Birth, cold restore and the subsequent owner probe are one foreground
            # operation. A peer lookup can block on the network, so leave it off
            # the local snapshot lane. Do not lend this scope to the route body.
            worker = bridge._open_worker if bridge.remote_row is None else None
            if timing is not None:
                timing.locate_s = time.monotonic() - locate_at
            with open_io.use_worker(worker):
                if prewarm:
                    # Build (or join) the cold facade without taking a user
                    # reference or dialling an owner. Skipped for a peer
                    # conversation: its facade is a different, network-bound
                    # seam and not the local journal parse this warms.
                    if bridge.remote_row is None:
                        await bridge.prewarm_facade()
                elif ingress_trace is not None:
                    await bridge.acquire(
                        read=read,
                        control_only=control_only,
                        ingress_trace=ingress_trace,
                        open_timing=timing,
                    )
                elif control_only:
                    await bridge.acquire(read=read, control_only=True, open_timing=timing)
                elif join_warm:
                    await bridge.acquire(read=read, join_warm=True, open_timing=timing)
                else:
                    await bridge.acquire(read=read, open_timing=timing)
        finally:
            # The window closes when acquire() returns, success or failure: from
            # here on the bridge is an ordinary resident one, and ``users`` (which
            # acquire/release maintain) is what says whether anyone is using it.
            if taken:
                self._end_handout(session_id)
            # A warm entry is consumed by this open (users > 0) or invalidated
            # by its failure (facade discarded/None): drop it here instead of
            # leaving it counted against the LRU until the next prune.
            self._prune_warm_facades()
            if evicted is not None:
                # AFTER THE POOL LOCK, AND NOT ONE LINE EARLIER. ``close()``
                # awaits the bridge's own lock and the owner connection's
                # teardown, and holding the pool lock across either is the
                # multi-second open ``forget``'s own docstring exists to prevent.
                # The ``async with self.lock`` above has already exited by the
                # time this runs, which is what makes that true.
                #
                # IT CLOSES ON THE FAILURE PATH TOO, AND THAT IS WHY IT IS IN A
                # ``finally`` AT ALL (agent review round 1, MAJOR 3). Sitting
                # after the ``try`` meant a raise from ``acquire`` -- a failed
                # bind, a refused handshake -- unwound straight past it, so a
                # victim evicted for room was left resident with nothing holding
                # it: the pool no longer knew it, and a later open of that session
                # built a SECOND bridge while the first still held a facade and a
                # runtime. Nearly inert for an idle tier-1 victim, and not inert
                # at all for a tier-2 DWELLING one, whose facade, runtime and
                # presence assertion would then be unreachable until its dwell
                # expired.
                #
                # Closing is also what the bare ``del`` never did, on either path.
                # For a dwelling victim it is what ends the dwell (``_evict_one``).
                #
                # NOT AWAITED HERE. The victim is another conversation, and its
                # owner's teardown is up to seconds on a loaded host: every open
                # past the cap paid that before its first byte. The task is
                # tracked, so the close still always happens and is still waited
                # for by the two that need it: a reopen of the VICTIM
                # (:meth:`_await_retired`) and the pool's own :meth:`close`. Only
                # when many are already closing does an open wait for one.
                self._retire_bridge(evicted)
        try:
            if evicted is not None:
                # Inside this ``try``: a caller cancelled while it waits must still
                # give back the bridge it has already acquired.
                await self._bound_retiring()
            yield bridge
        finally:
            if not prewarm:
                with CancelScope(shield=True):
                    await bridge.release()

    def _checkpoint_row(self, session_id: str) -> SessionRow | None:
        """The manifest's placement, without the door's unused cwd reconstruction.

        A journal without a desktop marker is still a session under the SAME
        door predicate. The full ``_locate`` then reads a frontend checkpoint
        to derive its cwd -- an entire journal pass when that marker is absent
        (measured on the marker-less gate8 fixture). The manifest never uses
        cwd, so a local admissible directory stops here instead. The peer arm
        delegates to the same placement checks: reachability, unresolved-peer and
        unknown-id refusals must remain the door's own answers.
        """
        path = self.root / "sessions" / session_id
        if path.is_dir() and _door_may_open(path):
            if not (path / DESKTOP_MARKER_NAME).exists() and session_activity(path) is None:
                raise KeyError("Unknown session")
            return None
        return (self._locate(session_id) or self._locate_peer(session_id)).remote_row

    async def checkpoints(self, session_id: str) -> dict[str, Any]:
        """The checkpoint rail's manifest, answered WITHOUT taking a bridge.

        WHY NOT ``session()`` (CORE-PROFILE L1, 2026-10-25). The manifest needs
        two facts -- "is this a peer conversation?" and the index view -- and
        ``session()`` buys a third it never reads: ``bridge.acquire`` builds the
        whole cold facade (``AttachedSession.cold``: the cold replay parse, the
        model-selection scan, the subagent restore) and holds the BRIDGE lock
        while it does. Measured on a cold process: 2,494 ms CPU on an 8 MB
        journal for a manifest whose own derivation took 6 ms, and in the app's
        open burst the parallel ``/events`` queued behind it on that lock. The
        index module answers by itself (the mobile relay already calls
        ``checkpoints_view`` directly), so this asks only the questions the door
        asks, in the door's order, and builds nothing.

        THE SAME ANSWERS AS THE DOOR, ONE BY ONE, so the response bytes and every
        refusal stay what they were through ``session(read=True,
        allow_draft=True)`` + ``bridge.checkpoints()``:

        * a malformed id, and an id the lookup cannot resolve, are the shared
          404 -- decided BEFORE the latch, exactly as the door decides it;
        * a latched (retiring) daemon refuses with ``DaemonRetiring`` once the
          id is known (``assert_admitting``, the one admission predicate);
        * a registered draft is admitted (the route always passed
          ``allow_draft``), and a resident bridge whose draft has lapsed without
          a marker is the same 404 the door's M1 close answers -- read here,
          never mutated: the door owns the pool's bookkeeping;
        * a resident bridge carries its own placement (``remote_row``); a cold
          id uses the same directory admission predicate and the same peer
          resolution as the door, without reconstructing an unused cwd from
          journal checkpoints (``_checkpoint_row``). The peer answer is the
          same ``unsupported`` the bridge gave.

        The pool lock is held for the dict reads only, as ``session()`` holds it.
        This request no longer counts as a bridge user, so the retirement poll
        no longer waits on it -- it is a stat plus a cache read, or the 200 ms
        first-paint wager at most, and a client retries a cut read.
        """
        if not SESSION_ID.fullmatch(session_id):
            raise KeyError("Unknown session")
        resolve_row = False
        remote_row: SessionRow | None = None
        async with self.lock:
            draft = self._draft_for(session_id)
            bridge = self.bridges.get(session_id)
            if bridge is not None and draft is None and bridge.draft is not None:
                if (
                    session_id not in self._materialising
                    and not (self.root / "sessions" / session_id / DESKTOP_MARKER_NAME).is_file()
                ):
                    raise KeyError("Unknown session")
            if bridge is not None:
                self.assert_admitting()
                remote_row = bridge.remote_row
            elif draft is not None:
                self.assert_admitting()
            else:
                resolve_row = True
        if resolve_row:
            remote_row = await run_open_meta(self._executors, self._checkpoint_row, session_id)
            self.assert_admitting()
        if remote_row is not None:
            return {
                "session_id": session_id,
                "index": {"state": "unsupported"},
                "checkpoints": [],
            }
        return await transcript_index.checkpoints_view(
            self.root, session_id, executors=self._executors
        )

    async def order_only_admission(self, session_id: str) -> tuple[
        SessionRow | None,
        str,
        int,
        bool,
        Literal["no-runtime", "owner-silent", "owner-leaving"] | None,
    ]:
        """Admit a lightweight ``order_only=1`` read without building a bridge.

        Mirrors :meth:`checkpoints`'s door-equivalent admission (malformed/unknown
        404, lapsed-draft 404, retiring 503, peer placement) while reading a
        resident bridge's lightweight envelope metadata inside the pool module so
        route handlers never reach ``pool.bridges`` directly.
        """
        if not SESSION_ID.fullmatch(session_id):
            raise KeyError("Unknown session")
        resolve_row = False
        remote_row: SessionRow | None = None
        epoch = "order-only"
        seq = 0
        cold = True
        cold_reason: Literal["no-runtime", "owner-silent", "owner-leaving"] | None = "no-runtime"
        async with self.lock:
            draft = self._draft_for(session_id)
            bridge = self.bridges.get(session_id)
            if bridge is not None and draft is None and bridge.draft is not None:
                if (
                    session_id not in self._materialising
                    and not (self.root / "sessions" / session_id / DESKTOP_MARKER_NAME).is_file()
                ):
                    raise KeyError("Unknown session")
            if bridge is not None:
                self.assert_admitting()
                remote_row = bridge.remote_row
                epoch = bridge.epoch
                seq = bridge.sequence
                cold = bridge.remote is None or bridge.remote.is_cold
                cold_reason = "no-runtime" if cold else None
            elif draft is not None:
                self.assert_admitting()
            else:
                resolve_row = True
        if resolve_row:
            remote_row = await run_open_meta(self._executors, self._checkpoint_row, session_id)
            self.assert_admitting()
        return remote_row, epoch, seq, cold, cold_reason

    #: Short upper bound on resident watch RPCs so a wedged runtime cannot hold
    #: ``bridge.watch_lock`` or stall ``_resident_heartbeat`` across beats.
    _RESIDENT_WATCH_TIMEOUT_S = 2.5

    async def _assert_resident_watch_and_warm(
        self, bridge: DesktopSessionBridge
    ) -> Literal["warm", "warming"]:
        """Assert watch presence (preserving visible leases) and warm a cold resident bridge."""
        async with bridge.watch_lock:
            remote = bridge.remote
            if remote is None:
                return "warming"
            # Preserve any live visible subscriber lease under watch_lock so the
            # 15 s resident heartbeat never clobbers remote._desktop_visible to False.
            live = bridge._live_leases(include_dwelling=True)
            visible = any(sub.visible and not sub.dwelling for sub in live)
            try:
                await asyncio.wait_for(
                    remote.update_desktop_watch(visible=visible, can_notify=True),
                    timeout=self._RESIDENT_WATCH_TIMEOUT_S,
                )
            except TimeoutError:
                logger.debug(
                    "resident watch update timed out after %.1fs for %s",
                    self._RESIDENT_WATCH_TIMEOUT_S,
                    bridge.session_id,
                )
                return "warming" if remote.is_cold else "warm"
        if not remote.is_cold:
            return "warm"
        if not await remote.session_was_stopped():
            try:
                bridge._schedule_warm()
            except DaemonRetiring:
                pass
        return "warming" if remote.is_cold else "warm"

    async def _teardown_resident_pin(self, pin: _ResidentPin, *, cancel_heartbeat: bool) -> None:
        """Release bridge reference, withdraw watch if unused, and stop heartbeat."""
        task = pin.heartbeat_task
        pin.heartbeat_task = None
        if cancel_heartbeat and task is not None and task is not asyncio.current_task():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        bridge = pin.bridge
        bridge._resident_pins_count = max(0, bridge._resident_pins_count - 1)
        remote = bridge.remote
        if remote is not None and not bridge.is_resident:
            has_live_watch = any(
                sub.expires > time.monotonic() or sub.dwelling
                for sub in bridge.subscribers.values()
            )
            if not has_live_watch:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(
                        remote.withdraw_desktop_watch(),
                        timeout=self._RESIDENT_WATCH_TIMEOUT_S,
                    )
        with contextlib.suppress(Exception):
            await pin.stack.aclose()

    async def _resident_heartbeat(self, pin: _ResidentPin) -> None:
        """Renew notify-only watch lease every 15 s and self-heal until TTL expiry."""
        try:
            while True:
                now = time.monotonic()
                remaining = pin.expires_at - now
                if pin.released or self.retiring_probe() or remaining <= 0.0:
                    async with self._resident_lock:
                        if pin.released or self._resident_pins.get(pin.binding) is not pin:
                            return
                        if not self.retiring_probe() and time.monotonic() < pin.expires_at:
                            # Renewed concurrently while waking up.
                            continue
                        self._resident_pins.pop(pin.binding, None)
                        pin.released = True
                    await self._teardown_resident_pin(pin, cancel_heartbeat=False)
                    return

                sleep_s = min(RESIDENT_PIN_HEARTBEAT_S, remaining)
                await asyncio.sleep(max(0.01, sleep_s))

                if pin.released or self.retiring_probe():
                    continue
                if time.monotonic() >= pin.expires_at:
                    continue
                try:
                    await self._assert_resident_watch_and_warm(pin.bridge)
                except DaemonRetiring:
                    async with self._resident_lock:
                        if not pin.released and self._resident_pins.get(pin.binding) is pin:
                            self._resident_pins.pop(pin.binding, None)
                            pin.released = True
                        else:
                            return
                    await self._teardown_resident_pin(pin, cancel_heartbeat=False)
                    return
                except Exception:  # noqa: BLE001 — next beat retries until TTL
                    logger.debug(
                        "resident heartbeat tick failed for %s (%s)",
                        pin.binding,
                        pin.session_id,
                        exc_info=True,
                    )
        except asyncio.CancelledError:
            raise

    @staticmethod
    def _resident_payload(
        pin: _ResidentPin, *, warm_state: Literal["warm", "warming"]
    ) -> dict[str, Any]:
        return {
            "binding": pin.binding,
            "session_id": pin.session_id,
            "resident": True,
            "warm_state": warm_state,
            "lease_ttl_s": pin.ttl_s,
            "lease_expires_at": pin.expires_at_wall,
            "lease_expires_at_ms": int(pin.expires_at_wall * 1000),
        }

    async def pin_resident(
        self,
        binding: str,
        session_id: str,
        *,
        ttl_s: float = RESIDENT_PIN_DEFAULT_TTL_S,
    ) -> dict[str, Any]:
        """Hold one session bridge + runtime resident for ``ttl_s`` seconds.

        Bounded to one active pin per ``binding`` (and ``RESIDENT_PIN_MAX_ACTIVE``
        total distinct bindings per daemon) and clamped to
        ``[RESIDENT_PIN_MIN_TTL_S, RESIDENT_PIN_MAX_TTL_S]``. Calling again for
        the same ``(binding, session_id)`` renews the TTL in O(1) without
        spawning a second bridge or runtime.
        """
        if self._closed:
            raise DaemonRetiring("desktop session pool closed")
        self.assert_admitting()
        clamped_ttl = max(RESIDENT_PIN_MIN_TTL_S, min(float(ttl_s), RESIDENT_PIN_MAX_TTL_S))
        replaced: _ResidentPin | None = None

        async with self._resident_lock:
            if self._closed or self.retiring_probe():
                raise DaemonRetiring("desktop daemon retiring")
            existing = self._resident_pins.get(binding)
            if existing is not None and not existing.released:
                if existing.session_id == session_id:
                    now_mono = time.monotonic()
                    now_wall = time.time()
                    existing.ttl_s = clamped_ttl
                    existing.expires_at = now_mono + clamped_ttl
                    existing.expires_at_wall = now_wall + clamped_ttl
                    if existing.heartbeat_task is None or existing.heartbeat_task.done():
                        existing.heartbeat_task = asyncio.create_task(
                            self._resident_heartbeat(existing)
                        )
                    pin_to_refresh = existing
                else:
                    self._resident_pins.pop(binding, None)
                    existing.released = True
                    replaced = existing
                    pin_to_refresh = None
            else:
                active_count = sum(1 for p in self._resident_pins.values() if not p.released)
                if active_count >= RESIDENT_PIN_MAX_ACTIVE:
                    raise ValueError(
                        f"resident pin limit reached ({RESIDENT_PIN_MAX_ACTIVE} active bindings)"
                    )
                pin_to_refresh = None

        if replaced is not None:
            await self._teardown_resident_pin(replaced, cancel_heartbeat=True)

        if pin_to_refresh is not None:
            warm_state = await self._assert_resident_watch_and_warm(pin_to_refresh.bridge)
            return self._resident_payload(pin_to_refresh, warm_state=warm_state)

        stack = contextlib.AsyncExitStack()
        try:
            bridge = await stack.enter_async_context(self.session(session_id, read=True))
        except BaseException:
            await stack.aclose()
            raise

        now_mono = time.monotonic()
        now_wall = time.time()
        pin = _ResidentPin(
            binding=binding,
            session_id=session_id,
            bridge=bridge,
            stack=stack,
            expires_at=now_mono + clamped_ttl,
            expires_at_wall=now_wall + clamped_ttl,
            ttl_s=clamped_ttl,
        )
        displaced: _ResidentPin | None = None
        async with self._resident_lock:
            # Re-verify pool, retirement, bridge presence, and active cap after
            # awaiting session() so a concurrent close()/forget()/retire never
            # leaks a bridge or spawns an orphan heartbeat task.
            if self._closed or self.retiring_probe():
                await stack.aclose()
                raise DaemonRetiring("desktop daemon retiring")
            if session_id not in self.bridges or bridge._closing:
                await stack.aclose()
                raise KeyError(session_id)
            prev = self._resident_pins.get(binding)
            if prev is None or prev.released:
                active_count = sum(1 for p in self._resident_pins.values() if not p.released)
                if active_count >= RESIDENT_PIN_MAX_ACTIVE:
                    await stack.aclose()
                    raise ValueError(
                        f"resident pin limit reached ({RESIDENT_PIN_MAX_ACTIVE} active bindings)"
                    )
            else:
                prev.released = True
                displaced = prev
            bridge._resident_pins_count += 1
            self._resident_pins[binding] = pin
            pin.heartbeat_task = asyncio.create_task(self._resident_heartbeat(pin))

        if displaced is not None:
            await self._teardown_resident_pin(displaced, cancel_heartbeat=True)

        try:
            warm_state = await self._assert_resident_watch_and_warm(bridge)
        except BaseException:
            async with self._resident_lock:
                if self._resident_pins.get(binding) is pin:
                    self._resident_pins.pop(binding, None)
                pin.released = True
            await self._teardown_resident_pin(pin, cancel_heartbeat=True)
            raise
        return self._resident_payload(pin, warm_state=warm_state)

    async def unpin_resident(self, binding: str = "default") -> dict[str, Any]:
        """Release the resident pin for ``binding`` idempotently."""
        async with self._resident_lock:
            pin = self._resident_pins.pop(binding, None)
            if pin is None or pin.released:
                return {"released": False, "binding": binding, "session_id": None}
            pin.released = True
        await self._teardown_resident_pin(pin, cancel_heartbeat=True)
        return {"released": True, "binding": binding, "session_id": pin.session_id}

    def resident_info(self, binding: str = "default") -> dict[str, Any] | None:
        """Return live resident lease status for ``binding``, or ``None`` if unpinned."""
        pin = self._resident_pins.get(binding)
        if pin is None or pin.released or time.monotonic() >= pin.expires_at:
            return None
        remote = pin.bridge.remote
        warm_state: Literal["warm", "warming"] = (
            "warm" if remote is not None and not remote.is_cold else "warming"
        )
        return self._resident_payload(pin, warm_state=warm_state)

    async def _unpin_resident_session(self, session_id: str) -> None:
        """Release every resident pin targeting ``session_id``."""
        matching: list[_ResidentPin] = []
        async with self._resident_lock:
            for binding, pin in list(self._resident_pins.items()):
                if pin.session_id == session_id:
                    self._resident_pins.pop(binding, None)
                    if not pin.released:
                        pin.released = True
                        matching.append(pin)
        for pin in matching:
            await self._teardown_resident_pin(pin, cancel_heartbeat=True)

    async def forget(
        self,
        session_id: str,
        *,
        terminal_frame: tuple[str, dict[str, Any]] | None = None,
    ) -> bool:
        """Drop a removed conversation's resident bridge; True if one existed.

        WHY A SESSION EVER HAS TO BE FORGOTTEN (desktop QA round 2, PR #390):
        ``session()`` hands out a RESIDENT bridge without re-checking the
        directory — that lookup is the expensive half of every read (see
        ``docs/evidence/session-load-central-cache``) — so a conversation this
        process had already opened kept answering ``sessions.get``, ``/history``
        and ``/mcp`` with 200 after its directory was deleted. Measured: the
        deleting daemon answered 200 where a FRESH one answered 404 for the same
        store, so a client that reloaded onto the removed id never saw the 404 its
        tombstone is written against. The delete is the only event that makes
        residency wrong, so it is the only caller.

        CLOSED AS WELL AS DROPPED, and the order matters: dropping the reference
        alone would leave the bridge's facade, subscribers and (after a watch
        beat) its lease running with nothing able to reach them — an orphan that
        this pool's own ``close()`` would no longer find, which is the leak this
        method exists to avoid as much as the wrong 200. The close is awaited
        AFTER the pool lock, because it takes the BRIDGE's lock and this pool's
        lock is held for frames only.

        The single-flight lookup is dropped with the bridge: a locate still in
        flight was started for a directory that is now gone, and leaving it in
        place would hand its answer to a later caller.
        """
        await self._unpin_resident_session(session_id)
        self._forget_prewarm_state(session_id)
        async with self.lock:
            bridge = self.bridges.pop(session_id, None)
            self._locate_flights.pop(session_id, None)
        self.bump_list_epoch()
        # An evicted bridge of this id is as much an orphan as a resident one: the
        # directory is gone, so its facade must be gone before this returns.
        await self._await_retired(session_id)
        if bridge is None:
            return False
        await bridge.close(terminal_frame=terminal_frame)
        return True

    async def _refuse_deleted_temporary(self, session_id: str) -> None:
        """Answer a reaped temporary chat's tombstone BEFORE any residency is used.

        The temporary pass removes a directory from whichever process hosts the
        sweeper (this one, the phone daemon or a TUI), so nothing tells THIS
        pool's resident bridge that it went -- the explicit delete's
        :meth:`forget` has no counterpart there. Without this check a resident
        bridge kept answering snapshot/history/events 200 for a removed chat,
        and ``watch``/``warm``/``events`` re-spawned a runtime that recreated
        the directory, after which the tombstone could never be read again.
        So the door asks first and :meth:`forget`\\ s the bridge, the same
        close-and-drop an explicit delete performs. A draft id is skipped: it
        has no directory by design and was never a reaped session.
        """
        if session_id in self.drafts or (self.root / "sessions" / session_id).exists():
            return
        from local_operator.session.temporary import CODE_DELETED, deleted_at

        stamp = await run_open_meta(self._executors, deleted_at, self.root, session_id)
        if stamp is None:
            return
        await self.forget(session_id)
        raise TemporaryRefusal(CODE_DELETED, session_id, deleted_at=stamp)

    async def close(self) -> None:
        self._closed = True
        timer = self._prewarm_timer
        self._prewarm_timer = None
        if timer is not None:
            timer.cancel()
        self._prewarm_candidates.clear()
        self._prewarm_focus_ids.clear()
        self._prewarm_reasons.clear()
        self._cold_open_focus.clear()
        self._listed_ids = ()
        self._listed_ids_complete = True
        self._locate_cache.clear()
        warm_tasks = list(self._history_warm_tasks)
        self._history_warm_tasks.clear()
        for task in warm_tasks:
            task.cancel()
        if warm_tasks:
            await asyncio.gather(*warm_tasks, return_exceptions=True)
        self._warm_facades.clear()
        self._warm_priorities.clear()
        self._warm_focus_at.clear()
        self._warm_evicted_at.clear()
        self._viewed_session = None
        self._recent_views.clear()
        prewarm_task = self._prewarm_task
        self._prewarm_task = None
        if prewarm_task is not None and prewarm_task is not asyncio.current_task():
            prewarm_task.cancel()
            with contextlib.suppress(BaseException):
                await prewarm_task
        disposals = list(self._warm_disposals)
        self._warm_disposals.clear()
        if disposals:
            await asyncio.gather(*disposals, return_exceptions=True)
        async with self._resident_lock:
            pins = list(self._resident_pins.values())
            self._resident_pins.clear()
            for pin in pins:
                pin.released = True
        for pin in pins:
            await self._teardown_resident_pin(pin, cancel_heartbeat=True)
        inflight: list[asyncio.Task[Any]] = [task for _, _, task in self._inflight_lists.values()]
        self._inflight_lists.clear()
        self._list_page_cache.clear()
        await self._peer_refresher.close()
        for fl in self._inflight_searches.values():
            fl.cancel.set()
            inflight.append(fl.task)
        self._inflight_searches.clear()
        for task in inflight:
            task.cancel()
        if inflight:
            await asyncio.gather(*inflight, return_exceptions=True)
        await asyncio.gather(*(bridge.close() for bridge in self.bridges.values()))
        self.bridges.clear()
        retiring = list(self._retiring_bridges.values())
        if retiring:
            await asyncio.wait(retiring)
        await self.attention_coordinator.close()
        # Every bridge is gone, so no open can await a build any more; drop the
        # queued ones rather than let the interpreter's exit join run them.
        shutdown_snapshot_pool()

        # The lazy process-wide lanes these reads start go with the host too, so a
        # serve stop (or a closed TestClient) leaves no worker still running
        # reads nobody will await: ``open_io``'s unbound parse lane and blocking
        # lane and the auth tier lane (imported here, not at module load, to
        # keep this module's import graph free of the providers package). All
        # restart lazily on next use.
        open_io.shutdown_fallback_pool()
        # The blocking lane is the one lane that is JOINED, not dropped: a call
        # already running there can be a credential rotation on the wire whose
        # replacement token must land on disk (``cold_model``'s resolve), so
        # serve stop waits for the offloads that started and only drops the
        # ones still queued behind them.
        open_io.shutdown_blocking_pool(wait=True)
        from local_operator.providers.auth_store import shutdown_selection_lane

        shutdown_selection_lane()


async def cloud_facade_for_session(
    session_id: str,
    *,
    root: Path | None = None,
    client: Any = None,
) -> Any:
    """Open a cloud-backed `AttachedSession` facade (Mongo mirror hydrate only)."""
    from local_operator.server.utils.cloud_facade import open_cloud_facade

    return await open_cloud_facade(session_id, client=client, config_dir=root)
