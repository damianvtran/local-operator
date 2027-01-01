"""Full-fidelity remote session facade for a follower TUI (protocol v5).

``AttachedSession`` implements the same :class:`SessionProtocol` the standard
``OperatorApp`` already consumes. Durable history comes from the transcript;
live rendering comes from the owner's raw ``AgentEvent`` relay; every mutation
goes back over the authenticated loopback control socket. The app therefore
hosts its normal transcript, tool cards, composer, slash registry and gate
widgets. There is no attach-specific UI and no inverse-folding of the phone
projection.

Connection loss is plumbing, not a user decision. The facade silently
re-discovers a replacement owner or attempts the normal resume factory. The
existing sole-writer lease arbitrates simultaneous followers: one becomes the
owner, losers observe ``SessionLeaseHeldError`` and redial the winner. The app
installs a takeover callback at adoption so the winning real Session replaces
this facade without clearing the painted transcript.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import math
import os
import re
import shlex
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Literal, TypedDict, cast

if TYPE_CHECKING:
    import concurrent.futures

from local_operator.harness.approval import ApprovalGate
from local_operator.harness.approval import ask_approval as call_approval_gate
from local_operator.harness.bridge_egress import (
    BridgeTaintLatch,
    card_notice_kind,
    requires_person,
)
from local_operator.harness.message_types import PEER_MESSAGE_MESSAGE_TYPE
from local_operator.harness.rows import is_harness_chrome, is_harness_notice_row
from local_operator.harness.types import (
    EFFORT_CHOICE_UNSET,
    AgentEndEvent,
    AgentEvent,
    AgentMessage,
    AgentStartEvent,
    AskOption,
    AskQuestion,
    AskUserFn,
    CompactionEndEvent,
    CompactionStartEvent,
    ComputerHudDisplayEvent,
    ComputerTurnSettledEvent,
    ComputerWorkerEscalationEvent,
    ComputerWorkerEscalationResolvedEvent,
    CustomMessage,
    EventHandler,
    HistoryDeltaEvent,
    ImageContent,
    Message,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    ModelChangeEvent,
    ModelSpec,
    NoticeEvent,
    PeerMessageDeliveredEvent,
    ReasoningDeltaEvent,
    RetryEndEvent,
    RetryStartEvent,
    SteeringDeliveredEvent,
    SubagentEndEvent,
    SubagentProgressEvent,
    SubagentStartEvent,
    SupplementProgressEvent,
    ToolCallComposeEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
    ToolResult,
    TurnEndEvent,
    TurnStartEvent,
    Usage,
    WakeDeliveredEvent,
)
from local_operator.i18n.keys import session_remote_peek as _srp
from local_operator.i18n.keys import tui_notices as _nt
from local_operator.i18n.messages import Msg, render_resolved
from local_operator.incidents import format_cut_off_notice
from local_operator.mobile.attach_client import (
    MOVED_REASON,
    QUEUED_DETAIL,
    RETIRING_REASON,
    STOPPED_REASON,
    AttachClient,
    find_runtime_record,
    is_bind_failed_reason,
)
from local_operator.mobile.types import (
    SLASH_ACTION_RECEIPTS,
    ContinuationCommand,
    PendingRequest,
    SessionRecord,
)
from local_operator.profile_actions import ProfileActionReply
from local_operator.providers.local import LOCAL_PROVIDER_IDS
from local_operator.session import open_io, open_trace
from local_operator.session.attachments import AttachmentStore, store_for_transcript_dir
from local_operator.session.cold_metadata import (
    ColdMetadata,
    read_cold_metadata,
    safe_metadata_path,
    witness_for,
    write_cold_metadata,
)
from local_operator.session.cold_model import (
    resolve_context_metadata,
    synthesise_cold_state,
)
from local_operator.session.errors import (
    ApprovalDetailReviewRequired,
    MoveIndeterminate,
    OperatorAuthorityRequired,
)
from local_operator.session.frontend_state import (
    FRONTEND_CAPABILITY,
    FRONTEND_CHECKPOINT_CUSTOM_TYPE,
    FrontendModelSpec,
    FrontendRevision,
    FrontendSessionState,
    FrontendStateStore,
    FrontendSync,
    FrontendUpdate,
    FrontendUsage,
    JobState,
    MonitorState,
    PublicStateView,
    SnapshotJobs,
    SnapshotMcpManager,
    SnapshotMonitorScheduler,
    SnapshotSubagentComms,
    SnapshotWakeScheduler,
    WakeState,
    _fold_goal_status,
    _fresh_usage,
    _reading_pair,
    effective_identity_for,
    freeze_new_store_state,
)
from local_operator.session.history_window import (
    DISPLAY_HISTORY_BYTES,
    DISPLAY_HISTORY_MESSAGES,
    DisplayHistoryWindow,
)
from local_operator.session.inline_ui import (
    inline_ui_image_grid_opt_in,
    inline_ui_provider_login_opt_in,
)
from local_operator.session.model_selection import (
    SelectionReading,
    StoredModelSelection,
)
from local_operator.session.naming import ConversationName

#: The mesh's ONE injection point into this facade (§3.1). Imported from
#: ``session/owner.py`` rather than from ``network/`` on purpose: the seam must
#: import without the network package, because this module is built on the CLI
#: startup path for every ``lop`` invocation, mesh or not.
from local_operator.session.owner import SessionOwner, SessionSeed, owner_for
from local_operator.session.protocol import (
    CompactionOutcome,
    GateUndeliveredHandler,
    RuntimeLocality,
    unanswered_tail_call_ids,
)
from local_operator.session.replay_cache import (
    ColdReplay,
    ReplayKey,
    build_cold_replay,
    build_cold_tail_metadata,
    cached_replay,
    load_cold_replay,
    replay_key,
)
from local_operator.session.restored_rows import resolve_restored_rows, roster_records
from local_operator.session.runtime.inbox import SPOOL_RECEIPT_PROMPT
from local_operator.session.runtime.types import (
    JOURNAL_ORDER_EVENT,
    drain_phrase_for_frame,
)
from local_operator.session.spend import (
    SESSION_SPEND_CUSTOM_TYPE,
    SessionSpend,
    SpendBoundary,
    owns_total,
    spend_boundary,
)
from local_operator.session.transcript import (
    ATTACHMENT_KEY,
    ATTACHMENT_MISSING,
    Transcript,
)
from local_operator.session.usage_seed import (
    denominator_window,
    reading_identity,
    reading_window,
)
from local_operator.session_lease import SessionLeaseHeldError

logger = logging.getLogger(__name__)


def operator_ask_kwargs(method: Any) -> dict[str, Any]:
    """``{"operator_ask": True}`` when ``method`` takes it, else ``{}``.

    The opt-in that lets ``AttachClient`` present its capability proof on an ask
    answer (``AttachClient.authority_proof``). Probed rather than always passed
    so a reduced client double, or a client from before the keyword, is still
    called with exactly the shape it always took.
    """
    try:
        return (
            {"operator_ask": True} if "operator_ask" in inspect.signature(method).parameters else {}
        )
    except (TypeError, ValueError):
        return {}


def operator_chat_kwargs(method: Any) -> dict[str, Any]:
    """``{"operator_message": True}`` when ``method`` takes it, else ``{}``.

    The opt-in that lets ``AttachClient`` present its capability proof on a
    prompt/steer frame, so the runtime may record the operator's own chat
    message as their verified surface (``asks/surfaces.chat_answer_surface``).
    Probed like :func:`operator_ask_kwargs`: a reduced client double, or a
    client from before the keyword, is still called with exactly the shape it
    always took.
    """
    try:
        return (
            {"operator_message": True}
            if "operator_message" in inspect.signature(method).parameters
            else {}
        )
    except (TypeError, ValueError):
        return {}


def _settings_notice(message: Msg, *, kind: Literal["info", "error"]) -> NoticeEvent:
    """A viewer-local notice about this viewer's own settings switch.

    Same envelope rule as the owner's notices (``session._notice``): ``text``
    pinned to ``en`` and ``code``/``params`` carried, so a locale-aware viewer
    re-renders it in the active language from the catalogue id. Pinned rather
    than rendered here because this package's envelopes are policed as
    possibly persisted (``tests/unit/i18n/test_envelope_locale_ratchet.py``).
    """
    body = message.envelope(locale="en")
    return NoticeEvent(text=body["text"], code=body["code"], params=body["params"], kind=kind)


#: User-facing refusal for a routed slash submitted while the owner is being
#: recovered. One string, formatted with the command, so every seam that can
#: race the gap says the same thing — never the transport's ``not attached``.
_RECONNECTING_SLASH_NOTICE = "session is reconnecting; try /{command} again in a moment"

#: The id :meth:`AttachedSession.queued_steering` substitutes when a wire item
#: carries none — an owner too old to put ``id`` on its queued-steer rows.
#:
#: EXPORTED rather than inlined because it is not an identity, and consumers
#: have to be able to say so. The TUI's Esc-recall matches the queue by id
#: (``OperatorApp._recall_queued_steers``), and this one value names EVERY
#: id-less entry — so a consumer that cannot tell the placeholder from a real
#: id could unsend one message while handing the composer another's text. A
#: hard-coded copy of the string on the far side is one rename away from
#: silently not matching, which is the same defect with no symptom.
UNIDENTIFIED_STEER_ID = "remote-steer"

#: The action receipts an ``AttachedSession`` client DECLARES in its attach auth
#: frame — the whole vocabulary, because every viewer on this facade renders the
#: receipt and submits its ``request`` itself (see the dial site below).
#:
#: A NAMED declaration rather than ``list(SLASH_ACTION_RECEIPTS)`` inlined at the
#: dial site, because the declaration is read in TWO directions and only one of
#: them is this file. The runtime reads it to decide whether to stand down
#: (``runtime_must_complete``), and the desktop route reads it to decide whether
#: the submit is ITS to make (``routes/desktop_sessions.py::
#: desktop_viewer_must_submit``). Inlining the same expression in one place left
#: the other reading the VOCABULARY instead, which made "did this client declare
#: it" a question with no possible answer but yes — the inert clause review round
#: 2 (NIT-1) measured. Read from here, a client kind that ever declares a SUBSET
#: narrows both sides together instead of double-submitting.
ATTACHED_SLASH_CONSUMERS: tuple[str, ...] = SLASH_ACTION_RECEIPTS

#: How long a VIEWER chases a vanished runtime before unbinding and going cold.
#: A runtime exits by design when it has nothing left to do, so owner loss is
#: usually not a crash at all — but a restart after a `kill -9` publishes a new
#: record within a second or two, so the window has to be wide enough to catch
#: that before concluding nothing is coming. Only the viewer path uses it; the
#: legacy attach path still recovers by taking over (see ``_can_go_cold``).
COLD_FALLBACK_S = 8.0

#: The budget a READ gives an existing owner to deliver canonical state before
#: the read serves the durable facade cold.
#:
#: A read is not an action a user is waiting on, which is why this is neither
#: ``FRONTEND_SYNC_FOREGROUND_S`` (15 s — the envelope for a command the user
#: just submitted) nor ``COLD_FALLBACK_S`` (8 s — the point at which a VIEWER
#: concludes owner loss and ends an in-flight turn locally with a named
#: ``owner-lost`` cut-off). Paying either on every panel open is exactly the
#: 15-17 s REFUSAL the read never needed: ``bridge.snapshot()``/``history()``
#: already serve the durable answer with no owner at all, in the same process,
#: on the same session directory. 2.0 s is the number this codebase already uses
#: for "one socket round trip plus the leg's own work" against a 15 s caller
#: deadline (``_ADMISSION_ACK_BOUND_S``, routes/desktop_sessions.py). A healthy
#: owner lands the welcome and the sync inside it by three orders of magnitude;
#: a stalled one does not, and the read does not care.
READ_ATTACH_BUDGET_S = 2.0

#: How long a READ-mode attach trusts a peer's "no owner" answer — a locate that
#: came back ``(None, None)`` — before dialling the peer's registry again.
#:
#: THE DIAL THIS REMOVES IS PER SIBLING-READ, NOT PER BOOT. One conversation
#: open fires several reads at once (the app's own burst), and each used to ask
#: the peer for an owner record — a mesh round trip apiece — while
#: ``_remote_history``'s own retry asked AGAIN inside the same open, immediately
#: after the acquire's attempt had just answered. 2.0 s is
#: ``READ_ATTACH_BUDGET_S``'s own number: long enough that one burst or a
#: same-second reopen shares a single answer, short enough that a runtime engaged
#: elsewhere — a spawn takes seconds — is dialled by the first open after the
#: window. Inside the window a read serves the STORED page without asking, by
#: design: the page is the durable complete answer either way, and the window is
#: shorter than an engage's own spawn latency, so what it can delay is the LIVE
#: cue, never content. Only the ``(None, None)`` arm is memoized: ``(None, pid)``
#: is the bind loop's retry state and keeps dialling.
NO_OWNER_MEMO_S = 2.0

#: How long a desktop READ route waits for its (background) attach before it
#: answers from the durable facade.
#:
#: ``READ_ATTACH_BUDGET_S`` still bounds the ATTEMPT; this bounds only how much of
#: it the first paint pays. The attempt runs as a single-flight task on the
#: bridge (``DesktopSessionBridge.acquire``), so a read that outlives this grace
#: answers cold and the attach lands behind it as the rollover frame the renderer
#: already consumes. Before this split every snapshot/``/history``/``/events`` of a
#: busy owner paid the full 2 s (4 s when two reads serialised on the bridge lock,
#: and 17-20 s behind a control attach — measured with a SIGSTOPped runtime).
#:
#: 50 ms, not 150: the original rationale assumed p99 healthy local attaches
#: land in 10-30 ms, but the live desktop log refutes it. Across 68 slow opens
#: that ran the gate, 65 (96%) outran a 150 ms grace with ``attach_landed=0`` and
#: only 3 landed (65.8 ms, 122.8 ms, and 28050.7 ms inside a loop stall). The
#: un-landed path pays the grace in full on the first paint while the owner's
#: own on-loop bind wait sits ahead of the off-loop fallback, so 150 ms bought
#: almost nothing and cost every cold open 150 ms. At 50 ms a landed attach
#: still arrives in Frame 1; one that misses lands behind the cold frame through
#: the existing late-landing machinery (``_read_attach_settled`` ->
#: ``frontend.replace``), and the adaptive out-run ledger already skips the wait
#: for 45 s after a miss (``ADAPTIVE_ATTACH_GRACE_QUIET_S``). A wedged or
#: SIGSTOPped owner still degrades to a cold frame well inside the operator's
#: 300 ms open budget.
READ_FIRST_FRAME_GRACE_S = 0.05

#: The whole envelope a DESKTOP CONTROL call (``/warm``, ``/messages``, every
#: control route) gives an EXISTING owner to welcome and sync before it is told
#: the runtime is busy.
#:
#: Not ``FRONTEND_SYNC_FOREGROUND_S``: that 15 s is the TUI's envelope for a user
#: watching a slash command in a terminal, and the TUI's own redial arithmetic
#: derives from it (``tui/app.py``), so it stays. The desktop renderer instead
#: cuts every control call at 20 s (``DESKTOP_CONTROL_DEADLINE_MS``) and, before
#: this, a live-but-silent owner consumed 15 s of that on the welcome alone and
#: then answered a generic 503 at 15.0-15.7 s. A healthy owner welcomes and syncs
#: in tens of milliseconds, so 3 s only ever expires against an owner whose loop
#: is genuinely not answering — and the answer it produces is the typed
#: ``RuntimeUnresponsiveError``, which the route turns into a RETRYABLE
#: ``runtime_busy`` refusal. Retrying is safe: admissions are at-most-once by the
#: receipt journal, keyed by the client's request id.
#:
#: Scoped to ``surface == "desktop"`` (see ``_foreground_envelope``); every other
#: surface keeps the historical envelope.
DESKTOP_CONTROL_ATTACH_S = 3.0

#: Total control-connection deadline for queued-ask mutations (dial + recovery
#: wait + bounded retry across transient owner rotation). Well inside the
#: desktop renderer's 20 s per-op deadline while giving an in-flight recovery
#: or owner rotation room to settle instead of firing an upfront 503.
DESKTOP_ASK_CONTROL_DEADLINE_S = 6.0
_DESKTOP_ASK_CONTROL_ATTEMPTS = 2
_DESKTOP_ASK_CONTROL_RETRY_YIELD_S = 0.15
#: Runtime capability token advertising the dedicated ask control lane
#: (``conn.ask_chain`` + unchained live gate answers) on ``SessionRecord``.
ASK_LANE_CAPABILITY = "ask-lane-v1"


def _ask_record_key(record: Any) -> tuple[Any, ...]:
    """Identify one located owner record across bounded ask-control retries."""
    pid = getattr(record, "pid", None)
    port = getattr(record, "control_port", None)
    if pid is not None or port is not None:
        return (pid, port)
    return (id(record),)


#: How long a read's RETAINED dial may wait for its canonical sync before the
#: socket is abandoned.
#:
#: :meth:`AttachedSession._retain_unsynced_dial` keeps an authenticated-but-
#: unsynced dial alive so a sync that lands after the read's budget still
#: installs state and publishes the rollover the renderer already handles. It
#: cannot be kept indefinitely: an attach socket is a residency term of the
#: runtime's own exit predicate (see the conditions below), so a viewer that
#: has given up must stop holding an 82 MB process resident. This is the hard
#: deadline after which the client is closed and the runtime's attach slot is
#: given back. That slot is a residency term only FOR A VISIBLE PANEL, which is
#: worth stating because it is narrower than "an attach socket":
#: ``runtime.server.attach_clients`` counts a ``kind == "attach"`` client and
#: then, for a desktop surface, only while its lease is live AND
#: ``desktop_visible or desktop_can_notify``. So a retained dial from a visible
#: panel pins the runtime — the case this deadline exists for — and one from a
#: background read holds nothing (while still occupying an ``ATTACH_MAX_CLIENTS``
#: slot). The deadline is right either way; the sentence is narrower than it read.
SYNC_LANDING_DEADLINE_S = 30.0

#: The most raw-ID ordinals one attachment retains from owner order wakes.
#:
#: Mirrors the owner-side correction staging bound (4096): overflow INVALIDATES
#: the whole retained domain rather than growing without end, because a silently
#: partial map under a packet-level generation claim would over-release rows the
#: owner never attested (see ``AttachedSession._note_source_wake``).
SOURCE_ORDINALS_CAP = 4096

#: How long the DIAL path waits for a desktop presence re-assert's ack.
#:
#: Best-effort, exactly like the event-mute re-assert five lines above it on the
#: same path: the presence lease's own TTL (``DESKTOP_WATCH_LEASE_S``, 45 s) and
#: the renderer's next 15 s beat repair a lost assertion, and a READ must not be
#: refused because a presence hint went unacknowledged. Bounded so a wedged
#: owner cannot hold a redial open for the full ``ACK_TIMEOUT_S`` (15 s) over an
#: optimisation. A caller that brought a deadline of its own (a read) clamps
#: this further — see ``_dial``.
_DESKTOP_WATCH_ACK_BOUND_S = 5.0

#: The SECOND bound on recovery used to live here: ``RECOVERY_GIVE_UP_S = 2 *
#: HEARTBEAT_TIMEOUT_S`` (90 s), for the LIVE-BUT-SILENT owner — a record is
#: found on every pass, the socket accepts, the canonical sync never lands.
#:
#: DELETED, and the reason matters: it was one bound too many, and it bounded
#: the wrong thing. Whatever the registry would eventually conclude about that
#: owner, the VIEWER has already concluded it at ``COLD_FALLBACK_S`` — that is
#: where the in-flight turn is ended locally with a named ``owner-lost``
#: cut-off. What the 90 s then bought was 82 more seconds of ``_recovering``,
#: which REFUSES ``/model``, ``/goal``, ``/rename``, ``/effort``, ``/compact``,
#: ``/fork`` and ``/credential`` with ``_RECONNECTING_SLASH_NOTICE`` and PARKS
#: ``prompt`` silently on ``_runtime_ready`` with no message, no spinner
#: resolution and no advice. Measured with a discoverable-but-silent owner: the
#: verdict landed at t+8.1 s, the user typed at t+8.6 s, and the message was
#: served at t+50.4 s — 41.75 s of ``streaming=True, recovering=True`` and
#: nothing on screen (UX round 1, U2).
#:
#: What it did NOT buy was the chase. The exit is COLD AND REBINDABLE rather
#: than failed (``_give_up_recovery`` sets ``_can_go_cold`` before ``_go_cold``:
#: the transcript stays, ``_runtime_ready`` is set, and the next action
#: re-engages through ``_ensure_bound`` against that very same record), so a
#: released caller re-dials what the loop was dialing, and a released prompt is
#: served or reports its failure instead of parking. Nor can the early release
#: double-bind or double-spawn: ``engage_runtime`` short-circuits on a
#: discoverable record and otherwise waits rather than spawning while a live pid
#: holds the lease.
#:
#: So the rule is now ONE rule for every arm that has not produced a usable
#: runtime — no-record and record-seen alike — and it is the cold window that a
#: runtime restarting after ``kill -9`` has to republish in anyway. A successor
#: that IS coming is still caught: the loop reattaches the moment a record it
#: can use appears, and the give-up's own rebind catches a slower one.

#: Backoff ceiling for ``_recover_runtime``'s DIAL-FAILURE arm specifically.
#:
#: That arm ``continue``s, which skips the sleep at the bottom of the loop, so
#: its own ``sleep(delay)`` is the only pacing on the path — the ceiling has to
#: move here and nowhere else. It matters for the FAST-FAILURE owner shape (a
#: socket that accepts and then rejects the welcome), measured at 2.33 accepted
#: connections/second. Against ``ATTACH_MAX_CLIENTS`` with LRU eviction that is
#: a real cascade: every slot this loop takes evicts a legitimate client, the
#: prior art being the 272-eviction burst documented on
#: ``_discard_rejected_client``. 2.0 s cuts the worst-case slot-take rate ~4x
#: while keeping the first four retries inside ~1 s, which is the window a
#: runtime restarting after ``kill -9`` actually republishes in.
#:
#: DELIBERATELY DIVERGED from ``_BIND_RETRY_DELAY_CAP_S``, whose comment says
#: the two backoff shapes were copied from each other on purpose. They are no
#: longer the same shape and must not be re-unified: ``_bind_under_lock`` is
#: bounded to ``_BIND_RETRY_ATTEMPTS`` inside a wall-clock budget, so it cannot
#: storm and a longer cap there would only add latency a user sits through.
#: This loop is bounded in wall-clock but not in attempts, so its ceiling is
#: what limits the rate.
_RECOVERY_DIAL_CAP_S = 2.0

#: Loop turns granted after a sync wall-clock expiry BEFORE the expiry is
#: believed. This is the load-bearing half of the fix for the false timeout,
#: and it is a turn count rather than a duration on purpose.
#:
#: ``asyncio.wait_for`` compares against a WALL clock, so if the VIEWER's own
#: loop is blocked past the deadline — a Textual repaint, a GC pause, or plain
#: CPU starvation — the timeout fires on the next turn regardless of whether
#: the frame already arrived on the socket. Reproduced against a deliberately
#: fast owner: frame written at 0.30 s, deadline 1.0 s, ``TimeoutError`` raised
#: with ``future.done() is False``, and 0.05 s later ``future.done() is True``.
#: The viewer blamed the owner for its own stall, discarded a healthy
#: connection, and the TUI printed a boot failure.
#:
#: Resolution after such an expiry costs exactly THREE bare turns (6/6 trials):
#: the pump task has to be scheduled, read the buffered line, and resolve the
#: future. 16 is ~5x that headroom. Per ``AGENTS.md`` ("bound by loop turns
#: rather than seconds — a turn count survives contention that a wall-clock
#: budget does not") this number does not need calibrating against a machine,
#: which is precisely why it is expressed in turns.
FRONTEND_SYNC_SETTLE_TURNS = 16

#: Catastrophe backstop for the canonical sync on a BACKGROUND bind (the TUI's
#: speculative mount/keystroke engage, owner recovery, the desktop proxy).
#: NOT a calibrated bound on how long a healthy owner takes — liveness decides
#: that, and every genuine failure resolves through the pump in milliseconds
#: (``_dial``'s ``on_disconnected`` fails the future with the socket's own
#: reason). This exists only so a viewer whose socket is alive but whose owner
#: will never speak fails instead of hanging forever; ``#401`` is the standing
#: reminder that a wedged loop is a real failure mode here, and ``AGENTS.md``'s
#: ``DEADLOCK_GUARD_S`` is the shape.
#:
#: Generous because nothing correct depends on its value and nobody is waiting:
#: it has to clear the 15 s-vs-45 s window in which a record still reads
#: ``live`` (``HEARTBEAT_TIMEOUT_S``) while the authoritative loop that would
#: write both the heartbeat and the sync is occupied by a turn. A 16 s stall in
#: that window reproduced the operator's exact sentence at socket level.
FRONTEND_SYNC_BACKSTOP_S = 120.0

#: The same backstop for a FOREGROUND bind — a user is watching a specific
#: command and the budgets COMPOSE, so the generous envelope must not reach
#: them. Today's worst foreground path is 30 s engage + 15 s welcome ack +
#: 15 s sync = 60 s; keeping the per-attempt sync envelope at the historical
#: 15 s and capping the whole retry loop (``_FOREGROUND_BIND_BUDGET_S``) holds
#: that at or below what it already is. A foreground caller that exhausts it
#: is not told the session failed — the runtime is alive in the background and
#: the next keystroke rejoins it.
FRONTEND_SYNC_FOREGROUND_S = 15.0

#: The envelope for a wait that BLOCKS the facade while it runs. Today that is
#: ``_recover_runtime``, whose ``_recovering`` flag refuses prompts, `/fork`,
#: `/model` and every other mutation for as long as the wait lasts, and which
#: is itself bounded by ``COLD_FALLBACK_S`` — going cold is its designed,
#: non-failing outcome, after which the next prompt re-engages through
#: ``_ensure_bound`` (with the retry below) against the very same record.
#:
#: This DIVERGES from the design note, which grouped recovery with the silent
#: background binds. Recovery is not silent: a 120 s wait here would hold the
#: whole TUI in "session is reconnecting" for two minutes AND would starve the
#: recovery loop's own cold deadline, which is checked once per pass. A short
#: envelope loses nothing, because the fallback is a cold viewer that rebinds
#: on the next keystroke rather than a lost session.
FRONTEND_SYNC_BLOCKED_S = 15.0

#: Total wall-clock a bind may spend across ALL its retry attempts, per
#: envelope. It bounds the whole loop rather than each attempt, so three
#: attempts cannot triple the wait a user sits through.
#:
#: The foreground budget is deliberately EQUAL to the single-attempt envelope,
#: which means this change adds no worst-case foreground wait at all: 15 s was
#: what a user could already sit through before it, with no retry and a boot
#: failure at the end. Retries fit inside that budget rather than extending it.
#:
#: That works because retrying only ever helps a FAST failure — a refused dial,
#: a socket that died in milliseconds, a record that moved — and those return
#: with the budget almost untouched, leaving the next attempt a full envelope.
#: The one case a retry cannot help is a genuinely silent owner, which is also
#: the only case that consumes the envelope; a second attempt there would ask
#: the same busy loop the same question and wait the same 15 s for it. So
#: spending more than one envelope on the foreground path buys nothing and
#: costs the user real time.
#:
#: A measured worst case, against an owner that accepts and never syncs:
#: 25.0 s over 2 attempts under an earlier 25 s budget, versus 15 s pre-fix.
#: That was a regression on exactly the path the change exists to improve.
_FOREGROUND_BIND_BUDGET_S = FRONTEND_SYNC_FOREGROUND_S
_BACKGROUND_BIND_BUDGET_S = FRONTEND_SYNC_BACKSTOP_S

#: Splitting the two envelopes is only half the guarantee. The other half is
#: ``_bind_lock``: every ``_ensure_bound`` contends for it, so a foreground
#: caller that arrives while a BACKGROUND bind holds it inherits that bind's
#: budget before it ever reaches its own. ``is_cold`` stays True for the whole
#: background bind (``_client`` is installed only after the sync), so the
#: pre-lock guard does not stop it either.
#:
#: That is the ordinary TUI startup sequence, not a corner: the mount engage
#: runs ``foreground=False`` and the user's first prompt is a foreground bind
#: arriving while it is in flight. Measured on the branch before this constant
#: existed: a foreground caller waited 134.5 s against 29.5 s pre-fix, linear
#: in the background envelope (5 s backstop -> 19.7 s, 15 -> 29.7, 30 -> 44.7,
#: 60 -> 74.7). Design §5.3 names that 165 s composition and forbids it.
#:
#: The mechanism is PREEMPTION, not a second timeout. A foreground arrival
#: publishes itself on ``_foreground_waiting`` and the in-flight background
#: bind cuts its remaining budget to this value and finishes or fails inside
#: it.
#:
#: WHAT THE YIELD COVERS. Both places a background bind can spend real time
#: while holding the lock, which is the whole of it:
#:
#: * the ENGAGE (``engage_runtime``, bounded by its own
#:   ``DEFAULT_DEADLINE_S = 30 s``), which takes this event and
#:   ``_BACKGROUND_YIELD_BUDGET_S`` as its own preemption pair; and
#: * the SYNC WAIT and its retry backoff, through ``_effective_deadline``.
#:
#: The engage half was added in review round 2 (MAJOR-1): before it, ``preempt``
#: was not computed until after the engage had returned, so a foreground caller
#: arriving during the spawn/discovery phase published on a counter nothing was
#: reading yet and inherited ``DEFAULT_DEADLINE_S`` — measured at 15.83 s
#: against an 8 s stalled engage. The advertised bound and the real one now
#: agree; do not narrow one without narrowing the other.
#:
#: Two reasons it is preemption rather than ``wait_for(lock.acquire())``:
#:
#: * Bounding acquisition alone leaves the foreground caller giving up on the
#:   lock and then having nothing to do — it cannot dial itself without
#:   reintroducing the two-engages-racing-for-one-lease bug the lock exists to
#:   prevent, and a second runtime spawned for one session is far worse than a
#:   slow bind.
#: * The background bind's work is the SAME work the foreground caller wants.
#:   Yielding the lock would throw away a dial that is already authenticated;
#:   shortening it keeps it, and if it lands the foreground caller finds the
#:   facade warm at the ``is_cold`` re-check and returns immediately.
#:
#: Sized as the backoff the background bind is allowed to keep spending once
#: someone is watching: short enough that the foreground caller's total wait
#: stays inside its own envelope's order of magnitude, long enough that a dial
#: already mid-sync gets a real chance to land rather than being discarded a
#: moment before it would have succeeded.
_BACKGROUND_YIELD_BUDGET_S = 1.0

#: Shown to the USER verbatim: the TUI relays a refused bind's text straight
#: into a notice, so this is product copy rather than an internal diagnostic.
#: It therefore names no runtime vocabulary ("owner"), and ends in the same
#: next step every sibling refusal on this seam offers, because a refusal the
#: reader cannot act on reads as a dead end (design D1, UX U1).
_MODEL_INTENT_PENDING = (
    "still starting this conversation on the model you asked for; " "try that again in a moment"
)

#: Bounded retry of the INITIAL bind. A first attempt that loses its race with
#: a retiring runtime, or that hits an owner whose loop is momentarily busy, is
#: a transient — the owner is typically answering seconds later, and before
#: this the viewer surrendered on the first ``ConnectionError`` and left the
#: session cold with a boot-failure notice. Deliberately small: the retry is
#: for a transient, not a substitute for the backstop above.
#:
#: Safe because ``_bind_to``'s failure path already calls
#: ``_discard_rejected_client`` (see its docstring for the half-bound facade
#: and the 272-eviction burst that discipline exists to prevent), so every
#: attempt starts from a clean facade and no attach slot leaks against
#: ``ATTACH_MAX_CLIENTS``. ``find_runtime_record`` is re-run per attempt so a
#: runtime that retired and respawned between attempts is picked up rather
#: than redialled at its dead pid. The backoff shape was originally copied from
#: ``_recover_runtime`` so the two redial loops behaved the same way; the CEILINGS
#: have since deliberately diverged (``_RECOVERY_DIAL_CAP_S`` is 2.0 s) and this
#: one is deliberately LEFT at 0.5. This loop is bounded to
#: ``_BIND_RETRY_ATTEMPTS`` inside a wall-clock budget, so it cannot storm attach
#: slots the way an attempt-unbounded loop can, and a longer cap here would only
#: add latency to a bind a caller is waiting on. Do not re-unify them.
_BIND_RETRY_ATTEMPTS = 3
_BIND_RETRY_INITIAL_S = 0.1
_BIND_RETRY_FACTOR = 1.7
_BIND_RETRY_DELAY_CAP_S = 0.5

_RuntimeLocator = Callable[[], tuple[SessionRecord | None, int | None]]
_PublicationWaiter = Callable[[_RuntimeLocator, float], Awaitable[SessionRecord]]

#: Backoff for RETRYING the canonical re-sync a degraded delta owes, when that
#: re-sync fails against a socket that is still up (the owner busy, a transient
#: RPC error). Retrying is not optional bookkeeping: the degraded frame consumed
#: a sequence, so the follower's gap check stays satisfied forever while its
#: canonical fields are missing whatever that frame carried. Giving up after one
#: attempt leaves a LIVE connection showing WRONG data with nothing on screen
#: saying so — strictly worse than a dropped one, which at least re-syncs on
#: reconnect.
#:
#: Retries continue while the socket is alive rather than stopping at a fixed
#: attempt count, because the debt does not expire: nothing else on a non-TUI
#: follower (``cli.py``, ``session_factory.py``, the desktop bridge) ever calls
#: ``ensure_display_current`` to notice. The CAP is what keeps that from being a
#: storm — a persistently failing owner is retried once per
#: ``_DEGRADED_RESYNC_RETRY_CAP_S``, not in a tight loop — and a dead or swapped
#: client ends it outright, since a reconnect re-syncs from scratch.
#:
#: The initial delay is deliberately not zero: the common cause of a failed pass
#: is an owner too busy to answer (the nine-subagent session that produced the
#: oversized frame in the first place), and an immediate retry asks the same
#: overloaded loop the same question.
_DEGRADED_RESYNC_RETRY_INITIAL_S = 0.5
_DEGRADED_RESYNC_RETRY_FACTOR = 2.0
_DEGRADED_RESYNC_RETRY_CAP_S = 8.0

#: What a viewer says when its socket is alive, authenticated, and the owner
#: has still not produced the canonical sync. Deliberately NOT "owner did not
#: send frontend synchronization": the viewer cannot observe what the owner
#: did or did not send, and the old sentence asserted a fault on the one path
#: where the most likely truth is a busy authoritative loop. This says what is
#: actually known.
_SYNC_UNRESPONSIVE_REASON = "the runtime is not responding"

#: The slack one answer ATTEMPT leaves for its response to travel and be painted
#: before the caller's own deadline fires. Without it the backend and the client
#: would race to the same instant and the client would win, which is the whole
#: failure `answer_gate`'s deadline exists to avoid (agent review round 1, MAJOR-1).
_ANSWER_DEADLINE_MARGIN_S = 0.5

#: The acknowledgement envelope the FIRST attempt holds back for the retry. The
#: two attempts share the caller's window, so the first is shortened by this — the
#: alternative is that the retry exists only for callers with budget to spare, and
#: the lost-ack case (the one it was written for) is the one that has least.
_ANSWER_RETRY_RESERVE_S = 2.0

#: Below this much remaining budget the retry is ABANDONED rather than shortened.
#: The owner's settle path is a loop hop, so a retry that has any real room lands
#: at once or is not going to; spending the last of the window on a second envoy
#: only pushes the answer past the client's deadline, where the disposition this
#: retry exists to deliver is exactly what gets lost.
_ANSWER_RETRY_MIN_S = 1.0

#: The floor under a single attempt's envelope, so a nearly-spent budget still
#: gives the owner's instant path an honest chance rather than a zero-length wait.
_ANSWER_ATTEMPT_FLOOR_S = 0.5


class RuntimeUnresponsiveError(ConnectionError):
    """The socket was alive and the owner did not produce the canonical sync.

    The TYPE is what a surface may act on, exactly as ``ActionableConnectionError``
    is for vetted configuration text. It says one specific thing: a runtime
    exists, this viewer reached it, and the bind ran out of its envelope while
    the authoritative loop was busy — so "it is still running, try again" is
    TRUE here and the retry is free.

    It must not be inferred from "the error was not actionable". That test is
    what shipped "it is running in the background" over three sentences where
    the runtime demonstrably was not: a deliberate ``/stop``
    (``this session was stopped``), an owner mid-reconnect, and the no-record
    case, all of which are ordinary non-actionable ``ConnectionError``s whose
    own text was the honest answer. A reassurance is a claim about state, so
    it rides the one condition that establishes it.
    """

    #: Marks this as the busy-runtime outcome, for surfaces that prefer a duck
    #: check over importing the class (the TUI reads it with ``getattr``, the
    #: same shape it already uses for ``actionable``).
    runtime_alive = True


class RuntimeBindFailedError(ConnectionError):
    """The runtime ANSWERED that it could not prepare this connection (``bind_failed``).

    The far side sends ``bind_failed`` before it closes a connection whose
    canonical state it could not produce in time (``runtime/server.py``
    ``_announce_bind_failure``): the process is alive and only this connection
    was dropped, which is what the attach client's canonical reason already says in words.
    The TYPE is new so a caller that must tell "busy" from "gone" can ask instead
    of comparing sentences: a remote ``lop network sessions --send`` reported this
    as a dial that "produced no session" and pointed at ``network doctor`` for a
    link that was up (the owner's audit showed every stream opened and none
    refused).

    Deliberately NOT ``runtime_alive``: that marker changes the TUI's notice
    register (``tui/app.py``), and this class must not move any surface that
    already handled the plain ``ConnectionError`` it replaces. The text is
    unchanged, so every existing reader prints exactly what it printed before.
    """


class DisplayHistoryTooLargeError(ConnectionError):
    """A remote owner's display page came back ``full_required`` (a SIZE verdict).

    WHY A TYPE (2026-12-07, Mac -> lop-remote-node-2): ``lop network sessions
    --peek`` of a LIVE session reads the synced display window, and a newest
    message group over the page budget (a long tool loop, or a frame over the
    socket line bound) made the owner answer ``full_required`` — the whole
    tail was refused. The pilot peek now asks for this
    type and falls back to the owner's bounded journal read (which clips each
    row) instead of matching the localized sentence. Every other reader keeps
    handling it as the plain ``ConnectionError`` it was: the text is unchanged,
    so the TUI, the desktop bridge and ``--resume`` print exactly what they
    printed before.
    """


def _sync_disconnect_error(reason: str) -> ConnectionError:
    """The error a sync wait fails with when its connection closes first."""
    if is_bind_failed_reason(reason):
        return RuntimeBindFailedError(reason)
    return ConnectionError(reason)


class OwnerReconnectingError(ConnectionError):
    """This viewer is between connections to an owner the registry still lists live.

    WHY IT EXISTS (the Aida incident, 2026-11-09): a model pick and two ask
    answers arrived while the desktop viewer was re-dialling a live, busy owner
    after its stream dropped, and were refused with a plain ``ConnectionError``
    — which the desktop control ladder (``routes/desktop_sessions.py::errors``)
    answers ``runtime_unreachable``, "Reconnect and reconcile before
    retrying". The runtime was there the whole time and a hand retry worked.

    Raised ONLY by :meth:`AttachedSession._refusal_while_reconnecting`, after
    the owner seam reported a live, non-leaving record for this session, and
    only at sites where nothing has reached the owner yet — so a resend is
    safe. ``owner_alive`` is the duck-checked mark the ladder already reads for
    ``OwnerAckTimeout``; it is deliberately NOT ``runtime_alive``, which the TUI
    reads to switch its notice register. The sentence is unchanged, so the
    TUI's copy is too.
    """

    owner_alive = True


_EVENT_TYPES: dict[str, type[AgentEvent[Any]]] = {
    cls.model_fields["type"].default: cls
    for cls in (
        AgentStartEvent,
        AgentEndEvent,
        TurnStartEvent,
        TurnEndEvent,
        MessageStartEvent,
        MessageUpdateEvent,
        MessageEndEvent,
        ReasoningDeltaEvent,
        HistoryDeltaEvent,
        ToolCallComposeEvent,
        ToolExecutionStartEvent,
        ToolExecutionUpdateEvent,
        ToolExecutionEndEvent,
        NoticeEvent,
        PeerMessageDeliveredEvent,
        WakeDeliveredEvent,
        SteeringDeliveredEvent,
        SubagentStartEvent,
        SubagentProgressEvent,
        SubagentEndEvent,
        CompactionStartEvent,
        CompactionEndEvent,
        RetryStartEvent,
        ModelChangeEvent,
        RetryEndEvent,
        SupplementProgressEvent,
        ComputerHudDisplayEvent,
        ComputerTurnSettledEvent,
        ComputerWorkerEscalationEvent,
        ComputerWorkerEscalationResolvedEvent,
    )
}


#: Delivery rank of one message-grade event within its id's lifecycle. A
#: replay at or below the delivered rank is a duplicate; anything above it is
#: the legitimate next beat of the SAME live message.
_MESSAGE_PHASE: dict[type, int] = {
    MessageStartEvent: 1,
    MessageUpdateEvent: 2,
    MessageEndEvent: 3,
}

# Only these raw events advance the desktop's live-message seed. They share
# the lifetime of the socket that supplied the seed, unlike history and notices.
_DESKTOP_LIVE_EVENTS = (
    MessageStartEvent,
    MessageUpdateEvent,
    MessageEndEvent,
    AgentStartEvent,
    AgentEndEvent,
)


def _inline_attachment_references(value: Any, store: AttachmentStore) -> tuple[Any, int]:
    """Copy ``value`` with every attachment reference inlined, or ``value`` itself.

    Same copy-on-write contract as the wire encoder's mirror on the runtime side
    (``server._reference_image_payloads``): an untouched frame is returned
    unchanged, so the common path — a frame with no reference in it, which is
    every frame from an owner running an older build — costs the traversal and
    no allocation.
    """
    if isinstance(value, dict):
        digest = value.get(ATTACHMENT_KEY)
        # The discriminant is checked for the same reason the writer checks it
        # (see ``server._reference_image_payloads``): the walk covers the whole
        # frame, and a tool's free-form payload admits a key by that name that
        # is not an image. Every reference either pass writes carries
        # ``mime_type``, so this refuses nothing a writer produced.
        if isinstance(digest, str) and (
            value.get("type") == "image" or isinstance(value.get("mime_type"), str)
        ):
            resolved = store.get(digest)
            block = {key: item for key, item in value.items() if key != ATTACHMENT_KEY}
            # ``type`` is set when the block does not carry one: the reference
            # replaces a media block, and an IMAGE block may have been encoded
            # with ``exclude_defaults``, which drops ``type`` because it IS the
            # model's default. Without it the union in ``Message.content``
            # cannot pick ``ImageContent``. An AUDIO block DOES carry its
            # discriminant — the durable encoder stamps it back (see
            # ``transcript._stamp_audio_discriminants``) — and preserving it is
            # what keeps a recording a recording: forcing "image" here would
            # hand every viewer audio bytes typed as an image.
            block.setdefault("type", "image")
            if resolved is None:
                # An unresolvable digest is ORDINARY (interrupted write, a
                # hand-pruned store) and must not raise: the block degrades to
                # an empty payload, which pydantic parses as an image with no
                # bytes and the TUI paints as its "no longer in the transcript"
                # receipt. Raising here would cost the whole attach over one
                # image.
                logger.warning("live frame references missing attachment %s", digest)
                block["data"] = ATTACHMENT_MISSING
                return block, 1
            block["data"], block["mime_type"] = resolved
            return block, 1
        moved = 0
        copied: dict[str, Any] = {}
        for key, item in value.items():
            fresh, count = _inline_attachment_references(item, store)
            moved += count
            copied[key] = fresh
        return (copied, moved) if moved else (value, 0)
    if isinstance(value, list):
        moved = 0
        items: list[Any] = []
        for item in value:
            fresh, count = _inline_attachment_references(item, store)
            moved += count
            items.append(fresh)
        return (items, moved) if moved else (value, 0)
    return value, 0


def resolve_frame_attachments(data: dict[str, Any], store: AttachmentStore) -> dict[str, Any]:
    """Inline the media a wire frame references, BEFORE it is parsed.

    WHY THIS IS A SEPARATE PASS AND NOT A PARSER HOOK. ``ATTACHMENT_KEY`` is
    deliberately not a pydantic field of ``ImageContent``, so a model built
    straight from an unresolved frame parses as an image with an EMPTY payload:
    pydantic drops the unknown key, nothing raises, and the bytes are gone with
    no error anywhere. Resolution therefore has to happen on the raw dict, ahead
    of validation — and doing it here, inside the wire callback, is also what
    keeps the desktop bridge's ``model_dump`` downstream of it on the exact
    inline-base64 shape an out-of-repo renderer already consumes.

    An owner that never externalizes (any build before the live fit pass) sends
    no ``attachment`` key at all, and this returns ``data`` itself — identity,
    not a copy — so the older-owner path pays one traversal and nothing else.
    """
    resolved, moved = _inline_attachment_references(data, store)
    return resolved if moved else data


def _keep_inline_ui_overlay(messages: Sequence[AgentMessage], envelope: object) -> None:
    if not isinstance(envelope, dict) or envelope.get("version") != 1:
        return
    overlays = envelope.get("messages")
    if not isinstance(overlays, dict):
        return
    for message in messages:
        if isinstance(message, Message) and isinstance(row := overlays.get(message.id), dict):
            # Do not repeat the whole page in each Message's private snapshot.
            message._inline_ui_overlay = {"version": 1, "messages": {message.id: row}}


def deserialize_event(data: dict[str, Any]) -> AgentEvent[Any]:
    """Rehydrate one relayed event into its concrete pydantic subclass.

    Unknown future event types remain base ``AgentEvent`` instances. The base
    allows extra fields and EventController ignores unknown types, so a newer
    owner can relay through an older follower without killing its stream.
    """
    cls = _EVENT_TYPES.get(str(data.get("type", "")), AgentEvent)
    event = cls.model_validate(data)
    if overlay := data.get("inline_ui"):
        if isinstance(event, (AgentEndEvent, HistoryDeltaEvent)):
            _keep_inline_ui_overlay(event.messages, overlay)
        elif isinstance(event, MessageEndEvent):
            _keep_inline_ui_overlay([event.message], overlay)
    return event


def _ask_question_from_pending(pending: PendingRequest) -> AskQuestion:
    """Rebuild the viewer's ``AskQuestion`` from the projected ask card.

    The wire is TOLERANT and the harness model is STRICT, so the version-skew
    reconciliation lives here rather than at either end. ``AskQuestion._shape``
    rejects ``recommended`` on a secret question (nothing to recommend), a bare
    ``persist`` (nothing to persist), and an out-of-range index — and a
    ``ValidationError`` is a ``ValueError``, which is NOT in ``_run_ask``'s
    ``except`` clause. An unguarded rebuild would therefore escape as an
    unretrieved-task traceback and the user's question would never mount, which
    is strictly worse than a missing badge. Dropping the offending marker keeps
    the card on screen.

    ``options`` arrive ALREADY HOISTED and ``recommended`` indexes them as
    received, so nothing here re-sorts or re-rotates them: doing so would move
    the badge to the wrong row.

    ``id`` fidelity is NOT restored here and cannot be: the rebuilt question
    carries the ``request_id`` the gate routes on, not the authoring
    ``AskQuestion.id`` (``OPENAI_API_KEY``), which the projection does not
    carry — ``_pending_question_ids`` maps it back on the OWNER side. So
    ``persist`` fidelity is half a faithful copy: a future viewer-side "this
    will be saved permanently" affordance would name the request id rather
    than the credential key, and needs the key carried before it can render.
    """
    try:
        return _validated_ask_question(pending)
    except ValueError:
        # The explicit guards in the helper cover the combinations a SKEWED
        # owner produces. What lands HERE is the residue: shapes the tolerant
        # wire permits and the strict model refuses. The REACHABLE one is an
        # empty option label — ``AskOptionWire.label`` has no minimum,
        # ``AskOption.label`` has ``min_length=1``, so
        # ``_projection_from_json`` accepts what ``AskQuestion`` rejects. A
        # ``ValidationError`` is a ``ValueError`` and ``_run_ask`` catches only
        # (CancelledError, RuntimeError, ConnectionError), so letting one out
        # of here means an unretrieved-task traceback and a question that NEVER
        # MOUNTS. A degraded card beats no card.
        #
        # REPAIR rather than blank the card: a free-text fallback is not
        # available on a non-secret ask (the model demands at least two
        # answers, and zero options is only legal with ``secret=True``, which
        # would MASK an answer the user meant to be read). Naming an
        # unlabelled row by its position keeps every choice on screen and
        # answerable — the answer travels by label, so a repaired label is the
        # one the owner matches on.
        logger.debug(
            "ask card %s did not satisfy AskQuestion; repairing",
            pending.request_id,
            exc_info=True,
        )
        return _repaired_ask_question(pending)


def _repaired_ask_question(pending: PendingRequest) -> AskQuestion:
    """Rebuild ``pending`` with the ONE repair that is safe to make.

    Only an empty option label is repaired, because it is the only escape a
    real owner can produce (the wire's ``AskOptionWire.label`` has no minimum,
    the model's ``AskOption.label`` has ``min_length=1``) and because a row
    with no name is unreadable anyway — naming it by position loses nothing a
    user could have acted on.

    Nothing else is "fixed" here. Inventing a second option to satisfy the
    two-answer rule would put a choice on screen the agent never offered, and
    blanking the card to a free-text ask would take away choices the agent
    DID offer. A residue that is still invalid re-raises, and ``_run_ask``'s
    ``ValueError`` arm turns it into a clean no-card instead of a traceback.
    """
    options = [
        AskOption(
            label=(
                (option.get("label", "") if isinstance(option, Mapping) else option.label)
                or f"Option {index + 1}"
            ),
            description=(
                option.get("description", "") if isinstance(option, Mapping) else option.description
            ),
        )
        for index, option in enumerate(pending.options)
    ]
    recommended = pending.recommended
    if pending.secret or not options:
        recommended = None
    elif recommended is not None and not 0 <= recommended < len(options):
        recommended = None
    return AskQuestion(
        id=pending.request_id,
        question=pending.title,
        options=options,
        secret=pending.secret,
        recommended=recommended,
        persist=pending.persist and pending.secret,
    )


def _validated_ask_question(pending: PendingRequest) -> AskQuestion:
    """The strict rebuild, split out so the fallback above has one thing to
    guard and the happy path stays readable."""
    options = [
        AskOption(
            label=(option.get("label", "") if isinstance(option, Mapping) else option.label),
            description=(
                option.get("description", "") if isinstance(option, Mapping) else option.description
            ),
        )
        for option in pending.options
    ]
    recommended = pending.recommended
    if pending.secret or not options:
        recommended = None
    elif recommended is not None and not 0 <= recommended < len(options):
        # A payload from a newer or odd owner cannot be trusted to index THIS
        # list; drop the marker rather than fail the whole card.
        recommended = None
    return AskQuestion(
        id=pending.request_id,
        question=pending.title,
        options=options,
        secret=pending.secret,
        recommended=recommended,
        persist=pending.persist and pending.secret,
    )


#: The oldest attach protocol that carries the whole frontend state: below it
#: there is no canonical full-TUI attach, and the degraded projection view was
#: deliberately deleted, so the refusal below is the whole story rather than a
#: fallback.
FRONTEND_ATTACH_MIN_PROTOCOL = 5


def frontend_attach_refusal(record: SessionRecord) -> str | None:
    """Why ``connect`` would refuse this record, or ``None`` if it would dial.

    ONE RULE, TWO CALLERS. ``connect`` refuses on it; a caller that has to
    decide whether a failed connect is worth RETRYING must ask the same
    question of the same record. The question matters because the two failure
    classes want opposite handling: a capability or protocol gap is a STATIC
    property of the owner, so every redial raises the identical refusal and a
    budget spent on it is a longer way to the same sentence, while the
    transient failures (a socket that is not there yet, an owner that is not
    answering) are exactly what a budget is for.

    Extracted rather than restated at the far side, because a copy of this
    version test is one protocol bump away from disagreeing with the guard it
    mirrors — and the disagreement would be silent, since both spellings would
    keep compiling.
    """
    if FRONTEND_CAPABILITY not in record.capabilities:
        return (
            f"owner lacks {FRONTEND_CAPABILITY}; canonical full-TUI attach needs "
            f"protocol >= {FRONTEND_ATTACH_MIN_PROTOCOL}"
        )
    if record.protocol < FRONTEND_ATTACH_MIN_PROTOCOL:
        # Its own clause, because "lacks <capability>" is FALSE here: the owner
        # announces the capability and is merely too old a protocol to attach
        # canonically. `lop --resume` prints this sentence to the user (#1474,
        # review round 2, N1), so it has to name the gap that actually exists.
        return (
            f"owner runs protocol v{record.protocol}; canonical full-TUI attach needs "
            f"protocol >= {FRONTEND_ATTACH_MIN_PROTOCOL}"
        )
    return None


def _naming_resolved_no_name(spec: FrontendModelSpec) -> bool:
    """Whether the RENDER of this spec's model is its own selector.

    ASK NAMING, DO NOT RE-STATE IT. ``model_label``'s ``full`` form is the
    selector exactly when it refused every candidate it had: a name that merely
    echoes the id, a RESELLER's listing name (which cannot say which route is
    answering), and a name two models answer to. A caller that re-derives one of
    those refusals — the id-echo case was the one an earlier revision copied —
    disagrees with the band about any model whose listing name is refused for
    one of the other reasons, and the disagreement is silent: that model keeps
    painting its bare id while ``naming`` would have accepted the name the
    conversation's own checkpoint recorded.

    Used by ``AttachedSession._restored_model_specs``, which adopts a
    checkpoint's display name only when the fresh resolution produced none.
    """
    from local_operator.model.naming import resolved_a_name

    return not resolved_a_name(spec.provider, spec.model_id, str(spec.display_name or ""))


def _fresh_spec_states_a_budget(spec: FrontendModelSpec) -> bool:
    """Whether THIS process resolved a real budget for the pair, or only a fill.

    THE QUESTION IS THE VALUE RULE the band itself applies
    (``usage_seed.denominator_window``): does this spec carry a window the band can
    DIVIDE BY, i.e. one that is not ``UNKNOWN_CONTEXT_WINDOW`` (128k)? That is the
    same question, asked of the same spec, so the window the first frame
    restores and the window the band refuses cannot disagree.

    WHY NOT ``default_context_window``/``max_context_window``, which is what this
    predicate used to read: those two fields are PROVIDER PROVENANCE, not the
    answer. The shipped catalogue states a window through ``context_window``
    alone — 0 of its 120 rows set either provenance field — so reading them as
    "did the model layer answer?" reported "nothing answered" for every pair
    whose resolution carries no provenance, and the checkpoint's window was
    restored under a fresher one. Measured on the population that needs no
    history at all, a Codex/OAuth-served conversation resumed on an OpenAI API
    key (the fresh spec's only budget is the row's 1,050,000, which
    ``denominator_window`` VOUCHES, so it is a budget and not the placeholder):
    cold ``110.3%/272k`` where the attach frame paints ``28.6%/1.1M`` (review
    round 3, blocker 1). The narrowed predicate is also why the mirror direction
    looked safe: an OAuth opt-out DOES resolve provenance fields, so the
    one-directional hole was easy to miss.

    THE ONE CARVE-OUT IS THE LOCAL ROUTES, and its signal is the PROVIDER KIND:
    ``LOCAL_PROVIDER_IDS`` is exactly the set ``build_model_spec`` routes to
    ``local_model_spec``, whose fallback window its own docstring calls "a
    conservative working budget, not a claim about the model" — a route FILL
    rather than an answer, so a vouched window there is not evidence that the
    model layer answered. What that builder does record is the SERVER'S OWN
    evidence, in ``default_context_window``/``max_context_window``, and nothing
    else — so on these routes those two fields are the discrimination, and their
    absence means the window is the client-side fill. An uncovered local tag's
    4,096 (``DEFAULT_LOCAL_CONTEXT``) must therefore not displace a checkpoint's
    32,768, or the first frame paints ``488.2%/4k`` for a 20,000-token reading
    (review round 1, minor 1).

    Keyed on the constant the BUILDER routes on rather than on a spelling of one
    route or a magic value (``context_window == 4,096``), because a fill and a
    real answer leave the same fields behind — there is no spec-level provenance
    flag to ask, which is the model-layer gap design round 2's D2 defers. Keyed
    on the same constant, the two cannot drift.

    ONE SOURCE PER FRAME. Both readers of the gate ask THIS function — the
    state-level window (``_consistent_context``) and the spec-level one
    (``_restored_model_specs``) — so a frame can never divide by the fresh spec's
    window while its spec still carries the checkpoint's, or the reverse. The
    numerator is the conversation's own reading on either side of the branch,
    because that is the pair the attaching runtime publishes
    (``frontend_state.refresh_from_session``: ``receipt_context or
    current.context_tokens`` beside the EFFECTIVE spec's own window), and this is
    the frame that has to agree with it.

    Asked of the CONFIGURED spec — the one this process just resolved — never
    of the checkpoint's, whose fields are the answer being judged.
    """
    if denominator_window(spec) is None:
        return False
    if spec.provider in LOCAL_PROVIDER_IDS:
        return bool(int(spec.default_context_window or 0) or int(spec.max_context_window or 0))
    return True


def _accepts_updating(callback: Any) -> bool:
    """Whether ``callback`` can be handed the ``updating`` keyword.

    ASKED BEFORE THE CALL, because the call is inside a blanket ``except Exception``
    (agent review round 1, NIT 3). The drain callback is a HOST's function — in this
    tree always the app's own ``_on_runtime_draining``, but the seam is a public one
    (``session/protocol.py``), and a host written against the one-argument contract
    would raise ``TypeError`` into the guard that exists to keep a viewer's failure
    from breaking the pump. It would then lose the WHOLE notice — including the drain
    sentence it used to receive — and report nothing but a ``logger.debug``.

    ``VAR_KEYWORD`` counts as accepting it: a host that takes ``**kwargs`` is not
    surprised by one more. An unreadable signature reads as NO, which degrades to the
    pre-change behaviour rather than to silence.
    """
    if callback is None:
        return False
    try:
        parameters = inspect.signature(callback).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins, partials, C callables
        return False
    if "updating" in parameters:
        return True
    return any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())


#: Unpatched references so production fast paths (skipping redundant hops or
#: running extended bounded proof) automatically defer to test monkeypatches.
_DEFAULT_SPEND_BOUNDARY = spend_boundary
_DEFAULT_BUILD_COLD_TAIL_METADATA = build_cold_tail_metadata
_DEFAULT_SYNTHESISE_COLD_STATE = synthesise_cold_state
_ORIGIN_FILENAME = "origin.json"

#: Bounds for extended index-delta and deep-checkpoint cold metadata recovery
#: when active 80+ MB sessions outrun the 4 MiB tail window without falling
#: back to full eager ``_load_history()`` replay.
_EXTENDED_INDEX_DELTA_MAX_BYTES = 64 * 1024 * 1024
_DEEP_CHECKPOINT_MAX_SCAN_BYTES = 64 * 1024 * 1024
_EXTENDED_SCAN_CHUNK_BYTES = 1024 * 1024
_DEEP_SCAN_CHUNK_BYTES = 256 * 1024
_EXTENDED_MAX_ROW_BYTES = 16 * 1024 * 1024
#: ``read_cold_tail`` decline reasons indicating a damaged, incomplete, unreadable,
#: or archived journal that must never bypass eager replay via extended index scan.
_NON_RECOVERABLE_TAIL_DECLINES = frozenset({"malformed_tail", "torn_tail", "read_error", "archive"})
#: Fast byte prefilter for rows that can affect cold metadata facts (usage,
#: frontend checkpoint, spend, selected_model, or shrink boundaries). Every
#: journal row is serialized via ``TranscriptEntry.to_json`` with ASCII keys.
_COLD_META_INTEREST_RE = re.compile(
    rb'"(?:'
    rb"usage"
    rb"|frontend_state_checkpoint_v1"
    rb"|session_spend\.v1"
    rb"|selected_model"
    rb"|compaction"
    rb"|prune"
    rb"|context_shrunk_here"
    rb"|pruned"
    rb')"'
)


def _line_needs_cold_meta_decode(raw: bytes) -> bool:
    """Whether one raw JSONL row may affect cold metadata or be malformed."""
    if _COLD_META_INTEREST_RE.search(raw) is not None:
        return True
    stripped = raw.strip()
    return not (stripped.startswith(b"{") and stripped.endswith(b"}"))


def _cold_metadata_from_index_extended(
    key: ReplayKey,
    path: Path,
    stats: dict[str, Any] | None,
) -> ColdMetadata | None:
    """Resolve cold metadata from SQLite companion ``tail_facts`` across >4 MiB deltas.

    ``replay_cache._cold_metadata_from_index`` caps its in-memory delta read at
    4 MiB. Active 80+ MB sessions often append 10-40 MiB between companion
    publishes, causing ``read_cold_tail`` to decline with ``below_tail_presence``
    and forcing a full eager ``_load_history()`` parse. Streaming only
    ``[covered_end, key.size)`` in 1 MiB chunks (up to 64 MiB) with a byte
    prefilter keeps peak memory ~2 MiB and preserves exact cold-metadata parity.
    """
    if (
        key.through_id is not None
        or key.strict_cut
        or key.checkpoint_types != (FRONTEND_CHECKPOINT_CUSTOM_TYPE,)
        or key.opportunistic_types != (SESSION_SPEND_CUSTOM_TYPE,)
    ):
        return None
    session_dir = Path(key.directory)
    if session_dir.parent.name != "sessions":
        return None

    from local_operator.session import compression, index_read_model
    from local_operator.session.model_selection import (
        SELECTED_MODEL_CUSTOM_TYPE,
        SELECTION_VERSION,
        _selection,
        read_selection_reading,
        selection_from_payloads,
        selection_rules_fingerprint,
    )
    from local_operator.session.replay_cache import _INDEX_META_PREFIX_MAX_BYTES
    from local_operator.session.transcript import (
        ENTRY_COMPACTION,
        ENTRY_CUSTOM,
        ENTRY_MESSAGE,
        ENTRY_PRUNE,
        SHRUNK_KEY,
        TranscriptEntry,
    )
    from local_operator.session.usage_seed import journal_seed, parse_usage

    journal, codec = compression.transcript_source(session_dir)
    if codec is not None:
        return None
    root = session_dir.parent.parent
    sid = session_dir.name
    try:
        res = index_read_model.cold_tail_facts(root, sid, prefix_ok=True)
    except Exception:  # noqa: BLE001 — fall back cleanly
        return None
    if res.state != "ready" or res.value is None:
        return None
    facts = res.value
    if facts.source[0] != key.inode or facts.covered_end <= 0 or facts.covered_end > key.size:
        return None
    delta = key.size - facts.covered_end
    if delta <= _INDEX_META_PREFIX_MAX_BYTES or delta > _EXTENDED_INDEX_DELTA_MAX_BYTES:
        return None

    source = (key.inode, key.size, key.mtime_ns, key.ctime_ns)
    bytes_read = 0
    try:
        with journal.open("rb") as handle:
            fst = os.fstat(handle.fileno())
            if fst.st_ino != key.inode or fst.st_size != key.size:
                return None
            # Verify the journal ends on a complete newline (no torn tail).
            handle.seek(key.size - 1)
            if handle.read(1) != b"\n":
                return None

            fc_details: dict[str, Any] | None = None
            fc_offset: int | None = None
            fc_seq: int | None = facts.frontend_checkpoint_seq
            fc_payload: dict[str, Any] | None = None

            spend_details: dict[str, Any] | None = None
            spend_offset: int | None = None
            spend_seq: int | None = facts.spend_seq

            usage_entry: TranscriptEntry | None = None
            usage_set_in_delta = False
            usage_cleared_in_delta = False
            delta_sel_payloads: list[dict[str, Any]] = []

            total_rows = facts.covered_rows
            offset = facts.covered_end
            remaining = delta
            carry = b""
            handle.seek(facts.covered_end)
            while remaining > 0:
                chunk = handle.read(min(_EXTENDED_SCAN_CHUNK_BYTES, remaining))
                if not chunk:
                    return None
                remaining -= len(chunk)
                bytes_read += len(chunk)
                buf = carry + chunk if carry else chunk
                parts = buf.split(b"\n")
                carry = parts.pop()
                if len(carry) > _EXTENDED_MAX_ROW_BYTES:
                    return None
                for raw in parts:
                    width = len(raw) + 1
                    if not raw.strip():
                        offset += width
                        continue
                    row_seq = total_rows
                    total_rows += 1
                    if _line_needs_cold_meta_decode(raw):
                        if len(raw) > _EXTENDED_MAX_ROW_BYTES:
                            return None
                        entry = TranscriptEntry.from_json(raw.decode("utf-8"))
                        if entry is None:
                            return None
                        provider = entry.payload.get("provider_payload") or {}
                        if not isinstance(provider, dict):
                            return None
                        if (
                            entry.type in (ENTRY_COMPACTION, ENTRY_PRUNE)
                            or provider.get(SHRUNK_KEY)
                            or (entry.type == ENTRY_MESSAGE and provider.get("pruned"))
                        ):
                            usage_entry = None
                            usage_cleared_in_delta = True
                        elif entry.type == ENTRY_CUSTOM:
                            ctype = entry.payload.get("custom_type")
                            if ctype == FRONTEND_CHECKPOINT_CUSTOM_TYPE:
                                fc_details = dict(entry.payload.get("details", {}))
                                fc_offset = offset
                                fc_seq = row_seq
                                fc_payload = entry.payload
                            elif ctype == SESSION_SPEND_CUSTOM_TYPE:
                                spend_details = dict(entry.payload.get("details", {}))
                                spend_offset = offset
                                spend_seq = row_seq
                            elif ctype == SELECTED_MODEL_CUSTOM_TYPE:
                                delta_sel_payloads.append(entry.payload)
                        elif entry.type == ENTRY_MESSAGE and isinstance(
                            entry.payload.get("usage"), dict
                        ):
                            if parse_usage(entry.payload["usage"]) is not None:
                                usage_entry = entry
                                usage_set_in_delta = True
                    offset += width
            if carry or offset != key.size:
                return None

            def _pread_entry(start: int, end: int) -> TranscriptEntry | None:
                nonlocal bytes_read
                if not (0 <= start < end <= key.size) or (end - start) > _EXTENDED_MAX_ROW_BYTES:
                    return None
                handle.seek(start)
                raw = handle.read(end - start)
                if len(raw) != end - start:
                    return None
                if not raw.endswith(b"\n") and end != key.size:
                    return None
                bytes_read += len(raw)
                return TranscriptEntry.from_json(raw.decode("utf-8"))

            if fc_offset is None and facts.frontend_checkpoint is not None:
                fc_entry = _pread_entry(*facts.frontend_checkpoint)
                if (
                    fc_entry is None
                    or fc_entry.type != ENTRY_CUSTOM
                    or fc_entry.payload.get("custom_type") != FRONTEND_CHECKPOINT_CUSTOM_TYPE
                ):
                    return None
                fc_details = dict(fc_entry.payload.get("details", {}))
                fc_offset = facts.frontend_checkpoint[0]
                fc_payload = fc_entry.payload

            if spend_offset is None and facts.spend is not None:
                sp_entry = _pread_entry(*facts.spend)
                if (
                    sp_entry is None
                    or sp_entry.type != ENTRY_CUSTOM
                    or sp_entry.payload.get("custom_type") != SESSION_SPEND_CUSTOM_TYPE
                ):
                    return None
                spend_details = dict(sp_entry.payload.get("details", {}))
                spend_offset = facts.spend[0]

            if not usage_set_in_delta and not usage_cleared_in_delta and facts.usage is not None:
                u_entry = _pread_entry(*facts.usage)
                if (
                    u_entry is None
                    or u_entry.type != ENTRY_MESSAGE
                    or not isinstance(u_entry.payload.get("usage"), dict)
                    or parse_usage(u_entry.payload["usage"]) is None
                ):
                    return None
                usage_entry = u_entry

            sel_payloads: list[dict[str, Any]] = []
            if facts.selection_complete:
                for rs, re_pos in facts.selection_ranges:
                    s_entry = _pread_entry(rs, re_pos)
                    if (
                        s_entry is None
                        or s_entry.type != ENTRY_CUSTOM
                        or s_entry.payload.get("custom_type") != SELECTED_MODEL_CUSTOM_TYPE
                    ):
                        return None
                    sel_payloads.append(s_entry.payload)
                sel_payloads.extend(delta_sel_payloads)
    except (OSError, UnicodeError, TypeError, ValueError):
        return None

    checkpoints: dict[str, dict[str, Any]] = {}
    met_offsets: list[tuple[int, str, int | None]] = []
    if fc_details is not None and fc_offset is not None:
        checkpoints[FRONTEND_CHECKPOINT_CUSTOM_TYPE] = fc_details
        met_offsets.append((fc_offset, FRONTEND_CHECKPOINT_CUSTOM_TYPE, fc_seq))
    if spend_details is not None and spend_offset is not None:
        checkpoints[SESSION_SPEND_CUSTOM_TYPE] = spend_details
        met_offsets.append((spend_offset, SESSION_SPEND_CUSTOM_TYPE, spend_seq))
    if total_rows > 0 and all(
        seq is not None and 0 <= seq < total_rows for _, _, seq in met_offsets
    ):
        order = {name: total_rows - int(seq) for _, name, seq in met_offsets if seq is not None}
    else:
        met_offsets.sort(key=lambda pair: pair[0], reverse=True)
        order = {name: rank for rank, (_, name, _) in enumerate(met_offsets, start=1)}
    seed, seed_ts, seed_writer = journal_seed([usage_entry] if usage_entry is not None else [])

    has_valid_v2 = False
    if facts.selection_complete:
        for payload in reversed(sel_payloads):
            details = payload.get("details")
            if (
                isinstance(details, dict)
                and details.get("version") == SELECTION_VERSION
                and _selection(
                    details.get("selector"),
                    details.get("effort"),
                    authoritative=True,
                    boot=details.get("boot"),
                    fast=details.get("fast"),
                    auth_route_default=details.get("auth_route_default"),
                )
                is not None
            ):
                has_valid_v2 = True
                break
    if facts.selection_complete and has_valid_v2:
        selection = SelectionReading(
            selection_from_payloads(sel_payloads),
            selection_rules_fingerprint(),
            source,
        )
    elif facts.selection_complete and not sel_payloads:
        if fc_payload is None:
            selection = SelectionReading(None, selection_rules_fingerprint(), source)
        else:
            fc_sel = selection_from_payloads([fc_payload])
            if fc_sel is not None:
                selection = SelectionReading(fc_sel, selection_rules_fingerprint(), source)
            else:
                selection = read_selection_reading(session_dir)
    else:
        selection = read_selection_reading(session_dir)

    fresh = replay_key(
        key.directory,
        through_id=key.through_id,
        strict_cut=key.strict_cut,
        checkpoint_types=key.checkpoint_types,
        opportunistic_types=key.opportunistic_types,
    )
    if fresh != key or selection.source != source:
        return None
    if stats is not None:
        stats.pop("decline_reason", None)
        stats["proof_mode"] = "index_extended"
        stats["absence_scan_bytes"] = 0
    record = ColdMetadata(
        witness=witness_for(key),
        checkpoint=checkpoints.get(FRONTEND_CHECKPOINT_CUSTOM_TYPE),
        checkpoints=checkpoints,
        order=order,
        seed_usage=seed,
        seed_ts=seed_ts,
        seed_writer=seed_writer,
        bytes_read=bytes_read,
        selection=selection,
    )
    write_cold_metadata(path, record)
    return record


def _cold_metadata_from_deep_checkpoint(
    key: ReplayKey,
    path: Path,
    stats: dict[str, Any] | None,
) -> ColdMetadata | None:
    """Bounded backward recovery when ``read_cold_tail`` hit ``below_tail_presence``.

    Walks backward in 256 KiB streaming chunks (up to 64 MiB from EOF) using the
    fast byte prefilter so journals whose newest ``frontend_state_checkpoint_v1``
    sits 8-64 MiB before EOF prove their cold metadata in tens of milliseconds
    with ~1 MiB peak memory instead of triggering an 80+ MB eager replay.
    """
    if (
        key.through_id is not None
        or key.strict_cut
        or key.checkpoint_types != (FRONTEND_CHECKPOINT_CUSTOM_TYPE,)
        or key.opportunistic_types != (SESSION_SPEND_CUSTOM_TYPE,)
    ):
        return None

    from local_operator.session import compression
    from local_operator.session.model_selection import (
        SELECTED_MODEL_CUSTOM_TYPE,
        SELECTION_VERSION,
        _selection,
        read_selection_reading,
        selection_from_payloads,
        selection_rules_fingerprint,
    )
    from local_operator.session.transcript import (
        ABSENCE_SCAN_MAX_BYTES,
        ENTRY_COMPACTION,
        ENTRY_CUSTOM,
        ENTRY_MESSAGE,
        ENTRY_PRUNE,
        SHRUNK_KEY,
        TranscriptEntry,
        _custom_type_spellings,
        _spellings_absent,
    )
    from local_operator.session.usage_seed import journal_seed, parse_usage

    if key.size <= 0:
        return None
    session_dir = Path(key.directory)
    journal, codec = compression.transcript_source(session_dir)
    if codec is not None:
        return None
    source = (key.inode, key.size, key.mtime_ns, key.ctime_ns)
    bytes_read = 0
    absence_scan_bytes = 0
    try:
        with journal.open("rb") as handle:
            fst = os.fstat(handle.fileno())
            if fst.st_ino != key.inode or fst.st_size != key.size:
                return None
            handle.seek(key.size - 1)
            if handle.read(1) != b"\n":
                return None

            floor = max(0, key.size - _DEEP_CHECKPOINT_MAX_SCAN_BYTES)
            pos = key.size - 1
            consumed_start = key.size
            carry = b""
            rows_from_eof = 0
            fc_details: dict[str, Any] | None = None
            fc_order: int | None = None
            spend_details: dict[str, Any] | None = None
            spend_order: int | None = None
            usage_entry: TranscriptEntry | None = None
            have_usage = False
            selection_seen_rev: list[dict[str, Any]] = []
            selection_settled = False
            done = False

            while pos > floor and not done:
                read_start = max(floor, pos - _DEEP_SCAN_CHUNK_BYTES)
                handle.seek(read_start)
                chunk = handle.read(pos - read_start)
                if len(chunk) != pos - read_start:
                    return None
                bytes_read += len(chunk)
                buf = chunk + carry if carry else chunk
                parts = buf.split(b"\n")
                if read_start > 0:
                    carry = parts[0]
                    complete = parts[1:]
                else:
                    carry = b""
                    complete = parts
                if len(carry) > _EXTENDED_MAX_ROW_BYTES:
                    return None
                pos = read_start
                for raw in reversed(complete):
                    consumed_start -= len(raw) + 1
                    if not raw.strip():
                        continue
                    rows_from_eof += 1
                    if _line_needs_cold_meta_decode(raw):
                        if len(raw) > _EXTENDED_MAX_ROW_BYTES:
                            return None
                        entry = TranscriptEntry.from_json(raw.decode("utf-8"))
                        if entry is None:
                            return None
                        provider = entry.payload.get("provider_payload") or {}
                        if not isinstance(provider, dict):
                            return None
                        is_shrink = (
                            entry.type in (ENTRY_COMPACTION, ENTRY_PRUNE)
                            or bool(provider.get(SHRUNK_KEY))
                            or (entry.type == ENTRY_MESSAGE and bool(provider.get("pruned")))
                        )
                        if is_shrink and usage_entry is None:
                            # Shrink before any parseable usage receipt: defer to eager.
                            return None
                        if entry.type == ENTRY_CUSTOM:
                            ctype = entry.payload.get("custom_type")
                            if ctype == FRONTEND_CHECKPOINT_CUSTOM_TYPE and fc_details is None:
                                fc_details = dict(entry.payload.get("details", {}))
                                fc_order = rows_from_eof
                            elif ctype == SESSION_SPEND_CUSTOM_TYPE and spend_details is None:
                                spend_details = dict(entry.payload.get("details", {}))
                                spend_order = rows_from_eof
                            if not selection_settled and ctype in (
                                SELECTED_MODEL_CUSTOM_TYPE,
                                FRONTEND_CHECKPOINT_CUSTOM_TYPE,
                            ):
                                selection_seen_rev.append(entry.payload)
                                if ctype == SELECTED_MODEL_CUSTOM_TYPE:
                                    details = entry.payload.get("details")
                                    if (
                                        isinstance(details, dict)
                                        and details.get("version") == SELECTION_VERSION
                                        and _selection(
                                            details.get("selector"),
                                            details.get("effort"),
                                            authoritative=True,
                                            boot=details.get("boot"),
                                            fast=details.get("fast"),
                                            auth_route_default=details.get("auth_route_default"),
                                        )
                                        is not None
                                    ):
                                        selection_settled = True
                        elif (
                            usage_entry is None
                            and entry.type == ENTRY_MESSAGE
                            and isinstance(entry.payload.get("usage"), dict)
                        ):
                            have_usage = True
                            if parse_usage(entry.payload["usage"]) is not None:
                                usage_entry = entry
                    if (
                        usage_entry is not None
                        and fc_details is not None
                        and spend_details is not None
                    ):
                        done = True
                        break

            # Require a resolved checkpoint AND (a valid usage receipt OR BOF with none).
            if fc_details is None or fc_order is None:
                return None
            if usage_entry is None and (consumed_start > 0 or have_usage):
                return None
            if spend_details is None and consumed_start > 0:
                spend_spellings = _custom_type_spellings(SESSION_SPEND_CUSTOM_TYPE)
                if spend_spellings is None:
                    return None
                longest = max(len(needle) for needle in spend_spellings)
                scan_end = min(key.size, consumed_start + longest - 1)
                if scan_end > ABSENCE_SCAN_MAX_BYTES:
                    return None
                if not _spellings_absent(handle, 0, scan_end, spend_spellings):
                    return None
                absence_scan_bytes = scan_end
    except (OSError, UnicodeError, TypeError, ValueError):
        return None

    checkpoints: dict[str, dict[str, Any]] = {FRONTEND_CHECKPOINT_CUSTOM_TYPE: fc_details}
    order: dict[str, int] = {FRONTEND_CHECKPOINT_CUSTOM_TYPE: fc_order}
    if spend_details is not None and spend_order is not None:
        checkpoints[SESSION_SPEND_CUSTOM_TYPE] = spend_details
        order[SESSION_SPEND_CUSTOM_TYPE] = spend_order
    seed, seed_ts, seed_writer = journal_seed([usage_entry] if usage_entry is not None else [])
    if selection_settled or consumed_start == 0:
        selection = SelectionReading(
            selection_from_payloads(tuple(reversed(selection_seen_rev))),
            selection_rules_fingerprint(),
            source,
        )
    else:
        selection = read_selection_reading(session_dir)

    fresh = replay_key(
        key.directory,
        through_id=key.through_id,
        strict_cut=key.strict_cut,
        checkpoint_types=key.checkpoint_types,
        opportunistic_types=key.opportunistic_types,
    )
    if fresh != key or selection.source != source:
        return None
    if stats is not None:
        stats.pop("decline_reason", None)
        stats["proof_mode"] = "deep_checkpoint"
        stats["absence_scan_bytes"] = absence_scan_bytes
    record = ColdMetadata(
        witness=witness_for(key),
        checkpoint=fc_details,
        checkpoints=checkpoints,
        order=order,
        seed_usage=seed,
        seed_ts=seed_ts,
        seed_writer=seed_writer,
        bytes_read=bytes_read,
        selection=selection,
    )
    write_cold_metadata(path, record)
    return record


def _cold_record_or_tail_proof(
    witness: ReplayKey,
    path: Path,
    stats: dict[str, Any] | None = None,
    *,
    boundary_dir: Path | None = None,
    boundary_out: list[SpendBoundary | None] | None = None,
) -> tuple[ColdMetadata | None, bool]:
    """The durable record HIT, else the bounded tail proof that files one.

    ONE worker call for both reads (and optional fork ``spend_boundary``).
    They are synchronous lookups for the same session directory and journal
    witness; coalescing them avoids sequential ``open_io.offload`` scheduling
    hops under load. When the default 4 MiB tail proof declines on an active
    large journal (unindexed companion delta > 4 MiB or ``below_tail_presence``
    from a checkpoint 8-64 MiB before EOF), runs bounded streaming recovery
    before falling back to full eager replay.
    """
    if boundary_dir is not None and boundary_out is not None:
        boundary_out.append(spend_boundary(boundary_dir))
    record = read_cold_metadata(path, witness_for(witness))
    if record is not None:
        return record, True
    if build_cold_tail_metadata is not _DEFAULT_BUILD_COLD_TAIL_METADATA:
        return build_cold_tail_metadata(witness, path, stats), False
    probe_stats: dict[str, Any] = stats if stats is not None else {}
    record = build_cold_tail_metadata(witness, path, probe_stats)
    if record is not None:
        return record, False
    decline_reason = probe_stats.get("decline_reason")
    if decline_reason not in _NON_RECOVERABLE_TAIL_DECLINES:
        extended = _cold_metadata_from_index_extended(witness, path, stats)
        if extended is not None:
            return extended, False
    if decline_reason == "below_tail_presence":
        deep = _cold_metadata_from_deep_checkpoint(witness, path, stats)
        if deep is not None:
            return deep, False
    return None, False


def _apply_cold_goal_and_prepare_install(
    session: "AttachedSession", state: FrontendSessionState
) -> FrontendSessionState:
    """Run ``_cold_goal`` and ``_prepare_cold_install`` in one worker hop.

    Returns ONLY ``frozen`` (never ``(updated, frozen)``) so the finished
    executor ``Future`` does not pin an extra unfrozen ``FrontendSessionState``
    and duplicate ``JobState`` instances in memory.
    """
    updated = session._cold_goal(state)
    frozen, _ = _prepare_cold_install(updated)
    return frozen


def _restore_goal_and_prepare_cold_install(
    session: "AttachedSession", state: FrontendSessionState
) -> FrontendSessionState:
    """Coalesce checkpoint restore, attachment slots, goal, and freeze into one hop.

    Returns ONLY ``frozen`` so the finished executor ``Future`` cannot retain
    unfrozen pre-freeze ``JobState`` copies.
    """
    restored = session._restore_cold_details_sync(state)
    updated = session._cold_goal(restored)
    frozen, _ = _prepare_cold_install(updated)
    return frozen


class _FrontendApplyWork:
    """One item for the serial frontend applier: a canonical delta or a live fold."""

    __slots__ = (
        "kind",
        "store",
        "payload",
        "attachment_store",
        "publish",
        "client",
        "loop",
        "generation",
        "enqueued_at",
    )

    def __init__(
        self,
        kind: str,
        store: FrontendStateStore,
        payload: Any,
        *,
        attachment_store: AttachmentStore | None = None,
        publish: bool = True,
        client: Any = None,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        self.kind = kind
        self.store = store
        self.payload = payload
        self.attachment_store = attachment_store
        self.publish = publish
        self.client = client
        self.loop = loop
        self.generation = 0
        self.enqueued_at = time.monotonic()


class _AppliedFrontendUpdate:
    """A delta the applier installed; its loop-affine delivery is still owed."""

    __slots__ = ("update", "view", "pending", "publish", "client")

    def __init__(
        self,
        update: FrontendUpdate,
        view: PublicStateView,
        pending: Any,
        publish: bool,
        client: Any,
    ) -> None:
        self.update = update
        self.view = view
        self.pending = pending
        self.publish = publish
        self.client = client


class _FailedFrontendApply:
    """A frame the applier refused; the loop must tear the connection down."""

    __slots__ = ("error", "client")

    def __init__(self, error: BaseException, client: Any) -> None:
        self.error = error
        self.client = client


def _running_loop_or_none() -> asyncio.AbstractEventLoop | None:
    """The running loop, or ``None`` outside one (sync tests, embedders)."""
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


class _FrontendApplyPump:
    """One serial, off-loop writer for a viewer's canonical frontend store.

    WHY. ``AttachedSession._on_frontend_update`` runs on the attach client's
    reader task — the serve/TUI event loop — once per canonical delta of every
    attached conversation. It used to do the whole payload-proportional apply
    there: attachment resolution, ``FrontendUpdate`` validation, the store
    reduce with its row validation/freeze/install, and only then the fan-out.
    Serve event-loop stall samples (pid 48478, 0.136.22) caught the loop thread
    inside exactly that chain (``_on_frontend_update`` -> ``apply_update_view``
    -> ``_apply_update`` -> ``_install``, and ``_apply_frontend_facades`` ->
    view ``__getattr__`` -> deepcopy) for 12-17 s episodes, while a desktop
    switch queued behind them. This pump moves the reduce half to ONE dedicated
    worker thread per watcher and keeps only the loop-affine half on the loop.

    ORDERING CONTRACT. Every store mutation that arrives through the attach
    stream enters this FIFO in arrival order — canonical deltas
    (``submit`` of an ``update`` item) and desktop live-event folds (``fold``
    items) — and is applied by the single worker in that same order, so the
    store's strict ``sequence + 1`` check sees frames exactly as the pump
    delivered them. Loop-affine post-apply work (fan-out, facades, degraded
    resync, history invalidation) is queued as completions and executed on the
    loop thread in completion order: the worker never runs a subscriber
    callback itself. A joiner admitted between an install and its fan-out is in
    the NEXT update's audience, never this one (``_install``/``_join``), so
    delivery stays exactly-once and in sequence.

    FLUSH POINTS. Operations that still mutate the store on the loop (snapshot
    installs, trajectory seeds, scalar patches, rollover notify) call
    ``wait_idle`` first (via ``AttachedSession._flush_frontend_applies``): it
    blocks until every queued item has been applied and then runs the pending
    completions inline — so a loop-side write cannot interleave with a
    half-applied reduce, and older frames are delivered before the newer
    install.

    FAILURE CONTRACT. A worker exception (validation error, sequence gap,
    reducer refusal) does not raise here: it stops the queue, drops the items
    behind it and reports one failure completion on the loop, which tears the
    attach client down through the same disconnect path the synchronous raise
    used to reach (``_on_disconnected`` with "owner frame could not be
    applied: …"), so recovery redials for a fresh snapshot. A bounded backlog —
    more than ``max_frames`` queued or a queued frame waiting longer than
    ``max_age_s`` — is refused at submit with a reason the caller turns into
    the same disconnect, so a stalled applier can never accumulate an unbounded
    queue.

    LIFECYCLE. When constructed with a shared ``executor`` (e.g.
    ``ServerExecutors.frontend_apply`` inside ``lop serve``), ``submit``
    schedules at most ONE drain task at a time onto that bounded pool via
    ``_scheduled``, eliminating synchronous ``MainThread``
    ``threading.Thread.start()`` (``pthread_create`` + ``_started.wait()``)
    stalls on frame bursts while still preserving strict FIFO per-session
    order and parking zero per-session threads. Without an ``executor``
    (standalone tests / non-server callers), the worker is a daemon burst
    thread that starts on demand and exits when the queue drains. ``discard``
    bumps a generation so anything in flight for a replaced connection is
    dropped instead of delivered, and ``close`` stops draining on disposal
    (waiting boundedly on ``_busy`` for the shared-pool path without calling
    ``thread.join()`` on a shared worker).
    """

    def __init__(
        self,
        name: str,
        *,
        on_ready: Callable[[], None],
        max_frames: int = 256,
        max_age_s: float = 2.0,
        executor: concurrent.futures.ThreadPoolExecutor | None = None,
    ) -> None:
        self._name = name
        self._on_ready = on_ready
        self._max_frames = max_frames
        self._max_age_s = max_age_s
        self._executor = executor
        self._cond = threading.Condition()
        self._queue: deque[_FrontendApplyWork] = deque()
        self._completions: deque[Any] = deque()
        self._generation = 0
        self._busy = False
        self._scheduled = False
        self._worker_ident: int | None = None
        self._thread: threading.Thread | None = None
        self._stopped = False
        self._failed: BaseException | None = None

    def submit(self, work: _FrontendApplyWork) -> str | None:
        """Enqueue ``work``; return a backlog refusal reason, or ``None``.

        A refused frame is NOT applied: the caller turns the reason into the
        connection teardown (fresh snapshot) rather than growing the queue.
        Items submitted while a worker failure is still being reported are
        dropped silently — that teardown is already scheduled.
        """
        should_schedule = False
        with self._cond:
            if self._stopped or self._failed is not None:
                return None
            refusal = self._backlog_refusal(work.enqueued_at)
            if refusal is not None:
                return refusal
            work.generation = self._generation
            self._queue.append(work)
            if self._executor is not None:
                if not self._scheduled:
                    self._scheduled = True
                    should_schedule = True
            elif self._thread is None:
                thread = threading.Thread(target=self._run, name=self._name, daemon=True)
                self._thread = thread
                thread.start()
            self._cond.notify_all()
        if should_schedule:
            assert self._executor is not None
            try:
                self._executor.submit(self._run)
            except RuntimeError:
                # Shared executor is already shutting down (server teardown):
                # drop queued items that can never drain and clear ``_scheduled``
                # so ``wait_idle`` / ``close`` never hang.
                with self._cond:
                    self._scheduled = False
                    self._queue.clear()
                    self._cond.notify_all()
        return None

    def _backlog_refusal(self, now: float) -> str | None:
        """The refusal for a submit at ``now``; caller holds ``_cond``.

        Counts QUEUED items only, never the one in flight: a single frame whose
        own wall apply runs long must not refuse the next frame arriving behind
        it on an otherwise empty queue — the bound is for a growing backlog,
        not a cap on one apply's latency.
        """
        if len(self._queue) >= self._max_frames:
            return f"{self._max_frames} frames queued"
        if self._queue and now - self._queue[0].enqueued_at > self._max_age_s:
            waited = now - self._queue[0].enqueued_at
            return f"oldest queued frame waited {waited:.1f}s (> {self._max_age_s:.1f}s)"
        return None

    def wait_idle(self) -> None:
        """Block until every queued item has been applied by the worker."""
        with self._cond:
            while self._busy or self._queue:
                self._cond.wait()

    def take_completion(self) -> Any | None:
        """Pop the next loop-affine completion, in apply order, or ``None``."""
        with self._cond:
            return self._completions.popleft() if self._completions else None

    def discard(self) -> None:
        """Drop queued work and pending completions; stale in-flight work is ignored."""
        with self._cond:
            self._generation += 1
            self._queue.clear()
            self._completions.clear()
            self._failed = None
            self._cond.notify_all()

    def close(self) -> None:
        """Stop the worker and drop everything not yet delivered (disposal)."""
        thread: threading.Thread | None = None
        with self._cond:
            self._generation += 1
            self._queue.clear()
            self._completions.clear()
            self._failed = None
            self._stopped = True
            self._cond.notify_all()
            if self._executor is not None:
                # Never ``thread.join()`` a shared pool worker: wait boundedly
                # while this pump's in-flight apply finishes (skipping only if
                # invoked re-entrantly from the worker thread itself).
                deadline = time.monotonic() + 0.25
                current_ident = threading.get_ident()
                while self._busy and self._worker_ident != current_ident:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(timeout=remaining)
            else:
                thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            # The worker is a daemon: never hold the caller (the loop, in
            # ``dispose``) past a short join if it is mid-apply on a big frame.
            thread.join(timeout=0.25)

    def _run(self) -> None:
        # Either a single-flight shared-executor drain (``_executor is not None``)
        # or a daemon burst thread (``_executor is None``): loops while the queue
        # has work and exits as soon as it drains, so an idle viewer parks no
        # thread and at most one drain executes at a time per pump.
        exited_cleanly = False
        try:
            while True:
                with self._cond:
                    if self._stopped or not self._queue:
                        if self._executor is not None:
                            self._scheduled = False
                        elif self._thread is threading.current_thread():
                            self._thread = None
                        self._cond.notify_all()
                        exited_cleanly = True
                        return
                    work = self._queue.popleft()
                    self._busy = True
                    self._worker_ident = threading.get_ident()
                completion: Any = None
                error: BaseException | None = None
                try:
                    completion = self._process(work)
                except BaseException as exc:  # noqa: BLE001 — reported to loop, never raised here
                    # BaseException as well as Exception so no escape can leave
                    # ``_busy`` stuck (a waiter would block forever): the refusal is
                    # reported to the loop as a failure completion either way.
                    error = exc
                wake = False
                with self._cond:
                    self._busy = False
                    self._worker_ident = None
                    if work.generation == self._generation:
                        if error is not None:
                            # Stop at the refusal: frames behind a refused one
                            # cannot be applied in sequence anyway.
                            self._failed = error
                            self._queue.clear()
                            completion = _FailedFrontendApply(error, work.client)
                        if completion is not None:
                            self._completions.append(completion)
                            wake = work.loop is not None
                    self._cond.notify_all()
                if wake and work.loop is not None:
                    try:
                        work.loop.call_soon_threadsafe(self._on_ready)
                    except RuntimeError:
                        # The loop closed before the completion could be delivered;
                        # it stays queued for an explicit drain.
                        pass
        finally:
            if not exited_cleanly:
                with self._cond:
                    self._busy = False
                    self._worker_ident = None
                    if self._executor is not None:
                        self._scheduled = False
                    elif self._thread is threading.current_thread():
                        self._thread = None
                    self._cond.notify_all()

    def _process(self, work: _FrontendApplyWork) -> Any:
        if work.kind == "fold":
            try:
                work.store._fold_live_event(work.payload)
            except Exception:  # noqa: BLE001 — a live-seed fold is not fatal (pump parity)
                logger.debug("frontend live-seed fold failed", exc_info=True)
            return None
        # Update items always carry the store (``_on_frontend_update`` resolves
        # ``self._attachment_store()`` on the loop before submitting); fold
        # items returned above.
        attachment_store = work.attachment_store
        if attachment_store is None:
            raise RuntimeError("frontend update work item has no attachment store")
        resolved = resolve_frame_attachments(work.payload, attachment_store)
        update = FrontendUpdate.model_validate(resolved)
        view, pending = work.store.apply_update_for_publish(update)
        return _AppliedFrontendUpdate(update, view, pending, work.publish, work.client)


class _DeferredHistory:
    """A cold facade that holds its first frame but has read NO message list.

    THE EXPLICIT STATE, and the reason this is a class rather than an empty
    ``_history``: "no rows yet" and "this conversation is empty" are different
    facts and every reader here has to be able to tell them apart. An empty list
    would answer ``history() == []`` for a 17,000-row conversation, which is the
    one lie this whole module is built to avoid; this object instead makes every
    accessor that needs messages RAISE until :meth:`AttachedSession.
    hydrate_deferred_history` has run.

    ``witness`` is the journal version the metadata record described when the
    facade was built — the cut this deferral was decided at. It is evidence for
    the open, not a fence around the read: hydration replays the journal at its
    captured ``through_id`` (``None`` for a cold open, which is the same cut the
    eager path uses), so a row appended while the facade sat idle arrives in
    ``_history`` exactly as it would have had the read happened sooner. What the
    witness is FOR is :mod:`local_operator.session.cold_metadata`: a hit may only
    be used for the journal version it describes, and the residual a stat tuple
    cannot detect is named there rather than assumed away.

    ``task`` is the single-flight hydration, and it belongs to the FACADE rather
    than to whichever request started it — a snapshot that gives up must not
    cancel the read the bind behind it is waiting on.
    """

    __slots__ = ("witness", "task", "selection")

    def __init__(self, witness: "ReplayKey", selection: "SelectionReading | None" = None) -> None:
        self.witness = witness
        self.task: "asyncio.Task[None] | None" = None
        #: The record's model-selection reading for ``witness``'s version, or
        #: ``None`` when the record carried none (see ``ColdMetadata.selection``).
        self.selection = selection


#: The state fields a SAVED conversation may paint from a stored row. A
#: WHITELIST, deliberately, and the opposite of the field-by-field clearing this
#: started as: a blacklist silently admits every field a later release adds, and
#: the two that slipped past the first cut were a `paused` job surviving a
#: ``{"running", "queued"}`` filter while its siblings were dropped, and
#: ``asks_open``/``asks_truncated`` surviving after ``asks`` was cleared (review
#: round 1, R3). Everything not named here is reset to its declared default, so a
#: field added tomorrow is excluded until someone opts it in.
_SAVED_FACT_FIELDS = frozenset(
    {
        # Who and where the conversation is.
        "session_id",
        "cwd",
        "conversation_title",
        "conversation_title_forked",
        "conversation_title_user_set",
        # Which model answers, and the dials that chose it.
        "selected_model",
        "effective_model",
        "active_agent",
        "active_team",
        "effective_identity",
        # What it has spent and how full its window is — the checkpoint's own
        # turn-end copy, all of it historical.
        "last_usage",
        "usage_components",
        "context_tokens",
        "context_is_estimate",
        "context_window",
        "context_breakdown",
        "cumulative_parent_cost",
        "child_costs",
        "subagent_cost",
        "subagent_cost_knowledge",
        "cost_knowledge",
        "spend_channels",
        "current_turn_accrued_cost",
        "active_duration_s",
        # The plan, the settled roster, the schedules and the tool roster.
        "todos",
        "jobs",
        "wakes",
        "monitors",
        "mcp_servers",
        "mcp_startup",
        "loop",
        "slash_capabilities",
        "model_catalogue",
        "model_catalogue_truncated",
        "goal",
        "goal_status",
    }
)

#: Job states a stored row may carry. A child the previous runtime left RUNNING is
#: not evidence that anything runs now, and ``paused``/``queued`` are that
#: runtime's live scheduling facts, so only settled rows cross. ``restored`` is
#: deliberately NOT here: it is a boolean ROW field meaning "live again"
#: (``harness/jobs.py``, ``session/restored_rows.py``), never a ``status`` value,
#: so listing it read as if a live-again child would cross (review R2-6).
_SAVED_JOB_STATES = frozenset({"completed", "failed", "cancelled", "interrupted"})


def _saved_facts_only(state: Any, session_id: str) -> dict[str, Any]:
    """The update dict that turns a stored row into a display snapshot.

    Built by walking the model's OWN fields, so it is exhaustive by construction
    rather than by a list someone remembered to extend: every field outside
    :data:`_SAVED_FACT_FIELDS` goes back to its declared default, which is what
    clears the turn indicator, the live-activity clock, the steering queue, the
    attention receipt, the peer display records, the ask queue AND its
    ``asks_open``/``asks_truncated`` counters, the pending gate and the live tool
    ledger in one place. ``epoch``/``sequence`` are re-stamped so this snapshot can
    never be mistaken for the runtime that wrote the row, and a fork's inherited
    identity is folded in exactly as the runtime's own restore folds it
    (``_inherited_identity_fixups``).

    ``jobs`` survives the walk only through :data:`_SAVED_JOB_STATES`, so the dock's
    subagent panel cannot claim a child is running before the owner binds.
    """
    from local_operator.session.frontend_state import (
        FrontendSessionState,
        _inherited_identity_fixups,
    )

    update: dict[str, Any] = {"epoch": f"saved-facts-{session_id}", "sequence": 0}
    for name, field in FrontendSessionState.model_fields.items():
        if name in _SAVED_FACT_FIELDS or name in {"epoch", "sequence"}:
            # `epoch`/`sequence` have no default — they are re-stamped above,
            # never restored, which is the whole point of them.
            continue
        update[name] = field.get_default(call_default_factory=True)
    # A STORED `None` MODEL IS ABSENT, NOT A VALUE (QA round 3, Q4). A journal
    # whose last checkpoint never recorded a selection carries
    # `selected_model: None`, and copying that through made the facade's `model`
    # property raise `owner has no selected model spec` — `_model_spec` reads it
    # with `getattr(..., None)`, which does not swallow an exception raised
    # INSIDE a property, so the adopt died and the conversation never left
    # display-only ("Could not open conversation", 10/10 runs). The empty
    # `FrontendModelSpec` is the same placeholder `saved_preview` installs and the
    # same shape `_has_model_identity` reads as "no model", so the band keeps the
    # honest whole-row connecting sentence instead of a last-known row with no
    # model in it.
    from local_operator.session.frontend_state import FrontendModelSpec

    # ONLY the selection, and only when it is null. `effective_model` is left
    # exactly as the journal wrote it: it is a DERIVED field, and filling it with
    # an empty placeholder made the band lose a model the row does hold (the
    # grouped fixture caught that as a first-vs-settled difference).
    if getattr(state, "selected_model", None) is None:
        update["selected_model"] = FrontendModelSpec(provider="", model_id="")
    update["jobs"] = [
        job
        for job in getattr(state, "jobs", [])
        if str(getattr(job, "status", "")) in _SAVED_JOB_STATES
    ]
    # LAST, not first: `_inherited_identity_fixups` clears `jobs` for a row that
    # names a DIFFERENT session (a fork's inherited roster belongs to the parent),
    # so applying it before the assignment above silently restored the parent's
    # children — `('settled-child','completed')` survived for the fork's id
    # (review R2-2).
    update.update(_inherited_identity_fixups(state, session_id))
    return update


class _ColdOpenTraceKwargs(TypedDict, total=False):
    _trace: open_trace.ColdOpenTrace


async def _hydrate_image_refs_inline(
    images: list[dict[str, Any]], *, root: Path | None = None
) -> list[dict[str, Any]]:
    """Expand ``{digest, mime_type, ...}`` entries back to inline ``data_b64`` off-loop.

    Used transparently when targeting a peer runtime (another machine's store
    does not hold local digests) or an older local runtime without
    ``image-refs-v1``.
    """

    def _load() -> list[dict[str, Any]]:
        from local_operator.session.attachments import AttachmentStore
        from local_operator.session.errors import AttachmentMissing

        store = AttachmentStore(root / "attachments") if root is not None else AttachmentStore()
        out: list[dict[str, Any]] = []
        for item in images:
            if not isinstance(item, dict):
                continue
            digest = item.get("digest")
            if isinstance(digest, str) and digest and not item.get("data_b64"):
                resolved = store.get(digest)
                if resolved is None:
                    raise AttachmentMissing(f"image {digest}")
                data_b64, stored_mime = resolved
                hydrated: dict[str, Any] = {
                    "data_b64": data_b64,
                    "mime_type": str(item.get("mime_type") or stored_mime),
                }
                if item.get("origin_path"):
                    hydrated["origin_path"] = item["origin_path"]
                out.append(hydrated)
            else:
                out.append(item)
        return out

    return await asyncio.to_thread(_load)


class AttachedSession:
    """A SessionProtocol facade backed by one owner's v5 attach socket.

    Satisfies :class:`ViewerSessionProtocol`; hosts ask ``owns_runtime`` /
    ``outcome_is_synchronous`` / ``runtime_locality`` rather than testing for
    this class. The ``is_remote`` flag that used to live here is gone: it named
    a transport axis that collapsed in 0.46.0 when `lop` began building a
    viewer for every local user, leaving it constant-True for every TUI session
    and unable to distinguish the four questions its readers were really
    asking. See :class:`SessionProtocol`'s runtime-role block.
    """

    #: Paint-first marker (``ViewerSessionProtocol.attach_behind``). A CLASS
    #: default, not only the ``__init__`` assignment below: ``False`` is the
    #: right answer for every facade nobody chose paint-first for, and a class
    #: attribute keeps a hand-built instance (``__new__`` in the protocol
    #: conformance test) a viewer without reciting it.
    attach_behind: bool = False

    #: Non-``None`` on a facade built with ``cold(deferred_history=True)`` whose
    #: journal was described by a valid metadata record: the first frontend state
    #: is complete but NO message list has been read (see :class:`_DeferredHistory`).
    #:
    #: DECLARED ON THE CLASS, not only assigned in ``__init__``, because a facade
    #: is not always built through the constructor — a test or a diagnostic that
    #: allocates one directly must still get the answer "not deferred" rather than
    #: an ``AttributeError`` raised from inside a reader. The state has to be
    #: readable on EVERY construction path or it is a trap for the next reader.
    _deferred_history: "_DeferredHistory | None" = None

    #: The per-session serial frontend applier (created on first use), optional
    #: shared executor backing its drain tasks, and the disconnect reason a
    #: refused frame chose. Class-level defaults for the same reason as
    #: ``_deferred_history``: a facade allocated directly (tests, diagnostics)
    #: must still answer instead of raising ``AttributeError``.
    _frontend_apply_pump: "_FrontendApplyPump | None" = None
    _frontend_apply_executor: "concurrent.futures.ThreadPoolExecutor | None" = None
    _frontend_apply_disconnect_reason: str | None = None

    #: When True on a local placement, ``_load_frontend_history`` skips both
    #: ``hydrate_deferred_history()`` and ``_load_history(frontend.live_cursor)``
    #: because the caller (local desktop) paints transcripts through bounded
    #: page readers rather than ``remote.history()``. Default False keeps TUI,
    #: mobile, peer viewers, and direct ``AttachedSession`` callers unchanged.
    _skip_local_history_replay: bool = False
    #: Plain-journal ``(inode_or_none, byte_offset)`` observed at the last bind
    #: when ``_skip_local_history_replay`` is active, so ``_recover_runtime``
    #: replays only the bounded appended suffix instead of the entire journal.
    #: ``None`` means no plain watermark is held (e.g. archive-only session).
    _local_replay_watermark: tuple[int | None, int] | None = None
    #: Optional desktop-bridge hook notified when ``_recover_runtime`` cannot
    #: satisfy a skipped-replay gap with a bounded suffix read (inode swap,
    #: truncation, torn line boundary, archive, or growth past 4 MiB).
    _history_resync_callback: Callable[[], None] | None = None

    # Only populated during a traced cold call; never part of frontend state.
    _cold_open_trace: open_trace.ColdOpenTrace | None

    def __init__(
        self,
        *,
        config_dir: Path,
        session_id: str,
        takeover_factory: Callable[[], Any],
        surface: str = "terminal",
        owner: "SessionOwner | None" = None,
        seed: "SessionSeed | None" = None,
        slash_consumers: Sequence[str] | None = ATTACHED_SLASH_CONSUMERS,
        skip_local_history_replay: bool = False,
        frontend_apply_executor: "concurrent.futures.ThreadPoolExecutor | None" = None,
    ) -> None:
        self._config_dir = config_dir
        self._session_id = session_id
        self._skip_local_history_replay = bool(skip_local_history_replay)
        self._frontend_apply_executor = frontend_apply_executor
        #: WHERE THIS SESSION'S RUNTIME LIVES, and how to reach it — the ONE
        #: collaborator the mesh injects (mesh-session-mobility.md §3.1). Three
        #: calls reach through it: the bind's discovery read, the bind's engage and
        #: the dial's client construction. A caller that passes nothing gets
        #: ``LocalOwner``, which is exactly the code this facade ran before the
        #: seam existed — the zero-peer regression, byte for byte (R16 topology 0).
        self._owner: SessionOwner = owner_for(owner, config_dir, session_id)
        #: What a viewer knows about the session before it binds (§3.4). Only a
        #: REMOTE viewer needs it — the sidebar paints before the bind lands, so a
        #: viewer with no local transcript would otherwise paint "0 messages" and
        #: an empty title. ``None`` (every local caller) means "read the store",
        #: which is what ``cold()`` has always done.
        self._seed = seed
        #: WHAT THIS VIEWER RENDERS ITSELF, and therefore what the OWNER must not
        #: run a second time (``session/runtime/types.py::runtime_must_complete``
        #: is the rule). The default is the attached vocabulary — the full-TUI
        #: viewer has a composer and ``_render_authoritative_slash`` submits a
        #: receipt's ``request`` — and ``()`` is what a ONE-SHOT viewer declares,
        #: because it prints the receipt and exits, so the owner must run the
        #: turn itself. A viewer that claims these types and renders nothing is
        #: the defect this parameter exists for: ``/goal``, ``/agent`` and
        #: ``/team`` set state, started no turn, and exited 0 (review round 1,
        #: MAJOR-2). ``None`` declares nothing at all, which the owner reads the
        #: same way ``()`` reads (undeclared), for a client built before the field.
        self._slash_consumers: Sequence[str] | None = slash_consumers
        self._birth_model: ModelSpec | None = None
        self._model_selection_override = False
        self._takeover_factory = takeover_factory
        self._surface = surface
        self._desktop_visible = False
        self._desktop_can_notify = False
        self._desktop_seen = 0.0
        #: Whether the last desktop state this viewer RECORDED was a
        #: withdrawal (``withdraw_desktop_watch``) rather than a lease. The
        #: dial replays it instead of re-asserting a lease, so a successor
        #: runtime engaged under a closed pane starts detached rather than
        #: resurrecting an attachment nobody holds (round 3, the
        #: transport-bound hole). Cleared by the next real beat.
        self._desktop_withdrawn = False
        #: When this viewer's attach socket last died, for the re-dial gap the
        #: bridge logs (C5, instrumentation only). ``None`` until a drop has
        #: been seen; cleared when a dial reports the gap.
        self._last_drop_at: float | None = None
        self._client: AttachClient | None = None
        # Operator proof held by the client that carried the LAST ask answer,
        # read from that client in the same synchronous step that writes the
        # frame (``_ask_client_method``), so a reconnect between the send and the
        # route's read cannot swap in another connection's state (PR #4127
        # review R1-m2). ``ask_consent_bearing`` reports it.
        self._ask_proof_at_send = False
        #: The pid of the runtime this viewer is dialed into, ``None`` while
        #: cold or between owners. Read by the TUI's startup-cleanup notice to
        #: tell "MY runtime removed sessions" from "some other launch did":
        #: the record on disk names the removing pid, and the viewer attached
        #: to that runtime is the one that should announce (UX round 3, U14).
        self._runtime_pid: int | None = None
        #: Where a runtime for this session should be started. Only a cold
        #: viewer needs it (an attached one inherits the runtime's own cwd);
        #: ``cold()`` sets the real value.
        self._cwd = ""
        #: A ``retiring`` frame's destination, recorded by the SYNCHRONOUS frame
        #: handler and adopted inside ``_bind_lock`` before the engage reads
        #: ``_cwd``. Assigning ``_cwd`` here would race that read (the measured
        #: blocker on ``set_working_directory``), and calling that method from
        #: the handler would retire a runtime that is already retiring.
        self._pending_frame_cwd = ""
        #: Serialises ``_ensure_bound`` so concurrent first-writes engage one
        #: runtime between them rather than one each.
        self._bind_lock = asyncio.Lock()
        #: How many FOREGROUND binds are waiting on ``_bind_lock`` right now.
        #: A counter rather than a flag so two foreground callers cannot have
        #: the first to finish clear the signal out from under the second.
        #: Read by an in-flight BACKGROUND bind, which shortens its remaining
        #: envelope to ``_BACKGROUND_YIELD_BUDGET_S`` the moment this goes
        #: positive — see that constant for why the background bind yields
        #: TIME rather than the lock itself.
        self._foreground_waiting = 0
        #: The EDGE of the counter above, for a background bind already parked
        #: inside its sync wait. The counter alone would need polling; this is
        #: the same "wait on the event, never on the clock" discipline the sync
        #: wait itself follows, so a foreground arrival wakes the background
        #: wait on the turn it happens rather than up to a poll interval later.
        self._foreground_arrived = asyncio.Event()
        #: Whether owner loss may end in an unbound viewer rather than a
        #: takeover. True for a viewer (the runtime owns the lease and this
        #: process must never take it); left False for the legacy attach path,
        #: whose contract is still "recover the conversation into this
        #: process" and whose tests assert exactly that.
        #:
        #: The DESKTOP viewer takes the viewer contract too: its host survives
        #: the runtime and re-dials, so owner loss must leave it unbound rather
        #: than dragging the lease into a process the user cannot see.
        #:
        #: A REMOTE PLACEMENT TAKES IT UNCONDITIONALLY, and this is a protection
        #: rather than a preference (§1.3). The takeover factory is the CLI's
        #: closure that builds a LOCAL in-process session from a LOCAL transcript
        #: (``cli.py``'s ``session_factory``); for a session whose transcript is on
        #: another device there is nothing here to take over, and a facade that
        #: tried would manufacture a second writer for one transcript the first
        #: time a link blipped — INV-1's counterexample. So owner loss goes cold and
        #: reports the device, and the mesh passes a ``_no_takeover``-shaped
        #: factory.
        self._can_go_cold = surface == "desktop" or not self._owner.placement.is_local
        #: The BUILD the runtime on the other end is running, read off its
        #: discovery record at dial. ``""`` on a facade that has never bound,
        #: and on one bound to a runtime older than the field — the TUI treats
        #: those two the same way (it has no build to compare against) and
        #: distinguishes them by whether the facade is cold, not by this
        #: value. See ``app.py::_check_build_skew``.
        self.runtime_version: str = ""
        self.runtime_source_ref: str = ""
        #: Why this viewer opened WITHOUT live state, when that was not the
        #: ordinary "no runtime was running" case. Set by the launcher when an
        #: attach to a live runtime failed and it fell back to cold; the TUI
        #: prints it once on adoption so the user is told why the session came
        #: up bare instead of being left to guess (UX round 1, U2).
        self.degraded_reason: str = ""
        #: The launcher opened this viewer cold IN FRONT OF a live owner it will
        #: bind to behind the paint (``lop --resume`` / ``/resume`` onto a live
        #: owner whose conversation is on disk). The TUI reads it to narrate and
        #: bound that attach, which the ordinary cold open does not need: there
        #: nothing is waiting on an owner that exists. Set by the caller that
        #: chose paint-first, never inferred here.
        self.attach_behind: bool = False
        #: Told when the runtime vanished for good; see ``_go_cold``.
        self._went_cold_callback: Callable[[], Any] | None = None
        #: Told when the runtime retired ITSELF for a newer build (the
        #: ``retiring`` frame): the app re-engages eagerly so the band never
        #: shows the cold state for a refresh the user did not ask for. See
        #: ``_go_cold(refresh=True)``.
        self._refresh_callback: Callable[[], Any] | None = None
        self._owner_view_callback: Callable[[bool], None] | None = None
        #: The connection whose canonical sync this facade last finished; see
        #: :attr:`owner_stream_live`.
        self._synced_client: Any | None = None
        #: The device a MOVE took this conversation to, learned from the
        #: ``retiring`` frame's own reason (``MOVED_REASON``) — the disconnect
        #: handler's one output about where the viewer's conversation now
        #: lives. Empty until a move retires this viewer; a surface reads it
        #: via :attr:`moved_to`.
        self._moved_to: str = ""
        #: Told the moment the ``retiring`` frame ARRIVES (not at the close),
        #: and only when the runtime says it is DRAINING. The refresh callback
        #: above is the end of the handover and owns the re-engage; this one is
        #: the start, and it is the only moment at which a viewer can warn the
        #: operator before their next message is refused — on the drain rung the
        #: EOF is ~26 s away, and every second of it the composer accepts text
        #: that will be refused (UX round 3, U1; QA round 3, Q-1). It is called
        #: with the frame's ``leaving`` phrase — the trigger's own words — so a
        #: host can paint a sentence about the trigger that produced the drain
        #: rather than about drains in general (design round 3, D6). ``""`` here
        #: means THE FRAME NAMED NO TRIGGER AT ALL, not "a runtime older than the
        #: key": a runtime older than the key that signal-drained hands over
        #: ``LEAVING_ON_SIGNAL``, because the frame's own ``reason``/``to`` decide
        #: (:func:`types.drain_phrase_for_frame`) and have done since design round
        #: 4, D9 (agent review round 5, MINOR-2).
        #: The drain/window callback: the frame's leaving PHRASE, plus the update
        #: window's build pair as a keyword ("" when the frame carries no window).
        self._drain_callback: Callable[..., Any] | None = None
        #: Whether ``_drain_callback`` accepts that keyword, resolved once when it is
        #: set: the call site is inside a blanket exception guard, so the answer has
        #: to be known BEFORE the call rather than discovered by catching a TypeError
        #: (see :func:`_accepts_updating`).
        self._drain_callback_takes_updating: bool = False
        #: True once THIS follower asked the owner to stop the session
        #: (``request_stop`` acked) or the wire evidence says the session was
        #: deliberately ended (the owner served the stop and unpublished).
        #: Owner loss after THAT is the request landing, not a death:
        #: ``_recover_runtime`` must not take over the conversation a stop
        #: just ended (it would republish a live record for a stopped
        #: session, and its next prompt would be refused against the
        #: ``stopped_at`` marker the stop stamped).
        self._deliberate_stop = False
        #: Told to the app when this viewer's session ends deliberately, so
        #: the screen can say so instead of reporting an owner-death recovery
        #: that is not happening.
        self._stopped_callback: Callable[[], Any] | None = None
        self._stopped_announced = False
        # The projection callback authenticates the welcome identity only. Full
        # TUI semantics come exclusively from the canonical v5 state stream.
        self._frontend_future: asyncio.Future[FrontendSync] | None = None
        #: WHY the last READ-attach served cold, in the wire vocabulary of
        #: ``docs/DESKTOP_API.md`` (``"no-runtime" | "owner-silent" |
        #: "owner-leaving"``). ``None`` until a read classifies this facade;
        #: :attr:`cold_reason` defaults the token for a cold facade, so a
        #: renderer that knew only the ``cold`` boolean is unaffected.
        self._read_cold_reason: str | None = None
        #: A READ-MODE negative memo: a monotonic deadline until which the last
        #: "this owner answered no record" (the locate's ``(None, None)``) is
        #: trusted instead of re-asking the peer. Armed by
        #: :meth:`attach_existing`'s no-record arm; cleared the moment a locate
        #: SEES a record (a control-mode attach discovering a runtime, or an
        #: expired window's own ask), so the next read dials. See
        #: ``NO_OWNER_MEMO_S`` — including what a read inside the window trades.
        self._no_owner_until: float = 0.0
        #: When this viewer last had a ROUND TRIP TO THE OWNER ANSWERED, as
        #: ``time.time()``, or ``None`` for a facade that has never had one. The
        #: evidence a status frame is allowed to publish "live" on; see
        #: :attr:`verified_at` and :meth:`_note_wire_answer`.
        #:
        #: ``None`` IS LOAD-BEARING, not a default: a cold facade — the ones
        #: ``saved_preview`` builds, and every facade before its first sync —
        #: must carry NO stamp, so that "a cold facade never reports a
        #: verification" is an invariant a test can hold rather than a
        #: convention. It is written in exactly one place and cleared in none:
        #: a stamp that stops advancing is what makes a killed owner stale
        #: rather than fresh, and clearing one on a resync would turn a live,
        #: mid-refresh session cold (the conflation ``owner_reachable`` exists
        #: to prevent).
        self._verified_at: float | None = None
        #: An authenticated dial RETAINED past a read's envelope, waiting for a
        #: canonical sync that arrived too late for the read that opened it.
        #: The socket is a residency term of the runtime's own exit predicate,
        #: so this is a state to leave DELIBERATELY: :meth:`_await_late_sync`
        #: abandons it at ``SYNC_LANDING_DEADLINE_S``, ``dispose`` cancels it,
        #: and any later dial supersedes it.
        self._socketed_unsynced = False
        self._sync_landing_task: asyncio.Task[None] | None = None
        self._frontend_store: FrontendStateStore | None = None
        #: Set by the desktop bridge; see :meth:`set_local_cwd_callback`.
        self._local_cwd_callback: Callable[[str], Any] | None = None
        self._local_replay_watermark: tuple[int | None, int] | None = None
        self._history_resync_callback: Callable[[], None] | None = None
        #: Store for media that the owner externalized on the live wire, built
        #: on first use (:meth:`_attachment_store`). ``None`` until a frame
        #: actually references an attachment, so a viewer that never sees one
        #: never resolves the path.
        self._wire_attachments: AttachmentStore | None = None
        self.jobs = SnapshotJobs()
        self.wake_scheduler = SnapshotWakeScheduler()
        #: The band's monitor half reads this exactly like the live scheduler
        #: (``.monitors`` / ``.runtime(id).counters``); the runtime's scheduler
        #: is in-process only, so a viewer — and the TUI opens every session as
        #: one (``cli.py``'s ``viewer_factory``) — answers from the canonical
        #: rows the owner publishes. Without it the band finds no scheduler,
        #: reports no monitors, and hides: an armed watch looking absent on the
        #: one surface built to show it. The snapshot also declares
        #: ``clocks_are_published``, so the band paints what the owner reported
        #: instead of judging a frozen deadline against its own clock.
        self.monitor_scheduler = SnapshotMonitorScheduler()
        self.mcp_manager = SnapshotMcpManager()
        # The full-page subagent view's hierarchy keys read this facade; built
        # from the canonical jobs so a follower's parent/peer/child navigation
        # works on the same authoritative graph the owner's does (U5).
        self._subagent_comms = SnapshotSubagentComms()
        self.mcp_startup: Any | None = None
        self._history: list[Any] = []
        #: ``{entry id: true entry ts}`` the OWNER shipped on the display pages
        #: this facade loaded, and ONLY those. A row absent from it has no provable
        #: entry time (subtracted from the owner's display replay, or arrived live
        #: after the page) — see :meth:`history_entry_times`. Kept in step with
        #: ``_history``: same loaded interval, same lifetime.
        self._entry_times: dict[str, float] = {}
        #: THE RETAINED SOURCE DOMAIN (complete peer-source contract): the last
        #: owner-attested ``(journal_generation, observed_at)`` seen on THIS
        #: attachment's order wakes, and the raw-ID ordinals attested for that
        #: generation. Watched only — never synthesized, never fetched. A wake
        #: observed while this attachment was disconnected is unreplayable (the
        #: sync seed does not carry the family), so omission is the designed
        #: common case and the fallback (authority GET -> payload-by-ID) is the
        #: contract's answer for it, never wrong display. Disposed on every
        #: rebind; a delta may only claim the domain while
        #: ``_source_domain_client`` is still the client it was observed under.
        self._source_domain: tuple[str, float] | None = None
        self._source_ordinals: dict[str, int] = {}
        self._source_domain_client: AttachClient | None = None
        self._live_history: dict[str, Any] = {}
        self._display_window_requested = not self._owner.placement.is_local
        # (the line above used to be a flat ``False``. A REMOTE VIEWER ALWAYS
        # ASKS FOR THE WINDOW — §3.4 — because the window is how history arrives
        # over the wire at all, and a remote viewer without one would take the
        # legacy local-transcript fallback, which for a remote session is the read
        # that must not lie. The later `connect`/`cold` assignments still win,
        # which is what keeps every local caller byte-identical.)
        self.saved_preview_partial = False
        self._runtime_record: SessionRecord | None = None
        self._display_refresh_lock = asyncio.Lock()
        self._display_refresh_task: asyncio.Task[None] | None = None
        self._prompt_completion_waiters: set[asyncio.Future[AgentEndEvent]] = set()
        self._prompt_completion_observers: set[EventHandler] = set()
        self._display_invalidated = False
        self._display_revision = 0
        self._loaded_history_generation = 0
        self._display_window_supported = False
        #: A degraded canonical delta is owed a fresh snapshot. Separate from
        #: ``_display_invalidated`` because that flag is about display history
        #: and is gated on a windowed-history owner; this one is about canonical
        #: FIELDS and applies to every follower. See
        #: ``_resync_after_degraded_delta``.
        self._frontend_resync_pending = False
        #: The pending BACKOFF timer for a re-sync that failed against a live
        #: socket. Held so ``dispose`` can cancel it: the debt outlives one
        #: attempt, so without a retry a single transient RPC failure leaves the
        #: follower permanently stale behind a satisfied gap check.
        self._degraded_resync_retry_task: asyncio.Task[None] | None = None
        self._frontend_refresh_cut: tuple[str, int] | None = None
        self._hydrated_once = False
        #: The rows a COLD facade painted from disk before it ever bound, by id.
        #: Set by :meth:`cold` / :meth:`saved_preview` and consumed by the first
        #: :meth:`_load_frontend_history`, the one place that can see what the
        #: owner wrote between that read and the bind (see
        #: :meth:`_replay_cold_gap`).
        self._cold_painted_ids: set[str] | None = None
        self._display_history: DisplayHistoryWindow | None = None
        self._history_hydrated = True
        #: Whether the PRE-COMPACTION rows behind the context replay are
        #: loaded (or absent). Separate from ``_history_hydrated`` on purpose;
        #: see :attr:`history_before_token`. Starts ``True`` so a session with
        #: no owner window behaves exactly as it did before this existed.
        self._audit_exhausted = True
        self._durable_seed_ids: set[str] = set()
        self._durable_seed_tool_ids: set[str] = set()
        self._history_ids: set[str] = set()
        #: The durable frontend checkpoint, handed from the threaded history
        #: read to the cold path's restore so the roster/todo/title recovery
        #: costs no second parse. A small dict rather than the parsed
        #: ``Transcript`` deliberately: retaining the transcript pinned every
        #: entry (1.23x file size) for the life of a warm attach that never
        #: wanted it (review round 1, C2). Only ``cold()`` asks for it, and it
        #: is cleared the moment that consumes it.
        self._cold_checkpoint: dict[str, Any] | None = None
        #: The newest usage RECEIPT the journal holds, stashed during that same
        #: suffix read so a cold open can seed its accounting from the
        #: conversation's own history when the checkpoint leaves the fields null
        #: (``_seed_cold_usage``). The checkpoint is written only by a runtime
        #: with a frontend attached at turn end, and a desktop detaches between
        #: requests — so on this surface the row is usually ABSENT and the
        #: transcript is the only place the reading exists. Parsed from the
        #: entries the suffix read already had; there is no second parse and no
        #: second read of a file that is 103 MB at the top end.
        self._cold_seed_usage: Usage | None = None
        self._cold_boundary: SpendBoundary | None = None
        self._cold_boundary_pending_dir: Path | None = None
        self._cold_boundary_resolved = False
        self._cold_seed_inherited = False
        #: The durable per-session spend record, stashed during the SAME suffix
        #: read (the reader was widened to serve both custom types in one pass).
        #: This is the cold surface's money: without it the cold path prices one
        #: receipt as a FLOOR and keeps the 92.3% behaviour the owner path no
        #: longer has — the classic "fixed one end, left the mirror" defect
        #: (design R5).
        self._cold_spend: dict[str, Any] | None = None
        #: Where the spend record and the turn-end checkpoint sat in the journal,
        #: from the same suffix read (``ReplaySuffix.checkpoint_order``; LOWER is
        #: NEWER). The two carry money and can disagree, and only their own order
        #: in the transcript can settle which one speaks for the session — see
        #: ``_seed_cold_usage`` (QA round 1, Q2).
        self._cold_order: dict[str, int] = {}
        #: The conversation's own journalled model selection, as read while
        #: synthesising cold state. Held so the seeding can attribute a receipt
        #: that predates the serving-identity stamp (``usage_seed.reading_
        #: identity``) without reading the transcript's head a second time.
        self._cold_selection: StoredModelSelection | None = None
        # Message ids whose row the follower has ALREADY painted live. The sync
        # seed and relayed stream are filtered against this set as well as
        # ``_history_ids``, so a turn that became durable mid-join — or a
        # completed turn re-advertised by a fresh sync after reconnect — can
        # never paint twice (M4). Rebuilt on each sync from durable rows +
        # painted ids.
        self._message_events: set[str] = set()
        # Lifecycle-progress filter for the live relay, separate from
        # ``_message_events`` by necessity: one message id stamps its START,
        # UPDATE and END events alike, so dedupe by id alone dropped the update
        # and end of every live message (BLOCKER-1, review round 2). The value
        # ranks the phases 0→3 and only a phase at or BELOW the rank already
        # delivered for that id is a true replay duplicate — a legitimately
        # later phase for the same id must always pass.
        self._live_message_phase: dict[str, int] = {}
        self._handlers: list[EventHandler] = []
        self._event_observers: list[EventHandler] = []
        #: In-flight owner switch requests (``_switch_on_owner``), held so the
        #: tasks are not collected before their notice is delivered.
        self._switch_tasks: set[asyncio.Task[None]] = set()
        # Events arriving before OperatorApp adopts/subscribes are retained;
        # otherwise a fast owner can stream between factory return and app
        # adoption and the first visible delta vanishes.
        self._buffered_events: list[AgentEvent[Any]] = []
        # Older buffered frames can already have reached observers while waiting
        # for a caller. Only the new sync frames still need observer delivery.
        self._pending_observer_ids: set[int] = set()
        self._ready_for_events = False
        self._approval_handler: ApprovalGate | None = None
        #: Where a REFUSED gate reply goes when the host has a surface for it
        #: (see ``set_gate_refusal_handler``): unset means "log it".
        self._gate_refusal_handler: Callable[[BaseException], None] | None = None
        #: Where an answer that was ACCEPTED here and never REACHED the owner
        #: goes (see ``set_gate_undelivered_handler``): unset means "log it".
        #: A separate channel from the refusal above because it is a separate
        #: fact — nothing refused this reply, nothing received it — and the two
        #: need different words on screen.
        self._gate_undelivered_handler: GateUndeliveredHandler | None = None
        self._ask_handler: AskUserFn | None = None
        self._gate_task: asyncio.Task[None] | None = None
        self._gates_detached = False
        self._background_approval = False
        self._keep_gate_reply = False
        self._gate_answered_key: tuple[str, str, int] | None = None
        #: The last refused gate reply already carried to the host, as
        #: ``(gate identity, sentence)``. One notice per STATE — see
        #: ``_refusal_is_new_state``; a new gate or a changed sentence speaks.
        self._gate_refusal_notified: tuple[tuple[str, str, int] | None, str] | None = None
        # Snapshot creation is not retryable: navigation must retire the UI,
        # not close the response channel after the owner has begun a copy.
        self._snapshot_clients: dict[AttachClient, int] = {}
        # One ask card keeps its request id while advancing through questions.
        # The question index is therefore part of the gate identity: request id
        # alone made Q2 look like a duplicate of Q1 and stranded the owner gate.
        self._gate_key: tuple[str, str, int] | None = None
        #: The viewer's mirror of the owner's Team Bridge latch; see
        #: :attr:`bridge_taint_latch`.
        self._owner_bridge_latch = BridgeTaintLatch(mirror=True)
        self._disposed = False
        self._recovering = False
        self._recovery_task: asyncio.Task[None] | None = None
        #: Generation of the turn that was live when the socket dropped, or
        #: ``None`` when nothing was streaming. Recovery uses this to decide
        #: whether to synthesise an ``AgentEndEvent``: a rebind to the same
        #: live generation must not, or the ledger paints a false
        #: "interrupted" on a turn the runtime is still running.
        self._suspect_generation: int | None = None
        #: Set by ``_settle_suspect_turn`` when recovery rebound to the same
        #: live generation. ``_finish_sync`` then seeds only ``AgentStartEvent``
        #: — replaying ``live_events`` would duplicate tool cards the ledger
        #: already holds (test 16: "seeded start only").
        self._same_live_turn = False
        self._takeover_callback: Callable[[Any], Any] | None = None
        # Input submitted while the owner rotates waits here instead of failing
        # out of the composer's turn worker. On reattach it goes over the fresh
        # socket; on takeover it goes straight to the real Session after the
        # preserving adoption callback completes. Keystrokes remain editable in
        # the standard composer throughout — no attach/recovery UI state.
        self._runtime_ready = asyncio.Event()
        # Socket delivery can outrun the coroutine installing its initial sync.
        # Buffer that suffix until its epoch, rather than the cold disk epoch,
        # is authoritative. None means the canonical boundary is installed.
        self._pending_frontend_updates: list[dict[str, Any]] | None = None
        # The dial whose first subscriber frame is still owed. Unlike the
        # pre-install buffer, this spans replay AND the history await.
        self._deferred_rollover: asyncio.Future[FrontendSync] | None = None
        self._takeover_target: Any | None = None
        self._streaming = False
        self._generation = 0
        #: Whether the app-side controller asked this viewer to PARK its delta
        #: grade event traffic (see :meth:`set_event_mute`). Remembered rather
        #: than only sent, because the mute is per CONNECTION: a reconnect
        #: starts unmuted and only this flag can put the mute back.
        self._event_mute_requested = False
        self._event_mute_tasks: set[asyncio.Task[None]] = set()
        #: Whether this viewer last told the owner it is DISPLAYING the session
        #: (see ``viewer_watch``). Remembered for the same reason the mute
        #: above is: the claim is per CONNECTION and a fresh socket defaults to
        #: displaying, so a parked source that redialed would silently resume
        #: suppressing the owner's parked-gate notification until it was
        #: released. ``True`` is the pre-signal behaviour and the honest start:
        #: a source that has never declared otherwise IS the one on screen for
        #: every single-session viewer.
        self._viewer_displaying = True
        self._name_state = ConversationName()
        self._model: ModelSpec | None = None
        # Double-Esc subagent cancel: the synchronous protocol method issues
        # the authoritative op, and the owner's confirmed count replaces the
        # optimistic notice through this app-installed callback.
        self._cancel_resolution: Callable[[int], None] | None = None
        # "What this signature is about to authorise", from ``effect_copy``, for the
        # app to paint while the presence prompt is up — see
        # ``set_operator_prompt_notice`` for why this pane is the surface that has
        # to carry it and why nothing else can.
        self._operator_prompt_notice: Callable[[str], None] | None = None
        self._cancel_task: asyncio.Task[None] | None = None
        # Esc-recall's twin of the pair above: the synchronous protocol method
        # answers optimistically from local state and the owner's REJECTION —
        # the steer was already drained — comes back through this callback, so
        # the app can warn instead of leaving the user to press Enter on a
        # composer whose text is still queued (a silent double-send).
        self._recall_resolution: Callable[[str], None] | None = None
        # The recall seam's sibling, for the OTHER way a queued steer can fail:
        # the bind itself. `steer_message` is fire-and-forget, so a refused bind
        # used to surface only as "Task exception was never retrieved" in the
        # log while the transcript kept a row promising a delivery that never
        # came (`still queued — sends with that next message`). Called with the
        # message id so the app can lift the steer back into the composer and
        # say what happened (QA round 2, Q-1).
        self._steer_failure: Callable[[str], None] | None = None
        #: Held ONLY to keep a strong reference — asyncio does not, and a
        #: garbage-collected task would drop the refusal the app is waiting
        #: for. Deliberately not awaited or cancelled in `dispose`, matching
        #: `_cancel_task` beside it: both are one short request whose whole
        #: purpose is the callback at its end, and cancelling that at teardown
        #: would suppress the warning in exactly the disconnect case it exists
        #: for. The app's own session check is what stops a late refusal
        #: painting on a conversation that has since been swapped away.
        self._recall_task: asyncio.Task[None] | None = None
        # Teams and agent profiles are LOCAL CONFIG, not runtime state: they
        # live in `<config_dir>/teams` and `<config_dir>/agents`, the same
        # files `lop team`/`lop agents` read with no session at all. So a
        # viewer answers them from its OWN config dir rather than asking a
        # runtime — which is what makes `/team` and `/agent` work on a COLD
        # session, where there is no runtime to ask and never will be until
        # the first message engages one.
        #
        # This is the invariant that regressed in the viewer transition: the
        # TUI reads both registries off the SESSION object
        # (`_team_registry()`, `_agent_profile_rows()`), and `Session`
        # supplied them while `AttachedSession` did not, so every `/team` and
        # `/agent` surface silently answered "unavailable" once `lop` stopped
        # building a `Session`. Anything the TUI reads off the session has to
        # exist on BOTH implementations or it fails only on the viewer path.
        #
        # Built lazily and cached: constructing a registry walks the config
        # tree (and `TeamRegistry.__init__` runs crash recovery), which a
        # session that never types `/team` must not pay at boot.
        self._team_registry_cache: Any | None = None
        self._project_registry_cache: Any | None = None
        self._agent_registry_cache: Any | None = None
        # FAILURE is latched as well as success (R3). Returning None out of the
        # `except` without recording it left the cache empty, so the next read
        # re-entered the whole constructor: 25 property reads against a raising
        # constructor measured 25 constructions. The picker re-derives its rows
        # on EVERY keystroke, so an unreadable registry would put a directory
        # walk plus a recovery probe on the typing path — the exact cost
        # `teams.py` keeps off that loop ("a reader that waited turned an
        # ordinary keystroke into a multi-second freeze").
        #
        # The latch is a COOLDOWN, not a tombstone (R7). A permanent latch
        # makes any transient failure — a full disk that clears, a directory
        # being rewritten by a concurrent `lop team` — cost `/team` and
        # `/agent` for the entire life of the session, silently and with no way
        # back short of restarting. Timestamps rather than a bool, so a burst
        # of keystrokes still pays exactly one construction while a genuinely
        # repaired registry heals on its own.
        #
        # Same shape and the same budget as `TeamRegistry`'s own read-path
        # recovery cooldown (`_READ_RECOVERY_COOLDOWN_S`), deliberately: one
        # retry convention in the codebase, not a second one invented here.
        self._team_registry_failed_at: float | None = None
        self._project_registry_failed_at: float | None = None
        self._agent_registry_failed_at: float | None = None

    def _within_registry_cooldown(self, failed_at: float | None) -> bool:
        """Whether a failed registry construction is still too recent to retry.

        Keeps a burst of keystrokes to ONE construction (the picker re-derives
        its rows per character) while letting a repaired registry recover
        without restarting the session — see the constructor's note on why a
        permanent latch is the wrong trade.

        ``monotonic`` because this is an elapsed-time question: a wall-clock
        source would let an NTP correction either suppress the retry for hours
        or defeat the cooldown entirely.
        """
        if failed_at is None:
            return False
        from local_operator.teams import _READ_RECOVERY_COOLDOWN_S

        return (time.monotonic() - failed_at) < _READ_RECOVERY_COOLDOWN_S

    @property
    def team_registry(self) -> Any | None:
        """The teams on this machine, read from the viewer's own config dir.

        Mirrors the attribute ``Session`` carries so the TUI's
        ``_team_registry()`` — a plain ``getattr(session, "team_registry")`` —
        resolves identically whichever session implementation it holds.

        Failure degrades ONE feature rather than the session, the same
        discipline ``session_factory`` applies to its own construction: a
        stranded backup or an unreadable ``teams`` directory leaves ``/team``
        reporting "teams are unavailable" instead of taking the conversation
        down with it. The registry itself still refuses to answer with a
        half-truth (see ``TeamRegistry._raise_if_recovery_failed``).
        """
        if self._team_registry_cache is None:
            if self._within_registry_cooldown(self._team_registry_failed_at):
                return None
            from local_operator.profile_scope import scope_team_registry
            from local_operator.teams import TeamRegistry

            try:
                # The viewer reads the session's scoped store beside the global
                # one, so /team works on a COLD session exactly as it does on a
                # live owner (LOH-9). A session with no local directory (a peer
                # conversation) simply has no scoped rows to add.
                self._team_registry_cache = scope_team_registry(
                    TeamRegistry(self._config_dir),
                    self._config_dir / "sessions" / self._session_id,
                )
            except Exception:  # noqa: BLE001 — one feature must not break the session
                self._team_registry_failed_at = time.monotonic()
                return None
        return self._team_registry_cache

    @property
    def project_registry(self) -> Any | None:
        """The projects on this machine, read from the viewer's own config dir.

        The sibling of :attr:`team_registry` and written for the same reason:
        the TUI and the desktop entity routes read registries off the SESSION
        object, and an ``AttachedSession`` that lacked this property would make
        every ``/project`` surface answer "unavailable" on the viewer path
        while working on an in-process ``Session`` — the exact regression that
        comment block above records for teams and agents.

        Same lazy construction, same degrade-one-feature guard, same cooldown
        latch: ``ProjectRegistry.__init__`` is read-only (it creates nothing)
        but still walks the store once, so a session that never types
        ``/project`` must not pay it at boot.
        """
        if self._project_registry_cache is None:
            if self._within_registry_cooldown(self._project_registry_failed_at):
                return None
            from local_operator.projects import ProjectRegistry

            try:
                # Lazy + lite so first access on a viewer never pays an eager
                # full-directory JSON parse across all project records.
                self._project_registry_cache = ProjectRegistry(
                    self._config_dir, lazy=True, lite=True
                )
            except Exception:  # noqa: BLE001 — one feature must not break the session
                self._project_registry_failed_at = time.monotonic()
                return None
        return self._project_registry_cache

    @property
    def agent_registry(self) -> Any | None:
        """The agent profiles on this machine, from the viewer's own config dir.

        The sibling of :attr:`team_registry`, and broken by the same
        mechanism: ``/agent``'s listing and launch both read this off the
        session (``_agent_profile_rows``, ``_cmd_agent``). Same lazy
        construction, same degrade-one-feature guard, same failure latch.

        NOT symmetric with :attr:`team_registry` in one respect, which is
        recorded here rather than silently inherited (R4):
        ``AgentRegistry.__init__`` creates ``<config_dir>`` and
        ``<config_dir>/agents`` and runs its two migrations, so READING this
        property writes to disk. ``TeamRegistry`` deliberately does the
        opposite ("No mkdir here: every interactive session constructs a
        registry, and an unused feature must not litter the config dir").

        The asymmetry is pre-existing and left alone on purpose: every other
        host that offers `/agent` — the CLI, `exec`, the server, the mobile
        daemon — constructs the same registry the same way, so the directory a
        viewer creates is one every other entry point would have created
        anyway. Changing the constructor to match ``TeamRegistry`` is a change
        to shared behaviour with its own blast radius, not a fix belonging to
        this regression. What is new here is only that the construction now
        also happens on a viewer.
        """
        if self._agent_registry_cache is None:
            if self._within_registry_cooldown(self._agent_registry_failed_at):
                return None
            from local_operator.agents import AgentRegistry
            from local_operator.profile_scope import scope_agent_registry

            try:
                self._agent_registry_cache = scope_agent_registry(
                    AgentRegistry(self._config_dir),
                    self._config_dir / "sessions" / self._session_id,
                )
            except Exception:  # noqa: BLE001 — one feature must not break the session
                self._agent_registry_failed_at = time.monotonic()
                return None
        return self._agent_registry_cache

    @classmethod
    async def connect(
        cls,
        record: SessionRecord,
        session_id: str,
        *,
        config_dir: Path,
        takeover_factory: Callable[[], Any],
        display_window: bool = False,
        surface: str = "terminal",
        viewer: bool = False,
    ) -> "AttachedSession":
        """Attach to a LIVE owner, under one of two owner-loss contracts.

        ``viewer`` selects which, and it is the ONLY knob for it (there is
        deliberately no new ``surface`` value: ``surface`` is written on the
        wire to the runtime, while this is purely local — see ``_dial``).
        False, the default, is the legacy attach contract: owner loss is
        recovered by TAKING OVER the conversation, and a facade built this way
        returns from ``_ensure_bound`` without dialling (``_can_go_cold`` is
        False on it) unless recovery is releasing it. False does not BY ITSELF
        imply the flag is unset, though: this keyword adds the capability, and
        ``__init__`` sets it independently for ``surface="desktop"``. No caller
        passes both today (no ``connect`` caller passes ``surface`` at all), so
        the two are disjoint — but they are separate switches, and a future
        ``connect(..., surface="desktop", viewer=False)`` would still be a
        viewer, which is the asymmetry to keep in mind rather than a
        contradiction to resolve here.

        True builds the VIEWER contract instead — the same one ``cold`` and
        ``saved_preview`` set, and the only one this keyword asks for: owner
        loss may end with the facade UNBOUND (``_go_cold``), which it reports
        as ``is_cold`` while keeping the transcript on screen, and the next
        action rebinds it through ``_ensure_bound``. That is set by
        ``_can_go_cold`` and it is what makes a cold facade actively
        REBINDABLE: ``_ensure_bound``'s first guard returns immediately while
        the flag is False, so a facade that lost its owner WITHOUT the flag can
        never bind again — the silent no-op that turned a routine drop into a
        permanent "Reconnect failed".

        WHY THE CALLERS DIFFER, which is the whole point of this parameter.
        ``/resume`` (and the startup attach, and ``lop --resume``) must keep the
        legacy contract: those callers exist to put the user in FRONT of the
        conversation, so recovering it into this process is the correct end. A
        SIDEBAR lease is the opposite: a parked, delta-muted source nobody is
        looking at (see ``_lease_sidebar_source``), whose takeover factory
        raises by construction, so "recover" would mean owning a conversation
        the user has not chosen — and whose loss is therefore an ordinary event
        to be healed on the click, not a failure to report.
        """
        refusal = frontend_attach_refusal(record)
        if refusal is not None:
            raise ConnectionError(refusal)
        self = cls(
            config_dir=config_dir,
            session_id=session_id,
            takeover_factory=takeover_factory,
            surface=surface,
        )
        if viewer:
            # The flag, not a second code path: everything downstream already
            # reads this one capability (``_ensure_bound``, the recovery loop's
            # cold arm, ``_give_up_recovery``). Setting it here is the same act
            # ``saved_preview`` performs at construction time.
            self._can_go_cold = True
        self._display_window_requested = display_window
        pending_sync = await self._dial(record)
        try:
            # FOREGROUND envelope: every caller of ``connect`` has a user
            # waiting on a specific action (`/resume`, the startup attach,
            # `lop --resume`), and this budget composes with the welcome ack
            # ahead of it. The generous backstop belongs to binds nobody is
            # watching, not to this one.
            frontend = await self._await_frontend(pending_sync, timeout=FRONTEND_SYNC_FOREGROUND_S)
            self._install_frontend(frontend.snapshot)
            await self._load_frontend_history(frontend)
        except BaseException:
            # The caller gets the error and no facade — so nothing would ever
            # close the connection ``_dial`` just opened. See
            # ``_discard_rejected_client`` for the leak this closes.
            self._discard_rejected_client()
            raise
        self._finish_sync()
        return self

    @classmethod
    async def saved_preview(
        cls,
        session_id: str,
        *,
        config_dir: Path,
        cwd: str,
        takeover_factory: Callable[[], Any],
    ) -> "AttachedSession":
        """Expose saved rows without waiting on a runtime or loading its journal.

        This is a display facade, not canonical input readiness. The sidebar
        keeps mutation gates closed until the usual owner sync finishes. Keep
        config/auth resolution off this path too: even metadata can block on an
        external provider. The authenticated snapshot supplies it on binding.
        """
        from local_operator.session.frontend_state import FrontendModelSpec
        from local_operator.session.saved_preview import (
            SavedPreview,
            read_saved_preview,
        )

        try:
            preview = await asyncio.to_thread(
                read_saved_preview, config_dir / "sessions" / session_id
            )
        except FileNotFoundError:
            from local_operator.mobile.attach_client import find_runtime_record

            # A speculative live owner can deliberately defer creating its
            # journal until its first write. Only an actual discoverable owner
            # proves that empty state; a stale catalog row proves nothing.
            record, owner = await asyncio.to_thread(find_runtime_record, config_dir, session_id)
            if record is None or owner is None:
                raise FileNotFoundError("This conversation is no longer available") from None
            preview = SavedPreview([], False, record.cwd or cwd)
        self = cls(config_dir=config_dir, session_id=session_id, takeover_factory=takeover_factory)
        self._cwd = preview.cwd or cwd
        self.saved_preview_partial = preview.partial
        self._can_go_cold = True
        self._display_window_requested = True
        self._bind_history(preview.messages, None, drop_history_duplicates=True)
        self._cold_painted_ids = set(self._history_ids)
        model = FrontendModelSpec(provider="", model_id="")
        self._install_frontend(
            FrontendSessionState(
                session_id=session_id,
                epoch=f"cold-{session_id}",
                cwd=self._cwd,
                selected_model=model,
                effective_model=model,
                # Issue #2014: an explicit EMPTY STATEMENT, not the ``{}`` sentinel
                # that means "a host older than this field". Nothing is attached
                # at this point in the cold open (there is no checkpoint read
                # yet), so the honest answer is "nobody" — a client can render
                # that — while ``{}`` would tell it to guess.
                effective_identity=effective_identity_for(active_agent="", team=""),
            )
        )
        self._finish_sync()
        self._runtime_ready.set()
        return self

    def install_saved_facts(self, state: Any) -> None:
        """Put a saved conversation's DURABLE facts on its preview facade.

        A ``saved_preview`` facade installs an empty placeholder state on
        purpose — config and auth resolution stay off the open path (see that
        method's docstring) — so every surface reading ``session.frontend_state``
        painted nothing until the owner bound, then reflowed at the bind. The
        band (model, effort, cwd, context, cost, title) and the dock's todo
        panel are both such surfaces, and the conversation-open finality audit
        measured each moving after first paint for data that had not changed
        (TUI-FINALITY-DESIGN D1/D2: a warm reopen filled a 39-row viewport where
        the bound frame has 26, then trimmed the history it had painted).

        So the caller hands over the newest state the journal — or this process's
        last bound frame — already holds, and this installs its DISPLAY facts
        only: :func:`_saved_facts_only` rebuilds the snapshot from a WHITELIST of
        durable fields and resets every other field of the model to its declared
        default. That is what clears live authority — the turn indicator, the
        activity clock, the steering queue, the gate, the ask queue and its
        counters, the attention receipt and every child that is not settled — and
        it does so exhaustively rather than by a list of names that would silently
        admit the next live field someone adds. ``epoch``/``sequence`` are
        re-stamped, so this can never be read as the runtime that wrote the row;
        the owner's own install replaces it wholesale on the bind. A state naming
        a DIFFERENT session (a fork's inherited row) keeps its durable facts and
        takes this session's identity, exactly as the runtime's own restore does
        (``_inherited_identity_fixups``).

        Never raises: a cosmetic install must not be able to fail an open.
        """
        try:
            shown = state.model_copy(update=_saved_facts_only(state, self._session_id))
            self._install_frontend(shown)
        except Exception:  # noqa: BLE001 — a cosmetic install never fails an open
            logger.debug("saved facts not installed on the preview facade", exc_info=True)

    @classmethod
    async def cold(
        cls,
        session_id: str,
        *,
        config_dir: Path,
        cwd: str,
        takeover_factory: Callable[[], Any],
        surface: str = "terminal",
        initial_model: ModelSpec | None = None,
        model_selection_override: bool = False,
        owner: "SessionOwner | None" = None,
        seed: "SessionSeed | None" = None,
        slash_consumers: Sequence[str] | None = ATTACHED_SLASH_CONSUMERS,
        deferred_history: bool = False,
        skip_local_history_replay: bool = False,
        frontend_apply_executor: "concurrent.futures.ThreadPoolExecutor | None" = None,
        _trace_span: str | None = None,
    ) -> "AttachedSession":
        """A viewer bound to NOTHING: durable history and a spool, no runtime.

        The state ``lop`` boots into. There is no process to attach to yet and
        deliberately none is started — opening a terminal is not work, and a
        session that is only being LOOKED at should cost nothing. The first
        mutating call (a prompt, a steer, an answered gate) runs
        :meth:`_ensure_bound`, which engages a runtime and attaches to it.

        Canonical state is synthesised rather than read from an owner, because
        there is no owner: the model comes from config, the roster is empty,
        and the wakes come from the on-disk index. It is a real
        ``FrontendSessionState`` so every widget renders a cold session through
        exactly the same path it renders an attached one — the alternative, a
        second "cold" rendering mode, is how two vocabularies for one screen
        get built.

        ``deferred_history`` IS AN INTERNAL OPT-IN, default False, passed by
        exactly one caller: the desktop bridge's cold facade
        (``DesktopSessionBridge._ensure_facade``), whose FIRST frame paints its
        transcript from ``load_transcript_page`` rather than from this facade's
        message list. On True, a valid durable metadata record written for this
        journal version restores the same four durable state values and defers
        the MESSAGE LIST — see :class:`_DeferredHistory`. Every other caller
        (the TUI, peer viewers, mobile, resume, a new session, the saved
        preview) keeps the eager read byte for byte, because each of them paints
        or folds ``history()`` and none of them has a page reader to fall back
        on.
        """
        # GIVE WAY TO AN INTERACTIVE OPEN (transcript_index's interactive-open
        # window). A cold facade build holds the GIL (journal parse, model
        # synthesis, state normalisation) while the conversation the user just
        # clicked needs it for its history read; one that is not THAT
        # conversation's own build (a background read, prewarm, a re-acquire
        # after detach) waits out the short trailing window instead. The
        # clicked session's own build is exempt, and with no recent open this
        # is one float compare.
        from local_operator.session import transcript_index

        await transcript_index.defer_to_interactive_open_async(session_id=session_id)
        trace = open_trace.ColdOpenTrace(session_id, _trace_span) if open_trace.enabled() else None
        outcome = "failed"
        self = None
        try:
            with trace.phase("construct") if trace else contextlib.nullcontext():
                self = cls(
                    config_dir=config_dir,
                    session_id=session_id,
                    takeover_factory=takeover_factory,
                    surface=surface,
                    owner=owner,
                    seed=seed,
                    slash_consumers=slash_consumers,
                    skip_local_history_replay=skip_local_history_replay,
                    frontend_apply_executor=frontend_apply_executor,
                )
            if trace is not None:
                self._cold_open_trace = trace
            # A remote viewer passes the row's own cwd (or none) — it has no local
            # transcript to take one from, and §3.4's seed is what keeps its first
            # paint from reading as an empty conversation.
            self._cwd = cwd or (seed.cwd if seed is not None else "")
            self._can_go_cold = True
            self._birth_model = initial_model
            self._model_selection_override = model_selection_override
            # A session that has never run has no transcript to read; one being
            # reopened has its whole history here, off the loop as always.
            # ``has_transcript``: a compressed session has a history to paint, and
            # the plain name would open it as an empty conversation.
            from local_operator.session import compression as _compression

            with trace.phase("transcript_exists") if trace else contextlib.nullcontext():
                directory = config_dir / "sessions" / session_id
                has_transcript = _compression.has_transcript(directory)
                has_origin = (directory / _ORIGIN_FILENAME).exists()
                boundary_computed = False
                if not has_origin and spend_boundary is _DEFAULT_SPEND_BOUNDARY:
                    self._cold_boundary = None
                    boundary_computed = True
                elif not (has_transcript and deferred_history):
                    self._cold_boundary = await open_io.offload(spend_boundary, directory)
                    boundary_computed = True
            # THE DEFERRED RECORD IS READ BEFORE THE SYNTHESIS, so a HIT can hand the
            # model resolution the journal's selection the record already proved
            # (``ColdMetadata.selection``) instead of re-scanning the journal for it —
            # the largest CPU cost a warm deferred open had left. Safe to move: the
            # synthesis reads config, the wakes/monitors indexes and the selection,
            # none of which the record restore touches, and the record restore reads
            # nothing the synthesis writes. The eager path (every other caller) keeps
            # today's order and reads, byte for byte.
            if has_transcript and deferred_history:
                with trace.phase("deferred_proof") if trace else contextlib.nullcontext():
                    if not boundary_computed:
                        self._cold_boundary_pending_dir = directory
                        self._cold_boundary_resolved = False
                    try:
                        self._deferred_history = await self._deferred_cold_details()
                    finally:
                        self._cold_boundary_pending_dir = None
                    if not boundary_computed and not getattr(
                        self, "_cold_boundary_resolved", False
                    ):
                        # Fallback when a test monkeypatched ``_deferred_cold_details``.
                        self._cold_boundary = await open_io.offload(spend_boundary, directory)
                    if trace is not None:
                        trace.fields["proof_result"] = self._deferred_history is not None
            deferred = self._deferred_history
            with trace.phase("model_synthesis") if trace else contextlib.nullcontext():
                state = await self._synthesise_cold_state(
                    cwd, selection=deferred.selection if deferred is not None else None
                )
            if trace is not None:
                trace.fields["eager_history_chosen"] = has_transcript and deferred is None
            if has_transcript:
                # ``want_checkpoint`` extracts the durable status row during the
                # SAME threaded parse the history comes from, so the restore below
                # costs no second read of a file that is 103 MB at the top end.
                #
                # THE DEFERRED OPT-IN IS CHECKED FIRST, and it can only ever SKIP
                # the read above: a valid metadata record changes nothing about the
                # state restored below (the same four values, from the same
                # function, computed by an earlier process), it just defers the one
                # output that record deliberately does not carry — the message
                # list. A record MISS may also prove those facts from a bounded
                # tail read; if neither proof is available, the eager line below
                # stays the exact fallback.
                if self._deferred_history is None:
                    with trace.phase("eager_history") if trace else contextlib.nullcontext():
                        await self._load_history(None, want_checkpoint=True)
                else:
                    # THE FLAG HAS TO AGREE WITH THE STATE. ``_history_hydrated`` is
                    # True from construction (a new facade's empty list is real), but
                    # on a deferral there IS no list, and code that reads the flag
                    # alone — ``materialize_history``'s early return, a future
                    # caller — must not be told a list exists. Every accessor gates
                    # on ``_deferred_history`` first; this keeps the two consistent
                    # so the next reader of the flag cannot be misled by it.
                    self._history_hydrated = False
                # Ordered before ``_install_frontend`` so the roster, todos and
                # title are present in the FIRST state the widgets ever see —
                # installing twice would paint an empty panel and then repaint it,
                # which is the visible flicker this whole change exists to remove.
            if (
                getattr(self._restore_cold_details, "__func__", None)
                is _DEFAULT_RESTORE_COLD_DETAILS
            ):
                # Coalesce checkpoint validation, attachment slots, goal record,
                # and install freeze into ONE worker hop (was 4 sequential hops)
                # while keeping trace phase keys and monkeypatch hooks intact.
                with trace.phase("restore") if trace else contextlib.nullcontext():
                    self._cold_painted_ids = set(self._history_ids)
                    if trace is None:
                        frozen = await open_io.offload(
                            _restore_goal_and_prepare_cold_install, self, state
                        )
                    else:
                        frozen = await trace.worker(
                            open_trace.ColdWorkerPhase.DURABLE_VALIDATE,
                            _restore_goal_and_prepare_cold_install,
                            self,
                            state,
                        )
                    state = frozen
                with trace.phase("install_prepare") if trace else contextlib.nullcontext():
                    pass
            else:
                with trace.phase("restore") if trace else contextlib.nullcontext():
                    self._cold_painted_ids = set(self._history_ids)
                    # Children can persist a roster before the parent's first transcript
                    # row. Absence of that file must not hide independently durable spend.
                    state = await self._restore_cold_details(state)
                with trace.phase("install_prepare") if trace else contextlib.nullcontext():
                    frozen = await open_io.offload(
                        _apply_cold_goal_and_prepare_install, self, state
                    )
                    state = frozen
            with trace.phase("install_finalize") if trace else contextlib.nullcontext():
                # THE ONE INSTALL THAT IS A RESTORE. Everything in ``state`` here was
                # read out of the durable checkpoint, so the MCP round it carries is
                # history: the row that renders it says "last session", and a later live
                # round is worded and announced as news. This is provenance by
                # construction — ``_install_frontend(restored=True)`` — because the
                # connection state cannot tell the two apart (the owner's first live
                # snapshot lands while the facade is still mid-bind).
                self._cold_checkpoint = None
                self._cold_seed_usage = None
                # NOT cleared, unlike its two neighbours: the spend details row is ~200
                # bytes (not a parsed transcript), and ``/session`` reads it through
                # ``restored_spend`` for the exact micro-USD figure long after the cold
                # open. Freeing it would trade nothing for a missing number.
                self._cold_selection = None
                self._install_frontend(frozen, restored=True, frozen=frozen)
                self._finish_sync()
                # Nothing is queued behind an owner that will never arrive: a cold
                # viewer is READY, and it is _ensure_bound that supplies the runtime
                # when one is actually needed.
                self._runtime_ready.set()
            outcome = "ok"
            return self
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        finally:
            if trace is not None:
                if self is not None and hasattr(self, "_cold_open_trace"):
                    del self._cold_open_trace
                trace.finish(outcome)

    def _cold_team_manager(self, team_name: str) -> str:
        """The manager of ``team_name`` for a COLD frame, best-effort (#2014).

        Best-effort for the reason the whole cold open is: a registry that cannot
        be read must cost the user a roster at worst, never their conversation
        (see :attr:`team_registry`, which is where the guard already lives). The
        identity triple has a defined fallback rather than an error — the TEAM
        names itself as the speaker — so a miss here degrades the answer without
        making one up.
        """
        if not team_name:
            return ""
        registry = self.team_registry
        if registry is None:
            return ""
        try:
            team = registry.get_team_by_name(team_name)
        except Exception:  # noqa: BLE001 — identity is display, never worth a raise
            return ""
        if team is None:
            return ""
        return str(getattr(team, "manager", "") or "")

    def _cold_attachment_slots(
        self, active_agent: str, team_name: str
    ) -> tuple[str, str, dict[str, str]]:
        """``(active_agent, active_team, effective_identity)`` for a COLD frame.

        NO NAME-ONLY RECOVERY, on the cold side too. The checkpoint's
        ``active_team`` is a NAME the last owner wrote (possibly another device,
        possibly before a move or fork completed its binding). The warm restore
        (``Session._restore_attachment``) refuses exactly that: with no
        completed local binding (``move_team.needs_reauthorization``) the stored
        team is kept only as an unresolved hint, ``active_team_name`` and
        ``active_agent`` stay empty, and the warm frame publishes
        ``active_team=""`` with the explicit empty identity
        (``FrontendStateStore.refresh_from_session`` reads ``active_team_name``,
        never the hint). The cold frame must say the same thing in all three cells:
        painting the checkpoint's team would show an authority the runtime is
        about to refuse, and the pane would flip when it engaged (the #2014
        flip, inverted). ``effective_identity_for``'s own contract says the
        same: ``team`` is the team in force, never merely a name on disk.

        SAME SOURCE AS WARM, not just the same gate. The warm restore attaches
        the team named by the session's attachment sidecar, and only when the
        completed binding names that same team (``_verify_name``,
        case-insensitive). So the team cells come from exactly there
        (:meth:`_cold_bound_team`), never from the checkpoint's name: a
        checkpoint that lags or was written elsewhere (naming ``admins`` beside a
        ``lopdev`` binding) would otherwise paint ``admins`` while the runtime
        attaches ``lopdev``. The checkpoint's ``active_agent`` is kept only where
        it describes the same state — the same team (its manager slot), or no
        team at all (a plain profile); beside a different or refused team it is
        that team's manager slot, so it is replaced or dropped with it.

        WHY THE BINDING CHECK IS ENOUGH HERE, without the warm attach's full
        definition comparison. The binding is written only on this machine: by
        an explicit local attach (which IS the authorization), by a fork
        inheriting its parent's binding, or by a verified arrival after its
        comparison succeeded (``check_arrival``); it is never admitted from a
        peer's copy set, and the gate also requires it to name THIS team
        (case-insensitive, as the warm ``_verify_name`` does) — so "bound" means
        "locally authorized for this team when recorded". This frame is ownerless
        display: it starts no runtime, publishes no tools and executes nothing.

        The only place the authority is EXERCISED is the warm attach, which
        re-runs the full comparison (``restoring=True``) before any team is in
        force and, on a mismatch, refuses with a notice or raises — never runs
        under a drifted definition. Definition drift since binding can therefore change what the
        pane names for one frame, never what the runtime is allowed to do.

        Any failure reading the binding is treated as unbound: fail-closed
        display matches what the runtime will do.
        """
        bound = self._cold_bound_team()
        if not bound:
            if team_name:
                # A team on the checkpoint with nothing bound: a name-only hint,
                # and its manager slot falls with it.
                return "", "", effective_identity_for(active_agent="", team="")
            return active_agent, "", effective_identity_for(active_agent=active_agent, team="")
        manager = self._cold_team_manager(bound)
        if bound.casefold() != team_name.casefold():
            active_agent = manager
        return (
            active_agent,
            bound,
            effective_identity_for(
                active_agent=active_agent, team=bound, manager=manager, team_in_force=True
            ),
        )

    def _cold_bound_team(self) -> str:
        """The team the warm restore would attach, or ``""`` (best-effort).

        The attachment sidecar's team, but only when the session's completed
        local binding names that same team — the two checks the warm restore
        makes before any team is in force. Any failure reading either is
        treated as unbound: this is display, and fail-closed display matches
        what the runtime will do.
        """
        from local_operator.agents import AgentRegistry
        from local_operator.network.move_team import (
            has_local_authority,
            legacy_local_team,
            read_local_attachment,
        )
        from local_operator.teams import TeamRegistry

        directory = self._config_dir / "sessions" / self._session_id
        try:
            stored = read_local_attachment(directory)
            team = stored.team if stored is not None else ""
            if not team:
                return ""
            if has_local_authority(directory, team):
                return team
            # A legacy-local session the warm restore will grandfather: same
            # read-only predicate, nothing written from a cold preview. The
            # warm path refuses on an incomplete registry first, so must this
            # (it raises ProfileRegistryUnavailable, caught below as no team).
            AgentRegistry(self._config_dir).require_complete_metadata()
            resolved = legacy_local_team(directory, team, TeamRegistry(self._config_dir))
            return team if resolved is not None else ""
        except Exception:  # noqa: BLE001 — unreadable evidence is no authority
            return ""

    def _cold_goal(self, state: FrontendSessionState) -> FrontendSessionState:
        """A no-turn correction can be newer than the last transcript checkpoint.

        Follow Session._restore_goal_record: attachment text wins, the record
        supplies the lifecycle. Neither file nor a checkpoint is a live owner.
        """
        from local_operator.resume import read_goal_record, read_session_attachment
        from local_operator.session.goal import GoalState, goal_status_for

        directory = self._config_dir / "sessions" / self._session_id
        update: dict[str, Any] = {"goal_edit_revision": None, "goal_control_revision": None}
        attachment = read_session_attachment(directory)
        payload = read_goal_record(directory)
        if payload is not None or (attachment and attachment.goal):
            record = GoalState.from_payload(payload)
            text = (attachment.goal if attachment else "") or record.text
            update.update(
                goal=text,
                goal_status=goal_status_for(text, record.status),
                goal_judge=record.judge.to_wire() if text else None,
                goal_history=record.history_view(),
                goal_history_truncated=False,
            )
        return state.model_copy(update=update)

    def _restore_cold_details_sync(self, state: FrontendSessionState) -> FrontendSessionState:
        """Synchronous worker body for :meth:`_restore_cold_details`."""
        from local_operator.wakes.store import scheduled_rows

        cut = self._cold_boundary
        checkpoint = self._cold_checkpoint
        if checkpoint is None:
            return self._seed_cold_usage(self._restore_cold_subagents(state))
        try:
            raw = checkpoint.get("state") if isinstance(checkpoint, dict) else None
            if not isinstance(raw, dict):
                raise ValueError(f"checkpoint 'state' is {type(raw).__name__}, not a mapping")
            durable = FrontendSessionState.model_validate(raw)
        except Exception as error:  # noqa: BLE001 — a bad row must not stop the open
            logger.warning(
                "session %s: durable checkpoint unreadable (%s); opening without the "
                "restored roster, todos and title",
                self._session_id,
                error,
            )
            self.degraded_reason = (
                "the saved session details could not be read, so the subagent and "
                "todo panels start empty"
            )
            return self._seed_cold_usage(self._restore_cold_subagents(state))
        inherited = durable.session_id != self._session_id
        cold_agent, cold_team, cold_identity = self._cold_attachment_slots(
            durable.active_agent, durable.active_team
        )
        restored = state.model_copy(
            update={
                "jobs": [] if inherited else list(durable.jobs),
                "todos": list(durable.todos),
                "conversation_title": durable.conversation_title,
                "conversation_title_user_set": durable.conversation_title_user_set,
                "conversation_title_forked": durable.conversation_title_forked,
                "goal": durable.goal,
                "goal_status": _fold_goal_status(durable),
                "goal_judge": durable.goal_judge,
                "goal_history": list(durable.goal_history),
                "goal_history_truncated": durable.goal_history_truncated,
                "active_agent": cold_agent,
                "active_team": cold_team,
                "effective_identity": cold_identity,
                "active_duration_s": durable.active_duration_s,
                "cumulative_parent_cost": durable.cumulative_parent_cost,
                "child_costs": dict(durable.child_costs),
                "subagent_cost": durable.subagent_cost,
                "subagent_cost_knowledge": durable.subagent_cost_knowledge,
                "cost_knowledge": durable.cost_knowledge,
                "spend_channels": durable.spend_channels,
                "last_usage": durable.last_usage,
                **self._consistent_context(state, durable),
                "mcp_servers": list(durable.mcp_servers),
                "mcp_startup": durable.mcp_startup,
                "wakes": (
                    list(state.wakes) if state.wakes else list(scheduled_rows(durable.wakes))
                ),
                **(
                    {"approval_mode": durable.approval_mode}
                    if getattr(durable, "approval_mode", "")
                    else {}
                ),
                **self._restored_model_specs(state, durable),
                **(
                    _fresh_usage()
                    if inherited or not owns_total(checkpoint, self._session_id, cut)
                    else {}
                ),
            }
        )
        return self._seed_cold_usage(self._restore_cold_subagents(restored))

    async def _restore_cold_details(self, state: FrontendSessionState) -> FrontendSessionState:
        """Fold the durable turn-end checkpoint over synthesised cold state.

        A cold viewer synthesises canonical state because there is no owner to
        ask — but "no owner" is not "nothing is known". The session's last
        runtime wrote a full ``FrontendSessionState`` to the transcript at every
        turn end (``FrontendStateStore.checkpoint``), and that row already holds
        the subagent roster, the todo list, the conversation title, the goal WITH
        its judged record (status, live judge, settled history) and the
        accumulated spend.

        Best-effort by construction: an unreadable, absent or malformed
        checkpoint leaves the synthesised state untouched. Opening a
        conversation must never fail because its last status row did.
        """
        if self._cold_checkpoint is None:
            return self._seed_cold_usage(self._restore_cold_subagents(state))
        trace = getattr(self, "_cold_open_trace", None)
        if trace is None:
            return await open_io.offload(self._restore_cold_details_sync, state)
        return await trace.worker(
            open_trace.ColdWorkerPhase.DURABLE_VALIDATE,
            self._restore_cold_details_sync,
            state,
        )

    def _seed_cold_usage(self, state: FrontendSessionState) -> FrontendSessionState:
        """Fill still-null accounting from the conversation's own receipts.

        The cold path's second source, AFTER the durable checkpoint, and it
        exists because the checkpoint is usually absent on this surface: the
        runtime writes one only with a frontend attached at turn end
        (``FrontendStateStore.checkpoint``), while a desktop detaches between
        requests. So a conversation reopened cold opened with an empty context
        and no spend — for a session that might be deep into its window with
        dollars already on it — until the user spent a whole turn. The transcript
        holds those readings; ``_cold_seed_usage`` is the one the suffix read
        stashed (``_read_transcript._replay``).

        For MONEY the order is: WHICHEVER of the checkpoint's accumulator and the
        durable ``session_spend.v1`` record is NEWER in the journal (their own
        order, from the same suffix read — see ``_cold_record_is_newer``), then
        the one-receipt floor. The record exists precisely so a cold surface does
        not have to reconstruct a total from a point-in-time reading — and it is
        durable without a UI attached, which is the property the checkpoint lacks
        (design §2.3, R5) — but it is written per CALL while the checkpoint is
        written per TURN END, so either can be the newer, and only the journal can
        say which (QA round 1, Q2).

        FILLS ONLY, field by field, for every field EXCEPT the money, which the
        ordering above may OVERRIDE: a checkpoint that carried accounting is the
        conversation's last turn-end state, and a record that outlived it is
        newer still. When the two disagree and no order can be established, the
        figure is kept but demoted to a lower bound rather than certified. EVERY write below
        is therefore gated on its own target field still being unset — including
        the window, which is the one that must not be imported under a stored
        numerator (a checkpoint at 500_000/1_050_000 read as 390.6% of a fresh
        128k denominator, with the checkpoint's tokens).

        * ``last_usage`` — the raw receipt, whenever there is one.
        * ``context_tokens`` — only when the reading can be attributed to the
          model that will RUN (``reading_identity`` against the effective spec),
          which is the same gate ``_consistent_context`` applies to a checkpoint
          reading. A count measured on another model is not convertible.
        * ``context_window`` — from ``reading_window`` when the receipt can be
          attributed to this model, else straight from ``denominator_window(spec)``.
          Both ask the SAME value question (is this a budget or the placeholder),
          and they differ only in the question ``reading_window`` adds on top of it:
          whether the reading is ATTRIBUTABLE (a receipt for another model is not
          this model's reading). A spec's own window is a fact about the model
          regardless of who measured anything against it, and it is what the band
          divides by on every later paint, so it is written either way (review
          round 2, minor 1). The resolved flag alone is NOT evidence, because
          ``UNKNOWN_CONTEXT_WINDOW`` (128_000) is written together with that flag
          whenever account metadata could not be resolved — which is why the value
          rule, not the flag, is the one both callers share. With no window at all
          the strip renders its honest ``window unknown`` state — absolute tokens,
          no arc.
        * ``cumulative_parent_cost`` with ``cost_knowledge=FLOOR`` — priced on the
          receipt's own serving identity (a receipt from another model was billed
          at THAT model's rates), and only when the receipt is attributable at
          all. Priced from ONE receipt, so it UNDERSTATES lifetime spend on a long
          conversation: that is what ``floor`` means on the wire and the cost chip
          already prints the mark. An unpriceable model yields ``None`` and no
          chip rather than ``$0.0000``.

        Nothing here touches the wire shape: this fills INPUTS the strip already
        reads, and ``cumulative_cost`` stays a derived property. There is no
        ``refresh_frontend_usage`` on a viewer — the seed happens at open.
        """
        seed = self._cold_seed_usage
        record = self._cold_spend
        spend = SessionSpend.from_details(record) if record else None
        changes: dict[str, Any] = {}
        # Money first, and independent of the model spec below: the record is a
        # total, not a reading that has to be attributed to a model.
        #
        # WHICH of the two money artifacts speaks for the session is decided by
        # their own ORDER in the journal, newest first (QA round 1, Q2). The
        # record is written per call and the checkpoint only at a turn end, so
        # the record can be the NEWER of the two — any call accrued after the
        # last turn end, and every crash/repair window — and the cold viewer
        # used to prefer the checkpoint unconditionally: a session the record
        # says cost $5.00 painted ``$1.00`` unmarked and EXACT on the band, one
        # screen away from a ``/session`` row quoting the record. Ordering them
        # by the read's own meeting index makes the choice a fact about the
        # journal instead of a preference between two sources.
        #
        # When the order cannot be established AND the two disagree, neither is
        # presented as exact: the cell keeps the checkpoint's figure and wears
        # the lower-bound mark. A figure whose provenance cannot be ordered is a
        # figure we cannot certify, so silence and a bare number are both claims
        # the artifacts do not support.
        if spend is not None:
            known = state.cumulative_parent_cost is not None
            record_is_newer = self._cold_record_is_newer()
            if not known or record_is_newer is True:
                # ``published_usd`` is the ONE derivation of what a record may
                # paint: the figure, or ``None`` for money we cannot state
                # (nothing priceable). Never a zero total standing in for a
                # figure, and never hidden because the counts look empty — a
                # record holding a turn-end remainder has ``calls == 0`` and
                # real money (QA round 1 Q1, round 2 Q3, policy: the money
                # decides and the counts only describe provenance).
                changes["cumulative_parent_cost"] = spend.published_usd()
                changes["cost_knowledge"] = spend.knowledge()
            elif record_is_newer is None and self._cold_money_disagrees(spend, state):
                from local_operator.session.frontend_state import CostKnowledge

                changes["cost_knowledge"] = CostKnowledge.FLOOR

        spec = state.effective_model or state.selected_model
        if spec is None:
            return state.model_copy(update=changes) if changes else state
        # THE SPEC'S OWN DENOMINATOR, read once because more than one path needs
        # it: the receipt-seeded numerator below (``reading_window`` prefers the
        # receipt's attested answer and falls back to this), and the checkpoint
        # numerator whose checkpoint carried no window of its own. It is the same
        # number ``tui.app._context_window`` divides by on every later paint, and
        # the same value rule the seed applies — ``denominator_window`` refuses
        # the 128k placeholder, so an unknown budget stays unknown rather than
        # becoming confident.
        spec_window = denominator_window(spec)
        if seed is None:
            if state.context_tokens is not None and state.context_window is None and spec_window:
                changes["context_window"] = spec_window
            return state.model_copy(update=changes) if changes else state
        # ONE attribution for both the numerator and the price, so a reading the
        # receipt cannot be attributed to gets neither.
        identity = reading_identity(seed, fallback=self._cold_selection)
        if state.last_usage is None and not self._cold_seed_inherited:
            # Through the wire form and back, as every other writer of this
            # field does: ``model_copy`` does not validate, so the receipt has
            # to be constructed as the FrontendUsage the field declares rather
            # than smuggled in as a bare Usage.
            changes["last_usage"] = FrontendUsage.model_validate(seed.model_dump(mode="json"))
        if state.context_tokens is None and seed.context_tokens:
            if identity == (str(spec.provider or ""), str(spec.model_id or "")):
                changes["context_tokens"] = int(seed.context_tokens)
                changes["context_is_estimate"] = False
        window = reading_window(seed, fallback=self._cold_selection, spec=spec)
        # Gated like every other field: the checkpoint's own tokens/window pair
        # is SELF-CONSISTENT, and importing a fresh denominator under a stored
        # numerator computes a percentage the tokens were never measured on
        # (a checkpoint at 500_000/1_050_000 read as 390.6% of the new window).
        # A checkpoint that carried no window still gets one.
        #
        # When the RECEIPT cannot vouch a denominator (a spec whose account
        # metadata was never resolved, or a reading it cannot attribute), the
        # state still carries the model's own window, because that is the number
        # every later paint divides by. Leaving it unset did NOT show "unknown":
        # ``StatusLine.update`` reads ``None`` as leave-alone, so the first paints
        # kept whatever the PREVIOUS session had painted. Resuming a 1M
        # conversation from a settled 128k one read
        # ``287,491/128,000 = 224.6%`` for two paints (QA round 1, Q2), and a
        # receipt-seeded numerator with no spec-vouched denominator read the
        # reported ``287.5k/—`` for two paints before the spec's own refresh
        # landed 18ms later (Q1). Same spec, same number, one source.
        if window is None:
            window = spec_window
        if window is not None and state.context_window is None:
            changes["context_window"] = window
        if (
            not self._cold_seed_inherited
            and state.cumulative_parent_cost is None
            and "cumulative_parent_cost" not in changes
            and identity is not None
        ):
            # The neutral pricing module, not the TUI package: this runs in
            # whichever process prices a turn — the runtime child and a daemonless
            # viewer both do — and the TUI package must not be in their import
            # graph (review round 2, Q7; the functions are re-exported from
            # ``tui.costs`` for the panels that legitimately live there).
            from local_operator.model.costs import turn_cost
            from local_operator.session.frontend_state import CostKnowledge

            # Priced on the receipt's OWN serving identity, not on the model
            # that will run next: a reading taken on another model was billed at
            # THAT model's rates (a cross-model receipt priced on the session
            # model's table reported 0.008 where the receipt's own stamp gives
            # 0.0064), and an unattributable receipt is not priced at all rather
            # than being charged to whoever happens to be selected.
            cost = turn_cost(f"{identity[0]}/{identity[1]}", seed)
            if cost is not None:
                changes["cumulative_parent_cost"] = cost
                changes["cost_knowledge"] = CostKnowledge.FLOOR
        if not changes:
            return state
        return state.model_copy(update=changes)

    def _cold_record_is_newer(self) -> bool | None:
        """Did the ledger record land after the newest turn-end checkpoint?

        ``None`` when the order cannot be established — one of the two was never
        met by the suffix read, so the journal in hand does not say which is
        newer. The caller must treat that as "do not certify", never as "the
        checkpoint wins": this method exists because that assumption WAS the
        Q2 defect.
        """
        spend_met = self._cold_order.get(SESSION_SPEND_CUSTOM_TYPE)
        checkpoint_met = self._cold_order.get(FRONTEND_CHECKPOINT_CUSTOM_TYPE)
        if spend_met is None or checkpoint_met is None or spend_met == checkpoint_met:
            return None
        # LOWER is NEWER: the scan walks from EOF.
        return spend_met < checkpoint_met

    @staticmethod
    def _cold_money_disagrees(spend: SessionSpend, state: FrontendSessionState) -> bool:
        """Do the record and the checkpoint tell different money stories?

        Compared as integer micro-USD, the unit both artifacts are exact in, and
        on the knowledge state as well as the figure: a checkpoint claiming EXACT
        beside a record that is a partial sum is a disagreement even when the two
        numbers happen to match, because the next call would move only one of
        them.
        """
        baseline = state.cumulative_parent_cost
        if baseline is None:
            return False
        if int(round(float(baseline) * 1_000_000)) != spend.micro:
            return True
        from local_operator.session.frontend_state import CostKnowledge

        return (
            state.cost_knowledge is CostKnowledge.EXACT
            and spend.knowledge() is not CostKnowledge.EXACT
        )

    def _restore_cold_subagents(self, state: FrontendSessionState) -> FrontendSessionState:
        """Overlay the independently committed roster and lifetime ledger.

        A child can settle without a parent turn, so the sidecar is newer than
        the frontend checkpoint and may be the ONLY durable state. Read it once
        for both rows and money; summing visible rows loses swept/prior work.
        """
        from local_operator.model.costs import (
            cost_summary,  # neutral, not the TUI package (Q7)
        )
        from local_operator.session.frontend_state import CostKnowledge
        from local_operator.session.roster_sidecar import (
            SUBAGENT_ROSTER_SIDECAR,
            read_roster_sidecar,
        )

        payload = (
            read_roster_sidecar(
                self._config_dir / "sessions" / self._session_id / SUBAGENT_ROSTER_SIDECAR
            )
            or {}
        )
        changes: dict[str, Any] = {
            # The RECORDS go in with the rows: a record's ``outcome`` settles a
            # child the row's persisted status cannot, and its ``session_dir``
            # is the only route to the child's own transcript when the record
            # does not settle it. Without them every non-terminal row came back
            # as a blanket ``interrupted``" (design §4, D3).
            "jobs": resolve_restored_rows(
                self._durable_roster(state, payload=payload), records=roster_records(payload)
            )
        }
        if isinstance(payload.get("accounting"), list):
            try:
                # Validate the complete checkpoint before replacing money. A
                # corrupt component must not silently turn into a smaller bill.
                components = [Usage.model_validate(row) for row in payload["accounting"]]
                cost, unknown = cost_summary(components, recorded_only=True)
                changes.update(
                    subagent_cost=cost,
                    subagent_cost_knowledge=(
                        CostKnowledge.PARTIAL if unknown else CostKnowledge.EXACT
                    ),
                )
            except (TypeError, ValueError):
                logger.warning(
                    "session %s: subagent accounting checkpoint unreadable", self._session_id
                )
        return state.model_copy(update=changes)

    def _durable_roster(
        self, durable: FrontendSessionState, *, payload: dict[str, Any] | None = None
    ) -> Sequence[Any]:
        """The roster to restore: the SIDECAR's rows, falling back to the
        checkpoint's.

        The two stores are written on different triggers — the sidecar on every
        roster move (``_persist_subagent_roster``), the checkpoint at turn end
        (``FrontendStateStore.checkpoint``) — so they disagree whenever a child
        settles after the last turn boundary. On the reference session they
        differ in BOTH directions: 18 rows against 17, with two children only
        the sidecar knows and one only the checkpoint knows (UX round 1, U4).

        The sidecar wins because it is the roster's own store and the fresher
        of the two, which is the same reason ``_load_subagent_roster`` reads it
        first on the owner path. Its rows are merged OVER the checkpoint's
        rather than replacing them, so a child the sidecar has since dropped
        but the checkpoint still records is not silently lost — a resumed
        session should show every child it ever had, and neither store alone is
        a complete list.

        Best-effort: an unreadable or absent sidecar leaves the checkpoint's
        rows exactly as they were.
        """
        from local_operator.session.roster_sidecar import (
            SUBAGENT_ROSTER_SIDECAR,
            read_roster_sidecar,
        )

        rows: dict[str, Any] = {str(job.id): job for job in durable.jobs}
        try:
            if payload is None:
                payload = read_roster_sidecar(
                    self._config_dir / "sessions" / self._session_id / SUBAGENT_ROSTER_SIDECAR
                )
            for raw in (payload or {}).get("jobs") or []:
                job = JobState.model_validate(raw)
                # A parent that has reported nothing itself but carries settled
                # descendants still has a subtree figure to rebuild.
                if job.usage is not None or job.descendant_usage:
                    from local_operator.model.costs import (
                        cost_summary,  # neutral module (Q7)
                    )
                    from local_operator.session.frontend_state import _cost_knowledge

                    # The strict AsyncJob sidecar cannot grow frontend-only
                    # fields without breaking older owners. Reconstruct only
                    # from persisted bills/estimates here: a daemonless viewer
                    # must not need credentials or trigger model discovery.
                    # Own calls PLUS settled descendants: the row's figure is its
                    # whole subtree everywhere else (``job_subtree_cost``), and the
                    # sidecar row carries the same ``descendant_usage`` the owner
                    # filled at detach. Receipts and recorded estimates only, so no
                    # live manager is needed — there is none in a cold viewer.
                    own = (job.usage.cost_components or [job.usage]) if job.usage else []
                    cost, unknown = cost_summary([*own, *job.descendant_usage], recorded_only=True)
                    previous = rows.get(str(job.id))
                    if cost is not None or previous is None:
                        job = job.model_copy(
                            update={
                                "direct_cost": cost,
                                "direct_cost_knowledge": _cost_knowledge(cost, unknown),
                            }
                        )
                    else:
                        job = job.model_copy(
                            update={
                                "direct_cost": previous.direct_cost,
                                "direct_cost_knowledge": (
                                    _cost_knowledge(previous.direct_cost, True)
                                    if unknown
                                    else previous.direct_cost_knowledge
                                ),
                            }
                        )
                rows[str(job.id)] = job
        except Exception:  # noqa: BLE001 — a bad sidecar must not stop the open
            logger.debug("cold state could not read the roster sidecar", exc_info=True)
        return list(rows.values())

    @staticmethod
    def _restored_pair(
        state: FrontendSessionState, durable: FrontendSessionState
    ) -> tuple[FrontendModelSpec, FrontendModelSpec] | None:
        """The two specs a restored reading is only meaningful between, or ``None``.

        ONE RULE, TWO CONSUMERS. ``_consistent_context`` asks it whether the
        checkpoint's NUMERATOR is this model's, and ``_restored_model_specs``
        asks it whether the checkpoint's DENOMINATOR is. They cannot be answered
        separately: the checkpoint's ``context_tokens`` were measured against the
        checkpoint's own window, so a numerator taken from one side under a
        denominator taken from the other is a percentage the tokens were never
        measured against — the wrong-reading class both methods exist to refuse.
        A third consumer must call the shared rule rather than restating the
        comparison.

        THAT RULE IS ``frontend_state._reading_pair``, not a copy kept here: the
        owner's first frame asks the same question of the same pair
        (``_live_model_updates``), and the two answers drifted once — this side
        refused a cross-model reading while the owner's frame published it
        (review round 1, M1 = QA round 1, Q2). The pair is ``None`` when either
        side carries no spec, or when the two name different models: the user
        switched models since the checkpoint was written, so the stored reading
        describes a model that is not about to run and is not convertible into
        one that is.
        """
        return _reading_pair(state.selected_model, durable.selected_model)

    @staticmethod
    def _consistent_context(
        state: FrontendSessionState, durable: FrontendSessionState
    ) -> dict[str, Any]:
        """The restored context reading, but only where it still means something.

        A token count is only interpretable against the window it was measured
        against. When the user has switched models since the checkpoint was
        written, the stored numerator and the current denominator describe
        different things, and dividing one by the other produces a confident
        wrong percentage — the D1 failure in its other direction.

        There is no honest way to convert the reading, so it is DROPPED rather
        than converted: the band renders ``—`` for an unknown context, which is
        the same honest degradation it already shows for a model it cannot
        price. The first real turn replaces it with a live reading anyway.

        WHICH MODEL the reading belongs to is ``_restored_pair``, shared with the
        WINDOW's half of the restore (``_restored_model_specs``) rather than
        restated here. The DENOMINATOR is not a second question with the same
        answer: the checkpoint's window is restored only where this process
        resolved none of its own (``_fresh_spec_states_a_budget``). Where it did,
        the window is left unset and ``_seed_cold_usage`` fills it from the fresh
        spec — the number every later paint divides by, and the one the runtime's
        own attach frame publishes — while the numerator stays, because it is a
        fact about the conversation either way.
        """
        pair = AttachedSession._restored_pair(state, durable)
        if pair is None:
            return {}
        configured, _stored = pair
        update: dict[str, Any] = {
            "context_tokens": durable.context_tokens,
            "context_is_estimate": durable.context_is_estimate,
        }
        if not _fresh_spec_states_a_budget(configured):
            update["context_window"] = durable.context_window
        return update

    @staticmethod
    def _restored_model_specs(
        state: FrontendSessionState, durable: FrontendSessionState
    ) -> dict[str, Any]:
        """Model specs for the restored state, keeping the window, the
        measured context and the resolved name consistent with each other.

        The synthesised cold spec is built from ``config.yml`` and the journal,
        which name the provider and model — and, since this process resolves the
        pair through the catalogue (``cold_model.resolve_saved_model``), whatever
        metadata this machine can read OFFLINE. Where that is not enough, the
        restored state is: the session's last runtime wrote a full spec into its
        checkpoint, and the values the conversation's own history was actually
        measured and named against are there.

        The WINDOW is the case this rule was written for. The restored
        ``context_tokens`` were measured against the window the runtime actually
        had (1M on the reference session), so dividing 322,546 by a placeholder
        window is how a resumed session painted **268.2%** (design review round
        1, D1) — a number that cannot be true, on the one surface that exists to
        tell the user how much room is left. The checkpoint's own spec is the one
        those tokens were measured against, so it is the honest denominator.

        Taken on the SAME-MODEL gate the numerator is taken on
        (``_restored_pair``), which decides WHICH MODEL the reading belongs to —
        not, as an earlier revision of this docstring had it, that the pair then
        always travels together. WHICH WINDOW the restored numerator meets is a
        separate question (``_fresh_spec_states_a_budget``), and the answer is
        not the checkpoint's wherever this process resolved a budget of its own.
        That asymmetry is deliberate and it is the one the runtime's own attach
        frame already follows — ``frontend_state.refresh_from_session`` pairs
        ``receipt_context or current.context_tokens`` with the EFFECTIVE spec's
        window — because the band's percentage predicts when the NEXT request
        overflows, so a restored numerator under a stale denominator misstates
        the one number this surface exists to report.

        The checkpoint's window is the wrong answer wherever the fresh spec has
        one. Measured on this branch while the gate was absent: a conversation
        whose account GREW from 272k to 872k first-painted ``110.3%/272k``
        against the live frame's ``34.4%/872k`` (usage overstated threefold), and
        one whose account opted OUT of the maximum first-painted ``45.9%/872k``
        against the live ``147.1%/272k`` — a calm reading that HIDES an
        over-budget conversation on the one surface that exists to warn about it
        (review round 2, blocker 1; design round 2, D1).

        The populations it must KEEP adopting for, because the fresh spec states
        no answer there and the checkpoint's window is the only real number in
        the process: an unresolved account (the 128k placeholder, neither
        ``default`` nor ``max`` set) and an uncovered local tag (the 4,096 route
        default, the same two fields absent). Those are the reported
        ``224.6%/128k`` and review round 1's ``488.2%/4k``.

        The NAME rides the same-model gate for its own reason — it is a fact
        about THIS model that only a runtime which ran it could resolve — and it
        is taken on naming's own rule (``naming.resolved_a_name``,
        ``_naming_resolved_no_name``) rather than a copy of one of that rule's
        three refusals (review round 1, minor 2; review round 2, nit 1).
        """
        pair = AttachedSession._restored_pair(state, durable)
        if pair is None:
            return {}
        configured, stored = pair
        update: dict[str, Any] = {}
        # The WINDOW half, on the same rule the state-level half follows
        # (``_consistent_context``): the checkpoint's window is the answer only
        # while this process resolved no budget of its own.
        if not _fresh_spec_states_a_budget(configured):
            window = int(stored.context_window or 0)
            if window > 0:
                update.update(
                    {
                        "context_window": window,
                        "default_context_window": stored.default_context_window,
                        "max_context_window": stored.max_context_window,
                    }
                )
        # The resolved NAME, and why it needs a gate at all: this process resolves
        # a name only as far as the catalogue it can read OFFLINE reaches, so a
        # listing row that answers with the id it was asked about gives it nothing
        # and the band paints the BARE ID on the first frame, healing to the
        # conversation's own recorded name only when its runtime attaches. The row
        # is this model's own record of its own identity (``_restored_pair`` is the
        # same-model gate), so adopting it can never assert a name onto a different
        # model.
        if _naming_resolved_no_name(configured):
            durable_name = str(stored.display_name or "")
            if durable_name:
                update["display_name"] = durable_name
        if not update:
            return {}
        return {
            "selected_model": configured.model_copy(update=update),
            # The EFFECTIVE spec is patched only when it names the pair the update
            # was derived from. ``stored`` is the checkpoint's SELECTED model, while
            # an effective spec can name a pinned fallback route instead
            # (``Session._restore_active_route``), and copying a selected model's
            # name and window onto a spec that names another model would caption
            # the fallback with the selection's identity. The cold state sets both
            # fields from ONE object, so this is an invariant rather than a path
            # (review round 1, minor 5).
            "effective_model": (
                state.effective_model.model_copy(update=update)
                if state.effective_model is not None
                and state.effective_model.provider == stored.provider
                and state.effective_model.model_id == stored.model_id
                else state.effective_model
            ),
        }

    def _cold_wakes(self) -> list[WakeState]:
        """The session's VISIBLE wakes, from the live wake index.

        An INPUT to state synthesis rather than something it reads, because the
        index is a derived file a supervisor rewrites without opening the
        session. A session created cold has no index and no rows; an unreadable
        one is the same absence. Patience waits are filtered with the one
        shared filter (``wakes.store.scheduled_rows``): this list feeds the
        same desktop chip and Wakes section as the live read, and a cold frame
        that showed a hidden timer would be the same leak one state earlier
        (agent review round 1, R1).
        """
        from local_operator.wakes.store import read_entry, scheduled_rows

        wakes: list[WakeState] = []
        try:
            entry = read_entry(self._config_dir, self._session_id)
            for schedule in scheduled_rows((entry or {}).get("schedules", [])):
                if isinstance(schedule, dict):
                    try:
                        wakes.append(WakeState.model_validate(schedule))
                    except Exception:  # noqa: BLE001 — skip an unreadable row
                        continue
        except Exception:  # noqa: BLE001 — no index is the common case
            logger.debug("cold state could not read the wake index", exc_info=True)
        return wakes

    def _cold_monitors(self) -> list[MonitorState]:
        """The session's armed monitors, from the live monitor index.

        The ``_cold_wakes`` twin: an INPUT to state synthesis rather than
        something it reads, because the index is a derived file the session
        rewrites and a cold viewer's canonical state must ship monitors the
        same way it ships wakes (design §12's parity argument — the desktop
        band reads both families off ``FrontendSessionState``). A session
        created cold has no index and no rows; an unreadable one is the same
        absence.
        """
        from local_operator.monitors.store import read_entry

        monitors: list[MonitorState] = []
        try:
            entry = read_entry(self._config_dir, self._session_id)
            for row in (entry or {}).get("monitors", []) or []:
                if isinstance(row, dict):
                    try:
                        monitors.append(MonitorState.model_validate(row))
                    except Exception:  # noqa: BLE001 — skip an unreadable row
                        continue
        except Exception:  # noqa: BLE001 — no index is the common case
            logger.debug("cold state could not read the monitor index", exc_info=True)
        return monitors

    async def _synthesise_cold_state(
        self, cwd: str, *, selection: "SelectionReading | None" = None
    ) -> FrontendSessionState:
        """Canonical state for a session with no runtime to ask.

        A thin caller of :mod:`local_operator.session.cold_model`, which the
        desktop's draft preview calls too — one resolution, two callers, so the
        preview's readings and the just-created session's first cold frame
        cannot disagree (the UI swaps one for the other at ``finishDraft``).

        ``selection_sink`` is the one thing this caller adds: the synthesis reads
        the conversation's saved selection anyway, and ``_seed_cold_usage`` needs
        it to attribute a receipt that predates the serving-identity stamp,
        without a second scan of a transcript that reaches 103 MB.
        """
        trace = getattr(self, "_cold_open_trace", None)
        # Trace instrumentation is opt-in; the off path keeps both helpers'
        # original call contracts, not a new keyword with a null value.
        trace_kwargs: _ColdOpenTraceKwargs = {"_trace": trace} if trace is not None else {}
        if synthesise_cold_state is _DEFAULT_SYNTHESISE_COLD_STATE:
            # Consume wakes/monitors lazily inside ``synthesise_cold_state``'s
            # off-loop worker so those two disk index reads stay off MainThread
            # without adding an extra offload hop.
            def _lazy_wakes() -> Iterator[WakeState]:
                yield from self._cold_wakes()

            def _lazy_monitors() -> Iterator[MonitorState]:
                yield from self._cold_monitors()

            wakes_arg: Any = _lazy_wakes()
            monitors_arg: Any = _lazy_monitors()
        else:
            wakes_arg = self._cold_wakes()
            monitors_arg = self._cold_monitors()
        state = await synthesise_cold_state(
            config_dir=self._config_dir,
            session_id=self._session_id,
            cwd=cwd,
            birth_model=self._birth_model,
            model_selection_override=self._model_selection_override,
            wakes=wakes_arg,
            monitors=monitors_arg,
            selection_sink=self._note_cold_selection,
            # A deferred HIT's record-proved reading, or ``None`` to read the
            # journal (see ``cold_model.resolve_conversation_model``).
            selection=selection,
            **trace_kwargs,
        )
        if state.selected_model is not None and state.selected_model.provider == "openai":
            # Resolve the account metadata the runtime would, so the band does
            # not divide a real reading by a stale denominator. Metadata must
            # never prevent viewing saved work.
            try:
                with trace.phase("account_context") if trace else contextlib.nullcontext():
                    model = await resolve_context_metadata(
                        self._config_dir,
                        state.selected_model,
                        stickiness_key=self._session_id,
                        **trace_kwargs,
                    )
                state = state.model_copy(update={"selected_model": model, "effective_model": model})
            except Exception:  # noqa: BLE001 — metadata must not prevent viewing saved work
                logger.debug("cold context metadata unavailable", exc_info=True)
        return state

    def _note_cold_selection(self, saved: StoredModelSelection | None) -> None:
        """Hold the conversation's own selection for ``_seed_cold_usage``."""
        self._cold_selection = saved

    @property
    def is_cold(self) -> bool:
        """No fully synchronized runtime is attached to this viewer."""
        return self._client is None or not self._client.connected or not self._ready_for_events

    @property
    def owner_stream_live(self) -> bool:
        """Whether the owner's stream that delivered this state is still open.

        ``is_cold`` is the wrong question for "may these rows still be shown":
        it is also True while a healthy connection re-syncs. This asks about the
        CONNECTION, by identity, so a new dial does not vouch for an older one's
        content until its own sync has replaced it.
        """
        client = self._client
        return client is not None and client.connected and self._synced_client is client

    @property
    def verified_at(self) -> float | None:
        """When a round trip to this session's owner was last ANSWERED.

        THE STATUS FIELD'S EVIDENCE, and the one term that separates "the owner
        is there" from "this viewer believes the owner is there". ``is_cold``
        answers the second question from LOCAL state alone —
        ``self._client is None or not self._client.connected or not
        self._ready_for_events`` — so a facade whose owner has been stopped
        still reads as live for as long as its socket stays open, which is what
        made a SIGSTOPped runtime report ``warm``.

        ``None`` means NEVER VERIFIED, and is not the same as "stale": a cold
        facade carries no stamp at all, and a live one carries the moment of its
        last answer. A READER applies the age (``LIVE_FRESHNESS_BUDGET_S``,
        ``session/runtime/types.py``); nothing here expires it, so an owner that
        dies simply stops advancing the stamp — the window then NARROWS rather
        than resetting to a fresh false "current".

        NOT a liveness term for classification, and that is deliberate. A
        mid-resync viewer is ``is_cold`` (its third disjunct) while its owner is
        demonstrably answering, and ``owner_reachable`` is the predicate that
        question already has. This attribute adds evidence about the OWNER; it
        does not replace either predicate, and no resync path clears it.
        """
        return self._verified_at

    def _note_wire_answer(self) -> None:
        """Record that the owner answered. Called ONLY on a wire answer.

        Private, and called ONLY on a wire answer. THREE WIRE SURFACES, and the
        enumeration is the contract — a count here goes wrong the next time one
        is added, and a reader who "restored" a count by deleting a caller would
        re-break the read path the third one exists for:

        * a completed frontend sync — :meth:`_await_frontend`, both its arms;
        * a landing sync that settles after the read already answered — the
          ``pending_sync`` await in :meth:`_await_late_sync`, which receives the
          owner's ``FrontendSync`` directly and does NOT pass through
          ``_await_frontend``;
        * a received display refresh — the install inside
          :meth:`_refresh_display_history`, which likewise arrives without that
          await. Stamping only the first surface turned HEALTHY read-attached
          owners cold: a frame that refuses ``cold:false`` without a stamp is
          right, but a facade stamped on one path only is not.
          ``tests/unit/server/test_desktop_read_without_owner.py::test_a_healthy_owner_is_still_a_live_read``
          is that regression's guard;

        plus :meth:`verify_live`, the ``ping`` probe, which is the definition of
        the freshness rather than a fourth surface.

        The check is what the answer CAME FROM rather than where the code sits:
        a path that can run with no dial, or with a dial that never answered,
        must not call this. That is why it is NOT in ``_finish_sync``, whose
        seven callers include two COLD paths.
        """
        self._verified_at = time.time()

    async def verify_live(self, timeout: float) -> bool:
        """Ask the owner to answer, and stamp the verification if it does.

        THE EXISTING INSTRUMENT, not a new one: the attach protocol already
        carries a ``ping`` op answered synchronously with ``"pong"``
        (``session/runtime/server.py:6145``), and it is exempt from the op chain
        (``_UNCHAINED_OPS``, ``:896``) exactly so a health probe is answered
        while mutations queue behind it. Using it means the honest-liveness
        mechanism ships in one place rather than beside the one that exists.

        WHY A ROUND TRIP IS THE ONLY HONEST ANSWER, and why this is what a
        stopped owner fails: a viewer's socket to a SIGSTOPped process stays
        OPEN — the kernel keeps the connection, no FIN is sent, and nothing the
        viewer can read locally changes. ``is_cold`` therefore keeps saying live
        for as long as the freeze lasts. A ping has to be ANSWERED, and a frozen
        process answers nothing, so the expiry is the evidence.

        Returns ``True`` when the owner answered inside ``timeout``. On a
        refusal, a missing dial or an expiry it returns ``False`` and TOUCHES
        NOTHING: the last stamp stays where it was, so a failed probe narrows
        the staleness window (the reader sees an older and older stamp) instead
        of clearing it (which would look like a fresh classification and turn a
        merely-slow owner cold).
        """
        client = self._client
        if client is None or not client.connected:
            return False
        try:
            await client.request_ack_with_duplicate("ping", deadline_s=timeout)
        except Exception:  # noqa: BLE001 — an unanswered probe is a False, not a raise
            logger.debug("liveness probe unanswered", exc_info=True)
            return False
        self._note_wire_answer()
        return True

    @property
    def owner_reachable(self) -> bool:
        """Whether there is a LIVE OWNER to ask — reachability only, no sync state.

        The honest term for "can this facade dial the owner", and deliberately NOT
        ``is_cold``. That predicate is three disjuncts and its third is
        ``not _ready_for_events``, which is a RESYNC state: ``_refresh_display_history``
        and the degraded-delta resync clear it while the client stays connected and
        the runtime keeps serving for the whole of a frontend sync plus a history
        page load. A caller that folded that into "no owner" would treat a live,
        mid-resync session as absent — exactly the conflation ``/move``'s seam
        already grades MAJOR in this file (see ``set_working_directory``: "Liveness
        of the socket is the honest term"), and the reason the desktop interrupt
        route read a streaming session as ``idle`` and stopped nothing.

        A True answer promises only that a client object exists and its socket is
        up. It says NOTHING about whether work is running — that is the caller's
        question, and on the desktop route it is answered from the follower's
        published roster, which stays readable throughout a resync because the
        store is installed from the attach snapshot and updated by deltas.
        """
        return self._client is not None and self._client.connected

    @property
    def canonical_current(self) -> bool:
        """Whether the canonical mirror may speak for the OWNER right now.

        THE TERM A ``False`` FROM CANONICAL STATE IS PRESENTED ON.
        ``owner_reachable`` says a dial exists; this says the state a reader
        gets from THIS follower is not KNOWN to be behind the owner. Every
        disjunct is the facade's own record of that fact:

        * ``not _ready_for_events`` — the canonical feed is not folding: a dial
          or a re-sync is in flight and deltas are buffered until its snapshot
          installs, so the store is frozen at the last pre-resync cut.
        * ``_frontend_resync_pending`` — a delta was shed (``degraded``) and the
          snapshot that cures it is owed; until it lands the store is missing
          whatever fields that frame carried. The flag SURVIVES between retry
          attempts, which is the window the 2026-10-07 incident sat in.
        * ``_recovering`` — the socket dropped and the recovery loop owns the
          dial. What the drop swallowed is unknowable (``_suspect_generation``
          records the turn that was live), so nothing here may be called
          current.

        WHY THE STORE'S COMPLETENESS AND NOT A CLOCK. A time-based term
        (``verified_at`` aged against a budget) would fail the wrong way: an
        idle runtime publishes no frames, so a reader that dialled whenever the
        stamp aged would turn the desktop's no-dial ``idle`` shortcut into a
        round trip per press on a settled session. The incident's false
        ``idle`` was not a mirror that was merely old — it was one whose own
        flags said "do not trust me yet". The smallest honest term is therefore
        the mirror's own completeness state.

        THE RESIDUAL, STATED: a delta in flight between two folds is still
        unknowable from here — the window ``_work_is_running``'s LIMIT
        paragraph describes — and is bounded by the same reasoning the route
        already carries (a press cannot be offered in a window this cannot
        see).

        NOT a liveness term: a killed owner narrows ``verified_at`` and the
        socket's own state; this says nothing about the owner being there.
        """
        return self._ready_for_events and not self._frontend_resync_pending and not self._recovering

    @property
    def attaching(self) -> bool:
        """An authenticated dial is retained, waiting for canonical state.

        The wire reports this so a renderer can tell "the runtime is gone" from
        "the runtime has accepted us and its state has not arrived yet" — the
        second is a few hundred milliseconds of an ordinary busy loop, not a
        failure, and the reads that were refused by mistaking one for the other
        are what this state exists to remove.
        """
        return self._socketed_unsynced

    @property
    def cold_reason(self) -> str | None:
        """WHY this facade is cold, as a token, or ``None`` when it is live.

        Deliberately a token rather than a sentence: the copy belongs to the
        surface (the desktop renderer writes its own), and the same discipline
        already governs ``code`` in the routes' error ladder. The vocabulary is
        closed and documented in ``docs/DESKTOP_API.md``:

        * ``"no-runtime"`` — no pid holds this session's transcript lease, so
          there is nothing to attach to. Also the default for a cold facade
          that no read has classified, which is what makes the field safely
          additive for a reader that never saw this attribute exist.
        * ``"owner-silent"`` — a pid DOES hold the lease (a live or wedged
          record, or a live pid publishing no dialable record) and did not
          deliver canonical state inside the read's budget. Distinguishing this
          from ``no-runtime`` is the whole point of the field.
        * ``"owner-leaving"`` — the record it dialled carries a ``leaving``
          phrase (``runtime.types.SessionRecord.leaving``), i.e. the runtime
          has committed to a handover and is finishing work in flight first.
        """
        if not self.is_cold:
            return None
        return self._read_cold_reason or "no-runtime"

    @property
    def _deliberately_stopped_cold(self) -> bool:
        """A stop this viewer was TOLD about, while it has nowhere to deliver.

        The stop-credible half of G6's predicate (``_maybe_start_gate``), and the
        term that makes the guard reachable on the sidebar's own facades: every
        one of them is built with ``_can_go_cold = True``, so ``can_ever_bind`` is
        True for the whole of their lives and could never refuse a card on the
        path this PR is about (agent review round 3, A9 = QA Q2).

        ``_deliberate_stop`` is the viewer's own record that the session ended on
        purpose rather than that its owner was lost: set by the ``stopping``
        frame a runtime writes before it closes (``_on_disconnected``'s
        ``STOPPED_REASON`` arm), by this viewer's own ``request_stop`` before the
        op goes out, and by ``_recover_runtime``'s inference from the
        transcript's ``stopped_at`` marker for a stop someone else issued.
        ``is_cold`` is the other half and is NOT the same fact: while a client is
        connected and synced this pane can still POST the answer, so a stop it
        has merely been told about must not cost it the card.

        WHY IT CANNOT REFUSE A SESSION THAT CAN STILL RECOVER. ``_deliberate_stop``
        is cleared by every successful sync — ``_finish_sync`` on the bound path
        (``_sync_frontend``) and on the degraded-delta resync that follows one —
        so a session that is stopped and later restarted or resumed by ANYONE,
        and which this viewer then binds to, has the term false again before its
        next card is offered. A stop ends the TURN, and the parked gate with it
        (which is why refusing is honest); it does not end the session. The
        reconcile that re-arms is level-triggered off the successor's own
        frontend delta, so nothing has to remember to lift this by hand.

        WHAT IT CANNOT SEE, because the absence is not evidence: an owner killed
        WITHOUT an announcement (kill -9, OOM) leaves no ``stopping`` frame and —
        for a session with no wake schedules — no ``stopped_at`` marker either
        (``session_was_stopped`` documents both limits). Such a pane is
        indistinguishable here from one whose LIVE owner is simply stalled, and
        the second kind can still deliver its answer, so both keep the card.
        Closing that arm needs a fact this predicate cannot read synchronously:
        that no pid holds the lease at all (``cold_reason == "no-runtime"``,
        classified only by a read).
        """
        return self._deliberate_stop and self.is_cold

    @property
    def can_ever_bind(self) -> bool:
        """Whether a bind attempt on this facade could EVER succeed.

        NOT simply "does ``_ensure_bound``'s first guard return": it demands an
        owner that is actually unreachable, and two of the three reasons
        ``is_cold`` can be true are excluded by the terms below.

        ``_recovering`` is the first exclusion: a facade with a recovery loop
        RUNNING is on its way back, so it answers True even on the legacy
        contract where the flag that guard reads is still unset. Every exit of
        that loop either attaches this facade or releases it rebindable
        (``_give_up_recovery`` sets ``_can_go_cold`` before it goes cold), so no
        arm of it ends more closed than it started.

        The second exclusion is a CONNECTED CLIENT, and it is not the same
        fact: ``is_cold`` is also true while ``_refresh_display_history``
        rebuilds the window with the socket UP and the runtime still serving
        (``_ready_for_events`` is its third disjunct, and ``/move``'s seam in
        this file grades the same conflation MAJOR). Such a facade is cold,
        un-diallable — and perfectly alive, on its way to a sync that completes on
        its own, so a caller that read the guard's two flags alone would report
        a live session as gone and skip the round that waits the refresh out.

        THE REACHABLE False IS A DELIBERATE STOP ON THE LEGACY CONTRACT, and it
        is worth stating here because nothing else in this file says it plainly:
        ``connect`` without ``viewer=True`` builds ``_can_go_cold = False``, and
        ``_on_disconnected``'s deliberate-stop branch returns BEFORE setting
        ``_recovering`` or starting ``_recover_runtime`` — so there is no loop,
        nothing sets the flag, no client is left connected, and the facade is
        cold and closed to dialling for the rest of the process's life. Two
        routes reach it, both with the honest sentence already painted on that
        screen: this viewer's own ``/stop``, and a stop someone ELSE issued
        (``lop stop``, another terminal's ``/stop all``) that
        ``_recover_runtime`` discovers from the wake marker. ``lop --resume``
        leaves exactly that facade behind, and the TUI registers it as a sidebar
        source. The disposed arm is latent by comparison: every ``dispose()``
        reachable from a sidebar source retires the source first or is app
        shutdown.
        """
        client = self._client
        return not self._disposed and (
            self._can_go_cold or self._recovering or (client is not None and client.connected)
        )

    async def attach_existing(
        self,
        *,
        budget: float | None = None,
        control_budget: float | None = None,
        _owner_lookup_trace: open_trace.ReadAttachOwnerLookupTrace | None = None,
    ) -> bool:
        """Attach if an owner exists, without turning a history read into work.

        Desktop read/subscription requests use the cold viewer's recovery policy
        even when an owner is already live: losing that owner must never move
        execution into the HTTP worker or start a replacement just for a reader.

        ``budget`` selects READ MODE. A read has no use for an owner's answer
        delivered after the user has already lost interest, and it has a durable
        answer of its own — the transcript the cold facade parses
        (``AttachedSession.cold``) — so it gives the owner ``budget`` seconds to
        deliver canonical state and then serves cold. Two properties follow from
        that, and they are the contract rather than a side effect:

        * **A read never raises for a session that exists on disk.** This is the
          whole of the reported failure: the route ladder converted
          ``OwnerAckTimeout`` out of a silent-but-alive owner into
          ``503 Session owner is unavailable`` after ~17 s, when the durable rows
          had been readable in 0.02 s the entire time. In read mode the attempt
          is bounded and every failure below the caller is absorbed here.
        * **The dial is RETAINED, not discarded.** A read that ran out of budget
          leaves its authenticated socket open so the sync that lands a moment
          later still installs state and publishes the rollover the renderer
          already handles (see :meth:`_retain_unsynced_dial`) — bounded by
          ``SYNC_LANDING_DEADLINE_S`` so a viewer that has given up cannot pin a
          runtime resident.

        ``None`` (the default) is the CONTROL envelope every existing caller
        keeps: one attempt on the foreground envelope, and a raise when the
        owner does not serve it.

        ``control_budget`` narrows that CONTROL attempt to a DEADLINE over the
        whole dial + sync, for the desktop's control routes
        (``DESKTOP_CONTROL_ATTACH_S``). An owner that accepts the socket and
        never welcomes — the SIGSTOPped/busy shape — used to hold the request
        for ``ACK_TIMEOUT_S`` (15 s) on the welcome alone; the deadline covers
        the welcome too, and an expiry is raised as the typed
        :class:`RuntimeUnresponsiveError` (the runtime is alive and busy), which
        the route answers as a retryable ``runtime_busy``. Ignored in read mode.

        The return value is the same question in both modes — is this facade
        attached — so a read that served cold answers ``False`` while leaving the
        retained dial in place (``attaching``), which is what the bridge's
        ``cold``/``cold_reason`` pair reports.
        """
        from local_operator.mobile.attach_client import dialable_owner_record

        # FOREGROUND: an HTTP request is waiting on this acquisition, so it
        # announces itself rather than silently inheriting whatever envelope a
        # background bind is spending. Taking the lock raw made this path wait
        # the full background envelope — 120.03 s measured in review round 2
        # (MAJOR-2) — which is the same wait the sync_timeout below already
        # refuses to take.
        async with self._bind_lock_for(foreground=True):
            if self._disposed:
                return False
            if not self.is_cold:
                return True
            if budget is not None and time.monotonic() < self._no_owner_until:
                # THE NO-OWNER MEMO, READ MODE ONLY (``NO_OWNER_MEMO_S``): the
                # peer's registry was asked inside this window and answered "no
                # record". The read is served cold exactly as it would be after
                # dialling again — only without the mesh round trip. Control
                # callers (``budget is None``) keep dialling: they need the live
                # arm or the typed refusal, never a read's fallback.
                return False
            # RISK 2 of the design: an unsynced RETAINED dial is not a reason to
            # dial again. ``is_cold`` stays true for the whole of the wait below,
            # so gating a redial on it made a warm/lease-warm arriving in that
            # window open a second socket for one viewer (bounded by the LRU cap
            # and by the loser's discard, but needless). The honest question is
            # "is there already a client?", and a connected one owns this
            # facade's dial until it is discarded.
            if self.owner_reachable:
                if budget is not None:
                    # A CONNECTED facade is not an ABSENT one. Classifying here too
                    # is what keeps the token honest in the window this file's own
                    # ``is_cold`` docstring names: a client stays connected while
                    # ``_ready_for_events`` is cleared for a display refresh, so a
                    # snapshot taken then would otherwise fall back to
                    # ``no-runtime`` — "no pid holds this session's transcript
                    # lease" — while a socket to that very pid is up and serving
                    # (review round 1, MINOR-1).
                    #
                    # The RECORD goes with it, not None: a connected owner that is
                    # finishing work in flight first is exactly
                    # ``owner-leaving``, and the record this facade dialled is in
                    # hand while its leaving flag is the registry's own phrase for
                    # it. Passing None made that token unreachable from this arm
                    # (review round 2, NIT-2).
                    self._note_read_cold_reason(self._runtime_record, self._runtime_pid)
                # AND A CONTROL CALLER PROCEEDS DELIBERATELY. An earlier revision
                # of this arm awaited the retained dial's sync for CONTROL callers
                # too, on the theory that a connected-but-unsynced facade is not a
                # served control call. It was removed because that theory does not
                # survive contact with the callers: ``acquire(read=False)`` is the
                # one door every control route uses, so making it wait (and then
                # refuse) would have taken a ``/messages`` send that works fine
                # over the live retained dial (`admit_prompt` needs the socket, not
                # canonical state) and answered it a retryable 503 instead
                # (agent review round 1 / QA round 1, Q1). Who needs canonical
                # state — the answer route's epoch and gate reads — is a fact about
                # the ROUTE, not about the socket, and belongs there.
                return False
            # THE OWNER SEAM, NOT THE LOCAL REGISTRY (mesh slice DB2). This asked
            # ``find_runtime_record`` directly, which is a scan of THIS machine's
            # run directory — so for a session another device holds it answered
            # "no runtime" about a conversation whose runtime is live on the peer,
            # and a desktop read could never attach to one (the read attach is the
            # ONLY route by which a remote viewer's transcript arrives, since
            # there is no local journal to parse). ``SessionOwner.locate`` is
            # defined as the same contract for exactly this reason: the local
            # owner delegates to that same function, so THIS DEVICE'S BEHAVIOUR IS
            # UNCHANGED, and a remote owner asks the peer and reproduces both of
            # its states ("no owner" and "an owner that published no record").
            # ``offload_blocking``, NOT ``offload``: ``locate`` is synchronous by
            # contract, and the remote implementation (``RemoteOwner.locate``)
            # is a blocking relay round trip bounded at 5 s. On the bounded parse
            # lane two concurrent remote attaches held both workers and every
            # unbound read queued behind them (measured 884-951 ms against 27-72
            # ms for a bound read). It does not ride the loop's default executor
            # either: that pool is shared with every other ``to_thread`` in the
            # process, so anything parked on it would hold this lookup (see
            # ``open_io.offload_blocking``).
            record, owner = await open_io.offload_blocking(self._owner.locate)
            if _owner_lookup_trace is not None:
                # Observe the existing result before local recovery can turn
                # PID-only into a record. Memo/retained/cancelled reads that
                # never reach this line have no observed lookup for this flight.
                _owner_lookup_trace.record(has_record=record is not None, has_pid=owner is not None)
            if record is None and owner is not None and self._owner.placement.is_local:
                # AN owner EXISTS but published no LIVE record: an older binary, a
                # registrant that failed, or — the case a read must not call "no
                # runtime" — a WEDGED record (pid alive, heartbeat stale), which
                # ``find_runtime_record`` filters out by state. Ask the registry's
                # second reading and dial that record anyway: the welcome
                # projection's identity check arbitrates, so one refused dial is
                # the entire cost, and a stuck owner that recovers on its own is
                # served instead of being reported as absent.
                #
                # LOCAL PLACEMENT ONLY, and that clause is the fix rather than
                # tidiness: ``dialable_owner_record`` is a pid→record lookup in
                # THIS machine's run directory, so asking it about a peer's pid
                # could only ever match a record of some unrelated LOCAL runtime
                # that happened to reuse the number. A remote owner's own
                # ``locate`` has already asked the peer both of the questions this
                # fallback exists for, and its answer is the only one that can be
                # true here.
                # Same rule as ``locate`` above: a whole-registry scan over the
                # run directory is not a bounded file read, so it stays off the
                # bounded parse lane (``offload_blocking``).
                record = await open_io.offload_blocking(
                    dialable_owner_record, self._config_dir, owner
                )
            if record is None or self._disposed:
                if budget is not None:
                    self._note_read_cold_reason(record, owner)
                    if record is None and owner is None and not self._disposed:
                        # ARM THE MEMO: the peer itself answered "no record"
                        # (``locate``'s ``(None, None)``; a relay that could not
                        # be asked degrades to the same pair and is accepted
                        # here — the stored read behind this answer goes through
                        # the same relay and reports its own failure).
                        self._no_owner_until = time.monotonic() + NO_OWNER_MEMO_S
                return False
            # A RECORD EXISTS: whatever armed the memo, it is stale the moment
            # a read SEES a record — a ``/messages`` send (control mode, which
            # never consults the memo) can discover the runtime a burst's reads
            # were told did not exist, and the next READ must not serve the old
            # window over it. (A read INSIDE the window does not ask at all, by
            # design: the window is the trust boundary ``NO_OWNER_MEMO_S``
            # prices, and it is shorter than an engage's own spawn latency.)
            self._no_owner_until = 0.0
            if budget is not None:
                # CLASSIFIED BEFORE THE DIAL, not only after it. The desktop read
                # no longer waits for this attempt (it answers after
                # ``READ_FIRST_FRAME_GRACE_S`` while the dial carries on behind
                # it), so a frame taken mid-dial would otherwise fall back to
                # ``no-runtime`` — "no pid holds the lease" — about a pid whose
                # record is in hand. The record already says which of the two
                # live tokens is true; the attempt below re-classifies on its
                # outcome and clears it on success.
                self._note_read_cold_reason(record, owner)
            if budget is None:
                if control_budget is None:
                    await self._bind_to(record, sync_timeout=FRONTEND_SYNC_FOREGROUND_S)
                    return True
                try:
                    await self._bind_to(
                        record,
                        sync_timeout=control_budget,
                        deadline=time.monotonic() + control_budget,
                    )
                except TimeoutError as error:
                    # The DIAL'S expiry (``_connect_client``'s wrap around the
                    # welcome) arrives as a bare ``TimeoutError`` (and a lapsed
                    # re-assert ack as ``OwnerAckTimeout``, also one), while the
                    # sync wait's already arrives typed as
                    # ``RuntimeUnresponsiveError`` and passes through untouched.
                    # Both say the same thing about a record that is live: the
                    # runtime is there and did not answer inside the envelope.
                    # Anything else (a refused dial, a socket that died) is not
                    # busy and keeps its own class.
                    raise RuntimeUnresponsiveError(_SYNC_UNRESPONSIVE_REASON) from error
                return True
            await self._attach_existing_for_read(record, budget=budget)
            return not self.is_cold

    async def _attach_existing_for_read(self, record: SessionRecord, *, budget: float) -> None:
        """One bounded attach attempt whose failure is a cold answer, not a raise.

        The body of :meth:`attach_existing`'s read mode, kept here so the lock's
        scope and the classification below cannot drift apart. ``budget`` is a
        DEADLINE for the whole attempt rather than a per-phase timeout: the dial
        spends part of it waiting for the owner's reply, and the canonical sync
        gets what is left. Composing the two budgets independently is how a
        "2 s read" becomes a 7 s one, which is the composition this exists to
        stop — the same reasoning ``_bind_under_lock`` records for clamping an
        ATTEMPT to the remaining budget rather than each phase to its own.
        """
        try:
            await self._bind_to(
                record,
                sync_timeout=budget,
                retain_unsynced=True,
                deadline=time.monotonic() + budget,
            )
        except (ConnectionError, OSError, TimeoutError) as error:
            # A REFUSED dial — a socket that died, a welcome projecting another
            # conversation, an owner too old for this surface — is not a raise on
            # a read. The session exists on disk and the route is holding a
            # durable answer for it. DEBUG rather than WARNING because a runtime
            # mid-restart produces this on every panel open, and the roster the
            # operator reads for that state is `lop sessions`, not this log.
            logger.debug("read attach for %s served cold: %s", self._session_id, error)
        if self.is_cold:
            self._note_read_cold_reason(record, record.pid)
        else:
            self._read_cold_reason = None

    def _note_read_cold_reason(self, record: SessionRecord | None, owner: int | None) -> None:
        """Classify why a read is cold, in the wire's three-token vocabulary.

        The tokens are the facts the registry actually holds, which is what makes
        them worth reporting rather than prose: no pid holds this session's
        transcript lease (``no-runtime``); a pid does, and it published nothing
        this build could dial (``owner-silent``); or the record it published is
        finishing work in flight first, which is the one state that is BOTH alive
        and knowingly unavailable (``owner-leaving`` —
        ``runtime.types.SessionRecord.leaving``).

        The middle case is the point of the field. "No runtime" for a pid that
        holds the lease is the claim the renderer painted as a lost conversation,
        and it is false in exactly the case the operator hit: a runtime whose loop
        was busy, which answers again as soon as it is free.
        """
        if record is None and owner is None:
            self._read_cold_reason = "no-runtime"
        elif record is not None and record.leaving:
            self._read_cold_reason = "owner-leaving"
        else:
            self._read_cold_reason = "owner-silent"

    async def admit_prompt(
        self,
        text: str,
        *,
        command_id: str,
        images: list[dict[str, str]],
        steer: bool = False,
        input_mode: str | None = None,
        input_path: str | None = None,
        audio: list[dict[str, str]] | None = None,
        files: list[dict[str, Any]] | None = None,
        delivery: str | None = None,
        inline_ui: bool = False,
        on_screen: bool = False,
        ack_timeout_s: float | None = None,
    ) -> tuple[str, bool]:
        """Return the owner's admission receipt, not a fictitious completed turn.

        Retrying the caller's stable ID crosses the existing durable reservation
        boundary. Unlike submit_response this does not wait for model completion,
        so an HTTP disconnect cannot cancel work the owner already accepted.

        ``input_mode``/``input_path`` are the silent input metadata (see
        ``Message.input_mode``). Each key is OMITTED from the frame when
        ``None``, so a legacy send stays byte-identical on the wire and an owner
        runtime from before the carriage never sees a key it does not read.

        ``audio`` rides the same rule — omitted when absent (``None`` OR an
        empty list: a sender that always passes its list must not add a key
        nobody reads) — and it is the one attachment the inbox spool cannot
        carry (see ``ServingSessionHandle.steer``'s update-window arm), so it
        travels the ordinary frame or not at all.

        ``files`` are ``Prompt.files``' references. A send that names them on a
        conversation whose OWNER IS A PEER is refused HERE, before a frame is
        dialled: the bytes are in THIS device's store while the owner reads
        its own, so forwarding the digest would promise a file the far side
        cannot resolve (contract amendment 2). Images keep their peer staging
        (``prepare_peer_images``); documents travel the local owner's frame
        and nothing else in v1.

        ``delivery`` is the busy-send mode (``steer``/``queue``/``both``).
        Like the carriage fields it is OMITTED when absent/``None`` or
        ``steer``, so a legacy send stays byte-identical on the wire; unlike
        them a ``queue``/``both`` against an owner without ``busy-delivery-v1``
        is REFUSED here, before a frame is dialled — never forwarded without
        its mode, which would be a silent downgrade to an urgent steer.

        ``ack_timeout_s`` is the caller's own budget for the owner's
        ACKNOWLEDGEMENT of this frame, forwarded to the attach client's waiter
        (``deadline_s``). A LOCAL parameter only: it never rides the frame, and
        ``None`` keeps the generic ``attach_client.ACK_TIMEOUT_S`` (15 s). Live
        voice admission passes a short budget so a loaded host's late ack
        reaches the route's inbox spool (``queued``) promptly instead of
        stalling the spoken command. On expiry the owner may still have taken
        the frame; the stable ``command_id`` above is what keeps the later
        spooled delivery at-most-once.
        """
        if files and self.runtime_locality == "another-machine":
            # The owner is a PEER: its attachment store is a different one, so a
            # digest resolved from THIS device's upload names bytes the far
            # side does not hold. v1 refuses rather than send a doomed
            # reference (contract amendment 2); images keep their peer staging
            # (``prepare_peer_images``) because their bytes ride the frame.
            from local_operator.session.errors import RemoteDocumentUnsupported

            raise RemoteDocumentUnsupported()
        await self._ensure_bound()
        client = self._client
        if client is None or not client.connected:
            raise ConnectionError(self._unavailable_reason())
        if files and not getattr(client, "_document_attachments_supported", False):
            # An owner from before the carriage would DROP the key (its
            # dispatch only passes literal parameters), so this side refuses
            # the send instead. The capability string is the owner's own
            # statement that it resolves the references (contract
            # amendment 1); the dispatch's parameter probe is the second,
            # owner-side guard.
            from local_operator.session.errors import DocumentCarriageUnsupported

            raise DocumentCarriageUnsupported()
        if (
            delivery
            and delivery != "steer"
            and not getattr(client, "_busy_delivery_supported", False)
        ):
            # An owner from before the delivery modes would silently DROP the
            # key (its dispatch only passes literal parameters), delivering an
            # urgent steer the sender explicitly did not ask for. The capability
            # string is the owner's own statement that it honours the mode
            # (``busy-delivery-v1``); the dispatch's parameter probe is the
            # second, owner-side guard. Refuse, never downgrade.
            from local_operator.session.runtime.types import BUSY_DELIVERY_UNSUPPORTED

            raise ValueError(BUSY_DELIVERY_UNSUPPORTED)
        if images and any(
            isinstance(img, dict) and img.get("digest") and not img.get("data_b64")
            for img in images
        ):
            needs_inline = self.runtime_locality == "another-machine" or not getattr(
                client, "_image_refs_supported", False
            )
            if needs_inline:
                images = await _hydrate_image_refs_inline(images)
        fields: dict[str, Any] = {"text": text, "images": images, "command_id": command_id}
        if input_mode is not None:
            fields["input_mode"] = input_mode
        if input_path is not None:
            fields["input_path"] = input_path
        if audio:
            fields["audio"] = audio
        if files:
            # Omitted when absent, exactly like ``audio``: a sender that always
            # passes its list must leave a legacy frame byte-identical, and an
            # owner from before the carriage must never see a key it does not
            # read. An owner that cannot carry them REFUSES the frame
            # (``DocumentCarriageUnsupported`` in the dispatch's parameter
            # probe) rather than forwarding the text without its files.
            fields["files"] = files
        if delivery and delivery != "steer":
            fields["delivery"] = delivery
        if inline_ui is True:
            fields["inline_ui"] = True
        # ON-SCREEN TURN: only a True rides the frame, so every legacy send
        # stays byte-identical; an owner runtime whose ``prompt``/``steer``
        # predates the keyword simply never sees it (the dispatch probes the
        # handle's signature) and the turn behaves exactly as before.
        if on_screen is True:
            fields["on_screen"] = True
        # OPERATOR CHAT PROOF (asks/surfaces.chat_answer_surface): this facade IS a
        # person's local operator surface (the desktop backend, the attached pane,
        # the CLI), so it opts its client into presenting this process's operator-
        # capability proof on the frame — the runtime then records a chat message
        # typed while an ask is open as the operator's verified surface. Probed
        # (``operator_chat_kwargs``) so a reduced client double keeps the exact
        # call shape it always took; the phone daemon and the relayed paths never
        # pass it.
        chat = operator_chat_kwargs(client.request_ack_with_duplicate)
        # The caller's own ack budget, when it has one: bound to the waiter's
        # ``deadline_s`` keyword (never a frame field). Omitted when None so
        # every existing caller keeps the generic 15 s envelope byte-for-byte.
        deadline: dict[str, Any] = {} if ack_timeout_s is None else {"deadline_s": ack_timeout_s}
        if steer:
            return await client.request_ack_with_duplicate("steer", **fields, **deadline, **chat)
        # Non-blocking admission: when the owner advertises ``auto-steer-v1``,
        # ask it to route straight to ``steer`` when a turn is already in flight
        # in ONE loopback RTT; otherwise keep the legacy 2-RTT
        # ``TurnInFlight -> steer`` fallback for older runtimes.
        prompt_kwargs: dict[str, Any] = {"wait_for_turn": False, **fields}
        if getattr(client, "_auto_steer_supported", False):
            prompt_kwargs["auto_steer"] = True
        try:
            return await client.request_ack_with_duplicate(
                "prompt", **prompt_kwargs, **deadline, **chat
            )
        except RuntimeError as exc:
            from local_operator.session.errors import TURN_IN_FLIGHT, TurnInFlight

            if not isinstance(exc, TurnInFlight) and TURN_IN_FLIGHT not in str(exc):
                raise
        return await client.request_ack_with_duplicate("steer", **fields, **deadline, **chat)

    async def bind_runtime(
        self,
        *,
        deadline: float | None = None,
        wait_for_publication: _PublicationWaiter | None = None,
    ) -> None:
        """Bind a viewer before an explicitly requested owner control operation.

        ``deadline`` (``time.monotonic()``) replaces the foreground envelope with
        the CALLER's own. Only a one-shot caller with its own budget passes it:
        the remote pilot (``network/cli.py``, ``PILOT_BIND_TIMEOUT_S``), which has
        no "next keystroke rejoins it" and whose failure means the act was not
        delivered. Everyone else keeps the short foreground default.
        ``wait_for_publication`` is a narrower opt-in for a cold send: after
        engage, the caller may wait once for discovery inside that deadline.
        """
        if deadline is None:
            # THE DEFAULT CALL SHAPE IS main's, EXACTLY: ``_ensure_bound()``. The TUI
            # and every desktop route call ``bind_runtime()`` bare, and the viewers
            # that specialise this seam (the recovering/racing doubles the sidebar
            # retry and desktop warm suites drive) take the historical signature.
            # Forwarding ``deadline=None`` made each of those binds raise
            # ``TypeError`` instantly, so a retry budget burned in 0 s (#3725 gate
            # 43112570841). Only a caller with its own budget changes the shape.
            await self._ensure_bound()
            return
        if wait_for_publication is None:
            await self._ensure_bound(deadline=deadline)
        else:
            await self._ensure_bound(deadline=deadline, wait_for_publication=wait_for_publication)

    async def prewarm_computer_context(self, *, session_id: str, include_observation: bool) -> bool:
        """One best-effort hint on a bound desktop socket. Never dial or retry."""
        client = self._client
        if (
            self._surface != "desktop"
            or self._session_id != session_id
            or client is None
            or self.is_cold
        ):
            return False
        detail, _ = await client.request_ack_with_duplicate(
            "desktop_computer_prewarm",
            session_id=session_id,
            include_observation=include_observation,
            deadline_s=2.5,  # Desktop abandons this fire-and-forget hint after 2.5 s.
        )
        return detail == "prewarmed"

    async def update_desktop_watch(
        self, *, visible: bool, can_notify: bool, timeout: float | None = None
    ) -> None:
        """Update the existing attach lease; a proxy socket alone is not a human.

        The ``{visible, can_notify}`` pair is also the DESIRED presence for the
        NEXT dial, which is why ``_dial`` re-asserts it from the last recorded
        values (TTL-bounded, so a stale lease is never resurrected). Recording
        it while cold is therefore meaningful rather than a no-op with a
        comment: ``DesktopSessionBridge.refresh_watch`` records a live VISIBLE
        lease before it warms, so the runtime it is about to start counts the
        viewer from its first tick instead of idling out under it.

        THE RE-ASSERT IS BEST-EFFORT, BOUNDED AND SWALLOWED, and this is the
        same argument the mute re-assert beside it on the dial path already
        follows. What it asserts is the RENDERER's presence lease, whose own TTL
        (``DESKTOP_WATCH_LEASE_S``, 45 s) expires it and whose next beat (15 s)
        states it again — so a lost assertion is a cost, not a defect, and a READ
        must never be refused because a presence hint went unacknowledged. The
        asymmetry was the reported bug: this RPC sat on the dial path unbounded
        and turned a silent-but-alive owner into ``OwnerAckTimeout`` after 15 s on
        the way to a 503. It is now bounded by ``timeout`` (defaulting to
        ``_DESKTOP_WATCH_ACK_BOUND_S``) rather than by ``ACK_TIMEOUT_S``, for the
        reason that bound exists: a wedged owner must not hold a beat — or a
        redial — open for the full request timeout over an optimisation.
        ``timeout`` is the CALLER's clamp, so a read passes what is left of its
        own budget and the presence hint can never lengthen it.

        A CANCELLATION still propagates: that is not a lost hint, it is this dial
        being abandoned, and ``_dial`` closes the half-open socket for it.
        """
        if self._surface != "desktop":
            raise ValueError("only a desktop viewer can renew a desktop lease")
        self._desktop_visible = visible
        self._desktop_can_notify = can_notify
        self._desktop_seen = time.monotonic()
        # A beat is an assertion: whatever withdrawal the last state recorded
        # is superseded by this pair for the next dial to replay.
        self._desktop_withdrawn = False
        client = self._client
        if client is None or not client.connected:
            # Nothing to re-assert to. The recording above is the whole job while
            # cold, and it is load-bearing rather than a no-op — see the class
            # notes on the desired-presence pair.
            return
        bound = _DESKTOP_WATCH_ACK_BOUND_S
        if timeout is not None:
            bound = max(0.0, min(bound, timeout))
        try:
            await asyncio.wait_for(
                client.desktop_watch(visible=visible, can_notify=can_notify), timeout=bound
            )
        except Exception:  # noqa: BLE001 — a lost re-assert is a cost, not a defect
            logger.debug("desktop watch re-assert failed", exc_info=True)

    async def withdraw_desktop_watch(self, *, timeout: float | None = None) -> None:
        """Withdraw the desktop attach lease: the pane has left, and it is final.

        The bridge's explicit end-of-attachment signal (round 3, the
        transport-bound hole), sent once its last live watch lease for this
        session has run out (``server/utils/desktop_sessions.py::
        _withdraw_last_lease``). On the runtime side this is the ONE frame that
        clears the session-scoped attach memory (``server.py``'s
        ``desktop_withdraw`` op) rather than renewing it -- and it must be its
        own op, because no ``desktop_watch`` pair can carry that meaning: a
        transient renderer stream end and a hidden no-notify pane both beat
        ``(False, False)`` and both must keep the memory alive.

        THE RECORDED STATE IS THE OTHER HALF. ``_desktop_withdrawn`` makes
        :meth:`_dial` replay THIS op instead of re-asserting a lease, so a
        successor runtime engaged after the pane left starts and STAYS detached
        until a real beat says otherwise.

        BOUNDED AND SWALLOWED exactly like ``update_desktop_watch``, and for
        the same documented reason: this is a presence hint whose loss its own
        TTL (or the next beat) corrects, so a READ must never be refused
        because a withdrawal went unacknowledged; the asymmetry that once made
        a silent-but-alive owner look dead is what the bound exists to avoid.
        A CANCELLATION still propagates: that is not a lost hint, it is this
        dial being abandoned, and ``_dial`` closes the half-open socket for it.
        """
        if self._surface != "desktop":
            raise ValueError("only a desktop viewer can withdraw a desktop lease")
        self._desktop_visible = False
        self._desktop_can_notify = False
        # 0.0, not ``now``: a withdrawal is not a renewal, and ``_dial``'s
        # ``live`` gate must read it as lapsed even moments after a beat.
        self._desktop_seen = 0.0
        self._desktop_withdrawn = True
        client = self._client
        if client is None or not client.connected:
            # Nothing to carry it to; the recording above is the whole job
            # while cold, exactly as it is for the desired-presence pair.
            return
        bound = _DESKTOP_WATCH_ACK_BOUND_S
        if timeout is not None:
            bound = max(0.0, min(bound, timeout))
        try:
            await asyncio.wait_for(client.desktop_withdraw(), timeout=bound)
        except Exception:  # noqa: BLE001 — a lost withdrawal is a cost, not a defect
            logger.debug("desktop watch withdrawal failed", exc_info=True)

    async def profile_action_status(
        self,
        *,
        action_id: str,
        receipt_id: str,
        profile_kind: str,
        profile_name: str,
        tool_call_id: str,
    ) -> ProfileActionReply:
        client = self._client
        if client is None or not client.connected:
            return {"action_id": action_id, "state": "unavailable"}
        return await client.profile_action_status(
            action_id=action_id,
            receipt_id=receipt_id,
            profile_kind=profile_kind,
            profile_name=profile_name,
            tool_call_id=tool_call_id,
        )

    async def answer_profile_action(self, action_id: str, approved: bool) -> ProfileActionReply:
        client = self._client
        if client is None or not client.connected:
            raise ValueError("the action's live session is unavailable")
        # The same owner-authenticated approval_answer transport, not a made-up
        # conversational gate or a profile-editor mutation bypass.
        return await client.profile_revert(action_id, approved=approved)

    async def answer_gate(
        self,
        request_id: str,
        *,
        value: str | None = None,
        approved: bool | None = None,
        question_index: int | None = None,
        deadline: float | None = None,
    ) -> str:
        """Answer the current owner gate without a terminal-local prompt task.

        The owner validates again across the socket. This early identity check
        prevents a stale desktop popup from accidentally answering a newer gate
        while a reconnect or a multi-question ask advances in another window.

        ONE BOUNDED RETRY, and it is here rather than in a route so every attached
        surface inherits it (desktop, the mobile relay, any viewer): a control
        envelope that expires against an owner which is ALIVE usually means the
        answer landed and only the acknowledgement was lost, so the honest thing
        to do is ask once more under the same id rather than report a transport
        failure over a question the operator can no longer see. The retry is
        duplicate-safe by construction — it requires the SAME request id and the
        same connected client, and the owner's settle is idempotent (a repeat
        answers with the value the first attempt recorded). Anything the retry
        refuses is read against the gate's OWN state: if the gate is gone, the
        first attempt settled it and the receipt is a success; if it is still
        parked, the refusal is real and travels unchanged.

        ``deadline`` is the CALLER'S budget, a ``time.monotonic()`` instant by
        which this call must have returned, and it is what keeps the retry from
        spending a SECOND full acknowledgement envelope. The desktop answer route
        passes it because its renderer abandons the request at its own per-op
        deadline (20 s): two 15 s envelopes plus the control attach is ~33 s, so in
        the double-timeout case the CLIENT gave up first and the ``retryable``
        disposition the retry exists to deliver never reached the screen (agent
        review round 1, MAJOR-1). Given a deadline the attempts SHARE it — the
        first is shortened so the retry keeps its reserve — and the retry is
        abandoned outright when too little is left to be worth issuing. ``None``
        (a caller with no such window) keeps the previous shape: one full envelope
        per attempt, at most two.
        """
        # Lazily imported, the constraint the two other ``mobile`` imports in this
        # file observe: ``mobile.projects`` reaches ``server.models``, so a
        # module-scope import here would make ``session`` depend on ``mobile``.
        from local_operator.mobile.attach_client import ACK_TIMEOUT_S, OwnerAckTimeout

        pending = self._gate_for_request(request_id)
        client = self._client
        if pending is None or client is None or not client.connected:
            raise ValueError("this question is no longer pending")

        def _remaining() -> float | None:
            """Seconds this call may still spend, or ``None`` when it has no budget."""
            if deadline is None:
                return None
            return deadline - time.monotonic() - _ANSWER_DEADLINE_MARGIN_S

        def _ack_budget(reserve: float) -> float:
            """The acknowledgement envelope for ONE attempt.

            ``reserve`` is what the caller wants held back for a later attempt, so
            the two share one window instead of each claiming a fresh one.
            """
            left = _remaining()
            if left is None:
                return ACK_TIMEOUT_S
            return max(min(ACK_TIMEOUT_S, left - reserve), _ANSWER_ATTEMPT_FLOOR_S)

        async def _issue(ack_budget: float) -> str:
            if pending.kind == "approval" and type(approved) is bool:
                return await client.approval_answer(request_id, approved, deadline_s=ack_budget)
            if (
                pending.kind == "ask"
                and value is not None
                and question_index == pending.question_index
            ):
                return await client.ask_answer(
                    request_id,
                    value,
                    question_index=question_index,
                    deadline_s=ack_budget,
                    **operator_ask_kwargs(client.ask_answer),
                )
            raise ValueError("the answer does not match the current question")

        try:
            return await _issue(_ack_budget(_ANSWER_RETRY_RESERVE_S))
        except OwnerAckTimeout:
            # The owner did not acknowledge inside the envelope. It may still have
            # settled the gate while the ack was in flight, so before spending the
            # retry ask the fact rather than the clock.
            if not self._gate_answer_still_pending(request_id, client):
                return _settled_gate_receipt(pending, approved)
            left = _remaining()
            if left is not None and left < _ANSWER_RETRY_MIN_S:
                # NO ROOM INSIDE THE CALLER'S WINDOW. Spending the last of the
                # budget on a doomed second envelope would push the response past
                # the client's own deadline, which is the very failure the budget
                # exists to prevent — so the first attempt's timeout travels.
                raise
        try:
            return await _issue(_ack_budget(0.0))
        except (ApprovalDetailReviewRequired, OperatorAuthorityRequired):
            # These refusals leave the card parked (the route replies 422 with
            # ``still_pending``). A retry must never turn one into a receipt.
            # Includes AttachClient's pre-send local signing refusals
            # (OperatorSignerUnavailable / OperatorGestureNotCompleted /
            # OperatorChallengeUnavailable / OperatorAuthorityUnconfigured),
            # which subclass OperatorAuthorityRequired and are also raised
            # directly by the first _issue above (outside this except's reach).
            raise
        except (OwnerAckTimeout, ValueError, RuntimeError) as error:
            # NARROW ON PURPOSE (agent review round 1, MINOR-1). These are the
            # classes a SETTLED gate arrives as — the runtime's own
            # ``ValueError`` in process, the client's ``RuntimeError`` for an error
            # frame that crossed the wire, and a second timeout. Anything else
            # (``AttributeError``, ``TypeError``, a client defect) is not evidence
            # about the gate and propagates as the bug it is.
            #
            # ``RuntimeUnresponsiveError`` is deliberately NOT in this list even
            # though the retry's purpose is the same class of hazard: it is raised
            # by THIS facade's bind, never by the client seam below (agent review
            # round 1, NIT-2).
            if self._gate_answer_still_pending(request_id, client):
                raise
            logger.info(
                "answer gate %s settled under this caller; reporting the receipt (%s)",
                request_id,
                error,
            )
        return _settled_gate_receipt(pending, approved)

    def _gate_for_request(self, request_id: str) -> Any:
        """Resolve ``request_id`` against the live gate queue, with old-owner fallback.

        When the owner publishes ``pending_gates``, any queued blocking gate
        (head or tail) can be answered directly by ``request_id``; if not in
        ``pending_gates``, fall back to ``pending_gate`` only when its
        ``request_id`` matches (which preserves answering a legacy queued-ask
        mirror fronted while ``pending_gates == ()``). Older owners that omit
        ``pending_gates`` (``None``) keep the single-slot ``pending_gate`` match.
        """
        gates = self.pending_gates
        if gates is not None:
            for gate in gates:
                if gate.request_id == request_id:
                    return gate
        head = self.pending_gate
        if head is not None and head.request_id == request_id:
            return head
        return None

    def _gate_answer_still_pending(self, request_id: str, client: Any) -> bool:
        """Is ``request_id``'s gate still parked on this facade, over a live socket?

        The retry's discriminator between "the owner settled it and the ack was
        lost" and "the owner is genuinely not answering". It reads the folded
        state rather than the error: the settle travels as a pending-gate update
        on the same pump the lost ack would have used, so by the time the retry
        has returned, a gate that settled is gone from ``pending_gates`` /
        ``pending_gate`` (even if another gate remains head). A gate still
        holding the same id says the refusal was real.
        """
        return (
            client is not None
            and client.connected
            and self._gate_for_request(request_id) is not None
        )

    async def ask_respond(
        self,
        ask_id: str,
        answers: Mapping[str, Sequence[str]] | None = None,
        *,
        decline: bool = False,
        revise: bool = False,
        images: Sequence[Mapping[str, Any]] | None = None,
    ) -> str:
        """Answer, decline, or REVISE a QUEUED ask from a desktop client (§2.4/§4/§10).

        ONE method for three intents because they share one wire shape, one bind
        and one verdict path — and ``revise`` is a separate OP on the wire
        (``ask_revise``), never a flag the far side could infer: design §10 is
        explicit that value equality is not the marker, so the intent has to be
        said in words by the caller and carried in words by the frame. ``decline``
        and ``revise`` are mutually exclusive by construction; a body that set
        both would be a malformed request rather than an ambiguous one, and the
        route's ``Answer`` validator never emits it.

        THE COLD ARM IS THE BIND, and that is the design's whole point rather
        than an implementation convenience: an ask outlives the runtime that
        queued it (durability is the feature), so answering one may mean
        starting a runtime first. ``_ensure_bound`` is the ordinary background
        engage every other mutating call opens with; the runtime it starts runs
        its boot ``reconcile``, which is what delivers the response turn.

        NO EPOCH CHECK, here or at the route, and it is deliberate: asks address
        an ``ask_id`` rather than an owner epoch because the owner that queued
        them may be gone — the single-winner rule that replaces it lives on the
        log (the first ``answered`` event wins), so a stale screen cannot settle
        a question twice.

        ``images`` are the answer's attachments, a flat list of
        ``{question_id, data_b64, mime_type}`` (the route's ``AnswerImage``
        dumped, which is also the frame's shape). They ride a FIRST answer only:
        a revision carries text (design D5) and a decline has nothing to attach,
        and both are refused here in words rather than left for the owner to
        ignore — the route's validator already 422s them, so this is the backstop
        for a non-HTTP caller, and it stays loud because dropping an image is the
        one failure the user cannot see.
        """
        if images and (revise or decline):
            raise ValueError(
                "images can only accompany a first answer; send a revision as text"
                if revise
                else "images cannot accompany a decline"
            )
        # ONE plumbing point (`_ask_client_method`) for both contracts this
        # facade offers on the same wire op family: the ROUTE wants a detail
        # string and an exception it can map onto an HTTP error, the DOCK wants a
        # verdict dict and no exception (`respond_ask`/`revise_ask`/`decline_ask`/
        # `dismiss_ask`, below). Two contracts, one sender — a second copy of the
        # bind and body shaping is how the two drift.
        if revise:
            name = "ask_revise"
        elif decline:
            name = "ask_decline"
        else:
            name = "ask_respond"
        return await self._ask_client_method(name, ask_id, answers, by="desktop", images=images)

    def ask_consent_bearing(self) -> bool:
        """Whether the last ask answer this facade sent carried operator proof.

        FALLBACK ONLY since PR #4132: the route reports the runtime's stamped
        surface (``StampedReceipt.surface``) and reads this probe only when the
        runtime predates that ack field, i.e. has no app-signature attestation
        and no minted-here rule, so the cap decision IS its stamp.

        Read by the desktop answer route right after :meth:`ask_respond` (so a
        cold bind that this process just engaged counts), and reported to the
        card as ``consent_bearing``. The value is captured at SEND time from the
        very client that wrote the frame (``_ask_client_method``), never re-read
        afterwards: a reconnect in between would otherwise report the new
        connection's state for an answer the old one carried. True only when
        the sending client held this runtime's operator capability and the
        runtime proved it (``AttachClient.operator_ask_proof_held``): the case
        in which the runtime stamps ``desktop`` rather than ``unverified``.

        WHY server-side state and never a request field (incident a-48e3,
        2026-11-16): the capability is the one thing the model's own ``bash``
        cannot obtain by dialing the socket with the record's control key, so
        it is the one honest source for "this window's answer can authorise a
        delete". The flag never feeds consent itself: the guard reads only the
        runtime's stamp. Fail-closed: no answer sent yet, a send that never
        reached a connected client, or a client predating the probe reads False.
        """
        return bool(getattr(self, "_ask_proof_at_send", False))

    @staticmethod
    def _client_proof_held(client: Any) -> bool:
        """``client.operator_ask_proof_held()``, False for a disconnected or older client."""
        if client is None or not getattr(client, "connected", False):
            return False
        probe = getattr(client, "operator_ask_proof_held", None)
        return bool(probe()) if callable(probe) else False

    async def respond_ask(
        self,
        ask_id: str,
        answers: Mapping[str, Sequence[str]] | None = None,
        *,
        by: str = "unknown",
    ) -> dict[str, Any]:
        """Answer a queued ask, in the dict contract the TUI reads off an owner.

        The three names here are the OWNER's (``Session.respond_ask`` and its two
        siblings), because that is what the dock's call sites look up on
        whichever session holds the ask — and a viewer that lacks them makes the
        surface silently do nothing: the probe returns ``None``, the ``callable``
        guard declines, and the row looks answered (QA round 4, Q1). They are
        ``async`` because this side crosses the wire, and they return the same
        ``{"ok": ..., "error": ...}`` verdict so the caller's copy is the same on
        both kinds of holder.

        The cold arm is the BIND, as :meth:`ask_respond` argues at length: an ask
        outlives the runtime that queued it, so answering from a desktop may mean
        starting the owner. Refusals are verdicts, not exceptions — the ask's own
        sentence (expired, already answered, already declined) is what the user
        needs, and it arrives as an error frame the client raises.
        """
        return await self._ask_verdict(
            lambda: self._ask_client_method("ask_respond", ask_id, answers, by=by)
        )

    async def revise_ask(
        self,
        ask_id: str,
        answers: Mapping[str, Sequence[str]] | None = None,
        *,
        by: str = "unknown",
    ) -> dict[str, Any]:
        """Revise a queued ask's recorded answer, in the dict contract the TUI reads.

        The dock's spelling of the sanctioned exception (design §10, #1936): it
        supersedes while the response row is absent and refuses, in the queue's
        own words, once it exists. Same verdict shape as its three siblings — a
        refusal is a verdict, not an exception — because the surface renders the
        sentence rather than the stack trace.
        """
        return await self._ask_verdict(
            lambda: self._ask_client_method("ask_revise", ask_id, answers, by=by)
        )

    async def decline_ask(self, ask_id: str, *, by: str = "unknown") -> dict[str, Any]:
        """Decline a queued ask: explicit "no answer, decide yourself"."""
        return await self._ask_verdict(
            lambda: self._ask_client_method("ask_decline", ask_id, None, by=by)
        )

    async def dismiss_ask(
        self, ask_id: str, *, by: str = "unknown", reason: str | None = None
    ) -> dict[str, Any]:
        """Take an ask out of the view. Injects nothing, ever."""
        return await self._ask_verdict(
            lambda: self._ask_client_method("ask_dismiss", ask_id, None, by=by, reason=reason)
        )

    async def bridge_decide(self, ask_id: str, question_id: str, word: str) -> dict[str, Any]:
        """Decide an agent-messages request from a VIEWER: the verified door, proxied.

        U1 (PR #2378, found by CI on the owner fix that made the dock call
        this): the dock looks the decision door up on whichever session holds
        the ask (``tui/app.py::_deliver_owner_answer``), so a facade without the
        name made a request arriving in a REMOTE session undecidable — and that
        is the exact surface the plain door's refusal copy names ("the window
        that runs this session or a paired device"). This is the same door the
        owner half calls, reached over the wire: the runtime's ``bridge_decide``
        op, admitted by the authority seam that mints the one-shot grant the
        decision rides. Not a second decision path, and the triple is forwarded
        verbatim — the word is the request's option id, which the far side
        validates against its own closed set.

        Same verdict contract as its three siblings, and for the same reason:
        the surface renders the sentence rather than the stack trace, and a
        refusal that crossed the wire (expired grant, already answered) has to
        read identically on both kinds of holder.
        """
        return await self._ask_verdict(
            lambda: self._ask_client_method(
                "bridge_decide", ask_id, None, by="desktop", tail=(question_id, word)
            )
        )

    async def bridge_decide_signature_free(self) -> bool:
        """Whether :meth:`bridge_decide` on this facade would reach the runtime unsigned.

        WHY IT EXISTS (decision a-856f; PR #4208 security round 1, S-1). The
        attach client signs an authority-increasing frame with the operator key
        (an OS Touch ID sheet) whenever this process does not hold the runtime's
        spawn capability, e.g. when the designated session was started from a
        terminal rather than by the desktop backend. An ordinary Team Bridge
        approve/deny must never prompt, so the desktop answer route asks this
        first and, when it is False, decides a Team Bridge request through the
        bearer-authorised single-item path instead. ``site:v1:`` cards keep the
        signed door whatever this says: a node's browser extension re-verifies
        that signature.

        Binds first, exactly as ``bridge_decide`` would (a cold session is
        started by THIS process and so becomes capability-bearing). True only
        when the connected client proved the capability at handshake, which is
        the one case ``AttachClient._present_operator_signature`` returns the
        frame untouched. A disconnected or older client reads False, which
        routes to the no-prompt path: fail toward no prompt, never toward one.
        """
        await self._ensure_bound()
        return self._client_proof_held(self._client)

    async def _ask_verdict(self, call: Callable[[], Awaitable[str]]) -> dict[str, Any]:
        """Run one ask op for its VERDICT: ``{"ok": ...}``, never an exception.

        The shape is the owner's, so the dock reports a refusal in the same words
        on both paths. A refusal that crossed the wire arrives as a
        ``RuntimeError`` (``attach_client._request``) and a lost owner as a
        ``ConnectionError``; both are verdicts about the ask, not crashes.
        """
        try:
            await call()
        except OperatorAuthorityRequired as exc:
            # An authority/signer refusal leaves the ask UNDECIDED and carries a
            # stable ``code`` the desktop answer route answers as 422
            # ``still_pending: true`` rather than a 409 that tells the renderer
            # the card is gone. The verdict-dict shape is kept (TUI callers read
            # ``ok``/``error``), with ``code`` named exactly as
            # ``Session.bridge_decide``'s ``_refuse_with_code`` already names it.
            return {"ok": False, "error": str(exc), "code": exc.code}
        except (ValueError, RuntimeError, ConnectionError) as exc:
            return {"ok": False, "error": str(exc) or "the ask was refused"}
        # The OWNER's exact shape for an ordinary refusal/acceptance:
        # ``{"ok": ...}`` and an ``"error"`` when it is False, with nothing else.
        # The wire returns a detail string, but the dock reads only these two
        # keys (agent review round 5, NIT); only typed authority refusals above
        # carry ``code``, on the ``Session.bridge_decide`` refusal precedent.
        return {"ok": True}

    async def _ask_client_method(
        self,
        name: str,
        ask_id: str,
        answers: Mapping[str, Sequence[str]] | None,
        *,
        by: str,
        images: Sequence[Mapping[str, Any]] | None = None,
        tail: tuple[str, ...] = (),
        reason: str | None = None,
    ) -> str:
        """Bind an owner if needed, then send ONE ask op on the wire.

        ``images`` is forwarded to the client ONLY when non-empty, so a text-only
        answer reaches ``AttachClient.ask_respond`` with exactly the call shape it
        always had (a construction-free double or an older client signature keeps
        working) and the frame it writes is byte-identical to today's.

        ``tail`` is the rest of a POSITIONAL op whose arguments are not an answer
        body — ``bridge_decide``'s ``(question_id, word)``. It forwards verbatim
        and sends no ``by``: that op takes no actor field, because the request's
        decision is authorized by the grant the authority seam minted for it,
        never by a caller-supplied name.
        """
        self._ask_proof_at_send = False
        async with self._ask_control_client() as client:
            # No await before frame construction: report the proof carried by
            # THIS connection, never a stale display client's authority.
            self._ask_proof_at_send = self._client_proof_held(client)
            method = getattr(client, name)
            if tail:
                return await method(ask_id, *tail)
            # THIS facade is a person's local surface (the desktop app's backend, the
            # attached pane, the CLI), so it opts its client into presenting the
            # operator-capability proof; the runtime then stamps a trusted surface
            # only if that proof holds (``asks/surfaces``).
            operator = operator_ask_kwargs(method)
            if name in ("ask_respond", "ask_revise"):
                body = {
                    str(key): [str(item) for item in (values or ())]
                    for key, values in (answers or {}).items()
                }
                if images:
                    return await method(
                        ask_id, body, by=by, images=[dict(i) for i in images], **operator
                    )
                return await method(ask_id, body, by=by, **operator)
            if name == "ask_dismiss" and reason:
                return await method(ask_id, by=by, reason=reason, **operator)
            return await method(ask_id, by=by, **operator)

    def _client_supports_ask_lane(self, client: Any) -> bool:
        """Whether ``client`` is attached to a runtime with a dedicated ask lane."""
        if (
            getattr(client, "ask_lane_supported", None) is True
            or getattr(client, "_ask_lane_supported", None) is True
        ):
            return True
        caps = getattr(client, "capabilities", None)
        if isinstance(caps, Mapping) and caps.get("ask_lane") is True:
            return True
        if client is self._client:
            record = getattr(self, "_runtime_record", None)
            record_caps = getattr(record, "capabilities", None)
            if isinstance(record_caps, (list, tuple, set, frozenset)):
                return ASK_LANE_CAPABILITY in record_caps
        return False

    def _can_reuse_client_for_ask(self, client: Any) -> bool:
        """Whether reusing ``self._client`` for an ask op is sync- and HOL-safe.

        Requires ``_ready_for_events`` so the runtime's ``frontend_sync_pending``
        gate has already cleared (otherwise ask ops are refused as still
        connecting). When the runtime advertises the dedicated ask lane, reuse is
        always HOL-safe even during active turns; for pre-upgrade runtimes, reuse
        only when no RPC is currently pending on the socket.
        """
        if not getattr(self, "_ready_for_events", False):
            return False
        if self._client_supports_ask_lane(client):
            return True
        pending = getattr(client, "_pending", None)
        return isinstance(pending, Mapping) and len(pending) == 0

    async def _call_ensure_bound_bounded(self, *, deadline: float) -> None:
        """Call ``_ensure_bound`` respecting ``deadline`` and reduced test doubles."""
        ensure_bound = self._ensure_bound
        try:
            takes_deadline = "deadline" in inspect.signature(ensure_bound).parameters
        except (TypeError, ValueError):
            takes_deadline = False
        if takes_deadline:
            await ensure_bound(deadline=deadline)
        else:
            remaining = max(0.0, deadline - time.monotonic())
            await asyncio.wait_for(ensure_bound(), timeout=remaining)

    async def _await_owner_ready_for_ask(self, *, deadline: float) -> None:
        """Bind or wait out an in-flight recovery within ``deadline``.

        Unlike bare :meth:`_ensure_bound` — which returns immediately as a no-op
        when ``self._recovering`` is True — this waits for ``self._runtime_ready``
        bounded by ``deadline`` and then binds once if recovery released the
        facade into a cold state (mirroring :meth:`_await_owner_ready`).
        """
        if getattr(self, "_recovering", False):
            runtime_ready = getattr(self, "_runtime_ready", None)
            if runtime_ready is not None and not runtime_ready.is_set():
                remaining = max(0.0, deadline - time.monotonic())
                if remaining <= 0:
                    raise TimeoutError("owner recovery timed out")
                await asyncio.wait_for(runtime_ready.wait(), timeout=remaining)
            client = self._client
            if (
                client is not None
                and client.connected
                and getattr(self, "_ready_for_events", False)
            ):
                return
        remaining = max(0.0, deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError("owner bind timed out")
        await self._call_ensure_bound_bounded(deadline=deadline)
        # If recovery started while binding, wait for it inside the same budget.
        if getattr(self, "_recovering", False):
            runtime_ready = getattr(self, "_runtime_ready", None)
            if runtime_ready is not None and not runtime_ready.is_set():
                remaining = max(0.0, deadline - time.monotonic())
                if remaining <= 0:
                    raise TimeoutError("owner recovery timed out")
                await asyncio.wait_for(runtime_ready.wait(), timeout=remaining)

    @asynccontextmanager
    async def _ask_control_client(self) -> AsyncIterator[AttachClient]:
        """Yield an authenticated control connection for queued-ask mutations.

        Fast path: reuse the already-connected, synced display client when the
        owner supports the dedicated ask lane (or has no RPC in flight), paying
        0 ms dial overhead.

        One-shot fallback & self-healing path (fixes the ``a-78c0`` stale-record
        and mid-recovery 503 races): if a projection-only control dial against a
        located local record fails with ``ConnectionError``, ``OSError``, or
        ``TimeoutError``, close that throwaway socket and fall through to
        bounded owner-readiness / bind recovery (waiting out ``_recovering``
        instead of hitting bare ``_ensure_bound``'s no-op). Retries at most once
        within ``DESKTOP_ASK_CONTROL_DEADLINE_S`` across transient owner
        rotation while preserving ``runtime_busy`` vs ``runtime_unreachable``
        classification. Never bypasses the runtime by writing to ``asks.jsonl``.
        """
        # Step 1: Fast path — reuse live synced display client (0 ms dial).
        live_client = self._client
        if (
            live_client is not None
            and live_client.connected
            and not getattr(self, "_recovering", False)
            and self._can_reuse_client_for_ask(live_client)
        ):
            yield live_client
            return

        deadline = time.monotonic() + DESKTOP_ASK_CONTROL_DEADLINE_S
        is_local_desktop = (
            getattr(self, "_surface", "") == "desktop" and self._owner.placement.is_local
        )
        last_error: BaseException | None = None
        failed_record_key: tuple[Any, ...] | None = None

        for attempt in range(_DESKTOP_ASK_CONTROL_ATTEMPTS):
            live_client = self._client
            if (
                live_client is not None
                and live_client.connected
                and not getattr(self, "_recovering", False)
                and self._can_reuse_client_for_ask(live_client)
            ):
                yield live_client
                return

            # Step 2: Local desktop one-shot control dial (projection-only,
            # never replaces display client).
            dial_failed = False
            if is_local_desktop:
                record, _ = await asyncio.to_thread(self._owner.locate)
                rec_key = _ask_record_key(record) if record is not None else None
                if record is not None and (attempt == 0 or rec_key != failed_record_key):
                    remaining = deadline - time.monotonic()
                    if remaining > 0:
                        control = self._owner.make_client(
                            lambda _projection: None,
                            lambda _reason: None,
                            surface=self._surface,
                            frontend_state=False,
                        )
                        connect_budget = min(DESKTOP_CONTROL_ATTACH_S, remaining)
                        try:
                            await self._connect_client(
                                control,
                                record,
                                deadline=time.monotonic() + connect_budget,
                            )
                        except (ConnectionError, OSError, TimeoutError) as exc:
                            control.close()
                            last_error = exc
                            failed_record_key = rec_key
                            dial_failed = True
                        else:
                            try:
                                yield control
                            finally:
                                control.close()
                            return

            # Step 3: Bounded owner-readiness / bind recovery (handles cold
            # sessions, remote owners, mid-recovery ``_recovering == True``,
            # and stale/retiring located records whose dial failed above).
            if time.monotonic() >= deadline and last_error is not None:
                break
            before_client = self._client
            before_ready = bool(getattr(self, "_ready_for_events", False))
            try:
                await self._await_owner_ready_for_ask(deadline=deadline)
            except TimeoutError as exc:
                # Never overwrite a concrete closed-port / refused-dial
                # ConnectionError with a synthetic deadline-expiry TimeoutError:
                # doing so would let _refusal_while_reconnecting misclassify a
                # dead port whose stale record still names an alive PID as busy.
                if not (
                    isinstance(last_error, ConnectionError)
                    and not getattr(last_error, "owner_alive", False)
                ):
                    last_error = exc
            except (ConnectionError, OSError) as exc:
                last_error = exc
            else:
                client = self._client
                if client is not None and client.connected:
                    # After a failed one-shot dial, only yield ``self._client``
                    # if recovery/bind produced a synced or newly-bound client
                    # (never fall back to an unsynced pre-existing stub).
                    if not dial_failed or (
                        getattr(self, "_ready_for_events", False)
                        or client is not before_client
                        or before_ready
                    ):
                        yield client
                        return

            if attempt + 1 >= _DESKTOP_ASK_CONTROL_ATTEMPTS or time.monotonic() >= deadline:
                break
            if (
                dial_failed
                and not getattr(self, "_recovering", False)
                and isinstance(last_error, ConnectionError)
                and not getattr(last_error, "owner_alive", False)
                and getattr(self, "_runtime_ready", None) is None
            ):
                # Construction-free test double with no recovery machinery.
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(_DESKTOP_ASK_CONTROL_RETRY_YIELD_S, remaining))

        # Preserve typed ``owner_alive`` / busy vs unreachable classification.
        if isinstance(last_error, ConnectionError) and getattr(last_error, "owner_alive", False):
            # Re-check liveness so an owner that exited after proving itself
            # alive does not stay misclassified as retryable busy (R1-1).
            refusal = await self._refusal_while_reconnecting(str(last_error))
            if getattr(refusal, "owner_alive", False):
                raise last_error
            raise refusal from last_error
        if isinstance(last_error, ConnectionError) and not getattr(self, "_recovering", False):
            # Concrete non-busy transport refusal (e.g. closed port / refused
            # connect / failed startup) must stay unreachable — do NOT let
            # ``_refusal_while_reconnecting`` promote a dead port whose stale
            # record still names an alive PID into ``runtime_busy``.
            raise last_error
        raise await self._refusal_while_reconnecting(self._unavailable_reason())

    def move_will_wait(self) -> bool:
        """Whether :meth:`set_working_directory` is about to make the user wait.

        The frontend needs this to decide whether to narrate before the move,
        and it must NOT reconstruct the answer from ``is_cold``. That predicate
        means "no synchronised runtime is attached", which this class already
        establishes is a different question — and a viewer with an engage in
        flight reads cold while the move joins that engage and then retires the
        runtime it produces, taking seconds. Gating narration on ``is_cold``
        therefore stayed silent for exactly the case the narration exists for:
        `/move` as the first action of a session (review MAJOR-1, design U6).

        The two waiting shapes are the two this method reports, and they are
        the same two ``set_working_directory`` branches on:

        * a live client — the runtime has to be asked to retire; and
        * an engage already in flight — the move joins it first.

        A genuinely cold viewer with nothing running returns False, because
        that move is a field assignment that settles within the frame and an
        in-flight line would be contradicted by its own receipt a moment later.

        A RECOVERING viewer also returns False, because its move does not wait
        either — ``set_working_directory`` refuses it outright, and promising a
        restart one line before refusing to move at all is worse than silence.
        """
        if self._recovering:
            return False
        client = self._client
        if client is not None and client.connected:
            return True
        return self._engage_in_flight()

    @property
    def cwd(self) -> str:
        """Where this session works — and where its next runtime will start.

        The SAME value :meth:`set_working_directory` moves, exposed because a
        reader that must resolve a relative path or decide a no-op has to read
        it, and a second resolution rule beside ``_cwd`` is how the two answers
        drift. The desktop move route is that reader: ``/move ../sibling``
        resolves against THIS value, and "you are already here" compares against
        it, so both questions have one source.

        A VIEWER'S value, and deliberately NOT ``DesktopSessionBridge.cwd``: the
        bridge field is set once at construction and read once at ``acquire``,
        so after a move it holds the directory the session LEFT until the move
        route tells it otherwise — a reader that resolved against that copy
        would answer relative paths from the wrong base.
        """
        return self._cwd

    @property
    def engage_in_flight(self) -> bool:
        """Whether an engage is running that another caller would have to join.

        ONE definition, read by every consumer of the question. Two copies would
        let the frontend promise a wait the move does not take, or stay silent
        through one it does — which is the divergence this whole feature exists
        to prevent, in miniature.

        PUBLIC because the desktop bridge is a third consumer: ``warm()`` reads
        it to decide whether a speculative engage is already under way and it
        can therefore start nothing. That read is the same question the move
        asks, so it must resolve to the same expression rather than to a copy
        in ``server/`` that drifts from this one.

        A HINT, never a guarantee, for every caller: it samples the lock at one
        instant, so a bind taken in the window after the sample is missed by
        construction. What makes a missed sample safe is the lock itself —
        ``_ensure_bound`` serialises binds and the loser returns at its
        ``is_cold`` check — not the accuracy of this predicate. See
        ``set_working_directory``'s own account of sampling this and then
        acquiring anyway.
        """
        return self._can_go_cold and self._bind_lock.locked() and not self._recovering

    @property
    def recovering(self) -> bool:
        """Whether owner recovery owns this facade's dial right now.

        PUBLIC for the same reason :attr:`engage_in_flight` is — the desktop
        bridge is the other consumer — and it answers the one question that
        predicate cannot, which is what a caller retrying a COLD viewer needs:
        telling a REFUSED engage from a FAILED one. Every attempt made while
        recovery owns the dial does no work at all (``_ensure_bound`` returns at
        its own ``_recovering`` guard, before the lock, with no task to report
        and no process to account for), so a retry loop must not charge it
        against the pace it keeps for failures that really did spawn.
        ``engage_in_flight`` is False during recovery BY DESIGN, so it reads as
        "nothing happened" exactly when this is True.

        A STATE READ, not a lock sample, so unlike ``engage_in_flight`` there is
        no window between asking and acting to be missed.
        """
        return self._recovering

    def _engage_in_flight(self) -> bool:
        """Deprecated spelling of :attr:`engage_in_flight`, kept for callers here.

        A thin alias rather than a second expression: the predicate was private
        until the desktop bridge needed it, and rewriting every internal call
        site in the same change would have mixed a rename into a feature diff.
        """
        return self.engage_in_flight

    async def set_working_directory(self, cwd: str, *, exclusive: bool = False) -> str:
        """Point this session at ``cwd``; returns what happened, for the receipt.

        TRUSTS ITS CALLER on the target. ``cwd`` is not checked for existence
        or permission here: the frontend validates through ``validate_target``
        BEFORE calling, so a bad path costs the user one line and never a
        half-applied state. Validating again here would put the user-facing
        sentences in two places, which is how they drift (QA Q6).

        THE CWD IS BAKED IN AT SPAWN. ``_spawn_runtime`` passes it as
        ``LOP_MOBILE_CHILD_CWD`` and the child reads it once in ``amain``,
        which is then the session's ``_cwd`` for the rest of that runtime's
        life — it reaches the system prompt's environment block, every tool
        call's ``ToolContext.cwd``, skill discovery and MCP config resolution.
        There is no live setter to call and adding one would be wrong: those
        consumers read the value at different moments, so a mid-flight change
        would leave one turn's prompt disagreeing with the tools that turn
        actually ran.

        So the honest implementations are exactly two, and which one applies is
        a property of the viewer rather than a choice:

        * COLD — no runtime yet. The directory is simply the one the next
          engage will spawn with, so this is a field assignment and costs
          nothing. This is the "at the start of a session" case, and it is the
          common one: ``lop`` opens cold.
        * BOUND — a runtime is already serving. It is retired and a fresh one
          is engaged at the new directory. That is a REBIND, not a new
          conversation: the session id, the transcript and everything on screen
          are untouched, and the successor replays the same durable history the
          predecessor wrote. It is the same shape as the build-refresh path
          (``_go_cold(refresh=True)`` → re-engage), which exists precisely
          because retiring an idle runtime and starting its successor is a
          housekeeping event rather than an ending.

        A BUSY runtime is REFUSED rather than rebuilt. Retiring mid-turn would
        abort a model call the user is paying for and did not ask to lose, and
        "apply it to the next turn" is the option that produces exactly the
        divergence AGENTS.md calls out for ``/reload``: the band would show the
        new directory while the running turn's tools still resolve against the
        old one. Refusing states the situation and leaves both surfaces
        agreeing.

        It leaves by the RETIRING route (``retire_now``), never the stopping
        one, and that distinction is the whole correctness argument for the
        bound path. ``stop`` announces ``stopping``, which latches
        ``_deliberate_stop`` in ``_on_disconnected`` and parks this viewer in
        the stopped state — the right answer for a session the user ENDED and
        the wrong one for a move, which ends a runtime while the conversation
        continues. ``retiring`` already means "a successor is owed; engage
        one": it goes cold with ``refresh=True`` and fires the refresh callback
        the app re-engages on. So a move reuses the mechanism the build refresh
        established rather than issuing a stop and then trying to un-latch it —
        which cannot work anyway, since the disconnect that sets the flag
        arrives AFTER this method's ack has returned.

        The move is applied to ``_cwd`` FIRST and only then is the runtime
        asked to go, so the successor cannot be engaged before the field it
        reads is set. If the retire is refused the field is put back: a viewer
        whose ``_cwd`` says one thing while its runtime works in another is
        precisely the divergence this method exists to avoid.

        DURING OWNER RECOVERY it refuses, in the same words and for the same
        reason as ``route_shared_slash`` one seam over. A recovering viewer is
        chasing a successor that ``_recover_runtime`` will bind at whatever cwd
        the owner's record names, so a "cold move" reported here is silently
        undone the moment that bind lands — the viewer would say it moved and
        then work somewhere else, which is the one divergence this method
        exists to prevent. Refusing keeps the whole seam consistent: every
        request/response operation on this class (routed slash, compaction,
        the answer gates) declines while ``_recovering`` rather than reporting
        an outcome the replacement owner has not agreed to (review MINOR-1).
        """
        if self._recovering:
            raise ConnectionError(_RECONNECTING_SLASH_NOTICE.format(command="move"))
        previous = self._cwd
        # UNDER ``_bind_lock``, and that is the correctness fix rather than a
        # precaution. ``_ensure_bound`` reads ``self._cwd`` INSIDE this lock and
        # hands it to ``engage_runtime``, whose spawn is a 1-3 s await; the TUI
        # starts that engage eagerly at mount. A move that only assigned the
        # field would therefore land AFTER the value had been read, and the
        # runtime would be spawned at the old path while the user was told it
        # moved — silently, permanently, and in the feature's PRIMARY case
        # ("change directory at the start of a session"), because that is
        # exactly when the mount engage is in flight. Measured at a median
        # 1.26 s window, losing 5/5 first-action moves (review BLOCKER-1 / QA
        # Q1). Joining that engage makes the two orderings the only two
        # possible: the move lands before the engage reads the field, or it
        # waits for the engage and then finds a bound runtime and retires it.
        #
        # The field is set FIRST, before joining, and that ordering is what
        # makes the in-flight engage harmless. A spawn already under way has
        # read the OLD value and cannot be recalled, so the move cannot be
        # honoured by waiting alone — the runtime that arrives is at the old
        # path, which is the bug in its second form. Setting ``_cwd`` up front
        # means every LATER read (this engage's retry, the successor's spawn,
        # the wake index) sees the new value, and the stale runtime is then
        # retired by the normal bound path below.
        self._cwd = cwd
        # JOINED by awaiting ``_ensure_bound`` rather than by blocking on the
        # lock directly — the same construction ``run_slash_authoritative``
        # uses for the same reason (attached.py, "Join its lock before mutating").
        # Waiting on the raw lock would park this coroutine for as long as the
        # engage takes with no bound on failure, so a spawn that never
        # completes would hang the command instead of refusing it; awaiting the
        # bind inherits its timeouts, its ``ConnectionError`` and its vetted
        # startup sentences, and returns a viewer that is either bound or
        # honestly cold.
        try:
            if self._engage_in_flight():
                try:
                    await self._ensure_bound()
                except Exception:  # noqa: BLE001 — a failed engage still leaves a movable viewer
                    # The engage failed, which is its own reported problem. The
                    # session is then genuinely cold, and the assignment above
                    # is already the whole move: the NEXT engage uses the new
                    # path. Deliberately narrower than the rollback below —
                    # ``Exception`` here so a cancellation still unwinds.
                    logger.debug("joining the in-flight engage before a move failed", exc_info=True)
            # FOREGROUND, and not merely because a user typed `/move`: the
            # `_engage_in_flight()` join above is a HINT, not a guarantee. It
            # samples the lock at one instant, so a background bind taking it
            # in the window between that sample and this acquisition skips the
            # join entirely — as does `_can_go_cold` being False, which makes
            # `_engage_in_flight()` return False by definition. Both left this
            # acquisition unannounced and waiting out the background envelope
            # (120.03 s, review round 2 MAJOR-2). Publishing here closes the
            # race by construction rather than narrowing the window.
            async with self._bind_lock_for(foreground=True):
                outcome = await self._apply_working_directory(
                    cwd, previous=previous, exclusive=exclusive
                )
        except MoveIndeterminate:
            # THE CLAUSE ORDER IS LOAD-BEARING: this must precede
            # ``except BaseException`` below, which would otherwise swallow it
            # and roll the field back. See the raise site — an unknown owner
            # outcome may already be an ACCEPTED move, so restoring the old
            # directory would hand the next engage a path the owner has left.
            # The field stays at the new value and the caller reconciles before
            # trusting either one.
            raise
        except BaseException:
            # ONE rollback for every non-return exit, here rather than at each
            # raise: the optimistic assignment above must not outlive a move
            # that did not happen, and a viewer whose ``_cwd`` says one thing
            # while its runtime works in another is exactly the divergence this
            # method exists to prevent. Restoring in the caller means a refusal
            # added later cannot forget to.
            #
            # ``BaseException``, not ``Exception``: ``asyncio.CancelledError``
            # does not derive from ``Exception``, so an ``Exception`` clause
            # let a cancelled move — the session worker being torn down, a
            # transition superseded — escape with ``_cwd`` at the new value and
            # no move performed, which is the divergence in its quietest form
            # (review MINOR-2). The join is inside the guarded region for the
            # same reason: a cancel while joining the engage is the wider of
            # the two windows, not the narrower one.
            self._cwd = previous
            raise
        self._publish_working_directory(cwd)
        return outcome

    def _publish_working_directory(self, cwd: str) -> None:
        """Publish the accepted directory while the successor is not yet bound.

        Cold viewers have no owner to announce a move; bound viewers keep their
        outgoing owner's snapshot until replacement. Both must show the accepted
        directory immediately. Preserve the owner's sequence: a retiring runtime
        can still send a final delta, so a viewer-local ``mutate`` would consume
        its next sequence number and break synchronization. The successor restores
        its own cwd rather than the previous runtime's checkpoint value.

        A DESKTOP HOST's own frame is the exception to that budget: with a local
        cwd callback installed the caller publishes ONE authoritative
        replacement through it, and a failure to do so is raised rather than
        swallowed — a completed move whose mounted viewer was never repainted is
        the defect the pre-mutation refusal exists to prevent (review round 2,
        N4). The in-process notify on the TUI path stays best-effort, because
        there the facade is the view: a subscriber that cannot be told costs no
        second authority.
        """
        store = self._frontend_store
        if store is None:
            return
        # Order the scalar patch after every delta already accepted from the
        # connection: the applier must be idle before the loop writes the store.
        self._flush_frontend_applies()
        callback = self._local_cwd_callback
        # SILENT locally when a desktop cwd callback is installed, then one
        # explicit publication through the caller's own frame. See
        # :meth:`set_local_cwd_callback` for why a notify here would be dropped
        # by the renderer rather than rendered.
        store.patch_scalars(cwd=cwd, notify=(callback is None))
        if callback is None:
            return
        try:
            callback(cwd)
        except Exception as error:  # noqa: BLE001 — re-raised as the move's own outcome
            # NOT SWALLOWED (review round 2, N4). The whole reason a move refuses
            # while a mounted viewer cannot render the replacement is that no
            # mounted viewer may be left painting the old directory; answering
            # 200 after the repaint silently failed would say the opposite. The
            # move itself is already durable here, so the honest class is the
            # indeterminate one: the session moved, the VIEW could not be
            # updated, and the client reconciles rather than being told the move
            # is complete. Raised through the caller, so the receipt stays
            # pending and a retry is answered by the journal rather than
            # re-executing.
            logger.error(
                "the replacement publication failed for %s (%s)",
                cwd,
                error,
                exc_info=True,
            )
            raise MoveIndeterminate(
                f"replacement publication failed for {cwd}: {error}",
                message=(
                    "The session moved, but this window could not be repainted. "
                    "Reconnect, then reconcile its working directory."
                ),
            ) from error

    async def _apply_working_directory(
        self, cwd: str, *, previous: str, exclusive: bool = False
    ) -> str:
        """The move itself, with ``_bind_lock`` already held by the caller.

        ``previous`` is the directory to restore on a refusal. It is passed in
        rather than re-read because the caller has already applied ``cwd``
        optimistically, so ``self._cwd`` is no longer the value to roll back to.
        """
        # NOT ``is_cold``. That predicate means "no SYNCHRONISED runtime is
        # attached right now", which is a different question from "does a
        # runtime exist to retire". ``_refresh_display_history`` clears
        # ``_ready_for_events`` while the client stays connected and the
        # runtime keeps serving, so an ``is_cold`` test routes a live runtime
        # into the free-field-assignment branch and silently skips the retire
        # (review MAJOR-1), and a second move during a rebind does the same
        # (QA Q2). Liveness of the socket is the honest term: if a client is
        # connected there is a runtime that must be asked to go, and the
        # runtime's own ``may_refresh`` re-check stays the authority on
        # whether it may.
        client = self._client
        if client is None or not client.connected:
            self._cwd = cwd
            self._repoint_armed_wakes(cwd)
            return "cold"
        # ``runtime_idle`` is the SAME reading the build-refresh seam uses, and
        # it already covers every term that matters here — streaming, a parked
        # approval/ask gate, and a running background job — so this asks one
        # question rather than reassembling the predicate and drifting from it.
        # The runtime re-checks on its own side anyway (``may_refresh``): a
        # retire that races work arriving is refused there and surfaces below.
        if not self.runtime_idle():
            raise RuntimeError(
                "this session is working right now — /move again when the turn finishes"
            )
        ask = getattr(client, "retire_now", None)
        if not callable(ask):
            raise RuntimeError("this session's runtime is too old to be moved; /reload first")
        if exclusive and not getattr(client, "supports_exclusive_move", False):
            # FAIL CLOSED, before anything is retired or published. An owner
            # that does not advertise the fence would ignore the ``exclusive``
            # field and retire unguarded, so the sibling-viewer guarantee the
            # desktop move promises would be silently absent. The refusal names
            # the action rather than the routing id behind it.
            raise RuntimeError("this session's runtime is too old to be moved; /reload first")
        self._cwd = cwd
        # ``exclusive`` is a keyword the owner honours only when it advertised
        # the capability checked above; the legacy call shape is byte-identical
        # when it was not asked for.
        retire = cast(Callable[..., Awaitable[str]], ask)
        try:
            detail = str(await (retire(exclusive=True) if exclusive else retire()))
        except RuntimeError as error:
            self._cwd = previous
            # A runtime older than this build answers the wire's own
            # ``unknown op`` error. The vetted sentence above cannot fire for
            # it — the viewer always carries THIS build's ``AttachClient``, so
            # the method is always present — which left the reachable path
            # showing a user an internal op name (review MINOR-1 / QA Q4).
            # Mapped here, where the skew actually surfaces.
            if "unknown op" in str(error) and "retire_now" in str(error):
                raise RuntimeError(
                    "this session's runtime is too old to be moved; /reload first"
                ) from error
            raise RuntimeError(f"could not move: {error}") from error
        except (ConnectionError, TimeoutError) as error:
            # UNKNOWN OUTCOME, and deliberately NOT a rollback (contract §A):
            # the request left this process and no answer came back, so the
            # owner may ALREADY have retired and accepted the new directory.
            # Restoring ``previous`` would overwrite a committed move with a
            # stale one, and the successor could then spawn in the old path
            # while the receipt said otherwise. ``OwnerAckTimeout`` derives from
            # both bases, so an ack timeout and a dropped socket land here
            # together — rightly: neither can tell us what the owner did.
            # ``_cwd`` is LEFT at the new value so the next engage cannot spawn
            # at a directory the owner may already have left; the caller
            # reconciles instead of claiming either answer.
            #
            # LOGGED HERE because this is the ONE place the cause is still a live
            # exception, and this raise is the most common indeterminate case:
            # ``MoveIndeterminate.detail`` is deliberately kept off the wire (it
            # names sockets and control ports), so without this the operator the
            # 503 sends off to "reconnect and reconcile" has no trace of WHY
            # (review round 3, MINOR-2). The exception is chained, so the
            # transport's own frames stay reachable too.
            logger.error(
                "move of %s left an unknown owner outcome: %s",
                self._session_id,
                error,
                exc_info=True,
            )
            raise MoveIndeterminate(str(error)) from error
        except Exception as error:  # noqa: BLE001 — the refusal IS the receipt
            self._cwd = previous
            raise RuntimeError(f"could not move: {error}") from error
        if detail != "retiring":
            # The runtime kept itself — work arrived between this viewer's idle
            # read and the runtime's own re-check, which is the race the
            # re-check exists to catch. Its reason is the honest receipt, and
            # the directory goes back because nothing moved.
            self._cwd = previous
            raise RuntimeError(f"could not move: {detail.removeprefix('kept: ')}")
        self._repoint_armed_wakes(cwd)
        return "rebound"

    def _repoint_armed_wakes(self, cwd: str) -> None:
        """Rewrite this session's wake-index ``cwd`` after a successful move.

        The index carries a per-session ``cwd`` that the SUPERVISOR spawns an
        unattended runtime with, so a wake armed before the move fires in the
        old directory (review MAJOR-2). The bound path self-heals — the
        successor rewrites the entry when it opens — but the cold path spawns
        nothing to heal it, and a wake is the one mechanism designed to run
        without the user present to notice, so the divergence survives until
        the next manual prompt.

        Rewritten for BOTH paths rather than only the cold one: the bound
        path's self-heal happens whenever its successor opens, which is after
        an arbitrary delay, and a wake due inside that gap would still fire at
        the old path. Writing here makes the index correct at the moment the
        move is reported.

        Best-effort by construction. Every failure is logged and swallowed:
        the move itself has already succeeded and is what the user was told
        about, so a wake index that could not be rewritten must not turn a
        completed move into an error.
        """
        try:
            from local_operator.wakes.store import read_index, write_entry

            entry = (read_index(self._config_dir) or {}).get(self._session_id)
            if not isinstance(entry, dict):
                return  # no wakes armed: nothing to repoint
            schedules = entry.get("schedules") or []
            if not schedules:
                return
            write_entry(
                self._config_dir,
                self._session_id,
                cwd=cwd,
                schedules=schedules,
                # The existing entry rides along so a key this code does not
                # know about (``stopped_at`` today) is not dropped by a move.
                preserve=entry,
            )
        except Exception:  # noqa: BLE001 — a completed move must not fail on its index
            logger.debug("could not repoint armed wakes after a move", exc_info=True)

    async def warm_runtime(self) -> None:
        """Engage a runtime for a viewer nobody is waiting on. Never raises.

        The HTTP twin of the TUI's ``_start_runtime_engage`` worker
        (``tui/app.py``): same ``foreground=False`` envelope, same silence on
        failure, same reason — a speculative warm-up the user did not ask for
        must never become an error they have to read, and the real send that
        follows engages again through this same lock and reports properly.

        WHY THIS EXISTS AT ALL. The desktop/HTTP surface had no way to engage a
        runtime without also submitting work, so the first message POST for a
        session paid the whole cold engage inline — spawn, dial, welcome ack,
        frontend sync — measured at a 1146 ms median against 12-42 ms for the
        second send. Every other surface already warms off the critical path;
        this is that capability, reached over HTTP.

        ``foreground=False`` IS MANDATORY AND IS NOT A STYLE CHOICE. Two
        distinct regressions follow from ``True``:

        * It claims the 15 s foreground bind budget for a bind nobody is
          waiting on, where the background envelope is what a speculative warm
          is entitled to; and
        * far worse, ``_bind_lock_for(foreground=True)`` publishes on
          ``_foreground_waiting``/``_foreground_arrived``, so the warm would
          announce itself as a user-visible caller and **preempt itself** out
          of that generous envelope.

        The related hazard — a warm holding ``_bind_lock`` on the background
        budget while a real send queues behind it — is already solved and must
        stay solved by the EXISTING mechanism: the send announces itself
        foreground before acquiring, the in-flight warm samples
        ``_foreground_arrived`` before its engage, and the cut is
        ``_BACKGROUND_YIELD_BUDGET_S``. The precedent for opting out is
        measured: a foreground caller waiting 134.5 s against 29.5 s once a
        bind took the lock raw. So this method must never grow its own
        ``wait_for``, its own timeout, or a raw ``async with self._bind_lock``
        — the entire safety argument is that it is the ordinary background
        engage and nothing else.
        """
        try:
            await self._ensure_bound(foreground=False)
        except Exception:  # noqa: BLE001 — the real prompt reports the failure
            logger.debug("warm engage failed for %s", self._session_id, exc_info=True)

    async def _ensure_bound(
        self,
        *,
        foreground: bool = True,
        deadline: float | None = None,
        wait_for_publication: _PublicationWaiter | None = None,
    ) -> None:
        """Attach to a runtime, starting one if none exists. Idempotent.

        The seam between "looking at a session" and "working in one", and the
        only place a viewer creates a process. Serialised by a lock because
        several mutating calls can arrive in the same tick (a prompt racing the
        speculative warm engage the first keystroke started) and each must
        wait for the SAME engagement rather than starting a second.

        Scoped to VIEWER facades (``_can_go_cold``). The legacy attach path
        keeps its own contract for a lost owner — recover the conversation into
        this process, or report the deliberate stop — and engaging a runtime
        there would both contradict that and start a process for a session the
        caller is about to take over itself.

        ``foreground`` picks the envelope, and it defaults to the SHORT one so
        a caller that forgets cannot accidentally hand a user a two-minute
        wait. Pass ``foreground=False`` only from a bind nobody is watching:
        the TUI's speculative mount/keystroke engage and the desktop proxy,
        both of which are silent on failure. The budgets compose — 30 s engage
        plus a 15 s welcome ack sit AHEAD of the sync wait on the same call —
        so a generous sync envelope reaching a foreground caller would make
        the very wait this fix exists to shorten longer instead.

        A bind that fails is retried a bounded number of times rather than
        surrendering on the first ``ConnectionError``: see the retry constants
        for why that is safe (``_bind_to`` discards its rejected client on
        every failure path, so no attach slot leaks) and why the record is
        re-read per attempt.

        Picking the envelope is not enough on its own, because every caller
        queues on the same ``_bind_lock``: a foreground caller arriving while a
        BACKGROUND bind holds it would wait out that bind's budget before
        starting its own. So a foreground caller announces itself on
        ``_foreground_waiting`` BEFORE acquiring, and the background holder
        shortens its own remaining envelope in response. See
        ``_BACKGROUND_YIELD_BUDGET_S`` for why the background bind yields time
        rather than the lock: handing over the lock would discard an
        authenticated dial and risk a second engage for one session's lease.
        """
        # Recovery already owns its dial/sync and signals _runtime_ready. A
        # prompt or steer must wait on that promise, not start a competing
        # initial attachment merely because its connected socket is not ready.
        if not self._can_go_cold or self._disposed:
            return
        if self._recovering:
            if self._model_selection_override and self._birth_model is not None:
                raise ConnectionError(_MODEL_INTENT_PENDING)
            return
        if not self.is_cold and not self._model_selection_override:
            return
        async with self._bind_lock_for(foreground=foreground):
            # THE ADOPTION IS FIRST, INSIDE THE LOCK: the engage below reads
            # ``_cwd`` in this same critical section, so a destination that
            # arrived on the retiring frame must be in place before that read or
            # the successor is spawned at the old path.
            if self._pending_frame_cwd:
                self._cwd = self._pending_frame_cwd
                self._pending_frame_cwd = ""
                # THE BAND FOLLOWS THE ENGAGE, not the successor's first snapshot:
                # without this the visible directory stays the OLD one for as long
                # as the successor takes to publish, which is the same gap
                # ``set_working_directory`` closes by calling this method (agent
                # review round 1, m4). Best-effort by that method's own contract.
                self._publish_working_directory(self._cwd)
            if deadline is None:
                # main's call shape, exactly (see ``bind_runtime``): the desktop warm
                # suites park this seam with a ``(*, foreground)`` double, and an
                # unconditional ``deadline=None`` made every warm raise TypeError.
                await self._bind_under_lock(foreground=foreground)
            elif wait_for_publication is None:
                await self._bind_under_lock(foreground=foreground, deadline=deadline)
            else:
                await self._bind_under_lock(
                    foreground=foreground,
                    deadline=deadline,
                    wait_for_publication=wait_for_publication,
                )
            # Cover every winning-owner path, including another attach/recovery
            # completing during an await. A failed model RPC is not a failed
            # socket bind and must remain a visible, retryable pending intent.
            await self._consume_model_override()

    async def _await_owner_ready(self) -> None:
        """Bind, wait out any recovery, and BIND AGAIN if recovery released us.

        The one seam every writer path opens with (``prompt``,
        ``prompt_and_wait``, ``steer_message``), because the second bind is what
        makes the give-up repair real rather than described.

        The first ``_ensure_bound`` is a no-op for the whole of a recovery
        (``_recovering`` refuses it), so a caller that arrives mid-recovery
        parks on ``_runtime_ready`` — and the wait has two possible endings, not
        one. The common ending is that recovery ATTACHED this facade to a
        successor, and the flags are consistent on its own. The other is
        ``_give_up_recovery``, which deliberately RELEASES the facade into a
        cold state that can bind again; without the second call the released
        caller finds no client and reports a transport error for a session it
        could have started a runtime for — the operator's reported symptom,
        where a message typed after a cut-off was accepted and never served
        (UX round 2, U7).

        Nothing is sent twice: every caller of this seam sends only AFTER it
        returns, so a prompt that never reached the wire is exactly the case
        this repairs.
        """
        await self._ensure_bound()
        await self._runtime_ready.wait()
        # NO YIELD IS NEEDED BETWEEN THE WAIT AND THE SECOND BIND, and an earlier
        # revision's ``await asyncio.sleep(0)`` here was removed rather than
        # kept as a belt: the give-up exit ``return``s immediately after
        # ``_give_up_recovery`` with no ``await`` between, so this loop's
        # ``finally`` clears ``_recovering`` synchronously and the event loop
        # cannot resume THIS waiter until the facade is already consistent. The
        # comment that stood here described a scheduling gap that cannot occur
        # (review round 1, NIT-2), and a comment describing a mechanism nobody
        # can reproduce is worse than no comment at all.
        await self._ensure_bound()

    @asynccontextmanager
    async def _bind_lock_for(self, *, foreground: bool) -> AsyncIterator[None]:
        """Hold ``_bind_lock``, announcing a FOREGROUND caller before acquiring.

        THE ONLY sanctioned way to take ``_bind_lock``. A raw ``async with
        self._bind_lock`` opts out of the preemption mechanism entirely: the
        holder never learns that anyone is waiting, so the waiter inherits the
        holder's full envelope. Review round 2 (MAJOR-2) measured 120.03 s that
        way on ``set_working_directory``, whose ``_engage_in_flight()`` sample
        is a *hint* — it can be False because the background bind has not taken
        the lock yet, or because ``_can_go_cold`` is False — and on
        ``attach_existing``, which is reached from a waiting HTTP request.
        Publishing inside the manager removes that sample-then-acquire race by
        construction rather than narrowing it.

        The claim is published BEFORE the acquire and cleared in a ``finally``,
        so the counter covers exactly the window in which this caller can be
        blocked by someone else's bind. Incrementing after acquiring would
        signal only once there is nothing left to preempt.

        ``foreground=False`` takes the lock and publishes nothing — a
        background caller is the thing being preempted, not a thing to preempt
        for. It goes through the same manager so there is one acquisition site
        to reason about, not two shapes.
        """
        if foreground:
            self._foreground_waiting += 1
            self._foreground_arrived.set()
        try:
            async with self._bind_lock:
                yield
        finally:
            if foreground:
                self._foreground_waiting -= 1
                # Cleared only by the LAST foreground caller out, so two
                # overlapping prompts cannot have the first to finish un-signal
                # the second. The counter is the truth; the event is its edge.
                if not self._foreground_waiting:
                    self._foreground_arrived.clear()

    async def _runtime_present_for_queue(self) -> bool:
        """Whether a runtime record or owner pid exists (off-loop, never raises).

        Used by bind timeouts/exhaustion to tell a slow-booting or busy owner
        (queueable by the desktop inbox) apart from a genuinely absent/stopped
        session (which keeps ``runtime_unreachable``).
        """
        try:
            record, pid = await asyncio.to_thread(self._owner.locate)
        except Exception:  # noqa: BLE001 — an unreadable registry proves nothing alive
            return False
        return record is not None or pid is not None

    async def _bind_under_lock(
        self,
        *,
        foreground: bool,
        deadline: float | None = None,
        wait_for_publication: _PublicationWaiter | None = None,
    ) -> None:
        """The engage/retry body of :meth:`_ensure_bound`, holding ``_bind_lock``.

        Split out so the waiter accounting around the acquire reads as one
        statement and cannot drift from the `finally` that clears it. Not a
        public seam: the guards below assume the lock is held.
        """
        if self._disposed or self._recovering:
            return
        if not self.is_cold:
            return
        from local_operator.mobile.attach_client import dialable_owner_record
        from local_operator.session.runtime.launch import (
            LEAVING_DETAIL,
            ActionableConnectionError,
            RuntimeStartupError,
            WarmErrand,
        )

        # Computed BEFORE the engage, not after it. A background bind holds
        # the lock every foreground caller must queue on, so its generous
        # budget is only defensible while nobody is waiting — and the engage is
        # the single largest thing it spends that budget on. Deriving `preempt`
        # after the engage returned left the whole spawn/discovery phase
        # structurally un-preemptible (review round 2, MAJOR-1). A foreground
        # bind is never preempted (it IS the thing being protected) and passes
        # None.
        preempt = None if foreground else self._foreground_arrived

        async def _engage(**extra: Any) -> Any:
            """One engage through the owner seam, its failures mapped to ``ConnectionError``.

            A helper rather than inline so the leaving-owner re-engage below
            takes exactly the same error mapping as the first engage.
            """
            try:
                # ROUTED THROUGH THE OWNER SEAM (§3.1): "is there a runtime, and whose
                # job is it to start one?" is a question a local install answers from
                # ``run/mobile`` and a mesh viewer answers by asking the peer. The
                # facade does not learn which — it hands over the errand and the
                # budgets it has always handed over.
                return await self._owner.engage(
                    cwd=self._cwd,
                    warm=WarmErrand(
                        initial_model=self._birth_model,
                        model_selection_override=self._model_selection_override,
                    ),
                    # The engage yields TIME, not the runtime: a candidate it
                    # spawned keeps constructing and the foreground caller's own
                    # engage finds it. See `engage_runtime`'s docstring for why a
                    # shortened deadline rather than a cancellation.
                    preempt=preempt,
                    preempt_budget_s=_BACKGROUND_YIELD_BUDGET_S,
                    **extra,
                )
            except TimeoutError as error:
                # The engage ran out of deadline — either its own 30 s or, when a
                # foreground caller arrived, the yield budget above. Still a
                # `ConnectionError` subtype so existing catchers are unaffected;
                # but when a runtime record or owner pid exists the owner is
                # slow-booting or busy, NOT unreachable: raise
                # RuntimeUnresponsiveError so desktop admission queues durably
                # instead of answering 503 runtime_unreachable.
                logger.debug("engage timed out for %s: %s", self._session_id, error)
                if (
                    not getattr(self, "_deliberate_stop", False)
                    and await self._runtime_present_for_queue()
                ):
                    raise RuntimeUnresponsiveError(self._unavailable_reason()) from error
                raise ConnectionError(self._unavailable_reason()) from error
            except RuntimeStartupError as error:
                # engage_runtime now fails FAST once no candidate can start,
                # carrying the child's own cause. Re-raised as ConnectionError
                # so it takes the existing owner-unavailable path, but keeping
                # the vetted user-facing sentence when there is one, instead of
                # a generic timeout nobody can act on (QA Q1).
                logger.warning("engage failed for %s: %s", self._session_id, error)
                # The vetted sentence rides a TYPE, so a relay can echo it
                # without having to guess from the text which messages are safe
                # to show. Anything unvetted stays a plain ConnectionError and
                # gets the generic sentence at the surface.
                if error.actionable:
                    raise ActionableConnectionError(error.actionable) from error
                raise ConnectionError(self._unavailable_reason()) from error

        if deadline is not None:
            # Forward the caller's remaining deadline into the initial engage so
            # bounded callers (e.g. ``_call_ensure_bound_bounded``'s 6 s ask
            # self-heal) do not fall through to ``engage_runtime``'s 30 s default.
            # Per ``launch.py::engage_runtime``, a shorter ``deadline_s`` only
            # yields waiting — any candidate already spawned finishes cleanly on
            # its own and is never orphaned.
            engage_remaining = max(0.0, deadline - time.monotonic())
            if engage_remaining <= 0.0:
                raise ConnectionError(self._unavailable_reason())
            outcome = await _engage(deadline_s=engage_remaining)
        else:
            outcome = await _engage()
        # THE OWNER WAS RETIRING WHEN WE ENGAGED. ``engage_runtime`` answers a
        # warm engage on a ``leaving`` record with ``LEAVING_DETAIL`` and spawns
        # nothing, because the record is still published. A retiring owner
        # unpublishes only after its dispose (exit record written, sockets
        # closed, lease released), so the locate below can find the record gone
        # milliseconds later. Without a second engage that vanished record is
        # reported as "could not start a runtime" and nothing ever starts the
        # successor: a refresh-cold viewer stayed disconnected until the next
        # keystroke (CI witness: #3823, job 131924458441). One re-engage, inside
        # this bind's own budget.
        #
        # TWO TRIGGERS, because two retirement paths reach this window (QA r1
        # Q1 on #3939):
        #
        # 1. A LEAVING answer. Only the DRAIN paths mark the record ``leaving``
        #    (``RuntimeServer.note_leaving`` via ``_announce_retiring_on_loop``).
        # 2. The UPDATE-WINDOW retirement of an idle owner (the witness's path,
        #    ``process.py``'s ``announce("stale-build")`` then ``begin_retire``)
        #    publishes ``updating`` and never ``leaving``, so its record answers
        #    a plain ``runtime ready`` with nothing spawned. The evidence there
        #    is the owner's own ``runtime-exit.json``: a ``retiring ...`` reason,
        #    not ``requested``, covering the run this viewer was last bound to —
        #    exactly :meth:`_lost_owner_retired_for_refresh`, the guard the
        #    refresh path already acts on. It is read LAZILY, only once the
        #    record has actually vanished with no lease holder.
        #
        # Why this and not the alternatives QA offered: publishing ``leaving``
        # from the update window changes an owner-side protocol that every
        # ``leaving`` reader (drain admission, surfaces, the engage itself)
        # would then see on the ~1 s update handover; answering LEAVING for an
        # ``updating`` record would mis-answer a window that ABORTS and keeps
        # serving (``end_update``), since ``updating`` is published before the
        # idle latch decides. Re-engaging after ANY no-spawn answer would
        # silently restart a runtime the user just stopped, or one that
        # crashed. Requiring the exit record keeps both of those on today's
        # error: a stop writes ``requested=True`` and a crash writes nothing.
        # A bind with no prior run (``_runtime_record`` is None) cannot match.
        reengage_pending = getattr(outcome, "detail", None) == LEAVING_DETAIL
        # Trigger 2 is only a CANDIDATE until the record vanishes: a local
        # owner found a live record and spawned nothing. A remote seam returns
        # None, and its exit record is not on this machine anyway.
        retired_candidate = (
            not reengage_pending and outcome is not None and not getattr(outcome, "spawned", True)
        )
        retired_run = self._runtime_record
        # Re-checked AFTER the engage, which is the long await here (a
        # spawn plus up to ~2 s of construction). The TUI engages at mount
        # now, so `/resume` or `/new` typed in that first second disposes
        # this facade while the engage is in flight; binding anyway would
        # attach a live `attach` socket to a dead viewer — one nobody
        # closes, which holds the old runtime resident (residency term 3)
        # and never offers it back (review round 1, MAJOR-1). The runtime
        # that was spawned is left to the drain: with no viewer attached
        # and nothing written it exits in ~3 s and removes its directory.
        if self._disposed:
            return
        sync_timeout = FRONTEND_SYNC_FOREGROUND_S if foreground else FRONTEND_SYNC_BACKSTOP_S
        budget = _FOREGROUND_BIND_BUDGET_S if foreground else _BACKGROUND_BIND_BUDGET_S
        if deadline is not None:
            # A CALLER'S OWN DEADLINE IS BOTH THE ENVELOPE AND THE BUDGET. The
            # 15 s foreground cap exists because the budgets of a WATCHED bind
            # compose and the runtime keeps running for the next keystroke; a
            # one-shot pilot act has neither, so the cap silently turned its
            # 120 s bind budget into 15 s and a busy runtime into an undelivered
            # message. The deadline is absolute, so the engage above already
            # spent part of it and the caller's outer bound still fires last.
            budget = max(0.0, deadline - time.monotonic())
            sync_timeout = budget
        deadline = time.monotonic() + budget

        def _effective_deadline() -> float:
            """``deadline``, cut to the yield budget once someone is waiting.

            ``min`` of two absolute deadlines rather than of budgets, so a
            preemption arriving near the end can only shorten the wait.
            """
            if preempt is not None and self._foreground_waiting:
                return min(deadline, time.monotonic() + _BACKGROUND_YIELD_BUDGET_S)
            return deadline

        delay = _BIND_RETRY_INITIAL_S
        last_error: BaseException | None = None
        last_attempt_owner_present = False
        for attempt in range(_BIND_RETRY_ATTEMPTS):
            # Re-checked on EVERY attempt, not once on entry. The awaits
            # below (a dial, a sync wait, a backoff sleep) are all points
            # at which `/new` or `/resume` can dispose this facade, or at
            # which owner loss can start a recovery that owns the dial —
            # and binding under either leaves a live socket attached to a
            # facade nobody owns, which pins the runtime resident and never
            # offers it back (the failure ``_dial``'s disposed-guard and
            # review round 1 MAJOR-1 both document).
            if self._disposed or self._recovering or not self.is_cold or self.owner_reachable:
                # Stopping the retry must not SWALLOW a failure an attempt
                # already produced. Disposal before any attempt is the
                # ordinary silent return this function has always made (see
                # the identical guards above); disposal that interrupts an
                # attempt in flight is the caller's to hear about, and
                # ``test_interrupted_initial_sync_closes_socket_and_retries``
                # pins exactly that contract.
                if last_error is not None:
                    raise last_error
                return
            # Re-read per attempt rather than reusing the first record: a
            # runtime that retired between attempts publishes a NEW record
            # under a new pid, and redialling the dead one would burn every
            # remaining attempt on a socket that cannot answer.
            #
            # THE OWNER ANSWERS, not the registry: a local owner re-reads
            # ``find_runtime_record`` exactly as before, and a remote one asks the
            # peer — reproducing both of its states, because the branch two lines
            # down turns on the difference between "no owner" and "an owner that
            # published no live record" (§3.4).
            record, owner = await asyncio.to_thread(self._owner.locate)
            last_attempt_owner_present = record is not None or owner is not None
            if wait_for_publication is not None and not self._disposed:
                # Only the publication-waiting callers opt in (every remote
                # pilot verb since 2026-11-25), only after a successful engage, and
                # only once. This can read the published record; it must
                # neither engage again nor attempt to deliver the pending act.
                wait, wait_for_publication = wait_for_publication, None
                if record is None:
                    record = await wait(self._owner.locate, _effective_deadline())
            if self._disposed:
                # Same rule as the guard at the top of the loop: never
                # swallow a failure an earlier attempt already produced.
                if last_error is not None:
                    raise last_error
                return
            if record is None and owner is not None:
                # AN OWNER STILL HOLDS THE LEASE but published no LIVE record —
                # the third state of the registry, which ``find_runtime_record``
                # filters out by state because an ordinary attach wants an owner
                # that is answering. Do NOT claim "no runtime" for it: a pid that
                # holds this session's transcript lease IS a runtime, and the
                # states behind this tuple are a wedged heartbeat (a stuck owner
                # that may recover on its own), a v1 record and the rebind race —
                # none of which this side has established. Dial the owner's own
                # record, live OR wedged, and let the welcome projection's
                # identity check arbitrate, exactly as `find_runtime_record`'s own
                # rebind fallback does. A spawner would be the wrong answer to the
                # same tuple: `engage_runtime` refuses to start a second writer
                # while a live pid holds the lease, so it could only build a
                # candidate doomed to lose the race while telling the user their
                # session has no runtime.
                record = await asyncio.to_thread(dialable_owner_record, self._config_dir, owner)
            if record is None and owner is None and retired_candidate:
                # Spent here whatever the answer, so the exit record is read at
                # most once per bind and the re-engage below stays single.
                retired_candidate = False
                reengage_pending = await self._lost_owner_retired_for_refresh(retired_run)
            if record is None and owner is None and reengage_pending:
                # The retiring owner's unpublish (see ``reengage_pending``):
                # no record and no lease holder, so this engage spawns the
                # successor. AT MOST ONCE — the flag clears before the await —
                # and clamped to what is left of this bind's budget, so the
                # retry neither loops nor widens any deadline. The successor's
                # record is re-read inline rather than via ``continue``, which
                # would spend a bind attempt (and on the last one fall out of
                # the loop with nothing bound and nothing raised).
                reengage_pending = False
                remaining = _effective_deadline() - time.monotonic()
                if remaining > 0:
                    logger.debug(
                        "owner of %s retired mid-bind; engaging its successor", self._session_id
                    )
                    await _engage(deadline_s=remaining)
                    if self._disposed:
                        if last_error is not None:
                            raise last_error
                        return
                    record, owner = await asyncio.to_thread(self._owner.locate)
                    if record is None and owner is not None:
                        record = await asyncio.to_thread(
                            dialable_owner_record, self._config_dir, owner
                        )
            if record is None:
                # No record at all is not a transient the way a refused
                # dial is — ``engage_runtime`` returned, so one existed
                # moments ago and has since gone. Report it rather than
                # spending the budget rediscovering nothing.
                #
                # Never at the cost of a reason an earlier attempt already
                # produced: attempt 1 failing with the pump's own words and
                # attempt 2 then finding no record must not downgrade the
                # diagnosis to this generic sentence. Same rule as the two
                # disposal arms above, which is why all three read alike.
                #
                # The reason survives; a stale DISPOSITION does not (agent
                # review round 1, R1-1). An ``owner_alive`` error from an
                # earlier attempt (``OwnerWelcomeTimeout``: the owner accepted
                # the socket and welcomed late) was true THEN, but this arm is
                # newer, definitive evidence — no record and no lease holder —
                # that the owner has since gone. Rethrowing it unchanged would
                # report a known-gone owner as ``runtime_busy`` and invite a
                # resend into nothing. Re-raise the same sentence (the TUI's
                # resume retry matches it) as a plain ``ConnectionError``,
                # chained so the earlier attempt stays visible. The disposal
                # arms above deliberately keep the error as-is: disposal says
                # nothing about whether the owner lives.
                if last_error is not None:
                    # Narrow the downgrade ONLY for runtime_alive (a sync
                    # envelope that timed out on a live socket). An
                    # owner_alive welcome timeout followed by a vanished
                    # record still proves the owner has gone since (R1-1),
                    # so its disposition drops to plain ConnectionError.
                    if getattr(last_error, "runtime_alive", False):
                        raise last_error
                    if getattr(last_error, "owner_alive", False):
                        raise ConnectionError(str(last_error)) from last_error
                    raise last_error
                raise ConnectionError("could not start a runtime for this session")
            try:
                # Clamp the ATTEMPT to what is left of the budget, not just
                # the backoff between attempts. Without this a second
                # attempt starts its full envelope after the first has
                # already spent most of the budget, so three 15 s attempts
                # overrun a 25 s foreground budget to 45 s — the budgets
                # would compose exactly the way this change exists to stop.
                remaining = _effective_deadline() - time.monotonic()
                if remaining <= 0:
                    break
                await self._bind_to(
                    record, sync_timeout=min(sync_timeout, remaining), preempt=preempt
                )
                return
            except (ConnectionError, OSError, TimeoutError) as error:
                # ``_bind_to`` has already discarded its client, so the
                # facade is clean and the runtime's attach slot is back.
                last_error = error
                remaining = _effective_deadline() - time.monotonic()
                if attempt == _BIND_RETRY_ATTEMPTS - 1 or remaining <= 0:
                    break
                if preempt is not None and self._foreground_waiting:
                    # A retry is worth a foreground caller's time only when
                    # nobody is holding a command behind it. Backing off here
                    # would spend that caller's wait re-asking a question this
                    # bind has already failed; the foreground caller runs its
                    # own bind, with its own retries, the moment the lock is
                    # free. It inherits ``last_error`` through the raise below,
                    # so nothing is swallowed by yielding.
                    break
                logger.debug(
                    "bind attempt %d/%d for %s failed (%s); retrying",
                    attempt + 1,
                    _BIND_RETRY_ATTEMPTS,
                    self._session_id,
                    error,
                )
                await asyncio.sleep(min(delay, remaining))
                delay = min(delay * _BIND_RETRY_FACTOR, _BIND_RETRY_DELAY_CAP_S)
        if last_error is not None:
            lowered = str(last_error).lower()
            if (
                isinstance(last_error, TimeoutError)
                and not isinstance(last_error, (RuntimeUnresponsiveError, ConnectionRefusedError))
                and not getattr(last_error, "owner_alive", False)
                and not getattr(last_error, "actionable", False)
                and "connection refused" not in lowered
                and "connect call failed" not in lowered
                and not getattr(self, "_deliberate_stop", False)
                and not self._disposed
                # Reuse the final attempt's already-performed locate read
                # (freshest observation before the final dial failure) so
                # exhaustion never re-reads the record a 4th time: one
                # discovery read per attempt is the contract callers price.
                and last_attempt_owner_present
            ):
                # ONLY a local TimeoutError sync timeout qualifies: retries
                # exhausted (or yielded budget) while a record or owner pid
                # still exists is a queueable slow-boot/busy owner. ConnectionError
                # is broader than load — it also covers remote-stream transport
                # observations (RemoteStreamUnresponsiveError) and explicit
                # refusal frames (RemoteStreamRefused) that must keep their own
                # disposition at surfaces like the network pilot (pinned by
                # test_pilot_remote_busy), not relabelled as runtime load. A
                # refused connection (closed port) likewise never converts:
                # nothing is listening there to read a queue or boot further.
                raise RuntimeUnresponsiveError(str(last_error)) from last_error
            raise last_error

    async def _consume_model_override(self) -> None:
        """A warm engagement proves ownership exists, not that intent landed.

        A missing spec is "nothing to consume" rather than an error: only a
        RESOLVED selection can be sent, and treating its absence as a pending
        intent makes the state unrecoverable from every caller.

        Another cold viewer may have started the winning owner with a different
        selection. Only the existing model RPC's success acknowledgement means
        this viewer's deliberate override was consumed. Keep it across failed
        acknowledgements, and never promote an ordinary birth seed to a switch.
        """
        if not self._model_selection_override:
            return
        client, requested = self._client, self._birth_model
        if requested is None:
            # Nothing to consume. The CLI pairs a raw ``--model`` flag with no
            # resolved spec whenever the machine has no usable configuration
            # yet, and a pending intent that can never be satisfied would
            # refuse every later call — including the ``/model`` the refusal
            # invites. Clearing it restores the ordinary unconfigured path.
            self._model_selection_override = False
            return
        if client is None or self._recovering or self.is_cold:
            raise ConnectionError(_MODEL_INTENT_PENDING)
        # Skip the redundant synchronous ``set_model`` RPC when the freshly
        # synced owner already serves the exact requested birth model (and no
        # fallback pin is active that an explicit selection would withdraw).
        frontend = getattr(self, "frontend_state", None)
        live = getattr(frontend, "selected_model", None)
        effective = getattr(frontend, "effective_model", None)
        fallback_active = (
            effective is not None
            and live is not None
            and (effective.provider, effective.model_id) != (live.provider, live.model_id)
        )
        requested_effort = getattr(requested, "reasoning_effort", None)
        requested_fast = bool(getattr(requested, "fast_mode", False))
        if (
            live is not None
            and not fallback_active
            and live.provider == requested.provider
            and live.model_id == requested.model_id
            and (
                requested_effort is None
                or getattr(live, "reasoning_effort", None) == requested_effort
            )
            and bool(getattr(live, "fast_mode", False)) == requested_fast
        ):
            self._model_selection_override = False
            return
        # The chosen reasoning level rides WITH the pair rather than in a second
        # RPC, and that is a correctness requirement rather than tidiness: the
        # owner's ``set_model`` rebuilds the spec from the model's own metadata,
        # which seeds the model's DEFAULT level, and ``Session.set_model``
        # assigns that spec before its same-pair early return — so a pair-only
        # switch would silently replace the level this viewer was born with,
        # on the very send that consumes the intent. Sent only when a level was
        # chosen, so every caller who chose none (the CLI's ``--model`` birth,
        # and every older client) sends exactly the frame it always sent.
        if requested_effort:
            await client.set_model(requested.provider, requested.model_id, requested_effort)
        else:
            await client.set_model(requested.provider, requested.model_id)
        self._model_selection_override = False

    async def _bind_to(
        self,
        record: SessionRecord,
        *,
        sync_timeout: float,
        preempt: asyncio.Event | None = None,
        retain_unsynced: bool = False,
        deadline: float | None = None,
    ) -> None:
        """Attach this viewer to a live record and adopt its canonical state.

        The tail of :meth:`connect`, reused so a cold viewer becoming attached
        takes the identical path a fresh attach does — including the history
        boundary, which is what stops the rows already on screen from painting
        a second time.

        ``sync_timeout`` is the caller's envelope rather than a constant: the
        same code binds for a user watching a slash command and for a silent
        speculative engage, and those are different budgets (see the envelope
        constants at the top of this module). ``preempt`` is the background
        caller's promise to give that envelope back if a foreground caller
        starts waiting on the lock this bind holds; foreground callers pass
        None because they are what it protects.

        ``deadline`` is an absolute ``time.monotonic()`` bound on the WHOLE
        attempt, for callers whose budget has to cover the dial as well as the
        sync (a read: ``READ_ATTACH_BUDGET_S``). ``sync_timeout`` alone cannot
        express that, because it starts counting after the dial has already
        spent part of the caller's patience — see
        :meth:`_attach_existing_for_read`.

        ``retain_unsynced`` (a read) keeps the authenticated socket when the sync
        did not land in time instead of discarding it, so the sync that arrives a
        moment later still installs state and publishes its rollover. The facade
        reports ``attaching`` in the meantime; see
        :meth:`_retain_unsynced_dial`. Every other caller keeps today's behaviour,
        where a sync timeout is a failed bind.
        """
        try:
            pending_sync = await self._dial(record, deadline=deadline)
            remaining = sync_timeout
            if deadline is not None:
                remaining = min(sync_timeout, max(0.0, deadline - time.monotonic()))
            try:
                frontend = await self._await_frontend(
                    pending_sync, timeout=remaining, preempt=preempt
                )
            except RuntimeUnresponsiveError:
                # ONLY a read retains. The owner is alive and authenticated on
                # this socket; it simply has not spoken yet, which for a read is
                # a state to wait out off the request path rather than a verdict
                # about the session. Every other await failure (a malformed
                # frame, a refused identity, a closed socket) is a real refusal
                # and falls through to the discard below, where it belongs.
                if not retain_unsynced:
                    raise
                self._retain_unsynced_dial(pending_sync)
                return
            if self._disposed:
                raise ConnectionError("viewer disposed while synchronizing")
            # A watch can warm a desktop stream that already painted cold, just
            # like a read that outlived its first frame. Publish its one rollover
            # AFTER _finish_sync: at install the bridge still sees cold, and a
            # quiet owner may send nothing else until the next attention tick.
            await self._complete_bind(
                frontend, pending_sync, defer_rollover=retain_unsynced or self._surface == "desktop"
            )
        except BaseException:
            # A failed/cancelled sync is not an attached viewer. Retrying must
            # not leak the half-open socket or inherit its queued epoch suffix.
            self._discard_rejected_client()
            if not self._recovering:
                self._runtime_ready.set()
            raise

    async def _complete_bind(
        self,
        frontend: FrontendSync,
        pending_sync: asyncio.Future[FrontendSync],
        *,
        defer_rollover: bool,
        late: bool = False,
    ) -> None:
        # A sparse delta published before the rollover would spend its sequence:
        # the renderer rejects the full snapshot at that same sequence as stale.
        # Fold deltas immediately, but let the snapshot introduce this epoch.
        if defer_rollover:
            self._deferred_rollover = pending_sync
        try:
            self._install_frontend(frontend.snapshot, publish=not defer_rollover)
            await self._load_frontend_history(frontend)
            if late and (self._disposed or self._frontend_future is not pending_sync):
                return
            if self._disposed:
                raise ConnectionError("viewer disposed while synchronizing")
            self._finish_sync()
            self._deliberate_stop = False
            self._stopped_announced = False
            self._runtime_ready.set()
            if late:
                self._read_cold_reason = None
        finally:
            if self._deferred_rollover is pending_sync:
                self._deferred_rollover = None
        if defer_rollover:
            store = self._frontend_store
            assert store is not None, "_install_frontend just installed the store"
            self._publish_read_rollover(store)

    def _retain_unsynced_dial(self, pending_sync: asyncio.Future[FrontendSync]) -> None:
        """Keep an authenticated-but-unsynced dial alive for a late sync.

        The sibling of the discarding path, and the difference is a fact the
        code already has and used to throw away: the client is authenticated by
        the time the sync wait begins (the welcome was read and its identity
        checked in ``AttachClient.connect``), so "the owner was slow" and "the
        owner refused" are not the same outcome — yet discarding the socket
        collapsed them irreversibly. ``_on_frontend_sync`` resolves only the
        in-flight future, so once the future's waiter has gone there is no path
        by which a late arrival installs state, and each retry then paid the full
        envelope again: a busy owner was unreadable for as long as it was busy.

        The semantics are the ones this file already established for a SHORTENED
        wait — ``_await_frontend_preemptible`` never cancels the future, and
        ``test_a_preempted_wait_still_adopts_a_sync_that_lands`` pins that a sync
        landing inside the shortened window is still adopted. This changes only
        the end of that arc: past the caller's deadline the facade reports
        ``attaching``/``owner-silent`` on reads, keeps the socket, and lets the
        landing task adopt what arrives.
        """
        self._socketed_unsynced = True
        # CONSUMED HERE, not only by the waiter. The shield that keeps this
        # future un-cancellable also drops its done-callback when the outer wait
        # is abandoned, so whoever gave up leaves a future whose later failure
        # (the pump's reason, on the close that ends the retained dial) would be
        # reported by the loop as an unretrieved exception. Retrieving it here is
        # harmless to the landing task: ``exception()`` clears that flag without
        # consuming the future, which the task still awaits.
        pending_sync.add_done_callback(_swallow_future)
        self._sync_landing_task = asyncio.ensure_future(self._await_late_sync(pending_sync))

    async def _await_late_sync(self, pending_sync: asyncio.Future[FrontendSync]) -> None:
        """Adopt a retained dial's sync if it lands, or give the socket back.

        Mirrors :meth:`_bind_to`'s tail, because a late sync is not a second kind
        of attachment: the state has to be installed, the durable history cut
        loaded, and the rollover published — the frame the renderer consumes to
        move from ``cold``/``attaching`` to a live paint. The publish is ordered
        AFTER ``_finish_sync`` rather than riding ``_install_frontend`` the way
        an ordinary bind's does, so that frame cannot announce a live state the
        facade would still report itself cold in.

        The deadline is not optional. An attach socket is a RESIDENCY term of the
        runtime's own exit predicate FOR A VISIBLE PANEL — the desktop surface's
        count needs the client's lease live and ``visible`` or ``can_notify``, so
        this is the case that pins an 82 MB process and the one the deadline is
        sized for. A viewer that will never get its sync must hand the slot back
        rather than hold a process up for as long as the browser tab stays open.
        """
        frontend: FrontendSync | None
        try:
            frontend = await asyncio.wait_for(
                asyncio.shield(pending_sync), timeout=SYNC_LANDING_DEADLINE_S
            )
        except TimeoutError:
            # THE LANDING DEADLINE — settled first, because an expiry is not
            # evidence that nothing landed (see :meth:`_settle_landed_sync`).
            frontend = await self._settle_landed_sync(pending_sync)
            if frontend is None:
                self._abandon_landing_claim(pending_sync)
                return
        except BaseException:  # noqa: BLE001 — disposal, or a socket that died
            self._abandon_landing_claim(pending_sync)
            return
        assert frontend is not None, "both arms above return when there is no sync"
        if self._disposed or self._frontend_future is not pending_sync:
            # SUPERSEDED by a later dial (or disposed): that dial's state is this
            # facade's now, and installing a stale one here would be a silent
            # revert of whatever it already adopted. The socket itself was the
            # superseding dial's to close, which is why nothing is closed here.
            self._abandon_landing_claim(pending_sync)
            return
        # A WIRE ANSWER, and the surfacing path the not-stale contract cannot
        # miss: this method carries the READ attach's sync (and a late sync that
        # settles after the read answered), and it receives the owner's canonical
        # ``FrontendSync`` WITHOUT going through ``_await_frontend`` — it awaits
        # ``pending_sync`` directly above. Stamping only in ``_await_frontend``
        # therefore left every healthy read-attached facade with no evidence, and
        # a frame that refuses to claim live without one turns the READ path cold
        # for owners that are answering perfectly — the honest-classification
        # regression in the other direction.
        #
        # Stamped HERE, before ``_install_frontend`` can raise: the answer has
        # already arrived, and what a later failure would invalidate is the
        # installed state, not the fact that the owner replied.
        self._note_wire_answer()
        # THE DIAL IS NO LONGER RETAINED: it is an ordinary attached client from
        # here, so the claim is dropped WITHOUT the discard below — releasing it
        # through the abandonment path would close the very socket that just
        # delivered this state, and the facade would report itself cold while
        # holding canonical state nobody could reach.
        self._socketed_unsynced = False
        self._sync_landing_task = None
        try:
            await self._complete_bind(frontend, pending_sync, defer_rollover=True, late=True)
        except BaseException:  # noqa: BLE001 — a refused late sync is a cold read
            logger.debug("late frontend sync for %s was refused", self._session_id, exc_info=True)
            if not self._disposed and self._frontend_future is pending_sync:
                self._discard_rejected_client()

    def _publish_read_rollover(self, store: FrontendStateStore) -> None:
        """Publish a deferred rollover from the store's CURRENT state.

        WHY NOT THE SYNC'S SNAPSHOT (the Aida incident, 2026-11-09): both read
        installs (``_bind_to`` with ``retain_unsynced`` and the late-landing
        task) used to re-install ``frontend.snapshot`` here, AFTER
        ``_install_frontend`` had replayed the deltas buffered behind the sync
        and AFTER the ``_load_frontend_history`` await had let further live
        deltas apply. On a busy owner those deltas are always there, so the
        store REWOUND to the snapshot's older sequence while the transport's
        own counter (``AttachClient._frontend_sequence``) stayed current. The
        very next delta was then ``transport+1`` but not ``store+1``;
        ``FrontendStateStore.apply_update`` refused it ("frontend update is not
        the next state sequence"), the pump tore down a healthy socket, and
        every control call in the recovery window answered 503.

        The current state already contains the snapshot plus exactly the
        in-order deltas applied on top of it, so publishing it carries the same
        rollover to subscribers without moving the sequence backwards. Nothing
        out of order can be applied: the install itself, the buffer replay and
        ``apply_update``'s exact ``+1`` check are unchanged.
        """
        self._flush_frontend_applies()
        store.notify_current_snapshot()

    async def _settle_landed_sync(
        self, pending_sync: asyncio.Future[FrontendSync]
    ) -> FrontendSync | None:
        """The sync a tripped deadline may have discarded, or ``None``.

        ``asyncio.wait_for``'s expiry is a HINT, not a fact, and this file has
        already paid for learning it: ``_await_frontend`` documents a
        reproduction where the deadline trips with the frame already in the
        socket buffer — a race between the deadline and the SCHEDULER rather than
        between the deadline and the work, which is why a bigger number buys only
        a slower wrong answer — and answers it with ``FRONTEND_SYNC_SETTLE_TURNS``
        turns of settlement instead of believing the clock.

        The retained dial needs the same turns for the same reason, with a
        sharper consequence: without them a sync that HAS landed is judged
        absent, the socket is closed and canonical state the renderer was
        promised a rollover for is thrown away — the facade stays cold until the
        next read redials and asks again (review round 1, MINOR-4).
        """
        for _ in range(FRONTEND_SYNC_SETTLE_TURNS):
            if pending_sync.done():
                break
            await asyncio.sleep(0)
        if not pending_sync.done() or pending_sync.cancelled():
            return None
        if pending_sync.exception() is not None:
            # A failed sync is not a landed one; the caller's abandonment path
            # closes the socket and the pump's own reason is already logged.
            return None
        return pending_sync.result()

    def _cancel_landing_task(self) -> None:
        """Drop the retained dial's landing task, if one is still running.

        Cancelling does not itself close the socket — the task's own cleanup does,
        and it does so only if the future is still the current one
        (``_abandon_landing_claim``). Delivery is at an await point, so a caller
        that supersedes a dial MUST cancel before it installs anything new: the
        cancelled cleanup then runs against the NEW future's identity and leaves
        it alone.
        """
        task, self._sync_landing_task = self._sync_landing_task, None
        # ``is not current_task`` because this is also reached from the landing
        # task's OWN cleanup (``_abandon_landing_claim`` -> here): cancelling
        # oneself at that point marks a task that is already finishing as
        # cancelled. Harmless but pointless, and the explicit guard says why.
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    def _abandon_landing_claim(self, pending_sync: asyncio.Future[FrontendSync]) -> None:
        """Give up the retained dial, if it is still THIS landing task's to give.

        Identity, not a flag, and that is load-bearing rather than fastidious:
        ``cancel()`` is delivered at an await point, so a landing task that is
        being abandoned can run its cleanup AFTER the dial that superseded it has
        installed a new client — and an unconditional ``_discard_rejected_client``
        there would close that new, healthy socket. ``self._frontend_future`` is
        the facade's own marker for which dial is current (``_dial`` replaces it
        per attempt, ``_discard_rejected_client`` clears it), so comparing it is
        the same discipline the file already keeps for the epoch suffix.

        ONLY the abandonment paths call this. A landing task that SUCCEEDS owns an
        ordinary attached client and must leave it alone; see
        :meth:`_await_late_sync`.
        """
        if self._frontend_future is not pending_sync:
            return
        self._socketed_unsynced = False
        if not self._disposed:
            # Same discard boundary as a failed bind: the client must not be left
            # half-bound, because `is_cold` would then say False on the strength
            # of a connection that will never carry state.
            self._discard_rejected_client()

    def _discard_rejected_client(self) -> None:
        """Drop a client whose runtime dialled fine but whose state was refused.

        ``_dial`` installs ``self._client`` the moment the socket authenticates,
        BEFORE the canonical sync is awaited and checked — so when the sync is
        rejected (``_install_frontend``'s identity guard, a malformed frame, the
        15 s sync timeout) the facade was left half-bound: ``is_cold`` said
        False because a connected client existed, every RPC still reached the
        owner, yet no state had been installed and none ever would be. That is
        the exact shape #573 produced on a switched-to fork: ``/model`` landed
        on the owner's journal while the band never repainted and the context
        segment stayed blank, so the switch read as "nothing happened".

        Closing the client makes ``is_cold`` honest again — the next
        ``_ensure_bound`` retries the whole engage and the TUI's own failure
        path can say why — and it releases the runtime's attach slot. Without
        the release each retry of ``_recover_runtime`` opened another connection
        on top of the last, and the runtime's LRU cap evicted them in a burst
        (272 evictions logged in the minutes after one fork booted).

        ``close()`` also cancels the pump, which is the one thing that must not
        run on: with no state installed, the owner's next ``frontend_update``
        would land on a store at the wrong epoch and fail as a sequence gap.
        Cleared directly rather than through ``_on_disconnected`` because the
        socket did not fail — the state did — and the recovery loop that hook
        starts would redial the same runtime and be refused the same way.
        """
        client, self._client = self._client, None
        self._dispose_source_domain()
        # A RETAINED dial's landing task dies with the dial it belongs to: this
        # boundary is where the future it awaits is cleared, so leaving the task
        # running would have it await a future nothing will ever resolve and then
        # act on a client that is gone. Cancelling here rather than in the task's
        # own cleanup is what makes the order deterministic (see
        # ``_cancel_landing_task``).
        self._cancel_landing_task()
        self._socketed_unsynced = False
        self._frontend_future = None
        self._runtime_pid = None
        # The rejected dial's buffered suffix belongs to its refused epoch.
        # connect, initial binding and recovery all share this discard boundary.
        self._discard_frontend_applies()
        self._pending_frontend_updates = None
        if self._surface == "desktop" and self._pending_observer_ids:
            # A retry seeds the whole message from a different socket. Its
            # suffix cannot include undelivered beats from this rejected dial.
            # Keep already-observed backlog and independent journal work.
            kept: list[AgentEvent[Any]] = []
            for event in self._buffered_events:
                if id(event) in self._pending_observer_ids and isinstance(
                    event, _DESKTOP_LIVE_EVENTS
                ):
                    self._pending_observer_ids.discard(id(event))
                else:
                    kept.append(event)
            self._buffered_events = kept
        if client is None:
            return
        # ``abandon`` rather than ``close``: this closure is ours, not the
        # owner's, so it must not read as owner loss — a bind that was refused
        # would otherwise start a recovery that redials the same runtime and
        # is refused again.
        try:
            client.abandon()
        except Exception:  # noqa: BLE001 - teardown of a connection being abandoned
            logger.debug("closing a rejected owner connection failed", exc_info=True)

    async def _connect_client(
        self, client: AttachClient, record: SessionRecord, *, deadline: float | None
    ) -> None:
        """Authenticate a dial, bounded by the caller's deadline when it has one.

        ``AttachClient.connect`` waits for the owner's WELCOME under its own
        ``ACK_TIMEOUT_S`` (15 s). That is the right envelope for a viewer's
        general dial and the wrong one for a read, because a WEDGED owner — the
        shape this repo's own harness names, "A SIGSTOPped runtime cannot answer
        its socket" — has its TCP connection accepted by the kernel and never
        writes a welcome. Bounding only what runs AFTER ``connect`` returns (the
        mute and presence re-asserts) therefore bounded the wrong leg: the read
        still took ``ACK_TIMEOUT_S`` and answered cold ~15 s later, which is the
        reported failure's latency arriving through a different door. Reproduced
        against a mute loopback owner: with a 0.5 s budget the read's latency
        tracked ``ACK_TIMEOUT_S`` exactly (1.01 s at 1.0, 2.51 s at 2.5).

        The WRAP rather than a deadline parameter on ``connect``, for two
        reasons: it bounds everything the dial does before it returns —
        ``asyncio.open_connection`` included, which carries no timeout of its
        own — and it leaves ``connect``'s named refusals ("owner did not send
        its state") exactly as they are for every caller without a deadline,
        which is every caller but a read. An expiry here is not an error for a
        read: :meth:`_attach_existing_for_read` absorbs it and serves the
        durable answer, which is the whole point of the budget.
        """
        if deadline is None:
            await client.connect(record, self._session_id)
            return
        remaining = max(0.0, deadline - time.monotonic())
        await asyncio.wait_for(client.connect(record, self._session_id), timeout=remaining)

    async def _dial(
        self, record: SessionRecord, *, deadline: float | None = None
    ) -> asyncio.Future[FrontendSync]:
        """Open the owner socket and return THIS dial's canonical-sync future.

        Returning it, rather than leaving callers to re-read
        ``self._frontend_future``, is what pins the future's identity across the
        await that follows: see :meth:`_await_frontend` for the seam that
        closes. The attribute is still assigned because ``_on_frontend_sync``
        resolves through it from the pump.

        ``deadline`` (an absolute ``time.monotonic()`` value) bounds this dial's
        WHOLE work — the connect and its welcome, and the best-effort re-asserts
        that follow — for a caller whose budget covers the entire attempt, which
        is a read. Without it the welcome caps at ``ACK_TIMEOUT_S`` (15 s) and
        the re-asserts at ``_DESKTOP_WATCH_ACK_BOUND_S`` (5 s) regardless of what
        is left of the caller's patience, so a "2 s read" would take 15 s against
        a wedged owner and 5 s against a silent one: two separate overruns the
        read's own budget exists to prevent.
        """
        if self._sync_landing_task is not None or self._socketed_unsynced:
            # A NEW dial supersedes a RETAINED unsynced one. The old socket is
            # replaced below, so it must be closed HERE: the landing task's own
            # cleanup is identity-checked against ``self._frontend_future``
            # (``_abandon_landing_claim``) and would correctly leave the client
            # this attempt is about to install alone.
            self._discard_rejected_client()
        self._runtime_record = record
        # Freeze relay delivery until the canonical sync is installed ahead of
        # raw event frames that follow it on the same socket.
        self._ready_for_events = False
        self._runtime_ready.clear()
        # A new dial supersedes the previous connection's stream: drop any
        # frames it left queued instead of applying them to the new epoch.
        self._discard_frontend_applies()
        self._pending_frontend_updates = []
        self._runtime_pid = record.pid
        loop = asyncio.get_running_loop()
        self._frontend_future = loop.create_future()
        pending_sync = self._frontend_future

        def on_disconnected(reason: str) -> None:
            # A connection that dies while we are still waiting for the sync
            # must fail the wait NOW rather than let it run out the 15 s
            # timeout. The oversized-frame case is exactly this: the client
            # knows within milliseconds that the frame is unreadable, but the
            # user still sat through a silent quarter-minute and then got a
            # degraded session with no explanation (UX round 1, U2; design
            # round 1, D5 is the same finding from the other side). The
            # reason string is carried into the error so the copy the pump
            # produced actually reaches a surface instead of only a log line.
            if not pending_sync.done():
                pending_sync.set_exception(_sync_disconnect_error(reason))
            # Closing a failed binding schedules the old pump's final callback.
            # It must not mark a retried/newer binding as recovering.
            if self._client is client:
                self._on_disconnected(reason)

        # The runtime's build, captured from the record BEFORE the socket is
        # opened: a runtime's version cannot change while it lives, so one
        # read at dial is complete. ``""`` means the owner predates the field
        # FOR A RUNTIME ON THIS MACHINE, which by construction makes it older
        # than this terminal. On a facade whose owner is a runtime on ANOTHER
        # device the record carries no build at all (``RemoteSessionFacts`` is
        # never filled from a federated row), so ``""`` there means
        # UNOBSERVABLE rather than old — and ``app.py::_check_build_skew`` scopes
        # its absent-version notice to the local case accordingly. The TUI
        # compares these with its own build and names the skew (see
        # ``app.py::_check_build_skew``); nothing here decides anything, so a
        # missing stamp degrades to "unknown", never to a refused attach.
        self.runtime_version = getattr(record, "version", "") or ""
        self.runtime_source_ref = getattr(record, "source_ref", "") or ""
        # The runtime's working directory, kept so a viewer that was ATTACHED
        # (``connect``, the `lop --resume` path) can engage a successor after
        # its owner retires for a refresh. Only ``cold()`` used to set ``_cwd``;
        # an attached viewer had none, so ``_ensure_bound`` would have spawned
        # the successor in the wrong directory. Never overwrites a cwd the
        # viewer was constructed with — that one is the user's choice.
        if not self._cwd:
            self._cwd = str(getattr(record, "cwd", "") or "")
        # THE DIAL'S CLIENT COMES FROM THE OWNER (§3.1), and the callbacks stay
        # here because they close over THIS facade's state. Which class gets
        # built is the only thing the owner decides: ``AttachClient`` for a local
        # runtime, ``RemoteSessionClient`` for one whose endpoint is this device's
        # relay — and nothing below this line can tell the difference, which is the
        # property the whole projection rests on.
        #
        # ``built`` preserves the callbacks' existing guard exactly. They used to
        # read ``self._client is client``, which is False until the assignment
        # after ``_connect_client`` returns; an empty ``built`` reproduces that
        # window rather than letting a callback fire for a client the facade has
        # not adopted yet.
        built: list[AttachClient] = []

        # NOT named ``live``: this function's own body reads the desktop lease
        # into a ``live`` bool further down, and one name for a callback and a
        # boolean is a shadowing that nothing but a type checker notices.
        def once_adopted(handler: Any) -> Any:
            def wrapped(data: Any) -> Any:
                if built and self._client is built[0]:
                    return handler(data)
                return None

            return wrapped

        client = self._owner.make_client(
            lambda _projection: None,
            on_disconnected,
            events=True,
            inline_ui=True,
            # Only Desktop has per-HTTP-subscriber provider refiltering. TUI,
            # terminal and mobile manual auth leave this declaration absent.
            **inline_ui_provider_login_opt_in(self._surface == "desktop"),
            # Both attached TUIs and the desktop bridge render image_grid
            # directly; AttachClient gates the auth field on owner support.
            **inline_ui_image_grid_opt_in(True),
            on_event=once_adopted(self._on_wire_event),
            frontend_state=True,
            display_window=self._display_window_requested,
            # The viewer's half of the ``supplements-v1`` attach gate (memo
            # §2.7): this facade paints supplement rows (the TUI lane), and
            # ``AttachClient.connect`` ANDs the intent with the owner record's
            # advertised capability — an owner that does not advertise is
            # never sent the declaration's consequences.
            supplements=True,
            surface=self._surface,
            # THE full-TUI viewer is the client that renders action-carrying
            # receipts: ``_render_authoritative_slash`` submits their
            # ``request`` as a user turn. Declaring them is what tells the
            # runtime NOT to admit the request itself, which would run the
            # command twice. A viewer that omitted this (every build before
            # the field) is exactly the case the runtime completes for.
            # THE declaration, read from the one constant both sides use — see
            # ``ATTACHED_SLASH_CONSUMERS`` for why it is not inlined here, and
            # ``slash_consumers`` on the constructor for the viewer kinds that
            # must declare a SUBSET (a one-shot pilot declares none).
            slash_consumers=(
                list(self._slash_consumers) if self._slash_consumers is not None else None
            ),
            on_frontend_sync=once_adopted(self._on_frontend_sync),
            on_frontend_update=once_adopted(self._on_frontend_update),
            on_retiring=once_adopted(self._on_retiring_frame),
            # THIS FACADE ADOPTS the directory a cwd-move `retiring` frame names
            # (`_ensure_bound` -> `_pending_frame_cwd`), so it declares the
            # capability the owning runtime requires before it will retire toward
            # a move at all. Without the declaration a runtime correctly treats
            # "nobody can follow this" as a hold — see
            # `RuntimeServer._cwd_move_successor_guaranteed`.
            cwd_adoption=True,
            # THE PRODUCTION WIRING FOR THE PROMPT COPY (UX round 6, U3 = design
            # round 6, D3). This client is the pane a human is standing at when the
            # machine's key raises its presence prompt, so it is the one surface
            # where naming the session and the effect changes a decision. Scoped to
            # THIS client for the same reason `on_retiring` is: a copy about one
            # connection must not paint on a conversation another has adopted.
            # Through ``once_adopted`` rather than a second, inline spelling of the
            # same guard: one guard with two spellings is how the two drift, and
            # the helper is this fold's single definition of "only the client this
            # facade has adopted".
            on_operator_prompt=once_adopted(self._on_operator_prompt),
        )
        built.append(client)
        try:
            await self._connect_client(client, record, deadline=deadline)
        except BaseException as error:
            # A cancel (the app cancelling its engage worker at a swap) or a
            # failure inside `connect` leaves a half-open socket that nothing
            # else references; closing it here rather than leaving it to GC
            # is the same discipline `_deliver` keeps (review round 2,
            # MINOR-1). It covers the deadline wrap below for the same reason:
            # a wait_for expiry cancels `connect` mid-flight, and the socket it
            # had already assigned is nobody else's to close.
            client.close()
            # THE ONE DIAL EVERY BIND SHARES, so a refusal is reported once
            # whoever asked: a read, a control call or the recovery loop.
            if getattr(error, "view_denied", False):
                self._note_owner_view(False)
            raise
        if self._disposed:
            # The facade was disposed while the socket was connecting. Holding
            # the client would leave an `attach` connection nobody owns on the
            # runtime, which pins it resident. Close it here, where the socket
            # was opened; `dispose` has already run and will not run again.
            client.close()
            raise ConnectionError("viewer disposed while attaching")
        self._client = client
        # A NEW CLIENT STARTS WITH NO RETAINED DOMAIN, even for a same-owner
        # reconnect: the facts were the old attachment's evidence, and the new
        # dial's own wakes will re-attest whatever it needs.
        self._dispose_source_domain()
        if self._surface == "desktop" and self._last_drop_at is not None:
            # C5: ONE LINE NAMING THE GAP. The churn story reads as two sides
            # that never met -- the runtime logged "dropped attach client", the
            # app logged nothing -- so the time between the socket dying and
            # this dial landing is logged here, where both facts exist at once.
            # Instrumentation only; the re-asserts below are untouched.
            logger.info(
                "desktop attach re-dialed for %s %.2fs after the drop",
                self._session_id,
                time.monotonic() - self._last_drop_at,
            )
            self._last_drop_at = None
        # Re-assert a parking mute across a reconnect. A fresh connection is
        # unmuted, so without this a parked source that redialed would resume
        # paying full delivery for frames its controller discards. Best-effort
        # like the toggle itself: the app-side drop still applies underneath.
        if self._event_mute_requested:
            try:
                # Bounded, because this runs on the DIAL path: a wedged owner
                # must not hold the redial open for the full request timeout
                # over an optimisation. A lost re-assert costs delivery (the
                # app-side drop still applies), never correctness.
                await asyncio.wait_for(client.set_event_muted(True), timeout=5.0)
            except Exception:  # noqa: BLE001 — a lost re-assert is a cost, not a defect
                logger.debug("event mute re-assert failed", exc_info=True)
        # Re-assert a switched-away claim across a reconnect, for the same
        # reason and on the same terms as the mute above: the claim is per
        # connection and a fresh one defaults to displaying, so a parked
        # source that redialed would resume suppressing its owner's parked-gate
        # notification for the rest of the sidebar retention (independent
        # review round 4, F1b). Only the AWAY claim is re-sent -- `True` is the
        # owner's own default, so restating it would spend a dial-path round
        # trip to change nothing.
        if not self._viewer_displaying:
            try:
                # Bounded exactly like the mute re-assert: a wedged owner must
                # not hold the redial open over a routing signal. A lost
                # re-assert costs a notification, never correctness -- the
                # source's release still closes the socket and republishes.
                await asyncio.wait_for(client.viewer_watch(displaying=False), timeout=5.0)
            except Exception:  # noqa: BLE001 — a lost re-assert is a cost, not a defect
                logger.debug("viewer watch re-assert failed", exc_info=True)
        if self._surface == "desktop":
            from local_operator.session.runtime.types import DESKTOP_WATCH_LEASE_S

            # Reconnecting the proxy must not resurrect a renderer's expired
            # visibility/notification lease — and since round 3 it must not
            # resurrect an ATTACHMENT either: a recorded withdrawal, or a lease
            # that lapsed before this dial, replays the WITHDRAWAL OP, so a
            # fresh successor runtime starts and stays detached until a real
            # beat says otherwise. Only a recorded pair still inside its own
            # TTL is re-asserted as a lease. (An empty record — ``seen`` 0.0 —
            # reads as lapsed and takes the withdrawal arm; the op is a no-op
            # against a runtime that never held the memory.)
            # A brand-new cold facade that has never recorded a watch beat or
            # an explicit withdrawal dials a fresh socket that already starts
            # detached on the runtime; skip the serial no-op withdrawal RPC on
            # the first-frame attach critical path.
            fresh_cold_unwatched = self._desktop_seen == 0.0 and not self._desktop_withdrawn
            live = (
                self._desktop_seen > 0.0
                and time.monotonic() - self._desktop_seen < DESKTOP_WATCH_LEASE_S
            )
            try:
                if fresh_cold_unwatched:
                    pass
                elif self._desktop_withdrawn or not live:
                    await self.withdraw_desktop_watch(
                        timeout=None if deadline is None else max(0.0, deadline - time.monotonic())
                    )
                else:
                    await self.update_desktop_watch(
                        visible=live and self._desktop_visible,
                        can_notify=live and self._desktop_can_notify,
                        timeout=None if deadline is None else max(0.0, deadline - time.monotonic()),
                    )
            except BaseException:
                # Cancellation, which is NOT a lost hint: the dial is being
                # abandoned, so the half-open socket goes with it (same discipline
                # as the mute re-assert's caller and ``connect``'s own arm).
                client.close()
                self._client = None
                self._dispose_source_domain()
                raise
        return pending_sync

    async def _await_frontend(
        self,
        future: asyncio.Future[FrontendSync],
        *,
        timeout: float,
        preempt: asyncio.Event | None = None,
    ) -> FrontendSync:
        """Wait for the canonical sync on LIVENESS, with the clock as a backstop.

        The future is a PARAMETER, not ``self._frontend_future``. Re-reading the
        attribute across the await left the identity unpinned: a concurrent
        ``_discard_rejected_client`` nulls it (producing the sibling "owner did
        not start frontend synchronization" refusal for a dial that was fine)
        and a concurrent redial replaces it, so the caller could end up awaiting
        a DIFFERENT dial's future. ``_ensure_bound`` holds ``_bind_lock`` but
        ``_recover_runtime`` never takes it, so the two are ordered only by the
        ``_recovering`` flag — not by a lock. Threading the future through the
        call closes that seam by construction, which is why the ``None`` case
        below is an internal invariant rather than an owner fault.

        The wait itself follows ``AGENTS.md``'s "wait on the event, never on the
        clock". The socket IS the progress signal and it is already wired: a
        connection that dies fails the future through ``_dial``'s
        ``on_disconnected`` with the pump's own named reason, in milliseconds.
        So a live socket with no sync yet means the owner is working or the box
        is starved — both worth waiting for — while every real failure resolves
        long before ``timeout``. That leaves the clock doing only what
        ``AGENTS.md`` calls it: a backstop, not the assertion.

        ``timeout`` is a parameter because the two envelopes are genuinely
        different budgets and one constant cannot serve both: a foreground bind
        has a user waiting on a specific command (and its budget composes with
        the engage and welcome deadlines, see ``FRONTEND_SYNC_FOREGROUND_S``),
        while a background engage or recovery has nobody waiting and should
        outlast a busy authoritative loop rather than surrender to it.

        ``preempt`` is how the second half of that guarantee is kept. "Nobody
        waiting" is true when a background wait STARTS and can stop being true
        while it runs — the ordinary TUI boot, where the mount engage is in
        flight when the user's first prompt arrives. Passed the event, this
        wait stops promising the generous envelope the moment someone begins
        waiting on it and finishes inside ``_BACKGROUND_YIELD_BUDGET_S``
        instead. It is an EVENT rather than a polled flag for the same reason
        the sync itself is: the wakeup lands on the turn the arrival happens.

        Preemption shortens the deadline only; it never abandons the dial. The
        socket stays open and the future stays the same object, so a sync that
        lands inside the shortened window is still adopted normally, and one
        that does not fails through the identical backstop arm below.
        """
        # No `future is None` tripwire: the parameter is typed non-optional and
        # every one of the four call sites passes `_dial`'s own return, so the
        # check was dead code pyright already reported as unreachable (review
        # round 1, NIT-1). The seam it guarded — a caller reaching for
        # `self._frontend_future` instead — is closed by the signature.
        try:
            if preempt is None:
                sync = await asyncio.wait_for(asyncio.shield(future), timeout=timeout)
                # THE ONE PLACE A VIEWER LEARNS THE OWNER IS THERE. The stamp is
                # written here and nowhere else, because this is the only moment
                # in the viewer's life that is by construction an ANSWERED round
                # trip: the owner built this ``FrontendSync`` and sent it.
                #
                # Deliberately NOT in ``_finish_sync``, which has seven callers
                # and two of them are COLD paths (``:1646`` with
                # ``_can_go_cold = True`` and a ``cold-{session_id}`` epoch, and
                # ``:1719`` whose own comment reads "Nothing is queued behind an
                # owner that will never arrive"). A stamp written there would
                # hand a facade with no owner and no round trip a verification —
                # satisfying the letter of the not-stale rule while defeating it,
                # and it would pass review because the field would be present.
                self._note_wire_answer()
                return sync
            sync = await self._await_frontend_preemptible(future, timeout, preempt)
            self._note_wire_answer()
            return sync
        except TimeoutError as exc:
            # Do NOT believe the expiry yet. ``wait_for`` checks a wall clock,
            # so a viewer loop blocked past the deadline trips it even when the
            # frame is already sitting in the socket buffer — reproduced with a
            # deliberately fast owner (frame at 0.30 s, deadline 1.0 s, timeout
            # raised with ``future.done() is False``, done 0.05 s later). The
            # race is between the deadline and the SCHEDULER, not between the
            # deadline and the work, which is why raising the number fixes
            # nothing: it buys a slower wrong answer.
            #
            # Give the loop bounded turns to settle instead. Measured cost of
            # the resolution is 3 turns, deterministically (6/6 trials); the
            # ceiling is ~5x that. A turn count is the right instrument here
            # because it survives the CPU starvation a second count does not.
            for _ in range(FRONTEND_SYNC_SETTLE_TURNS):
                if future.done():
                    break
                await asyncio.sleep(0)
            if future.done():
                sync = future.result()
                self._note_wire_answer()  # answered, only later than the clock
                return sync
            # A remote welcome is historical evidence, not proof that its
            # forwarding path still answers. A silent, non-EOF pipe cannot
            # distinguish a wedged link from a busy runtime. Keep that failure
            # in the ordinary transport lane; local binds retain their existing
            # classification and a post-welcome runtime frame restores the
            # evidence needed for the typed busy answer. No probes or retries.
            if self.runtime_locality == "another-machine" and not bool(
                getattr(self._client, "received_after_welcome", False)
            ):
                from local_operator.mobile.attach_client import (
                    RemoteStreamUnresponsiveError,
                )

                raise RemoteStreamUnresponsiveError(_SYNC_UNRESPONSIVE_REASON) from exc
            raise RuntimeUnresponsiveError(_SYNC_UNRESPONSIVE_REASON) from exc

    async def _await_frontend_preemptible(
        self,
        future: asyncio.Future[FrontendSync],
        timeout: float,
        preempt: asyncio.Event,
    ) -> FrontendSync:
        """Wait for ``future``, shrinking the deadline if ``preempt`` fires.

        Raises ``TimeoutError`` exactly as ``asyncio.wait_for`` would, so the
        caller's settle loop and backstop arm treat both waits identically —
        the preemption changes WHEN the deadline lands, never what an expiry
        means.

        The deadline is recomputed rather than restarted: a preemption that
        arrives with less than ``_BACKGROUND_YIELD_BUDGET_S`` already left must
        not EXTEND the wait, which a naive ``min`` on the budget alone would
        do. ``min`` of the two absolute deadlines is what makes it monotonic.

        ``future`` is never cancelled here. ``asyncio.wait`` does not cancel
        what it is handed on timeout (verified), and the pump owns this future:
        a frame landing after the expiry still resolves it, and the caller's
        settle loop is what looks. Cancelling it would convert this into
        exactly the false timeout the settle loop exists to prevent.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        # The event is awaited through a task so it can be cancelled without
        # disturbing the Event itself, which outlives this wait and may be
        # consulted by a later bind.
        watcher: asyncio.Task[bool] | None = None
        if not preempt.is_set():
            watcher = asyncio.ensure_future(preempt.wait())
        try:
            while True:
                if preempt.is_set():
                    deadline = min(deadline, loop.time() + _BACKGROUND_YIELD_BUDGET_S)
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise TimeoutError
                waiters: set[Any] = {future}
                if watcher is not None and not watcher.done():
                    waiters.add(watcher)
                await asyncio.wait(waiters, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
                if future.done():
                    return future.result()
                # Either the shortened deadline expired or the preemption fired
                # and the loop re-enters to apply it. Both are decided at the
                # top rather than here, so there is one place that owns the
                # deadline.
                if watcher is not None and watcher.done():
                    watcher = None
                if not preempt.is_set() and loop.time() >= deadline:
                    raise TimeoutError
        finally:
            if watcher is not None and not watcher.done():
                watcher.cancel()

    def _set_history_resync_callback(self, callback: Callable[[], None] | None) -> None:
        """Register callback fired when skipped-replay reconnect needs a snapshot resync."""
        self._history_resync_callback = callback

    def _capture_local_journal_watermark(self) -> tuple[int | None, int] | None:
        """Archive-aware ``(inode_or_none, byte_offset)`` for bounded reconnect gaps."""
        from local_operator.session import compression as _compression
        from local_operator.session.transcript import TRANSCRIPT_FILENAME

        directory = self._config_dir / "sessions" / self._session_id
        try:
            observed = _compression.observe_transcript_source(directory, plain_only=False)
        except OSError:
            return None
        if observed is None:
            return (None, 0)
        name, st = observed
        if name != TRANSCRIPT_FILENAME:
            # Archive-only session: no plain byte offset can safely represent it.
            return None
        return (st.st_ino, st.st_size)

    def _seed_skipped_replay_durable_ids(self, frontend: FrontendSync) -> None:
        """Seed ``_durable_seed_ids`` from ``live_cursor`` and earlier committed turn ends."""
        cursor = str(frontend.live_cursor or "")
        if not cursor:
            return
        self._durable_seed_ids.add(cursor)
        # In a multi-step in-flight turn, ``live_events`` is ordered oldest to
        # newest; any ``message_end`` at or before ``live_cursor`` was already
        # durably committed to the journal and should not be re-emitted as raw
        # live prose (``DesktopSessionBridge`` delivers cold-snapshot gaps via
        # ``HistoryDeltaEvent`` using ``cut.painted_ids``, not ``_durable_seed_ids``).
        prior_end_ids: list[str] = []
        for raw_event in frontend.snapshot.live_events:
            if not isinstance(raw_event, Mapping) or raw_event.get("type") != "message_end":
                continue
            msg = raw_event.get("message")
            mid = str(msg.get("id") or "") if isinstance(msg, Mapping) else ""
            if not mid:
                continue
            prior_end_ids.append(mid)
            if mid == cursor:
                self._durable_seed_ids.update(prior_end_ids)
                break

    async def _recover_local_skipped_history(self, frontend: FrontendSync) -> None:
        """Reconnect gap recovery when ``_skip_local_history_replay`` is active.

        Never scans from BOF or calls ``_replay_durable_suffix`` over the full
        journal against an unseeded ``_message_events`` set (which would replay
        every historical row on socket drop, re-introducing QA Q2 #4012).
        Instead reads only the bounded same-inode suffix past the previous
        plain-journal watermark (<= 4 MiB) and signals ``_history_resync_callback``
        whenever the gap exceeds the cap or the journal boundary is invalidated.
        """
        from local_operator.session.transcript import read_appended_messages_since

        prev_wm = self._local_replay_watermark
        self._display_window_supported = False
        self._display_history = None
        self._loaded_history_generation = frontend.snapshot.history_generation
        self._display_revision += 1
        self._cold_painted_ids = None
        self._deferred_history = None
        self._history_hydrated = False
        self._audit_exhausted = True
        self._durable_seed_ids.clear()
        self._durable_seed_tool_ids.clear()
        self._entry_times = {}
        self._live_history.clear()
        self._history = []
        self._history_ids = set()
        self._live_message_phase = {}
        self._seed_skipped_replay_durable_ids(frontend)
        delta = (
            await open_io.offload(
                read_appended_messages_since,
                self._config_dir / "sessions" / self._session_id,
                expected_ino=prev_wm[0],
                offset=prev_wm[1],
                max_bytes=4 * 1024 * 1024,
            )
            if prev_wm is not None
            else None
        )
        if delta is not None:
            messages, new_ino, new_offset = delta
            self._local_replay_watermark = (new_ino, new_offset)
            if messages:
                self._replay_durable_suffix(messages)
        else:
            self._local_replay_watermark = await open_io.offload(
                self._capture_local_journal_watermark
            )
            resync = self._history_resync_callback
            if resync is not None:
                try:
                    resync()
                except Exception:  # noqa: BLE001 — callback isolation
                    logger.debug(
                        "history resync callback failed for %s", self._session_id, exc_info=True
                    )
        self._filter_known_messages()

    async def _load_frontend_history(self, frontend: FrontendSync) -> None:
        """Install the durable cut before live replay or command readiness."""
        if self._skip_local_history_replay and self._owner.placement.is_local:
            # Local desktop reads transcripts via bounded page readers
            # (``load_transcript_page`` / ``read_condensed_page``), never from
            # ``remote.history()``. Skipping both ``hydrate_deferred_history()``
            # and ``_load_history(frontend.live_cursor)`` removes two full
            # BOF ``transcript.jsonl`` replays on every bind / late-sync while
            # leaving ``_history_hydrated = False`` so any direct ``history()``
            # call still fails closed instead of reading an empty list.
            self._display_window_supported = False
            self._display_history = None
            self._loaded_history_generation = frontend.snapshot.history_generation
            self._display_revision += 1
            self._cold_painted_ids = None
            self._deferred_history = None
            self._history_hydrated = False
            self._audit_exhausted = True
            self._durable_seed_ids.clear()
            self._durable_seed_tool_ids.clear()
            self._entry_times = {}
            self._live_history.clear()
            self._history = []
            self._history_ids = set()
            self._live_message_phase = {}
            self._seed_skipped_replay_durable_ids(frontend)
            self._local_replay_watermark = await open_io.offload(
                self._capture_local_journal_watermark
            )
            self._filter_known_messages()
            return
        # A DEFERRED COLD FACADE IS HYDRATED BEFORE ITS FIRST BIND, and this is
        # the one method every bind funnels through (``connect``, ``_bind_to``,
        # ``_await_late_sync``, the degraded resync, ``_recover_runtime``). It
        # is also the only place that can see what the owner wrote between the
        # cold open and the bind (``_replay_cold_gap``), which it can only do
        # with the ids the hydration installs — so hydrating here is what makes
        # the cold-to-live transition identical to the eager one instead of a
        # second code path with its own gaps.
        await self.hydrate_deferred_history()
        window = frontend.display_history if self._display_window_requested else None
        self._display_window_supported = window is not None
        self._loaded_history_generation = (
            window.history_generation
            if window is not None
            else frontend.snapshot.history_generation
        )
        self._display_revision += 1
        previous = self._display_history
        cold_painted, self._cold_painted_ids = self._cold_painted_ids, None
        if window is None or window.status != "ok":
            # A REMOTE PLACEMENT REFUSES THE LEGACY FALLBACK (§3.4). The local
            # replay below reads ``sessions/<id>/transcript.jsonl`` — a file that,
            # for a session on another device, is either absent or a DIFFERENT
            # conversation's history wearing the same id. Painting either one is
            # the one local read that must not lie: history comes from the OWNER,
            # and only from the owner ("the wire, and only the wire" until the
            # D5-core amendment in ``docs/design/mesh-session-mobility.md`` §3.4,
            # which is about THIS file and not about the owner's relay-served
            # journal). Refused with the remedy named rather than
            # degrading, because the honest alternative is a session the viewer
            # cannot open until the peer is updated.
            #
            # THREE DIFFERENT VERDICTS ARRIVE IN THIS ONE BRANCH, and telling
            # them apart is the point of the split below. ``None`` is the genuine
            # OLD PEER: a runtime that predates the field serves no window at
            # all. ``full_required`` is a SIZE verdict from a runtime that is
            # already current — what the owner returns when one message group
            # exceeds the page budget (``history_window.DISPLAY_HISTORY_BYTES`` /
            # ``DISPLAY_HISTORY_MESSAGES``), and what both wire fallbacks
            # substitute when the attach push frame or the ``frontend_sync``
            # reply exceeds ``server._MAX_LINE_BYTES``. Reading that as "update
            # the peer" sent the operator to a remedy that cannot exist: the
            # peer is on the same build. Exact display replay still requires
            # the owning device, but a bounded journal peek is independent of
            # this display bind. ``reset`` is neither — a
            # cursor that stopped resolving — so it is answered by the re-sync
            # verdict in its own arm below, never by size and never by version.
            #
            # Nothing on the wire records WHY a page came back non-ok, so the
            # status is logged here: after the fact this line is the only way to
            # tell size from version, and it carries no history content.
            #
            # WARNING, not INFO, because the surface a mesh viewer runs on is the
            # DAEMON's, whose console logging defaults to WARNING
            # (``logger._get_log_level``, reached from ``server/app.py``) — an
            # INFO line would be filtered exactly where it is needed. Same
            # reasoning as ``server/utils/local_tokens.py``'s generation
            # warnings. ``total_message_count`` is deliberately NOT logged: the
            # owner's ``full_required`` return passes an envelope carrying no
            # count, so the DTO default 0 is what would ship for the very pages
            # this line explains (QA measured 0 against a 5-row transcript), and
            # a diagnostic that always reads zero is worse than an absent one.
            # ``has_more`` is real for the two wire fallbacks, which copy it off
            # the live page.
            if window is not None:
                logger.warning(
                    "display history page is %s (has_more=%s)",
                    window.status,
                    window.has_more,
                )
            if not self._owner.placement.is_local:
                # THREE ENVELOPES, THREE VERDICTS. A non-ok status is NOT a
                # synonym for "old peer": the owner answered, and it answered
                # this build (the DTO it just sent carries a field list only
                # this release emits). Each arm names the remedy its own cause
                # actually has, because a viewer on another device cannot paper
                # over either of them with a local replay.
                if window is not None and window.status == "full_required":
                    # The legacy envelope cannot distinguish page admission
                    # from the socket fallback. Name the possible bounds, not
                    # a made-up exact size, and give non-binding owner reads.
                    peek = shlex.join(
                        [
                            "lop",
                            "network",
                            "sessions",
                            "--peer",
                            self._owner.placement.home_device,
                            "--peek",
                            window.conversation_id,
                        ]
                    )
                    message = render_resolved(
                        _srp.display_too_large(
                            bytes=f"{DISPLAY_HISTORY_BYTES:,}",
                            messages=str(DISPLAY_HISTORY_MESSAGES),
                        )
                    )
                    # The subclass only names the verdict for a caller that
                    # can serve a bounded read instead (the pilot peek).
                    # i18n: ignore literal CLI commands appended to localized prose
                    raise DisplayHistoryTooLargeError(
                        f"{message}\n{peek} --head=20\n{peek} --digest"
                    )
                if window is not None and window.status == "reset":
                    # A CURSOR THAT STOPPED RESOLVING, not an old peer. The
                    # capture raced a compaction or a prune (``history_window``
                    # answers a dead ``through_id``, a moved generation, or an
                    # unresolvable anchor with this status), and the remedy its
                    # own callers use is a re-sync, not an update and not a
                    # smaller page. Nothing shrinks on retry, and nothing here is
                    # stale code — telling the user to update a peer on this
                    # build sends them after a version that does not exist.
                    #
                    # THE BINDS HAVE ALREADY RETRIED by the time anyone reads
                    # this: ``_ensure_bound`` runs ``_bind_to`` up to
                    # ``_BIND_RETRY_ATTEMPTS``, the ``frontend_sync`` RPC
                    # re-mints a fresh window on a bound facade, and the
                    # degraded resync re-arms with backoff. What ends HERE is the
                    # facade (``connect`` discards the rejected client), so the
                    # viewer's next attempt is the reopen — and a reopen
                    # re-captures from the generation that is live now.
                    raise ConnectionError(
                        "this conversation's history changed on the device that holds it; "
                        "reopen the conversation to reload it"
                    )
                raise ConnectionError(
                    "this peer's runtime is too old to serve history over the mesh; update it"
                )
            # Legacy owners and oversized prose keep the honest full replay.
            self._display_history = None
            self._history_hydrated = True
            self._audit_exhausted = True
            self._durable_seed_ids.clear()
            self._durable_seed_tool_ids.clear()
            await self._load_history(frontend.live_cursor, strict_cut=window is not None)
            if previous is not None:
                self._buffered_events.insert(
                    0, self._history_delta(list(self._history), reset=True)
                )
            elif cold_painted is not None:
                self._replay_cold_gap(cold_painted)
            return
        self._validate_display_window(window, frontend.epoch, frontend.live_cursor)
        rows = list(window.messages)
        _keep_inline_ui_overlay(rows, window.inline_ui)
        # THE OWNER'S ENTRY TIMES FOR THE ROWS IT JUST SHIPPED. Tracked beside
        # ``rows`` as the window and any older pages are prepended, so the map
        # covers exactly the loaded interval: a row the owner could not stamp is
        # absent, which :meth:`history_entry_times` turns into "unstated" rather
        # than a reader-clock guess.
        entry_times = dict(window.entry_times)
        from local_operator.harness.peer_cycle_display import merge_page_records

        peer_records = window.peer_cycle_display_records
        page = window
        reset = self._hydrated_once and (
            previous is None
            or previous.owner_epoch != window.owner_epoch
            or previous.history_generation != window.history_generation
        )
        if previous is not None and self._hydrated_once and not reset:
            # Reconnect must include ALL rows since the last durable frontier,
            # not just a recent tail. Appends preserve signed snapshot positions.
            while page.start > previous.total_message_count and page.before_token:
                page = await self._fetch_history_page(
                    page.before_token, frontend.epoch, frontend.live_cursor
                )
                if page.status != "ok":
                    raise ConnectionError("history changed during reconnect; retry attachment")
                rows[:0] = page.messages
                entry_times.update(page.entry_times)
                peer_records = merge_page_records(peer_records, page.peer_cycle_display_records)
            peer_records = merge_page_records(previous.peer_cycle_display_records, peer_records)
        self._display_history = window.model_copy(
            update={
                "messages": rows,
                "peer_cycle_display_records": peer_records,
                "start": page.start,
                "before_token": page.before_token,
                "has_more": page.has_more,
            }
        )
        self._history = rows
        self._entry_times = entry_times
        self._live_history.clear()
        self._history_hydrated = page.start == 0 and len(rows) == window.total_message_count
        # An owner too old to know about audit paging reports neither field, so
        # this stays True and the chain terminates exactly where it used to.
        self._audit_exhausted = not (page.audit_available or page.audit)
        self._history_ids = {m.id for m in rows}
        self._durable_seed_ids = set(window.durable_seed_ids)
        self._durable_seed_tool_ids = set(window.durable_seed_tool_ids)
        if reset:
            self._message_events.clear()
            self._buffered_events.insert(0, self._history_delta(rows, reset=True))
        elif self._hydrated_once and previous is not None:
            self._replay_durable_suffix(rows[max(0, previous.total_message_count - page.start) :])
        elif cold_painted is not None:
            self._replay_cold_gap(cold_painted)
        # Loaded rows suppress duplicate relay, but are not all painted: the
        # TUI mounts only its viewport and pages older rows later.
        self._live_message_phase.clear()
        if not self._hydrated_once:
            self._filter_known_messages()
        self._hydrated_once = True

    def _validate_display_window(
        self, window: DisplayHistoryWindow, epoch: str, cursor: str | None
    ) -> None:
        if (
            window.conversation_id != self.session_id
            or window.owner_epoch != epoch
            or window.through_id != cursor
        ):
            raise ConnectionError("display history does not match canonical sync")
        if window.start < 0:
            raise ConnectionError("invalid display history range")
        # The range check is a CONTEXT-coordinate check: it bounds a page
        # against ``total_message_count``, which is deliberately the size of
        # the model's replay. An audit page's ``start`` is a JOURNAL index and
        # its rows sit BELOW that replay entirely, so it exceeds the bound by
        # construction and this would reject every one of them. Audit pages are
        # bounded by their own phase instead: the owner mints their cursor from
        # its resident entry list and refuses one it cannot resolve.
        if not window.audit and window.start + len(window.messages) > window.total_message_count:
            raise ConnectionError("invalid display history range")

    async def _fetch_history_page(
        self, before: str, epoch: str, cursor: str | None, anchor: str = ""
    ) -> DisplayHistoryWindow:
        client = self._client
        if client is None:
            raise ConnectionError("history owner is disconnected")
        page = DisplayHistoryWindow.model_validate(await client.history_page(before, anchor))
        _keep_inline_ui_overlay(page.messages, page.inline_ui)
        if page.status != "reset":
            self._validate_display_window(page, epoch, cursor)
        return page

    async def history_page(self, before: str, *, anchor: str = "") -> DisplayHistoryWindow:
        """Read a signed page; reset is explicit and never silently mixed in."""
        window = self._display_history
        if window is None:
            raise RuntimeError("this session uses full-history replay")
        return await self._fetch_history_page(before, window.owner_epoch, window.through_id, anchor)

    def _unanswered_tail_call_ids(self) -> set[str]:
        """Calls in the CURRENT turn's latest group that have no result yet.

        Shared by the two "this row is not finished" questions below, which
        differ only in what makes the call unfinished — a gate parked in front
        of it, or the tool still executing. The scan is the one rule in
        :func:`session.protocol.unanswered_tail_call_ids`, shared with the
        local owner so both surfaces answer identically for the same tail.
        """
        return unanswered_tail_call_ids(self.display_history_window())

    def pending_display_tool_ids(self) -> set[str]:
        """Unanswered calls in the pending gate's current serialized user turn.

        A gate can precede tool_execution_start, so no invented start event is
        needed.
        """
        if self.pending_gate is None:
            return set()
        return self._unanswered_tail_call_ids()

    def executing_display_tool_ids(self) -> set[str]:
        """Unanswered calls of a turn that is STILL RUNNING right now.

        The gate's counterpart, and the reason it cannot answer for both. A
        long tool — ``wait(wait_ms=1800000)``, a background ``bash``, a
        ``task`` — parks the turn inside execution with NO gate open, so
        ``pending_display_tool_ids`` returns nothing for it while the call is
        very much alive.

        That matters because of where the row comes from. The viewer files
        each completed live row into ``_live_history`` (see
        :meth:`_remember_live`), and ``display_history_window`` hands those
        rows to the next prepared replay. So a viewer that was watching when
        the model issued the call — the ordinary case for a conversation
        sitting in the sidebar — replays an assistant message whose
        ``tool_calls`` have no answer, and ``replay_tool_call`` has exactly
        two outcomes for that: settled, or ``⊘ interrupted``. The call had not
        stopped; nobody had asked whether it was still going.

        Gated on :attr:`is_streaming` and on the LATEST group only, so the answer
        is "this turn, right now" and never "some turn once left a call
        dangling". A turn that has ended reports nothing here and its
        unanswered rows stay interrupted, which for a turn that really died
        mid-flight is the truth.
        """
        # Through the PROPERTY the docstring names, not the private attribute.
        # Same value today, and the rest of this file reads `_streaming`
        # directly — but this predicate's contract is the documented gate, so a
        # future `is_streaming` that stops being a bare passthrough must move
        # this answer with it rather than silently leaving it behind.
        if not self.is_streaming:
            return set()
        return self._unanswered_tail_call_ids()

    def live_tool_start_epochs(self) -> dict[str, float | None]:
        """The instant each in-flight call began, keyed by call id.

        Answered from the folded state this viewer already keeps, which is the
        same fold the local owner keeps over its own events — one rule, two
        transports — so a switch between a conversation this process owns and
        one it merely watches seeds the same anchor.

        The values arrive as ``ToolExecutionStartEvent.started_at_epoch`` on
        the wire (and in the attach seed's ``live_events``), which is why the
        producer stamps them rather than this side guessing: an attached
        viewer has no access to the executor's clock, and a value it invented
        from its own arrival would be the fabricated age the row's blank
        column exists to refuse. A start whose event carried no epoch is
        present with ``None`` — the call DID begin, the instant is just
        unknown — and a call absent from the map has not started at all;
        callers that paint a replayed row need the second fact, and callers
        that date one need the first.

        Empty rather than raising while the store is unsynchronized: a facade
        before its first sync has no live calls to date, and the reader probes
        this through ``getattr``. Through ``getattr`` for the store too — the
        protocol conformance suite builds both session shapes with ``__new__``,
        which is exactly what makes a member answering off ``self._frontend_store``
        raise there rather than report "nothing yet".
        """
        store = getattr(self, "_frontend_store", None)
        if store is None:
            return {}
        return store.live_tool_start_epochs()

    def activity_phase_clock(self) -> tuple[str, float | None]:
        """The working line's folded phase, and the instant that phase began.

        Folded from the same events this viewer already receives, so a band
        drawn here dates its ``thinking``/``responding``/``composing`` arm from
        the producer's phase edge rather than from the moment the viewer
        arrived — the half of the operator's report that a per-call stamp
        cannot answer, since a model call in flight is not a tool call.

        ``("", None)`` before the first sync: no phase matches, and the reader
        withholds the clock instead of counting from its own attach. Read
        through ``getattr`` for the reason the sibling accessor above states.
        """
        store = getattr(self, "_frontend_store", None)
        if store is None:
            return ("", None)
        return store.activity_phase_clock()

    @property
    def display_history_revision(self) -> int:
        return self._display_revision

    @property
    def display_history_current(self) -> bool:
        return not self._display_invalidated

    def _invalidate_display_history(self) -> None:
        if not self._display_window_supported:
            return
        self._display_invalidated = True
        self._display_revision += 1
        task = self._display_refresh_task
        if task is None or task.done():
            # Through the shared slot filler, NOT a private task with a
            # log-only callback. This path and the degrade path share
            # ``_display_refresh_task`` and ``_frontend_resync_pending``, so a
            # pass started here can swallow a degrade debt (review round 2, B2)
            # and must be able to retry it.
            self._start_display_refresh(prior_delay=0.0)

    def _resync_after_degraded_delta(self) -> None:
        """Force a canonical re-snapshot after the owner shed a delta's body.

        Deliberately NOT ``_invalidate_display_history``, even though it shares
        that method's task and lock. That one returns early unless
        ``_display_window_supported``, because it exists for DISPLAY history
        drift — and a degraded delta drops canonical FIELDS (roster, usage,
        gates), which every follower has whether or not it negotiated a windowed
        history. Gating this on that flag would leave legacy and full-replay
        viewers permanently stale on exactly the frame this fix is about.

        It reuses ``_refresh_display_history`` rather than adding a second
        recovery path so there is one place that captures a cut, buffers live
        deltas and installs them in order. That method re-snapshots the whole
        canonical state through ``frontend_sync``, which is a superset of what a
        shed body could have carried.

        DEGRADED FRAMES ARRIVING DURING A REFRESH FOLD INTO ONE FURTHER PASS.
        Two existing mechanisms provide that and are reused rather than
        duplicated: the task slot is only refilled when the previous refresh has
        finished, and ``_refresh_display_history`` loops on
        ``_display_invalidated`` under its lock. Deltas arriving during the
        refresh are buffered and replayed, and the refresh cut discards those
        the snapshot already covers.

        That bound is IN-FLIGHT COALESCING, not a rate limit, and the difference
        is worth stating because the docstring here used to overclaim it. Frames
        spaced further apart than one refresh takes each get their own sync:
        measured over a real socket, 20 oversized frames cost 1 sync back to
        back and 20 syncs at 50 ms apart. That is the correct behaviour rather
        than a gap — each of those frames shed state a completed snapshot did
        not cover, so skipping its sync would leave the follower stale, which is
        the bug this method exists for. What must never happen is one sync per
        frame while a refresh is ALREADY running, which is what the slot
        prevents. Cost is bounded by the refresh round trip (~2 s for the 20
        paced frames above) on a session already shedding 1.5 MB deltas.
        """
        self._frontend_resync_pending = True
        # NOT ``_display_revision += 1``. That counter is a TUI cache key
        # (``app.py`` drops cached sidebar presentations and raises
        # ``PreparationInvalidated`` on it), and its invariant is that both
        # terms move only on DURABLE CONTENT. Bumping it per degraded frame
        # invalidated ~20x per burst while only one history reload happened —
        # the RPCs coalesced but the invalidation did not, moving the refresh
        # storm one layer up instead of removing it. ``_load_frontend_history``
        # already bumps it once per actual reload, which is the event the
        # counter names.
        self._cancel_degraded_resync_retry()
        task = self._display_refresh_task
        if task is not None and not task.done():
            # A refresh is already running; it re-reads the flag above under its
            # lock and folds this frame into at most one further pass. Dropping
            # the timer just above is safe BECAUSE every filler of that slot now
            # carries the debt-aware callback: whoever owns the running pass
            # re-arms and reschedules if it fails. That was not true when only
            # this method's own task did, which is how the debt was orphaned
            # here (review round 2, B2).
            return
        self._start_display_refresh(prior_delay=0.0)

    def _cancel_degraded_resync_retry(self) -> None:
        """Drop a scheduled retry that a fresh attempt supersedes."""
        retry = self._degraded_resync_retry_task
        if retry is not None and not retry.done():
            retry.cancel()
        self._degraded_resync_retry_task = None

    def _start_display_refresh(self, *, prior_delay: float) -> None:
        """Fill the refresh SLOT — always with the debt-aware failure callback.

        THE RETRY BELONGS TO THE SLOT, NOT TO ONE CREATOR'S TASK (review round
        2, B2). The first version of this attached the retrying callback only to
        the task ``_resync_after_degraded_delta`` created, while
        ``_invalidate_display_history`` filled the SAME slot with a log-only
        one. A degraded frame arriving while that pass was in flight took the
        early return above and handed its debt to a task that re-armed nothing —
        the original defect, one route over, reachable in production from a
        ``history_generation`` move and from ``CompactionEndEvent``. Reproduced
        on that tree with a 1,528,060-byte delta: live socket, sequence 22/22 so
        the gap check agrees forever, follower title stuck at its pre-degrade
        value through 20 later healthy deltas, catalogue 0 rows against the
        owner's 5000, and ``ensure_display_current`` re-raising the stored error
        on every call. A cached task holding a FAILURE is not a cache, it is a
        latch.

        So every filler of ``_display_refresh_task`` goes through here, and the
        callback READS the debt flag rather than assuming who armed it: a pass
        started for display drift that happens to consume a degrade debt retries
        it, and a pass with no debt outstanding still only logs, exactly as the
        display-invalidation path always did.

        The failure path is the whole point. ``_frontend_resync_pending`` is
        cleared BEFORE the capture inside ``_refresh_display_history`` (so a
        frame racing the snapshot earns another pass), and that method restores
        what it consumed when it re-raises — so the flag read below is an honest
        statement of whether canonical fields are still owed. Without the retry,
        a single transient failure leaves the debt forgotten and the follower
        showing stale fields behind a gap check that agrees with the owner
        forever. Reproduced: one injected ``ConnectionError`` left a live socket
        at sequence 11/11 with the follower's title stuck at its pre-degrade
        value through ten subsequent healthy deltas.

        ``prior_delay`` is the backoff this attempt already waited out. It is
        bookkeeping for the NEXT delay only — the pass itself never sleeps, so
        ``_display_refresh_task`` never holds a sleeping task for
        ``ensure_display_current`` to block a navigating TUI on.
        """
        task = asyncio.create_task(self._refresh_display_history())
        self._display_refresh_task = task

        def finished(done: asyncio.Task[None]) -> None:
            if done.cancelled() or done.exception() is None:
                return
            error = done.exception()
            if not self._frontend_resync_pending:
                # Display drift alone. Keep the invalidation fence closed:
                # selection awaits this task and reports the failure instead of
                # painting stale rows. Nothing canonical is owed, so a retry
                # here would only add RPCs to a surface that already reports.
                logger.warning("canonical display refresh failed: %s", error)
                return
            client = self._client
            if self._disposed or client is None or not client.connected:
                # A reconnect re-syncs from scratch, so the debt dies with the
                # socket. Log rather than raise into the task's context.
                logger.warning("canonical re-sync after a degraded delta failed: %s", error)
                return
            # The socket is still up, so this follower is now the dangerous
            # case: connected and quietly wrong. Retry the outstanding debt.
            next_delay = (
                _DEGRADED_RESYNC_RETRY_INITIAL_S
                if prior_delay <= 0
                else min(prior_delay * _DEGRADED_RESYNC_RETRY_FACTOR, _DEGRADED_RESYNC_RETRY_CAP_S)
            )
            logger.warning(
                "canonical re-sync after a degraded delta failed: %s; retrying in %.1fs",
                error,
                next_delay,
            )
            # AT MOST ONE TIMER, always. Now that display invalidation fills the
            # slot too, a pass can start and fail while an older backoff is
            # still sleeping — and that path never cancelled it the way
            # ``_resync_after_degraded_delta`` does. Two live timers would each
            # clear the single handle and fire their own pass, which is the
            # double-attempt the round-1 measurements (peak 1 concurrent retry)
            # rule out.
            self._cancel_degraded_resync_retry()
            self._degraded_resync_retry_task = asyncio.create_task(
                self._retry_degraded_resync(next_delay)
            )

        task.add_done_callback(finished)

    async def _retry_degraded_resync(self, delay: float) -> None:
        """Wait out the backoff, then re-enter the pass if the debt still stands.

        Separate task from the refresh itself so ``_display_refresh_task`` is not
        left holding a sleeping task: ``ensure_display_current`` awaits that slot,
        and a navigating TUI must not block on a backoff timer.
        """
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        # Only clear the handle if it is still OURS. A newer timer may have
        # replaced it while this one slept, and blanking that registration would
        # hide a live task from ``dispose``.
        if self._degraded_resync_retry_task is asyncio.current_task():
            self._degraded_resync_retry_task = None
        if self._disposed or not self._frontend_resync_pending:
            return
        client = self._client
        if client is None or not client.connected:
            return
        task = self._display_refresh_task
        if task is not None and not task.done():
            # A pass is running already and re-reads the flag under its lock —
            # and, if it fails, re-arms and reschedules through the same
            # ``finished`` callback this one was started with, because the slot
            # owns that callback rather than the caller. Yielding here without
            # that guarantee is what dropped a quiescent follower's debt (QA
            # round 2, Q3).
            return
        self._start_display_refresh(prior_delay=delay)

    async def ensure_display_current(self) -> None:
        task = self._display_refresh_task
        if task is not None:
            await asyncio.shield(task)
        if self._display_invalidated:
            await self._refresh_display_history()

    async def _refresh_display_history(self) -> None:
        """Capture a fresh canonical cut on the existing authenticated stream.

        Redialling here abandons pending RPCs (including the compact operation
        whose success triggered this refresh) or leaks their old connection.
        A read-only sync uses the same atomic owner capture and buffers live
        deltas until its exact cursor/gates/history are installed instead.
        """
        async with self._display_refresh_lock:
            self._display_invalidated = True
            while self._display_invalidated or self._frontend_resync_pending:
                client = self._client
                if client is None or not client.connected:
                    raise ConnectionError("history owner is unavailable")
                self._ready_for_events = False
                self._runtime_ready.clear()
                # Frames accepted before this capture started finish their
                # apply and delivery first; everything after is buffered raw.
                self._flush_frontend_applies()
                self._pending_frontend_updates = []
                # Cleared BEFORE the capture, so a degraded delta that lands
                # while this pass is in flight (buffered here, replayed by
                # ``_install_frontend``) re-arms the flag and earns another
                # pass. Clearing it after would swallow exactly the frame that
                # raced the snapshot it is not covered by.
                #
                # Remembered because clearing it makes THIS pass the only holder
                # of the debt: a failure below must hand it back rather than
                # consume it, whichever caller filled the slot. That is what
                # makes the flag an honest debt marker for the done-callback in
                # ``_start_display_refresh`` to read.
                owed_canonical_resync = self._frontend_resync_pending
                self._frontend_resync_pending = False
                try:
                    frontend = FrontendSync.model_validate(await client.frontend_sync())
                    if (
                        self._client is not client
                        or self._disposed
                        or frontend.snapshot.session_id != self._session_id
                        or frontend.epoch != self.epoch
                    ):
                        raise ConnectionError("history binding changed during refresh")
                    self._frontend_refresh_cut = (frontend.epoch, frontend.sequence)
                    # A WIRE ANSWER on the refresh path: this ``frontend`` was
                    # just received from the owner, and it is the third surfacing
                    # site the not-stale contract has to cover. It does NOT pass
                    # through ``_await_frontend`` — the state arrives here and is
                    # installed directly — so stamping only on the await paths
                    # left a healthy, refreshing owner with no evidence and made
                    # its frames read cold. Stamped BEFORE the install, because
                    # what a later failure invalidates is the installed state,
                    # not the fact that the owner answered.
                    self._note_wire_answer()
                    state = frontend.snapshot
                    continuous = self._surface == "desktop" and self._frontend_store is not None
                    if continuous and self._frontend_store is not None:
                        # This is a read on the SAME socket. Its event lane never
                        # stopped: an update buffered during the RPC may also
                        # be in that RPC's snapshot. Keep the lane's own cut
                        # and replay its suffix once, not both representations.
                        state = self._frontend_store.continue_live_message(state)
                    self._install_frontend(state, publish=True)
                    await self._load_frontend_history(frontend)
                    self._display_invalidated = (
                        self._read_state_field("history_generation")
                        != self._loaded_history_generation
                    )
                    # A degraded delta replayed during this pass carries a
                    # sequence the snapshot did not cover, so its fields are
                    # still missing. Folded into ONE further pass rather than
                    # spawning a second task — this is the burst bound.
                    if self._frontend_resync_pending:
                        self._display_invalidated = True
                    self._finish_sync(continuous=continuous)
                except BaseException:
                    # Hand the consumed debt back. ORed rather than assigned: a
                    # degraded frame that landed during the capture has already
                    # set the flag for a debt this pass did not cover, and
                    # overwriting it with this pass's older value would drop the
                    # newer one.
                    self._frontend_resync_pending = (
                        self._frontend_resync_pending or owed_canonical_resync
                    )
                    # The transport remains usable even when this read fails.
                    # Preserve its ordered updates and surface the history error
                    # to navigation, without cancelling source work or its gates.
                    pending, self._pending_frontend_updates = self._pending_frontend_updates, None
                    for frame in pending or ():
                        self._on_frontend_update(frame)
                    # Synchronous, as the inline apply was: a degraded frame in
                    # this suffix must register its debt while this (failing)
                    # pass still occupies the refresh slot so the retry belongs
                    # to the slot, and folds follow in the same order.
                    self._flush_frontend_applies()
                    self._fold_pending_desktop_messages()
                    self._flush_frontend_applies()
                    self._ready_for_events = True
                    self._drain_buffered_events()
                    raise
                finally:
                    self._runtime_ready.set()

    @property
    def history_before_token(self) -> str | None:
        window = self._display_history
        if window is None:
            return None
        # Two independent exhaustion facts, and they must NOT be folded into
        # one flag. ``_history_hydrated`` means "the model's replay is fully
        # loaded" and is what ``history()`` and ``materialize_history()`` gate
        # on; ``_audit_exhausted`` means "the pre-compaction rows behind that
        # replay are loaded too". Reusing the first for both would either let
        # the retitle sampler drain 17,000 audit rows or stop the reader at the
        # compaction cut, which is the defect this feature exists to fix.
        if self._history_hydrated and self._audit_exhausted:
            return None
        return window.before_token

    @property
    def history_is_audit(self) -> bool:
        """Whether the rows still above the reader are PRE-COMPACTION history.

        Read by the head notice to choose its vocabulary. False on an owner
        that cannot page audit rows, so an older owner keeps the copy it always
        had rather than promising history it cannot serve.
        """
        window = self._display_history
        if window is None:
            return False
        return bool(window.audit or window.audit_available)

    async def load_older_display_page(self) -> list[Any]:
        window = self._display_history
        if window is None or not self.history_before_token:
            return []
        page = await self.history_page(self.history_before_token)
        if self._display_history is not window:
            raise RuntimeError("history changed while paging; retry")
        if page.status == "reset":
            await self._refresh_display_history()
            return []
        if page.status == "full_required":
            old_ids = set(self._history_ids)
            rows = [m for m in await self.materialize_history() if m.id not in old_ids]
            # ``materialize_history`` deliberately stops at the end of the
            # context phase, so the audit cursor the owner returned alongside
            # the escalation is the only way back into the older rows. Keep it.
            if page.before_token:
                self._adopt_audit_cursor(page.before_token)
            return rows
        if not page.audit and page.start + len(page.messages) != window.start:
            # Context-phase contiguity only. An audit page's ``start`` is a
            # JOURNAL index while the loaded window's is a position in the
            # context replay, so comparing them is a category error that fires
            # on the very first audit page and surfaces to the reader as a
            # failed fetch instead of history.
            raise ConnectionError("history page is not contiguous with the loaded window")
        self._history[:0] = page.messages
        # The older page carries the join for ITS OWN rows; the map tracks the
        # loaded interval the same way ``_history`` does.
        self._entry_times.update(page.entry_times)
        self._history_ids.update(m.id for m in page.messages)
        from local_operator.harness.peer_cycle_display import merge_page_records

        self._display_history = window.model_copy(
            update={
                # An audit page must not move the window's context coordinate:
                # ``start`` is read against ``total_message_count``, which stays
                # context-scoped. It is already 0 by the time audit begins.
                "start": window.start if page.audit else page.start,
                "before_token": page.before_token,
                "has_more": page.has_more,
                "messages": list(self._history),
                "peer_cycle_display_records": merge_page_records(
                    window.peer_cycle_display_records, page.peer_cycle_display_records
                ),
                "audit": page.audit,
                "audit_available": page.audit_available,
            }
        )
        if page.audit:
            self._audit_exhausted = not page.before_token
        else:
            self._history_hydrated = page.start == 0
            # Context drained with audit rows behind it: the chain continues.
            self._audit_exhausted = not (page.start == 0 and page.before_token)
        return list(page.messages)

    def _adopt_audit_cursor(self, token: str) -> None:
        """Keep paging alive at the audit cursor after a full-replay escalation.

        ``full_required`` hands the reader the model's whole history and would
        otherwise end the chain there, stranding every pre-compaction row on a
        session whose oversized group triggered the escalation — the sessions
        most likely to have one.
        """
        window = self._display_history
        if window is None:
            return
        self._display_history = window.model_copy(
            update={"before_token": token, "has_more": True, "audit_available": True}
        )
        self._audit_exhausted = False

    async def ensure_display_anchor(self, anchor: str) -> bool:
        window = self._display_history
        if window is None or not window.snapshot_token or not anchor:
            return True
        page = await self.history_page(window.snapshot_token, anchor=anchor)
        if page.status == "reset":
            await self._refresh_display_history()
            fresh = self._display_history
            if fresh is None or not fresh.snapshot_token:
                return False
            page = await self.history_page(fresh.snapshot_token, anchor=anchor)
            if page.status == "reset":
                return False
        if page.status == "full_required":
            await self.materialize_history()
            return True
        # Keep a contiguous loaded interval: the existing renderer pages both
        # ways inside it and must never mistake a disjoint anchor/tail for a
        # complete trajectory. The signed seek determines the exact frontier.
        while self._display_history is not None and self._display_history.start > page.start:
            await self.load_older_display_page()
        return True

    async def materialize_history(self) -> list[Any]:
        """Explicit full replay, off the click path, at the captured sync cut.

        Produces the MODEL's history and stops at the end of the context phase.
        It must never walk into the audit phase: its consumers are
        ``history()`` and the conversation-retitle sampler, and draining audit
        here would hand the retitle model every row of a 17,000-row journal on
        an ordinary message submit. Audit rows are reached only by the reader's
        own backward scroll, one bounded page at a time.
        """
        # A DEFERRED facade hydrates rather than refusing: this is the model
        # consumer's explicit "I need the messages", which is exactly what the
        # deferral withholds. Hydration is the cheaper answer to the same
        # question (a replay of this journal at the captured cut) and leaves the
        # facade on the ordinary hydrated path below.
        await self.hydrate_deferred_history()
        if self._history_hydrated:
            return self.history()
        window = self._display_history
        if window is None:
            if self._skip_local_history_replay and self._owner.placement.is_local:
                await self._load_history(None)
                self._history_hydrated = True
                return self.history()
            raise RuntimeError("no canonical display history is installed")
        rows: list[Any] = []
        entry_times: dict[str, float] = {}
        token = window.snapshot_token
        while token:
            page = await self.history_page(token)
            if page.status == "reset":
                raise RuntimeError("history changed while materializing; reconnect")
            if page.status == "full_required":
                # A REMOTE PLACEMENT CANNOT REPLAY LOCALLY — the §3.4 rule, one
                # arm over (agent review round 1, MAJOR-1; reproduced by a stub
                # probe and, with every element shipped, on the real wire by
                # QA's pilot). The escalation tells the reader to rebuild the
                # model's history from THIS device's transcript, which for a
                # session on another device is the one read §3.4 refuses: the
                # local directory is absent — or a DIFFERENT conversation's
                # history wearing the same id. Running it anyway left the bare
                # ``sessions/<id>/created_at.json`` corpse (the class this PR
                # exists to eliminate) and then failed the page fetch with
                # ``ValueError: history cursor is no longer retained`` from the
                # replay over bytes that never held the cursor.
                #
                # A RuntimeError rather than ``ConnectionError`` on purpose:
                # the transport is healthy, no retry can change the owner's
                # frame budget, and the TUI's paging classifier reads every
                # ``ConnectionError`` as "reconnecting" — a promise nothing
                # here can keep. The refusal comes BEFORE the construction, so
                # a reader on a device that owns nothing leaves no trace here.
                if self.runtime_locality == "another-machine":
                    raise RuntimeError(
                        "older history for this conversation is too large to serve over "
                        "the mesh, and this device holds no copy to replay; open the "
                        "conversation on the device that holds it"
                    )

                def replay() -> list[Any]:
                    # ``Transcript``'s own store is the env default
                    # (``AttachmentStore()`` == ``config_dir()/attachments``).
                    # That is the same root ``store_for_transcript_dir``
                    # derives for this session in every shipped caller — the
                    # session's config dir comes from ``config_dir()`` (see the
                    # AttachedSession construction sites) — so read root ==
                    # write root here today. Left as the env default
                    # deliberately: it is the write path's own expression, and
                    # the construction sites, not this call, are what keep the
                    # two equal.
                    transcript = Transcript(self._config_dir / "sessions" / self._session_id)
                    return (
                        transcript.build_llm_history(through_id=window.through_id)
                        if window.through_id
                        else []
                    )

                rows = await asyncio.to_thread(replay)
                break
            rows[:0] = page.messages
            entry_times.update(page.entry_times)
            # The context phase ends here; the audit cursor is left for the
            # reader (see this method's docstring).
            token = None if page.audit_available or page.audit else page.before_token
        if self._display_history is not window:
            raise RuntimeError("history changed while materializing; retry")
        self._history = rows
        # A local-replay escalation (above) ships no join, so the map is empty
        # in that case and every row reads "unstated" — honest, not a guess. The
        # ordinary path accumulated each page's join in the loop above.
        self._entry_times = entry_times
        self._history_ids = {m.id for m in rows}
        self._history_hydrated = True
        return self.display_history_window()

    async def _load_history(
        self,
        live_cursor: str | None = None,
        *,
        drop_history_duplicates: bool = True,
        want_checkpoint: bool = False,
        strict_cut: bool = False,
    ) -> None:
        """Read durable history exactly up to the sync's advertised boundary.

        ``live_cursor`` is the owner's ``history_cursor``: the id of the newest
        transcript entry that was durable when the sync snapshot was taken. The
        atomic sync boundary means durable rows <= cursor are already captured
        in the snapshot's history, and events > cursor arrive as the live
        suffix. Filtering the durable read to <= cursor (rather than reading
        the whole transcript) is what makes the boundary EXACT: a message that
        became durable between snapshot and this read is NOT double-loaded,
        because its live event is what paints it.

        BOTH the transcript construction and the history build are threaded
        (#300): ``Transcript.__init__`` eagerly reads and parses the whole
        file, so a long session's replay is file I/O plus JSON parsing from
        end to end, with nothing the loop needs until the result is bound.
        """
        history = await self._read_transcript(
            want_checkpoint=want_checkpoint, through_id=live_cursor, strict_cut=strict_cut
        )
        self._bind_history(history, live_cursor, drop_history_duplicates=drop_history_duplicates)

    async def _read_transcript(
        self,
        *,
        want_checkpoint: bool = False,
        through_id: str | None = None,
        strict_cut: bool = False,
    ) -> list[Any]:
        """Replay the durable transcript off-loop, once per sync, and once per FILE VERSION.

        The single threaded read shared by initial connect AND reconnect:
        review round 3 (MAJOR-2) found the reconnect path re-running this
        exact parse synchronously on the event loop — a 60 MB transcript
        blocked it for ~90 ms, past the 50 ms no-stall bar #300 established
        for the connect path. Both callers now consume ONE threaded result
        (gap projection and ``_history`` reconciliation), so the file is
        parsed once per sync and never on the loop.

        AND ONCE PER FILE VERSION, not once per sync. A session with no
        checkpoint leaves the suffix reader with no boundary to stop at, so it
        scans to BOF — 204 ms on a 35.5 MB journal — and the CACHE is what that
        cost is owed once rather than three times: the desktop's cold facade is
        built, used and detached, so the snapshot, ``/history`` and the SSE
        frame each used to pay it again (212/261/207/201 ms measured, per
        request, for as long as a client kept asking). The result for a given
        ``(file version, cut, wanted types)`` is a pure function of the bytes,
        so it is stored under exactly those terms
        (:mod:`local_operator.session.replay_cache`) and a second caller for the
        same terms is answered from memory. A hit still installs the per-facade
        cold fields below, so nothing about the cold open's behaviour depends on
        whether the parse was shared.

        ``want_checkpoint`` is the COLD path's opt-in to also extracting the
        durable frontend checkpoint from this same parse
        (``_restore_cold_details``), and it is opt-in rather than
        unconditional for a memory reason: the parsed ``Transcript`` pins
        every entry, measured at 1.23x file size (~127 MB on the reference
        session). Stashing it on the instance for every caller leaked that for
        the life of a WARM attach, which neither needs it nor ever cleared it
        (review round 1, C2). The checkpoint is a small dict, so extracting it
        INSIDE the worker lets the transcript die with the thread — nothing
        long-lived holds a reference on any path.
        """

        directory = self._config_dir / "sessions" / self._session_id
        # The identity of the file this read is FOR, taken before any parse.
        # ``None`` (an absent journal) leaves the read uncached, which is what
        # the empty-history contract needs: nothing is served from a key that
        # cannot name what was read.
        key = replay_key(
            directory,
            through_id=through_id,
            strict_cut=strict_cut,
            checkpoint_types=(FRONTEND_CHECKPOINT_CUSTOM_TYPE,) if want_checkpoint else (),
            opportunistic_types=(SESSION_SPEND_CUSTOM_TYPE,) if want_checkpoint else (),
        )
        replay = cached_replay(key) if key is not None else None
        if replay is None:
            replay = await load_cold_replay(
                key,
                lambda: open_io.offload(
                    self._cold_replay,
                    key=key,
                    want_checkpoint=want_checkpoint,
                    through_id=through_id,
                    strict_cut=strict_cut,
                ),
            )
        if want_checkpoint:
            self._install_cold_record(replay)
        # A LIST over the shared messages, never the tuple: the facade PREPENDS
        # older pages to ``self._history`` in place, and a shared list would
        # leak one viewer's scrollback into the next.
        return list(replay.messages)

    def _install_cold_record(self, record: ColdMetadata | ColdReplay) -> None:
        # Hydration can read a newer journal than the open and replaces the
        # diagnostics ledger even though it does not rerun frontend restore.
        # Validate every install, without filtering the shared replay itself.
        cut = self._cold_boundary
        spend = record.checkpoints.get(SESSION_SPEND_CUSTOM_TYPE)
        self._cold_spend = spend if owns_total(spend, self._session_id, cut) else None
        self._cold_checkpoint = record.checkpoint
        self._cold_order = dict(record.order)
        self._cold_seed_usage = record.seed_usage
        self._cold_seed_inherited = cut is not None and not cut.owns(
            record.seed_ts, record.seed_writer
        )

    def _cold_replay(
        self,
        *,
        key: "ReplayKey | None",
        want_checkpoint: bool,
        through_id: str | None,
        strict_cut: bool,
    ) -> "ColdReplay":
        """One cold parse of THIS session's journal, off the loop.

        A THIN DELEGATION, and the shape is the point: the read itself lives in
        ``replay_cache.build_cold_replay`` because the startup preheat's
        materialization reaches the SAME code, so the cached and uncached paths
        cannot drift and "the cached bytes are exactly what this returns" is a
        property of one function rather than a promise kept in step across two
        files. WORKER-THREAD ONLY (the caller wraps it in ``asyncio.to_thread``).
        """
        return build_cold_replay(
            self._config_dir / "sessions" / self._session_id,
            key=key,
            want_checkpoint=want_checkpoint,
            through_id=through_id,
            strict_cut=strict_cut,
            # The durable record for the NEXT process's cold open, written behind
            # this parse (``cold_metadata``). ``build_cold_replay`` ignores it for
            # every request shape but the cold open's, so this is one argument
            # and no branch: a caller that never wants a record still passes the
            # path and gets today's read.
            metadata_path=safe_metadata_path(self._config_dir, self._session_id),
        )

    async def _deferred_cold_details(self) -> "_DeferredHistory | None":
        """The durable record's four state values plus a deferral token, or ``None``.

        A HIT restores the four values ``_read_transcript`` would install. On
        a MISS, bounded tail evidence may prove those same values without a
        message replay and file a fresh record for the next open. Neither path
        treats a partial message list as hydrated history.

        ``None`` means neither the record nor bounded tail evidence was safe:
        the caller keeps today's exact eager read. Missing facts, a damaged
        tail, an archive or a journal that moved while reading are not errors;
        they are reasons to use the correct slow answer.

        THREADED because a record is not always tiny: on real journals the
        checkpoint dict measured 0.3-1.4 MB, so parsing one is real work and it
        does not belong on the loop that is about to paint a frame.
        """
        directory = self._config_dir / "sessions" / self._session_id
        # The witness must be the SAME request shape the eager cold open makes,
        # or a record could never match a hit: same cut (``None``), same strict
        # flag, same two wanted custom types.
        witness = replay_key(
            directory,
            through_id=None,
            strict_cut=False,
            checkpoint_types=(FRONTEND_CHECKPOINT_CUSTOM_TYPE,),
            opportunistic_types=(SESSION_SPEND_CUSTOM_TYPE,),
        )
        path = safe_metadata_path(self._config_dir, self._session_id)
        trace = getattr(self, "_cold_open_trace", None)
        if witness is None or path is None:
            return None
        # ONE handoff for the record lookup and the bounded tail proof that follows
        # a miss (see ``_cold_record_or_tail_proof``): they read the same metadata
        # path for the same journal witness, and the second submit→resume hop was
        # queue wait under load, not work.
        stats: dict[str, Any] | None = {} if trace is not None else None
        boundary_dir: Path | None = getattr(self, "_cold_boundary_pending_dir", None)
        boundary_out: list[SpendBoundary | None] | None = [] if boundary_dir is not None else None
        if boundary_dir is not None and boundary_out is not None:
            record, hit = await open_io.offload(
                _cold_record_or_tail_proof,
                witness,
                path,
                stats,
                boundary_dir=boundary_dir,
                boundary_out=boundary_out,
            )
            if boundary_out:
                self._cold_boundary = boundary_out[0]
                self._cold_boundary_resolved = True
        else:
            record, hit = await open_io.offload(_cold_record_or_tail_proof, witness, path, stats)
        if trace is not None:
            trace.fields["metadata_record"] = "hit" if hit else "miss"
            if stats:
                trace.fields.update(stats)
        if record is None:
            return None
        self._install_cold_record(record)
        return _DeferredHistory(witness, record.selection)

    async def hydrate_deferred_history(self) -> None:
        """Load the message list a deferred cold open left unread. Idempotent.

        THE ONE EXPLICIT ENTRY, and the reason the deferred state is safe: every
        synchronous accessor that needs messages raises instead of answering
        from a list nobody filled, so the only way to obtain one is to ask for
        it here. A no-op on a facade that was never deferred and on one already
        hydrated.

        SINGLEFLIGHT PER FACADE. Two callers — a snapshot racing the bind behind
        it — share ONE read: the task lives on the deferral and is shielded, so
        neither caller's cancellation cancels the read the other is waiting on,
        and the replay cache underneath shares the same read with any other
        facade of this journal version.

        Nothing may observe a partially populated history: ``_bind_history``
        installs the list, the id set and the dedupe sets in one pass, and the
        deferral is dropped only after it has, so a reader sees either the
        deferred state (and raises) or a complete history.
        """
        deferred = self._deferred_history
        if deferred is None:
            return
        if deferred.task is None:
            deferred.task = asyncio.create_task(self._hydrate_deferred(deferred))
        await asyncio.shield(deferred.task)

    async def _hydrate_deferred(self, deferred: _DeferredHistory) -> None:
        """The read behind :meth:`hydrate_deferred_history`, owned by the facade."""
        # ``want_checkpoint=True`` so this is the SAME request shape the eager
        # cold open makes: identical type tuples mean this read shares the replay
        # cache and its in-flight singleflight with any concurrent eager read of
        # this journal, instead of paying a second parse beside it.
        #
        # ``through_id=None`` IS the captured cut, not a missing one. The eager
        # cold open reads with ``through_id=None`` too — "everything durable up
        # to now" — so deferral moves the MOMENT of the read, never its cut: a
        # row appended while the facade sat deferred is in this list, exactly as
        # it would have been had the read happened at open time. That is safe on
        # every reader, and both reasons are pinned by
        # ``test_hydration_reads_the_journal_as_of_the_hydration_not_the_open``:
        # the list equals what an EAGER facade reads at the same instant, and
        # ``_cold_painted_ids`` below is derived from this list, so the
        # cold-to-live gap replay measures against what was actually installed.
        # The deferral's ``witness`` is cache-validation evidence for the record,
        # never a fence on this read.
        history = await self._read_transcript(want_checkpoint=True, through_id=None)
        if self._deferred_history is not deferred:
            # A seed, a close or a second open invalidated this hydration while
            # it was reading. Installing now would write a message list over
            # state that is no longer deferred — the half-hydrated session the
            # deferral exists to make impossible.
            return
        self._bind_history(history, None, drop_history_duplicates=True)
        # The pre-bind paint set, exactly as the eager ``cold`` sets it. It is
        # what the first owner sync measures its own gap against
        # (``_replay_cold_gap``), so establishing it here is what keeps the
        # cold-to-live transition duplicate-free.
        self._cold_painted_ids = set(self._history_ids)
        self._history_hydrated = True
        self._deferred_history = None
        # Dropped for the reason ``cold`` drops it once the restore has consumed
        # it: the checkpoint dict is ~1.3 MB on the largest real journals and
        # nothing after the restore reads it.
        self._cold_checkpoint = None

    def _require_not_deferred(self) -> None:
        """Refuse a history read while this facade's message list is DEFERRED.

        THE ONLY REFUSAL THIS CHANGE ADDS, and it is scoped to the state the
        change creates. ``_history_hydrated`` is a pre-existing axis with its own
        meaning — a windowed follower paints ``display_history_window()`` while
        the MODEL's full history is not materialized, and nothing but
        :meth:`history` ever gated on it. Conflating the two made every windowed
        read raise, so they stay separate: this one answers "was a list
        deferred", that one answers "is the full context materialized".
        """
        if self._deferred_history is not None:
            raise RuntimeError(
                "durable history is deferred on this cold facade; "
                "await hydrate_deferred_history()"
            )

    def _require_history(self) -> None:
        """``history()``'s own gate: not deferred, and hydrated."""
        self._require_not_deferred()
        if not self._history_hydrated:
            raise RuntimeError(
                "display-window history is not hydrated; await materialize_history()"
            )

    def _bind_history(
        self,
        history: list[Any],
        live_cursor: str | None,
        *,
        drop_history_duplicates: bool,
    ) -> None:
        """Adopt canonical replay already selected at the journal cut.

        Filtering materialized IDs here used to lose synthetic compaction
        markers and could apply prunes newer than the cut. The parser now
        selects journal entries before running the shared replay semantics.
        """
        self._history = history
        # A source that is not the owner's display window carries NO shipped
        # join (a legacy full replay, a transcript bind), so any entry times from
        # a previous window are dropped with the rows they described.
        self._entry_times = {}
        self._live_history.clear()
        self._history_ids = {
            str(message.id) for message in self._history if getattr(message, "id", None)
        }
        # Frames that arrived during the threaded replay were deduped against
        # a still-empty id set and buffered (#300 F2). The replay answer is now
        # authoritative: re-filter before anything drains, so a message that
        # landed durably mid-replay is not painted twice (once from history,
        # once from the buffered relay frame). INITIAL connect only: the app
        # renders the loaded history there, so a buffered frame for a durable
        # row is a duplicate. On RECONNECT nothing re-renders history — the
        # buffered gap-replay events (U6) and any live frame that settled
        # mid-reload are the ONLY paint those rows get, so dropping them here
        # would reproduce the invisible-recovery bug the gap replay closes.
        if drop_history_duplicates:
            self._filter_known_messages()
        # Anything durable is by definition already accounted for; seed the
        # painted-id filter from it so the live seed cannot repaint those rows.
        self._message_events |= self._history_ids
        # A reconnect loads fresh durable rows and reseeds the in-flight suffix
        # from the snapshot, so the per-id lifecycle rank is rebuilt with the
        # paint stream. Ids that ended stay in ``_message_events`` regardless;
        # clearing the rank here only affects messages whose lifecycle is still
        # open and will be re-seeded by ``_finish_sync``.
        self._live_message_phase = {}

    def _finish_sync(self, *, continuous: bool = False) -> None:
        """Install the canonical in-flight seed before post-sync events.

        The seed shares the snapshot boundary with every other frontend field,
        so there is no second live-turn reducer whose cursor can race state.
        Each seeded event is filtered against the durable/painted id sets — a
        turn that became durable between snapshot and history load is dropped
        here rather than painted twice.
        """
        seeded = []
        # The seed loop runs on EVERY path, including a same-live-turn rebind:
        # ``live_events`` is the turn AS IT IS NOW, so it carries whatever the
        # runtime produced while the socket was down. Dropping it lost a tool
        # that started during the gap (its real end then arrives orphaned and
        # is discarded unrendered at ``agent_end``) and any gap assistant text
        # outright — review round 1, MAJOR-1. ``_is_duplicate``/``_track``
        # below already make re-seeding safe for rows the ledger holds.
        # ``live_events`` alone, not the ``frontend_state`` clone of every job
        # and usage row (~0.27 s on the cold open of a 2,000-job session, on the
        # desktop's serving loop -- PR #4012, QA round 1, Q1).
        if self._frontend_store is None:
            raise RuntimeError("frontend state has not synchronized")
        for data in self._frontend_store.live_events_copy():
            if continuous and data.get("type") in {"message_start", "message_update"}:
                continue
            event = deserialize_event(data)
            if self._is_duplicate(event):
                # Already painted is not the same as durable. Rebuild source
                # display storage from the canonical seed even when no event
                # should be re-emitted into an already-painted live surface.
                self._remember_live(event)
                continue
            self._track(event)
            seeded.append(event)
        # ONLY the synthetic start is suppressed on a same-live-turn rebind.
        # ``_handle_agent_start`` clears ``_started_tools``, so a later real
        # tool_end would miss its card and ``_finalize_turn`` would paint
        # ⊘ interrupted — the artefact this PR exists to remove. The
        # controller already holds this generation, applied from the
        # snapshot, so nothing needs re-stamping. Deviation from the
        # design's "seed as today", proven by the reviewer's counterfactual.
        same_live_turn, self._same_live_turn = self._same_live_turn, False
        # Both ``streaming`` and ``generation`` are immutable scalars read
        # without deep-cloning ``FrontendSessionState`` (which held the event
        # loop ~270 ms on a 2,000-job session). Nothing awaits between them, so
        # both resolve against the same installed snapshot.
        if self._read_state_field("streaming") and not same_live_turn and not continuous:
            seeded.insert(0, AgentStartEvent(generation=self._read_state_field("generation")))
        # Durable-before-live is the transcript's paint invariant. On
        # reconnect the buffer's head can hold the gap's HistoryDeltaEvent
        # (rows OLDER than everything the seed and relay carry); inserting
        # the seed at 0 unconditionally would mount the in-flight turn above
        # the durable rows it follows. Initial connect buffers no delta, so
        # this degenerates to the plain front-insert it always was.
        insert_at = 0
        while insert_at < len(self._buffered_events) and isinstance(
            self._buffered_events[insert_at], HistoryDeltaEvent
        ):
            insert_at += 1
        # The snapshot is already installed. Only the raw suffix waiting for
        # this bind advances its live text; replaying the synthetic start or
        # feeding the owner's update back in would reset or double the seed.
        self._fold_pending_desktop_messages()
        # Settled before the bind returns, as the inline fold was: the seed the
        # next reader (or joiner) sees must already include the suffix.
        self._flush_frontend_applies()
        self._buffered_events[insert_at:insert_at] = seeded
        self._pending_observer_ids.update(map(id, seeded))
        self._ready_for_events = True
        self._synced_client = self._client
        self._runtime_ready.set()
        self._drain_buffered_events()
        self._maybe_start_gate()
        self._note_owner_view(True)

    def _dispose_source_domain(self) -> None:
        """Disown the retained source domain (any rebind, go-cold, dispose).

        Retention is per-attachment EVIDENCE: a new client, a new owner or a
        dead socket can never vouch for ids the previous attachment observed,
        so the domain goes rather than being inherited — unconditionally, even
        when the reconnect lands on the same owner, which is cheap and
        fail-closed where a conditional keep would be an inheritance claim.
        """
        self._source_domain = None
        self._source_ordinals.clear()
        self._source_domain_client = None

    def _peer_source_declared(self) -> bool:
        """Whether THIS attachment's client declared the complete contract.

        Read off the client that actually made the declaration (set at its own
        connect against the owner record's advertised capabilities) — never
        inferred from placement, from wakes having arrived, or from what some
        other client build might send. A client with no such property (every
        local attach today) reads False, which is exactly its truth: the local
        path stays ``journal_order``-only by construction.
        """
        return bool(getattr(self._client, "peer_journal_source_declared", False))

    def _note_source_wake(self, event: AgentEvent[Any]) -> None:
        """Retain owner-attested facts from one decoded order wake.

        THE READ IS PASSIVE AND THE EVENT IS NEVER MUTATED: the same object is
        handed to every consumer, and rewriting a wake's bytes here would make
        one reader's bookkeeping another reader's evidence. Facts merge per
        generation (an append preserves the domain), REPLACE the map on any
        different generation (the owner rotated; the old ids' lineage is
        disowned), and a ``reconcile`` wake invalidates the domain outright —
        the owner itself is saying the lineage can no longer be trusted. The
        wake arrives as the base ``AgentEvent`` (unknown future types keep
        their extras), so ``model_extra`` is the only carrier of the attesting
        facts on this path.
        """
        if event.type != JOURNAL_ORDER_EVENT:
            return
        extra = event.model_extra or {}
        if extra.get("reconcile") is True:
            self._dispose_source_domain()
            return
        if not self._peer_source_declared():
            return
        generation = extra.get("journal_generation")
        rows = extra.get("rows")
        if not isinstance(generation, str) or not generation or not isinstance(rows, list):
            return
        held = self._source_domain
        if held is None or held[0] != generation:
            # ATOMIC REPLACE: a new map and the new domain together, never the
            # old map mutated under the new generation's name.
            self._source_ordinals = {}
            self._source_domain = (generation, time.monotonic())
            self._source_domain_client = self._client
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            id_ = row.get("id")
            seq = row.get("journal_seq")
            if (
                isinstance(id_, str)
                and id_
                and isinstance(seq, int)
                and not isinstance(seq, bool)
                and seq >= 0
            ):
                self._source_ordinals[id_] = seq
        if len(self._source_ordinals) > SOURCE_ORDINALS_CAP:
            self._dispose_source_domain()

    def _history_delta(self, messages: list[Any], *, reset: bool = False) -> HistoryDeltaEvent:
        """ONE construction for every emitted history delta, family included.

        Every insertion site routes here so the sites cannot drift, and the
        family is ALL-OR-NOTHING PER DELTA. The complete-source keys
        (``journal_generation``, ``journal_ordinals``, ``entry_times``) attach
        only when THIS attachment declared the complete contract, the retained
        domain is present and still the one the current client observed, and
        EVERY row of the delta was owner-attested in it — there is no per-row
        binding beyond the wake's own attestations, so a partial claim would
        let uncovered rows ride a packet-level domain claim. Otherwise the
        delta goes WITHOUT the family: the designed common case for a reconnect
        (rows committed while disconnected were never observed here) settles
        through the already-designed authority/payload fallback. ``entry_times``
        is the SUBSET of the owner-stamped map for the delta's actual messages;
        an absent stamp stays absent — no synthesis ever rides a wire path (the
        same rule ``history_entry_times`` states for pages).
        """
        extra: dict[str, Any] = {}
        domain = self._source_domain
        if (
            domain is not None
            and self._source_domain_client is self._client
            and self._peer_source_declared()
            and messages
        ):
            ordinals: dict[str, int] = {}
            times: dict[str, float] = {}
            covered = True
            for message in messages:
                message_id = str(getattr(message, "id", "") or "")
                if not message_id or message_id not in self._source_ordinals:
                    # ONE uncovered row omits the WHOLE family (see above).
                    covered = False
                    break
                ordinals[message_id] = self._source_ordinals[message_id]
                stamp = self._entry_times.get(message_id)
                if isinstance(stamp, float) and math.isfinite(stamp):
                    times[message_id] = stamp
            if covered:
                extra["journal_generation"] = domain[0]
                extra["journal_ordinals"] = ordinals
                if times:
                    extra["entry_times"] = times
        return HistoryDeltaEvent(messages=messages, reset=reset, **extra)

    def _replay_cold_gap(self, cold_painted: set[str]) -> None:
        """Paint the rows a cold facade's owner wrote after the cold read.

        A COLD facade's FIRST bind. Its frontend painted the transcript it read
        off disk, and the owner may have written rows since — a turn that
        finished between the read and the bind, or the one it is still in.
        :meth:`_replay_durable_suffix` never ran for that gap, because a
        facade that has never hydrated has no ``previous`` window to measure
        it against; and the bind has just folded those rows' ids into
        ``_history_ids`` and ``_message_events``, so ``_is_duplicate`` swallows
        their live ``message_end`` too. Neither route painted them: messages
        silently missing from the screen on every paint-first attach, which
        is the TUI's ``/resume`` and ``lop --resume`` onto a live owner.

        The fix is to un-claim exactly the ids the cold read did NOT paint and
        run the ordinary durable replay over the bound history, which claims
        them again and emits them as ONE typed delta ahead of the buffered live
        events — so they land in transcript order, once, before anything the
        relay adds. Rows the cold read painted stay claimed and are not
        repainted.

        AN ID-LESS ROW IS DROPPED FROM THE UN-CLAIM ON PURPOSE (review round 1,
        F3). Nothing can claim or dedupe a row without an id —
        :meth:`_replay_durable_suffix` skips it for the same reason — so
        releasing "" would release nothing. It is not lost: the TUI projects its
        transcript from this facade's ``history()`` on the bind's rollover, and
        that list carries the row whatever its id.
        """
        gap = {
            str(getattr(message, "id", "") or "")
            for message in self._history
            if str(getattr(message, "id", "") or "") not in cold_painted
        }
        gap.discard("")
        if not gap:
            return
        self._message_events -= gap
        self._replay_durable_suffix(self._history)

    def _replay_durable_suffix(self, history: list[Any]) -> None:
        """Emit ONE typed history delta for durable rows nothing ever painted.

        ``history`` is the reconnect's single threaded transcript parse (the
        same result ``_bind_history`` adopts): on the reconnect path this runs
        before the fresh history bind, and the pre-disconnect ``_history`` is
        exactly the rows that need no replay. Only rows whose id is absent
        from ``_message_events`` (the painted set) are gathered, so a
        reconnect after a quiet gap replays nothing and a reconnect across a
        missed turn repaints exactly that turn. Each replayed id is claimed,
        so the follow-up sync's live seed, the history bind and any later
        relay dedupe against it rather than re-painting.

        The gap goes out as a single :class:`HistoryDeltaEvent` rather than
        per-row ``message_end`` events. A ``message_end`` is a LIVE assistant
        contract — the controller adopts its text into the streaming block —
        so replaying a user prompt, a tool call/result pair, or a custom row
        through it painted every role as assistant prose and dropped tools,
        images and custom blocks entirely (review round 3, MAJOR-1/U7/D1).
        The typed delta hands the settled rows — INCLUDING role-less tool
        results, which the settled renderer pairs with their calls — to the
        same role-aware projector a cold resume uses, so a recovered
        transcript is indistinguishable from one that never disconnected.
        """
        gap: list[Any] = []
        claimed: list[str] = []
        for message in history:
            message_id = str(getattr(message, "id", "") or "")
            if not message_id or message_id in self._message_events:
                continue
            claimed.append(message_id)
            gap.append(message)
        if not gap:
            # Nothing new became durable in the gap.
            return
        # A gap of ONLY tool results still delivers: the calls painted live
        # before the disconnect (their cards sit in ``_tool_cards`` marked
        # ``interrupted``), and the settled renderer now resolves each
        # recovered result back onto its painted card rather than painting a
        # new row (review round 4, MINOR-1). The old early-return dropped the
        # gap entirely, leaving those cards interrupted forever while
        # ``history()`` carried their real output.
        self._message_events.update(claimed)
        # Durable-before-live is a DELIVERY invariant, not just a seed-vs-delta
        # one. The recovery sequence dials, then awaits the frontend sync (a
        # network round trip) and the threaded transcript parse before this
        # method runs — and the reader task keeps buffering live relay frames
        # throughout, so a reconnect to a streaming replacement owner leaves
        # the buffer as [live frames…, delta]. A plain append delivers those
        # frames first and paints the durable gap rows BELOW the in-flight
        # turn (review round 4, MAJOR-1), which no cold boot of the same
        # transcript can ever look like. Placing the delta at the buffer's
        # head — after any delta already sitting there, the mirror of
        # ``_finish_sync``'s skip loop, so multiple recovery cycles keep their
        # own order — makes the guarantee positional, never a timing
        # accident. Initial connect buffers no delta, so nothing changes there.
        insert_at = 0
        while insert_at < len(self._buffered_events) and isinstance(
            self._buffered_events[insert_at], HistoryDeltaEvent
        ):
            insert_at += 1
        self._buffered_events[insert_at:insert_at] = [self._history_delta(gap)]

    def _is_duplicate(self, event: AgentEvent[Any]) -> bool:
        """Whether this event is a true replay duplicate, never a lifecycle peer.

        Two independent seams can replay a row — durable history and the sync
        seed — and the live relay's own phases are NOT a third. A message id
        already in the painted/durable set means the row is complete: a START
        or END for it is a replay. In between, the phases must flow: a START
        does not make its UPDATE or END a duplicate, because those are the
        events that carry the content the start only announced. The phase
        ranks in ``_MESSAGE_PHASE`` make "at or below what we already
        delivered" the duplicate test.
        """
        message = getattr(event, "message", None)
        message_id = str(getattr(message, "id", "") or "")
        if not message_id:
            return False
        if isinstance(event, (MessageStartEvent, MessageEndEvent)):
            # Durable or already-painted-complete: a replayed row, never the
            # same live message's first/last beat.
            if (
                message_id in self._message_events
                or message_id in self._history_ids
                or message_id in self._durable_seed_ids
            ):
                return True
        phase = _MESSAGE_PHASE.get(type(event))
        if phase is None:
            return False
        delivered = self._live_message_phase.get(message_id, -1)
        # A phase BELOW the delivered rank is a replay. At the SAME rank it
        # depends on the phase: a second update for one in-flight message is
        # the next legitimate beat (deltas are incremental and the UIs
        # coalesce them), while a repeated start or end is a true duplicate.
        if phase < delivered:
            return True
        if phase == delivered and not isinstance(event, MessageUpdateEvent):
            return True
        return False

    def _track(self, event: AgentEvent[Any]) -> None:
        """Record painted identity separately from complete source display data."""
        self._remember_live(event)
        if isinstance(event, HistoryDeltaEvent):
            # An owner-emitted delta (a queued aside adopt landing at the turn
            # boundary) paints settled rows; claim them as painted so a later
            # reconnect's gap replay does not draw the same rows a second time.
            self._message_events.update(
                str(getattr(row, "id", "") or "")
                for row in event.messages
                if getattr(row, "id", None)
            )
        message = getattr(event, "message", None)
        message_id = str(getattr(message, "id", "") or "")
        if message_id and (
            isinstance(event, MessageEndEvent)
            or (
                isinstance(event, MessageStartEvent)
                and bool(getattr(message, "text", "") or getattr(message, "tool_calls", None))
            )
        ):
            self._message_events.add(message_id)

    def _remember_live(self, event: AgentEvent[Any]) -> None:
        if isinstance(event, ToolExecutionEndEvent):
            if event.tool_call_id in self._durable_seed_tool_ids:
                return
            # Tool results arrive as execution events rather than message_end.
            # Keep a LIVE pairing dependency until its real durable message ID
            # arrives at the next sync; never claim this synthetic ID as durable.
            result = Message.tool_result(event.result)
            result.id = f"live-tool:{event.tool_call_id}"
            self._live_history[result.id] = result
        if isinstance(event, PeerMessageDeliveredEvent):
            # A peer `lop send` persists its CustomMessage BEFORE it emits this
            # receipt, so the row is SETTLED — a single durable row with no
            # start/update/end lifecycle, which is why it is NOT in
            # ``_MESSAGE_PHASE`` (that machinery orders the streaming beats of a
            # turn; a phase rank is a category error for one settled append).
            #
            # The row is invisible to every viewer freshness signal without
            # this branch: ``history_generation`` bumps only on compaction /
            # prune, so a plain peer append never invalidates the display
            # window, and the receipt carries no ``message`` payload for the
            # generic path below to claim. The hidden session then keeps a
            # stale ``history_message_count`` — so on reveal neither
            # ``_sidebar_presentation_current``'s count guard rejects the stale
            # cached presentation, nor ``_commit_sidebar_session``'s
            # ``total > incoming.history_size`` delta fires, and the inbound
            # row is never projected until a full reload. Recording the settled
            # row here grows the count by exactly one, which is what makes both
            # signals move.
            #
            # Painting stays with the existing replay/delta paths and their
            # ``_live_peer_receipts`` / ``_resume_mounted_ids`` dedup guards:
            # this branch stores the row for COUNT and durability, and adds the
            # id to ``_durable_seed_ids`` so the next sync treats it as durable
            # rather than re-painting it — it mounts nothing itself.
            #
            # Deliberately NOT gated on ``peer_id not in self._history_ids``.
            # The owner persists the row BEFORE emitting this receipt, so a sync
            # that raced the append may already carry the id in ``_history_ids``
            # — yet the receipt is the authoritative "a new row landed" beat the
            # count still has to advance for, or the reveal misses exactly the
            # row the sync failed to surface. Each ``peer_id`` is delivered at
            # most once, so recording it here cannot double-count; a re-delivery
            # would collide on the dict key and keep the count at one. Skipped
            # only when the receipt carries no id (an older/leaner sender),
            # since an id-less row can neither be counted once nor deduped.
            peer_id = str(getattr(event, "message_id", "") or "")
            if peer_id:
                peer_row = CustomMessage(
                    custom_type=PEER_MESSAGE_MESSAGE_TYPE,
                    attribution="user",
                    details={"body": event.body, "sender": dict(event.sender)},
                )
                # The marker must carry the PERSISTED entry id so the next sync
                # and the replay dedup both match on it.
                peer_row.id = peer_id
                self._live_history[peer_id] = peer_row
                self._durable_seed_ids.add(peer_id)
            return
        message = getattr(event, "message", None)
        message_id = str(getattr(message, "id", "") or "")
        if not message_id:
            return
        phase = _MESSAGE_PHASE.get(type(event))
        if phase is None:
            return
        # Monotonic per id: a regressed phase is ignored by ``_is_duplicate``
        # anyway, so the rank only ever moves forward.
        if phase > self._live_message_phase.get(message_id, -1):
            self._live_message_phase[message_id] = phase
        # The row is SETTLED once its complete form is known — an END event,
        # or a START whose message already carries its content (the durable
        # seed folds completed rows in as message_start entries, and the
        # join-time seed is exactly a replay of durable-looking events; M4
        # then needs the id claimed immediately or a snapshot taken just
        # after the end event would repaint the row). A bare START claims
        # nothing — its update and end share the id.
        if isinstance(event, MessageEndEvent) or (
            isinstance(event, MessageStartEvent)
            and bool(getattr(message, "text", "") or getattr(message, "tool_calls", None))
        ):
            if message_id in self._history_ids or message_id in self._durable_seed_ids:
                return
            # Paint dedupe is not presentation storage. A source can leave the
            # screen while this row is in the live seed but not in its durable
            # attach window. Retain the complete row for the next prepared view.
            if isinstance(message, Message) and message.role == "tool":
                self._live_history.pop(f"live-tool:{message.tool_call_id}", None)
            self._live_history[message_id] = message

    def _drain_buffered_events(self) -> None:
        """Release ordered sync frames without taking the caller's replay for observers."""
        if not self._ready_for_events:
            return
        if self._pending_observer_ids:
            pending, self._pending_observer_ids = self._pending_observer_ids, set()
            observers = list(self._event_observers)
            if observers:
                # Late observers replay for themselves, and must not join a
                # flush in progress. Honor unsubscriptions between frames.
                for event in tuple(self._buffered_events):
                    if id(event) in pending:
                        self._notify_event_handlers(
                            [handler for handler in observers if handler in self._event_observers],
                            event,
                        )
        if not self._handlers or not self._buffered_events:
            return
        buffered, self._buffered_events = self._buffered_events, []
        for event in buffered:
            self._emit_or_buffer(event, notify_observers=False)

    def _on_frontend_sync(self, data: dict[str, Any]) -> None:
        future = self._frontend_future
        if future is not None and not future.done():
            future.set_result(FrontendSync.model_validate(data))

    def _rollover_pending(self) -> bool:
        # A superseding dial must never inherit the previous dial's suppression.
        return (
            self._deferred_rollover is not None and self._deferred_rollover is self._frontend_future
        )

    def _on_frontend_update(self, data: dict[str, Any]) -> None:
        # The frame is handed to the session's single serial applier, which
        # resolves attachments, validates the update and reduces it into the
        # store OFF the loop; the loop-affine half (fan-out, facades, degraded
        # resync, history invalidation) runs here as each apply completes, in
        # sequence order. See ``_FrontendApplyPump`` for the ordering, flush and
        # failure contracts. Attachment references still have to be resolved on
        # this frame grade (the same reason as ``_on_wire_event``): a canonical
        # delta carries payload-bearing shapes too (``live_events`` and a job's
        # trajectory appends both hold tool results), and the runtime's fit pass
        # is op-agnostic, so a reference can ride here. Without it the raw
        # ``attachment`` key would flow on into the frontend store AND into the
        # desktop bridge's published payload, which is the one consumer that
        # cannot be fixed later.
        cut = self._frontend_refresh_cut
        if cut is not None:
            # The old subscription can deliver this captured prefix after the
            # read response. Its fields are already in the installed snapshot;
            # the AttachClient still validates the original stream's sequence.
            epoch, sequence = data.get("epoch"), data.get("sequence")
            if epoch == cut[0] and isinstance(sequence, int) and sequence <= cut[1]:
                return
        if self._pending_frontend_updates is not None:
            # A dial or refresh is in flight: raw frames wait for
            # ``_install_frontend`` to replay them over its snapshot. Buffered
            # raw rather than validated so no per-frame attachment walk or
            # parse runs on the loop while a switch waits on its sync.
            self._pending_frontend_updates.append(data)
            return
        store = self._frontend_store
        if store is None:
            raise ConnectionError("frontend update arrived before synchronization")
        applier = self._frontend_applier()
        refusal = applier.submit(
            _FrontendApplyWork(
                "update",
                store,
                data,
                attachment_store=self._attachment_store(),
                publish=not self._rollover_pending(),
                client=self._client,
                loop=_running_loop_or_none(),
            )
        )
        if refusal is not None:
            self._fail_frontend_apply(
                f"frontend update backlog exceeded: {refusal}", client=self._client
            )

    def _frontend_applier(self) -> _FrontendApplyPump:
        """The per-session serial frontend applier, created on first use."""
        pump = self._frontend_apply_pump
        if pump is None:
            pump = _FrontendApplyPump(
                f"frontend-apply-{self._session_id[:12]}",
                on_ready=self._run_frontend_completions,
                executor=self._frontend_apply_executor,
            )
            self._frontend_apply_pump = pump
        return pump

    def _run_frontend_completions(self) -> None:
        """Run the loop-affine halves of applied frames, in completion order.

        Runs on the store's loop thread — from the applier's wake-up, or inline
        from ``_flush_frontend_applies`` — one completion at a time so a nested
        drain keeps FIFO order.
        """
        while True:
            pump = self._frontend_apply_pump
            completion = pump.take_completion() if pump is not None else None
            if completion is None:
                return
            if isinstance(completion, _AppliedFrontendUpdate):
                try:
                    self._complete_frontend_update(completion)
                except Exception as error:  # noqa: BLE001 — teardown as the sync raise did
                    self._complete_frontend_failure(_FailedFrontendApply(error, completion.client))
                    return
            else:
                self._complete_frontend_failure(completion)

    def _complete_frontend_update(self, applied: _AppliedFrontendUpdate) -> None:
        """Deliver one applied delta to the loop-affine surfaces, in order.

        The store half already ran on the applier; this is the loop's half —
        subscriber fan-out, the facade refresh, degraded resync and history
        invalidation — in exactly the order the inline path used. ``view`` is
        the lazy ``PublicStateView``, not ``apply_update``'s whole-state clone:
        cloning all of it measured 13.6 ms p50 / 42.4 ms p95 CPU per delta on a
        live 346-job orchestrator, against a 0.7 ms reducer.
        """
        update, state = applied.update, applied.view
        if applied.publish:
            applied.pending.publish()
        # A per-ROW roster delta moves the roster just as surely as a full
        # replacement does, and the facades are keyed by FIELD name: without
        # this, ``apply_update`` merged the rows into canonical state and the
        # viewer's job list never refreshed — the roster would appear frozen
        # until some unrelated full frame arrived. ``changed_fields`` is the
        # facade contract, not the wire's, so the name stays "jobs".
        changed_fields = set(update.changes)
        if update.job_deltas.get("upserted") or update.job_deltas.get("removed"):
            changed_fields.add("jobs")
        self._apply_frontend_facades(state, changed_fields=changed_fields)
        if update.degraded:
            # The owner shed this delta's body to keep the line under the socket
            # limit. The sequence was consumed on both sides, so the gap check
            # stays satisfied forever while our canonical fields are missing
            # whatever that frame carried — a silent, permanent drift. The only
            # cure is the fresh snapshot the degrade path already promises.
            logger.warning(
                "session %s: owner degraded canonical delta %s/%d (%s); "
                "re-syncing canonical state from the owner's snapshot",
                self._session_id,
                update.epoch,
                update.sequence,
                update.degraded_reason or "no reason given",
            )
            self._resync_after_degraded_delta()
            return
        if state.history_generation != self._loaded_history_generation:
            self._invalidate_display_history()

    def _complete_frontend_failure(self, failed: _FailedFrontendApply) -> None:
        self._fail_frontend_apply(
            f"owner frame could not be applied: {failed.error}", client=failed.client
        )

    def _fail_frontend_apply(self, reason: str, *, client: Any) -> None:
        """Tear down ``client`` with ``reason`` when its frame could not be applied.

        The applier cannot raise out of ``_on_frontend_update`` synchronously
        any more (the apply ran on its worker thread), so the same outcome takes
        the same disconnect path the synchronous raise used to: close this
        client — the pump observes the closure and reports it to
        ``_on_disconnected`` — and let ``_frontend_apply_disconnect_reason``
        substitute the exact reason ("owner frame could not be applied: …", or
        the backlog refusal) for the pump's generic closure. Recovery then
        redials for a fresh snapshot, exactly as it did for the inline failure.
        """
        current = self._client
        if client is not None and current is not client:
            # The failure belongs to a connection this facade has already
            # replaced; the new connection's stream is independent.
            logger.warning("frontend apply failure for a replaced connection ignored: %s", reason)
            return
        self._discard_frontend_applies()
        if current is None:
            return
        logger.warning("attach client: %s; the connection cannot continue", reason)
        self._frontend_apply_disconnect_reason = reason
        try:
            current.close()
        except Exception:  # noqa: BLE001 — teardown of a dead socket
            logger.debug("closing a failed frontend connection failed", exc_info=True)

    def _flush_frontend_applies(self) -> None:
        """Apply and deliver every queued frame synchronously, in order.

        For the loop-side writers that still mutate the store directly
        (snapshot install, trajectory seed, scalar patch, rollover notify): the
        store's one-writer contract survives only if those run after the queued
        deltas are installed, and subscribers must see the older frames before
        the new snapshot. Blocks the calling (loop) thread until the applier is
        idle, then runs the pending completions inline in completion order.
        """
        pump = self._frontend_apply_pump
        if pump is None:
            return
        pump.wait_idle()
        self._run_frontend_completions()

    def _discard_frontend_applies(self, *, stop: bool = False) -> None:
        """Drop queued frames and completions from a connection being replaced."""
        pump = self._frontend_apply_pump
        self._frontend_apply_disconnect_reason = None
        if pump is None:
            return
        pump.discard()
        if stop:
            pump.close()
            self._frontend_apply_pump = None

    def _install_frontend(
        self,
        state: FrontendSessionState,
        *,
        publish: bool = False,
        restored: bool = False,
        frozen: FrontendSessionState | None = None,
    ) -> None:
        """Install ``state`` as this facade's frontend state.

        ``frozen`` is ``freeze_new_store_state(state)`` already paid off the loop
        (the cold open); used only when this install CREATES the store, because
        a replace freezes against the existing store's canonical jobs instead.
        """
        if state.session_id != self._session_id:
            raise ConnectionError("frontend state belongs to another session")
        # Every delta already accepted from the connection must be applied and
        # delivered BEFORE the snapshot replaces the store: the applier's
        # in-flight reduce would otherwise write an older state over this one,
        # and subscribers would see an older sequence after the snapshot.
        self._flush_frontend_applies()
        if (
            self._frontend_store is None
            or self._frontend_store.state_reference().epoch != state.epoch
        ):
            if self._gate_task is not None:
                self._gate_task.cancel()
                self._gate_task = None
            self._gate_key = None
            self._gate_answered_key = None
            self._keep_gate_reply = False
        if self._frontend_store is None:
            self._frontend_store = FrontendStateStore(state, frozen=frozen)
        elif publish and not self._rollover_pending():
            # A history/degrade refresh can itself land during the first bind.
            self._frontend_store.replace_and_notify(state)
        else:
            self._frontend_store.replace(state)
        # Hand facades a view of canonical frozen state rather than the caller's
        # unfrozen ``state``: both ``SnapshotJobs`` and ``SnapshotSubagentComms``
        # then retain the exact canonical frozen ``JobState`` instances instead
        # of pinning a second unfrozen copy (and missing identity hits on the
        # first live delta).
        self._apply_frontend_facades(
            PublicStateView(self._frontend_store._state), restored=restored
        )
        pending, self._pending_frontend_updates = self._pending_frontend_updates, None
        for frame in pending or ():
            # A same-connection refresh can overtake queued deltas already
            # represented by its snapshot. Only this captured prefix is skipped;
            # future gaps still fail the ordinary exact-sequence check.
            epoch, sequence = frame.get("epoch"), frame.get("sequence")
            if epoch == state.epoch and isinstance(sequence, int) and sequence <= state.sequence:
                continue
            self._on_frontend_update(frame)
        # The bind/refresh replay is the one update path that settles the store
        # before returning, as the inline apply did: callers read the store
        # straight after this (and subscribers get the suffix before anything
        # installed later).
        self._flush_frontend_applies()

    def _apply_frontend_facades(
        self,
        state: FrontendSessionState | PublicStateView,
        *,
        changed_fields: set[str] | None = None,
        restored: bool = False,
    ) -> None:
        """Refresh changed facades; a full snapshot replaces every collection.

        Scalar deltas arrive at token cadence. Rebuilding the job/comms facade
        on each one copied the entire child roster despite no child changing.
        None means full install, distinct from an empty degraded delta.
        """
        self._streaming = state.streaming
        self._generation = state.generation
        if (
            changed_fields is None
            or "settings_result" in changed_fields
            or "settings_results" in changed_fields
        ):
            self._consume_settings_result(state)
        self._model = state.selected_model
        # Keep the concrete primary seen at birth OR on an attached owner. A
        # speculatively warmed owner can retire before its first durable row;
        # a connected viewer must still seed its successor with that selection,
        # not whatever global default happened to change while it was idle.
        from local_operator.providers.registry import get_provider_definition

        selected = state.selected_model
        if (
            selected is not None
            and selected.model_id
            # The first winning-owner snapshot may still name another model;
            # it must not overwrite explicit intent before the RPC consumes it.
            and not self._model_selection_override
            and (
                self._birth_model is None
                # Compared as the QUADRUPLE: the level and the speed dial are
                # both part of the sample. A successor seeded from a pair-only
                # record is constructed with no ``LOP_MOBILE_CHILD_EFFORT`` and
                # silently drops to its own resolved level (review round 1, R2),
                # and one seeded from a sample that predates the dial is born at
                # standard speed -- so a level-only OR a fast-only change on an
                # attached owner refreshes the sample too. The dial's half is
                # ui#1266 arriving through owner replacement: the retirable owner
                # reports the tier, and its successor has to open on it.
                or (
                    self._birth_model.provider,
                    self._birth_model.model_id,
                    self._birth_model.reasoning_effort,
                    bool(self._birth_model.fast_mode),
                )
                != (
                    selected.provider,
                    selected.model_id,
                    selected.reasoning_effort,
                    bool(selected.fast_mode),
                )
            )
            and get_provider_definition(selected.provider) is not None
        ):
            # Carry the level the owner actually reported: the sample exists so a
            # successor can be constructed on what this conversation was running,
            # and "which model" without "at which effort" is half of that.
            self._birth_model = ModelSpec(
                provider=selected.provider,
                model_id=selected.model_id,
                reasoning_effort=selected.reasoning_effort,
                # Clamped on the route's own answer, as every other reader of the
                # dial is: a sample that claims a tier this model does not sell
                # is one no spawn may be born on.
                fast_mode=bool(selected.fast_mode and selected.supports_fast_mode),
            )
        if changed_fields is None or "jobs" in changed_fields:
            # Both facades detach on their own and memoise by row identity, so a
            # delta hands them the canonical rows; a full install's clone has no
            # canonical rows to give, and pays one detach per row as before.
            rows = (
                state.canonical_jobs_for_facades()
                if isinstance(state, PublicStateView)
                else state.jobs
            )
            self.jobs.replace(rows)
            self._subagent_comms.replace(rows)
        if changed_fields is None or "wakes" in changed_fields:
            self.wake_scheduler.replace(state.wakes)
        if changed_fields is None or "monitors" in changed_fields:
            self.monitor_scheduler.replace(state.monitors)
        if changed_fields is None or "mcp_servers" in changed_fields:
            self.mcp_manager.replace(state.mcp_servers)
        startup = state.mcp_startup
        if isinstance(startup, Mapping):
            from local_operator.session.mcp_status import (
                McpStartupOutcome,
                RestoredMcpStartupOutcome,
            )

            # ``restored`` says this state came out of the DURABLE checkpoint,
            # and it is the provenance the TUI words its rows by: the same
            # numbers from an owner's snapshot are news, from a checkpoint they
            # are history. Connection state cannot answer this (it is cold for a
            # while after a live snapshot lands — see the class docstring).
            outcome_type = RestoredMcpStartupOutcome if restored else McpStartupOutcome
            startup = outcome_type(
                configured=tuple(startup.get("configured", ()) or ()),
                connected=tuple(startup.get("connected", ()) or ()),
                failures=dict(startup.get("failures", {}) or {}),
                tool_count=int(startup.get("tool_count", 0) or 0),
                settling=bool(startup.get("settling", False)),
            )
        previous_startup = self.mcp_startup
        self.mcp_startup = startup
        self._fire_mcp_startup_sink(startup, previous_startup)
        self._name_state.set(state.conversation_title, user_set=state.conversation_title_user_set)
        self._apply_pending_gate(_pending_request(state.pending_gate))

    def _fire_mcp_startup_sink(self, startup: Any, previous: Any) -> None:
        """Hand a CHANGED ``mcp_startup`` to whatever front end adopted this facade.

        The owner records an MCP round's outcome and pushes it through the
        frontend state; before this hop, that was where a viewer's copy of the
        news stopped. The TUI installs its settle/wiring sink on the session it
        adopts (``OperatorApp._wire_mcp_status``), and on the in-process
        ``Session`` that sink is how the boot toast and the durable failure
        notice get raised — but the facade assigned it to an attribute nothing
        on this class ever read, so on the viewer path a failed server reached
        ``mcp_startup`` and no screen at all: no toast, no notice, only ``/mcp``.
        That is the operator's "instead of throwing up the toast that some MCPs
        failed to load", and it is why the deferred-wiring change (which makes
        the report land AFTER the bind) had to be paired with this.

        Fired only on a CHANGE, and only for a non-empty outcome. The owner
        pushes the same snapshot repeatedly (every canonical refresh carries it),
        and a per-attach re-announce is the noise the TUI's own per-session
        sentence record exists to suppress. An EMPTY outcome is the machine with
        no ``.mcp.json``: ``McpStartupOutcome.reportable`` already answers False
        for it, so passing it on would be harmless, but not passing it keeps the
        app's painters off the path entirely for the feature-not-used case.

        Guarded like every other UI hop on this class: a host that installed no
        sink (tests, embedders, a reduced facade) is the normal case, and a sink
        that raises must never take an incoming frame down with it.
        """
        if startup is None or startup == previous:
            return
        sink = getattr(self, "_on_mcp_startup_settled", None)
        if not callable(sink):
            return
        try:
            sink(startup)
        except Exception:  # noqa: BLE001 — a UI hook must never break the transport
            logger.debug("session _on_mcp_startup_settled raised", exc_info=True)

    def _attachment_store(self) -> AttachmentStore:
        """The attachment store that OWNED this session's journal, resolved once.

        ``store_for_transcript_dir`` rather than ``AttachmentStore()``: the
        reader's own ``config_dir()`` is the same directory in every shipped
        caller today, and deriving the store from the session path is what makes
        that a consequence rather than a coincidence — the exact unstated
        coincidence that let a second, wrong root live beside the write path
        before (#694, where every reference resolved to ``None``).
        """
        store = self._wire_attachments
        if store is None:
            store = store_for_transcript_dir(self._config_dir / "sessions" / self._session_id)
            self._wire_attachments = store
        return store

    def _fold_pending_desktop_messages(self) -> None:
        if self._surface == "desktop":
            for event in self._buffered_events:
                if id(event) in self._pending_observer_ids:
                    self._fold_desktop_message(event)

    def _fold_desktop_message(self, event: AgentEvent[Any]) -> None:
        # Existing viewers still consume the original raw event. Keep the
        # facade's silent seed current for a second viewer joining *this*
        # connection; no new canonical sequence or subscriber notification.
        # Routed through the same serial applier as the canonical deltas so the
        # seed's read-modify-install stays in stream order with ``_apply_update``
        # and never races the worker's state read.
        store = self._frontend_store
        if store is None or not isinstance(event, _DESKTOP_LIVE_EVENTS):
            return
        applier = self._frontend_applier()
        refusal = applier.submit(
            _FrontendApplyWork(
                "fold",
                store,
                event,
                client=self._client,
                loop=_running_loop_or_none(),
            )
        )
        if refusal is not None:
            self._fail_frontend_apply(
                f"frontend update backlog exceeded: {refusal}", client=self._client
            )

    def _on_wire_event(self, data: dict[str, Any]) -> None:
        # Resolution runs FIRST, on the raw dict and ahead of validation: an
        # unresolved reference parses (the key is deliberately not a field) into
        # an image with an empty payload, silently. See
        # ``resolve_frame_attachments``.
        event = deserialize_event(resolve_frame_attachments(data, self._attachment_store()))
        # RETENTION READS THE DECODED WAKE BEFORE IT IS PASSED ON — and never
        # mutates it: the same object goes on to every consumer, and one
        # reader's bookkeeping must not rewrite another reader's evidence.
        self._note_source_wake(event)
        # Command completion is an owner lifecycle fact, not a painting event.
        # A canonical display refresh may buffer/dedupe UI replay, but it must
        # never hide the requested turn's terminal outcome from its scheduler.
        for observer in tuple(self._prompt_completion_observers):
            observer(event)
        if isinstance(event, CompactionEndEvent) and event.success:
            # The success event itself closes eligibility even if its preceding
            # canonical generation delta has not reached this reader yet.
            self._invalidate_display_history()
        # A message-grade event whose row is already durable (history was read
        # after the socket began buffering) or already painted live is dropped
        # by stable message id — the single dedup rule for both seams. The
        # check runs again at DRAIN time (see ``_filter_known_messages``)
        # because the replay runs in a thread: a frame that arrives while the
        # ids are still empty passes HERE, sits in the buffer, and would
        # otherwise double-paint once the replayed history — which already
        # contains that message — is handed to the app.
        if self._is_duplicate(event):
            return
        if isinstance(event, AgentStartEvent):
            self._streaming = True
            self._generation = event.generation
        elif isinstance(event, AgentEndEvent):
            self._streaming = False
        self._track(event)
        if self._surface == "desktop" and self._ready_for_events:
            self._fold_desktop_message(event)
        self._emit_or_buffer(event)

    def _filter_known_messages(self) -> None:
        """Drop buffered events whose message the replayed history contains.

        The SECOND half of the double-paint guard above. ``_load_history``
        yields to the loop for the whole transcript replay (that is the A3
        fix), so relay frames can arrive between the socket opening and the
        ids binding — each one checked against a still-empty set and
        buffered. Anything that landed durably in that window is ALREADY in
        the replayed history, so re-filtering the buffer against the bound
        ids before delivery drops exactly those. Non-message events (tool
        cards, notices) keep flowing: they have no stable id to compare and
        their replay equivalent is not painted from history.
        """
        if not self._buffered_events:
            return
        kept: list[AgentEvent[Any]] = []
        for event in self._buffered_events:
            message = getattr(event, "message", None)
            message_id = str(getattr(message, "id", "") or "")
            if message_id and message_id in self._history_ids:
                self._pending_observer_ids.discard(id(event))
                continue
            kept.append(event)
        self._buffered_events = kept

    def _emit_or_buffer(self, event: AgentEvent[Any], *, notify_observers: bool = True) -> None:
        if not self._ready_for_events or not self._handlers:
            self._buffered_events.append(event)
            if notify_observers:
                if self._ready_for_events:
                    self._notify_event_handlers(self._event_observers, event)
                else:
                    self._pending_observer_ids.add(id(event))
            return
        self._deliver(event, notify_observers=notify_observers)

    def _deliver(self, event: AgentEvent[Any], *, notify_observers: bool = True) -> None:
        """Hand ``event`` to every subscribed handler now, buffering nothing.

        With NO subscriber the event is DROPPED, not parked — that is the
        contract, not an omission. Callers reach for this instead of
        ``_emit_or_buffer`` precisely when a deferred delivery would land on a
        LATER runtime's turn (see ``_end_turn_locally``), and parking the event
        for a future subscriber recreates exactly that hazard one seam over.
        """
        if notify_observers:
            self._notify_event_handlers(self._event_observers, event)
        self._notify_event_handlers(self._handlers, event)

    @staticmethod
    def _notify_event_handlers(handlers: list[EventHandler], event: AgentEvent[Any]) -> None:
        for handler in list(handlers):
            result = handler(event)
            if inspect.isawaitable(result):
                asyncio.create_task(_await_handler(result))

    # -- gate bridging ------------------------------------------------------

    @staticmethod
    def _gate_identity(pending: PendingRequest | None) -> tuple[str, str, int] | None:
        if pending is None:
            return None
        # Approvals never advance in place, so their synthetic index stays at
        # zero. Ask position must travel end-to-end because one request id names
        # the whole picker rather than one question within it.
        question_index = pending.question_index if pending.kind == "ask" else 0
        return (pending.kind, pending.request_id, question_index)

    def _apply_pending_gate(self, pending: PendingRequest | None) -> None:
        self._mirror_owner_latch(pending)
        key = self._gate_identity(pending)
        if key == self._gate_key:
            return
        if self._gate_task is not None:
            self._gate_task.cancel()
            self._gate_task = None
        self._gate_key = key
        self._keep_gate_reply = False
        if pending is not None:
            self._maybe_start_gate(pending)

    def _maybe_start_gate(self, pending: PendingRequest | None = None) -> None:
        # Every early return below drops a pending gate SILENTLY: no card, no
        # notice, nothing on screen saying the turn is still blocked. Diagnosing
        # the lost-gate-card bug needed a monkeypatched probe to learn which
        # guard had returned, which is a fact the code should carry itself.
        # Each drop names its guard (G1-G6) so the next reader reads a log line
        # instead of re-deriving the ladder.
        if self._disposed or not self._ready_for_events:
            logger.debug(
                "gate ladder G1: dropped (disposed=%s, ready_for_events=%s)",
                self._disposed,
                self._ready_for_events,
            )
            return
        if pending is None:
            pending = _pending_request(self.pending_gate)
        if pending is None:
            logger.debug("gate ladder G2a: no pending gate")
            return
        if self._gate_task is not None:
            logger.debug(
                "gate ladder G2b: a bridge is already running for %s/%s",
                pending.kind,
                pending.request_id,
            )
            return
        if self._gate_identity(pending) == self._gate_answered_key:
            logger.debug(
                "gate ladder G3: %s/%s was already answered",
                pending.kind,
                pending.request_id,
            )
            return
        # An account profile save is never answered by the background
        # auto-approve: with gates detached it stays parked for a person
        # (``bridge_egress.requires_person``: a profile save, or any card in a
        # Team-Bridge-latched session -- team-bridge-egress.md: "Cards").
        background = (
            self._gates_detached
            and self._background_approval
            and pending.kind == "approval"
            and not requires_person(
                pending.title, bridge_latched=getattr(pending, "bridge_latched", False)
            )
        )
        if self._gates_detached and not background:
            logger.debug(
                "gate ladder G4: gates are detached, dropping %s/%s",
                pending.kind,
                pending.request_id,
            )
            return
        # G6: NO OWNER ON THE OTHER END CAN EVER TAKE AN ANSWER FROM THIS
        # VIEWER, so the question must not be offered. `can_ever_bind` is the
        # one predicate that separates this from every recoverable cold
        # state — a socket blip, a recovery loop mid-flight, a live owner
        # whose display history is refreshing all answer it True and all of
        # them heal on their own, while a facade closed to dialling by
        # construction (the deliberate stop on the legacy attach contract,
        # `can_ever_bind`'s own reachable False) answers False for the life
        # of the process.
        #
        # CHECKED HERE, immediately before the arm that would start a
        # bridge, and NOT at the top: this is the one place every route to a
        # card converges — the commit site, the settled-navigation re-arm,
        # `_reconcile_gate_surface`, and `set_ask_handler`/`set_ask`'s own
        # re-arm — so one guard covers all of them, and it only ever
        # refuses when there is BOTH a gate to present AND no bridge already
        # running for it.
        #
        # WHY IT IS THE LADDER AND NOT A REFUSAL TO MOUNT IN THE HOST. The
        # host's own verdict (`SessionInteraction.can_never_bind`, proven by
        # the durable stop record as well as by this predicate) is published
        # by the connect that the PAINT arms, so on the return leg it does
        # not exist yet when the card would mount. The viewer's predicate
        # does: the stop happened while the user was away. Refusing here is
        # therefore the only shape that can precede the card, and a card that
        # mounts and takes keystrokes is a question the app cannot honour —
        # measured as a silently discarded answer for an ask and a FALSE
        # `✓ allowed` receipt for an approval (UX round 1, U1). Not
        # starting the bridge at all is what makes both unreachable rather
        # than merely apologised for.
        #
        # THE SECOND TERM, and why it is not redundant with the first
        # (agent review round 3, A9 = QA Q2): `can_ever_bind` is True for
        # EVERY sidebar lease, because `_lease_sidebar_source` builds only
        # `_can_go_cold` facades and that flag is one of `can_ever_bind`'s own
        # disjuncts. So on the very path this guard was written for — the
        # multi-session flow, where every session you switch TO is a viewer
        # facade — the predicate had no false term at all and G6 could never
        # fire: measured with the owner stopped while the user was away, the
        # card was mounted AND focused over `Saved · This session was stopped;
        # …`, re-offered on every visit, and every answer it took produced an
        # "undelivered" notice for a question no owner could ever receive.
        # `_deliberately_stopped_cold` is the stop fact a viewer DOES have on
        # the return leg, so one term covers both contracts.
        if not self.can_ever_bind or self._deliberately_stopped_cold:
            logger.debug(
                "gate ladder G6: no owner can take an answer for %s/%s "
                "(can_ever_bind=%s, deliberately_stopped_cold=%s)",
                pending.kind,
                pending.request_id,
                self.can_ever_bind,
                self._deliberately_stopped_cold,
            )
            return
        if pending.kind == "approval" and (self._approval_handler is not None or background):
            self._gate_task = asyncio.create_task(self._run_approval(pending))
        elif pending.kind == "ask" and self._ask_handler is not None:
            self._gate_task = asyncio.create_task(self._run_ask(pending))
        else:
            logger.debug(
                "gate ladder G5: no handler attached for %s/%s",
                pending.kind,
                pending.request_id,
            )

    def _gate_reply_is_current(self, pending: PendingRequest, client: Any) -> bool:
        # Cancelling a bridge requests cooperation; even a handler that swallows
        # cancellation must not answer after another view/gate replaced it.
        return (
            (
                not self._gates_detached
                or self._keep_gate_reply
                or (self._background_approval and pending.kind == "approval")
            )
            and not self._disposed
            and self._gate_task is asyncio.current_task()
            and self._client is client
            and self._gate_key == self._gate_identity(pending)
        )

    def _refusal_is_new_state(self, pending: PendingRequest, error: BaseException) -> bool:
        """Whether this refused reply is a state the host has not been told about.

        ONE NOTICE PER STATE (beat-2 F-B). The owner refuses EVERY answer this
        pane posts to a gate it cannot allow — that is by design (issue #1310)
        — and one parked gate can be answered many times: the operator presses
        ALLOW again on the re-armed card, or a delta re-arms the bridge and a
        background answer is refused again. Each attempt used to post an
        identical ``not applied — …`` notice, and the beat measured 15+
        verbatim copies beside a single parked card: a stream of new problems
        where there is one standing fact. The state is the
        ``(gate identity, sentence)`` pair; repeats of it are dropped here, and
        a DIFFERENT gate — or a changed sentence, like the unconfigured
        anchor's copy — speaks again.
        """
        key = (self._gate_identity(pending), str(error))
        if self._gate_refusal_notified == key:
            return False
        self._gate_refusal_notified = key
        return True

    def forget_gate_refusal(self, error: BaseException) -> None:
        """Un-record a refusal whose delivery the host DROPPED, so a retry speaks.

        THE RECORD IS MADE AT DELIVERY, AND THE DELIVERY CAN BE DROPPED (agent
        review R1-1 = QA Q-1). ``_refusal_is_new_state`` records the state when
        the refusal surfaces, but a host surface may discard a notice it cannot
        show — the TUI drops one for a source that is not current — and without
        this method the recorded state then silenced the RETRY: the operator
        returned, answered again, and the explanation displayed nowhere at all
        (measured: 0 notices). The drop path calls this with the same error it
        dropped; the state stops counting as told, and the next attempt records
        and speaks again.

        Scoped by the sentence — the half the dropper holds — plus a re-derived
        gate identity when the store is readable: a refusal does not resolve its
        gate, so at drop time the parked gate IS the identity the record was
        made under, and a record for any OTHER live gate is left standing. A
        store that cannot answer cannot re-derive the key, and the sentence
        alone decides; the residual is a same-sentence refusal for a different
        gate whose cleared record makes one later repeat speak twice — a
        duplicate notice, never a missing one, which is the direction this
        channel errs in.
        """
        recorded = self._gate_refusal_notified
        if recorded is None or recorded[1] != str(error):
            return
        try:
            pending = self.pending_gate
        except Exception:  # noqa: BLE001 — a store that cannot answer must not fail the drop
            pending = None
        if pending is not None and recorded[0] != self._gate_identity(pending):
            return
        self._gate_refusal_notified = None

    async def _run_approval(self, pending: PendingRequest) -> None:
        #: Whether this answer was produced WITHOUT a person (the background
        #: branch below). Read by the refusal arm, which must not re-arm in that
        #: case: an answer nobody waits on would be re-produced immediately and
        #: the gate would spin (issue #1310, UX review round 3, U12).
        answered_without_a_person = True
        try:
            if self._gates_detached and requires_person(
                pending.title, bridge_latched=getattr(pending, "bridge_latched", False)
            ):
                return
            handler = self._approval_handler
            client = self._client
            if client is None:
                return
            if (
                self._gates_detached
                and self._background_approval
                and not requires_person(
                    pending.title, bridge_latched=getattr(pending, "bridge_latched", False)
                )
            ):
                approved = True
            elif handler is not None:
                answered_without_a_person = False
                # The owner's Team Bridge flags reach this pane's card, so it
                # renders Allow/Deny only for a latched conversation (§4.2).
                approved = await call_approval_gate(
                    handler,
                    pending.title,
                    pending.detail,
                    taint_raised=bool(getattr(pending, "taint_raised", False)),
                    bridge_latched=bool(getattr(pending, "bridge_latched", False)),
                )
            else:
                return
            if not self._gate_reply_is_current(pending, client):
                return
            self.preserve_viewer_gate_reply()
            try:
                await client.approval_answer(pending.request_id, approved)
            except (ApprovalDetailReviewRequired, OperatorAuthorityRequired):
                # NOT A DELIVERY FAILURE, and it must not be reported as one
                # (agent review round 3, A10 = QA Q3 = design D4).
                # ``OperatorAuthorityRequired`` is a ``RuntimeError`` (see
                # ``session.errors``), so without this arm it matches the clause
                # BELOW and the pane is told "Answer not delivered" for an
                # answer the owner RECEIVED and REFUSED: the session is
                # connected, the card is still parked, and the one thing that
                # fixes it -- the operator key -- is named by the refusal arm's
                # own notice, which lands anyway. Worse, the transport clause
                # retracts the pane's receipt, and retracting it is exactly what
                # that ``not applied —`` prefix exists to avoid: the row has to
                # RECORD that the answer was given here, corrected in its first
                # words, not disappear. Ordered FIRST, so it is decided before
                # the exception's class can be read as a transport fact.
                raise
            except (RuntimeError, ConnectionError) as error:
                # ACCEPTED HERE, NEVER DELIVERED THERE, but only in ONE of the
                # two states this clause covers — see
                # ``_gate_reply_reached_the_owner``, which tells them apart on
                # the transport rather than on the exception's class. The other
                # arm below swallows both by design (a stale-request race, and
                # the stop path's dead-owner post), and both are ordinary ends —
                # but the operator who pressed the key is looking at a card that
                # resolved, and their answer went nowhere. The host is the only
                # party that can take the `✓ allowed` receipt back and say so,
                # so it is told here, on the ONE branch that means "the reply
                # did not land" (UX round 1, U1). Re-raised unchanged: the
                # swallow stays exactly where it was.
                if not self._gate_reply_reached_the_owner(client, error):
                    self._note_gate_reply_undelivered(pending, error)
                raise
            self._gate_answered_key = self._gate_identity(pending)
        except (ApprovalDetailReviewRequired, OperatorAuthorityRequired) as error:
            # THE THIRD DOOR (design round 2, D9). This is NOT the
            # first-valid-answer-wins race the arm below describes: the owner
            # answered promptly and deliberately, refusing THIS pane's approval
            # because it lacks operator authority or the terminal's disclosure
            # is not complete. Swallowing it as a race left the card parked with no
            # message anywhere — measured with a real client on a real socket, no
            # exception, no notice, the tool call still blocked. Surfaced through
            # the host's own surface when it has one.
            logger.warning("gate reply refused by the owner: %s", error)
            notify = self._gate_refusal_handler
            if notify is not None and self._refusal_is_new_state(pending, error):
                with contextlib.suppress(Exception):
                    notify(error)
            # PUT THE CARD BACK, or the sentence that names a deny names an
            # action this surface cannot take (UX review round 3, U12). The dock
            # card resolves on the keypress, so a refused Allow left the pane
            # with no card, inert keys and a blocked tool call — and no repaint
            # could re-deliver it, because ``_apply_pending_gate`` returns early
            # while ``_gate_key`` still equals the identity of the card it
            # already knows about. Clearing the key and asking for the gate
            # again is what makes "deny it from here" true rather than a
            # consolation; the operator who presses Allow twice gets the same
            # refusal again — and no second notice, because the sentence already
            # on screen reports this exact state (beat-2 F-B measured the
            # repeats as noise, not news).
            if not answered_without_a_person:
                # THE KEY GOES BACK WITH THE ARM. ``_gate_reply_is_current``
                # requires ``_gate_key`` to equal this pending's identity, so an
                # arm that CLEARED it delivered a card whose every answer was
                # discarded: the operator pressed DENY on the card that had just
                # come back and nothing happened — no notice, the runtime's card
                # still parked, the tool still blocked (agent review round 4,
                # R4-1 = QA Q8 = design D17 = UX U12).
                #
                # Restored HERE rather than left to the next projection push,
                # because no repaint is owed after a refusal and none arrives on
                # its own: the fix only lands on the push after the one that
                # happens to carry the same card. It is the same identity
                # ``_apply_pending_gate`` compares, so a later update carrying
                # this card returns early instead of replacing the task the
                # operator is looking at.
                #
                # The card is the one that was REFUSED, not whatever the
                # projection holds: the refusal is about this request, and a
                # store that has not caught up (or a client whose pending gate
                # never arrived) must not decide whether the operator can answer
                # it.
                self._gate_key = self._gate_identity(pending)
                self._gate_task = None
                self._keep_gate_reply = False
                self._maybe_start_gate(pending)
        except (asyncio.CancelledError, RuntimeError, ConnectionError):
            # Cancellation means another front end settled it. RuntimeError is
            # the owner's stale-request answer to the losing race. Both are an
            # ordinary first-valid-answer-wins outcome; the projection removes
            # the card.
            #
            # ConnectionError is the STOP path: settling a parked gate wakes
            # this task, which then tries to post its answer to an owner that
            # is gone. That is the expected end of a normal /stop, so letting
            # it escape only reached asyncio's default handler as a
            # "Task exception was never retrieved" traceback in the log
            # (round-6 NIT-3).
            pass
        finally:
            if (
                self._gate_key == self._gate_identity(pending)
                and self._gate_task is asyncio.current_task()
            ):
                self._gate_task = None

    def _gate_reply_reached_the_owner(self, client: Any, error: BaseException) -> bool:
        """Whether a FAILED gate post had nonetheless reached the owner.

        THE RULE (agent review round 3, A11 = QA Q4), and it is about the WIRE,
        not about the exception's class: the undelivered channel exists to say
        "this pane could not hand your answer over", so it may speak only when
        the transport is what failed. That clause in ``_run_approval`` catches a
        ``RuntimeError`` too, because one of the two arms it feeds is a race the
        owner adjudicated — "that approval is no longer waiting", from the
        ``error`` frame the runtime sends when a FIRST answer already won. In
        that case the owner READ this pane's reply and ruled on it: the answer
        was delivered, and telling a connected operator that Send is unavailable
        until connected is false in both clauses and points them at the wrong
        repair entirely.

        So the discrimination is on the transport's own state, which is the only
        fact that separates the two: nothing provably crossed if the connection
        is down at the failure or if the post raised a ``ConnectionError``;
        everything provably crossed if a live connection came back with the
        owner's own verdict. The retraction the race still owes its row is
        unaffected — the pane's decision genuinely did not take effect — but it
        is not this method's business.
        """
        return bool(getattr(client, "connected", False)) and not isinstance(error, ConnectionError)

    def _note_gate_reply_undelivered(self, pending: PendingRequest, error: BaseException) -> None:
        """Tell the host that an answer this pane accepted never reached the owner.

        A THIRD fact, and not a spelling of either one above. The refusal
        channel (``set_gate_refusal_handler``) carries an owner that answered and
        said no; the swallow arms in ``_run_approval``/``_run_ask`` carry the
        ordinary races. Neither leaves the app able to tell the operator that
        the key they just pressed did nothing — which is exactly the state a stop
        landing under a live card produces, and it is met with a receipt claiming
        the call was allowed (``ApprovalBlock.receipt``), because the card
        resolves on the KEYPRESS and the post happens one await later.

        It cannot be answered by a pre-check on the delivery path: at the moment
        the widget settles, whether the owner is still there is not yet known.
        Hence an after-the-fact channel, the same shape as the refusal one, and
        the host decides what its own surfaces owe.
        """
        logger.warning(
            "gate reply for %s/%s was not delivered: %s",
            pending.kind,
            pending.request_id,
            error,
        )
        notify = self._gate_undelivered_handler
        if notify is None:
            return
        with contextlib.suppress(Exception):
            # THE GATE'S OWN IDENTITY RIDES ALONG, not just its kind. The host
            # keeps a settled APPROVAL receipt so it can take back a claim the
            # owner never got, and a kind alone cannot tell it WHICH gate that
            # receipt belongs to: an approval answered with no card at all (an
            # allow-all latch, a background approval) writes no receipt, so a
            # later undelivered post would reach back and remove the previous,
            # DELIVERED row instead (agent review round 3, A12 = QA Q5). The
            # tuple is the same one the ladder keys bridges on
            # (``_gate_identity``), so a host that stored it beside the block it
            # wrote can match exactly.
            notify(pending.kind, self._gate_identity(pending))

    async def _run_ask(self, pending: PendingRequest) -> None:
        try:
            handler = self._ask_handler
            client = self._client
            if handler is None or client is None:
                return
            question = _ask_question_from_pending(pending)
            answer = await handler([question])
            if not self._gate_reply_is_current(pending, client):
                return
            if not answer:
                return
            values = answer.get(pending.request_id) or []
            if values:
                self.preserve_viewer_gate_reply()
                try:
                    await client.ask_answer(
                        pending.request_id,
                        values[0],
                        question_index=pending.question_index,
                        **operator_ask_kwargs(client.ask_answer),
                    )
                except OperatorAuthorityRequired:
                    # The approval arm's first clause, one kind over: a refusal is
                    # the owner ANSWERING us, so it must not be read as a
                    # transport failure and must not retract anything. It
                    # continues unclaimed here, exactly as it did before the
                    # undelivered channel existed.
                    raise
                except (RuntimeError, ConnectionError) as error:
                    # The approval gate's branch, one kind over: an ask the
                    # operator answered on a viewer whose owner is gone was
                    # discarded in silence (UX round 1, U1). No transcript
                    # receipt is written for an ask, so the host's half here is
                    # the sentence, not a correction. Only the wire's own
                    # failures: a post the owner RECEIVED and ruled on (the
                    # first-answer-wins race) is not an undelivered reply, and
                    # saying so on a live pane sends the operator to fix a
                    # connection that is up (agent review round 3, A11).
                    if not self._gate_reply_reached_the_owner(client, error):
                        self._note_gate_reply_undelivered(pending, error)
                    raise
                self._gate_answered_key = self._gate_identity(pending)
        except (asyncio.CancelledError, RuntimeError, ConnectionError):
            # Same three outcomes as the approval gate above, including the
            # stop path's dead-owner post (round-6 NIT-3).
            pass
        except ValueError:
            # A ``ValidationError`` IS a ``ValueError``, and without this arm
            # one escapes the task entirely: "Task exception was never
            # retrieved" in the log and no card on the user's screen, with no
            # indication of why. `_ask_question_from_pending` repairs the one
            # skew a real owner produces; this is the backstop for a shape
            # neither it nor the model will accept, so the failure is at least
            # logged and bounded to this one gate.
            logger.warning(
                "ask gate %s could not be rendered from the owner's card",
                pending.request_id,
                exc_info=True,
            )
        finally:
            if (
                self._gate_key == self._gate_identity(pending)
                and self._gate_task is asyncio.current_task()
            ):
                self._gate_task = None

    # -- owner loss ---------------------------------------------------------

    def _on_disconnected(self, reason: str) -> None:
        overridden = self._frontend_apply_disconnect_reason
        if overridden is not None:
            # A frame the applier refused tears this socket down from the loop
            # instead of raising out of the pump; the pump's own closure reports
            # a generic reason, so substitute the one the failure named — the
            # same string the synchronous raise used to produce.
            self._frontend_apply_disconnect_reason = None
            reason = overridden
        if self._surface == "desktop":
            # C5 instrumentation, and the timestamp the NEXT dial's log reads
            # its gap against. Placed before the early returns below on
            # purpose: every way this socket can die is the same fact for the
            # churn story, including the disposal and recovery paths that bail
            # out of the rest of this method.
            self._last_drop_at = time.monotonic()
            logger.info("desktop attach socket lost for %s: %s", self._session_id, reason)
        self._fail_prompt_completion_waiters("owner connection lost while awaiting turn completion")
        self._runtime_pid = None
        if self._disposed or self._recovering:
            return
        # A disconnect that follows OUR stop request (or arrives after the
        # owner already unpublishes) is the deliberate-stop landing: the
        # session ended on purpose, so there is no owner to recover and no
        # transcript lease to win. Stay a viewer showing the cold session —
        # the same shape bare /stop leaves an owner in. The record scan in
        # `_recover_runtime` would otherwise rediscover nothing and take over.
        # The owner announced the stop on the wire before closing (the
        # ``stopping`` frame the client turns into this reason). That covers
        # the cases the local flag cannot: another TUI's /stop all, or a shell
        # `lop stop`, hitting a session THIS viewer merely watches — including
        # a session with no wakes, which leaves no on-disk marker to consult.
        if reason == MOVED_REASON:
            # THE QUEUED MOVE'S RETIREMENT, and it is deliberately NOT the
            # refresh arm below. A refresh owes a successor HERE; a move means
            # the conversation is leaving, so re-engaging from this viewer
            # would spawn a local runtime for a session mid-handoff — the
            # second-writer window INV-1 exists to close, and the race the
            # queued move's attach window is designed around (design note
            # §5.4: announce, window, then proceed; a client that could not
            # follow is disconnected, not re-engaged). Go cold WITHOUT the
            # refresh callback, and keep the destination the frame named so a
            # surface can say where it went.
            client = self._client
            self._moved_to = str(getattr(client, "moved_to", "") or "")
            self._go_cold(refresh=False)
            return
        if reason == RETIRING_REASON:
            # A planned refresh, not owner death and not a stop: the runtime
            # left so the next engage runs the build now on disk. Nothing to
            # recover — the successor does not exist yet, and chasing the
            # record for 8 s would end in "runtime exited" for a housekeeping
            # event — and nothing was interrupted (the runtime retires only
            # when idle, so there is no turn to end). Go cold NOW and tell
            # the app so it can re-engage eagerly.
            self._go_cold(refresh=True)
            return
        if reason == STOPPED_REASON:
            self._deliberate_stop = True
        if self._deliberate_stop:
            self._runtime_ready.set()  # prompts route to the stopped notice
            # A stop ENDS the turn, exactly as a death does. Without this the
            # facade reports is_streaming forever — nothing else can clear it,
            # because every other writer of that flag is fed by the owner
            # whose socket just closed — so the spinner never stops and the
            # next message routes into the steer branch, is dropped on the
            # floor, and is receipted as "steering — may stop a running tool"
            # for a step that ended (round-4 MAJOR-3/D4-1). The honest refusal lives
            # on the prompt path, and this is what lets a message reach it.
            self._end_turn_locally()
            self._notify_stopped()
            return
        self._recovering = True
        self._runtime_ready.clear()
        # Do NOT end the turn here. A dropped socket says nothing about the
        # turn: the runtime is usually still running it (a send timeout under
        # a stalled TUI loop is the common cause). Recovery decides — see
        # ``_settle_suspect_turn``.
        self._suspect_generation = self._generation if self._streaming else None
        self._recovery_task = asyncio.create_task(self._recover_runtime())

    def _end_turn_locally(
        self,
        *,
        direct: bool = False,
        aborted: bool = True,
        error: str | None = None,
        force: bool = False,
    ) -> None:
        """End an in-flight turn the owner can no longer end itself.

        All three terminal outcomes need it and none can get it from the
        owner: a killed owner factually aborted the turn, a stopped one ended
        the whole session under it, and a viewer going cold has no runtime
        left to hear from. Marked through the normal event path so no
        card/banner or attach vocabulary appears.

        ``aborted``/``error`` are the CALLER's verdict, and the cut-off work
        makes that explicit rather than leaving the default to speak for every
        case: a deliberate stop or a kill keeps ``aborted=True, error=None``
        (the shape a user's Esc produces), while a confirmed owner death passes
        ``aborted=False, error=<cut-off notice>`` so the app paints a named
        failure instead of a cancel it cannot explain.

        ``direct`` bypasses the sync buffer and hands the end straight to the
        subscribed handlers (dropping it when there are none). The go-cold
        caller needs this: a failed successor ``_dial`` leaves
        ``_ready_for_events`` False, so a BUFFERED end would sit until the
        NEXT bind's ``_finish_sync`` drained it — behind that bind's seeded
        ``AgentStartEvent`` — and would tear down the new turn it never
        belonged to. Delivered now it ends the one it does.

        UNSTAMPED (``generation=0``), never ``self._generation`` — review
        round 1, BLOCKER-1. That field is not this viewer's own turn counter:
        ``_apply_frontend_facades`` overwrites it from whatever snapshot last
        arrived, and a SUCCESSOR is a fresh runtime whose counter restarts
        (``Session.__init__`` sets 0, so its first turn is 1) while the app's
        ``EventController`` has adopted the PREVIOUS owner's generation — 6,
        or any long session's turn count. Stamping the synthesised end with
        the successor's number therefore made ``_handle_agent_end`` drop it as
        ``gen < current`` (``tui/events.py``), so the end reached the handler
        and died one layer below it: no ``TurnEnded``, and — with edit 1's
        hold in place and no wall-clock timeout by design — a band and tab
        title asserting ``working`` for the rest of the process's life. ``0``
        is the field's default and the established "unstamped: belongs to
        whatever turn is open" encoding that the controller's ``if gen:``
        branch reads, which is exactly the semantics a locally synthesised end
        wants. It applies to the buffered path for the same reason: neither
        delivery has standing to speak for the successor's numbering.
        """
        if not self._streaming and not force:
            return
        end = AgentEndEvent(aborted=aborted, generation=0, error=error)
        if error:
            # The cause rides WITH the sentence, so a consumer that only has the
            # event (the phone's projection, a log line, a test) can classify it
            # without re-parsing operator-facing prose. ``cause_from_reason``
            # inverts ``format_cut_off_notice``'s own rendering, which is what
            # keeps the two from drifting into a vocabulary nobody can read.
            from local_operator.incidents import cause_from_reason

            # NO ``or "owner-lost"`` FALLBACK. `cause_from_reason` is the
            # inverse of `format_cut_off_notice`, so an empty answer means the
            # event's error is NOT a cut-off sentence — and stamping the token
            # anyway mislabelled every other error as an owner loss. The one
            # concrete case is `_settle_suspect_turn`'s `"turn failed"`
            # placeholder for a provider error, which then carried
            # `cut_off_cause="owner-lost"` on a row that was never cut off
            # (review round 1, MINOR-3).
            end = end.model_copy(update={"cut_off_cause": cause_from_reason(error)})
            # A CUT-OFF VERDICT, and only a cut-off verdict, is also journalled
            # for every other surface rather than only painted in the frame this
            # viewer owns (UX round 2, U6). A `turn failed` placeholder carries
            # no cause — the event's error is not a cut-off sentence — so the
            # hook stays off it: this facade has no standing to publish an
            # outcome for an end it cannot name.
            if end.cut_off_cause:
                self._journal_witnessed_cut_off(cause=str(end.cut_off_cause))
        # THE STATE CHANGE IS THE CONTRACT; ONLY THE NOTIFICATION IS
        # BEST-EFFORT (review round 2, MAJOR-2). `_deliver` calls handlers
        # synchronously with no guard of its own, and
        # `EventController._handle_agent_end` does real work on this path —
        # flush, usage pricing, cost summation. When one of those raises, a
        # trailing assignment never runs and the facade reports `is_streaming`
        # True on a session that is now cold with no runtime left to clear it.
        # The caller's `try/except` cannot cover that: it catches the exception
        # OUTSIDE this method, by which point the clear has already been
        # skipped. That strands `_retire_turn_band`'s hold — the band and tab
        # title assert `working` for the rest of the process's life, with no
        # wall-clock timeout by design — and mis-routes the next message into
        # the steer branch, which is the round-4 MAJOR-3/D4-1 failure the
        # deliberate-stop comment above records.
        try:
            if direct:
                self._deliver(end)
            else:
                self._emit_or_buffer(end)
        finally:
            self._streaming = False
            self._suspect_generation = None

    def _drop_liveness_claim(self) -> None:
        """Stop claiming a live turn the owner can no longer sustain.

        ``_end_turn_locally``'s no-verdict sibling, for the one owner loss that
        must not end the turn it may not have: a REFRESH retirement
        (``RETIRING_REASON``). The contract says the runtime retires only when
        idle, and the first cut of that path merely logged when the facade
        still read ``_streaming`` — "the honest repair is the successor's
        snapshot". The 2026-10-10 incident falsified that as the ONLY repair:
        the snapshot exists only when a successor is ENGAGED, and a whole-daemon
        update declines to engage one (``DesktopSessionBridge._on_runtime_retired``
        asks ``assert_admitting``), so the claim outlived its owner for minutes —
        session 62480a153ced served ``frontend.streaming: true`` while idle, two
        operator presses were routed into the steer branch of a turn that had
        ended, and the same flag painted the stuck "thinking" indicator.

        NOT ``_end_turn_locally``, deliberately. Every shape it can deliver is
        a verdict: ``aborted=True`` is a stop the user did not make, ``error=``
        is a cut-off this seat cannot establish, and even ``aborted=False``
        claims a completion a successor turn may still be owed. What is known
        here is that NOTHING is known — the ``agent_end`` that would explain
        the claim is exactly what the retirement raced — so this drops the
        claim and nothing else: ``_streaming`` goes False (``is_streaming``
        stops lying to every host, the desktop's steer-vs-prompt predicate
        included), and the canonical mirror's ``streaming`` bit is cleared so
        viewers stop painting "thinking"/steering and the next message routes
        as a prompt — which engages a successor — instead of into a dead
        turn's steer branch. A successor that IS coming re-marks the state from
        its own snapshot (``_apply_frontend_facades``), so a genuinely live
        turn loses nothing an owner still vouches for.

        THE MIRROR INSTALL IS SILENT AND PRESERVES THE SEQUENCE, for the rule
        ``_publish_working_directory`` states: a viewer-local ``mutate`` would
        consume the owner's next sequence number and break synchronization, and
        a same-sequence notify is a delta the desktop renderer discards as
        stale (review R4). Hosts that serve a projection publish their own
        replacement — the desktop bridge does exactly that in its refresh
        callback — and every host that reads this facade directly has the
        corrected store by its next read.
        """
        store = self._frontend_store
        ref = store.state_reference() if store is not None else None
        store_streaming = bool(getattr(ref, "streaming", False))
        claimed = bool(self._streaming) or store_streaming
        if not claimed:
            return
        self._streaming = False
        if store is not None and store_streaming:
            self._flush_frontend_applies()
            store.patch_scalars(streaming=False, notify=False)
        logger.warning(
            "runtime retired for a refresh while a turn looked live; dropped the "
            "liveness claim for %s without synthesising a turn end",
            self._session_id,
        )

    def _journal_witnessed_cut_off(self, *, cause: str) -> None:
        """Journal the cut-off this viewer just witnessed, off the loop.

        WHY. The durable outcome a sidebar row reads is written by
        ``bootstrap_transcript`` — the same classifier the next boot runs — and
        until something ran it, a session whose runtime died mid-turn read
        ``Working`` and then ``Recent`` in active sessions, never ``errored``:
        the operator's requirement is literally "so at least we see it in
        active sessions as errored", and it was unmet for every session nobody
        had opened yet (UX round 2, U6). A viewer that has just DELIVERED the
        cut-off verdict is the one place that knows both that it happened and
        which directory to classify, and it is ONE classification per death —
        not the per-row orphan scan on the refresh path whose cost is the
        reason this was deferred.

        The CLASSIFIER's verdict is published, never this facade's own
        ``owner-lost`` — except where the classifier CANNOT run, which is the
        one case ``cause`` is for (review round 1, MINOR-2). Opening the same
        session runs exactly this classifier and gets ``runtime-killed`` (or the
        no-evidence sentence); two sentences for one death, depending on which
        surface you looked at, is the divergence the taxonomy exists to prevent.
        But when a record on disk still points at a live pid, the classifier's
        in-flight arm publishes NOTHING by design — it cannot tell a dead owner
        behind a recycled pid from a healthy run — so the give-up arm that ends
        a live-but-silent chase used to leave the sidebar row un-errored while
        the terminal carried a named ``owner-lost`` verdict.

        PUBLISHED PROVISIONALLY, WHICH IS WHAT MAKES THAT SAFE. The record this
        writes is ``provisional_anchor(token)``, so the live owner's real
        outcome — same token, real anchor — SUPERSEDES it
        (``AttentionStore._supersedes_provisional``), and a viewer that mistook
        a stall for a death cannot leave a wrong row behind. Meanwhile the
        surfaces a live session is showing are exactly where a provisional
        ``error`` is suppressed while it is still busy, which is why the wrong
        row cannot outrank work in progress.

        Fire-and-forget on the default executor, fully guarded, and deliberately
        so: this is a notice for OTHER surfaces, and nothing about painting this
        viewer's own verdict may wait on a transcript read or fail because the
        attention store is locked.

        ONLY A CONVERSATION THIS DEVICE HOLDS IS JOURNALLED HERE (measured
        2026-09-29, the recall strand). The construction below is NOT read-only:
        ``Transcript`` MATERIALISES the directory it is pointed at (its own
        constructor note on ``defer_materialise``), so a REMOTE viewer's
        owner-lost verdict — a session whose conversation and whose every
        reading surface live on the owner's machine — created
        ``sessions/<id>/created_at.json`` on the VIEWING device for a session it
        does not own. That corpse then sat at the recall's promote target and
        refused the only complete copy of the conversation a place to land
        (see ``network/mobility.py``'s ``_bare_remnant``, which now clears the
        shape and documents the collision). Nothing local reads a remote id's
        outcome from here — the outcome that matters is written where the
        conversation is, by the owner's own runtime — so there is nothing to
        journal; the verdict itself is still painted by the caller either way.
        """
        if self.runtime_locality == "another-machine":
            return
        try:
            from local_operator.session.attention import AttentionStore
            from local_operator.session.transcript import Transcript

            directory = self._config_dir / "sessions" / self._session_id
            store = AttentionStore(self._config_dir / "attention.db")
            transcript = Transcript(directory)
            asyncio.get_running_loop().run_in_executor(
                None, _journal_witnessed_cut_off, transcript, store, cause
            )
        except Exception:  # noqa: BLE001 — a notice must not break the verdict
            logger.debug("journalling the witnessed cut-off failed", exc_info=True)

    def _settle_suspect_turn(self) -> None:
        """Decide what a mid-turn disconnect meant, now that recovery rebound.

        A dropped socket is not an abort: the runtime is usually still running
        the turn. Called after ``_install_frontend`` has overwritten
        ``_streaming`` / ``_generation`` from the snapshot.

        * same generation still streaming — nothing to synthesise, and
          ``_finish_sync`` skips the live-event seed so in-flight tool cards
          are not duplicated. Deviation from the design's "seed
          AgentStartEvent": that handler clears ``_started_tools``, so a
          later real tool_end would miss the card and paint ⊘ interrupted.
        * generation moved, or streaming False — the turn ended while we were
          away. ``live_events`` is emptied at ``agent_end``, so synthesise
          from ``last_turn_outcome`` (additive; ``""`` from an old runtime
          keeps today's aborted synthesis).

        The ``error`` case synthesises ``last_turn_cut_off`` when the owner
        published one — the harness-authored reason sentence for a cut-off — and
        falls back to the placeholder ``"turn failed"`` otherwise. The
        placeholder is a CLASS marker, never the owner's actual diagnostic
        (review round 1, MINOR-2); the cut-off reason is different in kind: it
        is a short, bounded, harness-authored sentence, so carrying it on the
        snapshot costs one line and buys the viewer a real cause instead of
        a shrug.
        """
        suspect = self._suspect_generation
        self._suspect_generation = None
        if suspect is None:
            return
        snapshot_streaming = self._streaming
        snapshot_generation = self._generation
        if snapshot_streaming and snapshot_generation == suspect:
            self._same_live_turn = True
            return
        outcome = ""
        cut_off = ""
        store = self._frontend_store
        if store is not None:
            ref = store.state_reference()
            outcome = str(getattr(ref, "last_turn_outcome", "") or "")
            cut_off = str(getattr(ref, "last_turn_cut_off", "") or "")
        # ``force`` because ``_apply_frontend_facades`` already cleared
        # ``_streaming`` when the snapshot says the turn ended, and the
        # usual early-return would swallow the synthesised end.
        self._end_turn_locally(
            direct=True,
            aborted=outcome in ("aborted", ""),
            error=(cut_off or "turn failed") if outcome == "error" else None,
            force=True,
        )
        # A successor turn may already be live (generation moved). The
        # synthesised end is for the *suspect* turn; do not clear the
        # successor's streaming bit — ``_end_turn_locally`` always does.
        if snapshot_streaming:
            self._streaming = True
            self._generation = snapshot_generation

    async def session_was_stopped(self) -> bool:
        """True when the disconnect's cause is a DELIBERATE stop, not owner death.

        Two shapes, one meaning — the session ended on purpose, so there is
        nothing to recover:

        1. This follower issued the stop itself (``_deliberate_stop``, set in
           ``request_stop`` before the op is sent).
        2. Someone ELSE stopped the session (another TUI's ``/stop all``, a
           shell ``lop stop``) while this follower watched: the stop stamps
           ``stopped_at`` on the wake-index entry (a durable, transcript-
           derived marker — survives the owner's exit, readable before any
           reconnect), and the owner never rediscovers. Both conditions
           together are the deliberate-stop wire shape: a dead owner leaves
           the marker absent, a stopped one leaves it set.

        DECLARED on :class:`ViewerSessionProtocol` rather than kept private,
        because a host that missed the disconnect still has to tell the two
        apart: the sidebar's connect re-dials a clicked row, and an owner that
        was STOPPED never answers however many rounds are spent on it — which
        is what made "Select again to retry" an unkeepable promise on that arm
        (UX U2, round 1). ``_recover_runtime`` reads the same fact for the same
        reason, so this is one implementation rather than a second marker probe
        in the TUI.

        ITS LIMIT, stated because a caller may need to act on the absence: the
        marker is stamped by ``control._mark_wakes_dormant``, which writes
        nothing at all for a session with no wake schedules (it returns 0 on an
        absent entry — "absent-file-is-no-wakes is the store's own contract"),
        and clears on the next open. So False is "not proven stopped", not
        "proven alive"; a wake-less stop leaves no trace here and the caller
        has to fall back on what it can establish for itself.
        """
        if self._deliberate_stop:
            return True
        from local_operator.wakes import store as wake_store

        entry = await asyncio.to_thread(wake_store.read_entry, self._config_dir, self._session_id)
        if entry is None or not entry.get("stopped_at"):
            return False
        # The marker says stopped; confirm nobody re-opened it in the
        # meantime (an open clears ``stopped_at``). If an owner is live and
        # reachable, this is a re-open — recover normally.
        record, _ = await asyncio.to_thread(find_runtime_record, self._config_dir, self._session_id)
        return record is None

    async def _lost_owner_retired_for_refresh(self, lost: SessionRecord | None) -> bool:
        """Whether the owner run ``lost`` left a durable "retired for a newer build" record.

        This is the fallback for a lost ``retiring`` frame. The owner's
        ``runtime-exit.json`` (``journal.write_exit_record``) outlives the socket
        and says why the run left. Only the build-refresh exits in ``process.py``
        write a reason that starts with ``retiring``. ``rescue._exit_record_explains``
        reads the same vocabulary.

        Three conditions guard against hiding a real crash:

        * the record must cover THIS run (pid and ``started_at``), so a previous
          run's clean retirement cannot explain a later death;
        * ``requested`` must be False, because a requested exit is a stop and
          not a refresh;
        * the placement must be local, because a remote owner's exit record
          is not on this machine.

        A crash writes no record, so it still reaches the cold fallback with
        refresh=False, visibly. A move does not write a ``retiring`` reason
        either, so INV-1's "never re-engage mid-handoff" rule is kept.
        """
        if lost is None or not self._owner.placement.is_local:
            return False
        from local_operator.session.runtime import journal

        directory = self._config_dir / "sessions" / self._session_id
        try:
            record = await asyncio.to_thread(journal.read_exit_record, directory)
        except Exception:  # noqa: BLE001 — evidence must never fail recovery
            logger.debug("reading the lost owner's exit record failed", exc_info=True)
            return False
        if record is None or record.requested:
            return False
        if not record.covers_run(int(lost.pid), float(lost.started_at)):
            return False
        return str(record.reason or "").startswith("retiring")

    def _unavailable_reason(self) -> str:
        """Why this facade cannot reach its owner right now, in the user's terms.

        A DELIBERATE stop and a dropped connection are opposite facts and
        must not share one sentence: "reconnecting" tells the user to wait
        for something that is never coming back, on the one path where the
        honest answer ("it was stopped; /resume reopens it") is already
        written for the owner's own screen.
        """
        if self._deliberate_stop:
            return "this session was stopped"
        return "the runtime is reconnecting"

    def _go_cold(self, *, refresh: bool = False) -> None:
        """Unbind from a runtime that is gone, keeping the conversation.

        The viewer stays exactly as it is on screen; only its binding drops.
        ``_runtime_ready`` is SET rather than left clear because a cold viewer is
        ready — the next prompt engages a runtime through ``_ensure_bound``
        instead of waiting for one that is never coming back.

        ``refresh`` is the planned-retirement variant (``RETIRING_REASON``):
        the runtime was idle by contract when it left, so there is no turn to
        end — ``_end_turn_locally`` is skipped, which is what keeps a refresh
        from ever painting ``interrupted`` — and the REFRESH callback fires
        instead of the went-cold one, so the app re-engages rather than
        reporting "runtime exited". If the runtime lied and a turn WAS live,
        ``_end_turn_locally`` would have produced a false abort anyway; the
        successor's snapshot re-seeds whatever is actually running.

        A turn still in flight is ENDED through the event path, not merely
        flagged off (#642, UX U11). Clearing ``_streaming`` alone told the
        facade the turn was over while the app — which holds its working line,
        band and title open until an ``AgentEndEvent`` reaches it — was never
        told anything, so a viewer that went cold mid-turn held a spinner
        forever with no toast and no notice. On the common path this is the
        settlement of a *suspect* turn: ``_on_disconnected`` no longer
        synthesises an abort (a dropped socket is usually a stalled viewer,
        not a dead runtime), so go-cold is the verdict that the runtime is
        actually gone. The other case it exists for is a SUCCESSOR dying
        mid-reattach — ``_on_disconnected`` returns early while
        ``_recovering``, and ``_apply_frontend_facades`` has just re-marked
        the turn live from the successor's snapshot — which leaves
        ``_streaming`` True with nothing else on the way to clear it.
        Delivered ``direct`` for the reason on ``_end_turn_locally``: the
        failed dial left the sync buffer closed, and a buffered end would land
        on the NEXT runtime's turn instead of this one.
        """
        client, self._client = self._client, None
        self._dispose_source_domain()
        # A cold facade has no connection: frames the dead socket left queued
        # are dropped rather than delivered against state no owner vouches for.
        self._discard_frontend_applies()
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001 — teardown of a dead socket
                logger.debug("closing the lost owner connection failed", exc_info=True)
        # Guarded like the two teardown steps that bracket it (the client
        # close above, the went-cold callback below): a handler that raises —
        # `EventController._handle_agent_end` flushes, prices usage and sums
        # cost — must not propagate out of teardown and skip `_runtime_ready`,
        # which would leave the prompt path waiting on an event nothing else
        # will set (review round 1, MINOR-1).
        if refresh:
            # THE CLAIM MUST NOT OUTLIVE ITS OWNER, and this is the one owner
            # loss where nothing else repairs it: a refresh synthesises no
            # turn end, and when the daemon itself is being replaced no
            # successor either (``_on_runtime_retired`` declines), so a
            # liveness bit the retirement raced had no repair at all —
            # session 62480a153ced served ``frontend.streaming: true`` for 6+
            # minutes off exactly this window (2026-10-10 incident; see
            # ``_drop_liveness_claim``).
            self._drop_liveness_claim()
            # A viewer that ATTACHED (``connect``) rather than started cold
            # keeps the legacy "recover by taking over" contract for owner
            # DEATH — but a refresh is not a death, and taking the lease into
            # this process would make the terminal the runtime for a session
            # that retired precisely so a fresh runtime could run it. From
            # here on this facade is a viewer: it engages a successor
            # (``_ensure_bound`` is gated on this flag) and, should THAT one
            # die, goes cold rather than taking over. The `lop --resume` TUI
            # is exactly this case (design-runtime-autorefresh §1.1).
            self._can_go_cold = True
            # ``_suspect_generation`` is deliberately LEFT SET here. A refresh
            # is not a death, so no abort is synthesised: what a stale claim
            # gets is the drop above, and a successor's snapshot, when one
            # comes, re-seeds whatever is actually running
            # (``_apply_frontend_facades`` writes both flags from it). NOTE
            # that nothing on this path settles a suspect —
            # ``_settle_suspect_turn`` belongs to the recovery loop and a
            # refresh's rebind never passes through it — so the drop must
            # stand on its own.
        else:
            # OWNER DEATH, and the end must say so. Synthesising the bare
            # abort (``aborted=True, error=None``) is the exact shape a user's
            # Esc produces, so a runtime that died mid-turn painted the same
            # "interrupted" the operator's own cancel does — the bug this
            # change exists to fix, and the reason this branch names a cause
            # rather than leaving a class marker.
            #
            # Reached for a runtime this viewer can no longer hear. A deliberate
            # stop returns above and ``refresh=True`` never ends a turn, but the
            # give-up arm below ALSO arrives here for a live-but-silent owner (a
            # record is present and its pid is alive, and nothing answers), so
            # the sentence it paints says what the viewer can verify rather than
            # asserting a death it cannot establish (review round 1, MINOR-3).
            # What it must never do is paint an error over a healthy session
            # that merely dropped a socket: that case rebinds inside
            # ``COLD_FALLBACK_S`` and never reaches this branch — the autorefresh
            # design's invariant, kept.
            try:
                self._end_turn_locally(
                    direct=True,
                    aborted=False,
                    error=format_cut_off_notice("owner-lost"),
                )
            except Exception:  # noqa: BLE001 — a viewer notice must not break teardown
                logger.debug("ending the in-flight turn on go-cold failed", exc_info=True)
            # Belt for the case ``_end_turn_locally`` early-returns on
            # ``not _streaming``: a suspect recorded at the drop must not
            # outlive the verdict that the runtime is gone.
            self._suspect_generation = None
        self._runtime_ready.set()
        callback = self._refresh_callback if refresh else self._went_cold_callback
        if callback is None:
            return
        try:
            callback()
        except Exception:  # noqa: BLE001 — a viewer notice must not break teardown
            logger.debug("%s callback failed", "refresh" if refresh else "went-cold", exc_info=True)

    def set_local_cwd_callback(self, callback: Callable[[str], Any] | None) -> None:
        """Told when a move installs a locally accepted directory.

        Installed by the DESKTOP bridge, and the reason it exists rather than
        the facade publishing for itself: a local replacement carries the
        owner's UNCHANGED epoch/sequence, so emitting it as an ordinary
        ``frontend.update`` delta is discarded by the renderer's own stale-delta
        check (review R4 — reproduced against the shipped reducer). The desktop
        therefore negotiates an explicit ``frontend.replace`` frame and the
        bridge publishes it through its own outer cursor, while this facade
        installs the state silently. With no callback set (a TUI viewer, a
        headless host) the in-process subscribers get the notification they
        always got.
        """
        self._local_cwd_callback = callback

    @property
    def supports_exclusive_move(self) -> bool:
        """Whether the bound owner can retire under the exclusivity fence.

        Asked BEFORE a move mutates anything (``_move_session``), because an
        owner too old to know the ``exclusive`` field would ignore it and retire
        unguarded — leaving a sibling facade to engage a successor from its own
        stale cwd. False means refuse with update guidance; it never means "fall
        back to a plain retire".

        TRUE WHEN COLD, and that is not a loophole: a cold viewer has no owner to
        retire, so there is no sibling engage to race and nothing for the fence
        to protect. Answering False here would refuse the feature's PRIMARY case
        ("change directory at the start of a session") on every backend; the
        bound branch of ``_apply_working_directory`` is where the capability is
        actually required.
        """
        client = self._client
        if client is None or not client.connected:
            return True
        return bool(getattr(client, "supports_exclusive_move", False))

    @property
    def pending_move_cwd(self) -> str:
        """The destination a cwd-move ``retiring`` frame named, while it is pending.

        Set by :meth:`_on_retiring_frame` and cleared the moment ``_ensure_bound``
        adopts it into ``_cwd``. Read by the HOST at the instant the retirement
        lands (the refresh callback), which is the only point where the
        destination is still knowable and a notice is still worth painting: a
        cwd-move departure reaches the host as an ordinary retirement, so without
        this the session restarted in a new directory and said nothing (UX round
        1, U3). Empty for every other departure.
        """
        return self._pending_frame_cwd

    def set_refresh_callback(self, callback: Callable[[], Any] | None) -> None:
        """Told when the runtime retired itself for a newer build.

        The viewer re-engages at once (``OperatorApp._on_runtime_refreshed``);
        the conversation is untouched and no notice is painted — the band's
        ``starting…`` state covers the ~1 s the re-engage takes.

        NOT told for a MOVE's retirement: that departure arrives as
        ``MOVED_REASON`` and goes cold through ``set_went_cold_callback``
        instead, because a re-engage would spawn a runtime for a session that
        is leaving (see ``_on_disconnected``).
        """
        self._refresh_callback = callback

    def set_owner_view_callback(self, callback: Callable[[bool], None] | None) -> None:
        """Told ``True`` when the owner's stream is synced, ``False`` when it refuses view.

        For a front end that keeps its own copy of what this facade delivered
        (the desktop bridge): these are the two moments that copy's standing
        changes. A dropped connection is neither, and is not reported here.
        """
        self._owner_view_callback = callback

    def _note_owner_view(self, live: bool) -> None:
        if self._owner_view_callback is None or self._disposed:
            return
        try:
            self._owner_view_callback(live)
        except Exception:  # noqa: BLE001 — a front end's bookkeeping must not break a bind
            logger.debug("owner view callback failed", exc_info=True)

    @property
    def moved_to(self) -> str:
        """The device a move took this conversation to, or ``""``.

        Set when a ``retiring`` frame carrying ``reason: "moved"`` reaches
        this viewer (delivered during the move's attach window, before the
        socket closes); persists on the cold viewer so a surface opened after
        the move can name the destination. The UI slice renders it; the core
        promises only that it is remembered in the same step that refuses to
        re-engage locally.
        """
        return self._moved_to

    def set_drain_callback(self, callback: Callable[..., Any] | None) -> None:
        """Told when the runtime announces a departure that is REFUSING work.

        Fired from the ``retiring`` frame itself, so the operator hears it
        ~26 s before the socket closes rather than after — and only when the
        frame says ``draining``, because the idle handover refuses nothing and
        announcing it would put a row on every ordinary refresh (the case
        ``OperatorApp._on_runtime_refreshed``'s docstring used to assert from
        the viewer's own now-cold state; QA round 3, Q-1 measured that probe
        reading True for both hands). Fired on the client's reader task, so a
        widget-touching host marshals as it does for every other callback here.

        ``callback`` receives the frame's ``leaving`` phrase — the trigger's own
        words, read off the frame's ``reason``/``to`` when a runtime older than
        the key sends none — because the two triggers are not interchangeable in
        a sentence a person reads (design round 3, D6: the signal trigger used to
        be painted with the build's notice; design round 4, D9: the frames that
        carry no key at all). Only a frame that establishes NEITHER trigger
        reaches the host as ``""``.

        ``updating`` (the window's build pair) is passed as a KEYWORD and only to a
        callback that accepts it — see :func:`_accepts_updating`. A host written
        against the one-argument contract keeps receiving every phrase it used to.
        """
        self._drain_callback = callback
        self._drain_callback_takes_updating = _accepts_updating(callback)

    def _on_retiring_frame(self, frame: Mapping[str, Any]) -> None:
        """A ``retiring`` frame arrived; act on it while the runtime is alive.

        The frame is additive three times over: a runtime older than the ``draining``
        field is therefore read as the idle handover, which is the pre-change
        behaviour and paints nothing, a runtime older than ``leaving`` has its
        trigger read off the frame's ``reason``/``to`` by
        :func:`types.drain_phrase_for_frame`, and a runtime older than ``updating``
        has no window to announce — an idle handover from it is as silent as it was
        before this key existed.

        THAT SECOND FALLBACK USED TO CLAIM MORE THAN IT KNEW. It handed the host
        ``""`` on the grounds that an absent phrase is "the build handover, the
        only departure it announces at all" — true of a runtime from ``main`` or
        a release, where the stale-build path is the sole ``draining=True``
        caller, and FALSE of this branch's own intermediate builds, which
        announce both triggers with no phrase and so handed a signalled runtime
        the build sentence (design round 4, D9; agent review round 4, MAJOR-1).
        The frame's own words are on the wire in every one of those builds, so
        they decide; a frame that names neither trigger still yields ``""``, and
        the host paints the sentence that is true of any drain.
        """
        pending_cwd = str(frame.get("cwd") or "")
        if pending_cwd:
            self._pending_frame_cwd = pending_cwd
        if not frame.get("draining") and not frame.get("updating"):
            return
        callback = self._drain_callback
        if callback is None:
            return
        try:
            # The derivation sits INSIDE the guard rather than above it: this
            # method's stated contract is that a viewer failing to speak cannot
            # break the pump, and a call outside the ``try`` is one that could
            # (agent review round 5, NIT-1). The client remembers the same phrase
            # for the refusals it decodes, from the same helper — see
            # ``AttachClient._raise_for_reply_error``.
            #
            # ``updating`` RIDES ALONGSIDE THE PHRASE rather than through it. The
            # idle handover announces with ``draining=False`` — it is not draining
            # anything, it is moving — so before this key it never reached the host
            # at all, and the one handover that QUEUES the operator's message was
            # the one they were told nothing about (``types.UPDATING``).
            #
            # PASSED ONLY WHEN THE CALLBACK CAN TAKE IT (agent review round 1, NIT 3).
            # The call sits inside a blanket ``except Exception``, so a host whose
            # callback predates the keyword would take a ``TypeError`` there and lose
            # the ENTIRE notice — including the drain sentence it used to get — with
            # nothing but a ``logger.debug`` to show for it. A one-argument host now
            # gets the phrase and no window, which is exactly the pre-change behaviour.
            phrase = drain_phrase_for_frame(frame)
            if self._drain_callback_takes_updating:
                callback(phrase, updating=str(frame.get("updating") or ""))
            else:
                callback(phrase)
        except Exception:  # noqa: BLE001 — a viewer notice must not break the pump
            logger.debug("drain callback failed", exc_info=True)

    def runtime_idle(self) -> bool:
        """Whether the bound runtime is doing nothing a refresh would lose.

        Read off the canonical snapshot rather than asked over the wire, so
        the build-skew seam can decide synchronously whether to REQUEST a
        refresh (idle) or paint the busy notice (not idle). The runtime is
        the authority — ``refresh_if_idle`` re-asks ``may_refresh`` — and
        this is only the viewer's best reading: streaming, a running job, or
        a parked gate each mean "busy". A cold viewer is not idle; it has no
        owner to refresh.
        """
        if self.is_cold or self._streaming:
            return False
        store = self._frontend_store
        if store is None:
            return False
        # One frozen canonical snapshot, no public clone: the clone copied
        # every job/usage/trajectory row on the caller's thread just to ask
        # these three questions (53.8 ms p50 at 600 jobs, 212.7 ms at 1000).
        # Keeping one reference preserves the old single-snapshot semantics.
        state = store.state_reference()
        if state.streaming or state.pending_gate is not None:
            return False
        return not any(str(getattr(job, "status", "")) == "running" for job in state.jobs)

    async def request_refresh(self) -> str:
        """Ask the bound runtime to retire now if idle and stale; see
        ``AttachClient.request_refresh``. Never raises: every failure means
        "the runtime stays", which the reaper's own check repairs within
        ``BUILD_CHECK_S + BUILD_SETTLE_S + stagger``."""
        client = self._client
        if client is None or not client.connected:
            return "kept: no runtime attached"
        ask = getattr(client, "request_refresh", None)
        if not callable(ask):
            return "kept: client cannot ask for a refresh"
        try:
            return str(await cast(Callable[[], Awaitable[str]], ask)())
        except Exception as exc:  # noqa: BLE001 — the reaper is the fallback
            # An owner too old to know the op answers the unknown-op error;
            # that is the honest "kept" for a runtime predating the refresh.
            logger.debug("refresh request failed", exc_info=True)
            return f"kept: {exc}"

    def set_went_cold_callback(self, callback: Callable[[], Any] | None) -> None:
        """Told when the runtime went away and no successor arrived.

        The viewer paints "runtime exited" on its band; the conversation is
        still readable and the next message starts a fresh runtime.
        """
        self._went_cold_callback = callback

    def _notify_stopped(self) -> None:
        """Tell the app once that this viewer's session ended deliberately.

        Fired exactly once per facade: the two recognition points (the
        owner's announcement on the wire, and the wake-marker inference)
        both route here, and either may run first.
        """
        if self._stopped_announced:
            return
        self._stopped_announced = True
        # TWO ENTRY POINTS, and only one of them has already ended the turn.
        # ``_on_disconnected``'s deliberate-stop branch calls
        # ``_end_turn_locally()`` immediately before this, so the call here is
        # a no-op for it (no ``force``, and ``_streaming`` is already False).
        # The path this exists for is the wake-marker inference inside
        # ``_recover_runtime``, which never passed through that branch and would
        # otherwise leave the suspect turn open forever. Do NOT add ``force``
        # here without splitting the two callers: it would double-end the
        # first one (review round 1, MINOR-1).
        self._end_turn_locally(direct=True)
        callback = self._stopped_callback
        if callback is None:
            return
        try:
            callback()
        except Exception:  # noqa: BLE001 — a viewer notice must not break teardown
            logger.debug("stopped-session callback failed", exc_info=True)

    async def _recover_runtime(self) -> None:
        if self._deliberate_stop:
            # The disconnect came from the stop this follower issued (or that
            # landed while it watched): the session is cold, not orphaned.
            # Nothing to recover — the transcript stays on screen and
            # /resume (or a peer's /resume) is the way back. A takeover here
            # would win the lease, republish a live record for a session the
            # user just stopped, and let a later `lop stop --all` SIGTERM
            # this terminal for a record it never made.
            self._runtime_ready.set()  # prompts route to the stopped notice
            return
        # The run that was lost. Captured before the loop, because a dial
        # inside the loop replaces ``_runtime_record`` with whatever it found.
        lost_run = self._runtime_record
        delay = 0.1
        # Under the viewer model, owner loss has a THIRD outcome beside
        # "reattached" and "took over": the runtime exited and no successor is
        # coming, which is the ordinary end of a run-to-completion runtime and
        # not a failure at all. After this long without a record the viewer
        # stops chasing one and goes cold — the transcript stays on screen and
        # the next message engages a fresh runtime. Without a bound the loop
        # would redial forever against a session nobody is running.
        cold_deadline = time.monotonic() + COLD_FALLBACK_S
        # READ ONCE HERE, DELIBERATELY, and not re-derived per pass. A deadline
        # recomputed inside the loop is a deadline that resets every pass and
        # therefore never fires — the exact never-terminates shape this bound
        # exists to remove. The cost is that monkeypatching the constant after
        # the loop has started does not reach a running recovery, which is
        # correct: the constant is static in production, and a live change to a
        # bound already being waited on has no defined meaning (review round 1,
        # R4).
        # ONE BOUND FOR EVERY ARM THAT HAS NOT PRODUCED A USABLE RUNTIME, and it
        # is the cold one. There used to be a second, longer deadline here
        # (``RECOVERY_GIVE_UP_S``, 90 s = two heartbeat timeouts) for the
        # LIVE-BUT-SILENT owner — a record found on every pass, the socket
        # accepting, the canonical sync never landing — scoped by a
        # ``record_seen`` sighting so it could not fire for a genuinely dead
        # owner, and a third condition for the takeover arm that cannot run.
        #
        # The longer bound was the WRONG twenty seconds to be strict about.
        # Whatever the registry would eventually conclude about that owner, the
        # VIEWER has already concluded it here: the cold deadline below is where
        # the in-flight turn is ended with a named ``owner-lost`` cut-off. The
        # 90 s then bought 82 more seconds of ``_recovering``, which refuses
        # every mutation seam and parks ``prompt`` on ``_runtime_ready`` with
        # nothing on screen — measured with a discoverable-but-silent owner, the
        # verdict landed at t+8.1 s, the user typed at t+8.6 s and the message
        # was served at t+50.4 s (UX round 1, U2).
        #
        # It bought no chase either: the exit is COLD AND REBINDABLE
        # (``_give_up_recovery`` sets ``_can_go_cold`` before ``_go_cold``), so
        # the released caller re-dials the very same record through
        # ``_ensure_bound`` and a released prompt is served or reports its
        # failure. A successor that IS coming is still caught — by the
        # give-up's own REBIND, not by this loop, and that distinction is
        # measured rather than rhetorical (review round 2, MINOR-2). The
        # deadline is tested at the top of a pass and ``paced()`` parks the
        # loop AT it, so a successor that publishes inside the final sleep is
        # never dialled from here: with the bound monkeypatched to 0.5 s and a
        # record appearing at t+0.49 s, the loop released at 0.506 s having
        # dialled that record ZERO times. What catches it is the released
        # caller's next action, which re-enters through ``_ensure_bound``
        # against the very same record. An earlier draft of this comment
        # claimed the loop itself reattached "the moment a record it can use
        # appears", which the boundary case falsifies. The early release
        # cannot double-bind or double-spawn because ``engage_runtime``
        # short-circuits on a discoverable record and otherwise waits rather
        # than spawning while a live pid holds the lease.

        def paced(seconds: float) -> float:
            """``seconds``, shortened so the loop wakes AT the cold deadline.

            The deadline is checked at the top of a pass, so a pass that slept
            ``delay`` past it reported the cut-off one sleep late: measured at
            9.4 s against ``COLD_FALLBACK_S`` of 8.0 on the watched SIGKILL,
            with this cap in place 8.01 s. (Both figures run from the KILL; the
            loop's deadline starts when it notices the drop, so the residual
            hundredth is the notification lag, not the pacing.) The sleep is
            otherwise untouched: once the deadline is behind us the original
            pacing returns, because a bound that yielded a zero sleep would turn
            the chase into a hot loop against the registry.
            """
            remaining = cold_deadline - time.monotonic()
            return min(seconds, remaining) if remaining > 0 else seconds

        def _refresh_for_retired_owner() -> None:
            """The exit-record refresh arm, shared by the per-pass check and the deadline.

            One body so the deadline's last look (agent review round 1 of
            #3797, m2) cannot drift from the pass that normally takes it.
            """
            logger.info(
                "owner of %s retired for a newer build (exit record); "
                "refreshing instead of recovering",
                self._session_id,
            )
            self._suspect_generation = None
            # Cleared before ``_go_cold`` so the refresh callback's engage
            # sees the same state as the frame path, where recovery never
            # started.
            self._recovering = False
            self._go_cold(refresh=True)

        try:
            while not self._disposed:
                if time.monotonic() >= cold_deadline:
                    # ONE LAST LOOK AT THE EXIT RECORD before any give-up. The
                    # per-pass check below runs after this branch, so a record
                    # the owner wrote during the final paced sleep was never
                    # read and the viewer went cold with refresh=False — no
                    # successor engaged (agent review round 1 of #3797, m2).
                    # Read once, here; no deadline is widened.
                    if await self._lost_owner_retired_for_refresh(lost_run):
                        _refresh_for_retired_owner()
                        return
                    if self._can_go_cold:
                        logger.info(
                            "no runtime for %s after %.0fs; the viewer is going cold",
                            self._session_id,
                            COLD_FALLBACK_S,
                        )
                        self._go_cold()
                        return
                    # The LEGACY attach surface does not go cold at the FIRST
                    # branch above because the flag is not set for it — it is set
                    # only where the caller asks for the viewer contract (the
                    # desktop surface and ``connect(viewer=True)``, which is what
                    # the sidebar's speculative lease builds) — and the legacy
                    # contract is to keep chasing a successor. It reaches a cold
                    # state HERE, through ``_give_up_recovery``, at the same
                    # bound. That comment used to say this surface had "no cold
                    # state to fall into" at all, which is how the forever-latch
                    # survived review.
                    #
                    # The turn must still reach a verdict: with the abort
                    # deferred to recovery, a genuine owner death whose takeover
                    # keeps failing (lease held by another follower, or any
                    # raise — both retry forever by design) left the working line
                    # spinning with nothing able
                    # to clear it. That is strictly worse than the false
                    # "interrupted" this PR removes — review round 1,
                    # BLOCKER-1. The same ``COLD_FALLBACK_S`` bound applies:
                    # after this long with no runtime the turn is CUT OFF, and it
                    # says so with a named cause rather than with the bare abort a
                    # user's Esc produces. ``_end_turn_locally`` clears
                    # ``_suspect_generation``, so this fires at most once and the
                    # retry loop continues underneath it.
                    #
                    # THIS IS THE ARM THE OPERATOR'S REPORT LANDS ON, which is why
                    # it needs the verdict as much as ``_go_cold`` does. The
                    # owner-death branch there carries it, and it is reachable
                    # only when the flag holds — set by the desktop surface and by
                    # ``connect(viewer=True)``, the sidebar's speculative lease,
                    # while every OTHER ``connect()`` caller (``/resume``, the
                    # startup attach, ``session_factory``) leaves it unset and
                    # therefore arrives here instead. Measured on this head: a
                    # SIGKILLed runtime painted ``interrupted ⊘`` with no notice,
                    # no reason and durable state still ``kind=None`` at t≈98 s,
                    # byte-identical to the user's own cancel (QA round 1, Q-1; UX
                    # U1).
                    if self._suspect_generation is not None:
                        logger.info(
                            "no runtime for %s after %.0fs; ending the in-flight turn",
                            self._session_id,
                            COLD_FALLBACK_S,
                        )
                        self._end_turn_locally(
                            direct=True,
                            aborted=False,
                            error=format_cut_off_notice("owner-lost"),
                        )
                    # ...and AFTER that verdict, the loop itself must reach one.
                    # Ending the turn left ``_recovering`` set, and the other
                    # exits are the cold branch above (unreachable here) and the
                    # takeover in the ``else`` below — which a LIVE BUT SILENT
                    # owner never reaches, because a record is found on every
                    # pass, and which `lop`'s own TUI cannot reach either, since
                    # ``cli.py`` wires a takeover factory whose body raises BY
                    # CONSTRUCTION (a terminal must never win the transcript
                    # lease). Measured on ``main`` (95fccacda): a watched SIGKILL
                    # left ``_recovering`` latched and the next message accepted
                    # and never served, the band spinning with a live clock at
                    # 242 s and counting, with no error, no timeout and no advice
                    # (UX round 2, U7).
                    #
                    # So the loop stops claiming a chase it cannot finish, on the
                    # SAME bound for every arm. No record at all, a record this
                    # viewer cannot use, a record that never answers, and a
                    # takeover that never runs are ONE class from the user's
                    # seat: no runtime this viewer can use. Each arm used to
                    # carry its own deadline and its own scoping rule
                    # (``record_seen``, ``takeover_attempts`` /
                    # ``takeover_progress``), which is how the surface the
                    # operator actually uses ended up with no reachable exit.
                    #
                    # An IN-FLIGHT takeover is untouched by this: the deadline is
                    # checked at the top of a pass, and a factory that is still
                    # working is inside its own await, so a slow-but-real
                    # takeover still completes and returns above.
                    #
                    # Going cold here does not weaken the chase contract, which
                    # is written for a DEAD owner and is vacuous for a live one:
                    # ``acquire_session_lease`` raises ``SessionLeaseHeldError``
                    # unless the holder is proven dead OR UNVERIFIABLE — the
                    # premise an earlier revision of this comment got wrong — so a
                    # live owner cannot be taken over even if this arm did reach
                    # the factory. Nor does it engage a second runtime for a
                    # session that has one: ``engage_runtime`` short-circuits on a
                    # discoverable record and, failing that, waits rather than
                    # spawning while a live pid holds the lease.
                    # ``_takeover_factory`` stays armed for a LATER genuine
                    # death — a subsequent owner loss re-enters this loop and,
                    # with the record gone by then, takes the else-branch exactly
                    # as it always has.
                    self._give_up_recovery(
                        after=COLD_FALLBACK_S,
                        because="no runtime this viewer could use appeared",
                    )
                    return
                # A stop by someone else while we watched: the transcript's
                # ``stopped_at`` marker plus no live owner is the deliberate
                # shape. Read it once at the top of each pass — cheap (one
                # small file, threaded) and it is what keeps the takeover
                # from resurrecting a session a kill switch just ended.
                if not self._deliberate_stop and await self.session_was_stopped():
                    self._deliberate_stop = True
                    self._runtime_ready.set()  # prompts route to the stopped notice
                    self._notify_stopped()
                    return
                if await self._lost_owner_retired_for_refresh(lost_run):
                    # A planned refresh whose ``retiring`` frame never reached
                    # this viewer (a reset overtook it; see
                    # ``attach_client._ANNOUNCED_REASONS``). Take the same arm the
                    # frame would have taken in ``_on_disconnected``: no turn
                    # verdict, refresh callback, and the app engages the successor.
                    # Without this the loop finds no record and goes cold
                    # with refresh=False after COLD_FALLBACK_S, and nothing
                    # engages a successor.
                    # Checked on EVERY pass, not once: the owner writes
                    # its exit record on its way out, which can be after the socket
                    # dropped.
                    _refresh_for_retired_owner()
                    return
                # A PEER-HELD SESSION ASKS THE OWNER SEAM, as the read attach already
                # does (``locate`` above): a scan of THIS machine's run directory
                # answers "no runtime" for a session a peer holds, so a remote viewer
                # whose link dropped went cold after COLD_FALLBACK_S even when the
                # link came back inside it (2026-10-21). A LOCAL session keeps the
                # direct registry read — the module-level name is the seam this
                # loop's recovery contract is pinned through.
                if self._owner.placement.is_local:
                    record, _ = await asyncio.to_thread(
                        find_runtime_record, self._config_dir, self._session_id
                    )
                else:
                    record, _ = await asyncio.to_thread(self._owner.locate)
                if (
                    record is not None
                    and record.protocol >= 5
                    and FRONTEND_CAPABILITY in record.capabilities
                ):
                    try:
                        pending_sync = await self._dial(record)
                    except (ConnectionError, OSError, TimeoutError):
                        # ``_dial`` closes the client it built on every raise
                        # path and installs ``self._client`` only as its last
                        # statement, so a failed redial leaks no socket. What it
                        # DOES leave is the identity it stamped on entry:
                        # ``_runtime_pid = record.pid`` (and a pending
                        # ``_frontend_future``) for a runtime this viewer never
                        # attached to. That outlives the pass — ``_go_cold``
                        # does not clear it either — so a viewer that never
                        # bound reports ``runtime_pid`` as a live pid where the
                        # property promises None while cold, and
                        # ``take_unannounced_cleanup`` reads that pid to decide
                        # whether THIS viewer owns the cleanup notice: a stale
                        # match claims another runtime's notice and blanks the
                        # terminal that should have shown it (review round 1,
                        # F3). Discarding here keeps the whole loop on one
                        # rule — a pass that did not bind leaves no trace of
                        # the runtime it tried.
                        self._discard_rejected_client()
                        await asyncio.sleep(paced(delay))
                        # ``_RECOVERY_DIAL_CAP_S``, not the 0.5 this loop shared
                        # with ``_bind_under_lock``: the ``continue`` below
                        # skips the sleep at the bottom of the loop, so this is
                        # the only pacing on the dial-failure path and it is the
                        # one that can storm attach slots. The two shapes have
                        # deliberately diverged; see the constant.
                        delay = min(delay * 1.7, _RECOVERY_DIAL_CAP_S)
                        continue
                    try:
                        # BLOCKED envelope, NOT the generous backstop — a
                        # deliberate divergence from the design note, which
                        # filed recovery under "background, nobody waiting".
                        # It is not: ``_recovering`` is set for the whole of
                        # this loop, and it refuses prompts, `/fork`, `/model`
                        # and the rest with "session is reconnecting". Holding
                        # that for the 120 s backstop would make the TUI
                        # unusable for two minutes, and it would also starve
                        # this loop's OWN ``cold_deadline`` (checked at the top
                        # of each pass) of the chance to fire.
                        #
                        # Going cold is not a failure here and is strictly the
                        # better outcome: the transcript stays on screen and
                        # the next prompt engages through ``_ensure_bound``,
                        # which will rediscover this very record and bind to it
                        # with a retry. So the short envelope loses nothing and
                        # keeps ``COLD_FALLBACK_S``'s contract intact.
                        frontend = await self._await_frontend(
                            pending_sync, timeout=FRONTEND_SYNC_BLOCKED_S
                        )
                        self._install_frontend(frontend.snapshot, publish=True)
                        # ONE threaded parse feeds both the gap replay and the
                        # history bind: reconnect must not re-parse the file on
                        # the event loop (review round 3, MAJOR-2 — a 60 MB
                        # transcript stalled it ~90 ms) and must not parse it
                        # twice. The replay must still run BEFORE the bind:
                        # ``_bind_history`` seeds the painted-id set from every
                        # durable row it adopts, so binding first would mark
                        # the gap rows painted before their delta was ever
                        # emitted — recovery then "succeeds" with the rows in
                        # ``history()`` but never on screen (U6, review round
                        # 2). The replay claims exactly the durable ids this
                        # follower has not painted; the bind afterwards brings
                        # ``_history`` to the same point and the live seed
                        # dedupes against the ids the replay just claimed (M4).
                        if self._display_window_requested and frontend.display_history is not None:
                            await self._load_frontend_history(frontend)
                        elif self._skip_local_history_replay and self._owner.placement.is_local:
                            await self._recover_local_skipped_history(frontend)
                        else:
                            # A DEFERRED COLD FACADE HAS PAINTED ROWS IT NEVER
                            # RECORDED. Deferral leaves ``_history`` and the
                            # painted-id set (``_message_events``) empty until the
                            # first bind hydrates them, while the viewers already
                            # painted the journal from snapshot pages. Recovery is a
                            # bind too, and the windowed branch above hydrates via
                            # ``_load_frontend_history``; this branch did not, so
                            # ``_replay_durable_suffix`` saw zero painted ids and
                            # replayed the WHOLE journal as one "gap" delta. A
                            # prompt sent while a cold big session warmed (503
                            # ``runtime_unreachable``, then this loop) published a
                            # ~37 MB ``history_delta`` of 19,200 already-painted
                            # rows (QA Q2 on #4012), past every viewer's 8 MiB
                            # queue. Hydrating first seeds the painted set the way
                            # an eager cold open does, so the replay below carries
                            # only rows that became durable after the paint.
                            await self.hydrate_deferred_history()
                            # The hydrate seeded ``_cold_painted_ids`` for
                            # ``_load_frontend_history``'s cold-gap replay, which
                            # this branch never runs: the suffix replay below IS
                            # the gap measurement. Left set, a later
                            # ``_load_frontend_history`` on this facade (a
                            # degraded resync, a late windowless sync) would
                            # measure against the stale set and re-emit rows
                            # painted live after this recovery (#4023 R1-m1).
                            self._cold_painted_ids = None
                            history = (
                                await self._read_transcript(through_id=frontend.live_cursor)
                                if frontend.live_cursor is not None
                                else await self._read_transcript()
                            )
                            self._replay_durable_suffix(history)
                            self._bind_history(
                                history,
                                frontend.live_cursor,
                                drop_history_duplicates=False,
                            )
                        # After the snapshot is installed AND the bind held:
                        # ``_apply_frontend_facades`` overwrote ``_streaming``
                        # / ``_generation`` from the snapshot, so the
                        # comparison is against the runtime's current turn.
                        # Must run AFTER the transcript bind — a raise above
                        # would otherwise consume ``_suspect_generation`` and
                        # the next retry would have nothing to settle.
                        self._settle_suspect_turn()
                        self._finish_sync()
                        return
                    except (ConnectionError, OSError, TimeoutError):
                        # The runtime answered but its state was refused (or
                        # the sync never came). The dialled client must not
                        # survive into the next pass: it would sit connected
                        # on the runtime, make ``is_cold`` lie, and be joined
                        # by another on every retry. See
                        # ``_discard_rejected_client``.
                        self._discard_rejected_client()
                else:
                    try:
                        local = await self._takeover_factory()
                    except SessionLeaseHeldError:
                        # Another follower won the kernel-arbitrated stale
                        # recovery lock. Back off and re-dial on the next pass:
                        # its fresh registrant record is what this loop is
                        # waiting for, and the SAME cold deadline above bounds
                        # the wait.
                        #
                        # WHAT A LEASE HOLDER ACTUALLY PROVES (review round 1,
                        # MINOR-1 — an earlier comment here, and the PR body,
                        # asserted "a live process", which is not what the
                        # exception means). ``SessionLeaseHeldError`` is raised
                        # for "another live OR UNVERIFIABLE process"
                        # (``session_lease.py``): ``_pid_state`` returns
                        # ``"uncertain"`` for any unexpected ``OSError``, the
                        # legacy ``.session.pid`` mirror raises merely because a
                        # pid is NOT DEAD, and an unreadable claim raises with
                        # ``pid=None``. None of those implies a process that will
                        # ever publish a record — a LEGACY claim (no birth fields,
                        # written by an older build), or a candidate publishing an
                        # unattachable one (protocol < 5, no
                        # ``FRONTEND_CAPABILITY``), reaches this raise forever.
                        #
                        # A RECYCLED PID USED TO BE ON THAT LIST AND IS NOT ANY
                        # MORE (2026-09-21). The claim now records the birth token
                        # of the process that wrote it
                        # (``procstate.same_birth``), so a pid the kernel has
                        # handed to a stranger proves the WRITER gone: the raise
                        # is not reached, the claim is recoverable, and the engage
                        # path spawns instead of waiting out its deadline. What
                        # remains here is the cell above — a claim carrying no
                        # identity, where this build cannot tell and so must not
                        # take the claim.
                        #
                        # That shape used to latch the facade indefinitely,
                        # because this raise was counted as PROGRESS and
                        # progress disabled the give-up arm. It does not any
                        # more: the deadline is evaluated at the top of every
                        # pass and does not consult this flag, so an unprobeable
                        # holder is bounded exactly like every other arm — and
                        # the release is rebindable, so if that holder IS alive
                        # and eventually publishes, the next action re-dials it.
                        logger.debug(
                            "remote takeover: another follower holds the lease for %s",
                            self._session_id,
                        )
                    except Exception:
                        logger.debug("remote takeover attempt failed", exc_info=True)
                    else:
                        callback = self._takeover_callback
                        if callback is not None:
                            # Takeover means the owner is gone and the turn did
                            # NOT complete, so the synthesised end names that
                            # rather than carrying the bare abort a user's Esc
                            # produces. The same shape this loop's cold arm passes,
                            # so the two ways of losing an owner cannot disagree
                            # about what losing one looks like; a DELIBERATE stop
                            # never reaches here, because the stop check returns
                            # earlier in the pass. Synthesise before the app
                            # disposes this facade, or the working line never
                            # learns.
                            self._end_turn_locally(
                                direct=True,
                                aborted=False,
                                error=format_cut_off_notice("owner-lost"),
                            )
                            result = callback(local)
                            if inspect.isawaitable(result):
                                await result
                            self._takeover_target = local
                            self._runtime_ready.set()
                            return
                        # Adoption normally installed the callback before a
                        # disconnect can happen; if it did not, avoid leaking
                        # the writer lease we just won.
                        await local.dispose()
                await asyncio.sleep(paced(delay))
                delay = min(delay * 1.7, 0.5)
        finally:
            self._recovering = False

    def _give_up_recovery(self, *, after: float, because: str) -> None:
        """Stop chasing an owner that cannot be reached, and stay REBINDABLE.

        The single exit for every arm that has not produced a usable runtime
        within the cold window: no record at all, a record this viewer cannot
        use, a record that never answers, and a takeover arm that cannot run in
        this viewer (``_takeover_factory`` raising on every pass — UX round 2,
        U7). One method rather than a copy per branch, because the ordering rule
        below is load-bearing and a second copy is how it gets forgotten.

        ``after`` is the bound that expired, and it is only logged: the bound
        differs per arm at most in which constant is named, and the log line is
        what lets a reader tell which arm released the facade without reading
        the source.

        LOAD-BEARING, and it must precede ``_go_cold``: ``_ensure_bound``
        returns immediately when ``_can_go_cold`` is False, so clearing
        ``_recovering`` while leaving that flag unset would produce a viewer that
        reports ``is_cold`` and can NEVER bind again — a silent no-op in place of
        today's honest refusal, which is the worse bug. Mirrors the refresh arm
        of ``_go_cold``, which flips the same flag with the same reasoning: from
        here on this facade is a viewer.

        The terminal state is COLD AND REBINDABLE, not failed: the transcript
        stays on screen, ``_runtime_ready`` is set, and the next action engages
        through ``_ensure_bound``. No user-facing copy is added for the state
        itself, because it would have to describe where the user is not: they
        see either the named cut-off verdict already painted above them (when a
        turn was live) or, for an idle owner death, the ordinary cold session
        the next message starts a fresh runtime from.
        """
        logger.info(
            "giving up recovery for %s after %.0fs: %s; unbinding — the "
            "conversation stays and the next action reconnects",
            self._session_id,
            after,
            because,
        )
        self._can_go_cold = True
        # BELT, not a live repair: verified unreachable with a stamped pid
        # today, because this check runs at the TOP of a pass and every way the
        # previous pass could fail (failed dial, refused sync, timeout) routes
        # through ``_discard_rejected_client``, which clears it. It is kept
        # because the invariant it upholds is not local: ``_go_cold`` does NOT
        # clear the identity ``_dial`` stamps on entry, while ``runtime_pid``
        # promises None while cold, and ``take_unannounced_cleanup`` reads that
        # pid to decide notice ownership — a stale match claims another
        # runtime's notice and blanks the terminal that should have shown it
        # (the F3 hazard the dial-failure arm documents). Any future exit added
        # between a successful dial and this check would reintroduce it
        # silently. Cleared locally rather than inside ``_go_cold`` to keep this
        # off the desktop path.
        self._runtime_pid = None
        # NO "recovery was exhausted" FLAG IS STAMPED HERE, and the absence is
        # deliberate. An earlier revision set one so the TUI could pick a
        # different sentence for this cold state; the sentence turned out to be
        # unreachable (see the note in ``OperatorApp._activate_resolved_model``),
        # which left the flag with no consumer — and a consumerless flag that
        # LATCHES is not inert. It was cleared only on ``_bind_to``'s success
        # tail, while this loop's own reattach arm rebinds inline without going
        # through ``_bind_to``, so a viewer that gave up once and then recovered
        # still reported the give-up verdict against every later, genuinely dead
        # owner (review round 1, R2). Deleted rather than fixed with two more
        # clear-sites: state whose only defence is remembering to clear it
        # everywhere is state that will latch again the next time an exit is
        # added.
        self._go_cold()
        # The CALLER ``return``s: the loop's ``finally`` then clears
        # ``_recovering`` (lifting the refusals) and ``_go_cold`` has already
        # released anything parked on ``_runtime_ready``.

    async def load_job_trajectory(self, job_id: str) -> bool:
        """Fetch one child's retained event window from the owner, in pages.

        Called when a reader OPENS a subagent page. The attach snapshot carries
        no trajectories (a busy session's would exceed the socket's 1 MiB line
        limit and made the session unattachable), so the rows are pulled here
        and cached on the jobs facade.

        ``watch_job`` is issued FIRST and deliberately: subscribing before the
        read means events emitted during the fetch are relayed rather than
        lost, and the worst case is a row delivered twice, which the page
        already dedupes by ``TRAJECTORY_SEQ_KEY``. Returns False when the owner
        cannot serve trajectories (an older runtime, or the socket dropped) so
        the page can say so instead of rendering the child as empty.
        """
        client = self._client
        store = self._frontend_store
        if client is None or store is None:
            return False
        # The canonical state is frozen and its rows are immutable: this read
        # and the post-fetch identity check need no public clone (which copies
        # every job/trajectory on this thread just to find one row).
        state = store.state_reference()
        epoch = state.epoch
        identity = next((job for job in state.jobs if job.id == job_id), None)
        if identity is None:
            return False
        try:
            await client.watch_job(job_id)
        except (ConnectionError, RuntimeError):
            # An owner too old for the op cannot serve the fetch either; treat
            # the whole capability as absent.
            return False
        rows: list[dict[str, Any]] = []
        offset = 0
        base_seq: int | None = None
        details: Mapping[str, Any] = {}
        try:
            while True:
                payload = await client.job_trajectory(job_id, offset=offset)
                if not isinstance(payload, Mapping):
                    return False
                if offset == 0:
                    details = payload
                page = [row for row in (payload.get("rows") or []) if isinstance(row, dict)]
                page_base = payload.get("base_seq")
                page_base = page_base if isinstance(page_base, int) else None
                if offset and page_base != base_seq:
                    # The owner evicted from the front while we paged, so the
                    # offsets already read name different events now. Start over
                    # rather than splicing two halves of different windows.
                    rows, offset, base_seq = [], 0, None
                    continue
                base_seq = page_base
                rows.extend(page)
                total = payload.get("total")
                offset += len(page)
                if not page or not isinstance(total, int) or offset >= total:
                    break
        except (ConnectionError, RuntimeError):
            return False
        current_state = store.state_reference()
        current = next((job for job in current_state.jobs if job.id == job_id), None)
        if (
            self._client is not client
            or self._frontend_store is not store
            or current_state.epoch != epoch
            or current is None
            or current.session_id != identity.session_id
        ):
            return False  # detached/reconnected/resumed while the request was in flight
        # Into the canonical state, where the live append stream will extend it
        # from here; see ``FrontendStateStore.seed_job_trajectory``.
        self._flush_frontend_applies()
        if not store.seed_job_trajectory(job_id, rows):
            return False
        detail_sequence = details.get("detail_sequence")
        if (
            details.get("detail_job_id") == job_id
            and details.get("detail_epoch") == epoch
            and isinstance(detail_sequence, int)
            and "todos" in details
        ):
            todos = details["todos"]
            if todos is None or isinstance(todos, list):
                store.seed_job_todos(
                    job_id,
                    todos,
                    epoch=epoch,
                    sequence=detail_sequence,
                    session_id=details.get("detail_session_id"),
                )
        # Canonical frozen rows are what the two facades memoise on (the delta
        # path already hands them exactly these); the public clone this used to
        # pass copied the whole roster and defeated that memo.
        self._apply_frontend_facades(store.state_reference())
        return True

    async def unload_job_trajectory(self, job_id: str) -> None:
        """Stop watching one child's appends (its page closed).

        The cached rows are kept: reopening the same page is common and the
        next fetch refreshes them anyway. Only the owner-side subscription is
        released, which is what bounds the delta stream.
        """
        client = self._client
        if client is None:
            return
        try:
            await client.unwatch_job(job_id)
        except (ConnectionError, RuntimeError):
            pass

    def set_takeover_callback(self, callback: Callable[[Any], Any]) -> None:
        self._takeover_callback = callback

    def set_stopped_callback(self, callback: Callable[[], Any]) -> None:
        """Install the app's handler for "the session I am watching ended".

        The sibling of :meth:`set_takeover_callback`, for the opposite
        outcome. Takeover says "the owner died, you are the owner now";
        this says "the owner ENDED this session on purpose, stay a viewer of
        something cold". The app needs the distinction to say the true thing
        on screen: without it a viewer paints nothing at the moment the stop
        lands and then answers every later message with the owner-death
        wording, promising a reconnection that will never come (round-3
        D3-1/Q3-2/U3-1).
        """
        self._stopped_callback = callback

    def set_cancel_resolution(self, resolver: Callable[[int], None] | None) -> None:
        """Install the app's handler for an owner-confirmed subagent cancel count.

        Called with the REAL number the owner stopped (or ``-1`` on a failed
        request) so the double-Esc notice can be rewritten from the optimistic
        count to the authoritative one. ``None`` disarms it.
        """
        self._cancel_resolution = resolver

    def _on_operator_prompt(self, copy: str) -> None:
        """Hand the effect sentence to the app, or log it when the app has no slot.

        The fallback is not silence: ``logger.info`` is exactly what
        ``AttachClient`` did before any production site passed a callback, so a
        host that installs nothing loses nothing it had — and every host that DOES
        install one (the TUI, today) gains the sentence on screen while the prompt
        is up.
        """
        if self._operator_prompt_notice is None:
            logger.info("attach: %s", copy)
            return
        self._operator_prompt_notice(copy)

    def set_operator_prompt_notice(self, handler: Callable[[str], None] | None) -> None:
        """Install the app's handler for "what this signature is about to authorise".

        WHY THIS EXISTS (UX round 6, U3 = design round 6, D3). ``effect_copy`` builds
        the one sentence that names the session and the effect, and ``AttachClient``
        fires it through ``on_operator_prompt`` — which no production construction
        site passed, so the sentence took the fallback branch and became a log line.
        The mitigation the design names for its prompt-misread residual ("make the
        copy name session + effect") therefore reached no human on any surface. The
        OS sheet cannot carry it either (`SecKeyCreateSignature` takes no parameters
        dictionary; ``kSecUseOperationPrompt`` was deprecated in macOS 11), so the
        product's own surfaces are the whole of it — and this is the pane's.

        Called with the operator-facing sentence from the connection's reader thread;
        an app that installs nothing keeps the log line rather than silence.
        """
        self._operator_prompt_notice = handler

    # -- SessionProtocol runtime role --------------------------------------
    # This facade owns no loop: turns execute in the runtime process on the
    # other end of the attach socket. See ``SessionProtocol.owns_runtime`` for
    # why these are three predicates rather than the one transport flag they
    # replaced.

    @property
    def owns_runtime(self) -> bool:
        """Always False: the loop, the lease and the transcript are the owner's.

        True only after a TAKEOVER — but a takeover does not mutate this
        facade, it REPLACES it with a real ``Session`` (see
        ``set_takeover_callback``), so this object never has to answer True.
        """
        return False

    @property
    def bridge_taint_latch(self) -> BridgeTaintLatch:
        """A MIRROR of the owner's Team Bridge latch (``mirror=True``).

        The latch itself lives in the owner's runtime, which enforces. This
        copy is marked the first time an owner card arrives with
        ``bridge_latched`` (:meth:`_mirror_owner_latch`) and never unmarks, as
        the owner's never does. It exists so the TUI's latch watcher fires on
        a viewer too and redraws a card parked BEFORE the latch as the
        Allow/Deny card (security r7 lead on #3796); a ``None`` here left that
        card offering ``S``/``G``. The host does not re-announce the owner's
        latch-time notice for a mirror (team-bridge-egress.md: "Grants").
        """
        return self._owner_bridge_latch

    @property
    def bridge_latched(self) -> bool:
        """Whether an owner card has told this viewer the session is latched.

        False until then -- the answer the TUI's ``getattr`` default gave
        before the member was declared. Never authoritative: taint reaches a
        viewer per card (``PendingGateState.bridge_latched``) and the owner's
        runtime re-checks every grant, every answer and every loosening
        ``approvals`` command (refused without ``bridge_ack``).
        """
        return self._owner_bridge_latch.latched

    def _mirror_owner_latch(self, pending: PendingRequest | None) -> None:
        """Mark the mirror latch from an owner card's ``bridge_latched`` flag.

        Runs on EVERY gate state, including one whose identity is unchanged:
        the owner re-publishes a parked card as latched on the same request
        id when the session latches, and that re-publish is exactly what the
        identity check in :meth:`_apply_pending_gate` would otherwise drop.
        """
        if pending is None or not bool(getattr(pending, "bridge_latched", False)):
            return
        self._owner_bridge_latch.mark(card_notice_kind(pending.detail))

    @property
    def outcome_is_synchronous(self) -> bool:
        """Always False: :meth:`prompt` returns on the owner's admission ACK.

        The ACK lands when the turn is durably appended, which is BEFORE
        ``agent_start`` — so a caller that treats the return as an outcome
        paints a result that does not exist yet. Hosts needing the outcome must
        await :meth:`prompt_and_wait` or the event stream.
        """
        return False

    @property
    def inline_ui_provider_login_capable(self) -> bool:
        """The authenticated client connection's base AND provider negotiation."""
        client = self._client
        return bool(client and getattr(client, "inline_ui_provider_login_capable", False))

    @property
    def inline_ui_image_grid_capable(self) -> bool:
        """The authenticated client connection's base AND image-grid negotiation."""
        client = self._client
        return bool(client and getattr(client, "inline_ui_image_grid_capable", False))

    @property
    def runtime_locality(self) -> RuntimeLocality:
        """``"this-machine"`` for a local placement, ``"another-machine"`` remote.

        The answer is PLACEMENT-dependent now, and the sentence that used to
        stand here is what makes that necessary rather than a widening for its
        own sake: *"``AttachClient`` dials 127.0.0.1 only and the runtime
        listener binds 127.0.0.1 only … so a reachable runtime is on this host by
        construction"*. Every one of those sockets is still loopback — what
        changed is that a viewer can now reach one through a chain of them
        (``RemoteSessionClient`` → this device's relay → the link → the peer's
        relay → the peer's runtime), which is a runtime on another machine reached
        entirely over loopback sockets (``mesh-session-mobility.md`` §1.3).

        Cold: there is no runtime at all, and the next one THIS viewer starts is
        local — which is why a cold viewer must not be treated as elsewhere, and
        why the remote arm is read from the owner rather than from the bind state.
        Answering ``"unknown"`` for a cold local viewer would refuse a config
        write in the single most common moment a user sets a default (#625).

        This never returns ``"unknown"``: that arm is for a CALLER that cannot
        prove locality, and here the answer is known from the owner. Locality is
        not re-derived here because a property must not do registry I/O on a path
        the status bar reads.

        NO OWNER OBJECT YET: a viewer built by ``__new__`` (the protocol test) or
        one still inside ``__init__``. There is no remote owner to have been placed
        elsewhere, so the local answer is the honest one — the same answer the cold
        arm gives, for the same reason. It is deliberately NOT ``"unknown"``: this
        property promises never to answer that (readers branch on it, and the
        ``"another-machine"`` arm exists precisely so that a KNOWN remote answer
        does not have to be spelled ``"unknown"``), and ``getattr`` rather than a
        bare ``self._owner`` is what keeps the promise true for every construction
        path rather than only the one ``__init__`` takes.
        """
        owner = getattr(self, "_owner", None)
        if owner is None:
            return "this-machine"
        return "this-machine" if owner.placement.is_local else "another-machine"

    # -- SessionProtocol identity/state ------------------------------------

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def runtime_pid(self) -> int | None:
        """Pid of the runtime this viewer is attached to; ``None`` while cold."""
        return self._runtime_pid

    @property
    def agent_id(self) -> str:
        return "main"

    @property
    def subagent_comms(self) -> Any:
        """This follower's read-only view of the owner's subagent graph.

        The PUBLIC name the real ``Session`` exposes, added because callers
        duck-type on it and the private attribute alone did not satisfy that.
        ``/info`` read ``session.subagent_comms`` and got ``None`` here, so a
        follower window reported zero subagents for a session that had
        several — a fabricated zero rather than a raise, so nothing was even
        named as degraded. Every attached window is on this path.

        Never ``None``: the facade is built in ``__init__`` and refilled from
        canonical state on every sync, so a caller gets an empty roster before
        the first sync rather than an attribute that is sometimes missing.
        """
        return self._subagent_comms

    @property
    def is_streaming(self) -> bool:
        return self._streaming

    @property
    def frontend_state(self) -> FrontendSessionState:
        if self._frontend_store is None:
            raise RuntimeError("frontend state has not synchronized")
        return self._frontend_store.state

    def frontend_state_reference(self) -> tuple[FrontendStateStore, FrontendSessionState]:
        """The store and its canonical state object, WITHOUT the clone.

        For the desktop snapshot, which must read state on the serving loop (its
        sequence watermark is read in the same step) but cannot afford the clone
        and the serialization there: see :meth:`FrontendStateStore.state_reference`
        for why the reference is safe to hand to a worker thread. Raises like
        :attr:`frontend_state` when the store has not synchronized.
        """
        store = self._frontend_store
        if store is None:
            raise RuntimeError("frontend state has not synchronized")
        return store, store.state_reference()

    def settings_reading(self) -> dict[str, Any]:
        """Thin read-only view of ``(model, effort, fast, settings_result)`` without deep copy."""
        store = self._frontend_store
        if store is None:
            raise RuntimeError("frontend state has not synchronized")
        state = store.state_reference()
        spec = getattr(state, "selected_model", None) or getattr(state, "effective_model", None)
        result = getattr(state, "settings_result", None)
        if result is not None and hasattr(result, "model_dump"):
            result = result.model_dump()
        elif isinstance(result, dict):
            result = dict(result)
        raw_results = getattr(state, "settings_results", None)
        per_kind: dict[str, dict[str, Any]] = {}
        if isinstance(raw_results, dict):
            for k, v in raw_results.items():
                if not isinstance(k, str) or v is None:
                    continue
                if hasattr(v, "model_dump"):
                    dumped = v.model_dump()
                    if isinstance(dumped, dict):
                        per_kind[k] = dumped
                elif isinstance(v, dict):
                    per_kind[k] = dict(v)
        model: str | None = None
        effort: str | None = None
        fast: bool | None = None
        if spec is not None:
            model = f"{spec.provider}/{spec.model_id}"
            raw_effort = getattr(spec, "reasoning_effort", None)
            effort = str(raw_effort) if raw_effort else None
            raw_fast = getattr(spec, "fast_mode", None)
            fast = bool(raw_fast) if raw_fast is not None else None
        return {
            "model": model,
            "effort": effort,
            "fast": fast,
            "settings_result": result,
            "settings_results": per_kind or None,
        }

    @property
    def pending_gate(self) -> Any:
        """The pending gate without the full-state clone ``frontend_state`` pays.

        For per-frame readiness checks only; see the store's own property.
        """
        if self._frontend_store is None:
            raise RuntimeError("frontend state has not synchronized")
        return self._frontend_store.pending_gate

    @property
    def pending_gates(self) -> Any:
        """The blocking pending-gate queue without cloning canonical state.

        Returns ``None`` when an older owner does not publish ``pending_gates``
        or a minimal store double exposes only ``pending_gate``, or an
        immutable tuple of ``PendingGateState`` rows once published.
        """
        if self._frontend_store is None:
            raise RuntimeError("frontend state has not synchronized")
        return getattr(self._frontend_store, "pending_gates", None)

    @property
    def queued_engine_live(self) -> bool:
        """Whether the owner runs the queued-ask engine; see the store's property.

        Paired with :attr:`pending_gate`: an ask-kind gate while this is true is
        the legacy mirror of a queued ask, not a parked card.
        """
        if self._frontend_store is None:
            raise RuntimeError("frontend state has not synchronized")
        return self._frontend_store.queued_engine_live

    @property
    def has_running_job(self) -> bool:
        """Whether the owner's roster still shows a running child, clone-free.

        The retention predicate (``SessionInteraction.retained_for_auto_work``)
        asks this on every canonical delta of every leased source, and it used to
        ask it through ``frontend_state`` — a full deep copy of canonical state
        for one boolean. Raised exactly the way that property raises when the
        store has not synchronized, because this replaces its read on that path
        and a caller must not read "no running child" for "no state yet".
        """
        if self._frontend_store is None:
            raise RuntimeError("frontend state has not synchronized")
        return self._frontend_store.has_running_job()

    @property
    def epoch(self) -> str:
        """The owner epoch without the full-state clone.

        Paired with :attr:`pending_gate` because gate IDENTITY is epoch plus
        gate, and reading the epoch through ``frontend_state`` would put the
        clone back on the same per-frame path.
        """
        return self._read_state_field("epoch")

    def frontend_revision(self) -> FrontendRevision:
        """A token that moves whenever the roster, todos or wakes move.

        For per-frame readers that re-derive a view from those collections and
        want to skip the work when nothing moved -- see
        :meth:`FrontendStateStore.revision`, which defines what it covers.
        """
        if self._frontend_store is None:
            raise RuntimeError("frontend state has not synchronized")
        return self._frontend_store.revision()

    def subscribe_frontend(self, handler):  # type: ignore[no-untyped-def]
        if self._frontend_store is None:
            raise RuntimeError("frontend state has not synchronized")
        return self._frontend_store.subscribe(handler)

    def subscribe_frontend_updates(
        self, handler: Callable[[FrontendUpdate], None]
    ) -> Callable[[], None]:
        """``subscribe_frontend`` without the joining snapshot; returns the unsubscribe.

        For a subscriber that paints from its own snapshot and only relays
        updates (the desktop bridge), so the whole-state clone the joining
        ``sync`` carries is not built for nothing on the serving loop.
        """
        if self._frontend_store is None:
            raise RuntimeError("frontend state has not synchronized")
        return self._frontend_store.subscribe_updates(handler)

    def _read_state_field(self, name: str) -> Any:
        """One canonical field without the whole-state clone.

        These accessors are called per FRAME by the band and panels, and each
        `frontend_state` read deep-copies every job and usage row (measured:
        ~30 ms of a 135 ms cold sidebar frame). The store enforces which fields
        are safe to share; anything else still goes through `frontend_state`.
        """
        if self._frontend_store is None:
            raise RuntimeError("frontend state has not synchronized")
        if name == "generation":
            # Immutable ``int`` read off the canonical reference without the
            # whole-state deep clone (~270 ms on large rosters).
            ref: Callable[[], FrontendSessionState] | None = getattr(
                self._frontend_store, "state_reference", None
            )
            if callable(ref):
                return int(ref().generation)
            return int(self.frontend_state.generation)
        return self._frontend_store.read_field(name)

    def _read_state_label(self, name: str) -> str:
        """One DERIVED label without the whole-state clone.

        Separate from :meth:`_read_state_field` because the two answer
        different questions. That one serves FIELDS, gated by an allow-list of
        deeply immutable values. A label is not a field: it is computed from
        `selected_model`/`effective_model`, which are non-frozen models the
        allow-list deliberately excludes, so no widening of that set could
        serve it — and none should be attempted, since sharing a spec is the
        invariant loss review round 2 (Q6/F4) rejected.

        What makes this safe is that the derived value is a freshly built
        `str`: the spec never leaves the store, and a caller holding the label
        cannot reach the object it was formatted from.
        """
        if self._frontend_store is None:
            raise RuntimeError("frontend state has not synchronized")
        return self._frontend_store.read_label(name)

    @property
    def model_label(self) -> str:
        # THE SPEC STAYS INSIDE THE STORE; ONLY ITS LABEL LEAVES.
        # Not `_read_state_field`: `model_label` is a DERIVED property, not a
        # field, and the field behind it (`selected_model`) is deliberately off
        # `_SHAREABLE_STATE_FIELDS` because a `FrontendModelSpec` is a
        # non-frozen model whose shared instance a caller could rewrite (review
        # round 2, Q6/F4). The store formats the label from its own instance
        # and hands back a fresh `str`, so the invariant `state`'s clone exists
        # to protect is kept while the whole-state copy is not paid.
        return self._read_state_label("model_label")

    @property
    def model(self) -> ModelSpec:
        # Through the COPYING path deliberately: a spec is a non-frozen model,
        # and handing out the store's own instance let a caller rewrite
        # canonical state in place (review round 2, Q6/F4).
        model = self.frontend_state.selected_model
        if model is None:
            raise RuntimeError("owner has no selected model spec")
        return model

    @property
    def effective_model(self) -> ModelSpec:
        # One snapshot, not two reads: the fallback must not be able to pair a
        # spec with a newer state's selection. Copying path, per `model`.
        state = self.frontend_state
        model = state.effective_model or state.selected_model
        if model is None:
            raise RuntimeError("owner has no effective model spec")
        return model

    @property
    def effective_model_label(self) -> str:
        # Per `model_label`: derived string out, spec object in. This one is on
        # the hottest path of the two — `_effective_label` reads it on EVERY
        # band paint and falls back to `model_label`, so the band was paying
        # two whole-state clones per repaint.
        #
        # No torn read despite the fallback: the store's property resolves
        # `effective_model or selected_model` against ONE `self._state`
        # binding, exactly as `AttachedSession.effective_model` takes one
        # snapshot for the same reason. That consistency is why the fallback
        # lives on the state model rather than being reassembled from two reads
        # here.
        return self._read_state_label("effective_model_label")

    def _require_owner_can_serve(self, provider: str) -> None:
        """Refuse provider switches THIS owner cannot serve, before any mutation.

        ONE DEFINITION, TWO SURFACES: the facade's own switch (:meth:`set_model`)
        and the ``model`` slash a viewer forwards to the owner
        (:meth:`_require_routed_model_admission`, reached from
        ``route_shared_slash``). The owner side cannot carry this alone: a
        pre-Muse owner's ``_model_slash`` predates ``require_owner_provider``
        entirely, so a desktop pick forwarded blind could move a stale
        conversation onto a provider that runtime cannot serve — the daemon's
        catalogue offering the row is not evidence the owner implements it
        (agent review round 1, R1-1).

        Uses THIS bound owner's record/seed, never daemon-wide support. No
        await can rebind between this check and choosing the client; a retired
        client's authenticated socket cannot mutate a successor.
        """
        record = self._runtime_record
        if record is None:
            return
        from local_operator.session.model_admission import require_owner_provider
        from local_operator.update import installed_build

        effective = self.effective_model
        # The canonical reader (``runtime_model_catalogue``), NOT
        # ``_read_state_field``: that accessor serves the store's copy-free
        # allow-list only, and a non-scalar field like ``model_catalogue``
        # raises through it on the real store (the routed arm caught this in
        # CI's fork e2e, round 1).
        rows = self.runtime_model_catalogue()
        positive = {str(row.get("provider") or "") for row in rows if isinstance(row, dict)}
        build = installed_build()
        owner_ref = getattr(record, "source_ref", "")
        stale = (
            not record.version
            or record.version != build.version
            or bool(owner_ref and build.source_ref and owner_ref != build.source_ref)
        )
        require_owner_provider(
            provider,
            established={self.model.provider, effective.provider},
            native=record.native_provider_ids,
            positive_catalogue=positive,
            stale=stale,
        )

    def set_model(
        self,
        model: ModelSpec,
        *,
        explicit: bool = False,
        effort_choice: object = EFFORT_CHOICE_UNSET,
    ) -> None:
        old = self.model
        client = self._client
        if client is None:
            return
        self._require_owner_can_serve(model.provider)
        # /effort changes only the reasoning rung; /model changes identity.
        if (model.provider, model.model_id) == (old.provider, old.model_id):
            if effort_choice is not EFFORT_CHOICE_UNSET:
                # The decision rides the MODEL op rather than ``set_effort``
                # because ``set_effort`` validates against the ladder and so
                # cannot express a WITHDRAWAL; ``auto`` is the owner's word for
                # "no level chosen" and ``set_model_effort`` accepts it.
                chosen = "auto" if effort_choice is None else str(effort_choice)
                self._switch_on_owner(client, model, effort=chosen, announce=True)
            elif model.reasoning_effort != old.reasoning_effort:
                # A LEVEL moved but this caller stated no DECISION (a carried
                # spec, an adoption). `set_effort` is an explicit choice on the
                # owner, and since the explicit-decision split it RECORDS one —
                # so forwarding the spec's level here promoted a failover carry
                # (or a `/fast`-era seed) into the conversation's durable choice
                # (review round 2, M4). A pair-only switch lets the owner CARRY
                # its own choice, which is the local Session's semantics for a
                # level change with no decision; a spec whose level did not move
                # (`/fast`) sends nothing at all.
                self._switch_on_owner(client, model, announce=explicit)
        else:
            self._switch_on_owner(client, model, announce=True)

    async def rehome_to_auth_default(self, expected: str, provider: str) -> None:
        """Use the owner's guarded re-home, not the explicit set-model RPC."""
        client = self._client
        if client is not None:
            try:
                await client.rehome_if_current(expected, provider, "")
            except Exception:  # noqa: BLE001 — an older/unreachable owner keeps its selection
                logger.debug("automatic viewer re-home failed", exc_info=True)

    def _consume_settings_result(self, state: FrontendSessionState | PublicStateView) -> None:
        """Render OUR switch outcomes once: a refusal as an error, success silently.

        SUCCESS IS SILENT (PR #3697 review R1-M3). The ``selected_model`` repaint
        already shows a landed switch, and the owner's receipt (``model: X``)
        printed beside it was a second line saying the same thing. A refusal is
        the one outcome nothing else shows, so it is the one notice.

        Reads the per-kind ``settings_results`` as well as ``settings_result``:
        the latter is last-writer-wins across kinds, so after a redial (a full
        snapshot) a model refusal followed by an effort success would otherwise
        be lost (R1-m2). Entries another viewer sent, and replays of one already
        consumed, are ignored because only ids still in our pending map match.
        """
        pending: dict[str, tuple[str, str]] = self.__dict__.get("_settings_pending", {})
        if not pending:
            return
        results = list(state.settings_results.values())
        if state.settings_result is not None:
            results.append(state.settings_result)
        for result in results:
            entry = pending.pop(result.request_id, None)
            if entry is None:
                continue
            label, _kind = entry
            if not result.ok:
                self._deliver(
                    _settings_notice(
                        _nt.model_switch_refused(model=label, reason=result.message), kind="error"
                    )
                )

    def _track_settings_request(self, request_id: str, label: str, kind: str) -> None:
        """Remember an identified switch BEFORE sending it (outcomes can race the ack).

        LAST-WINS PRUNING keeps the map bounded by the number of setting kinds,
        without a tuned cap: a newer pick of the same kind replaces the older
        one, so the older outcome is moot (its refusal would describe a choice
        the user already changed) and is dropped here rather than left to leak
        when its result is overwritten on the single-slot wire field.
        """
        pending: dict[str, tuple[str, str]] = self.__dict__.setdefault("_settings_pending", {})
        for older_id, (_label, older_kind) in list(pending.items()):
            if older_kind == kind:
                pending.pop(older_id, None)
        pending[request_id] = (label, kind)

    def _switch_on_owner(
        self, client: AttachClient, model: ModelSpec, *, effort: str | None = None, announce: bool
    ) -> None:
        """Send one model switch to the owner WITHOUT waiting on its turn work.

        WHY ``defer_ok``. ``set_model`` here is synchronous for the TUI (the
        picker repaints at once), so the owner request was always fire-and-
        forget — but the owner's answer still waited for its session loop, so
        a switch made mid-tool or mid-eval sat unanswered for the whole step,
        and a refusal was swallowed with the task. A current runtime acks EVERY
        ``defer_ok`` switch ``queued`` before running it, idle or busy, and
        publishes the outcome later as ``settings_result`` keyed by
        ``request_id``; :meth:`_consume_settings_result` shows a refusal.

        THE QUEUED LINE IS SHOWN ONLY WHILE THE OWNER IS STREAMING (R1-M3). The
        ack says nothing about busyness, so announcing every ack claimed a busy
        session on idle switches too. The viewer's own last state says whether
        a turn is running: then the switch genuinely waits for the next step and
        the neutral "queued" line is true; idle, it lands at once and the
        repaint is the only feedback needed. Never shown after the outcome has
        already been consumed (a state push can overtake the ack's resumption).

        ``announce`` is False for a level carried with no user decision (an
        adoption, a failover carry): no "queued" line for a change the user
        never asked for. A refusal is still reported, so it is still tracked.

        A lost connection stays silent, as before: the attach layer already
        reports the owner going away, and a second line here would duplicate it.
        """
        request_id = uuid.uuid4().hex
        label = f"{model.provider}/{model.model_id}"
        if effort:
            # Name the level the user picked (R1-n2): an effort-only change
            # otherwise read as a re-selection of the same model.
            label = f"{label} · {effort}"
        self._track_settings_request(request_id, label, "model")

        def pending() -> dict[str, tuple[str, str]]:
            return cast(dict[str, tuple[str, str]], self.__dict__.get("_settings_pending", {}))

        def notify_store_snapshot() -> None:
            store = self.__dict__.get("_frontend_store")
            if store is None:
                return
            self._flush_frontend_applies()
            notify = getattr(store, "notify_current_snapshot", None)
            if callable(notify):
                notify()
            elif hasattr(store, "replace_and_notify"):
                store.replace_and_notify(store.state)

        async def run() -> None:
            try:
                detail = await client.set_model(
                    model.provider,
                    model.model_id,
                    effort,
                    defer_ok=True,
                    request_id=request_id,
                )
            except (ConnectionError, TimeoutError):
                pending().pop(request_id, None)
                logger.debug("attach: model switch to %s not answered", label, exc_info=True)
                notify_store_snapshot()
                return
            except Exception as exc:  # noqa: BLE001 — the refusal IS the notice
                if pending().pop(request_id, None) is None:
                    return  # the outcome push already reported it
                notify_store_snapshot()
                self._deliver(
                    _settings_notice(
                        _nt.model_switch_refused(model=label, reason=str(exc)), kind="error"
                    )
                )
                return
            if detail != QUEUED_DETAIL:
                # An older owner answered on landing: the reply IS the outcome.
                pending().pop(request_id, None)
                return
            if announce and request_id in pending() and getattr(self, "_streaming", False):
                self._deliver(_settings_notice(_nt.model_switch_queued(model=label), kind="info"))

        task = asyncio.create_task(run())
        # Strong reference until it settles: a bare create_task can be
        # collected mid-await, dropping the notice with it.
        # ``setdefault`` because several tests build this facade with
        # ``__new__`` and only the attributes they exercise.
        tasks: set[asyncio.Task[None]] = self.__dict__.setdefault("_switch_tasks", set())
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    @property
    def goal(self) -> str:
        # Allow-listed immutable scalar (`str`), read per frame by the band.
        return self._read_state_field("goal")

    def set_goal(self, text: str) -> str:
        client = self._client
        if client is not None:
            # This protocol setter is metadata-only, unlike a user's /goal.
            # AttachedSession declares goal_set as consumed at attachment, so a
            # typed receipt leaves admission here; deliberately not rendering
            # it prevents a compatibility setter plus prompt from double-sending.
            # Bare /goal now means status on every owner, so clearing is explicit.
            asyncio.create_task(client.slash_result("goal", text.strip() or "clear"))
        return text.strip()

    @property
    def conversation_name(self) -> str:
        # Allow-listed immutable scalar. Read on every band paint AND by the
        # sidebar row for each session, so a clone here was multiplied by the
        # roster rather than paid once.
        return self._read_state_field("conversation_title")

    @property
    def conversation_name_state(self) -> ConversationName:
        return self._name_state

    def set_conversation_name(self, text: str, *, user_set: bool = True) -> str:
        client = self._client
        if client is not None:
            asyncio.create_task(client.slash("rename", text))
        return text.strip()

    # -- history / host errands --------------------------------------------

    async def record_shell(self, command: str, result: ToolResult) -> None:
        from local_operator.session.shell_record import shell_record_messages

        await self._ensure_bound()
        client = self._client
        if client is None:
            raise ConnectionError("shell receipt owner is disconnected")
        await client.record_shell(command, result.model_dump(mode="json"))
        # The owner may queue persistence behind a running turn. These are
        # accepted LIVE display rows, not a fabricated durable cursor or ACK.
        for message in shell_record_messages(command, result):
            self._live_history[message.id] = message

    def history(self) -> list[Any]:
        self._require_history()
        return self.display_history_window()

    def display_history_window(self) -> list[Any]:
        """Loaded durable rows plus canonical live rows, in display order.

        RAISES only while the message list is DEFERRED (a desktop cold facade
        before its first bind, see :class:`_DeferredHistory`): an empty list here
        would be indistinguishable from an empty conversation, and every caller
        of this either paints it or folds it into what the model sees. It does
        NOT gate on ``_history_hydrated``, and never did: this is the accessor a
        windowed follower paints from while the model's full history is unread.
        """
        self._require_not_deferred()
        durable_results = {
            m.tool_call_id for m in self._history if isinstance(m, Message) and m.role == "tool"
        }
        return [self._live_history.get(m.id, m) for m in self._history] + [
            m
            for key, m in self._live_history.items()
            if key not in self._history_ids
            and not (
                isinstance(m, Message) and m.role == "tool" and m.tool_call_id in durable_results
            )
        ]

    def history_entry_times(self) -> dict[str, float]:
        """``{entry id: true entry ts}`` the OWNER shipped for the loaded rows.

        THE OWNER'S OWN CLOCK, not this reader's. The wire carries messages, not
        journal rows, and a message has no entry time of its own, so the only
        honest source of "when was this row written" is the join the owner puts
        on a display page when the viewer negotiated
        ``display-history-entry-times-v1`` (see
        ``session/history_window.py``).

        A row ABSENT from the returned map has NO provable entry time — it was
        subtracted from the owner's display replay, or it arrived live after the
        page. A consumer must read that absence as "unstated" and order/label the
        row by its own rule; it must never substitute a reader-clock stamp and
        present it as the message's time (see ``DESKTOP_API.md``'s consumer
        contract).

        Covering the same loaded interval as :meth:`history`, and replaced with it
        when the window resets. An owner too old to ship the join answers ``{}`` —
        the honest "provable for nothing" rather than a guess. A copy, so a caller
        cannot mutate this facade's state through the map it was handed.
        """
        return dict(self._entry_times)

    def history_peer_cycle_display_records(self) -> dict[str, Any] | None:
        """The optional OWNER-validated records for this loaded display window.

        No journal scan or new cache: paging/reset/epoch ownership is already
        enforced by the negotiated DisplayHistoryWindow and its bounded merge.
        A detached value prevents an HTTP consumer mutating the attach cache.
        """
        from copy import deepcopy

        window = self._display_history
        return deepcopy(window.peer_cycle_display_records) if window is not None else None

    @property
    def history_message_count(self) -> int:
        self._require_not_deferred()
        durable = (
            self._display_history.total_message_count
            if self._display_history
            else len(self._history)
        )
        return durable + len(self.display_history_window()) - len(self._history)

    @property
    def history_theme_turn_count(self) -> int:
        self._require_not_deferred()
        if self._display_history is not None:
            return self._display_history.theme_turn_count + sum(
                key not in self._history_ids and getattr(m, "role", "") in ("user", "assistant")
                for key, m in self._live_history.items()
            )
        return sum(
            getattr(m, "role", "") in ("user", "assistant") for m in self.display_history_window()
        )

    @property
    def history_opener_text(self) -> str:
        self._require_not_deferred()
        if self._display_history is not None:
            return self._display_history.opener_text
        # Non-window attaches must use the same display provenance rule as
        # paged history; otherwise an old recovery prompt becomes the title.
        return next(
            (
                m.text
                for m in self._history
                if isinstance(m, Message)
                and m.role == "user"
                and not is_harness_notice_row(m)
                and not is_harness_chrome(m.text)
            ),
            "",
        )

    def history_last_message(self) -> Any:
        self._require_not_deferred()
        rows = self.display_history_window()
        return rows[-1] if rows else None

    def context_breakdown(self) -> dict[str, int]:
        return dict(self.frontend_state.context_breakdown or {})

    async def complete_once(self, system: str, prompt: str) -> str:
        raise RuntimeError("provider errands run on the session owner")

    async def complete_aside(
        self,
        turns: list[Any],
        *,
        aside_instruction: bool = True,
        on_delta: Callable[[str], None] | None = None,
        on_usage: Callable[[Usage], None] | None = None,
    ) -> str:
        """Ask the owner for the off-record answer, STREAMING it as it arrives.

        ``aside_instruction`` rides the wire with the request and the owner acts
        on it: it is the caller's declaration that its turns still need the
        off-record wrapper (see ``SessionProtocol.complete_aside``). False is what
        a viewer that wrapped its own question sends — the TUI's ``/btw`` overlay
        and its goal-loop judge — and sending it is what keeps the owner from
        wrapping a request that already carries its own instruction.

        ``on_delta`` is fed each chunk the owner streams while this request is
        in flight — the same connection carries them, tagged with this request's
        id — so the card paints the answer as the model writes it rather than
        after the receipt. The RETURNED string is still the authoritative answer
        (the receipt's ``detail``); a chunk that never arrived is cosmetic, a
        receipt that never arrived is a failure.

        THE FALLBACK IS THE OLD BEHAVIOUR, and it is deliberately kept: an owner
        that sent NO deltas at all (one built before the stream existed, which
        simply ignores the callback) gets its settled answer fed through the same
        callback ONCE at the end. ``streamed`` is what stops a streaming owner
        from being charged twice — the single post-hoc call fires only when
        nothing was streamed, never as well as it.
        """
        client = self._client
        if client is None:
            raise ConnectionError(self._unavailable_reason())
        payload = [turn.model_dump(mode="json") for turn in turns if hasattr(turn, "model_dump")]
        if on_delta is None:
            # No sink to feed, so nothing to fall back to: the settled answer is
            # the whole reply, exactly as this method behaved before the stream.
            return await client.complete_aside(payload, aside_instruction=aside_instruction)
        streamed = False

        def relay(text: str) -> None:
            nonlocal streamed
            streamed = True
            if text:
                on_delta(text)

        answer = await client.complete_aside(
            payload, aside_instruction=aside_instruction, on_delta=relay
        )
        if answer and not streamed:
            on_delta(answer)
        return answer

    @property
    def supports_completion_ack(self) -> bool:
        return bool(self._client and self._client.supports_completion_ack)

    @property
    def supports_event_mute(self) -> bool:
        return bool(self._client and self._client.supports_event_mute)

    def set_event_mute(self, muted: bool) -> None:
        """Park/unpark the owner's delta-grade event relay (best-effort).

        WHY THIS EXISTS. A parked source keeps its subscription so the
        conversation stays warm, but every delta it receives is materialised
        on this process's loop — socket read, JSON decode, event
        deserialization — and then discarded by the parked controller. The
        app-side drop is the semantic contract; the DELIVERY underneath it is
        paid per parked viewer per frame, so the cheapest correct frame is the
        one the owner never sends. This asks the owner to stop sending
        delta-grade frames while parked — the same three types the parked
        controller discards, nothing that carries state — and resumes them on
        reveal, where the presentation rebuilds from history plus the canonical
        live seed exactly as it already does after any parked gap.

        SYNCHRONOUS ON PURPOSE (the park toggle's own shape): the send is
        spawned rather than awaited, and a lost send is only a lost
        optimisation because the app-side drop still applies. The REQUESTED
        state is remembered, which is what a reconnect re-asserts — the mute
        is per connection and a fresh socket starts unmuted. Call from the
        app's loop, which is where parking happens; a viewer whose owner never
        advertised the capability is a no-op (the pre-mute behaviour).
        """
        self._event_mute_requested = muted
        client = self._client
        if client is None or not client.supports_event_mute:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Never in the connect path's loop-less phases; a lost send is
            # recoverable by the next park toggle or the next reconnect.
            return
        task = loop.create_task(self._send_event_mute(client, muted))
        self._event_mute_tasks.add(task)
        task.add_done_callback(self._event_mute_tasks.discard)

    async def _send_event_mute(self, client: AttachClient, muted: bool) -> None:
        try:
            await client.set_event_muted(muted)
        except Exception:  # noqa: BLE001 — a lost mute is a cost, never a defect
            logger.debug("event mute send failed", exc_info=True)

    async def refresh_attention(self) -> dict[str, Any]:
        # Polled about once a second by the TUI's completion-receipt check. The
        # whole-state clone it used to read through cost as much as the rest of
        # that poll put together on a large roster; copy the one field instead.
        if self._frontend_store is None:
            raise RuntimeError("frontend state has not synchronized")
        return self._frontend_store.attention_copy()

    async def acknowledge_attention(self, token: str, *, human: bool = False) -> dict[str, Any]:
        # Capture this binding; a takeover cannot redirect an old render callback.
        client = self._client
        if client is None or not client.connected or self._recovering:
            raise ConnectionError("session is reconnecting")
        # The OWNER's answer for this op, not this follower's projection: the
        # projection arrives on the event queue (a different writer from the ack)
        # and would read stale by construction, which is how an honest receipt
        # comes to look lost (agent review round 1, R4). An owner older than the
        # field sends none, so fall back to the projection -- where the caller
        # must stay inconclusive rather than report a verdict it cannot support.
        state = (
            await client.acknowledge_attention_state(token, human=True)
            if human
            else await client.acknowledge_attention_state(token)
        )
        return state or dict(self.frontend_state.attention)

    async def fork_snapshot(self, message: str = "") -> dict[str, Any]:
        """The owner serializes the copy; a viewer never raw-copies a live store."""
        await self._ensure_bound()
        client = self._client
        if client is None or self._recovering or not client.connected:
            raise ConnectionError("session is reconnecting; retry /fork when it is ready")
        self._snapshot_clients[client] = self._snapshot_clients.get(client, 0) + 1
        try:
            return await client.fork_snapshot(message)
        except RuntimeError as error:
            if "unknown op" in str(error):
                raise RuntimeError("this owner cannot fork; update it and retry /fork") from error
            raise
        finally:
            remaining = self._snapshot_clients[client] - 1
            if remaining:
                self._snapshot_clients[client] = remaining
            else:
                del self._snapshot_clients[client]
                if self._disposed or self._client is not client:
                    client.close()

    @property
    def can_detach_runtime(self) -> bool:
        """Whether replacing this viewer leaves execution in another process.

        Legacy owner recovery can install an in-process takeover target behind
        this facade, so being a viewer is not on its own a survival guarantee —
        the takeover target is what decides it.
        """
        return self._takeover_target is None

    def preserve_viewer_gate_reply(self) -> None:
        """Latch a user's committed answer before its bridge gets scheduled.

        The UI calls this synchronously when settling its future. Waiting until
        the wire send starts loses answers when reload arrives on the same tick.
        Detached unanswered bridges must never be revived by widget cleanup.
        """
        if not self._gates_detached and self._gate_task is not None:
            self._keep_gate_reply = True

    async def detach_viewer_gates(self, *, preserve_answers: bool = False) -> None:
        """Withdraw this UI's waiters without answering the owner's questions.

        A fork switch must stop the answer bridge BEFORE the app clears its
        approval widgets. Clearing first resolves those widgets as denied, which
        would silently reject an original session's pending tool on departure.
        The next attach recreates the bridge from the unchanged owner state.
        """
        # A sibling frontend may settle Q1 while detach awaits cancellation.
        # Suppress the ensuing Q2 bridge as well, until this viewer is disposed.
        self._background_approval = False
        if not preserve_answers:
            self._keep_gate_reply = False
        # Relaunch drains answers already committed by the user before closing
        # the socket. Unanswered gates are cancelled, and detached presentation
        # prevents a successor question from starting during that drain.
        task = self.suspend_viewer_gates()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    @property
    def has_pending_gate_reply(self) -> bool:
        return bool(
            self._keep_gate_reply and self._gate_task is not None and not self._gate_task.done()
        )

    def suspend_viewer_gates(
        self, *, auto_approve: bool = False, keep_answer: bool = False
    ) -> asyncio.Task[Any] | None:
        """Suspend presentation, never invent an answer during navigation.

        An answer the user already committed must finish reaching its owner.
        A visited source's explicit allow-all grant can keep approving that
        source in the background; speculative viewers always pass False.
        """
        self._gates_detached = True
        self._background_approval = auto_approve
        task = self._gate_task
        if task is not None and (keep_answer or self._keep_gate_reply):
            self._keep_gate_reply = True
            return task
        self._keep_gate_reply = False
        self._gate_task = None
        if task is not None:
            task.cancel()
        self._maybe_start_gate()
        return task

    def resume_viewer_gates(self) -> None:
        """Recreate bridges only after the source is the visible input target."""
        self._gates_detached = False
        self._maybe_start_gate()

    async def cleanup_after_class_switch(self, profile_name: str) -> dict[str, Any]:
        """The viewer's answer to a class switch: nothing to cancel in THIS process.

        ``/agent class`` writes the registry from whichever process the user
        is looking at, and that write is the whole switch — the class is read
        live at every arm and every fire (``action_class.session_action_class``,
        and the delivery-time guard the design turns on). The owner-side
        cleanup this mirrors (``Session.cleanup_after_class_switch``) cancels
        the session's pending patience rows immediately, which is an
        OPTIMISATION over the mechanism rather than the mechanism itself: a
        fire that finds a reactive class retires silently at that read, and the
        episode TTL bounds the difference (design §8.2.6). Only the OWNER holds
        the wake writer, so a viewer cannot do that work without a control op
        this design does not define — and the empty outcome is the honest
        answer here: nothing was cancelled, so the caller's receipt renders the
        switch without the clause rather than claiming work nobody did.
        """
        return {"session": self._session_id, "patience_cancelled": [], "cadence_dropped": False}

    async def adopt_aside(self, messages: list[Message]) -> Literal["queued", "applied"]:
        """Promote the aside exchange into the conversation through the owner.

        The Ctrl+F fork is advertised on the standard aside card, so it must
        work on a follower too. The owner appends the pair to its live context
        and transcript (the same queue-while-busy rule and durable-first order
        as a local :meth:`Session.adopt_aside`), then the canonical frontend
        update — or, for a pair queued mid-turn, the owner's history delta when
        it lands — carries the new rows to every terminal; the follower does
        not splice anything itself. Returns the owner's ``adopt_state``.
        """
        client = self._client
        if client is None:
            raise ConnectionError(self._unavailable_reason())
        state = await client.adopt_aside(
            [
                message.model_dump(mode="json")
                for message in messages
                if hasattr(message, "model_dump")
            ]
        )
        return "queued" if state == "queued" else "applied"

    async def route_shared_slash(
        self,
        command: str,
        args: str,
        images: Sequence[ImageContent] | None = None,
        *,
        bridge_ack: bool = False,
        defer_ok: bool = False,
        request_id: str | None = None,
    ) -> Any:
        """Run a conversation-mutating slash command on the authoritative host.

        ``bridge_ack`` is the Team Bridge capability marker (team-bridge-egress.md: "bridge_ack"):
        it
        rides the frame only when True, so a frame from a caller that never
        set it is byte-identical to before.

        OperatorApp handles process-local navigation/config itself. This seam
        carries every command the owner's capability list marks
        ``authoritative_session``, so the follower never maintains a second
        copy of shared orchestration state. The owner returns a typed
        :class:`SlashResult` dict the invoker renders locally — the answer
        never paints in the owner's terminal.

        During owner recovery this REFUSES, in user vocabulary, rather than
        waiting like ``prompt()`` does. A prompt is fire-and-forget so queuing
        it across the gap is invisible; a slash is request/response, and a
        command that silently blocks until an owner returns minutes later
        answers a question the user has stopped asking — against whatever
        state the replacement owner has by then. The refusal names the retry,
        and the transport's own ``not attached`` wording must never surface
        (review round 3, MINOR-1/U8): the disconnect can also land mid-request,
        so the raced ``ConnectionError`` is rewritten below too.
        """
        # An initial attachment is a bounded startup wait, not owner recovery.
        # Join its lock before mutating so a newer selection cannot be painted
        # and then overwritten by the older initial snapshot. Recovery keeps
        # its existing explicit refusal instead of queueing commands indefinitely.
        if (
            self._can_go_cold
            and self._bind_lock.locked()
            and not self._recovering
            and not self._deliberate_stop
        ):
            await self._ensure_bound()
        client = self._client
        if client is None or self._recovering or not client.connected:
            # Nothing was sent: the owner's liveness decides busy vs gone.
            raise await self._refusal_while_reconnecting(
                _RECONNECTING_SLASH_NOTICE.format(command=command)
            )
        if command == "model":
            # A forwarded model switch pays the SAME owner-record admission as
            # the facade's own (``_require_routed_model_admission``): the owner
            # cannot be relied on to refuse, because a pre-Muse build's
            # ``_model_slash`` predates the gate entirely (review round 1, R1-1).
            self._require_routed_model_admission(args)
        # An opted-in switch's result may race the receipt; identify it first
        # so the ordinary state hook can show its later applied/refused outcome.
        if defer_ok and request_id:
            self._track_settings_request(request_id, args or command, command)
        settings_kwargs: dict[str, Any] = {}
        if defer_ok:
            settings_kwargs["defer_ok"] = True
        if request_id:
            settings_kwargs["request_id"] = request_id
        if bridge_ack is True:
            # Same only-when-set stance as the deferral keys: an unmarked slash
            # keeps the client call shape it had before Team Bridge taint, and
            # absence stays the fail-closed "not acknowledged" on the owner.
            settings_kwargs["bridge_ack"] = True
        try:
            return await client.slash_result(
                command,
                args,
                [_image_to_wire(image) for image in (images or [])],
                **settings_kwargs,
            )
        except ConnectionError as error:
            # An ACK expiry is not a disconnect: the authenticated socket is
            # still live and the mutation may already have landed. Preserve
            # that typed disposition for the desktop/control caller instead
            # of falsely prescribing owner recovery (or replaying the switch).
            if getattr(error, "owner_alive", False):
                raise
            raise ConnectionError(_RECONNECTING_SLASH_NOTICE.format(command=command)) from error

    async def _refusal_while_reconnecting(self, sentence: str) -> ConnectionError:
        """The refusal for a call that found no usable connection: busy or gone.

        Busy (:class:`OwnerReconnectingError`) ONLY when the owner seam — the
        same ``locate`` every bind reads, which for a local runtime is
        ``find_runtime_record`` (a record whose pid is alive and whose
        heartbeat is fresh) and for a peer's is the peer's own answer — returns
        a record that is not ``leaving``. A dead pid, a stale heartbeat, no
        record, a draining owner, a deliberate stop or a disposed viewer all
        keep the plain ``ConnectionError`` and therefore ``runtime_unreachable``.
        A wedged owner (lease held, no live record) also stays plain: this
        side has not established that it is serving anything.

        Read only on this failure path, so the registry read costs nothing on
        a healthy call; a failed read is not evidence of life.
        """
        if self._disposed or self._deliberate_stop:
            return ConnectionError(sentence)
        try:
            record, _owner = await asyncio.to_thread(self._owner.locate)
        except Exception:  # noqa: BLE001 — an unreadable registry proves nothing
            logger.debug("liveness read for %s failed", self._session_id, exc_info=True)
            return ConnectionError(sentence)
        if record is not None and not str(getattr(record, "leaving", "") or ""):
            return OwnerReconnectingError(sentence)
        return ConnectionError(sentence)

    def _require_routed_model_admission(self, args: str) -> None:
        """The ``model`` arm's admission for a slash FORWARDED to the owner.

        WHY THIS EXISTS (agent review round 1, R1-1): the desktop command path
        dispatches the picker's choice as ``command.run("model", value)`` →
        ``POST /v1/desktop/sessions/{id}/commands`` → this seam → the owner's
        ``slash_result``. The owner-side gate only exists in a build that
        already implements it — a pre-Muse owner's ``_model_slash`` predates
        ``require_owner_provider`` entirely and reaches ``build_model_spec``,
        which constructs an unknown-provider spec without complaint — so a new
        desktop backend offering Muse rows could move a stale conversation
        onto a provider that owner cannot serve. The facade's own switch
        (:meth:`set_model`) pays :meth:`_require_owner_can_serve`; a forwarded
        slash must pay the SAME gate, before anything reaches the owner.

        The owner's own parse is mirrored deliberately (``_model_slash``): the
        two non-switch forms (``saved``, ``default …``) and a bare or malformed
        target are the owner's to answer, not ours to refuse here.
        """
        target = (args or "").strip()
        lowered = target.lower()
        if (
            not target
            or lowered == "saved"
            or lowered == "default"
            or lowered.startswith("default ")
        ):
            return
        provider, sep, model_id = target.partition("/")
        if not sep or not model_id:
            # The owner answers the usage notice; no provider to admit yet.
            return
        self._require_owner_can_serve(provider.lower())

    async def compact_now(self) -> CompactionOutcome:
        client = self._client
        if client is None or self._recovering or not client.connected:
            return CompactionOutcome(False, "unavailable", self._unavailable_reason())
        try:
            detail = await client.slash("compact", "")
        except ConnectionError:
            # The disconnect can land mid-request (review round 4, NIT-1): the
            # transport's own ``not attached`` must never surface as a
            # compaction receipt, so race the same rewrite the routed-slash
            # seam performs above.
            return CompactionOutcome(False, "unavailable", self._unavailable_reason())
        return CompactionOutcome(True, detail=detail)

    # -- driving turns ------------------------------------------------------

    def _fail_prompt_completion_waiters(self, reason: str) -> None:
        for waiter in tuple(self._prompt_completion_waiters):
            if not waiter.done():
                waiter.set_exception(ConnectionError(reason))

    async def prompt_and_wait(
        self,
        text: str,
        images: Sequence[ImageContent] | None = None,
        *,
        message_id: str | None = None,
    ) -> None:
        """Submit one FIFO prompt and await its owner's actual terminal outcome.

        ``prompt`` intentionally returns on durable admission for interactive
        callers. A loop cannot treat that ACK as completion. Correlate the
        producer's user-row ID, then the owner's generation(s), on the same
        serialized event stream. Auto-continuations remain inside the owner's
        pipeline; its held final agent_end is the completion, not a busy flag.
        This also works with older owners that implement the existing ID/epoch/
        generation contract, without a new scheduler or longer RPC timeout.
        """
        await self._await_owner_ready()
        if self._takeover_target is not None:
            await self.prompt(text, images=images, message_id=message_id)
            return
        client = self._client
        if client is None or not client.connected:
            raise ConnectionError("owner connection lost")
        images_wire = [_image_to_wire(image) for image in (images or [])]
        command = (
            ContinuationCommand(message_id, self._session_id, text, images_wire, inline_ui=True)
            if message_id
            else ContinuationCommand.create(self._session_id, text, images_wire, inline_ui=True)
        )
        # `self.epoch` is the copy-free read of the same field; this is the
        # captured baseline the observer below compares each event against.
        epoch = self.epoch
        admitted = False
        generation: int | None = None
        completed: asyncio.Future[AgentEndEvent] = asyncio.get_running_loop().create_future()
        self._prompt_completion_waiters.add(completed)

        def observe(event: AgentEvent[Any]) -> None:
            nonlocal admitted, generation
            if completed.done():
                return
            # Per EVENT, not per frame, and an active turn is the highest-rate
            # path there is — this was a whole-state clone for one string.
            if self.epoch != epoch:
                completed.set_exception(ConnectionError("owner changed during loop iteration"))
                return
            message = getattr(event, "message", None)
            if (
                isinstance(event, MessageStartEvent)
                and getattr(message, "id", None) == command.command_id
            ):
                admitted = True
            elif isinstance(event, AgentStartEvent) and admitted:
                generation = event.generation
            elif isinstance(event, AgentEndEvent) and admitted:
                if generation is None or event.generation == generation:
                    completed.set_result(event)

        self._prompt_completion_observers.add(observe)
        try:
            # Loop iterations are queued prompt turns, never steering inferred
            # from a transient current-busy observation.
            receipt = await client.send_command(
                command, streaming=False, **operator_chat_kwargs(client.send_command)
            )
            if receipt == SPOOL_RECEIPT_PROMPT:
                # A DRAINING OWNER THAT QUEUED THE MESSAGE FOR ITS SUCCESSOR.
                # The message is safe — the successor runs it (memo §4.2) — but
                # THIS connection cannot observe that turn: the row it would
                # correlate on is written by another process, after this one
                # exits, and no ``MessageStartEvent`` for `command_id` will ever
                # arrive here. Waiting for `completed` would park this caller
                # until its own timeout on a turn that is not coming.
                #
                # So it gets the typed refusal, which is the honest answer for a
                # caller whose contract is "the owner's actual terminal outcome":
                # this runtime will not run it, and the message itself is queued
                # (``queued=True`` selects that tail — the default one asks for a
                # re-send, which would be false advice for a message already on
                # the successor's spool).
                from local_operator.session.errors import RuntimeRetiring

                raise RuntimeRetiring(
                    leaving=str(getattr(client, "_drain_phrase", "") or ""), queued=True
                )
            outcome = await completed
            if outcome.error:
                raise RuntimeError(outcome.error)
            if outcome.aborted:
                raise RuntimeError("owner interrupted the loop iteration")
        finally:
            self._prompt_completion_observers.discard(observe)
            self._prompt_completion_waiters.discard(completed)
            if not completed.done():
                completed.cancel()
            elif not completed.cancelled():
                completed.exception()

    def owner_takes_mesh_peer_message(self) -> bool:
        """Whether the bound owner takes a relayed ``peer_message`` (mesh ``send``).

        False with no client, on an in-process takeover, or for an owner that did
        not advertise ``MESH_PEER_MESSAGE_CAPABILITY`` — the caller then falls back
        to the prompt path (PR #3827 A1). Read after ``bind_runtime``.
        """
        client = self._client
        if self._takeover_target is not None or client is None or not client.connected:
            return False
        return bool(getattr(client, "mesh_peer_message_supported", False))

    async def send_peer_message(
        self,
        text: str,
        *,
        mode: str,
        wake: bool,
        sender: dict[str, Any],
        message_id: str,
    ) -> dict[str, Any]:
        """Deliver ``text`` to the owner's mailbox; the owner's reply frame.

        The mesh twin of ``lop send``: see ``AttachClient.peer_message``. No
        ``prompt``, so nothing is parked in the owner's prompt queue behind a
        running turn — that parking is what made a busy mesh send unreportable.
        """
        await self._await_owner_ready()
        client = self._client
        if client is None or not client.connected:
            raise ConnectionError("owner connection lost")
        return await client.peer_message(
            text, mode=mode, wake=wake, sender=sender, message_id=message_id
        )

    def holds_message(self, message_id: str) -> bool:
        """Whether the synced window holds a row with ``message_id``.

        How a pilot that stopped waiting tells "the owner admitted my prompt and
        is running it" from "still parked in its prompt queue": the owner adopts
        the caller's id as the user row's id, so the row exists only once admitted.
        """
        try:
            rows = self.display_history_window()
        except Exception:  # noqa: BLE001 — a deferred window holds nothing yet
            return False
        return any(getattr(row, "id", None) == message_id for row in rows)

    async def prompt(
        self,
        text: str,
        images: Sequence[ImageContent] | None = None,
        *,
        message_id: str | None = None,
    ) -> str:
        """Send a prompt to the owner, optionally under a caller-supplied id.

        ``message_id`` becomes the ``ContinuationCommand`` id, which the owner
        adopts as the ``Message`` id and announces back on the user
        ``MessageStartEvent``. A follower TUI needs that round trip for the same
        reason the owner path does: it registers the id it painted a row for and
        matches the announcement against it, so a DISTINCT message with
        colliding words still paints (#228). Without the keyword the TUI's seam
        probe found nothing to hand an id to, registered the entry id-less, and
        an attached follower kept the swallow this class of fix removes.

        The steering twin has always carried identity this way
        (``_send_steer_when_ready`` sends ``command_id=message.id``); this is
        the prompt path catching up with its own sibling. Minted here when the
        caller supplies nothing, which is the historical behaviour.

        RETURNS THE OWNER'S RECEIPT LINE, which is a protocol fact this method
        had been dropping: ``prompt``'s reply IS a sentence (``serving``'
        'prompt admitted', the spool receipt, or the legacy 'prompt queued
        (n)'), and a viewer that discards it cannot tell an admission from a
        deferral. The TUI needs exactly that distinction against a DRAINING
        owner, where the message is queued onto the successor instead of run
        (memo §4.4) — the incident's whole complaint being that a refusal was
        the only report the app could give of a state it could have named.
        Empty for the in-process takeover target, whose ``prompt`` runs the
        whole turn and returns nothing (its caller awaits completion, not a
        receipt).
        """
        # The cold-to-attached seam: a viewer that has been LOOKING at a
        # session starts working in it here, which is the first moment a
        # runtime is actually owed. A no-op once attached, and run again after
        # the wait for the reason ``_await_owner_ready`` documents.
        await self._await_owner_ready()
        target = self._takeover_target
        if target is not None:
            # A takeover means a real in-process Session now owns the
            # conversation. Forward the id only when that target can take one:
            # the seam is optional on SessionProtocol, and a target without it
            # mints its own — the same probe the TUI makes, for the same reason.
            if message_id and "message_id" in inspect.signature(target.prompt).parameters:
                await target.prompt(text, images, message_id=message_id)
            else:
                await target.prompt(text, images)
            return ""
        client = self._client
        if client is None or not client.connected:
            raise ConnectionError(self._unavailable_reason())
        images_wire = [_image_to_wire(image) for image in (images or [])]
        command = (
            ContinuationCommand(
                command_id=message_id,
                session_id=self._session_id,
                text=text,
                images=images_wire,
                inline_ui=True,
            )
            if message_id
            else ContinuationCommand.create(self._session_id, text, images_wire, inline_ui=True)
        )
        return await client.send_command(
            command, streaming=self._streaming, **operator_chat_kwargs(client.send_command)
        )

    async def seed_history(self, messages: list[Message]) -> None:
        # A SEED INVALIDATES A PENDING HYDRATION. Deferral says "no message list
        # has been read yet"; a seed is a caller saying what the history IS, so
        # the deferral is dropped rather than raced. The in-flight read (if any)
        # is left to finish and DISCARD itself — ``_hydrate_deferred`` checks its
        # own token before installing — because cancelling it would fail a
        # snapshot that is legitimately awaiting the same read.
        deferred, self._deferred_history = self._deferred_history, None
        if deferred is not None:
            # The seed IS this facade's history now, so the list installed below
            # is hydrated by construction; leaving the flag down would make
            # every accessor raise over a list that is present and correct.
            self._history_hydrated = True
        if self.history_message_count:
            return
        self._history = list(messages)

    def steer(
        self,
        text: str,
        images: Sequence[ImageContent] | None = None,
        delivery: str | None = None,
    ) -> None:
        self.steer_message(Message.user(text, images), delivery=delivery)

    def steer_message(self, message: Message, delivery: str | None = None) -> None:
        asyncio.create_task(self._send_steer_when_ready(message, delivery=delivery))

    async def _send_steer_when_ready(self, message: Message, delivery: str | None = None) -> None:
        """Retain a queued steer across silent reattach/takeover.

        THE ONE WRITER PATH WHOSE FAILURE HAS NO SENDER TO REPORT IT TO. Every
        other caller of ``_await_owner_ready`` runs inside a worker whose
        exception the app catches and turns into a notice and a composer
        restore; this one is spawned by ``steer_message`` and never awaited, so
        a refused bind died as an unretrieved task exception while its row went
        on promising the ride-along. That is the shape QA round 2 (Q-1)
        measured on the released-cold path: the give-up wakes this waiter into a
        bind against the same unreachable record, the bind raises, and the
        user's already-accepted message is silently gone — falsifying both the
        row and U3's "nothing is lost".

        So the failure is RETRIEVED here and reported through
        ``_steer_failure``, whose app-side handler lifts the steer's rows and
        hands the text back (``OperatorApp._on_steer_undeliverable``). The
        message must never be dropped on the floor: it is text the app already
        echoed as sent, and a steered message has no other owner to fail it.

        A DISPOSED facade is the one silent return, here and above: the app
        that would paint the warning is gone with it.
        """
        try:
            await self._await_owner_ready()
        except Exception as error:  # noqa: BLE001 — reported, never re-raised into a task
            # `ConnectionError` is the documented failure of `_ensure_bound`
            # (an unreachable owner, an engage that produced no runtime, the
            # stopped-session refusal), and it is the only class the path is
            # known to raise. Caught broadly anyway, for the reason
            # `_resolve_recall` gives about the same seam: an unknown raise
            # would otherwise become the very unretrieved-exception bug this
            # block exists to remove.
            self._report_steer_failure(message, str(error))
            return
        target = self._takeover_target
        if target is not None:
            target.steer_message(message, delivery=delivery)
            return
        client = self._client
        if client is None or not client.connected:
            # Same fact as the raise above, reached through the other door: the
            # bind returned but left nothing that can carry the message. The
            # row must stop promising for it too, or this is the silent drop
            # again with a different stack.
            self._report_steer_failure(message, "the bind returned with no connected client")
            return
        command = ContinuationCommand(
            command_id=message.id,
            session_id=self._session_id,
            text=message.text,
            delivery=delivery or "",
            inline_ui=True,
            images=[
                _image_to_wire(block)
                for block in message.content
                if isinstance(block, ImageContent)
            ],
        )
        # THE THIRD DOOR, and the one the two checks above cannot close:
        # `client.connected` is a SNAPSHOT taken one line earlier and the send
        # is a socket round trip, so an owner that dies in between raises HERE
        # (review round 3, MINOR-3 — read, not raced: three kill offsets from a
        # live driver failed to land in the window, which is why the unit cells
        # below force the raise instead). Left unguarded this is the shape QA
        # round 2 (Q-1) filed, one line lower: nothing awaits this task, so the
        # raise is an unretrieved task exception while the row still promises
        # `sends with that next message`.
        #
        # ITS AMBIGUITY, stated rather than hidden: the raise can come FROM
        # `_request_frame` before the frame is written ("not attached", an
        # oversized request) or AFTER it (`OwnerAckTimeout`, a lost connection),
        # and the second shape cannot prove the owner did not receive the
        # message. Handing the text back is still the right gesture — the
        # alternative is the silent drop this method exists to remove — and a
        # user who resends a message the owner already had is the cheaper error.
        try:
            await client.send_command(
                command, streaming=True, **operator_chat_kwargs(client.send_command)
            )
        except Exception as error:  # noqa: BLE001 — reported, never re-raised into a task
            self._report_steer_failure(message, str(error))
            return

    def _report_steer_failure(self, message: Message, detail: str) -> None:
        """Report a steer nothing can carry, through the app's failure seam.

        ONE ACTION FOR ALL THREE DOORS of ``_send_steer_when_ready`` — the bind
        that raised, the bind that returned with no client, and the send itself
        — because they leave the app in one state: a message that was echoed as
        sent and is not going anywhere. The seam is what hands the text back
        and lifts the rows that claimed otherwise.

        Logged BEFORE the report, and the report is skipped when the resolver is
        unarmed: the log line is then the only trace of the failure, which is
        strictly better than the unretrieved exception every door here used to
        produce. A DISPOSED facade reports nothing at all: the app that would
        paint the warning is gone with it (`_send_steer_when_ready`'s one silent
        return).
        """
        if self._disposed:
            return
        logger.info(
            "steer %s could not be delivered for %s: %s",
            message.id,
            self._session_id,
            detail,
        )
        resolver = self._steer_failure
        if resolver is not None:
            resolver(str(message.id))

    def queued_steering(self) -> list[Any]:
        return [
            Message.user(
                str(item.get("text", "") or ""),
                id=str(item.get("id", "") or UNIDENTIFIED_STEER_ID),
            )
            for item in self.frontend_state.queued_steering
        ]

    def recall_steering(self, message: Any) -> bool:
        """Optimistic unsend: True means the op was ISSUED, not that it landed.

        ``SessionProtocol.recall_steering`` is synchronous — the Esc handler
        reads its answer inline — but the authoritative queue lives on the
        owner across a socket, so the real outcome arrives later. The follower
        answers from the state it holds and reports the owner's verdict through
        the ``_recall_resolution`` callback the app installs, exactly as
        ``cancel_subagents`` does for its count.

        The verdict matters because a REJECTION strands the user. By the time
        the owner answers ``that steering message is no longer queued`` the app
        has already put the text in the composer and removed the steer's rows,
        so the message is both still queued on the owner AND sitting in the
        composer ready for Enter — press it and the same message is delivered
        twice. That is the double-send this seam exists to report rather than
        swallow: previously the rejection surfaced only as an unretrieved task
        exception in the log.
        """
        ids = {str(item.get("id", "") or "") for item in self.frontend_state.queued_steering}
        if str(getattr(message, "id", "") or "") not in ids:
            return False
        client = self._client
        if client is None:
            # NO CLIENT, NO RECALL. ``True`` is what makes the app commit
            # irreversibly — the composer takes the text and the steer's rows
            # leave the transcript — so answering it while issuing no op at all
            # is the exact silent double-send this seam exists to remove,
            # reached through a different door: the message is still queued on
            # the owner, the text is in the composer, and the rejection
            # callback never fires because there is no request to fail.
            # ``_client`` is None after ``dispose`` and for the whole window
            # between a dropped socket and a reattach, which is precisely the
            # disconnect-mid-recall case. Declining leaves the steer queued to
            # ride the next boundary — what the press would have done anyway.
            return False
        self._recall_task = asyncio.ensure_future(self._resolve_recall(client, str(message.id)))
        return True

    async def _resolve_recall(self, client: AttachClient, command_id: str) -> None:
        """Tell the app whether the owner actually unsent the steer."""
        try:
            await client.recall_steer(command_id)
        except Exception:
            # Every failure shape is the same fact to the user: the composer
            # holds text the owner may still deliver. A lost socket cannot be
            # told apart from an explicit rejection here, and guessing wrong
            # in the quiet direction is what produces a silent double-send.
            resolver = self._recall_resolution
            if resolver is not None:
                resolver(command_id)

    def set_steer_failure(self, resolver: Callable[[str], None] | None) -> None:
        """Install the app's handler for a steer whose bind was refused.

        Called with the undelivered message's id. The steer twin of
        :meth:`set_recall_resolution` and armed the same way, on adoption,
        because the failure arrives asynchronously on a task the app never
        awaits — there is no synchronous press to install a resolver in.
        """
        self._steer_failure = resolver

    def set_recall_resolution(self, resolver: Callable[[str], None] | None) -> None:
        """Install the app's handler for a recall the owner did NOT honour.

        Called with the recalled message's command id when the op failed, so
        the app can warn that the steer may still be delivered. ``None``
        disarms it.
        """
        self._recall_resolution = resolver

    def abort(self, reason: str = "interrupted") -> None:
        client = self._client
        if client is None or not client.connected:
            return  # nothing to abort on; the local end is what the app shows
        task = asyncio.create_task(client.abort())
        task.add_done_callback(_log_abort_failure)

    async def interrupt(self) -> str:
        """Stop this session's CURRENT WORK and return the owner's receipt.

        THE AWAITING TWIN OF :meth:`abort`, and the reason it exists is the
        receipt. The control frame is the same one — the runtime's ``abort`` op
        (``ServingSessionHandle.abort``), which stops this turn, cancels the
        children it started and spares backgrounded ``bash`` jobs. What
        :meth:`abort` throws away is the runtime's own sentence describing what
        actually settled; a caller that has a user waiting on the press (the
        desktop's Stop button and Esc) must be able to show it instead of
        guessing. ``abort`` keeps its fire-and-forget shape for its existing
        callers, which have no request left to answer into.

        NOT the kill switch. ``request_stop`` ends the session and its process;
        this ends one turn and leaves both running, which is what a button
        labelled "stop this session's current work" promises. There is no
        escalation ladder here and deliberately so: a ladder only works where
        the second rung is offered on screen, and this surface has none — a
        second press is simply a second interrupt, a no-op because nothing is
        left.

        RAISES when there is no attached client rather than resolving a
        no-op, so the caller can tell "nothing to interrupt" from "the owner
        went away". The desktop route maps a cold session to an ``idle`` answer
        before it reaches here, so this raise is the genuine transport failure
        (``ConnectionError``/``RuntimeError``/``TimeoutError``), which its error
        ladder already answers as a 503.
        """
        client = self._client
        if client is None or not client.connected:
            raise ConnectionError("not attached")
        return await client.abort()

    async def request_stop(self) -> str:
        """Stop the session this follower is watching — deliberately.

        Marks the intent BEFORE the op is sent: the owner's graceful stop
        closes this very socket, and the disconnect handler must read that
        EOF as the stop landing, not as owner death to recover from.

        ...and CLEARS it again if the request failed, which is the other half
        of that bargain. Both failure shapes are reachable and both tell the
        user the stop did not happen — no client attached, and an owner too
        old to know the op answering unknown-op — so latching the flag on
        them would silently disable owner-death recovery for the rest of the
        session: the user keeps working in a viewer that will never take over
        when its owner is genuinely killed hours later (round-3 MAJOR-1).
        Only a stop that was actually ACCEPTED may suppress recovery.

        The wire variant — another process stopped the owner while this
        follower watched — arrives instead as the owner's ``stopping``
        announcement, which ``_on_disconnected`` reads.
        """
        self._deliberate_stop = True
        try:
            if self._client is None:
                raise ConnectionError("not attached")
            return await self._client.request_stop()
        except BaseException:
            self._deliberate_stop = False
            raise

    # -- turn supplements (memo §2.7) ---------------------------------------

    async def supplements_for(self, anchors: Sequence[str]) -> dict[str, dict[str, Any]]:
        """``{anchor: newest supplement row}`` for the anchors asked about.

        The lazy read a surface makes when an answer row mounts (memo §2.11).
        A detached or recovering facade answers ``{}`` — a read that cannot
        run paints nothing, and raising here would turn "no rows yet" into an
        error path on every resume. An owner that predates the op answers an
        error frame, which is swallowed the same way: older owner, no rows.
        """
        client = self._client
        if client is None or self._recovering or not client.connected:
            return {}
        try:
            return await client.supplements_for(anchors)
        except Exception:  # noqa: BLE001 — a read that fails paints nothing
            logger.debug("supplements_for could not be read", exc_info=True)
            return {}

    async def supplement_cancel(self, anchor: str, job: str) -> str:
        """Cancel a running supplement job; a settled one answers neutrally.

        RAISES when there is no attached client (the caller shows a notice),
        and an owner from before the feature raises the dispatch's own sentence
        — both are states the ``/highlights`` command reports rather than
        pretends away.
        """
        client = self._client
        if client is None or not client.connected:
            raise ConnectionError("not attached")
        return await client.supplement_cancel(anchor, job)

    async def submit_location_fix_local(self, frame: dict[str, Any]) -> dict[str, Any]:
        client = self._client
        if client is None or not client.connected:
            raise ConnectionError("not attached")
        return await client.location_provide_local(frame)

    async def cancel_location_request_local(
        self, request_id: str, reason: str = "cancelled"
    ) -> dict[str, Any]:
        client = self._client
        if client is None or not client.connected:
            raise ConnectionError("not attached")
        return await client.location_cancel_local(request_id, reason)

    async def supplement_steer(self, anchor: str, job: str, text: str) -> str:
        """Cut the in-flight attempt and start version + 1 with ``text``."""
        client = self._client
        if client is None or not client.connected:
            raise ConnectionError("not attached")
        return await client.supplement_steer(anchor, job, text)

    async def supplement_restart(self, anchor: str, job: str) -> str:
        """Start version + 1 with the previous instruction (the Retry)."""
        client = self._client
        if client is None or not client.connected:
            raise ConnectionError("not attached")
        return await client.supplement_restart(anchor, job)

    async def credential_op(self, action: str, key: str = "", value: str = "") -> dict[str, Any]:
        """Run one ``/credential`` verb on the owner's store.

        The viewer hosts the masked paste (the user is sitting HERE) and the
        owner holds the value (the agent's bash commands run THERE), so this is
        the seam between the two halves. A disconnected viewer answers
        ``unavailable`` rather than raising: the caller turns that into a
        notice naming what happened, which is the whole point of the fix — a
        capability that cannot run must SAY so instead of reporting a boot
        state that will never resolve.
        """
        client = self._client
        if client is None or self._recovering or not client.connected:
            return {"ok": False, "reason": "disconnected"}
        try:
            answer = await client.credential(action, key, value)
        except Exception:  # noqa: BLE001 — a lost owner is a notice, not a crash
            logger.debug("credential op failed", exc_info=True)
            return {"ok": False, "reason": "disconnected"}
        return answer if isinstance(answer, dict) else {"ok": False, "reason": "unavailable"}

    async def mcp_credentials_op(self, body: dict[str, Any]) -> dict[str, Any]:
        client = self._client
        if client is None or self._recovering or not client.connected:
            raise RuntimeError("The MCP credential owner is disconnected")
        return await client.mcp_credentials(body)

    async def variables_op(
        self, action: str, key: str = "", value: str = "", value_type: str = ""
    ) -> dict[str, Any]:
        """Run one code-memory verb on the OWNER's eval kernel.

        The namespace this reads is the eval kernel's, and the kernel runs beside
        the owner's turn loop — so a viewer that answered from anything local
        would report a namespace no cell in this conversation ever mutates. The
        verbs themselves are the owner's (``ServingSessionHandle.variables_op``
        → the shared table), so both session shapes execute one implementation.

        A disconnected viewer RAISES. Deliberately not the
        ``{"ok": False, "reason": "disconnected"}`` shape ``credential_op``
        answers: a lost owner is transient and retryable, and the route's
        ``errors()`` ladder already words it for every neighbouring route, while
        the one state this surface has for "cannot read" (
        ``unsupported``) is a claim about the owner's BUILD — a user told that
        would go and update a backend that is not the problem.
        """
        client = self._client
        if client is None or self._recovering or not client.connected:
            raise ConnectionError("the session runtime is not attached")
        try:
            answer = await client.variables(action, key, value, value_type)
        except RuntimeError as error:
            # An owner too old to know the op answers ``unknown op``: that IS a
            # fact about its build, and the panel's sentence for it is exactly
            # "update the backend".
            if "unknown op" in str(error):
                return {"state": "unsupported"}
            raise
        if not isinstance(answer, dict):
            return {"state": "unsupported"}
        return answer

    async def register_secret_redaction(self, value: str) -> None:
        """Hand one §6 value to the owner so IT registers it for redaction.

        The viewer's registration is the broker's fallback for a runtime that
        registered nothing (``ServingSessionHandle`` skips its own registration
        when no store existed at its boot, §13). The ``VariableStore`` the notice
        must reach lives in the owner's process — the one whose bash and eval
        redactors read it — so this is a forward, not a local write.

        It RAISES rather than reporting an "unavailable" result when the owner
        cannot be reached, REFUSES, or does not answer inside the forward budget:
        the caller is a §6 sink, and a sink that cannot register the value must
        not acknowledge, so the broker fails closed and denies the child instead
        of serving a value nothing can scrub. A silent success here would BE that
        leak. The value is never logged, journalled, announced or streamed on
        either side; this method only carries it.
        """
        client = self._client
        if client is None or self._recovering or not client.connected:
            raise ConnectionError(
                "the runtime is not attached, so it cannot register this redaction"
            )
        await client.register_secret_redaction(value)

    # -- operator → subagent composer (docs/SUBAGENT_COMPOSER.md §3.4 item 5) ---
    #
    # The SAME five names as the owner's ``Session`` so the TUI calls
    # ``self._session.child_input(...)`` whether it owns the session or follows
    # it. Every one awaits the owner's answer: the composer has to paint
    # ``outcome`` (injected|queued|resumed) and re-key on a resumed id, which an
    # optimistic fire-and-forget could not report.

    async def _child_client(self) -> AttachClient:
        await self._await_owner_ready()
        client = self._client
        if client is None or not client.connected:
            raise ConnectionError("not attached")
        return client

    async def child_input(
        self,
        job_id: str,
        message: Message,
        *,
        delivery: str | None = None,
        resume: bool = False,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Send an operator composer row to ONE subagent through the owner.

        ``message`` is the row the TUI built exactly as it builds a parent
        steer (``Message.user(text, images, audio, documents, id=…)``); it is
        serialised to the wire here — images inline, audio inline, documents
        as digest refs the owner resolves with ``document_blocks``.
        """
        from local_operator.harness.types import AudioContent, DocumentContent

        images = [_image_to_wire(b) for b in message.content if isinstance(b, ImageContent)]
        audio = [
            {"data_b64": b.data, "mime_type": b.mime_type}
            for b in message.content
            if isinstance(b, AudioContent)
        ]
        files = [
            {
                "digest": b.digest,
                "name": b.filename,
                "mime_type": b.mime_type,
                **({"path": b.path} if b.path else {}),
            }
            for b in message.content
            if isinstance(b, DocumentContent) and b.digest
        ]
        return await self.admit_child_input(
            job_id,
            message.text,
            command_id=str(message.id),
            images=images,
            audio=audio or None,
            files=files or None,
            input_mode=str(getattr(message, "input_mode", "") or "") or None,
            input_path=str(getattr(message, "input_path", "") or "") or None,
            delivery=delivery,
            resume=resume,
            model=model,
            inline_ui=True,
        )

    async def admit_child_input(
        self,
        job_id: str,
        text: str,
        *,
        command_id: str,
        images: list[dict[str, str]],
        audio: list[dict[str, str]] | None = None,
        files: list[dict[str, Any]] | None = None,
        input_mode: str | None = None,
        input_path: str | None = None,
        delivery: str | None = None,
        resume: bool = False,
        model: str | None = None,
        inline_ui: bool = False,
    ) -> dict[str, Any]:
        """The WIRE-shaped twin of :meth:`child_input` — ``admit_prompt``'s shape.

        The desktop route hands over its ``Prompt`` body's dicts verbatim (images
        inline, ``files`` as ``FileRef`` digests the OWNER resolves, audio
        inline); the TUI's :meth:`child_input` serialises its ``Message`` into
        the same call. The peer-owner document refusal and the busy-delivery
        capability check are ``admit_prompt``'s, applied identically: a child
        row is a user row and must not be downgraded any more than a parent one.
        """
        if files and self.runtime_locality == "another-machine":
            from local_operator.session.errors import RemoteDocumentUnsupported

            raise RemoteDocumentUnsupported()
        client = await self._child_client()
        if (
            delivery
            and delivery != "steer"
            and not getattr(client, "_busy_delivery_supported", False)
        ):
            from local_operator.session.runtime.types import BUSY_DELIVERY_UNSUPPORTED

            raise ValueError(BUSY_DELIVERY_UNSUPPORTED)
        return await client.child_input(
            job_id,
            text,
            command_id=command_id,
            images=images,
            audio=audio or None,
            files=files or None,
            input_mode=input_mode or "",
            input_path=input_path or "",
            delivery=delivery or "",
            resume=resume,
            model=model,
            inline_ui=inline_ui,
        )

    async def child_set_model(
        self,
        job_id: str,
        *,
        provider: str | None = None,
        model_id: str | None = None,
        effort: str | None = None,
    ) -> dict[str, Any]:
        client = await self._child_client()
        return await client.child_set_model(
            job_id, provider=provider, model_id=model_id, effort=effort
        )

    async def child_recall(self, job_id: str, command_id: str) -> bool:
        """True when the owner removed the queued row; False when it was gone."""
        client = await self._child_client()
        try:
            await client.child_recall(job_id, command_id)
        except RuntimeError as error:
            if "no longer queued" in str(error):
                return False
            raise
        return True

    async def child_pause(self, job_id: str, *, reason: str = "") -> dict[str, Any]:
        client = await self._child_client()
        return await client.child_pause(job_id, reason=reason)

    async def child_status(self, job_id: str) -> dict[str, Any]:
        client = await self._child_client()
        payload = await client.child_status(job_id)
        return dict(payload) if isinstance(payload, dict) else {}

    def cancel_subagents(self, reason: str = "interrupted") -> int:
        """Optimistic cancel: returns the running count the offer promised.

        ``SessionProtocol.cancel_subagents`` is synchronous (the Esc handler
        reads its count inline), but a follower's authoritative count lives on
        the owner across an async socket. The follower issues the typed
        ``cancel_subagents`` op and, when the owner confirms the REAL number,
        replaces its optimistic notice via the ``_cancel_resolution`` callback
        the app installs — so the completion text always reflects what actually
        stopped, never a guessed zero. Returning the current running count
        keeps the synchronous contract honest for the frame it is read on.
        """
        client = self._client
        if client is None:
            return 0
        offered = self.running_subagents()
        task = asyncio.ensure_future(self._resolve_cancel(client))
        self._cancel_task = task
        return offered

    async def _resolve_cancel(self, client: AttachClient) -> None:
        try:
            stopped = await client.cancel_subagents()
        except Exception:
            stopped = -1
        resolver = self._cancel_resolution
        if resolver is not None:
            resolver(stopped)

    @property
    def active_agent(self) -> str:
        # Allow-listed immutable scalar, read per frame by the band's
        # active-profile segment and by `_poll_subagents` at 1 Hz.
        return self._read_state_field("active_agent")

    @property
    def active_team_name(self) -> str:
        # Allow-listed immutable scalar; same per-frame band path as
        # `active_agent`.
        return self._read_state_field("active_team")

    def restored_usage(self) -> Usage | None:
        # Copying path: `Usage` is accumulated in place elsewhere in the
        # harness, so a shared instance is one `+=` from corrupting state.
        return self.frontend_state.last_usage

    def restored_spend(self) -> SessionSpend | None:
        """The durable spend record this viewer read out of the journal.

        Scope, stated because the absence is a deliberate one: a COLD open
        reads the record from the suffix it already fetched, which is this
        surface's only access to the owner's money (there is no runtime to ask
        and no `Transcript` to index). A WARM attach adopts the owner's
        canonical state instead, whose ``cumulative_parent_cost`` and
        ``cost_knowledge`` are the same number one wire hop away — so
        ``None`` here means "ask the owner's state", never "this session has
        no spend".
        """
        details = getattr(self, "_cold_spend", None)
        if not details:
            return None
        return SessionSpend.from_details(details)

    def restored_search_spend(self) -> tuple[dict[str, Any], ...]:
        """No rows recovered on a VIEWER: the transcript is the runtime's.

        Declared and implemented rather than left to a duck-probe, because the
        TUI reads it on the resume path and an absent member there degrades the
        band to a silently-short figure -- the shape of the /team and /agent
        regressions.

        An empty tuple is a SCOPE decision, not a capability limit: the search
        spend a viewer would show comes from a process-wide ledger keyed by
        session id (``web_search.cost.SEARCH_SPEND``), and the viewer's own
        process holds no rows for the owner's searches, so recovering rows from
        the journal here would not reach the screen this member feeds. Routing a
        viewer's search spend from the runtime is its own change; until then an
        empty tuple leaves the ledger untouched, which renders as absence rather
        than as a confident ``$0.0000``.
        """
        return ()

    def running_subagents(self) -> int:
        # Clone-free: `frontend_state` deep-copies every job for this one integer,
        # and the TUI asks it per retention check and per stop ladder -- ~2.5 ms
        # of the viewer's loop each time at a 252-row roster.
        if self._frontend_store is None:
            raise RuntimeError("frontend state has not synchronized")
        return self._frontend_store.running_task_count()

    def runtime_model_catalogue(self) -> list[dict[str, Any]]:
        """The owner's offerable model rows, as published canonical state.

        A follower's own provider controller describes the follower's
        credentials, which are not the ones the shared session can run on —
        the picker must offer the owner's rows (D3, review round 2).
        """
        return [dict(row) for row in self.frontend_state.model_catalogue]

    def set_gate_refusal_handler(self, handler: Callable[[BaseException], None] | None) -> None:
        """Where a REFUSED gate reply goes, for a host that has somewhere to say it.

        Separate from the approval handler because it answers a question that
        arises AFTER that handler returned: the pane pressed the key, and the
        owner refused the answer. Without a channel the refusal was swallowed by
        the race arm below and the operator watched a card do nothing (design
        round 2, D9 — the third door round 1's D1 named, verified with a real
        client on a real socket). A host with no surface for it leaves this unset
        and the refusal is logged.

        The channel speaks ONCE PER REFUSAL STATE: the same gate refused again
        is not re-sent (``_refusal_is_new_state`` — beat-2 F-B measured the
        repeats as 15+ verbatim copies). The sentence is about the parked state,
        and a repeat reports that state has not moved; a NEW gate or a changed
        sentence is a new state and speaks.
        """
        self._gate_refusal_handler = handler

    def set_gate_undelivered_handler(self, handler: GateUndeliveredHandler | None) -> None:
        """Where an answer that never reached the owner goes, for a host with a voice.

        ``handler`` receives the gate's KIND (``"ask"`` or ``"approval"``) and
        its IDENTITY — the same ``(kind, request_id, question_index)`` tuple the
        ladder keys bridges on — so a host that keeps a setted receipt for one
        card can retract THAT row and no other (agent review round 3, A12 = QA
        Q5: a kind alone let an undelivered approval that wrote no receipt of its
        own remove the previous, DELIVERED one). Optional in the same way
        ``set_gate_refusal_handler`` is: a host with no surface for it leaves this
        unset and the drop stays in the log.
        """
        self._gate_undelivered_handler = handler

    def set_approval_handler(self, handler: ApprovalGate | None) -> None:
        self._approval_handler = handler
        self._maybe_start_gate()

    def set_ask_handler(self, handler: AskUserFn | None) -> None:
        self._ask_handler = handler
        self._maybe_start_gate()

    def subscribe(self, handler: EventHandler) -> Callable[[], None]:
        self._handlers.append(handler)
        if len(self._handlers) == 1:
            self._drain_buffered_events()

        def unsubscribe() -> None:
            if handler in self._handlers:
                self._handlers.remove(handler)

        return unsubscribe

    def _observe_events(self, handler: EventHandler) -> Callable[[], None]:
        """Tap current backlog and new frames without becoming the first consumer.

        Unseeded sync arrivals wait for their final order. The caller still
        owns the replay; draining it must not notify observers again.
        """
        self._event_observers.append(handler)
        for event in tuple(self._buffered_events):
            if id(event) not in self._pending_observer_ids:
                self._notify_event_handlers([handler], event)

        def unsubscribe() -> None:
            if handler in self._event_observers:
                # Delete an in-memory callback by index, not a filesystem entry.
                del self._event_observers[self._event_observers.index(handler)]

        return unsubscribe

    async def retire_if_unused(self) -> str:
        """Offer this viewer's runtime back if the session was never used.

        Called when a viewer LEAVES a session it engaged eagerly — the TUI is
        quitting, or `/resume` is moving to a different conversation. Without
        it, eager engagement would leak one idle runtime per terminal opened
        and closed without a message.

        This method only ASKS. Whether the runtime actually goes is decided by
        the runtime itself, which alone can see the things that make stopping
        unsafe — a wake that just fired, a peer's message arriving, a second
        terminal attached to the same session. See
        ``RuntimeServer._retire_if_pristine``.

        Never raises. Every failure means "the runtime stays up", which is the
        same outcome as before this existed: the residency drain reaps it once
        nobody is attached. A shutdown path is the wrong place to surface an
        error nobody can act on.
        """
        client = self._client
        if client is None or not client.connected:
            return "no runtime attached"
        if self._snapshot_clients:
            # The connection dispatches requests serially. Waiting for a retire
            # reply behind a held copy blocks navigation until BOTH RPCs time
            # out, losing the very result its socket lease protects. A copy is
            # ongoing work, never evidence of an unused runtime; keep it alive.
            return "fork snapshot is still in progress"
        ask = getattr(client, "retire_if_pristine", None)
        if not callable(ask):
            return "client cannot ask for retirement"
        try:
            return str(await cast(Callable[[], Awaitable[str]], ask)())
        except Exception as exc:  # noqa: BLE001 — the drain is the fallback
            logger.debug("retire-if-pristine request failed", exc_info=True)
            return f"request failed: {exc}"

    async def dispose(self) -> None:
        self._disposed = True
        self._discard_frontend_applies(stop=True)
        # A pending hydration belongs to the facade and must not outlive it: the
        # read is a worker-thread journal parse, and the token drop is what stops
        # a late answer installing a message list into a disposed viewer.
        deferred, self._deferred_history = self._deferred_history, None
        if deferred is not None and deferred.task is not None and not deferred.task.done():
            deferred.task.cancel()
        self._fail_prompt_completion_waiters("viewer disposed while awaiting turn completion")
        # A RETAINED dial's landing task must not outlive the facade it belongs
        # to: its whole job is to install state here, and the client it holds is
        # a residency term of the runtime's exit predicate — a viewer closing the
        # window must hand that slot back rather than wait out
        # ``SYNC_LANDING_DEADLINE_S``. Cancelled rather than awaited: delivery is
        # at an await point, and the task's cleanup re-checks the future's
        # identity before touching the client below (``_abandon_landing_claim``).
        self._cancel_landing_task()
        self._socketed_unsynced = False
        # A sleeping degraded-resync backoff would otherwise outlive the facade
        # and re-enter a refresh against a client dispose is about to drop.
        self._cancel_degraded_resync_retry()
        refresh = self._display_refresh_task
        if refresh is not None and refresh is not asyncio.current_task() and not refresh.done():
            refresh.cancel()
            await asyncio.gather(refresh, return_exceptions=True)
        if self._gate_task is not None:
            self._gate_task.cancel()
        recovery = self._recovery_task
        if recovery is not None and recovery is not asyncio.current_task():
            # The takeover callback adopts the real Session and disposes this
            # facade FROM the recovery task. Cancelling or joining the current
            # task there interrupts adoption halfway through and strands the
            # lease winner.
            recovery.cancel()
            # Cancellation is cooperative: without joining, an in-flight retry
            # sleep can outlive this facade until the app's event loop closes.
            # Wait here so normal TUI shutdown leaves no recovery task pending.
            await asyncio.gather(recovery, return_exceptions=True)
        if self._client is not None:
            if self._client not in self._snapshot_clients:
                self._client.close()
            # A pending snapshot owns the final close, including failure and
            # cancellation. No new socket, create retry, or owner restart occurs.
            self._client = None
        self._dispose_source_domain()


_DEFAULT_RESTORE_COLD_DETAILS = AttachedSession._restore_cold_details


def _prepare_cold_install(
    state: FrontendSessionState,
) -> tuple[FrontendSessionState, dict[int, tuple[JobState, JobState]]]:
    """The cold install's state-sized work, for a worker thread (``AttachedSession.cold``).

    Builds the new store's frozen canonical state off the serving loop.
    ``SnapshotJobs`` now retains canonical frozen rows directly and detaches
    lazily on read, so no eager ``SnapshotJobs.detach`` pass is needed; the
    empty dict keeps the return tuple shape compatible.
    """
    return freeze_new_store_state(state), {}


def _swallow_future(future: asyncio.Future[Any]) -> None:
    """Retrieve a future's outcome when its waiter has given up on it.

    A RETAINED dial's sync future outlives its landing task by design: the wait
    shields it (cancelling it would make ``_on_frontend_sync`` raise inside the
    pump over a healthy socket), so at the landing deadline there is a future
    still pending whose eventual failure — the pump's own reason when the socket
    is finally closed — would otherwise be reported by the loop as "Future
    exception was never retrieved". Same job ``_log_abort_failure`` does for a
    task, and deliberately quiet: the read was already answered cold and the
    abort was intentional.
    """
    if not future.cancelled():
        future.exception()


def _log_abort_failure(task: asyncio.Task[Any]) -> None:
    """A mid-recovery abort raises ``ConnectionError("not attached")``.

    ``asyncio.create_task`` without a done-callback left that as "Task
    exception was never retrieved" in the operator log (12 rows in one
    morning). DEBUG, not ERROR: the local turn end is already what the
    app shows, and a detached client has nothing to abort on.
    """
    if task.cancelled():
        return
    exc = task.exception()
    if exc is None:
        return
    logger.debug("remote abort failed", exc_info=exc)


async def _await_handler(result: Any) -> None:
    """Turn an EventHandler's generic Awaitable into a concrete coroutine.

    ``asyncio.create_task`` intentionally requires a coroutine rather than the
    broader Awaitable protocol. This wrapper preserves the SessionProtocol's
    sync-or-async handler contract without weakening types at the call site.
    """
    await result


def _settled_gate_receipt(pending: Any, approved: bool | None) -> str:
    """The receipt for a gate whose answer LANDED even though its ack did not.

    The owner's own vocabulary, spelled once here rather than at the retry site:
    an approval settles as ``approved``/``denied`` and a question as ``answered``
    (``session/runtime/serving.py::approval_answer``/``ask_answer``). Returning it
    is what lets the retry report the SETTLEMENT the operator caused instead of a
    transport error over a card that is already gone from their screen.

    THE VALUE IS THIS CALLER'S, AND THAT IS EARNED RATHER THAN ASSUMED. A gate
    that settled under a COMPETING front end would have refused this caller's
    attempt outright — the owner's ``_resolve_pending`` finds no parked future and
    the client raises. Reaching here means the attempt was SENT and then TIMED OUT,
    i.e. the owner still held the gate when it arrived, so this caller's value is
    the one that was applied. The folded state cannot name the winning value
    (``pending_gate`` is gone by the time the retry returns), so if that reasoning
    is ever weakened the receipt must be re-derived rather than trusted (agent
    review round 1, MINOR-4).
    """
    if getattr(pending, "kind", "") == "approval":
        return "approved" if approved else "denied"
    return "answered"


def _journal_witnessed_cut_off(transcript: Any, store: Any, cause: str) -> None:
    """Publish a witnessed cut-off's durable outcome, on a worker thread.

    The executor body of :meth:`AttachedSession._journal_witnessed_cut_off`,
    kept module-level so the read-heavy work (a registry scan plus a transcript
    parse) cannot reach back into the facade and so the whole thing is one
    testable call. Never raises: a sidebar notice is not worth a task
    exception in the operator's log.

    ``cause`` is the viewer's own verdict token, and it is only used when the
    classifier refuses to classify — see the caller's docstring for why that is
    safe (the record it writes is provisional and the live owner's real outcome
    supersedes it).
    """
    from local_operator.incidents import render_cut_off_reason
    from local_operator.session.attention import bootstrap_transcript

    try:
        bootstrap_transcript(
            transcript,
            store,
            witnessed_cut_off=(cause, render_cut_off_reason(cause)),
        )
    except Exception:  # noqa: BLE001 — the verdict it describes is already painted
        logger.debug("journalling the witnessed cut-off failed", exc_info=True)


def _pending_request(state: Any) -> PendingRequest | None:
    if state is None:
        return None
    return PendingRequest(
        request_id=state.request_id,
        kind=state.kind,
        title=state.title,
        detail=state.detail,
        options=state.options,
        secret=state.secret,
        question_index=state.question_index,
        question_total=state.question_total,
        # `PendingGateState` is `extra="allow"`, so these ride the frontend-state
        # contract as extras rather than declared fields — but this rebuild
        # enumerates, so anything not named here is dropped. This is the path
        # `_maybe_start_gate` feeds `_run_ask` from on the DEFAULT detached
        # topology (the projection fold is the phone's path), so a field missing
        # here never reaches the terminal picker however well the projection
        # carries it. `getattr` with the dataclass default keeps an older owner's
        # gate state (which has neither key) safe.
        recommended=(raw if isinstance(raw := getattr(state, "recommended", None), int) else None),
        persist=bool(getattr(state, "persist", False)),
        # Additive policy keys, defaulted so an older owner's gate state (which
        # has neither) rebuilds as "not stated" rather than failing the card.
        approval_mode=str(getattr(state, "approval_mode", "") or ""),
        approval_provenance=str(getattr(state, "approval_provenance", "") or ""),
        approval_global_mode=str(getattr(state, "approval_global_mode", "") or ""),
        # Team Bridge flags (team-bridge-egress.md: "Cards"). Enumerated here for the same reason as
        # the policy keys: an un-named extra is dropped by this rebuild, and a
        # dropped ``bridge_latched`` would let the viewer offer allow-all or
        # background-approve a card that must reach a person. ``bool`` of the
        # raw value: anything truthy reads as latched (fail closed).
        taint_raised=bool(getattr(state, "taint_raised", False)),
        bridge_latched=bool(getattr(state, "bridge_latched", False)),
        person_only=bool(getattr(state, "person_only", False)),
        plain_text_detail=bool(getattr(state, "plain_text_detail", False)),
        detail_review_required=bool(getattr(state, "detail_review_required", False)),
        bridge_notice=str(getattr(state, "bridge_notice", "") or ""),
        profile_proposal_ids=(
            [str(pid) for pid in ids if isinstance(pid, str)]
            if (ids := getattr(state, "profile_proposal_ids", None)) and isinstance(ids, list)
            else None
        )
        or None,
    )


def _image_to_wire(image: ImageContent) -> dict[str, Any]:
    """One image block as the owner's control socket carries it.

    ``marker`` rides along when the producer knows one, because the transport
    can REFUSE an attachment and has to name the chip the user is looking at:
    ``markers`` in ``attach_client._refit_images`` prefers it and falls back to
    the wire position. Omitted rather than sent as ``null`` when there is none,
    so a producer with no chips (the phone relay, a tool result) leaves the
    fallback in charge and the frame stays the shape older owners parse.

    Emitting it here is what makes the lookup reachable at all: the field is
    ``exclude=True`` on :class:`ImageContent`, so no ``model_dump`` carries it
    and this is the only seam that can (design round 2, D8 — the lookup shipped
    while nothing populated it, and the refusal went on quoting the position).
    """
    block: dict[str, Any] = {"data_b64": image.data, "mime_type": image.mime_type}
    if image.marker is not None:
        block["marker"] = image.marker
    return block
