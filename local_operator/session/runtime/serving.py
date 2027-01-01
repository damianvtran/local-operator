"""Sessions the daemon owns: started from the phone, run in-process.

An owned session is a full harness ``Session`` built with the same
composition root as the CLI (:func:`session_factory.create_session`), wrapped
in the :class:`~local_operator.session.runtime.server.SessionHandle`
contract and registered through the SAME loopback socket path a TUI uses.
That last part is the design's keystone: the daemon's web layer never
branches on who owns a session, so a phone-started session and a terminal
session are indistinguishable to the UI — and connection failure handling
(re-dial, degraded, ended) has exactly one implementation.

Approval and ask gates are installed at spawn: the harness calls them when a
tool needs the user, and this bridge parks the call on a future whose
resolution arrives as a control request from the phone. The pending request
is on the projection the whole time, so a phone that opens mid-approval sees
the card — a question for the user is the most prominent thing on screen
(branding.md §7), and "the agent is waiting" must survive a phone restart.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import contextlib
import functools
import inspect
import json
import logging
import re
import secrets
import sys
import threading
import time
import unicodedata
import uuid
import weakref
from asyncio import InvalidStateError
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Literal,
    TypeVar,
    cast,
)

from local_operator.asks.surfaces import UNVERIFIED as UNVERIFIED_SURFACE
from local_operator.buildwatch import UpdateLock
from local_operator.buildwatch import wake_within_window as _wake_within_window
from local_operator.harness.approval import ACCOUNT_PROFILE_GATE
from local_operator.harness.approval import AUTO_MODE_EFFECT as _AUTO_MODE_EFFECT
from local_operator.harness.approval import (
    GATE_TIMEOUT_CUSTOM_TYPE as _GATE_TIMEOUT_CUSTOM_TYPE,
)
from local_operator.harness.approval import (
    LOOSENING_KEPT_BY_ASK_NOTICE as _LOOSENING_KEPT_BY_ASK_NOTICE,
)
from local_operator.harness.approval import (
    LOOSENING_REFUSED_NOTICE as _LOOSENING_REFUSED_NOTICE,
)
from local_operator.harness.approval import MUSIC_UPLOAD_GATE
from local_operator.harness.approval import (
    REARM_KEPT_BY_AUTO_NOTICE as _REARM_KEPT_BY_AUTO_NOTICE,
)
from local_operator.harness.approval import (
    loosening_is_authorised as _loosening_is_authorised,
)
from local_operator.harness.approval import transition_authority
from local_operator.harness.jobs import TRAJECTORY_SEQ_KEY
from local_operator.harness.profile_gate_context import (
    current_gate_proposal_ids,
    note_explicit_gate_denial,
)
from local_operator.harness.rows import user_row_text
from local_operator.harness.types import (
    AgentEndEvent,
    AgentEvent,
    ModelChangeEvent,
    SubagentEndEvent,
    SubagentStartEvent,
)
from local_operator.profile_actions import ProfileActionReply
from local_operator.session.runtime.inline_ui_egress import (
    InlineUiEvents,
    bound_event_with_inline_ui,
)
from local_operator.session.runtime.types import JOURNAL_ORDER_EVENT

if TYPE_CHECKING:
    from local_operator.harness.types import AudioContent, DocumentContent, ImageContent
    from local_operator.secrets.session import SessionRegistration
    from local_operator.session.errors import RuntimeRetiring
    from local_operator.session.runtime.publication import PublicationGate

from local_operator.mobile.command_reservation import CommandReservations
from local_operator.mobile.projection import (
    ProjectionFold,
    bind_owner_fork_point,
    bind_owner_identity,
    effective_owner_identity,
)
from local_operator.mobile.types import (
    PendingRequest,
    SessionProjection,
    approval_pending_request,
    ask_pending_request,
    stamp_gate_payload,
)

# The conversation's own recorded approval choice: read at construction, written
# by ``/approvals``. Module-scope because the module is stdlib-only (its docstring
# explains why it must stay that way for the resume path).
from local_operator.session.approval_policy import (
    OVERRIDE_FILENAME as _APPROVAL_OVERRIDE_FILENAME,
)
from local_operator.session.approval_policy import may_inherit_local_auto
from local_operator.session.approval_policy import (
    read_override as _read_approval_override,
)
from local_operator.session.approval_policy import (
    write_override as _write_approval_override,
)
from local_operator.session.goal_judge import (
    goal_is_working,
    hold_for_user_stop,
    release_user_stop,
)

# The `/loop` argument vocabulary, imported rather than spelled out: `--stop` and
# `--clear` have to mean the same thing in this dispatcher as in the TUI's two
# handlers, and a second copy of the words is how `--stop` would cancel a loop in
# one window and start one toward the literal goal `--stop` in another.
from local_operator.session.goal_loop import LOOP_CLEAR_ARGS, LOOP_STOP_ARGS
from local_operator.session.runtime.inbox import SOURCE_PEER, SOURCE_USER
from local_operator.session.runtime.server import (
    _SWITCH_SLASH_COMMANDS,
    AckDetail,
    SessionHandle,
)
from local_operator.session.runtime.server import audio_blocks as _audio_blocks
from local_operator.session.runtime.server import document_blocks as _document_blocks
from local_operator.session.runtime.server import image_blocks as _image_blocks
from local_operator.session.runtime.server import (
    image_blocks_in_thread as _image_blocks_async,
)
from local_operator.session.runtime.server import (
    receives_bridge_meta,
    receives_custom_type,
    receives_message_id,
)
from local_operator.session.runtime.types import (
    RUNNING_SUBAGENT_STATUSES,
    SIGNAL_DRAIN_CAUSE,
    runtime_must_complete,
)
from local_operator.session.transcript import (
    Transcript,
    custom_type_proven_absent,
    is_bookkeeping_entry,
    is_bookkeeping_message,
    projection_entries,
    transcript_is_bookkeeping_only,
)
from local_operator.supplements.contract import (
    SUPPLEMENT_CUSTOM_TYPE,
    newest_per_anchor,
)

logger = logging.getLogger(__name__)

#: The delivery dict for a REDUCED session that answered a plain receipt string
#: (a stub, or one from before the carriage). Its contract is unchanged from the
#: pre-field era -- it commits the row before it acks -- so the honest reading is
#: "committed" rather than a ``None`` the sender would have to interpret.
#: Module-level rather than a method for the reason the whole handle is: test
#: hosts bind these methods onto stubs (``DrainHost``), and a bound method that
#: reaches for a sibling on ``self`` breaks on every one of them.
_ABSENT_PEER_DELIVERY: dict[str, Any] = {
    "message_id": "",
    "committed": True,
    "queued": False,
    "duplicate": False,
}


#: How many loop turns a dispatched admission is given to surface a SYNCHRONOUS
#: refusal before it is left to run detached. ``prompt`` raises its reportable
#: refusals (closing session, full queue, rejected reservation) before its first
#: await, so one turn suffices; the margin only guards a future edit that adds
#: another await to that prelude. Turns, not seconds — see
#: ``_admit_without_waiting_for_the_turn``.
_ADMISSION_PRELUDE_TURNS = 3

#: Backoff delays (seconds) after a failed/empty first-name naming attempt. Total
#: budget is the initial attempt PLUS ``len(...)`` retries (4 attempts at the
#: defaults), after which ``_pending_name_text`` clears so later turns cannot
#: spin on a model that never answers. Patchable to ``0.0`` in tests — never
#: sleep real seconds in unit tests.
_NAME_RETRY_DELAYS_S = (5.0, 20.0, 60.0)

#: Backoff delays (seconds) between Tier 3 opener-fallback heal attempts. A
#: fallback stores an opener label immediately so the sidebar/header is readable,
#: then up to ``len(...)`` heal attempts try to upgrade THAT standing fallback to
#: a generated title (driven by timer AND turn boundaries, coalesced). A 429 on
#: one heal therefore never freezes the opener quote permanently, and a model
#: that keeps failing still stops instead of looping forever.
_NAME_HEAL_RETRY_DELAYS_S = (15.0, 60.0)

#: Pre-durable ``TurnInFlight`` retries inside ``_drain_prompt_queue`` before
#: falling back to a durable successor-inbox spool. A wake/job/peer turn can win
#: the turn lock between ``_await_turn_lock_free`` and ``Session.prompt``'s
#: ``expand_references``; rejecting there lost prompts whose socket caller had
#: already timed out. Backoff is 0.25 s doubling, capped at 2 s (base patched
#: to 0 in tests so tests never sleep real seconds).
_TURN_IN_FLIGHT_RETRIES = 8
_TURN_IN_FLIGHT_RETRY_BASE_S = 0.25
_TURN_IN_FLIGHT_RETRY_CAP_S = 2.0

#: Shared wall-clock ceiling for spooling remaining in-memory queued prompts
#: during dispose/teardown, so teardown never hangs on a wedged disk.
_QUEUE_SPOOL_TEARDOWN_BUDGET_S = 2.0

#: How long the ``abort`` op waits for cancelled children to actually go before
#: it reports what is left. Cancellation is one fire-and-forget task per child,
#: so a count taken at dispatch describes intent rather than outcome — the
#: overstatement review round 1 (MAJOR-1) measured. A child normally settles in
#: well under a tick, and the poll exits the moment the roster drains, so this
#: is a CEILING for the wedged case rather than a cost every stop pays. Kept
#: short because the caller (a phone, a supervisor) is blocked on the ack: a
#: child that will not die must delay the receipt by a beat, never hold it.
_ABORT_SETTLE_BUDGET_S = 1.0
_ABORT_SETTLE_POLL_S = 0.02


def _is_turn_in_flight_error(exc: BaseException) -> bool:
    """Structural + version-skew check for ``Session.prompt``'s busy refusal."""
    from local_operator.session.errors import TURN_IN_FLIGHT, TurnInFlight

    return (
        isinstance(exc, TurnInFlight)
        or getattr(exc, "code", None) in (TURN_IN_FLIGHT, "turn_in_flight")
        or getattr(exc, "error_code", None) in (TURN_IN_FLIGHT, "turn_in_flight")
        or TURN_IN_FLIGHT in str(exc)
    )


def _accepts_keyword(func: Any, name: str) -> bool:
    """Whether ``func`` can be called with the keyword ``name``.

    Used to decide whether a handle's ``cancel_subagents`` predates the ``by``
    attribution keyword. Signature inspection rather than a ``try/except
    TypeError`` trial: a ``TypeError`` raised INSIDE the call would be
    indistinguishable from a signature mismatch and the stop would be issued
    twice (review round 1, NIT 1). An unsignable callable (a C builtin, a
    partial) reports False and takes the legacy path — losing an attribution
    token is the acceptable degradation, a double stop is not.
    """
    try:
        return name in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def _mcp_boot_discovery_failure(session: Any) -> str | None:
    """The boot record's DISCOVERY failure as one honest line, or ``None``.

    Only the synthetic :data:`~local_operator.session.mcp_status.MCP_DISCOVERY_KEY`
    entry is read, because this is asked when the roster came back EMPTY, and a
    PER-SERVER entry cannot describe that state honestly. A config change
    produces the pair that way: ``/mcp remove`` reloads the manager into an empty
    roster while nothing rewrites ``session.mcp_startup`` — only the boot wiring
    and its settle sink write that, and the sink fires only when a round
    deferred something — so reporting its stale entry would name a server the
    session no longer configures (review round 2, R2-MINOR-1).

    A fresh boot CAN produce the pair too, and the reference is a pathological
    config rather than a stale one (QA round 2; reproduced here):
    ``json.loads`` raises ``RecursionError`` on a deeply nested document, and
    ``mcp/config.py::_read_json`` catches only ``OSError``/``ValueError``/
    ``UnicodeDecodeError`` — so the raise escapes the reader, reaches the
    discovery wrapper's own ``except Exception`` (``mcp/__init__.py:145-149``),
    and comes back as the manager with an EMPTY roster plus the synthetic entry
    ``session_factory`` keys as ``discovery``, on a boot where ``_connect_round``
    never assigned ``_configs``. Both routes want the same answer, which is why
    this keys on the roster rather than on how the emptiness arose.

    The predicate this matches is the startup TOAST's, not the band's:
    ``discovery_failed=not outcome.configured and outcome.failed``
    (``tui/widgets/toast.py:417``). ``tui.app._mcp_status`` reads the boot record
    only when there is no manager, so in this shape the band paints no segment
    while this names the failure — a gap in the band itself, unchanged code and
    out of scope here (review round 2, R2-NIT-1).
    """
    from local_operator.session.mcp_status import MCP_DISCOVERY_KEY

    outcome = getattr(session, "mcp_startup", None)
    failures = getattr(outcome, "failures", None) or {}
    if MCP_DISCOVERY_KEY not in failures:
        return None
    # MEMBERSHIP decides, then the value is read: a present-but-EMPTY message is
    # still a failure on the record — ``str(exc)`` is ``""`` for an exception
    # raised with no args, and ``session_factory`` stores it with no falsy
    # filter — so testing the VALUE fell through to the empty-state sentence and
    # had ``/mcp list`` deny a failure it was holding (review round 3,
    # MINOR-1). The fallback keeps that arm non-empty and says what is missing
    # rather than inventing a cause.
    detail = failures[MCP_DISCOVERY_KEY] or "no error detail was recorded"
    return f"MCP discovery failed: {detail}"


def _log_detached_admission(task: "asyncio.Task[str]") -> None:
    """Never let a dispatched admission become an unretrieved exception.

    The receipt has already been returned by the time this runs, so there is no
    caller left to tell: a failure here is a log line, and swallowing it
    silently is what would make the next occurrence undiagnosable.
    """
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        logger.warning("a completed slash action's turn failed after admission: %s", error)


def _resolve_gate_future(future: asyncio.Future[Any], value: Any) -> None:
    """Set a gate future's result if it can still take one, swallowing the
    InvalidStateError otherwise. Module-level so ``call_soon_threadsafe``
    callbacks (which must never raise) can share it."""
    try:
        future.set_result(value)
    except (InvalidStateError, TypeError):
        pass


#: How long an approval/ask may sit unanswered before the tool is denied and
#: the turn told why, when NOTHING CAN PRESENT THE CARD. A phone in a pocket
#: is the common case; an unbounded wait would pin the turn (and its tool
#: slot) forever.
#:
#: This is no longer the general case. Under the detached model a question can
#: be waiting for a user who is simply not at the terminal right now, and
#: denying their write tool after thirty seconds is the wrong answer to "I
#: stepped away" — see :func:`_gate_timeout_s`.
PENDING_REQUEST_TIMEOUT_S = 30.0

#: How long a PARKED gate waits, in hours, when the setting is absent. A day
#: is chosen to span an overnight: a question asked at 6pm is still answerable
#: at breakfast, which is the whole point of a session that outlives the
#: terminal. `0` in the setting means never time out.
DEFAULT_UNATTENDED_GATE_TIMEOUT_H = 24

#: Re-exported from the harness, which is the one definition all three layers
#: (this writer, the session's model render, the TUI's user render) share.
#: Kept as a module-level name here because it is part of this module's
#: published surface — the tests and the mobile bridge import it from here.
GATE_TIMEOUT_CUSTOM_TYPE = _GATE_TIMEOUT_CUSTOM_TYPE

#: What an ask reports when the host that owns this run has NOBODY to put the
#: question in front of. Model-facing English, like every tool refusal.
#:
#: It exists for the arm where a resume worker's ask surface is present but the
#: queued engine is not (`LOP_ASK_NONBLOCKING=0`, the operator's kill switch):
#: the `ask` tool is gated on the HOOK, so a hook is what makes the tool exist,
#: and on that arm `execute_ask` awaits it instead of enqueueing. Returning
#: ``None`` there would report "the user closed the question without answering"
#: — a picker nobody was ever shown — so the one honest answer is to refuse.
#:
#: Shaped after :class:`~local_operator.harness.approval.ApprovalUnavailableError`,
#: which is the same defect one subsystem over: a gate that cannot ask anyone
#: must not render as a decision somebody made.
ASK_UNAVAILABLE_NOTICE = (
    "No one can be asked on this run: it is a resumed conversation running "
    "headless, so it has no interactive ask surface ({reason}). Nothing was "
    "shown to the operator and nothing was chosen — decide yourself, or say "
    "what you need and carry on."
)


#: The ask gate's shape: a coroutine FUNCTION, not the wider ``AskUserFn``
#: (``Awaitable``) spelling. ``handle._ask_gate`` is what tests and the parked-gate
#: timeout schedule directly, and ``asyncio.create_task`` accepts a coroutine and
#: not an arbitrary awaitable — widening the annotation here would push that
#: distinction out to every caller.
_AskGateFn = Callable[[list[Any]], Coroutine[Any, Any, dict[str, list[str]] | None]]


def _quoted_echo_within_cells(text: str, budget: int = 20) -> str:
    """Bound the echoed unknown language by rendered display cells.

    Mirrors the terminal's helper, including the ``repr`` detail: the row shows
    the ESCAPED payload, so twenty backslashes cost forty cells. This module
    deliberately does not import ``rich`` (the runtime has no console), so
    width comes from the East Asian Width property: wide and fullwidth
    characters cost two cells.
    """

    def width(value: str) -> int:
        total = 0
        for char in value:
            total += 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1
        return total

    shown = repr(text)[1:-1]
    if width(shown) <= budget:
        return f"'{shown}'"
    out = ""
    for char in shown:
        if width(out + char) > budget - 1:
            break
        out += char
    return f"'{out}…'"


class AskUnavailableError(RuntimeError):
    """A host with no ask surface was asked a question it cannot present.

    Raised only by :func:`_unanswerable_ask`, the handler a resume worker
    installs so its queued-ask surface exists. A host that CAN present a
    question never raises this; it returns the answer or ``None``.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(ASK_UNAVAILABLE_NOTICE.format(reason=reason))


async def _unanswerable_ask(questions: list[Any]) -> dict[str, list[str]] | None:
    """The queued-only surface's handler: refuse in words if it is ever awaited.

    Under the queued engine this closure is never called at all — `execute_ask`
    only awaits ``ask_user`` on the BLOCKING arm (``builtin.py``'s queued door
    returns at once with a receipt) — so its presence is a capability flag, not
    a behaviour. It is awaited only if the queued engine is switched off under a
    worker that still has no human: then nothing can present the questions, and
    a raise is the only answer that does not invent a user.
    """
    raise AskUnavailableError("the queued-ask engine is off for this process")


# Socket admission is intentionally bounded: many front ends may produce input,
# but an abandoned automation loop must not grow one owner's memory forever.
MAX_QUEUED_PROMPTS = 32

#: Coalescing window for the per-event child-roster republish. The same 50 ms
#: as ``RuntimeServer._push_later`` (the repaint it feeds) and
#: ``Session._schedule_frontend_jobs``; see ``_schedule_roster_refresh``.
_ROSTER_REFRESH_COALESCE_S = 0.05

#: How many ``child_input`` acks an owner remembers for replay dedupe (see
#: ``ServingSessionHandle._child_input_acks``). A relay replays within seconds
#: of the first send; 256 is two orders past any composer's burst and costs a
#: few tens of KB on the longest-lived owner.
_CHILD_INPUT_ACKS_KEPT = 256

#: Floor between two disk re-reads of the ask fold on the ``_notify`` path (see
#: ``ServingSessionHandle._refresh_ask_projection``). Only another process's
#: change to this session's ``asks.jsonl`` waits on it; this process's own ask
#: changes are installed immediately through ``_ask_state_changed``.
_ASK_REFRESH_MIN_S = 1.0

#: The worker pool a model switch's blocking reads run on, built on first use.
#:
#: WHY NOT ``asyncio.to_thread``. That is the loop's DEFAULT executor, and on a
#: busy manager it is shared with every lane's blocking work (transcript and
#: ledger writes, token counting, store reads). A switch that queued its spec
#: build and its credential read there waited for that backlog: measured with
#: ``scripts/bench_model_switch.py --condition busy`` (12 lanes, a 1,000-child
#: roster, a 110 MB transcript), the build started up to 750 ms and the read up
#: to 690 ms after the handler asked, for work that takes ~1 ms and ~15 ms. The
#: switch is the one request the user is actively waiting on, so its reads get a
#: pool nothing else queues on.
#:
#: TWO workers, sized for the process, not one connection. The pool is shared
#: process-wide, so two connections (desktop and phone) can switch at the same
#: time, and a superseded credential read is not awaited by its reply, so it
#: holds a worker until it finishes even though its result is discarded. Two is
#: still enough: a switch needs at most one build and one read, the read takes
#: ~15 ms, so a transient queue behind a superseded read or a second
#: connection's switch costs milliseconds, and a deeper pool would mostly hold
#: idle threads. Lazy because most runtimes never switch, and the test suite
#: builds hundreds of handles that never do.
_SWITCH_EXECUTOR_WORKERS = 6

#: One queue-plus-resolution budget, shorter than the attach ACK deadline.
#: HTTP read timeouts bound idle reads, not a trickling complete listing, and
#: dedicated workers can themselves be occupied. Only metadata is built in a
#: worker: expiry cancels this await before the loop-owned mutation below, so
#: a late result can populate caches but cannot change the session later.
_MODEL_SWITCH_RESOLVE_S = 8.0
_switch_executor_pool: concurrent.futures.ThreadPoolExecutor | None = None
_switch_executor_lock = threading.Lock()


@contextlib.asynccontextmanager
async def _model_resolution_window(deadline: float) -> AsyncIterator[None]:
    from local_operator.model.deadline import scope

    # Task-local as well as worker-local: MetaMuse's asynchronous resolver and
    # its to_thread metadata leg must inherit the SAME foreground deadline.
    with scope(deadline):
        try:
            async with asyncio.timeout(_MODEL_SWITCH_RESOLVE_S):
                yield
        except TimeoutError as error:
            # Reuse the existing noun-neutral localized label; an empty built-in
            # TimeoutError otherwise becomes the unhelpful "cannot switch model: ".
            from local_operator.i18n.keys.relay_asks import card_timed_out_badge

            # PINNED to ``en``: the only consumer interpolates this into the
            # English "cannot switch model: {error}" slash result, so a
            # localised suffix would make a mixed-language sentence.
            raise TimeoutError(card_timed_out_badge().envelope(locale="en")["text"]) from error


#: Upper bound on access-claim reads ONE publish performs while receipts keep
#: arriving during its read. A re-read is triggered only by a new receipt, so a
#: real session needs one or two; the bound exists so the task cannot be held
#: open indefinitely, and the final pass is applied rather than dropped.
_MODEL_ACCESS_REREADS = 4


def _switch_executor() -> concurrent.futures.ThreadPoolExecutor:
    """The dedicated pool for a switch's blocking reads (see above)."""
    global _switch_executor_pool
    with _switch_executor_lock:
        if _switch_executor_pool is None:
            _switch_executor_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=_SWITCH_EXECUTOR_WORKERS, thread_name_prefix="lop-switch"
            )
        return _switch_executor_pool


def _require_offered(provider: str, model_id: str, root: Path | None) -> None:
    """Refuse ``provider``/``model_id`` when this device's catalogue does not offer it.

    The membership half of ``configure.validate_model_selection`` — the ONE
    validator the desktop draft and the mobile peer switch already refuse
    through — read from the session's own root right after
    ``prepare_selection`` refreshed it. The rest of that validator is already
    here: ``require_owner_provider`` and ``build_model_spec`` refuse unknown and
    non-chat providers on this path. ``None`` from ``offered_model_ids`` (an
    aggregator, a local endpoint, nothing cached) ACCEPTS: "we have not looked"
    is not "it does not exist", and an owner that could not be reached has
    already refused upstream as "catalogue metadata unavailable".

    The ``<hosting>/`` spelling ``build_model_spec`` canonicalises is accepted
    too, so this never refuses a pair that switch would have built.
    """
    from local_operator.model.configure import model_unknown_refusal
    from local_operator.model.discovery import offered_model_ids
    from local_operator.model.registry import _hosting_qualified_bare_id

    offered = offered_model_ids(provider, root=root)
    if offered is None or model_id in offered:
        return
    if _hosting_qualified_bare_id(provider, model_id) in offered:
        return
    raise model_unknown_refusal(provider, model_id)


#: THE RUNG-4 RETRY LADDER (review round 1, R7).
#:
#: The only attempt used to be the turn-settled task, so a spawn that failed
#: transiently, or a deferral to a desktop lease that then went away, lost the
#: banner PERMANENTLY — production had no second caller, and the only reason the
#: round-1 test looked recovered is that the test called the arm again by hand.
#: Three retries, and the delays are chosen against the timeouts that can make
#: the first attempt wrong rather than at random:
#:
#: * 2 s is ``PRESENCE_CACHE_TTL_S`` — the deferral in rung 2 is a cached
#:   answer, so retrying sooner than this can only re-read the same stale lease.
#: * 8 s is half a beat, so a desktop that dropped its socket is caught while
#:   its 45 s TTL is still fresh enough that a reader would otherwise believe it.
#: * 30 s is two beats: past the point where a live app has certainly re-beaten,
#:   so a deferral that survives this one is a real app and not a dying one.
#:
#: BOUNDED ON PURPOSE. The ladder's total span is about 40 s and it ends there.
#: Giving up costs the OS banner, never the event: the completion keeps its
#: durable unseen mark, so every catalogue still shows it as unread. A retry loop
#: with no end would be the "unbounded runtime residency" the review forbids.
_COMPLETION_RETRY_DELAYS_S: tuple[float, ...] = (2.0, 8.0, 30.0)

#: What one rung-4 attempt concluded. Retry is driven by the DIFFERENCE, not by
#: a blanket timer: ``delivered`` and ``settled`` are terminal, and only a
#: deferral (a richer surface is expected to deliver) or a failure (this one was
#: owed and could not) is worth another attempt.
_ANNOUNCE_DELIVERED = "delivered"
_ANNOUNCE_SETTLED = "settled"
_ANNOUNCE_DEFERRED = "deferred"
_ANNOUNCE_FAILED = "failed"

#: Config directories this process already subscribed to ``display.*`` changes
#: for its phone folds (:func:`attach_display_config_watch`). One subscription
#: per directory is all a process needs — the settings cache it invalidates is
#: process-global — so runs and sessions that pass through the same process do
#: not stack listeners. Keyed by directory like ``config_watch``'s own registry,
#: so a test or worker that moves ``LOCAL_OPERATOR_CONFIG_DIR`` gets its own.
_display_watch_attached: set[str] = set()

#: Config directories this process already subscribed to ``language`` changes
#: (:func:`attach_language_config_watch`). Same one-per-directory rule as
#: :data:`_display_watch_attached`: the active locale is process-global.
_language_watch_attached: set[str] = set()


def _notice_text_for_viewer(payload: dict[str, Any]) -> dict[str, Any]:
    """A catalogued notice's ``text`` re-rendered in this process's language.

    WHY HERE. ``session._notice`` / ``loop._notice`` pin ``text`` to English
    because the same event object is persisted to the transcript and replayed,
    and a journal must not depend on the language the runtime happened to have
    when it wrote the row. The viewers on this relay (the desktop's
    ``transcript-reducer`` ``case "notice"``, the attached TUI's
    ``_handle_notice``) paint ``text`` verbatim and carry no ``tui.notices``
    catalogue, so the pinned English reached a French operator's screen (the
    2026-11 desktop fr census, row 10). RFC §2.6 allows ``text`` to be "en, or
    the resolved locale when known": this is the DISPLAY boundary, the last
    place before bytes, and it is downstream of the transcript write — the
    journal keeps English and ``code``/``params`` stay for re-rendering.

    The active locale is the runtime's own (``process.main`` activates it at
    boot; :func:`attach_language_config_watch` follows later switches).
    Notices without a ``code`` are free prose nobody catalogued and pass
    through untouched, as does anything that fails to render: copy is never
    a reason to drop an event.
    """
    if payload.get("type") != "notice":
        return payload
    from local_operator.i18n.messages import localize_notice_payload

    return localize_notice_payload(payload)


def session_may_announce(session: Any) -> bool:
    """Whether ``session`` is one the operator's OWN listings would show.

    THE RULE, stated once: a session the operator's own listings HIDE must not
    put anything on his screen. Its supervising session owns it — that is what a
    delegated or agent-opened run is — and the durable records still make it
    findable (``lop sessions``, the phone, the supervising session's own
    transcript), so silence here costs no information.

    Read from the DURABLE MARKER rather than from the environment, and that is
    the whole design. An earlier candidate was the kill switch
    ``agent_shell.harness_child_env`` already carries, and it cannot work: no
    production path calls that helper (only benches, probes and the eval
    driver), and a variable set at ONE spawn site cannot describe a session that
    was resumed somewhere else, or adopted by the desktop, or continued by
    ``lop exec --resume``. ``origin.json`` is the fact every spawn path shares —
    the same single predicate (:func:`local_operator.resume.is_user_session`)
    every listing surface already filters on, so this gate and the sidebar
    cannot disagree about whether a row exists to be looked at.

    ASKED OF THE MIRROR CASE TOO, which matters as much as the gate: a session
    the listings SHOW (the operator's own conversation, and an
    ``agent-workstream`` run they asked for) must still announce. A gate that
    silenced the workstream the operator requested would be the bug this exists
    to fix, one rung up.

    A session with no transcript directory at all cannot be described by the
    marker question, so it answers YES: absence of a marker means the user's own
    in ``resume``'s own contract, and a runtime whose session has no directory
    yet is not a hidden agent run. The same answer covers a handle whose session
    is not reachable at all (``None``), which is the shape partial rigs and an
    early construction stage both have — asking would raise, and a question that
    cannot be put must not silence a banner that was owed under the old rule.
    """
    directory = getattr(getattr(session, "transcript", None), "directory", None)
    if not directory:
        return True
    from local_operator.resume import is_user_session

    try:
        return is_user_session(Path(directory))
    except Exception:  # noqa: BLE001 — an unanswered question must not silence a toast
        logger.debug("could not read the session origin for the announce gate", exc_info=True)
        return True


# PUBLIC since the mobile push worker asks the same question (push parity with
# the desktop banner, PR #3989 review R2): a cross-module caller must not hang
# off a private name in this module, where a rename would break pushes silently
# inside a tick whose exceptions are only logged. The private alias stays so
# this module's own call sites and existing tests keep reading unchanged.
_session_may_announce = session_may_announce


def _operator_surface(input_surface: str | None, owner_typed: bool) -> str:
    """The ``hub_receipt.surface`` word for an operator row (§3.2 closed set).

    From the connection's ADR 0009 origin when it is one of the four words;
    a remote-but-unlabelled connection reads ``remote`` and an in-process
    owner with no origin reads ``tui``.
    """
    from local_operator.harness.comms import OPERATOR_SURFACES

    if input_surface in OPERATOR_SURFACES:
        return str(input_surface)
    return "tui" if owner_typed else "remote"


def _already_bounded(images: Any) -> bool:
    """Whether ``images``/``audio`` are decoded blocks rather than wire dicts.

    The wire carries ``[{"data_b64": ..., "mime_type": ...}]``; in-process
    callers that have already run the ingest pass ``ImageContent`` or
    ``AudioContent`` blocks. Both reach ``prompt``/``steer``, and telling them
    apart is what lets an already-decoded caller keep the prelude await-free
    (see ``prompt``).

    An EMPTY list is "already bounded" -- there is nothing to decode, and the
    hop would only cost a suspension point.
    """
    if not images:
        return True
    return not isinstance(images[0], Mapping)


def _stage_image_refs(blocks: Sequence["ImageContent"]) -> tuple[dict[str, Any], ...]:
    """Put decoded images in the attachment store; return their inbox-row refs.

    Raises when any image cannot be carried. The refs are resolved here through the
    very function the successor's replay calls (``server.image_blocks``), because
    ``process._run_owner_prompt`` drops the WHOLE message over one ref that function
    refuses: checking with a second copy of its rules would let the two drift, and
    the cost of a drift is a queued message nobody runs.

    Blocking (base64, hash, disk): call it off the event loop.
    """
    from local_operator.session.attachments import AttachmentStore

    store = AttachmentStore()
    wanted: list[dict[str, Any]] = []
    for block in blocks:
        digest = block.digest
        if block.data:
            stored = store.put(block.data, block.mime_type)
            digest = stored.digest if stored is not None else None
        if not digest:
            raise ValueError("an image could not be stored for the successor")
        wanted.append({"digest": digest, "origin_path": block.path or ""})
    return tuple(
        {
            "digest": block.digest,
            "mime_type": block.mime_type,
            "bytes": block.byte_len,
            **({"origin_path": block.path} if block.path else {}),
        }
        for block in _image_blocks(wanted)
    )


def _rides_a_spool_row(submitted: Any, blocks: Sequence[Any] | None, audio: Any) -> bool:
    """Whether an inbox row can hold everything the sender attached.

    A recording never can: ``InboxLine`` has no field for one, so its text would be
    queued under a success receipt and the recording lost. Nor can an image that
    ingest dropped as undecodable. A live turn tolerates that drop, but here the
    sender would be told "queued" with no turn on screen to show what is missing.
    Both read what was SUBMITTED, since the decoded lists have already lost it.
    """
    # ``blocks`` is None for a sender that passed no images: see ``_already_bounded``.
    return not audio and len(submitted or ()) == len(blocks or ())


def _question_prose(question: Any) -> str:
    """The human-readable prose of an ask, for surfaces that ANNOUNCE it.

    One function rather than two ``getattr`` calls because the two call sites
    below drifted together: both read a ``text`` attribute
    :class:`~local_operator.harness.types.AskQuestion` does not have and, with
    ``extra="forbid"``, cannot ever be given. Naming the read once means a
    future rename of the model's field breaks in one place instead of silently
    degrading to the fallback in several.

    ``getattr`` rather than ``question.question`` is DEFENSIVE, not a caller
    requirement: every current call site receives ``list[AskQuestion]`` straight
    from ``AskUserFn``, and no path hands this a duck-typed object (the phone's
    decode runs the other way, through ``ask_pending_request``). It is written
    this way to match the sibling read in ``mobile/types.py`` and because a gate
    announcement must degrade to a readable sentence rather than raise — an
    ``AttributeError`` here would escape into the gate path and take down a
    question a human was about to answer. The fallback is deliberately a
    sentence a human can read on a notification banner, matching
    ``ask_pending_request``'s.
    """
    return str(getattr(question, "question", "") or "the agent is asking")


#: The sender stamp a spooled owner line carries when its prompt came from a
#: REMOTE connection. ``Session._run_spooled_owner_prompt`` reads it back so a
#: prompt spooled across a runtime update keeps the provenance it would have
#: had live (it never authorizes a card-free account profile save).
REMOTE_ORIGIN_SENDER_KEY = "remote_origin"


def _origin_kwargs(fn: Any, mesh_origin: Mapping[str, Any] | None) -> dict[str, Any]:
    """``{"mesh_origin": ...}`` for a session seam that takes it, else ``{}``.

    Probed like every optional keyword this handle threads into its session
    (``harness_injected``, ``owner_typed``): a reduced or third-party session
    from before the mesh-origin carriage keeps its exact old call shape, and
    there is nothing to pass when no stamp was minted (local, legacy).
    """
    if mesh_origin is None:
        return {}
    try:
        accepts = "mesh_origin" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    return {"mesh_origin": dict(mesh_origin)} if accepts else {}


_PROFILE_RECONCILE_INTERVAL_S = 1.2
_PROPOSAL_ID_PATTERN = re.compile(r"pp_[0-9a-f]{16}")


def _proposals_dir_mtime_ns(root: Path) -> int | None:
    try:
        from local_operator.profile_proposals import proposals_dir

        return proposals_dir(root).stat().st_mtime_ns
    except OSError:
        return None


def _load_stored_proposal_records(root: Path, ids: list[str]) -> dict[str, dict[str, Any] | None]:
    from local_operator import profile_proposals as P

    return {pid: P.stored_record(root, pid) for pid in ids}


def _scan_origin_proposals(root: Path, session_id: str) -> dict[str, dict[str, Any]]:
    """Raw ``pp_*.json`` records filed by ``session_id`` (no _fold/import_legacy)."""
    import os

    from local_operator import profile_proposals as P

    if not session_id:
        return {}
    try:
        names = sorted(os.listdir(P.proposals_dir(root)))
    except OSError:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for name in names:
        if not (name.startswith("pp_") and name.endswith(".json")):
            continue
        pid = name[:-5]
        rec = P.stored_record(root, pid)
        if rec is None:
            continue
        origin = rec.get("origin")
        if isinstance(origin, dict) and origin.get("session_id") == session_id:
            out[str(rec.get("id") or pid)] = rec
    return out


async def _reconcile_asks_for_rpc(session: Any) -> None:
    """Reconcile local asks synchronously and defer Team Bridge maintenance.

    Ask RPC ACKs only need the local durable ask fold + delivery handoff;
    outbound Team Bridge standing HTTP refreshes and 24 h transcript repair
    scans are coalesced onto a background task so they never stall the ACK.
    Probes the signature so reduced session doubles without the keyword keep
    working unchanged.
    """
    reconcile = getattr(session, "reconcile_asks", None)
    if not callable(reconcile):
        return
    try:
        takes_flag = "schedule_bridge_maintenance" in inspect.signature(reconcile).parameters
    except (TypeError, ValueError):
        takes_flag = False
    typed_reconcile = cast(Callable[..., Awaitable[Any]], reconcile)
    if takes_flag:
        await typed_reconcile(schedule_bridge_maintenance=True)
    else:
        await typed_reconcile()


def _is_already_accepted_steer(host: Any, command_id: str) -> bool:
    """Whether ``command_id`` is ALREADY durably admitted or accepted as a steer.

    Used by :meth:`ServingSessionHandle.steer` BEFORE decoding base64/PIL image
    blocks or taking ``_steer_admission_lock``, so client retries of an image
    steer that already landed return ``"already admitted"`` in O(1) instead of
    re-decoding megabytes of attachments under load.

    Strictly checks ALREADY-ACCEPTED state — never a merely pending reservation
    mid-spool (which could still fail and call ``reject``) and never a rejected
    or recalled id (whose ``holds(command_id)`` immediately drops to False).
    """
    if not command_id:
        return False
    reservations = getattr(host, "_command_reservations", None)
    if reservations is None:
        return False
    has_admitted = getattr(reservations, "_has_admitted", None)
    if callable(has_admitted) and has_admitted(command_id):
        mark_durable = getattr(reservations, "mark_durable", None)
        if callable(mark_durable):
            mark_durable(command_id)
        accepted = getattr(host, "_accepted_steers", None)
        if isinstance(accepted, set):
            accepted.discard(command_id)
        return True
    accepted = getattr(host, "_accepted_steers", None)
    if isinstance(accepted, set) and command_id in accepted:
        holds = getattr(reservations, "holds", None)
        if callable(holds) and holds(command_id):
            return True
        accepted.discard(command_id)
    return False


def _mark_steer_accepted(host: Any, command_id: str) -> None:
    """Record ``command_id`` as accepted so duplicate retries short-circuit early."""
    if not command_id:
        return
    accepted = getattr(host, "_accepted_steers", None)
    if not isinstance(accepted, set):
        accepted = set()
        host._accepted_steers = accepted
    accepted.add(command_id)
    # Bounded cleanup: MAX_PENDING_STEERS is 32, so pruning released entries
    # past 64 keeps this set O(active steers) over long-lived runtimes.
    if len(accepted) > 64:
        reservations = getattr(host, "_command_reservations", None)
        holds = getattr(reservations, "holds", None)
        if callable(holds):
            for cid in list(accepted):
                if not holds(cid):
                    accepted.discard(cid)


def _schedule_raise_successor_reader_on(host: Any) -> None:
    """Coalesce best-effort wake-supervisor nudges onto one background task.

    ``_raise_successor_reader`` invokes ``launchctl`` in a worker thread (15 s
    worst case). By the time ``steer`` reaches this point the row is already
    durable in ``inbox.jsonl`` and queued in ``Session.steer``, so awaiting
    ``launchctl`` inline stalled busy-session steer ACKs past ``ACK_TIMEOUT_S``.
    Single-flight coalescing keeps at most one nudge in flight (recording a
    trailing rerun if another steer lands mid-flight) and cancels cleanly in
    :meth:`ServingSessionHandle.dispose`.
    """
    if getattr(host, "_disposing", False):
        return
    task = getattr(host, "_raise_reader_task", None)
    if task is not None and not task.done():
        host._raise_reader_rerun = True
        return

    async def _runner() -> None:
        try:
            while not getattr(host, "_disposing", False):
                host._raise_reader_rerun = False
                await host._raise_successor_reader()
                if not getattr(host, "_raise_reader_rerun", False):
                    break
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — raising the reader is best-effort
            logger.debug("serving: background successor reader nudge failed", exc_info=True)
        finally:
            if getattr(host, "_raise_reader_task", None) is asyncio.current_task():
                host._raise_reader_task = None

    try:
        spawned = asyncio.create_task(_runner())
    except RuntimeError:
        return
    host._raise_reader_task = spawned
    bg = getattr(host, "_background_tasks", None)
    if isinstance(bg, set):
        bg.add(spawned)
        spawned.add_done_callback(bg.discard)


def _file_admission_for(
    locality: str | None, capabilities: Iterable[str] | None, operation: str
) -> Any:
    """The native file-provenance admission for an in-process admission path.

    ``valid_admission(None)`` is False (R1, PR #4108): a caller that names no
    admission never mints a ``user`` proof. Paths that admit a turn without the
    control server's dispatch (headless exec, an action receipt the runtime
    completes for an old viewer) build theirs here from the SAME connection facts
    ``RuntimeServer._dispatch`` would weigh, so a relayed/unknown locality, or a
    remote caller lacking ``operation``, is refused exactly as on the wire.
    """
    from types import SimpleNamespace

    from local_operator.session.file_provenance import user_admission

    return user_admission(
        SimpleNamespace(locality=locality, capabilities=frozenset(capabilities or ())),
        operation,
    )


#: The sender stamp naming the SURFACE a spooled owner line was typed on (ADR
#: 0009), read back by ``session.spooled_input_surface`` so a prompt spooled
#: across a runtime swap keeps its notification routing. An in-process caller
#: (``input_surface=None``) is the owner's own TUI, which ``Session.prompt``
#: would stamp ``tui`` live, so its line says so too; only a line from a build
#: before the key lacks it, and that reads ``unknown``.
INPUT_SURFACE_SENDER_KEY = "input_surface"


def _owner_sender(
    owner_typed: bool, input_surface: str | None = None, *, machine_input: bool = False
) -> dict[str, Any]:
    sender: dict[str, Any] = {} if owner_typed else {REMOTE_ORIGIN_SENDER_KEY: True}
    if machine_input:
        sender["machine_input"] = True
    sender[INPUT_SURFACE_SENDER_KEY] = input_surface if input_surface is not None else "tui"
    return sender


@dataclass
class _PromptCommand:
    command_id: str
    text: str
    # ``None`` at runtime on an image-less prompt: ``_already_bounded`` treats
    # None as "already bounded" (nothing to decode) and passes it through, so
    # the cast that feeds this field can legitimately hand over None. Declared
    # here because pyright trusts the cast and would not catch a consumer
    # that assumed a list.
    images: list["ImageContent"] | None
    admitted: asyncio.Future[None]
    completed: asyncio.Future[bool] | None = None
    #: Whether this row was minted by the harness rather than typed by a person
    #: (the goal judge's continuation is the producer). Threaded to
    #: ``Session.prompt``'s own keyword so the row carries the STRUCTURAL
    #: provenance stamp from the one place a row is born.
    harness_injected: bool = False
    #: Whether the drain waits out a turn it did not open (a wake, a job-result
    #: delivery, a compaction) before handing this command to ``Session.prompt``.
    #: See ``ServingSessionHandle.prompt``'s ``wait_for_turn``.
    wait_for_turn: bool = True
    goal_context: tuple[str, int] | None = None
    #: The terminal event's own error text, when this command's turn failed.
    #: Recorded by the drain's outcome observer because ``completed`` carries only
    #: the VERDICT: a ``wait_complete`` caller that got a bare "did not complete"
    #: had no way to tell the user WHY (a model refusal, a rate limit, a provider
    #: outage all read the same), and the sentence is the whole of what makes the
    #: failure actionable. Empty for every turn that did not fail.
    failure: str = ""
    interrupted: bool = False
    #: Silent input metadata (see ``Message.input_mode``) carried from the wire
    #: to the durable row: set by the desktop composer for a dictation send and
    #: for the reserved ``input_path`` route slot; ``None`` for every legacy
    #: producer, which is what keeps the row byte-identical for them.
    input_mode: str | None = None
    input_path: str | None = None
    #: The decoded recording blocks that ride this admission onto
    #: ``Message.user(..., audio=...)``. ``None``/empty for every non-audio
    #: producer, so the drain's probe only ever adds a keyword when there is a
    #: recording to carry. The blocks are ALREADY sniffed (``audio_blocks``):
    #: this queue never re-derives the format.
    audio: list["AudioContent"] | None = None
    #: The resolved document blocks that ride this admission onto
    #: ``Message.user(..., documents=...)``. Resolved from ``Prompt.files`` in
    #: the synchronous prelude, so nothing here touches the store again.
    documents: list["DocumentContent"] | None = None
    #: False for a prompt from a remote connection (see ``prompt``).
    owner_typed: bool = True
    #: The receiving runtime's mesh origin stamp for a remote prompt
    #: (``network/origin.py``), threaded to ``Session.prompt`` so the durable row
    #: carries it. ``None`` for a local prompt and for every legacy producer.
    mesh_origin: dict[str, Any] | None = None
    # Frozen before queue/spool; never serialized into inbox/receipt JSON.
    _file_capture: Any = None
    #: Monotonic arrival of this prompt at the runtime handle (``prompt()``),
    #: threaded to ``Session.prompt`` as ``admitted_at`` so the turn phase
    #: clock (``Session._log_turn_phases``) measures the waits BEFORE the
    #: session was called — reserve, queue, drain — on the same scale.
    admitted_monotonic: float = 0.0
    #: ADR 0009: the connection's surface, decided by the control server, or
    #: ``None`` for an in-process caller (``Session.prompt`` then stamps ``tui``).
    input_surface: str | None = None
    #: Verified mobile install_id when this prompt came from a proved phone
    #: transport (daemon `relay_auth_device_id` after X-Lop-Device-Key check).
    location_device_id: str | None = None
    # Only the in-memory warm prompt carries this negotiation, not the spool.
    inline_ui: bool = False
    #: Set when this pre-durable command was handed to the successor inbox spool
    #: rather than appended to THIS process's transcript. ``prompt()`` returns
    #: ``SPOOL_RECEIPT_PROMPT`` for it instead of the misleading "prompt admitted"
    #: or a ``FirstTurnFailed`` for a turn this process never ran.
    spooled_receipt: str | None = None
    machine_input: bool = False
    #: ON-SCREEN TURN: the admitting surface was Local Operator Computer's own
    #: (the Option+Space HUD). Threaded to ``Session.prompt``'s ``on_screen``
    #: keyword so that turn — and only that turn — carries the on-screen
    #: directive and withholds the off-screen surfaces.
    on_screen: bool = False

    def __iter__(self):  # type: ignore[no-untyped-def]
        # Tuple compatibility for older diagnostics that inspect the queue.
        yield self.text
        yield self.images


def _read_child_todo_snapshot(directory: Any) -> list[dict[str, Any]] | None:
    """Read one historical plan without materializing or rewriting its files.

    TWO different "nothing here" answers, kept distinct because callers act on
    them differently: ``None`` is "this child has no journal" (a session that was
    never engaged), ``[]`` is "its journal says nothing about todos". The reader
    is the one-row backward scan over the tail, so this costs the distance from
    EOF to the newest snapshot rather than a decode of the child's whole history.
    """
    from local_operator.session import compression
    from local_operator.session.frontend_state import TodoItemState, TodoPhaseState
    from local_operator.session.transcript import read_latest_custom

    try:
        # ``has_transcript`` answers for both forms. A plain-name probe here
        # answered "no journal" for a compressed child, which this function's
        # own contract reserves for a session that was never engaged.
        if not compression.has_transcript(Path(directory)):
            return None
        payload = read_latest_custom(directory, "todo_snapshot") or {}
        raw = payload.get("items", [])
        if not isinstance(raw, list):
            return None
        phases = [
            (
                TodoPhaseState.model_validate(row)
                if "items" in row
                else TodoPhaseState(name="Todos", items=[TodoItemState.model_validate(row)])
            )
            for row in raw
        ]
        return [phase.model_dump(mode="json") for phase in phases]
    except (OSError, ValueError, TypeError):
        return None


#: What a ROUTED approvals change must disclose about the pane's persistent
#: marker (UX round 2, U6). The marker is fed by the pane's own `_approve_all`
#: (`tui/app.py`), a routed command cannot move it, and after #1282 a routed
#: `/approvals auto` is the only route that loosens a running session — so the
#: one indicator built to survive a scrolling receipt is dark for exactly the
#: state that route creates. Fixing the MECHANISM is a change of its own
#: (deferred, with the measurements, on the PR); telling the operator is one
#: clause, on the surface where the state changes, and that is what this is.
_GATE_MARKER_CLAUSE = "; the band's ! will not follow this — /approvals re-reports the gate"


def _approval_failure_class(clause: str | None) -> str:
    """The exception CLASS out of a persistence clause, or ``""``.

    ``_persist_approval_override`` returns a sentence ending in
    ``(OSError)``-style text because the receipt is prose. The routed result
    carries the same fact for a machine reader in ``approval_reason``, and this
    is the one extraction point so the two cannot name different failures.
    Deliberately the class and not the message: that text lands in a chat
    transcript, and an errno path is noise there.
    """
    if not clause:
        return ""
    match = re.search(r"\(([A-Za-z_][\w.]*)\)\s*$", clause)
    return match.group(1) if match else ""


#: The decorated method's own type, returned unchanged. A decorator that instead
#: declared ``Coroutine[Any, Any, _R]`` would widen every decorated method's
#: signature: ``async def`` methods are ``CoroutineType``, which is a SUBCLASS of
#: ``Coroutine``, so the override stops matching the ``SessionHandle`` protocol it
#: implements (pyright: ``reportIncompatibleMethodOverride``) — the invariant is
#: "this runs the same method somewhere else", so the type is the same type.
_F = TypeVar("_F", bound=Callable[..., Coroutine[Any, Any, Any]])


def _on_session_loop(method: _F) -> _F:
    """Run a handle method's WHOLE BODY on the loop that owns the session.

    WHY A WRAPPER AND NOT A SYNCHRONOUS CALL. The failure this replaces was not a
    slowdown, it was a turn run on the wrong thread. Measured on a naive
    thread-hosted runtime (``probe_daemon_threaded.py``, before this seam): a
    ``prompt`` reached the handle from the runtime's thread, created its
    ``admitted`` future with ``self._loop.create_future()`` — the SESSION's loop
    — and then scheduled the drain task with ``asyncio.ensure_future``, which
    binds to the CALLER's. So the client got an asyncio cross-loop error while
    the turn ran on ``lop-mobile-registrant``, and the session was left
    un-disposable. Every ``self._loop``-bound object the body creates has to be
    created where it belongs, and the only way to guarantee that for the whole
    body — including the sync prefix before the first await — is to run the body
    there.

    WHAT IT GUARANTEES. Nothing of the body executes on the caller's thread: the
    coroutine is handed to the owner loop with
    ``asyncio.run_coroutine_threadsafe`` and awaited back through
    ``asyncio.wrap_future``, never ``.result()``. The result is unchanged, and
    every synchronous read the body makes — session state, the transcript, the
    reservation map — is made where that state lives.

    CALLING IT FROM THE SESSION'S LOOP IS A NO-OP, deliberately: a hop from the
    loop you are hopping TO would be a round trip to the thread already
    executing, which is the shape this class's original docstring was right
    about for an in-process host. That also covers a nested call — a decorated
    method calling another one — and every in-process runtime, so no caller has
    to know which plane it is on.

    WHAT HAPPENS WHEN THE CALLER IS CANCELLED is measured, not assumed, because
    a sibling change depends on it: the cancellation DOES reach the remote body.
    ``asyncio.wrap_future`` propagates it to the concurrent future
    ``run_coroutine_threadsafe`` returned, and that future cancels the task it
    scheduled — verified directly, a remote ``await asyncio.sleep(5)`` raising
    ``CancelledError`` 0.3 s after the awaiting task was cancelled. So a
    ``prompt`` whose caller is dropped does not leave a turn running detached
    from the client that asked for it, which is what
    ``RuntimeServer._drop_client``'s teardown reasoning relies on.

    And it hops only when there is a loop to hop to: a handle whose loop is gone
    runs the body inline so that teardown paths (``dispose``) still work, and
    ``_check_loop_thread`` refuses the mutating ones that would then be executed
    off-loop rather than silently running them on the wrong thread.
    """

    @functools.wraps(method)
    async def marshalled(self: "ServingSessionHandle", *args: Any, **kwargs: Any) -> Any:
        # ``getattr``, not ``self._loop``: a reduced host may BORROW a bound
        # method without the attribute (``test_serving_drain``'s ``DrainHost``
        # takes ``begin_drain``/``begin_retire`` off the class to test the latch
        # they write). A host with no loop has no other plane to hop to, so it
        # runs inline — which is exactly the behaviour it had before the seam.
        loop = getattr(self, "_loop", None)
        if loop is None or loop.is_closed() or loop is asyncio.get_running_loop():
            return await method(self, *args, **kwargs)
        return await asyncio.wrap_future(
            asyncio.run_coroutine_threadsafe(method(self, *args, **kwargs), loop)
        )

    return cast(_F, marshalled)


#: The routed slash commands whose outcome is a SETTINGS result: exactly the
#: switch lane's slash set, imported rather than restated so the commands that
#: can be acked ``queued`` and the ones that publish an outcome cannot drift.
_SETTINGS_SLASH_COMMANDS = _SWITCH_SLASH_COMMANDS

#: The longest ``message`` a published settings outcome carries. WHY a clip:
#: ``settings_results`` is bounded in ENTRIES by the switch kinds above (one
#: overwritten slot each), but its free text is ``str(exc)`` or a slash
#: result's text, and both can echo caller input (a model id off the wire) or
#: a multi-line listing. The attach frame's class guard
#: (``tests/unit/session/test_attach_frame_size.py``) classifies the field as
#: bounded on the strength of this clip, and pays for its worst case (every
#: kind refused at this length) out of that guard's free-text pool. 300 holds
#: the owner's one-sentence outcomes whole — ``model_unknown_refusal`` is 26
#: characters of prose plus the provider and model id, the effort refusal 46
#: plus the model id — while a pasted listing is cut. ``message`` is advisory (logs, clients with
#: no translation of ``code``): ``code`` and ``ok`` carry the outcome, and a
#: slash caller still gets the full text on its own reply.
SETTINGS_RESULT_MESSAGE_CHARS = 300


def _settings_refusal_code(error: BaseException) -> str:
    """The stable token a ``settings_result`` refusal carries in ``code``.

    ``ModelSelectionRefused`` already owns a wire-contract code (the desktop's
    422 body returns it verbatim), so it is reused rather than re-classified;
    any other ``ValueError`` is a validation refusal (an effort the model has no
    rung for), and anything else is a failure of the owner, not of the request.
    """
    code = getattr(error, "code", None)
    if isinstance(code, str) and code:
        return code
    return "invalid" if isinstance(error, ValueError) else "failed"


def _records_settings_result(method: _F) -> _F:
    """Publish the switch's outcome as ``settings_result`` when it was identified.

    WHY A WRAPPER. A switch sent with ``defer_ok`` is acked ``queued`` by the
    runtime's control lane before this body has even started (see
    ``server.py``'s ``_run_deferrable_switch``), and that ack suppresses the
    body's own reply \u2014 so the outcome needs a channel that is not the reply.
    It goes on the session's state (``FrontendSessionState.settings_result``),
    which every attached viewer already receives. Written by a decorator so the
    three switch bodies (``set_model``, ``set_model_effort``, ``set_effort``)
    keep their bodies and their refusal sentences byte-for-byte.

    The ``request_id`` keyword is consumed HERE and never reaches the body, and
    nothing is written without one: an unidentified switch keeps exactly the
    behaviour it had. Applied INSIDE ``_on_session_loop`` so the write happens
    on the session's loop, the only thread that may mutate its state store.

    The wrapper advertises ``request_id`` in ``__signature__`` because the wire
    dispatch decides whether to pass it with ``_accepts_kw`` (a signature
    probe): a handle without this wrapper \u2014 the TUI host, test doubles, an
    older owner \u2014 keeps the narrow call.
    """

    # The per-kind slot (``settings_results``) a body writes: ``set_effort``
    # moves only the level; the model bodies (with or without a level) are a
    # model switch, which is what the user picked.
    kind = "effort" if method.__name__ == "set_effort" else "model"

    @functools.wraps(method)
    async def recorded(
        self: "ServingSessionHandle", *args: Any, request_id: str | None = None, **kwargs: Any
    ) -> Any:
        if not request_id:
            return await method(self, *args, **kwargs)
        try:
            receipt = await method(self, *args, **kwargs)
        except Exception as exc:
            self._publish_settings_result(
                request_id,
                kind=kind,
                ok=False,
                code=_settings_refusal_code(exc),
                message=str(exc),
            )
            raise
        self._publish_settings_result(
            request_id, kind=kind, ok=True, code="applied", message=str(receipt)
        )
        return receipt

    return cast(_F, recorded)


def _fork_entry_target(args: str) -> str | None:
    """The transcript entry a routed ``/fork`` was asked to cut through, if any.

    The desktop fork route carries its cut point in the slash ARGS, because the
    routed-slash seam transports only strings — the same convention
    ``/checkpoints_warm``, ``/wake``, ``/monitor`` and ``/desktop_mcp`` already
    use for their own payloads.

    Two outcomes, and the split is the point:

    * ``None`` means "this caller is not naming a cut point" — the legacy call,
      and a typed ``/fork <text>``'s trailing text, which is not a JSON object;
    * a payload that IS a JSON object and is not EXACTLY ``{"entry_id":
      <non-blank string>}`` RAISES. It is a caller that meant to cut and got the
      shape wrong (or a newer client this runtime does not know), and falling
      through to "no cut point" would fork the WHOLE conversation — more history
      than it asked for, which is the one failure shape worth refusing loudly.
      Fail-closed is also what makes version skew safe in the direction that
      matters: an older runtime ignores the args entirely, a newer one refuses a
      payload it cannot read.
    """
    if not args.strip():
        return None
    try:
        payload = json.loads(args)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    entry_id = payload.get("entry_id")
    if set(payload) != {"entry_id"} or not isinstance(entry_id, str) or not entry_id.strip():
        raise ValueError(
            "the message to fork from was not understood; " "pick a message in this conversation"
        )
    return entry_id.strip()


def _fork_store(session: Any) -> Path:
    """Where a fork of ``session`` must land: the session's OWN store root.

    ONE placement rule for the whole fork branch, and it is the one
    ``Session.fork_snapshot`` already uses (and the TUI's ``/fork`` with it): a
    clone lands beside its parent. Resolving it here is what lets both arms
    agree — the arm that forks at the next safe boundary used to read
    ``config_dir()`` instead, which is the same directory whenever the session
    was opened from this process's own store (always, in production) and a
    DIFFERENT one for a session served out of another store, where a clone would
    otherwise be scattered somewhere the catalogue that listed its parent is not
    looking.

    ``config_dir()`` remains the fallback for a handle whose session exposes no
    transcript at all: that is the one case where the two answers used to
    disagree, and it is not a session any catalogue could have listed.
    """
    directory = getattr(getattr(session, "_transcript", None), "directory", None)
    if directory is None:
        from local_operator.paths import config_dir

        return config_dir()
    return Path(directory).parent.parent


class ServingSessionHandle(SessionHandle):
    """SessionHandle over a Session that the process hosting ``loop`` owns.

    THE SEAM LIVES IN :func:`_on_session_loop`, which decorates every mutating
    method below, and the premise it repairs is worth keeping visible because it
    is how this handle came to be the one implementation that did not marshal:
    *"the child process runs the registrant's socket server as a task on its one
    asyncio loop, so no cross-thread hop is needed and ``run_coroutine_threadsafe``
    never appears."* That was true while ``daemon`` and ``exec`` served in
    process.

    It is not true now. ``process.amain`` and ``exec_control.start_exec_control``
    both reach the runtime through ``RuntimeServer.start()``, which puts the
    registrant on its OWN thread, so every handle call from the registrant crosses
    threads. The contract this class now implements is the one the
    ``SessionHandle`` protocol always stated — *"every method is awaited on the
    RUNTIME'S loop … the implementor guarantees any hop the session needs"* — and
    the invariant it holds, stated once so no method has to restate it:

        No coroutine on the runtime's loop performs a synchronous cross-thread
        wait, and no code on the session's loop is called from the runtime's
        thread except through a hop whose result is awaited.

        THE EXEMPTIONS ARE NAMED, NOT COUNTED — a number here is what drifted
        twice already, in this class, for exactly this reason (review round 2,
        NIT-1; the "six" this branch removed). They are one MUTATION and a
        CATEGORY of reads, which is why "one exception" was never the right
        shape:

        * the mutation: ``redate_from_phase`` writes the fold's phase clock from
          ``RuntimeServer._projection_payload``. Deliberate and bounded — it sits
          on the WELCOME path, so hopping it would re-couple the welcome to the
          turn, which is the coupling this change exists to remove and the reason
          a fresh dial is served while the loop is busy.
        * the reads: ``session_projection_seed`` hands out the LIVE projection
          object, and ``is_busy``/``is_conversationally_active``/``subagent_counts``
          are plain field reads — the class the heartbeat has always made from
          this side, and they are named in the status bullet below rather than
          hopped. A read of a field the session's loop owns is not the hazard the
          hop exists for; a write is, and there is one.

        The pair is exactly what the TUI kind already does (audit §2.2: a data
        race in principle, shipped since the pair was written), the values are an
        int and an object reference, and the alternative was measured worse.

    Which is enforced where:

    * every ``async def`` that touches session state carries
      ``@_on_session_loop``, so its WHOLE BODY runs on the session's loop and the
      caller awaits the result — futures, tasks and the prompt queue included;
    * the ``def``s that mutate or read session state cannot hop themselves (a
      synchronous method has nowhere to await), so the REGISTRANT hops them
      through ``server.RuntimeServer._handle_call_on_session_loop``: that is
      ``subscribe``/``subscribe_events`` (boot registrations),
      ``is_pristine``/``may_refresh``/``begin_retire``/``request_stop`` (the
      retire and kill-switch probes), ``has_admitted_command`` (the dedupe
      probe) and ``register_secret_redaction``/``cancel_subagents_count`` (the
      two ``_dispatch`` arms that mutate session state) — the last two added in
      review, because a cancel that runs on the runtime's thread executes on the
      wrong loop and has its cross-loop ``RuntimeError`` swallowed while the op
      still reports success;
    * ``reannounce_pending`` is the one named method that is deliberately NOT
      hopped: one of its in-tree callers (the registrant's ``_drop_client``) is
      synchronous and cannot await a hop, and it is a read-then-NOTIFY whose
      notify path is the registrant's own thread-safe-by-design callback
      surface — the same shape the TUI kind has always used, and the reason its
      own docstring says the registrant calls it;
    * plain reads of session state (``is_busy``, ``is_conversationally_active``,
      ``subagent_counts``, ``session_projection_seed``) are read directly, which
      is what the TUI handle documents as safe and what the heartbeat has always
      done;
    * ``_check_loop_thread`` is the enforcement on the other side of the seam:
      it raises if a body reaches it from a thread that does not own the session,
      which can now only mean the hop was impossible (no loop, or a closed one).

    ``spawn_owned_session`` is the only constructor, and it binds ``loop`` to the
    loop the session lives on.
    """

    #: The latch ``RuntimeServer._serve`` opens once this runtime's record is
    #: published, or ``None`` when nothing publishes one. Declared at CLASS
    #: level as well as assigned per instance, unlike the handle's other state,
    #: because the server reaches for it with a ``getattr`` capability probe and
    #: the capability-surface guard reads ``hasattr(ServingSessionHandle, name)``
    #: — an attribute that existed only on the instance would read as a
    #: capability the handle cannot answer, which is the defect class that guard
    #: exists to catch. See ``create_session`` for what waits on it.
    mcp_publication_gate: PublicationGate | None = None

    #: The idle latch's recorded refusal cause, or ``""`` until ``begin_retire``
    #: records one. ``server._idle_refusal_reason`` is its only reader: it turns the
    #: string into the stop refusal's token (``busy`` / ``wake`` / ``leaving``), so
    #: a handle that cannot answer the probe would report every refusal as work in
    #: flight — the answer R3/Q-1 exists to stop producing.
    #:
    #: Declared at CLASS level for the reason the latch above gives: the server
    #: reaches for it with a ``getattr`` capability probe, and the
    #: capability-surface guard reads ``hasattr(ServingSessionHandle, name)``, so an
    #: attribute that lived only on the instance reads as a capability the handle
    #: cannot answer (measured: the guard's first report after this PR added the
    #: probe). ``begin_retire`` is the only writer, and every path that refuses sets
    #: it before returning ``False``, so the reader never sees this default in
    #: practice — the class still has to state it for the probe to resolve.
    _retire_refusal: str = ""

    #: False until ``process.amain`` installs the live inbox watcher. Declare
    #: the default on the handle, like the other server-probed capabilities:
    #: in-process/exec hosts do not run that watcher and must not advertise it.
    #: A runtime child sets its instance to True before constructing the server.
    #: Keeping this explicit also lets the capability-surface audit distinguish
    #: an intentional disabled capability from a handle that forgot to answer.
    live_inbox_drain: bool = False
    #: True when ``prompt``/``steer`` resolve pre-staged ``AttachmentStore`` image
    #: digest refs via ``stat`` at admission and hydrate bytes post-admission.
    supports_image_refs: bool = True

    # Ask notifications can reach a partially initialized handle. Cloud is
    # absent until attach_owner installs the relay and task on that instance.
    _cloud_requests: Any = None
    _cloud_request_task: asyncio.Task[None] | None = None

    def _unresolved_attachment_error(self) -> ValueError:
        """The admission refusal for a stored attachment that did not resolve.

        A widened team definition names what widened and its one-step repair
        (``Session.attachment_refusal_detail``, move_team "Local
        re-derivation"), so exec, the desktop and an attached viewer can show
        it. Other verified held-team refusals use localized copy, never in
        place of widening detail.
        """
        from local_operator.session.errors import AttachmentUnavailable

        detail = getattr(self._session, "attachment_refusal_detail", "")
        copy = (
            getattr(self._session, "_unresolved_team_restore_copy", None)
            if getattr(self._session, "active_team", None) is None
            and not getattr(self._session, "_unresolved_agent", "")
            and getattr(self._session, "_unresolved_team", "")
            else None
        )
        return AttachmentUnavailable(
            detail=detail if isinstance(detail, str) else "", team_restore_copy=copy
        )

    def __init__(
        self,
        session: Any,
        loop: asyncio.AbstractEventLoop,
        *,
        cwd: str,
        auto_approve: bool = False,
        approval_pinned: bool = False,
        implicit_local_approval_id: str | None = None,
        install_gates: bool = True,
        install_ask_surface: bool = False,
        config_dir: Path | None = None,
        mcp_publication_gate: PublicationGate | None = None,
        cloud_owner: bool = False,
    ) -> None:
        self._session = session
        self._goal_loop: Any = None
        self._loop_command_id: str | None = None
        self._loop_reservation_generation: int | None = None
        #: The edge-triggered goal judge (see ``_goal_judge_driver``), built on
        #: first use. Typed ``Any`` for the same reason ``_goal_loop`` is: the
        #: driver's module is imported lazily so this module stays importable
        #: without the session goal machinery.
        self._goal_judge: Any = None
        #: Whether the goal judge may still admit continuation turns. Only a
        #: headless run closes it (:meth:`close_goal_continuations`).
        self._goal_continuations_open = True
        self._goal_stopping = False
        self._goal_recovery_queued = False
        self._aida_trigger_drain_queued = False
        self._aida_trigger_seen_stat: tuple[int, int, int] | None = None
        self._aida_onboarding_seen_stat: tuple[int, int, int] | None = None
        self._active_prompt_command_id: str | None = None
        self._desktop_mcp: Any = None
        self._desktop_cwd = cwd
        store = getattr(session, "_frontend_state_store", None)
        if (
            store is not None
            and store.state.loop
            and store.state.loop.get("status") in {"running", "judging"}
        ):
            # Checkpoint state is not an instruction to spend more tokens. A
            # replaced owner reports interrupted work rather than resuming it.
            store.mutate(loop={**store.state.loop, "status": "interrupted"})
        # THE DURABLE RECEIPT PAIR IS RE-MATERIALIZED HERE, at the edge where
        # this host takes the session up — the twin of the TUI host's call on
        # its own adopt edge (``OperatorApp._adopt_session`` ->
        # ``refresh_frontend_usage()``, ``tui/app.py``), and the reason this
        # host needed one of its own (QA round 1, Q1):
        #
        # A session restored from the durable checkpoint carries the money and
        # the context reading but NOT the receipt pair. The turn-end
        # checkpoint is written while the turn's final ``AgentEndEvent`` is
        # still held (``Session._held_end``; it folds at the held-end flush in
        # the pipeline's ``finally``, AFTER ``_run_turn``'s durable write), and
        # that fold is what lands the aggregate receipt in ``last_usage``. A
        # restored runtime therefore published ``last_usage: null`` — and the
        # phone reads the pair as its ``$—`` billed signal and its refresh
        # cadence, so a resumed session silently dropped the spend segment
        # where the live one read "we spent something we cannot price".
        #
        # The pair is re-derivable rather than lost: the transcript replay
        # already seeds ``Session.restored_usage()``. The same mechanism the
        # TUI uses (and the same guard shape, for reduced hosts) re-reads it
        # into the store before this handle serves any frame; nothing later
        # needs the null.
        refresh_frontend_usage = getattr(session, "refresh_frontend_usage", None)
        if callable(refresh_frontend_usage):
            refresh_frontend_usage()
        self._loop = loop
        # When the owner's saved default is full-auto (``tool_approval_mode:
        # auto``), the phone must not park a card the TUI would never show —
        # the gate is answered ``True`` inline instead. Read PER DECISION by
        # the gate closure, which is what lets ``/approvals`` and a
        # ``config.yml`` change (:meth:`follow_config`) move it without
        # reconstructing the handle.
        self._auto_approve = auto_approve
        self._implicit_local_approval_id = implicit_local_approval_id
        #: The FILE's ``tool_approval_mode`` as last known, independent of the
        #: live gate (which an explicit conversation choice may override). The
        #: pending-gate projection publishes it beside the mode so a viewer can
        #: say "session Ask; global Auto" truthfully; without it the card can
        #: only guess the complement of the live mode (UX round 2, U4). Unknown
        #: for a pinned run with no watcher, which reads as "not stated".
        self._default_approvals_mode: str = (
            "" if approval_pinned else ("auto" if auto_approve else "ask")
        )
        # ``approval_pinned`` marks the value as an explicit FLAG (``lop exec
        # --yolo``), which outranks the config key: a ``tool_approval_mode``
        # edit must not re-arm a gate the operator disabled on the command
        # line for this run. A separate kwarg rather than inferred from
        # ``auto_approve`` because ``spawn_owned_session`` passes the
        # CONFIG-derived value — the same ``True`` that must keep following
        # the file.
        self._approval_pinned = approval_pinned
        #: The mode a human typed with ``/approvals`` in THIS session, or
        #: ``None``. Deliberately the same shape as
        #: ``Session._explicit_model_choice``, and the symmetry is the point:
        #: the model half of this change already protects an explicit ``/model``
        #: pick from a ``config.yml`` default, and approvals is the more
        #: dangerous key of the two.
        #:
        #: It records WHICH mode was chosen, not merely THAT one was (review
        #: round 2, R6). A boolean conflated the two and the loosening guard
        #: read it as "the human chose ask", so a session whose human typed
        #: ``/approvals auto`` was pinned to ``ask`` forever by one file
        #: tightening \u2014 the operator's originating complaint ("if I change a
        #: setting I want it to go into effect for all my agents") reappearing
        #: on the very key this change is centred on.
        #:
        #: PERSISTED AND AUTHORITATIVE IN BOTH DIRECTIONS (2026-10-23). The mode
        #: a human typed here is written to the conversation's ``approvals.json``
        #: (``session/approval_policy.py``) and read back at construction, so a
        #: resume reopens in it. Because it is the human's decision about THIS
        #: conversation, :meth:`_on_config_change` no longer lets a file write
        #: overrule it in either direction — not a loosening (the hardening
        #: the keep notice protects) and not a tightening either (a session the
        #: human chose ``auto`` must not be re-armed behind their back; that is
        #: the mirror of the surviving case and reads the same way). A session
        #: that never chose keeps following the file exactly as before, with
        #: loosening still requiring operator authority.
        self._explicit_approvals_mode: str | None = None
        self._unsubscribe_config_watch: Callable[[], None] | None = None
        #: The (kind, title, detail) of the gate currently parked, or None.
        #: Kept so the announcement can be re-run when the last viewer
        #: detaches — the routing decision is made when the gate opens, and
        #: without this a gate opened under a watching terminal is never
        #: announced after that terminal closes (round 3, B2).
        self._parked_announcement: tuple[str, str, str] | None = None
        #: Whether this conversation has an OPEN queued ask (the ask fold's
        #: outstanding count, last seen by ``_ask_state_changed``). A queued ask
        #: never parks a gate, so before this flag nothing set the record's
        #: ``pending`` for it: a node session's question was invisible to every
        #: device that reads ``pending`` off the peer listing (the Mac's
        #: "needs" badge, ``lop sessions``), and the operator never learned a
        #: remote agent was waiting on them (2026-11-13). See
        #: ``_sync_queued_ask_pending``.
        self._queued_asks_open = False
        #: In-flight MCP reloads after a `/mcp add|remove` wrote the config.
        #: Held only so a fire-and-forget task is not garbage-collected while
        #: it runs — asyncio keeps no strong reference of its own.
        self._mcp_reload_tasks: set[asyncio.Task[None]] = set()
        #: In-flight MCP grants, kept apart from the reload tasks above
        #: because their lifetimes differ by three orders of magnitude: a
        #: reload is sub-second best-effort work, a grant waits on a human for
        #: up to ten minutes. ``dispose`` cancels these; only one runs at a
        #: time (see ``_spawn_grant``).
        self._mcp_grant_tasks: set[asyncio.Task[None]] = set()
        #: The RuntimeServer serving this handle, set by its constructor. The
        #: gate path needs it for two things only a server knows: how many
        #: front ends could present a card right now, and how to publish the
        #: parked-gate bit into the discovery record. Declared here (rather
        #: than only assigned from outside) so it is a real attribute with a
        #: type, not a dynamic one every reader has to guess at.
        self._registrant: Any = None
        self._on_projection: Callable[[], None] | None = None
        self._roster_refresh_scheduled = False
        self._projection = SessionProjection(
            session_id=session.session_id,
            pid=0,  # stamped by the registrant's record
            kind="daemon",
            # A restored session carries its stored name; a brand-new one has
            # none yet and the naming errand (see prompt()) fills it after the
            # first substantive turn. Left empty rather than a stand-in like
            # "mobile session" so the phone's own fallback (the header shows
            # "untitled", the list shows the cwd) is what the user sees until
            # the real title lands, instead of a placeholder that never moves.
            conversation_name=getattr(session, "conversation_name", "") or "",
            cwd=cwd,
            model_label=_effective_label(session),
            model_selector=_selector(session),
            effort=_current_effort(session),
            effort_ladder=_ladder(session),
            effective_identity=effective_owner_identity(session),
        )
        # THE ASK GATE's mode, read where the session is at hand (design
        # docs/design/ask-gate.md §3 row 8): the serving layer that builds the
        # fold OWNS the session, so the fold is told once — settle-only ask
        # rows while the queued engine is live, today's mount plus the
        # settle-marker drop otherwise. See
        # ``harness.rows.queued_ask_engine_live`` for the one decision.
        from local_operator.harness.rows import queued_ask_engine_live

        self._fold = ProjectionFold(self._projection, queued_engine=queued_ask_engine_live(session))
        #: ``time.monotonic()`` of the last ask-fold install; ``-inf`` so the
        #: first ``_refresh_ask_projection`` always reads.
        self._ask_fold_installed_at = float("-inf")
        #: One trailing re-read armed for a throttled ``_refresh_ask_projection``
        #: (see ``_schedule_ask_refresh``).
        self._ask_refresh_scheduled = False
        #: The broker registration that authorizes THIS process's descendants to
        #: retrieve secrets, or ``None`` (§6). Held so teardown can deregister
        #: promptly rather than waiting for the process's socket to close: a
        #: runtime can outlive the session it served — a stopped ``exec`` run
        #: returning to its supervisor — and a session that is gone must stop
        #: authorizing its descendants (§2.1).
        self._secret_registration: SessionRegistration | None = None
        #: The config root this handle's session was built from, when the spawn
        #: site knows it (``spawn_owned_session``/``start_exec_control`` both
        #: do). Passed rather than re-read from ``config_dir()`` at registration
        #: time so the store-existence check and the registration share ONE
        #: base (MINOR-3): a handle whose session is rooted elsewhere can no
        #: longer check one store and register against another. ``None`` means
        #: the spawn site did not declare one; registration then falls back to
        #: this process's own ``config_dir()``, which is the same root the
        #: session was built from because the runtime is spawned with it in the
        #: environment.
        self._config_dir = config_dir
        #: The latch the runtime opens when its record is published, or
        #: ``None``. PUBLIC because it is deliberately read by ANOTHER object —
        #: ``RuntimeServer._serve`` — the same way ``on_stop_requested`` is:
        #: the runtime's contract with its handle is an attribute read, not a
        #: method call, so a fake handle in a test simply does not have it and
        #: the runtime's ``getattr`` default keeps that inert. Set only by
        #: ``spawn_owned_session`` — the one spawn site whose runtime publishes
        #: a record, and therefore the only one whose deferred MCP wiring must
        #: wait for it (see ``create_session``'s ``mcp_publication_gate``).
        self.mcp_publication_gate = mcp_publication_gate
        # Conversation naming is a TUI-only errand today (OperatorApp owns the
        # naming worker), so a phone-started session used to stay "mobile
        # session" forever — the session list and the header both read the
        # conversation name and had nothing better to show. This latch mirrors
        # OperatorApp._name_requested: the first substantive prompt fires ONE
        # background naming call, alongside the turn it decorates.
        self._name_requested = False
        # Opener of a naming attempt that returned nothing. Isolated naming
        # often 429s on a dead primary BEFORE the turn pins a fallback; the
        # route edge, retry timer and turn boundary re-fire this opener while
        # the bounded first-name attempt budget lasts.
        self._pending_name_text = ""
        # Opener of a Tier 3 fallback label, armed for a bounded self-heal
        # upgrade (timer AND completed turns) — never cleared before trying, so
        # one 429 cannot turn an opener quote into a permanent title.
        self._name_heal_text = ""
        #: The first substantive human opener, preserved across retries so a
        #: later "ok" / "continue" never becomes what retries title from.
        self._name_opener_text: str = ""
        # A real request can arrive before the opener is judged topicless.
        self._next_name_candidate = ""
        #: Executed first-name attempts and post-fallback heal attempts.
        self._name_attempts: int = 0
        self._name_heal_attempts: int = 0
        #: The exact fallback title this handle stored via Tier 3; heal may ONLY
        #: replace this standing label (never a later title from another writer).
        self._name_heal_title: str = ""
        #: In-flight naming/heal task and retry timer live OUTSIDE
        #: ``_background_tasks`` deliberately: ``is_busy()`` counts that set, and
        #: neither a decorative naming model call nor a 60 s backoff sleep may
        #: hold a session runtime resident or block its idle exit.
        self._name_task: asyncio.Task[None] | None = None
        self._name_retry_timer: asyncio.Task[None] | None = None
        self._name_retry_kind: str = ""
        self._unsubscribe_name_events: Callable[[], None] = lambda: None
        # Strong references to detached background tasks (the naming errand),
        # so the event loop cannot garbage-collect one mid-flight and drop the
        # title silently. Each task removes itself on completion.
        self._background_tasks: set[asyncio.Future[Any]] = set()
        #: The access-claim publish in flight, if any: see
        #: :meth:`_schedule_model_access_publish`.
        self._model_access_publish: asyncio.Task[None] | None = None
        self._model_access_publish_selector = ""
        #: Bumped on the session loop for every receipt that concerns this band,
        #: read by the in-flight publish to tell whether its answer is already
        #: older than the newest receipt (see :meth:`_publish_model_access_off_loop`).
        self._model_access_revision = 0
        #: Unsubscribes :meth:`_on_access_receipt`; a no-op until it is installed
        #: at the end of construction, so a dispose of a half-built handle is safe.
        self._remove_access_listener: Callable[[], None] = lambda: None
        #: ``(selected_selector, provider, model_id)`` of a re-home this owner
        #: REFUSED because the conversation was busy, retried at the turn end
        #: (``_retry_deferred_rehome``). Also serves as the reply classified by
        #: the sign-in pool (``REHOME_BUSY_REPLY``), so the deferral is counted
        #: on the receipt while its promise — ``rehome_deferred_notice``'s
        #: "until the turn ends" — is kept by the owner itself (round-2 M1/D6/Q2:
        #: before this, only a TUI owner retried and a runtime-served session
        #: stayed on the unreachable model with nothing more said).
        self._rehome_pending: tuple[str, str, str] | None = None
        #: The ONE in-flight turn-end retry, held so two turn ends landing
        #: before it yields cannot both run (round-3 MINOR-2): the retry's CAS
        #: re-check precedes its own credential read, so two live retries both
        #: pass it — a duplicate sentence and a redundant same-model set. Held
        #: by reference like the naming errand, and cleared when it settles.
        self._rehome_retry_task: asyncio.Task[None] | None = None
        # request_id -> Future the gate/ask call is parked on.
        self._pending_futures: dict[str, asyncio.Future[Any]] = {}
        # request_id -> gate kind ("approval" | "ask") for local inbox rows
        # minted by this runtime handle so teardown/exit can dismiss any row
        # whose gate did not finish its own ``finally`` block.
        self._active_gate_items: dict[str, str] = {}
        self._gate_clear_task: asyncio.Task[None] | None = None
        #: Set by :meth:`refuse_gates_for_exit` once a SIGNAL has committed this
        #: runtime to leaving: every gate opened afterwards answers at once with
        #: the deny/escape answer instead of parking. See that method for why;
        #: :meth:`reopen_gates_after_yield` is its single reversal.
        self._gates_closed_for_exit = False
        # request_id -> (monotonic instant, settled value) for gates that LANDED
        # recently. The desktop answer path retries ONCE under the same id when an
        # acknowledgement is lost, so a repeat that finds no parked future is a
        # repeat of an answer that already succeeded — not a refusal. Bounded by
        # both an age and a count so it can never become a second store of gate
        # state: the queue stays the single owner of settled state and this map
        # only answers "did MY OWN id already settle, just now".
        self._settled_futures: dict[str, tuple[float, Any]] = {}
        #: Explicit human Deny (approved=False from approval_answer RPC) only —
        #: never timeout/abort/stop/auto-switch. Consumed once by the card.
        self._explicit_gate_denials: dict[str, float] = {}
        #: Proposal-gate / proposal-ask reconcile state. The poller task exists
        #: ONLY while >=1 proposal-bound gate or pp_-referencing open ask lives.
        self._proposal_reconcile_task: asyncio.Task[None] | None = None
        self._proposal_reconcile_wake: asyncio.Event | None = None
        self._proposal_reconcile_last_fp: int | None = None
        self._proposal_reconcile_forced: bool = False
        self._reconciled_proposal_asks: dict[str, None] = {}
        # Origin-session proposal watching for MAJOR-4 acks without gate/ask.
        self._proposal_decision_window_start: float = time.time() - 2.0
        self._origin_observed_pending: dict[str, None] = {}
        self._proposal_notice_seen: dict[tuple[str, str, float], None] = {}
        self._gate_answered_proposal_ids: dict[str, float] = {}
        self._origin_records_cache: tuple[int | None, dict[str, dict[str, Any]]] | None = None
        # request_id -> the AskQuestion.id the harness is waiting on (the
        # answer map's key — see ask_gate).
        self._pending_question_ids: dict[str, str] = {}
        # One owner process, many producers: ordinary prompts enter this FIFO
        # and exactly one drain invokes Session.prompt at a time. Session itself
        # deliberately rejects concurrent calls, so serialization belongs at
        # this control/admission boundary rather than by adding another writer.
        self._prompt_queue: deque[_PromptCommand] = deque()
        # Pending and running duplicates join the same durable-admission future;
        # completed duplicates are recognized from transcript-backed history.
        self._prompt_commands: dict[str, _PromptCommand] = {}
        self._prompt_drain_task: asyncio.Task[None] | None = None
        #: Command ids already handed to the successor inbox spool, so drain
        #: cancellation and ``dispose`` never spool one command twice.
        self._spooled_command_ids: set[str] = set()
        # ``child_input`` acks by ``(job_id, command_id)``: the composer family's
        # twin of ``_prompt_commands``. A replayed command (the relay re-sends a
        # frame whose ack it did not see) answers the ORIGINAL ack rather than
        # steering the child twice (mobile review round 1, X1). Bounded: a
        # replay arrives within the relay's retry window, so only the recent
        # tail is kept (``_CHILD_INPUT_ACKS_KEPT``); the bound caps memory on a
        # long-lived owner, not the dedupe window a client could notice.
        self._child_input_acks: OrderedDict[tuple[str, str], asyncio.Future[dict[str, Any]]] = (
            OrderedDict()
        )
        # STEER ADMISSION IS SERIALIZED, and the reason is ordering rather than
        # exclusion. A steer is admitted through an awaited durable write (the
        # successor spool — see ``steer``), so without this lock two corrections
        # submitted together (``asyncio.gather``, or two clients in the same
        # tick) could reach ``Session.steer`` in the order their spool writes
        # finished rather than the order they arrived. The queue's own order is
        # a pinned property (``test_distinct_concurrent_steers_keep_fifo_order``),
        # and an ``asyncio.Lock`` hands its waiters the slot in arrival order.
        self._steer_admission_lock = asyncio.Lock()
        # Coalesced single-flight task for best-effort wake-supervisor nudges
        # after plain steer spools (kept off the steer ACK hot path).
        self._raise_reader_task: asyncio.Task[None] | None = None
        self._raise_reader_rerun: bool = False
        # Accepted steer command_ids still live in ``_command_reservations`` so
        # duplicate retries short-circuit before decoding images/acquiring locks.
        self._accepted_steers: set[str] = set()
        # Prompt and steer share one identity namespace. In particular, an idle
        # projection may race a turn start and transfer the rejected prompt's
        # identity to steer rather than admitting the same producer twice.
        self._command_reservations = CommandReservations(session)
        self._unsubscribe_admitted_commands = self._command_reservations.subscribe_durable()
        self._disposing = False
        #: Set once this handle has COMMITTED to retiring, by
        #: :meth:`begin_retire` OR :meth:`begin_drain`. Non-empty means the
        #: admission paths refuse (see those methods) — a runtime that is
        #: leaving must not start a turn it will abort one await later.
        #: Deliberately never cleared: a retirement is a one-way door for the
        #: process.
        self._retiring_cause: str = ""
        #: The parenthetical that belongs to ``_retiring_cause``, held here so
        #: the exit can compose its own reading of it (``process._drain_detail_at_exit``
        #: RE-READS the build pair rather than replaying the latch's). It is the
        #: LOG's why-now and nothing else: a retirement cannot have cut a turn
        #: (``begin_retire`` refuses while anything is in flight), so there is no
        #: turn outcome for it to ride — see
        #: :meth:`_note_retirement_cut_off`.
        self._retiring_detail: str = ""
        #: Set by :meth:`begin_drain`, the latch that does NOT require an idle
        #: runtime. It says the leaving is a HANDOVER with time left in it: the
        #: runtime still has work to finish, so a message that arrives in the
        #: meantime is SPOOLED for the successor (``inbox.jsonl``, drained at
        #: boot) rather than refused — the sender asked this session to act, and
        #: a refusal would lose that where a deferral does not. Cleared by
        #: nothing: the drain ends in an exit.
        self._draining = False
        #: The UPDATE WINDOW (see ``types.UPDATING``): this runtime has decided to
        #: move to the build on disk, and for as long as the window is open an
        #: admission is SPOOLED for the successor rather than refused. The value is
        #: the build pair it is moving to, and it is published verbatim on the
        #: record — one field, so the admission and every surface read the same
        #: string (``RuntimeServer.note_updating``).
        #:
        #: DISTINCT FROM :attr:`_draining`, and the difference is what the two
        #: promise. A drain is a runtime with work still to finish that will exit
        #: when it does; a window is an IDLE runtime on its way out in about a
        #: second. Both spool, but only the window can CLOSE AGAIN with the runtime
        #: still serving — which is the whole point of the bound — so this one is
        #: cleared (``end_update``) where ``_draining`` never is.
        self._updating = ""
        #: The pair a window FAILED to move to, so the reaper's rung does not
        #: re-open a window for it on every check. A failure that keeps retrying
        #: with no successor to hand anything to is churn, and it hides the one
        #: thing the operator needs to see (``record.update_failed``). ONE retry is
        #: allowed before that latch closes (``_update_retried``), because zero
        #: retries left a stale session stale until its process exited.
        self._update_failed = ""
        #: The pair whose ONE retry has already been spent, so a second failure of
        #: the same move is final (see :meth:`begin_update`). Kept beside
        #: ``_update_failed`` rather than folded into it so the two facts a reader
        #: needs — "this failed" and "it is not being tried again" — stay separable.
        self._update_retried = ""
        #: The window's heartbeat lock (``buildwatch.UpdateLock``). Held only while
        #: a window is open, and NEVER waited on by an admission — the admission
        #: paths read :attr:`_updating` and spool, which is what makes "no
        #: admission can block past ``UPDATE_LOCK_S``" structural rather than
        #: timed (see ``prompt``).
        self._update_lock = UpdateLock()
        #: The pair a handover APPLIED, read off the marker the predecessor left
        #: (``inbox.read_update_window``) at boot. Copied onto this runtime's record
        #: by ``RuntimeServer``, which owns the record — the handle is only where
        #: the boot fact lands, because the server does not exist yet when the drain
        #: that consumes the marker runs.
        self._applied_update = ""
        #: Set by :meth:`begin_retire`, the rung that takes the exit IN THIS
        #: STEP. The distinction is what keeps the cut-off taxonomy honest: a
        #: turn aborted after THIS flag must be labelled with the retirement
        #: (there is no gap left to attribute anything else to), while a turn
        #: aborted during a DRAIN is a user's own stop arriving before the exit
        #: the drain was still waiting for — see :meth:`_note_deliberate_stop`.
        self._exit_committed = False
        #: Installed by the runtime process (``process.amain``): fires the
        #: process's stop event so a socket ``stop`` op exits the way SIGTERM
        #: does. ``None`` under a host that has no process to exit.
        self.on_stop_requested: Callable[[], None] | None = None
        # The record's ``busy`` bit must settle when the LAST turn settles, and
        # the per-event path cannot say that: the final AgentEndEvent is
        # delivered while the turn still counts as busy (the held end is
        # flushed under ``_turn_lock``; an abort's end is emitted while
        # ``_is_streaming`` is True). ``_observe_prompt_drain`` covered turns
        # that ran through the prompt queue; every other opener (peer wake,
        # scheduled wake, background result delivery, resume catch-up) left
        # the record saying ``busy: true`` for hours (design §1.2). The
        # session's turn-boundary hook fires for all of them.
        #
        # DEFERRED by one loop iteration rather than published inline: the
        # hook runs inside ``_run_turn_pipeline``'s ``finally``, which is still
        # UNDER ``_turn_lock`` (the caller releases it on the way out), and
        # ``is_busy()`` reads that lock. ``call_soon`` runs after the pipeline
        # coroutine has returned and the ``async with`` released the lock
        # synchronously, so the publish reads the settled state
        # (``test_busy_settles`` pins the ordering). Probed so reduced
        # sessions in tests that never grew the attribute keep working.
        #
        # ONE SLOT, TWO CONSUMERS. The session offers exactly one turn-boundary
        # hook and it is already claimed by the busy settle, so the runtime's
        # own handler owns the slot and calls BOTH — see `_on_turn_settled`.
        # Adding a second attribute to `Session` would be a second seam to keep
        # in step for no gain; dropping either call here would leave a record
        # stuck busy or a completion announced by nobody.
        if hasattr(session, "on_turn_settled"):
            session.on_turn_settled = self._on_turn_settled
        # Naming fires from prompt() only (restored to base's single trigger):
        # cold/live inbox drains deliver spooled prompts via handle.prompt(),
        # so they reach prompt()'s naming call without a session-bus hook that
        # would also fire on direct Session.prompt/replay rows and race turn 1.
        #: Strong reference to the in-flight rung-4 announcement. A bare
        #: ``create_task`` whose result nobody holds can be collected before it
        #: runs, which is the failure this attribute exists to prevent.
        self._completion_task: asyncio.Task[None] | None = None
        #: Turn supplements' runner (``session/runtime/supplements.py``). Built here, once
        #: per handle, because the subscriber that feeds it is installed at boot. Its task
        #: is deliberately NOT in ``_background_tasks``: see the runner's module docstring.
        from local_operator.session.runtime.supplements import SupplementRunner

        self._supplements = SupplementRunner(
            session,
            cwd=cwd,
            config_dir=config_dir,
            seam=getattr(session, "supplement_seam", None),
        )
        # The detached maintenance pass (sweep.py; memo-style housekeeping of orphaned
        # component blobs and stale rows). SCHEDULED here, never awaited -- the pass is
        # interval-gated, bounded and runs off the loop's critical path by construction,
        # and disposal reaps it (``SupplementRunner.cancel``). Scheduling is a no-op when
        # the feature is disabled.
        self._supplements.schedule_sweep(loop)
        # Settled background music joins its producing turn's highlights (the runner's
        # ``on_music_settled``). Owner-only, like ``_maybe_supplement``: a follower must
        # never write a supplement row.
        session.music_settled_listener = self._on_music_settled
        # Same shape as ``on_turn_settled``: the session flips the record's
        # ``started`` bit the first time a real turn runs (see
        # ``_run_turn_pipeline``), and the registrant owns the publish.
        if hasattr(session, "_publish_session_started"):
            session._publish_session_started = (
                self._publish_session_started
            )  # Discovery/attachment does not authorize replacing a headless deny
        if hasattr(session, "_publish_turn_admitted"):
            # The pipeline calls this while its shared restart fence is held and
            # ``_turn_lock`` makes this predicate true, so admission is durable
            # before an exclusive relay restart can re-read the registry.
            session._publish_turn_admitted = self._publish_turn_admission
        # gate with a parked interactive gate. Exec opts into that separately.
        #: Why the most recent admitted turn failed, for a headless caller that
        #: has no front end reading the projection. See the drain's handler.
        self._last_prompt_failure = ""
        #: The runtime's turn journal (``session/runtime/journal.py``), attached
        #: by ``process.amain`` at boot. ``None`` for every in-process host (the
        #: TUI, the tests, a reduced handle): only a DETACHED runtime owns a
        #: death that a successor has to be able to read from disk, and a row
        #: written by a host that cannot die that way would be noise on every
        #: boot rather than evidence.
        self._turn_journal: Any | None = None
        # THE CONVERSATION'S OWN CHOICE OUTRANKS THE MACHINE DEFAULT, and it is
        # read back from the session DIRECTORY rather than carried in memory
        # because a resume builds a brand-new handle (``/approvals auto`` in a
        # conversation used to be lost the moment that conversation reopened).
        # Adopted BEFORE the gates exist so the FIRST decision already sees it,
        # which is what makes a resumed conversation start ungated rather than
        # park one card first and loosen after it. Must run after
        # ``_mcp_reload_tasks`` exists: a read warning is emitted as a notice
        # through the same fire-and-forget seam every other notice uses.
        # A restored Cloud transcript is history, not a local operator's
        # approval record. No session override crosses a segment boundary.
        if not cloud_owner:
            self._adopt_persisted_approval_override()
        # State the adopted mode and empty blocking-gate queue before any switch
        # or gate arrives: the desktop chip reads approval_mode and presence of
        # pending_gates advertises multi-gate queue support immediately.
        self._publish_approval_mode(
            pending_gates=[],
            pending_gates_total=0,
            pending_gates_truncated=None,
        )
        self._gates_installed = install_gates
        if install_gates:
            self._install_gates()
        elif install_ask_surface:
            # A RESUMED, UNSUPERVISED run with the queued engine ON (#2803): the
            # conversation owes its ask queue, but no approval gate — nothing can
            # answer a parked card here, which is why `lop sessions` withholds
            # `--control` from a resume worker. The caller also requires
            # `asks.policy.enabled()`, so the kill-switch arm advertises no tool
            # at all (review round 1, MINOR-1). See `_install_ask_surface`.
            self._install_ask_surface()
        # THE ACCESS CLAIM IS PUBLISHED AT SESSION OPEN, before this host serves
        # a single frame, so a desktop session is never read with no claim at
        # all (the band's sentence is unrenderable then) — the same fact the
        # TUI host publishes on its own adopt edge, from this process's own
        # store. `publish_model_access` carries its own never-raises guard, so
        # it cannot fail the boot it rides in on.
        self.publish_model_access()
        # ...AND WHENEVER THE BORROWED-ACCESS EVIDENCE BEHIND IT MOVES. The claim
        # embeds this process's effective-access receipt (state and its
        # ``observed_at``, the band's "Last checked"), and a receipt changes on
        # every resolve, not only on a model edge: a band published as
        # ``owner_unavailable`` while the owner slept stayed frozen through
        # every later verified borrow until the next model switch.
        from local_operator.network.credentials import effective as _effective

        self._remove_access_listener = _effective.add_listener(self._on_access_receipt)
        # Unsubscribe and reap handle-owned background work automatically if the
        # underlying session is disposed directly without going through
        # ``ServingSessionHandle.dispose()``: otherwise ``effective._listeners``
        # and the supplements sweep task retain strong references to this handle
        # (and through it the disposed ``Session`` and ``Transcript``).
        add_dispose_hook = getattr(self._session, "add_dispose_hook", None)
        if callable(add_dispose_hook):
            add_dispose_hook(self.close_access_listener)
            add_dispose_hook(self.close_secret_registration)
            add_dispose_hook(self._supplements.cancel)
        # Last, so a handle that could not be fully built never leaves a live
        # registration behind (see :meth:`_register_secret_session`). The call
        # is synchronous and can stall the loop for up to ``STARTUP_TIMEOUT_S``
        # (5 s) while a cold broker starts — bounded, one-time, and paid only
        # when a store exists at this handle's root and no daemon is listening
        # (MINOR-1). It mirrors the TUI's own boot cost deliberately, because
        # the alternative (registering off-loop) would let the handle serve
        # turns before it can authorize the descendants those turns spawn.
        self._register_secret_session()

    # -- gates -----------------------------------------------------------------

    def _install_gates(self) -> None:
        async def approval_gate(
            tool_name: str,
            description: str,
            *,
            taint_raised: bool = False,
            bridge_latched: bool = False,
            sensitive_reference: bool = False,
        ) -> bool:
            # Full-auto: the owner's saved default is to approve every tier,
            # exactly as the TUI adopts ``tool_approval_mode: auto`` at boot
            # (see OperatorApp._load_approvals_default). Answer inline so the
            # turn never stalls on a card no front end would present. An
            # account profile save is the exception: auto-approve is not
            # consent to rewriting account-wide agents (``never_auto_approved``).
            #
            # Team Bridge (team-bridge-egress.md: "Grants"): an auto grant
            # covers a latched session whichever scope it came from -- a
            # conversation's own ``auto`` exactly as the machine default
            # (#3928). The latch's protection lives elsewhere and is unchanged:
            # the read-tier egress gate, ``bridge_ack`` on a routed loosening
            # (``_approvals_slash``) and the latched card. The session's own latch is consulted
            # for the CARD below, so a card whose raiser passed no flag (a
            # profile save, an ``@path`` read) is still person-only.
            from local_operator.harness.bridge_egress import (
                bridge_card_notice,
                session_grant_covers,
            )

            upload = tool_name == MUSIC_UPLOAD_GATE
            if upload and self._gates_closed_for_exit:
                return False
            if session_grant_covers(
                self._approval_grant(), title=tool_name, sensitive_reference=sensitive_reference
            ):
                if evidence := sys.modules.get("local_operator.guard.approval_evidence"):
                    evidence.gate_result(self._session, automatic=True)
                return True
            if upload and self._auto_approve:
                # The implicit grant didn't cover this turn. No substitute
                # card, inbox item or notification on any attached surface.
                return False
            latched = bool(bridge_latched) or self._session_bridge_latched()
            if self._gates_closed_for_exit:
                # Leaving on a signal: nobody will be asked before the exit, and
                # a card parked now would hold the drain open (see
                # ``refuse_gates_for_exit``). The same answer a stop gives.
                return False
            request_id = secrets.token_hex(8)
            future: asyncio.Future[bool] = self._loop.create_future()
            self._pending_futures[request_id] = future
            # push_pending, not set_pending: a parallel tool batch can open two
            # approvals concurrently, and each must get its own card. Clearing
            # by request_id (pop_pending) is what keeps them independent — one
            # answered card must not dismiss the sibling that is still waiting.
            notice = bridge_card_notice(self._session) if latched else ""
            proposal_ids = current_gate_proposal_ids()
            self._fold.push_pending(
                approval_pending_request(
                    request_id=request_id,
                    title=tool_name,
                    description=description,
                    taint_raised=bool(taint_raised),
                    bridge_latched=latched,
                    bridge_notice=notice,
                    profile_proposal_ids=(list(proposal_ids) if proposal_ids else None),
                )
            )
            self._notify()
            self._announce_pending("approval", tool_name, description)
            # THE INBOX ROW, raised where the card parks and after it is on
            # screen: a parked approval is a human-blocking condition, and
            # before this the operator's reel had no row for it at all — only
            # a banner that dies with its dismissal.
            #
            # ``request_id`` rides along because the row's key names THIS WAIT
            # and not the tool (QA round 1, Q1/Q2): two cards for ``bash`` — a
            # second one after the operator dismissed the first, or a parallel
            # batch opening two at once — are two waits, and keying on the tool
            # collapsed them into one row that could never come back.
            self._active_gate_items[request_id] = "approval"
            timeout_s: float | None = None
            try:
                if self._cloud_requests is not None:
                    self._cloud_requests.check_reachable(request_id)
                await self._raise_gate_item("approval", tool_name, description, request_id)
                if proposal_ids or tool_name == ACCOUNT_PROFILE_GATE:
                    self._request_profile_reconcile_schedule(immediate=True)
                # Read ONCE, here: `asyncio.wait_for` fixes its deadline when the
                # wait begins, so this is the wait that applies even if a surface
                # attaches later and flips the policy (see `_record_gate_timeout`).
                timeout_s = self._gate_timeout_s()
                if not future.done() and (
                    evidence := sys.modules.get("local_operator.guard.approval_evidence")
                ):
                    evidence.gate_result(self._session, automatic=False)
                approved_answer = await asyncio.wait_for(future, timeout=timeout_s)
                if proposal_ids:
                    # This gate's tool coroutine wakes and reports stored truth
                    # for these ids: suppress duplicate origin notices for them.
                    answered_map = getattr(self, "_gate_answered_proposal_ids", None)
                    if answered_map is None:
                        answered_map = self._gate_answered_proposal_ids = {}
                    now_mono = time.monotonic()
                    for pid in proposal_ids:
                        answered_map[pid] = now_mono
                    while len(answered_map) > 512:
                        answered_map.pop(next(iter(answered_map)))
                if not approved_answer:
                    denials = getattr(self, "_explicit_gate_denials", None)
                    if denials is not None and denials.pop(request_id, None) is not None:
                        note_explicit_gate_denial()
                return approved_answer
            except TimeoutError:
                await self._record_gate_timeout(tool_name, description, waited_s=timeout_s or 0.0)
                return False
            finally:
                # A steer can withdraw the visible card during the inbox raise,
                # before wait_for can propagate cancellation to its future.
                # cancel() leaves an answer that already landed untouched.
                future.cancel()
                self._pending_futures.pop(request_id, None)
                denials = getattr(self, "_explicit_gate_denials", None)
                if denials is not None:
                    denials.pop(request_id, None)
                # An Auto switch may already have withdrawn this card. Its
                # delayed cleanup must not erase a surviving sibling's claim.
                if self._fold.pop_pending(request_id):
                    self._notify()
                    self._announce_settled()
                await self._clear_gate_item("approval", request_id)
                self._active_gate_items.pop(request_id, None)

        async def ask_gate(questions: list[Any]) -> dict[str, list[str]] | None:
            if not questions:
                # Nothing to ask: answer NOTHING (the harness's "user escaped"
                # signal) rather than parking a card with no question on it.
                return None
            if self._gates_closed_for_exit:
                # Same rule as the approval gate: leaving on a signal.
                return None
            total = len(questions)
            if total > 1:
                logger.info(
                    "mobile ask gate: %d questions, projecting question-by-question",
                    total,
                )
            # Answer the questions one at a time on the SAME card so a
            # multi-question ask is answerable end to end from the phone rather
            # than the first answer resolving the whole set and dropping the
            # rest (U1). Each question parks its own future; the phone's
            # ask_answer resolves the FRONT one, and we advance to the next.
            answers: dict[str, list[str]] = {}
            for index, question in enumerate(questions):
                if self._gates_closed_for_exit:
                    # RE-CHECKED PER QUESTION (agent review round 2 on #3028, m1):
                    # a person answering question N in the same tick a signal
                    # commits the exit would otherwise park question N+1 after
                    # the refusal, holding the drain open. Same partial answer
                    # a timeout reports.
                    return answers or None
                request_id = secrets.token_hex(8)
                future: asyncio.Future[dict[str, list[str]] | None] = self._loop.create_future()
                self._pending_futures[request_id] = future
                # The answer map is keyed by the QUESTION'S id, not our request
                # id — AskUserFn's contract answers ``question.id -> choices``.
                self._pending_question_ids[request_id] = getattr(question, "id", "") or ""
                if self._cloud_requests is not None:
                    from local_operator.session.runtime.cloud_requests import (
                        protected_questions,
                    )

                    # The one-question projection loses the other questions'
                    # secret/decision flags; enforce the whole request's class.
                    if protected_questions(questions):
                        self._cloud_requests.protected_blocking.add(request_id)
                # Built through the shared seam so this projection carries option
                # descriptions (U3), the secret flag (D1/U2, never the value),
                # and the "N of M" position (U1) identically to the TUI path.
                self._fold.push_pending(
                    ask_pending_request(
                        request_id,
                        question,
                        question_index=index,
                        question_total=total,
                    )
                )
                self._notify()
                prose = _question_prose(question)
                # ``question``, not ``text``: :class:`AskQuestion` has no ``text``
                # field and sets ``extra="forbid"``, so it can never grow one, and
                # the old read always fell through to the literal "question". What
                # that actually degraded is narrower than it looks: the projection
                # card reads the field directly through ``ask_pending_request`` and
                # was always right, and ``lop sessions`` publishes the KIND
                # (``set_record_pending``) so prose never travelled there at all.
                # The reads it did break are ``_parked_announcement`` /
                # ``reannounce_pending`` and the timeout row REPLAYED TO THE MODEL.
                # It survived because this whole gate was unreachable until #868:
                # both its hosts build ``has_ui=False``, which the removed
                # ``build_ask_tool`` clause vetoed, so the body never ran.
                #
                # The prose is passed as DETAIL as well as title because the
                # notification body is composed from ``detail`` alone — a banner
                # built from the title is unreachable when detail is empty, so an
                # ask toast read the static "Waiting for your answer" while the
                # approval toast beside it named its action ("write: /etc/hosts").
                # A user who walked away could see that a decision was owed but
                # not which one.
                #
                # EXCEPT for a secret question, which stays terse deliberately. Its
                # prose names the credential being requested ("Paste your OpenAI
                # key"), and a lock-screen banner is exactly the surface that must
                # not enumerate which of the user's keys a session is missing. The
                # VALUE was never at risk here — the gate announces before any
                # answer exists — so this guards the QUESTION, and the shared
                # ``BODIES["ask"]`` vocabulary is the right fallback for it.
                announced = "" if getattr(question, "secret", False) else prose
                self._announce_pending("ask", prose, announced)
                # The ask half of the same gap: a question parks the turn for
                # exactly as long as an approval does, and the row is raised
                # with the SAME empty detail a secret question gets — the
                # shared vocabulary names the wait, never the credential. The
                # per-question ``request_id`` is the wait this row belongs to.
                self._active_gate_items[request_id] = "ask"
                timeout_s: float | None = None
                try:
                    if self._cloud_requests is not None:
                        self._cloud_requests.check_reachable(request_id, question=True)
                    await self._raise_gate_item("ask", prose, announced, request_id)
                    # Read once per question, for the same reason as the approval
                    # gate: the deadline `wait_for` enforces is fixed right here.
                    timeout_s = self._gate_timeout_s()
                    evidence = sys.modules.get("local_operator.guard.approval_evidence")
                    wait = (
                        evidence.ask_wait(self._session)
                        if evidence is not None and not future.done()
                        else contextlib.nullcontext()
                    )
                    with wait:
                        answer = await asyncio.wait_for(future, timeout=timeout_s)
                except TimeoutError:
                    await self._record_gate_timeout(
                        "ask", prose, kind="ask", waited_s=timeout_s or 0.0
                    )
                    # A timed-out question ends the whole ask: report whatever
                    # earlier questions collected (partial, like the terminal's
                    # Escape) rather than blocking forever on the next one.
                    return answers or None
                finally:
                    self._pending_futures.pop(request_id, None)
                    self._pending_question_ids.pop(request_id, None)
                    if self._cloud_requests is not None:
                        self._cloud_requests.protected_blocking.discard(request_id)
                    self._fold.pop_pending(request_id)
                    self._notify()
                    self._announce_settled()
                    await self._clear_gate_item("ask", request_id)
                    self._active_gate_items.pop(request_id, None)
                if not answer:
                    # The user answered nothing on this question. On the FIRST
                    # question that is "escaped" — fall back to the model's
                    # recommendation (None). Past it, keep the partial map, the
                    # same rule the terminal picker follows on Escape.
                    return answers or None
                answers.update(answer)
            return answers or None

        # Kept as attributes as well as registered on the session: the handle
        # is the single owner of the gate behaviour, and holding the reference
        # lets tests (and any future direct caller) exercise the exact closure
        # the harness will await, rather than a re-implementation of it.
        self._approval_gate = approval_gate
        # A closed owner gate stays closed even to a previously granted purpose.
        setattr(approval_gate, "guard_friction_allowed", lambda: not self._gates_closed_for_exit)
        self._session.set_approval_handler(approval_gate)
        session_for_hook = getattr(self, "_session", None)
        if session_for_hook is not None:
            session_for_hook._profile_proposal_reconcile_hook = (
                self._request_profile_reconcile_schedule
            )
        self._request_profile_reconcile_schedule(immediate=False)
        self._watch_bridge_latch()
        self._install_ask_surface(ask_gate)

    # -- Team Bridge taint (team-bridge-egress.md: "Grants", "bridge_ack")
    # ---------------------------------

    def _session_bridge_latched(self) -> bool:
        """Whether this handle's session holds Team Bridge content. Fail-closed."""
        try:
            return bool(getattr(self._session, "bridge_latched", False))
        except Exception:  # noqa: BLE001 - §3.6: an error deriving taint means tainted
            logger.warning("bridge latch read failed; treating as latched", exc_info=True)
            return True

    def _approval_grant(self) -> Any:
        """The auto this gate runs under, with its scope (team-bridge-egress.md: "Grants").

        ``session`` whenever the conversation holds its own choice (a typed
        ``/approvals``, a desktop "Set auto", a record read back on resume);
        ``global`` only when the gate follows the machine default or a run pin.
        Derived from the same attributes the mode is, so no assignment line
        can move one without the other. Since #3928 the latch no longer reads
        the scope (both scopes cover a latched session alike); it stays on the
        grant as provenance.
        """
        from local_operator.harness.bridge_egress import ApprovalGrant

        self._tighten_implicit_local_approval()
        explicit = getattr(self, "_explicit_approvals_mode", None)
        pinned = bool(getattr(self, "_approval_pinned", False))
        scope = "session" if explicit is not None and not pinned else "global"
        auto = bool(getattr(self, "_auto_approve", False))
        implicit_local = (
            bool(getattr(self, "_implicit_local_approval_id", None))
            and explicit is None
            and not pinned
        )
        if auto and implicit_local:
            # Eligibility at boot is not authority for a turn. A wake can
            # start or reuse this same owner; only a locally driven run may
            # consume the implicit default. Don't revoke it for the next prompt.
            foreground = getattr(self._session, "_has_local_foreground_approval_input", None)
            # The Session predicate returns bool; keep the callable check for sessions without it.
            auto = callable(foreground) and cast(Callable[[], bool], foreground)()
        return ApprovalGrant(auto=auto, scope=scope, implicit_local=implicit_local)

    def _tighten_implicit_local_approval(self) -> None:
        session_id = getattr(self, "_implicit_local_approval_id", None)
        if (
            session_id
            and self._auto_approve
            and self._explicit_approvals_mode is None
            and (
                self._config_dir is None or not may_inherit_local_auto(self._config_dir, session_id)
            )
        ):
            # A peer can prompt an existing local (unstamped) session after a
            # join. Recheck on the decision path, not only at owner boot. This
            # only tightens: leaving the mesh cannot re-enable Auto mid-session.
            # Retain provenance until an operator applies explicit authority.
            self._auto_approve = False
            self._default_approvals_mode = "ask"
            self._publish_approval_mode()

    def _watch_bridge_latch(self) -> None:
        """Re-publish parked cards as latched cards the moment the session latches.

        Until #3928 this also announced that a pre-latch SESSION auto had
        stopped covering calls. No grant is suspended by the latch any more
        (a session auto is honoured exactly as the machine default), so there
        is nothing to announce: a notice saying "paused" would contradict the
        gate, the band and ``/approvals``.
        """
        latch = getattr(self._session, "bridge_taint_latch", None)
        if latch is None:
            return

        def announce() -> None:
            from local_operator.harness.bridge_egress import bridge_card_notice

            # Cards parked while the session was clean are re-published as
            # latched cards (security r7 lead on #3796): every attached viewer,
            # desktop and phone rebuilds its card from these fields, so without
            # this a stale card kept offering its S/G escapes after the latch.
            # The owner's press-time checks stay the guarantee; this is what
            # the viewers see.
            relatched = False
            try:
                relatched = self._fold.latch_pending(bridge_card_notice(latch))
            except Exception:  # noqa: BLE001 - the gate still enforces; logged at warning
                logger.warning("could not re-publish parked cards as latched", exc_info=True)
            if relatched:
                self._notify()

        latch.on_latched.append(announce)

    def _install_ask_surface(self, handler: "_AskGateFn | None" = None) -> None:
        """Install the queued-ask surface — the ask half of ``_install_gates``.

        FACTORED OUT so a run that must NOT install approval gates can still own
        an ask queue (#2803): a resumed conversation's open asks and its deadline
        wakes belong to the conversation, and without this hook the queue is
        never built (``Session.ask_queue`` returns ``None`` without a handler),
        so `ask`/`ask_withdraw` never reach the model and every owed response
        row waits for some later turn that may never come.

        ``handler`` is the host's real ask gate when the approval gates exist
        (:meth:`_install_gates` passes its closure in). Absent it, the surface is
        QUEUED-ONLY: the handler is :func:`_unanswerable_ask`, which can refuse
        but never present, because a run that reaches this arm has nobody at a
        keyboard. That arm is BELT-AND-BRACES now: `exec_control` installs this
        surface only while the queued engine is on, and the queued arm of
        `execute_ask` never awaits the hook — its presence is what makes the
        tools exist. The refusal is what a host that installs the surface
        directly gets instead of a fabricated "the user closed the question".

        The reach probe and the state sink ride along for the reason they were
        installed with the gate in the first place: the receipt may name where an
        ask is showing, and the phone projection is repainted by the host. A
        resume worker publishes a discovery record like every other exec run, so
        both answers are real there — a client may be attached.
        """
        gate: _AskGateFn = handler if handler is not None else _unanswerable_ask
        self._ask_gate = gate
        self._session.set_ask_handler(gate)
        # The queued-ask RECEIPT may name where the ask is showing, and only this
        # handle can answer that: a Session cannot see the attach table. The probe
        # is the SAME predicate the parked-gate timeout uses -- ``_attached_surfaces``
        # proves a client is CONNECTED, which is why the receipt claims
        # presentation and never "the user was told" (design §2.1).
        #
        # Probed, like every optional capability on the handle: a reduced session
        # double (and any host built before this field) has no ``set_ask_reach``,
        # and the receipt already degrades to "nobody is attached" without one.
        install_reach = getattr(self._session, "set_ask_reach", None)
        if callable(install_reach):
            install_reach(self._ask_reach_probe)
        # The queue's own change path publishes through the session, and the
        # PHONE projection is this handle's to repaint -- so the sink is
        # installed from the same place, for the same reason the reach probe is:
        # only the host can reach the surfaces a Session cannot see (design §4).
        install_sink = getattr(self._session, "set_ask_state_sink", None)
        if callable(install_sink):
            install_sink(self._ask_state_changed)

    def _ask_state_changed(self, rows: Any, outstanding_count: Any) -> None:
        """The session's ask fold moved: re-front the mirror and repaint.

        Called by ``Session.publish_ask_state`` (which the queue drives on every
        enqueue/answer/decline/dismiss/reconcile) so the phone projection carries
        the new asks WITHOUT waiting for the next unrelated refresh. The count is
        the session's OUTSTANDING tally (open asks; timed-out ones are settled), passed
        through rather than re-derived here. The legacy card is re-fronted by the
        same call, because ``_publish_pending_gate``
        reads the fold's ``pending`` — which now falls back to the head open
        ask's mirrored card when no real gate is waiting (design §4).
        """
        try:
            self._fold.set_asks(list(rows) if rows is not None else None, outstanding_count)
            # Fresh from the queue itself: the throttled re-read in
            # ``_refresh_ask_projection`` need not repeat it.
            self._ask_fold_installed_at = time.monotonic()
        except Exception:  # noqa: BLE001 -- a repaint is never worth a turn
            logger.debug("ask: could not install the wire fold", exc_info=True)
        self._sync_queued_ask_pending(outstanding_count)
        if self._cloud_requests is not None:
            # A mutation beyond the legacy capped prefix still changes the set.
            self._cloud_requests.publish(force=True)
        self._publish_pending_gate()
        if rows:
            self._request_profile_reconcile_schedule(immediate=False)
        if self._on_projection is not None:
            self._on_projection()

    def _sync_queued_ask_pending(self, outstanding_count: Any) -> None:
        """Claim (or drop) the record's ``pending="ask"`` for open QUEUED asks.

        WHY: ``pending`` is the one field a PEER listing carries for "a person
        is owed here" (``relay._op_catalog`` -> ``types.row_needs_claim``), and
        until now only the BLOCKING gates set it (``_announce_pending``). A
        queued ask -- the default since the ask queue shipped -- left it
        ``None``, so a session running on a mesh node asked its question into
        a void: no badge on the origin's sidebar, no row in ``lop sessions``.

        CONSTRAINTS. The record write ONLY (``set_record_pending``), never
        ``_announce_pending``: the queue already raised its own notification
        through the ask path, and a second OS toast for the same question is
        exactly the duplicate ``asks/dedupe.py`` exists to prevent. A parked
        gate owns the field while it is parked (its kind is the more urgent
        remedy); ``_announce_settled`` hands it back to this flag when the gate
        resolves. ``"ask"`` is the existing ``NEEDS_ASK`` kind every consumer
        already paints, so no surface needs a new vocabulary. No authority is
        added: the claim is a FACT on the listing, and answering still travels
        the permissioned ``ask_respond`` wire op.
        """
        try:
            open_now = int(outstanding_count or 0) > 0
        except (TypeError, ValueError):
            open_now = False
        self._queued_asks_open = open_now
        if getattr(self, "_parked_announcement", None) is not None:
            return
        setter = getattr(getattr(self, "_registrant", None), "set_record_pending", None)
        if not callable(setter):
            return
        try:
            if open_now:
                setter("ask", queued=True)
            else:
                setter(None)
        except Exception:  # noqa: BLE001 -- a listing fact is never worth a turn
            logger.debug("ask: could not publish the queued-ask pending state", exc_info=True)

    def _ask_reach_probe(self) -> list[str]:
        """Surface names something is attached as, for a queued ask's receipt.

        Empty means "nobody" -- the receipt then says the ask will be shown when
        the user next opens the session, which is true and does not pretend a
        notification went out. A desktop banner is NOT folded in: an OS toast is
        a possibility, not an observation, and the entire point of this probe is
        that the receipt claims only what was measured.
        """
        try:
            return sorted(self._attached_surfaces())
        except Exception:  # noqa: BLE001 -- an unreadable attach table is "nobody"
            return []

    # -- live config -------------------------------------------------------------

    def _adopt_persisted_approval_override(self) -> None:
        """Adopt this conversation's recorded ``/approvals`` choice, if any.

        Read ONCE at construction, from the session DIRECTORY rather than from
        memory, because the memory does not survive: a resume builds a fresh
        handle around the same conversation, and that is exactly the run whose
        gate used to come back on the machine default (``session/
        approval_policy.py`` carries the operator's case). A resumed session
        therefore starts in the mode its human left it in, on the FIRST
        decision, instead of parking one card and loosening after it.

        ``--yolo`` outranks the record both ways: a flag on this run is an
        instruction about this run, and a stored conversation choice is not.

        An unreadable record emits ONE warning notice and leaves the reader's
        ``ask`` in place — the boot path must not fail because a sidecar is
        truncated, and dropping a protective record (and so inheriting
        ``auto``) is the unsafe direction. Best-effort on the notice too: a
        reduced host with no emit seam just logs it (``_emit_notice``).
        """
        if self._approval_pinned:
            return
        directory = self._session_directory()
        if directory is None:
            return
        override, warning = _read_approval_override(directory)
        if warning:
            # FAIL CLOSED, but do NOT claim a choice: the record is unusable, so
            # this is "we could not read one", not "the human typed ask".
            # Marking it explicit would make a later attributed loosening emit
            # the keep-by-ask notice, which would tell the user they had chosen
            # something they never typed. The safe gate is `ask`; the file may
            # still move it, exactly as for a conversation with no record.
            self._auto_approve = False
            self._emit_notice(warning, "warning", headline="Approvals: record unreadable")
            return
        if override is None:
            return
        self._explicit_approvals_mode = override
        self._auto_approve = override == "auto"
        # A legacy ``granted_while_latched`` key in the record is ignored: the
        # latch no longer distinguishes a pre- from a post-latch grant (#3928).

    def follow_config(self, watcher: Any) -> None:
        """Subscribe the gate to ``tool_approval_mode`` changes on ``watcher``.

        The handle, not the session, owns the approval mode the RUNTIME's
        tools consult (``_auto_approve``), so it needs its own listener on the
        process :class:`~local_operator.config_watch.ConfigWatcher` beside the
        session's. Wired by the spawn sites (``spawn_owned_session``,
        ``start_exec_control``) rather than in ``__init__`` so a handle built
        around a test double never touches the real config directory.
        Idempotent; unsubscribed in :meth:`dispose`.
        """
        if self._unsubscribe_config_watch is not None:
            return
        self._unsubscribe_config_watch = watcher.subscribe(self._on_config_change)
        # Unsubscribe if the session is disposed directly without going through
        # ``ServingSessionHandle.dispose()``, matching the access listener above.
        add_dispose_hook = getattr(self._session, "add_dispose_hook", None)
        if callable(add_dispose_hook):
            add_dispose_hook(self._close_config_watch)

    def _close_config_watch(self) -> None:
        """Detach the config watcher subscription. Idempotent and non-raising."""
        unsubscribe = self._unsubscribe_config_watch
        self._unsubscribe_config_watch = None
        if unsubscribe is not None:
            try:
                unsubscribe()
            except Exception:  # noqa: BLE001 — teardown must not fail on an unsubscribe
                logger.debug("config watcher unsubscribe failed", exc_info=True)

    def _on_config_change(self, change: Any) -> None:
        """Move the gate to the mode on disk; the next DECISION sees it.

        A ``config.yml`` write is the operator's machine-wide intent ("if I
        change a setting I want it to go into effect for all my agents"), so a
        session that never made a choice of its own follows the file in BOTH
        directions — with the exceptions below: a choice made in THIS
        conversation (first), and a loosening this process cannot attribute
        (last).

        * **A session that DID choose is not the file's to move**, in EITHER
          direction (2026-10-23). ``/approvals ask|auto`` is recorded with the
          conversation (``_explicit_approvals_mode``, persisted by
          :mod:`local_operator.session.approval_policy`) and outranks the
          default both ways: the human's decision is about THIS conversation
          and the file is about the next one. A global ``ask`` therefore does
          not re-arm a session its human set to ``auto`` — the mirror of the
          hardening case below, and the operator's complaint in reverse (a
          setting they chose must not be undone by a default they did not) —
          and a global ``auto`` does not loosen one they set to ``ask``. Each
          direction emits its own keep notice naming the command that adopts
          the file, and a config write never clears the record: the file cannot
          win a session back by being written. Only the operator's own
          ``/approvals default`` IN THAT CONVERSATION clears it, because that
          command sets the default this conversation then follows.
        * **Otherwise, tightening (``auto`` → ``ask``) always follows the
          file**, unconditionally, in every session. Safety propagates without
          exception; a user ends up safer than they asked, which is never the
          wrong surprise.
        * **Otherwise, loosening (``ask`` → ``auto``) is refused unless it is
          attributed** (#1282). Only a write THIS process made through the
          operator's own settings facade (``source="local"``) is an operator
          action; a model tool's own file write, an editor, another pane, the
          settings API in another process, and ``lop config edit`` are all
          unattributable from here, and unattributed writes may only tighten.
          See :func:`local_operator.harness.approval.loosening_is_authorised`
          for the rule itself and why it is `source == "local"` rather than
          "not disk".

        The asymmetry is the whole point. The operator asked for settings to
        REACH running sessions, which was broken and is what this change fixes;
        they did not ask for a file write to revoke a hardening a human typed
        into a specific pane thirty seconds earlier, and they did not ask for a
        model-run shell command to remove the gate from its own later calls.
        The parked-prompt rule below already encodes the same principle — a card
        on screen is not auto-answered *because the human's presence outranks
        the file* — and it applies one step earlier to a human who typed the
        mode. This mirrors the model half of the same change exactly (``Session.
        _on_configured_model_changed``, ``_explicit_model_choice``, and its
        ``keeping …`` notice), and approvals is the more dangerous of the two
        keys: an explicit ``/model`` pick was already protected while an
        explicit ``/approvals ask`` was not, which reversed the safer default
        on the key where it matters more.

        Two further limits, unchanged. ``--yolo`` (``_approval_pinned``)
        outranks the key entirely — an explicit flag on this run is narrower
        and newer than a default in a file — and parked prompts stay parked
        except for the mode-bound music upload review (see `_settle_auto_uploads`).

        The receipt goes out as a :class:`NoticeEvent` from THIS process, the
        one that owns the gate, so every attached viewer and the phone see
        the effect (AUTO_MODE_EFFECT). It is now the ONLY
        receipt for the event: the TUI no longer prints a value clause when a
        runtime is attached (design round 1, D1), on the same "the process that
        decided is the one the user should read" rule the ``model`` section
        already follows. Subagents inherit this gate closure, so they follow
        too.
        """
        if self._disposing or "tool_approval_mode" not in getattr(change, "changed_keys", ()):
            return
        if self._approval_pinned:
            return
        values = getattr(change, "values", {})
        mode = str(values.get("tool_approval_mode", "ask")).strip().lower()
        if mode not in ("ask", "auto"):
            # An unknown spelling is not "ask" by accident: the watcher only
            # delivers parseable files, so this is a typo, and the safe answer
            # is to keep the mode in force rather than guess.
            logger.warning("tool_approval_mode=%r ignored; use ask or auto", mode)
            return
        wanted_auto = mode == "auto"
        # Record the file's truth BEFORE any keep/equality return: a session
        # holding its own override still needs the correct global half for its
        # provenance sentence, and the gate may not move this tick.
        self._default_approvals_mode = mode
        if (
            getattr(self, "_implicit_local_approval_id", None)
            and wanted_auto
            and _loosening_is_authorised(
                source=getattr(change, "source", "disk"), gate_is_here=True
            )
        ):
            # Tightening or a disk-only Auto write is not an operator grant,
            # even when it produces the same visible mode.
            self._implicit_local_approval_id = None
        if wanted_auto == self._auto_approve:
            return
        if self._explicit_approvals_mode is not None:
            # THE HUMAN'S OWN CHOICE OUTRANKS THE FILE IN BOTH DIRECTIONS
            # (2026-10-23). The previous revision let a tightening through,
            # on the reasoning that safety propagates without exception. It
            # does not propagate through a CONVERSATION'S OWN DECISION: a
            # session its human deliberately set to `auto` (a long unattended
            # run, a CI-shaped task) was re-armed by a default about OTHER
            # sessions, mid-turn and silently. The rule is now symmetric where
            # the choice is the human's and asymmetric where it is the file's
            # — the shape the model half already has for an explicit
            # `/model` pick.
            #
            # `warning` for both, the same rung as the refusal family: this
            # sentence is the whole user-visible trace of a policy change that
            # did NOT take effect.
            if self._explicit_approvals_mode == "ask":
                self._emit_notice(
                    _LOOSENING_KEPT_BY_ASK_NOTICE,
                    "warning",
                    headline="Approvals unchanged",
                )
            else:
                self._emit_notice(
                    _REARM_KEPT_BY_AUTO_NOTICE,
                    "warning",
                    headline="Approvals unchanged",
                )
            return
        if wanted_auto and not _loosening_is_authorised(
            source=getattr(change, "source", "disk"), gate_is_here=True
        ):
            # LOOSENING that this process cannot attribute to an operator (see
            # ``loosening_is_authorised``): keep the gate and say so. This is
            # the branch that makes "the party being gated is not the authority
            # that may lower its own gate" true in the runtime, and it is why
            # the keep sentence above is deliberately NOT reused — there, a
            # human's own typed ``ask`` is what refused the file; here nobody
            # in this session asked for anything.
            #
            # The sentence names the RULE and not the author (design round 1,
            # D3): this process cannot know who wrote the file, and in the
            # attached-pane case the person reading it is the one who just
            # clicked the row — an earlier revision said "without an operator
            # write in this session", which was simply false to them. "From
            # outside this session" is true of an editor, of ``lop config
            # edit``, of a model-run shell command and of that same operator's
            # click a process away.
            #
            # Checked AFTER the explicit-choice branch so that branch keeps
            # meaning "the human chose this conversation's mode" and so the more
            # specific reason is the one printed. Refusing means exactly one
            # thing: ``_auto_approve`` does not move and no ``tool approvals:
            # auto`` receipt is emitted. Since 2026-10-23 ``/approvals default
            # <mode>`` DOES write this key through the settings facade in this
            # process (the operator-authorised control-plane transition), so
            # the attributed loosening is now a real route rather than a
            # theoretical one — it reaches every session that never chose,
            # which is the "goes into effect for all my agents" promise.
            self._emit_notice(
                _LOOSENING_REFUSED_NOTICE,
                # `warning` for the reason the sibling keep notice documents.
                "warning",
                headline="Approvals unchanged",
            )
            return
        self._auto_approve = wanted_auto
        # ``_explicit_approvals_mode`` is deliberately NOT cleared here any
        # more (2026-10-23). It used to be, on the invariant that the file owns
        # the value once it moves the gate. The record is now the
        # conversation's durable choice and the file only ever reaches a
        # session that made none, so this branch is unreachable while a choice
        # exists — and clearing here would resurrect the ``/approvals auto`` →
        # file write → resume forgetfulness this change removes.
        self._notify()
        self._emit_notice(
            (
                f"tool approvals: auto — config.yml changed; {_AUTO_MODE_EFFECT}"
                if wanted_auto
                else "tool approvals: ask — config.yml changed; write and command tools "
                "prompt again"
            ),
            "warning" if wanted_auto else "info",
            headline=f"Approvals: {mode}",
        )

    def _emit_notice(self, text: str, kind: str, headline: str = "") -> None:
        """Fire-and-forget a ``NoticeEvent`` through the session's emit seam.

        Same shape as :meth:`_grant_notice`: the channel every attached
        terminal and the phone already listen on. Held on
        ``_mcp_reload_tasks`` because it is the same class of sub-second
        best-effort work, and ``dispose`` cancels that set.

        ``headline`` is the SHORT glance a boot toast shows instead of a blind
        cell cut of ``text`` (design round 1, D3; see ``NoticeEvent.headline``).
        Passed by callers that know the state; "" keeps the existing fallback.
        """
        from local_operator.harness.types import NoticeEvent

        emit = getattr(self._session, "_emit", None)
        if not callable(emit):
            logger.info("notice: %s", text)
            return
        event_kind = kind if kind in ("info", "warning", "error") else "info"
        typed_emit = cast("Callable[[Any], Awaitable[Any]]", emit)

        async def _emit_notice() -> None:
            try:
                await typed_emit(NoticeEvent(text=text, kind=event_kind, headline=headline))
            except Exception:  # noqa: BLE001 — a failed notice must not kill the loop
                logger.debug("runtime notice failed", exc_info=True)

        task = self._loop.create_task(_emit_notice())
        self._mcp_reload_tasks.add(task)
        task.add_done_callback(self._mcp_reload_tasks.discard)

    def _register_secret_session(self) -> None:
        """Register THIS process as the session the broker notifies (§6).

        **The notice has to reach the process that owns the output filter and
        the transcript**, and in the attached architecture that is this
        runtime: ``Session.variables`` here is the store the bash and eval
        redactors read, while the TUI holds only an ``AttachedSession`` facade
        with no store at all. Registering from the viewer instead made the
        notice unanswerable by construction, so the broker (correctly) denied
        every descendant retrieval in every attached session.

        Best-effort by contract, exactly like the TUI's own registration: the
        store is an optional capability and never a boot dependency (§13), so a
        session starts and runs normally with no broker to reach.

        Runs on the runtime's loop, so the one blocking step — starting a
        broker that is not up yet — is a bounded, one-time stall
        (``STARTUP_TIMEOUT_S``, 5 s) before the runtime serves anyone. That is
        the cost the TUI already pays at its own boot, and it is paid only when
        a store exists at this handle's root AND no daemon is already
        listening; a warm daemon makes the poll return on its first check.

        The base is the handle's own ``self._config_dir``, not a re-read of
        ``config_dir()``: the spawn sites declare the root they built the
        session from, so the store-existence check inside
        ``register_variable_store_session`` and the registration itself cannot
        disagree about WHICH store this session owns (MINOR-3, NIT-2).
        """
        from local_operator.secrets.session import register_variable_store_session

        try:
            self._secret_registration = register_variable_store_session(
                self._session,
                session_id=getattr(self._session, "session_id", None),
                base=self._config_dir,
            )
        except Exception:  # noqa: BLE001 — the store is optional; boot must not fail on it
            logger.debug("secret session registration failed", exc_info=True)
            self._secret_registration = None

    def register_secret_redaction(self, value: str) -> None:
        """Add ONE value the §6 notice asked this process to scrub.

        The owner side of ``AttachedSession.register_secret_redaction``: the
        viewer forwards a value here when ITS registration, not this runtime's,
        is the one that answered the broker's notice — which happens when this
        runtime registered nothing because no store existed at its base at boot
        (see :meth:`_register_secret_session`). The value has to reach the store
        the bash and eval redactors read, which is ``self._session.variables``,
        so that is the only thing this method touches.

        It writes the value into the redaction set and nothing else: never a
        credential, never an announcement, never a log line, never an audit row
        or an event. It RAISES when there is no store, so the viewer's sink
        declines to acknowledge and the broker denies the child rather than
        serving a value nothing can scrub — the fail-closed direction §6 requires.

        THE LOOP GUARD IS WHAT MAKES THE SEAM'S CLOSED-LOOP BRANCH TRUE FOR A
        ``def``. A synchronous method cannot carry ``@_on_session_loop``, so when
        the session's loop is gone the registrant's helper runs this body INLINE
        on the runtime's thread — the plane round 1's MAJOR-1 took it off. Without
        this line that branch would execute the write and ack success (review
        round 2, MINOR-1 / QA Q4); with it the caller gets the ordinary refusal.
        Not a no-op for this method's other callers: the running loop IS the
        session's loop when the session's own side calls it, which is the
        condition this accepts.
        """
        self._check_loop_thread()
        variables = getattr(self._session, "variables", None)
        if variables is None:
            raise RuntimeError("this runtime has no variable store to redact through")
        variables.register_redaction(value)

    def close_secret_registration(self) -> None:
        """Deregister this process, so its descendants stop being authorized.

        Idempotent and non-raising. The socket closing on process exit is the
        backstop; this is the plan (§2.1), and it is what covers a runtime that
        outlives the session it served — an ``exec`` run whose control surface
        closes while the process lives on to be reused.
        """
        registration = self._secret_registration
        self._secret_registration = None
        if registration is not None:
            try:
                registration.close()
            except Exception:  # noqa: BLE001 — teardown must not fail on a deregistration
                logger.debug("secret session deregistration failed", exc_info=True)

    @_on_session_loop
    async def dispose(self) -> None:
        """Dispose the underlying session (release the claim, flush, abort).

        The child's clean-exit path calls this rather than reaching through
        to ``self._session`` so the ordering (deny gates first) stays in one
        place and hosts cannot forget the claim release."""
        self._disposing = True
        if self._cloud_request_task is not None:
            self._cloud_request_task.cancel()
            await asyncio.gather(self._cloud_request_task, return_exceptions=True)
            self._cloud_request_task = None
        self._cancel_name_tasks()
        self._unsubscribe_name_events()
        self._raise_reader_rerun = False
        raise_task = getattr(self, "_raise_reader_task", None)
        if raise_task is not None and not raise_task.done():
            raise_task.cancel()
            await asyncio.gather(raise_task, return_exceptions=True)
        self._raise_reader_task = None
        # THE RETRY LADDER ENDS WITH THE RUNTIME (R7). A pending attempt sleeps
        # up to the ladder's last delay, and a runtime that is going away must
        # not keep a task — or a banner scheduled behind it — alive afterwards.
        task = self._completion_task
        if task is not None and not task.done():
            task.cancel()
        # The access-claim read is additive state about a session that is going
        # away; nothing may publish into its store after disposal.
        self.close_access_listener()
        publish = self._model_access_publish
        if publish is not None and not publish.done():
            publish.cancel()
        # The supplement job is droppable by contract: shutdown never waits on it.
        await self._supplements.cancel()
        # The dispose rung of EVERY exit that is not a viewer-driven retirement:
        # SIGTERM/SIGINT in ``amain``, the reaper's ``_clean_exit``, and a host
        # that disposes in place. Recorded BEFORE the abort below so the turn's
        # end event carries it (``_classify_cut_off`` reads it from the emitted
        # event), and suppressed when a deliberate stop was already noted for
        # this turn — the graceful ``stop`` op reaches here too, and relabelling
        # a user's own cancel as an error is the worse mistake.
        #
        # THIS IS THE RUNG THAT WRITES IT, for every exit, and that placement is
        # the fix (2026-09-17): the latches above run when the departure is
        # DECIDED, which for the build rungs can be hours before the exit — and
        # the note belongs to a TURN, so one armed at a latch could only ever
        # brand whatever run ended next. Arming it here means it can only ever
        # brand the turn the disposal is about to abort, and
        # :meth:`_note_retirement_cut_off` gates even that on the session's own
        # evidence of a live turn, so an exit that caught nothing notes nothing.
        self._note_retirement_cut_off()
        # Revoke the broker registration along with the session: descendants of
        # a session that is going away must not stay authorized behind it
        # (§2.1). Bounded and non-raising, so it cannot delay or break teardown.
        self.close_secret_registration()
        if self._goal_loop is not None:
            await self._goal_loop.cancel()
        self._close_config_watch()
        drain = self._prompt_drain_task
        if drain is not None and not drain.done():
            drain.cancel()
            await asyncio.gather(drain, return_exceptions=True)
        # Anything still queued has no durable transcript receipt. First try to
        # hand it to the successor inbox durably (off-loop via _spool_for_successor)
        # under ONE shared teardown budget, releasing in-memory reservations for
        # spooled rows inside the helper; then fail only what did not make it.
        remaining = [c for c in list(self._prompt_queue) if not c.admitted.done()]
        if remaining and not self._explicitly_user_stopped():
            try:
                await asyncio.wait_for(
                    asyncio.gather(
                        *(self._spool_queued_prompt_command(c) for c in remaining),
                        return_exceptions=True,
                    ),
                    timeout=_QUEUE_SPOOL_TEARDOWN_BUDGET_S,
                )
            except Exception:  # noqa: BLE001 — survivors fail cleanly below
                logger.warning("could not spool remaining queued prompts on dispose", exc_info=True)
        while self._prompt_queue:
            command = self._prompt_queue.popleft()
            self._prompt_commands.pop(command.command_id, None)
            if not command.admitted.done():
                command.admitted.set_exception(
                    RuntimeError("session closed before the prompt was admitted")
                )
            # A prompt handed to the durable successor inbox WAS accepted:
            # painting "not sent: session closed" on it tells the user a lie
            # about a message that will run on the next runtime.
            if command.spooled_receipt is None:
                self._fold.note_prompt_rejected("session closed before the prompt was admitted")
        self._notify()
        # A grant parked on a browser round trip would otherwise outlive the
        # session it authenticates: it holds the loopback redirect port and a
        # reference to a disposed session, waiting up to ten minutes for a
        # human who is no longer there.
        #
        # Cancelled rather than awaited, because nobody is going to complete a
        # login for a session that is going away. This does NOT suppress the
        # notice — cancelling is what CAUSES ``_settle`` to emit one, and it
        # does land (review F7 corrected an earlier comment here that claimed
        # the opposite). That is deliberate: a `reauth` cancelled after its
        # delete has destroyed a credential, and the user has to be told.
        for grant in list(self._mcp_grant_tasks):
            if not grant.done():
                grant.cancel()
        self._unsubscribe_admitted_commands()
        self._command_reservations.clear()
        self._accepted_steers.clear()
        reconcile_task = getattr(self, "_proposal_reconcile_task", None)
        self._cancel_proposal_reconcile_task()
        if reconcile_task is not None and reconcile_task is not asyncio.current_task():
            await asyncio.gather(reconcile_task, return_exceptions=True)
        self._deny_pending_gates()
        gate_clear = self._gate_clear_task
        if gate_clear is not None and not gate_clear.done():
            await asyncio.gather(gate_clear, return_exceptions=True)
        self._gate_clear_task = None
        await self._clear_active_gate_items()
        await self._session.dispose()

    def is_busy(self, *, _exclude_task: asyncio.Task[Any] | None = None) -> bool:
        """True while the session holds work a clean exit would destroy.

        The child reaper's WORK signal (design §4.1): a turn under the lock,
        an on-demand compaction, live subagents, or a gate parked on the
        user's answer. A parked approval IS a running turn — the tool slot is
        held and the conversation is mid-flight, so a reaper that counted it
        idle would kill sessions waiting on a phone that is merely slow.

        Reads private session state (``_turn_lock``, ``_compacting``) the way
        the session's own prompt guard does; the alternative — exposing each
        flag — would widen the session's public surface for one caller.

        ``_exclude_task`` is keyword-only and inlined here (rather than on a
        helper method on ``self``) because some tests invoke ``is_busy`` as an
        unbound method on minimal duck-typed hosts."""
        if self._disposing:
            # Disposal has explicitly rejected the admission queue and owns
            # teardown now; stale provider streaming flags must not wedge exit.
            return False
        session = self._session
        if self._goal_loop is not None and self._goal_loop.running:
            return True
        if any(not task.done() for task in self._mcp_grant_tasks | self._mcp_reload_tasks):
            return True
        if getattr(session, "is_streaming", False):
            return True
        if getattr(session, "_compacting", False):
            return True
        # A settled child's manager row is already terminal while its build
        # handoff is being written. Don't exit between card and obligation.
        if getattr(session, "_holding_job_results", 0):
            return True
        if getattr(session, "_turn_lock", None) is not None and session._turn_lock.locked():
            return True
        try:
            if session.running_subagents() > 0:
                return True
        except Exception:  # noqa: BLE001 — a broken counter must not wedge the reaper
            return True
        if self._prompt_queue or (
            self._prompt_drain_task is not None and not self._prompt_drain_task.done()
        ):
            return True
        if self._pending_futures:
            # Ordinary gate timeout owns the non-authorizing answer. Keeping the
            # host busy until then prevents the reaper from denying it early.
            return True
        manager = getattr(session, "jobs", None)
        if manager is not None:
            try:
                # Session.dispose tears down the whole manager, not only task jobs.
                # Background bash and capacity-queued jobs therefore carry the same
                # liveness weight as subagents until their manager row settles.
                if any(getattr(job, "status", None) == "running" for job in manager.list()):
                    return True
            except Exception:  # noqa: BLE001 — uncertainty must fail closed
                return True
        # A parked wake is owed work: its deadline task is already a session
        # background task (tracked below), and the batch is the keep-alive
        # signal even before that read. Exiting under it would destroy a
        # reminder the operator is still due.
        if getattr(session, "_parked_wakes", None):
            return True
        # A FIRED CACHE KEEP-ALIVE is owed work too: the supervisor relaunched
        # this runtime for it, and the ping runs as a SESSION background task
        # after the pump returns, so without this the drain saw nothing and
        # idle-exited 3 s later, cancelling a request whose median is 2.1 s and
        # p90 3.5 s. Bounded by the fire itself (``Session._run_cache_keepalive``).
        fire = getattr(session, "_keepalive_fire_task", None)
        if fire is not None and not fire.done():
            return True
        if any(not task.done() and task is not _exclude_task for task in self._background_tasks):
            return True
        return False

    def is_conversationally_active(self) -> bool:
        """True while the CONVERSATION itself is moving — the spinner's signal.

        Deliberately narrower than :meth:`is_busy`, and the difference is the
        whole point. The two answer different questions:

        * :meth:`is_busy` asks *may this runtime exit?* and must be maximally
          inclusive, because exiting under live work destroys it. A detached
          background job, a running subagent, a retained background task all
          forbid an exit and are all counted there.
        * This asks *is this conversation working right now?*, which is what an
          animated indicator claims to a user. Somebody reading a spinner
          expects tokens to be moving and a reply to be coming.

        Publishing the residency answer as the activity bit made every session
        that had ever backgrounded a job look permanently busy. Measured on the
        reporter's host: 8 of 8 live sessions published ``busy=True``, one of
        them idle for 25.6 minutes with a completed final turn — the runtime
        was correctly resident (a `bash` job was still running) and the sidebar
        was incorrectly claiming it was working. A spinner that is always on is
        not a status; the user's report ("still shows that it's active … even
        though the task is done") is exactly that indicator having become
        meaningless.

        The terms kept here are the ones a user would call "it is working on my
        conversation": a live provider stream, a compaction, a held turn lock,
        a queued or draining prompt, a running goal loop, and a parked gate.
        The gate is included because a parked approval IS a running turn — the
        tool slot is held mid-flight — and the surfaces then draw it with the
        needs-you marker, which outranks the spinner in ``row_state_mark``.

        The terms dropped are the work-RETENTION ones: background jobs,
        subagents, MCP grant/reload tasks and retained background tasks. Each
        is real work the runtime must stay alive for, and none of it means the
        conversation is mid-reply — a `background=true` job exists precisely to
        outlive its turn, so animating a row for it contradicts the flag's
        purpose. Those sessions still render as live (the idle glyph), and
        `lop sessions` still reports them resident.

        Fails CLOSED (True) on an unreadable probe, matching :meth:`is_busy`:
        a spurious spinner is a cosmetic fault, while a missed one would hide a
        session that genuinely is working.
        """
        if self._disposing:
            return False
        session = self._session
        if self._goal_loop is not None and self._goal_loop.running:
            return True
        try:
            if getattr(session, "is_streaming", False):
                return True
            if getattr(session, "_compacting", False):
                return True
            lock = getattr(session, "_turn_lock", None)
            if lock is not None and lock.locked():
                return True
        except Exception:  # noqa: BLE001 — an unreadable session is assumed active
            return True
        if self._prompt_queue or (
            self._prompt_drain_task is not None and not self._prompt_drain_task.done()
        ):
            return True
        if self._pending_futures:
            # A gate parked on a person belongs to a turn that has not ended.
            return True
        return False

    def is_pristine(self) -> bool:
        """True when nothing has ever happened in this session.

        The retirement predicate for an EAGERLY started runtime
        (``retire_if_pristine`` in ``server.py``). A viewer now engages a
        runtime the moment the TUI mounts, so the band can show the model, the
        MCP roster and the context reading without waiting for a keystroke.
        The cost of that is a process the user may never use: opening a
        terminal, reading the band and pressing ``ctrl+d`` must not leave a
        session behind, and neither must ``/resume`` onto a different one.

        "Pristine" is deliberately much stricter than "idle". :meth:`is_busy`
        answers *may this exit later*, which a runtime carrying a whole
        finished conversation satisfies the moment its last turn lands. This
        answers *did this session ever exist as far as the user is concerned*,
        and a single durable row of WORK anywhere is enough to say yes. The
        refinement that keeps the phone usable: the records a session writes
        ABOUT itself (``transcript.BOOKKEEPING_CUSTOM_TYPES`` — the
        MCP-unavailable cards a boot journals, the spend and binding ledgers)
        are not that row. A fresh phone session now journals an MCP card
        before the user has typed anything, and refusing the composer's own
        directory change over one is the bug this distinction fixes
        (measured 2026-10-05; see the transcript legs below). Getting that
        backwards deletes a conversation, so every probe below fails CLOSED:
        anything unreadable reports "not pristine" and the runtime lives on to
        be reaped by the ordinary residency drain instead.

        Wakes are checked because a scheduled wake is the one piece of session
        state that is durable, invisible in the transcript, and worth more than
        the process holding it — retiring a runtime whose scheduler is armed
        would silently drop the schedule the user asked for. Both the live
        scheduler AND the on-disk wake index are consulted: the scheduler is
        the truth while it is armed, but it reports "no wakes" once disposed or
        absent on a reduced host, and the index row is what a cold resume
        re-arms from — so an index row alone is enough to say "not pristine"
        (review round 1, MINOR-4).
        """
        if self.is_busy():
            return False
        session = self._session
        try:
            transcript = getattr(session, "_transcript", None)
            if transcript is None:
                return False
            # The durable row count, not the model-facing window: compaction
            # shrinks what the model sees and must never make a real
            # conversation look like a fresh one. The count is of rows of
            # WORK: the records a session writes ABOUT itself — the
            # ``session_mcp_unavailable`` cards a boot journals when a
            # configured server needs a login, the spend and binding ledgers —
            # are not a conversation, and counting them refused the composer's
            # own directory change on exactly the fresh session the operator
            # had just started (measured 2026-10-05, three MCP cards:
            # "This session already has messages, so its working directory
            # can't change"). ``BOOKKEEPING_CUSTOM_TYPES`` is the transcript
            # module's ONE vocabulary for that distinction.
            from local_operator.session.transcript import (
                resident_entries,
                transcript_prefix_flag,
            )

            # Dropped prefix rows answer through the flag the open computed
            # with this same predicate.
            if transcript_prefix_flag(transcript, "has_non_bookkeeping") or any(
                not is_bookkeeping_entry(entry) for entry in resident_entries(transcript)
            ):
                return False
            # The same judgement about what is on disk: a file whose every row
            # is bookkeeping must not refuse here either, while anything the
            # helper cannot vouch for — absent, empty, unparseable, or holding
            # even one real row — keeps the old "a write happened" verdict.
            directory = Path(getattr(transcript, "directory", "") or "")
            # Resolve THROUGH the codec, not by the plain name: a compressed
            # transcript's rows live in an archive and a plain-name probe would
            # answer "no file" for a session that does have one.
            from local_operator.session import compression

            transcript_path = compression.transcript_for_read(directory)
            if transcript_path is not None and not transcript_is_bookkeeping_only(transcript_path):
                return False
            # The attachment sidecar is durable state the user asked for with
            # no transcript row to show for it: a routed `/team <name>` or
            # `/agent <name>` (a cold viewer can do that since #624) journals
            # the roster onto `attachment.json` and prints "team X is ready" —
            # then `ctrl+d`. Retiring here discarded the attachment the
            # receipt had just confirmed and stranded a sidecar-only
            # directory nothing lists (review round 2, R7). The sidecar is
            # what a resume restores the team from, so it is exactly as
            # durable as a transcript row for this question.
            from local_operator.resume import ATTACHMENT_SIDECAR_NAME

            if (directory / ATTACHMENT_SIDECAR_NAME).exists():
                return False
        except Exception:  # noqa: BLE001 — an unreadable transcript is not pristine
            logger.debug("pristine probe: transcript unreadable", exc_info=True)
            return False
        try:
            if self.next_wake_due_at() is not None:
                return False
        except Exception:  # noqa: BLE001
            logger.debug("pristine probe: wake scheduler unreadable", exc_info=True)
            return False
        try:
            from local_operator.paths import config_dir
            from local_operator.wakes.store import read_entry

            entry = read_entry(config_dir(), str(getattr(session, "session_id", "") or ""))
            if entry and (entry.get("schedules") or []):
                return False
        except Exception:  # noqa: BLE001
            logger.debug("pristine probe: wake index unreadable", exc_info=True)
            return False
        # Monitors join the probe on the same two legs as wakes (§10.5): the
        # live scheduler, then the on-disk index a cold resume re-arms from.
        # Present-or-index, because a scheduler that reports "none" once
        # disposed or absent on a reduced host must not out-vote the durable
        # row a reopen would resurrect.
        try:
            if self.next_monitor_due_at() is not None:
                return False
        except Exception:  # noqa: BLE001
            logger.debug("pristine probe: monitor scheduler unreadable", exc_info=True)
            return False
        try:
            from local_operator.monitors.store import read_entry as read_monitor_entry
            from local_operator.paths import config_dir

            entry = read_monitor_entry(config_dir(), str(getattr(session, "session_id", "") or ""))
            if entry and (entry.get("monitors") or []):
                return False
        except Exception:  # noqa: BLE001
            logger.debug("pristine probe: monitor index unreadable", exc_info=True)
            return False
        try:
            # ``history()`` is the context window — the transcript replayed as
            # messages for the model — and it is the LAST place a fresh
            # session's own records can masquerade as a conversation: the MCP
            # card a boot journals is a ``CustomMessage`` and it is IN here
            # (measured live 2026-10-05: the leg that kept refusing an empty
            # phone session after the transcript legs were fixed). Same
            # vocabulary, third spelling: a plain message — or any custom type
            # outside the set — is work and refuses.
            if any(not is_bookkeeping_message(message) for message in session.history()):
                return False
        except Exception:  # noqa: BLE001
            logger.debug("pristine probe: history unreadable", exc_info=True)
            return False
        return True

    def begin_retire(self, cause: str, detail: str = "") -> bool:
        """Commit this runtime to retiring, iff it is idle RIGHT NOW.

        Sets ``_retiring_cause`` in the SAME synchronous step that asks
        :meth:`may_refresh`, and from that instant the admission paths
        (:meth:`prompt`, :meth:`receive_peer_message`) REFUSE rather than queue.
        That is the whole point: both retire paths sample the predicate and then
        act across an ``await`` — the reaper's stagger plus ``announce_retiring``
        (which drains each viewer's writer), and ``dispose`` is async — so the
        "idle" claim was only ever true at ONE instant, and a ``prompt`` or a
        ``peer_message`` arriving in the gap opened a turn the dispose then
        aborted (design §5.1). The latch makes the claim true by construction
        rather than by timing.

        ``cause`` names the retirement for the refusal and the log, and
        ``detail`` is the why-now parenthetical that belongs to it — the build
        pair the exit RE-READS, or the latch's reasons when the pair cannot be
        asserted (``process._drain_detail_at_exit``). BOTH ARE RECORDED AND
        LOGGED, AND NEITHER CAN BRAND A TURN: the cut-off note is written by
        :meth:`_note_retirement_cut_off` at the disposal, and only for a turn
        the disposal is actually aborting. Arming one here — which is what this
        method did until 2026-09-17 — could only ever brand a run the exit did
        not cut, because the idle gate above means no turn is in flight when
        this succeeds (agent review round 1, MAJOR-1).

        Refuses while this handle is already disposing, mirroring
        :meth:`begin_drain`: the disposal owns the ordering from ``_disposing``
        on, and a second rung committing to an exit would race it into
        ``_clean_exit``. Hardening rather than a fix — the incident that
        motivated the move (2026-09-17) has the arming, not the disposal, before
        it — but the asymmetry with ``begin_drain`` is one rung away from being
        read as an invitation.
        """
        if getattr(self, "_disposing", False):
            self._retire_refusal = "already disposing"
            return False
        # A stop cannot take over the successor promised by an update window.
        # begin_update sets the handle flag before publishing it; end_update
        # clears it only when that window closes. Checking the authoritative
        # flag HERE keeps exclusion and retirement in the same owner-loop step,
        # including the await while the update announces its handover (R7-1 /
        # Q4-1). Do not put this in may_refresh or reject every retirement: the
        # update itself must still latch runtime-retired inside its own window.
        if cause == "user-stop" and getattr(self, "_updating", ""):
            self._retire_refusal = "updating"
            return False
        try:
            reason = str(self.may_refresh() or "")
        except Exception:  # noqa: BLE001 — uncertainty keeps the runtime
            reason = "busy probe failed"
        if reason:
            # THE REFUSAL'S CAUSE, KEPT FOR THE CALLER THAT ASKED. The reasons
            # ``may_refresh`` gives have different next steps — work in flight
            # clears on its own, a wake due in the warm window clears when it
            # fires, and an unevaluable probe may not clear at all — and the
            # stop ladder's receipt names one step, not three. Recorded here
            # rather than re-probed by the caller, because a second sample would
            # describe state this decision did not see (agent review round 1 D2,
            # UX round 1 U2). Read back by
            # ``server._idle_refusal_reason``; this attribute is that field's
            # only reader.
            self._retire_refusal = reason
            return False
        self._retire_refusal = ""
        self._retiring_cause = cause or "retiring"
        self._retiring_detail = detail
        self._exit_committed = True
        # THE DEPARTURE LATCH'S THIRD ARRIVAL PATH, armed in the same synchronous
        # step that commits the exit -- the placement rule ``begin_drain``
        # documents for the wake divert, and for the same reason: a divert
        # installed one await later would leave a settled child's result free to
        # open the turn this exit can only abort (see
        # ``Session.retire_job_deliveries_to_transcript`` for the measured
        # incident). Inline rather than factored out, exactly like the wake
        # divert next door: the cell harnesses in ``test_serving_drain`` and
        # ``test_prompt_admission_race`` bind this class's methods one by one, so
        # a new private helper would have to be bound there too before any of
        # them could take this latch at all.
        session = getattr(self, "_session", None)
        divert = getattr(session, "retire_job_deliveries_to_transcript", None)
        if callable(divert):
            try:
                divert()
            except Exception:  # noqa: BLE001 -- a failed divert must not block an exit
                logger.debug("could not divert job deliveries to the transcript", exc_info=True)
        # The exit's own LOG line, and the only reader this detail has. It is
        # logged HERE rather than at the departure site so every rung's reading
        # lands in one shape: the two build rungs log the pair they composed at
        # the exit (never the latch's), the signal rung its phrase, and the
        # viewer-driven retirement (``server._retire``) its build label.
        logger.info(
            "session runtime: retiring (%s)%s",
            self._retiring_cause,
            f" {detail.strip()}" if detail.strip() else "",
        )
        return True

    def _note_retirement_cut_off(self) -> None:
        """Record the cause of the turn THIS disposal is about to cut.

        Called by :meth:`dispose` before the handle hands over to the session's
        own disposal, which is the moment the cut becomes a fact rather than a
        forecast.

        THE GATE IS THE SESSION'S OWN EVIDENCE, not this handle's latch, and
        that is the fix (agent review round 1, MAJOR-1). Written whenever the
        latch existed, the note branded whichever run end came next — and for
        every rung that names a build there can only ever be a run this exit did
        NOT cut, because ``begin_retire`` refuses while anything is in flight:
        the note then landed on a run left unsettled by a turn that had stopped
        somewhere else, and rendered the operator a "Stopped with an error" card
        for an update that caught nothing. What the session can attest to is a
        turn it is ABORTING (``Session.disposal_cuts_a_turn``), so that is what
        is asked.

        THE CAUSE STILL RIDES, because one latch that CAN reach a live turn is
        the bounded signal drain: ``begin_drain(SIGNAL_DRAIN_CAUSE)`` does not
        require idle, ``_drain_for`` retries the exit latch until the boundary,
        and the disposal is what aborts the turn the bound expired under —
        labelled ``runtime-shutdown``, the token that drain carries, so a turn
        is classified identically whether the drain expired or never ran
        (``process._drain_for_signal``). ``runtime-shutdown`` when nothing
        latched at all: a fatal-on-arrival SIGTERM and a host that disposes in
        place name no retirement, and both can catch a live turn.
        """
        session = getattr(self, "_session", None)
        cuts = getattr(session, "disposal_cuts_a_turn", None)
        if not callable(cuts) or not cuts():
            return
        note = getattr(session, "note_cut_off", None)
        if callable(note):
            note(self._retiring_cause or "runtime-shutdown", self._retiring_detail)

    def begin_drain(self, cause: str, detail: str = "") -> bool:
        """Commit this runtime to leaving WITHOUT requiring it to be idle.

        THE HARD-STALE RUNG, and the session-runtime expression of the shape
        ``server/retire.py`` gives the ``serve`` daemon — notice the install
        move, announce the handover, refuse new work, leave when nothing is in
        flight. Three things differ, and each is what a VIEWER makes different:

        * the daemon announces into its RECORD and keeps serving while anything
          is attached, latching only once its drain has emptied; this
          announcement is a frame to a client that is waiting on this very
          connection and is followed by the latch in the same step, because a
          runtime that waited for its viewer would be the defect rather than the
          fix (see ``process._begin_drain`` for the ordering argument);
        * the drain is BOUNDED by the caller (``process._BuildWatch``), because
          a session runtime can be busy for hours and the process that runs its
          next engage is waiting on this one leaving;
        * a message that arrives mid-drain is SPOOLED for the successor rather
          than refused, because a session has a successor to defer to.

        :meth:`begin_retire` refuses while any work would be lost, which is
        right for a refresh that can wait — the runtime will retire on its own
        at the next instant nothing is running — and wrong for a runtime whose
        loaded build has been replaced on disk: a session busy for hours never
        reaches such an instant, so "ask again next check" is a promise the
        build breaks. This latch drops the idle gate and keeps everything else:

        * admissions refuse from HERE — invariant (i), no new work after the
          commit. ``prompt`` refuses; ``receive_peer_message`` SPOOLS, because
          a wake or a steer is a message somebody is waiting on rather than a
          turn this runtime is being asked to run now;
        * nothing in flight is touched — invariant (ii). The live turn, its
          subagents, its jobs and a parked gate run to completion, and the
          process leaves at the first instant the reaper finds the work done;
        * wakes that fire from now on are spooled for the successor rather than
          run against a build that is leaving — invariant (iv), see
          ``Session.retire_wakes_to_inbox``;
        * and a settled child's result is HELD durably for whoever turns next -
          charged to the same invariant (i), which the refusals above only
          appear to hold: a job delivery is harness-initiated and reached
          ``Session._deliver_job_results`` directly, so it opened a turn this
          runtime could only abort. See
          ``Session.retire_job_deliveries_to_transcript`` for the measured
          incident and the two spellings it was fixed as.

        Deliberately NOT ``note_cut_off``: no turn is being cut off. The turn
        running when this latches is expected to FINISH, and arming a cut-off
        for it would relabel a completed turn as an error — the note belongs to
        the DISPOSAL, and only for a turn the disposal is actually aborting
        (:meth:`_note_retirement_cut_off`).

        ``cause`` is the vocabulary token the refusal and the eventual cut-off
        note carry; ``detail`` is free text for the log. Returns whether the
        drain is latched — False only when this handle is already disposing, in
        which case the disposal owns the exit and a second one must not race it.
        """
        if getattr(self, "_disposing", False):
            return False
        self._draining = True
        self._retiring_cause = cause or "retiring"
        session = getattr(self, "_session", None)
        divert = getattr(session, "retire_wakes_to_inbox", None)
        if callable(divert):
            try:
                divert()
            except Exception:  # noqa: BLE001 — a failed divert must not block the drain
                logger.debug("could not divert wakes to the inbox", exc_info=True)
        # The SECOND harness-initiated arrival, beside the wake divert above and
        # for the same reason: the admission refusals this latch installs cover
        # ``prompt``/``receive_peer_message`` only, so a settled child's result
        # would otherwise open a turn on the runtime that is leaving -- the
        # measured incident (``Session.retire_job_deliveries_to_transcript``).
        divert = getattr(session, "retire_job_deliveries_to_transcript", None)
        if callable(divert):
            try:
                divert()
                # Only the hard stale-build drain uses this cause at this door.
                # A signal drain must not turn an intentional stop into a wake.
                if cause == "runtime-retired":
                    arm = getattr(session, "arm_held_job_result_handoff", None)
                    if callable(arm):
                        arm()
            except Exception:  # noqa: BLE001 — a failed divert must not block the drain
                logger.debug("could not divert job deliveries to the transcript", exc_info=True)
        return True

    def end_drain(self) -> bool:
        """Release the drain latch: the move this runtime committed to is NOT happening.

        THE UNDO OF :meth:`begin_drain`, and it exists for one caller —
        ``process._abandon_move``, the arm that gives up a build handover that could
        not reach idle. Without it the process would keep serving while refusing every
        admission for the rest of its life, which is the wedge the give-up arm exists
        to end rather than to create: a runtime that is serving again must be able to
        TAKE work again, or the session it kept serving is unreachable.

        ``False`` when no drain was latched, so a caller need not check first.

        WHAT IT UNDOES, and why BOTH halves: the job-delivery divert and the wake
        divert both come back with the latch, because the premise they were armed
        on is gone — ``begin_drain`` diverts them for a build whose files are about
        to be replaced, and a KEPT build is not being replaced. A runtime that
        serves again must deliver again: a settled child reaches it, and a fire
        that comes due after this release runs rather than spooling for a successor
        that is not coming (``Session.resume_wakes_from_inbox``; without the
        restore, every fire for the rest of the process's life landed in an inbox
        nobody drained until a successor booted — measured at ~14 h of fires on
        one desk session, invisible on every surface).

        WHAT IT DOES NOT UNDO, and the omission is still deliberate: the wakes
        already spooled during the drain stay in the inbox. Those rows are durable
        and ``process._keep_loaded_build`` drains that same spool back IN as part
        of the abandon, so the kept runtime receives them either way; the restore
        above is about every fire after this release. A one-shot's fire is NOT
        spooled but held in the scheduler, so ``resume_wakes_from_inbox`` also
        releases those holds to this runtime's own timer.

        AND THE RETRIED DEPARTURE RE-ARMS NOTHING, which is ordinary-exit
        behaviour rather than a gap (agent review round 1, finding 4): it exits
        through ``_drain_for``'s success arm, which commits via ``begin_retire``
        — a rung that never diverts wakes — so a fire in the window between
        this release and that exit is handled as it is around any ordinary idle
        exit: the pump persists the occurrence it advances, ``_deliver_wake``
        runs it, and a final fire's re-arm rides ``_hand_wakes_to_successor``
        at the exit. Spooling that window again would mean re-latching
        ``begin_drain``, which ``_abandon_move`` records against: a second
        retire re-runs ``retire_wakes_to_inbox``, and the fires the first drain
        swallowed are already RESERVED in the scheduler's owned view
        (``WakeScheduler.hold_pending``) — a second retire must not strand them.
        """
        if not getattr(self, "_draining", False):
            return False
        self._draining = False
        self._retiring_cause = ""
        self._retiring_detail = ""
        # ...and BOTH diverts come back with the latch, because the premise they
        # were armed on is gone: ``begin_drain`` diverts the job deliveries and
        # the wakes for a build whose files are about to be replaced, and a kept
        # build is not being replaced. A kept runtime is serving again, so a child
        # that settles for the rest of its life must reach it without someone
        # having to type something first — and so must a fire. The rows already
        # held need no undoing -- they are durable and ride the next drain either
        # way.
        session = getattr(self, "_session", None)
        resume = getattr(session, "resume_job_deliveries_to_turns", None)
        if callable(resume):
            try:
                resume()
            except Exception:  # noqa: BLE001 — a failed undo must not block the abandon
                logger.debug("could not release the job-delivery divert", exc_info=True)
        resume_wakes = getattr(session, "resume_wakes_from_inbox", None)
        if callable(resume_wakes):
            try:
                # ``False`` is an answer, not a failure: no drain spool was in
                # force (or another path owns the hook now), so there is nothing
                # to undo and nothing is touched.
                resume_wakes()
            except Exception:  # noqa: BLE001 — a failed undo must not block the abandon
                logger.debug(
                    "could not restore wake delivery after an abandoned drain", exc_info=True
                )
        return True

    def end_retire(self) -> bool:
        """Release the retire latch: a committed departure that is NOT happening.

        THE UNDO OF :meth:`begin_retire`, and it exists for exactly one caller —
        the queued move's runtime watcher (``network/move_queue.py``, design
        note §5.4). The sequence there is: latch (:meth:`begin_retire`), THEN
        claim the queue record's ``paused`` phase under its lock
        (``move_queue.claim_pause``) — because the claim is what makes a
        concurrent ``--cancel-queued`` either lose (the move is started and the
        cancel refuses) or win (the cancel lands first and the move must not
        happen). When the cancel wins that race, the runtime has latched a
        departure it must now abANDON: nothing else can stand it back up, and
        a latched runtime refuses every admission (``prompt``,
        ``receive_peer_message``) for the rest of its life, so "we committed and
        then found the record cancelled" would wedge a session nobody moved.

        REFUSES TO UNDO A DRAIN. ``_draining`` is :meth:`begin_drain`'s latch
        and belongs to the exit path (a signal drain, a refresh handover);
        clearing its cause would mislabel a departure the runtime is committed
        to and is still executing. ``False`` when the retire latch was never
        set, so a caller need not check first.

        WHAT IT DOES NOT UNDO, the same omission :meth:`end_drain` documents:
        deliveries already diverted to the transcript stay there (durable rows
        that ride the next turn either way); the resume hook below re-installs
        the live path for everything that settles after this returns.
        """
        if getattr(self, "_draining", False):
            return False
        if not getattr(self, "_exit_committed", False):
            return False
        self._retiring_cause = ""
        self._retiring_detail = ""
        self._exit_committed = False
        session = getattr(self, "_session", None)
        resume = getattr(session, "resume_job_deliveries_to_turns", None)
        if callable(resume):
            try:
                resume()
            except Exception:  # noqa: BLE001 — a failed undo must not block the abort
                logger.debug("could not release the job-delivery divert", exc_info=True)
        return True

    # -- the update window -------------------------------------------------
    #
    # The IDLE handover's admission window. ``begin_retire`` is a one-way door that
    # refuses every admission from the instant it takes the exit; the window is the
    # same move with the admissions QUEUED instead. It exists because the refusal
    # was the incident (see ``types.UPDATING``): an idle runtime is leaving
    # precisely because it has no work, so refusing the operator's message protected
    # nothing and cost them their text.
    #
    # THE ORDER IS THE CONTRACT: open the window (publish + heartbeat) BEFORE the
    # announce, exactly as ``process._begin_drain`` announces before it latches. A
    # window opened after the exit was committed would be a queue nobody drains.

    def request_checkpointed_move(
        self, pair: str, *, turn_id: str = "", boot_build: str = "", phase: str = "resume"
    ) -> bool:
        """Ask a BUSY runtime to move at its next committed pair. False: refused.

        The busy-turn sibling of :meth:`begin_update`: that window is opened only
        from the IDLE decision (``begin_retire``/``may_refresh`` fire on idle), so
        it cannot carry a turn that is mid-flight. This path deliberately does
        NOT sample idleness and does NOT cancel the worker — it opens the SAME
        admission window (new work spools via ``_spool_for_successor``) and
        latches a checkpoint request on the session, whose record lands at the
        next turn-pair commit.

        Returns False when the window cannot be opened (already open, empty pair)
        or the session cannot latch a request; a refusal leaves the runtime and
        its worker exactly as they were.
        """
        if not pair:
            return False
        latch = getattr(self._session, "request_checkpoint", None)
        if not callable(latch):
            return False
        if not latch(turn_id=turn_id, boot_build=boot_build, target_build=pair, phase=phase):
            return False
        # Open the admission window WITHOUT the idle gate. If the window cannot
        # open, the request we just latched must not be left half-promised.
        if not self.begin_update(pair, handler="checkpointed-move"):
            if self._updating == pair:
                return True  # already open for this pair: the request stands
            getattr(self._session, "cancel_checkpoint", lambda: None)()
            return False
        return True

    def ready_to_resume(self) -> str:
        """The checkpoint id a successor may resume from, or "" when there is none.

        Reports only a READABLE record in ``resume`` phase; an unreadable or
        deferred record yields "" (the refusal to claim continuation), and the
        successor is expected to report the move deferred rather than continue.
        """
        directory = self._session_directory()
        if directory is None:
            return ""
        try:
            from local_operator.service_handoff import resumable
            from local_operator.session.transcript import (
                CHECKPOINT_CUSTOM_TYPE,
                read_latest_custom,
            )

            record = read_latest_custom(directory, CHECKPOINT_CUSTOM_TYPE)
        except Exception:  # noqa: BLE001 — unreadable is not permission to continue
            return ""
        if not resumable(record):
            return ""
        return str(record.get("turn_id") or "") if record else ""

    def begin_update(self, pair: str, handler: str = "stale-build") -> bool:
        """Open the admission window for a move to ``pair``. False: not ours.

        Returns False when a live window is already open (the lock is held and
        beating), when ``pair`` is EMPTY, or when this pair has already spent its
        retry.

        ONE RETRY, THEN STOP, and the count lives here rather than in a caller
        flag (agent review round 1, NIT 1). The previous shape took
        ``retry_failed=True`` from "an explicit operator refresh" — a caller that
        did not exist — so a failed window was never retried by anything and the
        pair stayed refused until the process exited: the stale session the
        incident was about, made permanent. A second failure for the SAME pair is
        final instead, because a handover that fails the bound twice is failing
        for a reason a third attempt repeats.

        AN EMPTY PAIR IS REFUSED, not opened. ``""`` is the record's "no window"
        sentinel and the admission gate both, so a window holding it would be
        invisible on every surface AND would queue nothing — while the sender got
        a receipt for it (agent review round 1, NIT 2). Callers that cannot name
        the pair publish ``types.UPDATE_UNNAMED_PAIR`` instead.

        The marker is written here, synchronously, so the successor can report the
        move as applied even if this process dies between the announce and the
        exit. A failed write costs only that fact (see
        ``inbox.write_update_window``), never the window.

        NOTHING HERE AWAITS, and that is load-bearing: this runs inside the idle
        decision, and an await would let a turn open between the idle sample and
        the commit — the gap ``begin_retire`` exists to close.
        """
        if not pair:
            return False
        if self._updating:
            return False
        if pair == self._update_failed and pair == self._update_retried:
            return False
        if not self._update_lock.acquire(pair, handler):
            return False
        if pair == self._update_failed:
            # The ONE retry: recorded on the attempt rather than after a second
            # failure, so a retry that itself dies mid-handover still counts.
            self._update_retried = pair
        self._updating = pair
        directory = self._session_directory()
        if directory is not None:
            from local_operator.session.runtime.inbox import write_update_window

            write_update_window(directory, pair)
        server = getattr(self, "_server", None)
        note = getattr(server, "note_updating", None)
        if callable(note):
            note(pair)
        return True

    def heartbeat_update(self) -> None:
        """Prove the window is still making progress.

        Called from the refresh rung's own pump rather than from a task of this
        handle's own: the beat has to mean "this handover is alive", and only the
        code doing the handover can know that. A beat with no window is a no-op
        (``UpdateLock.heartbeat``), so a racing close cannot resurrect one.
        """
        self._update_lock.heartbeat()

    def end_update(self, *, keep_marker: bool = False) -> bool:
        """Close the window. ``True`` if one was open.

        THE MARKER'S DISPOSITION IS THE CALLER'S, because the three arms disagree
        about it and only the caller knows which one it is in (agent review round 2,
        R2-1). Clearing it says "a move was announced and did not happen" — the stop
        arm (a stop landed, this process is exiting, the next boot owes the operator
        the message, not an `updated` fact) and the abandon arm (the bound expired and
        the runtime KEPT the build it loaded). ``keep_marker=True`` says the opposite:
        the handover COMMITTED and this process is on its way out, so the successor is
        running the build on disk and owes the record the ``updated`` fact — deleting
        the marker there loses "the update was done", which is the operator's own
        requirement, in exactly the slow-exit case the incident measured at minutes.

        What is common to all three: the lock is released, the record's window field is
        cleared, and no admission is queued against a window that is over.
        """
        if not self._updating and not self._update_lock.held:
            return False
        self._updating = ""
        if not keep_marker:
            directory = self._session_directory()
            if directory is not None:
                from local_operator.session.runtime.inbox import clear_update_window

                clear_update_window(directory)
        server = getattr(self, "_server", None)
        note = getattr(server, "note_updating", None)
        if callable(note):
            note("")
        return self._update_lock.release()

    def note_applied_update(self, pair: str) -> None:
        """Remember that THIS process exists because an update applied.

        Called once at boot from the consumed handover marker. The record is written
        by ``RuntimeServer``, which does not exist yet at that point, so the fact
        waits here and is seeded onto the record when the server is built.
        """
        self._applied_update = pair or ""

    def note_update_failed(self, pair: str, bound: float = 0.0) -> None:
        """Remember that a window for ``pair`` ran out of bound.

        The record's half of the failure (``RuntimeServer.note_update_failed`` is
        the writer that publishes it); this half is what stops the automatic rung
        re-opening the same window on the next check.
        """
        self._update_failed = pair or ""

    @property
    def updating(self) -> str:
        """The pair an open window is moving to, or ``""``."""
        return self._updating

    @property
    def update_failed_pair(self) -> str:
        """The pair a failed window could not move to, or ``""``."""
        return self._update_failed

    @property
    def applied_update(self) -> str:
        """The pair this process's boot applied, or ``""``."""
        return self._applied_update

    def update_lock_remaining(self) -> float:
        """Seconds left before the open window is DEAD. ``0.0`` when none is open.

        THIS IS THE BOUND THE HOLDER APPLIES, not a convenience report (agent review
        round 1, MINOR 2, which measured the previous shape: ``asyncio.wait_for``
        applied a total-duration bound of its own, so neither this reading nor the
        heartbeat it is derived from decided anything and deleting the pump changed
        no test). ``_await_live_window`` polls it, so the window expires at
        ``UPDATE_LOCK_S`` after the last BEAT — which is what makes a blocked event
        loop the failure the bound holds, and a slow-but-beating handover not one.
        """
        return self._update_lock.remaining()

    def _session_directory(self) -> "Path | None":
        """This session's directory, or ``None`` for a handle that has no session.

        The same two-hop read ``_spool_for_successor`` makes (``transcript`` or the
        private ``_transcript``), factored out here because the marker's write, its
        clear and the spool all have to agree about WHICH directory they mean.
        """
        session = getattr(self, "_session", None)
        transcript = getattr(session, "transcript", None) or getattr(session, "_transcript", None)
        directory = getattr(transcript, "directory", None)
        return directory if isinstance(directory, Path) else None

    def _retiring_refusal(self) -> RuntimeRetiring:
        """The refusal an admission gets once this runtime has committed to leaving.

        A TYPED admission category (``session.errors``), not a bare
        ``RuntimeError``: the sentence is user-facing copy that must be rebuilt
        on the far side of the transport like every other refusal, and the
        client has to be able to BRANCH on it — the TUI's claim over the refused
        message (it was never delivered, so its painted row is withdrawn and the
        text handed back) hangs on recognising this exact case (design round 1,
        D1; UX round 1, U1).

        The wording lives with the category; this is only the accessor, so the
        text cannot be composed in two places. The import is FUNCTION-LOCAL for
        the reason this file imports ``session.errors`` that way everywhere
        else: the module is tiny, the call is rare, and a module-scope import
        here re-sorts the runtime-server import block around it.

        WHICH DEPARTURE IS READ OFF THE LATCHED CAUSE, AND THIS SIDE NAMES IT.
        ``prompt`` refuses for the whole of any drain and ``begin_drain`` latches
        from the SIGTERM arm too, so a signalled runtime reaching this accessor
        used to describe itself as switching to a newer build — a build that does
        not exist on disk under it and is not coming (design round 4, D10; agent
        review round 4, MAJOR-2). It is REACHED, measured on a real signalled
        runtime with the turn parked: a non-streaming prompt (``prompt_and_wait``
        — the shape a loop, a second viewer, a supervisor or a CLI caller uses)
        is refused within milliseconds of the signal, while the same runtime's
        record and ``/info`` row say "signalled; finishing its turn (cut if
        silent 2 min)". The
        interactive composer does not reach it mid-turn, because its text rides
        the running turn as a steer; a peer wake or steer is spooled for the
        successor for as long as the drain runs and reaches this refusal only
        once the exit is committed. ``_retiring_cause`` is the token
        ``begin_drain``/``begin_retire`` latched and ``_drain_for`` carries to
        the exit rung, so the departures stay distinguishable all the way to the
        last refusal.

        AND A DEPARTURE THIS SIDE CANNOT NAME IS SENT AS NO TOKEN RATHER THAN AS
        A BUILD. It was sent as a build by omission until round 5: the token was
        "SIGNAL or nothing", and "nothing" meant the build sentence on the far
        side, which is false for a signalled runtime from this branch's pre-key
        builds — they announce the signal drain with no phrase key either — and
        for the reaper's ``idle-exit`` latch, which owes no successor and checked
        no build (agent review round 5, MINOR-1; UX round 5, U14; design round 5,
        D11). Those runtimes cannot be taught to send a token, so the far side
        answers an unnamed departure from the phrase the frame published and with
        the sentence that names no departure when there is none. The field stays
        additive and closed either way: ``server`` emits ``error_trigger`` only
        when the token is truthy, and an older client drops the key.

        WHY THE BUILD CAUSE IS NOT NAMED HERE, though this side does know it. The
        ``runtime-retired`` latch is shared by the stale-build refresh and by
        ``/move`` (``server._retire_for``: ``"stale-build"`` with a successor, or
        ``"moved"`` with none), and the cause token is the same for both — the
        cause is what a restored session renders, so it cannot be split without
        changing that vocabulary. Naming it ``BUILD`` would therefore claim "the
        one it loaded is gone from disk" for a session that merely changed
        directory. The phrase is the carrier that CAN tell them apart for a
        drain, and for a build drain the frame publishes it; a move publishes
        none, and correctly gets the sentence that names no departure.
        """
        from local_operator.session.errors import RuntimeRetiring

        # ``SIGNAL_DRAIN_CAUSE`` is the token ``process._drain_for_signal``
        # commits its drain with — imported from the drain vocabulary rather
        # than spelled here, because a rename that missed this file would
        # silently restore the build sentence for a signalled runtime.
        #
        # THE BUILD ARM IS NAMED TOO, from the one fact that separates it from
        # the idle retirement sharing its cause: ``_draining`` without a
        # committed exit is the DRAIN, and every drain is raised by
        # ``process._begin_drain`` (the stale build / the vanished tree) or by
        # the signal handler, while ``begin_retire`` — the viewer-driven rotate,
        # the ``/move`` — commits its exit in the same synchronous step it sets
        # the cause. That term is what the old comment above said was missing
        # ("the cause is shared with ``/move``, so the phrase tells them apart"),
        # and it matters here for one reason: a build drain OWES a successor, and
        # the refusal's tail says so instead of telling the operator to do the
        # thing this very refusal just refused (memo §4.2 piece 3).
        if self._retiring_cause == SIGNAL_DRAIN_CAUSE:
            trigger = RuntimeRetiring.SIGNAL
        elif self._draining and not self._exit_committed:
            trigger = RuntimeRetiring.BUILD
        else:
            trigger = ""
        return RuntimeRetiring(trigger=trigger)

    async def _stage_refs_for_successor(
        self, blocks: Sequence["ImageContent"], documents: Sequence["DocumentContent"]
    ) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
        """``(image_refs, file_refs)`` for a row, or the refusal if one cannot be carried.

        Returns WITHOUT suspending when there is no image, for the ordering reason
        ``server.image_blocks_in_thread`` documents. Documents need no store write:
        ``server.document_blocks`` read each one out of the store moments ago.
        """
        file_refs = tuple(
            {"digest": block.digest, "name": block.filename, "path": block.path}
            for block in documents
        )
        if not blocks:
            return (), file_refs
        try:
            return await asyncio.to_thread(_stage_image_refs, blocks), file_refs
        except Exception:  # noqa: BLE001 — an uncarriable image is a refusal, not a crash
            logger.warning("could not stage an image for the successor", exc_info=True)
        raise self._retiring_refusal()

    async def _spool_for_successor(
        self,
        text: str,
        *,
        mode: str,
        wake: bool,
        sender: dict[str, Any],
        source: str = SOURCE_PEER,
        command_id: str = "",
        harness_injected: bool = False,
        inline_ui: bool = False,
        mesh_origin: Mapping[str, Any] | None = None,
        message_id: str = "",
        custom_type: str = "",
        bridge_meta: dict[str, Any] | None = None,
        image_refs: tuple[dict[str, Any], ...] = (),
        file_refs: tuple[dict[str, Any], ...] = (),
        input_mode: str = "",
        input_path: str = "",
        raise_reader: bool = True,
    ) -> str:
        """Spool one message for the successor runtime, and receipt it.

        The draining alternative to refusing. ``inbox.jsonl`` is drained by the
        successor at boot (``process._drain_inbox_into``) BEFORE its control
        socket listens, so a row written here lands ahead of anything a socket
        client could send — the ordering guarantee is the whole reason this
        vehicle works for a message that arrived at a dying process. It is
        also the one channel that survives the handover: a peer wake or a
        steer is someone asking THIS session to do something, and turning that
        into a refusal they must re-issue is a worse answer than a deferral
        they were told about.

        ``wake`` rides the ROW, because it is the sender's ask rather than the
        reader's choice: ``send --wake`` asked for a turn, and a successor that
        filed the text as a quiet note would keep the message and never do the
        work (review round 1, MINOR 3 — the field used to be written and then
        ignored, so every spooled wake could only be read). The receipt names
        which of the two shapes the sender bought, because that is the part
        they can act on: re-issuing a spooled wake is not necessary.

        ``mode`` is recorded and deliberately NOT honoured on delivery, which
        is the one thing a reader of this row has to know: both drain paths
        deliver ``mailbox`` (plus ``wake`` when the sender asked for one),
        because a boot has no live turn for a ``steer`` to join — mailbox-plus-
        wake is the only shape that can land at all. Keeping the sender's
        stated intent in the row is for whoever reads the spool later, not an
        instruction to the successor (review round 2, NIT 1).

        Falls back to the refusal when there is nowhere to spool to (no session
        directory, an unwritable inbox): the caller then gets the sentence that
        tells it to send again, which is the same contract every other admission
        gets once a runtime is leaving.

        ``source`` and ``command_id`` are the OWNER's-prompt halves and default
        to the peer shape, so the peer callers above are unchanged and a row a
        build older than these fields wrote still reads as a peer row. See
        ``inbox.SOURCE_USER`` for why the successor cannot guess: the two
        deliveries differ in provenance, not just in wording. The receipt
        follows the source, because the two senders are buying different things
        from the same vehicle — a peer's message is held for the next runtime, a
        user's own prompt is queued onto it, and only the second one is the same
        admission their composer was refused a moment ago.

        ``harness_injected`` is the OWNER row's structural provenance and rides
        the row for the same reason ``wake`` does: it is what the producer knew
        and the successor cannot re-derive. The prompt this vehicle carries may
        be harness chrome — the goal judge's continuation is the producer — and
        the successor replays it through the ordinary admission
        (``process._run_owner_prompt``), so a dropped stamp minted an UNSTAMPED
        user row there: invisible to the marker-only surfaces and painted as
        the operator's own words on the desktop (measured on a live session: 10
        such rows). Defaults False so every peer caller and every row an older
        build wrote reads exactly as before.

        ``image_refs``/``file_refs`` are the OWNER's attachments as store digests
        (``_stage_refs_for_successor``), dropped for any other source: a peer's row
        is the sender's to shape and must not name files in this store.
        """
        from local_operator.session.runtime.inbox import (
            SOURCE_USER,
            SPOOL_RECEIPT_NOTE,
            SPOOL_RECEIPT_PROMPT,
            SPOOL_RECEIPT_WAKE,
            InboxLine,
        )

        session = getattr(self, "_session", None)
        transcript = getattr(session, "transcript", None) or getattr(session, "_transcript", None)
        directory = getattr(transcript, "directory", None)
        if directory is None:
            raise self._retiring_refusal()
        from local_operator.paths import config_dir
        from local_operator.session.runtime.inbox import append_for_successor
        from local_operator.wakes.spooled import await_spool_write

        try:
            written = await await_spool_write(
                append_for_successor,
                config_dir(),
                Path(directory),
                InboxLine(
                    text=text,
                    sender=dict(sender),
                    mode=mode,
                    written_at=time.time(),
                    wake=wake,
                    source=source,
                    command_id=command_id,
                    harness_injected=harness_injected,
                    inline_ui=source == SOURCE_USER and inline_ui is True,
                    # OWNER rows only (M-2): a peer row is the sender's to shape,
                    # so it never carries a stamp, whatever a caller passed.
                    mesh_origin=(
                        dict(mesh_origin)
                        if mesh_origin is not None and source == SOURCE_USER
                        else None
                    ),
                    # The peer sender's identity, carried across the handover so
                    # the successor's delivery is idempotent against a row that
                    # was spooled twice (see ``inbox.InboxLine.message_id``).
                    # Empty on the owner-prompt paths, which own none.
                    message_id=message_id,
                    # The declared provenance kind, carried across the handover
                    # for the same reason ``message_id`` is: the successor
                    # cannot re-derive it, and a bridge wake replayed as a
                    # generic peer card would re-open exactly the §13.4 gap this
                    # carriage closes. Empty on the owner-prompt paths.
                    custom_type=custom_type,
                    # The internal bridge locator, carried across the handover
                    # for the same reason ``custom_type`` is: the successor
                    # cannot re-derive it (H5 F3). Omitted (empty) on the
                    # owner-prompt paths, whose rows stay byte-identical.
                    bridge_meta=bridge_meta or {},
                    image_refs=image_refs if source == SOURCE_USER else (),
                    file_refs=file_refs if source == SOURCE_USER else (),
                    input_mode=input_mode if source == SOURCE_USER else "",
                    input_path=input_path if source == SOURCE_USER else "",
                ),
                raise_reader=raise_reader,
            )
        except Exception:  # noqa: BLE001 — a broken spool is a refusal, not a crash
            logger.warning("could not spool a message for the successor", exc_info=True)
            written = False
        if not written:
            raise self._retiring_refusal()
        logger.info(
            "session runtime: spooled a %s for the successor",
            "prompt" if source == SOURCE_USER else "peer message",
        )
        if source == SOURCE_USER:
            return SPOOL_RECEIPT_PROMPT
        return SPOOL_RECEIPT_WAKE if wake else SPOOL_RECEIPT_NOTE

    async def queue_interrupted_work(self) -> None:
        """Leave the successor a turn that continues the one this runtime gave up.

        The ordinary successor spool, with the ordinary resume wording: the next
        runtime's boot drain runs it, the wake supervisor starts one if nobody is
        watching, and ``harness_injected`` keeps it from being painted as the user's
        own words. Nothing about the interrupted turn travels in the row, because the
        transcript already holds every step that finished.
        """
        from local_operator.session.bulk_resume import DEFAULT_RESUME_MESSAGE
        from local_operator.session.runtime.inbox import SOURCE_USER

        await self._spool_for_successor(
            DEFAULT_RESUME_MESSAGE,
            mode="mailbox",
            wake=True,
            sender=_owner_sender(True),
            source=SOURCE_USER,
            command_id=str(uuid.uuid4()),
            harness_injected=True,
        )

    async def _forget_spooled_owner_row(self, command_id: str) -> None:
        """Drop the spooled copy of an owner message that is now durable elsewhere.

        The undo of :meth:`_spool_for_successor` for the one caller that must not
        leave a copy behind: a steer this runtime went on to accept, whose row a
        successor would otherwise deliver a second time. Best-effort by contract —
        a removal lost to a crash is covered by the successor's own dedupe
        (``has_admitted_command``, see ``process._run_owner_prompt``), and this
        runs on an admission path where a bookkeeping failure must not turn an
        accepted message into an error.
        """
        directory = self._session_directory()
        if directory is None or not command_id:
            return
        from local_operator.session.runtime.inbox import remove_owner_row
        from local_operator.wakes.spooled import await_spool_write

        try:
            await await_spool_write(remove_owner_row, directory, command_id)
        except Exception:  # noqa: BLE001 — a stale spool row is deduped at replay
            logger.warning("could not drop the spooled copy of %s", command_id, exc_info=True)

    def may_refresh(self) -> str:
        """Why this runtime must NOT retire for a newer build right now, or
        ``""`` when it may.

        ONE predicate shared by the reaper's self-refresh branch
        (``process._should_refresh``) and the viewer-driven ``refresh_if_idle``
        op, so the two paths can never disagree about what "idle" means. Two
        terms, deliberately the first two of ``process._should_exit`` and NOT
        the third:

        * ``is_busy()`` False — the same authority the reaper uses, never the
          record's derived ``busy`` bit. Covers a live turn, a parked gate, a
          running goal loop, live subagents and background jobs.
        * no wake due inside the warm window — a wake about to fire would be
          paid twice (this runtime retires, the supervisor spawns a successor
          for the wake), and ``WARM_WINDOW_S`` exists to avoid exactly that.

        An attached viewer does NOT hold. That is the operator's rule and the
        point of the whole mechanism: the viewer re-engages a fresh runtime on
        its own when it reads ``retiring``, and holding for it is precisely
        what kept a five-hour-stale runtime resident (design §1.1). Pristine
        runtimes are not exempt either — a pristine stale runtime is the
        cheapest possible refresh.

        Returns the REASON rather than a bool because the viewer paints a
        notice off the ``kept: <reason>`` answer and the log line names it.
        """
        try:
            if self.is_busy():
                return "busy"
        except Exception:  # noqa: BLE001 — uncertainty keeps the runtime
            return "busy probe failed"
        # Term 2 is the SHARED helper, not a re-derivation: one place decides
        # what "inside the warm window" means, and it lives in
        # ``local_operator.buildwatch`` so that reaching it cannot fail here.
        # It used to be a function-local import of the runtime module, which is
        # answered from DISK whenever ``sys.modules`` has no entry — and the
        # runtime runs that module as ``__main__``, so at the one moment this
        # predicate matters most (the loaded tree has been replaced) the import
        # raised ``ImportError``; ``_idle_for_refresh`` reads a failing
        # predicate as "not idle", so a draining runtime could never reach its
        # exit (QA round 1, Q-1 — a session refused forever, holding the lease
        # so that no successor could boot). ``buildwatch`` is stdlib-only and
        # imported at module scope by both sides, so it is still importable
        # then.
        #
        # The consult is ALSO under the policy this file applies to the busy
        # probe above: a predicate that cannot be evaluated must not pin the
        # runtime. Failing open ("no wake") is the same answer
        # ``wake_within_window`` gives its own accessor, and it is what makes
        # this class of failure a degraded-but-alive runtime instead of a
        # wedged one.
        try:
            if _wake_within_window(self) and not getattr(self, "_draining", False):
                # A committed departure is not residency. An idle signalled
                # runtime must leave at its boundary, not wait out the 120 s
                # progress bound merely because a recurring wake is due soon;
                # the successor owns that delivery (#3028 node control (c)).
                # Read through getattr like the file's other latch reads: a
                # direct attribute read raised on a handle without the latch,
                # and the fail-open except below turned that into "no wake",
                # silently disabling the warm-window term (#3028 CI shard 2).
                return "wake due within the warm window"
            # NO MONITOR LEG HERE, deliberately (unlike `process._should_exit`).
            # This predicate gates every PLANNED retirement — `begin_retire`
            # asks it for a refresh and for a queued cross-device move — and a
            # monitor at any common cadence is always due within its 900 s
            # window, so a monitor term here refused those retirements forever
            # (the move-queue e2e stuck at `finishing`). A retirement is a
            # handover, not a loss: the successor (or, with no viewer, the wake
            # supervisor's monitors pass) resumes the watch from its counters.
        except Exception:  # noqa: BLE001 — uncertainty must not pin the runtime
            logger.debug("warm-window probe failed; treating as no wake", exc_info=True)
        return ""

    def next_wake_due_at(self, *, strict: bool = False) -> int | None:
        """Epoch-ms of the earliest armed wake, or ``None`` when none is set.

        The reaper's WARMTH signal (design §6.1 term 2): a runtime whose own
        ``WakeScheduler`` will fire within ``WARM_WINDOW_S`` stays resident
        rather than exiting and paying a cold start for a wake seconds away.
        Read from the live scheduler, not the wake index — the index is a
        derived file for processes that have no session; this process has
        the truth in memory. A disposed scheduler reports no wakes so the
        reaper never waits on a schedule that can no longer fire.

        RUNNABLE ROWS ONLY. A held handle (``WakeScheduler.held_schedules``) is
        owned by this runtime but fired by its SUCCESSOR, so counting its
        already-due instant here would pin the runtime warm for a delivery this
        process will never make — the reaper would never reclaim the very runtime
        that is trying to leave. ``armed_schedules`` is the runnable half of the
        owned view; a scheduler that predates the split (or a reduced host) has
        no such property, in which case its ``schedules`` IS its runnable set and
        reading it is the correct fallback.
        """
        scheduler = getattr(self._session, "wake_scheduler", None)
        if scheduler is None or getattr(scheduler, "disposed", False):
            return None
        try:
            armed = getattr(scheduler, "armed_schedules", None)
            schedules = armed if armed is not None else scheduler.schedules
        except Exception:  # noqa: BLE001 — uncertainty must not pin the runtime
            if strict:  # An optional early exit needs proof, not a fallback.
                raise
            return None
        due = [s.next_due_at for s in schedules if isinstance(s.next_due_at, int)]
        # A parked wake is a fired occurrence the pump already retired from the
        # scheduler: without this leg the warmth signal reads None and the
        # runtime can exit under a reminder the operator is still owed. Its
        # earliest delivery is the parked batch's quiet-window end, capped at
        # first_park + D — the same target the deadline task sleeps to.
        parked = getattr(self._session, "_parked_wakes", None)
        if parked:
            import time as _time

            from local_operator.session import session as _session_mod

            first_park = getattr(self._session, "_parked_wakes_first_park", None) or _time.time()
            last_end = getattr(self._session, "_last_operator_turn_end", None)
            quiet_target = (
                first_park if last_end is None else last_end + _session_mod.WAKE_OPERATOR_QUIET_S
            )
            cap_target = first_park + _session_mod.WAKE_PARK_CAP_S
            due.append(int(min(quiet_target, cap_target) * 1000))
        return min(due) if due else None

    def next_monitor_due_at(self, *, strict: bool = False) -> int | None:
        """Epoch-ms of the earliest due monitor, or ``None`` when none can fire.

        The pristine probe's monitor leg (§10.5): a session whose scheduler
        still holds a monitor that can check is not pristine. Read from the
        live scheduler — the index row is the probe's OTHER leg, so a cold
        resume's durable row is consulted where this one reports nothing. A
        disposed scheduler reports none; uncertainty follows the wake
        accessor's direction (``None``) because the probe trusts the index
        for the durable half and a raise here would be a second policy.
        """
        scheduler = getattr(self._session, "monitor_scheduler", None)
        if scheduler is None or getattr(scheduler, "disposed", False):
            return None
        try:
            return scheduler.next_monitor_due_at()
        except Exception:  # noqa: BLE001 — see next_wake_due_at
            if strict:
                raise
            return None

    def request_stop(self) -> None:
        """The graceful rung of the kill switch (``control.stop_session``).

        Runs the SAME clean-exit ordering the SIGTERM path in
        ``process.amain`` runs: deny parked gates, then let the process's
        own stop event fire so ``amain`` disposes the session (aborting any
        in-flight turn, flushing the transcript, RELEASING the sole-writer
        lease), closes the runtime (unpublishing the record) and exits.
        One implementation of the ordering, two triggers (this op and a
        signal), is the point: a stop that arrived over the socket must not
        leave different state than one that arrived as SIGTERM.

        It does NOT merely dispose and wait for the reaper: the reaper's
        drain is a residency policy (``LOP_SESSION_GRACE_S`` can be minutes),
        not an exit path, and measured against a 600 s grace the socket rung
        "succeeded" only when the caller's timeout expired and SIGTERM did
        the work. The hook the process installs (``on_stop_requested``) IS
        the exit; without one — a host that hasn't wired it, e.g. a test —
        the fallback disposes in place so the session still ends.

        Sync and non-raising by contract (see SessionHandle): called on the
        runtime loop from the ``stop`` dispatch, which acks right after.

        DELIBERATE STOP vs PLANNED RETIREMENT, told apart HERE because both
        reach this one rung. A retirement is driven by the runtime itself and
        has already latched the handle (``begin_retire``) before calling this;
        an un-latched call is therefore the user's own ``/stop`` or
        ``lop stop``, and it must be recorded as such or the taxonomy (which
        now requires positive evidence for ``interrupted``) would have to guess.
        """
        self._note_deliberate_stop()
        note_session_stop = getattr(self._session, "note_session_stop", None)
        if not self._exit_committed and callable(note_session_stop):
            note_session_stop()
        self._goal_stopping = True
        self._goal_continuations_open = False
        self._deny_pending_gates()
        trigger = self.on_stop_requested
        if trigger is not None:
            try:
                trigger()
            except Exception:  # noqa: BLE001 — a stop that faults is still a stop
                logger.warning("session runtime: stop trigger failed", exc_info=True)
            return

        async def _dispose_in_place() -> None:
            try:
                await self.dispose()
            except Exception:  # noqa: BLE001
                logger.warning("session runtime: stop-path dispose failed", exc_info=True)

        self._loop.create_task(_dispose_in_place())

    def _note_deliberate_stop(self) -> None:
        """Record that the USER ended this turn, before anything tears it down.

        ONE place for the three deliberate rungs of this handle (``stop``,
        ``abort``, ``cancel``), because the verdict has to be written while the
        act is still knowable: ``Session.dispose()`` notes ``disposed``
        unconditionally, and an un-noted dispose therefore publishes the user's
        own cancel as ``kind=error`` / ``cause=disposed`` (review round 1,
        BLOCKER-1). ``abort`` is the phone's stop button and ``cancel`` its
        supervised sibling; both are a person or a supervisor saying "stop",
        and each was one teardown away from being reported as a failure.

        Refused while the EXIT is committed, matching ``request_stop``: the
        runtime is already ending that turn for its own reason (a build flip)
        and the cut-off verdict for it belongs to the retire path, which
        recorded it when it latched. A runtime that is merely DRAINING is not
        that case and must not suppress this: the drain waits for the live turn
        to finish, which can be minutes, and a user's ``/stop`` arriving in that
        window ends the turn by their own hand — labelling it a retirement would
        report the operator's own cancel as housekeeping. Non-raising by
        contract — it runs inside a stop, and a stop must not fail because a host
        session has no say in its own taxonomy.
        """
        if self._exit_committed:
            return
        note = getattr(self._session, "note_deliberate_stop", None)
        if callable(note):
            note()

    def refuse_gates_for_exit(self) -> int:
        """Deny every parked gate and refuse new ones: a signal committed this runtime to leave.

        WHY (agent review round 1 on #3028, M1; QA Q5). The signal drain
        (``process._drain_for_signal``) waits for the turn to end, cutting it
        only after ``SIGNAL_DRAIN_S`` with NO progress. A call parked on an
        approval counts as a step executing (its tool batch is open), so that
        bound never fired: a SIGTERMed runtime parked on an approval nobody
        could answer stayed up until the gate's own day-long timeout, while its
        record promised "cut if silent 2 min" — and systemd's 90 s SIGKILL was
        the only thing that ended it. A signal means this process is ending; no
        answer can arrive in time to be acted on, so the drain answers the
        gate now with the same deny the socket stop (``request_stop``) and a
        timeout give, and the turn reaches its boundary and exits.

        Gates opened AFTER this answer immediately too, without parking: the
        model's next step after a denial is often another gated call, and a
        fresh card would hold the drain open exactly as the first one did.
        One-way except for :meth:`reopen_gates_after_yield` — it is only called
        on an exit that has already been committed to. Returns how many parked gates were
        settled, for the log.
        """
        self._gates_closed_for_exit = True
        denied = self._deny_pending_gates()
        if self._active_gate_items and not self._loop.is_closed():
            # Schedule dismissal for any runtime-minted gate rows whose wait
            # may not unwind before exit; ``dispose`` awaits completion.
            self._loop.call_soon_threadsafe(self._schedule_exit_gate_clear)
        return denied

    def reopen_gates_after_yield(self) -> None:
        """Let gates park again: an unattended signal drain admitted the owner's prompt.

        ``process._yield_signal_drain_to_owner`` lifts the admission latch so an
        operator's prompt runs here instead of waiting behind a subagent for a
        successor. That operator is present and can answer a card, so the reason
        :meth:`refuse_gates_for_exit` gives (nobody can answer before the exit)
        no longer holds; left closed, every approval in their turn was silently
        denied and every ask read as "escaped" (agent review round 1 on #4355,
        R1). A card parked afterwards reads as a step in flight, which the
        signal bound spares rather than reaps — acceptable with the operator at
        the composer. Settled gates stay settled; this only affects new ones.
        """
        self._gates_closed_for_exit = False

    def _deny_pending_gates(self) -> int:
        """Refuse every parked approval/ask so teardown cannot hang on them.

        The clean-exit ordering mirror of OperatorApp.on_unmount (deny gates
        BEFORE dispose): dispose awaits teardown, and a turn parked on an
        unanswered card would never reach it. Resolving False/None here is
        the same answer a timeout would eventually deliver, minus the wait.

        Returns how many cards it settled, because that is a fact the abort
        receipt has to be able to report: a stop whose ONLY effect was clearing
        a card that outlived its turn would otherwise look like a stop that did
        nothing, and the honesty rule this receipt lives under cuts both ways.
        Callers that ignore the count (``request_stop``) are unaffected.
        """
        denied = 0
        for request_id, future in list(self._pending_futures.items()):
            if not future.done():
                # None answers an ask ("user escaped"); False would be wrong
                # there, and None is meaningless to an approval future typed
                # bool — so resolve by the gate the future serves. Both are
                # the deny answer their timeout would deliver.
                value = None if request_id in self._pending_question_ids else False
                self._loop.call_soon_threadsafe(_resolve_gate_future, future, value)
                denied += 1
        self._pending_futures.clear()
        return denied

    #: How long a settled gate id is remembered, and how many at most. The retry
    #: window is one control request (`DESKTOP_CONTROL_ATTACH_S` plus one ack
    #: envelope), so a few minutes is far longer than any repeat can arrive; the
    #: cap is what keeps the map bounded on a long session with many prompts.
    _SETTLED_FUTURE_TTL_S = 300.0
    _SETTLED_FUTURE_MAX = 64

    def _record_settled_future(self, request_id: str, value: Any) -> None:
        """Remember that ``request_id`` settled, with the value it settled to.

        Called only from the loop-thread ``settle`` closure below, so it needs no
        lock of its own (the same ordering ``_pending_futures`` relies on).
        """
        now = time.monotonic()
        settled = self._settled_futures
        settled[request_id] = (now, value)
        for key in [k for k, (at, _) in settled.items() if now - at > self._SETTLED_FUTURE_TTL_S]:
            settled.pop(key, None)
        while len(settled) > self._SETTLED_FUTURE_MAX:
            settled.pop(min(settled, key=lambda k: settled[k][0]), None)

    async def _resolve_pending(
        self,
        request_id: str,
        value: Any,
        *,
        kind: Literal["approval", "ask"],
        explicit: bool = False,
    ) -> None:
        """Atomically reserve and settle one gate of the named kind on its owning loop."""
        # THE GATE PATH NEEDS THE REFUSAL TOO (review round 2, UX U8). This is the
        # one body on the decorator half of the seam that touches the loop
        # directly — ``call_soon_threadsafe`` below — so on a closed session loop
        # it raised ``RuntimeError: Event loop is closed`` and the client was handed
        # the asyncio internal, in the middle of a person tapping Approve. The
        # guard turns that into the named refusal the dispatcher already renders.
        self._check_loop_thread()
        import concurrent.futures

        receipt: concurrent.futures.Future[None] = concurrent.futures.Future()

        def settle() -> None:
            # Ask replies and approvals use different authority. A question
            # answer must not resolve an approval future, even with a valid id.
            if request_id in self._pending_futures and (
                (request_id in self._pending_question_ids) != (kind == "ask")
            ):
                receipt.set_exception(ValueError("that prompt needs a different kind of answer"))
                return
            future = self._pending_futures.pop(request_id, None)
            if future is None or future.done():
                settled = self._settled_futures.get(request_id)
                if settled is not None and settled[1] == value:
                    # A REPEAT OF AN ANSWER THAT LANDED, WITH THE SAME VALUE. The
                    # desktop answer path re-issues once under the same id after a
                    # lost acknowledgement (`session/attached.py::answer_gate`);
                    # without this the owner answered "no longer waiting" to the
                    # press it had already honoured. Success is the truthful report.
                    #
                    # THE VALUE MUST MATCH, and that is what keeps the
                    # single-winner rule intact: a second front end answering the
                    # SAME id with a DIFFERENT decision is still refused
                    # (`test_concurrent_gate_answers_have_one_authoritative_winner`),
                    # because reporting a choice the owner did not make would be a
                    # worse lie than the refusal this change exists to fix.
                    receipt.set_result(None)
                    return
                receipt.set_exception(ValueError("that prompt is no longer waiting"))
                return
            if explicit and kind == "approval" and value is False:
                # Record BEFORE set_result: the waiter can wake on the very
                # next loop tick before approval_answer resumes.
                denials = getattr(self, "_explicit_gate_denials", None)
                if denials is not None:
                    denials[request_id] = time.monotonic()
                    while len(denials) > self._SETTLED_FUTURE_MAX:
                        denials.pop(next(iter(denials)), None)
            try:
                future.set_result(value)
            except (InvalidStateError, TypeError):
                receipt.set_exception(ValueError("that prompt is no longer waiting"))
                return
            self._record_settled_future(request_id, value)
            receipt.set_result(None)

        if self._cloud_requests is not None and asyncio.get_running_loop() is self._loop:
            # No event-loop hop between the final Cloud revision check and
            # winning this exact future. A simultaneous local Stop still wins
            # if it already removed that future.
            settle()
            receipt.result()
            return
        self._loop.call_soon_threadsafe(settle)
        await asyncio.wrap_future(receipt)

    # -- profile proposal cross-surface reconcile -------------------------------

    def _proposal_root(self) -> Path | None:
        session = getattr(self, "_session", None)
        if session is None:
            return None
        cfg = getattr(session, "_config_dir", None)
        if cfg:
            return Path(cfg)
        reg = getattr(session, "agent_registry", None) or getattr(session, "team_registry", None)
        return Path(reg.config_dir) if reg is not None else None

    def _bound_proposal_gates(self) -> list[tuple[str, tuple[str, ...]]]:
        """(request_id, bound proposal ids) for live parked approval gates."""
        projection = getattr(self, "_projection", None)
        pending_fn = getattr(projection, "pending_requests", None) if projection else None
        if callable(pending_fn):
            reqs = tuple(cast(Any, pending_fn()))
        else:
            fold = getattr(self, "_fold", None)
            fold_fn = getattr(fold, "pending_requests", None)
            if callable(fold_fn):
                reqs = tuple(cast(Any, fold_fn()))
            else:
                front = getattr(projection, "pending", None) if projection else None
                reqs = (front,) if front is not None else ()
        futures = getattr(self, "_pending_futures", {})
        questions = getattr(self, "_pending_question_ids", {})
        out: list[tuple[str, tuple[str, ...]]] = []
        for req in reqs:
            request_id = str(getattr(req, "request_id", "") or "")
            if (
                getattr(req, "kind", None) != "approval"
                or not request_id
                or request_id not in futures
                or request_id in questions
            ):
                continue
            ids = tuple(getattr(req, "profile_proposal_ids", None) or ())
            if not ids and getattr(req, "title", "") == ACCOUNT_PROFILE_GATE:
                # Fallback for gates lacking the structured field: pure id
                # extraction from proposal card text AFTER a decision only —
                # never grants authority and never matches direct-save "Save ..."
                # cards (whose body could mention an unrelated pp_ id).
                detail = str(getattr(req, "detail", "") or "")
                notice = str(getattr(req, "bridge_notice", "") or "")
                if notice and detail.startswith(notice):
                    detail = detail[len(notice) :].lstrip("\n")
                first_line = detail.split("\n", 1)[0]
                if first_line.startswith("Apply proposal pp_") or (
                    first_line.startswith("Apply ") and " proposals (" in first_line
                ):
                    ids = tuple(dict.fromkeys(_PROPOSAL_ID_PATTERN.findall(detail)))
            if ids:
                out.append((request_id, ids))
        return out

    def _proposal_open_asks(self) -> list[tuple[str, tuple[str, ...]]]:
        """(ask_id, mentioned proposal ids) for OPEN queued asks mentioning pp_ ids."""
        session = getattr(self, "_session", None)
        if session is None:
            return []
        factory = getattr(session, "ask_queue", None)
        if not callable(factory):
            return []
        try:
            queue: Any = factory()
        except Exception:  # noqa: BLE001
            return []
        if queue is None or not callable(getattr(queue, "open_records", None)):
            return []
        seen_done = getattr(self, "_reconciled_proposal_asks", {})
        out: list[tuple[str, tuple[str, ...]]] = []
        try:
            records = queue.open_records()
        except Exception:  # noqa: BLE001
            return []
        for record in records:
            ask_id = str(record.get("ask_id") or "")
            if not ask_id or ask_id in seen_done:
                continue
            if record.get("status") != "open":
                continue
            questions = record.get("questions") or []
            if not isinstance(questions, list) or not questions:
                continue
            union_ids: list[str] = []
            all_questions_proposal = True
            for question in questions:
                if not isinstance(question, dict):
                    all_questions_proposal = False
                    break
                try:
                    q_blob = json.dumps(question, ensure_ascii=False)
                except (TypeError, ValueError):
                    q_blob = str(question)
                q_ids = _PROPOSAL_ID_PATTERN.findall(q_blob)
                if not q_ids:
                    # A non-proposal question (e.g. an unrelated DNS decision)
                    # keeps the WHOLE ask open (MAJOR-3).
                    all_questions_proposal = False
                    break
                union_ids.extend(q_ids)
            if not all_questions_proposal or not union_ids:
                continue
            out.append((ask_id, tuple(dict.fromkeys(union_ids))))
        return out

    def _origin_proposals_cached(self, root: Path) -> dict[str, dict[str, Any]]:
        """Origin records cached by proposals-dir mtime (one stat per check)."""
        mtime = _proposals_dir_mtime_ns(root)
        cache = getattr(self, "_origin_records_cache", None)
        if cache is not None and cache[0] == mtime:
            return cache[1]
        session = getattr(self, "_session", None)
        sid = str(getattr(session, "_session_id", "") or "")
        rows = _scan_origin_proposals(root, sid)
        self._origin_records_cache = (mtime, rows)
        return rows

    def _origin_notice_candidates(
        self, rows: dict[str, dict[str, Any]]
    ) -> dict[str, tuple[dict[str, Any], tuple[str, str, float]]]:
        """Origin proposals decided externally needing a notice (not yet delivered).

        Excludes this session's own tool actors (already reported in tool results),
        gate-answered ids (reported by that gate's tool call), and decisions seen
        before this handle started watching unless observed pending here.
        """
        from local_operator import profile_proposals as P

        out: dict[str, tuple[dict[str, Any], tuple[str, str, float]]] = {}
        session = getattr(self, "_session", None)
        sid = str(getattr(session, "_session_id", "") or "")
        own_actors = {f"conversation:{sid}", f"agent:{sid}"}
        seen_keys = getattr(self, "_proposal_notice_seen", {}) or {}
        gate_answered = getattr(self, "_gate_answered_proposal_ids", {}) or {}
        observed_pending = getattr(self, "_origin_observed_pending", {}) or {}
        window_start = float(getattr(self, "_proposal_decision_window_start", 0.0) or 0.0)
        for pid, rec in rows.items():
            state = rec.get("state")
            if state not in {P.STATE_ACCEPTED, P.STATE_REJECTED}:
                continue
            if str(rec.get("decided_by") or "") in own_actors:
                continue
            if pid in gate_answered:
                continue
            raw_at = rec.get("decided_at")
            decided_at = float(raw_at) if isinstance(raw_at, (int, float)) else 0.0
            key = (pid, str(state), decided_at)
            if key in seen_keys:
                continue
            if pid not in observed_pending and decided_at < window_start:
                continue
            out[pid] = (rec, key)
        return out

    def _proposal_reconcile_has_targets(self) -> bool:
        if self._bound_proposal_gates():
            return True
        if self._proposal_open_asks():
            return True
        # Also watch this session's own filed proposals so an Agents decision
        # with no gate/ask still wakes and acks. Self-terminates the moment none
        # are pending AND no undelivered notices remain (zero background timer).
        root = self._proposal_root()
        if root is None:
            return False
        from local_operator import profile_proposals as P

        rows = self._origin_proposals_cached(root)
        observed = getattr(self, "_origin_observed_pending", None)
        if observed is None:
            observed = self._origin_observed_pending = {}
        pending_found = False
        for pid, rec in rows.items():
            if rec.get("state") == P.STATE_PENDING:
                pending_found = True
                observed[pid] = None
        while len(observed) > 512:
            observed.pop(next(iter(observed)))
        if pending_found:
            return True
        return bool(self._origin_notice_candidates(rows))

    def _cancel_proposal_reconcile_task(self) -> None:
        def _cancel() -> None:
            task = getattr(self, "_proposal_reconcile_task", None)
            if task is not None and not task.done():
                task.cancel()
            self._proposal_reconcile_task = None

        loop = getattr(self, "_loop", None)
        if loop is None or loop.is_closed():
            task = getattr(self, "_proposal_reconcile_task", None)
            self._proposal_reconcile_task = None
            return
        try:
            if asyncio.get_running_loop() is loop:
                _cancel()
            else:
                loop.call_soon_threadsafe(_cancel)
        except RuntimeError:
            task = getattr(self, "_proposal_reconcile_task", None)
            if task is not None:
                task.cancel()

    def _request_profile_reconcile_schedule(self, *, immediate: bool = True) -> None:
        """Thread-safe non-blocking schedule of proposal reconcile on session loop."""
        session = getattr(self, "_session", None)
        loop = getattr(self, "_loop", None)
        if (
            session is None
            or getattr(self, "_disposing", False)
            or getattr(session, "_disposed", False)
            or loop is None
            or loop.is_closed()
        ):
            return

        def _arm() -> None:
            if loop.is_closed():
                return
            self._proposal_reconcile_forced = (
                bool(getattr(self, "_proposal_reconcile_forced", False)) or immediate
            )
            wake = getattr(self, "_proposal_reconcile_wake", None)
            if wake is None:
                wake = self._proposal_reconcile_wake = asyncio.Event()
            if immediate:
                wake.set()
            task = getattr(self, "_proposal_reconcile_task", None)
            if task is None or task.done():
                # ZERO task exists when nothing proposal-bound is open: never
                # even spawn a create-then-immediately-exit task on ask changes.
                if not self._proposal_reconcile_has_targets():
                    return
                self._proposal_reconcile_task = loop.create_task(
                    self._proposal_reconcile_loop(),
                    name=f"profile-proposal-reconcile-{id(self):x}",
                )
            elif immediate:
                wake.set()

        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            _arm()
        else:
            try:
                loop.call_soon_threadsafe(_arm)
            except RuntimeError:
                pass

    async def _proposal_reconcile_loop(self) -> None:
        """Run while proposal-bound gates/asks exist; self-terminate at zero targets.

        One ``os.stat`` on ``proposals_dir`` per ~1.2 s tick when active and NO
        timer, wake handle or background task when nothing proposal-bound is open.
        """
        from local_operator.session import open_io

        try:
            while True:
                session = getattr(self, "_session", None)
                if (
                    session is None
                    or getattr(self, "_disposing", False)
                    or getattr(session, "_disposed", False)
                ):
                    return
                if not self._proposal_reconcile_has_targets():
                    return
                wake = getattr(self, "_proposal_reconcile_wake", None)
                if wake is None:
                    wake = self._proposal_reconcile_wake = asyncio.Event()
                # Clear BEFORE the pass so a write/park landing DURING reconcile
                # leaves ``wake`` set and wakes us immediately after it.
                wake.clear()
                root = self._proposal_root()
                fp = (
                    await open_io.offload(_proposals_dir_mtime_ns, root)
                    if root is not None
                    else None
                )
                forced = bool(getattr(self, "_proposal_reconcile_forced", False))
                last_fp = getattr(self, "_proposal_reconcile_last_fp", None)
                if root is not None and (forced or last_fp is None or fp != last_fp):
                    self._proposal_reconcile_forced = False
                    if fp is not None:
                        self._proposal_reconcile_last_fp = fp
                    try:
                        await self.reconcile_profile_proposals()
                    except asyncio.CancelledError:
                        raise
                    except Exception:  # noqa: BLE001
                        logger.debug("profile proposal reconcile failed", exc_info=True)
                if not self._proposal_reconcile_has_targets():
                    return
                try:
                    await asyncio.wait_for(wake.wait(), timeout=_PROFILE_RECONCILE_INTERVAL_S)
                except asyncio.TimeoutError:
                    pass
        except asyncio.CancelledError:
            raise
        finally:
            if self._proposal_reconcile_task is asyncio.current_task():
                self._proposal_reconcile_task = None

    @_on_session_loop
    async def reconcile_profile_proposals(self) -> dict[str, int]:
        """Settle decided proposal gates/asks and deliver ONE consolidated notice.

        Reads ONLY cheap raw stored proposal JSON (never ``_fold``/``_snapshot``):
        - a parked proposal approval gate settles ONLY when EVERY bound id has a
          non-pending stored state -> ``True`` iff all ``accepted`` else ``False``
          (never recorded as an explicit human denial). Those ids are reported by
          the gate's own tool result and suppressed from the extra notice;
        - an open queued ask closes via ``withdraw`` ONLY when EVERY question in
          it mentions at least one ``pp_`` id AND every ``pp_`` id mentioned
          anywhere in the ask is non-pending. Mixed-topic asks (or asks with no
          ``pp_`` ids) stay open untouched;
        - proposals filed by THIS session decided externally (e.g. in Agents with
          no parked gate and no open ask, the recommended review flow) get ONE
          consolidated non-consent ``profile_proposal_result`` notice per pass,
          deduped across ids already covered by a gate/ask or prior notice and
          across reconcile cycles.
        """
        lock = getattr(self, "_profile_reconcile_lock", None)
        if lock is None:
            lock = self._profile_reconcile_lock = asyncio.Lock()
        async with lock:
            return await self._reconcile_profile_proposals_locked()

    async def _reconcile_profile_proposals_locked(self) -> dict[str, int]:
        """One serialized pass; callers hold ``_profile_reconcile_lock``."""
        from local_operator import profile_proposals as P
        from local_operator.session import open_io

        settled = {"gates": 0, "asks": 0}
        root = self._proposal_root()
        session = getattr(self, "_session", None)
        if root is None or session is None or getattr(session, "_disposed", False):
            return settled
        gate_entries = self._bound_proposal_gates()
        ask_entries = self._proposal_open_asks()
        origin_rows = await open_io.offload(self._origin_proposals_cached, root)
        all_ids = list(
            dict.fromkeys(
                [pid for _, ids in gate_entries for pid in ids]
                + [pid for _, ids in ask_entries for pid in ids]
            )
        )
        try:
            records = (
                await open_io.offload(_load_stored_proposal_records, root, all_ids)
                if all_ids
                else {}
            )
        except Exception:  # noqa: BLE001
            records = {}

        def _all_decided(ids: tuple[str, ...]) -> bool:
            for pid in ids:
                record = records.get(pid)
                if record is None or record.get("state") == P.STATE_PENDING:
                    return False
            return True

        seen_keys = getattr(self, "_proposal_notice_seen", None)
        if seen_keys is None:
            seen_keys = self._proposal_notice_seen = {}
        gate_answered = getattr(self, "_gate_answered_proposal_ids", None) or {}

        def _key(pid: str, rec: dict[str, Any]) -> tuple[str, str, float]:
            raw_at = rec.get("decided_at")
            at = float(raw_at) if isinstance(raw_at, (int, float)) else 0.0
            return (pid, str(rec.get("state") or ""), at)

        def _mark_seen(keys: Any) -> None:
            for key in keys:
                seen_keys[key] = None
            while len(seen_keys) > 1024:
                seen_keys.pop(next(iter(seen_keys)))

        covered_by_gate: set[str] = set()
        for request_id, ids in gate_entries:
            if not _all_decided(ids):
                continue
            decided: list[dict[str, Any]] = []
            for pid in ids:
                rec_item = records.get(pid)
                if rec_item is not None:
                    decided.append(rec_item)
            if len(decided) != len(ids):
                continue
            value = all(r["state"] == P.STATE_ACCEPTED for r in decided)
            try:
                # Ordinary resolution: NEVER marked explicit human denial.
                await self._resolve_pending(request_id, value, kind="approval")
                settled["gates"] += 1
            except (ValueError, RuntimeError):
                # A human click or timeout won the race (single-winner rule).
                continue
            covered_by_gate.update(ids)
            _mark_seen(_key(pid, rec) for pid, rec in zip(ids, decided, strict=True))

        # Notice map is pid -> (record, decision key); union across closed asks
        # and origin-session decisions dedupes naturally per proposal id.
        pending_notice: dict[str, tuple[dict[str, Any], tuple[str, str, float]]] = {}
        for ask_id, ids in ask_entries:
            if not _all_decided(ids):
                continue
            seen = getattr(self, "_reconciled_proposal_asks", None)
            if seen is None:
                seen = self._reconciled_proposal_asks = {}
            seen[ask_id] = None
            while len(seen) > 512:
                seen.pop(next(iter(seen)))
            withdraw = getattr(session, "withdraw_ask", None)
            closed = False
            if callable(withdraw):
                try:
                    outcome = withdraw(ask_id, reason="moot", by="host")
                    closed = bool(isinstance(outcome, dict) and outcome.get("ok"))
                except Exception:  # noqa: BLE001
                    closed = False
            if not closed:
                # A person answered/declined it meanwhile: their answer row
                # reaches the model through the normal reconcile path.
                continue
            settled["asks"] += 1
            for pid in ids:
                rec = records.get(pid)
                if rec is not None and pid not in covered_by_gate and pid not in gate_answered:
                    key = _key(pid, rec)
                    if key not in seen_keys:
                        pending_notice[pid] = (rec, key)

        for pid, pair in self._origin_notice_candidates(origin_rows).items():
            if pid not in covered_by_gate and pid not in pending_notice:
                pending_notice[pid] = pair

        if pending_notice:
            notice_records = {pid: pair[0] for pid, pair in pending_notice.items()}
            decided_recs = list(notice_records.values())
            where = (
                "in Agents"
                if all(str(r.get("decided_by") or "") == "desktop" for r in decided_recs)
                else "on a review surface"
            )
            applied_ids = [
                pid for pid, r in notice_records.items() if r.get("state") == P.STATE_ACCEPTED
            ]
            denied_ids = [
                pid for pid, r in notice_records.items() if r.get("state") != P.STATE_ACCEPTED
            ]
            applied_text = ", ".join(applied_ids) if applied_ids else "none"
            denied_text = ", ".join(denied_ids) if denied_ids else "none"
            text = (
                f"System update: the user reviewed proposals {where} and "
                f"approved/applied: {applied_text}; rejected/denied: {denied_text}. "
                "Decisions are already recorded and applied where approved; do not "
                "call profile_proposal again to apply them. Acknowledge the outcome "
                "briefly to the user."
            )
            deliver: Any = getattr(session, "deliver_profile_proposal_notice", None)
            if deliver is not None and not getattr(session, "_disposed", False):
                try:
                    await deliver(text, proposal_ids=list(notice_records))
                except Exception:  # noqa: BLE001
                    logger.debug("profile proposal notice delivery failed", exc_info=True)
            # Mark attempted notices seen either way so a sealed session is never
            # re-polled forever (disposal is also checked at the loop top).
            _mark_seen(pair[1] for pair in pending_notice.values())
            observed_pending = getattr(self, "_origin_observed_pending", None)
            if observed_pending:
                for pid in notice_records:
                    observed_pending.pop(pid, None)
        return settled

    # -- SessionHandle -----------------------------------------------------------

    @property
    def session_loop(self) -> asyncio.AbstractEventLoop:
        """The loop this handle's session lives on: what a registrant must hop to.

        Published because the runtime cannot infer it. ``RuntimeServer`` hosts
        itself on its own thread (``start()``), and the handle is constructed on
        the SESSION's loop, so from the runtime's side "the session's loop" is
        otherwise unknowable — and the ``SessionHandle`` protocol has always said
        the implementor must make the hop possible rather than require the
        registrant to guess.

        Two callers, both in ``server.py`` and both registrations that MOVE
        rather than merely hop: ``RuntimeServer._handle_call_on_session_loop``
        (the two boot registrations in ``_serve`` plus the per-connection frontend
        bind in ``_on_connection``) and the loop comparison in that helper, which
        turns an in-process host into a no-op.

        A handle that does NOT publish this keeps the behaviour it shipped with,
        and that is load-bearing rather than lenient: the TUI handle owns its own
        hopping (Textual's ``call_from_thread``, ``tui_handle.py``) and must not
        be handed the runtime's ``run_coroutine_threadsafe`` instead. Its absence
        is therefore the signal "this handle marshals for itself".
        """
        return self._loop

    @_on_session_loop
    async def call_on_session(self, fn: Callable[[Any], Any]) -> Any:
        """Run ``fn(session)`` on the session's loop and await its result.

        The owned twin of ``TuiSessionHandle.call_on_session``, for a runtime
        caller that must touch the SESSION rather than one of this handle's verbs
        — today the cwd-move hold and expiry announcements
        (``RuntimeServer._announce_cwd_move``), whose ``journal_incident`` takes
        the transcript's loop-bound lock (QA round 3, Q5). Implemented here
        rather than left to the server's ``_session`` fallback because the
        server probes for this capability, and the capability-surface guard
        requires the handle EVERY session uses to answer what the server asks
        for: an owned session reaching the same notice through a second,
        unadvertised path is the drift that guard exists to stop.

        NO DEADLOCK BY CONSTRUCTION: ``@_on_session_loop`` hands the body to the
        session's loop with ``run_coroutine_threadsafe`` and awaits it through
        ``wrap_future`` (never ``.result()``), and runs it inline when the caller
        is already on that loop, so neither loop ever waits on itself. An
        awaitable result (``queue_notice``/``journal_incident`` are ``async``)
        is awaited here, i.e. on the session's loop too.

        ``_check_loop_thread`` refuses the closed-loop case the decorator runs
        inline, as the other session-writing bodies do: a transcript write on the
        runtime's thread is exactly the Q5 failure, and the announcement's caller
        already treats a refusal as "log, do not break the runtime".
        """
        self._check_loop_thread()
        result = fn(self._session)
        return await result if inspect.isawaitable(result) else result

    @property
    def session_projection_seed(self) -> SessionProjection:
        """The projection skeleton: identity fields the runtime folds onto.

        A pure read; see :meth:`redate_from_phase` for the hand-off that dates
        the band's age, and the TUI handle's same pair for why they are separate
        (review round 4, NIT 2).
        """
        return self._projection

    def redate_from_phase(self) -> None:
        """Re-date the band's age through the fold the EVENTS ARE FED into.

        The runtime calls this on every frame it serializes: the age is written
        when the phase moves, so a viewer or a push arriving mid-phase is
        otherwise served the number from the last edge (review round 3, MAJOR 1).
        """
        self._fold.redate_from_phase()

    # -- v4 full-TUI capability --------------------------------------------------
    # These three are what makes ``RuntimeServer`` advertise
    # ``FRONTEND_CAPABILITY``, and therefore what makes a TUI viewer's attach
    # succeed at all: ``server.py`` advertises the capability only when the
    # handle has ``subscribe_frontend``, and hangs up on any client that asks
    # for a capability it did not advertise. ``AttachedSession`` asks for it
    # unconditionally.
    #
    # They lived ONLY on ``mobile.tui_handle.TuiSessionHandle`` — the owner
    # path this PR deletes — and were not re-homed with the rest of it, so
    # every runtime published ``capabilities: []`` and refused every viewer:
    # no message could be sent in any session. Round 1 QA (Q2) and UX (U1)
    # both found it independently against the real binary.
    #
    # The delegation is DIRECT where the mobile bridge hops threads. That bridge
    # adapts a session living on Textual's loop from a foreign thread, so it must
    # marshal; this handle was written against the opposite premise — *"this
    # handle IS constructed on the runtime's own loop … so the hop would be a
    # round trip to the thread already executing"* — which held only while
    # ``daemon``/``exec`` served in process.
    #
    # IT NO LONGER HOLDS, and the premise stays visible because it is how this
    # handle came to be the one implementation that does not marshal.
    # ``RuntimeServer.start()`` puts the runtime on its own thread, so every
    # method below is called ACROSS threads by the daemon and exec kinds, and
    # every ``async def`` out of the reachable surface now carries
    # ``@_on_session_loop`` — that decorator, and the synchronous methods the
    # registrant hops through ``server._handle_call_on_session_loop``, ARE the
    # marshalling. The class docstring's enumeration is the one place the hop
    # list lives, and that list is deliberately not counted here: this comment
    # said "six" while the list already held four more, which is the drift a
    # number in a second location always produces (review round 1, MAJOR-1).
    # The class docstring states the contract and which method is served by
    # which mechanism; :meth:`_check_loop_thread` states what happens when a hop
    # is impossible.

    def attention_revision(self) -> tuple[int, int, int] | None:
        """Read-only, thread-safe change token for ``RuntimeServer._attention_loop``.

        Invoked off-loop via ``asyncio.to_thread`` so an idle runtime avoids
        hopping to the session loop when ``attention.db`` is unchanged.
        ``AttentionStore.revision()`` opens and closes a dedicated ``mode=ro``
        SQLite connection per call (no file creation, mutation, or FD retention)
        and tracks publishes, receipt acknowledgements, and heal mutations.
        Returns ``None`` while a session has a deferred republish due so the
        caller falls through to :meth:`refresh_attention` and wakes the ladder.
        """
        session = getattr(self, "_session", None)
        if getattr(session, "_attention_republish_due", False):
            return None
        from local_operator.session.attention import AttentionStore

        cfg = getattr(self, "_config_dir", None)
        path = Path(cfg) / "attention.db" if cfg is not None else None
        return AttentionStore(path).revision()

    @_on_session_loop
    async def refresh_attention(self) -> dict[str, Any]:
        state = await self._session.refresh_attention()
        self._projection.attention = state
        return state

    @_on_session_loop
    async def acknowledge_attention(self, token: str, *, human: bool = False) -> dict[str, Any]:
        state = (
            await self._session.acknowledge_attention(token, human=True)
            if human
            else await self._session.acknowledge_attention(token)
        )
        self._projection.attention = state
        return state

    @property
    def frontend_state_seed(self) -> Any:
        """Canonical state seed for full-TUI attach clients."""
        return self._session.frontend_state

    @_on_session_loop
    async def subscribe_frontend(
        self,
        on_update: Callable[[Any], None],
        *,
        display_window: bool = False,
        inline_ui_sidecars: bool = False,
        inline_ui_provider_login: bool = False,
        inline_ui_image_grid: bool = False,
    ) -> Any:
        """Snapshot and subscribe atomically, on the loop that publishes.

        ``Session.subscribe_frontend`` refreshes through the publishing path
        and returns the snapshot with its sequence number, which is what lets
        every client's exact-``+1`` gap check detect transport loss. Awaited
        rather than wrapped because the caller is already on this loop.
        """
        capture = self._session.subscribe_frontend
        options = {"display_window": display_window}
        if inline_ui_sidecars and _accepts_keyword(capture, "inline_ui_sidecars"):
            options["inline_ui_sidecars"] = True
        if inline_ui_provider_login and _accepts_keyword(capture, "inline_ui_provider_login"):
            options["inline_ui_provider_login"] = True
        if inline_ui_image_grid and _accepts_keyword(capture, "inline_ui_image_grid"):
            options["inline_ui_image_grid"] = True
        return capture(on_update, **options)

    def subscribe_frontend_nowait(self, on_update: Callable[[Any], None]) -> Any:
        """Bind a viewer from THIS thread when the session loop cannot answer.

        THE FALLBACK FOR A BUSY OWNER, and it exists because the on-loop bind
        is only as fast as the owner's own turn. ``subscribe_frontend`` marshals
        its whole body onto the loop that owns the session
        (``@_on_session_loop``), which is required for the refresh it publishes
        — but it makes the caller wait out whatever synchronous step the turn is
        inside. Measured on a blocked owner: 15.0 s and a failed control attach,
        while the session was merely busy and the serving plane was idle.

        The SUBSCRIBE half needs no loop at all. ``subscribe_threadsafe`` admits
        the callback and captures the snapshot in one critical section of the
        store's publish lock, so this returns immediately and the loop is left
        carrying only the refresh.

        THE REFRESH IS DEFERRED, NOT LOST. ``Session.subscribe_frontend``
        refreshes BEFORE snapshotting so a joiner sees the freshest state at its
        own sequence; here the refresh is scheduled onto the session loop and
        lands as an ordinary delta (sequence +1) whenever that loop frees. That
        is correct by the same exact-``+1`` rule every client already enforces,
        and it is the ONLY semantic difference from the on-loop path.

        NO DISPLAY WINDOW, deliberately: ``capture_window`` reads the loop-owned
        transcript, so it stays on the loop. A viewer bound this way falls back
        to its own durable replay (``_load_frontend_history``), which is what it
        already does for an owner that never negotiated the capability.

        A handle whose session exposes no store raises rather than binding
        nothing: the caller has already decided the on-loop bind is too slow,
        and a silent no-op would leave the connection waiting for a frame
        nobody is going to send.
        """
        store = getattr(self._session, "_frontend_state_store", None)
        if store is None:
            raise RuntimeError("session exposes no frontend state store")
        subscription = store.subscribe_threadsafe(on_update)
        loop = getattr(self, "_loop", None)
        if loop is not None and not loop.is_closed():
            try:
                # Fire-and-forget on purpose: the point of this path is that the
                # caller never waits on the session loop. A loop that closes
                # between the check and the call loses only the extra refresh —
                # the snapshot this bind already carries is the freshest state
                # that loop published, so the bind itself stands.
                loop.call_soon_threadsafe(self._session.refresh_frontend_state)
            except RuntimeError:
                logger.debug("deferred frontend refresh could not be scheduled", exc_info=True)
        return subscription

    @_on_session_loop
    async def record_shell(self, command: str, result: Any) -> None:
        await self._session.record_shell(command, result)

    @_on_session_loop
    async def history_page(
        self,
        before: str,
        anchor: str = "",
        *,
        bound_oversized: bool = False,
        inline_ui_sidecars: bool = False,
        inline_ui_provider_login: bool = False,
        inline_ui_image_grid: bool = False,
    ) -> dict[str, Any]:
        # Only a non-local viewer asks for the bounded form; a session class
        # that predates the keyword is called exactly as before.
        fetch = self._session.history_page
        options = {"bound_oversized": True} if bound_oversized else {}
        if inline_ui_sidecars and _accepts_keyword(fetch, "inline_ui_sidecars"):
            options["inline_ui_sidecars"] = True
        if inline_ui_provider_login and _accepts_keyword(fetch, "inline_ui_provider_login"):
            options["inline_ui_provider_login"] = True
        if inline_ui_image_grid and _accepts_keyword(fetch, "inline_ui_image_grid"):
            options["inline_ui_image_grid"] = True
        return fetch(before, anchor, **options)

    @property
    def journal_order_supported(self) -> bool:
        transcript = getattr(self._session, "transcript", None) or getattr(
            self._session, "_transcript", None
        )
        return isinstance(transcript, Transcript)

    @property
    def peer_journal_source_supported(self) -> bool:
        """Whether this runtime serves the COMPLETE peer-source vocabulary.

        The peers' STORED read is served by the relay, not this runtime, so
        this advertisement gates the runtime RECORD's half of the contract
        (docs/DESKTOP_API.md "Complete peer-source contract"): an attaching
        peer viewer declares ``peer_journal_source`` only against a runtime
        that advertises this string, and the recovery envelope's source facts
        plus their strict omission for old viewers ride the same negotiation.
        It is a SEPARATE string from ``journal-order-v1`` because the two are
        different promises — see ``PEER_JOURNAL_SOURCE_CAPABILITY``.
        """
        return self.journal_order_supported

    def subscribe_events(
        self,
        on_event: Callable[[dict[str, Any]], None],
        *,
        inline_ui_sidecars: bool = False,
        inline_ui_provider_login: bool = False,
        inline_ui_image_grid: bool = False,
        has_viewers: Callable[[], bool] | None = None,
    ) -> Callable[[], None]:
        """Feed serialized AgentEvents to the runtime's v4 relay.

        Serialization happens here, on the loop that emits the event, so no
        pydantic object crosses a thread boundary; ``RuntimeServer._relay_event``
        only schedules onto its own loop, so the callback is safe to call
        inline and producer order is preserved.

        Without this the handshake can succeed and the viewer still sees
        nothing stream — the capability and the relay are two halves of one
        feature, which is why they are re-homed together.
        """

        # Only the socket owner requests sidecars; it filters per connection.
        provider_login = inline_ui_sidecars and inline_ui_provider_login
        image_grid = inline_ui_sidecars and inline_ui_image_grid
        inline_ui = InlineUiEvents(
            sidecars=inline_ui_sidecars, provider_login=provider_login, image_grid=image_grid
        )

        def handler(event: AgentEvent) -> None:
            try:
                # Bounded here rather than in the relay: this is where the
                # event becomes bytes, so it is the last place a conversation
                # frame can be elided while the loop's own message objects stay
                # untouched (``harness/wire.py``). The socket's own 1 MiB fitter
                # would not have caught it — the 104-message / 50-tool-row
                # fixture measures a 531,082-byte payload, and
                # ``fit_frame_for_wire`` returns it byte-identical.
                payload = bound_event_with_inline_ui(
                    _notice_text_for_viewer(inline_ui.dump(event)),
                    session_id=getattr(self._session, "session_id", None),
                    provider_login=provider_login,
                    image_grid=image_grid,
                )
                on_event(payload)
            except Exception:  # noqa: BLE001 — the relay is additive, never a gate
                logger.debug("runtime event serialization failed", exc_info=True)

        unsubscribe_events = self._session.subscribe(handler)
        transcript = getattr(self._session, "transcript", None) or getattr(
            self._session, "_transcript", None
        )
        if not isinstance(transcript, Transcript):
            return unsubscribe_events
        from local_operator.session import journal_order, transcript_index

        directory = Path(transcript.directory)
        root, session_id = directory.parent.parent, directory.name
        pending: dict[str, tuple[dict[str, Any], tuple[int, int, float]]] = {}
        correction: asyncio.Task[Any] | None = None
        closed = False
        order = journal_order.JournalOrder(root, session_id)
        keeper = journal_order.IndexKeeper(root, session_id)

        async def resident_order() -> journal_order.OrderAnswer | None:
            task, _ = transcript_index.start_refresh(root, session_id)
            await asyncio.shield(task)
            index = transcript_index.fresh_resident(root, session_id)
            return None if index is None else journal_order.answer_from_index(index)

        async def read_order() -> journal_order.OrderAnswer | None:
            # THE WHOLE INDEX IS NOT BUILT HERE for a row number (see
            # ``journal_order``): only for a session whose peer-cycle display
            # already needs it, or a journal small enough that it costs nothing.
            if journal_order.full_index_wanted(root, session_id):
                return await resident_order()
            sources = {id_: source for id_, (_descriptor, source) in pending.items()}
            answer = await asyncio.to_thread(order.lookup, sources)
            if answer is not None:
                return answer
            if has_viewers is not None and not has_viewers():
                # No published index for this file and nobody to tell. A viewer
                # that attaches later numbers its page from its own read.
                for id_ in sources:
                    pending.pop(id_, None)
                return None
            newest = max(source[1] for source in sources.values())
            if newest < journal_order.SMALL_JOURNAL_BYTES:
                return await resident_order()
            if has_viewers is None:
                # This host did not say whether anyone is watching: do not start
                # a builder child on its behalf (a viewer that attaches later
                # numbers its page from its own read).
                for id_ in sources:
                    pending.pop(id_, None)
                return None
            await keeper.build_now()
            return await asyncio.to_thread(order.lookup, sources)

        async def emit_order() -> None:
            # All-row durable boundaries, NOT tokens, trigger this single-flight
            # read. The callback returns immediately; a cold index never blocks
            # the live relay. The pending map carries identities, not payloads.
            attempts = 0
            while pending and not closed:
                attempts += 1
                asked = set(pending)
                try:
                    answer = await read_order()
                except Exception:  # noqa: BLE001 - correction never undoes durability
                    logger.debug("journal order refresh failed", exc_info=True)
                    pending.clear()
                    on_event({"type": JOURNAL_ORDER_EVENT, "reconcile": True})
                    return
                if answer is None:
                    if attempts >= 3 and pending:
                        pending.clear()
                        on_event({"type": JOURNAL_ORDER_EVENT, "reconcile": True})
                        return
                    continue
                rows = []
                reconcile = False
                for id_, (descriptor, source) in list(pending.items()):
                    if id_ not in asked and answer.appended_after_scan(source):
                        # Written after the read above: the next pass covers it.
                        # A row that WAS asked about is always settled here, so a
                        # file that shrank cannot keep this loop running.
                        continue
                    pending.pop(id_, None)
                    # A later append preserves this prefix; a replaced writer
                    # inode or a same-size changed source does not. Never label
                    # a late old-file notification with a rebuilt domain.
                    seq = answer.number(id_, source)
                    if seq is not None:
                        rows.append({**descriptor, "journal_seq": seq})
                    else:
                        reconcile = True
                for at in range(0, len(rows), 128):
                    on_event(
                        {
                            "type": JOURNAL_ORDER_EVENT,
                            "journal_generation": answer.generation,
                            "rows": rows[at : at + 128],
                        }
                    )

                if reconcile:
                    # Refusing stale provenance is not recovery by itself. A
                    # quiet send must still learn the new source without a
                    # next token/read. One signal per rejected batch; never
                    # relabel old-file descriptors with the rebuilt domain.
                    on_event({"type": JOURNAL_ORDER_EVENT, "reconcile": True})

        def committed(rows: tuple[Any, ...], source: tuple[int, int, float]) -> None:
            nonlocal correction
            for row in rows:
                payload = row.payload
                details = payload.get("details") or {}
                pending[row.id] = (
                    {
                        "id": row.id,
                        "type": row.type,
                        "role": payload.get("role"),
                        "tool_call_id": payload.get("tool_call_id"),
                        "anchor": details.get("anchor") if isinstance(details, dict) else None,
                    },
                    source,
                )
            if not journal_order.full_index_wanted(root, session_id):
                # The resident refresh publishes by itself.
                keeper.note_append(source[1])
            if len(pending) > 4096:
                # Bounded even if a cold build outlives an unusual burst. A
                # coalesced authoritative snapshot is the recovery, not a
                # silent dropped old-send annotation.
                pending.clear()
                on_event({"type": JOURNAL_ORDER_EVENT, "reconcile": True})
            if correction is None or correction.done():
                correction = asyncio.create_task(emit_order())

        unsubscribe_commits = transcript.subscribe_commits(committed)

        def unsubscribe() -> None:
            nonlocal closed
            closed = True
            unsubscribe_events()
            unsubscribe_commits()
            pending.clear()
            keeper.close()
            if correction is not None:
                correction.cancel()

        return unsubscribe

    def subscribe(self, on_projection: Callable[[], None]) -> Callable[[], None]:
        self._on_projection = on_projection

        def handler(event: AgentEvent) -> None:
            # Session events fire on the daemon loop; the fold is a plain
            # state machine, so folding inline is safe. Only the repaint push
            # crosses threads.
            self._fold.fold_event(event)
            # The ROSTER half of the refresh is coalesced, the scalar half is
            # not; see ``_schedule_roster_refresh``. A subagent start/end is
            # the exception: the fold REBUILDS that child's row from the event,
            # which carries no session id, so the registry's identity fields
            # must be re-applied before this event's own push goes out.
            if isinstance(event, (SubagentStartEvent, SubagentEndEvent)):
                self._refresh_state()
            else:
                self._refresh_state(roster=False)
                self._schedule_roster_refresh()
            self._refresh_todos()
            if isinstance(event, ModelChangeEvent):
                # Fallback/recovery is an access edge too: publishing only at
                # primary selection leaves a signed-out Meta claim on OpenAI.
                # SCHEDULED, never inline: this handler runs on the session
                # loop, and the synchronous form is a SQLite read there (PR
                # #3053 review round 1, R1-1). A switch made through
                # ``set_model_effort`` has already scheduled the same read, and
                # the schedule coalesces onto it rather than reading twice.
                self._schedule_model_access_publish()
                self._retry_naming_after_route_change()
            self._notify()
            # LAST, and guarded inside, because it is additive: the goal judge
            # reacts to the turn's END and nothing on this path may depend on it.
            #
            # THIS subscription, and not the prompt drain, is where the turn end
            # is observed — the drain documents its own gap at the top of
            # ``_drain_prompt_queue``: it sees the turns ITS queue runs, while a
            # turn opened by a wake or a resume catch-up runs through the
            # session's own pipeline and never enters it. The judge must see
            # every turn end, and this subscription is installed at boot, before
            # the first heartbeat and with no client attached.
            if isinstance(event, AgentEndEvent):
                self._maybe_judge_goal(event)
                # AFTER the judge and, like it, schedule-only: the supplement job waits for
                # the pipeline to settle before it does anything (memo §2.1).
                self._maybe_supplement(event)

        from local_operator.mobile.peer_cycles import bind_owner_peer_cycles

        unsubscribe_peer_source = bind_owner_peer_cycles(
            self._fold, self._session, self._notify, self._loop
        )
        unsubscribe_fork = bind_owner_fork_point(self._fold, self._session, on_projection)
        unsubscribe_identity = bind_owner_identity(self._fold, self._session, on_projection)
        from local_operator.mobile.projection import bind_location_prompt

        unsubscribe_location_prompt = bind_location_prompt(
            self._fold, self._session, self._notify if self._cloud_requests else on_projection
        )
        unsubscribe_events = self._session.subscribe(handler)

        def unsubscribe() -> None:
            unsubscribe_peer_source()
            unsubscribe_fork()
            unsubscribe_identity()
            unsubscribe_location_prompt()
            unsubscribe_events()

        try:
            from local_operator.mobile.durable import invocation_start_ids_for_session

            self._fold.fold_history(
                self._session.history(),
                invocation_start_message_ids=invocation_start_ids_for_session(self._session),
            )
        except Exception:  # noqa: BLE001 — history is a convenience, not a gate
            logger.debug("owned session history fold failed", exc_info=True)
        self._seed_supplements()
        # Seed the live flag ONCE at attach (a phone subscribing mid-turn never
        # saw the AgentStartEvent). After this the fold's own lifecycle events
        # own ``streaming`` — see ``_reconcile_streaming``.
        self._reconcile_streaming()
        # Seed the CLOCKS from the same attach, and for the same reason: this
        # fold was built for the attachment, so it witnessed neither the
        # ``tool_execution_start`` of a call already in flight nor the phase
        # edge of a model call already streaming, and its first event would
        # date both from this process's arrival — the reported band reading
        # ``0s`` and counting up. The producer's own folded instants date them
        # instead; a session that cannot answer seeds nothing
        # (``ProjectionFold.reconcile_clocks``).
        self._fold.reconcile_clocks(self._session)
        # Seed the state (and with it the child roster) ONCE at attach. Until
        # the next event arrives this push is all a freshly attached phone
        # renders, and a settled turn never sends another: without this an
        # already-finished child stays unroutable (``session_id=None``) for as
        # long as the session is quiet. Seeding cannot clobber the identity
        # fields the projection already carries, but not because of
        # ``set_state``'s None-skipping — ``set_subagent_details`` assigns every
        # roster field unconditionally, ``row.session_id`` included, and bumps
        # the version. It is safe because both sides read the SAME registry: the
        # fold's rows and the seed's nodes each describe one child from
        # ``SubagentComms``, so the republish writes the values the row already
        # held.
        self._refresh_state()
        return unsubscribe

    def _seed_supplements(self) -> None:
        """Seed the projection's supplement map from the journal, once at attach.

        ``fold_history`` reads messages only and a supplement (a pin or a card) is a
        journal ``custom`` row, so an owner that did not run the turn — a resumed,
        idle-exited or restarted session — would serve a projection with
        ``supplements == {}`` and every earlier Highlight would vanish from the
        relay, which serves this projection live. The newest row per anchor is
        taken by the cold open's own rule (``newest_per_anchor``); the fold keeps
        only anchors of the current tail and lets an equal-version live beat win.
        Best effort like the history fold beside it: a journal that cannot be read
        costs the seed, never the attach.
        """
        try:
            transcript = self._session.transcript
            # The byte scan first: a journal that never wrote a supplement (most of
            # them) must not pay a walk of every entry at attach.
            if custom_type_proven_absent(transcript.directory, SUPPLEMENT_CUSTOM_TYPE):
                return
            rows: list[dict[str, Any]] = []
            # supplement_v1 is a keep-set type (prefix rows projected).
            for entry in projection_entries(transcript):
                if entry.type != "custom":
                    continue
                payload = entry.payload if isinstance(entry.payload, dict) else {}
                details = payload.get("details")
                if payload.get("custom_type") == SUPPLEMENT_CUSTOM_TYPE and isinstance(
                    details, dict
                ):
                    rows.append(details)
            if rows:
                self._fold.fold_supplement_rows(newest_per_anchor(rows).values())
        except Exception:  # noqa: BLE001 — the seed is a convenience, not a gate
            logger.debug("owned session supplement seed failed", exc_info=True)

    @_on_session_loop
    async def prompt(
        self,
        text: str,
        images: list[dict[str, str]] | list["ImageContent"] | None = None,
        command_id: str | None = None,
        input_mode: str | None = None,
        input_path: str | None = None,
        audio: list[dict[str, str]] | list["AudioContent"] | None = None,
        files: list[dict[str, Any]] | None = None,
        delivery: str | None = None,
        *,
        wait_complete: bool = False,
        harness_injected: bool = False,
        wait_for_turn: bool = True,
        auto_steer: bool = False,
        owner_typed: bool = True,
        mesh_origin: Mapping[str, Any] | None = None,
        _goal_context: tuple[str, int] | None = None,
        _file_admission: Any = None,
        input_surface: str | None = None,
        location_device_id: str | None = None,
        inline_ui: bool = False,
        machine_input: bool = False,
        on_screen: bool = False,
    ) -> str:
        """Admit one ordinary prompt; the receipt is its durable append.

        ``mesh_origin`` is the stamp the control server minted for a REMOTE
        connection (``network/origin.py``; never from a frame). It rides beside
        ``owner_typed`` to ``Session.prompt`` and, when this runtime is leaving,
        onto the spooled line's own ``InboxLine.mesh_origin`` field — never into
        its ``sender``, which peer rows share (mesh-origin-stamp M-2).

        ``input_surface`` is the ADR 0009 origin the control server derived from
        the authenticated connection (``mobile``/``remote``/``desktop``/``tui``/
        ``unknown``); ``None`` leaves ``Session.prompt``'s in-process default.

        ``owner_typed=False`` is set by the control server for a prompt from a
        REMOTE connection (``RuntimeServer._dispatch``): it rides to
        ``Session.prompt`` (and onto a spooled line's sender) so the row never
        authorizes a card-free account profile save.

        ``input_mode``/``input_path`` are the silent input metadata the
        desktop composer sends for a dictation (see ``Message.input_mode``).
        They ride the queue like the text does and are handed to
        ``Session.prompt`` only when its signature takes them — the dispatch
        above already made the same probe on this method, so an owner from
        before the carriage never receives a keyword it would drop.

        ``audio`` is the recording door's half of the same carriage: wire
        dicts are decoded and sniffed here (``audio_blocks``, the owner-side
        ingest images already use) or pass through already-decoded, and the
        blocks reach ``Session.prompt`` only when its signature takes the
        keyword — same probe, same reasoning.

        ``files`` are ``Prompt.files``' references; they are resolved against
        THIS owner's attachment store in the synchronous prelude below, so a
        missing digest is an :class:`AttachmentMissing` refusal raised where
        this method's caller can report it (contract amendment 3) rather than
        a detached failure. A session whose ``prompt`` predates the
        ``documents`` keyword is refused (``DocumentCarriageUnsupported``),
        never forwarded without its files.

        ``delivery`` is the busy-send mode (``steer``/``queue``/``both``),
        accepted so this handle advertises ``busy-delivery-v1`` (see
        ``_takes_delivery``) and ignored on the ``prompt`` op; the ``steer``
        op is where the mode applies. An IDLE prompt opens its own turn, so
        the mode is ignored there. The wire client already refused
        ``queue``/``both`` against an owner whose record lacked
        ``busy-delivery-v1``, so reaching here with a mode is the claim that
        the handle honours it.

        ``wait_for_turn`` makes an accepted prompt WAIT for a turn this queue
        did not open instead of failing after admission (see
        ``_await_turn_lock_free``). It is True for every caller of THIS handle —
        the desktop route (``admit_prompt``), the phone's daemon, a peer
        ``lop send`` and ``lop exec``'s headless turn all arrive here — and two
        callers pass False: the phone relay's live prompt (the wire frame's
        ``wait_for_turn: false``, steered on refusal) and the boot inbox drain
        (``process._run_owner_prompt``) runs BEFORE the control socket listens,
        so waiting there would keep the runtime unreachable for a whole wake
        turn, and it already answers the refusal by steering the row into the
        turn in flight — which needs the refusal to arrive rather than the wait.
        False refuses with :class:`TurnInFlight` BEFORE queueing whenever a turn
        is streaming or a command is already queued, so the refusal is prompt
        rather than one turn late.

        THE SEAM IS THIS HANDLE'S, and that is a deliberate boundary rather than
        an oversight: ``TuiSessionHandle.prompt`` has no equivalent, so a
        desktop or phone send to a session a TUI owns still fails after
        admission when a turn it did not open holds the lock. Nothing is lost
        there (the refusal releases the id, so the retry admits — see
        ``CommandReservations.reject``), and it reports the failure honestly.
        Giving that host the wait as well would put a long wait inside a wire
        ack the client bounds at ``ACK_TIMEOUT_S``: the message would still land
        while the caller had already rendered a transport error, which is the
        ambiguous outcome this seam avoids. A TUI-hosted send therefore keeps
        the fail-then-retry shape, and this docstring states it rather than
        claiming a uniformity the code does not have.
        """
        self._check_loop_thread()
        # Read before any wait below: decoding a picture is one, and a stop
        # pressed during it came AFTER this message (see the release).
        arrived_at_epoch = getattr(self._session, "_abort_epoch", None)
        if not command_id:
            # Only old in-process callers omit the v3 field. Minting here keeps
            # their local submission valid; all wire producers retain their id.
            command_id = str(uuid.uuid4())
        existing = self._prompt_commands.get(command_id)
        if existing is not None:
            # Shielded for the reason the receipt below documents: this is a
            # DUPLICATE, so the future it awaits belongs to a producer that is
            # still waiting for its own answer. A retry whose client gives up
            # would otherwise cancel the first caller's admission — the very
            # retry path this change exists to make safe, entered from the other
            # side (agent review round 2, MAJOR-1).
            await asyncio.shield(existing.admitted)
            if existing.spooled_receipt is not None:
                return existing.spooled_receipt
            return "already admitted"
        # Bounded BEFORE the reservation, deliberately: the bound is a thread
        # hop, and awaiting between reserving a producer identity and queueing
        # the command would open a suspension point inside that window, where
        # every path out is a reject. Decoding first keeps the reserve-to-queue
        # span await-free. The cost of bounding an image for a prompt that is
        # then rejected is a duplicate submission's worth of CPU, which is the
        # cheaper side of that trade.
        #
        # ALREADY-DECODED blocks pass straight through, and that is not a
        # convenience: ``_admit_without_waiting_for_the_turn`` budgets a few
        # LOOP TURNS for this method's synchronous prelude to raise its
        # reportable refusals, and a thread hop does not resolve inside that
        # budget (measured: not done at 2 sleep(0)s, done by 20) no matter how
        # warm the pool is, because ``to_thread`` always yields at least once.
        # A caller that has already bounded therefore keeps the prelude
        # await-free, which is the premise ``_ADMISSION_PRELUDE_TURNS``
        # documents. Without this, an image-carrying admission reached the
        # budget with its prelude unrun and its refusals were logged to a
        # detached callback instead of reaching the user -- the silent drop
        # that method exists to repair.
        blocks = (
            cast(list["ImageContent"], images)
            if _already_bounded(images)
            else await _image_blocks_async(cast(list[dict[str, str]] | None, images))
        )
        # The recording is decoded in the same prelude, off the same
        # already-decoded fast path, and with NO await of its own:
        # ``audio_blocks`` is synchronous by design (a bounded base64 decode
        # plus a header sniff), so it cannot reintroduce the suspension point
        # the comment above exists to keep out of this span.
        audio_blocks_decoded = (
            cast(list["AudioContent"], audio)
            if _already_bounded(audio)
            else _audio_blocks(cast(list[dict[str, str]] | None, audio))
        )
        # Documents are resolved in the same synchronous prelude, for the same
        # measured reason audio is (no thread hop: ``_admit_without_waiting_
        # for_the_turn`` budgets a few loop turns for reportable refusals), and
        # deliberately NOT with the image path's drop-on-bad-entry contract: a
        # missing digest raises ``AttachmentMissing`` naming the file. The
        # store read is bounded by the upload cap (32 MB/file, 8 files).
        document_blocks_decoded = _document_blocks(files, getattr(self._session, "model", None))
        if document_blocks_decoded:
            parameters = inspect.signature(self._session.prompt).parameters
            if "documents" not in parameters:
                from local_operator.session.errors import DocumentCarriageUnsupported

                self._command_reservations.reject(command_id)
                raise DocumentCarriageUnsupported()
        if not self._command_reservations.reserve(command_id, kind="prompt"):
            return "already admitted"
        if (
            not (harness_injected or machine_input)
            and getattr(self._session, "_abort_epoch", None) == arrived_at_epoch
        ):
            # After the duplicate checks: a client retrying a message it sent
            # before the stop is not the user coming back.
            release_user_stop(self._session)
        # Restore intentionally keeps missing attachments readable. Admission is
        # different: executing a plain assistant under a stored profile label
        # would silently change the task. Check the owner's resolved state, not
        # just HTTP's earlier preflight (the profile can disappear during boot).
        from local_operator.session.errors import ProfileRegistryUnavailable

        def check_attachment(*, retry_standalone_agent: bool = False) -> None:
            registry = getattr(self._session, "agent_registry", None)
            complete = getattr(registry, "require_complete_metadata", None)
            try:
                if complete is not None and (
                    getattr(self._session, "active_agent", "")
                    or getattr(self._session, "active_team", None)
                    or getattr(self._session, "_unresolved_agent", "")
                    or getattr(self._session, "_unresolved_team", "")
                ):
                    if retry_standalone_agent:
                        self._session._retry_standalone_agent_for_admission()
                    complete()
            except ProfileRegistryUnavailable:
                self._command_reservations.reject(command_id)
                raise
            unresolved = getattr(self._session, "_unresolved_agent", "") or getattr(
                self._session, "_unresolved_team", ""
            )
            team = getattr(self._session, "active_team", None)
            if team is not None:
                resolve = getattr(self._session, "_resolve_profile_or_specialist", None)
                if resolve is not None and resolve(team.manager)[0] is None:
                    unresolved = team.manager
            if unresolved:
                self._command_reservations.reject(command_id)
                raise self._unresolved_attachment_error()

        # Retain the read-only refusal for anything that could close, hand over
        # or queue instead of starting a turn. Only the idle owner may finish
        # an attachment restore, and the recovery rechecks the actual proof.
        # Mobile's relay exception applies only to the existing bound-team path.
        pending_bound_team = (
            getattr(self._session, "_pending_moved_team", None) is not None
            or (
                (mesh_origin is None or input_surface == "mobile")
                and getattr(self._session, "_pending_local_instructions", None) is not None
            )
            # Team follow: a still-bound managed session recovers from a verified
            # update at idle owner admission, with no gesture (never set when
            # the code switch is off).
            or getattr(self._session, "_team_follow_state", None) is not None
        )
        # A session another device placed here is usually messaged only over the
        # mesh, so that sender must be able to finish the restore once the team's
        # definitions allow it. It is the restore opening runs: it compares, and
        # who sent the message grants nothing.
        placed_team = getattr(self._session, "placed_team_unresolved", None)
        held_placed_team = callable(placed_team) and placed_team() is True
        pending_standalone_agent = (
            mesh_origin is None
            and owner_typed
            and not harness_injected
            and getattr(self._session, "_standalone_agent_recovery", None) == "pending"
        )
        recover_attachment = False
        if pending_bound_team or held_placed_team or pending_standalone_agent:
            turn_lock = getattr(self._session, "_turn_lock", None)
            recover_attachment = not (
                self._disposing
                or self._retiring_cause
                or self._updating
                or self._draining
                or self._prompt_queue
                or getattr(self._session, "is_streaming", False)
                or (turn_lock is not None and turn_lock.locked())
                or (_goal_context is not None and not self._goal_prompt_current(_goal_context))
            )
        if not recover_attachment:
            check_attachment()
        if self._disposing:
            self._command_reservations.reject(command_id)
            raise RuntimeError("session is closing; prompt was not admitted")
        from local_operator.session.file_provenance import admitted_ticket

        file_capture = None
        if not recover_attachment:
            file_capture = admitted_ticket(
                self._session, text, command_id, _file_admission, harness_injected
            )
        # THE UPDATE WINDOW: an idle handover that QUEUES instead of refusing.
        #
        # This arm is the 2026-09-19 incident's repair. The idle rung leaves in
        # about a second, so the window is short — but it is precisely the window
        # in which the operator was typing: the TUI had just told them "it will
        # switch to the new version when it is next idle", and the message they
        # sent was handed straight back ("send it again once the session is
        # running again"), recoverable only with ``/stop`` + ``/resume``. The
        # runtime was IDLE, so nothing was protected by refusing: the successor
        # would have run the message had anyone held it.
        #
        # IT OUTRANKS THE ``_retiring_cause`` BLOCK BELOW, and the ordering is
        # the contract rather than an accident. Once the window is open the move
        # is committed to a successor that owes this message a turn, so the
        # message is carried — and if the window turns out to ABORT (the bound
        # expired), the runtime re-admits this same spool itself
        # (``process._refresh_for``), so the queue is never a promise to a
        # successor that does not come.
        if _goal_context is not None and not self._goal_prompt_current(_goal_context):
            # Unlike an operator prompt, a continuation must never be spooled
            # to a successor: the verdict belongs to this owner's context.
            self._refuse_admitted(command_id)
            raise RuntimeError("goal continuation no longer current")
        if self._updating:
            try:
                if not _rides_a_spool_row(images, blocks, audio):
                    raise self._retiring_refusal()
                image_refs, file_refs = await self._stage_refs_for_successor(
                    blocks, document_blocks_decoded
                )
                receipt = await self._spool_for_successor(
                    text,
                    mode="mailbox",
                    wake=True,
                    sender=_owner_sender(owner_typed, input_surface, machine_input=machine_input),
                    inline_ui=inline_ui,
                    source=SOURCE_USER,
                    command_id=command_id,
                    harness_injected=harness_injected,
                    mesh_origin=mesh_origin,
                    image_refs=image_refs,
                    file_refs=file_refs,
                )
            except BaseException:
                # No durable spool owns the message on failure/cancellation: release
                # the frozen ticket too, just as an ordinary admission refusal does.
                self._refuse_admitted(command_id)
                raise
            else:
                # The successor's drain needs the frozen ticket, but not this
                # process's reservation: its durable index deduplicates retries.
                self._command_reservations.reject(command_id)
            return receipt
        if self._retiring_cause:
            # Refused, not queued: a turn admitted here is aborted one await
            # later by the dispose that is already on its way, after the
            # provider has been paid for whatever it managed to stream.
            #
            # UNLESS THE SUCCESSOR CAN HAVE IT, which is the sibling of the peer
            # path one method over: the message is SPOOLED into the same inbox
            # the successor drains before its socket listens, so the user's own
            # message runs on the build that is taking over instead of being
            # handed back to them to send again. The refusal that remains is the
            # fallback for the case where there is nowhere to put it, and that is
            # deliberate rather than incidental: telling a user "send it again
            # later" is worse than carrying the message, but it beats both a
            # silent drop and a receipt for a deferral no runtime will ever read.
            #
            # THREE TERMS, and each excludes a case where the spool would lie.
            # ``_draining`` is the committed-but-not-yet-exiting drain whose
            # successor is owed; ``begin_retire`` (a viewer-driven rotate, a
            # ``/move``) sets the cause WITHOUT it and commits its exit in the
            # same step, so there is no handover for a message to ride.
            # ``_exit_committed`` is the drain's own terminal rung — once the
            # process is taking the exit nothing will ever read the spool.
            #
            # Images and documents ride the row as store digests. A RECORDING IS
            # THE ONE THING THE VEHICLE CANNOT CARRY (``_rides_a_spool_row``), so
            # it takes the refusal, which returns the message to its sender.
            if self._draining and not self._exit_committed:
                try:
                    if not _rides_a_spool_row(images, blocks, audio):
                        raise self._retiring_refusal()
                    image_refs, file_refs = await self._stage_refs_for_successor(
                        blocks, document_blocks_decoded
                    )
                    if self._exit_committed:
                        # Storing an image suspends, so the exit can be taken
                        # meanwhile: the check above, asked again.
                        raise self._retiring_refusal()
                    receipt = await self._spool_for_successor(
                        text,
                        mode="mailbox",
                        wake=True,
                        sender=_owner_sender(
                            owner_typed, input_surface, machine_input=machine_input
                        ),
                        inline_ui=inline_ui,
                        source=SOURCE_USER,
                        command_id=command_id,
                        harness_injected=harness_injected,
                        mesh_origin=mesh_origin,
                        image_refs=image_refs,
                        file_refs=file_refs,
                    )
                except BaseException:
                    # A failed/cancelled spool has no successor-owned message to
                    # consume the ticket. Keep neither it nor the reservation.
                    self._refuse_admitted(command_id)
                    raise
                else:
                    # Preserve only the ticket for the successor's drain. Its
                    # durable index, not this leaving process, deduplicates retries.
                    self._command_reservations.reject(command_id)
                return receipt
            self._refuse_admitted(command_id)
            raise self._retiring_refusal()
        if (not wait_for_turn or auto_steer) and (
            getattr(self._session, "is_streaming", False) or self._prompt_queue
        ):
            if auto_steer:
                # 1-RTT busy prompt -> steer handoff (``auto-steer-v1``): release the
                # ``prompt`` reservation and delegate directly to ``steer`` under the
                # same ``command_id`` with already-resolved blocks.
                self._refuse_admitted(command_id)
                return await self.steer(
                    text,
                    images=blocks,
                    command_id=command_id,
                    input_mode=input_mode,
                    input_path=input_path,
                    audio=audio_blocks_decoded,
                    files=files,
                    harness_injected=harness_injected,
                    owner_typed=owner_typed,
                    machine_input=machine_input,
                    delivery=delivery,
                    mesh_origin=mesh_origin,
                    _file_admission=_file_admission,
                    input_surface=input_surface,
                    location_device_id=location_device_id,
                    inline_ui=inline_ui,
                    on_screen=on_screen,
                )
            # A CALLER THAT ASKED NOT TO WAIT IS TOLD NOW, not after the turn
            # ahead of it. Queueing here would park this receipt behind every
            # command already in ``_prompt_queue`` -- the drain resolves
            # ``admitted`` only when it reaches this command, i.e. after the turn
            # in flight ENDS -- so the "refusal" ``wait_for_turn=False`` promises
            # would arrive a whole turn late. The phone's relay is the caller
            # that measured it: its ack is bounded at 15 s, so a prompt sent
            # mid-turn answered 504 for a message that later ran as a separate
            # turn. Both the relay (``mobile/daemon.py``'s prompt arm) and the
            # boot inbox drain answer this refusal by STEERING under the same
            # command id, which is the mid-turn channel; the identity is
            # released first so that steer can reserve it (see
            # ``CommandReservations.reject``).
            #
            # Checked AFTER the reservation, deliberately: a retry of an id that
            # already landed (as a prompt or as the steer this refusal led to)
            # must answer "already admitted" above, never be steered twice.
            # A queued-but-not-yet-streaming command counts as busy: that is the
            # drain's prelude window, and a steer queued there is taken by the
            # turn it is opening (``Session._ensure_steering_wake``).
            # ORDERING, intended: when the queue head is itself waiting out a
            # foreign turn (e.g. a job-result delivery), the refused message is
            # steered INTO that turn and so may be answered before a desktop
            # prompt that was sent earlier and is still queued — steer semantics
            # join the turn running now, they do not queue behind other input.
            from local_operator.session.errors import TURN_IN_FLIGHT, TurnInFlight

            self._refuse_admitted(command_id)
            raise TurnInFlight(TURN_IN_FLIGHT)
        if len(self._prompt_queue) >= MAX_QUEUED_PROMPTS:
            self._refuse_admitted(command_id)
            raise RuntimeError(
                f"prompt queue is full ({MAX_QUEUED_PROMPTS}); wait for an admitted turn to start"
            )
        if recover_attachment:
            # Nothing awaited on this route: the same owner is still idle and
            # eligible. Do not freeze a file ticket until attachment admission
            # succeeds, just as on the preflight path above.
            if pending_bound_team or held_placed_team:
                try:
                    if held_placed_team:
                        self._session._retry_held_team()
                    else:
                        self._session._retry_bound_team_for_admission()
                except ProfileRegistryUnavailable:
                    self._command_reservations.reject(command_id)
                    raise
            check_attachment(retry_standalone_agent=pending_standalone_agent)
            file_capture = admitted_ticket(
                self._session, text, command_id, _file_admission, harness_injected
            )
        self._maybe_name_conversation(text)
        admitted: asyncio.Future[None] = self._loop.create_future()
        completed = self._loop.create_future() if wait_complete else None
        command = _PromptCommand(
            command_id,
            text,
            blocks,
            admitted,
            completed,
            harness_injected,
            wait_for_turn,
            goal_context=_goal_context,
            input_mode=input_mode,
            input_path=input_path,
            audio=audio_blocks_decoded,
            documents=document_blocks_decoded,
            owner_typed=owner_typed,
            machine_input=machine_input,
            mesh_origin=dict(mesh_origin) if mesh_origin is not None else None,
            _file_capture=file_capture,
            input_surface=input_surface,
            location_device_id=location_device_id,
            inline_ui=inline_ui,
            on_screen=on_screen,
            admitted_monotonic=time.monotonic(),
        )
        position = len(self._prompt_queue) + 1
        legacy_prompt = "message_id" not in inspect.signature(self._session.prompt).parameters
        # Compatibility-only fake/third-party sessions predate durable
        # admission. Production Session exposes ``message_id`` and never takes
        # this early-receipt branch.
        if legacy_prompt:
            admitted.set_result(None)
        self._prompt_commands[command_id] = command
        self._prompt_queue.append(command)
        if self._prompt_drain_task is None or self._prompt_drain_task.done():
            self._prompt_drain_task = asyncio.ensure_future(self._drain_prompt_queue())
            self._prompt_drain_task.add_done_callback(self._observe_prompt_drain)
        # ACK is the durable transcript append, never insertion into this queue.
        #
        # SHIELDED, like ``completed`` two statements below and for the same
        # reason: this future is SHARED with the drain (and with any duplicate
        # sender awaiting it), so a plain ``await`` makes this caller's
        # cancellation destroy every other holder's admission — the state agent
        # review round 2 reproduced by cancelling a caller. The cancellation
        # still reaches THIS caller (``shield`` protects the future, not the
        # await), which is the honest outcome: this sender gave up, the message
        # it sent is unaffected.
        await asyncio.shield(admitted)
        if command.spooled_receipt is not None:
            # Durable successor-inbox handoff, NOT a transcript append here:
            # return the established spool receipt before waiting on `completed`
            # (which belongs to a local turn that will never run on this handle).
            return command.spooled_receipt
        self._command_reservations.accept(command_id)
        if completed is not None and not await asyncio.shield(completed):
            # A TYPED failure, so the caller can report "your message ran and the
            # turn failed" instead of reading it as an admission refusal. The
            # cause rides it: a caller with no cause gets the historical sentence
            # byte for byte (see ``FirstTurnFailed``).
            from local_operator.session.errors import FirstTurnFailed

            raise FirstTurnFailed(command.failure)
        if legacy_prompt and position > 1:
            return f"prompt queued ({position})"
        return "prompt admitted"

    def _bind_session_control(self) -> None:
        """Only a persistent owner can promise work beyond the requesting turn."""
        from local_operator.session.goal_judge import owns_the_session

        bind = getattr(self._session, "set_session_control", None)
        if not callable(bind) or not owns_the_session(self._session):
            return

        def loop(
            action: str,
            prompt: str | None,
            iterations: int | None,
            after_turn: Callable[[], Awaitable[bool]],
        ) -> dict[str, Any]:
            driver = self._loop_driver()
            if action == "start":
                if self._goal_judge is not None and self._goal_judge.in_flight:
                    raise ValueError("The standing goal judge is still active.")
                # A count is attached to this goal's life, not just its words.
                # Completing it retains the token; re-arming it mints a new one.
                identity = self._session.goal_token, self._session.goal_status
                state = driver.start(
                    str(iterations) if iterations is not None else "",
                    self._session.goal,
                    goal_override=prompt,
                    after_turn=after_turn,
                    current=lambda: self._goal_context_available()
                    and (
                        iterations is None
                        or identity == (self._session.goal_token, self._session.goal_status)
                    ),
                )
                # The reservation owns this turn's verdict even if /loop --stop
                # cancels its task before AgentEnd. Never fall back to a paid
                # standing-goal continuation on the very turn the user stopped.
                self._loop_reservation_generation = self._session.goal_turn_serial
                return state
            if action == "stop":
                driver.request_stop()
            return dict(driver.state)

        bind(
            available=lambda: self._goal_context_available() and self._goal_continuations_open,
            loop_revision=lambda: self._loop_driver().revision,
            loop=loop,
            notify=self._notify,
        )

    def _loop_driver(self):
        from local_operator.session.goal_loop import GoalLoop

        if self._goal_loop is None:

            async def prompt(text: str) -> None:
                self._loop_command_id = str(uuid.uuid4())
                try:
                    await self.prompt(
                        text,
                        command_id=self._loop_command_id,
                        wait_complete=True,
                        # A loop's own turn is HARNESS CHROME, on both of its
                        # modes: the count loop's ``LOOP_PROMPT`` and the
                        # goal-mode loop's ``LOOP_GOAL_PROMPT``. It is persisted
                        # as a user row so the transcript records why the
                        # conversation continued, and the structural stamp is
                        # what tells a front end it was never typed. Without it
                        # this route was the hole in that contract: the goal
                        # loop's text is recognised by NEITHER
                        # ``harness_chrome_prompts()`` NOR a producer-side
                        # recogniser, and ``docs/DESKTOP_API.md`` names "the goal
                        # loop's own prompt" as a row that must carry the marker
                        # — so it replayed on every surface as the user's own
                        # words (measured on a real session through this handle:
                        # the row read ``stamp=no, chrome-recognised=False``).
                        # The judge's continuation beside it is stamped for the
                        # same reason; this is the sibling the census found.
                        harness_injected=True,
                    )
                finally:
                    self._loop_command_id = None

            async def judge(text: str) -> str:
                from local_operator.harness.types import Message

                return await self._session.complete_aside([Message.user(text)])

            def changed(state: dict[str, Any]) -> None:
                store = getattr(self._session, "_frontend_state_store", None)
                if store is not None:
                    store.mutate(loop=state)
                self._notify()

            async def checkpoint() -> None:
                # A headless session need not have a frontend subscriber. Its
                # loop still owns durable progress, including the terminal
                # boundary that occurs AFTER the last turn-end checkpoint.
                store = getattr(self._session, "_frontend_state_store", None)
                transcript = getattr(self._session, "_transcript", None)
                if store is not None and transcript is not None:
                    await store.checkpoint(transcript)

            self._goal_loop = GoalLoop(prompt, judge, self._cancel_loop_turn, changed, checkpoint)
            store = getattr(self._session, "_frontend_state_store", None)
            if store is not None and store.state.loop:
                self._goal_loop.state = dict(store.state.loop)
        return self._goal_loop

    def _goal_context_available(self) -> bool:
        return not (
            self._disposing
            or self._draining
            or self._updating
            or self._retiring_cause
            or self._goal_stopping
        )

    def _goal_prompt_current(self, context: tuple[str, int]) -> bool:
        return (
            not (self._disposing or self._draining or self._updating or self._retiring_cause)
            and self._goal_continuations_open
            and not self._loop_owns_the_verdict()
            and self._session.goal_status == "active"
            and not self._session.goal_judge_state.held
            and (self._session.goal_token, self._session.goal_turn_serial) == context
        )

    def _goal_judge_driver(self):
        """The standing goal's judge — the sibling of :meth:`_loop_driver`.

        Built lazily and kept on the handle, because unlike a loop there is no
        TASK here to own: ``GoalJudge`` holds no long-lived work, so this object
        is only the policy's collaborator bundle and a restart has nothing to
        lose (read ``session/goal_judge.py``'s module docstring for why that is
        the design rather than an implementation detail).

        ``None`` when the session does not implement what this bundle READS —
        the judged-goal record's judge half, which is narrower than the whole
        record: the card's four mutators are not all reached from here, and a
        host that judges does not have to be able to delete anything. Refusing
        at the one place the bundle is built is what keeps an unguarded read off
        a duck-typed binding from becoming an exception inside a task nobody
        awaits: measured on this fleet as
        ``AttributeError: 'Slow' object has no attribute 'goal_judge_state'``
        raised out of ``rearm_on_resume``, failing two ``test_exec_mode`` cells
        (QA round 1, Q3).

        A PROBE on the two members rather than an ``isinstance`` against
        ``GoalRecordProtocol``: the runtime half of the feature is driven by
        doubles (``test_desktop_goal_judge``'s own is the example) that implement
        exactly what the judge reads, and demanding the card's surface of them
        would make the gate refuse a host that genuinely judges correctly. The
        names are on the protocol, so neither can be renamed out from under this
        without the guard in ``tests/unit/session/test_viewer_protocol.py``
        saying so.
        """
        from local_operator.session.goal_judge import GoalJudge, goal_stalled_notice

        if not callable(getattr(self._session, "note_goal_judge", None)):
            return None
        if getattr(self._session, "goal_judge_state", None) is None:
            return None

        if self._goal_judge is None:

            async def judge(text: str) -> str:
                from local_operator.harness.types import Message

                # ``complete_aside``: the off-the-record fork the TUI's own
                # ``_judge_goal`` uses. It reads the live conversation, writes
                # nothing to the transcript, runs no tools, and bills as an
                # aside — the judged goal must not enter the conversation it is
                # judging.
                return await self._session.complete_aside([Message.user(text)])

            async def prompt(text: str) -> None:
                # The continuation goes through the ORDINARY prompt queue, as a
                # task, so it is drained exactly like a user prompt, one turn at
                # a time. Nothing here opens a second concurrency path.
                #
                # ``wait_complete`` is what lets the judge await its own turn and
                # then judge it, and it must NOT be awaited from inside the drain:
                # the completion future is only resolved by that same drain, so
                # awaiting it there would deadlock. ``harness_injected`` is the
                # structural stamp that tells every front end this row is
                # harness chrome — the row is still persisted, and still
                # announced, but no surface paints it as the user's words. THAT
                # stamp, not a remembered id, is what distinguishes the judge's
                # turn from a user's; the command id is minted per call and
                # dropped with it (agent review round 2, MINOR-3: the id used to
                # be held on the handle and read by nothing).
                command_id = str(uuid.uuid4())
                try:
                    await self.prompt(
                        text,
                        command_id=command_id,
                        wait_complete=True,
                        harness_injected=True,
                        owner_typed=False,
                        _goal_context=(self._session.goal_token, self._session.goal_turn_serial),
                    )
                except BaseException:
                    # The judge never retries: it publishes `waiting` and re-arms
                    # at the next turn end with a NEW id, so nothing may keep this
                    # one reserved (agent review round 1, MINOR-2). The drain
                    # already releases a refused id itself; this stays as the
                    # judge's own guarantee rather than a dependency on that, and
                    # `reject` is a no-op for an id that already went durable or
                    # was never reserved.
                    self._command_reservations.reject(command_id)
                    raise

            def changed(fields: dict[str, Any]) -> None:
                # One writer for the judge's fields, so the journal and the frame
                # cannot disagree: ``note_goal_judge`` persists on TRANSITION and
                # republishes, and the driver only hands it what moved.
                self._session.note_goal_judge(**fields)
                self._notify()
                # THE STALL'S RECEIPT, and this callback is the seam every
                # published state already passes through — a goal that has
                # stopped being auto-continued looks to a user exactly like one
                # that is quietly waiting, so the transition owes an
                # announcement naming WHICH bound fired (design round 1, D2).
                # Emitted AFTER the state is journalled and published, so a
                # receipt never leads the fact it describes. One per entry, not
                # per publish: the helper returns a sentence only for the
                # transition itself (see its docstring), so the streak reset and
                # every other later frame stay silent.
                notice = goal_stalled_notice(fields)
                if notice is not None:
                    self._emit_notice(notice, "warning")

            def settled(reason: str) -> None:
                # The SAME call the user's own ``/goal --done`` makes: an ACHIEVED
                # verdict and a typed mark-done are one settle, and the only
                # difference is whose words the entry's reason carries.
                self._session.mark_goal_done(reason)
                self._notify()

            self._goal_judge = GoalJudge(
                judge=judge,
                prompt=prompt,
                changed=changed,
                settled=settled,
                goal=lambda: self._session.goal,
                status=lambda: self._session.goal_status,
                token=lambda: self._session.goal_token,
                serial=lambda: self._session.goal_turn_serial,
                judge_state=lambda: self._session.goal_judge_state,
                loop_running=self._loop_owns_the_verdict,
                continuations=lambda: self._goal_continuations_open,
                context_available=self._goal_context_available,
                recovery_idle=lambda: not self.is_conversationally_active(),
            )
        return self._goal_judge

    def _loop_owns_the_verdict(self) -> bool:
        """Whether a ``/loop`` driver owns this session's verdicts right now.

        The mutual exclusion the judge must never violate, answered as a PROBE
        rather than a latch: a loop that ends re-enables the goal judge with no
        bookkeeping, which a flag set at loop start could not promise.

        TWO signals, because a restart splits them. The live ``GoalLoop`` is
        authoritative while this process runs it; a session whose checkpoint
        says ``running``/``judging`` is one whose owner was REPLACED, and the
        relabel to ``interrupted`` at construction (below) is what makes that
        state readable as "not running" — a retained snapshot that still said
        ``running`` would otherwise suppress the judge on a goal nobody is
        driving.
        """
        driver = self._goal_loop
        if driver is not None and driver.running:
            return True
        store = getattr(self._session, "_frontend_state_store", None)
        state = getattr(store, "state", None)
        loop = getattr(state, "loop", None)
        if not isinstance(loop, dict):
            return False
        return loop.get("status") in {"running", "judging"}

    def _maybe_judge_goal(self, event: AgentEndEvent) -> None:
        """Judge the standing goal off a turn's end — triggers 1 and 2.

        SYNCHRONOUS, and every refusal inside it is a silent return: this runs on
        the event path, the judge is additive to it, and an instrument must never
        fail the thing it instruments. The whole decision (is there an active
        goal, is a loop running, is a judge already in flight) lives in the
        driver, so it cannot be applied here and forgotten on the other host.

        The one check that lives HERE is ownership, because it is about the
        session rather than about the goal: a handle wrapping a session whose loop
        runs somewhere else (a follower) must never judge (§3.2). A runtime handle
        normally owns a real ``Session`` and answers ``"this-process"``, so this
        is defensive rather than load-bearing on the shipped path — and it is one
        line rather than a comment precisely so that a host that ever wraps an
        attached session cannot silently start spending in it.

        ``AgentEndEvent``, not the base ``AgentEvent`` this was annotated with:
        the three fields read below (``error``/``aborted``/``generation``) exist
        only on the end event, and the caller already narrows with an
        ``isinstance`` check before calling here — so the base annotation was
        three pyright errors on a read the runtime guard had always made safe,
        not a latent bug. Naming the real type is what lets the type gate agree
        with the guard instead of having to be told to look away.
        """
        from local_operator.session.goal_judge import (
            owns_the_session,
            quiet_completion_accepted,
        )

        try:
            if quiet_completion_accepted(event) or not owns_the_session(self._session):
                return
            if event.generation and event.generation == self._loop_reservation_generation:
                return
            driver = self._goal_judge_driver()
            if driver is None:
                return
            driver.start_turn_end(
                error=bool(event.error),
                aborted=bool(event.aborted),
                serial=int(event.generation or 0),
            )
        except Exception:  # noqa: BLE001 — the event path never fails on the judge
            logger.debug("goal judge trigger failed", exc_info=True)

    async def _on_music_settled(self, receipt: Mapping[str, Any]) -> None:
        from local_operator.session.goal_judge import owns_the_session

        if owns_the_session(self._session):
            await self._supplements.on_music_settled(receipt)

    def _maybe_supplement(self, event: AgentEndEvent) -> None:
        """Schedule a turn supplement off a turn's end (docs/design/turn-supplements.md §2.1).

        SYNCHRONOUS and total, like :meth:`_maybe_judge_goal`: every refusal is a silent
        return and the work is a detached task, so the answer, the attention marker and the
        notifications always go out first. Ownership is checked here for the judge's reason:
        a follower must never spend or write.
        """
        from local_operator.session.goal_judge import (
            owns_the_session,
            quiet_completion_accepted,
        )

        try:
            if quiet_completion_accepted(event) or not owns_the_session(self._session):
                return
            loop_running = self._goal_loop is not None and bool(self._goal_loop.running)
            self._supplements.on_agent_end(event, goal_loop_running=loop_running)
        except Exception:  # noqa: BLE001 — the event path never fails on this feature
            logger.debug("supplement trigger failed", exc_info=True)

    def tick_goal_recovery(self) -> None:
        """Nudge the workload loop without making the serving heartbeat await it."""
        if self._goal_recovery_queued or self._loop.is_closed():
            return
        self._goal_recovery_queued = True

        def probe() -> None:
            try:
                self.rearm_goal_judge()
            except Exception:  # noqa: BLE001 — recovery probes must not break serving
                logger.debug("goal recovery probe failed", exc_info=True)
            finally:
                self._goal_recovery_queued = False

        try:
            self._loop.call_soon_threadsafe(probe)
        except RuntimeError:  # loop closed between the probe and the enqueue
            self._goal_recovery_queued = False

    def rearm_goal_judge(self) -> None:
        """Probe on boot and heartbeat, on the session's owning loop."""
        from local_operator.session.goal_judge import owns_the_session

        if (
            not self._goal_continuations_open
            or not self._goal_context_available()
            or not owns_the_session(self._session)
            or self.is_busy()
        ):
            return
        driver = self._goal_judge_driver()
        due = getattr(self._session, "goal_recovery_due", None)
        if driver is None or not driver.needs_rearm() or not callable(due) or not due():
            return
        task = asyncio.ensure_future(driver.rearm_on_resume())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    @_on_session_loop
    async def aida_reconcile_on_serve(self) -> None:
        """Serving-start trigger drain: consume a pending check-in before idle.

        The wake supervisor engages her runtime BECAUSE a trigger record is
        pending, and the record is consumed by her engine — but the engine's
        in-session seams (persist, config change, after-turn) can all be later
        than this boot, and a live-idle runtime is exactly the case the
        supervisor does not engage (the trigger design §3.1). ONE reconcile
        here closes that gap: the armed ``aida-trigger-*`` row lands while the
        runtime the record caused is still booting, so the check-in fires
        inside the same engagement.

        Cheap and safe for every session: the reconcile is gated on the
        session being hers, so every other session returns after the stats
        that gate already pays. Probed by ``runtime/server.py`` with
        ``getattr``, so a reduced host without this method simply skips it.
        """
        session = self._session
        if not getattr(session, "_aida_duty", False):
            return
        # Annotated explicitly: ``getattr`` with a default reads as ``Any``, and
        # a bare ``await reconcile()`` on it is a pyright error ("object is not
        # awaitable") even though the guard above proves callability.
        reconcile: Callable[[], Awaitable[Any]] | None = getattr(
            session, "_aida_reconcile_now", None
        )
        if not callable(reconcile):
            return
        await reconcile()

    def tick_aida_triggers(self) -> None:
        """Consume a newly written pending trigger record on a live-idle Aida runtime.

        Invoked from ``RuntimeServer._heartbeat_loop`` (every 15 s) so a pending
        trigger record written while Aida's runtime is already live and idle is
        picked up without waiting for a restart or an unrelated turn. Zero I/O
        for every non-Aida session (single attribute check); single-flight and
        idle-only for Aida (when busy, ``_aida_after_turn`` drains when the turn
        finishes).

        Anti-spam guard: if a clean reconcile leaves the exact same pending file
        revision ``(st_mtime_ns, st_size, st_ino)`` on disk (declined by pause/
        disable, or blocked at the 16-schedule cap), latch that revision so
        subsequent heartbeats do not re-run reconcile every 15 s. A transient
        reconcile failure (``False`` return or raised exception) stays unlatched
        so the next heartbeat retries. A newer merge replaces the file with a
        fresh stat key, and config/schedule changes reconcile through their own
        seams.
        """
        session = self._session
        if not getattr(session, "_aida_duty", False):
            return
        if (
            self._disposing
            or self._aida_trigger_drain_queued
            or self._loop.is_closed()
            or self.is_busy()
        ):
            return
        root = self._config_dir or getattr(session, "_config_dir", None)
        session_id = str(
            getattr(session, "session_id", "") or getattr(session, "_session_id", "") or ""
        )
        if root is None or not session_id:
            return
        from local_operator.aida import onboarding as aida_onboarding
        from local_operator.aida import state as aida_state
        from local_operator.wakes import triggers

        root_path = Path(root)
        path = triggers.pending_path(root_path, session_id)
        try:
            st = path.stat()
            trigger_stat_key: tuple[int, int, int] | None = (st.st_mtime_ns, st.st_size, st.st_ino)
        except OSError:
            self._aida_trigger_seen_stat = None
            trigger_stat_key = None

        onboarding_path = aida_state.onboarding_path(root_path)
        try:
            ob_st = onboarding_path.stat()
            onboarding_stat_key: tuple[int, int, int] | None = (
                ob_st.st_mtime_ns,
                ob_st.st_size,
                ob_st.st_ino,
            )
        except OSError:
            self._aida_onboarding_seen_stat = None
            onboarding_stat_key = None

        trigger_changed = (
            trigger_stat_key is not None and trigger_stat_key != self._aida_trigger_seen_stat
        )
        onboarding_changed = (
            onboarding_stat_key is not None
            and onboarding_stat_key != self._aida_onboarding_seen_stat
        )
        onboarding_armable_now = False
        if onboarding_stat_key is not None:
            attended_fn = getattr(session, "_aida_greeting_may_land", None)
            may_check = onboarding_changed or (callable(attended_fn) and attended_fn())
            if may_check:
                try:
                    onboarding_armable_now = aida_onboarding.greeting_armable(root_path)
                except Exception:  # noqa: BLE001
                    onboarding_armable_now = False

        if not (trigger_changed or onboarding_armable_now):
            if onboarding_changed and onboarding_stat_key is not None:
                self._aida_onboarding_seen_stat = onboarding_stat_key
            return
        reconcile: Callable[[], Awaitable[Any]] | None = getattr(
            session, "_aida_reconcile_now", None
        )
        if not callable(reconcile):
            return
        self._aida_trigger_drain_queued = True

        async def _run() -> None:
            try:
                # Exclude this task itself from the busy check: ``_enqueue``
                # registers it in ``_background_tasks`` so teardown awaits it,
                # and calling ``self.is_busy()`` directly would always see our
                # own running task and self-deadlock before reconcile ran.
                current = asyncio.current_task()
                if self._disposing or self.is_busy(_exclude_task=current):
                    return
                result = await reconcile()
                if result is False:
                    return
                if trigger_stat_key is not None:
                    try:
                        post = path.stat()
                    except OSError:
                        self._aida_trigger_seen_stat = None
                    else:
                        post_key = (post.st_mtime_ns, post.st_size, post.st_ino)
                        self._aida_trigger_seen_stat = (
                            trigger_stat_key if post_key == trigger_stat_key else None
                        )
                if onboarding_stat_key is not None:
                    try:
                        ob_post = onboarding_path.stat()
                    except OSError:
                        self._aida_onboarding_seen_stat = None
                    else:
                        ob_post_key = (ob_post.st_mtime_ns, ob_post.st_size, ob_post.st_ino)
                        self._aida_onboarding_seen_stat = ob_post_key
            except Exception:  # noqa: BLE001 — trigger drain must never break serving
                logger.debug("aida trigger heartbeat drain failed", exc_info=True)
            finally:
                self._aida_trigger_drain_queued = False

        def _enqueue() -> None:
            if self._disposing or self.is_busy():
                self._aida_trigger_drain_queued = False
                return
            try:
                task = asyncio.ensure_future(_run())
            except RuntimeError:
                self._aida_trigger_drain_queued = False
                return
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

        try:
            self._loop.call_soon_threadsafe(_enqueue)
        except RuntimeError:  # loop closed between the stat and the enqueue
            self._aida_trigger_drain_queued = False

    @_on_session_loop
    async def run_headless_prompt(self, text: str, *, owner_typed: bool = True) -> bool:
        """Submit through the owner queue so live viewers cannot race exec.

        Returns whether the turn completed, rather than raising on failure. A
        provider error arrives as an EVENT, so the renderer already reports the
        provider's own message and owns the exit code; raising on top of that
        would replace a real diagnosis with a generic queue message. Returning
        the outcome still lets the caller fail the run when the turn raised
        without ever emitting an error event. The goal loop takes the raising
        path (:meth:`prompt` directly) because it must stop iterating.
        """
        self._last_prompt_failure = ""
        try:
            await self.prompt(
                text,
                command_id=str(uuid.uuid4()),
                wait_complete=True,
                owner_typed=owner_typed,
                # Only this exec entry point receives the agent-shell bit
                # from exec_session.submit. Elsewhere a non-owner prompt can
                # be a person on a phone or peer, including in this runtime.
                machine_input=not owner_typed,
                # Headless exec runs in the owner's own process: a local admission.
                _file_admission=_file_admission_for("local", (), "prompt"),
            )
            return True
        except RuntimeError:
            logger.debug("headless turn did not complete", exc_info=True)
            return False

    @property
    def last_prompt_failure(self) -> str:
        """Why the last admitted turn failed, or "" — see the drain's handler."""
        return self._last_prompt_failure

    @_on_session_loop
    async def run_headless_loop(self, *, count: int | None, goal: str | None) -> bool:
        """Await the same owner-local driver used by /loop, not another runner."""
        driver = self._loop_driver()
        driver.start(
            str(count) if count is not None else "", self._session.goal, goal_override=goal
        )
        assert driver.task is not None
        try:
            await driver.task
        finally:
            if driver.running:
                await driver.cancel()
        if driver.state.get("status") == "cancelled":
            raise asyncio.CancelledError
        return driver.state.get("status") in {"completed", "achieved"}

    @_on_session_loop
    async def close_goal_continuations(self) -> None:
        """Make this runtime's goal judge verdict-only: it admits no continuation.

        For a HEADLESS run (``lop exec``), called before its first turn. The
        judge fires at every turn end, including the run's own, so a gate closed
        only at teardown lost the race whenever the verdict came back first. The
        judge then admitted a continuation, and a CONTINUE chain has no turn
        limit, so it would spend turns the command never asked for. exec's
        explicit continuation mechanism is ``--loop``, and the judge already
        defers to a running loop, so in exec the judge only RECORDS verdicts.
        A long-lived runtime never calls this and keeps the full chain.
        """
        self._goal_continuations_open = False
        disable = getattr(self._session, "disable_goal_recovery", None)
        if callable(disable):
            disable()

    @_on_session_loop
    async def settle_goal_judge_headless(self) -> None:
        """A headless run's end: let the judge in flight finish its verdict.

        ``lop exec --goal`` schedules the judge at its last turn end and then
        tears down. Without this the verdict was usually still in flight at
        dispose: a paid provider call whose answer was dropped, a record left at
        `judging`, and the same verdict bought again on the next ``--resume``.

        The exec contract, with :meth:`close_goal_continuations`: the run WAITS
        for that one verdict (bounded by ``HEADLESS_JUDGE_SETTLE_S``) and admits
        no continuation. ACHIEVED marks the goal done. CONTINUE is recorded as
        `waiting` with its reason, and the goal is pursued the next time the
        session runs a turn. The gate is closed here as well, so a host that
        skipped the start-of-run call still cannot start a turn behind the
        teardown.
        """
        self._goal_continuations_open = False
        driver = self._goal_judge
        if driver is not None:
            await driver.settle()

    @_on_session_loop
    async def cancel_headless_loop(self) -> None:
        if self._goal_loop is not None:
            await self._goal_loop.cancel()

    def _cancel_loop_turn(self) -> None:
        # Another frontend may have queued a manual turn before this iteration.
        # Cancelling automation must not abort that unrelated turn or leave its
        # own queued iteration behind to run after the cancelled driver exits.
        for command in list(self._prompt_queue):
            if command.command_id != self._loop_command_id:
                continue
            if command.command_id == self._active_prompt_command_id:
                self._session.abort()
            else:
                self._prompt_queue.remove(command)
                self._prompt_commands.pop(command.command_id, None)
                self._command_reservations.reject(command.command_id)
                if not command.admitted.done():
                    command.admitted.set_result(None)
                if command.completed is not None and not command.completed.done():
                    command.completed.set_result(False)
            return

    def _observe_prompt_drain(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        try:
            task.exception()
        except asyncio.CancelledError:
            return
        # The record's ``busy`` bit must settle when the LAST turn settles,
        # and the fold's events cannot say that: the final AgentEndEvent is
        # emitted while ``_is_streaming`` is still True (the pipeline resets
        # it in a ``finally`` after the loop returns), so the last
        # event-driven publish carries True and nothing after it fires.
        # Round 2 (U6) measured the consequence — a session that had fully
        # unwound kept reading ``busy=True`` until the next event. The drain
        # task's completion is the one moment that is by definition after
        # every turn it ran.
        self._publish_busy()

    def _name_in_flight(self) -> bool:
        """Whether a naming/heal task started through ``_spawn_name_worker`` runs."""
        task = self._name_task
        return task is not None and not task.done()

    def _first_name_still_wanted(self) -> bool:
        if getattr(self, "_disposing", False):
            return False
        state = getattr(self._session, "conversation_name_state", None)
        if state is not None and bool(getattr(state, "user_set", False)):
            return False
        current = getattr(self._session, "conversation_name", "") or ""
        return not str(current).strip()

    def _heal_still_wanted(self) -> bool:
        """Heal may run only while the standing label is still OUR fallback/empty."""
        if getattr(self, "_disposing", False) or not self._name_heal_text:
            return False
        state = getattr(self._session, "conversation_name_state", None)
        if state is not None and bool(getattr(state, "user_set", False)):
            return False
        current = getattr(self._session, "conversation_name", "") or ""
        # Only our stored fallback (or an empty slot when fallback was unusable)
        # may be upgraded; a different title from another writer is never clobbered.
        return not current or current == self._name_heal_title

    def _clear_name_heal(self) -> None:
        self._name_heal_text = ""
        self._name_heal_title = ""

    def _cancel_name_retry_timer(self) -> None:
        timer = self._name_retry_timer
        self._name_retry_timer = None
        self._name_retry_kind = ""
        if timer is not None and timer is not asyncio.current_task() and not timer.done():
            timer.cancel()

    def _cancel_name_tasks(self) -> None:
        self._cancel_name_retry_timer()
        worker = self._name_task
        if worker is not None and not worker.done():
            worker.cancel()

    def _arm_name_retry_timer(self, kind: str, delay: float) -> None:
        if getattr(self, "_disposing", False):
            return
        existing = self._name_retry_timer
        if existing is not None and not existing.done():
            if self._name_retry_kind == kind:
                return
            self._cancel_name_retry_timer()
        self._name_retry_kind = kind
        task = asyncio.create_task(self._run_name_retry_timer(kind, delay))
        self._name_retry_timer = task
        task.add_done_callback(self._on_name_retry_timer_done)

    async def _run_name_retry_timer(self, kind: str, delay: float) -> None:
        await asyncio.sleep(max(0.0, delay))
        if self._name_retry_timer is asyncio.current_task():
            self._name_retry_timer = None
            self._name_retry_kind = ""
        if getattr(self, "_disposing", False):
            return
        self._spend_name_retry(kind)

    @staticmethod
    def _on_name_retry_timer_done(task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.warning("conversation naming retry timer failed", exc_info=error)

    def _on_name_task_done(self, task: asyncio.Task[None]) -> None:
        error = None if task.cancelled() else task.exception()
        if error is not None:
            logger.warning("conversation naming task raised", exc_info=error)
        if self._name_task is not task:
            # A new prompt or route change already spent the retry. Only the
            # current worker owns the opener's retry state.
            return
        self._name_task = None
        if task.cancelled():
            self._next_name_candidate = ""
            # Teardown/external cancellation never reschedules a retry.
            self._name_requested = False
            return
        if error is not None:
            self._name_requested = False
        if getattr(self, "_disposing", False):
            return
        self._reschedule_name_retries()
        if not self._pending_name_text:
            # Keep the candidate across attempts, not past a settled opener.
            self._next_name_candidate = ""

    def _reschedule_name_retries(self) -> None:
        """Arm (or retire) the single retry timer from post-attempt state.

        Called only AFTER a worker task has finished so the next timer can never
        observe its own predecessor as still in flight — even when a test patches
        backoff delays to ``0.0``.
        """
        if getattr(self, "_disposing", False):
            return
        if not self._first_name_still_wanted():
            # First-name retries are only for an unnamed session — but a stored
            # fallback title ALSO makes this false while heal is exactly what
            # owns upgrading that label, so never clear heal from this branch.
            self._pending_name_text = ""
        if self._pending_name_text and self._name_heal_text:
            # A fallback landed: heal owns the upgrade, never both phases.
            self._pending_name_text = ""
        if self._pending_name_text:
            if self._name_attempts < 1 + len(_NAME_RETRY_DELAYS_S) and _NAME_RETRY_DELAYS_S:
                delay = _NAME_RETRY_DELAYS_S[
                    min(max(0, self._name_attempts - 1), len(_NAME_RETRY_DELAYS_S) - 1)
                ]
                self._arm_name_retry_timer("first", delay)
            else:
                # Budget exhausted: clear cleanly, no lingering retry state.
                self._pending_name_text = ""
                self._cancel_name_retry_timer()
        elif self._name_heal_text:
            if (
                self._heal_still_wanted()
                and self._name_heal_attempts < len(_NAME_HEAL_RETRY_DELAYS_S)
                and _NAME_HEAL_RETRY_DELAYS_S
            ):
                delay = _NAME_HEAL_RETRY_DELAYS_S[
                    min(self._name_heal_attempts, len(_NAME_HEAL_RETRY_DELAYS_S) - 1)
                ]
                self._arm_name_retry_timer("heal", delay)
            else:
                self._clear_name_heal()
                self._cancel_name_retry_timer()
        else:
            self._cancel_name_retry_timer()

    def _spend_name_retry(self, kind: str) -> bool:
        """Spend one budgeted retry synchronously, coalesced against timer and worker.

        Runs on the loop with NO ``await`` between the in-flight check, cancelling
        a pending timer, incrementing the attempt count and spawning the worker —
        so a timer expiry and ``_on_turn_settled`` in the same tick can NEVER both
        spend an attempt or run naming calls concurrently.
        """
        if getattr(self, "_disposing", False) or self._name_in_flight():
            return False
        self._cancel_name_retry_timer()
        if kind == "heal":
            if not self._name_heal_text:
                return False
            if not self._heal_still_wanted():
                self._clear_name_heal()
                return False
            if self._name_heal_attempts >= len(_NAME_HEAL_RETRY_DELAYS_S):
                self._clear_name_heal()
                return False
            text = self._name_heal_text
            self._name_heal_attempts += 1
            self._spawn_name_worker(text, heal=True)
            return True
        if not self._pending_name_text:
            return False
        if not self._first_name_still_wanted():
            self._pending_name_text = ""
            return False
        if self._name_attempts >= 1 + len(_NAME_RETRY_DELAYS_S):
            self._pending_name_text = ""
            return False
        text = self._name_opener_text or self._pending_name_text
        self._name_attempts += 1
        self._spawn_name_worker(text, heal=False)
        return True

    def _maybe_retry_pending_name(self) -> None:
        self._spend_name_retry("first")

    def _maybe_name_conversation(self, text: str) -> None:
        """Name a still-unnamed conversation from its first substantive human row.

        ``text`` is collapsed through ``user_row_text`` so a ``$skill`` payload
        titles from the typed line rather than the SKILL.md body, and low-signal
        greetings are skipped before touching any latch. In-flight dedupe keeps
        repeated triggers for the same unnamed session harmless no-ops.
        """
        from local_operator.session import naming

        text = user_row_text(text)
        if getattr(self, "_disposing", False) or naming.is_low_signal(text):
            return
        state = getattr(self._session, "conversation_name_state", None)
        user_set = bool(getattr(state, "user_set", False)) if state is not None else False
        existing = getattr(self._session, "conversation_name", "") or ""
        if user_set or str(existing).strip():
            # Already named (a restored/generated title, or a human rename).
            self._pending_name_text = ""
            if str(existing).strip():
                self._name_requested = True
            return
        if not self._name_opener_text:
            self._name_opener_text = text
        # Wear the opener on the phone immediately — same stand-in the TUI
        # band shows — so the list/header are not "untitled" for the whole
        # first turn. ONLY while there is no stored conversation_name and no
        # provisional label already set, never over user_set, and NEVER written
        # through ``session.set_conversation_name`` (precedence gate).
        projection_name = (
            getattr(getattr(self._fold, "projection", None), "conversation_name", "") or ""
        )
        label = naming.provisional_title(text)
        if label and not projection_name and not user_set and not existing:
            self._fold.set_state(conversation_name=label)
            self._notify()
            try:
                from local_operator.analytics import get_recorder
                from local_operator.analytics.store import SESSION_NAME_RANK_PROVISIONAL

                session_id = str(getattr(self._session, "session_id", "") or "")
                if session_id:
                    get_recorder().note_session_name(
                        session_id, label, rank=SESSION_NAME_RANK_PROVISIONAL
                    )
            except Exception:  # noqa: BLE001 — analytics is best-effort
                logger.debug("analytics: provisional name mirror failed", exc_info=True)
        # During backoff the arriving prompt itself spends the retry below.
        # Save it first in case the retried opener turns out to have no topic.
        in_flight = self._name_in_flight()
        if (
            (in_flight or self._pending_name_text)
            and text != self._name_opener_text
            and not self._next_name_candidate
        ):
            self._next_name_candidate = text
        if in_flight or self._name_requested:
            return
        if self._pending_name_text:
            # A later substantive human prompt is also an immediate retry trigger.
            self._spend_name_retry("first")
            return
        if self._name_attempts >= 1 + len(_NAME_RETRY_DELAYS_S):
            return
        self._name_attempts += 1
        self._spawn_name_worker(self._name_opener_text or text, heal=False)

    def _spawn_name_worker(self, text: str, *, heal: bool = False) -> None:
        """Run one naming attempt as a strongly referenced detached task.

        Kept on ``_name_task`` (outside ``_background_tasks``) so ``is_busy`` does
        not count a decorative model call as conversation work. In-flight guard
        prevents concurrent naming calls even for direct callers.
        """
        if getattr(self, "_disposing", False) or self._name_in_flight():
            return
        if not heal:
            self._name_requested = True
        task = asyncio.create_task(self._name_conversation_worker(text, heal=heal))
        self._name_task = task
        task.add_done_callback(self._on_name_task_done)

    async def _name_conversation_worker(self, text: str, *, heal: bool = False) -> None:
        """Run one bounded acceptance attempt and settle title + retry state.

        The ENTIRE body (auto-tag intent/contract read and ``auto_tag.settle``
        included) sits inside ``try``: an unexpected exception logs at WARNING,
        releases ``_name_requested`` and leaves ``_pending_name_text`` armed so
        the bounded retry ladder still gets its turn instead of wedging the
        latch forever.
        """
        from local_operator.session import naming

        acceptance: Any = None
        try:
            # Auto-tagging is a FIRST-NAME path only; the heal upgrades a fallback
            # whose intent the original attempt already settled (or kept).
            intent = None if heal else self._auto_tag_intent()
            tag_contract = None
            if intent is not None:
                from local_operator.session import auto_tag

                tag_contract = await asyncio.to_thread(auto_tag.live_contract, intent.root)
            acceptance = await naming.generate_title_acceptance(
                text,
                self._session.complete_once,
                fit_check=getattr(self._session, "title_fit_check", None),
                tag_contract=tag_contract,
            )
            if intent is not None and acceptance.title:
                from local_operator.session import auto_tag

                await asyncio.to_thread(auto_tag.settle, intent, acceptance.tags)
        except asyncio.CancelledError:
            if not heal:
                self._name_requested = False
            raise
        except Exception:  # noqa: BLE001 — naming is decoration; never fail a turn
            logger.warning("mobile conversation naming failed", exc_info=True)
            acceptance = None
            if not heal:
                self._name_requested = False
                if not self._name_heal_text:
                    self._pending_name_text = self._name_opener_text or text
            return

        state = getattr(self._session, "conversation_name_state", None)
        user_set = bool(getattr(state, "user_set", False)) if state is not None else False
        existing = getattr(self._session, "conversation_name", "") or ""
        if user_set:
            # A human named it while the call was in flight: retire every latch.
            self._pending_name_text = ""
            self._clear_name_heal()
            if not heal:
                self._name_requested = True
            return
        if heal:
            if acceptance.no_topic:
                self._clear_name_heal()
                return
            if acceptance.tier == naming.TIER_GENERATED and acceptance.title:
                current = getattr(self._session, "conversation_name", "") or ""
                # Replace ONLY our own standing fallback (or an empty slot) —
                # never a title another writer stored meanwhile.
                if not current or (self._name_heal_title and current == self._name_heal_title):
                    self._session.set_conversation_name(acceptance.title, user_set=False)
                    self._publish_name()
                self._clear_name_heal()
            # Non-generated heal outcome (429, timeout, unfit): KEEP
            # ``_name_heal_text`` — the bounded heal budget retries it.
            return

        if existing:
            # Someone else named it while this attempt was in flight.
            self._pending_name_text = ""
            self._name_requested = True
            return

        if acceptance.no_topic:
            # <title/> is a successful classification, not a provider outage.
            # No timer, route change or turn boundary should replay this opener.
            self._name_requested = False
            self._pending_name_text = self._name_opener_text = ""
            self._name_attempts = 0
            candidate, self._next_name_candidate = self._next_name_candidate, ""
            if candidate:
                # Re-enter only after this worker has released its in-flight slot.
                self._loop.call_soon(self._maybe_name_conversation, candidate)
            return
        title = acceptance.title or ""
        opener = self._name_opener_text or text
        if acceptance.tier == naming.TIER_FALLBACK:
            # Store the clean opener fallback immediately so disk ``title.json``
            # and header/sidebar get a readable label right away, and arm the
            # bounded heal budget against that exact standing label.
            stored = ""
            if title:
                stored = self._session.set_conversation_name(title, user_set=False)
            self._publish_name()
            self._pending_name_text = ""
            self._name_heal_text = opener
            self._name_heal_title = stored or title
            self._name_heal_attempts = 0
            self._name_requested = True
            return
        if acceptance.tier == naming.TIER_GENERATED and title:
            self._session.set_conversation_name(title, user_set=False)
            self._publish_name()
            self._pending_name_text = ""
            self._clear_name_heal()
            self._name_attempts = 0
            self._name_requested = True
            return
        # Failed/empty first-name attempt: release latch and schedule
        # a bounded retry (timer, turn-settled, prompt or route change).
        self._name_requested = False
        self._pending_name_text = opener

    def _auto_tag_intent(self) -> Any:
        """The child's fork-time auto-tag intent, or ``None`` when not asked for.

        Read from the session's OWN store, the same root the fork branch lands
        a clone in (:func:`_fork_store`): the desktop route writes the sidecar
        beside the child it created, so a runtime served out of another store
        must look there rather than at this process's default root. The
        sidecar is READ, not spent — :func:`auto_tag.settle` clears it only
        after the naming attempt that accepted a title, which leaves a failed
        call's intent for the next prompt's naming retry.

        This ONE read stays on the loop deliberately. It is a bounded read of
        a sub-kilobyte sidecar, and the first-name worker's latency is pinned
        by the serving tests' loop-turn budget: a ``to_thread`` hop here delays
        the title by a full thread round trip even on the no-intent path. The
        registry read (``auto_tag.live_contract``) is the unbounded one and
        stays off the loop.
        """
        from local_operator.session import auto_tag

        session_id = str(getattr(self._session, "session_id", "") or "")
        if not session_id:
            return None
        root = self._config_dir or _fork_store(self._session)
        return auto_tag.read(root, session_id)

    def _maybe_heal_name(self) -> None:
        """Spend one budgeted Tier 3 self-heal at a completed turn, if armed.

        Driven by BOTH ``_on_turn_settled`` and the backoff timer, coalesced via
        the in-flight task and single timer slot (see ``_spend_name_retry``).
        ``_name_heal_text`` survives a failed sample so one 429/timeout does not
        freeze the opener label; it is cleared only when a ``TIER_GENERATED``
        heal lands, budget exhausts, ``user_set`` lands, another title replaces
        the fallback, or dispose begins.
        """
        self._spend_name_retry("heal")

    async def _await_turn_lock_free(self) -> None:
        """Wait out a turn this queue did not open before handing it the head.

        ``Session.prompt`` REFUSES outright (``TurnInFlight``) when its turn lock
        is held, and this queue is not the only thing that takes that lock: a
        background job's result delivery, a peer wake, a scheduled wake, a resume
        catch-up (all ``Session._prompt_messages``) and an on-demand compaction
        do too. A prompt this queue had already ACCEPTED was therefore failed
        after admission whenever one of those won the race to the lock — a
        desktop send answered 503, and before the reservation fix its same-id
        retry was reported admitted without ever landing (QA on PR #1528,
        Q1-5, and the "prompt failed after admission … TurnInFlight" log line).
        The accepted prompt has to wait its turn exactly as it waits behind a
        prompt queued ahead of it here.

        ACQUIRED AND RELEASED, not polled: the lock's own FIFO is the event, so
        this wakes the moment the holder (and anything queued before this wait)
        lets go. Holding it for no work is harmless. What makes the hand-off
        sound is that the caller's ``Session.prompt`` probe then runs with NO
        await in between — a coroutine's body runs synchronously up to its first
        suspension — so the probe sees the lock free; a wake that queued behind
        this wait is then ahead of the prompt's own ``acquire``, which waits
        rather than refusing.

        WHAT THIS DOES NOT PROMISE: this is not "an admitted prompt cannot fail".
        ``Session.prompt`` re-checks ``_is_streaming`` once it holds the lock,
        and its ``@path`` expansion awaits outside it — an approval card parked
        on a person is enough for a turn to start and finish in that gap — so the
        refusal is still reachable. What covers it is the release of the id on
        failure, which is what makes the retry admit; the probe's own verdict is
        attributed per turn for the same reason (see ``observe_end``).

        THE FAIRNESS RELIED ON: CPython's ``Lock.acquire`` wakes waiters FIFO
        and its uncontended fast path is guarded by
        ``all(w.cancelled() for w in self._waiters)``, so a waiter this wait has
        woken is not jumped by the next caller. A future interpreter that took
        the fast path with a woken waiter would let the prompt overtake it — a
        fairness loss, never a refusal, because the probe would still find the
        lock free.

        A session without the lock (a reduced double, a third-party protocol
        host) keeps the historical behaviour of refusing at the probe.
        Cancellation (``dispose``) propagates, and ``asyncio.Lock`` hands the
        lock on for a cancelled waiter.
        """
        lock = getattr(self._session, "_turn_lock", None)
        if isinstance(lock, asyncio.Lock) and lock.locked():
            async with lock:
                pass

    def _explicitly_user_stopped(self) -> bool:
        """Positive evidence the user stopped the turn/session since admission.

        ``_session_stop_noted`` is set by ``note_session_stop()`` and never
        cleared (session-ending ``/stop`` / ``lop stop``); ``_deliberate_stop_noted``
        is set by a person's turn stop and reset when a new prompt begins, so
        together they distinguish "user stopped after this prompt" from "an
        earlier stop, then the user typed again". Never wake such a session.
        """
        return bool(
            getattr(self._session, "_session_stop_noted", False)
            or getattr(self._session, "_deliberate_stop_noted", False)
        )

    async def _spool_queued_prompt_command(self, command: _PromptCommand) -> str | None:
        """Durably hand one undelivered queued prompt to the successor inbox.

        Returns ``SPOOL_RECEIPT_PROMPT`` ONLY once the spool write succeeded and
        this handle's pre-durable reservation is released (so ``_run_owner_prompt``
        is not held out by ``_reserved_by_owner`` forever). Returns ``None``
        without touching ``command.admitted`` when spooling is unsafe or failed:
        audio bytes cannot ride ``InboxLine``, an explicit user stop must never
        be woken, or the command is already durable/spooled. Harness/judge
        continuations are NEVER spooled as SOURCE_USER owner prompts: the judge
        publishes ``waiting`` and re-arms at the next turn end with a fresh id.
        """
        if command.harness_injected or command.goal_context is not None:
            return None

        from local_operator.session.runtime.inbox import (
            SOURCE_USER,
            SPOOL_RECEIPT_PROMPT,
        )

        command_id = command.command_id
        if not command_id or command_id in self._spooled_command_ids or command.audio:
            return None
        if command.admitted.done():
            # Either already durable/admitted or already terminally failed.
            return None
        has_admitted = getattr(self, "has_admitted_command", None)
        try:
            if callable(has_admitted) and has_admitted(command_id):
                return None
        except Exception:  # noqa: BLE001 — unknown index is deduped at delivery too
            pass
        if self._explicitly_user_stopped():
            return None
        sender = _owner_sender(
            command.owner_typed, command.input_surface, machine_input=command.machine_input
        )
        try:
            image_refs, file_refs = await self._stage_refs_for_successor(
                command.images or [], command.documents or []
            )
            receipt = await self._spool_for_successor(
                command.text,
                mode="mailbox",
                wake=True,
                sender=sender,
                source=SOURCE_USER,
                command_id=command_id,
                harness_injected=command.harness_injected,
                inline_ui=command.inline_ui,
                mesh_origin=command.mesh_origin,
                image_refs=image_refs,
                file_refs=file_refs,
                input_mode=command.input_mode or "",
                input_path=command.input_path or "",
                raise_reader=True,
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — caller falls back to terminal failure
            logger.warning(
                "could not spool undelivered queued prompt %s", command_id, exc_info=True
            )
            return None
        self._spooled_command_ids.add(command_id)
        self._command_reservations.reject(command_id)
        command.spooled_receipt = receipt or SPOOL_RECEIPT_PROMPT
        if not command.admitted.done():
            command.admitted.set_result(None)
        return command.spooled_receipt

    async def _drain_prompt_queue(self) -> None:
        """Run admitted ordinary prompts in owner order, one safe turn at a time.

        Accepted input remains in memory until its turn reaches Session.prompt;
        only that call emits the user row and persists it, giving every viewer
        one shared projection row rather than one optimistic echo per producer.
        """
        while self._prompt_queue:
            command = self._prompt_queue[0]
            self._active_prompt_command_id = command.command_id
            succeeded = False
            emitted_failure = False

            def own_turn_has_started() -> bool:
                """Is the turn emitting on this bus THIS command's own turn?

                YES exactly when this command's admission is durable, and that is
                an invariant rather than a heuristic: ``Session.prompt`` resolves
                the caller's ``admitted`` future at the append point, which is
                INSIDE the turn and under its lock, and that turn holds the lock
                until it ends. So from the moment admission lands, every event on
                this session's bus belongs to this command's turn — and before it
                lands, none do: the drain's wait (``_await_turn_lock_free``) is
                precisely the window in which a turn this queue did NOT open is
                the one running.

                Read as ``admitted.done()`` rather than through a callback, so
                there is no scheduling gap between the fact and the reading, and
                no generation to latch: a stored generation would go stale in
                the very window it was meant to guard (a future callback that
                runs only after a foreign turn started would latch THAT turn).

                A host that resolves ``admitted`` at queue time (the legacy
                branch below, whose sessions predate the durable seam) is
                attributable from the start and keeps its historical all-events
                reading, so no reduced or third-party host loses its verdict.
                """
                #
                # A CANCELLED future reads as "not ours" and is checked BEFORE
                # ``exception()``, which RAISES ``CancelledError`` on a cancelled
                # future — a ``BaseException``, so ``Session._emit``'s per-handler
                # ``except Exception`` cannot contain it and it left the fan-out
                # into whichever turn was emitting: the running turn truncated at
                # its first event, the prompt drain cancelled, and nothing
                # reported (agent review round 2, MAJOR-1). The shields below
                # remove the state from the handle's own waiters; this order is
                # what keeps the gate safe for any other, and it is the reason the
                # two are not redundant.
                if not command.admitted.done() or command.admitted.cancelled():
                    return False
                return command.admitted.exception() is None

            def observe_end(event: AgentEvent) -> None:
                nonlocal emitted_failure
                from local_operator.harness.types import (
                    AgentEndEvent,
                    ToolExecutionEndEvent,
                )

                if not own_turn_has_started():
                    # ONLY THIS COMMAND'S OWN TURN MAY MOVE EITHER VERDICT, and
                    # the gate is load-bearing rather than tidy: the subscription
                    # below is installed BEFORE ``_await_turn_lock_free``, so a
                    # turn this command did not open — a job-result delivery, a
                    # wake, a catch-up — had its terminal event read as this
                    # command's failure. A queued ``lop exec`` turn that ran,
                    # landed and ended clean was reported failed by the delivery
                    # turn's error (agent review round 1, MAJOR-1, reproduced in
                    # ``test_a_turn_that_failed_during_the_wait_is_not_this_commands_failure``),
                    # and the waited-out turn's tool boundary was noted against
                    # this command's journal note through the same subscription.
                    return
                if isinstance(event, AgentEndEvent) and (event.error or event.aborted):
                    emitted_failure = True
                    # THE CAUSE, KEPT FOR THE WAITING CALLER (see
                    # ``_PromptCommand.failure``): the verdict alone cannot say
                    # whether a model refused, a login expired, or a provider was
                    # down, and those need different actions from the person.
                    if event.error:
                        command.failure = str(event.error)
                # The last COMPLETED tool boundary, recorded while the turn is
                # still running: a turn that is killed never reaches its close,
                # and "which boundary it last completed" is what keeps the
                # successor's agent from acting on a step it only remembers
                # starting. Same subscription as the failure probe above rather
                # than a second one, so the two cannot disagree about the turn.
                #
                # COVERAGE, stated because it is partial: this subscription
                # exists for the turns THIS queue runs (the user's prompt, peer
                # deliveries, the goal loop, headless exec). A turn opened by a
                # wake or a resume catch-up runs through the session's own
                # pipeline and leaves the field empty, which reads honestly as
                # "no boundary completed" rather than as a boundary that did.
                elif isinstance(event, ToolExecutionEndEvent):
                    self._note_turn_boundary(event.tool_name)

            # Session.prompt reports provider errors as events, not exceptions.
            # Queue completion must reflect that terminal result; otherwise a
            # goal loop submits its next turn after the model already failed.
            unsubscribe_outcome = self._session.subscribe(observe_end)
            try:

                async def _hand_off_head() -> None:
                    nonlocal succeeded
                    if command.wait_for_turn:
                        # A person's prompt is visible to the Team Bridge body path
                        # while it waits out a foreign turn, so a body follow-up
                        # does not start one more body turn ahead of it. Harness
                        # rows (goal continuations) are not a person and do not
                        # hold it; a session without the seam keeps the plain wait.
                        # Annotated because ``getattr`` on the probe yields ``Any |
                        # None`` and ``callable()`` narrows that to a callable
                        # returning ``object``, which a ``with`` cannot enter. The
                        # seam is ``Session.person_prompt_waiting``, a
                        # ``contextlib.contextmanager``.
                        waiting: Callable[[], contextlib.AbstractContextManager[object]] | None = (
                            getattr(self._session, "person_prompt_waiting", None)
                        )
                        if callable(waiting) and not command.harness_injected:
                            with waiting():
                                await self._await_turn_lock_free()
                        else:
                            await self._await_turn_lock_free()
                    elif getattr(self._session, "_compacting", False):
                        # A COMPACTION IS WAITED OUT EVEN BY A NO-WAIT CALLER. The
                        # admission-time refusal above keys on ``is_streaming`` and
                        # the queue, and a manual compaction holds the turn lock with
                        # neither, so the command was admitted; skipping this wait
                        # would hand it to ``Session.prompt``, whose compaction
                        # refusal ("context compaction is running") is not the
                        # TURN_IN_FLIGHT sentence the phone relay steers on — the
                        # message would be failed after admission (review round 1,
                        # MINOR-1). Steering is not an option there either: there is
                        # no turn to join. Compaction is short and ends by itself, so
                        # the prompt lands as a turn once it does, as it did before
                        # ``wait_for_turn=False`` existed. A streaming turn still takes
                        # the immediate refusal and the steer path.
                        await self._await_turn_lock_free()
                    if command.interrupted:
                        self._refuse_admitted(command.command_id)
                        if not command.admitted.done():
                            command.admitted.set_exception(
                                RuntimeError("Computer prompt interrupted")
                            )
                        return
                    # An iteration can already be queued behind a user turn that
                    # stops it. Withdraw only that unadmitted iteration, never the
                    # user's turn or the queue drain that owns them both.
                    if (
                        command.command_id == self._loop_command_id
                        and self._goal_loop is not None
                        and self._goal_loop.should_stop()
                    ):
                        self._command_reservations.reject(command.command_id)
                        if not command.admitted.done():
                            command.admitted.set_exception(RuntimeError("loop no longer current"))
                        return
                    if command.goal_context is not None and not self._goal_prompt_current(
                        command.goal_context
                    ):
                        # Withdrawn like the iteration above, not raised: a stop or a
                        # newer turn overtook it, and a raise would journal that as a
                        # failed turn.
                        self._command_reservations.reject(command.command_id)
                        if not command.admitted.done():
                            command.admitted.set_exception(
                                RuntimeError("goal continuation no longer current")
                            )
                        return
                    parameters = inspect.signature(self._session.prompt).parameters
                    if "message_id" in parameters:
                        fields: dict[str, Any] = {
                            "message_id": command.command_id,
                            "admitted": command.admitted,
                        }
                        if "producer_command_id" in parameters:
                            fields["producer_command_id"] = command.command_id
                        if "harness_injected" in parameters:
                            # Probed like the two above rather than passed
                            # unconditionally: a reduced or third-party session that
                            # predates the keyword would raise on it, and the
                            # keyword's whole job is to stamp a marker those hosts
                            # never read.
                            fields["harness_injected"] = command.harness_injected
                        # The queue can also contain human turns and unrelated
                        # harness continuations while an iteration waits its turn.
                        if (
                            command.command_id == self._loop_command_id
                            and "_loop_iteration" in parameters
                        ):
                            fields["_loop_iteration"] = True
                        if "_file_capture" in parameters:
                            fields["_file_capture"] = command._file_capture
                        if "owner_typed" in parameters and not command.owner_typed:
                            fields["owner_typed"] = False
                        if "machine_input" in parameters and command.machine_input:
                            fields["machine_input"] = True
                        if "mesh_origin" in parameters and command.mesh_origin is not None:
                            fields["mesh_origin"] = command.mesh_origin
                        if "input_surface" in parameters and command.input_surface is not None:
                            fields["input_surface"] = command.input_surface
                        if (
                            "location_device_id" in parameters
                            and command.location_device_id is not None
                        ):
                            fields["location_device_id"] = command.location_device_id
                        if "inline_ui" in parameters and (
                            command.inline_ui or command.input_surface == "tui"
                        ):
                            fields["inline_ui"] = command.inline_ui
                        if "input_mode" in parameters:
                            fields["input_mode"] = command.input_mode
                        if "input_path" in parameters:
                            fields["input_path"] = command.input_path
                        # The on-screen marker, probed like the silent metadata
                        # above: a session from before the keyword never receives
                        # it, and False leaves an ordinary turn's call unchanged.
                        if "on_screen" in parameters and command.on_screen:
                            fields["on_screen"] = True
                        # The recording, probed like the silent metadata above: a
                        # session from before the audio carriage never receives
                        # the keyword, and the wire-dict decode already happened in
                        # this command's prelude.
                        if "audio" in parameters:
                            fields["audio"] = command.audio
                        # Documents, probed the same way. The reservation path
                        # already refused a session without this keyword when the
                        # command carried documents, so the probe cannot silently
                        # drop them here; it keeps a reduced test session that
                        # never sees documents on its exact old call shape.
                        if "documents" in parameters:
                            fields["documents"] = command.documents
                        if "admitted_at" in parameters and command.admitted_monotonic:
                            fields["admitted_at"] = command.admitted_monotonic
                        await self._session.prompt(command.text, command.images, **fields)
                    else:
                        # Legacy tests/third-party handles have no admission seam;
                        # preserve their historical queue-insertion receipt. Real
                        # Session implementations always take the durable branch.
                        if not command.admitted.done():
                            command.admitted.set_result(None)
                        await self._session.prompt(command.text, command.images)
                    succeeded = not emitted_failure

                # Pre-durable TurnInFlight recovery: a foreign turn (wake, job
                # result, peer message) can grab _turn_lock during expand_references
                # AFTER _await_turn_lock_free released it. Rejecting there loses the
                # prompt once a socket caller has timed out. Retry THIS head with
                # FIFO preserved (never pop between attempts); if the bounded
                # budget is still beaten, spool durably to the successor inbox.
                retries_left = _TURN_IN_FLIGHT_RETRIES
                retry_step = 0
                while True:
                    try:
                        await _hand_off_head()
                        if command.spooled_receipt is not None:
                            succeeded = True
                        break
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001 — classified below
                        if not command.admitted.done() and _is_turn_in_flight_error(exc):
                            if (
                                not command.harness_injected
                                and command.goal_context is None
                                and retries_left > 0
                                and not self._disposing
                                and not command.interrupted
                            ):
                                retries_left -= 1
                                delay = min(
                                    _TURN_IN_FLIGHT_RETRY_BASE_S * (2**retry_step),
                                    _TURN_IN_FLIGHT_RETRY_CAP_S,
                                )
                                retry_step += 1
                                await asyncio.sleep(delay if delay > 0 else 0)
                                await self._await_turn_lock_free()
                                continue
                            if not self._disposing:
                                receipt = await self._spool_queued_prompt_command(command)
                                if receipt is not None:
                                    succeeded = True
                                    break
                        raise
            except asyncio.CancelledError:
                spooled = False
                if not command.admitted.done() and not self._explicitly_user_stopped():
                    # Best-effort durable handoff before failing the producer's
                    # future. Bounded so cancellation never wedges teardown.
                    try:
                        receipt = await asyncio.wait_for(
                            self._spool_queued_prompt_command(command),
                            timeout=_QUEUE_SPOOL_TEARDOWN_BUDGET_S,
                        )
                        spooled = receipt is not None
                    except BaseException:  # noqa: BLE001 — re-raise cancellation below
                        spooled = False
                if not spooled and not command.admitted.done():
                    # RELEASED for the same reason the failing arm below releases:
                    # a cancelled admission is not in the transcript, so an id
                    # left reserved here would answer a retry "already admitted".
                    self._command_reservations.reject(command.command_id)
                    command.admitted.set_exception(
                        RuntimeError("session closed before the prompt was admitted")
                    )
                if not spooled:
                    # The in-flight admission is popped by finally, so record its
                    # terminal rejection here; dispose handles queued rows below.
                    self._projection.streaming = False
                    self._fold.note_prompt_rejected(
                        "session closed before the admitted prompt could complete"
                    )
                self._notify()
                # Cancellation is control flow and must remain cancellation.
                raise
            except Exception as exc:  # noqa: BLE001 — admitted turns need terminal handling
                if not command.admitted.done():
                    # RELEASED, whatever the refusal was. The producer is about
                    # to be told this command failed, so its retry of the same id
                    # has to admit it for real — see
                    # ``CommandReservations.reject`` for the silent drop the old
                    # ``prompt-transfer`` parking caused on exactly that retry.
                    self._command_reservations.reject(command.command_id)
                    command.admitted.set_exception(exc)
                # Provider, transcript, and tool failures are all terminal for
                # this one admission. Surface the failure asynchronously, then
                # continue in FIFO order without retrying the failed head.
                self._projection.streaming = self._session.is_streaming
                self._fold.note_prompt_rejected(str(exc))
                self._notify()
                # Kept for a headless caller, which has no front end to read the
                # projection: a turn that RAISES emits no error event, so this
                # string is the only description of what went wrong.
                self._last_prompt_failure = str(exc)
                # Imported here: only a failed admission pays for it.
                from local_operator.session.declared_mcp_ready import (
                    DeclaredMcpToolsUnavailable,
                )

                if not isinstance(exc, DeclaredMcpToolsUnavailable):
                    # A turn that RAISES emits no error event, so without a
                    # journalled incident the thread shows nothing at all: the
                    # operator's message just never gets a reply (Dec 15-18).
                    # Probed: a legacy/test handle has no such method.
                    journal_failure = getattr(self._session, "journal_turn_failure", None)
                    if callable(journal_failure):
                        try:
                            outcome = journal_failure(exc)
                            if inspect.isawaitable(outcome):
                                await outcome
                        except Exception:  # noqa: BLE001 — the rejection above stands
                            logger.debug("could not journal the failed prompt", exc_info=True)
                if isinstance(exc, DeclaredMcpToolsUnavailable):
                    # An EXPECTED refusal whose message already names the tools,
                    # servers and reason: exec prints it as ``exec failed: …``.
                    # A 13-line ERROR traceback ahead of that line is noise in a
                    # pipeline worker's stderr (review N1 / QA O3), so the stack
                    # stays available at debug only.
                    logger.debug("mobile prompt refused before any request", exc_info=True)
                else:
                    logger.exception("mobile prompt failed after admission")
            except BaseException:
                # KeyboardInterrupt/SystemExit retain their process semantics;
                # the finally block still removes exactly the failed admission.
                logger.critical("mobile prompt drain terminated", exc_info=True)
                raise
            finally:
                unsubscribe_outcome()
                if command.completed is not None and not command.completed.done():
                    command.completed.set_result(succeeded)
                self._active_prompt_command_id = None
                self._prompt_queue.popleft()
                self._prompt_commands.pop(command.command_id, None)

    @_on_session_loop
    async def steer(
        self,
        text: str,
        images: list[dict[str, str]] | list["ImageContent"] | None = None,
        command_id: str | None = None,
        input_mode: str | None = None,
        input_path: str | None = None,
        audio: list[dict[str, str]] | list["AudioContent"] | None = None,
        files: list[dict[str, Any]] | None = None,
        harness_injected: bool = False,
        owner_typed: bool = True,
        delivery: str | None = None,
        mesh_origin: Mapping[str, Any] | None = None,
        _file_admission: Any = None,
        input_surface: str | None = None,
        inline_ui: bool = False,
        machine_input: bool = False,
        on_screen: bool = False,
        location_device_id: str | None = None,
    ) -> str:
        # ``owner_typed``: see ``prompt`` — False for a remote connection's steer.
        # ``mesh_origin``: see ``prompt`` — the receiver-minted stamp, carried to
        # the queued row and to the spooled line alike.
        # ``input_surface``: see ``prompt`` — the ADR 0009 origin of this steer.
        self._check_loop_thread()
        command_id = command_id or str(uuid.uuid4())
        # A steer can be in the durable spool write when Stop reaches this
        # owner. Capture before any wait, not when it finally enters the queue.
        computer_epoch = (
            self._session._abort_epoch
            if callable(getattr(self._session, "stop_computer_workers", None))
            else None
        )
        # Duplicate retry fast-path: if this ``command_id`` is ALREADY accepted
        # (durable in transcript or live-accepted in ``_command_reservations``),
        # return immediately BEFORE decoding base64/PIL images or waiting on
        # ``_steer_admission_lock``.
        if _is_already_accepted_steer(self, command_id):
            return "already admitted"
        if not (harness_injected or machine_input):
            release_user_stop(self._session)
        # Bounded BEFORE the reservation, deliberately: the bound is a thread
        # hop, and awaiting between reserving a producer identity and handing
        # the steer to the session would open a suspension point inside that
        # window. Decoding first keeps the reserve-to-mutate span await-free.
        # Already-decoded blocks pass through for the reason ``prompt``
        # documents: an in-process caller that bounded already must not be
        # made to yield again.
        blocks = (
            cast(list["ImageContent"], images)
            if _already_bounded(images)
            else await _image_blocks_async(cast(list[dict[str, str]] | None, images))
        )
        # The recording, decoded like the images above and for the same
        # reason; synchronous by construction (see ``audio_blocks``), so this
        # adds no suspension point to the reserve-to-mutate span either.
        audio_blocks_decoded = (
            cast(list["AudioContent"], audio)
            if _already_bounded(audio)
            else _audio_blocks(cast(list[dict[str, str]] | None, audio))
        )
        # Documents ride a steer exactly as they ride a prompt: resolved in the
        # same synchronous prelude (a missing digest refuses the correction
        # before it is queued), and refused when this session's ``steer``
        # predates the keyword rather than dropped on the floor.
        document_blocks_decoded = _document_blocks(files, getattr(self._session, "model", None))
        if document_blocks_decoded:
            parameters = inspect.signature(self._session.steer).parameters
            if "documents" not in parameters:
                from local_operator.session.errors import DocumentCarriageUnsupported

                self._command_reservations.reject(command_id)
                raise DocumentCarriageUnsupported()
        # ON THE ORDINARY PATH AN ATTACHMENT STEER TAKES NO SPOOL COPY, and the
        # fact is computed here rather than inside the admission for the same
        # reason the blocks are: it is part of what the caller submitted, before
        # any await. It is admitted into the live queue only, so it stays lossy on
        # a runtime swap — a known gap, not a limit of the row, which can carry
        # images and documents (the update window's arm uses that). Refusing it
        # instead broke the tree's own mid-turn ``/goal`` e2e.
        carries_attachments = bool(images or audio or document_blocks_decoded)
        # ONE STEER AT A TIME, in arrival order: the durable spool write below
        # is awaited, so without this lock two corrections submitted together
        # could reach the queue in the order their writes finished rather than
        # the order they arrived. See ``_steer_admission_lock``.
        async with self._steer_admission_lock:
            # The admission is its OWN task because the message is owed once its
            # spool write lands: a cancelled client must not abandon it between
            # that write and the queue insert (see ``_await_steer_admission``).
            admission = asyncio.ensure_future(
                self._admit_steer(
                    text,
                    blocks,
                    command_id=command_id,
                    input_mode=input_mode,
                    input_path=input_path,
                    audio_blocks=audio_blocks_decoded,
                    document_blocks=document_blocks_decoded,
                    carries_attachments=carries_attachments,
                    rides_a_spool_row=_rides_a_spool_row(images, blocks, audio),
                    computer_epoch=computer_epoch,
                    harness_injected=harness_injected,
                    owner_typed=owner_typed,
                    machine_input=machine_input,
                    delivery=delivery,
                    mesh_origin=mesh_origin,
                    _file_admission=_file_admission,
                    input_surface=input_surface,
                    inline_ui=inline_ui,
                    on_screen=on_screen,
                    location_device_id=location_device_id,
                )
            )
            receipt, raise_successor = await self._await_steer_admission(admission)
        # OUTSIDE the lock and OFF the ACK path: raising the read side is a
        # ``launchctl`` hop (15 s worst case). The row is already durable in
        # ``inbox.jsonl`` and queued on ``Session.steer``, so coalesce the
        # best-effort nudge onto a single background task instead of blocking
        # the steer ACK.
        if raise_successor:
            scheduler = getattr(self, "_schedule_raise_successor_reader", None)
            if callable(scheduler):
                scheduler()
            else:
                _schedule_raise_successor_reader_on(self)
        return receipt

    async def _await_steer_admission(
        self, admission: "asyncio.Task[tuple[str, bool]]"
    ) -> tuple[str, bool]:
        """Join one admission even when the caller is cancelled mid-flight.

        THE MESSAGE IS OWED ONCE ITS SPOOL WRITE LANDS, and the pre-change code
        had no await between reserving the producer identity and queueing the
        message — this seam added one. A cancellation delivered there used to
        abandon the admission halfway: the row was on disk, the live queue never
        saw it, and the reservation stayed pending forever, so a retry of the
        same id answered "already admitted" for a message nobody would deliver.

        Shielding alone is not enough: the caller must also not release
        ``_steer_admission_lock`` while the owed admission is still running, or
        the next steer can overtake it. The cancellation is remembered and
        re-raised AFTER the admission settles — the same join-then-re-raise shape
        ``wakes.spooled.await_spool_write`` uses one layer down.
        """
        cancellation: asyncio.CancelledError | None = None
        while True:
            try:
                await asyncio.wait((admission,))
            except asyncio.CancelledError as error:
                if admission.cancelled():
                    raise
                if cancellation is None:
                    cancellation = error
                if not admission.done():
                    continue
            if cancellation is not None:
                # Read the outcome so a task exception is not left unretrieved;
                # the client is gone, so its receipt is not ours to deliver.
                if not admission.cancelled():
                    admission.exception()
                raise cancellation
            return admission.result()

    async def _raise_successor_reader(self) -> None:
        """Nudge the wake supervisor after the steer admission lock is released.

        ``inbox.append_for_successor`` raises the reader inline, but that work is
        a ``launchctl`` hop — 15 s worst case — and must not run under
        ``_steer_admission_lock``. The row and its obligation are already durable
        when this runs; the raise only asks the supervisor to look, so a failure
        here delays a boot rather than losing a message (``_raise_reader`` is
        best-effort by contract).
        """
        directory = self._session_directory()
        if directory is None:
            return
        from local_operator.paths import config_dir
        from local_operator.wakes.spooled import _raise_reader

        await asyncio.to_thread(_raise_reader, config_dir(), directory.name)

    def _schedule_raise_successor_reader(self) -> None:
        """Fire-and-forget coalesced wrapper around :meth:`_raise_successor_reader`."""
        _schedule_raise_successor_reader_on(self)

    async def _admit_steer(
        self,
        text: str,
        blocks: list["ImageContent"],
        *,
        command_id: str,
        input_mode: str | None,
        input_path: str | None,
        audio_blocks: list["AudioContent"],
        document_blocks: list[Any],
        carries_attachments: bool,
        harness_injected: bool,
        # False so a caller that does not say is refused, never queued in part.
        rides_a_spool_row: bool = False,
        computer_epoch: int | None = None,
        owner_typed: bool = True,
        delivery: str | None = None,
        mesh_origin: Mapping[str, Any] | None = None,
        _file_admission: Any = None,
        input_surface: str | None = None,
        inline_ui: bool = False,
        machine_input: bool = False,
        on_screen: bool = False,
        location_device_id: str | None = None,
    ) -> tuple[str, bool]:
        """The admission half of :meth:`steer`, once its blocks are decoded.

        Runs as its own task so a cancelled client cannot abandon a spooled
        message halfway (see ``_await_steer_admission``), and the caller holds
        ``_steer_admission_lock`` across the whole body — the reserve, the
        durable spool write, the queue insert and the echoed row are one step
        for ordering purposes.

        Returns the receipt and whether the successor reader must be raised; the
        caller does that AFTER releasing the lock, because it is a ``launchctl``
        hop that must not serialize other admissions.
        """
        if not self._command_reservations.reserve(command_id, kind="steer"):
            return "already admitted", False
        from local_operator.session.file_provenance import admitted_ticket

        file_capture = admitted_ticket(
            self._session, text, command_id, _file_admission, harness_injected
        )
        # THE UPDATE WINDOW, and a steer is the one admission that cannot simply
        # wait: ``Session.steer`` queues against a TURN, and this runtime is idle
        # by construction (the window only opens when ``may_refresh`` reports
        # nothing to lose) and exits about a second later — so handing it over
        # would queue the correction against a turn this process never runs and
        # then dispose it. It is the owner's own words, so it takes the spool and
        # the owner's receipt: the successor runs it, at the head of the turn the
        # prompt above it opens.
        # The spool is this window's ONLY vehicle, so its images and documents ride
        # the row and a recording, which no row can hold, is refused. The normal
        # path below keeps attachments in memory instead (see that block).
        if self._updating:
            try:
                if not rides_a_spool_row:
                    raise self._retiring_refusal()
                image_refs, file_refs = await self._stage_refs_for_successor(
                    blocks, document_blocks
                )
                receipt = await self._spool_for_successor(
                    text,
                    mode="mailbox",
                    wake=True,
                    sender=_owner_sender(owner_typed, input_surface, machine_input=machine_input),
                    inline_ui=inline_ui,
                    source=SOURCE_USER,
                    command_id=command_id,
                    harness_injected=harness_injected,
                    mesh_origin=mesh_origin,
                    image_refs=image_refs,
                    file_refs=file_refs,
                    raise_reader=False,
                )
            except BaseException:
                # Nothing holds the message: release the frozen file ticket too, as
                # ``prompt``'s twin of this arm does.
                self._refuse_admitted(command_id)
                raise
            # A spooled steer is not in this session's transcript, so its producer
            # identity must stay retryable. The ticket is kept for the spool's drain.
            self._command_reservations.reject(command_id)
            return receipt, True
        # THE UPDATE WINDOW WAS THE ONLY SPOOLING STEER; EVERY PLAIN ACCEPTED
        # STEER NOW TAKES THE SPOOL (an attachment steer keeps its in-memory
        # carriage, see the block below). The steering queue is in memory, and
        # the transcript row
        # that makes a steer durable is only written at the next tool boundary
        # (``Session._drain_steering``) — so a runtime replaced before that boundary
        # took an ACKED message with it, leaving the producer a 200, the session no
        # row, and nobody an error (operator report, 2026-10-28: two command ids
        # from session ``1cfce255afc3`` appeared nowhere but a frontend
        # checkpoint). The spool is the one channel that survives the handover, and
        # the window's arm above already treats it as the answer to exactly this
        # question — so it is written BEFORE the queue is touched and before
        # "steering queued" can be returned. A crash after the ack then leaves a row
        # the successor replays (``process._run_owner_prompt``), exactly once,
        # keyed on the command id that is also the transcript's
        # ``producer_command_id``.
        #
        # IT INSURES THE QUEUE, IT DOES NOT REPLACE IT: the live turn still gets the
        # correction through ``Session.steer``, and the drain removes the spool
        # copy once the row it wrote is durable, so normal operation leaves nothing
        # for a successor to deliver twice.
        #
        # AN ATTACHMENT STEER IS NOT SPOOLED HERE (the decision is in ``steer``): a
        # text-only copy would have a successor deliver a message the user did not
        # send. It keeps its in-memory carriage instead.
        if not carries_attachments:
            try:
                await self._spool_for_successor(
                    text,
                    mode="mailbox",
                    wake=True,
                    sender=_owner_sender(owner_typed, input_surface, machine_input=machine_input),
                    inline_ui=inline_ui,
                    source=SOURCE_USER,
                    command_id=command_id,
                    harness_injected=harness_injected,
                    mesh_origin=mesh_origin,
                    raise_reader=False,
                )
            except Exception:
                # Nowhere durable to put the message, so it is refused rather than
                # queued — and the producer identity stays retryable, which is what
                # lets the same id be admitted once the spool can be written.
                self._refuse_admitted(command_id)
                raise
        # Images ride the steer too. Producer identity follows the queued user
        # row so a reconnect cannot inject the same correction twice.
        fields: dict[str, Any] = {}
        parameters = inspect.signature(self._session.steer).parameters
        if "message_id" in parameters:
            fields["message_id"] = command_id
        if "producer_command_id" in parameters:
            fields["producer_command_id"] = command_id
        # The silent input metadata rides the steer exactly as it rides a
        # prompt: a mid-turn dictation keeps its provenance on the queued row,
        # and a reduced session that predates the keywords gets neither.
        if "input_mode" in parameters:
            fields["input_mode"] = input_mode
        if "input_path" in parameters:
            fields["input_path"] = input_path
        # ON-SCREEN TURN, the steer arm: same meaning and same probe as the
        # prompt fields — added only when the admission is one, so an ordinary
        # steer's call shape stays exactly as it was.
        if "on_screen" in parameters and on_screen:
            fields["on_screen"] = True
        # The recording rides the steer exactly as it rides a prompt, probed
        # the same way: a mid-turn audio send keeps its blocks on the queued
        # row, and a session that predates the keyword gets none rather than a
        # keyword it would drop.
        if "audio" in parameters:
            fields["audio"] = audio_blocks
        # Documents ride the correction's keyword, probed like the rest; the
        # reservation path above already refused a session without it when
        # documents were present.
        if "documents" in parameters:
            fields["documents"] = document_blocks
        # The structural stamp rides the steer for the same reason it rides a
        # prompt: a MID-TURN delivery is one of the two ways a spooled owner
        # prompt replays (``process._run_owner_prompt``'s steer fallback), and
        # without this hop the replayed continuation would mint an unstamped
        # row the marker-only surfaces paint. Probed like the two above, so a
        # session that predates the keyword never receives it.
        if "harness_injected" in parameters:
            fields["harness_injected"] = harness_injected
        if "owner_typed" in parameters and not owner_typed:
            fields["owner_typed"] = False
        if "machine_input" in parameters and machine_input:
            fields["machine_input"] = True
        # The busy-send delivery mode: probed like the fields above, so a
        # session that predates the keyword never receives it. Added only
        # when the wire carried one, so a legacy steer stays byte-identical.
        if "delivery" in parameters and delivery is not None:
            fields["delivery"] = delivery
        if "mesh_origin" in parameters and mesh_origin is not None:
            fields["mesh_origin"] = dict(mesh_origin)
        if "_file_capture" in parameters:
            fields["_file_capture"] = file_capture
        if "input_surface" in parameters and input_surface is not None:
            fields["input_surface"] = input_surface
        if "location_device_id" in parameters and location_device_id is not None:
            fields["location_device_id"] = location_device_id
        try:
            if "inline_ui" in parameters and (inline_ui or input_surface == "tui"):
                fields["inline_ui"] = inline_ui
            if computer_epoch is not None and computer_epoch != self._session._abort_epoch:
                # Same refusal/undo as a failed insertion; a successor must
                # not wake to the very work the operator just interrupted.
                raise RuntimeError("Computer steer interrupted before admission")
            self._session.steer(text, blocks, **fields)
            # Preempt an obsolete non-tool LLM stream immediately for dictated
            # voice steers (any session) or desktop steers on a Computer copilot
            # session (non-error, zero failover penalty), while keeping standard
            # queued-steer semantics for ordinary desktop chat steers.
            goal_state = getattr(self._session, "_goal_state", None)
            is_computer_session = getattr(
                goal_state, "run_brief_tag", None
            ) == "computer-copilot" or bool(getattr(self._session, "is_computer_session", False))
            if input_mode == "dictated" or (input_surface == "desktop" and is_computer_session):
                preempt = getattr(self._session, "interrupt_stream_for_steer", None)
                if callable(preempt):
                    preempt("voice_steer_superseded")
        except Exception:
            # No queue insertion means no durable acceptance exists; the same
            # producer identity must remain retryable after this terminal reject.
            # The spool copy goes with the rejection: replaying it would deliver a
            # message the producer was just told failed.
            await self._forget_spooled_owner_row(command_id)
            self._command_reservations.reject(command_id)
            raise
        self._command_reservations.accept(command_id)
        _mark_steer_accepted(self, command_id)
        self._projection.queued_count += 1
        # Register the echo under the id the session will actually announce, so
        # the drain's MessageStartEvent upgrades THIS row rather than being
        # matched against the transcript tail (issue #231) — a steer is
        # delivered at a later tool boundary, by which point assistant and tool
        # rows have pushed the echo out of any window. Only when `message_id`
        # really reached the session: a session that mints its own id would
        # announce something this key could never match, and the fold's tail
        # fallback is the correct behaviour there.
        self._fold.note_user_message(
            text,
            steer=True,
            message_id=command_id if "message_id" in fields else None,
        )
        self._notify()
        return "steering queued", not carries_attachments

    def _admits_into_live_turn(self) -> bool:
        """Whether a peer message can still ride the turn that is running NOW.

        True only while the session is streaming a turn AND this runtime has not
        stopped admitting: no committed exit (``begin_retire`` commits only from
        the idle decision, so a streaming turn normally implies none — checked
        anyway because the order is not this method's to assume) and no
        disposal (which cancels the turn, so a message handed to it would die
        with it). Everything else — idle, retiring at idle, disposing — keeps
        the spool/refusal the windows were built for.

        A SNAPSHOT, and that is safe in one direction only: a turn that ends
        right after this reads True leaves the delivery parked for a boundary
        it never reaches. ``Session._flush_parked_deliveries`` owns that tail —
        on a leaving runtime it spools what was parked instead of dropping it.
        """
        if getattr(self, "_disposing", False) or getattr(self, "_exit_committed", False):
            return False
        return bool(getattr(self._session, "is_streaming", False))

    @_on_session_loop
    async def receive_peer_message(
        self,
        text: str,
        *,
        mode: str = "mailbox",
        wake: bool = False,
        sender: dict[str, Any] | None = None,
        message_id: str | None = None,
        custom_type: str | None = None,
        bridge_meta: dict[str, Any] | None = None,
    ) -> AckDetail:
        # This handle owns an in-process Session on the registrant's own loop,
        # so the coroutine can be awaited directly (unlike the TUI handle, which
        # must hop to the owner loop). Session.receive_peer_message does its own
        # transcript/context persistence; we only mirror the phone fold the way
        # steer() does, so an attached phone paints the peer card immediately
        # rather than waiting for the next MessageStartEvent.
        self._check_loop_thread()
        # TRUST BOUNDARY: the handle is not the last line that sees this value,
        # and a frame from a sender this build does not control could carry any
        # string. Re-validate against the client-local allowlist HERE too — an
        # unknown kind is refused (typed), never forwarded toward the stamp.
        if custom_type is not None:
            from local_operator.harness.message_types import (
                PEER_DELIVERABLE_CUSTOM_TYPES,
            )

            if not isinstance(custom_type, str) or custom_type not in PEER_DELIVERABLE_CUSTOM_TYPES:
                raise ValueError(
                    "receive_peer_message carries an unknown custom_type; "
                    "refusing to stamp a provenance kind the session cannot verify"
                )
        # The BRIDGE LOCATOR (H5 F3) re-validates HERE too, for the same trust
        # reason as ``custom_type``: a frame from a sender this build does not
        # control can carry anything, and this handle is not the last hop.
        # Unknown/oversized/non-scalar blocks are refused (typed), never
        # forwarded toward a wake.
        if bridge_meta is not None:
            from local_operator.harness.message_types import validate_bridge_meta

            try:
                bridge_meta = validate_bridge_meta(bridge_meta)
            except ValueError as failure:
                raise ValueError(
                    f"receive_peer_message carries an invalid bridge_meta: {failure}"
                ) from failure
        # A retiring runtime must not START a turn it will abort one await
        # later. The QUIET record-only delivery (``mailbox``, no wake) is
        # deliberately still admitted: it opens no turn, and refusing it would
        # drop a durable note the sender was promised it had delivered.
        #
        # A DRAIN is the one case where the wake/steer shape is neither run nor
        # refused: the runtime is still here (it has work to finish first), so
        # the message can be deferred to the successor that is already owed.
        # A COMMITTED exit has no such window and keeps the refusal.
        #
        # AN UPDATE WINDOW has the same answer, and it is the sibling of the
        # owner's own prompt one method up rather than a second mechanism: the
        # runtime is going to the build on disk and a successor is owed, so a
        # peer's wake is spooled instead of refused (see ``types.UPDATING``). The
        # window is checked as its own term because it is open BEFORE the cause
        # is latched — the announce and the latch come after it.
        #
        # A LIVE TURN STILL ADMITS, and that check comes first. Both of the
        # deferring windows above may be open while a turn is mid-flight: the
        # build-replaced drain latches on a BUSY runtime by construction, and a
        # checkpointed move opens the update window without sampling idleness.
        # Spooling there held every local ``send`` (``now=True`` steers too)
        # for a successor that only boots once the turn ends — measured on
        # node2, 2026-11-17 10:31–11:15Z: a 0.106.5 runtime busy ~40 min after
        # ``lop update`` answered every local send "held for the next runtime —
        # it runs it" and delivered nothing (3 peer rows + 6 own wakes) until
        # it rolled at idle, while mesh-relayed sends arrived. Delivering into
        # the turn that is already running starts no NEW work, which is all
        # invariant (i) forbids; once that turn is gone the spool is right
        # again. See ``_admits_into_live_turn``.
        if (
            (self._retiring_cause or self._updating)
            and (wake or mode != "mailbox")
            and not self._admits_into_live_turn()
        ):
            if self._updating or (self._draining and not self._exit_committed):
                receipt = await self._spool_for_successor(
                    text,
                    mode=mode,
                    wake=wake,
                    sender=sender or {},
                    message_id=message_id or "",
                    custom_type=custom_type or "",
                    bridge_meta=bridge_meta or {},
                )
                # The row is DURABLE the moment this returns (it raises instead
                # when it cannot be written), so the sender may report it as
                # delivered and must not be told to retry.
                return AckDetail(
                    receipt,
                    {},
                    {
                        "delivery": {
                            "message_id": message_id or "",
                            "committed": True,
                            "queued": False,
                            "duplicate": False,
                        }
                    },
                )
            raise self._retiring_refusal()
        # The keyword is probed on the SESSION OBJECT, not assumed from this
        # handle's own signature: the dispatch gates on the HANDLE (that is what
        # the wire sees and what the record advertises), and a handle can wrap a
        # session that predates the carriage -- a reduced double in a test, a
        # session an older build made -- where the keyword raised a TypeError
        # instead of delivering (QA round 1, Q2).
        peer_kwargs: dict[str, Any] = {"mode": mode, "wake": wake, "sender": sender or {}}
        if receives_message_id(self._session):
            peer_kwargs["message_id"] = message_id
        # The same handle-vs-session split as ``message_id`` directly above: the
        # wire's signature is the HANDLE's, and the SESSION OBJECT the handle
        # wraps is what actually receives the keyword. Only a value that exists
        # is forwarded — a frame without one keeps the pre-carriage call shape.
        if custom_type and receives_custom_type(self._session):
            peer_kwargs["custom_type"] = custom_type
        # The same handle-vs-session split again (H5 F3): only a value that
        # exists is forwarded, and only to a session whose signature takes it.
        if bridge_meta and receives_bridge_meta(self._session):
            peer_kwargs["bridge_meta"] = bridge_meta
        result = await self._session.receive_peer_message(text, **peer_kwargs)
        # Updated folds receive the actual delivery event with its canonical
        # message ID. Never create an unrelated optimistic alias which cannot
        # join the source proof. Old owners retain the prior echo behavior.
        if self._projection.peer_cycles != 1:
            self._fold.note_peer_message(text, sender=sender or {}, message_id=message_id)
        self._notify()
        return AckDetail(
            str(result),
            {},
            {"delivery": getattr(result, "delivery", None) or _ABSENT_PEER_DELIVERY},
        )

    @_on_session_loop
    async def abort(self, *, user_stop: bool = False) -> str:
        """Stop this session's turn AND its children, and say what was stopped.

        ``user_stop`` is the ORIGIN, stated by the caller because nothing here
        can infer it: True for the ``abort`` op, which is a person's stop button
        (terminal, desktop, phone), and it holds the standing goal until they act
        again. A supervisor's ``cancel`` arrives here too and must not, or its
        goal would sit waiting for a person who never stopped it.

        THE CONTROL OP HAS NO SECOND RUNG. The keyboard's Esc ladder can afford
        a narrow first press because a second press within
        ``DOUBLE_STOP_WINDOW_S`` is right there, offered on screen, and stops
        the children. Nothing on this path has that: the mobile relay, a
        supervisor and ``lop`` peers all send ``abort`` once into a session
        they cannot see, and there is no gesture that escalates. Reusing the
        keyboard's narrow semantics here therefore gave callers a stop that
        could NEVER reach a runaway — the operator sent ``abort``, was acked
        ``stopping``, and watched 39 paid provider calls land in the next two
        seconds while their children kept reporting in (QA Q-1). Escalating is
        what makes "a user must always be able to halt a runaway" true on the
        surface that has no ladder to climb.

        THE RECEIPT MUST NOT OVERSTATE, AND IT IS COUNTED AFTER THE FACT.
        It previously returned the literal ``"stopping"`` whatever survived,
        which is how the operator was told the problem was handled while the
        meter ran. Reporting ``cancel_subagents()``'s return value instead
        would only move the lie: that number is ``len(running)`` sampled at
        DISPATCH time, before any child has actually gone, and per-child
        cancellation is fire-and-forget with failures swallowed by design. A
        child that refuses to die was therefore counted as stopped — measured
        with two of three cancels raising, the receipt still said "stopped 3
        subagents" while two kept running and spending (review round 1,
        MAJOR-1).

        So the count is taken from the session's own live predicate once the
        cancellations have had a chance to land, and anything still standing is
        named as still running. Backgrounded ``bash`` jobs deliberately outlive
        a stop (``background=true`` exists so a build survives the turn that
        started it), so they are named too rather than implied stopped.

        AND THE CARD ON SCREEN IS DENIED HERE, not left to the cancellation
        below. A gate parked in a LIVE turn is already cleared by it —
        ``_session.abort`` fires the turn's AbortSignal, the batch's abort
        watcher unwinds the parked await through the gate closure's ``finally``
        — which is why this went unnoticed. What cancellation cannot reach is
        the ORPHAN: a card that outlived its turn (the drain gave up on a tool
        whose cleanup outran ``ABORT_DRAIN_TIMEOUT_S``, or no turn was live at
        all) is parked on a future nothing will ever resolve, so the user's own
        stop left the question on screen while the receipt said a turn had been
        stopped. Denying FIRST and cutting second is the order that closes the
        window between the two: with the gate already settled, no answer can
        start a tool on a fresh verdict while the turn is being torn down.
        """
        self._check_loop_thread()
        if self._cloud_requests is not None:
            self._cloud_requests.invalidate()
        # The phone's stop button is the user's own act, so the verdict is
        # recorded before the turn is cut (see `_note_deliberate_stop`): the
        # turn ends aborted either way, and what this decides is whether that
        # abort reads as the user's stop or as a failure.
        self._note_deliberate_stop()
        # Sampled BEFORE the turn is cut, because that is the only moment the
        # question has an answer.
        turn_live = self._turn_is_live()
        goal_judge = self._goal_judge
        if user_stop and (
            turn_live
            or (goal_judge is not None and goal_judge.in_flight)
            # A restart that cut the judge off leaves the record saying so, with
            # nothing in flight until recovery. Every surface shows it working.
            or goal_is_working(self._session)
        ):
            # Before the first await, so a verdict cannot land between the press
            # and the hold. Only when something was running: a stray press on an
            # idle session stops nothing and must not suspend its goal.
            hold_for_user_stop(self._session)
        denied = self._deny_pending_gates()
        if self._goal_loop is not None:
            await self._goal_loop.cancel()
        # THE PARENT FIRST, THEN THE CHILDREN. A child settling hands its
        # result back to the parent, and a parent still accepting work would
        # open a turn on it — so stopping the parent first is what makes the
        # children's teardown quiet instead of one last round of arrivals.
        self._session.abort("stopped from mobile")
        before = self._running_children()
        self._cancel_children("stopped from mobile")
        stop_computer: Callable[[], Awaitable[None]] | None = getattr(
            self._session, "stop_computer_workers", None
        )
        if stop_computer is not None:
            # A dedicated Computer request waiting on the owner's admission
            # lock must not start a new worker after Stop returns.
            for command in self._prompt_queue:
                if not command.admitted.done():
                    command.interrupted = True
            await stop_computer()
        flush_held_job_stops: Callable[[], Awaitable[None]] | None = getattr(
            self._session, "flush_held_job_stops", None
        )
        if flush_held_job_stops is not None:
            await flush_held_job_stops()
        remaining = await self._settled_children(before)
        return self._abort_receipt(
            stopped=max(before - remaining, 0),
            still_running=remaining,
            turn_live=turn_live,
            denied=denied,
        )

    def _cancel_children(self, reason: str) -> int:
        """Cancel this session's subagents, tolerating a host that has none.

        ``getattr``-probed like every other optional capability in this file: a
        reduced handle or a test double need not implement the subagent
        protocol, and a stop must not fail because the thing it was asked to
        stop does not exist.

        The return is the DISPATCH count and must not be reported as an
        outcome — see :meth:`abort`. Callers wanting the truth ask
        :meth:`_running_children` after the cancellations have settled.
        """
        cancel = getattr(self._session, "cancel_subagents", None)
        if not callable(cancel):
            return 0
        try:
            # ``by`` names the MOBILE/attach surface as the actor, so the child's
            # durable stop receipt and roster row say who stopped it rather than the
            # generic parent-escape default. Whether the handle ACCEPTS the keyword
            # is decided by INSPECTING the signature, not by catching ``TypeError``:
            # a ``TypeError`` raised INSIDE ``cancel_subagents`` would otherwise be
            # read as "unsupported signature" and the stop issued a second time
            # (review round 1, NIT 1).
            if _accepts_keyword(cancel, "by"):
                return int(cast(int, cancel(reason, by="mobile-stop")))
            return int(cast(int, cancel(reason)))
        except Exception:  # noqa: BLE001 — a stop must never fail on its children
            logger.warning("cancelling subagents during abort failed", exc_info=True)
            return 0

    def _running_children(self) -> int:
        """Children still running RIGHT NOW, via the session's own predicate.

        ``running_subagents`` is the one predicate the ladder and its counts
        share, so the receipt cannot disagree with what a later Esc would
        offer. Probed and non-raising for the same reasons as
        :meth:`_cancel_children`.
        """
        counter = getattr(self._session, "running_subagents", None)
        if not callable(counter):
            return 0
        try:
            return int(cast(int, counter()))
        except Exception:  # noqa: BLE001 — a stop must never fail on its count
            logger.warning("counting subagents during abort failed", exc_info=True)
            return 0

    async def _settled_children(self, before: int) -> int:
        """Wait briefly for the cancellations to land, then count what is left.

        Cancellation is one fire-and-forget task per child, so the roster is
        still full the instant after dispatch and an immediate count would
        report every child as surviving — the mirror image of the overstatement
        this exists to fix. Polling rather than awaiting the tasks because the
        handle does not own them (the session tracks them for ``dispose``), and
        the loop exits the moment the roster drains, so the healthy case costs
        one tick rather than the whole budget.

        BOUNDED, and short. This runs inside a kill switch whose caller is a
        phone or a supervisor waiting on the ack: a child wedged in an
        uninterruptible await must delay the receipt by a beat, never hold it.
        Whatever has not gone by then is reported as still running, which is
        the honest answer and the one that tells the user to escalate.
        """
        if before <= 0:
            return 0
        deadline = time.monotonic() + _ABORT_SETTLE_BUDGET_S
        remaining = self._running_children()
        while remaining > 0 and time.monotonic() < deadline:
            await asyncio.sleep(_ABORT_SETTLE_POLL_S)
            remaining = self._running_children()
        return remaining

    def _turn_is_live(self) -> bool:
        """Whether a TURN is live right now, for the abort receipt's first clause.

        Deliberately narrower than :meth:`is_busy`, and the difference is the
        whole point: a parked gate or a live background job makes a session busy
        without a turn being under way, and those are exactly the states this
        receipt must not describe as a stopped turn — the orphan card that
        outlived its turn, and the spared ``bash`` job the receipt already names
        separately. Reads the same private turn flag :meth:`is_busy` does, plus
        the goal loop, which drives turns of its own and is cancelled by this
        same rung.
        """
        if getattr(self._session, "is_streaming", False):
            return True
        turn_lock = getattr(self._session, "_turn_lock", None)
        if turn_lock is not None and turn_lock.locked():
            return True
        return self._goal_loop is not None and self._goal_loop.running

    def _abort_receipt(
        self, *, stopped: int, still_running: int, turn_live: bool, denied: int = 0
    ) -> str:
        """What the abort actually did, including what it deliberately left.

        Survivors are named only when there ARE any: unconditional, it is noise
        on the overwhelmingly common stop that had nothing else running.

        ``turn_live`` is the same rule one clause up: a receipt that opens
        "stopping this turn" on a press where no turn was running is the kind of
        overstatement this method's docstring exists to forbid — and it is the
        sentence a user reads when their stop landed on a screen showing only an
        orphaned card. The children and job clauses are reported identically
        either way, because those facts do not depend on it.

        ``denied`` names the cards this press settled. It is the ORPHAN case's
        only evidence: with no turn live, refusing a question that outlived its
        turn is the whole of what the abort did, and a receipt that stayed
        silent about it would report a stop that found nothing when it in fact
        cleared the screen. Reported on the same rule as the survivors — a
        number that is there when it is non-zero, absent when it is not.
        """
        parts = ["stopping this turn" if turn_live else "no turn was running"]
        if denied:
            parts.append(f"refused {denied} waiting prompt{'s' if denied != 1 else ''}")
        if stopped:
            parts.append(f"stopped {stopped} subagent{'s' if stopped != 1 else ''}")
        if still_running:
            # The whole point of the change: a child that would not die is the
            # one fact the user must have, and it names the stronger lever
            # rather than leaving them to discover the meter still running.
            parts.append(
                f"{still_running} subagent{'s' if still_running != 1 else ''} "
                "did NOT stop — lop stop ends the process"
            )
        spared = self._background_bash_jobs()
        if spared:
            plural = "s" if spared != 1 else ""
            parts.append(f"{spared} background job{plural} still running — jobs cancel to stop")
        return "; ".join(parts)

    def _background_bash_jobs(self) -> int:
        """Backgrounded ``bash`` jobs, which a stop never touches.

        Deliberately spared (see ``Session.cancel_subagents``) and genuinely
        surprising to someone who just asked for everything to stop, so the
        receipt names them. Never raises: this runs inside a kill switch.
        """
        try:
            jobs = self._session.jobs.list()
        except Exception:  # noqa: BLE001 — an unreadable ledger must not break a stop
            logger.warning("listing background jobs during abort failed", exc_info=True)
            return 0
        return sum(
            1
            for job in jobs
            if getattr(job, "type", "") == "bash" and getattr(job, "status", "") == "running"
        )

    @_on_session_loop
    async def cancel_gracefully(self, reason: str = "cancelled by supervisor") -> str:
        """Stop at the next post-tool boundary, leaving in-flight work intact.

        The optional capability behind the ``cancel`` op's default mode (see
        the SessionHandle contract). Where :meth:`abort` fires the turn's
        AbortSignal and cancels the running tool task, this only SETS a sticky
        request the harness loop reads once every call in the batch has
        produced a paired result — so a ``git push`` or a merge-request write
        that is already on the wire completes, and the turn then ends as
        aborted with that work in the transcript.

        Returns immediately, and the receipt says so: the boundary may be one
        long tool away, and a caller that needs the process GONE by a deadline
        wants the stop ladder (``lop stop``), not this. Reporting "cancelled"
        here would claim a completion this cannot observe.

        Probed with getattr on a session too: an older ``SessionProtocol``
        implementation (or a test double) that predates
        ``request_graceful_cancel`` gets a clear error rather than a silent
        no-op that would leave a supervisor believing its cancel landed.
        """
        self._check_loop_thread()
        request = getattr(self._session, "request_graceful_cancel", None)
        if not callable(request):
            raise ValueError("this session cannot cancel at a tool boundary")
        # A supervisor's cancel is deliberate too, and it ends the turn the same
        # way (`harness/loop.py` ends it aborted) — so it records the same
        # verdict as the user's own stop rather than letting a later teardown
        # publish it as a cut-off failure (review round 1, BLOCKER-1).
        self._note_deliberate_stop()
        request(reason)
        return "cancelling at the next tool boundary"

    @_on_session_loop
    @_records_settings_result
    async def set_model(
        self, provider: str, model_id: str, *, request_id: str | None = None
    ) -> str:
        """Switch the owner onto ``provider``/``model_id`` at the model's own level.

        The two-argument call every host and test double already makes; the
        optional reasoning level travels through :meth:`set_model_effort`, which
        the wire dispatch probes for (see ``server.py``'s ``set_model`` arm).
        """
        return await self.set_model_effort(provider, model_id, None)

    @_on_session_loop
    @_records_settings_result
    async def set_model_effort(
        self,
        provider: str,
        model_id: str,
        effort: str | None,
        *,
        offered_only: bool = False,
        request_id: str | None = None,
        reset_router_effort: bool = True,
    ) -> str:
        """Switch the owner onto ``provider``/``model_id`` AT ``effort``.

        ``effort`` is the other half of a BIRTH selection: a viewer that chose a
        model AND a reasoning level sends both here, because ``build_model_spec``
        seeds the model's own default level and a pair-only switch would
        therefore silently replace the chosen one — ``Session.set_model``
        assigns the new spec before its same-pair early return, so nothing else
        would restore it. ``None`` now means "no level was chosen by the
        caller": the session's existing level is carried across instead of the
        model seed, because a re-pick of the model already in force used to
        erase the user's choice. One exception is a deliberate move onto an
        Auto-seeded router: this chooses server-managed effort, not the old
        model's depth. Automatic re-home opts out of that reset.

        CLAMPED with ``resolve_effort_in`` against THIS spec's ladder rather than
        refused: the level comes from a durable record the catalogue can move
        under, and the owner's job with a stale level is to land on the nearest
        rung it can express. The refusal belongs to the moment the user chooses
        (the create/preview routes answer 422); by the time a level reaches here
        it is a stored decision, and failing a send over it would turn a stale
        record into a dead turn.

        ``offered_only`` refuses a ``model_id`` this device's catalogue does not
        offer, with ``ModelSelectionRefused("model_unknown")`` and before anything
        is mutated. Only a remote create sets it (``relay._set_model_on``): that
        requester never saw this catalogue, so an unoffered id is a typo, and
        applying it ran the first turn into a provider 404 or quietly on the
        device default (QA round 1, Q2 on #3554). Every other caller keeps the
        historical accept-anything switch: a local ``/model <provider>/<id>`` is
        the documented escape hatch for an id newer than the cached catalogue.
        """
        self._check_loop_thread()
        from local_operator.model.configure import (
            build_model_spec,
            is_switch_into_auto_router,
        )
        from local_operator.model.effort import (
            AUTO_EFFORT,
            resolve_carried_effort_in,
            resolve_effort_in,
        )
        from local_operator.session.model_admission import (
            native_chat_provider_ids,
            require_owner_provider,
        )

        current = self._session.model
        effective = getattr(self._session, "effective_model", None) or current
        # A session with no spec yet has NOTHING established: an absent model
        # cannot affirm a provider, and this handle is the one live-switch
        # surface with no picker, no catalogue and no config file in front of it
        # -- any client can send any pair, including on a session that has not
        # chosen a model yet. Degrade to "nothing established" rather than
        # raising AttributeError out of the admission: the refusal that belongs
        # here is the one ``build_model_spec`` raises BELOW (the decision-only
        # sentence ``test_the_wire_op_refuses_a_decision_only_provider`` pins),
        # and rehome/peer switches must still be able to land.
        established = {spec.provider for spec in (current, effective) if spec is not None}
        require_owner_provider(
            provider,
            established=established,
            native=native_chat_provider_ids(),
        )
        # INLINE when the model's metadata is already in memory, which is every
        # switch back to a model this process has run: the build is then pure
        # CPU (well under 1 ms) and needs no thread hop at all. Only a cold
        # build can reach discovery's synchronous HTTP legs, and that one goes
        # to the switch's own pool rather than the default executor the lanes
        # saturate (see :data:`_SWITCH_EXECUTOR_WORKERS` for the measurement).
        # The memo's row is HANDED to the build so the inline path performs no
        # lookup of its own: a warm check against one cache followed by a build
        # that resolves through another is how a "warm" switch used to run the
        # cold body on the loop anyway (review round 2, R2-1).
        from local_operator.model import configure as _configure_mod
        from local_operator.model.configure import (
            cached_model_info_stale_ok,
            refresh_model_info_background,
            warm_model_info,
        )
        from local_operator.model.deadline import run_before
        from local_operator.providers.local import LOCAL_PROVIDER_IDS

        # Captured before submission: queueing cannot earn another network
        # budget when a worker finally becomes available. run_in_executor does
        # not propagate contextvars, so install the shared budget explicitly.
        resolution_deadline = time.monotonic() + _MODEL_SWITCH_RESOLVE_S
        canonical_provider = (
            "test" if provider.strip().lower() == "noop" else provider.strip().lower()
        )
        is_account_or_local = (
            canonical_provider in ("openai", "meta-muse")
            or canonical_provider in LOCAL_PROVIDER_IDS
        )
        needs_bg_refresh = False
        async with _model_resolution_window(resolution_deadline):
            from local_operator.providers.shared_catalogue import prepare_selection

            # The SESSION's config root, never the ambient one: a session resumed
            # under an explicit root carries its own native login/overrides, and
            # reading the ambient store would miss them and reach the owner.
            warm_info = warm_model_info(provider, model_id)
            if warm_info is not None:
                needs_bg_refresh = is_account_or_local
            elif (
                getattr(_configure_mod.warm_model_info, "__module__", None)
                == _configure_mod.__name__
            ):
                # Stale-while-revalidate: check prior-bucket memo, cached local
                # discovery documents (peek_listing / shared_catalogue.cached),
                # and exact static registry rows off-loop with zero network IO.
                # Unknown IDs and uncached mesh borrowers return None and keep
                # the full synchronous resolution path below.
                warm_info = await self._loop.run_in_executor(
                    _switch_executor(),
                    functools.partial(
                        cached_model_info_stale_ok,
                        provider,
                        model_id,
                        base=self._config_dir,
                    ),
                )
                if warm_info is not None:
                    needs_bg_refresh = True
            prepare_kwargs: dict[str, Any] = {
                "deadline": resolution_deadline,
                "local_ready": warm_info is not None,
            }
            if "executor" in inspect.signature(prepare_selection).parameters:
                prepare_kwargs["executor"] = _switch_executor()
            await prepare_selection(provider, self._config_dir, **prepare_kwargs)
            if offered_only:
                await self._loop.run_in_executor(
                    _switch_executor(), _require_offered, provider, model_id, self._config_dir
                )
            if warm_info is not None:
                spec = build_model_spec(provider, model_id, info=warm_info)
                if needs_bg_refresh:
                    # Coalesced single-flight refresh off the default executor
                    # so account/mesh metadata catches up without blocking <300ms switches.
                    refresh_model_info_background(
                        provider,
                        model_id,
                        base=self._config_dir,
                        executor=_switch_executor(),
                        refresh_shared_catalogue=(canonical_provider == "openai"),
                    )
            else:
                spec = await self._loop.run_in_executor(
                    _switch_executor(),
                    run_before,
                    resolution_deadline,
                    build_model_spec,
                    provider,
                    model_id,
                )
            if provider == "meta-muse":
                from local_operator.harness.types import ModelSpec

                # Resolve the same selected account BEFORE publishing primary/spec.
                # This is the existing metadata seam, not an inference or Codex call.
                resolver = getattr(
                    getattr(self._session, "_stream_fn", None), "resolve_context_model", None
                )
                if callable(resolver):
                    result = resolver(spec)
                    resolved = await result if inspect.isawaitable(result) else result
                    if isinstance(resolved, ModelSpec):
                        spec = resolved
        reset_to_router_seed = (
            reset_router_effort
            and not effort
            and spec.reasoning_default_effort == AUTO_EFFORT
            and AUTO_EFFORT in spec.reasoning_efforts
            and is_switch_into_auto_router(
                (current.provider, current.model_id) if current is not None else None,
                spec.provider,
                spec.model_id,
            )
        )
        if effort:
            spec = spec.model_copy(
                update={
                    "reasoning_effort": resolve_effort_in(
                        spec.reasoning_efforts, spec.reasoning_default_effort, effort
                    )
                }
            )
        elif (
            not reset_to_router_seed
            and current is not None
            and (
                (
                    current.reasoning_effort
                    and current.reasoning_effort != current.reasoning_default_effort
                )
                # OR THE CONVERSATION'S HELD CHOICE, which is the half that was
                # missing. A trip through a route that cannot express the level
                # leaves the SPEC at ``None``; the choice is still real (see
                # ``Session.chosen_effort``), and a switch made from that route
                # used to arrive here with nothing to carry and fall to the new
                # model's seed — the observed "switch away from an aggregator and
                # Max becomes High".
                or getattr(self._session, "chosen_effort", None)
                # OR THE ROUTER'S ``auto`` SEED, which stands in for the standing
                # ``model_effort`` on a default-born Radient ``auto`` conversation
                # (PR #5048 round 2, MAJOR-2; see the carry below).
                or current.reasoning_effort == AUTO_EFFORT
            )
        ):
            # A PAIR WITH NO LEVEL IS NOT A REQUEST TO FORGET THE LEVEL (#2471).
            #
            # ``build_model_spec`` seeds the model's OWN default, and
            # ``Session.set_model`` assigns the spec BEFORE its same-pair early
            # return. So every level-less switch -- including a re-pick of the
            # row already in force, which is what the composer's model chip
            # sends whenever the user opens it and picks the current model --
            # silently rewrote the session's chosen depth to the seed. That is
            # the reported "I set Max and it went back to High": the model did
            # not change, so nothing on screen explained the revert, and every
            # later turn ran (and the selection journal stored) the seed.
            #
            # What carries is a CHOICE, not the current value: the level must
            # differ from the model's own default, which is the same
            # discriminator the terminal uses (``_spec_with_chosen_effort``).
            # Carrying an unchanged seed would promote it to a decision -- on a
            # switch it would be journalled as one, and the birth path (which
            # sends pair-only exactly when its resolved level is empty, see
            # ``attached._consume_model_override``) would store a level nobody
            # picked, against the documented "a seed, not a choice: it is never
            # STORED". A seed-level session therefore keeps this method's
            # historical behaviour.
            #
            # The level is carried through ``resolve_effort_in`` so a new
            # model that cannot express it lands on its nearest rung instead
            # of one it rejects -- the same stale-level clamp the ``if effort``
            # arm above applies.
            # THE CHOICE OUTRANKS THE SPEC. The spec's level can be a CLAMP
            # (a carry onto a narrower ladder leaves `xhigh` there while the
            # conversation still chose `max`), and preferring it here carried
            # the clamp onward — the reverse of the defect M1a named, and what
            # made a round trip through a narrow route lose `max` even after
            # the clamp stopped being RECORDED as the choice. The spec is
            # consulted only when no choice is held (a legacy sender that set
            # a non-seed level through `set_model` directly).
            #
            # ONE SEED DOES CARRY: the router's ``auto``. A conversation born at
            # default on Radient ``auto`` holds it in place of the standing
            # ``model_effort`` (``resolve_configured_effort_in``), so dropping it
            # as "just the seed" lost the operator's standing depth on the next
            # switch; ``resolve_carried_effort_in`` maps it back onto a target
            # that has no ``auto`` (PR #5048 review round 2, MAJOR-2).
            carry_level = getattr(self._session, "chosen_effort", None) or (
                current.reasoning_effort
                if current.reasoning_effort
                and (
                    current.reasoning_effort != current.reasoning_default_effort
                    or current.reasoning_effort == AUTO_EFFORT
                )
                else None
            )
            carried = resolve_carried_effort_in(
                spec.reasoning_efforts,
                spec.reasoning_default_effort,
                carry_level,
            )
            if carried is not None:
                spec = spec.model_copy(update={"reasoning_effort": carried})
        # THE DIAL SURVIVES A PAIR RE-PICK, and a re-pick is the ONLY case
        # (ui#1266, ui#1265). ``build_model_spec`` never seeds ``fast_mode`` -- a
        # premium tier must not arrive by inference -- and ``Session.set_model``
        # assigns the rebuilt spec BEFORE its same-pair early return, so a
        # re-pick of the row already in force cleared a dial the user had set.
        # That is exactly the RPC a draft created with the toggle on sends on its
        # first turn (``attached._consume_model_override``), so the owner dropped
        # to standard speed at the moment its viewer expected the tier it had
        # just chosen.
        #
        # The carry lives HERE, in the spec this method rebuilds, and not inside
        # ``Session.set_model``: that surface is also how the toggle itself lands
        # (``/fast off`` is a same-pair ``model_copy``), so a blanket preserve
        # there would erase the user's own OFF one edge later.
        #
        # A GENUINE switch does NOT carry it -- the tier is bought per model, and
        # re-arming it on a different route is how a switch costs money nobody
        # agreed to -- and it is carried only onto a route that SELLS the tier,
        # the same ``supports_fast_mode`` clamp the journal restore and the spawn
        # environment apply, because the alternative is a 400 on the next turn.
        if (
            current is not None
            and getattr(current, "fast_mode", False)
            and (spec.provider, spec.model_id) == (current.provider, current.model_id)
            and spec.supports_fast_mode
        ):
            spec = spec.model_copy(update={"fast_mode": True})
        # ``explicit``: the phone's model switch is a deliberate choice, so a
        # pinned fallback route is withdrawn even when it re-selects the model
        # the fallback displaced — see ``Session.set_model``.
        #
        # A carried (or clamped) level is not a decision. Only a level the
        # caller named or a deliberate entry onto an Auto-seeded router can
        # replace the held choice. The latter withdraws it, so the old depth
        # cannot appear displaced or return on the next switch. An explicit
        # ``auto`` likewise normalises to ``None``.
        switch: dict[str, Any] = {"explicit": True}
        if effort or reset_to_router_seed:
            switch["effort_choice"] = effort or None
        self._session.set_model(spec, **switch)
        # ``roster=False``: the child roster does not depend on the parent's
        # model, and the full registry pass is the one cost here that grows
        # with the roster (2.7 MB on the reported manager). The scheduled
        # coalescer keeps the roster current on its own cadence.
        self._refresh_state(roster=False)
        # The claim follows the model it is about: a switch can land on a
        # provider this host has no credential for, and a reader must not keep
        # reading the previous model's answer. ALL switch routes land here —
        # the phone's sheet, a peer's ``peer_set_model``, the desktop's
        # ``rehome_if_current`` — so this is the one place the claim can go
        # stale from a model change. Its credential read is SQLite, so it runs
        # off the session loop, and the reply does NOT wait for it: the switch
        # has already landed above, the selection publish has already withdrawn
        # a claim about a different provider (``refresh_model_selection``), and
        # under load each extra await is another wait for a saturated loop to
        # come back round. The claim follows within one read.
        self._schedule_model_access_publish()
        return f"model: {self._projection.model_label}"

    def _on_access_receipt(self, root: str, provider: str) -> None:
        """Republish the claim when THIS session's serving provider's receipt moved.

        Called from whichever thread wrote the receipt: receipts are THIS
        process's memory, so the writer is one of this process's own resolves,
        which may run on the session loop or off it (``asyncio.to_thread``,
        ``request_grant_sync`` from a worker). The republish is therefore handed
        to the session loop. Filtered on provider and root here, because the
        receipts are process-wide and several sessions on different roots and
        providers share them: a GitHub or another provider's change must not
        restate this band, and the republish recomputes the claim from the
        store and receipt rather than trusting anything the writer said.
        """
        if self._disposing:
            return
        spec = getattr(self._session, "effective_model", None) or getattr(
            self._session, "model", None
        )
        if spec is None or spec.provider != provider:
            return
        # The receipts' own spelling of a root, so both sides compare equal.
        from local_operator.network.credentials.effective import _root

        if root != _root(self._config_dir):
            return
        try:
            self._loop.call_soon_threadsafe(self._on_access_receipt_on_loop)
        except RuntimeError:  # the loop has closed: nothing is served any more
            return

    def _on_access_receipt_on_loop(self) -> None:
        # The revision moves BEFORE the schedule: a publish already in flight
        # joins rather than restarts (one read per edge), so it is this counter,
        # not a new task, that tells it the receipt it read is no longer the
        # newest one. Without it a receipt landing after that read was lost
        # until some later receipt (review #3427 R1-1, QA Q10).
        if self._disposing:
            return
        self._model_access_revision += 1
        self._schedule_model_access_publish()

    def close_access_listener(self) -> None:
        """Stop republishing on receipt changes. Idempotent and non-raising.

        :meth:`dispose` does this; a host that tears down WITHOUT disposing the
        handle (``ExecControl.aclose``, whose process may outlive the run) must
        call it, or the process-wide listener keeps this handle alive and keeps
        scheduling publishes into a store nothing serves any more.
        """
        remove = self._remove_access_listener
        self._remove_access_listener = lambda: None
        try:
            remove()
        except Exception:  # noqa: BLE001 — teardown must not fail on an unsubscribe
            logger.debug("effective-access unsubscribe failed", exc_info=True)

    def _schedule_model_access_publish(self) -> "asyncio.Task[None] | None":
        """Start (or join) the off-loop access-claim publish for the serving model.

        ONE READ PER MODEL EDGE. A genuine switch reaches this twice — from
        ``set_model_effort`` and from the ``ModelChangeEvent`` the switch emits —
        and both are asking about the same selector. A publish already in flight
        for that selector is returned rather than duplicated; a different
        selector starts a new one (the old one's stale guard then drops its
        answer). Kept on ``self`` for a strong reference, and deliberately NOT in
        ``_background_tasks``: that set is what ``is_busy`` reads as work a clean
        exit would destroy, and an additive claim read is not that.

        Outside a running loop (a synchronous host or test) it publishes inline,
        the historical behaviour.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.publish_model_access()
            return None
        spec = getattr(self._session, "effective_model", None) or getattr(
            self._session, "model", None
        )
        selector = f"{spec.provider}/{spec.model_id}" if spec is not None else ""
        pending = self._model_access_publish
        if (
            pending is not None
            and not pending.done()
            and self._model_access_publish_selector == selector
        ):
            return pending
        task = loop.create_task(self._publish_model_access_off_loop())
        self._model_access_publish = task
        self._model_access_publish_selector = selector
        return task

    async def _publish_model_access_off_loop(self) -> None:
        """:meth:`publish_model_access` with the credential read on a worker thread.

        WHY. The read is a SQLite open + query against the auth store, and on
        the session loop of a busy manager it was measured at up to 1.0 s
        (``scripts/bench_model_switch.py --condition parked``) — a stall every
        other client of that loop shared, during the one request the user is
        actively waiting on. The read moves to a thread; the store write stays
        on the loop that owns the store.

        STALE-READ GUARD. Another switch can land while the read is in flight
        (a second connection, a fallback edge); the claim is applied only if
        the model it was computed for is still the one serving, so a slow read
        can never overwrite a newer claim with an older model's answer. The
        newer switch publishes its own. The invariant is selector EQUALITY, not
        switch identity: an A→B→A sequence inside one read applies the first
        read's answer, which is correct because the claim is a function of the
        selector and the credential store alone (review round 1, R1-2).

        Never raises, like the synchronous form.
        """
        store = getattr(self._session, "_frontend_state_store", None)
        if store is None:
            return
        try:
            from local_operator.providers.model_access import serving_model_access_here

            spec = getattr(self._session, "effective_model", None) or self._session.model
            selector = f"{spec.provider}/{spec.model_id}"
            # LATEST RECEIPT WINS. A receipt that lands during the read bumps the
            # revision (on this loop) and joins this task, so the read is redone
            # until one completes with no receipt behind it. Bounded: each pass
            # needs a NEW receipt to trigger another, and receipts come from this
            # process's own resolves; the cap only stops a pathological writer
            # from holding ONE task open. The last pass is still applied, and a
            # receipt that arrived during it is handed to a fresh task below
            # rather than dropped.
            stale = False
            claim = None
            for _ in range(_MODEL_ACCESS_REREADS):
                revision = self._model_access_revision
                claim = await self._loop.run_in_executor(
                    _switch_executor(),
                    functools.partial(
                        serving_model_access_here, selector, config_dir=self._config_dir
                    ),
                )
                if self._disposing:
                    return
                stale = self._model_access_revision != revision
                if not stale:
                    break
            now = getattr(self._session, "effective_model", None) or self._session.model
            if f"{now.provider}/{now.model_id}" != selector:
                return
            store.refresh_model_access(claim)
            if stale and asyncio.current_task() is self._model_access_publish:
                self._model_access_publish = None
                self._schedule_model_access_publish()
        except Exception:  # noqa: BLE001 — additive state never fails its edge
            logger.debug("model access publication failed", exc_info=True)

    def publish_model_access(self) -> None:
        """Publish "can the session's model actually run here" (the composer band).

        The serve-side half of the claim the TUI host publishes from its own
        controller (``session/frontend_state.FrontendModelAccess``): a
        desktop-only session — served by THIS process, with no TUI host
        anywhere — otherwise carries no claim at all, and the band's "not
        signed in to <provider>" sentence can never render.

        Called at the edges that CHANGE the fact: this host taking the session
        up (``__init__``, before it serves any frame) and every model switch
        (see :meth:`set_model_effort`). Deliberately NOT from ``_refresh_state``:
        that runs after every folded event, and the credential read behind this
        is a SQLite one.

        NEVER RAISES: the claim is additive state, and a boot edge that cannot
        read a store must not fail the boot it rode in on. An unreadable store
        publishes ``None`` — "no claim" — rather than leaving a stale ``ok`` in
        place, which is the one degradation a reader could act on wrongly.
        """
        store = getattr(self._session, "_frontend_state_store", None)
        if store is None:
            return
        try:
            from local_operator.providers.model_access import serving_model_access_here

            spec = getattr(self._session, "effective_model", None) or self._session.model
            store.refresh_model_access(
                serving_model_access_here(
                    f"{spec.provider}/{spec.model_id}", config_dir=self._config_dir
                )
            )
        except Exception:  # noqa: BLE001 — additive state never fails its edge
            logger.debug("model access publication failed", exc_info=True)

    @_on_session_loop
    async def rehome_if_current(
        self,
        expected_selector: str,
        provider: str,
        model_id: str,
        *,
        from_pending: bool = False,
    ) -> str:
        """Move this session off an unreachable model — a COMPARE-AND-SET switch.

        WHY THIS IS NOT ``set_model``. A sign-in re-homes a session the user did
        not ask to move: they signed in to provider B while the conversation sat
        on provider A, whose credential is gone. The desktop decides which
        sessions are candidates from its own mirror (idle, stranded, bound here),
        but that read is a snapshot taken BEFORE this request: by the time it
        arrives the user may have already picked a model with ``/model``, and a
        blind switch would clobber a deliberate choice with a stale one. So the
        OWNER — the only party that can see its own live state — re-checks every
        term here, and applies nothing unless all of them still hold:

        * the selected model is STILL exactly ``expected_selector``;
        * the conversation is idle (no turn, gate, compaction, queued prompt or
          goal loop, and no running subagents) — a re-home must never cut across
          live work, since the model in force decides the NEXT request only and
          there is nothing to gain by racing a turn;
        * the outbound provider is STILL stranded (it was signed out again, or
          this device borrowed no credential for it);
        * the inbound provider is accessible HERE, on this process's own store.

        ``accessible`` is re-read from the store rather than trusted from the
        caller for the same reason the target is re-validated by
        ``receive_peer_model``: the sender may run under a different config root,
        and this process is the one that will run the turns.

        The receipt is a word — ``rehomed: <old> → <new>`` or ``kept: <why>`` —
        because the caller counts successes, and every refusal has to be legible
        in a log without the sentence that explains it. A successful switch also
        emits the transcript notice (``rehome_notice``), which is the only place
        the USER is told their session moved and why.

        ``from_pending`` is the turn-end RETRY of a refusal this owner already
        spoke (``_retry_deferred_rehome``). It changes the answer's shape, not
        the checks: a still-busy conversation re-arms silently (the sentence was
        said once, at the refusal), and every cannot-land path closes the arm
        through :meth:`_close_deferred_rehome` — speaking the close-out when the
        repair is still needed, silent when nothing is wrong any more. The
        first-login gate is re-applied on every attempt, retry included: the
        authority can lapse between the refusal and the turn end.
        """
        self._check_loop_thread()
        from local_operator.mobile import peer_model
        from local_operator.providers.model_access import (
            REHOME_BUSY_REPLY,
            credentialed_chat_providers_here,
            is_accessible,
            is_first_provider_login,
            is_stranded,
            rehome_deferred_notice,
            rehome_notice,
        )

        session = self._session
        current = peer_model.selected_label(session)
        if current != expected_selector:
            # The user (or a peer) picked something between the sign-in and this
            # request. Whatever they chose wins; a re-home never overwrites a
            # live decision — and a deferred arm this retry owns closes in
            # silence, because the choice is what replaced the complaint.
            self._close_deferred_rehome(from_pending, speak=False)
            return f"kept: the model moved to {current or 'nothing'} since the sign-in"
        old_provider = current.partition("/")[0]
        if self.is_conversationally_active():
            # The refusal is SPOKEN, not just returned: the caller counts it, but
            # only the conversation itself can tell the user their session did
            # not move and why (U1). Armed for the turn end at the same time —
            # this owner keeps the sentence's promise itself
            # (``_retry_deferred_rehome``), and a retry that is still busy keeps
            # the arm without re-saying what it already said.
            self._rehome_pending = (current, provider, model_id)
            if not from_pending:
                self._emit_notice(rehome_deferred_notice(current), "info")
            return REHOME_BUSY_REPLY
        try:
            if session.running_subagents() > 0:
                self._rehome_pending = (current, provider, model_id)
                if not from_pending:
                    self._emit_notice(rehome_deferred_notice(current), "info")
                return REHOME_BUSY_REPLY
        except Exception:  # noqa: BLE001 — an unreadable work state is assumed busy
            # Assumed busy, so the retry stays armed for the next turn end — the
            # same fail-closed reading ``_idle_for_rehome`` makes on the TUI side.
            self._rehome_pending = (current, provider, model_id)
            return "kept: this session's work state is unreadable"
        accessible = await asyncio.to_thread(
            credentialed_chat_providers_here, config_dir=self._config_dir
        )
        if accessible is None:
            self._close_deferred_rehome(from_pending, speak=True)
            return "kept: the credential store could not be read"
        if not is_stranded(old_provider, accessible):
            # The old provider works again: nothing is wrong to complain about.
            self._close_deferred_rehome(from_pending, speak=False)
            return f"kept: {old_provider} is signed in again"
        if not is_accessible(provider, accessible):
            self._close_deferred_rehome(from_pending, speak=True)
            return f"kept: {provider} is not signed in on this device"
        if not is_first_provider_login(accessible, provider):
            # The gate, re-applied on every attempt: a later provider login took
            # the authority away, and the conversation stays put — spoken, so the
            # promise is visibly withdrawn rather than silently dropped.
            self._close_deferred_rehome(from_pending, speak=True)
            return f"kept: {provider} is not this device's first provider login"
        # THE COMPARE RE-RUNS IMMEDIATELY BEFORE THE SET (review MAJOR/MINOR-1):
        # the checks above ran before the credential read yielded the loop, and a
        # pick or a turn landing inside that await would otherwise be clobbered —
        # the exact race the entry CAS exists to lose. Same-connection frames are
        # serialized by the dispatch chain, so this window needs another
        # connection (a phone or peer picking) or a turn starting; both are
        # reachable, and both must keep their choice.
        current = peer_model.selected_label(session)
        if current != expected_selector:
            self._close_deferred_rehome(from_pending, speak=False)
            return f"kept: the model moved to {current or 'nothing'} since the sign-in"
        if self.is_conversationally_active():
            # The SAME shape as the entry branches (round-2 MINOR-2): the pool
            # counts this reply as deferred, so the conversation must be told —
            # the silence here was one refusal that reached the receipt but not
            # the reader.
            self._rehome_pending = (current, provider, model_id)
            if not from_pending:
                self._emit_notice(rehome_deferred_notice(current), "info")
            return REHOME_BUSY_REPLY
        if self._disposing:
            # The LAST check before the set, and the third window (round-4 Q1):
            # a dispose landing while THIS retry was parked on the credential
            # read. The schedule and spawn guards cannot see it — the read
            # yielded the loop after they ran — and without this the set and
            # its notice would land on a handle that is going away, breaking
            # "retiring work begins no new work" at the one moment it still can.
            return "kept: the runtime is retiring"
        if not model_id:
            from local_operator.model.defaults import (
                OAUTH_SUGGESTED_MODELS,
                default_model_for,
            )

            # Keep the omitted ID through busy deferrals. Resolve it only at
            # the activation edge, with this owner's own credential snapshot.
            if provider in OAUTH_SUGGESTED_MODELS:
                model_id = default_model_for(provider, config_dir=self._config_dir) or ""
            if not model_id:
                self._close_deferred_rehome(from_pending, speak=True)
                return "kept: no automatic re-home model is configured"
        await self.set_model_effort(provider, model_id, None, reset_router_effort=False)
        # The answer comes from the read-back, never from the switch's own
        # receipt: ``set_model`` assigns the spec before its journal writes and
        # its stream notify, so a raise from a later step still leaves a switch
        # in force (see ``receive_peer_model``, which reads back for the same
        # reason).
        new_label = peer_model.selected_label(session)
        if new_label != f"{provider}/{model_id}":
            # The switch did not take, so the conversation is still on the
            # unreachable model: the repair is still NEEDED and cannot land —
            # the close-out speaks rather than leaving an arm that silently
            # re-tries at every later turn end (round-3 MINOR-3). ``speak``
            # matches every other still-stranded cannot-land branch.
            self._close_deferred_rehome(from_pending, speak=True)
            return f"kept: the switch did not take (still {new_label or 'nothing'})"
        self._rehome_pending = None
        self._emit_notice(rehome_notice(current, new_label), "info")
        return f"rehomed: {current} → {new_label}"

    def _close_deferred_rehome(self, from_pending: bool, *, speak: bool) -> None:
        """Close the deferred arm on a path where it can no longer land.

        The turn-end retry (``_retry_deferred_rehome``) is the promise
        ``rehome_deferred_notice`` makes ("until the turn ends") being kept; this
        is the other outcome, and it is SPOKEN once when the repair is still
        needed — a promise that silently evaporates is the round-1 U1 silence
        one turn later (round-2 M1/D6/Q2, D5/U3/Q1). ``speak=False`` is for the
        states where nothing is wrong any more (the old provider is credentialed
        again, or the user moved the model themselves), where the sentence would
        invent a complaint.

        A call that did not come from the retry never owned an arm and is a
        no-op, so the sign-in pass can call every branch uniformly.
        """
        if not from_pending:
            return
        armed = self._rehome_pending
        self._rehome_pending = None
        if armed is None or not speak:
            return
        from local_operator.providers.model_access import rehome_still_stranded_notice

        # ``info``: ``NoticeEvent.kind`` has no ``note`` rung on the wire yet
        # (design round 2, D7 — recorded as deferred in the PR thread), so this
        # paints one tier dimmer than the TUI's own notice for the same state.
        # The precedent the deferral cites is `_on_config_change`'s loosening
        # refusal ("``note`` … is NOT available to a runtime notice"), not an
        # approvals-default helper: that rung exists only for embedded hosts
        # (review round 3, NIT-1).
        self._emit_notice(rehome_still_stranded_notice(armed[0]), "info")

    def _schedule_rehome_retry(self) -> None:
        """Run :meth:`_retry_deferred_rehome` once the turn boundary is behind us.

        The hook fires inside the pipeline's ``finally``, still under
        ``_turn_lock`` (see ``_on_turn_settled``), and the retry's idle test
        reads that lock, so it lands on the NEXT loop iteration via ``call_soon``
        — the same shape ``_publish_busy_soon`` uses, including its closed-loop
        guard.

        A DISPOSING handle starts no retry: retiring work must not begin new
        turns of its own (round-3 MINOR-2), and the arm dies with the handle.
        The in-flight guard lives in :meth:`_spawn_rehome_retry`, which is where
        it can be exact — two ``call_soon`` callbacks can be queued before either
        runs, so only the loop-thread check sees them both.
        """
        if self._rehome_pending is None or self._disposing:
            return
        try:
            self._loop.call_soon(self._spawn_rehome_retry)
        except RuntimeError:
            # Loop closed under a disposing handle: nothing left to retry.
            return

    def _spawn_rehome_retry(self) -> None:
        """Start the ONE in-flight retry, held by reference like the naming errand.

        Both guards live here, not at the scheduling site: this runs on the
        loop thread with no await between the check and the ``create_task``, so
        it is the only place two queued settles can be told apart (round-3
        MINOR-2 — the probe's double move was exactly two retries passing the
        same CAS because the re-check precedes its own credential read).
        """
        if self._disposing:
            return
        task = self._rehome_retry_task
        if task is not None and not task.done():
            return
        task = self._loop.create_task(self._retry_deferred_rehome())
        self._rehome_retry_task = task
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        task.add_done_callback(self._forget_rehome_retry)

    def _forget_rehome_retry(self, task: asyncio.Task[None]) -> None:
        """Release the in-flight slot when the retry settles (or is cancelled)."""
        if self._rehome_retry_task is task:
            self._rehome_retry_task = None

    async def _retry_deferred_rehome(self) -> None:
        """The serve-side half of the deferral promise (round-2 M1/D6/Q2).

        The TUI retries at its own turn end (``_settle_deferred_rehome``); a
        session served by THIS process has no TUI, so without this the sentence's
        "until the turn ends" was a promise nobody kept and the conversation
        stayed on the unreachable model for good. The retry is the SAME
        compare-and-set with every term re-read — the first-login gate included —
        and either outcome SPEAKS through the owner: the ordinary move notice,
        or the close-out when the repair can no longer land.

        A handle that began retiring between the schedule and this task does
        nothing (see ``_spawn_rehome_retry``): the arm goes with the handle.
        """
        if self._disposing:
            return
        pending = self._rehome_pending
        if pending is None:
            return
        expected, provider, model_id = pending
        try:
            await self.rehome_if_current(expected, provider, model_id, from_pending=True)
        except Exception:  # noqa: BLE001 — a retry must never fail a settled turn
            logger.debug("deferred re-home retry failed", exc_info=True)
            self._rehome_pending = None

    @_on_session_loop
    async def receive_peer_model(
        self,
        provider: str,
        model_id: str,
        *,
        sender: dict[str, Any] | None = None,
    ) -> str:
        """Another local session switching this one's model (``peer_set_model``).

        Four steps, in this order, all on the session's own loop (design D1):
        validate against THIS runtime's config and credentials (off the loop —
        the catalogue and the credential store are blocking reads), apply
        through :meth:`set_model_effort` — the same switch the phone's model
        sheet uses, so the conversation keeps the reasoning level it already
        chose (effort is not on the wire in v1, and an absent level is carried
        across rather than reset to the model's seed — see ``set_model_effort``)
        — read back the model actually in force, and record a
        record-only peer card naming the sender, the old model and the new one.

        A refusal raises ``ValueError`` BEFORE anything is mutated, so it cannot
        half-switch; the dispatch turns it into the error frame the sender
        prints. A switch that validated but did not take is also a refusal: the
        answer comes from the read-back, never from the switch's own receipt.
        """
        self._check_loop_thread()
        from local_operator.mobile import peer_model
        from local_operator.model.configure import ModelSelectionRefused

        provider, model_id = peer_model.normalise_pair(provider, model_id)
        session = self._session
        old_label = peer_model.selected_label(session)
        try:
            spec = await asyncio.to_thread(peer_model.validate_peer_selection, provider, model_id)
        except ModelSelectionRefused as refused:
            raise ValueError(
                peer_model.refusal_detail(
                    refused.message,
                    _effective_label(session),
                    displaced=peer_model.displaced_selection(session),
                )
            ) from refused
        new_label = f"{spec.provider}/{spec.model_id}"
        if peer_model.already_selected(session, new_label):
            return peer_model.already_on_detail(new_label)
        # Re-selecting the model a pinned fallback displaced: the selection will
        # not move, the pin will be withdrawn (review round 2, N5).
        dropped = peer_model.pinned_fallback_label(session) if old_label == new_label else ""
        # Read BEFORE the switch: the question is whether a call was in flight
        # when the switch landed, which is what decides the "mid-turn" wording.
        busy = self.is_conversationally_active()
        calling = peer_model.provider_call_in_flight(session)
        apply_error: Exception | None = None
        try:
            await self.set_model_effort(spec.provider, spec.model_id, None)
        except Exception as error:  # noqa: BLE001 — the read-back below decides the answer
            # ``Session.set_model`` assigns the spec BEFORE its journal writes and
            # stream notify, so a raise from a later step can leave the switch in
            # force. The answer is read back from the session, never inferred from
            # the raise (review round 1, N1).
            apply_error = error
        # "Did it take" is the SELECTION test, never the effective label (review
        # round 2, M2): while a fallback serves the requested model the effective
        # label already equals it, so an apply that never ran would read as a
        # switch and write a false card. The effective label names what the
        # session is really on in the refusal.
        if not peer_model.already_selected(session, new_label):
            raise ValueError(
                peer_model.refusal_detail(
                    f"the switch to {new_label} did not take effect",
                    _effective_label(session),
                    displaced=peer_model.displaced_selection(session),
                )
            ) from apply_error
        await self._record_peer_model_switch(
            peer_model.audit_body(old_label, new_label, sender, dropped_fallback=dropped),
            sender or {},
        )
        if apply_error is not None:
            return peer_model.partial_switch_detail(
                old_label, new_label, apply_error, dropped_fallback=dropped
            )
        return peer_model.switched_detail(
            old_label,
            new_label,
            busy=busy,
            calling=calling,
            running_subagents=peer_model.running_subagent_count(session),
            dropped_fallback=dropped,
        )

    async def _record_peer_model_switch(self, body: str, sender: dict[str, Any]) -> None:
        """The target-side audit card (design D6), best effort.

        Record-only (``mailbox``, no wake) through the ordinary peer receive path,
        so it lands as the peer card every front end already renders with the
        sender's name, pid and model, and it never opens a turn. The switch has
        ALREADY happened when this runs; a failed card must not turn a switch
        into a reported failure, because the sender would then retry a switch
        that stuck.
        """
        try:
            await self.receive_peer_message(body, mode="mailbox", wake=False, sender=sender)
        except Exception:  # noqa: BLE001 — the switch stands whatever the card does
            logger.warning("the remote model switch's audit card was not recorded", exc_info=True)

    @_on_session_loop
    @_records_settings_result
    async def set_effort(self, effort: str, *, request_id: str | None = None) -> str:
        self._check_loop_thread()
        spec = self._session.model
        if effort not in spec.reasoning_efforts:
            # Split rather than falling through to one sentence: joining an
            # EMPTY ladder produced "accepts no rungs, not 'turbo'", a double
            # negative that reads as though the value were nearly right, and
            # "rung" is internal vocabulary no user-facing surface uses.
            if not spec.reasoning_efforts:
                raise ValueError(f"{spec.model_id} has no reasoning-effort levels; drop --effort")
            ladder = ", ".join(spec.reasoning_efforts)
            raise ValueError(f"{spec.model_id} accepts {ladder} \u2014 not '{effort}'")
        self._session.set_model(
            spec.model_copy(update={"reasoning_effort": effort}), effort_choice=effort
        )
        # No roster pass: an effort change cannot move a child row (see
        # ``set_model_effort``), and that pass is what scaled with the roster.
        self._refresh_state(roster=False)
        return f"effort: {effort}"

    @_on_session_loop
    async def slash(
        self,
        command: str,
        args: str,
        *,
        locality: str | None = None,
        capabilities: frozenset[str] | None = None,
    ) -> str:
        """Session-level slash commands — the ones with meaning off-terminal.
        TUI chrome (/help tables, /usage panels) is the phone UI's own job.

        THESE TWO VERBS ARE THIS METHOD'S WHOLE SURFACE, and it is why the runtime
        host cannot repeat carrier 5's defect: ``goal`` and ``compact`` are run,
        and everything else is refused by name before anything happens. A relaying
        caller is no more privileged here than a local one — there is no terminal
        to type into — while the TUI host's twin, which DOES type into the owner's
        terminal, decides its lane separately and sends everything outside its own
        session-scoped set to the per-verb-gated dispatcher instead
        (``network.types.may_run_slash_in_the_owners_terminal``; round 3, R3-1).
        """
        self._check_loop_thread()
        if command == "goal":
            # The authority travels even though ``/goal`` is not delete-scoped:
            # this method is the runtime's second door onto the dispatcher, and a
            # door that drops the connection's authority is how a gate ends up
            # covering one route only (round 1's V2, and round 2's R2-4).
            return await self.slash_images(
                command, args, None, locality=locality, capabilities=capabilities
            )
        if command == "compact":
            asyncio.ensure_future(self._session.compact_now())
            return "compacting context"
        raise ValueError(f"/{command} is terminal-only here")

    @_on_session_loop
    async def new_conversation(self) -> str:
        raise ValueError("start a new session from the session list")

    @_on_session_loop
    async def resume_session(self, session_id: str) -> str:
        raise ValueError("pick the session from the session list instead")

    @_on_session_loop
    async def receive_profile_save_result(self, receipt_id: str) -> str:
        """A hint confers no provenance: reverify the signed local result first."""
        self._session.queue_profile_save_result(receipt_id)
        return "profile receipt queued for verification"

    @_on_session_loop
    async def profile_action_status(
        self,
        *,
        action_id: str,
        receipt_id: str,
        profile_kind: str,
        profile_name: str,
        tool_call_id: str,
    ) -> ProfileActionReply:
        return self._session._profile_actions.status(
            action_id=action_id,
            receipt_id=receipt_id,
            profile_kind=profile_kind,
            profile_name=profile_name,
            tool_call_id=tool_call_id,
        )

    @_on_session_loop
    async def approval_answer(
        self, request_id: str, approved: bool, remember: bool
    ) -> str | ProfileActionReply:
        if request_id.startswith("prv_") and hasattr(self._session, "_profile_actions"):
            return self._session._profile_actions.activate(
                request_id, approved=approved, remember=remember
            )
        if type(approved) is not bool:
            raise ValueError("approval needs a boolean answer")
        await self._resolve_pending(request_id, approved, kind="approval", explicit=True)
        return "approved" if approved else "denied"

    @_on_session_loop
    async def submit_location_fix(
        self,
        frame: dict[str, Any],
        *,
        auth_device_id: str | None = None,
        cert_device_id: str | None = None,
        sig_verified: bool = False,
        transport_verified: bool = False,
    ) -> dict[str, Any]:
        submit = getattr(self._session, "submit_location_fix", None)
        if not callable(submit):
            return {
                "ok": False,
                "status": "location_unavailable",
                "error": "location_unavailable",
                "http_status": 503,
            }
        return await cast(Any, submit)(
            frame,
            auth_device_id=auth_device_id,
            cert_device_id=cert_device_id,
            sig_verified=sig_verified,
            transport_verified=transport_verified,
        )

    @_on_session_loop
    async def cancel_location_request(
        self,
        request_id: str,
        *,
        reason: str = "cancelled",
        by_device_id: str | None = None,
        by_transport_verified: bool = False,
        by_local_operator: bool = False,
    ) -> dict[str, Any]:
        cancel = getattr(self._session, "cancel_location_request", None)
        if not callable(cancel):
            return {"ok": True, "status": "cancelled"}
        return await cast(Any, cancel)(
            request_id,
            reason=reason,
            by_device_id=by_device_id,
            by_transport_verified=by_transport_verified,
            by_local_operator=by_local_operator,
        )

    def note_answer_surface(self, ask_id: str | None, surface: str) -> Callable[[], None] | None:
        """ADR 0009 R10: record which surface answered, before the answer lands.

        Synchronous and called by the control server just ahead of the answer
        op, so the note is in place when the answer's row reaches the run. Two
        plain attribute writes on the session (``Session.note_answer_surface``),
        which is why it needs no loop hop. Returns the session's undo (run by
        the server when the answer is refused), or ``None`` from a session
        without the capability.
        """
        note = getattr(self._session, "note_answer_surface", None)
        if callable(note):
            undo = note(ask_id, surface)
            return cast(Callable[[], None], undo) if callable(undo) else None
        return None

    @_on_session_loop
    async def ask_answer(
        self,
        request_id: str,
        value: str,
        question_index: int | None = None,
        by: str = UNVERIFIED_SURFACE,
        mesh_origin: Mapping[str, Any] | None = None,
    ) -> str:
        # ``question_index`` is accepted for protocol parity with the TUI handle
        # (U8 guard). An owned session assigns a DISTINCT request_id per question
        # (the gate loops one future per question), so the request_id is already
        # the per-question identity: a stale tap targets an id whose future is
        # gone and is rejected below. No separate index check is needed here.
        del question_index
        # THE LEGACY MIRROR (design §4). For one release a queued ask is also
        # projected as today's per-question card, whose request id is
        # ``"<ask_id>.<qidx>"``; an old client taps it and sends THIS op, so the
        # synthetic id has to resolve onto the whole-ask queue rather than onto a
        # gate future that never existed. Nothing else is touched: every other
        # request id is an approval or a live picker and falls through unchanged.
        # ``by`` is the label the RUNTIME stamped for this connection
        # (``asks/surfaces.stamp_answer_surface``): ``mirror`` only when the
        # frame proved the operator capability. The fail-closed default is for
        # a caller that never went through that seam.
        mirrored = await self._mirror_ask_answer(request_id, value, by=by, mesh_origin=mesh_origin)
        if mirrored is not None:
            return mirrored
        # Resolve with the QUESTION id the harness asked under — never our
        # request id, which the harness never saw.
        question_id = self._pending_question_ids.get(request_id, request_id)
        try:
            await self._resolve_pending(
                request_id, {question_id: [value]} if value else None, kind="ask"
            )
        except ValueError as exc:
            # Human, reconciling copy: a stale tap means another front end won.
            raise ValueError("that question was already answered") from exc
        return "answered"

    async def _mirror_ask_answer(
        self,
        request_id: str,
        value: str | None,
        *,
        by: str = UNVERIFIED_SURFACE,
        mesh_origin: Mapping[str, Any] | None = None,
    ) -> str | None:
        """Answer a queued ask through the legacy mirrored card id, or ``None``.

        ``None`` is "this is not a mirrored ask id" — the ordinary case on every
        runtime, and the one that keeps the blocking path byte-identical.
        An EMPTY value is a DISMISSAL in the blocking path's terms (today's Esc),
        so it declines the ask here too rather than recording a blank answer:
        the two paths must mean the same thing by the same tap.
        """
        from local_operator.asks import store as ask_store

        parsed = ask_store.parse_mirror_request_id(request_id)
        if parsed is None:
            return None
        ask_id, question_index = parsed
        queue = self._session.ask_queue()
        if queue is None:
            raise ValueError("this session's runtime predates queued asks")
        record = queue.find(ask_id)
        if record is None:
            raise ValueError("that question was already answered")
        if not value:
            # An EMPTY value is today's Esc and settles the WHOLE ask: a decline
            # is not a step of the multi-step flow.
            outcome = self._session.decline_ask(ask_id, by=by)
            if not outcome.get("ok"):
                raise ValueError(str(outcome.get("error") or "the decline was refused"))
            return "declined"
        questions = list(record.get("questions") or ())
        if not 0 <= question_index < len(questions):
            raise ValueError("that question was already answered")
        key = str(questions[question_index].get("id") or "")
        # THE LEGACY PATH IS INCREMENTAL (design §4, A2 addendum) and that is the
        # difference from the ops below: the old card answers ONE question per
        # tap, so this merges into the queue's draft and lets the LAST question
        # settle the ask in one atomic write. ``ask_respond`` stays atomic and
        # still refuses a partial map — a whole-ask client has no reason to send
        # one, and accepting it there would be a second, weaker contract.
        # The receiver-minted mesh origin (``network/origin.py``) rides only when
        # there is one, so a session from before the carriage keeps its call shape.
        origin_kwargs = _origin_kwargs(self._session.answer_ask_question, mesh_origin)
        outcome = self._session.answer_ask_question(ask_id, key, [value], by=by, **origin_kwargs)
        if not outcome.get("ok"):
            raise ValueError(str(outcome.get("error") or "the answer was refused"))
        if not outcome.get("settled"):
            total = len(questions)
            waiting = len(outcome.get("waiting") or ())
            # The card advances to the next unanswered question (the draft rides
            # the published rows), so the detail says where the tap landed rather
            # than claiming the ask is done.
            return f"answered {total - waiting} of {total}; the next question is on the card"
        # Await the delivery for the same reason the queued-ask op does: the
        # caller's "answered" claims the answer is durably RECORDED and its
        # delivery initiated. Awaiting the queue's reconcile is what initiates
        # it — the response row itself lands when the delivery path reaches its
        # append (the idle-spawned turn's first write), and the revision window
        # stays open until it does (design §10, the consumption bound).
        await _reconcile_asks_for_rpc(self._session)
        return "answered"

    def note_operator_chat(
        self, text: str, surface: str, proof: str = "", at_ms: int | None = None
    ) -> None:
        """Tell the session the operator's latest typed chat message and proof.

        ``surface``/``proof`` are the runtime dispatch's verdict
        (``RuntimeServer._operator_chat_surface`` / ``_attested_operator_chat``):
        a ``desktop``/``tui`` label ONLY when the prompt/steer frame proved this
        runtime's in-memory operator capability on a local attach connection, or
        the signed app attested this exact text (``proof="app-signature"``);
        else ``""`` (which CLEARS the record — a remote, relayed, phone or
        unproved message is the newest operator message). ``at_ms`` is the
        operator message's ORIGINAL wall-clock time when a LATE attestation
        upgrades a prompt already noted (``_on_operator_message_attested``):
        None stamps "now". Probed like every optional handle capability: a
        reduced handle is simply told nothing, fail-closed.
        """
        note = getattr(self._session, "note_verified_operator_chat", None)
        if callable(note):
            note(text, surface, proof, at_ms=at_ms)

    def ask_minted_here(self, ask_id: str) -> bool:
        """Whether this runtime process minted ``ask_id`` (F2 Part C).

        Read by the runtime's answer stamp OFF the session loop, so it reads
        only the session id and the process-local minted set
        (``asks/surfaces``). It must NOT call ``Session.ask_queue()`` there:
        that getter constructs the queue lazily, and racing the session loop's
        own construction could leave two queues. A session double with no
        ``session_id`` is asked through its queue instead; neither reads
        ``True`` for an ask this process did not mint (fail-closed).
        """
        from local_operator.asks.surfaces import minted_here

        session_id = getattr(self._session, "session_id", None)
        if isinstance(session_id, str) and session_id:
            return minted_here(session_id, ask_id)
        getter = getattr(self._session, "ask_queue", None)
        queue = getter() if callable(getter) else None
        probe = getattr(queue, "minted_here", None)
        return bool(probe(ask_id)) if callable(probe) else False

    def ask_proof_view(self, ask_id: str) -> dict[str, Any] | None:
        """The stored ask a phone's signature is checked against (``asks/answer_proof``).

        ``questions`` as THIS session's log holds them, and ``answered_surface``, the
        label on the record now (empty while unanswered, and for a decline, whose
        record carries no answer). Synchronous and read on the session's own loop by
        its caller, because ``ask_queue()`` builds the queue lazily there.
        """
        queue = self._session.ask_queue()
        record = queue.find(ask_id) if queue is not None else None
        if record is None:
            return None
        return {
            "questions": [dict(question) for question in record.get("questions") or ()],
            "answered_surface": str((record.get("answered_by") or {}).get("surface") or ""),
        }

    @_on_session_loop
    async def ask_respond(
        self,
        ask_id: str,
        answers: dict[str, list[str]],
        by: str = "",
        attachments: Mapping[str, Sequence["ImageContent"]] | None = None,
        mesh_origin: Mapping[str, Any] | None = None,
    ) -> str:
        """Answer a QUEUED ask (design §2.4). Additive op: an old registrant
        answers ``unknown op``, and a runtime without the queue refuses in words.

        Delivery is awaited rather than merely scheduled because it is what
        STARTS the delivery: the ACK's honest claim is that the answer is
        durably recorded and its delivery initiated. The response row itself
        lands when the delivery path reaches its append — the idle-spawned
        turn's first write, or the next boundary for a mid-turn steer — and the
        revision window stays open until it does (design §10, the consumption
        bound).
        """
        # ``attachments`` is passed ONLY when present, so a text-only answer calls
        # the session exactly as it always did (a reduced session double keeps
        # working). The keyword's presence on THIS signature is also what the
        # runtime advertises ``ask-attachments-v1`` from (``_takes_ask_attachments``):
        # a handle that takes it keeps the pictures, one that does not is
        # refused-not-stripped by every sender.
        kwargs: dict[str, Any] = {"attachments": attachments} if attachments else {}
        # Stored as ``answered_by.mesh_origin`` (mesh-origin-stamp §4).
        kwargs.update(_origin_kwargs(self._session.respond_ask, mesh_origin))
        outcome = self._session.respond_ask(ask_id, answers, by=by or "remote", **kwargs)
        if not outcome.get("ok"):
            raise ValueError(str(outcome.get("error") or "the answer was refused"))
        await _reconcile_asks_for_rpc(self._session)
        return "answered"

    @_on_session_loop
    async def bridge_decide(self, ask_id: str, question_id: str, word: str) -> str:
        """TB-02 P1: the VERIFIED door a bridge request is decided through.

        Reached only from the runtime's ``bridge_decide`` op — which the
        authority seam admitted (spawn capability or a verified operator/device
        signature over the composite ask#question#word target) and which minted
        the one-shot grant the dispatcher consumes at the point of effect. A
        plain ``ask_respond`` on a bridge ask is refused by the session.

        A ``site:v1:`` question (a headless node's per-site browser approval,
        ``browser_bridge/site_approval.py``) takes the session's async site door
        instead: its effect is a browser-bridge call, and it needs no Team
        Bridge runtime. A refusal keeps its typed ``code`` in the message so
        the surface can tell "unsigned" from "expired".
        """
        from local_operator.browser_bridge.site_approval import is_site_question_id

        site_door = getattr(self._session, "site_decide", None)
        if is_site_question_id(question_id) and site_door is not None:
            site_outcome = await cast(
                Callable[[str, str, str], Awaitable[Mapping[str, Any]]], site_door
            )(ask_id, question_id, word)
            if not site_outcome.get("ok"):
                raise ValueError(str(site_outcome.get("error") or "the decision was refused"))
            await _reconcile_asks_for_rpc(self._session)
            return "decided"
        outcome = self._session.bridge_decide(ask_id, question_id, word)
        if not outcome.get("ok"):
            raise ValueError(str(outcome.get("error") or "the decision was refused"))
        await _reconcile_asks_for_rpc(self._session)
        return "decided"

    @_on_session_loop
    async def ask_revise(
        self,
        ask_id: str,
        answers: dict[str, list[str]],
        by: str = "",
        mesh_origin: Mapping[str, Any] | None = None,
    ) -> str:
        """REVISE a queued ask's recorded answer before it is delivered (design §10).

        The same op family, the same atomic whole-ask body and the same awaited
        reconcile as :meth:`ask_respond`: what changes is INTENT, not shape. This
        is the sanctioned replacement of an answer the log already holds, so it
        supersedes while the response row is not yet DURABLE — or while an
        append of it is in flight — and refuses once it is, where a second
        ``ask_respond`` refuses on the first recorded answer. The caller must
        say REVISE in those words; no layer infers it from comparing values
        (design §10).

        THE HOP IS PART OF THE CONTRACT, not boilerplate: ``AskQueue.revise``
        justifies accepting on the ground that the durability check (durable
        row plus the in-flight commit guard) and the log append run on the
        session's own loop — the only writer of that row — so this body MUST run
        there too. Without it, a relay/desktop call would read the fold and
        write the log on the caller's thread, concurrently with ``reconcile`` on
        the loop, which is exactly the accepted-and-then-dropped interleaving
        §10 forbids.
        """
        # A revision's stamp is folded with the first answer's by the store, so an
        # unstamped or unverified revision voids ``verified`` (§2 rule 4, M-8).
        origin_kwargs = _origin_kwargs(self._session.revise_ask, mesh_origin)
        outcome = self._session.revise_ask(ask_id, answers, by=by or "remote", **origin_kwargs)
        if not outcome.get("ok"):
            raise ValueError(str(outcome.get("error") or "the revision was refused"))
        # Awaited for the same reason ``ask_respond`` awaits it: it starts the
        # delivery the word describes; the row itself lands at the delivery
        # path's append, and the window closes there (consumption, not the ACK).
        await _reconcile_asks_for_rpc(self._session)
        # The revision degrades to a first answer when the ask had none recorded;
        # saying "revised" there would be the one place this path lied.
        return "revised" if outcome.get("revised") else "answered"

    @_on_session_loop
    async def ask_decline(self, ask_id: str, by: str = "") -> str:
        """Decline a queued ask: explicit "no answer, decide yourself" (§2.4)."""
        outcome = self._session.decline_ask(ask_id, by=by or "remote")
        if not outcome.get("ok"):
            raise ValueError(str(outcome.get("error") or "the decline was refused"))
        await _reconcile_asks_for_rpc(self._session)
        return "declined"

    @_on_session_loop
    async def ask_dismiss(self, ask_id: str, by: str = "", reason: str | None = None) -> str:
        """Dismiss an ask from the view. Asks the model nothing, ever.

        An OPEN ask is accepted in EVERY live state (SA-D4, design §15, replacing
        D6's stopped-session gate); the refusal arrives as the ``ValueError`` below,
        in the queue's own words. Mid-turn the response row rides the steering
        queue to this turn's next boundary; the dismissal's own act injects
        nothing, and the deadline notice the ask had not delivered is a separate,
        still-owed row (fork A, 2026-10-16, design §14). ``dismiss_ask``'s
        ``_settled`` reconcile is what delivers either one.
        """
        outcome = self._session.dismiss_ask(ask_id, by=by or "remote", reason=reason)
        if not outcome.get("ok"):
            raise ValueError(str(outcome.get("error") or "the dismissal was refused"))
        await _reconcile_asks_for_rpc(self._session)
        return "dismissed"

    def has_admitted_command(self, command_id: str) -> bool:
        """Has this session already durably admitted ``command_id``?

        The DURABLE half of idempotency, and the half that survives a restart.
        ``prompt``'s own ``_prompt_commands`` map dedupes within one runtime's
        lifetime, but the case this exists for crosses lifetimes: a sender that
        crashed after the row was appended, or a wake supervisor that re-fired
        an occurrence it could not confirm, engages a NEW runtime whose
        in-memory map is empty. The transcript is what remembers.
        """
        if not command_id:
            return False
        transcript = getattr(self._session, "transcript", None)
        checker = getattr(transcript, "has_admitted_command", None)
        if not callable(checker):
            return False
        try:
            return bool(checker(command_id))
        except Exception:  # noqa: BLE001 — a dedupe probe must never fail a turn
            logger.debug("admitted-command probe failed", exc_info=True)
            return False

    def _gate_timeout_s(self) -> float | None:
        """How long THIS gate may wait. ``None`` means never time out.

        PARK, do not deny — the change the detached model forces. The old
        30-second cap assumed a gate only ever waited on a phone that might be
        in a pocket, so denying was the kind thing: the turn moved on instead
        of pinning a tool slot forever. Under this model the same wait usually
        means "the user stepped away from a session that is still running",
        and denying their write tool after thirty seconds answers a question
        nobody asked. The question is now held for
        ``runtime.unattended_gate_timeout`` hours (default 24, so it spans an
        overnight) and the user answers it when they come back.

        The short cap survives for exactly the case it was written for: no
        client can present the card at all. With an interface attached — a
        terminal, a phone, or a desktop pane holding this conversation —
        something can show the question to someone; with nothing attached the
        card exists only in this process's memory, and a bounded wait is still
        the honest behaviour there.
        """
        if self._registrant is None:
            # No control socket at all: an embedded or reduced host, where the
            # card exists only in this process's memory and no front end can
            # ever be attached to it. This is the case the ordinary cap was
            # written for, and it keeps that constant meaningful — shortening
            # it still shortens a gate, rather than being quietly ignored
            # because the policy stopped reading it.
            return PENDING_REQUEST_TIMEOUT_S
        parked = self._parked_timeout_s()
        if self._attached_surfaces() or self._desktop_notification_available():
            # Something can PRESENT the card, or an OS banner can reach a person
            # out of band. This is the attachment predicate, not the attention
            # one: parking is a bet that a question will eventually be seen, which
            # a mounted pane settles whether or not anyone is looking this second.
            return parked
        # Nothing is presenting the card. A parked gate is still preferable to
        # a denial when the user has an out-of-band way to be told about it
        # (the desktop notification), so the configured cap applies here too —
        # the short cap is reserved for the case where notification is off and
        # nobody could learn of the question at all.
        #
        # REACHABILITY IS NOT THE NOTIFY FLAG ALONE. Once announcements route
        # by surface, "reachable" means "some surface is watching OR an OS
        # notification can actually be delivered" — the watching case is
        # handled above, and this is the remaining out-of-band leg.
        #
        # AND THE BANNER HAS TO BE ONE THIS SESSION MAY RAISE. A hidden session
        # (``_session_may_announce`` false: an agent-opened run the operator's
        # listings do not show) never reaches the OS leg of `_announce_pending`,
        # so the notify flag alone would promise a person who is never told:
        # measured before this arm existed, an unattached `agent-shell` gate
        # parked for 86,400 s with zero toasts, holding the process and stalling
        # whatever waited on it (PR #1436 agent review round 1, F2). The same
        # predicate as the announce leg, so the two cannot disagree about who
        # can learn of the question.
        from local_operator.tui.notify import notifications_enabled

        try:
            reachable = notifications_enabled()
        except Exception:  # noqa: BLE001 — an unreadable setting is "not reachable"
            reachable = False
        if reachable and not _session_may_announce(getattr(self, "_session", None)):
            reachable = False
        return parked if reachable else PENDING_REQUEST_TIMEOUT_S

    def _parked_timeout_s(self) -> float | None:
        """The configured park duration, never SHORTER than the ordinary cap.

        ``PENDING_REQUEST_TIMEOUT_S`` is the floor rather than a separate
        branch, and that keeps one property true: whatever this returns, a gate
        always waits at least as long as it did before this change. It is also
        what keeps the constant meaningful — a test (and a user) that shortens
        it to make a gate expire quickly still gets a gate that expires
        quickly, instead of silently waiting the configured 24 hours because
        the policy stopped reading the constant at all.
        """
        hours = self._unattended_gate_hours()
        if hours <= 0:
            return None
        return max(PENDING_REQUEST_TIMEOUT_S, float(hours) * 3600.0)

    def _unattended_gate_hours(self) -> int:
        """``runtime.unattended_gate_timeout`` in hours; 0 means never."""
        try:
            from local_operator.config import ConfigManager
            from local_operator.paths import config_dir

            values = ConfigManager(config_dir()).get_config().values
            section = values.get("runtime")
            if isinstance(section, dict) and "unattended_gate_timeout" in section:
                return max(0, int(section["unattended_gate_timeout"]))
        except Exception:  # noqa: BLE001 — a bad setting must not pin a turn
            logger.debug("could not read runtime.unattended_gate_timeout", exc_info=True)
        return DEFAULT_UNATTENDED_GATE_TIMEOUT_H

    def _install_interactivity_probe(self) -> None:
        """Let the MODEL know whether a question can be PRESENTED to anyone.

        The runtime is the only component that knows — it owns the control
        socket's connection table — and the session's goal-state holder is
        the established seam for live session state reaching the next turn's
        prompt (the same route ``/goal`` and ``/team`` use). Installing a
        probe rather than pushing a value keeps this O(1) in attach churn:
        the prompt closure asks at turn start, so a viewer that comes and
        goes fifty times costs exactly one line of context, and no transcript
        row is ever written for an attach or a detach.

        It reads ATTACHMENT, never attention. The attention predicate is the
        one that told a focused, visible desktop app's own session that nobody
        was at a screen, because the machine-wide record could not name the
        conversation (see ``docs/design/attached-interface-signal.md``); it also
        flaps with window focus, which is the one thing a block inside the
        persisted system prefix must never do.
        """
        # The greeting's FIRE-TIME gate (review round 1, R-3) rides the same
        # install, because it needs the same thing — the connection table this
        # runtime owns — and the same lifetime. A separate probe rather than the
        # interactivity one: that answer counts relayed and phone surfaces,
        # which the operator named as places the greeting must NOT land.
        try:
            self._session._aida_attended_probe = lambda: bool(self._attended_surfaces())
            self._session._aida_inline_ui_probe = self._attended_inline_ui_surface
        except Exception:  # noqa: BLE001 — a session without the slot keeps its default
            logger.debug("could not install the attended probe", exc_info=True)
        # R2-2: the item ladder's rung-4 stand-down reads the same surface table,
        # through the session's own `_notify_tui_evidence` seam. A TUI ATTACHED to
        # this session is a TUI RENDERING it (an attach names the one conversation
        # the front end shows), which is the watched half of the predicate; the
        # ACTIVE half needs the TUI's input evidence, and with none reported the
        # probe answers None — unknown, which notifies rather than suppresses
        # (contract §6.3). Installed here so the answer is live, not captured.
        try:
            self._session._notify_tui_probe = self._tui_viewer_active
        except Exception:  # noqa: BLE001 — an unsettable slot keeps its default
            logger.debug("could not install the inbox TUI probe", exc_info=True)
        holder = getattr(self._session, "_goal_state", None)
        if holder is None or not hasattr(holder, "interactive_probe"):
            return
        try:
            holder.interactive_probe = lambda: bool(self._attached_surfaces())
        except Exception:  # noqa: BLE001 — an unsettable holder is not fatal
            logger.debug("could not install the interactivity probe", exc_info=True)

    def _tui_viewer_active(self) -> bool | None:
        """Is a TUI showing THIS conversation with the operator active in it?

        ``None`` when the answer cannot be established — no TUI attached, or a
        TUI that reports no input evidence — and the caller treats that as "raise
        the banner" (contract §6.3: every unknown fails toward notifying).

        THE TWO HALVES ARE DELIBERATELY SEPARATE. An attach proves a terminal is
        RENDERING this session; it says nothing about whether anyone is at the
        keyboard. The activity half is the TUI's own ``activity`` report (its
        Key/MouseDown edges, throttled, contract §6.1); a runtime that predates
        it, or a TUI that has sent none, leaves the answer unknown — which
        suppresses nothing.
        """
        reader = getattr(self._registrant, "tui_input_age_s", None)
        if not callable(reader):
            return None
        watching = "attach" in self._attached_surfaces() or "tui" in self._watching_surfaces()
        if not watching:
            return None
        try:
            age = reader()
        except Exception:  # noqa: BLE001 — an unreadable probe is unknown
            return None
        if not isinstance(age, (int, float)) or isinstance(age, bool):
            # A registrant whose probe answers something other than a number is
            # "cannot tell", not "active": the fail-open direction is to notify.
            return None
        # Imported here, not at module scope: `tui.attention` is a UI-tier
        # module and this file must stay importable without it (same rule as
        # every other server→tui read).
        from local_operator.tui.attention import ATTENTION_INPUT_EVIDENCE_S

        return float(age) <= float(ATTENTION_INPUT_EVIDENCE_S)

    def _attended_surfaces(self) -> frozenset[str]:
        """Local human front ends on this runtime (``RuntimeServer.attended_surfaces``).

        Empty for a registrant that predates the reader: an older server cannot
        say, and the gate this feeds must WITHHOLD when it cannot tell (the
        withheld greeting is re-armed by the next attended moment, while a wrong
        "attended" spends it where nobody can read it).
        """
        reader = getattr(self._registrant, "attended_surfaces", None)
        if not callable(reader):
            return frozenset()
        try:
            return frozenset(cast("frozenset[str]", reader()))
        except Exception:  # noqa: BLE001 — unreadable means "cannot tell"
            logger.debug("could not read the attended surfaces", exc_info=True)
            return frozenset()

    def _attended_inline_ui_surface(self) -> tuple[str, bool] | None:
        """Attended surface and inline-UI capability for Aida's first-run wake."""
        reader = getattr(self._registrant, "attended_inline_ui_surface", None)
        if not callable(reader):
            return None
        try:
            return cast("tuple[str, bool] | None", reader())
        except Exception:  # noqa: BLE001
            logger.debug("could not read attended inline-UI surface", exc_info=True)
            return None

    def aida_onboarding_needs_nudge(self) -> bool:
        """Cheap stat check for desktop lease beats: True when onboarding.json changed
        or holds an armable greeting request for Aida's live runtime."""
        session = self._session
        if not getattr(session, "_aida_duty", False) or self._disposing:
            return False
        root = self._config_dir or getattr(session, "_config_dir", None)
        if root is None:
            return False
        try:
            from local_operator.aida import onboarding as aida_onboarding
            from local_operator.aida import state as aida_state

            root_path = Path(root)
            ob_path = aida_state.onboarding_path(root_path)
            if not ob_path.exists():
                return False
            return aida_onboarding.greeting_armable(root_path)
        except Exception:  # noqa: BLE001
            return False

    def aida_attended(self) -> None:
        """A local human surface arrived: let a withheld greeting re-arm now.

        Called by ``RuntimeServer._note_attended`` on the session's loop. The
        session decides whether it is hers and whether anything is owed; this is
        only the doorbell.
        """
        hook = getattr(self._session, "aida_attended", None)
        if callable(hook):
            hook()

    def _desktop_notification_available(self) -> bool:
        reader = getattr(self._registrant, "notification_surfaces", None)
        if callable(reader):
            try:
                return "desktop" in cast("frozenset[str]", reader())
            except Exception:  # noqa: BLE001 — an unknown lease restores OS fallback
                logger.debug("could not read desktop notification reachability", exc_info=True)
        return False

    def _watching_surfaces(self) -> frozenset[str]:
        """Which kinds of surface are watching, for notification routing.

        Falls back to the attach COUNT when the registrant is too old to
        answer by kind: a runtime published by an older release still knows
        how many terminals are attached, and treating "some terminal" as
        "something is watching" preserves the previous behaviour exactly
        rather than inventing a toast that release never sent.
        """
        server = self._registrant
        reader = getattr(server, "watching_surfaces", None)
        if callable(reader):
            try:
                return frozenset(cast("frozenset[str]", reader()))
            except Exception:  # noqa: BLE001 — routing must never raise into a gate
                logger.debug("could not read the watching surfaces", exc_info=True)
        return frozenset({"attach"}) if self._attached_clients() > 0 else frozenset()

    def _attached_surfaces(self) -> frozenset[str]:
        """Which kinds of surface can PRESENT a question, for the MODEL.

        The ATTACHMENT predicate, not the attention one: see
        ``RuntimeServer.attached_surfaces`` for why those are different questions
        and why focus is absent from this one. This is what the interactivity
        probe reads, so it is what decides the ``<interactivity>`` block the
        model carries.

        Falls back to the narrow answers an OLDER registrant can still give. Two
        of them, in this order, and the order is the point:

        1. ``watching_surfaces()`` — the ATTENTION question. Attention is a
           strict SUBSET of attachment (a surface somebody is looking at can
           present a card), so an older registrant's attention answer is sound
           evidence of attachment. Reading it first is what keeps a PHONE
           watcher parking a gate on a mixed-version fleet, which is the case
           ``test_parked_gates.test_a_phone_watching_parks_for_the_configured_day``
           pins.
        2. ``attach_clients()`` — the same question one bit wide, and the
           reading this handle's own probe already had available.

        Both arms can only ever turn "unattached" into "attached". That is the
        direction the whole predicate is biased: a wrong "attached" costs a
        parked gate and a late answer, a wrong "unattached" costs a turn that
        gives up on a question the operator was ready to answer.
        """
        server = self._registrant
        reader = getattr(server, "attached_surfaces", None)
        if callable(reader):
            try:
                return frozenset(cast("frozenset[str]", reader()))
            except Exception:  # noqa: BLE001 — an unreadable probe must not fail a turn
                logger.debug("could not read the attached surfaces", exc_info=True)
        watching = self._watching_surfaces()
        if watching:
            return watching
        return frozenset({"attach"}) if self._attached_clients() > 0 else frozenset()

    def _session_id_for_resume(self) -> str:
        """The id a notification's click-through reopens, best effort."""
        server = self._registrant
        record = getattr(server, "record", None)
        session_id = getattr(record, "session_id", "") or ""
        if session_id:
            return str(session_id)
        return str(getattr(self._session, "session_id", "") or "")

    def _attached_clients(self) -> int:
        """How many front ends could present a card right now."""
        server = self._registrant
        counter = getattr(server, "attach_clients", None)
        if not callable(counter):
            return 0
        try:
            return int(cast(int, counter()))
        except Exception:  # noqa: BLE001
            return 0

    async def _record_gate_timeout(
        self, tool: str, description: str, kind: str = "approval", *, waited_s: float
    ) -> None:
        """Append the row that says NOBODY WAS THERE.

        A denial and an expiry look identical to the model otherwise, and they
        are different facts: one is the user's decision, the other is the
        absence of one. Without this row the next turn reads "the user denied
        this" and adjusts its plan around a choice nobody made.

        ``waited_s`` IS THE CALLER'S, never re-derived here. It must be the
        timeout the gate passed to ``asyncio.wait_for`` when its wait began.
        This used to call ``_gate_timeout_s()`` again at write time, and that
        policy is live: a gate that opened with nothing attached waited the
        short cap, a phone attaching mid-wait flipped the policy to the
        day-long park, and a 30-second expiry was recorded — and replayed to
        the model and the phone — as ``waited_s: 86400`` (PR #3030 QA, X1).
        Keyword-only and required so no caller can fall back to the re-read.
        """
        transcript = getattr(self._session, "transcript", None)
        append = getattr(transcript, "append_message", None)
        if not callable(append):
            return
        try:
            # A MESSAGE entry carrying a CustomMessage, not `append_custom`.
            # `build_llm_history` ignores custom ENTRIES by design, so the row
            # this method's own docstring promises would reach the model
            # reached nobody — not the model, and not the viewer that replays
            # the same history (round 1, D2/U2). A wake receipt has always
            # taken this shape for exactly that reason.
            from local_operator.harness.types import CustomMessage

            result = append(
                CustomMessage(
                    custom_type=GATE_TIMEOUT_CUSTOM_TYPE,
                    attribution="system",
                    details={
                        "tool": tool,
                        "description": description,
                        # The gate KIND: an unanswered `ask` was not "denied",
                        # and describing it in the approval gate's vocabulary
                        # told the user something that did not happen (D12).
                        "kind": kind,
                        "waited_s": waited_s,
                    },
                )
            )
            if inspect.isawaitable(result):
                await result
        except Exception:  # noqa: BLE001 — the denial still stands
            logger.debug("could not record the unattended gate timeout", exc_info=True)

    async def _raise_gate_item(
        self, kind: str, gate_title: str, gate_detail: str, wait_id: str
    ) -> None:
        """Give the session the chance to raise its inbox row for this gate.

        The OWNER decision belongs to the session graph, not to this handle: a
        delegated child inherits this very closure (``harness/subagent.py``
        takes ``parent_session._request_approval``), so the session the gate
        parks on is the CHILD while the conversation the operator reads is the
        parent's. ``Session.raise_gate_item`` resolves that walk and applies the
        rest of the inbox gate to the owner it resolves.

        ``wait_id`` is the id this gate minted for THIS park (``request_id``
        above, one per question on the ask path), and it is what the row's key
        names — not the tool. A repeat signal inside one wait updates one row;
        a SECOND wait, whether a concurrent card in a parallel batch or a park
        arriving after the operator dismissed the first row, is a new row they
        can see. The tool cannot be the key: the store revives a dismissed row
        only on a priority escalation, and every gate row is already ``high``.

        Probed with ``getattr`` like every other host-optional seam on this
        handle (``set_ask_reach`` below, ``set_record_pending`` in
        ``_announce_settled``): a reduced session double has no inbox, and the
        gate must never depend on one. The raise itself never raises — the card
        is parked by now, and the row is the thing that may be lost, never the
        wait.

        The seam is TYPED rather than left ``Any``: ``getattr``'s three-argument
        form widens to ``object`` for the analyzer, which then cannot await the
        result (pyright: `"object" is not awaitable` — caught by CI, not by the
        local gate). Naming the contract also says what a reduced host would
        have to implement to carry an inbox.
        """
        raiser: Callable[[str, str, str, str], Awaitable[None]] | None = getattr(
            self._session, "raise_gate_item", None
        )
        if raiser is None:
            return
        await raiser(kind, gate_title, gate_detail, wait_id)

    async def _clear_gate_item(self, kind: str, wait_id: str) -> None:
        """Dismiss the inbox row raised for a local gate once it settles."""
        clearer: Callable[[str, str], Awaitable[None]] | None = getattr(
            self._session, "clear_gate_item", None
        )
        if clearer is None:
            return
        await clearer(kind, wait_id)

    async def _clear_active_gate_items(self) -> None:
        """Dismiss any still-open local gate rows minted by this handle."""
        for request_id, kind in list(self._active_gate_items.items()):
            await self._clear_gate_item(kind, request_id)
            self._active_gate_items.pop(request_id, None)

    def _schedule_exit_gate_clear(self) -> None:
        """Loop-thread helper triggered by :meth:`refuse_gates_for_exit`."""
        if not self._active_gate_items or self._loop.is_closed():
            return
        if self._gate_clear_task is not None and not self._gate_clear_task.done():
            return
        self._gate_clear_task = self._loop.create_task(self._clear_active_gate_items())

    def reannounce_pending(self) -> None:
        """Re-run the announcement for a gate that is STILL parked.

        Called by the registrant when the last viewer detaches. The routing
        decision is made once, when the gate opens, so a gate opened while
        somebody was watching correctly sent no toast — and then the user
        closed the terminal and was never told (round 3, B2). This re-runs
        the decision against the surfaces watching NOW.
        """
        parked = self._parked_announcement
        if parked is None:
            return
        self._announce_pending(*parked)

    def _announce_pending(self, kind: str, title: str, detail: str) -> None:
        """Publish that this session is WAITING FOR A PERSON, and say so.

        A parked gate holds ~283 MB resident for up to a day, so the cost has
        to be findable: the record's ``pending`` field puts it in `lop
        sessions` and sorts it first in the picker, and the notification tells
        the user out of band. A parked gate nobody can see is a process nobody
        can find.

        THE DURABLE HALF RUNS EVEN WHEN NOTIFICATIONS ARE OFF, and the OS half
        does not. A silenced process is a test surface (see
        ``tui.notify.suppress_notifications_for_process``), and a test surface
        still owes the honest record — ``pending`` is what keeps a parked gate
        findable in `lop sessions`, and it is read by the operator's own tooling
        and by every later assertion about the session's state. What is skipped
        is the out-of-band leg: the routing probe over watching surfaces, the
        desktop-presence read and the composition, all of which exist only to
        decide whether to put a banner on somebody's screen.
        """
        # Remembered so a later detach can re-run this decision (B2). Held
        # until the gate settles, which is the only point the question stops
        # being owed.
        self._parked_announcement = (kind, title, detail)
        server = self._registrant
        setter = getattr(server, "set_record_pending", None)
        if callable(setter):
            try:
                setter(kind)
            except Exception:  # noqa: BLE001
                logger.debug("could not publish the pending state", exc_info=True)
        from local_operator.tui.notify import notifications_enabled

        if not notifications_enabled():
            # `notifications_enabled` reads the process environment fresh, so a
            # kill switch turned on mid-run (a session that just switched to the
            # mock hosting) silences a gate that parks afterwards — and
            # `reannounce_pending` on a detach re-reads it the same way.
            return
        if not _session_may_announce(getattr(self, "_session", None)):
            # THE OS LEG ONLY, and the durable half above has already run: a
            # hidden session's parked gate stays findable in `lop sessions` and
            # on the phone, because the session that owns it may itself be
            # waiting on it. What is skipped is the banner — a session the
            # operator's listings do not show must not put a card on his lock
            # screen announcing work he cannot see (`_session_may_announce`).
            # Re-checked on a re-announce, so a run resumed into a visible form
            # still gets its toast.
            return
        # ROUTE TO WHATEVER IS WATCHING; fall out to the OS only when nothing
        # is. The old test was `attached_clients() > 0`, which counts only
        # terminals — so a user whose PHONE was watching got a desktop toast
        # for a card already on their phone, and the desktop was the one
        # surface they were not looking at.
        #
        # Both watching surfaces deliver this card already, by different
        # means: an attached terminal paints it in-band, and the mobile relay
        # (a ``daemon`` client) carries it in the projection push that
        # ``_notify`` has already made. Neither needs a second channel, which
        # is why this is a routing decision and not a new transport.
        surfaces = self._watching_surfaces()
        if surfaces:
            return
        if self._desktop_notification_available():
            # A background window is not interactive, but its main process
            # owns notification delivery while leased. Falling through would
            # post both Electron and detached-runtime OS toasts.
            return
        try:
            from local_operator.tui.notify import (
                APP_NAME,
                CONTEXTS,
                detached_notify,
                sanitize_text,
                session_names_in_notifications,
            )

            # TITLE IS THE SESSION NAME ONLY. " needs you" used to be appended
            # AFTER the 80-char cap, so a long model-written name produced a
            # 105-char title and the OS clipped exactly the two words that
            # explained the banner (round 3, D11). The state category rides
            # the subtitle, which is a field of its own and cannot be clipped
            # away by the name — the same place cmux and the in-band notifier
            # already put it.
            #
            # `sanitize_text` for the same reason every other path does it:
            # the name is model-written and reaches argv (D16).
            #
            # `display.notification_session_name` gates this leg too. The flag
            # exists to keep a model-written name off a screen other people can
            # see, and a detached runtime's gate toast reaches the same lock
            # screen as every other banner — a flag that governed only some of
            # them would make its own settings copy false (review round 1, M2).
            name = APP_NAME
            if session_names_in_notifications():
                name = sanitize_text(getattr(self._session, "conversation_name", "") or "lop")
            # The body names the ACTION when there is one, and otherwise falls
            # back to the shared vocabulary — an `ask` with no text used to
            # render as the bare word "question" with no hint it was a
            # question rather than an approval.
            #
            # Composed by `notifications.compose.gate_body` rather than inline,
            # so this leg and every other gate surface cannot drift: the rule it
            # carries (never `f"{title}: {detail}"`, because a tool's
            # `describe_approval` already leads with its own action word and the
            # title IS the tool name — round 4, Q3) is one that was fixed here
            # once and would have to be re-fixed in each new surface otherwise.
            from local_operator.notifications import gate_body

            detached_notify(
                name,
                gate_body(kind, title, detail),
                session_id=self._session_id_for_resume(),
                subtitle=CONTEXTS.get(kind, ""),
            )
        except Exception:  # noqa: BLE001 — a toast must never affect the gate
            logger.debug("detached notification failed", exc_info=True)

    def _announce_settled(self, remaining: PendingRequest | None = None) -> None:
        """Retire the resolved gate's claim without sending another toast."""
        # Update FIRST so a detach cannot replay the retired upload. The
        # phone card's detail is empty for asks, including secret questions.
        self._parked_announcement = (
            (remaining.kind, remaining.title, remaining.detail) if remaining else None
        )
        server = self._registrant
        setter = getattr(server, "set_record_pending", None)
        if not callable(setter):
            return
        try:
            # An open QUEUED ask still owes the operator an answer after the
            # gate settles: hand the claim back to it rather than clearing a
            # fact that is still true (``_sync_queued_ask_pending``).
            if remaining is not None:
                setter(remaining.kind)
            elif getattr(self, "_queued_asks_open", False):
                setter("ask", queued=True)
            else:
                setter(None)
        except Exception:  # noqa: BLE001
            logger.debug("could not clear the pending state", exc_info=True)

    # -- the completion ladder's last rung ---------------------------------

    def attach_turn_journal(self, writer: Any | None) -> None:
        """Wire the runtime's turn journal onto this handle's turn boundaries.

        Called once by ``process.amain``, before the control socket listens and
        before the boot inbox drain — both of which can start a turn, so a
        journal attached later would miss exactly the turns a boot-time kill
        lands in.

        TWO BOUNDARIES, AND EACH RIDES THE CHOKE POINT THAT ACTUALLY COVERS
        EVERY TURN:

        * the OPEN rides ``Session.note_turn_open``, called from
          ``_run_turn_pipeline`` — the one place the session's own comment calls
          the single choke point every spawn path funnels through. A queue-only
          hook would leave a peer wake, a scheduled wake and a resume catch-up
          with no row, and those are precisely the turns nobody is watching.
        * the CLOSE rides ``_on_turn_settled``, which already owns the single
          turn-boundary slot on ``Session`` (see its docstring).

        Best-effort by construction: the journal itself never raises (see
        ``TurnJournal``), and a session that never grew the start hook simply
        gets a journal that only closes — never a handle that fails to build.
        """
        self._turn_journal = writer
        if writer is None:
            return
        if hasattr(self._session, "note_turn_open"):
            self._session.note_turn_open = self._note_turn_open

    def _note_turn_open(self, command_id: str = "") -> None:
        """Open the journal row for a turn that is starting.

        Non-raising, because its caller is the head of a turn: evidence ABOUT
        work may never be a precondition for doing it.
        """
        writer = self._turn_journal
        if writer is None:
            return
        try:
            writer.open_turn(command_id=command_id or "")
        except Exception:  # noqa: BLE001 — an instrument is never a turn failure
            logger.debug("turn journal open failed", exc_info=True)

    def _note_turn_boundary(self, tool_name: str) -> None:
        """Record the last completed tool boundary of the turn in flight."""
        writer = self._turn_journal
        if writer is None or not tool_name:
            return
        try:
            writer.note_boundary(tool_name)
        except Exception:  # noqa: BLE001 — see ``_note_turn_open``
            logger.debug("turn journal boundary failed", exc_info=True)

    def _journal_end_cause(self) -> str:
        """How the turn that just settled ended, in the journal's vocabulary.

        Read from the session's OWN state rather than from this handle's
        bookkeeping, because this hook fires for openers this handle never
        queued: a wake or a resume catch-up has no ``_last_prompt_failure`` to
        read. Ordered by specificity — a latched cut-off cause is the runtime's
        own statement about why it is leaving, which is exactly what a successor
        wants out of a row, and the deliberate token is recorded the same way
        (it is what keeps a user's own stop from reading as an error).
        """
        session = self._session
        if getattr(session, "_deliberate_stop_noted", False):
            return "user-stop"
        cause = getattr(session, "_cut_off_cause", "") or ""
        if cause:
            return str(cause)
        if self._last_prompt_failure:
            return "error"
        return "completed"

    def _on_turn_settled(self) -> None:
        """The session's turn-boundary hook, with all consumers on one slot.

        Chained rather than replaced: ``Session.on_turn_settled`` is a single
        attribute and the record's ``busy`` settle already owns it. Every call
        is non-raising by contract, so the order is free and the only thing that
        matters is that none is dropped.

        The journal's CLOSE is the third consumer, and it is the one that makes
        "the row is still open" mean "this turn never ended": every terminal
        path of a turn reaches this hook, so a row that is still open afterwards
        can only have been left by a process that stopped without getting here.

        The title SELF-HEAL is the fourth: it fires here because this is the
        one hook that actually means "a completed turn" for every opener, which
        is what the heal is allowed to wait for (see ``_maybe_heal_name``). It
        is a no-op unless a naming attempt armed the latch, and it spawns a
        detached task rather than doing work on this path — the hook runs
        inside the turn pipeline's ``finally``.
        """
        writer = self._turn_journal
        if writer is not None:
            try:
                writer.close_turn(self._journal_end_cause())
            except Exception:  # noqa: BLE001 — an instrument is never a turn failure
                logger.debug("turn journal close failed", exc_info=True)
        self._publish_busy_soon()
        self._schedule_completion_announce()
        self._maybe_retry_pending_name()
        self._maybe_heal_name()
        self._schedule_rehome_retry()

    def _schedule_completion_announce(self, *, attempt: int = 0) -> None:
        """Run :meth:`_announce_completion` off the event loop, and retry it.

        The hook fires inside the turn pipeline's ``finally``, still under
        ``_turn_lock``. The arm takes a SQLite delivery claim and may spawn a
        notification helper, so running it inline would make the next turn's
        admission wait on a decorative banner — the same reason the TUI's own
        background announcer runs in a worker. The task is held by reference: a
        `create_task` whose result nobody keeps can be collected before it ever
        runs, which would show up as an intermittently missing toast.

        ``attempt`` is the retry ladder's position (R7). Retries are scheduled
        BACK ONTO THIS SAME SLOT so there is exactly one announcement chain per
        handle, and so the ``dispose`` that cancels ``_completion_task`` ends the
        whole ladder rather than the first link of it.
        """
        if self._disposing:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        try:
            self._completion_task = loop.create_task(self._run_completion_announce(attempt))
        except Exception:  # noqa: BLE001 — scheduling is chrome, never the turn
            logger.debug("could not schedule the completion announcement", exc_info=True)

    async def _run_completion_announce(self, attempt: int, delay_s: float = 0.0) -> None:
        """One attempt, then the next rung of the ladder if the completion is still owed.

        BOUNDED BY CONSTRUCTION (R7): the ladder is finite, every delay is finite,
        and :meth:`dispose` cancels the chain. No attempt acquires a bridge or
        spawns a runtime — the work is one SQLite read, one presence read and at
        most one short-lived helper process — so retrying cannot extend this
        process's residency beyond the ladder's own schedule.
        """
        if delay_s:
            await asyncio.sleep(delay_s)
        outcome = await asyncio.to_thread(self._announce_completion)
        if outcome in (_ANNOUNCE_DELIVERED, _ANNOUNCE_SETTLED) or self._disposing:
            return
        if attempt >= len(_COMPLETION_RETRY_DELAYS_S):
            # OUT OF ATTEMPTS, and the end of the ladder is deliberate. The
            # durable unseen mark is untouched, so the completion still shows as
            # unread everywhere; what is given up is the OS banner.
            logger.debug("completion announcement gave up after %d retries", attempt)
            return
        try:
            loop = asyncio.get_running_loop()
            # CONTRACT, read from outside: the successor is stored in
            # `_completion_task` BEFORE this rung returns, and there is exactly ONE
            # chain per slot. A reader can then tell "exhausted" from "still
            # running" by a slot that still holds the task that just finished —
            # `tests/unit/session/test_runtime_completion_announce.py`'s
            # `_ladder_exhausted` waits on exactly that, because the alternative
            # (counting banner calls) reads the claim before this attempt releases
            # it. Build a successor without storing it, or keep a second chain
            # alive, and that reader sees a ladder which ended after one rung.
            self._completion_task = loop.create_task(
                self._run_completion_announce(attempt + 1, _COMPLETION_RETRY_DELAYS_S[attempt])
            )
        except Exception:  # noqa: BLE001 — scheduling is chrome, never the turn
            logger.debug("could not schedule the completion retry", exc_info=True)

    def _announce_completion(self) -> str:
        """RUNG 4: raise a completion's banner when nobody else can.

        Returns one of the ``_ANNOUNCE_*`` outcomes, because the caller has to
        tell "this surface delivered" and "a richer surface is about to" from
        "the event is still owed and nothing is coming" — only the last two are
        worth retrying (R7).

        THE LAST RUNG, AND A GATE RATHER THAN A RACE. This runs at turn settle,
        which is EARLIER than every other surface learns about the completion —
        the desktop feed polls at 100 ms and the TUI at 1 s. Announcing
        unconditionally would therefore win the claim for the runtime every
        time and make both richer paths dead: the desktop's composed banner and
        a running TUI's. So ELIGIBILITY IS DECIDED BEFORE THE CLAIM, which is
        also the ordering the TUI's own announcer uses when it checks
        ``live_state`` before claiming.

        The rungs, first match wins, exactly as the design's ladder states them:

        1. **A surface is WATCHING this session** — a TUI attached to it, a
           phone, or a desktop window actually displaying it. The card is in
           band there; an OS banner on top would be pure interruption. Note the
           predicate is the VISIBILITY one, never ``notification_surfaces()``:
           "a banner could reach somebody somewhere" is not "a person is
           reading this", and using reachability here suppressed the banner for
           a session nobody was looking at.
        2. **A desktop app on this machine can attempt a COMPLETION banner**
           (:mod:`local_operator.session.runtime.presence`) — the machine-wide
           feed composes it, so the runtime stays silent. Narrowed by KIND: the
           feed carries completions only, so this arm is the only place that
           asks, and a parked ``ask``/``approval`` keeps its per-session lease
           and its per-session toast untouched.
        3. **A TUI is running anywhere on this machine** — its 1 s background
           announcer raises it, and two announcers would be one too many.
        4. **Nothing** — this arm.

        A claim that then fails to deliver is handed straight back, because a
        watermark asserting a banner nobody received is the silent hole
        ``release_delivery`` exists to close. That release is also guaranteed
        when the RAISE ITSELF raises (R7): the previous arrangement let an
        exception escape past the release branch, which left exactly that
        watermark behind for a banner that was never raised — the worst of both
        outcomes, since the completion was neither announced nor left claimable.

        A SILENCED PROCESS DOES NOT CLIMB THE LADDER AT ALL, and it returns
        SETTLED rather than DEFERRED. Checking this first is what stops a
        mock-hosting runtime from taking a delivery claim and releasing it
        every turn — a write and an un-write in the operator's attention store
        per turn, for a banner that would never be raised (the claim is a
        watermark asserting "somebody was told"; nobody was). SETTLED is the
        honest outcome: nothing is owed TO THIS PROCESS. Nothing is lost
        either, because the durable unseen mark is untouched, so any surface
        that still delivers — a TUI, a desktop app — reads the same state and
        raises its own banner.

        A HIDDEN SESSION DOES NOT CLIMB IT EITHER, for the same reason and with
        the same outcome (:func:`_session_may_announce`). A delegated run's
        completion belongs to the session that owns it and is already visible
        there; a toast for it is the operator being told about work he neither
        opened nor can see in any list. Settled rather than deferred, and the
        same absence of contention as the silenced arm above: no claim, no
        release, and the durable mark left exactly as another surface needs it.

        A PROCESS WHOSE HOME IS NOT THE USER'S DOES NOT CLIMB IT, silently
        (``tui.notify.desktop_belongs_to_this_process(report=False)``): the
        third arm, for the shapes the first two structurally cannot catch —
        ``lop exec`` and agent-runtime-svc's per-run ``HOME`` do not declare
        themselves with a switch and can host real providers. Nothing here can
        reach the user's screen, and before this arm every such run paid the
        ladder's claim/release churn plus a one-shot WARNING in its stderr
        (which the adapter persists as an audit event). SETTLED for the same
        reason as above: the unseen mark stays, so the user's own surfaces are
        unaffected.
        """
        try:
            from local_operator.tui.notify import notifications_enabled

            if not notifications_enabled():
                return _ANNOUNCE_SETTLED
            if not _session_may_announce(getattr(self, "_session", None)):
                return _ANNOUNCE_SETTLED
            from local_operator.tui.notify import desktop_belongs_to_this_process

            # A RUN, NOT A PERSON: this process's HOME is not the user's
            # (``lop exec``, a per-run agent-runtime-svc home), so nothing this
            # arm raises could land on a screen the user is in front of, and
            # SETTLED is the honest answer — nothing is owed TO THIS PROCESS.
            # Before this check the arm fell through to ``detached_notify``,
            # whose own identity gate refused, and the refusal armed the
            # 2/8/30 s retry ladder and printed a one-shot WARNING into the
            # run's stderr (which the agent-runtime-svc adapter persists as an
            # audit event) on EVERY per-run execution.
            #
            # ``report=False``: the warning exists for a human who lost toasts
            # to a redirected home; an automation run is not one, and its one
            # line per process became one line per run. A containerised user
            # still hears it from their interactive path, because the report is
            # per process, not per call.
            if not desktop_belongs_to_this_process(report=False):
                return _ANNOUNCE_SETTLED
            if self._watching_surfaces():
                # Rung 1. Cheap and first: no store read, no filesystem probe.
                return _ANNOUNCE_DEFERRED
            from local_operator.paths import config_dir
            from local_operator.server.utils.desktop_sessions import (
                BRIDGE_NOTIFIABLE_KINDS,
            )
            from local_operator.session.attention import AttentionStore
            from local_operator.session.runtime.presence import desktop_delivery_present

            root = config_dir()
            session_id = self._session_id_for_resume()
            identity = f"session/{session_id}"
            store = AttentionStore(root / "attention.db")
            state = store.state(identity)
            token = state.get("completion_token")
            kind = state.get("kind")
            # The store is the authority for "this turn produced a notifiable
            # outcome", for the same reason the bridge reads it and asks no
            # questions about jobs: re-deciding here would mean deciding again
            # in a process with less information.
            #
            # ``unseen`` also makes the retry self-terminating: whatever surface
            # delivers, delivers by claiming, and the next attempt reads this
            # same field and finds nothing owed.
            #
            # §14's origin-aware flag is read here too — slice-3 review round 1,
            # F2: this arm was the ONE completion surface that never consulted
            # it, so a quiet wake/monitor completion got an OS banner from the
            # runtime whenever nothing else was running. SETTLED rather than
            # DEFERRED, and no claim: nothing is owed to THIS process, and the
            # unspent watermark is what lets the surfaces a user actually has
            # open (sidebar, bridge) read the same value.
            if (
                not token
                or kind not in BRIDGE_NOTIFIABLE_KINDS
                or not state.get("unseen")
                or not state.get("notify", True)
            ):
                return _ANNOUNCE_SETTLED
            # ADR 0009 §2 footnote 1: a MOBILE-origin completion or error is the
            # phone's to announce while the phone would be told
            # (``notifications.routing.phone_would_emit``, the predicate the push worker
            # asks). SETTLED and no claim, like the quiet arm above: the unseen
            # mark stays for the sidebar and inbox. When the phone would not
            # emit, the ladder runs as before so the item is never silent on
            # every surface.
            from local_operator.notifications.routing import desktop_defers_to_phone

            if desktop_defers_to_phone(state, root):
                return _ANNOUNCE_SETTLED
            if desktop_delivery_present(root, kind):
                # Rung 2. DEFERRED rather than settled (R7): this answer is a
                # CACHED lease with a 2 s TTL, and the app behind it may be
                # disconnecting right now. Returning "settled" here is what
                # lost the banner for an app that had just gone away.
                return _ANNOUNCE_DEFERRED
            if _tui_viewer_running(root):
                # Rung 3.
                return _ANNOUNCE_DEFERRED
            if not store.claim_delivery(identity, token, "runtime"):
                # Another surface reached the watermark first. It is delivering.
                return _ANNOUNCE_SETTLED
            try:
                delivered = self._raise_completion_banner(str(kind), session_id)
            except BaseException:
                # THE CLAIM MUST NOT SURVIVE A RAISE (R7). Release on the way
                # out, so a failing banner cannot leave the watermark asserting
                # a toast nobody received — the worst of both outcomes, since
                # the completion would then be neither announced nor claimable.
                #
                # WHICH EXCEPTIONS ACTUALLY LEAVE, and why the breadth is right
                # anyway: an ordinary `Exception` is caught by the enclosing
                # handler below and handed back as `_ANNOUNCE_FAILED` (so the
                # release still precedes the value the caller reads), while a
                # non-`Exception` `BaseException` — a `CancelledError` from
                # `dispose` during the spawn, a `KeyboardInterrupt` — really
                # propagates out of this arm. The release is needed in BOTH, so
                # it sits ahead of a bare `raise` rather than in either branch.
                with contextlib.suppress(Exception):
                    store.release_delivery(identity, token)
                raise
            if not delivered:
                store.release_delivery(identity, token)
                return _ANNOUNCE_FAILED
            return _ANNOUNCE_DELIVERED
        except Exception:  # noqa: BLE001 — chrome must never affect a turn
            logger.debug("completion announcement failed", exc_info=True)
            return _ANNOUNCE_FAILED

    def _raise_completion_banner(self, kind: str, session_id: str) -> bool:
        """Raise the rung-4 OS banner. Reports whether a child was STARTED.

        THE SAME VOCABULARY AS EVERY OTHER SURFACE — ``notifications.compose``
        — so the banner a user sees when nothing is running reads like the one
        they see when the app is: same title rules, same privacy flag, same
        failure sentence. Composition happens here rather than in ``notify``
        because the privacy flag is a backend fact, and delivery still goes
        through ``tui.notify.detached_notify``, which keeps the module rule
        "nothing outside ``tui/`` builds an OS notification" intact — this arm
        reaches the OS exactly as ``_announce_pending`` does.

        ``argv_safe`` on both strings, matching the TUI's background path: the
        macOS bundle takes them as positional argv slots, and model-written text
        can begin with a dash.
        """
        from local_operator.notifications import compose
        from local_operator.tui.notify import (
            DURABLE_CLICK_WINDOW_S,
            argv_safe,
            detached_notify,
        )

        session_dir = getattr(getattr(self._session, "transcript", None), "directory", None)
        composed = compose(
            kind,  # type: ignore[arg-type]
            session_dir=session_dir,
            session_name=self._notifiable_session_name(),
        )
        # HER CHECK-IN IS THE BANNER THAT IS ANSWERED LATER, so it asks for a
        # durable click (see ``detached_notify(durable_click_s=...)``): the
        # cadence row posts at 08:30 and the person clicks it from Notification
        # Centre whenever they next sit down. Three consequences ride that one
        # argument — a long-lived macOS click helper, a synchronously-built
        # identity bundle on a cold machine, and a synchronously-known Linux
        # ``--action`` probe — all of which block for up to seconds, which is
        # safe HERE because ``_announce_completion`` (this method's only
        # caller) runs under ``asyncio.to_thread``, never on the event loop.
        # Every other session keeps the 30 s helper and the never-blocking
        # first toast: a completion toast is read within moments, and paying a
        # resident process per banner for it would be cost with no reader.
        #
        # The keyword is passed ONLY for her, so every other session's call is
        # byte-for-byte the call it was before this existed.
        durable: dict[str, float] = (
            {"durable_click_s": DURABLE_CLICK_WINDOW_S}
            if getattr(self._session, "_aida_duty", False)
            else {}
        )
        return bool(
            detached_notify(
                argv_safe(composed.title),
                argv_safe(composed.body),
                session_id=session_id,
                subtitle=composed.status,
                **durable,
            )
        )

    def _publish_pending_gate(self) -> None:
        """Mirror the fold's FRONT card into the canonical full-TUI contract.

        There are two consumers of a parked gate and they read different
        places. The phone reads the projection fold (`push_pending` /
        `pop_pending`, a queue so a parallel tool batch keeps one card per
        approval). A full TUI attaching reads
        `Session.frontend_state.pending_gate` — and nothing on this path ever
        set it, so the user summoned by the toast arrived at a session with
        no question on screen and no way to answer it (round 3, U8). The
        gate then expired 24 h later as a denial.

        `TuiSessionHandle._publish_pending_gate` always published to both;
        the capability did not survive gate ownership moving into the
        runtime. Publishing the FRONT of the queue (rather than replacing the
        queue with a single slot) keeps the concurrent-approval property the
        fold exists for while giving the attach contract the card it needs.
        """
        store = getattr(self._session, "_frontend_state_store", None)
        if store is None:
            return
        try:
            # THE ASK FOLD FIRST, and the order is the contract: `_sync_pending`
            # fronts the queue onto `projection.pending` for the phone's "1 of N"
            # badge and, when nothing is blocking, onto the head open ask's
            # MIRRORED card (design §4) -- so the asks have to be installed
            # before the front is read, or the desktop's legacy card would lag
            # the phone's by one publication.
            self._refresh_ask_projection()
            front = self._projection.pending
            fold = getattr(self, "_fold", None)
            pending_requests_fn = getattr(fold, "pending_requests", None)
            blocking: tuple[PendingRequest, ...]
            if callable(pending_requests_fn):
                blocking = cast(tuple[PendingRequest, ...], tuple(cast(Any, pending_requests_fn())))
            elif front is not None:
                from local_operator.asks import store as ask_store

                is_mirror = (
                    front.kind == "ask"
                    and ask_store.parse_mirror_request_id(front.request_id) is not None
                )
                blocking = () if is_mirror else (front,)
            else:
                blocking = ()

            mode = ""
            provenance = ""
            global_mode = ""
            session_name = ""
            if front is not None or blocking:
                # The policy in force rides WITH each card: a viewer cannot
                # derive it (the per-conversation record outranks the file), and
                # "Ask — session override; global Auto" is the one line that
                # explains why this gate is asking while the file says auto.
                from local_operator.session.approval_policy import resolve_effective

                # DEFENSIVE BY CONSTRUCTION: several tests (and any partially
                # built handle) construct this class with `__new__` and only
                # `_session`/`_projection`. A missing policy field must not
                # abort the publish — the card is the reason this method runs,
                # and the policy keys degrade to "not stated" rather than to a
                # guessed mode.
                explicit = getattr(self, "_explicit_approvals_mode", None)
                remembered = getattr(self, "_default_approvals_mode", "")
                try:
                    configured = self._configured_approval_mode()
                except Exception:  # noqa: BLE001 — a card is never worth failing
                    configured = None
                global_mode = configured if configured is not None else remembered
                live_auto = getattr(self, "_auto_approve", None)
                pinned = bool(getattr(self, "_approval_pinned", False))
                # A pinned run states its provenance even when the file half is
                # unknown: `pin` is a fact about THIS process, not a guess.
                if global_mode or explicit is not None or pinned:
                    mode, provenance = resolve_effective(
                        explicit,
                        global_mode or ("auto" if live_auto else "ask"),
                        pinned_auto=(bool(live_auto) if pinned else None),
                    )
                    # No ``approval_suspended`` fold any more (#3928): the latch
                    # suspends no grant, so the resolved mode IS the effect.
                else:
                    mode = ""
                    provenance = ""
                    global_mode = ""
                # The card gains the session's name so a DESKTOP banner for it
                # can be triaged: "Waiting for approval" with three sessions
                # open names none of them (design round 1, D3). Stamped here
                # rather than inside `PendingRequest` because the name is a
                # property of the SESSION, not of the question, and because the
                # privacy gate belongs on the publication boundary where every
                # other notification fact is decided.
                session_name = self._notifiable_session_name()

            rows = [
                stamp_gate_payload(
                    req,
                    approval_mode=mode,
                    approval_provenance=provenance,
                    approval_global_mode=global_mode,
                    session_name=session_name,
                )
                for req in blocking
            ]
            if (
                rows
                and blocking
                and front is not None
                and front.request_id == blocking[0].request_id
            ):
                payload: dict[str, Any] | None = rows[0]
            elif front is not None:
                payload = stamp_gate_payload(
                    front,
                    approval_mode=mode,
                    approval_provenance=provenance,
                    approval_global_mode=global_mode,
                    session_name=session_name,
                )
            else:
                payload = None
            # One state update: a viewer folding deltas must never see Auto
            # alongside the previous Ask-only card, or pending_gate out of step
            # with pending_gates, even for a single frame.
            self._publish_approval_mode(
                pending_gate=payload,
                pending_gates=rows,
                pending_gates_total=len(rows),
                pending_gates_truncated=None,
            )
        except Exception:  # noqa: BLE001 — a card is never worth failing a gate
            logger.debug("could not publish the pending gate", exc_info=True)

    def _publish_approval_mode(self, **changes: Any) -> None:
        """Mirror the live gate onto ``FrontendSessionState.approval_mode``.

        The desktop's ``/approvals`` picker and composer chip cannot read the
        gate (it lives in this process), so without this the route answered
        ``current: null`` forever (PR #4558 review X1). Called from ``_notify``
        — the seam every gate assignment already follows — and once at
        construction, so a resumed ``auto`` conversation states its mode before
        the first switch. ``store.mutate`` drops an unchanged value, so the
        per-notify call costs no frame. Never raises: a projection hiccup must
        not fail the gate mutation that triggered it.
        """
        try:
            store = getattr(self._session, "_frontend_state_store", None)
            live = getattr(self, "_auto_approve", None)
            if store is None:
                return
            if live is not None:
                changes["approval_mode"] = "auto" if live else "ask"
            if changes:
                store.mutate(**changes)
        except Exception:  # noqa: BLE001 — advisory mirror; the gate stands
            logger.debug("could not publish the approval mode", exc_info=True)

    def _publish_settings_result(
        self, request_id: str, *, kind: str, ok: bool, code: str, message: str
    ) -> None:
        """Write one switch outcome onto the session state (see ``_records_settings_result``).

        Never raises: the switch has already landed or been refused by the time
        this runs, and a projection hiccup must not turn an applied switch into
        a reported failure. ``store.mutate`` is the same publication path
        ``pending_gate`` uses, so the field rides the next state push.
        """
        result = {
            "request_id": request_id,
            "ok": ok,
            "code": code,
            "message": message[:SETTINGS_RESULT_MESSAGE_CHARS],
        }
        # Two independent publications, each guarded on its own so a hiccup on
        # one cannot hide the outcome from the other's viewers: the phone reads
        # the projection (R1-M2), the TUI and desktop read the state store.
        try:
            self._fold.set_settings_result(kind, result)
            self._notify()
        except Exception:  # noqa: BLE001 — the outcome is advisory; the switch stands
            logger.debug("could not project the settings result", exc_info=True)
        try:
            store = getattr(self._session, "_frontend_state_store", None)
            if store is None:
                return
            # The handle keeps the per-kind map itself rather than reading it
            # back: ``store.state`` deep-copies the whole session per call and
            # the field is not on ``read_field``'s copy-free list. ``setdefault``
            # because test doubles build this handle with ``__new__``.
            per_kind: dict[str, dict[str, Any]] = self.__dict__.setdefault(
                "_settings_results_by_kind", {}
            )
            per_kind[kind] = result
            store.mutate(settings_result=result, settings_results=dict(per_kind))
        except Exception:  # noqa: BLE001 — the outcome is advisory; the switch stands
            logger.debug("could not publish the settings result", exc_info=True)

    def _refresh_ask_projection(self) -> None:
        """Install the session's ask fold into the phone projection (§4, N2).

        Read through the ONE derivation every publisher uses
        (``session.frontend_state.ask_wire``), so the phone, the desktop and the
        list rows cannot disagree about which asks are OUTSTANDING. Absence
        (``None``)
        is carried through rather than flattened to an empty list: presence is
        the client-side capability proxy — of the rows OR the tally (the WIRE
        FIX; ``(None, 0)`` is a live-but-empty queue) — and a runtime WITHOUT
        the engine must look exactly like the old runtime it is.
        """
        from local_operator.session.frontend_state import ask_wire

        # THROTTLED RE-READ. This runs on EVERY ``_notify`` (every relayed
        # event), and ``ask_wire`` re-reads ``asks.jsonl`` from disk each time:
        # ~950 reads per 40 s on a 12-lane manager, each a syscall that costs
        # the loop a GIL re-acquire behind the lanes (measured ~40 ms apiece
        # under 12 busy threads; ~1 s of loop wall per 40 s, the top sampled
        # blocker after the evidence writes moved off-loop). This process's OWN
        # ask changes do not depend on it: ``_ask_state_changed`` installs the
        # fresh fold immediately and stamps it. What the re-read catches is a
        # change made by ANOTHER process, which was only ever noticed when an
        # unrelated event happened to arrive. A skipped read arms ONE trailing
        # re-check at the end of the floor (``_schedule_ask_refresh``), so the
        # bound is a true "at most ``_ASK_REFRESH_MIN_S`` late" even when the
        # session goes quiet right after the skip (review round 1, R1-2/Q1:
        # without it a skipped change stayed off the phone fold and the
        # mirrored card until the next unrelated event, however long).
        now = time.monotonic()
        # ``getattr``: a handle built without ``__init__`` (a test double)
        # has no stamp, and reads as never installed.
        elapsed = now - getattr(self, "_ask_fold_installed_at", float("-inf"))
        if elapsed < _ASK_REFRESH_MIN_S:
            self._schedule_ask_refresh(_ASK_REFRESH_MIN_S - elapsed)
            return
        try:
            rows, outstanding_count = ask_wire(self._session)
            self._fold.set_asks(rows, outstanding_count)
            self._ask_fold_installed_at = now
        except Exception:  # noqa: BLE001 -- the card is chrome; the gate is not
            logger.debug("could not publish the ask fold", exc_info=True)

    def _notifiable_session_name(self) -> str:
        """This conversation's name, or ``""`` when banners may not carry it.

        One helper for both gate-publication sites, because the privacy rule
        must not be able to hold on one and not the other — that asymmetry is
        exactly the defect ``notify.py``'s own flag documentation records
        (review round 1, M2: a flag that governed only some banners made its
        settings copy false).

        Sanitised on the way out for the same reason every other name-bearing
        path sanitises: it is model-written and reaches argv and an AppleScript
        literal on the surfaces that render it.
        """
        try:
            from local_operator.tui.notify import (
                sanitize_text,
                session_names_in_notifications,
            )

            if not session_names_in_notifications():
                return ""
            return sanitize_text(getattr(self._session, "conversation_name", "") or "")
        except Exception:  # noqa: BLE001 — a name is chrome; the gate is not
            logger.debug("could not resolve the gate's session name", exc_info=True)
            return ""

    @_on_session_loop
    async def fork_snapshot(self, message: str) -> dict[str, Any]:
        """Snapshot THIS authenticated owner, never a client-supplied path/id."""
        busy = self.is_busy()
        result = await self._session.fork_snapshot(message)
        # Jobs and parked gates also count as original work, even between turns.
        result["busy"] = busy
        return result

    @_on_session_loop
    async def complete_aside(
        self,
        turns: list[dict[str, Any]],
        *,
        aside_instruction: bool = True,
        on_delta: Callable[[str], None] | None = None,
    ) -> str:
        """Run an off-record provider request against this session.

        The aside seam: a viewer asks a question that must NOT enter the
        durable conversation (the model picker's "explain this model", the
        mobile quick-ask). It runs on the authoritative session because it
        needs the real model, credentials and context — which is why it
        cannot be answered viewer-side.

        THIS IS THE REMOTE SEAM'S INSTRUCTION SITE, and that is a placement,
        not an implementation detail: :func:`wrap_aside_turns` wraps the last
        user turn here because every remote caller reaches the primitive
        through a handle like this one. It used to be applied by the TUI alone,
        so the desktop ``/asides`` route sent the model the user's raw question
        with no instruction that it was off the record and no instruction not
        to call a tool — which is why tool calls appeared on that surface.
        :meth:`Session.complete_aside` deliberately stays bare: its in-process
        callers supply their own instruction, and the goal-loop judge (which
        calls it with ``LOOP_JUDGE_PROMPT``) must never receive an aside wrap.
        The stored/returned aside turns stay RAW — only the provider request
        carries the wrapper, so the user never sees ``<aside>`` XML.

        ``aside_instruction`` IS THE CALLER'S DECLARATION, not the seam's
        assumption, and it defaults to True for the reporters this seam exists
        for: a caller that sends RAW turns (the desktop ``/asides`` route, the
        phone's quick-ask) gets the instruction applied here whether or not it
        knows this parameter exists. A caller that supplies its OWN instruction
        — the TUI's ``/btw`` overlay, and the goal-loop judge, whose question is
        ``LOOP_JUDGE_PROMPT`` and not an aside at all — passes ``False``.
        WITHOUT THE FLAG the TUI's pre-wrapped question was wrapped a second
        time on a session it was only VIEWING (its ``self._session`` is an
        ``AttachedSession`` there, so this handle runs in the owner), the judge
        was framed as an aside question, and both failures were silent.
        :func:`wrap_aside_turns` is idempotent underneath, so a caller that gets
        the flag wrong is not doubled — the two cannot disagree without the
        turn list showing it.

        ``on_delta`` forwards each streamed text chunk to the caller that asked
        for it, as it arrives. OPTIONAL, and probed by signature against the
        primitive: an older/reduced session without the parameter is answered in
        one settled piece exactly as before. The ``on_usage`` accrual below is
        NOT optional and must keep riding every call — it is what stops a hidden
        way of spending tokens for free (a remote aside, the goal judge) from
        costing zero.

        Found by the post-U9 migration audit rather than by a review: without
        it every aside answered "this owner cannot run off-record requests".
        """
        from local_operator.harness.types import Message
        from local_operator.session.aside import wrap_aside_turns

        parsed = [Message.model_validate(turn) for turn in turns]
        messages = wrap_aside_turns(parsed) if aside_instruction else parsed
        complete = self._session.complete_aside
        store = getattr(self._session, "_frontend_state_store", None)
        forwards = inspect.signature(complete).parameters
        fields: dict[str, Any] = {}
        if on_delta is not None and "on_delta" in forwards:
            fields["on_delta"] = on_delta
        if store is not None and "on_usage" in forwards:
            # A remote caller receives text, not a billable usage callback. The
            # authoritative owner must charge the request here; otherwise a
            # hidden goal judge (and other remote asides) silently costs zero.
            fields["on_usage"] = lambda usage: store.accrue_usage(self._session, usage)
        return await complete(messages, **fields)

    @_on_session_loop
    async def adopt_aside(self, messages: list[dict[str, Any]]) -> AckDetail:
        """Fork a viewer's aside exchange into the durable conversation.

        ``adopt_state`` rides the ack (decision D4) so the caller can tell a
        pair written now from one QUEUED for the turn's safe boundary; a
        session that answers ``None`` (an older one, a test double) applied it.
        """
        from local_operator.harness.types import Message

        parsed = [Message.model_validate(message) for message in messages]
        state = await self._session.adopt_aside(parsed) or "applied"
        self._notify()
        if state == "queued":
            detail = f"queued {len(parsed) // 2} aside exchange(s) for the end of this turn"
        else:
            detail = f"forked {len(parsed) // 2} aside exchange(s) into the chat"
        return AckDetail(detail, {}, {"adopt_state": state})

    @_on_session_loop
    async def recall_steer(self, command_id: str) -> str:
        """Recall one queued steer by the Message id its producer supplied.

        The viewer's "unsend" for a steer that has not been consumed yet. The
        reservation is rejected as well as the message recalled, so the
        command id cannot be admitted later by a racing durable event.
        """
        recalled = False
        for message in self._session.queued_steering():
            if str(getattr(message, "id", "")) == command_id:
                recalled = bool(self._session.recall_steering(message))
                break
        if not recalled:
            raise ValueError("that steering message is no longer queued")
        self._command_reservations.reject(command_id)
        accepted = getattr(self, "_accepted_steers", None)
        if isinstance(accepted, set):
            accepted.discard(command_id)
        # THE SPOOL IS THE OTHER HALF OF THE RETRACTION: every accepted steer is
        # spooled before it is acknowledged, so dropping only the live queue entry
        # would let a successor deliver the message the user just recalled.
        await self._forget_spooled_owner_row(command_id)
        self._notify()
        return "steering recalled"

    @_on_session_loop
    async def slash_images(
        self,
        command: str,
        args: str,
        images: list[dict[str, str]] | None = None,
        *,
        locality: str | None = None,
        capabilities: frozenset[str] | None = None,
    ) -> str:
        """Run a slash command that carries image attachments.

        The old handle ran the command's UI in the OWNER's terminal and
        returned a receipt. A runtime has no terminal, so the only commands
        reachable this way are the routed ones — this defers to the same
        dispatcher `run_slash_authoritative` uses and renders its notice as
        the receipt, rather than failing the request outright.

        Legacy/mobile callers cannot consume action receipts themselves, so
        the owner completes them through normal admission, including images.
        This must share the authoritative path or `/goal` would set metadata
        without starting work only when invoked from the phone.

        ``locality``/``capabilities`` are FORWARDED, not read here: this method
        renders a notice as a receipt, so the decision has to happen in the
        dispatcher below — and a helper that dropped the connection's authority on
        the way in would let a relayed frame reach the verbs by a route no gate
        covers. That is not hypothetical: round 1's V2 gate sat on
        ``slash_result``, and the ``slash`` op reached the same dispatcher through
        this method with a default ``locality="local"``, so a ``drive`` member's
        ``/archive`` — with one image attached — archived the owner's session and
        wrote the owner's index over two real relays (measured).
        """
        result = await self.run_slash_authoritative(
            command, args, images, locality=locality, capabilities=capabilities
        )
        return str(result.get("text") or f"ran /{command}")

    @_on_session_loop
    async def credential_op(self, action: str, key: str, value: str) -> dict[str, Any]:
        """Run one ``/credential`` verb against the session's variable store.

        The runtime's half of a capability the base protocol declares for every
        session: the agent's ``bash`` commands run in THIS process and read
        ``credential_env()`` from this store, so the verb executes here and a
        front end holding its own copy would advertise a key no executing tool
        could read. The front end keeps the masked paste (the user is sitting
        there); only the resulting value crosses, over the dedicated op.

        The verb table itself is shared with the in-process shape
        (:func:`local_operator.session.credential_ops.run_credential_verb`) so
        the two implementations cannot drift — a verb added for one shape is a
        verb added for both.

        Returns plain data rather than a ``SlashResult`` because the caller
        needs the FACTS (did it replace, what was removed) to build its own
        notice, and because the store verb's receipt has to name the key that
        was actually normalized and stored, not the one that was typed.

        The value is never logged, never journalled, and never returned — only
        the key name and the outcome cross back.
        """
        from local_operator.session.credential_ops import run_credential_verb

        return await run_credential_verb(
            getattr(self._session, "variables", None),
            self._journal_credential,
            action,
            key,
            value,
        )

    def _journal_credential(
        self, key: str, *, action: str = "stored", replaced: bool = False
    ) -> None:
        """Best-effort announcement; a failed one must not fail the store."""
        journal = getattr(self._session, "journal_credential_change", None)
        if not callable(journal):
            return
        try:
            journal(key, action=action, replaced=replaced)
        except Exception:  # noqa: BLE001 — the credential is already stored
            logger.warning("could not announce credential change", exc_info=True)

    @_on_session_loop
    async def mcp_credentials_op(self, body: dict[str, Any]) -> dict[str, Any]:
        from local_operator.mcp.credentials import MCPCredentials, store_credentials

        return await store_credentials(self._session, MCPCredentials.model_validate(body))

    @_on_session_loop
    async def variables_op(
        self, action: str, key: str = "", value: str = "", value_type: str = ""
    ) -> dict[str, Any]:
        """Run one code-memory verb against this runtime's session eval kernel.

        The runtime's half of a capability the base protocol declares for every
        session. The eval kernel is spawned by the session's own tool loop, so it
        lives in THIS process: a front end holding its own copy would render
        variables no cell here ever wrote, and its writes would be invisible to
        the next cell.

        The verb table itself is shared with the in-process shape
        (:func:`local_operator.session.variable_ops.run_variable_verb`) so a verb
        added for one shape is a verb added for both, and the session id is taken
        from the session rather than from any frame field — a viewer must not be
        able to address another session's namespace by naming it.

        The assembled values pass the session's ``VariableStore.redact`` (session
        credentials plus registered redactions) before the answer leaves this
        process. The eval worker already scrubbed what its own ``secrets`` alias
        disclosed; this second pass is what covers credentials that never entered
        the kernel at all.
        """
        from local_operator.session.variable_ops import run_variable_verb

        store = getattr(self._session, "variables", None)
        return await run_variable_verb(
            self._session.session_id,
            action,
            key,
            value,
            value_type,
            redact=getattr(store, "redact", None),
        )

    def cancel_subagents_count(self) -> int:
        """Cancel every running subagent and return the REAL count.

        Esc's second job. `AttachedSession.cancel_subagents` swallows a failure
        to ``stopped = -1``, so a handle without this method makes Esc quietly
        do less than it says on a detached session (round 3, U9) — the turn
        ends but the children keep burning tokens.

        THE CALL IS MARSHALLED, not direct, and the premise it replaced is
        quoted because it is the exact sentence that shipped the bug: *"Re-homed
        from ``TuiSessionHandle``: that version hopped to the app loop because
        the session lived there. Here the session is on THIS loop, so the call
        is direct."* The session is NOT on this loop any more —
        ``RuntimeServer.start()`` puts the registrant on its own thread — so the
        registrant hops this through
        ``RuntimeServer._handle_call_on_session_loop`` (review round 1, BLOCKER
        D-1), which is also where the reasoning for why a bare call was worse
        than slow is written down.

        THE LOOP GUARD, for the same reason as ``register_secret_redaction``'s:
        this is the other ``def`` the registrant hops, so it is the other one a
        dead session loop would run INLINE on the runtime's thread while still
        returning a count (review round 2, MINOR-1 / QA Q4). The bodies that
        carry ``@_on_session_loop`` get the refusal from the decorator's path;
        these two need it written down.
        """
        self._check_loop_thread()
        cancel = getattr(self._session, "cancel_subagents", None)
        if not callable(cancel):
            return 0
        result = cancel("interrupted")
        stopped = result if isinstance(result, int) else 0
        self._notify()
        return stopped

    @_on_session_loop
    async def run_slash_authoritative(
        self,
        command: str,
        args: str,
        images: list[dict[str, str]] | None = None,
        *,
        #: ``None`` = "this caller has not said", read as RELAYED by every gate
        #: below (round 2, R2-1). Not permissive on purpose: a carrier that fails
        #: to forward the connection's facts must refuse rather than run a verb on
        #: the owner. Every production caller passes the connection's own answer
        #: explicitly — ``RuntimeServer`` reads it off the auth frame through
        #: ``_authority_kwargs`` — so the default is only ever seen by a caller
        #: that forgot, which is the case it exists to fail closed for.
        locality: str | None = None,
        consumers: Iterable[str] | None = None,
        #: ``None`` = "this caller has not said", which the sentence builders
        #: read CONSERVATIVELY. The default is deliberately not permissive: every
        #: production caller passes the connection's own answer explicitly
        #: (``RuntimeServer`` for a runtime, ``OperatorApp._may_loosen_gate_here``
        #: for the pane that owns its gate), and a future caller that forgets must
        #: fail closed rather than be told a route it cannot walk (agent review
        #: round 4, R4-3).
        may_loosen: bool | None = None,
        #: The capabilities the CONNECTION resolved, supplied by the relay that
        #: dialled this runtime (``RuntimeServer`` reads them off the auth frame,
        #: ``network/dial.py`` writes them). ``None`` = "not said" and fails
        #: CLOSED where it is read — see ``_delete_scope_refusal``. It is passed
        #: for the same reason ``locality`` and ``may_loosen`` are: it is a
        #: property of the CONNECTION, so only the caller that owns the
        #: connection can answer it, and the verbs that need it are chosen
        #: several frames below.
        capabilities: frozenset[str] | None = None,
        #: Team Bridge capability marker (team-bridge-egress.md: "bridge_ack"); see
        #: ``_approvals_slash``.
        bridge_ack: bool = False,
        request_id: str | None = None,
        #: The ``operator-<surface>`` actor of the CONNECTION that routed the
        #: verb (``RuntimeServer`` derives it as it does for ``job_cancel``'s
        #: ``by=``). Read only by ``/jobs cancel`` on a task row, which stamps
        #: it as the record's ``ended_by``; ``None`` keeps the desktop default,
        #: the one caller the seam had before (round 1, n1).
        actor: str | None = None,
    ) -> dict[str, Any]:
        """Run one shared slash command against the session and answer as data.

        The owner-side backend for a viewer's ``route_shared_slash``. These
        commands MUTATE SHARED SESSION STATE (the goal, the model, the
        approval mode, the conversation name), so they have to run where the
        session lives; a viewer-local copy would either drive nothing or
        drive a second, divergent copy of the orchestration state.

        Re-homed from ``TuiSessionHandle``, which delegated to
        ``OperatorApp.run_slash_authoritative``. A detached runtime has NO
        app — that is the whole point of this release — so the handlers are
        implemented here against the session directly. Without them every
        typed slash command answered ``this owner cannot run typed slash
        results`` on every detached session (round 3, U9): eleven commands,
        in developer vocabulary, on the branch's main path.

        The returned shape is a ``SlashResult`` dump the INVOKING terminal
        renders locally, so the receipt reads the same whether the session is
        local or detached.

        ``locality`` is the invoking CLIENT's declared position (see
        ``ClientLocality``), defaulting to ``local`` because every client that
        exists today reaches this runtime over loopback. Only ``/mcp``'s grant
        verbs read it, to decide whether opening a browser here would put the
        tab in front of the person who typed the command.

        ``consumers`` is which action-carrying receipts the invoking client
        renders itself (``SLASH_ACTION_RECEIPTS``); ``None`` means it declared
        nothing, which is what every client built before the field looks like
        on the wire. See :meth:`_complete_unconsumed_action`.

        ``request_id`` identifies a SETTINGS switch (``/model``, ``/effort``,
        ``/fast`` — the switch lane's slash commands) sent with ``defer_ok``:
        its outcome is published as ``settings_result`` exactly as the
        ``set_model``/``set_effort`` ops publish theirs (see
        ``_records_settings_result``), because a queued ack suppressed the
        reply that would otherwise have carried it. Ignored for any other
        command, which never rides the deferred lane.
        """
        from local_operator.session.frontend_state import SlashResult

        settings_request: str | None = None
        settings_kind = ""
        # Only a slash WITH arguments is a switch: bare ``/model`` or
        # ``/effort`` answers a listing, and publishing that as ``applied``
        # would tell a viewer a change landed that nobody made (R1-m3).
        if request_id and args.strip():
            from local_operator.slash_commands import primary_slash_name

            settings_kind = primary_slash_name(command.strip().lower())
            if settings_kind in _SETTINGS_SLASH_COMMANDS:
                settings_request = request_id
        try:
            # ``bridge_ack`` is forwarded to the SAME call that applies the
            # command, so ``_approvals_slash`` reads the latch when it runs, not
            # when the frame arrived: a slash that waited on its chain cannot
            # carry a pre-latch view of the session into a post-latch grant.
            result = await self._slash_result(
                command,
                args,
                SlashResult,
                locality,
                may_loosen,
                capabilities,
                bridge_ack=bridge_ack,
                actor=actor,
            )
        except Exception as exc:
            if settings_request is not None:
                self._publish_settings_result(
                    settings_request,
                    kind=settings_kind,
                    ok=False,
                    code=_settings_refusal_code(exc),
                    message=str(exc),
                )
            raise
        if settings_request is not None:
            ok = result.kind != "error"
            data_code = result.data.get("code") if isinstance(result.data, dict) else None
            self._publish_settings_result(
                settings_request,
                kind=settings_kind,
                ok=ok,
                code=("applied" if ok else (str(data_code) if data_code else "failed")),
                message=str(result.text or ""),
            )
        result = await self._complete_unconsumed_action(
            result, images, consumers, locality=locality, capabilities=capabilities
        )
        return result.model_dump(mode="json")

    async def _complete_unconsumed_action(
        self,
        result: Any,
        images: list[dict[str, str]] | None,
        consumers: Iterable[str] | None,
        *,
        locality: str | None = None,
        capabilities: frozenset[str] | None = None,
    ) -> Any:
        """Run an attach receipt's request here when the client will not.

        THE INCIDENT THIS REPAIRS. ``/team <name> <request>`` on a viewer
        attaches the team on this runtime and returns a ``team_attached``
        receipt carrying the request; since #624 the VIEWER is expected to
        submit that request as a user turn. A viewer older than #624 prints
        the receipt text and has no consumer for ``data["request"]`` — so the
        team was attached, "sending to <team>. <manager> is coordinating."
        was printed, and the request was dropped with no user row, no turn and
        no error. Skew makes that reachable at any time: the on-disk install
        is replaced under long-lived TUIs several times a day, and the runtime
        a stale TUI spawns is built from the NEW install.

        The rule is ``type not in declared``, never "declared is None": a
        client that declared the type submits the request itself and the
        runtime must NEVER also run it (that would be a double turn), while
        both ``None`` (absent field, older viewer) and ``[]`` (declared, but
        consumes nothing) mean the request has no other home and is admitted
        here.

        Admission goes through the same ``_PromptCommand`` path the ``prompt``
        op uses, so the durable append resolves ``admitted``, the drain emits
        the user ``MessageStartEvent``, and an old viewer — which already
        subscribes with ``events=True`` — paints the user row from that event
        through its existing echo path. No renderer change is required on the
        old viewer, which is the point: the fix reaches TUIs that are already
        running and cannot be updated in place.

        KNOWN DEGRADATION: the viewer expands collapsed pastes into the
        request text at submit time, and those payloads live in the VIEWER's
        composer — they cannot cross the wire retroactively. A request
        admitted here that cites ``<[Paste #1, 240 lines]>`` reaches the
        manager as the chip label rather than the body. Images are unaffected
        (they are already on the wire in the ``slash_result`` frame and are
        passed into the admission unchanged). That is strictly better than the
        silent drop, and the skew notice the viewer paints names ``/reload``
        as the way back to full fidelity.
        """
        if getattr(result, "kind", None) != "notice":
            return result
        data = getattr(result, "data", None) or {}
        receipt_type = data.get("type")
        # The shared predicate, so this host and the TUI-hosted one cannot
        # drift: not an action receipt, or one the client declared it renders
        # (admitting that too would double-submit the user's command).
        if not runtime_must_complete(receipt_type, consumers):
            return result
        request = str(data.get("request") or "")
        if not request:
            # ``/agent clear`` returns ``agent_attached`` with an empty
            # request: a detach is a receipt with no action behind it.
            return result
        try:
            # Mirrors the viewer's own submit split (``app.py::_submit_prompt``):
            # a turn already running is STEERED, because ``prompt`` rejects a
            # concurrent call outright and the text would be thrown away. The
            # steer is delivered at the engine's next tool/message boundary,
            # which is the existing mid-turn channel rather than a new queue.
            #
            # ``steer`` is awaited directly because it cannot park: everything
            # it does is synchronous (reserve, hand the text to the session,
            # note the echo) and it returns on its first step. ``prompt``
            # emphatically CAN park — see below.
            if self._session.is_streaming:
                await self.steer(
                    request,
                    images=images,
                    command_id=str(uuid.uuid4()),
                    _file_admission=_file_admission_for(locality, capabilities, "steer"),
                )
            else:
                await self._admit_without_waiting_for_the_turn(
                    request,
                    images,
                    _file_admission=_file_admission_for(locality, capabilities, "prompt"),
                )
        except Exception as exc:  # noqa: BLE001 — the attach happened; say what did not
            # The attach ALREADY landed and stays; only the turn failed to
            # start (session closing, queue full, a rejected prompt). Reporting
            # that as a warning is the whole difference from the original
            # defect: the user learns the request did not run and can resend,
            # instead of watching nothing happen.
            logger.debug("completing an unconsumed slash action failed", exc_info=True)
            return result.model_copy(
                update={
                    "text": f"{result.text} — but the request was not sent: {exc}",
                    "style": "warning",
                }
            )
        return result

    def _refuse_admitted(self, command_id: str) -> None:
        """Release a refused command's reservation AND its frozen file ticket.

        ``admitted_ticket`` freezes the ticket into ``OwnerProvenance.admissions``
        before the update-window/queue checks; a refusal raised after it would
        otherwise keep that ticket for the runtime's life (R3, PR #4108). Only
        RAISING refusals call this: a spooled command keeps its ticket, because
        the spool's drain takes it back by command id (``CONTINUATION``).
        """
        self._command_reservations.reject(command_id)
        take = getattr(self._session, "_take_file_continuation", None)
        if callable(take):
            take(command_id)

    async def _admit_without_waiting_for_the_turn(
        self,
        request: str,
        images: list[dict[str, str]] | None,
        *,
        _file_admission: Any = None,
    ) -> None:
        """Admit ``request`` as a turn, reporting only the IMMEDIATE refusals.

        ``prompt`` resolves its receipt on the durable transcript append, which
        the drain performs only when it reaches that command — so awaiting it
        holds this coroutine for the whole of any turn queued ahead. That would
        be paid on the ``slash_result`` REQUEST/RESPONSE, which is a different
        thing from the ``prompt`` op's own fire-and-forget wait: the reply frame
        would be withheld for the duration of the earlier turn, the viewer's
        ``ACK_TIMEOUT_S`` (15 s) would elapse on anything longer, and the old
        viewer would print a transport error for a request that WAS admitted —
        a worse failure than the silent drop this method exists to repair. The
        per-connection reader is strictly serial, so every later op from that
        viewer would queue behind the park as well (review round 1, R1-1).

        The ``is_streaming`` branch above does not cover it: the flag is still
        False during the drain's pre-streaming prelude (lock acquire, record
        and journal flushes), so a prompt sent moments before this lands in
        exactly that window.

        So the admission is DISPATCHED and this returns as soon as its outcome
        can no longer be reported synchronously. The refusals worth reporting —
        a closing session, a full queue, a rejected reservation — all raise in
        ``prompt``'s synchronous prelude, before it ever awaits, so they surface
        here and still become the warning receipt. Anything after that point is
        a turn that is genuinely running and whose result belongs in the
        transcript, not in this receipt.

        Bounded in LOOP TURNS rather than seconds deliberately: a wall-clock
        budget here would be a bet on machine load, whereas "the task has had
        its synchronous prelude" is a fact about scheduling that holds under any
        contention (AGENTS.md, "Wait on the event, never on the clock").
        """
        # Bounded HERE and handed on DECODED, so ``prompt``'s prelude stays
        # await-free and the loop-turn budget below measures what it claims to.
        #
        # The budget gives ``prompt`` a few turns to raise its reportable
        # refusals, on the documented premise that it raises them before its
        # first await. Bounding images inside ``prompt`` broke that premise: a
        # thread hop does not resolve within the budget however warm the pool
        # is, because ``to_thread`` always yields at least once. An
        # image-carrying admission then reached the budget with its prelude
        # unrun, was judged "genuinely queued behind a running turn", and its
        # refusals went to the detached log instead of the warning receipt --
        # the silent drop this method exists to repair, back for requests with
        # attachments.
        blocks = await _image_blocks_async(images)
        task = asyncio.ensure_future(
            self.prompt(
                request,
                images=blocks,
                command_id=str(uuid.uuid4()),
                _file_admission=_file_admission,
            )
        )
        # One turn is enough today — nothing before ``prompt``'s first suspension
        # point yields — but a couple of extra turns costs nothing and keeps this
        # correct if a future edit puts another await in that prelude.
        for _ in range(_ADMISSION_PRELUDE_TURNS):
            if task.done():
                break
            await asyncio.sleep(0)
        if task.done():
            # Re-raises the synchronous refusal into the caller's warning path.
            # A cancelled task is not a refusal to report: the session is going
            # away and the receipt is the least of it.
            if not task.cancelled():
                task.result()
            return
        # Still parked on the durable append, i.e. genuinely queued behind a
        # running turn. Let it finish on its own; the user row appears through
        # the event relay exactly as it would for any other admitted prompt.
        task.add_done_callback(_log_detached_admission)

    async def _slash_result(
        self,
        command: str,
        args: str,
        SlashResult: Any,
        locality: str | None = None,
        may_loosen: bool | None = None,
        capabilities: frozenset[str] | None = None,
        *,
        bridge_ack: bool = False,
        actor: str | None = None,
    ) -> Any:
        """Dispatch one routed slash command. Mirrors ``OperatorApp._slash_result``.

        Only the commands a viewer ROUTES reach here; process- and
        terminal-local ones (``/quit``, ``/resume``, pickers) never leave the
        viewer. Anything not handled falls through to an honest notice rather
        than the transport's ``unknown op``, because a user typing a command
        this runtime does not implement needs to know what to do instead.

        The word is resolved to its registry PRIMARY name first, exactly as the
        app-hosted twin does: the branches below match literals, so an ALIAS off
        the wire (``/title``, ``/models``, ``/recall``) would otherwise fall
        past every one of them and collect the terminal-only refusal for a
        command this runtime implements.
        """
        from local_operator.slash_commands import primary_slash_name

        command = primary_slash_name(command)
        session = self._session
        if command == "desktop_mcp":
            from local_operator.mcp.config import MCPConfigWriteError
            from local_operator.mcp.desktop import MCPControl, MCPDesktop, refusal_code

            if self._desktop_mcp is None:
                self._desktop_mcp = MCPDesktop(session, self._mcp_grant_tasks, self._desktop_cwd)
            try:
                data = await self._desktop_mcp.execute(MCPControl.model_validate_json(args))
            except (ValueError, MCPConfigWriteError) as exc:
                # Refusals are protocol data, not socket outages. Config errors
                # can quote credentials, so only a bounded CODE crosses back —
                # never the text. The code used to be one constant for every
                # refusal, which left the desktop unable to say why.
                return SlashResult(kind="error", data={"code": refusal_code(exc)})
            return SlashResult(kind="block", data=data)
        if command == "checkpoints_warm":
            # An INTERNAL word on this ladder, like ``desktop_mcp``: the
            # desktop route's ``sessions.checkpoints.warm`` (design D2/D9),
            # carried here because generation must run where the session's
            # provider and errand tier live — a viewer facade refuses errands
            # outright ("provider errands run on the session owner").
            # ``args`` is a JSON object with optional ``ids``/``limit``; the
            # answer is the receipt the route forwards verbatim, so the
            # payload parsing stays tolerant (a malformed extra is ignored,
            # never an exception the caller has to read for decoration).
            from local_operator.paths import config_dir
            from local_operator.session import checkpoint_naming

            # ``errand``, not ``complete``: this function's fork branch below
            # defines a nested ``complete(fork_id, error)`` callback in the SAME
            # scope, and a second binding of that name is both a type error and
            # a shadowing hazard.
            errand = getattr(session, "complete_once", None)
            if not callable(errand):
                return SlashResult(kind="error", data={"code": "naming_unavailable"})
            complete_fn = cast("Callable[[str, str], Awaitable[str]]", errand)
            try:
                payload = json.loads(args or "{}")
            except ValueError:
                payload = {}
            if not isinstance(payload, dict):
                payload = {}
            raw_ids = payload.get("ids")
            ids = [str(item) for item in raw_ids] if isinstance(raw_ids, list) else None
            raw_limit = payload.get("limit")
            limit = (
                raw_limit
                if isinstance(raw_limit, int) and not isinstance(raw_limit, bool)
                else None
            )
            return SlashResult(
                kind="block",
                data=await checkpoint_naming.warm_checkpoints(
                    config_dir(),
                    session.session_id,
                    ids=ids,
                    limit=limit,
                    complete_fn=complete_fn,
                ),
            )
        if command in {"desktop_side_snapshot", "desktop_side_promote"}:
            # A distinct internal verb is essential: an older owner ignores
            # unknown /fork payload keys and would produce a normal session.
            from local_operator.fork import ForkError, first_child_seq
            from local_operator.session import temporary
            from local_operator.session.side_conversations import (
                SideSnapshot,
                can_snapshot,
            )

            root = _fork_store(session)
            if (
                locality != "local"
                or temporary.is_marked(root, session.session_id)
                or not can_snapshot(root / "sessions" / session.session_id)
            ):
                return SlashResult(kind="error", data={"code": "side_conversation_unavailable"})
            if command == "desktop_side_promote":
                if not session.promote_side_conversation():
                    return SlashResult(kind="error", data={"code": "side_conversation_unavailable"})
                return SlashResult(
                    kind="block",
                    data={
                        "type": "side_promoted",
                        "session_id": session.session_id,
                    },
                )
            try:
                snapshot = await session.fork_snapshot(
                    side=SideSnapshot(require_approval=not self._approval_grant().auto)
                )
            except (ForkError, OSError):
                return SlashResult(kind="error", data={"code": "side_conversation_unavailable"})
            boundary = first_child_seq(root / "sessions" / snapshot["fork_id"])
            if boundary is None:
                return SlashResult(kind="error", data={"code": "side_conversation_unavailable"})
            return SlashResult(
                kind="block",
                data={
                    "type": "side_snapshot",
                    "first_child_seq": boundary,
                    "session_id": snapshot["fork_id"],
                    "parent_id": session.session_id,
                    "cut_entry_id": snapshot["cut_entry_id"],
                },
            )
        if command == "fork":
            from local_operator.fork import fork_session
            from local_operator.session.errors import ForkRefused

            if getattr(session, "_compacting", False):
                # A TYPED refusal, not a bare ``ValueError``: unclassified it left
                # this process as an untagged error frame, which the attach client
                # re-raises as a plain ``RuntimeError`` and the desktop route's
                # ladder can only read as an unreachable owner — a 503 whose
                # remedy is "reconnect and reconcile", for a request the owner
                # answered promptly and deliberately (measured on PR #1917). The
                # reason token is what lets that route show this sentence.
                #
                # ONE OF TWO COMPACTION GUARDS, and it keeps its own reason and
                # its own sentence: it fires for BOTH fork arms and its copy is
                # published today, while ``Transcript.fork_snapshot``'s inner
                # ``is_compacting`` check has its own wording.
                raise ForkRefused(reason="compaction_pending")
            through_entry_id = _fork_entry_target(args)
            if through_entry_id is not None:
                # A NAMED cut point does NOT wait for a boundary, and that is a
                # property of the request rather than an optimisation: the point
                # it names is already committed, so the copy is the same whether
                # it is taken now or after the live turn ends (``request_fork``
                # below exists because "the next safe boundary" is still in the
                # FUTURE). The transcript's own writer lock is what keeps the
                # copy from racing an append or a compaction, exactly as the
                # TUI's /fork relies on mid-turn.
                #
                # It is INDEPENDENT of a pending ``next_safe`` request, and
                # deliberately does not test ``has_pending_fork()``: that check
                # below exists because a second boundary request would REPLACE
                # the first and silently drop a request the user made, while a
                # cut touches neither — the pending fork still fires at its turn
                # boundary and the user gets the two forks they asked for. A
                # named cut is also the one gesture a user makes WHILE a fork is
                # already waiting, so refusing it would put a "try again later"
                # in front of the common case.
                snapshot = await session.fork_snapshot(through_entry_id=through_entry_id)
                return SlashResult(
                    kind="block",
                    data={
                        "type": "forked",
                        "session_id": snapshot["fork_id"],
                        # The row the copy ACTUALLY stopped at: equal to the named
                        # entry unless the cut landed at-or-before an unfinished
                        # tool batch. The desktop route passes it on so a UI can
                        # say "started one message earlier" instead of silently
                        # cutting somewhere the user did not point at.
                        "cut_entry_id": snapshot["cut_entry_id"],
                    },
                )
            store = _fork_store(session)
            if getattr(session, "is_streaming", False):
                if session.has_pending_fork():
                    # A SECOND boundary fork during a turn is an ordinary gesture
                    # (a double-click, or two windows), and its refusal used to
                    # cross as a bare ``ValueError`` — arriving as the owner-outage
                    # 503, which is exactly the wrong answer this seam exists to
                    # stop giving. Its own sentence, unchanged.
                    raise ForkRefused(reason="fork_pending")
                settled: asyncio.Future[str] = self._loop.create_future()

                def complete(fork_id: str, error: str) -> None:
                    if not settled.done():
                        if error:
                            # THE CAUSE, not a fabricated constant. ``error`` is what
                            # ``Session._drain_pending_fork`` handed back — a
                            # ``ForkError``'s own sentence, or an unexpected
                            # failure's — and replacing it with one vetted line
                            # threw away the only diagnosis the operator had.
                            # Still a ``RuntimeError`` rather than ``ForkRefused``:
                            # a clone that FAILED is not a refusal of the gesture
                            # (nothing about this conversation's state said no), so
                            # it must not claim to be one; the route's owner-outage
                            # answer is unchanged either way, because the ladder's
                            # ``RuntimeError`` arm carries the vetted sentence.
                            settled.set_exception(
                                RuntimeError(f"The fork could not be created: {error}")
                            )
                        else:
                            settled.set_result(fork_id)

                session.request_fork(store, on_complete=complete)
                try:
                    fork_id = await settled
                except BaseException:
                    session.cancel_fork()
                    raise
            else:
                fork_id = await asyncio.to_thread(fork_session, store, session.session_id)
            return SlashResult(kind="block", data={"type": "forked", "session_id": fork_id})
        if command == "context":
            return self._context_slash(session, SlashResult)
        if command == "team":
            return self._team_slash(session, args, SlashResult)
        if command == "agent":
            return await self._agent_slash(session, args, SlashResult)
        if command == "project":
            # Every reserved verb runs (slice 3), through the same runner the
            # TUI's own `_cmd_project` calls. A command advertised as
            # `authoritative_session` MUST be dispatchable here
            # (tests/unit/session/runtime/test_capability_surface.py routes by
            # that rule).
            return self._project_slash(session, args, SlashResult)
        if command == "mcp":
            return await self._mcp_slash(session, args, SlashResult, locality)
        if command == "model":
            return await self._model_slash(session, args, SlashResult)
        if command.startswith("goal-"):
            from local_operator.session.goal import goal_control_result

            result = goal_control_result(session, command, args)
            if result.kind != "error":
                self._notify()
            return result
        if command == "goal":
            return self._goal_slash(session, args, SlashResult)
        if command == "rename":
            return await self._rename_slash(session, args, SlashResult)
        if command == "effort":
            return await self._effort_slash(session, args, SlashResult)
        if command == "fast":
            return self._fast_slash(session, args, SlashResult)
        # ONE BRANCH PER WORD, spelled `command ==`, not a set membership: the
        # dispatch-surface guard reads this body for `command == "<name>"` and a
        # tuple membership is invisible to it, which is how `/saver` came to be
        # advertised as authoritative_session while the reader believed nothing
        # dispatched it (measured: `test_the_runtime_dispatches_every_slash_command
        # _it_advertises`).
        if command == "saver":
            from local_operator.saver.command import saver_slash

            result = await saver_slash(session, args, SlashResult)
            self._notify()
            return result
        if command == "radient":
            from local_operator.i18n.keys import wire_radient_saver
            from local_operator.i18n.text import tr
            from local_operator.saver.command import saver_slash

            word, _, rest = args.partition(" ")
            if word != "saver":
                return SlashResult(
                    kind="notice",
                    text=str(tr("wire.radient_saver")(wire_radient_saver.command_usage())),
                    style="warning",
                )
            # Same rule as the app host: a bare `/radient saver` REPORTS rather
            # than toggles, so a namespace command completed by return keys cannot
            # change state (QA round 3, Q1). STRIPPED, because this host forwards
            # `body.args` verbatim (desktop_sessions.py) and `rest or "status"` is a
            # TRUTHINESS test: a whitespace-only argument is truthy, so `/radient
            # saver␣␣` reported in the app and WROTE Saver on here (round 4).
            result = await saver_slash(session, (rest or "").strip() or "status", SlashResult)
            self._notify()
            return result
        if command == "approvals":
            # ``may_loosen`` (issue #1310; design round 2 D10, UX round 2 U9):
            # whether THIS connection could carry `/approvals auto`, as the seam
            # itself judges it. The reports below name remedies, and a report that
            # offers a command the same connection is refused is the defect this
            # round is fixing — so the report is TOLD rather than guessing, and a
            # handle that serves every connection alike cannot guess.
            #
            # AND THIS ``may_loosen`` LINE IS THE ONE THAT STAYS (review MINOR-1 =
            # QA Q15-1, round 15). The fold onto ``main`` left the plain
            # ``self._approvals_slash(session, args, SlashResult)`` form unreachable
            # directly below it; dropping that dead line must not tempt anyone into
            # dropping this one, because the plain form would then BECOME live — a
            # plausible-looking "cleanup" that silently un-fixes #1310 for every
            # connection that CAN loosen, and no gate can see it: pyright sets no
            # ``reportUnreachable`` and flake8 has no unreachable check, so CI stays
            # green either way. The dead line is gone; this argument is not.
            return self._approvals_slash(
                session, args, SlashResult, may_loosen=may_loosen, bridge_ack=bridge_ack
            )
        if command == "language":
            # The terminal's funnel, served: one `settings_io.write_setting`
            # against the `language` key; the receipt keeps the terminal's
            # voice but enumerates the values for the phone (see
            # `_language_slash`).
            return self._language_slash(args, SlashResult)
        # THE DELETE-SCOPED VERBS ARE GATED HERE, where the verb is chosen.
        # ``slash_result`` is authorised on ``slash``, which a ``drive`` member
        # holds while holding no ``delete`` — and these three produce exactly the
        # effect ``net_session_lifecycle`` reserves for ``delete``: they write
        # THIS owner's archive index and delete ITS session files. Round 1 had no
        # capability term anywhere on this path (``server.py`` passes none to the
        # handle, ``_archive_slash`` takes none), so the only thing standing
        # between a drive member and the owner's store was ``/delete``'s
        # live-lease guard — which a session whose writer has exited does not
        # have. Note this is a check on the VOCABULARY, not on the verb list: any
        # future command that archives or deletes joins ``DELETE_SCOPED_SLASH``.
        refusal = self._delete_scope_refusal(command, locality, capabilities, SlashResult)
        if refusal is not None:
            return refusal
        if command == "archive":
            return self._archive_slash(session, True, SlashResult)
        if command == "unarchive":
            return self._archive_slash(session, False, SlashResult)
        if command == "delete":
            return await self._delete_slash(session, args, SlashResult)
        if command == "compact":
            return self._compact_slash(session, SlashResult)
        if command == "wake":
            return await self._wake_slash(session, args, SlashResult)
        if command == "monitor":
            return await self._monitor_slash(session, args, SlashResult)
        if command == "jobs":
            return await self._jobs_slash(session, args, SlashResult, actor=actor)
        if command == "highlights":
            # Supplement actions (memo §3.2 T5) as a routed verb: the follower's
            # typed command and the phone composer land here with the VERB only,
            # so the target is chosen runtime-side (``newest_actionable``).
            return await self._highlights_slash(args, SlashResult)
        if command == "loop":
            from local_operator.slash_commands import unknown_flag_refusal

            driver = self._loop_driver()
            # Strip ONCE, here, mirroring `_goal_slash`: `Command.args` is a plain
            # `str` on the wire with no strip validator, so a trailing space
            # arrives verbatim — and every comparison below is a whole-string
            # match. Unstripped, `/loop --stop ` silently no-opped with `loop_busy`
            # while the loop kept running, and `/loop --clear ` on an idle driver
            # STARTED an unbounded goal-mode loop toward the literal goal
            # `--clear` (round 1, reviewer MAJOR-2). The TUI strips the same
            # argument before its handler, so leaving this unstripped was also a
            # host disagreement about what one word means.
            args = args.strip()
            if args.lower() in LOOP_STOP_ARGS:
                await driver.cancel()
            elif args.lower() in LOOP_CLEAR_ARGS:
                # Refused while a loop RUNS, and the refusal names the way out.
                # Clearing a running loop's snapshot would leave the driver
                # pushing turns with no surface saying so, and silently
                # cancelling on `--clear` would make an ambiguous word destroy
                # real work — the two things this branch must not do.
                #
                # A code of its own rather than `loop_busy`: that one is the
                # START refusal (`a loop is already running`). This is a different
                # condition with a different remedy, and the desktop route maps
                # BOTH to a 409 (`desktop_sessions.py`, the `loop_running` arm) —
                # so a client that only reads the status can already tell this
                # refusal from a success, and the sentence it carries is what
                # names the remedy `/loop --stop`. Round 2 review, NIT-4: this
                # paragraph said "rides the ordinary error receipt", which the
                # 409 mapping added in the same round had made false.
                if not await driver.clear():
                    return SlashResult(
                        kind="error",
                        text="a loop is running — /loop --stop to stop it first",
                        data={"code": "loop_running"},
                    )
            elif args.lower() != "status":
                if driver.running:
                    return SlashResult(
                        kind="error", text="A loop is already running", data={"code": "loop_busy"}
                    )
                # A bare `--token` that names no flag: without this the fall-through
                # starts a paid goal-mode loop toward the literal flag text
                # (`/loop --stopx`), which is the same defect the TUI refuses on
                # (round 1, UX U6 / reviewer NIT-5). `loop_invalid` is the mapped
                # client-error code, so the refusal reaches the caller as a 422
                # rather than a 200 that only a rendered receipt explains.
                refusal = unknown_flag_refusal("loop", args)
                if refusal is not None:
                    return SlashResult(kind="error", text=refusal, data={"code": "loop_invalid"})
                try:
                    driver.start(args, str(getattr(session, "goal", "")))
                except ValueError as error:
                    return SlashResult(kind="error", text=str(error), data={"code": "loop_invalid"})
            return SlashResult(kind="block", data={"type": "loop", **driver.state})
        # NEVER TELL AN ATTACHED USER TO REATTACH. Every session on this
        # release is detached, and the viewer routes these before its own
        # local handling — so a user sitting at a terminal was told to take an
        # action they had already taken and could not take again, which reads
        # as a bug rather than a limitation (round 4, R2/U13). `/mcp`,
        # `/team` and `/agent` are a fair "not here": they read registry and
        # profile data that has no session-side home. Say that instead, and
        # name where the command does work.
        return SlashResult(
            kind="notice",
            text=f"/{command} reads this machine's configuration, which the session "
            f"process does not hold — run it from a terminal on the machine you "
            f"want to configure",
            style="warning",
        )

    @staticmethod
    def _delete_scope_refusal(
        command: str,
        locality: str | None,
        capabilities: frozenset[str] | None,
        SlashResult: Any,
    ) -> Any | None:
        """The refusal for a delete-scoped verb this CONNECTION may not run, else ``None``.

        THE DECISION AND THE SENTENCE ARE NOT HERE and must not be: both live in
        ``network.types.delete_scope_refusal``, which every routed host asks
        (round 2, R2-5 — round 1 had the same three lines in three files). This
        wrapper only wraps the sentence in THIS host's ``SlashResult``, which is
        the one thing the hosts cannot share. The import is function-local because
        ``network.types`` is on the mesh vocabulary's side of the session plane's
        import graph, and this module is on the runtime's startup path.
        """
        from local_operator.network.types import delete_scope_refusal

        text = delete_scope_refusal(command, locality, capabilities)
        if text is None:
            return None
        return SlashResult(kind="notice", text=text, style="warning")

    def _goal_slash(self, session: Any, arg: str, SlashResult: Any) -> Any:
        from local_operator.session.goal import (
            MAX_GOAL_CHARS,
            cleared_goal_receipt,
            goal_dismissed_receipt,
            goal_done_answer,
            goal_flag_form,
            goal_history_items,
            goal_history_notice,
            goal_report,
        )
        from local_operator.slash_commands import unknown_flag_refusal

        arg = arg.strip()
        if not hasattr(session, "set_goal"):
            return SlashResult(kind="notice", text="session is still starting…", style="warning")
        if not arg:
            return SlashResult(
                kind="notice",
                text=goal_report(getattr(session, "goal", ""), getattr(session, "goal_status", "")),
                style="info",
            )
        # A FLAG is matched as the WHOLE argument (`goal_flag_form`), so `--clear`
        # can never be stored as the goal body: nothing below runs for a flag, and
        # no turn is started (`goal_set` is the one receipt that submits).
        form = goal_flag_form(arg)
        if form == "clear":
            # Name what went: the receipt is rendered by a viewer that may have no
            # other way to see the goal (design D4/U3), so the echo is built by
            # the same shared helper every other host uses. DELETE records nothing.
            receipt = cleared_goal_receipt(session.goal)
            session.delete_goal()
            self._notify()
            return SlashResult(kind="notice", text=receipt, style="info")
        if form == "done":
            entry = session.mark_goal_done()
            self._notify()
            return SlashResult(
                kind="notice",
                # `None` means there was nothing to settle OR it was already
                # settled; both must say so rather than print a second "goal done".
                text=goal_done_answer(session.goal, entry),
                style="info",
            )
        if form == "dismiss":
            dismissed = session.dismiss_goal()
            self._notify()
            return SlashResult(kind="notice", text=goal_dismissed_receipt(dismissed), style="info")
        if form == "history":
            rows = goal_history_items(session.history_view())
            # The `team_list` shape: rows in `data.items`, so both existing hosts
            # render it without a new renderer, and a one-line notice beside it
            # because a receipt `data` is not something every surface paints.
            return SlashResult(
                kind="block",
                text=goal_history_notice(len(rows)),
                data={"type": "goal_history", "items": rows},
            )
        refusal = unknown_flag_refusal("goal", arg)
        if refusal is not None:
            # One refusal string for every host: a runtime that stored `--stop` as
            # the goal while the TUI refused it is the host-disagreement class the
            # shared vocabularies in this module exist to remove (UX U6).
            return SlashResult(kind="notice", text=refusal, style="warning")
        # `arm_goal` rather than `set_goal`: the same text write, plus the record's
        # supersede/arm ordering, which is what makes `/goal B` non-destructive.
        stored = session.arm_goal(arg)
        self._notify()

        if len(stored) == MAX_GOAL_CHARS and len(arg.strip()) > MAX_GOAL_CHARS:
            return SlashResult(
                kind="notice",
                text=(
                    f"goal set: shortened to the {MAX_GOAL_CHARS}-character cap. "
                    "Sending the full request."
                ),
                style="warning",
                data={"type": "goal_set", "stored": stored, "request": arg.strip()},
            )
        return SlashResult(
            kind="notice",
            text="goal set",
            style="info",
            data={"type": "goal_set", "stored": stored, "request": arg.strip()},
        )

    async def _wake_slash(self, session: Any, arg: str, SlashResult: Any) -> Any:
        """Run one wake mutation INSIDE the session that owns the schedules.

        Reached from the desktop by ``POST/PATCH/DELETE /v1/desktop/wakes``
        when a live runtime holds the session (see ``routes/desktop_wakes``),
        never by a user typing ``/wake``: the name is a routed-command word in
        the ladder above, not a registry entry, so no palette row exists for
        it and no terminal offers it. ``desktop_mcp`` and ``fork`` are the
        same shape of internal word.

        WHY THIS PATH EXISTS AT ALL. ``Session._persist_wake_schedules`` is
        the one writer of schedule state, and a live session republishes its
        WHOLE in-memory list on any change. An external write that appended a
        transcript row would therefore be overwritten by the session's next
        persist — while the supervisor, which skips any session with a live
        record, never fired it either. That is a silently dead reminder with a
        200 response, so the mutation has to happen in this process.

        The three helpers below are the SAME ones the agent's ``wake`` tool
        runs (``tools/builtin``), so a wake armed here and a wake armed by the
        model are validated and allocated identically; they end in
        ``scheduler.update`` -> ``_persist_wake_schedules``, which appends the
        transcript, rewrites the derived index and re-arms the timer. Edit has
        no twin on the tool because the tool's vocabulary is create/list/
        cancel — ``_wake_edit`` is that missing helper, and what an edit MEANS
        lives in ``build_wake_edit``, shared with the route-less arm path.
        """
        import json

        from local_operator.tools.builtin import (
            FAULT_INVALID_ARGUMENTS,
            FAULT_KEY,
            WakeParams,
            _wake_cancel,
            _wake_create,
            _wake_edit,
        )

        try:
            payload = json.loads(arg) if arg and arg.strip() else {}
            if not isinstance(payload, dict):
                raise ValueError("wake payload must be an object")
        except (TypeError, ValueError):
            # The caller is our own route, so this is a protocol bug rather
            # than user input; refusing in the same typed shape keeps the
            # route's error mapping in one place instead of adding a case.
            return self._wake_failure(
                SlashResult, "The wake request could not be read.", "wake_invalid"
            )

        op = str(payload.get("op") or "")
        request = payload.get("request") or {}
        if not isinstance(request, dict):
            return self._wake_failure(
                SlashResult, "The wake request could not be read.", "wake_invalid"
            )
        wake_id = str(payload.get("wake_id") or "")
        scheduler = getattr(session, "wake_scheduler", None)
        if scheduler is None:
            return self._wake_failure(
                SlashResult,
                "Wake scheduling is not available in this session (no scheduler attached).",
                "wake_unavailable",
            )
        known_ids = {row.id for row in scheduler.schedules}

        # A synthetic tool-call id: these helpers build a ToolResult, whose id
        # is a transcript correlation handle. Nothing here is written to a
        # transcript as a tool call — the result is read for its status and
        # its details and discarded — so the id exists only to satisfy the
        # constructor, and it is deliberately not shaped like a real one.
        tool_call_id = "desktop-wake"
        if op == "create":
            try:
                params = WakeParams.model_validate({**request, "op": "create"})
            except Exception:  # noqa: BLE001 — a malformed body, refused below
                return self._wake_failure(
                    SlashResult, "The wake request was not a valid create.", "wake_invalid"
                )
            # ``origin="desktop"``: this is the desktop's "new scheduled task"
            # form reaching the runtime that owns the session, so the message is
            # the person's — not the model's. Without the stamp the fired
            # delivery would read as model-authored and the divergence guard
            # would tell the operator their own instruction never existed.
            result = await _wake_create(
                tool_call_id, params, scheduler, int(time.time() * 1000), origin="desktop"
            )
        elif op == "edit":
            # ``editor_origin="desktop"``: the operator's replacement text is
            # theirs, so re-wording a MODEL-armed row must not deliver as model
            # authorship (that is what made the divergence guard call their own
            # sentence new to the session — review round 6, R6-MAJOR-1). The
            # builder stamps only when the text changed, so re-timing keeps the
            # row's author.
            result = await _wake_edit(
                tool_call_id,
                wake_id,
                dict(request),
                scheduler,
                int(time.time() * 1000),
                editor_origin="desktop",
            )
        elif op == "cancel":
            params = WakeParams.model_validate({"op": "cancel", "id": wake_id})
            result = await _wake_cancel(tool_call_id, params, scheduler)
        else:
            return self._wake_failure(
                SlashResult, f"Unknown wake operation {op!r}.", "wake_invalid"
            )

        if result.is_error:
            details = result.details or {}
            malformed = details.get(FAULT_KEY) == FAULT_INVALID_ARGUMENTS
            code = "wake_invalid" if malformed else "wake_refused"
            # A refused cancel/edit may be refused because the handle does not
            # exist, which the route answers 404 for. Asked of the scheduler
            # rather than matched out of the helper's sentence: the sentence is
            # shared prose that may be reworded, and a status decided by prose
            # is a status that silently changes meaning one edit later.
            if op in ("cancel", "edit") and wake_id and wake_id not in known_ids:
                code = "wake_not_found"
            return self._wake_failure(SlashResult, result.text, code)
        # ``notice`` rather than ``block``: the caller is a route that reads
        # ``data``, and a notice is what the frontier renderer prints for a
        # receipt it has nothing special to do with.
        return SlashResult(kind="notice", text=result.text, data=dict(result.details or {}))

    @staticmethod
    def _wake_failure(SlashResult: Any, text: str, code: str) -> Any:
        """One shape for every refusal this command produces, so the route can
        map a code to a status without reading prose."""
        return SlashResult(kind="error", text=text, data={"code": code})

    async def _monitor_slash(self, session: Any, arg: str, SlashResult: Any) -> Any:
        """Run one monitor mutation INSIDE the session that owns the schedules.

        Reached from the desktop by ``POST/DELETE /v1/desktop/monitors`` when
        a live runtime holds the session (see ``routes/desktop_monitors``),
        never by a user typing ``/monitor``: the name is a routed-command word
        in the ladder above, not a registry entry, so no palette row exists
        for it and no terminal offers it — the ``_wake_slash`` shape.

        WHY THIS PATH EXISTS AT ALL. ``Session._persist_monitor_schedules`` is
        the one writer of monitor state, and a live session republishes its
        WHOLE in-memory list on any change. An external write that appended a
        transcript row would therefore be overwritten by the session's next
        persist — and until then nothing would tick the watch either. That is
        a silently dead watch with a 200 response (the wound
        ``monitors/arm._refuse_if_owned`` names), so the mutation has to
        happen in this process.

        ARM and CANCEL run the SAME helpers the agent's ``monitor`` tool runs
        (``tools/builtin``), so a monitor armed here and one armed by the
        model are validated, allocated, deduped and persisted identically;
        they end in ``scheduler.create``/``scheduler.cancel`` ->
        ``scheduler.update`` -> ``_persist_monitor_schedules``, which appends
        the transcript, rewrites the derived index and re-arms the timer under
        the scheduler's lock.
        """
        import json

        from local_operator.tools.builtin import (
            FAULT_INVALID_ARGUMENTS,
            FAULT_KEY,
            MonitorParams,
            _monitor_cancel,
            _monitor_create,
        )

        try:
            payload = json.loads(arg) if arg and arg.strip() else {}
            if not isinstance(payload, dict):
                raise ValueError("monitor payload must be an object")
        except (TypeError, ValueError):
            # The caller is our own route, so this is a protocol bug rather
            # than user input; refusing in the same typed shape keeps the
            # route's error mapping in one place instead of adding a case.
            return self._monitor_failure(
                SlashResult, "The monitor request could not be read.", "monitor_invalid"
            )

        op = str(payload.get("op") or "")
        request = payload.get("request") or {}
        if not isinstance(request, dict):
            return self._monitor_failure(
                SlashResult, "The monitor request could not be read.", "monitor_invalid"
            )
        monitor_id = str(payload.get("monitor_id") or "")
        scheduler = getattr(session, "monitor_scheduler", None)
        if scheduler is None:
            return self._monitor_failure(
                SlashResult,
                "Monitor scheduling is not available in this session (no scheduler attached).",
                "monitor_unavailable",
            )
        known_ids = {row.id for row in scheduler.monitors}

        # The cwd is the SESSION's — the same value the tool's own context
        # carries (``Session._build_tool_context``), so a watch armed from
        # the desktop records the directory its checks run in identically.
        cwd = str(getattr(session, "_cwd", "") or "")
        # A synthetic call id: nothing here came from a model, so there is no
        # real tool call to correlate with. Deliberately not shaped like one.
        tool_call_id = "desktop-monitor"
        if op == "create":
            try:
                params = MonitorParams.model_validate({**request, "op": "create"})
            except Exception:  # noqa: BLE001 — a malformed body, refused below
                return self._monitor_failure(
                    SlashResult, "The monitor request was not a valid create.", "monitor_invalid"
                )
            result = await _monitor_create(tool_call_id, params, scheduler, cwd)
        elif op == "cancel":
            params = MonitorParams.model_validate({"op": "cancel", "id": monitor_id})
            result = await _monitor_cancel(tool_call_id, params, scheduler)
        else:
            return self._monitor_failure(
                SlashResult, f"Unknown monitor operation {op!r}.", "monitor_invalid"
            )

        if result.is_error:
            details = result.details or {}
            malformed = details.get(FAULT_KEY) == FAULT_INVALID_ARGUMENTS
            code = "monitor_invalid" if malformed else "monitor_refused"
            # A refused cancel may be refused because the handle does not
            # exist, which the route answers 404 for. Asked of the scheduler
            # rather than matched out of the helper's sentence: the sentence
            # is shared prose that may be reworded, and a status decided by
            # prose is a status that silently changes meaning one edit later
            # (the wake twin's rule).
            if op == "cancel" and monitor_id and monitor_id not in known_ids:
                code = "monitor_not_found"
            return self._monitor_failure(SlashResult, result.text, code)
        # ``notice`` rather than ``block``: the caller is a route that reads
        # ``data``, and a notice is what the frontier renderer prints for a
        # receipt it has nothing special to do with.
        return SlashResult(kind="notice", text=result.text, data=dict(result.details or {}))

    @staticmethod
    def _monitor_failure(SlashResult: Any, text: str, code: str) -> Any:
        """One shape for every refusal this command produces, so the route can
        map a code to a status without reading prose."""
        return SlashResult(kind="error", text=text, data={"code": code})

    async def _jobs_slash(
        self, session: Any, arg: str, SlashResult: Any, *, actor: str | None = None
    ) -> Any:
        """Run one job mutation INSIDE the session that owns the manager.

        Reached from the desktop by
        ``POST /v1/desktop/sessions/{id}/jobs/{job_id}/cancel`` when a live
        runtime holds the session (see ``routes/desktop_sessions``), never by
        a user typing ``/jobs``: the name is a routed-command word in the
        ladder above, not a registry entry, so no palette row exists for it
        and no terminal offers it (``wake``/``monitor``/``desktop_mcp`` are
        the same shape of internal word).

        WHY THIS PATH EXISTS. ``AsyncJobManager`` state lives only in the
        process that owns the session — there is no file or index an external
        writer could reach (the wake/monitor surfaces' cold paths exist
        because THEIR state persists; a job's does not) — so a cancel has to
        reach the owner's own manager. The call below is the SAME one
        ``jobs op='cancel'`` makes (``AsyncJobManager.cancel``: abort the
        signal, cancel the task, await it), deliberately not a second
        mechanism, so the runner's own cancellation semantics — a video
        runner's bounded ``best_effort_cancel`` — apply identically whoever
        asked. Only the refusal classes are this side's own, and they are
        typed as codes so the route maps a status without reading prose.
        """
        import json

        try:
            payload = json.loads(arg) if arg and arg.strip() else {}
            if not isinstance(payload, dict):
                raise ValueError("job payload must be an object")
        except (TypeError, ValueError):
            # The caller is our own route, so this is a protocol bug rather
            # than user input; refusing in the same typed shape keeps the
            # route's error mapping in one place instead of adding a case.
            return self._jobs_failure(
                SlashResult, "The job request could not be read.", "jobs_invalid"
            )

        op = str(payload.get("op") or "")
        job_id = str(payload.get("job_id") or "")
        if op != "cancel":
            return self._jobs_failure(SlashResult, f"Unknown job operation {op!r}.", "jobs_invalid")

        manager = getattr(session, "jobs", None)
        if manager is None:
            # The jobs tool's own sentence for the same state (``execute_jobs``
            # in ``tools/builtin``), so a cancel and a ``jobs op='cancel'`` on
            # one session cannot describe it two ways.
            return self._jobs_failure(
                SlashResult,
                "job tracking is not available in this session (no job manager attached).",
                "jobs_unavailable",
            )

        job = manager.get(job_id)
        if job is None:
            # The frozen phrase from the engine's own wording map
            # (``tools/image_tool``'s ``_CANCEL_PHRASES``, quoted rather than
            # respelled): the class the rail renders for a refused/unknown-job
            # cancel — "the frozen ``not_found``-class phrase, never a generic
            # error" (design spec §2.2).
            from local_operator.tools.image_tool import _CANCEL_PHRASES

            return self._jobs_failure(SlashResult, _CANCEL_PHRASES["not_found"], "jobs_not_found")

        comms: Any = getattr(session, "_subagent_comms", None)
        if getattr(job, "type", "") == "task" and callable(getattr(comms, "cancel", None)):
            # A subagent row: the SAME attributed stop ``job_cancel`` and the
            # ``jobs`` tool perform (docs/SUBAGENT_COMPOSER.md §3.4), so the
            # roster's ``ended_by`` names the composer that pressed Stop rather
            # than reading as an unexplained cancellation. The actor is the
            # routing connection's (``run_slash_authoritative(actor=)``); the
            # desktop route was this seam's only caller when it was built, so
            # a caller that names none keeps that reading.
            receipt = await comms.cancel(
                job.id, by=actor or "operator-desktop", reason="stopped from a composer"
            )
            if getattr(receipt, "outcome", "") != "cancelled":
                return self._jobs_failure(
                    SlashResult,
                    f"job {job.id} was not cancelled "
                    f"({getattr(receipt, 'error', '') or receipt.outcome})",
                    "jobs_not_cancelled",
                )
            cancelled = True
        else:
            cancelled = await manager.cancel(job.id)
        if not cancelled:
            # The row passed the lookup but the manager still refused: it
            # settled in the window between. The tool's own honest sentence
            # for this outcome, kept so the two callers report one thing —
            # the press asked for a stop that cannot happen, and must not be
            # painted as one.
            return self._jobs_failure(
                SlashResult,
                f"job {job.id} was not cancelled (status: {job.status})",
                "jobs_not_cancelled",
            )
        # ``notice`` rather than ``block``: the caller is a route that reads
        # ``data``, and a notice is what the frontier renderer prints for a
        # receipt it has nothing special to do with.
        return SlashResult(
            kind="notice",
            text=f"cancelled job {job.id} ({job.label})",
            data={"job_id": job.id, "cancelled": True},
        )

    @staticmethod
    def _jobs_failure(SlashResult: Any, text: str, code: str) -> Any:
        """One shape for every refusal this command produces, so the route can
        map a code to a status without reading prose."""
        return SlashResult(kind="error", text=text, data={"code": code})

    async def _highlights_slash(self, arg: str, SlashResult: Any) -> Any:
        """``/highlights cancel | retry | adjust <text>`` — the routed supplement actions.

        The runtime half of the TUI's ``_cmd_highlights`` (memo §3.2 T5). The command is
        advertised ``authoritative_session``, so a follower's typed command and the phone
        composer both land here carrying the VERB only; the target is the newest actionable
        job the runner still holds (``SupplementRunner.newest_actionable``). The receipts
        are the TUI's words for the same ops, kept word for word (``_run_highlights_op``'s
        map), so one gesture reads one sentence whether the session is local or detached.
        """
        words = arg.split(maxsplit=1)
        verb = words[0].strip().lower() if words and words[0].strip() else ""
        text = words[1].strip() if len(words) > 1 else ""
        if verb not in ("cancel", "retry", "adjust"):
            return SlashResult(
                kind="notice",
                text="Usage: /highlights cancel | retry | adjust <text>",
                style="warning",
            )
        if verb == "adjust" and not text:
            return SlashResult(
                kind="notice", text="Usage: /highlights adjust <text>", style="warning"
            )
        target = await self._supplements.newest_actionable(verb)
        if target is None:
            missing = {
                "cancel": "nothing is being prepared right now",
                "retry": "nothing to retry — no highlights were cancelled or failed",
                "adjust": "no highlights to adjust yet",
            }
            return SlashResult(kind="notice", text=missing[verb], style="warning")
        anchor, job = target
        try:
            if verb == "adjust":
                receipt = await self._supplements.steer_job(anchor, job, text)
            elif verb == "retry":
                receipt = await self._supplements.restart_job(anchor, job)
            else:
                receipt = await self._supplements.cancel_job(anchor, job)
        except Exception as exc:  # noqa: BLE001 — a refused op is a notice, not a turn error
            return SlashResult(
                kind="notice",
                text=str(exc) or "could not update highlights",
                style="warning",
            )
        receipts = {
            "cancelled": "Highlights cancelled",
            "steering": "Updating highlights…",
            "restarting": "Preparing highlights again…",
            "already finished": "those highlights already finished",
        }
        return SlashResult(
            kind="notice", text=receipts.get(str(receipt), str(receipt)), style="info"
        )

    def _archive_slash(self, session: Any, archived: bool, SlashResult: Any) -> Any:
        """``/archive`` and ``/unarchive`` on a DETACHED runtime.

        The state is a config-root file, so this is a local mutation and not a
        shared-session one — but it is implemented HERE rather than left to the
        invoking viewer because a command in the registry with no branch in this
        host answers "this owner cannot run …" on the detached path, which reads
        as a broken product for a command the picker just offered. The viewer's
        own copy of the same handler exists for the same reason and says the same
        sentence (``OperatorApp._archive_slash_result``), so a receipt reads
        identically whether the session is local or detached.
        """
        from local_operator.paths import config_dir
        from local_operator.session.archived import (
            archive_change,
            archived_ids,
            eviction_clause,
        )

        session_id = getattr(session, "session_id", "") or ""
        if not session_id:
            return SlashResult(
                kind="notice",
                text="this conversation has nothing saved yet — nothing to archive",
                style="warning",
            )
        current = archived_ids(config_dir())
        if archived and session_id in current:
            return SlashResult(
                kind="notice",
                text=f"{session_id} is already archived — /unarchive brings it back",
                style="info",
            )
        if not archived and session_id not in current:
            return SlashResult(
                kind="notice",
                text="this conversation is not archived — /archive hides it from the lists",
                style="info",
            )
        _, evicted = archive_change(config_dir(), session_id, archived)
        if archived:
            return SlashResult(
                kind="notice",
                text=(
                    f"archived {session_id} — hidden from /resume, the sidebar and search; "
                    "/unarchive brings it back, and the picker's Archived toggle (ctrl+a) "
                    "still opens it."
                    # The cap's consequence, named at the moment it happens and
                    # spelled once for both hosts (session.archived owns it).
                    + eviction_clause(evicted)
                ),
                style="info",
            )
        return SlashResult(
            kind="notice", text=f"unarchived {session_id} — it is listed again", style="info"
        )

    async def _delete_slash(self, session: Any, args: str, SlashResult: Any) -> Any:
        """``/delete`` on a DETACHED runtime.

        The same two steps the TUI's own handler takes — an unconfirmed call is
        a REHEARSAL that reports what the real one would do, including any
        refusal — and the same sentence either way.

        It answers the guard's refusal on every ordinary call, and that is the
        design rather than an oversight: this runtime IS the live session, a live
        session is a hard guard, and the refusal names the remedy. The success
        branch is kept for the case where the runtime no longer holds a claim
        (a session between turns whose lease expired) and because a command that
        can only ever refuse belongs in the registry as a refusal, not as a
        missing branch.
        """
        from local_operator.paths import config_dir
        from local_operator.session.cleanup import delete_session

        session_id = getattr(session, "session_id", "") or ""
        if not session_id:
            return SlashResult(
                kind="notice",
                text="this conversation has nothing saved yet — there is nothing to delete",
                style="warning",
            )
        confirmed = args.strip().casefold() == "yes"
        outcome = await asyncio.to_thread(
            delete_session, config_dir(), session_id, actor="runtime", dry_run=not confirmed
        )
        if not outcome.found:
            return SlashResult(
                kind="notice",
                text=f"{session_id} is not on disk — nothing to delete",
                style="warning",
            )
        if outcome.refusal:
            return SlashResult(kind="notice", text=outcome.refusal, style="warning")
        if not confirmed:
            # The sentence comes off the outcome (review round 3, R3-2), so this
            # runtime and the two TUI hosts cannot drift on the wording of a
            # confirmation for an irreversible act.
            return SlashResult(kind="notice", text=outcome.rehearsal(), style="warning")
        return SlashResult(
            kind="notice",
            text=f"deleted {session_id}",
            # A NOTICE rather than its own `block` payload type, so this and the
            # app's local arm answer the SAME shape: a routed payload type is a
            # renderer contract, and a pair the viewer has no arm for is a
            # command that runs on the owner and then evaporates on screen. The
            # receipt is the whole answer, so it rides as text; the
            # machine-readable half is a plain data key.
            data={"deleted": True, "session_id": session_id},
        )

    async def _rename_slash(self, session: Any, arg: str, SlashResult: Any) -> Any:
        """``/title`` on a detached runtime: report, set, or refresh.

        Async only for the refresh branch, which spends a provider call and is
        awaited rather than detached: this method's return value IS the receipt
        the invoking terminal or phone renders, so answering before the call
        settled would report a title that had not been decided.
        """
        from local_operator.session import naming

        try:
            is_refresh, name = naming.parse_title_arg(arg or "")
        except ValueError as error:
            return SlashResult(kind="notice", text=str(error), style="warning")
        if is_refresh:
            return await self._title_refresh_slash(session, SlashResult)
        if not name:
            current = getattr(session, "conversation_name", "") or ""
            text = (
                f"name: {current} — /title <words>, or /title --refresh"
                if current
                else "no name set — /title <words> to set one"
            )
            return SlashResult(kind="notice", text=text, style="info")
        setter = getattr(session, "set_conversation_name", None)
        if not callable(setter):
            return SlashResult(kind="notice", text="session is still starting…", style="warning")
        stored = setter(name)
        self._publish_name()
        shown = stored or name
        # HER conversation is her NAME (the `aida.name` coupling, UX round 1
        # U3): the receipt says the side effect where the expectation forms,
        # beside the `applied: aida.name` config row. `is_her_session` keeps
        # this and the TUI's own receipt from drifting on what "hers" means.
        from local_operator.aida import naming as aida_naming

        if aida_naming.is_her_session(session):
            return SlashResult(
                kind="notice",
                text=f"renamed to {shown} — she is now called {shown} everywhere",
                style="info",
            )
        return SlashResult(kind="notice", text=f"renamed to {shown}", style="info")

    async def _title_refresh_slash(self, session: Any, SlashResult: Any) -> Any:
        """``/title refresh`` on a detached runtime.

        Shares :func:`naming.refresh_title` and the release-on-success rule with
        the TUI's own handler, so a session owned by a runtime and one owned by
        an app cannot disagree about what a refresh does to ``user_set``.

        No generation stamp here, and that is not an omission. The TUI's twin
        needs one because :meth:`OperatorApp._name_conversation_worker` stores
        its answer whenever the generation still matches, so a call dispatched
        before a refresh will happily overwrite the refreshed title. This
        runtime's :meth:`_name_conversation_worker` instead re-reads
        ``conversation_name`` AFTER its await and returns when anything is
        already set, so a refresh that landed first is what the late call sees
        and declines to overwrite. The guard is the name check, not a counter —
        and it is why there is no generation concept on this path to stamp.
        """
        from local_operator.session import naming

        setter = getattr(session, "set_conversation_name", None)
        # Two jobs: `complete_once` is the readiness seam every session shape
        # has, and requiring it keeps `refresh_completer`'s fallback from
        # raising. The probe that follows is the callable the refresh will use.
        complete = naming.refresh_completer(session) if hasattr(session, "complete_once") else None
        if not callable(setter) or not callable(complete):
            return SlashResult(kind="notice", text="session is still starting…", style="warning")
        current = getattr(session, "conversation_name", "") or ""
        # One budget over the history read AND the naming call, and one failure
        # policy for both — shared with the app-hosted twin so the two cannot
        # drift on the deadline the way they once drifted on the receipt.
        result = await naming.routed_refresh(current, session)
        # The second condition is the rename-during-the-call guard: a `/rename`
        # landing while this was in flight outranks an answer decided against a
        # title no longer in force, and storing over it would strip the latch
        # protecting the words the user just typed.
        standing = getattr(session, "conversation_name", "") or ""
        if standing != current:
            # A human rename landing mid-refresh won: the standing title is the
            # human's, so this is information, not a refresh failure.
            return SlashResult(
                kind="notice",
                text=naming.refresh_receipt(result, standing, stored=False),
                style="info",
            )
        if not result.changed:
            # Provider timeout/failure and nothing-new-yet are warning receipts
            # (``refresh_receipt`` states the cause); only TITLE_UNCHANGED is info.
            style = (
                "warning"
                if result.outcome in (naming.TITLE_UNAVAILABLE, naming.TITLE_NOTHING_YET)
                else "info"
            )
            return SlashResult(
                kind="notice",
                text=naming.refresh_receipt(result, standing, stored=False),
                style=style,
            )
        state = getattr(session, "conversation_name_state", None)
        release = getattr(state, "release_user_set", None)
        if callable(release):
            # Released only on success, and only here: a refresh that changed
            # nothing must leave a name the user typed exactly as they left it.
            release()
        # `setter` came off a duck-typed handle, so its return is untyped; the
        # stored title is the string the receipt has to quote.
        stored = str(setter(result.title, user_set=False) or result.title)
        self._publish_name()
        return SlashResult(kind="notice", text=naming.refresh_receipt(result, stored), style="info")

    def _publish_name(self) -> None:
        """Push a changed conversation name onto every surface that shows it.

        THREE calls, and dropping any one of them leaves the name visible in a
        different place from where it is true:

        * ``_refresh_state`` rebuilds the projection. This is the one that was
          missing, and its absence was total rather than transient: the
          projection's ``conversation_name`` has exactly one writer, the
          heartbeat republishes the projection's copy every 15 s, and
          ``_republish`` does not carry the name field at all — so a renamed
          session was re-asserted under its OLD name forever, and an attached
          phone kept the stale header for the life of the session. The runtime's
          own naming worker has always made this call; the slash path did not.
        * ``_notify`` pushes that projection to attached clients.
        * ``_republish`` updates the discovery record, so ``lop sessions`` and
          the picker see the change without waiting for the next heartbeat.

        Extracted from ``_rename_slash`` when the refresh branch became a second
        writer: two copies of this would be two chances for one of them to skip
        a step and leave a session listed under a name it no longer has — which
        is precisely what the missing ``_refresh_state`` was, and fixing it in
        this one seam repairs ``/title <words>`` along with the refresh.
        """
        self._refresh_state()
        self._notify()
        republish = getattr(self._registrant, "_republish", None)
        if callable(republish):
            try:
                republish()
            except Exception:  # noqa: BLE001 — a stale name is not worth a failure
                logger.debug("could not republish the renamed record", exc_info=True)

    def _context_slash(self, session: Any, SlashResult: Any) -> Any:
        """The routed ``/context``: the token breakdown, computed HERE.

        `Session.context_breakdown()` is plain session state, so the numbers
        can only be right on the process that holds the session — which is
        the whole reason the command is routed. Returned as a ``block`` whose
        rows the invoking terminal renders locally, identically to the app's
        own handler (`app.py::_context_slash_result`), so the two surfaces
        cannot drift into two different answers.
        """
        from local_operator.session.frontend_state import (
            context_block_numbers,
            format_context_tokens,
            format_window,
        )

        breakdown = getattr(session, "context_breakdown", None)
        if not callable(breakdown):
            return SlashResult(kind="notice", text="context breakdown unavailable.", style="info")
        try:
            data = cast("dict[str, int]", breakdown())
        except Exception:  # noqa: BLE001 — a breakdown is never worth an error
            logger.debug("context breakdown failed", exc_info=True)
            return SlashResult(kind="notice", text="context breakdown unavailable.", style="info")

        total = int(data.get("total", 0))
        window = max(int(data.get("context_window", 0)), 1)
        pct = total / window * 100

        def estimated(value: int) -> str:
            return f"~{format_context_tokens(int(value))}"

        rows = [
            ("Instructions", estimated(data.get("instructions", 0))),
            ("Tool inventory", estimated(data.get("tool_inventory", 0))),
            ("Tool schemas", estimated(data.get("tool_schemas", 0))),
            ("Environment", estimated(data.get("environment", 0))),
            ("Skills / MCP / goal", estimated(data.get("knowledge_mcp_goal", 0))),
            ("Messages", estimated(data.get("messages", 0))),
            ("Total", f"{estimated(total)} / {format_window(window)} ({pct:.1f}%)"),
        ]
        if data.get("cache_read"):
            rows.append(("Last cache read (exact)", format_context_tokens(int(data["cache_read"]))))
        return SlashResult(
            kind="block",
            data={
                "type": "context",
                "items": rows,
                "title": "Estimated next request",
                "numbers": context_block_numbers(data, total),
            },
        )

    def _project_slash(self, session: Any, arg: str, SlashResult: Any) -> Any:
        """The routed ``/project`` — the same verbs, receipts and refusals as the TUI.

        ``Session.project_registry`` is session state, so the owner answers
        here for callers with no page to paint (a phone's typed `/project`, a
        routed attach). The RECEIPTS come from the one shared runner
        (``slash_commands.run_project_slash_op``) the TUI's ``_cmd_project``
        calls too, so the two front ends cannot print two different answers —
        the rule the slice-1 stand-in already established for the listing.

        ``show`` answers as bounded TEXT here (the fields plus one row per
        linked session); the TUI intercepts ``show`` first and opens its
        full-page view instead, which is a presentation difference, not a
        second answer — both read the same ``build_project_view`` composition.

        Synchronous reads, like every other routed listing: the store caches
        its snapshot and the composition is bounded by the row/link caps.
        """
        from local_operator.paths import config_dir
        from local_operator.slash_commands import (
            project_unavailable_text,
            run_project_slash_op,
        )

        registry = getattr(session, "project_registry", None)
        if registry is None or not hasattr(registry, "list_projects"):
            return SlashResult(kind="notice", text=project_unavailable_text(), style="warning")
        parts = arg.split(maxsplit=1)
        word = parts[0] if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""
        # The registry's OWN config dir: the composition reads the store and
        # the session directories from one root, and on an attach whose config
        # dir differs from this process's, the process-global one would compose
        # a view of the wrong machine's sessions (agent review round 1,
        # finding 11).
        registry_dir = getattr(registry, "config_dir", None) or config_dir()
        text, style = run_project_slash_op(
            word,
            rest,
            registry=registry,
            config_dir=registry_dir,
            session_id=str(getattr(session, "session_id", "") or "") or None,
        )
        return SlashResult(kind="notice", text=text, style=style)

    def _team_slash(self, session: Any, arg: str, SlashResult: Any) -> Any:
        """The routed ``/team``: list, and ATTACH, from the SESSION's registry.

        `Session.team_registry` is session state, so the listing is answered
        here. The ATTACH is answered here too, and that is the whole point:
        attaching stamps the roster and both briefs onto the manager
        (``Session.attach_team``), so it must run where the session state that
        builds the next turn actually lives. A viewer has no such state.

        This used to return ``noop {"type": "team_mutate"}`` for every
        argument-carrying form, on the theory that the invoking terminal would
        host the interaction itself the way bare ``/model`` hosts its picker.
        Nothing ever consumed it: ``_render_authoritative_slash`` returns
        without printing on a ``noop``, so on a viewer — which since 0.46.0 is
        EVERY fresh `lop` — `/team <name> <request>` sent no prompt, wrote no
        transcript row and printed no notice. Total silence, which is what the
        operator reported. (`tests/unit/tui/test_slash_echo.py` measured that
        silence accurately and asserted only that the refusal copy promised no
        false retry, so the behaviour was known and pinned as wording.)

        ``chart`` is deliberately still ``noop``: it opens an org-chart VIEW in
        the invoking terminal, which is local UI the owner cannot paint — the
        same argument bare ``/model`` makes for hosting its own picker. The
        viewer handles that token before it ever routes.

        The turn itself is NOT started here. This returns an ``attached``
        receipt and the viewer submits the request through its ordinary prompt
        path, so the request reaches the model as a real user turn with the
        invoker's own images and paste expansion — the one authority for "what
        did the user actually send" stays in one place.
        """
        registry = getattr(session, "team_registry", None)
        if arg:
            # ``promote`` is a RESERVED first token, exactly as ``class`` is on
            # the ``/agent`` side and for the same reason: a live terminal's
            # line lands HERE, not in the app (`/team` is authoritative-session),
            # so reading the verb as a team name answered "no team named
            # 'promote'" to a user who had just been offered the verb (QA round
            # 1, Q1). The shared grammar lives in ``promote_slash``, below both
            # hosts, so the two cannot word the confirmation differently.
            # ``=promote`` still reaches a team literally named ``promote`` via
            # the escape the attach path applies.
            first, _, rest = arg.partition(" ")
            if first.strip().casefold() == "promote":
                from local_operator.promote_slash import promote_receipt

                return promote_receipt(
                    session,
                    "team",
                    rest.strip(),
                    SlashResult,
                    agents=getattr(session, "agent_registry", None),
                )
            # Routed BEFORE the availability guard below (agent review round 1,
            # NIT-3): the DETACH verb needs the SESSION (``attach_team(None)``)
            # and not the registry, so a session whose registry read is
            # unavailable must still be able to free the slot it is holding.
            # The attach path applies the same guard itself, for the lookup it
            # actually needs.
            return self._team_attach_slash(session, arg, SlashResult)
        if registry is None or not hasattr(registry, "list_teams"):
            return SlashResult(
                kind="notice",
                text="teams are unavailable in this session. Ask the agent to create one.",
                style="warning",
            )
        try:
            teams = list(registry.list_teams())
        except Exception as exc:  # noqa: BLE001 — a listing is never worth an error
            return SlashResult(kind="notice", text=f"could not list teams: {exc}", style="warning")
        if not teams:
            return SlashResult(
                kind="notice", text="no teams yet. Ask the agent to create one.", style="info"
            )
        # ``member_count()``, matching the TUI's own producer (D2). The old
        # `len(members) + 1` assumed the manager is not on the roster -- false
        # for real teams -- and collapsed multi-count slots; the plural was also
        # keyed to a different number than the one displayed. A detached
        # runtime and an in-process one must answer the same question with the
        # same number. The first slot carries the shared bounded display form:
        # the viewer paints that slot verbatim, so both producers must agree
        # byte for byte.
        items = [
            (
                self._team_row_display(team),
                f"Led by {team.manager} · {team.member_count()} "
                f"{'member' if team.member_count() == 1 else 'members'}",
                (team.description or "").strip(),
            )
            for team in teams
        ]
        return SlashResult(kind="block", data={"type": "team_list", "items": items})

    @staticmethod
    def _team_row_display(team: Any) -> str:
        """The ``team_list`` row's first slot: the shared, BOUNDED display form.

        The same rule and cap the local listing paints (D2/N1), so a follower
        and an owner read one team the same way; a reduced double degrades to
        its plain name rather than failing the listing.
        """
        from local_operator.teams import bounded_display_form

        try:
            return bounded_display_form(
                str(getattr(team, "name", "") or ""), str(getattr(team, "label", "") or "")
            )
        except Exception:  # noqa: BLE001 — a listing is never worth an error
            return str(getattr(team, "name", "") or "")

    def _team_attach_slash(self, session: Any, arg: str, SlashResult: Any) -> Any:
        """``/team <name> [<request>]`` on the owner: resolve, then attach.

        The name grammar MUST match ``app.py::_cmd_team`` token for token, or
        the same command means different things depending on which process ran
        it. That includes the single leading ``=`` escape, which exists so a
        team legitimately named ``chart`` is still reachable — ``=`` cannot
        occur in a validated team name, so stripping one can never shadow a
        real team.

        ``chart`` never arrives here (the viewer keeps it local, see
        ``_team_slash``), so this does not re-implement the reserved word.

        A refusal is a NOTICE and an attach is a ``team_attached`` receipt
        carrying the request; the viewer prints the receipt and submits the
        request. The two are distinguishable by kind so a failed lookup can
        never be rendered as a successful attach.
        """
        name, _, request = arg.partition(" ")
        name = name.strip()
        # A leading ``=`` means "literal name, never a verb": captured before
        # the strip so the detach below cannot fire on a team literally named
        # ``clear``/``none``. Without this the TUI and the owner disagreed —
        # `/team =clear` attached locally but detached on an attached session
        # (command-palette round 3, MAJOR).
        escaped = name.startswith("=")
        if escaped:
            name = name[1:]
        request = request.strip()
        # ``clear``/``none`` is the DETACH verb, mirroring ``_cmd_team`` and
        # ``/agent``'s own pair: a team owns this session's agent slot (issue
        # #2014), so detaching it is the ONE way to free that slot again, and a
        # request after the verb is a mistyped attach that falls through to the
        # ordinary name lookup below (which reports the unknown name).
        if not escaped and name.lower() in ("clear", "none") and not request:
            detach = getattr(session, "attach_team", None)
            if not callable(detach):
                # Same shape as the attach guard below: state what this session
                # can do rather than promising a detach it cannot perform. The
                # sentence is the CONTRACT's own (see
                # ``tui/app.py::_team_detach_receipt``), byte-for-byte, so the
                # three refusal surfaces cannot drift (M12 follow-up, #2072).
                return SlashResult(
                    kind="notice",
                    text="this session can list and chart teams, but not run one, "
                    "so there is no team to detach",
                    style="warning",
                )
            # Read BEFORE the call, and off the OBJECT rather than its name
            # (agent review round 2, MINOR-1): `attach_team`'s gate is
            # ``active_team is not None``, so a nameless team in force is a team
            # that was detached, not one that was never there.
            attached_before = getattr(session, "active_team", None) is not None
            try:
                detach(None)
            except Exception as exc:  # noqa: BLE001 — a failed detach is a notice
                return SlashResult(
                    kind="notice", text=f"could not detach the team: {exc}", style="warning"
                )
            self._notify()
            if not attached_before:
                profile = str(getattr(session, "active_agent", "") or "")
                return SlashResult(
                    kind="notice",
                    text=(
                        f"no team is attached; {profile} is still this session's speaker, "
                        "so nothing was detached. Run /agent clear to drop it."
                        if profile
                        else "no team is attached, so nothing was detached."
                    ),
                    style="info",
                    # Same data the follower seam returns (MINOR-1/NIT-1): the
                    # two are documented mirrors, and the TUI's receipt
                    # consumer keys band sync on ``data["type"]``.
                    data={"type": "team_attached", "team": "", "manager": "", "request": ""},
                )
            # Both segments move: the team NAME and the manager NAME the team
            # claimed (see ``Session._release_team_agent_slot``).
            return SlashResult(
                kind="notice",
                text="no team active; this session uses its base instructions.",
                style="info",
                data={"type": "team_attached", "team": "", "manager": "", "request": ""},
            )
        registry = getattr(session, "team_registry", None)
        if registry is None or not hasattr(registry, "get_team_by_name"):
            # The ATTACH half does need the registry, and refusing here keeps
            # the "unavailable" answer to the form that requires it (NIT-3).
            return SlashResult(
                kind="notice",
                text="teams are unavailable in this session. Ask the agent to create one.",
                style="warning",
            )
        try:
            team = registry_team = registry.get_team_by_name(name)
        except Exception as exc:  # noqa: BLE001 — a bad registry read is a notice
            return SlashResult(
                kind="notice", text=f"could not load team {name!r}: {exc}", style="warning"
            )
        if registry_team is None:
            return SlashResult(
                kind="notice",
                text=(
                    f"no team named {name!r}. Run /team to list teams, "
                    "or ask the agent to create one."
                ),
                style="warning",
            )
        attach = getattr(session, "attach_team", None)
        if not callable(attach):
            # An owner that cannot attach must REFUSE rather than let the
            # viewer send the request anyway: a turn that runs with no roster
            # and no briefs while the receipt says "<manager> is coordinating"
            # is a wrong persona answering confidently, which is worse than a
            # refusal because nothing on screen says which one you got.
            return SlashResult(
                kind="notice",
                text="this session can list and chart teams, but not run one. "
                "/team chart <name> shows a roster",
                style="warning",
            )
        # Read BEFORE the attach: it is the team a TEAM SWITCH displaces, and
        # after the claim this session's name is the new one (D5).
        prior_team = str(getattr(session, "active_team_name", "") or "")
        try:
            replaced = attach(team)
        except Exception as exc:  # noqa: BLE001 — a failed attach must not kill the turn
            return SlashResult(
                kind="notice", text=f"could not attach team {team.name!r}: {exc}", style="warning"
            )
        # The band and the discovery record both name the attached team, so the
        # projection has to refresh before the viewer paints its receipt.
        from local_operator.teams import display_form, replaced_profile_clause

        self._notify()
        shown = display_form(team.name, team.label)
        # Issue #2014: attaching a team REPLACES the speaker in the agent slot,
        # and a silent replacement is a state change nobody can account for. The
        # attach reports what it dropped (its return value), so the receipt can
        # — the ONE clause builder the TUI-local and follower seams share, so
        # those three surfaces cannot word it differently. ``prior_team`` names
        # the team that was displaced when this was a TEAM SWITCH, where calling
        # the dropped speaker a "profile" would name something that never
        # existed (design round 1, D5).
        dropped = (
            replaced_profile_clause(str(replaced), team.manager, prior_team=prior_team)
            if replaced
            else ""
        )
        return SlashResult(
            kind="notice",
            text=(
                # The prose uses the shared display form (D4); the addressing
                # instruction and the receipt `data` keep the raw NAME.
                f"team {shown} is ready. {team.manager} leads it. "
                f"Send a request with /team {team.name} <message>."
                if not request
                else f"sending to {shown}. {team.manager} is coordinating."
            )
            + dropped,
            style="info",
            data={
                "type": "team_attached",
                "team": team.name,
                "manager": team.manager,
                "request": request,
            },
        )

    @staticmethod
    def _agent_row_display(name: str, label: str) -> str:
        """The ``agent_list`` row's first slot: the shared, BOUNDED display form.

        The same rule and cap the local listing paints (N1), so a follower and
        an owner read one profile the same way; a reduced double degrades to
        its plain name rather than failing the listing. The slot is painted
        VERBATIM by the viewer, so both producers must agree byte for byte.
        """
        from local_operator.display_labels import bounded_display_form

        try:
            return bounded_display_form(str(name or ""), str(label or ""))
        except Exception:  # noqa: BLE001 — a listing is never worth an error
            return str(name or "")

    async def _agent_slash(self, session: Any, arg: str, SlashResult: Any) -> Any:
        """The routed ``/agent``: list, ATTACH and CLASS all happen HERE.

        THE LISTING IS A BLOCK, NOT A ``noop`` (review round 1, R1-2/U2). It used
        to answer a bare ``/agent`` with ``noop {"type": "agent_list"}`` on the
        argument that only the terminal's frontend resolver draws those rows — but
        a surface with no terminal (the phone) then painted the command it offered
        in its sheet as silence. The rows now come from
        ``agent_profiles.agent_listing_rows``, the ONE enumeration
        ``OperatorApp._agent_profile_rows`` also delegates to, so this is not a
        second assembly of the same list: both hosts send the same rows.

        The mutating forms do NOT stay ``noop``, for the reason spelled out in
        ``_team_slash``: attaching a profile mutates session state (the
        instructions ride the volatile tail) and nothing consumed the
        ``agent_mutate`` receipt, so `/agent <name>` on a viewer was silent.

        ``class`` and ``promote`` are RESERVED first tokens here for the same
        reason they are in ``tui/app.py::_cmd_agent``: ``/agent`` is
        authoritative-session, so a live (attached) terminal's command lands in
        THIS method — the TUI-local branch only runs where nothing routes. The
        two implement one grammar (review/UX round 1, U1: the class switch was
        unreachable live because only the local half existed; QA round 1, Q1
        repeated that history for ``promote``). Both tokens now dispatch to
        package-level code the local half also calls, so no second
        implementation is left to drift.
        """
        # Imported here rather than at module scope, matching every other
        # ``session.errors`` reader on this path (see ``_team_slash``'s
        # neighbours): the error module pulls the runtime types module, and the
        # serving module is imported by that tree's own boot closure.
        from local_operator.session.errors import AgentSlotOwnedByTeam

        if not arg:
            from local_operator.agent_profiles import agent_listing_rows

            rows = agent_listing_rows(getattr(session, "agent_registry", None))
            if not rows:
                # The same sentence the app-hosted path answers, so one empty
                # state cannot be worded two ways depending on which process
                # happens to own the session.
                return SlashResult(
                    kind="notice", text="no agents yet. Ask the agent to create one.", style="info"
                )
            # ``agent_listing_rows`` carries ``(name, label, facts, summary)``
            # -- the RAW label, so each surface composes for its own geometry.
            # The viewer paints this block's first slot VERBATIM, so it must
            # arrive already composed through the shared bounded form (the
            # ``team_list`` shape): emitting the raw four-tuple left the viewer
            # slicing a label into the facts slot and dropping the summary.
            items = [
                (self._agent_row_display(name, label), facts, summary)
                for name, label, facts, summary in rows
            ]
            return SlashResult(kind="block", data={"type": "agent_list", "items": items})
        first, _, rest = arg.partition(" ")
        if first.strip().casefold() == "class":
            return await self._agent_class_slash(session, rest.strip(), SlashResult)
        if first.strip().casefold() == "promote":
            # The second reserved token here, and reserved for the same reason as
            # ``class``: this is the method a live terminal's line reaches, so a
            # grammar implemented only beside the app's own handler is
            # unreachable (QA round 1, Q1). ``=promote`` still names a role
            # literally called ``promote`` through the escape below.
            from local_operator.promote_slash import promote_receipt

            return promote_receipt(session, "agent", rest.strip(), SlashResult)
        name, _, request = arg.partition(" ")
        name = name.strip()
        # The ``=`` escape, mirroring ``_team_attach_slash`` and the TUI-local
        # ``_cmd_agent``: the strip removes exactly ONE ``=`` and the remainder
        # is looked up literally, so the escape is the way to reach an agent
        # literally named ``class`` (the first token then no longer matches the
        # reserved word above) AND any name that itself starts with ``=``
        # (addressed by doubling it — ``=`` is not a reserved name character;
        # review round 4, R4-2). The local seam has had this since U1; without
        # it here the routed owner refused ``/agent =class`` while the same
        # command worked locally — the drift class U1 found.
        escaped = name.startswith("=")
        if escaped:
            name = name[1:]
        request = request.strip()
        # ``clear``/``none`` is the DETACH verb, mirroring ``_cmd_agent``: only
        # the bare verb detaches, so ``/agent clear <text>`` stays a (mistyped)
        # attach and reports the unknown name rather than silently detaching.
        if not escaped and name.lower() in ("clear", "none") and not request:
            detach = getattr(session, "clear_agent_profile", None)
            if not callable(detach):
                return SlashResult(kind="notice", text="nothing to detach", style="info")
            try:
                detach()
            except AgentSlotOwnedByTeam as refusal:
                # A team owns the slot (issue #2014): the profile in force comes
                # from the team, so this is the team's refusal and its remedy
                # (``/team clear``), not "nothing to detach".
                return SlashResult(kind="notice", text=str(refusal), style="warning")
            self._notify()
            return SlashResult(
                kind="notice",
                text="no agent active; this session uses its base instructions",
                style="info",
                data={"type": "agent_attached", "agent": "", "request": ""},
            )
        attach = getattr(session, "attach_agent_profile", None)
        if not callable(attach):
            return SlashResult(
                kind="notice", text="this session cannot adopt an agent profile", style="warning"
            )
        try:
            resolved = attach(name)
        except AgentSlotOwnedByTeam as refusal:
            # Issue #2014: a team attached to this session owns the agent slot,
            # so the refusal names the team and the way out rather than
            # reporting a name nobody mistyped. Same sentence as the TUI's
            # local path and as the ``lop exec`` preflight — it is raised from
            # the ONE place the slot moves.
            return SlashResult(kind="notice", text=str(refusal), style="warning")
        except Exception as exc:  # noqa: BLE001 — a failed attach must not kill the turn
            return SlashResult(
                kind="notice", text=f"could not attach agent {name!r}: {exc}", style="warning"
            )
        if not resolved:
            return SlashResult(
                kind="notice",
                text=f"no agent named {name!r}. Run /agent to list agents.",
                style="warning",
            )
        self._notify()
        return SlashResult(
            kind="notice",
            text=f"{resolved} is answering in this session.",
            style="info",
            data={"type": "agent_attached", "agent": resolved, "request": request},
        )

    async def _agent_class_slash(self, session: Any, rest: str, SlashResult: Any) -> Any:
        """``/agent class …`` on the OWNER: the shared grammar, run here.

        This method exists for its LOCATION, not its logic: ``/agent`` is
        authoritative-session, so a live terminal's command lands in this
        process — the one that owns the registry the tag lands in, the session
        whose pending patience rows the cleanup cancels, and the package whose
        cadence the flip reconciles (R36). The grammar and the receipts
        themselves live ONCE, in ``action_class.class_switch_receipt``
        (review/UX round 1, U1: only the TUI-local half existed, so the switch
        was unreachable from the seam every attached terminal actually uses).
        """
        from local_operator.action_class import class_switch_receipt

        return await class_switch_receipt(session, rest, SlashResult)

    async def _mcp_slash(
        self,
        session: Any,
        arg: str,
        SlashResult: Any,
        # ``None`` = "not said", read the same fail-closed way as the delete-scoped
        # gate one call over (round 2, R2-1): a browser cannot be opened in front of
        # a caller we cannot place. Before this it read ``locality != "remote"``,
        # which made an un-forwarded locality permissive.
        locality: str | None = None,
    ) -> Any:
        """The routed ``/mcp``: status from the session's own manager.

        The bare listing is kept LOCAL by the viewer's dispatch (it reads the
        identical rows from its mcp facade), so what reaches here is either
        the empty case or a subcommand.

        A grant (``login``/``logout``/``reauth``) RUNS HERE when the invoking
        client is on this machine, which today it always is: the control
        socket binds ``127.0.0.1`` only. This used to be refused outright with
        "run it from a terminal on that machine", which was self-contradictory
        on a detached session — the terminal routes the verb to the owner, the
        owner told the user to type it in a terminal, and there was no third
        place to type it. The result was that ``/mcp reauth`` could not be run
        at all once a session had detached, which is precisely when an expired
        credential needs it.

        Locality is now the CLIENT's declared property rather than a guess
        made here (see ``ClientLocality``), so a future relay carrying a
        phone's command still gets the refusal, aimed at the case it describes.
        """
        from local_operator.mcp.grants import (
            GRANT_SUBCOMMANDS as _MCP_GRANT_SUBCOMMANDS,
        )
        from local_operator.session.frontend_state import (
            MCP_SUBCOMMANDS as _MCP_SUBCOMMANDS,
        )

        parts = (arg or "").split()
        sub = parts[0].lower() if parts else ""

        # UNKNOWN VERBS ARE REFUSED BY NAME, and this check comes first. Every
        # unrecognised token used to fall through to the server listing at the
        # bottom, which is a PLAUSIBLE answer to `add` — the user asked about
        # servers and got a table of servers — so a typo, or `add` itself, read
        # as "done, here is the current state" while nothing had happened
        # (round 5, U15). The attached path has always validated this way.
        if sub and sub not in _MCP_SUBCOMMANDS:
            return SlashResult(
                kind="notice",
                text=f"unknown mcp subcommand: {parts[0]} — try "
                f"/mcp {'|'.join(_MCP_SUBCOMMANDS)} <name>",
                style="warning",
            )
        # The same fixed-arity refusals the attached path applies, in the same
        # order, so one typed string is answered identically wherever it is
        # typed. Acting on something other than what the user described is the
        # mistake this whole command guards against.
        if sub == "list" and len(parts) > 1:
            return SlashResult(
                kind="notice",
                text=f"/mcp list takes no arguments — got {' '.join(parts[1:])!r}",
                style="warning",
            )
        if sub in _MCP_GRANT_SUBCOMMANDS:
            # Same fixed-arity refusals the attached path applies, so one typed
            # string is answered identically wherever it is typed.
            if len(parts) < 2:
                return SlashResult(kind="notice", text=f"usage: /mcp {sub} <name>", style="warning")
            if len(parts) > 2:
                return SlashResult(
                    kind="notice",
                    text=f"/mcp {sub} takes one server name — got {' '.join(parts[1:])!r}",
                    style="warning",
                )
            from local_operator.mcp.grants import start_grant

            text, kind = await start_grant(
                session,
                sub,
                parts[1],
                browser_is_reachable=locality == "local",
                notify=self._grant_notice,
                spawn=self._spawn_grant,
            )
            return SlashResult(kind="notice", text=text, style=kind)
        # `add`/`remove` write the GLOBAL mcp.json and reconnect THIS session's
        # manager, so they are genuinely our work — the follower's facade is
        # read-only and its filesystem is not the one this session reads its
        # servers from. Shared with the terminal via `mcp.verbs` rather than
        # reimplemented: the refusals are the substance of these commands.
        if sub in ("add", "remove"):
            from local_operator.mcp.verbs import mcp_add_result, mcp_remove_result

            if sub == "remove":
                if len(parts) < 2:
                    return SlashResult(
                        kind="notice", text=f"usage: /mcp {sub} <name>", style="warning"
                    )
                if len(parts) > 2:
                    return SlashResult(
                        kind="notice",
                        text=f"/mcp {sub} takes one server name — got {' '.join(parts[1:])!r}",
                        style="warning",
                    )
                text, kind = mcp_remove_result(parts[1], self._reconnect_mcp)
            else:
                text, kind = mcp_add_result(parts[1:], self._reconnect_mcp)
            style = "info" if kind == "info" else kind
            return SlashResult(kind="notice", text=text, style=style)
        # What remains is a LISTING (bare, or `list`). The bare form never
        # reaches here — the viewer pulls it back to local because its own
        # facade holds the identical rows — so this answers the explicit
        # `list` and the empty case from the session's own manager.
        #
        # The emptiness test asks the MANAGER for its configured server NAMES
        # (``get_all_server_names``), which is the question the status band's
        # ``tui.app._mcp_status`` asks it. It used to read ``manager.servers``,
        # an attribute no manager has ever had, so the test answered falsy
        # forever and an explicit ``/mcp list`` said "no MCP servers configured."
        # on EVERY session whose slash command routes here — every fresh viewer,
        # and the phone projection, which shares this handler — while the very
        # same session's transcript listed those servers failing to start by
        # name.
        names: list[str] = []
        manager = getattr(session, "mcp_manager", None)
        if manager is not None:
            try:
                names = list(manager.get_all_server_names())
            except Exception:  # noqa: BLE001 — a listing must never raise
                logger.debug("MCP listing: the manager could not name its servers", exc_info=True)
                # A roster we could not READ is not an empty roster either.
                # Saying "none configured" for it is the same lie in a quieter
                # place, so the guard reports itself rather than borrowing the
                # empty state's sentence.
                return SlashResult(
                    kind="notice",
                    text="could not read this session's MCP server list.",
                    style="warning",
                )
        if names:
            # THE ROSTER TRAVELS WITH THE BLOCK (review round 1, R1-1). A terminal
            # draws this block from its own live MCP panel, so the bare
            # ``{"type": "mcp"}`` was enough there — but a surface WITHOUT a panel
            # (the phone) was handed nothing to paint and fell back to "ran /mcp"
            # with the roster it had just read thrown away. ``text`` is the line
            # for those surfaces; the terminal's renderer returns on the block
            # type before reading it, so nothing paints twice.
            listed = ", ".join(sorted(names))
            return SlashResult(
                kind="block",
                text=f"{len(names)} MCP {'server' if len(names) == 1 else 'servers'}: {listed}",
                data={"type": "mcp"},
            )
        # AN EMPTY ROSTER IS THE QUESTION — not an absent manager (QA round 1,
        # Q2). ``discover_and_load_mcp_tools`` does NOT raise for a discovery
        # failure: it catches, logs, and returns the manager alongside a
        # synthetic error entry, which ``session_factory`` keys as ``discovery``
        # (``mcp/__init__.py:145-149``). So the state a user actually reaches
        # has a MANAGER whose roster came back empty and a boot record that says
        # why. Keying this on ``manager is None`` missed exactly that state and
        # answered "no MCP servers configured." there too — the sentence this
        # listing exists to stop saying. The boot record is the only thing that
        # can tell an empty roster from an unread one, and it is what
        # ``tui.app._mcp_status`` reads for the same reason.
        failure = _mcp_boot_discovery_failure(session)
        if failure is not None:
            return SlashResult(kind="notice", text=failure, style="warning")
        # Genuinely empty, and honestly said: either no boot record at all (the
        # wiring has not run yet) or an outcome the wiring records as EMPTY on
        # purpose because the MCP package would not import — a host that never
        # used MCP must not be told MCP is broken.
        return SlashResult(kind="notice", text="no MCP servers configured.", style="info")

    def _grant_notice(self, text: str, kind: str) -> None:
        """Report a settled MCP grant to every front end watching this session.

        The grant's receipt cannot be its ``result`` frame: the exchange waits
        on a human and the invoking client times out after ``ACK_TIMEOUT_S``.
        A ``NoticeEvent`` is the channel that already reaches every attached
        terminal (and the phone projection), so the outcome lands wherever the
        user is looking rather than only in the terminal that happened to type
        the verb — which for a detached session may well be gone by then.
        """
        from local_operator.harness.types import NoticeEvent

        emit = getattr(self._session, "_emit", None)
        if not callable(emit):
            logger.info("MCP grant: %s", text)
            return
        # ``NoticeEvent`` carries the narrower info/warning/error trio; a
        # grant's "success" maps onto ``info`` rather than inventing a kind
        # the event schema does not define.
        event_kind = kind if kind in ("info", "warning", "error") else "info"
        typed_emit = cast("Callable[[Any], Awaitable[Any]]", emit)

        async def _emit_notice() -> None:
            try:
                await typed_emit(NoticeEvent(text=text, kind=event_kind))
            except Exception:  # noqa: BLE001 — a failed notice must not kill the loop
                logger.debug("MCP grant notice failed", exc_info=True)

        # NOT through ``_spawn_grant``: this is called FROM a grant task, and
        # that helper supersedes the running grant — the notice would cancel
        # the very task reporting it. A notice is also a sub-second local
        # emission with no exclusivity to enforce, so it belongs on the
        # ordinary best-effort holder.
        task = self._loop.create_task(_emit_notice())
        self._mcp_reload_tasks.add(task)
        task.add_done_callback(self._mcp_reload_tasks.discard)

    def _spawn_grant(self, coro: Awaitable[None]) -> None:
        """Run a detached grant on this runtime's own loop, one at a time.

        Held in a set because ``create_task`` keeps only a weak reference, so a
        bare task can be collected mid-flight and the exchange would simply
        stop with no receipt. Its OWN set rather than ``_mcp_reload_tasks``
        (review F4): a config reload is sub-second best-effort work, while a
        grant can sit for ten minutes waiting on a person, and ``dispose``
        must be able to cancel the second without waiting on it.

        **Superseding is the point of the single slot** (review F3). Every
        grant binds the same loopback redirect port, so two concurrent
        exchanges race for it and the loser fails with a bind error that
        describes nothing the user did. The TUI has always serialised these
        through an exclusive ``mcp-login`` worker group; the runtime had no
        equivalent, so a detached session could run two at once. Cancelling the
        previous one reproduces that behaviour: its ``_settle`` reports the
        cancellation through ``notify``, so the superseded grant still gets an
        ending rather than vanishing.
        """
        for previous in list(self._mcp_grant_tasks):
            if not previous.done():
                previous.cancel()
        task = self._loop.create_task(cast("Coroutine[Any, Any, None]", coro))
        self._mcp_grant_tasks.add(task)
        task.add_done_callback(self._mcp_grant_tasks.discard)

    def _reconnect_mcp(self) -> None:
        """Re-read the config and reconnect after ``/mcp add|remove`` wrote it.

        Without this the command is true on disk and invisible in the session:
        the manager holds the configs it discovered at boot. Scheduled on this
        runtime's own loop rather than awaited — the reconnect is a network
        round trip and the receipt is already correct without it, which is the
        same best-effort stance the terminal takes.
        """
        manager = getattr(self._session, "mcp_manager", None)
        reload = getattr(manager, "reload", None)
        if not callable(reload):
            return
        # ``getattr`` on a duck-typed manager yields ``object``; the callable
        # check above is the real guard, so name the awaitable shape for the
        # checker (the same cast `app.py` makes at its own reload site).
        typed_reload = cast("Callable[[], Awaitable[Any]]", reload)

        async def _reload() -> None:
            try:
                await typed_reload()
            except Exception:  # noqa: BLE001 — a failed refresh must not fail the command
                logger.debug("MCP reload after a config change failed", exc_info=True)

        # Fire-and-forget on the loop we are already on. Held in a set so the
        # task is not garbage-collected mid-flight.
        task = self._loop.create_task(_reload())
        self._mcp_reload_tasks.add(task)
        task.add_done_callback(self._mcp_reload_tasks.discard)

    async def _model_slash(self, session: Any, arg: str, SlashResult: Any) -> Any:
        """The routed ``/model <provider>/<id>``: a REAL switch on this session.

        Routed through :meth:`set_model` — the same op the phone's and the
        picker's switches already use — so a typed command and a picked row
        cannot diverge. Refusing this while the picker's identical mutation
        succeeded over the same socket was the sharpest edge of R2/U13.

        The persist half is declined for the machine-locality reason: a model
        default belongs to the terminal whose launches it governs, not to a
        runtime that outlives it. (``/approvals default`` no longer shares this
        rule — its persist is honoured since 2026-10-23 because the per-session
        record gives every conversation its own line of defence; a model has no
        such record, so the file here would be the only copy.) ``saved`` is
        NOT declined on those grounds — it only READS that default and switches
        this session, which is this handle's own mutation (QA round 2, Q49).
        """
        target = (arg or "").strip()
        lowered = target.lower()
        if not target:
            # The bare form opens the viewer's own picker; it should never
            # have been routed here, but answering with the current model is
            # more useful than an error.
            return SlashResult(
                kind="notice",
                text=f"model: {getattr(session, 'model_label', '') or 'unknown'}",
                style="info",
            )
        if lowered == "default" or lowered.startswith("default "):
            return SlashResult(
                kind="notice",
                text="/model default persists to the local machine's config — run it "
                "on the terminal whose launches it should govern; /model <p>/<id> "
                "switches the shared session now",
                style="warning",
            )
        if lowered == "saved":
            # ``/model saved`` — adopt the CONFIGURED default (#369). Handled
            # here because this method is what serves a DETACHED runtime's
            # `/model`: `OperatorApp` intercepts `saved` before routing, so a
            # local pane always worked while the phone and any viewer on a
            # runtime-owned session fell through to the `<provider>/<model-id>`
            # usage error — `saved` has no `/` (QA round 2, Q49). That made the
            # keep notice this same change emits (`session.py`, "/model saved
            # adopts it") a dead end on the one surface that prints it from a
            # runtime, and contradicted the `/help` text round 1's U5 added.
            #
            # UNLIKE `/model default`, this is a READ of config, not a write, so
            # the machine-locality reason for declining that persist does not
            # apply: adopting a value is a switch on this session, which is
            # exactly what this handle owns. The read is direct rather than a
            # cached boot value, matching `OperatorApp._cmd_model_saved`, so a
            # default written during this session is what gets adopted.
            try:
                from local_operator.config import ConfigManager
                from local_operator.paths import config_dir

                manager = ConfigManager(config_dir())
                saved_provider = str(manager.get_config_value("hosting", "") or "").strip().lower()
                saved_model = str(manager.get_config_value("model_name", "") or "").strip()
            except Exception as error:  # noqa: BLE001 — reported, never fatal
                return SlashResult(
                    kind="notice",
                    text=f"could not read the saved default: {error}",
                    style="error",
                )
            if not saved_provider or not saved_model:
                # Honest "there is nothing to go back to", in the app's own
                # words so both surfaces answer an empty config identically.
                return SlashResult(
                    kind="notice",
                    text="no boot default saved yet — /model default <provider>/<model-id> "
                    "sets one",
                    style="warning",
                )
            provider, model_id = saved_provider, saved_model
        else:
            provider, sep, model_id = target.partition("/")
            if not sep or not model_id:
                return SlashResult(
                    kind="notice",
                    text="usage: /model <provider>/<model-id> "
                    "(e.g. openrouter/deepseek/deepseek-chat)",
                    style="warning",
                )
        old_label = getattr(session, "model_label", "")
        try:
            await self.set_model(provider.lower(), model_id)
        except Exception as error:  # noqa: BLE001 — an unknown model is a user error
            return SlashResult(kind="notice", text=f"cannot switch model: {error}", style="error")
        return SlashResult(
            kind="notice",
            text=f"model: {old_label} → {getattr(session, 'model_label', '')} (this session)",
            style="info",
        )

    async def _effort_slash(self, session: Any, arg: str, SlashResult: Any) -> Any:
        """Report the reasoning effort, and CHANGE it — the mutation is ours.

        Round 3 declined the mutation on the grounds that it "reaches into the
        model picker's widget state and the machine's saved default". That was
        wrong, and the reviewer was right to overrule it: :meth:`set_effort`
        on this same handle performs exactly this mutation against this same
        session, and `server.py` already routes an op to it. Only the app's
        extra bookkeeping (the picker's row highlight, the saved default) is
        terminal-local, and none of it is required to change the effort.
        """
        spec = getattr(session, "model", None)
        label = getattr(session, "model_label", "") or "this model"
        if spec is None:
            return SlashResult(kind="notice", text="session is still starting…", style="warning")
        rungs = list(getattr(spec, "reasoning_efforts", []) or [])
        current = getattr(spec, "reasoning_effort", None)
        wanted = arg.strip().lower()
        if not wanted:
            if not rungs:
                return SlashResult(
                    kind="notice", text=f"effort is not adjustable on {label}", style="info"
                )
            ladder = ", ".join(f"[{r}]" if r == current else r for r in rungs)
            return SlashResult(kind="notice", text=f"effort on {label}: {ladder}", style="info")
        try:
            detail = await self.set_effort(wanted)
        except Exception as error:  # noqa: BLE001 — a bad rung is a user error
            return SlashResult(kind="notice", text=str(error), style="warning")
        return SlashResult(kind="notice", text=str(detail), style="info")

    def _fast_slash(self, session: Any, arg: str, SlashResult: Any) -> Any:
        """Report or switch fast mode on the runtime's own spec.

        The same rules as the terminal's ``/fast`` (`OperatorApp._cmd_fast`),
        restated here because the detached runtime builds its requests from
        ITS spec: a phone toggling the dial must reach the spec the next
        provider call is built from, and the app's copy of the rule is not
        loaded in a headless process. Bare toggles, ``on``/``off`` name the
        resulting state, ``status`` only reports.

        CONVERSATION-scoped, and now DURABLE within that scope: ``set_model``
        journals the dial beside the model and its level, so a reopen comes back
        on the speed the operator chose instead of silently reverting
        (``damianvtran/local-operator-ui#1266``). It is still NOT a global
        default — nothing here writes config, so a new conversation starts at
        the model's standard speed and premium pricing never becomes the
        machine's resting state. This command only names the resulting state.
        """
        spec = getattr(session, "model", None)
        label = getattr(session, "model_label", "") or "this model"
        if spec is None or not hasattr(session, "set_model"):
            return SlashResult(kind="notice", text="session is still starting…", style="warning")
        if not getattr(spec, "supports_fast_mode", False):
            return SlashResult(
                kind="notice", text=f"fast mode: not available on {label}", style="info"
            )
        current = bool(getattr(spec, "fast_mode", False))
        wanted = (arg or "").strip().lower()

        def status() -> Any:
            text = (
                f"fast mode: on for {label} — faster output at premium pricing"
                if current
                else f"fast mode: off for {label} — /fast turns it on at premium pricing"
            )
            return SlashResult(kind="notice", text=text, style="info")

        if wanted in ("status", "show"):
            return status()
        if wanted in ("on", "yes", "true", "enable", "enabled"):
            target = True
        elif wanted in ("off", "no", "false", "disable", "disabled"):
            target = False
        elif not wanted:
            target = not current
        else:
            return SlashResult(
                kind="notice",
                text=f"fast mode: {wanted!r} is not one of on, off, status — bare /fast toggles",
                style="warning",
            )
        if target == current:
            return status()
        session.set_model(spec.model_copy(update={"fast_mode": target}))
        if target:
            # An explicit re-ask clears the driver's refusal latch (see
            # `FailoverRouteState.fast_refused`); the terminal does the same.
            forget = getattr(getattr(session, "_stream_fn", None), "forget_fast_refusal", None)
            if callable(forget):
                forget()
        self._notify()
        # Same receipt as the terminal's `_fast_receipt` (design D2/D6): no
        # label, because an aggregator label pushes the line past the notice
        # width and orphans the last word.
        text = (
            "fast mode: off → on — faster output at premium pricing"
            if target
            else "fast mode: on → off — standard speed and pricing"
        )
        return SlashResult(kind="notice", text=text, style="info")

    def _language_slash(self, arg: str, SlashResult: Any) -> Any:
        """Report the language, and CHANGE it — the terminal's own funnel.

        One ``settings_io.write_setting`` against the ``language`` registry
        key, the same call ``OperatorApp._cmd_language`` makes, so a phone
        switch and a terminal switch write one value space the same way.
        Applying the swap is the FRONTEND's half: a running TUI re-renders
        from its config watcher (slice C's external-change path announces
        it), which is why this branch writes and receipts but never repaints.

        The receipts keep the terminal's VOICE but not its bytes: the phone
        sheet has no argument picker, so this client enumerates the accepted
        values where the terminal names the space key instead (see the 70-cell
        notice row in ``OperatorApp._cmd_language``). The "already" no-op stays
        word for word.
        """
        from local_operator import settings_io
        from local_operator.i18n.keys import wire_language_receipts as keys
        from local_operator.i18n.messages import render, render_resolved
        from local_operator.i18n.resolve import (
            DEFAULT_LANGUAGE,
            config_value,
            language_native_name,
            language_options,
            normalise_locale,
            resolve_language,
        )

        # The same deferred namespace the terminal's receipts use: the words are
        # rendered here, in-process, in the language the config resolves NOW
        # (this runtime never moves the TUI's active locale), and the phone sheet
        # prints them verbatim (no envelope identity is sent).
        receipt = render_resolved

        wanted = arg.strip()
        resolved = resolve_language()
        options = dict(language_options())
        if not wanted:
            return SlashResult(
                kind="notice",
                # The phone sheet has no argument picker, so this client DOES
                # enumerate the value space; the terminal receipt (which has
                # the space picker) does not, for its 70-cell notice row.
                text=receipt(
                    keys.show_options(
                        tag=resolved,
                        name=language_native_name(resolved),
                        options=", ".join(options),
                    )
                ),
                style="info",
            )
        key = (
            DEFAULT_LANGUAGE
            if wanted.casefold() == DEFAULT_LANGUAGE
            else normalise_locale(wanted) or wanted
        )
        if key not in options:
            # SHIPPED locales only, exactly as the terminal refuses: an
            # unaudited locale keys no catalogue and would render codes.
            return SlashResult(
                kind="notice",
                text=receipt(
                    keys.unknown_options(
                        echo=_quoted_echo_within_cells(wanted), options=", ".join(options)
                    )
                ),
                style="warning",
            )
        stored = config_value()
        current = (normalise_locale(stored) or stored) if stored else DEFAULT_LANGUAGE
        if key == current:
            return SlashResult(
                kind="notice",
                text=receipt(
                    keys.already(key=key, tag=resolved, name=language_native_name(resolved))
                ),
                style="info",
            )
        setting = settings_io.resolve_key("language")
        if setting is None:  # the registry owns the key; guard a broken build
            return SlashResult(
                kind="notice",
                text=receipt(keys.unregistered()),
                style="warning",
            )
        try:
            from local_operator.config import ConfigManager
            from local_operator.paths import config_dir

            settings_io.write_setting(ConfigManager(config_dir()), setting, key)
        except Exception as error:  # noqa: BLE001 — reported to the caller verbatim
            return SlashResult(
                kind="notice",
                text=receipt(keys.save_failed(key=key, error=str(error))),
                style="warning",
            )
        active = resolve_language()
        saved = keys.saved(key=key, tag=active, name=language_native_name(active))
        return SlashResult(
            kind="notice",
            # Rendered at ``active`` EXPLICITLY: this process's catalogue locale is
            # moved by the config watcher AFTER the write, so ``receipt`` here
            # would still speak the language being left. The success receipt is
            # the one sentence that must already be in the new one.
            text=render(saved.code, dict(saved.params), locale=active),
            style="info",
        )

    @staticmethod
    def _adopt_remedy(saved: str, *, may_loosen: bool | None = None) -> str:
        """The command that matches ``config.yml``, and where it has to be typed.

        The same sentence the TUI's report builds (``OperatorApp._adopt_remedy``)
        for the same reason: a remedy printed where it cannot be used is the
        defect (design round 1 D3, UX round 1 U1/U2). This handle does not know
        which connection asked, so it always names the place — which is accurate
        for the window that owns the gate and load-bearing for the one that does
        not.
        """
        from local_operator.harness.approval import transition_authority

        remedy = f"/approvals {saved} adopts it in this session"
        if transition_authority("approvals", saved) == "authority-increasing" and not may_loosen:
            # THE SPAWNER CLAUSE IS GONE (revision 2 §5; agent review round 6 R6-3
            # = design round 6 D1 = UX round 6 U4). It read "typed in the terminal
            # or app window that started this session", which was true under
            # spawner authority and is not any more: §3 gives a pane attached to a
            # runtime another process started, the desktop app for any session, and
            # the phone the same one-presence-gesture loosening. So the report
            # withheld capability that now exists, from the surface whose whole job
            # is to say what is in effect and why.
            return (
                f"/approvals {saved} adopts it with the operator's own consent — authorise it "
                "from this machine (Touch ID) or from a paired phone"
            )
        return remedy

    @staticmethod
    def _uninstalled_anchor_report(live: str, saved: str) -> str | None:
        """The whole report line for a host with no usable anchor, else ``None``.

        THIS REPLACES THE DELETED "retire and reopen the session here" clause, and
        it replaces it with the one thing that clause was standing in for: a
        sentence naming the route that actually works from where the reader is.
        On a host with no usable anchor the two levers the report names cannot run
        yet, so the report has to say so and name the SETUP ACTION that ends the
        state (UX round 6, U1/U2 — the same gap the refusal copy had; the copy
        rule §2.9: a remedy names a product action, never a terminal command).
        """
        from local_operator.operator import operator_authority_unusable

        if not operator_authority_unusable():
            return None
        # U17 (design v2 A2): the remedy names where a person turns approvals on —
        # Settings → Phone access in the desktop app, `/mobile approvals on` in the
        # terminal app — instead of "ask Local Operator to set up operator
        # authority", which sent a non-technical user to a terminal-only verb.
        #
        # THE WHOLE LINE IS ONE KEY (design round 1 on #3950, D2/D3). It used to be
        # a keyed clause appended to the English report, so every other locale got
        # a sentence that switched language halfway. Only this state's line is
        # keyed; its only caller reaches it with the session asking (`live` is
        # "ask"), which is why the effect words are part of the message. ONE key for
        # both mirrors so they cannot drift apart.
        from local_operator.i18n.keys import wire_operator_setup as _ws
        from local_operator.i18n.text import tr

        report = _ws.tui_approvals_report_not_set_up(live=live, saved=saved)
        return tr("wire.operator_setup")(report)

    def _approvals_slash(
        self,
        session: Any,
        arg: str,
        SlashResult: Any,
        *,
        may_loosen: bool | None = None,
        bridge_ack: bool = False,
    ) -> Any:
        """Report or switch the gate the RUNTIME's tools actually consult.

        `self._auto_approve` is the real gate here (see `_install_gates`), so
        unlike the viewer's own widget flag this switch is the one the engine
        honours. Both writes that used to be declined here are now honoured
        deliberately (2026-10-23): the mode is PERSISTED with the conversation
        (``_persist_approval_override``) so a resume reopens in it, and
        ``default <mode>`` writes the machine default through this process's
        settings facade (``_approvals_default_slash``). The machine-locality
        rule those refusals cited protected the file's ownership; the operator
        asking for the change is the owner of both files.
        """
        argument = (arg or "").strip().lower()
        if not self._gates_installed:
            # Publishing an exec owner did not replace its original gate, so
            # mutating this handle's flag would lie about what tools consult.
            # Gate routing is a launch decision, never a side effect of attach.
            #
            # THE SUFFIX NAMES THE REAL SOURCE (2026-09-28 addendum). The
            # original headless gate now reads ``tool_approval_mode``
            # (ConfigManager.tool_approval_decision), so "auto" here has two
            # possible sources and they must be told apart: the flag, which
            # pinned this run against the file, or the file itself, which the
            # gate consulted. Reporting "--yolo is active" for a run with no
            # ``--yolo`` is the M1 false posture in a new costume, so the
            # config-seeded case gets its own sentence.
            if self._auto_approve and self._approval_pinned:
                gate_state = " (--yolo is active)"
            elif self._auto_approve:
                gate_state = " (tool_approval_mode: auto is in effect)"
            else:
                gate_state = " (non-TTY requests deny)"
            return SlashResult(
                kind="notice",
                text=(
                    "exec uses its original headless approval gate"
                    + gate_state
                    + "; launch with --control for supervisor approval controls"
                ),
                style="warning" if argument else "info",
            )
        if argument == "default" or argument.startswith("default "):
            # THE PERSIST HALF IS HONOURED NOW (2026-10-23). It used to answer
            # with the notice this method now writes — "a default belongs to the
            # terminal whose launches it governs" — which was the machine-
            # locality rule and is documented in full on
            # :meth:`_approvals_default_slash`, together with why the operator
            # on a phone or an attached pane is the same owner the desktop is.
            #
            # A LOOSENING DEFAULT NEEDS ``bridge_ack`` WHILE LATCHED (security r7
            # lead on #3796, team-bridge-egress.md: "bridge_ack"). Global auto
            # covers a latched session's cards by design (accepted auto/yolo
            # risk), so an unmarked routed ``default auto`` -- a viewer card
            # parked before the latch still offers ``G``, which sends exactly
            # this -- would turn the next egress call into one nobody is asked
            # about. Same refusal as the session ``auto`` arm below, and it is
            # checked here, before the facade write, so a refusal writes nothing.
            # A typed command (the TUI marks it) or an acked desktop frame passes.
            # Judged by what the form RESOLVES to through the table the TUI owner
            # shares (security r1 S-1 on #3849), so both owner hosts refuse the
            # same set; the bare form also lands in the unknown-word arm below.
            from local_operator.harness.approval import approvals_default_may_loosen

            if approvals_default_may_loosen(argument[len("default") :]) and not bridge_ack:
                refusal = self._bridge_ack_refusal(SlashResult)
                if refusal is not None:
                    return refusal
            return self._approvals_default_slash(argument, SlashResult)
        if not argument:
            live = "auto" if self._auto_approve else "ask"
            effect = (
                _AUTO_MODE_EFFECT
                if self._auto_approve
                else "write and command tools prompt before running"
            )
            # Compared against the FILE, not against a cached default (UX round
            # 1, U1/U2). This is the surface whose job is "what is in effect and
            # why", and a session that kept its own mode against a config edit
            # has to be able to learn that here — otherwise the one place a user
            # asks reports a matched pair while the two genuinely disagree.
            on_disk = self._configured_approval_mode()
            if on_disk is not None and on_disk != live:
                # The remedy is named (UX round 1, U3): this is the surface whose
                # job is "what is in effect and why", and a divergence it
                # discloses without naming the command that resolves it leaves
                # the user to work out the direction themselves. `/approvals
                # {on_disk}` is the one that MATCHES the file, so it is right in
                # both directions — `/approvals auto` for the divergence this
                # change makes common (a live `ask` over a file that says
                # `auto`), and `/approvals ask` for the mirror case.
                # The remedy names WHERE it works. This handle cannot see the
                # connection that asked, so the sentence is written to be true
                # from either side: a tightening word takes effect anywhere, and
                # a loosening word needs the operator (issue #1310; design round 1
                # D3, UX round 1 U1/U2 — the old wording sent a follower pane to
                # `/approvals auto` and the same pane answered with a refusal).
                #
                # THAT LAST CLAUSE READ "only in the terminal or app window that
                # started this session" UNTIL ROUND 7 (QA Q7-2): the report code
                # four lines below had already been rewritten for revision 2, so
                # the comment described spawner authority as current while
                # `_adopt_remedy` named the levers that work. An attached pane, the
                # desktop app and a paired phone all loosen; the spawner gets no
                # prompt of its own and, now, no sentence naming it either.
                remedy = self._adopt_remedy(on_disk, may_loosen=may_loosen)
                if (
                    transition_authority("approvals", on_disk) == "authority-increasing"
                    and not may_loosen
                ):
                    # THE ROUTE THAT WORKS IS NAMED HERE TOO (UX round 2, U9): the
                    # refusal copy carries it, but the REPORT is the sentence an
                    # operator reads *before* acting, and a report that only says
                    # "type it in the window that started this session" left them to
                    # discover the real route by being refused first — on the
                    # background-started case where no such window exists at all.
                    #
                    # WHAT IT NAMES CHANGED WITH THE MODEL (revision 2 §5; agent
                    # review round 6 R6-3 = design round 6 D1 = UX round 6 U4): the
                    # clause that stood here was "let this session's runtime retire
                    # and reopen the session here — the window that opens a runtime
                    # owns its gate", which is verbatim the remedy this redesign
                    # deletes, shipped on the one surface a reader consults BEFORE
                    # being refused. Beyond the deleted remedy it withheld the
                    # capability that now exists (a pane attached to another
                    # process's runtime can loosen), so a reader with a working lever
                    # was told to retire a runtime instead of using it.
                    keyed = (
                        None
                        if self._auto_approve
                        else self._uninstalled_anchor_report(live, on_disk)
                    )
                    if keyed is not None:
                        return SlashResult(kind="notice", text=keyed, style="info")
                return SlashResult(
                    kind="notice",
                    text=(
                        f"tool approvals: {live} (this session) — {effect}; "
                        f"config.yml says {on_disk} — {remedy}"
                    ),
                    style="warning" if self._auto_approve else "info",
                )
            # The matched pair, worded as the app words it (UX round 2, U10):
            # the app-local report has always ended "new sessions open the same
            # way" here and the runtime's stopped one clause short, which is the
            # divergence U5 closed for the receipts. The clause is only added
            # when the FILE was actually read and agrees — with no watcher
            # snapshot (`None`) the runtime has nothing to say about new
            # sessions, and inventing it would be the class of claim this whole
            # change is about.
            matched = f"tool approvals: {live} — {effect}"
            if on_disk == live:
                matched += "; new sessions open the same way"
            # A DISARMED gate the pane's marker cannot show (UX round 2, U6):
            # with this change a routed `/approvals auto` is the only route that
            # loosens a running session, and the routed command cannot move the
            # pane's `_approve_all`, which is the marker's only input — so the
            # operator's persistent indicator stays dark and only this sentence
            # says so. Only for `auto`: a routed tightening leaves the marker
            # correctly dark, and the clause would be noise there.
            if live == "auto":
                matched += _GATE_MARKER_CLAUSE
            return SlashResult(
                kind="notice",
                text=matched,
                style="warning" if self._auto_approve else "info",
            )
        if argument in ("ask", "on", "prompt"):
            wanted_auto = False
        elif argument in ("auto", "off", "yolo"):
            wanted_auto = True
        else:
            return SlashResult(
                kind="notice",
                text=f"unknown approval mode {argument!r} — use ask or auto",
                style="warning",
            )
        latched = self._session_bridge_latched()
        if wanted_auto and latched and not bridge_ack:
            # Version skew, closed in core (team-bridge-egress.md: "bridge_ack"): desktop "Set
            # auto" and
            # the ``/approvals`` picker send the same owner command, so an older
            # build's card escape would re-loosen a latched session in one
            # press. Only a frame carrying ``bridge_ack`` (sent by a build that
            # rendered the latched sentence, from the picker) or a typed command
            # the TUI marks may make a post-latch session grant. Same receipt
            # shape as the unattributed-loosening refusal.
            if self._auto_approve:
                # ALREADY AUTO IS NOT A LOOSENING (design r1 D2 on #4080). A
                # session already in auto -- its own choice or the machine
                # default -- loses nothing to this request, so refusing it told
                # the operator "auto is still off" while every tool ran without
                # asking. Answer with the truthful report instead, and write
                # nothing: recording a session override here would pin a
                # machine-default auto onto this conversation, a change the
                # unacknowledged frame may not make. ask->auto still refuses.
                return self._already_auto_receipt(session, SlashResult, may_loosen)
            refusal = self._bridge_ack_refusal(SlashResult, latched=latched)
            if refusal is not None:
                return refusal
        self._auto_approve = wanted_auto
        # A human typed the mode in this session, so the FILE no longer moves
        # this gate in either direction (see :meth:`_on_config_change`). The MODE
        # is recorded, not merely the fact of a choice (review round 2, R6) —
        # and since 2026-10-23 it is recorded with the CONVERSATION too, so the
        # choice survives a resume instead of living in this handle's memory.
        self._explicit_approvals_mode = "auto" if wanted_auto else "ask"
        saved_failure = self._persist_approval_override("auto" if wanted_auto else "ask")
        self._notify()
        # "(this session)" on the LIVE half, matching the app's own receipt word
        # for word (UX round 1, U5): the two hosts answer the same gesture, and
        # two sentences for it read as two different facts, one of which is
        # always the wrong half — this half governs THIS session, whatever
        # config.yml says about the next one. The app's ASK receipt said "will
        # prompt again" until round 2 and this one said "prompt before running"
        # — one noun apart, which made the "word for word" above untrue for that
        # direction (agent review round 2, nit); the app now uses this phrase,
        # the one the reports use for the same state.
        return SlashResult(
            kind="notice",
            text=(
                f"tool approvals: auto — {_AUTO_MODE_EFFECT} (this session)" + _GATE_MARKER_CLAUSE
                if wanted_auto
                else "tool approvals: ask — write and command tools prompt before running "
                "(this session)"
            )
            # The NOT-SAVED clause is the honest half of the new persist: the
            # live switch above already happened, so a failed write must say
            # exactly that rather than reporting a receipt the resume will not
            # keep (the error CLASS, never a stack — this is a sentence).
            + (saved_failure or ""),
            style="warning" if wanted_auto else "info",
            # MACHINE-READABLE OUTCOME, because a receipt's first four words are
            # not a status code. The attached card used to infer success from
            # ``text.startswith("tool approvals: auto")`` — and the FAILURE
            # receipt for a default write starts with those same words, so a
            # failed loosening was acknowledged as saved on the one surface the
            # user was reading (agent review, 2026-10-23). ``ok`` is whether the
            # command took effect; ``approval_saved_for_resume`` is whether the
            # conversation record was written, which a session-scope switch can
            # fail independently of the live mode.
            data={
                "approval_mode": "auto" if wanted_auto else "ask",
                "approval_provenance": "session",
                "ok": True,
                "approval_saved_for_resume": saved_failure is None,
                "approval_reason": _approval_failure_class(saved_failure),
            },
        )

    def _persist_approval_override(
        self,
        mode: str | None,
        *,
        had_record: bool = True,
    ) -> str | None:
        """Record (or clear) this conversation's choice; return a failure clause.

        ``mode`` is ``"ask"``, ``"auto"`` or ``None`` — ``None`` writes the
        explicit "no choice" document, which is how ``/approvals default`` makes
        the ISSUING conversation follow the new global: leaving this
        conversation's own record in place would make the receipt's "this
        conversation follows it" false for the one surface the user is looking
        at.

        ``had_record`` distinguishes "the stored choice could not be released"
        from "there was nothing stored": a read-only config dir fails the
        no-choice write too, and telling the reader their saved choice could not
        be cleared when none existed is a false alarm (agent review round 1,
        n1).

        ``None`` is also returned for there being nothing to disclose: either
        the record was written, or this handle has no session directory at all
        (a test double, an embed with no transcript). The second case is NOT a
        failure and must not read like one — a conversation that does not exist
        cannot be resumed, so "not saved for resume" would alarm the user about
        a durability they were never offered.

        A real write failure is returned as a sentence fragment because the
        caller's receipt is the only place this can be said; the mode IS in
        force for this session either way, and the failure is deliberately not
        raised: refusing the switch would leave the live gate disagreeing with
        the answer just given. The error CLASS and not its message or a stack —
        this text lands in a chat transcript.
        """
        directory = self._session_directory()
        if directory is None:
            return None
        try:
            _write_approval_override(directory, mode)
        except Exception as error:  # noqa: BLE001 — surfaced in the receipt, never fatal
            logger.warning(
                "could not save %s beside the transcript",
                _APPROVAL_OVERRIDE_FILENAME,
                exc_info=True,
            )
            if mode is None:
                if not had_record:
                    return None
                return (
                    " — this conversation follows it now, but its saved choice could not be "
                    f"cleared ({error.__class__.__name__})"
                )
            return (
                " — applied for this session but NOT saved for resume "
                f"({error.__class__.__name__})"
            )
        return None

    def _already_auto_receipt(self, session: Any, SlashResult: Any, may_loosen: bool | None) -> Any:
        """The receipt for an unacknowledged ``auto`` while auto is in effect.

        Reuses the bare ``/approvals`` report verbatim, so no new copy exists
        to translate and the sentence names the mode's real provenance (this
        session vs config.yml) instead of claiming a session switch. ``data``
        carries the same ``ok``/``approval_mode`` keys every approvals receipt
        sends, because the card keys on them, never on the sentence.
        """
        report = self._approvals_slash(session, "", SlashResult, may_loosen=may_loosen)
        return report.model_copy(
            update={"data": {**report.data, "approval_mode": "auto", "ok": True}}
        )

    def _bridge_ack_refusal(self, SlashResult: Any, *, latched: bool | None = None) -> Any:
        """The receipt refusing an unacknowledged loosening while latched, or ``None``.

        One receipt for both loosening spellings (session ``auto`` and
        ``default auto``) so a client keys on one ``approval_reason`` and the
        copy stays the kind-selected ``ack_refused`` text. Writes nothing.
        ``latched`` lets a caller that already read the latch reuse it; absent,
        it is read here (fail-closed).
        """
        if latched is None:
            latched = self._session_bridge_latched()
        if not latched:
            return None
        from local_operator.harness.bridge_egress import ack_refused_notice

        return SlashResult(
            kind="notice",
            text=ack_refused_notice(self._session),
            style="warning",
            data={
                "approval_mode": "auto" if self._auto_approve else "ask",
                "ok": False,
                "approval_reason": "bridge_latched",
            },
        )

    def _approvals_default_slash(self, argument: str, SlashResult: Any) -> Any:
        """Persist the machine-wide default from this control connection.

        WHY THE REFUSAL IS GONE (2026-10-23). This used to answer that "a
        default belongs to the terminal that launches sessions, not to a
        runtime that outlives it". That is true of the FILE and false about the
        OPERATOR: the person on the phone, or attached to a background runtime,
        is the same owner the desktop writes this key for, and refusing made the
        one surface they were looking at the only one that could not honour
        their choice. It is an operator-authorised control-plane transition —
        the seam in ``harness/approval.py`` classifies ``default auto|off|yolo``
        as authority-INCREASING, so it only reaches here with that authority.

        The write goes through ``settings_io.write_setting`` in THIS process on
        purpose: this process owns the gate (``gate_is_here=True``), so the
        facade's ``source="local"`` attribution is what lets the change loosen
        it, and its watcher delivers the value to every handle that inherits
        the same config. The flag is therefore NOT set directly when a watcher
        is subscribed — a direct write would move sessions that must not move
        (the ones with their own recorded choice) and would race the delivery
        that does it correctly. The one fallback covers a host with no watcher
        at all, and says so in its receipt instead of claiming a propagation
        nothing performed.
        """
        word = argument[len("default") :].strip()
        # Bare `/approvals default` is REFUSED here, unlike the app's own command.
        # The app reads it as "keep the mode I am in", which is fine where that
        # mode is a local flag the same process holds. Over the control plane the
        # resulting write can be a loosening of the MACHINE default (current mode
        # auto), and ``transition_authority`` cannot classify a frame whose effect
        # depends on server state — it reads a bare ``default`` as ordinary. Rather
        # than let an unclassifiable frame reach a loosening sink, the mode is
        # named; the seam stays exact and the receipt teaches the two spellings.
        from local_operator.harness.approval import approvals_default_target

        target = approvals_default_target(word, current_auto=None)
        if target is not None:
            mode = "auto" if target else "ask"
        else:
            return SlashResult(
                kind="notice",
                text=(
                    f"unknown approval default {word!r} — use /approvals default ask "
                    "or /approvals default auto"
                ),
                style="warning",
            )
        from local_operator import settings_io
        from local_operator.config import ConfigManager
        from local_operator.paths import config_dir

        setting = settings_io.resolve_key("tool_approval_mode")
        if setting is None:  # pragma: no cover — the registry is static
            return SlashResult(
                kind="notice",
                text="tool approvals: unchanged — this build has no tool_approval_mode setting",
                style="warning",
            )
        # THE ISSUING CONVERSATION ADOPTS THE NEW GLOBAL (design round,
        # 2026-10-23). `/approvals default <mode>` has always been described as
        # "this session and every new one", so leaving this conversation's own
        # record in place would make the receipt false on the one surface the
        # user is looking at — the popup's "Set auto for all sessions" would
        # claim success while this conversation kept asking. Other
        # conversations' records are NOT touched: a global preference is a
        # default, not a forced rewrite, and revoking someone else's choice is
        # the consent expansion the fork rule also refuses.
        #
        # The override is cleared BEFORE the facade write because the watcher
        # delivery happens INSIDE that call, and `_on_config_change` would
        # otherwise take the explicit-choice branch and (correctly) refuse to
        # move a gate this handle is about to stop claiming. The previous state
        # is restored if the write fails, so a failed command leaves the
        # conversation exactly as it was.
        previous_override = self._explicit_approvals_mode
        previous_auto = self._auto_approve
        self._explicit_approvals_mode = None
        try:
            manager = ConfigManager(config_dir())
            settings_io.write_setting(manager, setting, mode)
        except Exception as error:  # noqa: BLE001 — the receipt must carry the truth
            logger.warning("could not persist tool_approval_mode", exc_info=True)
            self._explicit_approvals_mode = previous_override
            self._auto_approve = previous_auto
            live = "auto" if self._auto_approve else "ask"
            return SlashResult(
                kind="notice",
                text=(
                    f"tool approvals: {mode} — NOT saved ({error.__class__.__name__}); this "
                    f"session keeps {live} and no other session was told"
                ),
                style="warning",
                # NOT a save. The live gate was restored above, so this reads as
                # a failure on the invoker's card rather than as the saved
                # acknowledgement its text prefix would otherwise match.
                data={
                    "approval_mode": live,
                    "approval_provenance": (
                        "session" if previous_override is not None else "global"
                    ),
                    "ok": False,
                    "approval_saved_for_resume": False,
                    "approval_reason": error.__class__.__name__,
                },
            )
        # The file now holds this value; the projection's global half follows
        # even if this conversation keeps (or loses) its own record below.
        self._default_approvals_mode = mode
        self._implicit_local_approval_id = None  # An authorised, explicitly saved mode now applies.
        cleared = self._persist_approval_override(None, had_record=previous_override is not None)
        direct = False
        if self._auto_approve != (mode == "auto"):
            # The delivery inside ``write_setting`` is SYNCHRONOUS, so a gate
            # that still disagrees means one of exactly two things: this host
            # subscribes to no watcher, or the file already held this value and
            # there was no change to announce. Either way the conversation has
            # to follow the command it just issued, so apply it here — after
            # the delivery, never instead of one that would have run.
            direct = True
            self._auto_approve = mode == "auto"
            self._notify()
        if self._unsubscribe_config_watch is None:
            scope = (
                "this conversation follows it (applied here; this host follows no config watcher)"
            )
        elif direct:
            scope = (
                "this conversation follows it (applied directly; the file already held "
                "this value)"
            )
        else:
            scope = "this conversation now follows it"
        return SlashResult(
            kind="notice",
            text=(
                f"tool approvals: {mode} — saved to {manager.config_file} "
                f"(tool_approval_mode); {scope}; other conversations with their own "
                "choice keep it" + (cleared or "")
            ),
            style="warning" if mode == "auto" else "info",
            # See the session switch above for why this is data rather than a
            # sentence the invoker parses. ``cleared`` failing with the default
            # saved is the one partial success here: the file moved, but this
            # conversation's old record still outranks it on resume.
            data={
                "approval_mode": mode,
                "approval_provenance": "global",
                "ok": True,
                "approval_saved_for_resume": cleared is None,
                "approval_reason": _approval_failure_class(cleared),
            },
        )

    def _configured_approval_mode(self) -> str | None:
        """``tool_approval_mode`` as the WATCHER last read it, or ``None``.

        Read off ``existing_watcher().values`` — the last-good snapshot — and
        never from a fresh ``ConfigManager``. Constructing one here would give
        a report path the power to MOVE A MALFORMED FILE ASIDE (the module
        docstring of ``config_watch`` explains why), so asking "what does the
        file say?" could rewrite the user's config as a side effect. With no
        saved key (or no watcher) fall back to this owner's scoped boot default
        rather than inventing a saved value.
        """
        try:
            from local_operator.config_watch import existing_watcher
            from local_operator.paths import config_dir

            watcher = existing_watcher(config_dir())
            if watcher is None:
                return None
            mode = str(watcher.values.get("tool_approval_mode", "")).strip().lower()
            return mode if mode in ("ask", "auto") else None
        except Exception:  # noqa: BLE001 — a report must never take down the session
            logger.debug("tool_approval_mode could not be read for the report", exc_info=True)
            return None

    def _compact_slash(self, session: Any, SlashResult: Any) -> Any:
        """Kick the real pass; the ACCEPT receipt is the answer.

        A long conversation compacts for minutes, which cannot be awaited
        inside a request/response op without the socket reporting failure for
        work that is actually running. The settled outcome reaches every
        terminal through the canonical compaction events instead — the same
        vocabulary a local trigger produces.
        """
        compact = cast(
            "Callable[[], Coroutine[Any, Any, Any]] | None", getattr(session, "compact_now", None)
        )
        if not callable(compact):
            return SlashResult(
                kind="notice",
                text="no session yet — there is no context to compact",
                style="warning",
            )

        async def _run_and_report() -> None:
            """Await the pass so a REFUSAL is not lost.

            A pass that runs narrates itself through the canonical
            `compaction_start`/`compaction_end` events, so this reports only
            what those events never emit: a refusal, and a crash. That is
            exactly the split `app.py::_compact_worker` documents — and it
            matters more here, because the optimistic "compacting context…"
            receipt has already been sent. Without this the user is told a
            pass started and nothing ever contradicts it, which is the one
            outcome that produces no events to render (round 5, U17).
            """
            try:
                outcome = await compact()
            except Exception as exc:  # noqa: BLE001 — a failed pass must not kill the runtime
                logger.debug("manual compaction failed", exc_info=True)
                await self._record_compaction_refusal(f"compaction failed: {exc}")
                return
            if not getattr(outcome, "ran", True):
                # The session's own `detail` is the good copy ("nothing to
                # compact: the whole conversation is ~18 tokens…"); it just
                # never left the runtime before.
                detail = getattr(outcome, "detail", "") or "compaction did not run"
                await self._record_compaction_refusal(str(detail))

        task = self._loop.create_task(_run_and_report())
        # Same retention discipline as the gate tasks above: an un-retained
        # task can be collected mid-flight and the pass would vanish silently.
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return SlashResult(kind="notice", text="compacting context…", style="info")

    async def _record_compaction_refusal(self, detail: str) -> None:
        """Append the row that CORRECTS the optimistic receipt.

        Same shape as the gate-timeout row and for the same reason: a MESSAGE
        entry carrying a `CustomMessage`, so it reaches the model AND every
        viewer that replays the history — a detached session may have no
        terminal attached at the moment the refusal lands, and the user who
        comes back later is the one who most needs to know the pass never ran.
        """
        transcript = getattr(self._session, "transcript", None)
        append = getattr(transcript, "append_message", None)
        if not callable(append):
            return
        try:
            from local_operator.compaction.marker import COMPACTION_REFUSED_TYPE
            from local_operator.harness.types import CustomMessage

            result = append(
                CustomMessage(
                    custom_type=COMPACTION_REFUSED_TYPE,
                    attribution="system",
                    details={"detail": detail},
                )
            )
            if inspect.isawaitable(result):
                await result
            self._notify()
        except Exception:  # noqa: BLE001 — the refusal still stands
            logger.debug("could not record the compaction refusal", exc_info=True)

    @_on_session_loop
    async def job_trajectory(self, job_id: str, offset: int, limit: int) -> dict[str, Any]:
        """One page of a child job's retained event window.

        Serves the viewer's on-demand fetch: attach snapshots ship no
        trajectories (they overflow the socket's line limit), so a follower
        that opens a subagent page asks for the rows here instead.

        ``total`` is the CURRENT retained length and ``base_seq`` the identity
        stamp of the first retained row (``TRAJECTORY_SEQ_KEY``). Both are
        needed because the window ROTATES: ``AsyncJob.trajectory`` evicts from
        the front past ``TRAJECTORY_CAP``, so an offset the caller computed one
        page ago may now name a different event. The viewer compares
        ``base_seq`` across pages and restarts the fetch when the floor moved,
        which is the same eviction problem ``job_trajectory_replacements``
        solves for the delta stream.
        """
        comms = getattr(self._session, "_subagent_comms", None)
        node = comms.node(job_id) if comms is not None else None
        lookup = getattr(comms, "job", None)
        job = lookup(job_id) if callable(lookup) else None
        if job is None:
            job = self._session.jobs.get(job_id)
        rows = list(getattr(job, "trajectory", None) or []) if job is not None else []
        details: dict[str, Any] = {}
        store = getattr(self._session, "_frontend_state_store", None)
        if (
            offset == 0
            and comms is not None
            and node is not None
            and node.session_id
            and node.session_dir is not None
            and not getattr(node, "live", False)
        ):
            from local_operator.tools.builtin import TODO_STORE, restore_todos

            if node.session_id not in TODO_STORE:
                # A cold owner's roster must not read every child transcript.
                # Hydrate only this selected plan, off-loop, then join the newest
                # canonical snapshot. A live update or resumed identity wins.
                phases = await asyncio.to_thread(_read_child_todo_snapshot, node.session_dir)
                current_node = comms.node(job_id)
                if (
                    phases is not None
                    and current_node is not None
                    and current_node.job_id == node.job_id
                    and current_node.session_id == node.session_id
                ):
                    restore_todos(node.session_id, phases)
        if offset == 0 and store is not None:
            from local_operator.session.frontend_state import job_todos_wire_value

            # Publish the flush before capturing its sequence, with no await in
            # between. A delayed reply can then be joined safely with newer live
            # todo replacements on the follower. Only the first page pays for it.
            store.refresh_jobs(self._session)
            state = store.state
            canonical_id = node.job_id if node is not None else str(getattr(job, "id", job_id))
            row = next((row for row in state.jobs if row.id == canonical_id), None)
            if row is not None:
                details = {
                    "detail_job_id": canonical_id,
                    "detail_session_id": row.session_id,
                    "detail_epoch": state.epoch,
                    "detail_sequence": state.sequence,
                    "todos": job_todos_wire_value(row.todos),
                }
        total = len(rows)
        page = rows[offset : offset + limit]
        first = rows[0] if rows else None
        base_seq = first.get(TRAJECTORY_SEQ_KEY) if isinstance(first, dict) else None
        return {
            "job_id": job_id,
            "rows": page,
            "offset": offset,
            "total": total,
            "base_seq": base_seq if isinstance(base_seq, int) else None,
            # A job swept from the ledger is distinguishable from one with no
            # events yet: the page renders "no longer on the ledger" for the
            # first and "no activity" for the second.
            "known": job is not None or node is not None,
            **details,
        }

    @_on_session_loop
    async def job_cancel(self, job_id: str, by: str = "") -> str:
        """``job_cancel``: cancel ONE background job by id — the rail's only mechanism.

        Lands on :meth:`AsyncJobManager.cancel`, the engine call the ``jobs``
        tool's ``op='cancel'`` already makes (contract §4.1): a phone or a
        delegated surface requests the same stop the agent could, and the
        runner's own cancellation semantics are what the settle then states —
        for a media walk, ``best_effort_cancel`` and its receipt token. This
        op never paints an outcome of its own.

        An unknown id is a refusal in words (the dispatcher renders it as the
        error frame); a job that already settled is the neutral reading the
        tool itself returns — the caller wanted it stopped and it is stopped.
        Optional capability, getattr-probed by the dispatch — no
        ``PROTOCOL_VERSION`` move.

        TASK ROWS ARE ATTRIBUTED (docs/SUBAGENT_COMPOSER.md §3.4; it closes the
        omission review round 1 R1-2 recorded here). A ``task`` row — a
        subagent — is stopped through ``SubagentComms.cancel(by=…)``, the same
        seam the ``jobs`` tool and the hub's stop use, so ``ended_by`` /
        ``cancel_reason`` and the durable ``subagent-stop-<job>.v1.json``
        receipt name the composer that pressed Stop (``by`` is the
        dispatcher's ``operator-<surface>``). The engine call is unchanged —
        ``comms.cancel`` lands on the same ``AsyncJobManager.cancel`` — and
        every other row type (bash, eval, video) keeps the bare manager call,
        because it has no comms record to stamp. The desktop's
        ``POST …/jobs/{id}/cancel`` reaches the same stamp through
        :meth:`_jobs_slash`.
        """
        self._check_loop_thread()
        job: Any = self._session.jobs.get(job_id)
        comms: Any = getattr(self._session, "_subagent_comms", None)
        if job is None and comms is not None:
            # A resumed child's pre-resume id is an alias, not a ledger key.
            lookup = getattr(comms, "job", None)
            job = lookup(job_id) if callable(lookup) else None
        if job is None:
            raise ValueError(f"unknown job {job_id}")
        # THE CONDITION THE DOCSTRING SET has arrived (docs/SUBAGENT_COMPOSER.md
        # §3.3): a task row's stop now rides this op from a composer, so it goes
        # through ``comms.cancel`` — the shared helper that stamps ``ended_by``/
        # ``cancel_reason`` and stages the durable stop receipt — with the
        # connection's surface as the actor. Non-task rows keep the bare engine
        # call exactly as before.
        if getattr(job, "type", "") == "task" and comms is not None:
            cancel = getattr(comms, "cancel", None)
            if callable(cancel):
                receipt = await cast(Callable[..., Awaitable[Any]], cancel)(
                    job_id, by=by or "operator", reason="stopped from a composer"
                )
                if getattr(receipt, "outcome", "") == "cancelled":
                    return f"cancelled job {job_id} ({job.label})"
                why = getattr(receipt, "error", "") or receipt.outcome
                return f"job {job_id} was not cancelled ({why})"
        cancelled = await self._session.jobs.cancel(job_id)
        if not cancelled:
            return f"job {job_id} was not cancelled (status: {job.status})"
        return f"cancelled job {job_id} ({job.label})"

    # -- operator -> child composer ops (docs/SUBAGENT_COMPOSER.md §3.3) ---------

    def _comms_for_child_ops(self) -> Any:
        from local_operator.session.errors import ChildInputRefused

        comms = getattr(self._session, "_subagent_comms", None)
        if comms is None or not callable(getattr(comms, "operator_input", None)):
            # No registry at all (a session that never delegated) — every id is
            # unknown rather than an AttributeError mid-op.
            raise ChildInputRefused("unknown_job", job_id="")
        return comms

    @_on_session_loop
    async def child_input(
        self,
        job_id: str,
        text: str,
        command_id: str | None = None,
        images: list[dict[str, str]] | None = None,
        audio: list[dict[str, str]] | None = None,
        files: list[dict[str, Any]] | None = None,
        input_mode: str | None = None,
        input_path: str | None = None,
        delivery: str | None = None,
        resume: bool = False,
        model: str | None = None,
        input_surface: str | None = None,
        owner_typed: bool = True,
        mesh_origin: Mapping[str, Any] | None = None,
        inline_ui: bool = False,
    ) -> dict[str, Any]:
        """``child_input``: an operator's composer message to ONE subagent.

        Decodes attachments through :mod:`harness.child_input` (the parent's
        own helpers) and hands the row to ``SubagentComms.operator_input``,
        which owns the envelope, the marker, the journal and the parent notice.
        ``input_surface``/``owner_typed``/``mesh_origin`` are the connection's
        facts, probed in by ``_dispatch`` exactly as for ``prompt``; the bridge
        taint stamped on the row comes from THIS connection's authority (§8),
        never from the parent session's latch.
        """
        self._check_loop_thread()
        comms = self._comms_for_child_ops()
        command_id = command_id or str(uuid.uuid4())
        # REPLAY DEDUPE, the parent ``prompt`` path's semantics (``_prompt_commands``):
        # a second delivery of the same ``(job_id, command_id)`` awaits and
        # answers the ORIGINAL admission — never a second row on the child. The
        # relay re-sends a frame whose ack it lost; without this the child read
        # the operator twice (mobile review round 1, X1). Keyed per job because
        # a client may reuse a draft id against a different child. A refusal is
        # NOT remembered: the retry of a refused send must be re-judged (the
        # child may have attached since), exactly as a failed prompt admission
        # leaves no entry behind.
        key = (job_id, command_id)
        pending = self._child_input_acks.get(key)
        if pending is not None:
            return dict(await asyncio.shield(pending))
        admission: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._child_input_acks[key] = admission
        while len(self._child_input_acks) > _CHILD_INPUT_ACKS_KEPT:
            self._child_input_acks.popitem(last=False)
        try:
            outcome = await self._admit_child_input(
                comms,
                job_id,
                text,
                command_id,
                images=images,
                audio=audio,
                files=files,
                input_mode=input_mode,
                input_path=input_path,
                delivery=delivery,
                resume=resume,
                model=model,
                input_surface=input_surface,
                owner_typed=owner_typed,
                mesh_origin=mesh_origin,
            )
        except BaseException as exc:
            self._child_input_acks.pop(key, None)
            if not admission.done():
                admission.set_exception(exc)
                # A replay that is already awaiting sees the exception; nobody
                # else ever reads it, so keep the loop's "never retrieved" log quiet.
                admission.exception()
            raise
        admission.set_result(dict(outcome))
        return outcome

    async def _admit_child_input(
        self,
        comms: Any,
        job_id: str,
        text: str,
        command_id: str,
        *,
        images: list[dict[str, str]] | None,
        audio: list[dict[str, str]] | None,
        files: list[dict[str, Any]] | None,
        input_mode: str | None,
        input_path: str | None,
        delivery: str | None,
        resume: bool,
        model: str | None,
        input_surface: str | None,
        owner_typed: bool,
        mesh_origin: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """The one admission behind :meth:`child_input`'s dedupe gate."""
        from local_operator.harness.child_input import (
            build_child_message,
            child_model_of,
        )

        message = await build_child_message(
            text=text,
            command_id=command_id,
            images=images,
            audio=audio,
            files=files,
            input_mode=input_mode,
            input_path=input_path,
            model=child_model_of(comms, job_id),
        )
        if mesh_origin:
            # The receiver-minted stamp rides the row's payload exactly as a
            # remote ``prompt``'s does (``session._stamp_mesh_origin``).
            from local_operator.network.origin import MESH_ORIGIN_PAYLOAD_KEY

            payload = dict(message.provider_payload or {})
            payload[MESH_ORIGIN_PAYLOAD_KEY] = dict(mesh_origin)
            message.provider_payload = payload
        return await comms.operator_input(
            job_id,
            message,
            delivery=delivery,
            resume=resume,
            model=model,
            surface=_operator_surface(input_surface, owner_typed),
            # BRIDGE TAINT COMES FROM THE SENDING CONNECTION, NOT THE PARENT
            # (§8). No connection authority carries Team Bridge content — a
            # composer is a human typing on a desk, phone or mesh peer — so the
            # row is clean even when the PARENT session is latched. The hub's
            # ``_to_child_message`` keeps stamping from the parent because
            # there the writer IS the (possibly latched) parent model.
            bridge_tainted=False,
        )

    @_on_session_loop
    async def child_set_model(
        self,
        job_id: str,
        provider: str | None = None,
        model_id: str | None = None,
        effort: str | None = None,
    ) -> dict[str, Any]:
        """``child_set_model``: ``/model`` or ``/effort`` on a child, as the operator.

        Bypasses ``subagents.model_choice`` (that gate is the delegating
        MODEL's, §3.4) and refuses with ``model_refused`` when the resolver
        does. A settled child answers ``child_not_live``: pick the model on the
        resume instead (``child_input.model``).
        """
        self._check_loop_thread()
        return await self._comms_for_child_ops().operator_set_model(
            job_id, provider=provider, model_id=model_id, effort=effort
        )

    @_on_session_loop
    async def child_recall(self, job_id: str, command_id: str) -> str:
        """``child_recall``: Esc on a queued operator steer to a child."""
        self._check_loop_thread()
        comms = self._comms_for_child_ops()
        if not comms.recall_steer(job_id, command_id):
            raise ValueError("that steering message is no longer queued")
        return "steering recalled"

    @_on_session_loop
    async def child_pause(self, job_id: str, reason: str = "", by: str = "") -> dict[str, Any]:
        """``child_pause``: the composer's Stop on a live child — resumable."""
        self._check_loop_thread()
        return await self._comms_for_child_ops().operator_pause(job_id, reason=reason, by=by)

    @_on_session_loop
    async def child_status(self, job_id: str) -> dict[str, Any]:
        """``child_status``: the composer's on-demand model/effort/liveness snapshot."""
        self._check_loop_thread()
        return self._comms_for_child_ops().child_status(job_id)

    @_on_session_loop
    async def refresh(self) -> None:
        self._refresh_state()
        self._refresh_todos()
        # Command boundary: safe to reconcile from the session flag (no
        # terminal event is mid-flight here, unlike the per-event path).
        self._reconcile_streaming()

    # -- internals ----------------------------------------------------------------

    def _settle_auto_uploads(self) -> None:
        """Retire all now-Auto uploads before projecting to any viewer.

        Only the gate owner can do this. Reserve the same request id that a
        reply or stop would consume; a settled denial must never turn into a
        send. A bridge-latched *pending* card still requires a person, so
        withdraw it without sending, rather than leave an Auto question up.
        """
        from local_operator.harness.bridge_egress import (
            requires_person,
            session_grant_covers,
        )

        # A parent and its children share this queue. A stop/answer can also
        # have reserved an id whose gate hasn't reached its finally yet: drop
        # that stale card with the batch, but never replace its decision.
        cards = self._fold.pop_pending_matching(
            lambda card: card.kind == "approval" and card.title == MUSIC_UPLOAD_GATE
        )
        for card in cards:
            future = self._pending_futures.pop(card.request_id, None)
            if future is None or future.done():
                continue
            allowed = (
                not self._gates_closed_for_exit
                and not requires_person(
                    card.title, bridge_latched=card.bridge_latched or self._session_bridge_latched()
                )
                and session_grant_covers(self._approval_grant(), title=card.title)
            )
            self._loop.call_soon_threadsafe(_resolve_gate_future, future, allowed)
        if cards:
            # A legacy mirrored ask isn't a blocking wait, even when fronted.
            remaining = self._projection.pending if self._projection.pending_count else None
            self._announce_settled(remaining)

    def _notify(self) -> None:
        if self._auto_approve and self._projection.pending_count:
            self._settle_auto_uploads()
        self._publish_busy()
        # Published HERE rather than beside each push/pop: `_notify` already
        # follows every gate mutation, so one seam keeps the phone's fold and
        # the full TUI's `pending_gate` in step and a future gate cannot
        # forget to publish one of the two (round 3, U8).
        self._publish_pending_gate()
        if self._cloud_requests is not None:
            self._cloud_requests.publish()
        if self._on_projection is not None:
            self._on_projection()

    def _publish_busy_soon(self) -> None:
        """``_publish_busy`` on the next loop iteration; see ``__init__``."""
        try:
            self._loop.call_soon(self._publish_busy)
        except RuntimeError:
            # Loop closed under a disposing session: nothing left to publish.
            return

    def _publish_turn_admission(self) -> Awaitable[None] | None:
        """Publish busy and hand back WHEN it is on disk, for the fenced admission.

        ``_publish_busy`` only requests the write, and the pipeline may release
        its shared restart fence only once the busy record is durable: a relay
        restart that takes the fence next re-reads the registry to decide.
        """
        self._publish_busy()
        settled = getattr(self._registrant, "record_settled", None)
        pending = settled() if callable(settled) else None
        if not isinstance(pending, concurrent.futures.Future):
            return None  # a reduced registrant, or a runtime with no record to write
        return asyncio.wrap_future(pending)

    def _publish_busy(self) -> None:
        """Keep the record's ``busy`` bit in step with the session.

        `RuntimeServer.set_busy` existed with NO CALLER (round 1, U2), so the
        picker's running marker was inert: a runtime grinding through a long
        turn with no terminal open — the exact thing this release exists to
        make possible — was indistinguishable from an idle one.

        Driven from `_notify` rather than from a new observer because this
        already runs on every session event, on the session's own loop, and it
        is where the projection's own liveness is refreshed. `set_busy`
        de-duplicates, so the republish costs one comparison per event and a
        staged write only on an actual transition.

        The authority is :meth:`is_conversationally_active`, NOT ``is_busy()``.
        The record's ``busy`` field is read by exactly one kind of consumer —
        surfaces that render "this session is working" (the sidebar's spinner,
        the picker's marker, `lop sessions`) — and residency is a different
        question that no surface asks. Publishing ``is_busy()`` here meant a
        session holding a background job wore a spinner forever; see
        :meth:`is_conversationally_active` for the measurement.

        This deliberately DOES let the marker and the residency decision
        disagree, which the previous note here forbade. That coupling was the
        defect: a runtime may quite correctly be un-exitable while its
        conversation is finished, and the record has a separate field for each
        fact a reader needs.
        """
        server = self._registrant
        setter = getattr(server, "set_busy", None)
        if not callable(setter):
            return
        try:
            setter(self.is_conversationally_active())
        except Exception:  # noqa: BLE001 — a stale marker is not worth a turn
            logger.debug("could not publish the busy state", exc_info=True)
        self._publish_subagents()
        for name, value in (("set_waiting", self.waiting_on()), ("set_jobs", self.job_counts())):
            publish = getattr(server, name, None)
            if callable(publish):
                try:
                    publish(value)
                except Exception:  # noqa: BLE001 — presence must not fail a turn
                    logger.debug("could not publish the job presence", exc_info=True)

    def _publish_session_started(self) -> None:
        """Flip the record's ``started`` bit once a real turn has run.

        Called from ``Session._run_turn_pipeline`` at the top of every turn;
        the registrant's ``set_record_started`` de-duplicates so only the
        first call publishes. A peer message spooled into an unstarted
        session's mailbox never reaches this — it only becomes ``started``
        when its owner actually runs a turn.
        """
        server = self._registrant
        setter = getattr(server, "set_record_started", None)
        if not callable(setter):
            return
        try:
            setter(True)
        except Exception:  # noqa: BLE001 — a stale flag is not worth a turn
            logger.debug("could not publish the started state", exc_info=True)

    def waiting_on(self) -> int:
        """Read the foreground wait snapshot, never infer it from busy."""
        return getattr(self._session, "_waiting_on", 0)

    def job_counts(self) -> int | None:
        """Count only background tools: task rows already belong to the roster."""
        try:
            return sum(
                row.status == "running" and row.type != "task" for row in self._session.jobs.list()
            )
        except Exception:  # noqa: BLE001 — unknown is not a measured zero
            return None

    def subagent_counts(self) -> tuple[int | None, int | None]:
        """``(running, queued)`` subagent trajectories, or ``(None, None)``.

        Deliberately NOT folded into :meth:`is_conversationally_active`, which
        drops subagents on purpose (a session whose children are working is not
        itself mid-reply). This is the orthogonal fact ``/info`` needs to answer
        "how many agent trajectories are running across this machine", and it is
        published on the record because a subagent graph is in-process state no
        other session can observe.

        The roster is ONE linear read: ``SubagentComms.status_counts()`` counts
        every nested descendant in a single pass over the shared registry, so
        counting is a filter over that histogram and must never have a
        recursive walk added on top — that would double count every node below
        depth 0. (The count used to be a filter over the ``nodes()`` LIST, which
        read as "one flat read" and was not: ``nodes()`` -> ``node()`` ->
        ``_describe()`` -> ``_live_twin()`` walked every record once per record,
        so this publisher was quadratic in the roster and ran on the event loop
        once per root event. See ``RosterPass``.) The statuses counted as
        running mirror the ones ``info.collect`` uses, so the record and this
        session's own tree cannot disagree.

        ``(None, None)`` on an unreadable roster rather than ``(0, 0)``: an
        unanswerable probe is not a measurement of zero, and the reader's
        lower-bound caveat depends on being able to tell the two apart.
        """
        session = self._session
        try:
            comms = getattr(session, "subagent_comms", None)
            if comms is None:
                return (None, None)
            counts = comms.status_counts()
        except Exception:  # noqa: BLE001 — an unhealthy session still publishes
            logger.debug("could not read the subagent roster", exc_info=True)
            return (None, None)
        running = sum(counts.get(status, 0) for status in RUNNING_SUBAGENT_STATUSES)
        queued = counts.get("queued", 0)
        return (running, queued)

    def _publish_subagents(self) -> None:
        """Keep the record's subagent counts in step with the roster.

        Driven from ``_publish_busy`` — i.e. from ``_notify`` — because a
        subagent launching or settling IS a session event, so the transition
        publish is sub-second under any real workload while the 15 s heartbeat
        floor bounds a missed publish. ``set_subagents`` de-duplicates, so a
        publish that changes nothing costs one comparison per side.

        The walk behind the counts is linear, and saying so is the point: it
        was quadratic, and the earlier claim here ("one dict walk plus two
        comparisons per event") was what stopped anyone looking. See
        :meth:`subagent_counts` and ``SubagentComms.RosterPass``.
        """
        server = self._registrant
        setter = getattr(server, "set_subagents", None)
        if not callable(setter):
            return
        try:
            running, queued = self.subagent_counts()
            setter(running, queued)
        except Exception:  # noqa: BLE001 — a stale count is not worth a turn
            logger.debug("could not publish the subagent counts", exc_info=True)

    # -- turn-supplement control ops (lane C1b; memo §2.7) --------------------------------
    # The runtime socket owns another thread even for daemon/exec. Lazy reads
    # and controls must hop before touching the runner or journal; an on-loop
    # test cannot detect an omitted hop, so real threaded RPC pins all five.

    @_on_session_loop
    async def supplement_cancel(self, anchor: str, job: str) -> str:
        """Cancel a running generator job. Idempotent; a settled job answers neutrally.

        Every one of these four ops is getattr-probed by the dispatch, like ``cancel``: a
        handle from before this feature answers the unknown-op error rather than a silent
        no-op, and the probe is why no protocol version moved.
        """
        self._check_loop_thread()
        return await self._supplements.cancel_job(anchor, job)

    @_on_session_loop
    async def supplement_steer(self, anchor: str, job: str, text: str) -> str:
        """Cut the in-flight attempt and start version + 1 with the user's instruction."""
        self._check_loop_thread()
        return await self._supplements.steer_job(anchor, job, text)

    @_on_session_loop
    async def supplement_restart(self, anchor: str, job: str) -> str:
        """Version + 1 with the previous instruction (or none): the Retry affordance."""
        self._check_loop_thread()
        return await self._supplements.restart_job(anchor, job)

    @_on_session_loop
    async def supplement_dismiss(self, anchor: str) -> str:
        """Hide the row for good and count it as a spam signal (memo §2.7, §5.2)."""
        self._check_loop_thread()
        return await self._supplements.dismiss(anchor)

    @_on_session_loop
    async def supplements_for(self, anchors: list[str]) -> dict[str, dict[str, Any]]:
        """``{anchor: newest row}`` for the given anchors (memo §2.7's lazy read op).

        Implemented here because the capability that gates every live supplement event is
        advertised only by a handle that HONOURS this op (``server.py``: "advertising what
        the handle cannot honour is worse than omitting it"). A surface calls it when an
        answer row mounts; rows it did not ask about are not returned.

        Cost: one journal read per call, filtered to the requested anchors. That is the
        documented price of the lazy-load rule (§2.11) and it is paid only by a viewer that
        negotiated ``supplements-v1``; a byte-scan fast path is a follow-up (memo P9's
        measurement is for the relay route, which is lane C2's).
        """
        self._check_loop_thread()
        wanted = {str(anchor) for anchor in anchors or [] if str(anchor)}
        if not wanted:
            return {}
        rows: list[dict[str, Any]] = []
        try:
            transcript = self._session.transcript
            # supplement_v1 is a keep-set type (prefix rows projected).
            for entry in projection_entries(transcript):
                if entry.type != "custom":
                    continue
                payload = entry.payload if isinstance(entry.payload, dict) else {}
                if payload.get("custom_type") != SUPPLEMENT_CUSTOM_TYPE:
                    continue
                details = payload.get("details")
                if isinstance(details, dict) and str(details.get("anchor", "")) in wanted:
                    rows.append(details)
        except Exception:  # noqa: BLE001 -- a read that fails returns nothing, never raises
            logger.debug("supplements_for could not read the journal", exc_info=True)
            return {}
        return {anchor: dict(row) for anchor, row in newest_per_anchor(rows).items()}

    def _check_loop_thread(self) -> None:
        """Enforce that a body below this line is on the loop owning the session.

        THIS IS NOW A REAL INVARIANT, and it was a lie for as long as
        ``daemon``/``exec`` served in process: a docstring over an empty body
        asserting a hop that did not exist (the only ``run_coroutine_threadsafe``
        in ``server.py`` was ``close()``'s bounded join). An invariant that
        nothing enforces is worse than an absent one — the caller reads the
        claim, believes it, and the mistake ships as a wrong-thread TURN rather
        than as an error.

        Measured, which is why the enforcement matters (``probe_daemon_threaded.py``,
        the naive thread-hosted runtime): a ``prompt`` reached here from the
        runtime's thread and did two things at once — replied with an asyncio
        cross-loop error (``prompt`` created its ``admitted`` future on the
        session's loop and then ``asyncio.ensure_future``d the drain on the
        CALLER's, so the turn ran on the wrong thread) AND mutated the session
        anyway, leaving it un-disposable (the probe had to be killed at 150 s
        with the session's loop parked in ``select()``).

        WHO KEEPS IT TRUE: :func:`_on_session_loop`, which puts every public
        async body on the session's loop before this line runs, and
        ``RuntimeServer._handle_call_on_session_loop`` for the synchronous
        methods the registrant drives — the class docstring enumerates them, and
        that list is the single place they are named. So reaching here off-loop is now the
        EXCEPTION rather than the rule, and it means exactly one thing: the hop
        could not be made — no loop, or a loop already closed. That is not a
        state to run a session-mutating op in, so it is refused.

        A plain ``RuntimeError`` is the refusal, which is what the dispatcher's
        existing error-frame path already renders for a handle refusal — no new
        category, no ``error_code``, no wire change — and the sentence names the
        SITUATION rather than the machinery, because a person reads it. Nothing
        below this line runs.
        """
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop:
            return
        raise RuntimeError("this session cannot accept that op right now")

    def _schedule_ask_refresh(self, delay: float) -> None:
        """Arm one trailing ask re-read ``delay`` from now; coalesced.

        A burst of skipped reads arms a single timer (the flag), mirroring
        ``_schedule_roster_refresh``. When it fires it republishes through
        ``_notify``, whose ``_publish_pending_gate`` re-runs
        ``_refresh_ask_projection`` with the floor elapsed — so the read, the
        mirrored card and the viewer push happen together. If a fresh install
        (``_ask_state_changed``) re-stamps the fold meanwhile, that call skips
        once more and re-arms for the remainder: at most one read per floor.
        """
        if getattr(self, "_ask_refresh_scheduled", False):
            return
        loop = getattr(self, "_loop", None)
        if loop is None:
            # A handle built without ``__init__`` (a test double) has no loop
            # to defer onto; the next ``_notify`` still re-checks.
            return
        self._ask_refresh_scheduled = True
        # WEAKLY, for the same reason as the channel re-check in ``Session``:
        # the loop's timer must not pin a disposed handle (and its session).
        ref = weakref.ref(self)

        def fire() -> None:
            handle = ref()
            if handle is not None:
                handle._flush_ask_refresh()

        try:
            loop.call_later(max(delay, 0.0), fire)
        except RuntimeError:
            # A closing loop: nothing left to publish to.
            self._ask_refresh_scheduled = False

    def _flush_ask_refresh(self) -> None:
        self._ask_refresh_scheduled = False
        if getattr(self, "_disposing", False):
            return
        try:
            self._notify()
        except Exception:  # noqa: BLE001 — a card refresh never fails the loop
            logger.debug("deferred ask refresh failed", exc_info=True)

    def _schedule_roster_refresh(self) -> None:
        """Republish the child roster once per :data:`_ROSTER_REFRESH_COALESCE_S`.

        WHY. ``set_subagent_details`` is one linear pass over a registry capped
        at ``MAX_RECORDS`` (256), and it ran inline for EVERY root event — which,
        on a parent with live lanes, is token rate: every lane's progress, every
        streamed delta of the parent's own turn. Linear is not free at that rate.
        Sampled on a runtime with 12 stepping lanes and a 240-record roster
        (``scripts/bench_send_admission.py --condition roster --sample``), 557 of
        1,846 loop samples (30%) sat in ``set_subagent_details`` after the
        transcript-probe fix, and a prompt waited 0.8 s p50 behind it to be
        admitted. The loop that runs this is the loop that admits the user's
        next message.

        WHY NOTHING IS LOST. The scheduled pass reads the LIVE registry when it
        fires, so it can never publish a roster older than the one an inline
        call would have; it only folds a burst of N events into one pass. The
        repaint it feeds is already coalesced at the same 50 ms by
        ``RuntimeServer._schedule_push``, so a viewer sees roster movement at
        most one push tick later than before. Everything else the handler
        publishes (scalar state, todos, busy, gates) still refreshes inline, and
        the two events whose fold REPLACES a row refresh inline as well (see the
        handler).

        Mirrors ``Session._schedule_frontend_jobs``, the coalescer the full-TUI
        roster has used for the same reason.
        """
        if self._roster_refresh_scheduled:
            return
        self._roster_refresh_scheduled = True
        try:
            self._loop.call_later(_ROSTER_REFRESH_COALESCE_S, self._flush_roster_refresh)
        except RuntimeError:
            # No running loop to defer onto (a closing loop, a synchronous test
            # host): publish now rather than drop the roster.
            self._roster_refresh_scheduled = False
            self._refresh_roster()

    def _flush_roster_refresh(self) -> None:
        self._roster_refresh_scheduled = False
        if self._disposing:
            return
        try:
            self._refresh_roster()
        except Exception:  # noqa: BLE001 — a panel refresh never fails the loop
            logger.debug("deferred roster refresh failed", exc_info=True)
            return
        self._notify()

    def _refresh_roster(self) -> None:
        comms = getattr(self._session, "_subagent_comms", None)
        if comms is not None:
            self._fold.set_subagent_details(comms)

    def _refresh_state(self, *, roster: bool = True) -> None:
        self._fold.set_effective_identity(effective_owner_identity(self._session))
        self._fold.set_state(
            model_label=_effective_label(self._session),
            model_selector=_selector(self._session),
            effort=_current_effort(self._session),
            effort_ladder=_ladder(self._session),
            conversation_name=getattr(self._session, "conversation_name", "") or None,
            # NOTE: ``streaming`` is deliberately NOT set here. This runs after
            # every folded event, and the session clears ``is_streaming`` only
            # in the turn's ``finally`` -- AFTER the AgentEndEvent has been
            # emitted and folded. Reading the still-True flag on that terminal
            # event re-stuck the projection to True with no later event to fix
            # it, pinning the phone to "in progress" forever. The fold's own
            # lifecycle events are authoritative; ``_reconcile_streaming``
            # covers attach and command boundaries.
        )
        # The spend + context glance (phase 1 of the mobile parity program):
        # the canonical store's raw numbers and rungs, spelled by the phone's
        # own port of the TUI ladder. Read through ``read_field`` +
        # ``spend_context_copy`` rather than ``session.frontend_state`` — that
        # property deep-copies the whole state (~30 ms of a 135 ms frame, see
        # ``read_field``) and this runs after every folded event. Freshness
        # holds because ``Session._emit`` runs the store's ``observe_event``
        # BEFORE this handler fan-out.
        store = getattr(self._session, "_frontend_state_store", None)
        if store is not None:
            child_costs, usage = store.spend_context_copy()
            self._fold.set_spend_context(
                cumulative_parent_cost=store.read_field("cumulative_parent_cost"),
                child_costs=child_costs,
                subagent_cost=store.read_field("subagent_cost"),
                subagent_cost_knowledge=store.read_field("subagent_cost_knowledge"),
                cost_knowledge=store.read_field("cost_knowledge"),
                context_tokens=store.read_field("context_tokens"),
                context_window=store.read_field("context_window"),
                context_is_estimate=store.read_field("context_is_estimate"),
                usage=usage,
                spend_channels=store.spend_channels_copy(),
            )
        # Publish the child roster beside the session state, the way the TUI
        # host does (``mobile/tui_handle.py::_refresh_state``). The folded
        # projection's per-child ``session_id`` is the ONLY route to
        # ``/api/sessions/{sid}/agents/{job}/history``: the event path cannot
        # learn a child's session directory (``SubagentStartEvent`` carries no
        # session id, so those rows are born with ``session_id=None``), and the
        # registry in ``SubagentComms`` is the only place that knows it. Both
        # hosts must therefore agree about the same row, or a runtime-hosted
        # session 404s every child transcript while a TUI-hosted one serves it.
        # The cost is the one the TUI already pays per folded event: one linear
        # registry pass, plus a job-row lookup and the outcome/error text caps
        # per node (both listed as unaddressed in the PR). No child transcript
        # ever leaves with it. ``roster=False`` is the per-event path, which
        # defers this half to ``_schedule_roster_refresh``.
        if roster:
            self._refresh_roster()

    def _reconcile_streaming(self) -> None:
        """Seed/align ``streaming`` from the session flag at attach and command
        boundaries, delegating the safety rule to ``ProjectionFold`` (which
        ignores the flag once it has folded a turn-terminal event -- see
        ``ProjectionFold.reconcile_streaming``). NEVER called from the
        per-event handler: the fold's lifecycle events own ``streaming``
        there."""
        self._fold.reconcile_streaming(bool(getattr(self._session, "is_streaming", False)))

    def _retry_naming_after_route_change(self) -> None:
        """Re-fire a pending naming attempt once a fallback is actually serving.

        Isolated naming has no fallback chain, so a quota 429 on the primary
        returns None while the turn is still pinning the rescue route. The
        original opener is stashed; this spends it immediately within the
        remaining attempt budget, cancelling the backoff timer cleanly.
        """
        if self._disposing or self._name_in_flight() or not self._pending_name_text:
            return
        if not self._first_name_still_wanted():
            self._pending_name_text = ""
            self._cancel_name_retry_timer()
            return
        if self._name_attempts >= 1 + len(_NAME_RETRY_DELAYS_S):
            self._pending_name_text = ""
            self._cancel_name_retry_timer()
            return
        text = self._name_opener_text or self._pending_name_text
        self._pending_name_text = ""
        self._cancel_name_retry_timer()
        self._name_attempts += 1
        self._spawn_name_worker(text, heal=False)

    def _refresh_todos(self) -> None:
        try:
            from local_operator.tools.builtin import TODO_STORE

            self._fold.set_todos(list(TODO_STORE.get(self._session.session_id, [])))
        except Exception:  # noqa: BLE001 — todos are a panel, never a failure
            logger.debug("todo refresh failed", exc_info=True)


def _tui_viewer_running(root: Path) -> bool:
    """Whether any live TUI window on this machine can raise a completion.

    RUNG 3'S QUESTION. A running TUI polls the attention store once a second and
    announces every background completion it finds, so the runtime must stay
    silent while one is up or the two compose the same banner.

    The viewer registry is the right authority rather than the session registry:
    it is the machine-wide answer to "which window can put a session on screen",
    it is published once per TUI process (surviving every ``/resume``), and
    ``scan_viewers`` already reaps a dead pid and a stale heartbeat — so a TUI
    that crashed does not keep the runtime silent forever.

    Deliberately keyed on the SURFACE rather than on which session it shows:
    a TUI displaying a different conversation still owns its own background
    announcer (design matrix row 8), and a TUI displaying THIS one is rung 1.

    KNOWN LIMIT, stated rather than hidden: a TUI whose process has
    notifications disabled (``LOCAL_OPERATOR_NO_NOTIFICATIONS`` exported into
    that one process) advertises no such fact, so this reports a running
    announcer that will stay quiet. The window is narrow — the config flag and
    the runtime's own env are shared, so only a per-process export reaches it —
    and the durable unseen mark means nothing is lost, only un-bannered.
    """
    try:
        # The surface name comes from the module that defines the record, not
        # from a literal here: `viewers.py`'s comment promises neither half
        # spells it on its own, and a literal in this probe is what made that
        # promise false (review round 3, N5).
        from local_operator.session.runtime.viewers import TUI_SURFACE, scan_viewers

        return any(record.surface == TUI_SURFACE for record in scan_viewers(root))
    except Exception:  # noqa: BLE001 — a routing read must not block a notify
        logger.debug("could not scan for a running TUI", exc_info=True)
        return False


def _effective_label(session: Any) -> str:
    """``provider/model`` of the model actually serving requests.

    A display that reads ``session.model_label`` during a provider fallback
    names a model that is not answering — the stale composer chip.
    """
    label = str(getattr(session, "effective_model_label", "") or "")
    return label or str(getattr(session, "model_label", "") or "")


def _selector(session: Any) -> str:
    try:
        spec = session.model
        return f"{spec.provider}/{spec.model_id}"
    except Exception:  # noqa: BLE001
        return ""


def _current_effort(session: Any) -> str:
    try:
        spec = getattr(session, "effective_model", None) or session.model
        return spec.reasoning_effort or ""
    except Exception:  # noqa: BLE001
        return ""


def _ladder(session: Any) -> list[str]:
    try:
        return list(session.model.reasoning_efforts)
    except Exception:  # noqa: BLE001
        return []


def _carried_auto_authority(root: Path, session_id: str) -> bool:
    """Whether THIS device may honour a session's carried full-auto authority.

    Two halves, both required, both read at ENGAGE:

    * the STAMP says the session was created or moved here with full-auto
      accepted at the door (``placement.MeshStamp.unattended``);
    * THIS DEVICE's member row for the session's originating device says the
      operator actually granted that device ``unattended`` here.

    The stamp alone would be a session-writable file granting itself authority —
    exactly the substitution the approval-authority design rejects — and the
    grant alone says nothing about this session. Reading at engage is also what
    makes a REVOCATION effective at the next engage: this function is called
    from :func:`spawn_owned_session`, the one funnel every owned runtime goes
    through (the phone child, a desktop spawn, and a relay-engaged runtime on a
    peer all construct here), so the create, move and engage paths cannot drift.

    FAILS CLOSED on every unreadable input: no stamp, no record, no row, a
    removed member — each withholds auto and nothing else.
    """
    from local_operator.session.placement import read_stamp

    try:
        stamp = read_stamp(root, session_id)
    except Exception:  # noqa: BLE001 — unreadable means no carry, never a crash
        return False
    if stamp is None or not stamp.unattended:
        return False
    origin = str(stamp.origin.get("source_device") or "") or stamp.home_device
    if not origin or not stamp.network_id:
        return False
    try:
        from local_operator.network import store as network_store

        record = network_store.load(stamp.network_id, root=root)
    except Exception:  # noqa: BLE001 — an absent/odd record withholds auto
        return False
    member = record.member(origin)
    return bool(member is not None and member.active and member.has("unattended"))


async def spawn_owned_session(
    loop: asyncio.AbstractEventLoop,
    *,
    cwd: str,
    provider: str | None = None,
    model_id: str | None = None,
    birth_effort: str | None = None,
    birth_fast: bool = False,
    resume: str | None = None,
    model_selection_override: bool = True,
    goal_wake_due: int | None = None,
    cloud_owner: bool = False,
) -> ServingSessionHandle:
    """Build a session for the phone with the CLI's composition root.

    ``resume`` names an existing session id to reopen: it flows into
    ``args.resume`` exactly as the CLI's ``--resume`` does, so the factory
    reuses that transcript directory and the session replays its history —
    the phone's "open this past conversation" button.

    ``birth_effort`` is the reasoning level the caller's viewer chose, used in
    place of the configured default when this session is CONSTRUCTED. It rides
    ``args.birth_effort`` rather than ``args.effort`` on purpose: the CLI's
    ``--effort`` is applied by ``exec_session`` AFTER construction and RAISES on
    a level the model cannot express, where a stored birth choice must clamp.
    Two different contracts, so two different names.

    ``birth_fast`` is the same kind of sample one field over (ui#1265): the SPEED
    its viewer chose before the conversation existed, when there is no session to
    hold a dial yet. It rides ``args.birth_fast`` into ``create_session``, which
    clamps it on the route's own ``supports_fast_mode`` -- a pick can outlive the
    catalogue that offered it, and refusing a birth record here would turn a
    stale tier into a conversation that cannot open.
    """
    # These imports MUST stay function-local, and ``create_session`` most of
    # all. Do not "tidy" them to the top of the file.
    #
    # The operative reason TODAY is startup cost: ``session_factory`` is the
    # composition root and pulls the engine, the registry and the provider
    # layer behind it. Hoisting it would put the whole harness on the import
    # graph of anything that merely touches this module, and this package sits
    # on the CLI startup path.
    #
    # The second reason is latent rather than current, and is stated precisely
    # so nobody "disproves" it and hoists the line. There is no cycle at this
    # commit — ``session_factory`` has no module-scope ``local_operator.session.*``
    # imports (they are function-local or TYPE_CHECKING), and nothing under
    # ``local_operator/session/`` imports this package. A cycle becomes REAL the
    # moment either of those changes, which later PRs in this series plan to do
    # (``session.session``/``session_factory`` reaching into the runtime package
    # for engagement and arbitration). Because this module now lives *under*
    # ``session/``, that day it would surface as a partially initialised module
    # at CLI startup rather than as a clean ImportError at the edit — so the
    # function-local form is what keeps that future change cheap.
    from local_operator.agents import AgentRegistry
    from local_operator.config import ConfigManager
    from local_operator.paths import config_dir
    from local_operator.session.runtime.publication import PublicationGate
    from local_operator.session_factory import create_session

    config_directory = config_dir()
    # The lower-level gate is a saved-only fallback. This owner installs its
    # gate before admitting a turn and can then distinguish local from mesh.
    config_manager = ConfigManager(config_dir=config_directory, require_saved_approval=True)
    agent_registry = AgentRegistry(config_dir=config_directory)

    # The publication latch the deferred MCP wiring parks on. Created HERE, on
    # the loop that will also wait on it (this process's one asyncio loop), so
    # the waiting end and the opening end agree without anyone having to check.
    # It travels two ways: into ``create_session`` (where the wiring task waits
    # on it) and onto the handle (where ``RuntimeServer._serve`` finds it via
    # ``_open_mcp_wiring_gate``). The latch itself owns the cross-thread hop, so
    # a runtime that opens it from another thread still wakes the task —
    # see :mod:`local_operator.session.runtime.publication`.
    mcp_publication_gate = PublicationGate()

    # The owner's saved tool-approval default. The TUI reads the SAME key at
    # boot (OperatorApp._load_approvals_default) and adopts ``auto`` as
    # "approve every tier"; a phone-started session must honour it too, or a
    # device set to full-auto still pops an approval card the desktop would
    # not. ``yolo`` stays False so the gate is INSTALLED (a per-session toggle
    # can still switch to asking); the handle short-circuits it when auto.
    # This is only the BOOT value: ``follow_config`` below keeps the gate on
    # the file for the session's life.
    try:
        approval_mode = (
            str(config_manager.get_config_value("tool_approval_mode", "ask")).strip().lower()
        )
    except Exception:  # noqa: BLE001 — a missing/odd config means "ask", never a crash
        logger.debug("could not read tool_approval_mode; defaulting to ask", exc_info=True)
        approval_mode = "ask"
    auto_approve = approval_mode == "auto"
    implicit_local_approval_id = None
    if (
        not auto_approve
        and resume
        and "tool_approval_mode" not in config_manager.get_config().values
        and config_manager.tool_approval_default() == "auto"
        and may_inherit_local_auto(config_directory, resume)
    ):
        auto_approve = True
        implicit_local_approval_id = resume
    # CARRIED AUTO AUTHORITY (remote-onboarding §6 defect 2). A session created
    # or moved here under an accepted ``unattended`` request carries that fact on
    # its ``mesh.json``; applying it is RE-CHECKED here, at engage, against this
    # device's member row — so the carry cannot outrun a revocation and the
    # stamp alone cannot loosen anything (see ``_carried_auto_authority``).
    # ``resume`` is the session this construction adopts; a brand-new session
    # has no stamp yet and stays on the boot value.
    if not auto_approve and resume:
        auto_approve = _carried_auto_authority(config_directory, resume)

    if cloud_owner:
        # Neither a restored machine default nor a mesh stamp is a current
        # Cloud grant. The first dispatch must already be in Ask mode.
        auto_approve = False
        implicit_local_approval_id = None

    args = argparse.Namespace(
        hosting=provider,
        model=model_id,
        agent_name=None,
        agent_id=None,
        yolo=False,
        train=False,
        resume=resume,
        birth_effort=birth_effort,
        birth_fast=birth_fast,
        model_selection_override=model_selection_override,
        goal_wake_due=goal_wake_due,
    )

    # PAY THE COMPOSITION ROOT'S IMPORTS HERE, AND IN A THREAD.
    #
    # ``create_session`` is a coroutine, but its body is one long SYNCHRONOUS
    # stretch: until it first yields, the loop that called it paints nothing,
    # services no frame and handles no keypress. In THIS process that loop is
    # the runtime child's, and the stretch is what the operator waits through
    # between sending a message and the session starting — measured on this tree
    # against a heartbeat probe as a median 165.7 ms of CONTIGUOUS loop stall
    # for ``_prepare`` alone, with that same probe's matched idle floor (2.2 to
    # 15.9 ms) recorded beside it in every arm; with these imports already
    # resident it is 77.3 ms, in 4 of 4 interleaved pairs (raw output under
    # ``.perf/bench/lane11/``). Import drops the GIL for its file I/O and
    # between bytecode switches, so doing it on a worker thread first turns one
    # long stall into interleaved sub-frame ones while this coroutine is parked.
    #
    # HERE rather than in the child's ``main()``, which already fronts a
    # tokenizer warm: ``main()`` runs before ``asyncio.run`` builds the loop, so
    # a warm there would be free of the loop but free of any overlap too — it
    # would move the same serial cost earlier and buy nothing. This is also the
    # one composition root every owned session goes through, so the phone's
    # runtime and the desktop's cannot drift on it.
    #
    # THIS POSITION IS A CONTRACT, NOT A PREFERENCE. ``create_session`` ->
    # ``_prepare`` takes the session lease and writes the claim marker as one
    # synchronous pair (``session_factory``: ``acquire_session_lease`` then
    # ``claim_session``), and the comment that sits between them states the
    # invariant in the factory's own words: that window stays on the loop with
    # no yield inside it, because "putting a yield inside that window is how two
    # cold resumes lose the race the lease exists to arbitrate". The ``await``
    # below is strictly BEFORE ``create_session`` is entered — the lease has not
    # been taken yet — so the acquire -> claim window still contains no yield.
    # Do not move this call inside the factory, and do not move it between
    # those two calls.
    #
    # FAIL-SOFT, LIKE THE WARM ITSELF. ``warm_session_imports`` never raises by
    # contract; the thread hop around it can (a shut-down executor, an
    # interpreter already tearing down), and a warm that fails must cost the
    # warm and nothing else. Swallowing here is what leaves the factory as the
    # ONLY reporter of a session-build failure — an exception escaping this line
    # would replace the factory's own message with a traceback about import
    # machinery, and ``process.amain`` would print that to the spawner instead.
    try:
        from local_operator import session_factory as _session_factory

        warm = _session_factory.warm_session_imports
        if (
            warm is not _session_factory._WARM_SESSION_IMPORTS_IMPL
            or not _session_factory.session_imports_warmed()
        ):
            # Match process.amain's pre-freeze warm when this is the first
            # warm instead. The publication gate below owns the SDK import.
            await asyncio.to_thread(warm, defer_mcp_sdk=True)
    except Exception:  # noqa: BLE001 — a warm-up must never be the failure
        logger.debug("runtime session prewarm skipped", exc_info=True)

    session = await create_session(
        args,
        config_manager,
        agent_registry,
        has_ui=False,
        cwd=cwd,
        # Owned local runtimes (including draft pre-engages whose ``sessions/<id>``
        # directory does not exist yet) are NEVER viewer-side remote attaches:
        # skipping ``remote_row_for`` avoids an uncached mesh peer fan-out while
        # ``handoff_guard_refusal`` and ``acquire_session_lease`` in ``_prepare``
        # remain the local ownership arbiters.
        _force_local_takeover=True,
        # The runtime behind the TUI, desktop and phone: the person's own typed
        # request may save an account profile, and anything else is asked on
        # this runtime's approval card (``Session._authorize_account_profile_write``).
        owner_prompt_consent=True,
        local_plugin_setup_host=True,
        # MCP WIRING RIDES THE RECORD, NOT THE BOOT PATH. Everything this
        # session does before ``RecordPublisher`` runs (``process.amain``:
        # spawn_owned_session -> _drain_inbox_into -> async_init ->
        # ``RuntimeServer.start``) is invisible to the viewer, which is sitting on
        # the status band's `starting…` with nothing to bind to. Eager wiring
        # put MCP discovery, every configured server's connect and the 250 ms
        # startup gate — plus whatever a hanging or 401-answering server costs
        # before the gate defers it — inside that window, for a capability MCP
        # deliberately does not gate the session on (``wire_mcp_into_session``
        # exposes schemas only after an explicit ``read mcp://``). Deferring it
        # means no integration configuration can sit between the user and a
        # bound session.
        #
        # The deferral is the mechanism the TUI already opted into when it
        # built its own in-process Session; after the viewer/runtime split the
        # process whose boot the first frame waits on is THIS one, and it was
        # the only caller left not opting in — which made the deferred branch
        # dead code in production.
        #
        # AND THE DEFERRAL ALONE WAS NOT ENOUGH (measured): dispatching the
        # wiring as a task moved it to the first await the loop reached, which
        # in ``process.amain`` is the inbox drain BEFORE this record exists —
        # so a declared server's SDK import still ran to completion inside the
        # pre-publication window (+2.3 s with one server on a closed port, in
        # 14 of 14 runs). ``mcp_publication_gate`` is that same record, as a
        # latch: the task parks on it and ``RuntimeServer._serve`` sets it the
        # moment the publisher exists. The runtime is the only caller that
        # passes one, because it is the only caller that publishes.
        #
        # Two properties this deliberately keeps. (1) The failure REPORT still
        # reaches the screen: the deferred path fires ``_fire_mcp_sink`` at the
        # gate snapshot and keeps the ``has_ui=False`` stderr prints, so the
        # capture is unchanged — and the record exists by the time the wiring
        # runs, so the frontend-state push that carries ``mcp_startup`` has a
        # viewer to receive it. Before this, a failed mount left the child
        # recording MCP failures that no transport could deliver. (2) The first
        # seconds of a session carry the non-MCP surface plus the deferred-cache
        # catalogue; a late merge arrives through ``manager.on_tools_changed`` ->
        # ``refresh_frontend_state`` exactly as a late ``list_changed`` does
        # today, and a turn started before wiring settles reaches MCP tools
        # through the same deferred-cache path (cached schemas advertised, the
        # deferred execute awaiting the connect future).
        defer_mcp_wiring=True,
        mcp_publication_gate=mcp_publication_gate,
    )
    # NOT pinned: this value came from config, so it must keep following
    # config. ``create_session`` has already started the process watcher for
    # this directory (``attach_config_watch``), so ``process_watcher`` returns
    # the running one; the guard mirrors that seam's "boot must not depend on
    # the watcher" degrade.
    handle = ServingSessionHandle(
        session,
        loop,
        cwd=cwd,
        auto_approve=auto_approve,
        approval_pinned=False,
        implicit_local_approval_id=implicit_local_approval_id,
        # Declared so the §6 registration's store-existence check and the
        # registration itself share the config root this session was built
        # from (MINOR-3).
        config_dir=config_directory,
        # The other end of the latch above. Only a runtime that publishes a
        # record may be handed one, which is why this is passed at the spawn
        # site rather than defaulted: a handle without it leaves the deferred
        # wiring ungated (see ``create_session``).
        mcp_publication_gate=mcp_publication_gate,
        cloud_owner=cloud_owner,
    )
    # Not in the handle constructor: one-shot exec --control shares that
    # transport, but cannot keep driving a loop after its command exits.
    handle._bind_session_control()
    attach_gate_config_watch(handle, config_directory)
    attach_display_config_watch(config_directory)
    attach_language_config_watch(config_directory)
    return handle


def attach_gate_config_watch(handle: ServingSessionHandle, config_directory: Path) -> None:
    """Hang the handle's approval listener on the process watcher, or degrade.

    Shared by the phone/TUI runtime spawn and ``exec --control`` so the two
    cannot drift on how the gate follows config. Degrades to "this gate does
    not follow config" rather than failing the spawn, the same policy as
    ``session_factory.attach_config_watch``.
    """
    try:
        from local_operator.config_watch import process_watcher

        watcher = process_watcher(config_directory)
        watcher.start(asyncio.get_running_loop())
        handle.follow_config(watcher)
    except Exception:  # noqa: BLE001 — the gate keeps its boot value
        logger.warning("config watcher could not be attached to the runtime gate", exc_info=True)


def attach_display_config_watch(config_directory: Path) -> None:
    """Make this process's phone folds follow ``display.*`` writes, or degrade.

    The runtime folds live projections for the phone (design §3.2), and the
    flags those folds read are process-cached (``tui.settings``): without this
    subscription a ``display.*`` edit by another process never reaches a
    running runtime, so e.g. a suppressed ``send`` row kept folding and
    needed a runtime restart (design review round 1 on #1746, D1). Subscribed
    at the same spawn seams as the gate watcher — every ``exec`` run publishes
    a record (``exec_control``), so ALL of them attach, not only the
    supervised ones with gates.

    Idempotent per config directory: the settings cache is process-global, so
    one subscription per directory is all a process needs, however many runs
    and sessions pass through it. Imported/started defensively for the same
    reason as the gate's attach — a fold that cannot follow config is a fold
    built the way every fold was before this seam.
    """
    key = str(config_directory)
    if key in _display_watch_attached:
        return
    try:
        from local_operator.config_watch import process_watcher
        from local_operator.tui.settings import follow_display_settings

        watcher = process_watcher(config_directory)
        watcher.start(asyncio.get_running_loop())
        follow_display_settings(watcher)
        _display_watch_attached.add(key)
    except Exception:  # noqa: BLE001 — the folds keep the boot value
        logger.warning(
            "config watcher could not be attached to the runtime display folds", exc_info=True
        )


def attach_language_config_watch(config_directory: Path) -> None:
    """Keep this process's active locale on the configured ``language``.

    A runtime outlives a language switch (the desktop's Settings, the TUI's
    ``/language``, ``lop config``, all in OTHER processes), and the copy it
    renders for viewers — notices via :func:`_notice_text_for_viewer`, and
    every ``tr``/``envelope()`` call that reads the active locale — must move
    with it rather than stay on the boot language until a restart. The move
    itself is ``i18n.boot.follow_language``, the same one the server's
    settings route and desktop feed make, so the registry copy refreshers run
    here too. Subscribed at the same spawn seams as the display watcher and
    degraded the same way: a runtime that cannot follow keeps its boot locale.
    """
    key = str(config_directory)
    if key in _language_watch_attached:
        return
    unsubscribe = None
    try:
        from local_operator.config_watch import process_watcher
        from local_operator.i18n.boot import follow_language

        def _on_change(change: Any) -> None:
            if "language" not in change.changed_keys:
                return
            raw = change.values.get("language")
            # ``auto``/absent exercises the chain (``LOP_LANG`` -> OS) without a
            # second config read, exactly as the desktop feed passes it.
            follow_language(raw if isinstance(raw, str) else "auto")

        watcher = process_watcher(config_directory)
        # Subscribe BEFORE start: start's synchronous poll may deliver a write
        # since construction. Then reconcile the latest snapshot, since a write
        # since boot may already be the watcher's baseline (no delta to deliver).
        # All three steps run on this loop without yielding, so later ticks use
        # the listener and cannot be overwritten by an older captured snapshot.
        unsubscribe = watcher.subscribe(_on_change)
        watcher.start(asyncio.get_running_loop())
        raw = watcher.values.get("language")
        follow_language(raw if isinstance(raw, str) else "auto")
        _language_watch_attached.add(key)
    except Exception:  # noqa: BLE001 — the runtime keeps its boot locale
        # A failed attachment must not leave a listener behind for the retry.
        # The watcher is shared with other consumers; do not stop it here.
        if unsubscribe is not None:
            unsubscribe()
        logger.warning("config watcher could not be attached to the runtime locale", exc_info=True)
