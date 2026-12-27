"""The TUI's side of the mobile bridge.

:class:`TuiSessionHandle` adapts a running :class:`~local_operator.tui.app.OperatorApp`
to the session runtime's :class:`~local_operator.session.runtime.server.SessionHandle`
contract, so a phone can drive the same session the terminal is showing.

Two rules shape everything here:

- **Textual owns its thread.** Every mutation of app state goes through
  ``app.call_from_thread`` (the registrant's methods run on its own loop);
  reads of plain Python session state are safe directly.
- **The runtime's loop never waits on another thread.** ``call_from_thread``
  ENQUEUES the callback and then blocks until Textual runs it, so calling it
  directly from a coroutine parks the runtime's loop — and with it the accept,
  the welcome, ``ping`` and the heartbeat, all of which that one loop owns —
  for as long as the app is busy. Every hop therefore goes through
  :meth:`TuiSessionHandle._on_app`, which performs the blocking enqueue on a
  worker thread (``asyncio.to_thread``) and awaits the *bound* result
  (:meth:`_on_app` states the measured failure this prevents).
- **The phone is a second front end, not a second session.** Prompts,
  interrupts, model switches and slash commands route through the app's own
  code paths (``_submit_prompt``, ``_interrupt``, ``_run_slash_command`` …)
  so the terminal screen reflects everything the phone did — the user walking
  back to their desk sees the turn they started from the phone, mid-stream.

Ask prompts are answerable from the phone. When the TUI mounts an ``ask``
picker, the app calls :meth:`note_ask_pending`, which projects the first
question as a ``kind="ask"`` :class:`PendingRequest` (mirroring the daemon's
:mod:`owned` ask gate); the phone renders the card and can answer it via the
``ask_answer`` control op. :meth:`ask_answer` resolves the LIVE picker through
its own ``settle`` path on the Textual loop, so the terminal screen comes down
too and exactly one answer wins whichever front end got there first. When the
picker settles by any route, :meth:`note_ask_settled` clears the phone card.

Protocol-v4 full-TUI followers can answer approvals mounted by the host TUI.
The approval is carried as follower-only pending state (never added to daemon
projection frames, preserving the phone path byte-for-byte) and
:meth:`approval_answer` resolves the host's real ``ApprovalPrompt`` on the
Textual loop, so exactly one front end wins.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import secrets
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, cast

from local_operator.asks.surfaces import UNVERIFIED as UNVERIFIED_SURFACE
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
from local_operator.session.runtime.server import (
    AckDetail,
    SessionHandle,
    has_durable_history,
    image_blocks,
    image_blocks_in_thread,
    receives_bridge_meta,
    receives_custom_type,
    receives_message_id,
)
from local_operator.session.runtime.types import RUNNING_SUBAGENT_STATUSES

if TYPE_CHECKING:
    from local_operator.profile_actions import ProfileActionReply
    from local_operator.tui.app import OperatorApp

logger = logging.getLogger(__name__)

#: How long ONE hop into the Textual loop may take before its caller stops
#: waiting: the blocking enqueue in :meth:`TuiSessionHandle._on_app` plus the
#: callback's own awaited result, as a single budget rather than one per leg.
#:
#: Ten seconds, chosen against the CLIENT's patience rather than by taste:
#: ``attach_client.ACK_TIMEOUT_S`` is 15 s, so a hop that has not answered by
#: ten has to fail as an error the caller can report, not keep the caller's own
#: socket parked until the client gives up first. It is deliberately NOT a
#: bound on the app-loop work the callback performs once it starts — that is
#: the app's own business and the runtime's loop is free by then (see
#: :meth:`_on_app`) — only on how long a caller waits for the answer.
_APP_HOP_TIMEOUT_S = 10.0

#: The delivery dict for a reduced ``Session`` that answered a plain receipt.
#: Such a session commits its row before it acks (the pre-field contract), so
#: the honest reading is "committed" rather than an absent state the sender
#: would have to interpret. Mirrors ``serving._peer_delivery_absent``.
_ABSENT_PEER_DELIVERY: dict[str, Any] = {
    "message_id": "",
    "committed": True,
    "queued": False,
    "duplicate": False,
}


async def _await_future(future: asyncio.Future[Any]) -> Any:
    """Await an owner-loop future from the registrant's bridge coroutine."""
    return await future


#: Marks "the caller passed no ``budget``", so the INTERACTIVE budget is read from
#: :data:`_APP_HOP_TIMEOUT_S` at CALL time rather than captured in the signature.
#: The constant is the single knob — callers and tests patch it, and round 1's
#: budget test did exactly that — and a default evaluated at import time would
#: quietly ignore every later change to it.
_BUDGET_FROM_CONSTANT: Any = object()


def _app_hop_timeout_note(budget: float = _APP_HOP_TIMEOUT_S) -> str:
    """The sentence a hop that ran out of its budget reports.

    Names the budget and the two things a reader needs to act on it (the app is
    busy, the budget is the client's patience divided by one and a half) rather
    than a bare ``TimeoutError``, because this message is what reaches a
    follower's terminal through an error frame.

    THE PARAMETER IS NOT USED BY THE EXPIRY PATHS TODAY, and the sentence is
    therefore ALWAYS the interactive budget's. Every raise site goes through
    ``_on_app``'s local ``expired()``, which passes nothing, so a caller that
    runs its own shorter budget (the tests do, and they say so) still reports
    "within 10s". The parameter is kept because it is the knob a caller would
    pass through once a non-interactive budget exists; until then, reading this
    sentence as a report of the CALLER's deadline is wrong (review round 3,
    MINOR 2 / UX U1 / QA Q2).
    """
    return (
        f"the terminal did not answer within {budget:.0f}s "
        "(the app is busy with a turn; retry when it settles)"
    )


# Decode wire images via the shared mobile-contract helper (registrant.py);
# kept as module aliases so existing call sites stay short. The helper BOUNDS
# each image, which is CPU-bound, so async callers take the ``_async`` form and
# the one sync caller (``_decode_attachments``, reached from a Textual callback)
# keeps the direct call — see its docstring for why that stall is bounded.
_image_blocks = image_blocks
_image_blocks_async = image_blocks_in_thread


def _decode_attachments(images: list[dict[str, str]] | None) -> dict[int, Any]:
    """Rebuild the composer's index→attachment map from wire image blocks.

    Shared by ``slash_images`` and the routed-slash path so both hand the
    dispatch the same ``{1: Attachment, …}`` shape the composer would have
    produced had the images been attached locally.

    Synchronous even though the bound it now performs is CPU-bound, because it
    runs inside a Textual callback that cannot await. The stall is bounded by
    the control socket's 1 MB line cap (``_MAX_LINE_BYTES``): a payload that
    large decodes to at most a few images of a few hundred KB, ~50-100 ms of
    work, not the ~315 ms a 20 MP paste would cost.
    """
    from local_operator.tui.widgets.editor import Attachment

    return {
        index: Attachment(image=image, marker=f"[Image #{index}]")
        for index, image in enumerate(_image_blocks(images), start=1)
    }


class TuiSessionHandle(SessionHandle):
    # Both prompt and steer use the serving owner's reference-aware decoder.
    # RuntimeServer gates advertisement on the actual handle, not its kind.
    supports_image_refs: bool = True

    def __init__(self, app: "OperatorApp") -> None:
        self._app = app
        session = app._session
        if session is None:
            raise RuntimeError("TUI session has not finished starting")
        # Same wiring ``ServingSessionHandle.__init__`` performs: the session
        # flips the discovery record's ``started`` bit at the top of every
        # real turn (``Session._run_turn_pipeline``), and the handle owns the
        # publish. Without it a TUI-owned ``kind="tui"`` record would stay
        # ``started=False`` for its whole life — permanently invisible to
        # broadcasts and quietly mailbox-dialled on exact sends even after
        # hundreds of turns. Guarded with ``hasattr`` so reduced hosts (test
        # doubles standing in for a Session) keep constructing; the ignore
        # matches the house pattern for duck-typed hooks
        # (``RuntimeServer``'s ``handle._registrant`` assignment) — the
        # protocol deliberately does not declare per-host hooks.
        if hasattr(session, "_publish_session_started"):
            session._publish_session_started = (  # type: ignore[attr-defined]
                self._publish_session_started
            )
        self._projection = SessionProjection(
            session_id=session.session_id,
            pid=0,
            kind="tui",
            conversation_name=getattr(session, "conversation_name", "") or "",
            cwd=_session_cwd(session),
            model_label=_effective_label(session),
            model_selector=_selector(session),
            effort=_current_effort(session),
            effort_ladder=_ladder(session),
            effective_identity=effective_owner_identity(session),
        )
        # THE ASK GATE's mode (design docs/design/ask-gate.md §3 row 8): this
        # handle owns the session, so the fold is told once — see
        # ``harness.rows.queued_ask_engine_live``.
        from local_operator.harness.rows import queued_ask_engine_live

        self._fold = ProjectionFold(self._projection, queued_engine=queued_ask_engine_live(session))
        self._on_projection: Callable[[], None] | None = None
        self._dispose_projection_subscription: Callable[[], None] | None = None
        self._unsubscribe: Callable[[], None] | None = None
        # v4 raw-event relay subscription, separate from the projection fold:
        # the registrant serializes/fans events to full-TUI followers while
        # the phone continues receiving only projections. Rebound beside the
        # projection subscription on session swaps.
        self._on_event: Callable[[dict[str, Any]], None] | None = None
        self._inline_ui_sidecars = False
        self._inline_ui_provider_login = False
        self._unsubscribe_events: Callable[[], None] | None = None
        # Mutated only on Textual's loop, making admission atomic even though
        # several registrant coroutines may cross from its socket thread.
        self._command_reservations = CommandReservations(session)
        self._unsubscribe_admitted_commands = self._command_reservations.subscribe_durable()
        # request_id -> the live AskPickerScreen for every ask picker this
        # handle has projected to the phone. Keyed by a token_hex request id
        # (serving.py's scheme) because the phone answers by request id and never
        # sees the widget. The current question (and thus the answer key) is
        # read LIVE off ``card.question`` on each answer, because a
        # multi-question picker advances between phone answers (U1) — a stashed
        # id would resolve every answer under Q0's key. ``ask`` is ``exclusive``
        # so this normally holds at most one entry, but a dict keeps pop-by-id
        # honest. Mutated ONLY on the Textual loop (mount/settle) and read there
        # too (``ask_answer`` hops onto it before touching this), so the
        # single-winner race is decided by one loop, not by dict atomicity.
        self._ask_pending: dict[str, Any] = {}
        # Child transcripts can contain thousands of attachment-backed entries.
        # Keep their I/O off Textual's loop and bound work to one coalescing
        # worker per child so a streaming burst cannot queue stale full reads.
        self._detail_tasks: dict[str, asyncio.Task[None]] = {}
        self._detail_generations: dict[str, int] = {}
        self._detail_fingerprints: dict[str, tuple[int, int]] = {}
        #: Awaitable hop results in flight on the app loop (see ``_on_app``):
        #: held so they cannot be collected before they settle the caller.
        self._late_hop_tasks: set[asyncio.Task[Any]] = set()
        # The in-flight app-loop hop of a ``request_stop``, held so the loop
        # cannot collect it before it lands — the receipt is returned WITHOUT
        # waiting for it (see ``_detach_stop_hop``).
        self._stop_hop_task: asyncio.Task[Any] | None = None

    def _session(self, *, target_session_id: str | None = None) -> Any:
        """Read the app's current session. /new, /resume and /reload replace it.

        A pinned photo must not follow that swap: check on the app loop after
        resolving the images and before touching even the reservation ledger.
        """
        session = self._app._session
        if session is None:
            raise RuntimeError("session is still starting")
        if target_session_id is not None and session.session_id != target_session_id:
            raise ValueError("session_mismatch")
        return session

    async def call_on_session(self, fn: Callable[[Any], Any]) -> Any:
        """Run ``fn(session)`` on the APP's loop and await its result.

        For a runtime-side caller that has to touch the session itself rather
        than one of this handle's verbs — today the cwd-move hold and expiry
        announcements (``RuntimeServer._announce_cwd_move``). This handle
        publishes no ``session_loop``, so the runtime's generic hop runs such a
        call INLINE on the registrant's thread, and ``journal_incident`` there
        took the transcript's app-loop lock from a foreign loop: the session's
        own turn then failed to persist ("bound to a different event loop", QA
        round 3, Q5). Going through :meth:`_on_app` keeps the one hop this
        class already owns, bounded the same way, with an awaitable result
        awaited on the app loop.
        """
        return await self._on_app(lambda: fn(self._session()))

    def subagent_counts(self) -> tuple[int | None, int | None]:
        """``(running, queued)`` subagent trajectories for the record.

        The ``kind="tui"`` twin of ``ServingSessionHandle.subagent_counts``, so a
        full TUI runtime contributes to ``/info``'s fleet tally instead of being
        counted as a session that does not report. Implemented rather than left
        out because this handle already reaches the roster (see
        ``_warm_subagent_details``), and an unimplemented probe would publish
        ``None`` for the most common kind of window on this host.

        Reads the same ``RUNNING_SUBAGENT_STATUSES`` predicate the owned handle
        and ``/info`` use — a private set here would let the record and the tree
        drawn beneath it disagree. The statuses come from
        ``SubagentComms.status_counts()``, one linear walk shared with the owned
        handle's publisher (this loop used to build every ``SubagentNode`` in the
        registry, once per event, to read one string each). ``(None, None)`` on
        any failure, never ``(0, 0)``: this runs before the session finishes
        starting, and a not-yet-readable roster is not a measurement of zero.
        """
        try:
            comms = getattr(self._session(), "subagent_comms", None)
            if comms is None:
                return (None, None)
            counts = comms.status_counts()
        except Exception:  # noqa: BLE001 — a stale count never breaks the app
            logger.debug("could not read the subagent roster", exc_info=True)
            return (None, None)
        running = sum(counts.get(status, 0) for status in RUNNING_SUBAGENT_STATUSES)
        queued = counts.get("queued", 0)
        return (running, queued)

    def rebind(self) -> None:
        """Re-point the bridge at the app's NEW session after /new, /resume
        or /reload: re-subscribe the fold and reset the projection so no row
        of the old conversation leaks into the new one's phone view."""
        session = self._session()
        self._detach_projection()
        if self._unsubscribe_events is not None:
            try:
                self._unsubscribe_events()
            except Exception:  # noqa: BLE001
                logger.debug("mobile event unsubscribe failed", exc_info=True)
            self._unsubscribe_events = None
        self._projection.session_id = session.session_id
        # The whole identity follows the swap, not just the id. ``_refresh_state``
        # skips an EMPTY title (``or None``), so a ``/new`` after a named
        # conversation kept the old name forever and the record paired it with
        # the new id; the model is reset for the same reason, in case a host
        # rebinds without the projection subscription that would refresh it.
        self._projection.conversation_name = getattr(session, "conversation_name", "") or ""
        self._projection.model_label = _effective_label(session)
        self._projection.effective_identity = effective_owner_identity(session)
        self._projection.transcript.clear()
        self._projection.todos.clear()
        self._projection.subagents.clear()
        self._projection.pending = None
        self._cancel_detail_tasks()
        # THE ASK GATE's mode follows the swap (design docs/design/ask-gate.md
        # §3 row 8): the fold is rebuilt per session, so the new session's
        # engine answers for it — a /new onto the blocking arm stops treating
        # ask rows as settle-only, and vice versa.
        from local_operator.harness.rows import queued_ask_engine_live

        self._fold = ProjectionFold(self._projection, queued_engine=queued_ask_engine_live(session))
        # A /new or /resume mid-ask abandons the old picker; drop its mapping
        # so a late phone answer for a question that no longer exists reports
        # "no longer waiting" instead of settling into the new conversation.
        self._ask_pending.clear()
        self._unsubscribe_admitted_commands()
        self._command_reservations.clear()
        self._command_reservations = CommandReservations(session)
        self._unsubscribe_admitted_commands = self._command_reservations.subscribe_durable()
        if (on_projection := self._on_projection) is not None:
            self._attach_projection(on_projection)
        if self._on_event is not None:
            self.subscribe_events(
                self._on_event,
                inline_ui_sidecars=self._inline_ui_sidecars,
                inline_ui_provider_login=self._inline_ui_provider_login,
            )
        # The registrant outlives the session object, so two pieces of
        # per-session state must follow the swap. First, the started hook:
        # the NEW session object must get it or (on a TUI-owned record) it
        # would never flip. Second, the registrant's ``started`` bit itself,
        # which cannot simply carry over — it describes the OLD conversation:
        # a ``/new`` after a working conversation must drop back to ``False``
        # (the composer window the flag exists for), while a ``/resume`` must
        # read ``True`` because that conversation already ran turns and a
        # peer wake could always reach it. Re-seeded from the NEW session's
        # own durable history so both directions come out right.
        if hasattr(session, "_publish_session_started"):
            session._publish_session_started = self._publish_session_started
        registrant = getattr(self, "_registrant", None)
        reseed = getattr(registrant, "reset_record_started", None)
        if callable(reseed):
            try:
                reseed(has_durable_history(session))
            except Exception:  # noqa: BLE001 — a stale bit must never break /new
                logger.debug("could not re-seed the started bit on rebind", exc_info=True)
        # LAST, once the identity above is in place: an idle ``/new`` or
        # ``/resume`` emits no session event, so without this nudge the
        # registrant's push tick (and with it the record `lop sessions` reads)
        # waited for the 15 s heartbeat. Called from the host (Textual) thread,
        # exactly as the per-event handler in ``subscribe`` calls it: the
        # ``SessionHandle.subscribe`` contract requires every projection
        # callback to be thread-safe, i.e. to hop onto its own loop with
        # ``call_soon_threadsafe`` rather than touch loop state here.
        if self._on_projection is not None:
            self._on_projection()

    def _publish_session_started(self) -> None:
        """Flip the record's ``started`` bit once this session runs a real turn.

        The ``kind="tui"`` twin of ``ServingSessionHandle``'s hook, called from
        ``Session._run_turn_pipeline`` at the top of every turn; the
        registrant's ``set_record_started`` de-duplicates so only the first
        turn publishes. Defensive in the same shape as the owned hook: a
        reduced host with no registrant, or one predating the setter, is a
        no-op rather than a failed turn.
        """
        registrant = getattr(self, "_registrant", None)
        setter = getattr(registrant, "set_record_started", None)
        if not callable(setter):
            return
        try:
            setter(True)
        except Exception:  # noqa: BLE001 — a stale flag is not worth a turn
            logger.debug("could not publish the started state", exc_info=True)

    # -- SessionHandle -----------------------------------------------------------

    @property
    def session_projection_seed(self) -> SessionProjection:
        """The projection skeleton: identity fields the runtime folds onto.

        A pure read, deliberately: the runtime reads this for IDENTITY (to stamp
        ``kind``, and to build its own sink fold over the object), and a getter
        that also mutates is the shape that has twice produced this PR's defects
        — a reader changing state it did not know it touched (review round 4,
        NIT 2). Re-dating is :meth:`redate_from_phase`, called where the age
        becomes a frame.
        """
        return self._projection

    def redate_from_phase(self) -> None:
        """Re-date the band's age through the fold the EVENTS ARE FED into.

        The runtime calls this on the frame it is about to serialize (probing for
        the member, so a reduced handle without a fold simply has none): the age
        is written when the phase moves, so a viewer — or a push — arriving
        mid-phase must be served the phase's age AT THAT MOMENT rather than the
        number from the last edge (review round 3, MAJOR 1 and round 4's BLOCKER,
        both on this hand-off).
        """
        self._fold.redate_from_phase()

    def subscribe(self, on_projection: Callable[[], None]) -> Callable[[], None]:
        if self._dispose_projection_subscription is not None:
            self._dispose_projection_subscription()

        def dispose() -> None:
            # RuntimeServer keeps this disposer for its entire lifetime. A
            # session swap changes the physical observers, not the subscription.
            if self._dispose_projection_subscription is dispose:
                self._dispose_projection_subscription = None
                self._on_projection = None
                self._detach_projection()

        self._dispose_projection_subscription = dispose
        self._on_projection = on_projection
        self._attach_projection(on_projection)
        return dispose

    def _detach_projection(self) -> None:
        unsubscribe, self._unsubscribe = self._unsubscribe, None
        if unsubscribe is not None:
            try:
                unsubscribe()
            except Exception:  # noqa: BLE001 — the TUI can still rebind or close
                logger.debug("mobile unsubscribe failed", exc_info=True)

    def _attach_projection(self, on_projection: Callable[[], None]) -> None:
        session = self._session()
        # The queue's own change path publishes through the session, and the
        # phone projection is this host's to repaint -- so the sink is installed
        # HERE, beside the projection subscription it feeds, rather than inside
        # any one publish method: a host that installed it lazily would miss the
        # asks that arrived before its first real gate (design §4).
        install_sink = getattr(session, "set_ask_state_sink", None)
        if callable(install_sink):
            install_sink(self._ask_state_changed)

        def handler(event: Any) -> None:
            # Events fire on the Textual loop; the fold is synchronous and
            # the notify crosses threads. Wrap defensively: a folding bug
            # must never take down the agent's event feed.
            try:
                self._fold.fold_event(event)
                self._refresh_state()
                self._refresh_todos()
                job_id = getattr(event, "job_id", None)
                if isinstance(job_id, str):
                    self._invalidate_subagent_detail(job_id)
            except Exception:  # noqa: BLE001
                logger.debug("mobile fold failed", exc_info=True)
            if self._on_projection is not None:
                self._on_projection()

        from local_operator.mobile.peer_cycles import bind_owner_peer_cycles

        unsubscribe_peer_source = bind_owner_peer_cycles(
            self._fold, session, on_projection, getattr(self._app, "_loop", None)
        )
        unsubscribe_fork = bind_owner_fork_point(self._fold, session, on_projection)
        unsubscribe_identity = bind_owner_identity(self._fold, session, on_projection)
        unsubscribe_events = session.subscribe(handler)

        unsubscribe_details: Callable[[], None] | None = None

        def unsubscribe() -> None:
            unsubscribe_peer_source()
            unsubscribe_fork()
            unsubscribe_identity()
            unsubscribe_events()
            if unsubscribe_details is not None:
                unsubscribe_details()

        comms = getattr(session, "_subagent_comms", None)
        subscribe_details = getattr(comms, "subscribe_detail_changes", None)
        if callable(subscribe_details):
            release_details = subscribe_details(self._invalidate_subagent_detail)
            if callable(release_details):
                unsubscribe_details = cast(Callable[[], None], release_details)
        try:
            from local_operator.mobile.durable import invocation_start_ids_for_session

            self._fold.fold_history(
                session.history(),
                invocation_start_message_ids=invocation_start_ids_for_session(session),
            )
        except Exception:  # noqa: BLE001
            logger.debug("mobile history fold failed", exc_info=True)
        # Seed the live flag ONCE at attach: a phone that subscribes mid-turn
        # never witnessed the AgentStartEvent, so the fold alone would start on
        # a stale ``streaming=False``. After this the fold's own lifecycle
        # events (start/end/turn-end) are the sole authority — see
        # ``_reconcile_streaming`` for why per-event reads are poison.
        self._reconcile_streaming()
        # And seed the CLOCKS from the same attach, for the same reason: a phone
        # subscribing mid-turn never witnessed the ``tool_execution_start`` (or
        # the phase edge) either, so the fold's first event would date work that
        # is already running from the phone's arrival — the reported band
        # reading ``0s`` and counting up. One-shot, and probed: a session that
        # cannot answer seeds nothing. See ``ProjectionFold.reconcile_clocks``.
        self._fold.reconcile_clocks(session)
        self._refresh_state()
        self._warm_subagent_details()
        self._unsubscribe = unsubscribe
        # The registrant can close from another thread while this binding is
        # being installed. Don't leave a new observer behind in that case.
        if self._on_projection is None:
            self._detach_projection()

    async def refresh_attention(self) -> dict[str, Any]:
        state = await self._on_app(lambda: self._session().refresh_attention())
        self._projection.attention = state
        return state

    async def acknowledge_attention(self, token: str, *, human: bool = False) -> dict[str, Any]:
        state = await self._on_app(
            lambda: (
                self._session().acknowledge_attention(token, human=True)
                if human
                else self._session().acknowledge_attention(token)
            )
        )
        self._projection.attention = state
        return state

    @property
    def frontend_state_seed(self):  # type: ignore[no-untyped-def]
        """Canonical state seed for full-TUI attach clients only."""
        return self._session().frontend_state

    async def subscribe_frontend(
        self,
        on_update,
        *,
        display_window=False,
        inline_ui_sidecars: bool = False,
        inline_ui_provider_login: bool = False,
        inline_ui_image_grid: bool = False,
    ):  # type: ignore[no-untyped-def]
        """Capture snapshot+subscription atomically on Textual's owner loop.

        UNBOUNDED ON PURPOSE (``budget=None``), and the reason is the defect UX
        round 2 measured. This bind is the one hop whose caller is not a client
        waiting for an answer: it runs in the runtime's ``_serve_frontend_sync``
        task, no request is parked on it, and the connection is already usable
        without it — the welcome is on the wire, ``ping`` and the four control
        verbs the runtime admits pre-sync (``stop``, ``abort``, ``steer``,
        ``cancel`` — its ``_SYNC_PRIORITY_OPS`` set) are served while it is
        pending, and
        ``frontend_sync_pending`` keeps everything heavier refused until it
        lands. Giving it the interactive budget therefore bought nothing and cost
        the session: with a busy terminal, a viewer was welcomed in 0.00 s and
        then KILLED at exactly 10.01 s (the bind's expiry took the whole
        connection down with it, and the person was told their session had
        died), measured twice, the second time with no other client attached. The
        parent had no bound here and its viewer was still served at +26.6 s into
        a 25 s freeze, so bounding it was a regression in this PR's own case.
        The budget protects callers who are waiting; nobody waits for this.
        """
        options = {"display_window": display_window}
        if inline_ui_sidecars:
            options["inline_ui_sidecars"] = True
        if inline_ui_provider_login:
            options["inline_ui_provider_login"] = True
        if inline_ui_image_grid:
            options["inline_ui_image_grid"] = True
        return await self._on_app(
            lambda: self._session().subscribe_frontend(on_update, **options),
            budget=None,
        )

    async def record_shell(self, command: str, result: Any) -> None:
        await self._on_app(lambda: self._session().record_shell(command, result))

    async def history_page(
        self,
        before: str,
        anchor: str = "",
        *,
        inline_ui_sidecars: bool = False,
        inline_ui_provider_login: bool = False,
        inline_ui_image_grid: bool = False,
    ) -> dict[str, Any]:
        options = {"inline_ui_sidecars": True} if inline_ui_sidecars else {}
        if inline_ui_provider_login:
            options["inline_ui_provider_login"] = True
        if inline_ui_image_grid:
            options["inline_ui_image_grid"] = True
        return await self._on_app(lambda: self._session().history_page(before, anchor, **options))

    def subscribe_events(
        self,
        on_event: Callable[[dict[str, Any]], None],
        *,
        inline_ui_sidecars: bool = False,
        inline_ui_provider_login: bool = False,
        inline_ui_image_grid: bool = False,
    ) -> Callable[[], None]:
        """Feed serialized AgentEvents to the registrant's v4 relay.

        Serialization happens on the Textual/session loop where the event is
        emitted. The callback itself is thread-safe (RuntimeServer._relay_event
        only schedules onto its own loop), so this preserves producer order
        without moving pydantic objects across threads.
        """
        from local_operator.session.runtime.inline_ui_egress import (
            InlineUiEvents,
            bound_event_with_inline_ui,
        )

        provider_login = inline_ui_sidecars and inline_ui_provider_login
        image_grid = inline_ui_sidecars and inline_ui_image_grid
        self._on_event = on_event
        self._inline_ui_sidecars = inline_ui_sidecars
        self._inline_ui_provider_login = provider_login
        # Marked output must remain safe on an old attached viewer. Sanitize
        # at the same owner-loop seam as the serving handle even without a
        # sidecar consumer; the runtime filters sidecars per connection.
        projection = InlineUiEvents(
            sidecars=inline_ui_sidecars, provider_login=provider_login, image_grid=image_grid
        )

        def handler(event: Any) -> None:
            try:
                # Bounded here for the same reason the serving handle bounds: this
                # is a wire encoder — the OTHER implementation of the handle
                # capability ``RuntimeServer`` relays (``server.py``
                # ``_on_connection``), used when the session is owned by a TUI
                # rather than by the server. An ``agent_end`` carries the whole
                # turn, so leaving it unbounded here would leave the bound
                # bypassable by whichever host happens to own the session.
                on_event(
                    bound_event_with_inline_ui(
                        projection.dump(event),
                        session_id=getattr(self._session(), "session_id", None),
                        provider_login=provider_login,
                        image_grid=image_grid,
                    )
                )
            except Exception:  # noqa: BLE001 — relay is additive, never a gate
                logger.debug("mobile event serialization failed", exc_info=True)

        unsubscribe = self._session().subscribe(handler)
        self._unsubscribe_events = unsubscribe
        return unsubscribe

    # -- mutations: every one hops to the Textual thread ---------------------------

    async def prompt(
        self,
        text: str,
        images: list[dict[str, str]] | None = None,
        command_id: str | None = None,
        delivery: str | None = None,
        *,
        input_surface: str = "",
        inline_ui: bool = False,
        target_session_id: str | None = None,
    ) -> str:
        # ``delivery`` is the busy-send mode (``steer``/``queue``/``both``).
        # An IDLE prompt opens its own turn and the mode is ignored there.
        # This handle has NO busy fallback — a prompt to a busy TUI session
        # fails after admission (see ServingSessionHandle.prompt's docstring
        # for the seam) — so there is no path here for the mode to downgrade
        # along, and the parameter exists to keep the record's
        # ``busy-delivery-v1`` claim honest (``_takes_delivery`` probes both
        # ops): the client refused ``queue``/``both`` before dispatching
        # them, and the dispatch passes the keyword only because it is a
        # literal parameter. Accepting and ignoring an idle prompt is the
        # honest reading; refusing it would turn a delivery mode into an
        # admission error on the common case.
        _ = delivery
        if not command_id:
            raise ValueError("command_id is required")
        image_blocks = await _image_blocks_async(images)

        def begin_prompt() -> tuple[asyncio.AbstractEventLoop, asyncio.Future[None], Any] | None:
            session = self._session(target_session_id=target_session_id)
            if not self._command_reservations.reserve(command_id, kind="prompt"):
                return None
            owner_loop = asyncio.get_running_loop()
            admitted: asyncio.Future[None] = owner_loop.create_future()

            async def run_turn() -> None:
                try:
                    fields: dict[str, Any] = {
                        "message_id": command_id,
                        "admitted": admitted,
                    }
                    parameters = inspect.signature(session.prompt).parameters
                    if "producer_command_id" in parameters:
                        fields["producer_command_id"] = command_id
                    # The registrant derives the surface from authenticated
                    # connection facts. Forward it with the declaration;
                    # otherwise the in-process default mistakes a phone send
                    # for typed TUI input and bypasses viewer negotiation.
                    if input_surface and "input_surface" in parameters:
                        fields["input_surface"] = input_surface
                    if inline_ui and "inline_ui" in parameters:
                        fields["inline_ui"] = True
                    await session.prompt(text, image_blocks, **fields)
                except BaseException as exc:
                    if not admitted.done():
                        # Released, never parked: the caller is told this prompt
                        # failed, so the same id must admit on its retry — as a
                        # prompt or, from ``AttachClient.send_command``'s
                        # busy fallback, as a steer. See
                        # ``CommandReservations.reject``.
                        self._command_reservations.reject(command_id)
                        admitted.set_exception(exc)
                    raise

            return owner_loop, admitted, asyncio.run_coroutine_threadsafe(run_turn(), owner_loop)

        started = await self._on_app(begin_prompt)
        if started is None:
            return "already admitted"
        owner_loop, admitted, turn = started
        try:
            await asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(_await_future(admitted), owner_loop)
            )
        except Exception:
            turn.cancel()
            raise
        await self._on_app(lambda: self._command_reservations.accept(command_id))
        return "prompt admitted"

    async def steer(
        self,
        text: str,
        images: list[dict[str, str]] | None = None,
        command_id: str | None = None,
        delivery: str | None = None,
        *,
        input_surface: str = "",
        inline_ui: bool = False,
        target_session_id: str | None = None,
    ) -> str:
        if not command_id:
            raise ValueError("command_id is required")
        image_blocks = await _image_blocks_async(images)

        def do_steer() -> bool:
            session = self._session(target_session_id=target_session_id)
            if not self._command_reservations.reserve(command_id, kind="steer"):
                return False
            try:
                fields: dict[str, Any] = {"message_id": command_id}
                parameters = inspect.signature(session.steer).parameters
                if "producer_command_id" in parameters:
                    fields["producer_command_id"] = command_id
                if delivery is not None and "delivery" in parameters:
                    fields["delivery"] = delivery
                if input_surface and "input_surface" in parameters:
                    fields["input_surface"] = input_surface
                if inline_ui and "inline_ui" in parameters:
                    fields["inline_ui"] = True
                session.steer(text, image_blocks, **fields)
            except Exception:
                self._command_reservations.reject(command_id)
                raise
            self._command_reservations.accept(command_id)
            return True

        if not await self._on_app(do_steer):
            return "already admitted"
        # Keyed by the id `do_steer` handed the session (always supplied on
        # this path), so the drain's MessageStartEvent upgrades THIS row
        # instead of being matched against the transcript tail — by delivery
        # time a steer's echo is several assistant/tool rows back (issue #231).
        self._fold.note_user_message(text, steer=True, message_id=command_id)
        if self._on_projection is not None:
            self._on_projection()
        return "steering queued"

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
        # Session.receive_peer_message is a COROUTINE that must run on the host's
        # event loop (it touches _context.messages, the transcript, and may
        # spawn a turn). `_on_app` only runs SYNC callables on the Textual
        # thread, so we reuse the prompt() machinery: a sync shim scheduled on
        # the app captures the host loop and schedules the coroutine there with
        # run_coroutine_threadsafe, and we await its result from this bridge
        # coroutine. Do NOT call the coroutine directly off-loop.
        sender = sender or {}

        def schedule() -> "Future[Any]":
            session = self._session()
            owner_loop = asyncio.get_running_loop()
            # The keyword is probed on the SESSION OBJECT rather than assumed
            # from this handle's own signature. The dispatch gates on the HANDLE
            # (that is what the wire sees and what the record advertises), and a
            # handle can outlive a session object that predates the carriage — a
            # reduced double in a test, a session an older build made. Handing
            # the keyword over blind raised a TypeError INSIDE this hop
            # callback, where it surfaced as an empty card list instead of an
            # error (QA round 1, Q2).
            kwargs: dict[str, Any] = {"mode": mode, "wake": wake, "sender": sender}
            if receives_message_id(session):
                kwargs["message_id"] = message_id
            # R1-2 (PR #2378): the provenance carriage is forwarded the same
            # probed way — the dispatch/drain decide by THIS handle's literal
            # signature, and dropping the fields here would silently defang a
            # bridge wake routed to a TUI-hosted CoS (no ask, no §11.1 wrap).
            if custom_type is not None and receives_custom_type(session):
                kwargs["custom_type"] = custom_type
            if bridge_meta is not None and receives_bridge_meta(session):
                kwargs["bridge_meta"] = bridge_meta
            return asyncio.run_coroutine_threadsafe(
                session.receive_peer_message(text, **kwargs), owner_loop
            )

        # A BUSY TERMINAL IS NOT A REFUSAL (design note A.2's hop-timeout fix).
        # ``_on_app`` gives up after its budget, but Textual cannot cancel a
        # callback it has already queued -- it runs when the app's turn settles
        # -- so the message IS on its way. Raising here would let the generic
        # ``except Exception`` in the runtime's dispatch turn a delivery-in-
        # progress into an ``error`` frame, and the sender would print "could
        # not deliver" for a message it is about to receive. Instead the hop
        # expiry answers with the honest half-fact: queued, not yet taken.
        try:
            fut = await self._on_app(schedule)
        except TimeoutError:
            return AckDetail(
                "queued — the terminal is busy; it lands when its turn settles",
                {},
                {
                    "delivery": {
                        "message_id": message_id or "",
                        "committed": False,
                        "queued": True,
                        "duplicate": False,
                    }
                },
            )
        detail = await asyncio.wrap_future(fut)
        # Optimistic phone echo, matching steer(): put the card on the
        # projection now so an attached phone paints it without waiting for the
        # next projection repaint.
        # An updated owner also emits the typed delivery with this exact ID.
        # No body/sender alias matching, and no duplicate optimistic source row.
        if self._projection.peer_cycles != 1:
            self._fold.note_peer_message(text, sender=sender, message_id=message_id)
        if self._on_projection is not None:
            self._on_projection()
        return AckDetail(
            str(detail),
            {},
            {"delivery": getattr(detail, "delivery", None) or _ABSENT_PEER_DELIVERY},
        )

    async def recall_steer(self, command_id: str) -> str:
        """Recall one queued steer by the Message id its producer supplied."""

        def do_recall() -> bool:
            session = self._session()
            for message in session.queued_steering():
                if str(getattr(message, "id", "")) == command_id:
                    return bool(session.recall_steering(message))
            return False

        if not await self._on_app(do_recall):
            raise ValueError("that steering message is no longer queued")
        self._command_reservations.reject(command_id)
        return "steering recalled"

    async def abort(self) -> str:
        await self._on_app(self._app._interrupt)
        return "stopping"

    async def request_stop(self) -> str:
        """The graceful rung of the kill switch, for a TUI-OWNED session.

        A TUI process is not a runtime process: the session ends, the
        terminal stays. So the ``stop`` op here routes into the exact path
        bare ``/stop`` takes in this app (deny gates → abort → dispose →
        release the lease → tear the registrant down → show the session
        cold with the ``/resume`` receipt), and the process survives with
        the session ended beneath it. Without this hook the ladder saw a
        runtime that "cannot stop itself gracefully", confirmed identity
        over this very socket, and SIGTERMed the terminal (seen live: every
        open ``lop`` window died on ``lop stop --all``).

        Scheduled, not awaited: the stop tears down the registrant that is
        serving THIS request, so awaiting its completion from inside the
        dispatch would hold the socket open past the point where anything
        can answer on it. The ack means "underway"; the ladder's exit-wait
        (a pid-alive poll) never applies to a TUI, whose record is simply
        unpublished — ``_await_pid_exit`` is what makes the caller observe
        the session as gone, through the reaped record on its next scan.

        THE RECEIPT DOES NOT WAIT FOR THE APP LOOP (review round 1, UX U2).
        It used to: the hop into Textual was awaited, so the reply arrived only
        once the app had run the scheduling step — which is precisely the work
        a BUSY app cannot service. Measured over a real socket on a working
        session, rung 1 of the ladder timed out at its 15 s
        (``OwnerAckTimeout``) and ``lop stop`` escalated to the signal rung,
        killing a host whose hook would have ended the session politely
        (exit 143). A receipt is a STATEMENT about what is about to happen, not
        a report of work completed, so it is built here from identity reads and
        the hop that PERFORMS the stop is detached (``_detach_stop_hop``). The
        ladder's record reap is still the confirmation, so an early ack cannot
        make a caller believe more than it should.
        """

        def schedule() -> str:
            self._app.run_worker(self._app._stop_local_session(), thread=False, group="session")
            return "scheduled"

        # Identity reads, off the app loop: the same latitude the runtime takes
        # when it reads ``session_projection_seed`` for identity, and the reason
        # this receipt can be built without hopping. ``_app`` is read from the
        # runtime's loop, which is never Textual's (see the module docstring).
        session = self._app._session
        sid = str(getattr(session, "session_id", "") or "")
        name = str(getattr(session, "conversation_name", "") or sid)
        self._detach_stop_hop(schedule)
        # The follower's receipt: what ended and the way back, the same
        # line the host's own transcript paints.
        reopen = f"/resume {sid}" if sid else "/resume"
        return f'stopping "{name}" — {reopen} reopens it'

    def _detach_stop_hop(self, schedule: Callable[[], str]) -> None:
        """Run the stop's app-loop hop WITHOUT holding the caller's reply.

        One slot rather than a set: this is rung 1 of the stop ladder and the
        ladder dials once per session, so a second concurrent stop of the same
        TUI is the same stop. The task is held so the loop cannot collect it
        mid-hop, and its exception is consumed here — an unretrieved task
        exception is an asyncio warning, not a diagnostic. A hop that fails is
        logged at WARNING, because it is the one state in which the session
        stays up and the ladder's signal rung becomes the thing that ends it.
        """
        task = asyncio.ensure_future(self._on_app(schedule))
        self._stop_hop_task = task

        def settle(completed: asyncio.Task[Any]) -> None:
            if self._stop_hop_task is completed:
                self._stop_hop_task = None
            if completed.cancelled():
                return
            error = completed.exception()
            if error is not None:
                logger.warning("the TUI stop hop did not run — %s", error)

        task.add_done_callback(settle)

    async def set_model(self, provider: str, model_id: str) -> str:
        return await self.set_model_effort(provider, model_id, None)

    async def set_model_effort(self, provider: str, model_id: str, effort: str | None) -> str:
        """Select a model on the TUI-hosted session, and its level if one came.

        Two slash commands rather than one because that is what this owner's
        control surface is: the TUI applies a model and an effort through
        separate commands, and ``/effort`` validates the level against the model
        it has just been switched to. The effort half runs only when a level was
        chosen, so a model-only switch — every caller before the draft's chips
        existed — runs exactly the one command it always ran.
        """

        def apply() -> None:
            self._app._run_slash_command(f"/model {provider}/{model_id}")
            if effort:
                self._app._run_slash_command(f"/effort {effort}")

        await self._on_app(apply)
        # No roster pass on a switch: see ``_refresh_state``.
        self._refresh_state(roster=False)
        return f"model: {self._projection.model_label}"

    async def receive_peer_model(
        self,
        provider: str,
        model_id: str,
        *,
        sender: dict[str, Any] | None = None,
    ) -> str:
        """Another local session switching this TUI-hosted session's model.

        The same four steps as ``ServingSessionHandle.receive_peer_model``
        (design D1), with the TUI's own switch in the middle: ``/model`` run on
        the Textual thread, so this owner's effort choice, fast mode, quota probe
        and receipts all apply exactly as if its user had typed it.

        THE ANSWER COMES FROM THE READ-BACK, NEVER FROM ``/model``. That command
        reports refusals only as notices on this screen, so
        :meth:`set_model_effort`'s ``model: <label>`` reads the same whether it
        switched or not. The labels are read before and after the command IN THE
        SAME HOP: for an owned session ``_run_slash_command`` reaches
        ``_cmd_model`` → ``Session.set_model`` synchronously (a local ``Session``
        has no ``route_shared_slash``, so nothing is scheduled), and reading in
        that hop means no later command can land between the switch and the
        answer. The one asynchronous path is a local-setup provider's capacity
        probe, which the hop reports as ``accepted`` via
        ``_model_activation_pending`` rather than guessing its outcome.
        """
        from local_operator.mobile import peer_model
        from local_operator.model.configure import ModelSelectionRefused

        provider, model_id = peer_model.normalise_pair(provider, model_id)
        # Validated OFF both loops and before any hop: a refusal must cost the
        # busy app nothing and mutate nothing.
        try:
            spec = await asyncio.to_thread(peer_model.validate_peer_selection, provider, model_id)
        except ModelSelectionRefused as refused:
            session = self._session()
            raise ValueError(
                peer_model.refusal_detail(
                    refused.message,
                    _effective_label(session),
                    displaced=peer_model.displaced_selection(session),
                )
            ) from refused
        new_label = f"{spec.provider}/{spec.model_id}"

        def apply() -> dict[str, Any]:
            session = self._session()
            before = peer_model.selected_label(session)
            state: dict[str, Any] = {
                "before": before,
                # Re-selecting the model a pinned fallback displaced (review
                # round 2, N5): the selection will not move, the pin will go.
                "dropped": (
                    peer_model.pinned_fallback_label(session) if before == new_label else ""
                ),
                "busy": bool(getattr(session, "is_streaming", False)),
                "calling": peer_model.provider_call_in_flight(session),
                "already": peer_model.already_selected(session, new_label),
                "pending": False,
                "displaced": "",
                "serving_fallback": "",
                "children": 0,
                "error": None,
            }
            if state["already"]:
                state["after"] = _effective_label(session)
                state["took"] = True
                return state
            try:
                self._app._run_slash_command(f"/model {new_label}")
            except Exception as error:  # noqa: BLE001 — the read-back decides (review N1)
                state["error"] = error
            finally:
                # Read back in `finally`, in THIS hop: whatever `/model` managed
                # before a raise is what is in force, and no later command can
                # land between the switch and the answer.
                state["pending"] = getattr(self._app, "_model_activation_pending", None) is not None
                current = self._session()
                # "Did it take" is the SELECTION test, never the effective label
                # (review round 2, M2): a pinned fallback already serving the
                # requested model makes the effective label equal it whether or
                # not `/model` ran. The effective label is kept for "still on".
                state["took"] = peer_model.already_selected(current, new_label)
                state["after"] = _effective_label(current)
                state["displaced"] = peer_model.displaced_selection(current)
                # A pending switch has not applied: the pin, if any, is still
                # what serves, and the card must name it (review r1, MINOR-1).
                state["serving_fallback"] = peer_model.pinned_fallback_label(current)
                state["children"] = peer_model.running_subagent_count(session)
            return state

        state = await self._on_app(apply)
        self._refresh_state()
        before, after, dropped = state["before"], state["after"], state["dropped"]
        if state["already"]:
            return peer_model.already_on_detail(new_label)
        if not state["took"]:
            if state["pending"] and state["error"] is None:
                # The capacity probe runs after this hop, so the outcome is not
                # known yet. The card still records WHO asked (QA round 1, Q2):
                # without it the switch notice lands later with no trace of the
                # sender. Worded as a request, because it can still fail.
                await self._record_peer_model_card(
                    peer_model.pending_audit_body(
                        before, new_label, sender or {}, fallback=state["serving_fallback"]
                    ),
                    sender,
                )
                return peer_model.accepted_detail(new_label)
            raise ValueError(
                peer_model.refusal_detail(
                    f"the switch to {new_label} did not take effect",
                    after,
                    displaced=state["displaced"],
                )
            ) from state["error"]
        await self._record_peer_model_card(
            peer_model.audit_body(before, new_label, sender or {}, dropped_fallback=dropped),
            sender,
        )
        if state["error"] is not None:
            return peer_model.partial_switch_detail(
                before, new_label, state["error"], dropped_fallback=dropped
            )
        return peer_model.switched_detail(
            before,
            new_label,
            busy=state["busy"],
            calling=state["calling"],
            running_subagents=state["children"],
            dropped_fallback=dropped,
        )

    async def _record_peer_model_card(self, body: str, sender: dict[str, Any] | None) -> None:
        """The audit card (design D6), record-only so it never opens a turn.

        Best effort: the switch has already happened (or been accepted), and
        reporting a failed card as a failed switch would invite a retry of a
        switch that stuck.
        """
        try:
            await self.receive_peer_message(body, mode="mailbox", wake=False, sender=sender)
        except Exception:  # noqa: BLE001 — the switch stands whatever the card does
            logger.warning("the remote model switch's audit card was not recorded", exc_info=True)

    async def set_effort(self, effort: str) -> str:
        def apply() -> None:
            self._app._run_slash_command(f"/effort {effort}")

        await self._on_app(apply)
        self._refresh_state(roster=False)
        return f"effort: {effort}"

    async def slash(
        self,
        command: str,
        args: str,
        *,
        locality: str | None = None,
        capabilities: frozenset[str] | None = None,
    ) -> str:
        return await self.slash_images(
            command, args, None, locality=locality, capabilities=capabilities
        )

    async def complete_aside(
        self,
        turns: list[dict[str, Any]],
        *,
        aside_instruction: bool = True,
        on_delta: Callable[[str], None] | None = None,
    ) -> str:
        """Run an off-record provider request on the authoritative session.

        The TUI-hosted runtime's half of the aside seam, and the SAME two rules
        as ``ServingSessionHandle.complete_aside`` apply for the same reasons:

        * the LAST user turn is wrapped in ``ASIDE_PROMPT`` HERE unless the
          caller says it supplied its own instruction (``aside_instruction=False``)
          — so a remote caller (the phone's quick-ask, the desktop app attached
          to this session) cannot forget the instruction. The TUI's own ``/btw``
          OVERLAY wraps for itself, and its goal judge sends ``LOOP_JUDGE_PROMPT``;
          both call through this handle as a viewer and pass the flag, so neither
          is wrapped here (and the wrap is idempotent underneath, so a caller
          that forgot the flag is not doubled).
        * ``on_delta`` is forwarded only when the running session advertises it
          — probed, not assumed: the app can host a session built before the
          parameter existed, and the thread hop below would turn the TypeError
          into a failed aside rather than the settled answer it should get.
        """
        from local_operator.harness.types import Message
        from local_operator.session.aside import wrap_aside_turns

        parsed = [Message.model_validate(turn) for turn in turns]
        messages = wrap_aside_turns(parsed) if aside_instruction else parsed
        session = self._session()
        owner_loop = await self._on_app(asyncio.get_running_loop)
        fields: dict[str, Any] = {}
        if (
            on_delta is not None
            and "on_delta" in inspect.signature(session.complete_aside).parameters
        ):
            fields["on_delta"] = on_delta
        future = asyncio.run_coroutine_threadsafe(
            session.complete_aside(messages, **fields), owner_loop
        )
        return await asyncio.wrap_future(future)

    async def slash_images(
        self,
        command: str,
        args: str,
        images: list[dict[str, str]] | None,
        *,
        locality: str | None = None,
        capabilities: frozenset[str] | None = None,
    ) -> str:
        """Run one slash line, in this terminal or on the per-verb-gated dispatcher.

        TWO LANES, AND THE CARRIER PICKS BETWEEN THEM. This method is the one that
        can type a line into the OWNER's own terminal — ``OperatorApp._run_slash_command``
        — where the verbs are the terminal's own and the effects are the machine's:
        ``/exit`` ends the owner's app, ``/update`` rebuilds its install,
        ``/resume``/``/new``/``/clear`` drive its session store, and
        ``/move <id> --to <device>`` hands a session's custody to another device or
        copies its whole transcript there with ``--keep`` (round 2's review drove
        that last one through here for a member holding no ``move``). The other lane
        is ``run_slash_authoritative``, which answers a typed receipt the caller
        renders, gates per verb, and has no branch for any of those four.

        SO A RELAYED COMMAND GOES TO THE TERMINAL ONLY IF
        :func:`network.types.may_run_slash_in_the_owners_terminal` says so — a local
        caller, the session-scoped set the runtime host also runs down this op, or a
        delete-scoped verb this connection resolved — and to the DISPATCHER
        otherwise. ROUTING RATHER THAN REFUSING IS THE POINT (agent review round 3,
        R3-1): the operator's phone sends every typed ``/…`` line as this op and
        authenticates as ``locality="remote"`` with no capabilities, so a refusal
        here is a refusal for the phone, and the phone must keep ``/model``,
        ``/rename``, ``/mcp login`` and ``/stop``. What the dispatcher cannot answer
        — ``/move``, ``/exit``, ``/update``, ``/btw`` — it refuses in its own words,
        which name where the command does work.

        THE RECEIPT FOR A ROUTED COMMAND MIRRORS THE RUNTIME HOST EXACTLY
        (``ServingSessionHandle.slash_images``): the notice's text, or ``ran /…``
        when the typed result carries none. This caller consumes a string — the
        phone renders it as a notice — so the two hosts must not answer it
        differently, or the same command would read differently depending on which
        machine happened to own the session.

        ``stop`` IS THE ONE VERB WHOSE ARGUMENTS CHANGE ITS TARGET, and the lane is
        chosen by the LINE: relayed, only the bare ``/stop`` — the session this
        carrier is attached to — is typed, while ``/stop all`` and ``/stop <pid>``
        take the dispatcher's refusal. Round 4 (V4-1) measured the alternative:
        handing the whole line over let a phone-shaped caller arm the owner's fan-out.

        THE DEFAULT IS THE OTHER HALF OF THE FIX: ``locality`` is ``None`` when a
        caller did not forward it, and ``None`` is read as RELAYED, so a carrier that
        forgets the forward routes to the dispatcher instead of into the owner's
        terminal. Round 1's ``locality="local"`` default was the permissive
        direction, and every forgotten forward in this slice took it.

        The alias is resolved first because the decision matches registry PRIMARY
        names, and the helper cannot resolve it (``network.types`` is stdlib-only by
        contract, ``slash_commands`` is not).
        """
        from local_operator.network.types import (
            delete_scope_refusal,
            may_run_slash_in_the_owners_terminal,
        )
        from local_operator.slash_commands import primary_slash_name

        primary = primary_slash_name(command)
        # ``args`` TRAVELS WITH THE VERB, because this lane types the whole LINE into
        # the owner's local dispatch and its handlers are argument-sensitive: `/stop
        # all` arms the machine-wide fan-out and `/stop <pid>` reaches another
        # session, so the BARE form is all a relayed caller may run there (round 4,
        # V4-1). Everything else falls through to the dispatcher below, which has no
        # ``stop`` branch and answers with its own sentence.
        if not may_run_slash_in_the_owners_terminal(primary, locality, capabilities, args=args):
            # The dispatcher's own gate answers the delete-scoped verbs, but it
            # answers them with a typed receipt this caller would have to render;
            # the capability sentence is the same one both hosts give, so ask for it
            # directly and let everything else fall through to the dispatcher.
            refusal = delete_scope_refusal(primary, locality, capabilities)
            if refusal is not None:
                return refusal
            result = await self.run_slash_authoritative(
                command, args, images, locality=locality, capabilities=capabilities
            )
            return str(result.get("text") or f"ran /{command}")
        line = f"/{command}" + (f" {args}" if args else "")

        def apply() -> None:
            self._app._run_slash_command(line, _decode_attachments(images))

        await self._on_app(apply)
        self._refresh_state()
        return f"ran {line}"

    def _already_auto_session_form(self, args: str) -> bool:
        """Whether a refused frame is the session ``auto`` form while auto is on.

        Only the session form: ``default auto`` while this conversation is auto
        can still loosen the MACHINE default other sessions follow, so it keeps
        the refusal. Called only after :meth:`_bridge_ack_refusal` refused.
        """
        from local_operator.harness.approval import APPROVALS_LOOSENING_WORDS

        words = (args or "").strip().lower().split()
        if len(words) != 1 or words[0] not in APPROVALS_LOOSENING_WORDS:
            return False
        return bool(getattr(self._app, "_approve_all", False))

    def _bridge_ack_refusal(self, command: str, args: str, bridge_ack: bool) -> Any:
        """The receipt for an unacknowledged routed loosening, or ``None``."""
        from local_operator.slash_commands import primary_slash_name

        if (
            bridge_ack
            or primary_slash_name(str(command).strip().lower().lstrip("/")) != "approvals"
        ):
            return None
        words = (args or "").strip().lower().split()
        # ``default auto`` too (security r7 lead on #3796): global auto covers a
        # latched session's cards by design, so a viewer card parked before the
        # latch -- whose ``G`` routes exactly ``approvals default auto`` with no
        # ack -- would otherwise loosen the gate this owner holds. Same receipt,
        # nothing written.
        #
        # The ``default`` form is judged by what it RESOLVES to, not by the words
        # typed (security r1 S-1 on #3849): a bare ``default`` makes the app keep
        # its current mode, and a pre-latch session auto keeps that mode auto
        # while suspended, so the bare form wrote global auto, cleared this
        # conversation's override and moved its scope to global.
        from local_operator.harness.approval import (
            APPROVALS_LOOSENING_WORDS,
            approvals_default_may_loosen,
        )

        if words[:1] == ["default"]:
            if not approvals_default_may_loosen(" ".join(words[1:])):
                return None
        elif len(words) != 1 or words[0] not in APPROVALS_LOOSENING_WORDS:
            return None
        try:
            latched = bool(getattr(self._session(), "bridge_latched", False))
        except Exception:  # noqa: BLE001 - §3.6: an error deriving taint means tainted
            logger.warning("bridge latch read failed; treating as latched", exc_info=True)
            latched = True
        if not latched:
            return None
        from local_operator.harness.bridge_egress import ack_refused_notice
        from local_operator.session.frontend_state import SlashResult

        return SlashResult(
            kind="notice",
            text=ack_refused_notice(self._session()),
            style="warning",
            data={"ok": False, "approval_reason": "bridge_latched"},
        ).model_dump(mode="json")

    async def run_slash_authoritative(
        self,
        command: str,
        args: str,
        images: list[dict[str, str]] | None,
        *,
        # ``None`` = "not said", read as RELAYED by the app's gates (agent review
        # round 3, R3-2): this is the carrier that feeds ``OperatorApp``'s
        # delete-scoped gate, so its default belongs to the same fail-closed family
        # as ``slash``/``slash_images``. In production nobody reaches the default —
        # ``RuntimeServer`` always forwards ``conn.locality`` — which is exactly why
        # leaving it permissive was the same latent hole R2-1 closed on the others.
        locality: str | None = None,
        consumers: Iterable[str] | None = None,
        may_loosen: bool | None = None,
        capabilities: frozenset[str] | None = None,
        bridge_ack: bool = False,
    ) -> dict[str, Any]:
        """Run one shared slash command and return its typed outcome.

        ``bridge_ack`` (team-bridge-egress.md: "bridge_ack"): a routed loosening ``approvals auto``
        for
        a Team-Bridge-latched conversation is refused here unless the frame
        carried the capability marker -- the TUI-hosted twin of the runtime's
        rule, so an older desktop build's card escape cannot re-loosen a
        latched conversation whichever process owns its gate.

        The host-side backend for a follower's ``route_shared_slash``. Unlike
        ``slash_images`` — which runs the command's UI in the HOST's terminal
        and returns a ``ran /…`` receipt — this asks the app for a
        :class:`SlashResult` payload the INVOKING terminal renders locally, so
        ``/goal``/``/rename``/``/mcp``/``/context`` answer where they were
        typed. The producer is a coroutine, so it is scheduled on the app loop
        and its completion awaited here.

        That await used to be genuinely unbounded, to let an MCP grant's
        browser round trip finish. It never worked: the invoking client gives
        up after ``ACK_TIMEOUT_S`` (15 s), so a grant that waited on a human
        left the follower with a timeout while the exchange ran on invisibly.
        The grant verbs now return a receipt immediately and report their
        settled outcome as a ``NoticeEvent`` (see ``local_operator.mcp.grants``),
        so nothing reaching here blocks on a person.

        ``locality`` is the invoking client's declared position; it is passed
        through to the app so the grant verbs can tell a terminal on this
        machine from a relayed remote device.

        ``may_loosen`` is forwarded for the same reason and to the same end as on
        ``ServingSessionHandle`` (issue #1310; design round 2 D10, UX round 2
        U9): the app's reports name remedies, and a follower whose connection
        cannot carry `/approvals auto` must not be offered it by the report the
        app builds on its behalf. It comes from the registrant's seam, which is
        the only place that knows what this connection may do.

        ``consumers`` is forwarded for the same reason and to the same end as
        on ``ServingSessionHandle``: a session can be hosted either by a detached
        runtime or by this app, and a follower must get the same answer from
        both. A viewer that does not consume action-carrying receipts has its
        request completed HERE when this TUI is the host, exactly as the
        runtime itself would.

        ``capabilities`` is forwarded for the same reason and to the same end:
        the app's dispatch gates the delete-scoped verbs (``/archive``,
        ``/unarchive``, ``/delete``) on the capability the mesh vocabulary
        reserves for their effect, and the registrant's seam is the only place
        that knows what this connection resolved. ``None`` = "not said", which
        the gate reads as withheld.
        """
        refusal = self._bridge_ack_refusal(command, args, bridge_ack)
        already_auto = False
        if refusal is not None:
            if not self._already_auto_session_form(args):
                return refusal
            # ALREADY AUTO IS NOT A LOOSENING (design r1 D2 on #4080), the twin
            # of the runtime's rule: the refusal said "auto is still off" while
            # every tool ran without asking. Run the bare report instead, which
            # writes nothing (a session switch would pin a machine-default auto
            # onto this conversation) and names the mode's real provenance.
            args = ""
            already_auto = True
        owner_loop = await self._on_app(asyncio.get_running_loop)
        done: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

        def schedule() -> None:
            task = owner_loop.create_task(
                self._app.run_slash_authoritative(
                    command,
                    args,
                    list(images or []),
                    locality=locality,
                    consumers=consumers,
                    may_loosen=may_loosen,
                    capabilities=capabilities,
                )
            )

            def finish(completed: asyncio.Task[Any]) -> None:
                if completed.cancelled():
                    done.get_loop().call_soon_threadsafe(
                        _set_unless_done, done, None, asyncio.CancelledError()
                    )
                    return
                error = completed.exception()
                done.get_loop().call_soon_threadsafe(
                    _set_unless_done,
                    done,
                    None if error else completed.result(),
                    error,
                )

            task.add_done_callback(finish)

        # Same reason as :meth:`_on_app`: this hop is taken by a follower's
        # ``route_shared_slash``, i.e. from the runtime's loop, and a direct
        # ``call_from_thread`` would park that loop — accept, ``ping`` and
        # heartbeat included — until the app services the enqueue. Bounded by
        # the same budget for the same reason (review round 1, MAJOR 1: an
        # unbounded enqueue answers the client's 15 s timeout with silence).
        # The ``done`` await below stays unbounded ON PURPOSE — it is the
        # producer's own work, and the grant verbs that used to wait on a human
        # now report their outcome as a ``NoticeEvent`` instead.
        try:
            await asyncio.wait_for(
                asyncio.to_thread(self._app.call_from_thread, schedule),
                timeout=_APP_HOP_TIMEOUT_S,
            )
        except (asyncio.TimeoutError, TimeoutError):
            raise TimeoutError(_app_hop_timeout_note()) from None
        result = await done
        if already_auto and isinstance(result, dict):
            # The card keys on ``ok``/``approval_mode``, never the sentence; the
            # bare report carries neither, so add the ones every receipt sends.
            data = result.get("data")
            prior: dict[str, Any] = data if isinstance(data, dict) else {}
            result = {**result, "data": {**prior, "approval_mode": "auto", "ok": True}}
        return result if isinstance(result, dict) else {"kind": "notice", "text": f"ran /{command}"}

    async def adopt_aside(self, messages: list[dict[str, Any]]) -> AckDetail:
        """Fork a follower's aside exchange into the authoritative conversation.

        Carries the session's ``adopt_state`` on the ack exactly as the
        headless owner's handle does (decision D4).
        """
        from local_operator.harness.types import Message

        parsed = [Message.model_validate(message) for message in messages]
        session = self._session()
        owner_loop = await self._on_app(asyncio.get_running_loop)
        future = asyncio.run_coroutine_threadsafe(session.adopt_aside(parsed), owner_loop)
        state = await asyncio.wrap_future(future) or "applied"
        self._refresh_state()
        if state == "queued":
            detail = f"queued {len(parsed) // 2} aside exchange(s) for the end of this turn"
        else:
            detail = f"forked {len(parsed) // 2} aside exchange(s) into the chat"
        return AckDetail(detail, {}, {"adopt_state": state})

    def cancel_subagents_count(self) -> int:
        """Cancel every running subagent on the runtime; return the REAL count."""
        session = self._session()
        cancel = getattr(session, "cancel_subagents", None)
        if not callable(cancel):
            return 0
        result = cancel("interrupted")
        stopped = result if isinstance(result, int) else 0
        self._refresh_state()
        return stopped

    async def new_conversation(self) -> str:
        def apply() -> None:
            self._app._run_slash_command("/new")

        await self._on_app(apply)
        # /new rebuilds the session; the seed's identity fields change with it.
        await self.refresh()
        return "new conversation"

    async def resume_session(self, session_id: str) -> str:
        def apply() -> None:
            self._app._run_slash_command(f"/resume {session_id}")

        await self._on_app(apply)
        await self.refresh()
        return f"resumed {session_id}"

    async def profile_action_status(
        self,
        *,
        action_id: str,
        receipt_id: str,
        profile_kind: str,
        profile_name: str,
        tool_call_id: str,
    ) -> ProfileActionReply:
        identity = dict(
            action_id=action_id,
            receipt_id=receipt_id,
            profile_kind=profile_kind,
            profile_name=profile_name,
            tool_call_id=tool_call_id,
        )

        async def read():
            session = self._session()
            client = getattr(session, "_client", None)
            if client is not None:
                return await client.profile_action_status(**identity)
            return session._profile_actions.status(**identity)

        return await self._on_app(read)

    async def approval_answer(
        self, request_id: str, approved: bool, remember: bool
    ) -> str | ProfileActionReply:
        """Settle the host's real ApprovalPrompt from another front end.

        The prompt's ``resolve`` is idempotent and runs on Textual's loop, so
        terminal, phone and follower answers share one arbitration point. A
        stale request id is rejected rather than applied to the next prompt.
        """

        if request_id.startswith("prv_"):
            if remember:
                raise ValueError("receipt actions never enable session approval")

            async def activate():
                session = self._session()
                client = getattr(session, "_client", None)
                if client is not None:
                    return await client.profile_revert(request_id, approved=approved)
                return await asyncio.to_thread(
                    session._profile_actions.activate, request_id, approved=approved, remember=False
                )

            return await self._on_app(activate)

        def settle() -> str:
            prompt = self._app._approval
            if (
                prompt is None
                or prompt.answered
                or getattr(prompt, "_mobile_request_id", "") != request_id
            ):
                raise ValueError("that approval is no longer waiting")
            prompt.resolve(approved, answer="y" if approved else "n")
            if not prompt.answered:
                # A clipped Allow opens a local review, not an answer. A wire
                # success leaves attached clients waiting for a pending-card
                # clear that cannot happen yet. Use their existing error path.
                from local_operator.session.errors import ApprovalDetailReviewRequired

                raise ApprovalDetailReviewRequired()
            return "approved" if approved else "denied"

        return await self._on_app(settle)

    async def ask_answer(
        self,
        request_id: str,
        value: str,
        question_index: int | None = None,
        by: str = UNVERIFIED_SURFACE,
    ) -> str:
        """Answer the CURRENT question of a live TUI ask picker from the phone.

        Called on the registrant/daemon loop, so the whole resolve hops ONTO
        the Textual loop via :meth:`_on_app`: the pending-map read, the
        single-winner guard, and the picker advance/settle all run there,
        against the one loop that also mounts and settles the card. That is
        what makes the race safe without locking — by the time this callback
        runs, either the picker is still live (answer it) or the terminal
        already answered (``settled`` is set / the entry is gone).

        Multi-question asks advance question-by-question (U1). A phone answer
        drives the picker's own :meth:`AskPickerScreen.answer_current`, the
        external-answer twin of the terminal's Enter: it records this question's
        answer and either advances the SAME picker to the next question — in
        which case we RE-PROJECT the new current question so the phone shows it
        — or, on the last question, settles the whole card. Settling resolves
        the very future ``request_user_choice`` awaits, so the terminal screen
        also comes down and the tool call returns the full answer map.

        ``question_index`` is the question the phone was DISPLAYING when the user
        tapped. It is the U8 guard, mirroring the composer path's
        ``_HeldAnswerKey.question_index``: a multi-question picker advances (and
        the phone re-projects) between answers, so a tap already in flight when
        a terminal advance lands must NOT be recorded against the question that
        moved into its place. We refuse when it no longer matches the picker's
        live index rather than misattribute the value; the phone then repaints
        to the current question from the re-projection. ``None`` (an older
        client) skips the check and answers the current question, the pre-guard
        behaviour.

        Race message (U4): if the terminal (or a stop/teardown) already settled
        this card, report that it was "already answered on the terminal" — a
        human, reconciling message rather than the developer-worded "no longer
        waiting", so the phone user learns a different answer won rather than
        seeing the card silently vanish.
        """

        def resolve() -> str:
            # THE LEGACY MIRROR, FIRST (design §4): a queued ask is also
            # projected as today's per-question card for one release, and an old
            # client answers it with THIS op under the synthetic id
            # ``"<ask_id>.<qidx>"``. The TUI mounts no picker for a queued ask
            # -- the queue returns a receipt -- so a mirrored id resolves onto
            # the queue rather than onto the (empty) ``_ask_pending`` map.
            # ``None`` is "not a mirrored id" and everything below runs
            # unchanged.
            # ``by`` is the runtime-stamped label (``mirror`` only for a
            # connection that proved the operator capability); see
            # ``asks/surfaces``.
            mirrored = self._mirror_ask_answer(request_id, value, by=by)
            if mirrored is not None:
                return mirrored
            card = self._ask_pending.get(request_id)
            if card is None:
                raise ValueError("that question was already answered on the terminal")
            # The terminal may have settled this card in the window before its
            # unmount cleared our mapping. ``settle`` is idempotent, but a
            # second answer must not report success for a choice the terminal
            # actually made — refuse and let the phone show the real outcome.
            if getattr(card, "settled", False):
                raise ValueError("that question was already answered on the terminal")
            # U8 guard: the phone answered whatever question it was showing, but
            # the terminal may have advanced the card since. Answering against a
            # moved-on question would key the value to the WRONG question, so
            # refuse and let the re-projection repaint the phone to the current
            # one.
            if question_index is not None:
                live_index = int(getattr(card, "question_index", 0) or 0)
                if live_index != question_index:
                    raise ValueError("that question moved on — here is the current one")
            # answer_current takes the chosen text for the CURRENT question:
            # for options that is the tapped label, for free-text/secret the
            # typed value. An empty value means "nothing chosen" (settles with
            # None on Q0, keeps partials past it) — parity with serving.py.
            settled = card.answer_current([value] if value else [])
            if settled:
                return "answered"
            # The picker advanced to the next question; project it so the phone
            # follows to Q2..Qn instead of thinking it is done. (The picker also
            # posts QuestionAdvanced, which re-projects too — this is the
            # immediate, deterministic path; the message is belt-and-suspenders
            # for terminal-driven advances.)
            self._project_ask_question(request_id, card)
            return "answered"

        return await self._on_app(resolve)

    def _mirror_ask_answer(
        self, request_id: str, value: str, *, by: str = UNVERIFIED_SURFACE
    ) -> str | None:
        """Answer a queued ask through the legacy mirrored card id, or ``None``.

        ``None`` is "not a mirrored id" — the ordinary case, where the caller
        falls through to the live picker exactly as before. An EMPTY value is
        today's Esc, so it declines the ask rather than recording a blank
        answer; the same tap must mean the same thing on both paths.

        Called from inside ``ask_answer``'s ``_on_app`` hop, so the queue's
        answer and the repaint it implies (``_publish_pending_gate`` reads the
        fold) happen on the one loop that also settles the widget's state --
        the same reason the picker half runs there, and the reason a mirrored
        answer cannot interleave with a real card settling.
        """
        from local_operator.asks import store as ask_store

        parsed = ask_store.parse_mirror_request_id(request_id)
        if parsed is None:
            return None
        ask_id, question_index = parsed
        session = self._session()
        queue = session.ask_queue() if hasattr(session, "ask_queue") else None
        if queue is None:
            raise ValueError("this session's runtime predates queued asks")
        record = queue.find(ask_id)
        if record is None:
            raise ValueError("that question was already answered on the terminal")
        if not value:
            # An EMPTY value is today's Esc and settles the WHOLE ask: a decline
            # is not a step of the multi-step flow.
            outcome = session.decline_ask(ask_id, by=by)
            if not outcome.get("ok"):
                raise ValueError(str(outcome.get("error") or "the decline was refused"))
            return "declined"
        questions = list(record.get("questions") or ())
        if not 0 <= question_index < len(questions):
            raise ValueError("that question was already answered on the terminal")
        key = str(questions[question_index].get("id") or "")
        # THE LEGACY PATH IS INCREMENTAL (design §4, A2 addendum), and it is the
        # same bridge the runtime uses so a mirror answered through the terminal's
        # registrant settles exactly as one answered through the runtime: one
        # question per tap into the queue's draft, one atomic write on the last.
        outcome = session.answer_ask_question(ask_id, key, [value], by=by)
        if not outcome.get("ok"):
            raise ValueError(str(outcome.get("error") or "the answer was refused"))
        if not outcome.get("settled"):
            total = len(questions)
            waiting = len(outcome.get("waiting") or ())
            return f"answered {total - waiting} of {total}; the next question is on the card"
        return "answered"

    async def refresh(self) -> None:
        """Re-seed identity fields after /new, /resume, /model, /rename."""
        session = self._session()
        self._projection.session_id = session.session_id
        self._fold.set_state(
            conversation_name=getattr(session, "conversation_name", "") or None,
            cwd=str(_session_cwd(session)),
        )
        self._refresh_state()
        self._refresh_todos()
        # A command may have started or stopped a turn (prompt, abort, /new,
        # /resume). Command boundaries are safe to reconcile from the session
        # flag: no terminal event is mid-flight here, unlike the per-event
        # path. See ``_reconcile_streaming``.
        self._reconcile_streaming()

    # -- approval / ask mirroring ---------------------------------------------

    def note_approval_pending(self, card: Any) -> None:
        """Project the host's real approval prompt to v4 followers.

        The request id is stored on the prompt itself because approvals are
        serialized and the prompt is the one arbitration object every answer
        route ultimately resolves. The phone also sees this projection, gaining
        parity rather than a second approval-specific channel.
        """
        request_id = secrets.token_hex(8)
        setattr(card, "_mobile_request_id", request_id)
        self._project_approval(card, request_id)

    def note_approval_relatched(self, card: Any) -> None:
        """Re-publish a projected card as latched, on its SAME request id.

        Called when the session latches while ``card`` is parked (security r7
        lead on #3796): followers rebuilt it from the clean projection and kept
        offering its ``S``/``G`` escapes. The id is kept so an answer from a
        follower still resolves this prompt. A card never projected (no id) or
        already settled off the projection is left alone.
        """
        request_id = str(getattr(card, "_mobile_request_id", "") or "")
        if not request_id:
            return
        state = getattr(self._session(), "frontend_state", None)
        pending = getattr(state, "pending_gate", None)
        if pending is None or pending.request_id != request_id:
            return
        self._project_approval(card, request_id)

    def _project_approval(self, card: Any, request_id: str) -> None:
        # The Team Bridge flags and notice, exactly as a runtime-owned gate
        # projects them (``serving.py`` push_pending; review S-62). The TUI
        # paints its notice as a widget row, not in the description, so the
        # follower detail gains the prefix here alongside structured
        # ``bridge_notice`` and canonical gate descriptors.
        latched = getattr(card, "bridge_latched", False) is True
        description = str(getattr(card, "description", "") or "")
        notice = ""
        if latched:
            from local_operator.harness.bridge_egress import bridge_card_notice

            notice = bridge_card_notice(self._session())
        self._publish_pending_gate(
            approval_pending_request(
                request_id=request_id,
                title=str(getattr(card, "tool_name", "") or "tool approval"),
                description=description,
                taint_raised=getattr(card, "taint_raised", False) is True,
                bridge_latched=latched,
                bridge_notice=notice,
            )
        )

    def note_approval_settled(self, card: Any) -> None:
        """Remove exactly this prompt's projected approval, on every exit path."""
        request_id = str(getattr(card, "_mobile_request_id", "") or "")
        if not request_id:
            return
        state = getattr(self._session(), "frontend_state", None)
        pending = getattr(state, "pending_gate", None)
        if pending is not None and pending.request_id == request_id:
            self._publish_pending_gate(None)

    def note_ask_pending(self, card: Any) -> None:
        """Project a freshly mounted TUI ask picker to the phone as an
        answerable card.

        Called on the Textual loop from ``OperatorApp.request_user_choice``
        immediately after the picker mounts, so the card sits on its first
        question. Touching ``_fold`` here is safe: fold mutations are
        synchronous and only ``_notify`` crosses threads (the registrant
        coalesces the push onto its own loop).

        A ``token_hex`` request id (serving.py's scheme); the card's CURRENT
        question is what gets projected — with its options + descriptions (U3),
        the ``secret`` flag (D1/U2, never the value), and the question position
        for the "N of M" header (U1). A multi-question ask re-projects its next
        question from :meth:`ask_answer` as the picker advances.
        """
        # Public property, not the private ``_questions`` list (UX minor-2): at
        # mount ``card.question`` IS the first question, and reading through the
        # property keeps this bridge off the widget's internals.
        if getattr(card, "question", None) is None:
            return
        request_id = secrets.token_hex(8)
        self._ask_pending[request_id] = card
        # Parity with serving.py's gate: log when more than one question rides a
        # single card, so the operator can see a multi-part ask went to the
        # phone (UX minor-1).
        total = self._question_total(card)
        if total > 1:
            logger.info("mobile tui ask: %d questions, projecting question-by-question", total)
        self._push_current_question(request_id, card)
        self._publish_pending_gate(self._fold.projection.pending)
        if self._on_projection is not None:
            self._on_projection()

    def note_ask_advanced(self, card: Any) -> None:
        """Re-project a picker that advanced to its next question, by ANY route.

        Called on the Textual loop from ``OperatorApp`` when the picker posts
        ``QuestionAdvanced`` — a terminal Enter as well as a phone-routed
        answer. Re-projecting on the TERMINAL advance is what closes U8: without
        it the phone kept showing the previous question after the terminal
        moved on, and a tap there resolved against the question the terminal had
        advanced to. Card-scoped and idempotent: a card the handle never
        projected (or one already settled/popped) is a no-op.
        """
        request_id = self._request_id_for_card(card)
        if request_id is None:
            return
        self._project_ask_question(request_id, card)

    def _project_ask_question(self, request_id: str, card: Any) -> None:
        """Re-project the picker's now-current question after it advanced.

        The push model is snapshot/repaint, so replacing the pending card with
        the current question is all it takes for the phone to follow from Q1 to
        Q2..Qn (U1/U8). Same-id push (``set_pending`` semantics via pop+push) so
        the card updates in place rather than stacking, and a mid-ask reconnect
        snapshots the CURRENT question because the fold now holds it."""
        self._fold.pop_pending(request_id)
        self._push_current_question(request_id, card)
        self._publish_pending_gate(self._fold.projection.pending)
        if self._on_projection is not None:
            self._on_projection()

    def _push_current_question(self, request_id: str, card: Any) -> None:
        """Push the card's CURRENT question onto the fold as the pending ask.

        The one construction seam, shared by the mount and the advance, built
        through :func:`ask_pending_request` so the TUI and owned projections
        cannot drift."""
        self._fold.push_pending(
            ask_pending_request(
                request_id,
                card.question,
                question_index=self._question_index(card),
                question_total=self._question_total(card),
            )
        )

    @staticmethod
    def _question_index(card: Any) -> int:
        return int(getattr(card, "question_index", 0) or 0)

    @staticmethod
    def _question_total(card: Any) -> int:
        # ``_questions`` is the only source of the count; the public surface
        # exposes the current index but not the total. Fall back to 1 so a
        # duck-typed test stand-in still projects a coherent single-question
        # header.
        questions = getattr(card, "_questions", None)
        return len(questions) if questions else 1

    def note_title(self, name: str) -> None:
        """Push a title that landed off the event stream.

        Generated titles and provisional stand-ins never emit an AgentEvent,
        so the per-event refresh never sees them. The TUI calls this the
        moment the band updates so the phone's header and list follow.
        """
        label = (name or "").strip()
        self._fold.set_state(conversation_name=label or None)
        if self._on_projection is not None:
            self._on_projection()

    def note_ask_settled(self, card: Any) -> None:
        """Clear the phone card for a TUI ask picker that just came down.

        Called on the Textual loop from ``request_user_choice``'s finally block,
        so it covers EVERY settle route — a terminal answer, Escape, a
        cancelled tool call, and teardown — with one seam. Card-scoped and
        idempotent: it pops exactly the request this card was projected under,
        so a settle can never clear a sibling and a second call is a no-op.
        """
        request_id = self._request_id_for_card(card)
        if request_id is None:
            return
        self._ask_pending.pop(request_id, None)
        self._fold.pop_pending(request_id)
        self._publish_pending_gate(None)
        if self._on_projection is not None:
            self._on_projection()

    def _ask_state_changed(self, rows: Any, outstanding_count: Any) -> None:
        """The session's ask fold moved: re-front the mirror and repaint.

        The session-side twin of the runtime handle's sink. Installing the fold
        ends in ``_sync_pending``, so the mirrored card (design §4) is refreshed
        by the same call that changed the ask list, and the repaint the phone
        sees is the one carrying it. The count is the runtime's outstanding tally
        (open asks; a timed-out one is settled, #2388), passed through verbatim.
        """
        try:
            self._fold.set_asks(list(rows) if rows is not None else None, outstanding_count)
        except Exception:  # noqa: BLE001 -- a repaint is never worth a turn
            logger.debug("ask: could not install the wire fold", exc_info=True)
        self._publish_pending_gate(self._fold.projection.pending)
        if self._on_projection is not None:
            self._on_projection()

    def _publish_pending_gate(self, pending: PendingRequest | None) -> None:
        """Publish the host gate into the canonical full-TUI contract.

        ``None`` means "no REAL gate is waiting", which is not the same as "no
        card": while a queued ask is open the fold's projection still fronts its
        mirrored per-question card (design §4), and clearing it here would take
        the ask away from exactly the old desktop clients the mirror exists for.
        Reading the fold rather than the argument is what keeps the two
        publishers' cards identical.
        """
        session = self._session()
        store = getattr(session, "_frontend_state_store", None)
        if store is None:
            return
        if pending is None:
            pending = self._fold.projection.pending
        mode: str | None = None
        provenance: str | None = None
        global_mode: str | None = None
        if pending is not None:
            # This handle publishes on the APP thread (it reads `_app._session`
            # above), so the app's own policy view is the authority for the two
            # keys — the same view the card paints, not a re-derivation here.
            policy = getattr(self._app, "_approval_policy_view", None)
            if callable(policy):
                # `getattr` because a test host / older app may expose a policy
                # view without both fields; an absent half is "not stated".
                view = policy()
                mode = str(getattr(view, "mode", "") or "")
                provenance = str(getattr(view, "provenance", "") or "")
                # The FILE default this pane follows when no override exists;
                # an attached phone needs both halves to say "session Ask;
                # global Auto" without guessing the complement (U4).
                default_auto = getattr(self._app, "_approvals_default_auto", None)
                global_mode = (
                    ("auto" if default_auto else "ask") if default_auto is not None else ""
                )
        payload = (
            stamp_gate_payload(
                pending,
                approval_mode=mode,
                approval_provenance=provenance,
                approval_global_mode=global_mode,
            )
            if pending is not None
            else None
        )
        # ``pending_gates`` holds ONLY real blocking gates (approvals or live
        # ask pickers), never a queued-ask legacy mirror fronted on
        # ``pending_gate`` for older clients.
        is_blocking = False
        if pending is not None:
            if pending.kind == "approval":
                is_blocking = True
            elif pending.kind == "ask":
                from local_operator.asks import store as ask_store

                is_blocking = ask_store.parse_mirror_request_id(pending.request_id) is None
        rows = [payload] if (is_blocking and payload is not None) else []
        store.mutate(
            pending_gate=payload,
            pending_gates=rows,
            pending_gates_total=len(rows),
            pending_gates_truncated=None,
        )

    def _request_id_for_card(self, card: Any) -> str | None:
        for request_id, pending_card in self._ask_pending.items():
            if pending_card is card:
                return request_id
        return None

    # -- internals ---------------------------------------------------------------------

    async def _on_app(
        self,
        fn: Callable[[], Any],
        *,
        budget: Any = _BUDGET_FROM_CONSTANT,
    ) -> Any:
        """Run ``fn`` on the Textual thread and await its result, BOUNDED —
        and WITHOUT parking the runtime's loop on the way there.

        ``call_from_thread`` does not merely enqueue: it ENQUEUES AND THEN
        BLOCKS until Textual runs the callback. Called directly from this
        coroutine, that blocking enqueue happens on whichever thread is awaiting
        us — and for a TUI-hosted runtime that thread is the runtime's own
        event loop, so the loop stops accepting connections, stops answering
        ``ping``, stops pushing projections and stops writing the heartbeat for
        as long as the app is busy. Measured on 2026-09-18 (a real
        ``OperatorApp`` + ``RuntimeServer(kind="tui")``, the app loop held with
        a synchronous ``time.sleep``): with one client registered, the control
        thread sat inside this function's enqueue for 49.6 s while the app was
        held 50.5 s; a fresh dial got no welcome within 20 s (and the client's
        own ``ACK_TIMEOUT_S`` is 15 s), and the discovery record's heartbeat
        crossed the 45 s timeout into ``wedged`` at hold+43 s, peaking at
        52.5 s — on a pid that was alive and idle. With NO client registered the
        same 20 s hold was harmless (beat 5.1 s, ``live``), which is what
        identifies the hop — not a slow turn — as the cause.

        ``asyncio.to_thread`` is what puts the blocking enqueue INSIDE the
        bound: the runtime's loop only awaits the worker thread, so it stays
        runnable and keeps serving every OTHER connection and its own loops
        while this one hop waits. The pattern is the same one already used two
        modules away for the viewer-resume hop (``tui/app.py``: "`to_thread` is
        what puts the blocking enqueue INSIDE the bound").

        THE BOUND, AND WHAT IT DOES NOT DO. The wait here is bounded by ONE
        budget of :data:`_APP_HOP_TIMEOUT_S` covering the whole hop — the
        blocking enqueue AND the callback's awaited result. That is a
        correction of what this docstring said in review round 1 (MAJOR 1): the
        first version claimed the pre-existing ``wait_for`` around the *future*
        had "become a real bound", which it could not, because
        ``call_from_thread`` returns only once Textual has RUN the callback —
        so the ENQUEUE await is what has to sit inside the bound, and the
        future-await that follows is only the scheduling tail. It still does
        not RECALL an enqueue that is already parked: Textual cannot cancel a
        queued callback, so on expiry the callback runs anyway on the app loop
        and ``_set_unless_done`` drops its result. What expires is how long
        THIS caller waits — what a stuck app produces is an error the caller
        can report, instead of a wedge it waits out forever. The residual cost
        is one parked worker thread per expired hop until the app drains its
        queue, bounded by the executor's own ``max_workers``; before this
        change that same wait was paid by the runtime's loop instead, taking
        the control socket down with it.

        AN AWAITABLE RESULT IS AWAITED (review round 1, U1). Several callbacks
        handed to this method are async on the session
        (``refresh_attention``, ``acknowledge_attention``, ``record_shell``),
        so ``fn()`` returns a coroutine OBJECT. Handing that back as the answer
        is not a harmless no-op: it stored a coroutine in
        ``Projection.attention``, after which every projection push failed to
        serialize — the FIRST viewer was dropped the moment a SECOND dialled
        (reproduced by UX round 1 over a real socket with the product's own
        attach clients, and identically at 2484cfa4, which is what marks it
        pre-existing rather than new here), and ``record_shell``'s write silently
        never ran at all. An awaitable result is therefore scheduled as a task ON
        the app loop and this caller is settled with ITS result.

        ``budget=None`` MEANS NO BUDGET, and it is for the one caller that is
        not a client waiting for an answer: the canonical frontend bind
        (:meth:`subscribe_frontend`, reached from the runtime's
        ``_serve_frontend_sync``). See that method for why an interactive budget
        must not apply there — UX round 2 measured what applying it costs
        (a viewer welcomed in 0.00 s and then killed at exactly 10.01 s because
        the terminal was busy, with the product reporting its session as dead).
        """
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()

        def settle(value: Any, error: BaseException | None) -> None:
            loop.call_soon_threadsafe(_set_unless_done, future, value, error)

        def expired(error: BaseException | None = None) -> TimeoutError:
            """Give up on this hop, and DISARM the answer slot on the way out.

            Marking the future done is what makes a late result safe: the callback
            runs anyway (Textual cannot cancel a queued one), and
            ``_set_unless_done`` releases anything IT owns rather than stashing an
            unread value — see ``_release_orphan_result`` for the subscription
            that leaked without this. All three expiry paths go through here so
            none of them can forget.
            """
            if not future.done():
                future.cancel()
            return TimeoutError(_app_hop_timeout_note())

        def wrapped() -> None:
            # RUNS ON THE APP LOOP: ``call_from_thread`` invokes it there, so
            # ``get_running_loop()`` below is Textual's loop and a task created
            # on it runs the callback on the thread that owns the widgets.
            try:
                result = fn()
            except Exception as exc:  # noqa: BLE001 — the error IS the answer
                settle(None, exc)
                return
            if not inspect.isawaitable(result):
                settle(result, None)
                return

            def finish(completed: asyncio.Task[Any]) -> None:
                # HELD UNTIL IT LANDS, like every other task this file keeps a
                # reference to (``_detail_tasks``, ``_stop_hop_task``): an
                # unreferenced task can be collected mid-await, and this one
                # carries the ANSWER the caller is waiting for — losing it would
                # leave the hop parked to its deadline. Mutated only on the app
                # loop (``wrapped`` and this callback both run there).
                self._late_hop_tasks.discard(completed)
                if completed.cancelled():
                    settle(None, asyncio.CancelledError())
                    return
                error = completed.exception()
                settle(None if error else completed.result(), error)

            task = asyncio.ensure_future(result)
            self._late_hop_tasks.add(task)
            task.add_done_callback(finish)

        # ``fn`` still runs on the Textual loop — only the WAIT moved off this
        # one. That distinction is load-bearing: the admission sections these
        # callbacks perform (``CommandReservations.reserve`` and friends) are
        # documented as "mutated only on the session runtime's loop", and the
        # runtime's loop here IS Textual's, so they must keep running there.
        if budget is _BUDGET_FROM_CONSTANT:
            budget = _APP_HOP_TIMEOUT_S
        if budget is None:
            # No deadline at all: the caller is background setup, not a client.
            await asyncio.to_thread(self._app.call_from_thread, wrapped)
            return await future
        deadline = loop.time() + budget
        try:
            await asyncio.wait_for(
                asyncio.to_thread(self._app.call_from_thread, wrapped),
                timeout=budget,
            )
        except (asyncio.TimeoutError, TimeoutError):
            raise expired() from None
        remaining = deadline - loop.time()
        if remaining <= 0:
            # The enqueue answered, but there is nothing left of the budget for
            # the callback's own result — the same failure, reported the same
            # way rather than as a second full wait.
            raise expired()
        try:
            # THE THIRD EXPIRY PATH, and it needs the same name as the other two
            # (review round 2, MINOR 1). Without this, an enqueue serviced inside
            # the budget whose callback then did not resolve in what remained
            # raised a bare ``TimeoutError`` with an EMPTY message — reproduced
            # with a 0.3 s budget, and it is the one shape a caller cannot act
            # on, because the sentence naming the busy terminal is the whole
            # difference between "retry when it settles" and a mystery.
            return await asyncio.wait_for(future, timeout=remaining)
        except (asyncio.TimeoutError, TimeoutError):
            raise expired() from None

    def _cancel_detail_tasks(self) -> None:
        for task in self._detail_tasks.values():
            task.cancel()
        self._detail_tasks.clear()
        self._detail_generations.clear()
        self._detail_fingerprints.clear()

    def _warm_subagent_details(self) -> None:
        """Adopt restored descendants without delaying the initial projection."""
        comms = getattr(self._session(), "_subagent_comms", None)
        if comms is None:
            return
        for node in comms.nodes():
            if node.session_dir is not None:
                self._invalidate_subagent_detail(node.job_id)

    def _invalidate_subagent_detail(self, job_id: str) -> None:
        """Coalesce child mutations behind one generation-guarded worker."""
        comms = getattr(self._session(), "_subagent_comms", None)
        node = comms.node(job_id) if comms is not None else None
        if node is None or node.session_dir is None:
            return
        self._detail_generations[job_id] = self._detail_generations.get(job_id, 0) + 1
        task = self._detail_tasks.get(job_id)
        if task is None or task.done():
            self._detail_tasks[job_id] = asyncio.create_task(
                self._hydrate_subagent_detail(job_id),
                name=f"mobile-detail-{job_id}",
            )

    async def _hydrate_subagent_detail(self, job_id: str) -> None:
        """Hydrate only the invalidated child, repeating once if it moved."""
        try:
            while True:
                generation = self._detail_generations.get(job_id, 0)
                comms = getattr(self._session(), "_subagent_comms", None)
                node = comms.node(job_id) if comms is not None else None
                if comms is None or node is None or node.session_dir is None:
                    return
                session_dir = str(node.session_dir)
                try:
                    result = await asyncio.to_thread(_load_subagent_detail, session_dir)
                except _DetailChangedDuringHydration:
                    # Appends and atomic compaction can overlap a worker read.
                    # Retry in this same coalesced task so no later event is
                    # required to recover the newest stable generation.
                    await asyncio.sleep(0)
                    continue
                if generation != self._detail_generations.get(job_id):
                    continue
                current = comms.node(job_id)
                if current is None or str(current.session_dir) != session_dir:
                    return
                fingerprint, todos = result
                if self._detail_fingerprints.get(session_dir) != fingerprint:
                    self._detail_fingerprints[session_dir] = fingerprint
                    # The transcript is NEVER placed on the wire (it is fetched
                    # lazily from /history), so only ``todos`` is hydrated here.
                    # Passing ``[]`` keeps the fold's signature stable while
                    # avoiding the child-history fold that would only be
                    # discarded (once here, and again on the /history fetch).
                    if self._fold.set_subagent_hydrated_details(job_id, [], todos):
                        if self._on_projection is not None:
                            self._on_projection()
                return
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - child detail is additive
            logger.debug("mobile child-detail hydration failed", exc_info=True)
        finally:
            task = self._detail_tasks.get(job_id)
            if task is asyncio.current_task():
                self._detail_tasks.pop(job_id, None)

    def _refresh_state(self, *, roster: bool = True) -> None:
        session = self._session()
        self._fold.set_effective_identity(effective_owner_identity(session))
        self._fold.set_state(
            model_label=_effective_label(session),
            model_selector=_selector(session),
            effort=_current_effort(session),
            effort_ladder=_ladder(session),
            # Re-read the title on every push: it is generated in the
            # background and lands (session.set_conversation_name) AFTER the
            # projection was first built, so seeding it once at startup leaves
            # the phone on "untitled" forever. Cheap attribute read; the fold
            # already bumps the epoch only when something actually changed.
            conversation_name=getattr(session, "conversation_name", "") or None,
            # NOTE: ``streaming`` is deliberately NOT set here. This runs after
            # EVERY folded event, and the session flips ``is_streaming`` to
            # False only in the turn's ``finally`` block -- AFTER the
            # ``AgentEndEvent`` has already been emitted and folded. Reading
            # the still-True flag on that terminal event overwrote the fold's
            # correct ``streaming=False`` with True, and because the end event
            # is the last event of the turn, no later push ever corrected it:
            # the phone stayed pinned to "in progress" forever. The fold's own
            # lifecycle events are authoritative for ``streaming``;
            # ``_reconcile_streaming`` covers attach and command boundaries.
        )
        # The spend + context glance: the same read the serving handle's
        # ``_refresh_state`` makes, off the same canonical store, so the two
        # hosts' projections cannot disagree about a figure. See that site for
        # why the reads go through ``read_field`` + ``spend_context_copy``
        # rather than ``session.frontend_state`` (the whole-state deep copy)
        # and why ``observe_event`` ordering upstream makes this fresh.
        store = getattr(session, "_frontend_state_store", None)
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
        # ``roster=False`` is the model/effort switch's call: the child roster
        # does not depend on the parent's model, and this registry pass is the
        # part of the refresh that grows with the roster. Every folded event
        # still runs it (the handler's call), so the roster stays current.
        comms = getattr(session, "_subagent_comms", None) if roster else None
        if comms is not None:
            self._fold.set_subagent_details(comms)

    def _reconcile_streaming(self) -> None:
        """Seed/align ``streaming`` from the session flag at attach and command
        boundaries, delegating the safety rule to ``ProjectionFold`` (which
        owns lifecycle authority and ignores the flag once it has folded a
        turn-terminal event -- see ``ProjectionFold.reconcile_streaming``).

        Deliberately NOT called from the per-event handler: the fold's own
        lifecycle events own ``streaming`` there.
        """
        try:
            session = self._session()
        except RuntimeError:
            return
        self._fold.reconcile_streaming(bool(getattr(session, "is_streaming", False)))

    def _refresh_todos(self) -> None:
        try:
            from local_operator.tools.builtin import TODO_STORE

            self._fold.set_todos(list(TODO_STORE.get(self._session().session_id, [])))
        except Exception:  # noqa: BLE001
            logger.debug("mobile todo refresh failed", exc_info=True)


def _release_orphan_result(value: Any) -> None:
    """Release a hop result that arrived after its caller gave up.

    An expired hop leaves its callback RUNNING — Textual cannot cancel a queued
    callback — so the value it eventually produces has no owner: the caller has
    already unwound. For most callbacks that is harmless, because the value is a
    dict the garbage collector takes. For the one that is not, the canonical
    frontend bind, the value is a live FRONTEND SUBSCRIPTION: dropping it leaves
    the session pushing canonical state at a subscriber for the life of the app.
    That is the leak UX round 2 measured — one per timed-out bind, compounding
    with each redial (baseline subscribers 2 → 3, and it stayed 3 after the
    viewer closed).

    Releasing a subscription nobody received is always correct, and it is the
    same rule the runtime applies on its side of the hop
    (``RuntimeServer._release_when_landed``). Probing for ``unsubscribe`` rather
    than naming ``FrontendSubscription`` keeps this file free of a session-layer
    import for one call, and the only results that carry one are subscriptions.
    """
    unsubscribe = getattr(value, "unsubscribe", None)
    if not callable(unsubscribe):
        return
    try:
        unsubscribe()
    except Exception:  # noqa: BLE001 — releasing must never break the hop
        logger.debug("a late hop result could not be released", exc_info=True)


def _set_unless_done(
    future: "asyncio.Future[Any]", value: Any, error: BaseException | None
) -> None:
    if future.done():
        # THE CALLER IS GONE. Settling is impossible, so the value is dropped —
        # but anything IT owns has to be released first, or the drop is a leak.
        # See ``_release_orphan_result`` for the measured shape.
        _release_orphan_result(value)
        return
    if error is not None:
        future.set_exception(error)
    else:
        future.set_result(value)


class _DetailChangedDuringHydration(RuntimeError):
    """Worker result became stale while its transcript was being read."""


def _load_subagent_detail(
    session_dir: str,
) -> tuple[tuple[int, int], list[dict[str, Any]]]:
    """Read one child's todos in a worker and return its stable fingerprint.

    Only ``todos`` is hydrated from this path: the child transcript is no longer
    projected on the wire (it blew past the daemon's 1 MB control-frame cap and
    is fetched lazily from ``/api/sessions/{sid}/agents/{job_id}/history``
    instead — see ``ProjectionFold.set_subagent_hydrated_details``). Folding the
    full child history here only to discard it duplicated, per child, the exact
    work the /history endpoint already does on fetch, so it is not built.
    """
    from local_operator.session import compression
    from local_operator.session.transcript import read_latest_custom

    # The fingerprint is of the PHYSICAL source — the archive for a compressed
    # child, stamped with the journal's own mtime — so "did it change during
    # hydration" is still answerable, while the rows come from the resolver.
    path = compression.transcript_source(Path(session_dir))[0]
    before = path.stat()
    # One bounded backward scan instead of a whole ``Transcript`` construction:
    # hydration runs per child per event, and the reader stops at the newest
    # snapshot row rather than decoding everything above it.
    raw_todos = (read_latest_custom(session_dir, "todo_snapshot") or {}).get("items") or []
    after = path.stat()
    # Atomic transcript replacement or an append during hydration invalidates
    # this result; the caller's next child event will request the newer detail.
    fingerprint = (after.st_size, after.st_mtime_ns)
    if (before.st_size, before.st_mtime_ns) != fingerprint:
        raise _DetailChangedDuringHydration("child transcript changed during hydration")
    return fingerprint, raw_todos if isinstance(raw_todos, list) else []


def _session_cwd(session: Any) -> str:
    for attr in ("cwd", "working_directory", "current_working_directory"):
        value = getattr(session, attr, None)
        if value:
            return str(value)
    # The session keeps its cwd on the tool context.
    context = getattr(session, "context", None)
    if context is not None and getattr(context, "cwd", None):
        return str(context.cwd)
    import os

    return os.getcwd()


def _effective_label(session: Any) -> str:
    """``provider/model`` of the model actually serving requests.

    A display that reads ``session.model_label`` (the selection) during a
    provider fallback names a model that is not answering — the stale
    composer chip the phone showed after a quota failover.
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
