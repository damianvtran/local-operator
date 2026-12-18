"""Source-owned work that must outlive a terminal's current presentation.

A session ID alone is insufficient: reconnect/takeover can replace its facade.
The binding token identifies this exact owner-facing incarnation. Widgets do
not belong here; hidden work updates this state and only the current binding
may turn those updates into terminal UI mutations.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from local_operator.session.protocol import SessionProtocol

if TYPE_CHECKING:
    from local_operator.tui.widgets.transcript import NoticeKind


@dataclass
class PendingSend:
    """The painted rows of ONE in-flight send, swappable in place.

    WHY A BOX RATHER THAN THE TUPLE ITSELF. The interaction has one
    ``submitted_blocks`` slot, and two separate facts use it: the submit writes
    the newest send's rows there, and a view rebuild re-authors them (a
    cache-miss replay replaces the tuple with fresh blocks from the new view).
    A worker that captured the tuple at dispatch would lose both properties —
    a later submit would not confuse it, but a rebuild of ITS OWN send would
    strand it on rows that are no longer on screen. So the dispatch captures
    THIS object instead, and the rebuild path mutates ``blocks`` in place: the
    capture follows its send through a re-seed, while a second submit simply
    points the slot at a different box, leaving the first capture intact.
    """

    blocks: "tuple[Any, list[Any]]"


@dataclass
class TurnInteraction:
    provider_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    epoch: int = 0
    operation: int = 0
    open: bool = False
    notified: bool = False
    accrued_cost: float = 0.0
    pending_echoes: list[Any] = field(default_factory=list)
    submitted_draft: SessionDraft | None = None
    #: The transcript rows this surface painted for the prompt currently in
    #: flight — ``(UserBlock, [ImageBlock, ...])`` — held only until the turn
    #: is admitted or refused.
    #:
    #: The echo is painted at SUBMIT, before the worker runs, because a prompt
    #: that appears the instant Enter is pressed is what makes the app feel
    #: answerable. When the send is then REFUSED the row is kept and resolved on
    #: its failure record (the boundary rule): the record's ``blocks`` are what
    #: ``_retire_failed_send_rows`` takes down when a resolution moves the
    #: payload, and this slot is the in-flight send's handle on the same rows.
    #:
    #: A ``PendingSend`` box rather than the tuple, because BOTH the worker that
    #: owns the send and the view-rebuild path address these rows: the worker
    #: captures the box at dispatch (so a second submit cannot steal its
    #: failure) and the rebuild mutates ``.blocks`` in place (so the capture
    #: follows a re-seed). See ``PendingSend``.
    submitted_blocks: PendingSend | None = None
    #: Prompts this surface has sent into a DRAINING runtime's spool, keyed by the
    #: message id the successor will announce them under — the one identity that
    #: survives the handover. This is what backs the row's queued marker (taken
    #: down by that announcement), the recall (Esc addresses the spool row by the
    #: same id) and the "esc takes it back" offer's own answer when the spool has
    #: already released the row. Values are ``_QueuedPrompt`` in ``app.py``; typed
    #: ``Any`` here for the reason ``pending_echoes`` is — this module is imported
    #: by the app and must not import it back.
    queued_prompts: dict[str, Any] = field(default_factory=dict)
    #: Sends whose failure arrived AFTER their row was painted, newest last, one
    #: record per failed row. Under the boundary rule a post-paint failure keeps
    #: its row and is resolved ON this record — ``send again`` replays it, ``edit``
    #: returns the payload through the existing restore funnel — so the record is
    #: the payload's one home once the composer no longer keeps a copy.
    #:
    #: It lives on the interaction for the same reason ``pending_echoes`` does:
    #: a parked source keeps its records, and their notices are projected into
    #: whichever view the conversation has in front — never appended through
    #: another conversation's transcript (the wrong-transcript hazard `_sync_
    #: send_failure_notices` exists to close).
    failed_sends: list["FailedSend"] = field(default_factory=list)
    #: The row that names messages this surface did NOT send (``peek_inbox`` at
    #: a bind), held so it can be taken down when the spool stops holding them —
    #: a state row that is only ever added outlives the state it describes
    #: (design round 2, D7; the same reason ``_retire_unsent_runtime_notice``
    #: exists). ``None`` when it went to the off-screen store instead.
    queued_elsewhere_notice: Any = None
    completion_deferred: bool = False
    settled_child_ids: set[str] = field(default_factory=set)
    waiting_kind: str | None = None
    approvals_denied_epoch: int | None = None


@dataclass
class LoopInteraction:
    running: bool = False
    cancelled: bool = False
    goal: str = ""
    # A stop (even when idle) invalidates a pending tool request, but must
    # not change the worker identity used to release queued turn callbacks.
    revision: int = 0
    state: dict[str, Any] | None = None
    suppress_judge: bool = False
    suppress_completion: bool = False
    worker: Any = None
    operation: int = 0


@dataclass
class ShellInteraction:
    signal: Any = None
    worker: Any = None
    call_id: str = ""
    result: Any = None
    progress: str = ""


@dataclass
class CompactionInteraction:
    active: bool = False
    held_prompt: str = ""
    held_typed: str = ""
    held_images: dict[int, Any] = field(default_factory=dict)
    #: The transcript rows painted for a prompt HELD through a compaction —
    #: the same rows ``turn.submitted_blocks`` names for a direct send, parked
    #: here for the minutes a pass can take.
    #:
    #: A held prompt is dispatched long after the submit that painted it, and
    #: it can be refused exactly like a direct one. Without this the echo was
    #: unreachable on that route: ``submitted_blocks`` was set only past the
    #: compaction branch's ``return``, so the withdrawal found ``None`` and
    #: D3's symptom survived — ``UserBlocks: 2`` with a phantom attachment
    #: after the user follows the refusal's advice (review round 2, MAJOR-3).
    #:
    #: Held ALONGSIDE the text rather than assigned to ``turn.submitted_blocks``
    #: at submit, for the reason the other held fields give: the hold's two
    #: exits are dispatch and hand-back, and both already clear this state in
    #: one tuple swap. Parking it on the turn instead would leave a reference
    #: to torn-down rows behind on the hand-back, which is the stale-reference
    #: hazard ``run_prompt``'s ``finally`` exists to prevent.
    held_blocks: tuple[Any, list[Any]] | None = None
    #: The ``queued — sends when compaction finishes`` notice painted when the
    #: hold took the prompt. Held for the same reason ``held_blocks`` is: the
    #: notice narrates the QUEUE, and the hold's dispatch exit ends that queue
    #: — by then the prompt's own echo is painted right under where the notice
    #: sits, so a row announcing a send that is visibly happening (or, on a
    #: refusal, a send that will never happen) narrates nothing. Without the
    #: reference the notice had no owner and outlived both exits (design round
    #: 3, D15).
    #:
    #: Withdrawn at DISPATCH rather than at the refusal's withdrawal: the
    #: dispatch is the earlier of the two and the notice is wrong from that
    #: moment on whichever path follows, so one removal point covers both. The
    #: hand-back clears the reference without removing the block — its
    #: ``clear_blocks()`` tears the whole view down anyway. (The queued-STEER
    #: notices are restated to a past-tense receipt instead of removed; that is
    #: right for them because a steer paints no row of its own and the restated
    #: notice is its only receipt. A held prompt paints its own ``UserBlock``,
    #: so the message itself is the receipt and the queued row has nothing
    #: left to say on either path.)
    held_notice: Any = None
    accepted_message_id: str = ""
    accepted_draft: SessionDraft | None = None


@dataclass
class SessionAccounting:
    total: float = 0.0
    child_costs: dict[str, float] = field(default_factory=dict)
    is_floor: bool = False


@dataclass
class SessionNaming:
    requested: bool = False
    provisional: str = ""
    generation: int = 0
    checked_at: float = 0.0
    last_titled_turn_count: int = 0
    refresh_count: int = 0
    pending_text: str = ""
    #: Opener of a first-name attempt that ended in the Tier 3 opener fallback
    #: (or with no title at all). A fallback is a STORE, so it releases every
    #: other retry latch — a once-only latch stays spent and ``pending_text``
    #: was cleared on the store — and the session would wear an opener quote
    #: forever. This is the single-shot self-heal the NEXT COMPLETED TURN
    #: spends, re-running the acceptance pipeline once to upgrade the quote to
    #: a generated title. In-memory like its siblings; a reload cancels naming
    #: and clears it (see ``OperatorApp._cancel_naming_attempt``).
    heal_text: str = ""


@dataclass
class SessionDraft:
    text: str = ""
    attachments: dict[int, Any] = field(default_factory=dict)
    selection: Any = None
    shell_mode: bool = False
    focus_id: str = ""
    scroll_anchor_id: str = ""
    scroll_anchor_part: int = 0
    scroll_offset: int = 0
    following_tail: bool = True
    aside: Any = None
    aside_main_text: str | None = None
    aside_main_images: dict[int, Any] = field(default_factory=dict)
    aside_main_shell_mode: bool = False
    approve_all: bool | None = None
    #: The SCOPE of ``approve_all`` (team-bridge-egress.md: "Grants", S-57).
    #: Provenance only since #3928: the Team Bridge latch honours both scopes
    #: alike, so the post-latch ``approve_granted_while_latched`` stamp that
    #: rode beside it is gone (an older overflow-parked draft carrying it is
    #: decoded without it).
    #: ``"global"`` only when the TUI adopted the machine default with no
    #: conversation record; every other writer (``A``, the card's ``S``, a
    #: typed ``/approvals auto``, a record read back) is ``"session"``. The
    #: default is the fail-closed decode: an undetermined scope is a session
    #: grant.
    approve_scope: str = "session"
    #: A fresh inherited Auto is not an explicit machine or session choice.
    approve_implicit_local: bool = False
    #: Whether THIS conversation's approval card ``G`` set the machine default
    #: to auto. In the issuing conversation that counts as a session grant, as
    #: the desktop's "All sessions" already does (review S-61): a later
    #: adoption of the global default here keeps ``session`` scope, so a ``G``
    #: pressed before the latch stops covering calls after it. Cleared by any
    #: move back to ask.
    approve_global_issued_here: bool = False
    recoveries: list[SessionDraft] = field(default_factory=list)
    notices: list[tuple[str, NoticeKind]] = field(default_factory=list)
    #: Prompt-history recall position and the draft it displaced, so Up in
    #: one session and Down after switching back lands on THAT session's
    #: draft rather than whatever the shared editor stashed last. In-memory
    #: only: a switch is what needs it, not a restart.
    history_index: int | None = None
    history_stash: str = ""
    history_stash_attachments: dict[int, Any] = field(default_factory=dict)


@dataclass
class FailedSend:
    """One painted message whose send failed AFTER its row was painted.

    THE BOUNDARY RULE this record implements, stated once: a failure raised
    before the row was painted keeps the text in the composer and paints
    nothing; a failure raised after keeps the row and gets ``send again`` /
    ``edit`` on a notice below it. This supersedes the earlier preference of
    withdrawing the row and returning the payload to the composer (the same
    inversion the desktop design made): the retry is one keystroke on the row,
    the payload has one home, and a message that never left the machine is not
    silently erased from the conversation it was typed into.

    Lives BESIDE the echo entry it was born from, on the interaction, because
    the two facts have the same scope: a parked conversation keeps both, and a
    resend's announcement must find neither a stale echo nor a stale record.
    """

    #: The row's own text — what the UserBlock paints, and what a resend must
    #: paint again. For a ``$skill`` invocation this is the SHORT typed line
    #: while ``sent`` is the expanded body, exactly as at submit.
    text: str
    #: The send form (``sent`` at submit), replayed verbatim on ``send again``.
    sent: str | None
    #: The ``typed`` split from the submit, for naming only (see
    #: ``OperatorApp._submit_prompt``'s docstring).
    typed: str
    #: The resolved images that would have been sent.
    images: list[Any] = field(default_factory=list)
    #: The submit-time snapshot (typed text + attachment map), kept because
    #: ``source.turn.submitted_draft`` is cleared in ``run_prompt``'s finally
    #: and the resend must carry the SAME map — rebuilding attachments from the
    #: transcript's image blocks would resend a downscaled copy.
    accepted: "SessionDraft | None" = None
    #: The correlation id the echo entry was registered under (``""`` for a
    #: session whose ``prompt`` cannot take one).
    message_id: str = ""
    #: The class token, one per failure branch: "no-session" | "stopped" |
    #: "oversize" | "retiring" | "runtime-gone" | "attach-behind" | "generic".
    failure_class: str = ""
    #: The class's sentence, already product copy, with no composer claim: the
    #: payload is NOT back in the composer under the boundary rule.
    sentence: str = ""
    #: The notice ink for this class (preserves each branch's existing grade).
    kind: str = "warning"
    #: Whether the payload may have reached the owner despite the failure.
    #: Everything the failure branches catch before admission is provably not
    #: delivered; the one explicit exception is a generic transport error on an
    #: attached session, where a write may have landed (design OQ2).
    unknown_delivery: bool = False
    #: Whether ``send again`` can work at all: false when there is no session to
    #: send into (a stopped viewer, a bare `/stop`, a boot failure).
    can_send_again: bool = True
    #: The transcript rows the failure kept, as painted:
    #: ``(UserBlock, [ImageBlock, ...])``. Held so a resolution can retire
    #: exactly these rows; ``None`` once they are gone.
    blocks: tuple[Any, list[Any]] | None = None
    #: The notice row, while one is painted in the CURRENT view. ``None`` while
    #: the record is parked — the notice is projected on reveal, the same way
    #: ``source.unsent`` offers are (``_sync_send_failure_notices``).
    notice: Any = None


@dataclass
class GoalInteraction:
    """This source's judged-goal bookkeeping (see ``app._maybe_judge_goal_turn``)."""

    #: Whether THIS source's standing-goal judge is already running. It lives on
    #: the source rather than on the app because the app can replace its session
    #: MID-JUDGE (``/reload``, ``/resume``): an app-level flag let a judgement
    #: still in flight for the OLD session swallow the NEW session's first turn
    #: end, so that goal was skipped once — judged only at its next turn end,
    #: which a session with no further turns never reaches (agent review round 2,
    #: MINOR-1). Same scoping as ``retired``, and for the same reason: it is a
    #: fact about one binding's own work, not about the terminal.
    judge_in_flight: bool = False


@dataclass
class SessionInteraction:
    session: SessionProtocol | None
    token: str = field(default_factory=lambda: uuid.uuid4().hex)
    turn: TurnInteraction = field(default_factory=TurnInteraction, repr=False)
    loop: LoopInteraction = field(default_factory=LoopInteraction, repr=False)
    shell: ShellInteraction = field(default_factory=ShellInteraction, repr=False)
    compaction: CompactionInteraction = field(default_factory=CompactionInteraction, repr=False)
    goal: GoalInteraction = field(default_factory=GoalInteraction, repr=False)
    accounting: SessionAccounting = field(default_factory=SessionAccounting, repr=False)
    draft: SessionDraft = field(default_factory=SessionDraft, repr=False)
    naming: SessionNaming = field(default_factory=SessionNaming, repr=False)
    active_workers: int = 0
    controller: Any = None
    retired: bool = False
    presentation_revision: int = 0
    # The anchor may be outside the mounted window; retain identity, not a widget.
    fork_point_id: str | None = None
    restored_goal_notice: str = ""
    aside_open: bool = False
    aside_generation: int = 0
    preparations: int = 0
    # Reading a saved viewport never grants authority to submit. The bind task
    # belongs to this source, not to whichever navigation happens to be current.
    display_only: bool = False
    command_frame_pending: bool = False
    connection_task: asyncio.Task[None] | None = field(default=None, repr=False)
    connection_error: str = ""
    #: True when no owner is coming back for this source, so the affordance the
    #: ordinary latch offers ("Select again to retry") would be a promise the app
    #: cannot keep, and the band says what is actually true instead: the
    #: stopped-session sentence, whose own next step (`/resume <id>`) is runnable
    #: from the state it names.
    #:
    #: THREE WRITERS, and they prove that same thing two ways (review MINOR-2,
    #: round 2 — the first sentence here used to name only the predicate, which
    #: stopped being exhaustive when the other two landed):
    #:   * the connect's cold-and-un-bindable arm, where the viewer answered
    #:     `can_ever_bind` False — un-diallable by construction;
    #:   * a failed round whose `session_was_stopped()` answered from the durable
    #:     stop record, an arm reached BECAUSE the predicate answered True;
    #:   * `_publish_stopped_session_verdict`, for a click on the current stopped
    #:     row, with no connect at all.
    #: So the verdict means "no owner is coming back — proven by the predicate, or
    #: by the stop record".
    #:
    #: A VERDICT, not a probe: it is set by the arm that decided it, because the
    #: sentence a user reads must not be re-derived from a facade that may have
    #: healed between the verdict and the paint (that is the stale-verdict flash
    #: UX round 1's U3 found one surface over). Written wherever
    #: `connection_error` is written and cleared wherever it is cleared.
    can_never_bind: bool = False
    #: Consecutive failed connect attempts for this source, counted so
    #: `_connect_sidebar_source` can retry a transient owner loss instead of
    #: latching it, and still surrender to the user once the budget is spent.
    #:
    #: Lives on the SOURCE rather than in the connect task because the retry is
    #: re-armed as a NEW task each round (`_start_sidebar_connection` via the
    #: `finally` block), so a task-local counter would restart at zero every
    #: time and never exhaust.
    #:
    #: Zeroed on exactly three transitions, and the third was a defect found in
    #: review: a completed commit (the owner is provably reachable), exhaustion
    #: (surrender hands the user's next attempt a full budget), and any
    #: USER-INITIATED start. An earlier version claimed the last of those came
    #: for free "since `_start_sidebar_connection` clears the error on entry" —
    #: it did not, and a source navigated away from mid-retry kept its spent
    #: counter, so the next reselect inherited a residue that at 5 of 7 no longer
    #: outlasts `COLD_FALLBACK_S`. `_start_sidebar_connection` now resets it
    #: explicitly, and only the retry loop's own re-arm opts out.
    connect_attempts: int = 0
    scroll_revision: int = 0
    preview_scroll_revision: int = 0
    #: Snapshot identity ``(epoch, generation, history_message_count)`` painted
    #: during ``saved_preview`` so post-bind connect skips redundant full rebuilds
    #: when the live runtime matches the preview verbatim.
    preview_identity: tuple[str, int, int] | None = None
    # A gate draft can contain a secret. It stays only in this live context,
    # never in the general draft spill or diagnostic repr.
    gate_draft: tuple[tuple[Any, ...], Any] | None = field(default=None, repr=False)
    gate_view_generation: int = 0
    unsubscribe_frontend: Any = field(default=None, repr=False)
    #: True while a COALESCED change callback for this source is already queued on
    #: the event loop, so a burst of owner deltas costs one callback instead of
    #: one per delta (see `app._on_source_frontend_updated`).
    #:
    #: Lives on the source rather than in an app-level set because the app has
    #: one CURRENT session, while every leased sidebar source carries its own
    #: pending callback; it is a plain bool rather than a set membership because
    #: `SessionInteraction` is a mutable dataclass and therefore unhashable.
    frontend_change_scheduled: bool = False
    #: `time.monotonic()` when this source stopped being the displayed session,
    #: or ``None`` while it is current (or has never been shown).
    #:
    #: Starts the idle clock the sidebar sweep reads — parking is what begins
    #: an absence, and becoming current again is the only thing that ends one.
    #: Deliberately NOT stamped by socket traffic, the band poll or the sidebar
    #: refresh: those are the app talking to itself, and a clock they reset
    #: never fires. See `app.SIDEBAR_IDLE_RELEASE_S`.
    parked_at: float | None = field(default=None, repr=False)
    #: The account a paint-first attach OWES this conversation: its one row and
    #: the last thing that row said (``app._AttachBehindAccount``).
    #:
    #: On the SOURCE rather than on the attempt that produced it, because the
    #: attempt ends the moment a carrier binds and the account must not end with
    #: it (agent review round 4 on #1474, F-1; UX round 4, U14): a message whose
    #: own bind fails AFTER another carrier landed still has to be accounted
    #: for, and a row the conversation's view carried is lost with that view
    #: when the switch back's connect re-commits a fresh replay — so the claim
    #: lives with the conversation and is re-posted into whatever view it has
    #: in front. ``None`` when nothing is owed.
    attach_behind_account: Any = field(default=None, repr=False)

    @property
    def unsent(self) -> list[SessionDraft]:
        return self.draft.recoveries

    @property
    def notices(self) -> list[tuple[str, NoticeKind]]:
        return self.draft.notices

    @property
    def retained_for_local_work(self) -> bool:
        """Retention this process OWNS: our coroutines, the user's unsent state.

        Every clause is something only WE hold — an in-flight worker awaiting
        this socket, a shell or loop we started, a held prompt, a gate answer
        the user typed and has not sent, a failed send the user has not
        resolved. Disposing the source breaks a live worker or loses that
        answer or that payload, so nothing may drain these. They are also
        bounded by user action: a turn has to be started before it can be
        abandoned by switching away, and a failure record lapses when its
        ``send again`` or ``edit`` resolves it.
        """
        return bool(
            self.active_workers
            or (self.connection_task is not None and not self.connection_task.done())
            or self.loop.running
            or self.shell.worker is not None
            or self.compaction.held_prompt
            or self.gate_draft is not None
            # A STANDING FAILURE IS THE USER'S PAYLOAD. The record (with its
            # rows, its notice and its submit-time draft) is in-memory only, so
            # the idle sweep releasing this source would DROP a message the
            # user can still see and retry — the one state the boundary rule
            # exists to keep reachable. Bounded by user action exactly like its
            # siblings: `send again` or `edit` resolves the record and the
            # clause lapses with it (agent review round 1 addendum, Sir Knight
            # finding 1 — taken as retention rather than persisting the records
            # beside the draft: no serialisation, no privacy pass, and restart
            # durability stays out of scope as the design's T6 disposition
            # records).
            or self.turn.failed_sends
        )

    @property
    def retained_for_auto_work(self) -> bool:
        """Retention driven by the OWNER's turn — a remote fact, and unbounded.

        Kept so an auto-approving viewer keeps noticing a background turn finishing;
        but the viewer is a read-only projection (``no_takeover``), so dropping
        it cannot stop or corrupt the owner's turn. Unbounded is the problem:
        prewarming any busy background agent mints one, and each retained
        viewer costs a per-delta decision on EVERY owner delta, so closing the
        sidebar must be allowed to drop these (see ``_release_sidebar_source``).

        The roster half of the answer is read through the session's copy-free
        ``has_running_job`` where the host has one (both real session classes
        do). It used to be read through ``frontend_state`` — a full deep copy of
        canonical state, on the loop, for one boolean — and this predicate runs
        for every delta of every leased source AND for the session being viewed.
        The read stays UNCONDITIONAL, ahead of ``approve_all``, exactly as it
        was: it is also what raises for a source whose store has not
        synchronized, and hoisting the cheap clause above it would silently turn
        that raise into ``False``. The fallback keeps hosts that expose only
        ``frontend_state`` (reduced facades, test doubles) on the old read.
        """
        running = self._owner_has_running_job()
        return bool(
            self.draft.approve_all and (getattr(self.session, "is_streaming", False) or running)
        )

    def _owner_has_running_job(self) -> bool:
        """Whether the owner's roster has a running child, clone-free if possible.

        ``getattr``-probed rather than typed, in the established style of
        ``_sidebar_gate_identity``: a host without the narrow accessor must keep
        working through the old path rather than lose the clause.
        """
        session = self.session
        accessor = getattr(session, "has_running_job", None)
        if accessor is not None:
            return bool(accessor)
        state = getattr(session, "frontend_state", None)
        return any(getattr(job, "status", "") == "running" for job in getattr(state, "jobs", ()))

    @property
    def must_retain(self) -> bool:
        return self.retained_for_local_work or self.retained_for_auto_work

    def worker_group(self, name: str) -> str:
        return f"{name}:{self.token}"
