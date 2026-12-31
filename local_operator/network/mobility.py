"""Session mobility across the mesh: move, recall, archive/delete and receipts on a peer.

WHAT THIS MODULE OWNS. One peer op carries the whole protocol — ``net_session_move``,
discriminated by ``phase`` (``status``/``prepare``/``ready``/``done``/``invite``) —
plus the local verbs ``session_move``, ``session_lifecycle`` and ``session_receipt``
that ``lop sessions move``, the TUI's ``/move --to`` and the desktop routes drive.

THE PROTOCOL IN ONE PARAGRAPH (§6.3). The DESTINATION pulls; the OWNER decides.
``D`` asks ``O`` to ``prepare``; ``O`` refuses if the session is busy, otherwise
retires its runtime, waits for the record to go, and journals the handoff. ``D``
then copies into ``<config>/network/staging/`` — outside ``sessions/``, so no
scanner can see a half-copied session — verifies every byte against the manifest
``O`` served, and writes ``ready.json``. ``O`` verifies the digest it served,
advances the journal to ``handing-off`` (**from there a rollback is impossible by
rule**), tombstones the id to ``D``, deletes the directory through
``cleanup.remove_session_dir``, clears the journal and answers ``committed``. Only
then does ``D`` promote, with one ``os.replace``. At every instant at least one
device holds a complete copy, and the promote decision is one monotone state the
owner answers.

INV-1, THE INVARIANT THIS EXISTS TO KEEP: never two runtimes for one session, and
never a second owner for an id that might still be alive on the device it left.
Two guards enforce it structurally rather than by care:

* ``session/runtime/launch.py`` refuses to engage an id this module's journal names
  as ``prepared``/``handing-off``. That is the ONE engage entry point every path
  uses, so a local viewer, a wake, ``lop exec`` and this very relay's
  ``net_session_engage`` are all behind it.
* a replica is never promoted under the original id (``sync.promote_replica``): an
  EC2 peer that spins down can come back, and a same-id promotion is then two
  writers on one transcript (build plan §7, unsafe item 4).

DIRECTIONS. One code path, two ends (§6.7). "Bring it home" (``--to local``) is
this device being the destination. "Shed it to the peer" (``--to peer``) is much
the same, except the requester is the owner, so ``O`` sends ``invite`` and ``D``
runs the same pull a recall does. The alternative — a push-shaped second path —
would double the copy code and the verification with it.

DEADLOCK DISCIPLINE (build plan §0 finding 4). A handler must never issue a
request over the link it is serving, and ``PeerLink.request`` enforces that. So
the source-side handlers here answer from local durable state only, and anything
that needs to ASK the peer runs either on the control thread (the local verbs) or
on a thread this module starts (``invite``). ``reconcile`` takes ``ask=None`` when
it is called from a handler for exactly this reason.
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import os
import stat
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, NotRequired, TypedDict, cast

from local_operator.atomic_files import is_link

if TYPE_CHECKING:
    from local_operator.network.relay import PeerLink, RelayServer
    from local_operator.skills.manifest import SkillTransferReceipt

logger = logging.getLogger(__name__)

#: The owner-side deadline for one ``net_session_move`` request (seconds).
#:
#: ``prepare`` is the long phase: it retires the source runtime and waits for its
#: registry record to go (build plan §1.2). A busy session is REFUSED rather than
#: waited on (§1.3), so this bounds an IDLE runtime's exit plus the journal write,
#: not a turn. 90 s is the idle-exit path with room for a loaded host; past it the
#: requester is told the move did not finish and asks ``status`` before retrying.
MOVE_OP_DEADLINE_S = 90.0

#: The owner-side deadline for ``net_session_lifecycle`` (seconds). Archive is one
#: small JSON write; a delete is an in-use probe (which forks ``ps`` and ``lsof``
#: for the keep-alive guards) plus an ``rmtree``. 30 s is those two with room.
LIFECYCLE_OP_DEADLINE_S = 30.0

#: The LOCAL control-socket budget for one ``session_receipt`` hop (seconds).
#:
#: The forwarded ``net_session_receipt`` is a single store write on the owner
#: (the attention store's own retry rides out writer contention), so it rides
#: INLINE on the link rather than in the slow pool — see ``install`` — and the
#: hop itself is bounded by the wire's inline request wait (10 s,
#: ``wire.OP_WAIT_S``). This is twice that bound, so the control transport that
#: carries the answer back cannot make the caller give up first and report a
#: bare timeout where the wire was about to answer.
RECEIPT_CONTROL_TIMEOUT_S = 20.0

#: How often ``--wait N`` re-asks a busy owner (§6.4). Always a FRESH idle probe:
#: a session that stays busy for the whole wait produces a refusal carrying the
#: owner's own reason, and the operator decides again.
MOVE_WAIT_POLL_S = 5.0

#: The longest ``--wait`` the CLI accepts. The design caps the no-value form at the
#: session's idle horizon; 30 minutes is the cap it names, and it is also the
#: longest a person will sit at a shell for a move.
MOVE_MAX_WAIT_S = 1800.0

#: How long the requester waits for a ``--keep`` copy to land at the destination
#: before answering "still copying". Generous: this covers a full transcript on a
#: slow link, and nothing on the SOURCE has changed while it runs.
#:
#: IT IS ALSO A RECALL'S COPY BUDGET (``move_hold_s``): a recall copies the same
#: transcript over the same link, and the destination is simply the device that asked
#: for it — so both directions share one number rather than two that can drift.
KEEP_COPY_WAIT_S = 300.0

#: How long an offload waits for the destination to confirm the promote. The
#: commit itself is local and fast (the copy happened before it); this only covers
#: the peer's promote and its ``done`` frame.
OFFLOAD_CONFIRM_WAIT_S = 30.0

#: The round trip a caller adds around a move's own work before it stops waiting: the
#: relay's answer has to travel back over the control socket after the work is done,
#: and a caller that cut it too fine would report its own timeout for a move the relay
#: was about to answer (the whole of QA round 1, Q4a).
MOVE_CONTROL_SLACK_S = 10.0

#: The budget for the ONE ``status`` frame a destination sends after a promote.
#:
#: SHORT ON PURPOSE: it is not part of the move — the commit has already landed and
#: the destination already holds the promoted copy — and it exists only to catch a
#: CONTRADICTION (the owner still listing the id, which means two live copies). A
#: peer that does not answer inside this is not evidence against the commit: the
#: new commit order means the owner's own ``committed`` answer already implies its
#: directory left ``sessions/``, so silence is treated as the proof it sent, and
#: only an explicit ``owner: true`` downgrades the move.
VERIFY_STATUS_TIMEOUT_S = 10.0

#: The margin a CLIENT adds to a published bound before its own deadline. It has to
#: exceed the round trip that carries the answer back — the link has just been busy
#: for the whole bound — so a client may not simply EQUAL the bound it is given. 15 s
#: is the desktop's own margin, and the number it was measured with: it gave up at
#: ``wait_s + 15`` against a route answering at ``wait_s + 30``, so the timeout's
#: vaguer sentence always won (QA round 1, Q4a).
MOVE_CLIENT_MARGIN_S = 15.0


#: How long the destination waits to hand a refusal back to the inviter. A
#: NOTIFICATION rather than an act — the owner records it in memory and answers at
#: once — so it is bounded short instead of taking the move op's own copy-sized
#: deadline, which would hold a worker for a minute on an owner that had gone away.
REFUSAL_REPORT_TIMEOUT_S = 10.0


#: How long an offload that carries files keeps waiting PAST its confirmation window while
#: this device is visibly still handing the conversation over (``_handoff_running``). Folder
#: checks, snapshots and the copy all run inside that window, and a dozen folders on a busy
#: machine took 166 s; the 30 s answer was "this device still holds the conversation", which
#: stopped being true two minutes later (review M5).
OFFLOAD_RUNNING_WAIT_S = 900.0


def move_bound_s(wait_s: float, *, keep: bool = False) -> float:
    """How long an OFFLOAD — a move this device INVITED a peer to pull — is held.

    ONE OF THE SHAPES, NOT THE FORMULA FOR ALL OF THEM. ``move_hold_s`` is the one
    place that names every shape the transfer route accepts and ``move_client_bound_s``
    is the published client bound derived from it; this function is the offload's term
    alone, and publishing it as if it were the whole contract is exactly what review
    round 1 caught (the ``keep`` copy's 300 s term and a recall's retire deadline were
    both missing from the advice the client lane was implementing).

    A MOVE IS BOUNDED, AND THE BOUND IS DERIVABLE (QA round 1, Q4a). The inviter holds
    a ``session_move`` request for at most

        ``wait_s + (KEEP_COPY_WAIT_S if keep else OFFLOAD_CONFIRM_WAIT_S)``

    seconds — 30 s at ``wait_s=0``, which is the default on BOTH routes that take it
    (``TransferSession.wait_s`` and the CLI's ``--wait``) — and a front end whose own
    deadline is SHORTER never sees that answer. Measured: the desktop gave up at
    ``wait_s + 15`` s, so the user was told "the move may have happened, check the
    other device" while this device was about to answer "nothing was deleted" — the
    timeout's vaguer sentence always won.

    The bound is what an UNANSWERED request costs, not what a move costs: the route
    returns as soon as it has a definite outcome — the commit, or the destination's
    refusal, which ``_source_refused`` propagates the moment it arrives.
    """
    return (KEEP_COPY_WAIT_S if keep else OFFLOAD_CONFIRM_WAIT_S) + max(0.0, float(wait_s or 0.0))


def move_hold_s(wait_s: float, *, keep: bool = False, to: str = "", files: bool = False) -> float:
    """How long THIS DEVICE'S RELAY holds a move before it answers. THE SHAPES, ONCE.

    Every number a client is handed and every deadline this side waits on is taken
    from here, so a shape cannot be corrected in one place and left wrong in another —
    which is what happened on review round 1, when the offload's formula was published
    as if it covered the route.

    * **OFFLOAD** (``to`` names a peer): ``move_bound_s``. This device invited the peer
      to pull, so what it waits for is its OWN durable progress — and the ``keep`` term
      is the DESTINATION's copy, which is why the copy's budget (not this device's
      confirm window) is what bounds it.
    * **RECALL** (``to="local"``): the copy THIS device runs, i.e. ``wait_s`` of busy
      re-polls plus ``KEEP_COPY_WAIT_S``. It is NOT ``move_bound_s``, and nothing in
      that formula bounds it: the direction is reversed (``_recall`` →
      ``_destination_move`` makes this device the DESTINATION), so there is no invite
      and no settle window in it at all. The owner's retire-plus-record deadline
      (``MOVE_OP_DEADLINE_S``) is charged by ``move_client_bound_s``, which counts it
      for every shape.

    A ``--from-replica`` RECOVERY is neither and is not covered here: it promotes bytes
    already on THIS disk with no peer in the loop (``_recover_from_replica``), so it
    keeps the confirm-sized term its caller has always given it rather than borrowing a
    copy's.
    """
    if to == "local":
        # A COPY, NOT A CONFIRMATION: nothing is confirmed over the link, and the work
        # is transcript-sized, so the offload's 30 s window is the wrong term by two
        # orders of magnitude.
        return KEEP_COPY_WAIT_S + max(0.0, float(wait_s or 0.0))
    # ``files``: the caller confirmed a working set. Only then can the relay hold longer, and
    # only while the handoff is running, so an unanswered move still costs the bound above.
    running = OFFLOAD_RUNNING_WAIT_S if files and not keep else 0.0
    return move_bound_s(wait_s, keep=keep) + running


def move_client_bound_s(wait_s: float, *, keep: bool = False, to: str = "") -> float:
    """THE PUBLISHED BOUND: the deadline a CLIENT's own request must not be shorter than.

    Derived, never restated, and published with its terms so a front end can check its
    own arithmetic against this side's:

    ======================  =====================================================
    shape                   the bound (seconds)
    ======================  =====================================================
    offload (``to`` a peer) ``wait_s + 30 + MOVE_OP_DEADLINE_S + 10 + MOVE_CLIENT_MARGIN_S``
    ``keep`` copy           ``wait_s + 300 + MOVE_OP_DEADLINE_S + 10 + MOVE_CLIENT_MARGIN_S``
    recall (``to="local"``) ``wait_s + 300 + MOVE_OP_DEADLINE_S + 10 + MOVE_CLIENT_MARGIN_S``
    ======================  =====================================================

    Concretely, at the ``wait_s=0`` both routes default to: **145 s** for an offload,
    **415 s** for a ``keep`` copy (``keep`` costs its copy either way), and **415 s**
    for a recall. A front end that gives up sooner than these reports its own timeout
    for a move this side was about to answer, which is QA round 1's Q4a symptom — the
    desktop gave up at ``wait_s + 15`` against a route answering at ``wait_s + 30``, so
    the user read "the move may have happened, check the other device" instead of this
    device's own answer.

    THE TERMS, because which one a client is waiting on is the whole question:

    * ``move_hold_s`` — the relay's own held time for that shape (30 s for an offload's
      confirmation, 300 s for a copy, either way).
    * ``MOVE_OP_DEADLINE_S`` — the PEER's slow-op budget. It bounds the frame the
      inviter sent (an offload's prepare/commit) or the owner's retire-plus-record
      deadline (a recall's prepare), so it is added to EVERY shape rather than folded
      into one of them.
    * ``MOVE_CONTROL_SLACK_S`` — the control socket's answer travelling back.
    * ``MOVE_CLIENT_MARGIN_S`` — the client's own margin over the route's answer, which
      has to exceed the round trip on a link that has just been busy for the bound.

    A RECALL IS BOUNDED BY A BUDGET, NOT BY A PROMISE, and the difference is what a
    client must act on: the copy above ``move_hold_s`` is transcript-sized and nothing
    here caps it, so the route may answer 503 "unconfirmed" — the request WAS sent —
    with the copy still running past every number above. A client whose own deadline
    fires on a recall therefore knows NOTHING about the outcome: it must report it as
    unknown, never as a refusal, and never retry into a second move.
    """
    return (
        MOVE_OP_DEADLINE_S
        + move_hold_s(wait_s, keep=keep, to=to)
        + MOVE_CONTROL_SLACK_S
        + MOVE_CLIENT_MARGIN_S
    )


#: Age after which an abandoned staging directory is swept. `ready.json` marks one
#: awaiting a commit and exempts it (design §7's GC): the bytes of a verified copy
#: are the only thing standing between a crash and a lost conversation.
STAGING_MAX_AGE_S = 7 * 24 * 60 * 60.0

#: The audit vocabulary this slice emits (§6.3 step 19). One record per SEMANTIC
#: event, never per chunk. They are deliberately spelled here rather than declared
#: in ``network/audit.py``: that module's ``DETAIL_KEYS``/``EVENT_KINDS`` belong to
#: the credentials slice (build plan §5), and the writer accepts an event it does
#: not know — it writes the record and drops the un-whitelisted detail. So these
#: land today with their actor and outcome and no detail; the detail joins them when
#: audit.py's tables gain the entries.
AUDIT_PREPARE = "session.handoff.prepare"
AUDIT_READY = "session.handoff.ready"
AUDIT_HANDING_OFF = "session.handoff.handing_off"
AUDIT_COMMITTED = "session.handoff.committed"
AUDIT_ROLLED_BACK = "session.handoff.rolled_back"
AUDIT_DONE = "session.handoff.done"
#: design §8.3: the owner answered a working-set preflight (counts only, no paths).
AUDIT_WORKSET_PREFLIGHT = "session.workset.preflight"
#: One destination-side probe served for a peer (security S1/S9, round 1): the
#: destination acted on the network at a peer's request, so it keeps a row.
AUDIT_WORKSET_PROBE = "session.workset.probe"
#: The owner accepted a working-set consent (security ruling for the v0.111.0
#: non-interactive offload fix): WHICH surface consented, to WHICH scope digest, and
#: whether the files will travel — written after the P3 gate, before the journal and
#: before any byte is staged, so the record exists even for a move that later fails.
AUDIT_WORKSET_CONSENT = "session.workset.consent"

#: The surfaces a working-set consent may name (``_consent_frame``'s ``surface``).
#: A CLOSED SET because the value crosses the wire and lands in the audit log: a
#: peer can only ever put one of these tokens there, never free text. It is
#: ATTRIBUTION, not authority: CLAIMED by the requesting surface and not verified
#: (any same-uid process, or a relayed hop, can claim any of them), so nothing
#: branches on it except the audit row, and the row is never proof of who consented.
CONSENT_SURFACES: frozenset[str] = frozenset(
    {
        "cli-prompt",  # the y/N prompt after the carrying preflight was shown
        "cli-yes",  # `--yes`: the carrying preflight this same invocation computed
        "cli-digest",  # `--confirm-working-set <digest>` (also the TUI's card)
        "cli-without",  # `--without-working-set`
        "desktop",  # the desktop app's move card (``confirmedDigest`` / its "leave")
    }
)

# ---------------------------------------------------------------------------
# The ``session_move`` contract (frozen at P0; slices V and DB build against it)
# ---------------------------------------------------------------------------

#: The phases a move passes through, in order. MONOTONE: a result never reports
#: an earlier phase than one already reported for the same move.
#:
#: * ``prepared``    — the source retired its runtime and journalled the move;
#:                     nothing is copied yet and a rollback is still free.
#: * ``handing_off`` — the destination verified the copy and asked to commit; the
#:                     source is writing its tombstone. Not yet safe to open.
#: * ``committed``   — the DESTINATION OWNS THE SESSION. This is the phase a front
#:                     end acts on: open it on ``to_device``.
#: * ``done``        — the source confirmed its cleanup. Best-effort: a move that
#:                     stops at ``committed`` is complete from the user's side.
#: The phases a move passes through, in order. MONOTONE: a result never reports
#: an earlier phase than one already reported for the same move.
#:
#: * ``prepared``    — the source retired its runtime and journalled the move;
#:                     nothing is copied yet and a rollback is still free.
#: * ``handing_off`` — the destination verified the copy and asked to commit; the
#:                     source is writing its tombstone. Not yet safe to open.
#: * ``committed``   — the DESTINATION OWNS THE SESSION. This is the phase a front
#:                     end acts on: open it on ``to_device``.
#: * ``done``        — the source confirmed its cleanup. Best-effort: a move that
#:                     stops at ``committed`` is complete from the user's side.
#:
#: AND THE QUEUED MOVE'S FIVE, an ADDITIVE extension of the same vocabulary
#: (design note §5.4; the record's own words, ``network/move_queue.py``):
#:
#: * ``queued``      — accepted, no state change: the source holds the intent.
#: * ``finishing``   — waiting for the current writer to reach a safe point (a
#:                     turn in flight, a parked gate, a lease holder). The design
#:                     refuses to drain turns; this IS the wait.
#: * ``paused``      — quiesced: the runtime latched its admission refusal and
#:                     announced the pending move to attached clients.
#: * ``copying``     — the retire happened; the handoff/copy is running.
#: * ``resumed``     — the conversation lives at the destination.
SessionMovePhase = Literal[
    "prepared",
    "handing_off",
    "committed",
    "done",
    "queued",
    "finishing",
    "paused",
    "copying",
    "resumed",
]

MOVE_RESULT_PHASES: tuple[SessionMovePhase, ...] = (
    "prepared",
    "handing_off",
    "committed",
    "done",
)

#: The queued move's phase sequence, in order (the additive half of the
#: vocabulary above). The receipt of a queued request reports its CURRENT phase
#: from this set, and the source record's history uses it too.
MOVE_QUEUE_PHASES: tuple[str, ...] = ("queued", "finishing", "paused", "copying", "resumed")

#: Phases after which the session is usable at its destination.
MOVE_OPENABLE_PHASES: frozenset[str] = frozenset({"committed", "done"})

#: ``mode``: ``move`` keeps the session id and retires the source; ``keep``
#: (``--keep``) mints a NEW id at the destination and leaves the source untouched.
SessionMoveMode = Literal["move", "keep"]

#: The refusal codes a front end may branch on. The sentence (``message``) is for
#: the person; a code outside this set is still a refusal, rendered by sentence.
MOVE_REFUSAL_CODES: frozenset[str] = frozenset(
    {
        "busy",  # the source has a turn in flight; message is its idle reason verbatim
        "viewed_elsewhere",  # another front end is attached to the source
        "unreachable",  # a device stopped answering; nothing changed
        "digest_mismatch",  # the copy did not verify; rolled back
        "revoked",  # a device lost its membership mid-move
        "not_authorised",  # a device lacks the ``move`` capability
        "not_owner",  # the source does not own the id (moved already?)
        "in_progress",  # another move of this id is under way
        "deadline_exceeded",  # the owner did not finish in time; ask status
        "not_implemented",  # this build does not move sessions yet
        # The three this slice adds. They are not in P0's list and are still
        # refusals a front end renders by sentence: a code outside the set is
        # explicitly allowed to exist (see the contract's own note).
        "already_local",  # --to local for a session that is already here
        "third_device",  # a move asked for by a device that is neither end
        # A session with subagents (``tree_move.REFUSAL_REASONS``); ``running`` is
        # reported as ``busy``, the parent's own word for a turn in flight.
        "destination_too_old",
        "keep_unsupported",
        "recall_unsupported",
        "roster_unreadable",
        "records_unreadable",
        "parent_conflict",
        "tree_changed",
        "too_large",
        "no_replica",  # --from-replica with nothing synced
        "unconfirmed",  # committed here, never confirmed at the destination (QA R1 Q1)
        # This slice's fourth, and it is a data-integrity refusal rather than a
        # protocol one: the source holds an entry the copy set does not carry, so
        # moving it would delete that entry with nothing to copy it from (B-M2).
        "unlisted_content",
        # LOH-9 S2: the conversation owns role/team definitions and a mesh move
        # does not carry them. A data-integrity refusal like ``unlisted_content``
        # — the remedy is recreating them at the destination or the explicit
        # ``--drop-session-roles`` stash, never a retry.
        "session_roles",
        # The fail-closed arm: the roles tree exists but cannot be read, so the
        # gate cannot say whether a move would drop definitions.
        "session_roles_unreadable",
        # PR #1756 round 1 (design finding D1), and it exists for the SENTENCE
        # discipline rather than the wire: split off ``unreachable`` so a consumer
        # can tell "a peer stopped answering" (its remedy is time) from "no row
        # at all" (its remedy is looking where the id was last staged, HERE).
        "no_holder",
        # THE WORKING-SET GATE (docs/design/move-working-set.md §11.1). The session
        # worked in git worktrees outside its directory and the move would arrive
        # without them, so the OWNER refuses until the user has seen and confirmed
        # that set. All four are ``changed: False`` and carry the fresh manifest in
        # ``working_set``; a confirmed move passes the manifest's scope digest back.
        "working_set_unconfirmed",  # non-empty manifest, no consent on the move
        "working_set_changed",  # consent given for a different scope (or device)
        "working_set_over_cap",  # the payload is over ``workset.DEFAULT_CAP_BYTES``
        "working_set_unsupported",  # the owner predates the gate; --without-working-set
        "working_set_unknown",  # the git state could not be read: fail closed
        # The session's own calls ran in a folder with unsaved work that nothing says is
        # its own: a person takes or leaves each one before anything moves.
        "working_set_unclear",
        # This device's relay predates the gate (``WORKSET_MOVE_CAPABILITY``), so a
        # dry run or a consent sent to it would run as a real, ungated move.
        "relay_restart_required",
        # The transfer half (PR B): the destination lacks room for the artifacts (or a
        # primary clone), or a working-set phase failed mid-transfer. Both roll the
        # move back with nothing committed (``changed: False``).
        "insufficient_space",
        "working_set_transfer_failed",
    }
)

#: Spelled once; ``wire.LINK_CAPABILITIES`` carries it (review R1, round 1). V2, not V1:
#: a relay left running across this update still answers "no working files" for folders
#: only bash or a subagent worked in, so it must be restarted before it may move one.
WORKSET_MOVE_CAPABILITY = "session-move-workset-v2"  # == wire.SESSION_MOVE_WORKSET_V2

#: The ``relay_restart_required`` sentence, spelled once for ``request_move`` and the
#: TUI's pre-leave check (``stale_relay_message``) so the two cannot disagree.
RELAY_RESTART_MESSAGE = (
    "this device's relay is older than this lop and cannot check working files "
    "safely, so nothing was moved; restart it with `lop network restart`, then "
    "try again"
)


def _relay_serves_workset_gate(record: Any) -> bool:
    return WORKSET_MOVE_CAPABILITY in tuple(getattr(record, "capabilities", None) or ())


def _peer_predates_worksets(link: Any) -> bool:
    """Whether the device at the other end of ``link`` is older than this gate, from what it
    advertised on this very connection. The check on this device's own relay says nothing
    about the peer: an owner that never heard of folder answers or of the subagent refusal
    moves a conversation without a word about either (review M2)."""
    said = getattr(link, "capabilities", None)
    return isinstance(said, (set, frozenset)) and WORKSET_MOVE_CAPABILITY not in said


#: ``working_set.state`` of a refusal whose block IS the reason, not a manifest: a surface
#: shows ``workset_text.summary_lines`` for it instead of the English ``message``.
STOP_NOTICE_STATES: frozenset[str] = frozenset({"owner_outdated", "cannot_send", "still_running"})


def is_stop_notice(block: Any) -> bool:
    return isinstance(block, Mapping) and str(block.get("state") or "") in STOP_NOTICE_STATES


def _outdated_owner(owner_device: str, owner_name: str) -> "Moved":
    who = owner_name or owner_device
    return Moved(
        "working_set_unsupported",
        f"{who} runs an older lop that cannot say which work a move would leave there, so "
        f"nothing was moved; update lop on {who}, then try again",
        working_set={
            "state": "owner_outdated",
            "owner": {"device_id": owner_device, "name": owner_name},
            "source": {"device_id": owner_device, "name": owner_name},
        },
    )


def _config_root() -> Path:
    from local_operator.paths import config_dir

    return Path(config_dir())


def _nothing_to_carry_here(root: Path, session_id: str) -> bool:
    """Whether THIS device's copy of ``session_id`` has an empty working set.

    Used only to let a plain offload through a relay older than the gate
    (``request_move``). No session directory here means nothing of it lives on this
    device to leave behind (that relay refuses an offload it does not own). FAIL
    CLOSED: a manifest that cannot be read is NOT "nothing", so the move stays
    refused with the restart remedy.
    """
    from local_operator.network import workset

    if not (Path(root) / "sessions" / session_id).is_dir():
        return True
    try:
        if len(workset.session_tree(Path(root), session_id)) > 1:
            return False  # that relay cannot carry them or refuse over them
        manifest = workset.compute_manifest(
            Path(root),
            session_id,
            # Emptiness does not depend on the destination; its id only feeds the
            # scope digest, which nothing reads on this path.
            to_device="",
            preview=True,
        )
    except Exception:  # noqa: BLE001 — unknown is not empty (fail closed)
        logger.info("mobility: could not read %s's working set", session_id, exc_info=True)
        return False
    # A cwd gap (unknown cwd, mentioned worktrees) is NOT nothing: those may be the
    # session's real work, and only the gate's confirmation may let them stay.
    # Nor is a mentioned folder with unsaved work, or a stash or side branch in a
    # repository its commands ran in: only this build's preview names those.
    return (
        bool(manifest.empty)
        and not manifest.cwd_gap
        and not manifest.mentioned_work
        and not manifest.leftovers
    )


def stale_relay_message(root: Path | str | None = None) -> str:
    """:data:`RELAY_RESTART_MESSAGE` when this device's relay predates the gate, else "".

    FOR A SURFACE THAT MUST REFUSE BEFORE IT ACTS (review M1, round 3): the TUI's
    ``/move --without-working-set`` runs no preflight, so without this read it left
    the conversation and only then heard ``request_move``'s refusal. A local file
    read, no network. No relay at all reads "" — ``request_move`` names that remedy
    (``relay_unavailable``) itself, as it does on every other path.
    """
    from local_operator.network import store

    record = store.find_own_relay(Path(root) if root is not None else None)
    if record is None or _relay_serves_workset_gate(record):
        return ""
    return RELAY_RESTART_MESSAGE


#: The subset of :data:`MOVE_REFUSAL_CODES` the working-set gate produces. A surface
#: that holds one of these re-renders the refusal's ``working_set`` block and asks
#: again — never a blind retry.
WORKSET_REFUSAL_CODES: frozenset[str] = frozenset(
    {
        "working_set_unconfirmed",
        "working_set_changed",
        "working_set_over_cap",
        "working_set_unsupported",
        "working_set_unknown",
        "working_set_unclear",
    }
)


class MoveDevice(TypedDict):
    """One end of a move. ``name`` is the mesh name, ``""`` when unknown."""

    device_id: str
    name: str


class MovePhaseStamp(TypedDict):
    phase: SessionMovePhase
    at: float  # unix seconds, the reporting device's clock


class MoveQueueBlock(TypedDict, total=False):
    """A queued move's record, projected onto the receipt (design note §5.4).

    ``total=False`` on purpose: this is a projection of a file the source owns
    and may extend, and a reader must tolerate a missing key rather than treat
    the receipt as a schema error. ``phase`` is one of :data:`MOVE_QUEUE_PHASES`
    or a terminal (``cancelled``/``failed``/``resumed``); ``phases`` is the
    record's own history; ``detail``/``code`` carry a fold's refusal verbatim
    (the ``_source_refused`` discipline).
    """

    session_id: str
    request_id: str
    to_device: str
    to_name: str
    phase: str
    phases: list[dict[str, Any]]
    detail: str
    code: str
    updated_at: float


class MoveCarryBlock(TypedDict, total=False):
    """What a finished move knows about the session's carried state.

    Assembled by BOTH ends and merged by the source, because each half is knowable
    only where it is produced:

    - the DESTINATION contributes ``wakes``/``supervisor``/``notice`` from the
      promote-time rebuild and the §5.3 ``ensure`` step — including the LOUD
      fallback (``notice``) when the supervisor that must fire those wakes is not
      actually running, which is the one thing the carried-wake drill found nobody
      was ever told;
    - the SOURCE contributes ``monitors``/``monitors_notice`` from its own count,
      read BEFORE the commit deletes the index it lives in — the up-front statement
      that a monitor's OBSERVATIONS (counters/snapshots) are device-local and the
      destination re-baselines them (the specs themselves ride the transcript;
      what does not travel is the state).

    ``total=False``: an older peer sends none of these, and this is a statement
    about optional state rather than a schema a reader validates. ``notice`` is
    absent when there is nothing loud to say, never null.
    """

    wakes: int
    monitors: int
    #: The machine token: ``"running"`` when the destination VERIFIED a live
    #: supervisor for the carried wakes; ``"not_running"`` otherwise.
    #: Underscored rather than spaced — a consumer branches on this value, and
    #: the family's machine vocabulary is tokens (design round 1, D8); the
    #: device's own state detail stays in its relay log.
    supervisor: str
    #: The quiet success line, present only when ``supervisor`` verified
    #: running: "N wake(s) carried — supervisor running on <device>". Design
    #: round 1 (D4): without it the receipt could not tell a carried-and-live
    #: wake from no wake at all.
    running_notice: str
    #: The loud fallback, present only when wakes were carried and the
    #: destination's supervisor is not running: "N wake(s) carried; supervisor
    #: not running on <device> — run 'lop wake install' on <device>" — the
    #: command anchored to the named device (``lop wake install`` installs on
    #: the machine it runs on) and in the family's canonical single-quoted form.
    notice: str
    #: The monitors statement, present only when the source held monitors for the
    #: session: "N monitor(s) here: their state does not travel — their checks
    #: start fresh on the destination". Subject of the negative is the STATE —
    #: the spec rows do ride the transcript (design round 1, D3/D6).
    monitors_notice: str
    #: How many role/team definitions the source left behind because
    #: ``--drop-session-roles`` was passed (LOH-9 S2). The COUNT is the source's
    #: (it read the store before the commit deleted the directory), carried on the
    #: prepare reply so the destination can state it in the receipt it produces;
    #: absent means the move was not a role-dropping one.
    session_roles: int
    #: The sentence built from that count and the SOURCE device's name: "N session
    #: role/team definition(s) stayed on <device> — a mesh move does not carry
    #: them in this version". Present only with ``session_roles``.
    session_roles_notice: str
    #: How many subagents arrived, and every one that did not and why
    #: (``tree_move.receipt_notice``); on a replica recovery, that none are included.
    subagents_notice: str
    #: The working directory the destination REWROTE, ``{"from": old, "to": new}``
    #: (``carry.rewrite_host_cwd``). Present only when there was something to
    #: rewrite: the recorded path did not exist on the destination and was mapped,
    #: or the session arrived with NO marker of its own and the source's own record
    #: became one. A cwd is host-specific, and a moved conversation whose marker
    #: named `/home/ec2-user/project` opened onto a directory that does not exist
    #: there. Additive inside an already-optional block, so a move that carried
    #: nothing new parses exactly as before.
    cwd: dict[str, str]
    #: Non-fatal notice about the standing instructions on the destination.
    #: RETAINED FOR PARSE COMPATIBILITY ONLY: no build of this side produces it any
    #: more, because nothing may be applied on the destination before the invite
    #: completes (review round 4, R4-2) and independent reconciliation owns those
    #: writes. An older source still sends it on the carry, so the key must keep
    #: parsing and keep reaching the receipt's printed lines.
    definitions_notice: str
    #: The destination's pin acknowledgement, or explicit receiver-local routing.
    skill_selection: SkillTransferReceipt


class SessionMoveResult(TypedDict):
    """``lop sessions move --json`` on success (exit status 0).

    ``session_id`` is the id the user asked to move; ``new_session_id`` is the id
    to OPEN — equal to ``session_id`` for ``mode == "move"``, freshly minted for
    ``keep``. ``phase`` is the last phase reached and is always in
    :data:`MOVE_OPENABLE_PHASES` on this shape; ``phases`` is the history.

    ``state`` IS THE OUTCOME, and it exists because a success document could say
    "queued" (nothing copied yet) and "done" (the destination holds it, the source
    let go) in the same shape: every surface rendered both as "Moved". It is
    REQUIRED and has exactly two values — ``completed`` (verified: the destination
    holds a promoted copy and the source no longer holds a directory for the id) and
    ``in_progress`` (the intent is durable and a live driver owns it, or a committed
    handoff has not landed yet). A refusal is the failed state and stays a
    ``SessionMoveRefusal``; there is deliberately no ``failed`` value here, so a
    caller cannot mistake a success document for a failure one
    (``docs/design/mesh-move-outcome.md``, "The contract").

    ``engagement``, ``queue`` and ``carry`` are the OPTIONAL members, all
    ``NotRequired`` rather than ``... | None`` on purpose: each is absent — not
    null — for every caller that did not ask for it, so the document a reader parses
    is unchanged by the ones that did not apply (``test_the_session_move_contract_
    is_frozen`` pins the set, and ``state`` is the one REQUIRED addition made since
    the contract was frozen).
    """

    ok: Literal[True]
    session_id: str
    new_session_id: str
    mode: SessionMoveMode
    from_device: MoveDevice
    to_device: MoveDevice
    phase: SessionMovePhase
    phases: list[MovePhaseStamp]
    #: ``completed`` or ``in_progress`` — see the docstring. Never inferred by a
    #: surface from ``phase``: the same phase vocabulary serves the queued record's
    #: phases and the move's own, and only the device that performed the commit can
    #: say whether the copy is the only one.
    state: Literal["completed", "in_progress"]
    #: Present ONLY when the move was asked to engage on arrival
    #: (``--engage-on-arrival``); absent otherwise.
    engagement: NotRequired[MoveEngagement]
    #: Present ONLY on a QUEUED receipt (``--queue``): the source's queue record.
    #: ``NotRequired`` for the same reason as ``engagement``: a queued request is a
    #: SUCCESS whose state a caller renders from this block, and the ``phase`` field
    #: alone would say "queued" with nothing to show about it. A queued receipt always
    #: carries ``state: "in_progress"``, which is the field a caller that never looks
    #: inside this block still branches on.
    queue: NotRequired[MoveQueueBlock]
    #: Present ONLY when the move carried scheduled state worth reporting: the two
    #: scheduled-state halves (see :class:`MoveCarryBlock`). The third addition to
    #: this shape since the contract was frozen, and additive like the others — the
    #: document a reader parses is unchanged for every move that carried nothing.
    #: The WAKES half is the carried-wake drill's remedy: a schedule that arrives
    #: is not a schedule that fires, and the receipt now says so when the
    #: destination's supervisor is not running (``notice``), or confirms the
    #: supervisor it relies on (``supervisor: "running"``).
    carry: NotRequired[MoveCarryBlock]
    #: The session's git working set (docs/design/move-working-set.md §3.4) —
    #: ABSENT for every move whose manifest is empty, so a chat-only session's
    #: receipt is unchanged byte for byte. Until the transfer half lands the block
    #: says ``transferred: false`` and every planned worktree reads
    #: ``left_behind``/``not_transferred``: the move was confirmed knowing that.
    working_set: NotRequired[dict[str, Any]]
    #: OFFLOAD ONLY, and ABSENT unless a resume on arrival was requested: what this
    #: (source) device asked the destination to do, because the destination's engage
    #: outcome never comes back on an offload (see :class:`MoveResumeRequested`). A
    #: recall carries ``engagement`` (the outcome) instead.
    resume_requested: NotRequired["MoveResumeRequested"]
    #: TREE MOVES ONLY (``network/tree_move.py``), absent otherwise: the destination's
    #: account of the subagent tree — ``carried`` (child ids promoted here) and
    #: ``left`` (``{"session_id", "reason"}`` rows this device declined).
    subagents: NotRequired[dict[str, Any]]


class MoveResumeRequested(TypedDict):
    """An offload's honest record of the resume it REQUESTED (UI #1978 QA Q-1).

    ``reason`` is ``"active"`` when the conversation was active at prepare time and
    the destination resumes it by default, ``"asked"`` for ``--engage-on-arrival``.
    ``session_id`` is the id the destination engages (the minted one for a keep).
    A request, not an outcome: the source cannot observe the destination's engage.
    """

    reason: Literal["active", "asked"]
    session_id: str


class MoveDryRun(TypedDict):
    """``request_move(..., dry_run=True)``: the working set the move WOULD carry.

    Nothing moved, so this is neither a receipt nor a refusal. It is a TypedDict
    rather than a bare ``dict[str, Any]`` in :func:`request_move`'s return union on
    purpose: a plain ``dict`` member defeats the ``ok`` discriminant, so a caller's
    ``assert result["ok"] is False`` no longer narrows to
    :class:`SessionMoveRefusal` and every refusal key read fails type-checking.
    ``ok: Literal[True]`` keeps the union discriminable.
    """

    ok: Literal[True]
    dry_run: Literal[True]
    session_id: str
    confirmation_required: bool
    working_set: dict[str, Any]


class MoveEngagement(TypedDict):
    """What the destination did about arriving live (``--engage-on-arrival``).

    A SEPARATE BLOCK ON A SUCCESSFUL RECEIPT, because the failure it can report is a
    different kind of failure from every refusal in :data:`MOVE_REFUSAL_CODES`:
    ``engaged: False`` means THE MOVE SUCCEEDED and the conversation was not started
    on this device. Collapsing the two would make a committed transfer look like a
    refused one, and a caller that retried on it would ask for something that has
    already happened.

    The fields are the engage op's own (``net_session_engage``), because this is
    that act: ``detail`` is the sentence the engage path gave when ``engaged`` is
    ``False``, and the state ("runtime joining") when it is ``True``.
    """

    engaged: bool
    detail: str
    #: The id engaged, which for a ``keep`` copy is the freshly minted one — the same
    #: id the receipt tells the caller to open.
    session_id: str
    #: ``"active"`` when the engage was the active-move resume's default rather than
    #: ``--engage-on-arrival`` (absent then): the conversation was busy, queued, had a
    #: running subagent or a turn within the keep-alive window when it moved.
    reason: NotRequired[Literal["active"]]
    #: The one continuation note's fate on an active resume: ``delivered`` (spooled
    #: for the runtime's boot drain), ``already_delivered`` (a retry of the same move,
    #: by its lease epoch) or ``failed`` (logged; the move still succeeded).
    arrival_note: NotRequired[str]


class SessionMoveRefusal(TypedDict):
    """``lop sessions move --json`` on refusal (exit status 1).

    ``phase_reached`` is ``None`` when nothing started. ``changed`` is the one
    field a front end must honour before retrying: ``False`` means nothing moved
    and a retry is safe; ``True`` means the move reached a phase it could not roll
    back from here, and the front end asks for status instead of retrying.
    """

    ok: Literal[False]
    code: str
    message: str
    session_id: str
    phase_reached: SessionMovePhase | None
    changed: bool
    #: The FRESH manifest on a :data:`WORKSET_REFUSAL_CODES` refusal, so the surface
    #: can show what the confirmation covers without a second preflight round trip.
    working_set: NotRequired[dict[str, Any]]


LifecycleAction = Literal["archive", "unarchive", "delete"]


# ---------------------------------------------------------------------------
# Progress: the in-memory history a refusal or a local verb reports from
# ---------------------------------------------------------------------------


class _Progress:
    """Per-relay move history, so a local verb can report the phases it saw.

    NOT durable state, deliberately: the truth about a move is the journal and the
    tombstone, both on disk, and a restarted relay rebuilds what it can from them
    (see :func:`_phases_from_disk`). This exists only because a phase list is a
    HISTORY — after the commit the journal is gone, and `committed` cannot be
    re-derived from a file that no longer says it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._phases: dict[str, list[MovePhaseStamp]] = {}
        self._events: dict[str, threading.Event] = {}
        #: The attempt token per session (see ``begin_attempt``). 0 = no attempt
        #: has been started here. A refusal carries the token of the invite it
        #: answers, so it can only end the wait it belongs to.
        self._attempts: dict[str, int] = {}
        self._refusals: dict[str, tuple[str, str, str, int | None]] = {}
        #: Completions, ATTRIBUTED to the attempt whose invite they answer (R5-1).
        #: A tokenless completion is kept apart, never folded into a tokenized one.
        self._done_attempt: dict[str, int] = {}
        self._done_untagged: set[str] = set()
        self._carry: dict[str, dict[str, Any]] = {}
        self._subagents: dict[str, dict[str, Any]] = {}
        self._owed_rollbacks: list[tuple[str, dict[str, Any]]] = []
        self._arrival_active: dict[str, bool] = {}
        self._workset: dict[str, tuple[dict[str, Any], str]] = {}
        self._workset_sent: dict[str, str] = {}
        self._working: dict[str, int] = {}
        self._notices: dict[str, dict[str, Any]] = {}

    @contextlib.contextmanager
    def working(self, session_id: str) -> Iterator[None]:
        """Marks this device busy on a step of ``session_id``'s handoff that has no journal
        entry yet: the prepare's folder checks and snapshots come before it is written."""
        with self._lock:
            self._working[session_id] = self._working.get(session_id, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                left = self._working.pop(session_id, 1) - 1
                if left > 0:
                    self._working[session_id] = left

    def is_working(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._working

    def note_notice(self, session_id: str, notice: dict[str, Any]) -> None:
        """Keep the data behind a refusal this device made, for its own receipt."""
        with self._lock:
            self._notices[session_id] = notice

    def take_notice(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._notices.pop(session_id, None)

    def note(self, session_id: str, phase: SessionMovePhase) -> None:
        """Record a phase AND signal its marker.

        The signal is what ``_await_own_progress`` waits on; without it the
        "queued" outcome was unreachable — the waiter polled an Event nothing
        ever set, so a queued move was reported as "nothing happened" while its
        driver ran to completion (round 3).
        """
        with self._lock:
            history = self._phases.setdefault(session_id, [])
            if phase not in [item["phase"] for item in history]:
                history.append({"phase": phase, "at": time.time()})
        self.signal(session_id, phase)

    def phases(self, session_id: str) -> list[MovePhaseStamp]:
        with self._lock:
            return list(self._phases.get(session_id, []))

    @staticmethod
    def _event_key(session_id: str, marker: str) -> str:
        """One session's slot for ``marker``. The ONE spelling of the key format:
        ``forget`` clears by this same prefix, and two spellings would drift."""
        return f"{session_id}:{marker}"

    def wait_for(self, session_id: str, marker: str, timeout: float) -> bool:
        with self._lock:
            event = self._events.setdefault(self._event_key(session_id, marker), threading.Event())
        return event.wait(timeout)

    def signal(self, session_id: str, marker: str) -> None:
        with self._lock:
            event = self._events.setdefault(self._event_key(session_id, marker), threading.Event())
        event.set()

    def signal_done(self, session_id: str, attempt: int | None) -> None:
        """Signal this move's completion, ATTRIBUTED to the attempt it answers.

        WHY (review r5 R5-1). Clearing the previous completion at ``begin_attempt``
        forgets a PAST answer; it does not identify the next one, so a ``done`` that
        crossed a retry late could still end the wait of an attempt that never
        produced it. The destination echoes the invite's token on the completion
        frame, so the signal now carries its own attribution. A frame from a peer
        too old to echo one is recorded as UNTAGGED: it is a real completion of
        *some* attempt, and it is never credited to a tokenized wait, which then
        falls through to the durable tombstone.
        """
        with self._lock:
            if attempt is None:
                self._done_untagged.add(session_id)
            else:
                self._done_attempt[session_id] = attempt
            event = self._events.setdefault(self._event_key(session_id, "done"), threading.Event())
        event.set()

    def wait_done(self, session_id: str, attempt: int | None, timeout: float) -> bool:
        """Whether ``attempt`` has completed here, waiting up to ``timeout``.

        Polls rather than waiting on the level-triggered event: that event is set by
        ANY completion, including one this attempt must not inherit, so waiting on it
        would return instantly and spin. ``attempt=None`` (a caller holding no token)
        keeps the pre-token reading: any completion at all counts.
        """
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            with self._lock:
                if attempt is None:
                    done = session_id in self._done_untagged or session_id in self._done_attempt
                else:
                    done = self._done_attempt.get(session_id) == attempt
            remaining = deadline - time.monotonic()
            if done or remaining <= 0:
                return done
            time.sleep(min(remaining, 0.02))

    def note_refusal(
        self,
        session_id: str,
        *,
        code: str,
        message: str,
        from_device: str,
        attempt: int | None = None,
    ) -> None:
        """Record the DESTINATION's refusal of a move THIS device invited.

        The offload's inviter watches its own durable progress and never asks the
        destination (§_offload), so a destination that refuses writes nothing here
        and the wait would run out its whole budget — measured on 2026-09-24 as 60 s
        against a refusal the destination produced in 3 ms (QA round 1, Q4a). The
        refusing device says so over the same link it was invited on, which is the
        only channel that carries the fact.

        ``from_device`` is kept so a refusal can only end the wait it belongs to: the
        inviter names the device it invited, and a member that was not the destination
        of this move cannot shorten it.
        """
        with self._lock:
            # THE TOKEN IS WHAT MAKES THIS RECORD PER-ATTEMPT, so an ABSENT one is
            # stored as absent and never stamped with the attempt in progress
            # (review r5 R5-1). A sentence that cannot name the attempt it answered
            # is that attempt's answer only, and crediting it to whichever attempt
            # happens to be running is how an old refusal ended a newer wait: the
            # retry then inherited an outcome it never produced.
            self._refusals[session_id] = (code, message, from_device, attempt)

    def refusal(
        self, session_id: str, *, from_device: str = "", attempt: int | None = None
    ) -> tuple[str, str] | None:
        """The recorded refusal for ``session_id``, or ``None``.

        ``from_device`` filters by who refused: an empty string takes any device's
        answer (a caller with no invite to match), and a named device ignores a
        refusal recorded by anybody else.

        ``attempt`` filters by WHICH ATTEMPT the sentence answers: the decision
        about a move is computed per attempt, from the state at that attempt, so a
        refusal recorded for an earlier attempt must not end this one's wait (see
        ``begin_attempt``). A caller holding no attempt — a surface asking whether
        anything refused this session at all — passes nothing and reads the last
        recorded sentence.
        """
        with self._lock:
            found = self._refusals.get(session_id)
        if found is None:
            return None
        code, message, device, token = found
        if attempt is not None and token != attempt:
            # UNCORRELATED (a peer from before the token echoed one, or another
            # attempt's answer) — so it cannot end a tokenized wait (R5-1). The
            # wait falls through to the durable tombstone instead of reporting a
            # sentence about a different attempt.
            return None
        if from_device and device != from_device:
            return None
        return code, message

    def owe_rollback(self, device_id: str, frame: dict[str, Any]) -> None:
        """Remember a rollback report the owner did not acknowledge."""
        with self._lock:
            self._owed_rollbacks.append((device_id, dict(frame)))

    def owed_rollbacks(self, device_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(frame) for owner, frame in self._owed_rollbacks if owner == device_id]

    def rollback_delivered(self, device_id: str, frame: dict[str, Any]) -> None:
        with self._lock:
            self._owed_rollbacks = [
                item for item in self._owed_rollbacks if item != (device_id, frame)
            ]

    def note_subagents(self, session_id: str, block: dict[str, Any]) -> None:
        """The destination's ``subagents`` block, for this side's receipt (like the carry)."""
        with self._lock:
            self._subagents[session_id] = dict(block)

    def subagents(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            found = self._subagents.get(session_id)
        return dict(found) if found is not None else None

    def note_carry(self, session_id: str, block: dict[str, Any]) -> None:
        """Record the DESTINATION's scheduled-state block for a move this device invited.

        The carried-wake drill's channel, and deliberately the SAME mechanism as
        :meth:`note_refusal`: the destination is the only device that can see its own
        supervisor, and the ``done`` frame is the one channel that carries the fact
        back. Unlike an engage outcome this is knowable BEFORE ``done`` is sent (it
        is part of the promote itself), so it crosses with the completion signal
        rather than after it.
        """
        with self._lock:
            self._carry[session_id] = dict(block)

    def carry(self, session_id: str) -> dict[str, Any] | None:
        """The recorded carry block for ``session_id``, or ``None``."""
        with self._lock:
            found = self._carry.get(session_id)
        return dict(found) if found is not None else None

    def note_arrival_active(self, session_id: str, active: bool) -> None:
        """Record the SOURCE's own "was it active" reading for a move it prepared.

        The offload's receipt is built by ``_offload`` while the reading is taken by
        ``_source_prepare`` (the destination's pull calls it), so the two halves meet
        here — the same in-relay channel the phases use. It is the ONLY fact this side
        has about an active-move resume: the engage runs on the destination AFTER
        ``done`` and its outcome never comes back (UI #1978 QA Q-1), so the receipt
        can honestly say a resume was REQUESTED (``resume_requested``) and nothing
        more.
        """
        with self._lock:
            self._arrival_active[session_id] = bool(active)

    def arrival_active(self, session_id: str) -> bool:
        """The recorded reading for ``session_id``; ``False`` when none was taken."""
        with self._lock:
            return self._arrival_active.get(session_id, False)

    def note_workset(self, session_id: str, outcome: dict[str, Any], *, from_device: str) -> None:
        """Record the DESTINATION's working-set outcome for a move this device invited.

        Same channel as :meth:`note_carry` (the ``done`` frame): an offload's receipt
        is built HERE, on the source, and without the destination's answer it could
        only show this device's pre-invite block — "the files stayed" while they had
        landed there (#4245). ``from_device`` is the authenticated link peer, so only
        the invited destination's answer is read back (see :meth:`workset`).
        """
        with self._lock:
            self._workset[session_id] = (dict(outcome), from_device)

    def note_workset_sent(self, session_id: str, *, to_device: str) -> None:
        """This device COMMITTED a move whose prepare bound a working set to
        ``to_device``: the files were sent. The offload receipt then says "check on
        <dest>" when no answer arrives — never the pre-invite "they stay" (#4245)."""
        with self._lock:
            self._workset_sent[session_id] = to_device

    def workset_sent(self, session_id: str, *, to_device: str) -> bool:
        with self._lock:
            return self._workset_sent.get(session_id) == to_device

    def workset(self, session_id: str, *, from_device: str) -> dict[str, Any] | None:
        """The outcome ``from_device`` reported for ``session_id``, or ``None``."""
        with self._lock:
            found = self._workset.get(session_id)
        if found is None or found[1] != from_device:
            return None
        return dict(found[0])

    def forget(self, session_id: str) -> None:
        """Drop EVERYTHING this relay holds in memory for ``session_id``.

        THE EVENTS MUST GO WITH THE PHASES AND REFUSALS, because their staleness is a
        LIE rather than a missing sentence: ``signal`` sets a level-triggered
        ``threading.Event`` that nothing else clears, and ``_await_own_progress``'s
        very first poll treats it as THIS move's completion. Before this clear
        existed, a session that had once moved OUT through a relay answered every
        LATER offload with an instant synthetic ``committed`` while nothing on the
        wire ran — and the busy refusal the protocol did produce was never consulted
        (measured live 2026-09-29, relay pid 20929: ~4 µs against the first move's
        8.7 s, no tombstone, no audit, nothing moved). A completion signal is about
        ONE move; clearing it here is what scopes it to one.
        """
        with self._lock:
            self._forget_locked(session_id)

    def _forget_locked(self, session_id: str) -> None:
        """``forget``'s body, and the first half of ``begin_attempt``.

        Split out because ``begin_attempt`` must clear and stamp under ONE
        acquisition of the lock: a refusal recorded between the clear and the
        token bump would be stamped with the previous attempt's token and so be
        shadowed for the attempt actually starting.
        """
        self._phases.pop(session_id, None)
        self._refusals.pop(session_id, None)
        self._done_attempt.pop(session_id, None)
        self._done_untagged.discard(session_id)
        # A carry block is about ONE move for the same reason the events are:
        # it describes the supervisor state AFTER one promote, and answering a
        # later move with it would be a claim about a stale adoption.
        self._carry.pop(session_id, None)
        self._subagents.pop(session_id, None)
        # Same scoping: an earlier move's "was active" must never claim a resume
        # was requested for this one.
        self._arrival_active.pop(session_id, None)
        self._workset.pop(session_id, None)
        self._workset_sent.pop(session_id, None)
        prefix = self._event_key(session_id, "")
        for key in [item for item in self._events if item.startswith(prefix)]:
            del self._events[key]

    def begin_attempt(self, session_id: str) -> int:
        """Start a FRESH attempt at moving ``session_id`` and return its token.

        WHY THIS EXISTS (review round 4, R4-1). The decision about a move is
        computed PER ATTEMPT, from the state at that attempt: a refusal is that
        attempt's answer, never a property of the session. Clearing alone was not
        enough — it forgot the PAST while leaving the fresh attempt unidentified,
        so a refusal that arrived late (the destination re-probes a busy owner for
        the whole ``wait_s`` it was given and reports whenever that ends) landed
        under the new attempt and ended its wait with a sentence about the old
        one. The token rides the invite, comes back on the ``refused`` frame, and
        is what :meth:`refusal` matches on, so a remembered refusal can neither
        outlive the attempt it described nor answer a later one.

        Called ONCE at the start of each move attempt (``_offload`` and the
        queue's ``_drive_copy``), never per poll: a second call inside one attempt
        would discard that attempt's own recorded facts mid-flight.
        """
        with self._lock:
            self._forget_locked(session_id)
            token = self._attempts.get(session_id, 0) + 1
            self._attempts[session_id] = token
            return token

    def attempt(self, session_id: str) -> int:
        """The token of the attempt in progress here (0 = none started)."""
        with self._lock:
            return self._attempts.get(session_id, 0)


_progress_lock = threading.Lock()
_progress: dict[int, _Progress] = {}


def progress_for(server: "RelayServer") -> _Progress:
    with _progress_lock:
        found = _progress.get(id(server))
        if found is None:
            found = _Progress()
            _progress[id(server)] = found
        return found


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def _device_block(server: "RelayServer", device_id: str, name: str = "") -> MoveDevice:
    return {
        "device_id": device_id,
        "name": name or server._member_name(device_id) or device_id,  # noqa: SLF001
    }


def _own_block(server: "RelayServer") -> MoveDevice:
    return {"device_id": server.identity.device_id, "name": server._own_label()}  # noqa: SLF001


def new_lease_epoch() -> str:
    """A fresh handoff epoch. Its only job is to be unique per handoff attempt."""
    return "e_" + os.urandom(4).hex()


def move_receipt_state(result: dict[str, Any]) -> Literal["completed", "in_progress"]:
    """The outcome a SUCCESS receipt reports, tolerating a document that predates it.

    ``state`` is authoritative when present — that is the contract, and every receipt
    this build produces carries it. It is absent only on a document built by a build
    (or a test) from before the field existed, and inferring it there keeps such a
    document rendering exactly as it always did: completed only when its last phase
    says the move reached an openable one and it carries no queue block. ONE function
    for the two surfaces that must agree (``cli._sessions_move_words`` and
    ``server.utils.desktop_mesh.transfer_receipt``), because two derivations of one
    fact is how a desktop says "the copy here is gone" about a queued move.
    """
    state = str(result.get("state") or "")
    if state == "completed":
        return "completed"
    if state == "in_progress" or isinstance(result.get("queue"), dict):
        return "in_progress"
    phase = str(result.get("phase") or "")
    if not phase:
        stamps = result.get("phases") or []
        if stamps and isinstance(stamps[-1], dict):
            phase = str(stamps[-1].get("phase") or "")
    return "completed" if phase in MOVE_OPENABLE_PHASES else "in_progress"


def _duplicate_refusal(
    server: "RelayServer",
    session_id: str,
    owner_device: str,
    *,
    phase_reached: SessionMovePhase,
    promoted: bool = True,
) -> SessionMoveRefusal:
    """The refusal for a commit the OWNER contradicts by still listing the id.

    ``changed`` is TRUE and that is the honest answer: this device's copy is promoted
    and its bytes are the conversation, so a caller must not retry as though nothing
    had happened. The sentence names the owner, both copies, the source's retrying
    cleanup and the one rule that keeps the state from becoming two diverging
    conversations.

    ``promoted=False`` IS A DIFFERENT STATE and gets its own words (review round 2,
    R2-2): the tombstone path checks the contradiction BEFORE the promote, so on that
    arm nothing was promoted and the only copy is still staged here while the owner
    still lists the id. Reusing the sentence above there claimed a committed copy the
    device does not have, and told the reader about "both copies" when there is one.
    """
    name = server._member_name(owner_device) or owner_device  # noqa: SLF001
    if promoted:
        state = (
            f"so both devices now list the same conversation. The copy here is "
            f"committed; {name}'s cleanup is retrying, and until it finishes do not "
            "edit both copies."
        )
    else:
        state = (
            "so this device did not promote the copy it holds. The verified copy is "
            f"still staged here and is adopted once {name}'s handoff completes; "
            "nothing here is openable yet, and this device is not one of two live "
            "copies."
        )
    return _move_refusal(
        session_id,
        "duplicate",
        f"{name} still lists {session_id} after the handoff, {state}",
        phase_reached=phase_reached,
        changed=True,
    )


def _owner_still_lists(transport: LinkTransport, session_id: str, *, to_device: str) -> bool:
    """Whether the owner still answers ``owner: true`` for a committed id.

    THE CONTRADICTION CHECK (``docs/design/mesh-move-outcome.md``, clause 1). A
    promoted copy plus a source that still holds its directory is two live copies of
    one id — the state INV-1 exists to prevent — and no acknowledgement can prove it
    is not happening: the old commit answered ``committed`` after a delete its own
    guards refused. So the destination asks the owner ONE short ``status`` frame and
    lets the owner's own record decide.

    SILENCE IS NOT A CONTRADICTION, and this is the asymmetry the contract rests on:
    with the new commit order the source RENAMES its directory out of ``sessions/``
    before it writes the tombstone and answers, so a ``committed`` answer that reached
    this device already implies the directory left the store. A peer that has since
    stopped answering (``Moved``), timed out, or answered a shape this build cannot
    read is therefore the proof it sent — only an explicit ``owner: true`` downgrades
    the move, because only an explicit answer is evidence AGAINST the commit.
    """
    try:
        status = transport.ask(
            {
                "op": "net_session_move",
                "phase": "status",
                "session_id": session_id,
                "to_device": to_device,
            },
            timeout=VERIFY_STATUS_TIMEOUT_S,
        )
    except Moved:
        # Unreachable, a timeout, or the owner's own ``not_owner`` refusal: none of
        # them says the directory is still there, so the commit answer stands.
        return False
    except Exception:  # noqa: BLE001 — verification is best-effort, never a second failure
        logger.warning(
            "mobility: could not verify the owner retired %s; treating the commit answer "
            "as the proof",
            session_id,
            exc_info=True,
        )
        return False
    return bool(status.get("owner"))


def _move_refusal(
    session_id: str,
    code: str,
    message: str,
    *,
    phase_reached: SessionMovePhase | None = None,
    changed: bool = False,
    working_set: dict[str, Any] | None = None,
) -> SessionMoveRefusal:
    refusal: SessionMoveRefusal = {
        "ok": False,
        "code": code,
        "message": message,
        "session_id": session_id,
        "phase_reached": phase_reached,
        "changed": changed,
    }
    # ADDITIVE AND ABSENT BY DEFAULT: only the working-set gate's refusals carry a
    # manifest, so every other refusal keeps the frozen five-key-plus-ok shape.
    if working_set is not None:
        refusal["working_set"] = working_set
    return refusal


#: ``created_at.json`` and ``cwd.json`` are the ONLY entries a bare remnant may hold:
#: they are the birth sidecars a ``Transcript`` construction publishes, so they are
#: the files a construction that never wrote a row leaves behind (see
#: :func:`_bare_remnant`). ``cwd.json`` joined it with the durable cwd record: a
#: transcript built with the creator's cwd and then abandoned is the same corpse,
#: and must not start blocking the promote it never did.
_REMNANT_ALLOWED_NAMES = frozenset({"created_at.json", "cwd.json"})


def _bare_remnant(directory: Path) -> bool:
    """A directory holding NO conversation: a corpse, not a session.

    THE SHAPE, MEASURED 2026-09-29 (the recall strand): constructing a
    ``Transcript`` MATERIALISES the directory it is pointed at and publishes
    ``created_at.json`` (``session/transcript.py``'s constructor), so a READER
    that never writes leaves exactly this remnant. The live writer found that
    night was a viewer on the device that does NOT own the id, running its
    owner-lost verdict (``session/attached.py``'s cut-off journalling); its
    corpse sat at the recall's promote target and made the promote refuse.

    STRICT ON PURPOSE, and this predicate is the only license the promote has to
    clear one: an EMPTY directory qualifies, and otherwise every entry must be
    the birth sidecar or an atomic write's killed temp (``*.tmp``, ``tmp*``). A
    transcript, a stamp, a lease/pid claim — or ANY other entry — means somebody
    could own or be writing this directory, and callers must treat it exactly as
    they always have.
    """
    try:
        children = list(directory.iterdir())
    except OSError:
        # A file, a vanished directory, an unreadable one: never a remnant.
        return False
    for child in children:
        if child.is_dir():
            return False
        name = child.name
        if name in _REMNANT_ALLOWED_NAMES or name.endswith(".tmp") or name.startswith("tmp"):
            continue
        return False
    return True


def _owned_here(server: "RelayServer", session_id: str) -> bool:
    """Is ``session_id`` this device's own? The stamp, not the directory.

    A directory whose ``mesh.json`` names another device is the leftover a crash
    leaves in a handoff window (§6.5), and answering "mine" for it here is how a
    moved-away session gets a runtime on the device it left.

    AND A BARE REMNANT IS NOBODY'S (measured 2026-09-29): with no stamp at all
    the answer used to be "mine" for any directory, so the empty corpse a
    viewer's cut-off verdict left (see :func:`_bare_remnant`) made every recall
    of that id answer ``already_local`` — a dead end, because the only complete
    copy was the one staged for the very move being refused. A transcript or
    anything else a session can hold still answers "mine"; a corpse does not.
    """
    from local_operator.session.placement import read_stamp

    directory = Path(server.root) / "sessions" / session_id
    if not directory.is_dir():
        return False
    stamp = read_stamp(server.root, session_id)
    if stamp is not None:
        home = stamp.home_device
        return not home or home == server.identity.device_id
    return not _bare_remnant(directory)


def _tombstone(root: Path, session_id: str) -> dict[str, Any]:
    from local_operator.network.projection import read_tombstones

    return read_tombstones(root).get(session_id) or {}


def _asking_device(link: Any, frame: dict[str, Any]) -> str:
    """Which device a move frame is FROM: the link's identity first, then the frame's.

    The link's device id is the identity the mesh ADMITTED (``PeerLink.device_id``, set
    where the handshake resolved the peer), so it is preferred over ``to_device``, a
    field the asker writes itself: a frame that claims to be the device a record names
    must not be believed by the reader of that record. The frame is the fallback for a
    caller with no admitted link — the handler driven directly, which is how a unit
    test reaches it.
    """
    return str(getattr(link, "device_id", "") or "") or str(frame.get("to_device") or "")


def _tombstone_names_this_device(server: "RelayServer", tombstone: dict[str, Any]) -> bool:
    """Whether the owner's record says the id went to THIS device and no other.

    THE PROMOTION PROOF IS AN IDENTITY, NOT AN EXISTENCE (review round 2, MAJOR). A
    tombstone is written by the device that handed the id away and names the ONE device
    that may adopt it (``projection.write_tombstone``); its presence on its own proves
    only that the id left its owner. A receiver whose handoff was rolled back KEEPS its
    verified bytes — deliberately, ``_reconcile_destination``'s rollback branch says so,
    and ``ready.json`` exempts them from the staging sweep for as long as they exist —
    so the owner can hand the same id to a different device later, and the older copy is
    then the copy of a handoff that no longer describes it. Promoting it would mint a
    SECOND OWNER for one id, the invariant this slice exists to enforce, with the OLDER
    copy winning.

    A record whose ``device_id`` is empty names nobody and is therefore not this device:
    a record that carries no destination cannot prove that any device may adopt.
    """
    return str(tombstone.get("device_id") or "") == server.identity.device_id


def _adopt_elsewhere_refusal(
    server: "RelayServer", session_id: str, tombstone: dict[str, Any]
) -> SessionMoveRefusal:
    """The refusal for a staged copy whose owner's record names ANOTHER device.

    It names the CONDITION rather than only the outcome, because the user's remedy is
    not "retry": the record would have to name this device for the bytes here to be
    adoptable, and the verb that adopts them has to run on the device it does name —
    the same rule Q1c applied to the refusals that used to say "run this from the
    device that holds it" and name a device that holds nothing.

    ``changed`` stays False and the phase stays None on purpose: nothing on this device
    moved, and the staged copy is left exactly where it is (it is the only copy here).
    """
    device_id = str(tombstone.get("device_id") or "")
    if not device_id:
        # A RECORD WITH NO TAKER, which today's writers cannot produce
        # (``projection.write_tombstone`` always writes the destination, and
        # ``_complete_handoff`` takes it from the journal) and a hand-edited or
        # truncated file can: it cannot be adopted anywhere, so naming a device or a
        # verb here would invent both. The sentence says only what is true.
        return _move_refusal(
            session_id,
            "third_device",
            f"{session_id} was handed away and its record names no device, so it does not "
            "name this one: the copy staged here is not this device's to adopt and "
            "nothing was changed",
        )
    name = str(tombstone.get("device_name") or "") or server._member_name(device_id)  # noqa: SLF001
    who = name or device_id
    return _move_refusal(
        session_id,
        "third_device",
        f"{session_id} was handed to {who}, not to this device: its record names {who}, "
        "so the copy staged here is not this device's to adopt and nothing was changed; "
        f"`lop sessions move {session_id} --to local` on {who} adopts it there",
    )


def _audit(server: "RelayServer", event: str, session_id: str, peer: str, **detail: Any) -> None:
    """One handoff record. Never raises: an audit loss cannot undo a move."""
    try:
        from local_operator.network.audit import AuditEvent

        server.audit.record(
            AuditEvent(
                event=event,
                actor=server.identity.device_id,
                subject=session_id,
                # QA Q7: a refusal recorded through here says so in ``outcome``.
                outcome=str(detail.pop("outcome", "ok")),
                network_id=detail.pop("network_id", ""),
                detail={"peer": peer, **detail},
            )
        )
    except Exception:  # noqa: BLE001 — a record is not a gate
        logger.debug("mobility: could not record %s for %s", event, session_id, exc_info=True)


# ---------------------------------------------------------------------------
# Retiring the source runtime (§6.3 step 3)
# ---------------------------------------------------------------------------


class _RetireOutcome(TypedDict):
    #: ``cold`` (nothing was running), ``retired``, ``busy`` (the runtime kept
    #: itself), ``viewed`` (another attach client is present) or ``too_old``
    #: (an owner that cannot honour the fence — a distinct state so the refusal
    #: can carry ``not_implemented`` rather than claiming a viewer exists).
    result: str
    #: The runtime's own words, verbatim, when it kept itself.
    sentence: str
    #: The pid of the runtime this call RETIRED, when it retired one. The prepare
    #: uses it to tell a write the departed runtime's OWN exit path made from a
    #: write nothing accounts for (see the re-digest below); absent for ``cold``,
    #: where no process existed to explain anything.
    pid: NotRequired[int]


def _retire_local_runtime(
    root: Path, session_id: str, *, deadline_s: float = MOVE_OP_DEADLINE_S
) -> _RetireOutcome:
    """Quiesce and retire this device's runtime for ``session_id``, if any.

    THREE OUTCOMES, and the middle one is the design's whole position on busy
    sessions (§6.4): the runtime re-asks its own idle predicate and either retires
    or answers ``kept: <reason>``, and a refusal CANNOT lose a turn that was in
    flight. So this never drains, never signals, and never waits on a turn.

    ``exclusive=True`` is what makes "a viewer is attached" a refusal rather than
    a race: the owner honours the fence only when no other attach client is
    registered, so a TUI or a phone holding the session blocks the move with the
    runtime's own sentence. Our own connection is the requester, so it is measured
    as nobody.
    """
    import asyncio

    from local_operator.mobile.attach_client import AttachClient, find_runtime_record

    record, pid = find_runtime_record(root, session_id)
    if record is None:
        # "NO RECORD" IS NOT "NOBODY IS WRITING". ``find_runtime_record`` returns
        # ``(None, pid)`` when a live process holds the transcript lease but has
        # published no discovery record: ``lop exec``, the headless REPL, the
        # server, or a runtime still booting. Reading that as ``cold`` let the
        # commit delete the directory out from under a live writer. The lease
        # claim is the authority here, read WITHOUT acquiring (see
        # ``session_lease.lease_holder``), and anything but a proven-absent
        # holder refuses — a runtime mid-boot is exactly when a delete does the
        # most damage, so "probably harmless" is not an answer this may give.
        refusal = _lease_refusal(root, session_id, pid)
        if refusal:
            return {"result": "viewed", "sentence": refusal}
        return {"result": "cold", "sentence": ""}
    if not getattr(record, "capabilities", None) or (
        _EXCLUSIVE_MOVE_CAPABILITY not in tuple(record.capabilities)
    ):
        # FAIL CLOSED: an owner too old to advertise the fence would ignore the
        # flag and retire under a live viewer, which is the one thing the fence
        # exists to prevent. A move is worth a /reload.
        return {
            "result": "too_old",
            "sentence": "this session's runtime is too old to be moved safely; reload it first",
        }

    async def _ask() -> str:
        client = AttachClient(
            lambda _projection: None,
            lambda _reason: None,
            locality="remote",
            on_operator_prompt=lambda copy: logger.debug("mesh move: %s", copy),
        )
        try:
            await client.connect(record, session_id)
            return await client.retire_now(exclusive=True)
        finally:
            client.close()

    try:
        answer = str(asyncio.run(_ask()))
    except Exception as exc:  # noqa: BLE001 — every failure here is a refusal, not a crash
        # An unreachable runtime is NOT evidence that it is idle, and the whole
        # point of the protocol is that O never deletes a directory something may
        # still be writing to. Refuse, with the transport's own words.
        return {
            "result": "busy",
            "sentence": (
                f"this session's runtime could not be asked to stop ({exc}), so it was not " "moved"
            ),
        }
    if answer == "retiring":
        if not _await_record_gone(root, session_id, deadline_s=deadline_s):
            return {
                "result": "busy",
                "sentence": (
                    "this conversation is still shutting down, so nothing was changed; "
                    "try again in a moment"
                ),
            }
        return {"result": "retired", "sentence": "", "pid": int(getattr(record, "pid", 0) or 0)}
    sentence = answer[len("kept:") :].strip() if answer.startswith("kept:") else answer
    from local_operator.session.runtime.types import VIEWED_MOVE_REFUSAL

    if sentence.startswith(VIEWED_MOVE_REFUSAL):
        # THE VIEWER BLOCKER, TOLD APART FROM BUSY-NESS (QA round 1, Q1; §5.4).
        # The runtime refused ONLY because another attach client is present —
        # its exclusive branch answers with this one sentence — and the outcome
        # vocabulary already names that case ``viewed``. The wire carries the
        # token as ``viewed_elsewhere``, which is what lets a notice offer
        # Queue ("move at the next safe point") instead of "wait for the
        # turn" for a blocker waiting cannot clear. The match is against the
        # SHARED constant the runtime writes
        # (``session/runtime/types.py``), so rewording either side cannot
        # silently collapse this back into ``busy``.
        return {"result": "viewed", "sentence": _busy_sentence(sentence)}
    return {"result": "busy" if sentence else "retired", "sentence": _busy_sentence(sentence)}


def _wait_seconds(value: Any) -> float:
    """A peer's ``wait_s`` as a number this side can hold, or ``0.0``.

    EVERY OTHER FIELD IN THE INVITE is read with ``or <default>`` on a type the
    reader can absorb; this one arrived as ``float(frame.get("wait_s") or 0.0)``, so
    a malformed value (``"soon"``, a list) raised out of the handler and turned a
    move into an exception instead of a refusal (review round 1, NIT). ``0.0`` is
    the honest reading of a wait that cannot be understood — it is the frame's own
    default — and the clamp is the same cap the CLI applies, so a peer cannot ask
    this side to re-probe for a week.
    """
    if isinstance(value, bool):
        # ``True`` is not a duration, and ``float(True) == 1.0`` would read as one.
        return 0.0
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return 0.0
    if seconds != seconds or seconds in (float("inf"), float("-inf")):
        # NaN fails its own equality and infinities pass the clamp below only by
        # accident of comparison; neither is a duration anybody asked for.
        return 0.0
    return min(max(0.0, seconds), MOVE_MAX_WAIT_S)


def _handoff_age(entry: dict[str, Any]) -> str:
    """The ``started Ns ago`` clause for a journal entry, or an honest unknown.

    ``float(existing.get("at") or 0.0)`` rendered ~1.79e9 seconds for an entry with
    no ``at`` — a number about the epoch rather than about the handoff. Every writer
    on this head stamps the field, so this is the defensive branch (review round 1,
    NIT), but a sentence whose whole job is legibility may not invent a number: the
    clause says what it does not know.
    """
    raw = entry.get("at")
    # ``isinstance`` RATHER THAN A BARE ``float()`` IN A ``try``: pyright reads
    # ``entry.get(...)`` as ``Any | None`` and rejects the call, and the narrowed
    # form is also the honest one — a bool is an ``int``, and ``True`` is not a
    # timestamp (type-check, 2026-09-27: this was the branch's only pyright error).
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return "started at an unknown time"
    at = float(raw)
    if at <= 0:
        return "started at an unknown time"
    return f"started {int(max(0.0, time.time() - at))}s ago"


def _busy_sentence(answer: str) -> str:
    """The owner's own words for a refused retire, or a sentence when it gave a TOKEN.

    THIS IS WHAT REACHES A PERSON. ``_source_prepare`` returns this string as the
    refusal's ``message``, and the design's contract for the mesh surface is that
    every refusal names its cause (``MOVE_REFUSAL_CODES``: "the source has a turn in
    flight; message is its idle reason verbatim"). Verbatim is right for a reason
    that is a sentence, and it is what the runtime's ``kept: <why>`` answers
    normally carry.

    Measured on the two-device rig 2026-09-26: the runtime's ``retire_now`` answered
    the bare token ``busy`` for a session parked in a turn (the reason word
    ``may_refresh`` returns for its own notice), and ``lop sessions move`` therefore
    printed ``{"code": "busy", "message": "busy"}`` — a machine word in the one
    field a person reads, with no cause and no remedy, beside every sibling refusal
    that is a full sentence. A token is now rendered into the sentence it stands
    for; anything that already reads as prose passes through untouched, so this can
    never overwrite a runtime's own explanation.
    """
    reason = answer.strip()
    if not reason:
        return ""
    if " " in reason or reason[-1] in ".!?:;":
        return reason
    if reason in {"busy", "working"}:
        # THE REMEDY NAMES ITS SURFACE (the /move papercut, 2026-09-29). ``--wait``
        # belongs to the CLI verb; the front ends that echo this sentence through a
        # composer (the TUI's ``/move --to``, and every surface that renders the
        # refusal verbatim) refuse the flag, so offering it bare invited a SECOND
        # refusal — ``/move --to takes only --keep, not '--wait'`` — about a flag the
        # reader could not use where they read it. The shell clause is what makes the
        # offer runnable; ``tui/session_move.py`` refuses the flag itself by the same
        # route, so the two sentences cannot disagree about where the wait lives.
        #
        # REVISIT IF THE TUI EVER GAINS ``--wait``, and move all three together: that
        # parse would then accept the flag, this sentence's shell clause would be
        # wrong for that surface, and ``tests/unit/network/test_mobility_busy_wait.py``
        # pins these exact words (review round 1, NIT-1).
        return (
            "this session is working right now, so nothing was moved; try again when the "
            "turn finishes; from a shell, pass --wait <seconds> to re-check"
        )
    return f"this session is not idle ({reason}), so nothing was moved"


_EXCLUSIVE_MOVE_CAPABILITY = "exclusive-move-v1"


def _lease_refusal(root: Path, session_id: str, record_pid: int | None) -> str:
    """The sentence refusing a move of a session whose lease is held, or ``""``.

    Two readings, and EITHER one refuses: the pid ``find_runtime_record`` already
    reported, and the lease claim itself. The second is what closes the case the
    first cannot see — a claim whose writer has not (yet) written the compatibility
    mirror that discovery reads.
    """
    from local_operator.session_lease import lease_holder

    holder, verdict = lease_holder(Path(root) / "sessions" / session_id)
    if verdict == "none" and record_pid is None:
        return ""
    who = holder or record_pid
    if verdict == "uncertain" and who is None:
        return (
            "this session's transcript lease could not be read, so it was not moved; "
            "nothing was changed"
        )
    return (
        f"this session is open in another Local Operator process (pid {who}) that "
        "published no runtime record, so it was not moved; close that process "
        "(or let it finish) and try again"
    )


def _departed_runtime_explains(directory: Path, pid: int) -> bool:
    """Whether ``pid``'s own exit record is on disk for this session.

    THE ATTRIBUTION THE PREPARE'S RE-CHECK NEEDS. ``stamps_valid`` compares size and
    mtime per member, so the runtime's own departure — the exit record it writes and
    the closing checkpoint row it appends — reads exactly like a concurrent writer.
    The exit record is that process's attestation that it reached its own exit path,
    and it names the run (pid + start), so its presence turns "something moved" into
    "the process we just retired finished leaving". Absent, unreadable, or naming
    another run, this answers False and the caller refuses as it always has.

    Best-effort by contract: a reader on a refusal path must never raise, and the
    fail-closed direction here is ``False`` — one retry, exactly the old behaviour.
    """
    if not pid:
        return False
    try:
        from local_operator.session.runtime import journal

        record = journal.read_exit_record(directory)
    except Exception:  # noqa: BLE001 — an unreadable record is no evidence
        return False
    return record is not None and int(getattr(record, "pid", 0) or 0) == pid


def _await_record_gone(root: Path, session_id: str, *, deadline_s: float) -> bool:
    """Wait for the runtime's discovery record to disappear (§6.3 step 4).

    A local viewer on O that dials a record which outlived its process gets a
    cryptic attach failure mid-handoff; waiting here is what makes the window
    silent. Bounded, and a timeout is reported as "still shutting down" rather
    than as success — the caller must not delete a directory whose writer has not
    provably left.
    """
    from local_operator.mobile.attach_client import find_runtime_record

    deadline = time.monotonic() + max(0.0, deadline_s)
    while time.monotonic() < deadline:
        record, _pid = find_runtime_record(root, session_id)
        if record is None:
            return True
        time.sleep(0.05)
    record, _pid = find_runtime_record(root, session_id)
    return record is None


# ---------------------------------------------------------------------------
# The transport: one place that turns a peer link into "ask and get a detail"
# ---------------------------------------------------------------------------


class Moved(Exception):
    """A peer answered a refusal. Carries the family's code and sentence."""

    def __init__(
        self, code: str, message: str, *, working_set: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        #: The owner's manifest when the refusal is the working-set gate's; it has to
        #: survive this exception because the refusal is raised two hops away from
        #: the surface that must render it.
        self.working_set = working_set


class LinkTransport:
    """``ask(frame) -> detail`` over one peer link.

    A refusal raised by the peer arrives as an ``error`` frame carrying the SENTENCE
    only — ``wire.refusal_frame`` deliberately drops the code, so a peer cannot
    learn which of membership, epoch or capability failed. The expected refusals of
    this protocol therefore travel INSIDE the ack as ``{"result": "refused", "code": …}``,
    which is also what the design's own sequence shows (§6.3 step 3). Both shapes are
    normalised here, so no caller has to know which one it got.
    """

    def __init__(self, server: "RelayServer", link: "PeerLink", session_id: str) -> None:
        self.server = server
        self.link = link
        self.session_id = session_id

    def ask(self, frame: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        request = {"req": self.server._next_relay_req(), **frame}  # noqa: SLF001
        if timeout is None:
            timeout = self.server.slow_request_timeout(str(frame.get("op") or ""))
        reply = self.link.request(request, timeout=timeout)
        if reply is None:
            raise Moved("unreachable", _unreachable(None))
        if reply.get("op") == "error":
            raise Moved("refused", str(reply.get("message") or "the peer refused that"))
        if reply.get("op") != "ack":
            raise Moved(
                "unreachable",
                "the peer answered something this build does not understand, so nothing was "
                "changed",
            )
        detail = reply.get("detail")
        if not isinstance(detail, dict):
            raise Moved(
                "unreachable",
                "the peer answered with nothing this build can read, so nothing was changed",
            )
        if str(detail.get("result") or "") == "refused":
            raw_ws = detail.get("working_set")
            # A peer's refusal block is rendered too (security S11): same scrub.
            from local_operator.network.workset_probe import scrub_peer_block

            raise Moved(
                str(detail.get("code") or "refused"),
                str(detail.get("message") or detail.get("detail") or "the move was refused"),
                working_set=(
                    scrub_peer_block(copy.deepcopy(raw_ws)) if isinstance(raw_ws, dict) else None
                ),
            )
        return detail


def _unreachable(peer: str | None) -> str:
    name = peer or "that device"
    return f"{name} is unreachable (no answer on its link); nothing was changed"


# ---------------------------------------------------------------------------
# The destination's half: pull, verify, ready, promote
# ---------------------------------------------------------------------------


def _staging_content_digest(
    server: "RelayServer",
    session_id: str,
    staging: Path,
    *,
    original_attachment: Path | None = None,
) -> str:
    """The digest of the bytes a copy holds, as the adopting device sees them.

    ``sync.copy_content_digest`` over the staging directory and this install's
    shared attachment store: the SAME function the owner runs over its own session
    directory, so the two values are comparable and the owner can commit on their
    equality (review round 1, M-2).
    """
    from local_operator.network import sync as sync_mod

    # THE BLOB DIRECTORY, not the config root: ``_member_stamps`` reads
    # ``<dir>/<ref>.bin``, so passing the root silently dropped every attachment from the
    # comparison — a copy whose blobs were all zeroed would have matched. Both ends pass
    # the same directory now, which is what makes the comparison mean what it says.
    return sync_mod.copy_content_digest(
        staging,
        session_id,
        Path(server.root) / "attachments",
        staged_original_attachment=original_attachment,
    )


_SKILL_PIN_ORIGINAL = ".skill-pin-original"
_UNSAFE_STAGING_REASON = (
    "the staged conversation was not adopted: its path must be contained in network/staging "
    "with no symlink components, and its handoff markers and attachment must be regular files"
)


def _plain_staging_sidecar(path: Path) -> bool:
    """Whether a staging sidecar is a regular file rather than a link to something else.

    THE SIDECAR NAMES ARE WHAT THE RECOVERY RENAMES OVER AND DELETES (see
    ``_verify_staging``), so a link there turns a rollback into a write outside the
    staged copy. Containment of the DIRECTORY — including Windows reparse points —
    is ``_contained_handoff_path``'s job and is not re-derived here; this answers
    only the entry's own type, the same question the credentials store's
    ``_checked_info`` asks of its own files.

    A HARD LINK IS ALLOWED HERE, which is why this is not ``_checked_info`` itself:
    the pin stores the attachment's original bytes by ``os.link``-ing them to
    ``_SKILL_PIN_ORIGINAL``, so a pinned sidecar legitimately carries ``st_nlink 2``.
    ``lstat`` keeps the entry's own mode and attributes, so an alias the kernel would
    follow (a symlink, a reparse point, or a directory named like a marker) is
    refused while the sidecar's own inode passes.
    """
    info = path.lstat()
    reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    if getattr(info, "st_file_attributes", 0) & reparse:
        return False
    return stat.S_ISREG(info.st_mode)


def _staging_for_verification(root: Path, session_id: str, staging: Path) -> Path | None:
    from local_operator.resume import ATTACHMENT_SIDECAR_NAME

    checked = _contained_handoff_path(
        root, staging, parent_parts=("network", "staging"), leaf=session_id
    )
    if checked is None:
        return None
    # The restore touches these sidecars before _promote runs its own check.
    # Other members of the copy are content, not rollback paths.
    for name in ("ready.json", _SKILL_PIN_ORIGINAL, ATTACHMENT_SIDECAR_NAME):
        try:
            if not _plain_staging_sidecar(checked / name):
                return None
        except FileNotFoundError:
            continue
        except OSError:
            return None
    return checked


def _verify_staging(
    server: "RelayServer", session_id: str, staging: Path, ready: dict[str, Any]
) -> tuple[str, str] | None:
    """Re-hash a staged copy against what ``ready.json`` recorded, before adopting.

    THE LAST CHECK BEFORE THE ONLY ``os.replace`` INTO ``sessions/``. The
    destination re-derives the digest of the bytes it is about to promote and
    compares it with the value it wrote when it verified the copy; a mismatch — a
    truncation between the two moments, a disk that reported the write and kept
    less, a staging directory somebody edited — refuses the promote and leaves
    ``sessions/`` untouched. Returning the sentence rather than raising keeps the
    callers' two refusal shapes (result/refusal documents) intact.

    A ``ready.json`` with no ``content_digest`` is a copy from a build that did not
    record one, and it is refused rather than trusted: the whole point of the field
    is that the adopting device has a value to check against.
    """
    checked = _staging_for_verification(Path(server.root), session_id, staging)
    if checked is None:
        return "unsafe_staging", _UNSAFE_STAGING_REASON
    expected = str(ready.get("content_digest") or "")
    if not expected:
        return (
            "digest_mismatch",
            "the copy of that conversation was staged before this build recorded what it "
            "verified, so it was not adopted; asking again evaluates it from scratch",
        )
    # An interrupted pin leaves the source's original bytes under the rollback
    # marker. Hash those bytes under their original name before changing either
    # file, so a digest refusal leaves the verified-copy evidence untouched.
    backup = checked / _SKILL_PIN_ORIGINAL
    original = backup if backup.is_file() else None
    if (
        _staging_content_digest(server, session_id, checked, original_attachment=original)
        != expected
    ):
        return (
            "digest_mismatch",
            "the staged copy of that conversation no longer matches the bytes that were "
            "verified, so it was not adopted and nothing was deleted",
        )
    if original is not None:
        from local_operator.resume import ATTACHMENT_SIDECAR_NAME

        try:
            original.replace(checked / ATTACHMENT_SIDECAR_NAME)
            # rename is a no-op if both names still point at the original inode.
            original.unlink(missing_ok=True)
        except OSError:
            logger.exception("mobility: could not restore staged skill metadata for %s", session_id)
            from local_operator.i18n.keys import network_skill_transfer
            from local_operator.i18n.text import tr

            return "digest_mismatch", tr("network.skill_transfer")(
                network_skill_transfer.receipt_write_failed()
            )
    return None


def _manifest_digest(plan_id: str, transcript_digest: str) -> str:
    """The plan-and-transcript digest, for the handoff journal's own record.

    NOT EVIDENCE, and deliberately no longer the value a commit decides on. It is
    computed from the OWNER's own manifest and (before this round) echoed back by
    the destination unchanged, so comparing it proved only that the destination
    could copy a string it was handed — a zeroed digest and a truncated copy both
    committed through it (review round 1, M-2). What the owner decides on is
    ``sync.copy_content_digest``: a digest each end derives from its OWN bytes.
    """
    import hashlib

    return "sha256:" + hashlib.sha256(f"{plan_id}|{transcript_digest}".encode()).hexdigest()


def _queued_receipt(
    session_id: str,
    queue: dict[str, Any],
    *,
    keep: bool,
    from_block: MoveDevice,
    to_block: MoveDevice,
    root: str | Path | None = None,
    carry: dict[str, Any] | None = None,
) -> SessionMoveResult:
    """A queued accept as a receipt — SUCCESS, carrying the queue's own phase.

    ONE constructor for both routes (the offload's and the recall's) so the shape
    cannot drift; the phase reported is the RECORD's current phase, defaulting to
    ``queued`` for a projection older than the key (additive-read discipline).

    ``phases`` prefers the record's own history: the record is the durable truth
    and its stamps are exactly what a surface shows for "where is my move". The
    fallback is one synthetic ``queued`` stamp so the field is never empty.
    """
    phase = str(queue.get("phase") or "queued")
    history = queue.get("phases")
    stamps: list[MovePhaseStamp] = (
        [cast(MovePhaseStamp, item) for item in history if isinstance(item, dict)]
        if isinstance(history, list) and history
        else [{"phase": "queued", "at": time.time()}]
    )
    result: dict[str, Any] = {
        "ok": True,
        "session_id": session_id,
        "new_session_id": session_id,
        "mode": "keep" if keep else "move",
        "from_device": from_block,
        "to_device": to_block,
        "phase": phase,
        "phases": stamps,
        "queue": queue,
        # IN PROGRESS, NOT COMPLETED: the intent is durable and the driver owns it,
        # but no byte has been copied yet. This is the field a surface renders, and
        # it is why a queued receipt can never again read as "Moved".
        "state": "in_progress",
    }
    # THE QUEUED DROP PROMISES ITS STASH UP FRONT (QA round 2). The record knows
    # the flag; the source still holds the definitions, so the receipt can name
    # the path the run will move them to and the count it will move. Without
    # this, a queued drop said nothing about the definitions until (or unless)
    # the resume ran.
    # THE CARRY COMES FROM THE SOURCE (round 3, MAJOR 1). A recall runs on the
    # DESTINATION: its root holds no queue record and no definitions, so computing
    # anything here from ``root`` can only answer nothing. The source's reply
    # carries its block; the record's stamped promise is the fallback; only a
    # source-local caller (which HAS the tree) recomputes.
    explicit = carry if isinstance(carry, dict) and carry.get("session_roles_notice") else None
    if explicit is not None:
        result["carry"] = dict(explicit)
    elif bool(queue.get("drop_session_roles") or False):
        # THE STAMP IS A QUEUE-TIME FACT (round 4): it is written at enqueue and
        # re-read on a re-delivery after the safe point, when the live tree may
        # have gained definitions. Trust it ONLY while the record is still
        # `queued`; afterwards the live tree (still here until the commit) is the
        # count the stash will hold.
        phase = str(queue.get("phase") or "")
        queued_now = phase in ("", "queued")
        notice = str(queue.get("session_roles_notice") or "").strip() if queued_now else ""
        count = int(queue.get("session_roles") or 0) if queued_now else 0
        if root is not None:
            try:
                names = _session_role_definitions(root, session_id)
            except _SessionRolesUnreadable:
                names = []
            if names:
                count = len(names)
                notice = _session_roles_notice(
                    len(names),
                    str(from_block.get("name") or "this device"),
                    session_roles_stash_path(root, session_id),
                    # Still prospective until the record reaches a terminal
                    # phase: a paused/copying re-delivery has not stashed yet.
                    future=phase not in ("resumed", "failed", "cancelled"),
                )
        if notice:
            result["carry"] = {
                "session_roles": count,
                "session_roles_notice": notice,
            }
    if queue.get("subagents_notice"):
        # Stamped on the record by the owner, so both routes and every re-delivery say it.
        result["carry"] = {
            **(result.get("carry") or {}),
            "subagents_notice": str(queue["subagents_notice"]),
        }
    if isinstance(queue.get("subagents"), dict):
        result["subagents"] = queue["subagents"]
    return cast(SessionMoveResult, result)


def _approved_scope(
    consent: Mapping[str, Any] | None, arrival: Mapping[str, Any] | None, *, recall: bool
) -> str:
    """The scope digest the transfer binding must cover (``destination_transfer``).

    On a recall the operator HERE confirmed a digest, so that is the approved
    manifest; on an invite the confirmation happened on the owner and the arrival
    block it sent states the digest the gate admitted.
    """
    if recall and isinstance(consent, Mapping) and consent.get("confirm"):
        return str(consent.get("confirm") or "")
    if isinstance(arrival, Mapping):
        return str(arrival.get("scope_digest") or "")
    return ""


def _destination_move(
    server: "RelayServer",
    session_id: str,
    *,
    transport: LinkTransport,
    keep: bool,
    wait_s: float,
    owner_device: str,
    owner_name: str,
    asked: bool = False,
    adopt_under_id: str = "",
    engage_on_arrival: bool = False,
    no_engage_on_arrival: bool = False,
    unattended: bool = False,
    queue: bool = False,
    request_id: str = "",
    resume_queued: bool = False,
    drop_session_roles: bool = False,
    working_set: dict[str, Any] | None = None,
    invite_attempt: int | None = None,
) -> tuple[SessionMoveResult | None, SessionMoveRefusal | None, str]:
    """Pull ``session_id`` from its owner and adopt it here. THE destination path.

    Returns ``(result, refusal, new_id)``. ``asked`` distinguishes the offload
    (the owner invited us, so no status/prepare handshake is owed) from a recall.

    ``adopt_under_id`` is the id a ``keep`` copy must be adopted under, for the one caller
    that has to name it BEFORE this function runs: an invite acks the id the pull will
    use, so the inviter's receipt names a session that will exist (QA delta, Q-D2).
    Empty means "mint one here", which is what every uninvited caller does. It is NOT
    called ``target_id``: that name belongs to the id this session is adopted under
    (``session_id`` for a move, the mint for a copy), and one parameter holding both
    meanings is how the receipt and the directory drifted apart in the first place
    (Aida round 2, nit 4).

    The phases are reported as they happen, and the caller's contract only requires
    that a SUCCESS reports an openable phase — so a move that stopped at
    ``committed`` (the destination holds it, the source's cleanup confirmation is
    still in flight) is a success, which is exactly what §6.3 step 18 says about
    ``done`` being best-effort.

    ``engage_on_arrival`` is the ONE opt-in step this path has beyond the protocol
    (§6.3 step 17's ``--open``, spelled as a flag): the conversation is engaged here
    as soon as it has arrived, so it is live on this device without a first prompt.
    Default off, and absent from the receipt when off, so a caller that does not ask
    for it — every caller that existed before this parameter — gets the identical
    move it always got. It is NOT turn handoff and cannot become one: it runs AFTER
    the move has committed, it gives the runtime no work, and a session with a turn
    in flight is still refused by the owner before any of this can start (§6.4).
    """
    from local_operator import fork as fork_mod
    from local_operator.network import move_team
    from local_operator.network import sync as sync_mod
    from local_operator.network import tree_move
    from local_operator.resume import ORIGIN_FORK, mark_session_origin
    from local_operator.session.placement import (
        HANDOFF_PHASE_HANDING_OFF,
        MeshStamp,
        SessionPlacement,
        clear_handoff_entry,
        write_handoff_entry,
        write_stamp_into,
    )

    progress = progress_for(server)
    me = server.identity.device_id
    phases: list[MovePhaseStamp] = []
    # MAY THE OWNER SEND ITS WORKING FILES HERE (security-lead ruling, #4245)? A
    # recall (not ``asked``) is this device's own operator asking; an invite needs
    # ``workset_import`` on THIS device's row for the authenticated owner. Read now
    # for the prepare's ``import`` flag; ``destination_transfer`` re-reads it.
    from local_operator.network import workset_move as _ws_move

    link_network_id = str(getattr(getattr(transport, "link", None), "network_id", "") or "")
    import_authority = _ws_move.import_authority(
        server.root, owner_device, recall=not asked, network_id=link_network_id
    )

    def note(phase: SessionMovePhase) -> None:
        if phase not in [item["phase"] for item in phases]:
            phases.append({"phase": phase, "at": time.time()})
        progress.note(session_id, phase)

    lease_epoch = ""
    manifest: dict[str, Any] = {}
    session_roles_left = 0
    #: The working directory the SOURCE last used for this conversation, when it
    #: knows one. ``""`` for an older peer (the key is additive) and for a session
    #: with no cwd anywhere — see ``_source_prepare``'s ``cwd`` and
    #: ``carry.rewrite_host_cwd``.
    source_cwd = ""
    #: The project rows the source linked this session to (``carry.linked_project_rows``);
    #: ``[]`` from an older peer. Carried into ``ready.json`` and merged at the promote.
    carried_projects: list[Any] = []
    attempts = 0
    while True:
        try:
            status = transport.ask(
                {
                    "op": "net_session_move",
                    "phase": "status",
                    "session_id": session_id,
                    "to_device": me,
                }
            )
        except Moved as refusal:
            if refusal.code == "unreachable":
                return None, _move_refusal(session_id, "unreachable", refusal.message), ""
            return None, _move_refusal(session_id, refusal.code, refusal.message), ""
        if str(status.get("result") or "") == "tombstone":
            tombstone = status.get("tombstone") or {}
            if not _tombstone_names_this_device(server, tombstone):
                # THE RECORD NAMES ANOTHER DEVICE (review round 2, MAJOR), so there is
                # nothing here to finish: the collapse of "a record exists" into "the
                # record is mine" is how a stale staged copy becomes a second owner.
                # Checked on THIS side rather than trusted from the peer's answer,
                # because the promote below is the irreversible act.
                return None, _adopt_elsewhere_refusal(server, session_id, tombstone), ""
            # THE CRASH WINDOW THIS EXISTS FOR (§6.5 row 5): the owner already
            # committed and we may hold a verified staging directory. Ask for what
            # we have and finish; there is no `prepare` to make, the id is gone.
            return _finish_from_tombstone(server, session_id, owner_device=owner_device)
        if not status.get("owner"):
            return (
                None,
                _move_refusal(
                    session_id,
                    "not_owner",
                    f"{owner_name or owner_device or 'that device'} does not hold "
                    f"{session_id} any more, so nothing was moved",
                ),
                "",
            )
        pending = status.get("pending") or {}
        # WHETHER THE OWNER HAS IT ARCHIVED, asked for once here and carried to the
        # promote in ``ready.json`` (see that file's ``archived`` field). Default
        # False so a peer too old to send the field behaves exactly as before.
        archived = bool(status.get("archived"))
        if pending and str(pending.get("to_device") or "") != me:
            return (
                None,
                _move_refusal(
                    session_id,
                    "in_progress",
                    "another move of that conversation is already under way, so nothing was "
                    "changed here",
                ),
                "",
            )
        try:
            prepared = transport.ask(
                {
                    "op": "net_session_move",
                    "phase": "prepare",
                    "session_id": session_id,
                    "to_device": me,
                    "mode": "keep" if keep else "move",
                    "resume": bool(pending),
                    "have": {},
                    move_team.KEY: move_team.CAPABILITY,
                    # THE QUEUE REQUEST rides the prepare, additively: an owner
                    # older than the key ignores it and answers ``busy`` exactly as
                    # before — so ``--queue`` against a pre-queue fleet degrades to
                    # today's refusal rather than to a promise nobody keeps. The
                    # REQUEST ID is what makes a re-delivery idempotent (the same
                    # request re-probes; a different one gets ``in_progress``),
                    # and the requester is who asked, kept for the record.
                    "queue": bool(queue),
                    "request_id": request_id,
                    "requester": me,
                    # THE QUEUE'S OWN COMMIT (§5.4). This device is pulling
                    # because the owner's queue record invited it back; the
                    # field is the source's proof that this particular prepare
                    # is the record's own transfer and not a third party's
                    # second move — see ``_source_prepare``'s queue guard.
                    "resume_queued": bool(resume_queued),
                    # A RECALL says so, so a source holding subagents refuses it
                    # before anything moves (``tree_move.RECALL_KEY``; PR2 carries
                    # the tree on a recall too). An older source ignores the key.
                    tree_move.RECALL_KEY: not asked,
                    # LOH-9 S2: without this the SOURCE refuses a conversation that
                    # owns session definitions (see ``_source_prepare``); sent on
                    # every prepare so the key's presence does not depend on a
                    # boolean, and an older source ignores it.
                    "drop_session_roles": bool(drop_session_roles),
                    # THE USER'S WORKING-SET CONSENT (design §4, §11.1): the owner's
                    # gate compares ``confirm`` with the scope digest of the manifest
                    # it computes for THIS device's authenticated id. Sent on every
                    # prepare — ``confirm: None`` is "nothing confirmed", which is
                    # what an old requester's missing key also reads as.
                    "working_set": {
                        **_consent_frame(working_set),
                        # ``False`` → the owner keeps the files (session-only move).
                        "import": bool(import_authority),
                    },
                }
            )
        except Moved as refusal:
            if refusal.code == "busy" and wait_s > 0:
                # §6.4: a FRESH idle probe every 5 s. Each retry can land, and none
                # of them can lose a turn — the runtime re-asks its own predicate.
                remaining = wait_s - attempts * MOVE_WAIT_POLL_S
                if remaining > 0:
                    attempts += 1
                    time.sleep(min(MOVE_WAIT_POLL_S, remaining))
                    continue
            code = refusal.code if refusal.code in MOVE_REFUSAL_CODES else "refused"
            if not asked and code in ("working_set_unconfirmed", "working_set_changed"):
                # A RECALL's consent card is this refusal when no dry run preceded it:
                # the operator copies the digest from this block, so it is what they read.
                _record_recall_scope(transport, session_id, refusal.working_set)
            return (
                None,
                _move_refusal(session_id, code, refusal.message, working_set=refusal.working_set),
                "",
            )
        if str(prepared.get("result") or "") == "queued":
            # THE SOURCE ACCEPTED THE QUEUE (design note §5.4) — the conversation is
            # NOT coming now: the owner holds the intent durably and will invite THIS
            # device back when its writer reaches a safe point. Report the queue's
            # own phase as the move's (the additive half of the vocabulary) with the
            # record's projection, so a receipt can render it and a UI can offer
            # cancel. NOTE what is deliberately absent: no manifest, no staging, no
            # adopt — the copy has not started, and a caller that treated "queued"
            # as "prepared" would resume against a plan nobody wrote.
            #
            # Bound once and handed to the receipt: a second ``prepared.get``
            # call would be a fresh ``Any`` to a type checker even though the
            # value cannot differ.
            raw_queue = prepared.get("queue")
            queue_block = dict(raw_queue) if isinstance(raw_queue, dict) else {}
            raw_carry = prepared.get("carry")
            return (
                _queued_receipt(
                    session_id,
                    queue_block,
                    keep=keep,
                    from_block=_device_block(server, owner_device, owner_name),
                    to_block=_own_block(server),
                    carry=dict(raw_carry) if isinstance(raw_carry, dict) else None,
                ),
                None,
                "",
            )
        # THE OWNER'S ARRIVAL BLOCK for the working set, carried into this receipt
        # verbatim (absent when the session has none, and from an older owner).
        raw_workset = prepared.get("working_set")
        # Scrubbed (security S11): its recipes reach the receipt and the model's
        # arrival note as "recreate with: <run>".
        from local_operator.network.workset_probe import scrub_peer_block

        arrival_workset = (
            scrub_peer_block(copy.deepcopy(raw_workset)) if isinstance(raw_workset, dict) else None
        )
        # The SOURCE's reading of "was it active" (``_arrival_active``), absent from an
        # older owner — which therefore keeps today's cold arrival.
        arrival_active = bool(prepared.get("arrival_active") or False)
        # PR B: present only when the owner decided the files travel (this device's
        # prepare said it speaks the transfer protocol AND the user's consent covered
        # sending them). Absent from an older owner, which keeps PR A's behaviour.
        raw_offer = prepared.get("workset_transfer")
        workset_offer = dict(raw_offer) if isinstance(raw_offer, dict) else None
        lease_epoch = str(prepared.get("lease_epoch") or "")
        manifest_raw = prepared.get("manifest")
        manifest: dict[str, Any] = manifest_raw if isinstance(manifest_raw, dict) else {}
        # HOW MANY DEFINITIONS THE SOURCE LEFT BEHIND. The SOURCE owns this count
        # (it read the store before its commit deleted the directory); this side
        # only carries it into the receipt. Absent on an older peer => 0.
        session_roles_left = int(prepared.get("session_roles") or 0)
        stash_raw = str(prepared.get("session_roles_stash") or "")
        roles_stash = Path(stash_raw) if stash_raw else None
        source_cwd = str(prepared.get("cwd") or "")
        raw_projects = prepared.get("projects")
        carried_projects = raw_projects if isinstance(raw_projects, list) else []
        note("prepared")
        break

    target_id = session_id
    if keep:
        # ONE MINT, AND IT IS THIS DEVICE'S (QA delta, Q-D2). A ``--keep`` copy is
        # created HERE, so the directory that appears is the one this id names — an
        # inviter that minted its own would publish a receipt naming a session no
        # device holds, and the follow-up move the user is told to run would answer
        # "no device in this network holds …". The invited path therefore hands its
        # own mint down (``_destination_invite``), because its ack has to carry the id
        # before this thread has run at all.
        target_id = adopt_under_id or fork_mod.new_session_id()
    staging = sync_mod.staging_dir(server.root, target_id)
    try:
        sync_mod.sync_from(
            server.root,
            session_id,
            ask=transport.ask,
            owner_device=owner_device,
            into=staging,
            # THE STORE ROOT, NOT THE BLOB DIRECTORY. ``_destination_for`` appends
            # the store-relative name (``attachments/<d>.bin``) to whatever it is given,
            # so handing it ``<config>/attachments`` put every blob at
            # ``<config>/attachments/attachments/<d>.bin`` — a path nothing reads,
            # which is why images in a moved conversation did not load on the device
            # they moved to (review round 1, M-1).
            attachments_root=Path(server.root),
            write_cursor=False,
            # A MOVE'S DESTINATION IS NOT A REPLICA HOLDER: see ``sync._plan``.
            purpose="move",
        )
    except sync_mod.SyncRefused as refusal:
        # A ROLLBACK, not a failure (§6.3 step 12): the source still holds an intact
        # directory and no writer, so the honest report is "nothing moved".
        _report_destination_rollback(transport, session_id, lease_epoch, refusal.code)
        _roll_back_destination(server, session_id, staging)
        return (
            None,
            _move_refusal(
                session_id,
                "digest_mismatch" if refusal.code == "digest_mismatch" else refusal.code,
                refusal.message if refusal.code == "digest_mismatch" else refusal.message,
            ),
            "",
        )
    except Moved as refusal:
        # A PEER-LINK FAILURE MID-COPY IS A REFUSAL, NOT AN EXCEPTION. ``sync_from``'s
        # ``ask`` raises ``Moved`` when the source stops answering between chunks —
        # measured live on 2026-10-21, where the escape tore down the relay's
        # ``mesh-control-conn`` thread and the CLI read a wedged relay
        # (``relay_unavailable``) while the source kept a ``prepared`` journal that
        # refused every retry. Nothing has committed here (the owner only commits on
        # the later ``ready``), so the partial staging is swept exactly as a
        # ``SyncRefused`` is. The sentence has to say the SOURCE still holds the
        # conversation: that is what makes a retry safe, and why the source's own
        # journal may need its relay restarted before it can be re-prepared.
        # THE SOURCE MUST BE TOLD, and this is the half that fixes the wedge: without
        # it the source keeps a ``prepared`` entry whose only reaper is its own relay
        # restarting (the instance rule skips a live writer), so every retry answers
        # ``in_progress`` about a move that no longer exists anywhere.
        _report_destination_rollback(transport, session_id, lease_epoch, refusal.code)
        _roll_back_destination(server, session_id, staging)
        dest = str(server._own_label())  # noqa: SLF001
        holder = owner_name or owner_device or "the source"
        if dest == holder:
            # NAMES ARE NOT UNIQUE (m1): two members can share one, and the
            # sentence's whole job is to say which device discarded a copy and
            # which one still holds the only one.
            dest = f"{dest} (this move's destination)"
            holder = f"{holder} (the source)"
        # THE CAUSE MAY NOT STACK A SECOND STATE CLAIM (D1). The production cause
        # for a dead link is ``_unreachable(None)``'s "that device is unreachable
        # (no answer on its link); nothing was changed" — appended above the rest,
        # it says "nothing was changed" and then says the destination discarded a
        # copy and the source is paused, which contradict each other in one
        # sentence. The trailing clause is dropped, and for an unreachable peer the
        # cause names the HOLDER instead of "that device" (which the destination
        # reading it cannot resolve). Other codes keep the producer's own sentence,
        # minus the same trailing clause.
        cause = str(refusal.message)
        # ONE TRAILING PERIOD BELONGS TO THE COMPOSED SENTENCE (R4-4), not to the
        # producer's fragment: strip it before the clause so a peer message ending
        # in a period cannot produce ".." when the sentence appends its own.
        if cause.endswith("."):
            cause = cause[:-1]
        for clause in (
            "; nothing was changed",
            "; nothing has changed",
            # ``LinkTransport.ask``'s "the peer answered something this build does
            # not understand" / "answered with nothing this build can read" pair
            # joins the same claim with a COMMA, and those are real producer
            # sentences a destination composes its notice over (R5-1).
            ", so nothing was changed",
            ", so nothing has changed",
        ):
            if cause.endswith(clause):
                cause = cause[: -len(clause)]
                break
        # R4-2: the holder-named rewrite is for a LINK-LEVEL silence only. A peer
        # that ANSWERED with code unreachable (a build that does not understand the
        # op, a refusal it composed itself) did not stop answering, and claiming it
        # did would be a false diagnosis of a working link.
        # THE CAUSE NAMES WHAT WAS OBSERVED, NOT A GUESS ABOUT THE PEER (2026-10-25).
        # "``<holder>`` stopped answering during the copy (no answer on its link)" was
        # FALSE on the live failure that produced it: the source's relay was up, PID
        # unchanged, NRestarts=0, listening, and it had answered ``prepare`` 40 s
        # earlier. What actually happened was LOCAL to this device — the plan it sent
        # back was over the link's record limit, so this side's own writer thread
        # closed the link (``cause=error`` in both audit logs, milliseconds apart) and the
        # waiting request was failed by ``fail_replies``. A move's copy can fail with
        # no peer fault at all, and a sentence that asserts silence sends the operator
        # to restart a healthy service. So the cause now says only what is known, and
        # the recovery is what the fix makes possible: run the move again.
        # ONLY THE TRANSPORT'S OWN SILENCE SENTENCE IS REWORDED. A peer that ANSWERED
        # (an error frame, a build too old to know the op) composed its own words about
        # another machine's silence, and rewriting those would be this device inventing
        # a cause it never observed — the R4-2 rule that already governs the cause here.
        if refusal.code == "unreachable" and "no answer on its link" in cause:
            cause = (
                "the copy could not be completed over this link (it closed before the "
                "transfer finished)"
            )
        if keep:
            # A COPY LEAVES THE SOURCE RUNNING AND JOURNALS NOTHING (U8), so
            # "paused" and "restart" would be false: there is no handoff to
            # unpick, and the source must not be told to stop its conversation.
            sentence = (
                f"{cause}. {dest} discarded its partial copy; {holder} "
                "still has the conversation and was not paused (a copy leaves it "
                "running). Run the copy again."
            )
        else:
            # NO RESTART IS PRESCRIBED, because none is needed once the destination's
            # rollback reaches the source (``_source_rollback``): the source clears its
            # own ``prepared`` entry, keeps the conversation, and the next attempt
            # re-prepares. Where the entry survives — an older source, or a link that
            # died before the report crossed — the source's own ``prepare`` names the
            # entry, its phase and its age and carries the remedy in ITS sentence, which
            # is the one place that can see the entry.
            sentence = (
                f"{cause}. {dest} discarded its partial copy; {holder} "
                "still has the conversation. Run the move again."
            )
        return (
            None,
            _move_refusal(
                session_id,
                refusal.code or "unreachable",
                sentence,
                phase_reached="prepared",
                changed=False,
            ),
            "",
        )

    # W1–W5 — THE WORKING SET (design §4, PR B), between the session copy and its
    # content digest. A failure here is a ROLLBACK exactly like a failed session copy:
    # nothing has committed anywhere, the owner is told (so its ``prepared`` entry does
    # not park), both stagings are swept, and the owner still holds the conversation
    # AND every worktree (it never deletes one). ``workset_digest`` rides ``ready``.
    workset_digest_value = ""
    if workset_offer is not None and not keep:
        from local_operator.network import workset_move

        try:
            workset_digest_value = workset_move.destination_transfer(
                server,
                transport,
                session_id,
                lease_epoch=lease_epoch,
                offer=workset_offer,
                owner_device=owner_device,
                authority=import_authority,
                recheck=lambda: workset_move.import_granted(
                    server.root, owner_device, network_id=link_network_id
                ),
                # The manifest the consent bound: on a recall the digest THIS device's
                # operator confirmed; on an invite the owner's arrival block's.
                approved_scope=_approved_scope(working_set, arrival_workset, recall=not asked),
                self_device=me,
                # S13: on a recall, the rows this device's own preflight showed.
                confirmed=(
                    workset_move.confirmed_rows(
                        server.root,
                        session_id,
                        _approved_scope(working_set, None, recall=True),
                    )
                    if not asked
                    else None
                ),
                network_id=link_network_id,
            )
        except Exception as failure:  # noqa: BLE001 — every failure is the same rollback
            notice = None
            if isinstance(failure, workset_move.WorksetTransferRefused):
                ws_code, ws_cause, notice = failure.code, failure.message, failure.notice
            else:
                logger.warning(
                    "mobility: the working-set transfer of %s failed", session_id, exc_info=True
                )
                ws_code = "working_set_transfer_failed"
                ws_cause = f"the working files could not be transferred ({type(failure).__name__})"
            _report_destination_rollback(transport, session_id, lease_epoch, ws_code)
            _roll_back_destination(server, session_id, staging)
            return (
                None,
                _move_refusal(
                    session_id,
                    ws_code,
                    f"{ws_cause}. {owner_name or owner_device} still has the conversation "
                    "and every working file; nothing was moved.",
                    phase_reached="prepared",
                    changed=False,
                    working_set=notice,
                ),
                "",
            )

    try:
        team_identity = move_team.check_arrival(server.root, staging, prepared.get(move_team.KEY))
    except move_team.TeamIdentityRefused as refusal:
        # The pull carries evidence, not declarations. Roll back even for
        # definitions still in flight so the source can prepare a fresh retry.
        code = refusal.code
        _report_destination_rollback(transport, session_id, lease_epoch, code)
        _roll_back_destination(server, session_id, staging)
        return (
            None,
            _move_refusal(session_id, code, str(refusal), phase_reached="prepared"),
            "",
        )
    # THE SUBAGENT TREE (``network/tree_move.py``): every child the source offered is
    # staged under its own id BEFORE the parent's digest and ready, so the ready frame
    # can name every member's bytes and the owner commits the tree as one. Gated on
    # the key's presence: a childless session or an older source sends none, and the
    # frames below stay byte-identical to a parent-only move. ``--keep`` never carries
    # a tree (the source refuses that combination in PR1).
    from local_operator.network import tree_move

    tree_move_active = not keep and tree_move.MEMBERS_KEY in prepared
    member_digests: dict[str, str] = {}
    members_left: list[dict[str, str]] = []
    tree_left_all: list[dict[str, str]] = []
    tree_unlisted: list[str] = []
    if tree_move_active:
        try:
            member_digests, members_left = tree_move.stage_members(
                server,
                session_id,
                prepared,
                transport=transport,
                owner_device=owner_device,
                owner_name=owner_name,
                network_id=transport.link.network_id,
                lease_epoch=lease_epoch,
                unattended=unattended,
                parent_team=team_identity,
            )
            # Every child that stays, whoever decided it: the source's rows + ours.
            tree_left_all = tree_move.merged_left(prepared.get(tree_move.LEFT_KEY), members_left)
            tree_unlisted = tree_move.carried_unlisted(
                prepared.get(tree_move.UNLISTED_KEY), list(member_digests)
            )
        except Exception as failure:  # noqa: BLE001 — every member failure is one rollback
            # NOTHING HAS COMMITTED (the owner commits only on ``ready``): stage_members
            # already swept every child it touched, so this sweeps the parent and tells
            # the owner, exactly like a failed parent copy.
            member_code = str(getattr(failure, "code", "") or "refused")
            logger.warning(
                "mobility: staging the subagents of %s failed", session_id, exc_info=True
            )
            _report_destination_rollback(transport, session_id, lease_epoch, member_code)
            _roll_back_destination(server, session_id, staging)
            return (
                None,
                _move_refusal(
                    session_id,
                    member_code,
                    f"a subagent of {session_id} could not be copied ({failure}). "
                    f"{owner_name or owner_device} still has the conversation and every "
                    "subagent; nothing was moved.",
                    phase_reached="prepared",
                    changed=False,
                ),
                "",
            )
    try:
        # THE DESTINATION'S OWN CONTENT DIGEST, computed from the bytes it actually
        # holds over the same function the owner uses (``sync.copy_content_digest``),
        # and the value the owner commits on (review round 1, M-2). Computed HERE,
        # before the stamp and the origin marker land, and again before the promote
        # below: the two names the adopting device writes itself are skipped by the
        # function, so the value is stable across both moments.
        content_digest = _staging_content_digest(server, target_id, staging)
        # THE STAMP GOES INTO THE STAGING DIRECTORY, before the promote, so the
        # session, its ownership and its lineage become visible in ONE step and no
        # scanner ever sees a half-promoted session (design §6.3 step 16).
        # ``write_stamp_into`` rather than ``write_stamp``: the latter builds
        # ``sessions/<id>/mesh.json``, and creating that directory is both the
        # half-promoted state this ordering exists to prevent and the reason the
        # promote would then refuse (the target is in the way).
        write_stamp_into(
            staging,
            MeshStamp(
                session_id=target_id,
                # The network this move ran over, so a listing can file the row.
                network_id=transport.link.network_id,
                home_device=me,
                placement=SessionPlacement(
                    mode="peer",
                    network_id=transport.link.network_id,
                    home_device=me,
                    stamp_revision=1,
                ),
                origin={
                    "kind": ORIGIN_FORK if keep else "moved",
                    "source_device": owner_device,
                    "source_session_id": session_id,
                    "moved_at": time.time(),
                    **({move_team.KEY: team_identity} if team_identity is not None else {}),
                },
                # CARRIED AUTO AUTHORITY (§6 defect 2): the flag rode the invite from the
                # device that held the session, and it is stamped HERE because the
                # destination's runtime construction reads the STAMP, not the invite. It
                # is a carry, never the authority: the construction re-checks this
                # device's ``unattended`` grant for ``owner_device`` (the row the origin
                # names), so a revoked grant takes effect at the next engage.
                unattended=unattended,
            ),
        )
        # A rebind-marked arrival lists as detached from the promote on, not only
        # after its first open (#5060 round 2 MINOR-1). Into STAGING, beside the
        # stamp, so no reader ever sees the session without it; ``team-state.json``
        # is outside the copy set, so neither content digest covers it.
        move_team.mark_arrival_detached(staging, team_identity)
        # ORIGIN_FORK FOR BOTH MODES, and this is not cosmetic: ``resume`` decides
        # whether an install's picker shows a directory as the USER's conversation from
        # ``origin.json`` alone (``resume.USER_ORIGINS`` is ``{fork}``, and
        # ``is_user_origin`` reads any other value as a delegated child). Writing
        # ``"moved"`` there would make a moved conversation read as somebody else's
        # subagent run. The mesh's own "this was moved" fact belongs on the stamp's
        # ``origin.kind``, which is a different axis with a different reader.
        mark_session_origin(staging, ORIGIN_FORK, parent=session_id, source_device=owner_device)
        if keep:
            # An off-by-one row boundary is then a DIVERGENCE POINT rather than a
            # corruption (§7.4), which is what makes copying a live session safe.
            (staging / fork_mod.FORK_BOUNDARY_NAME).write_text(
                json.dumps({"version": fork_mod.FORK_BOUNDARY_VERSION, "created_at": time.time()}),
                encoding="utf-8",
            )
        ready = {
            "version": 1,
            "lease_epoch": lease_epoch,
            # THE VALUE THE OWNER CHECKS. It is a digest of THIS device's bytes (not of
            # the owner's manifest, which used to be echoed back unchanged and proved
            # nothing), so the move commits only when the copy is complete.
            "content_digest": content_digest,
            "plan_id": str(manifest.get("plan_id") or ""),
            "mode": "keep" if keep else "move",
            "owner_device": owner_device,
            "source_session_id": session_id,
            # WHETHER THE CONVERSATION WAS HIDDEN WHERE IT CAME FROM, and why it rides
            # here rather than being asked for again at the promote: this file is the
            # ONE thing that survives a crash between the copy and the adopt (§6.5 row
            # 5 adopts from it with the owner possibly gone), so a bit carried only in
            # memory would be lost in exactly the case the file exists for. The archive
            # index is device-scoped (``session/archived.py``), which is why nothing
            # carried it before: a session archived on A arrived unarchived on B.
            # ``--keep`` DELIBERATELY DOES NOT INHERIT IT: a fork mints a NEW id, and a
            # copy the user just asked for must not arrive hidden from every listing.
            "archived": bool(archived) and not keep,
            "promoted": False,
            "at": time.time(),
        }
        if source_cwd:
            # ADDITIVE, and deliberately OUTSIDE every digest: the copy's content digest
            # was computed from the bytes above (``ready.json`` is not content), so a
            # peer that never wrote this key and one that did agree on the same value.
            # It is the source's OWN record of the working directory, which a session
            # with no ``desktop.json`` (a TUI-created one) has nowhere else to carry —
            # and ``_promote`` turns it into this host's marker.
            ready["source_cwd"] = source_cwd
        if carried_projects and not keep:
            # Outside every digest like ``source_cwd``. A ``--keep`` copy mints a NEW id,
            # which no carried row links, so only a real move carries projects.
            ready["projects"] = carried_projects
        if member_digests:
            # WHICH CHILDREN TRAVEL WITH THIS PARENT, durable beside the parent's own
            # marker: crash recovery (``_finish_from_tombstone``) reads it to promote the
            # children before the parent, as the live path does.
            ready[tree_move.JOURNAL_MEMBERS_KEY] = dict(member_digests)
            ready[tree_move.LEFT_KEY] = tree_left_all  # a recovered receipt names them too
            ready[tree_move.UNLISTED_KEY] = tree_unlisted
            # The roster rides the PREPARE frame, already filtered by the source; the
            # sync copy set keeps excluding it for every copy (replica, --keep, fork).
            # Filtered again to what was actually staged, ``session_dir`` rewritten to
            # this store, and written into STAGING so the parent appears with it.
            tree_move.write_roster(
                staging,
                tree_move.filter_roster(
                    prepared.get(tree_move.ROSTER_KEY),
                    list(member_digests),
                    Path(server.root) / "sessions",
                ),
            )
        (staging / "ready.json").write_text(json.dumps(ready, sort_keys=True), encoding="utf-8")
        if not keep:
            # From HERE the id is in transit on this device too, so an engage here
            # cannot create a fresh empty session under an id that is about to be
            # promoted onto it. ``prepared`` until the owner confirms; ``handing-off``
            # once this device's copy is verified and waiting on the commit.
            write_handoff_entry(
                server.root,
                session_id,
                {
                    "role": "destination",
                    "phase": HANDOFF_PHASE_HANDING_OFF,
                    "from_device": owner_device,
                    # THE SOURCE'S NAME TOO, because this entry's refusal sentence has to
                    # name the device the conversation is coming FROM: with only
                    # ``to_device`` (which is this device) an engage here was refused
                    # with "being received from <this device's own id>" — a sentence
                    # that names the wrong end and reads as nonsense to the person
                    # reading it (review round 1, M-3/NIT 5).
                    "from_name": owner_name,
                    "to_device": me,
                    "lease_epoch": lease_epoch,
                    "mode": "move",
                    "instance_id": str(server.instance_id),
                    "at": time.time(),
                },
            )
    except Exception as failure:  # noqa: BLE001 — a full disk or a malformed roster alike
        # NOTHING HAS COMMITTED until ``ready`` is sent, so any failure up to here is the
        # same rollback as a failed copy. Escaping left every staged folder on this
        # device and the conversation locked on its own until a relay restart.
        logger.warning("mobility: could not finish staging %s", session_id, exc_info=True)
        failed_code = str(getattr(failure, "code", "") or "refused")
        if not keep:
            _report_destination_rollback(transport, session_id, lease_epoch, failed_code)
        tree_move.roll_back_members(server, member_digests)
        _roll_back_destination(server, session_id, staging)
        return (
            None,
            _move_refusal(
                session_id,
                failed_code,
                f"the copy of {session_id} could not be prepared here ({failure}). "
                f"{owner_name or owner_device} still has the conversation; nothing was moved.",
                phase_reached="prepared",
                changed=False,
            ),
            "",
        )

    if not keep:
        try:
            transport.ask(
                {
                    "op": "net_session_move",
                    "phase": "ready",
                    "session_id": session_id,
                    "lease_epoch": lease_epoch,
                    # WHAT THIS DEVICE HOLDS, so the owner can compare it against the
                    # digest of its own bytes before it deletes anything.
                    "content_digest": content_digest,
                    "plan_id": str(manifest.get("plan_id") or ""),
                    # The canonical path -> artifact-digests mapping of what THIS
                    # device verified; the owner commits only if it equals its own.
                    **({"workset_digest": workset_digest_value} if workset_digest_value else {}),
                    # EVERY MEMBER'S DIGEST, parent included, of the bytes staged HERE;
                    # a child declined here is absent and named under LEFT_KEY.
                    **(
                        {
                            tree_move.DIGESTS_KEY: {session_id: content_digest, **member_digests},
                            tree_move.LEFT_KEY: members_left,
                        }
                        if tree_move_active
                        else {}
                    ),
                }
            )
        except Moved as refusal:
            if refusal.code in ("unreachable", "refused"):
                # A LOST REPLY IS NOT A REFUSAL (review round 1, R1-2 / QA round 1,
                # Q-1), AND NEITHER IS AN ERROR FRAME (review round 2, R2-1(b)).
                # The owner renames its directory out of ``sessions/`` and deletes
                # the quarantine BEFORE it answers ``ready``, so neither a reply
                # that never arrives nor an ``op: error`` raised after the rename
                # proves the source still holds the id: ``refused`` is the
                # transport's word for "the peer threw", and every genuine refusal
                # travels INSIDE the ack with its own code (``busy``,
                # ``digest_mismatch``, ``cleanup_refused``, ``not_owner``, ...).
                # Clearing the entry and sweeping the verified staging on either
                # would destroy the ONLY copy left. Keep both, say so, and let the
                # destination's own reconcile adopt the copy when the owner's
                # record says the handoff committed.
                note("handing_off")
                logger.warning(
                    "mobility: %s %s the commit for %s; keeping the verified copy "
                    "under %s until its record says otherwise",
                    owner_name or owner_device,
                    "did not answer" if refusal.code == "unreachable" else "failed inside",
                    session_id,
                    staging,
                )
                if refusal.code == "unreachable":
                    why = f"{owner_name or owner_device} did not answer the commit"
                else:
                    why = (
                        f"the commit failed on {owner_name or owner_device} after it could "
                        f"already have taken the session out of its store ({refusal.message})"
                    )
                return (
                    None,
                    _move_refusal(
                        session_id,
                        "unconfirmed",
                        f"the verified copy of {session_id} is kept under {staging}: "
                        f"{why}, so this device cannot yet say the move is complete. "
                        "It will be adopted here if the owner's own record says the "
                        "handoff committed. Do not retry as though nothing happened — "
                        "the source may already have handed its copy away.",
                        phase_reached="handing_off",
                        changed=True,
                    ),
                    "",
                )
            clear_handoff_entry(server.root, session_id)
            # A genuine refusal inside the ack: the owner kept the whole tree, so every
            # child staging goes with the parent's.
            tree_move.roll_back_members(server, member_digests)
            _roll_back_destination(server, session_id, staging)
            return None, _move_refusal(session_id, refusal.code, refusal.message), ""
        # THE OWNER HAS COMMITTED. ``handing_off`` is reported here rather than at
        # the ``ready`` SEND, because until the answer arrives this device has no
        # evidence the owner agreed, and a phase that ran ahead of the protocol
        # would tell a front end to open a session nobody has handed over.
        note("handing_off")
    # LAST CHECK BEFORE THE ONLY ``os.replace`` INTO ``sessions/``: the staged bytes
    # are re-hashed against what this device recorded when it verified them, so a
    # copy damaged between the two moments is never presented as a session (M-2's
    # destination half, and the structural form of M-5's "never a partial copy").
    verification_refusal = _verify_staging(server, target_id, staging, ready)
    landed_members: list[str] = []
    if verification_refusal is None and member_digests:
        # CHILDREN BEFORE THE PARENT: verified, promoted, and the parent's staged roster
        # trimmed to what landed — so the parent never lists a child that is not here.
        # A child that fails verification refuses the parent too, keeping EVERY staging
        # dir and entry (the owner has committed; those bytes may be the only copy).
        landed_members, verification_refusal = tree_move.adopt_members(
            server, staging, member_digests
        )
    if verification_refusal is not None:
        code, damaged = verification_refusal
        # The owner may have deleted its copy already, so keep the staging bytes.
        # An unsafe path also keeps the journal: this device cannot account for
        # its copy and should not release the handoff on that evidence.
        if code != "unsafe_staging":
            clear_handoff_entry(server.root, session_id)
        return (
            None,
            _move_refusal(
                session_id,
                code,
                f"{damaged} (the copy is still under {staging}, and this device's "
                "``lop sessions sync`` cannot replace it)",
                phase_reached="handing_off",
                changed=not keep,
            ),
            "",
        )
    try:
        promote_outcome = _promote(server, staging, target_id)
    finally:
        # THE PROMOTE IS THE POINT OF NO RETURN. However it exits — including a raise
        # between the rename and the cleanup below — the id is on this device now, so an
        # entry still saying "being received" would refuse every engage until this relay
        # restarted (review round 2, the ``p1c`` probe). Clearing it here cannot lose a
        # move: the entry is only written for a deleting move, whose directory is either
        # present (settled) or absent (and then the helper returns without touching it).
        if not keep:
            settle_promoted_handoff(server.root, session_id)
    if not promote_outcome.ok:
        # A committed copy blocked on a team revision remains recoverable from
        # staging. Its journal must keep local runtime creation fenced off.
        if not promote_outcome.team_refusal:
            clear_handoff_entry(server.root, session_id)
        return (
            None,
            _move_refusal(
                session_id,
                move_team.CODE if promote_outcome.team_refusal else "in_progress",
                _promote_refusal_detail(target_id, promote_outcome),
                phase_reached="handing_off",
                changed=True,
            ),
            "",
        )
    carry_block = _receipt_carry(promote_outcome)
    # THE DESTINATION'S FACTS about the tree, for both ends' receipts (additive, tree moves
    # only): which children landed here, which stayed, and which no roster lists.
    subagents_block = {
        "carried": landed_members,
        "left": tree_left_all,
        "unlisted": tree_move.carried_unlisted(tree_unlisted, landed_members),
    }
    if tree_move_active:
        # On the carry, so it reaches the completion frame and an offload's inviter.
        subagents_notice = tree_move.receipt_notice(
            landed_members,
            list(member_digests),
            tree_left_all,
            to=str(_own_block(server)["name"]),
            source=owner_name or owner_device,
            unlisted=tree_unlisted,
        )
        if subagents_notice:
            carry_block = {**(carry_block or {}), tree_move.NOTICE_CARRY_KEY: subagents_notice}
    if session_roles_left:
        # THE NOTICE THE TARGET RECORDS (design §3.5): the count came from the
        # source, the device name is the source's, and the sentence rides the
        # receipt AND the completion frame so an offload's inviter reports it too.
        carried = dict(carry_block or {})
        carried["session_roles"] = session_roles_left
        carried["session_roles_notice"] = _session_roles_notice(
            session_roles_left, owner_name or owner_device, roles_stash, kept=keep
        )
        carry_block = carried
    note("committed")
    if not keep:
        clear_handoff_entry(server.root, session_id)
    try:
        # SENT FOR BOTH MODES, and for ``--keep`` it is the ONLY completion signal
        # the source gets: nothing on that device changed, so it has nothing to
        # wait for except this frame. Best effort by contract (§6.3 step 18) — a
        # move that stops at ``committed`` is complete from the user's side.
        done_frame: dict[str, Any] = {
            "op": "net_session_move",
            "phase": "done",
            "session_id": session_id,
            "new_session_id": target_id,
        }
        if invite_attempt is not None:
            # WHICH ATTEMPT THIS COMPLETES (review r5 R5-1). The inviter waits per
            # attempt, and a completion that crossed a retry late must not end the
            # wait of the attempt that did not produce it. Absent for a peer from
            # before the token existed, which reads as unattributed over there.
            done_frame["attempt"] = invite_attempt
        if carry_block is not None:
            # THE §5.3 ``ensure`` OUTCOME RIDES THE COMPLETION FRAME. It is knowable
            # HERE, as part of the promote itself — unlike the engage, which runs
            # after this frame and deliberately does not cross — so the inviter's
            # receipt can report what the destination's supervisor state means for
            # the wakes that just arrived (see ``MoveCarryBlock``).
            done_frame["carry"] = carry_block
        if tree_move_active:
            done_frame[tree_move.BLOCK_KEY] = subagents_block
        if workset_digest_value:
            # THE SOURCE'S OFFLOAD RECEIPT READS THIS (#4245): the transfer verified
            # against the digest it committed on, so the planned rows are here. Rows
            # only (path/state/reason) — ``workset_move.destination_outcome``.
            from local_operator.network import workset_move

            ws_outcome = workset_move.destination_outcome(
                arrival_workset, workset_move.destination_left(server.root, target_id)
            )
            if ws_outcome is not None:
                done_frame["working_set"] = ws_outcome
        transport.ask(done_frame)
    except Moved:
        logger.debug("mobility: %s did not acknowledge the handoff", session_id)
    if not keep and _owner_still_lists(transport, session_id, to_device=server.identity.device_id):
        # THE COMMIT IS CONTRADICTED BY THE OWNER'S OWN RECORD. Report the state the
        # two devices are actually in rather than the success the frames implied: the
        # copy here is promoted and editable, the source still lists the id, and its
        # cleanup is what retries. ``changed`` is True — a caller that retried as
        # though nothing had happened would be editing the wrong one of two copies.
        return (
            None,
            _duplicate_refusal(server, session_id, owner_device, phase_reached="committed"),
            target_id,
        )
    note("done")
    _audit(server, AUDIT_DONE, session_id, owner_device, new_session_id=target_id)
    # RESTORE THE WORKING SET — after ``done``, before any engage (design §4 phase 4).
    # After, because restoring before the commit would leave worktree debris on a
    # device whose move then rolls back; safe, because the source never deletes the
    # trees, so a failed restore loses nothing: it reports ``pending_restore`` and the
    # relay retries on start. Before the engage, so a runtime never opens a cwd that
    # is still being materialised.
    if workset_digest_value:
        from local_operator.network import workset_move

        try:
            restored_block = workset_move.restore_arrived(server, target_id)
        except Exception:  # noqa: BLE001 — the session arrived; the files wait
            logger.warning("mobility: restoring %s's working set failed", target_id, exc_info=True)
            restored_block = {"state": "pending_restore", "worktrees": [], "left_behind": []}
        arrival_workset = workset_move.arrival_receipt(arrival_workset, restored_block)
    # §6.3 STEP 17's ``--open``, AS AN OPT-IN FLAG, AND LAST ON PURPOSE. The engage
    # runs after the protocol's own final frame rather than between the commit and
    # it: ``done`` is the SOURCE's completion signal, and a runtime spawn on this
    # device (1-3 s, and up to the engage deadline when it is cold) is not something
    # a peer's confirmation should have to wait behind. ``note("done")`` above means
    # the phases reported are the MOVE's phases either way — arriving live is not a
    # phase, and a failed engage must never make a finished move report a shorter
    # one.
    #
    # THE ACTIVE-MOVE RESUME (operator request, 2026-11-18): a conversation that was
    # active when it moved — queued/busy move, a running subagent, a turn within the
    # keep-alive window — is engaged here BY DEFAULT and handed ONE continuation note
    # (what came, what stayed, what this device lacks), so the work resumes instead of
    # sitting cold on a device the user may not be looking at. ``keep`` never resumes
    # (the source keeps running; a second live fork would duplicate the work), and
    # ``--no-engage-on-arrival`` is the opt-out. The note is written to the inbox
    # BEFORE the engage, because the runtime's boot drain is what delivers it.
    auto_resume = arrival_active and not keep and not no_engage_on_arrival
    arrival_note = ""
    if auto_resume:
        arrival_note = _arrival_resume_note(
            server,
            target_id,
            lease_epoch=lease_epoch,
            block=arrival_workset,
            source=owner_name or owner_device,
        )
    engagement = (
        _arrival_engagement(server, target_id) if (engage_on_arrival or auto_resume) else None
    )
    if engagement is not None and auto_resume:
        engagement["reason"] = "active"
        engagement["arrival_note"] = arrival_note
    receipt: dict[str, Any] = {
        "ok": True,
        "session_id": session_id,
        "new_session_id": target_id,
        "mode": "keep" if keep else "move",
        "from_device": _device_block(server, owner_device, owner_name),
        "to_device": _own_block(server),
        "phase": "done",
        "phases": phases,
        # VERIFIED COMPLETED: the promote landed here and the owner's own commit
        # answer said its directory left ``sessions/``; the contradiction check just
        # above is what can still downgrade this to a refusal.
        "state": "completed",
    }
    if carry_block is not None:
        receipt["carry"] = carry_block
    if engagement is not None:
        receipt["engagement"] = engagement
    if arrival_workset is not None:
        receipt["working_set"] = arrival_workset
    if tree_move_active:
        receipt[tree_move.BLOCK_KEY] = subagents_block
    return (
        cast(SessionMoveResult, receipt),
        None,
        target_id,
    )


def _arrival_engagement(server: "RelayServer", session_id: str) -> MoveEngagement:
    """Start (or join) a runtime for a conversation that has just arrived here.

    THE WHOLE OF ``engage_on_arrival``, and the only place the feature touches the
    runtime. The caller has already committed the move, so this is a SECOND,
    SEPARATE act on what is now an ordinary local session — and that is what makes
    the three properties below load-bearing rather than incidental:

    * **A failure here is not a failed move, and cannot become one.** The bytes are
      on this disk, the journal is settled, the source's copy is retired; nothing in
      this function promotes, journals, copies or unlinks anything. The sentence
      travels beside a successful receipt (``MoveEngagement``) so a caller can tell
      "the conversation is here" from "it is live here" — never a refusal that would
      send someone to retry a transfer that has already happened.
    * **It SUPERVISES NO TURN.** Engaging starts or joins a runtime and hands it no
      work, so this is not the turn handoff the design rejected (§6.4, and the note
      at step 17): a session with a turn in flight was refused by its owner before
      this path ran, and ``--wait`` is the remedy for that refusal, unchanged.
    * **It is the same engage every other caller makes, arbitration included.** The
      call goes to ``RelayServer.engage_session`` — the function
      ``net_session_engage`` answers with — and so through ``launch.engage_runtime``,
      the single point where the LEASE decides who runs. ``_promote`` leaves the
      lease unclaimed on purpose (§6.3 step 17), which makes this a first-engager
      racing any other first-engager, and LOSING THAT RACE IS A JOIN rather than a
      refusal: the engage loop probes the lease BEFORE it spawns, waits for the
      winner's record and delivers to it, so the contender that came second is joined
      onto the runtime that won and this function reports that layer's own state —
      never a victory, and never a defeat, of its own invention. (The refusal shape on
      this route is the OTHER event: no runtime reachable within the deadline, or every
      candidate the engage was allowed to start died. ``RelayServer.engage_session``
      owns both spellings.) There is deliberately no retry and no "did anything
      beat me" check here: both would be a second opinion about a decision the
      lease already made, and the second defeat the first one's honesty.

    The order inside ``_destination_move`` matters to this call: for a ``move`` (not
    ``--keep``) the handoff entry is cleared before this runs, because INV-1's guard
    refuses to engage an id the journal still names as in transit — the same
    ``prepared`` state this device has just finished leaving.

    TOTALLY DEFENSIVE ON PURPOSE, AND ONLY HERE. ``_engage_locally`` describes the
    failures a runtime start is known to produce (its own caught tuple) and this adds
    the ones it does not: at this point the transfer is COMMITTED and irreversible, so
    an exception nobody anticipated in an optional step must not be allowed to destroy
    the answer to a move that has already happened. Nothing is swallowed — the failure
    is logged with its traceback and reported in ``detail`` — and the catch is the
    outermost frame of the move, where there is no later reader to hand it to.
    """
    try:
        engagement = cast(MoveEngagement, server.engage_session(session_id))
    except Exception:  # noqa: BLE001 — see the docstring: reported, never swallowed
        logger.exception("mobility: engaging %s on arrival failed", session_id)
        return {
            "engaged": False,
            "detail": (
                f"could not start a runtime for session {session_id} on arrival, for a "
                "reason the engage path does not recognise; that device's own log has "
                "the cause (`lop network doctor`)"
            ),
            "session_id": session_id,
        }
    if not engagement.get("engaged"):
        # A REFUSAL IS AN ANSWER, NOT AN EXCEPTION, so the handler above never sees it —
        # and on the OFFLOAD route nothing else does either: the inviter's receipt is the
        # SOURCE's, because that device settles on its OWN durable progress and drops this
        # block when it arrives (``_destination_invite._run``), so a destination that could
        # not start the runtime left no trace anywhere without this line (review round 1,
        # R1-2; QA round 1, Q-1 — one asymmetry seen from its two sides). INFO rather than
        # DEBUG because this log IS the surface: the words the CLI gives an operator point
        # at "that device's own log" by name, and a DEBUG line is not what that promise
        # means at the default level.
        logger.info(
            "mobility: could not engage %s on arrival: %s",
            session_id,
            engagement.get("detail") or "no reason given",
        )
    return engagement


#: The marker a delivered arrival note leaves in the session directory, keyed by the
#: move's lease epoch. NOT in ``sync.COPY_SET_NAMES``, so it never travels on.
ARRIVAL_NOTE_MARKER = "move-arrival-note.json"


def _dependency_status(
    server: "RelayServer", session_id: str, lease_epoch: str
) -> dict[str, Any] | None:
    """THIS device's read-only dependency status for the arrival note, or ``None``.

    Read from THIS device's restore record and tree (``workset_setup``), never the
    peer's block, and computed only: nothing runs, links or installs here. ``None``
    means no working set arrived on this device WITH THIS MOVE: the record is bound
    to ``lease_epoch``, because an earlier move's record outlives a return that
    carried no files and must not be presented as this arrival's (S2-R2 on #4378).
    A failure is NOT "nothing pending" (review R3 on #4378): it becomes
    ``{"state": "unknown"}`` so the note keeps its do-not-set-up guard and points at
    ``--status`` instead of omitting the paragraph.
    """
    try:
        from local_operator.network import workset_move, workset_setup

        status = workset_setup.dependency_status(
            Path(server.root), workset_move.home_of(server), session_id, lease_epoch=lease_epoch
        )
    except Exception:  # noqa: BLE001 — advice only; the move has already committed
        logger.debug("mobility: no dependency status for %s", session_id, exc_info=True)
        return {"state": "unknown", "rows": [], "not_restored": []}
    return None if status is None else status.to_json()


def _arrival_resume_note(
    server: "RelayServer",
    session_id: str,
    *,
    lease_epoch: str,
    block: Mapping[str, Any] | None,
    source: str,
) -> str:
    """Spool the ONE continuation note for an active arrival; idempotent per move.

    EXACTLY ONCE ACROSS RETRY AND RECONCILE, by two independent fences: a marker in
    the session directory naming the move's ``lease_epoch`` (a second call for the
    same move returns ``already_delivered`` without writing), and a ``message_id``
    derived from the session id and epoch, which the receiving session's duplicate
    gate (``Session.receive_peer_message``) refuses to admit twice even if a crash
    landed between the spool append and the marker write. A LATER move of the same
    conversation has a new epoch and gets its own note.

    The row is a waking mailbox row: the runtime's boot drain
    (``process._drain_inbox_into``) delivers it as one turn. The text is
    model-facing English by design (``workset_probe.arrival_note``). Never raises:
    a note that could not be written is logged and reported ``failed`` — the move
    has already committed.
    """
    from local_operator.network import workset_probe
    from local_operator.session.runtime.inbox import InboxLine, append_inbox

    directory = Path(server.root) / "sessions" / session_id
    marker = directory / ARRIVAL_NOTE_MARKER
    epoch = lease_epoch or "no-epoch"
    try:
        if marker.is_file():
            recorded = json.loads(marker.read_text(encoding="utf-8"))
            if isinstance(recorded, dict) and recorded.get("lease_epoch") == epoch:
                return "already_delivered"
    except (OSError, ValueError):
        pass  # an unreadable marker is no marker; the message id still dedupes
    try:
        import hashlib

        message_id = (
            "peer-" + hashlib.sha256(f"move-arrival:{session_id}:{epoch}".encode()).hexdigest()[:32]
        )
        text = workset_probe.arrival_note(
            block,
            session_id=session_id,
            source=source,
            destination=str(server._own_label()),  # noqa: SLF001
            dependencies=_dependency_status(server, session_id, lease_epoch),
        )
        written = append_inbox(
            directory,
            InboxLine(
                text=text,
                sender={"conversation_name": "session move"},
                mode="mailbox",
                written_at=time.time(),
                wake=True,
                message_id=message_id,
            ),
        )
        if not written:
            return "failed"
        staged = marker.with_suffix(".tmp")
        staged.write_text(
            json.dumps({"lease_epoch": epoch, "message_id": message_id, "at": time.time()}),
            encoding="utf-8",
        )
        os.replace(staged, marker)
    except Exception:  # noqa: BLE001 — the move has committed; report, never raise
        logger.warning(
            "mobility: the arrival note for %s was not written", session_id, exc_info=True
        )
        return "failed"
    return "delivered"


def _finish_from_tombstone(
    server: "RelayServer",
    session_id: str,
    *,
    owner_device: str,
) -> tuple[SessionMoveResult | None, SessionMoveRefusal | None, str]:
    """The owner has tombstoned the id to us: adopt the verified copy we hold.

    §6.5's last row, and the reason the tombstone exists: the owner answered
    ``committed`` and died, or its answer never reached us, and the ONE fact that
    settles it is that the id is now tombstoned to THIS device. Nothing else is
    asked of the owner — which is also why this works when the owner is gone.

    WHO ESTABLISHES "TO THIS DEVICE" IS THE CALLER, and every caller compares before it
    gets here (review round 2, MAJOR): ``_tombstone_names_this_device`` in
    ``_destination_move`` and ``_reconcile_destination``, where a peer's answer is the
    input, and ``_recall``'s own comparison of this device's local record. This function
    cannot make that comparison for itself — the record is the OWNER's file, so the only
    thing it could read here is the answer somebody else wrote.
    """
    from local_operator.network import move_team
    from local_operator.network import sync as sync_mod
    from local_operator.session.placement import clear_handoff_entry

    staging = sync_mod.staging_dir(server.root, session_id)
    checked = _staging_for_verification(Path(server.root), session_id, staging)
    if checked is None:
        return (
            None,
            _move_refusal(
                session_id,
                "unsafe_staging",
                _UNSAFE_STAGING_REASON,
                phase_reached="handing_off",
                changed=True,
            ),
            "",
        )
    progress = progress_for(server)
    ready_path = checked / "ready.json"
    if not ready_path.is_file():
        return (
            None,
            _move_refusal(
                session_id,
                "no_replica",
                f"{session_id} was handed to this device, and this device no longer holds "
                "the copy it made; nothing was changed",
                phase_reached="handing_off",
                changed=True,
            ),
            "",
        )
    ready = json.loads(ready_path.read_text(encoding="utf-8"))
    # THE SAME RE-HASH AS THE LIVE PATH, and for the same reason: this is a promote
    # into ``sessions/`` driven by a file, and after a crash the file is the only
    # thing that says the bytes were ever verified (M-2). A ``ready.json`` whose
    # digest no longer describes the staged bytes refuses here, keeping the
    # staging directory so the bytes are not lost with the id.
    verification_refusal = _verify_staging(server, session_id, staging, ready)
    if verification_refusal is not None:
        code, damaged = verification_refusal
        return (
            None,
            _move_refusal(
                session_id,
                code,
                f"{damaged} (the copy is still under {staging})",
                phase_reached="handing_off",
                changed=True,
            ),
            "",
        )
    # THE SAME CONTRADICTION CHECK AS THE LIVE PATH, and it is the one this path needs
    # most: it adopts from the owner's TOMBSTONE, which is the owner's own statement
    # that it handed the id away — so an owner that still answers ``owner: true`` is
    # contradicting the record this device is acting on. The status answer here is
    # expected to be the tombstone; anything else is the commit answer re-read. An
    # absent link or no answer is not a contradiction (see ``_owner_still_lists``).
    #
    # BEFORE THE PROMOTE, deliberately (review round 1, R1-5): checking afterwards
    # minted the second live copy this refusal exists to report, and cleared the
    # destination's handoff entry for a handoff that had not finished — a recovery
    # then recorded ``waiting`` for an entry that no longer existed, and only a log
    # line said so. Here the staging is KEPT (it may be the only copy left) and the
    # entry stays, so the next attempt re-reads the same two records instead of
    # inventing a third state.
    link = server._ensure_link(owner_device)  # noqa: SLF001 — the one dial seam
    if link is not None and _owner_still_lists(
        LinkTransport(server, link, session_id),
        session_id,
        to_device=server.identity.device_id,
    ):
        return (
            None,
            _duplicate_refusal(
                server, session_id, owner_device, phase_reached="handing_off", promoted=False
            ),
            "",
        )
    from local_operator.network import tree_move

    members = ready.get(tree_move.JOURNAL_MEMBERS_KEY)
    subagents_notice = ""
    if isinstance(members, dict) and members:
        # THE TREE'S CRASH WINDOW (``tree_move``): the parent's tombstone is the commit
        # point for every child it listed, so the children are verified and promoted
        # BEFORE the parent here exactly as on the live path. A child already adopted
        # by its own per-id reconcile counts as landed; a damaged one refuses and keeps
        # every staging dir, like the parent's own re-hash above.
        landed, member_refusal = tree_move.adopt_members(
            server, checked, {str(key): str(value or "") for key, value in members.items()}
        )
        if member_refusal is not None:
            code, damaged = member_refusal
            return (
                None,
                _move_refusal(
                    session_id,
                    code,
                    f"{damaged} (the copies are still under {staging.parent})",
                    phase_reached="handing_off",
                    changed=True,
                ),
                "",
            )
        subagents_notice = tree_move.receipt_notice(
            landed,
            [str(key) for key in members],
            tree_move.merged_left(ready.get(tree_move.LEFT_KEY), []),
            unlisted=tree_move.carried_unlisted(ready.get(tree_move.UNLISTED_KEY), landed),
            to=str(_own_block(server)["name"]),
            source=str(_device_block(server, owner_device)["name"]),
        )
    promote_outcome = _promote(server, staging, session_id)
    if not promote_outcome.ok:
        return (
            None,
            _move_refusal(
                session_id,
                move_team.CODE if promote_outcome.team_refusal else "in_progress",
                _promote_refusal_detail(session_id, promote_outcome),
                phase_reached="handing_off",
                changed=True,
            ),
            "",
        )
    carry_block = _receipt_carry(promote_outcome)
    if subagents_notice:
        carry_block = {**(carry_block or {}), tree_move.NOTICE_CARRY_KEY: subagents_notice}
    clear_handoff_entry(server.root, session_id)
    progress.note(session_id, "committed")
    _audit(server, AUDIT_DONE, session_id, owner_device, resumed=True)
    phases: list[MovePhaseStamp] = [
        {"phase": "prepared", "at": float(ready.get("at") or time.time())},
        {"phase": "handing_off", "at": float(ready.get("at") or time.time())},
        {"phase": "committed", "at": time.time()},
    ]
    result_doc: dict[str, Any] = {
        "ok": True,
        "session_id": session_id,
        "new_session_id": session_id,
        "mode": "move",
        "from_device": _device_block(server, owner_device),
        "to_device": _own_block(server),
        "phase": "committed",
        "phases": phases,
        "state": "completed",
    }
    if carry_block is not None:
        # Reported on the receipt this device answers with — and for a RECALL that
        # receipt is the inviter's own (``_recall`` returns it directly), which is
        # the direction where the destination's supervisor state is most visible.
        result_doc["carry"] = carry_block
    return (
        cast(SessionMoveResult, result_doc),
        None,
        session_id,
    )


class _PromoteOutcome(NamedTuple):
    """``_promote``'s answer: whether the copy landed, and its scheduled-state block.

    ``ok`` is the bool the callers used to get back wholesale. ``carry`` is
    ``None`` unless the arriving session carried something to report — the block
    the move's receipt reports (see :class:`MoveCarryBlock`), which is the half a
    bool could never carry out of the promote. A promote with no wakes (or other
    adopted state) MUST leave it ``None``: the wake hook exists so sleepers pay
    nothing for it, and ``test_move_carry_supervisor`` pins that contract.

    ``skill_selection`` is a SEPARATE concern and so a separate field: the
    destination's pin acknowledgement (or explicit local routing), present on
    every successful promote. Folding it into ``carry`` here made ``carry``
    non-``None`` for every promote and broke the exact wake-carry receipt shape.
    The callers merge it into the RECEIPT's carry block (``MoveCarryBlock``
    declares ``skill_selection``), which is where the source and the CLI read it.

    ``stamps_refused`` (QA Q-1) marks the one refusal that is NOT about the id
    already being taken here: the copy's origin stamps could not be lowered to
    ``verified: false``. The callers word their reply from it, so the operator is
    not told about a collision that never happened. ``team_refusal`` likewise
    distinguishes a staged copy held for an unavailable team definition.
    """

    ok: bool
    carry: dict[str, Any] | None
    stamps_refused: bool = False
    team_refusal: str = ""
    skill_pin_refused: bool = False
    skill_selection: SkillTransferReceipt | None = None


def _receipt_carry(outcome: _PromoteOutcome) -> dict[str, Any] | None:
    """The receipt's carry block: the promote's wake-carry plus its skill selection.

    ``_promote`` keeps the two apart so its own ``carry`` stays the exact wake-carry
    contract; the RECEIPT (``MoveCarryBlock``) is where they meet, because the done
    frame and the returned move result are what the source and the CLI read
    ``skill_selection`` from.
    """
    if outcome.skill_selection is None:
        return outcome.carry
    return {**(outcome.carry or {}), "skill_selection": outcome.skill_selection}


#: The refusal ``_promote`` answers with when the id is taken or the copy could
#: not land: nothing landed, nothing carried.
_PROMOTE_REFUSED = _PromoteOutcome(ok=False, carry=None)
#: The refusal for an imported copy whose origin stamps could not be lowered.
_PROMOTE_STAMPS_REFUSED = _PromoteOutcome(ok=False, carry=None, stamps_refused=True)


def _promote_refusal_detail(target_id: str, outcome: _PromoteOutcome) -> str:
    """The reply for a refused promote, naming its real cause (QA Q-1).

    Shared by live and recovered adoption so both name the same refusal.
    """
    if outcome.team_refusal:
        return outcome.team_refusal
    if outcome.skill_pin_refused:
        from local_operator.i18n.keys import network_skill_transfer
        from local_operator.i18n.text import tr

        return tr("network.skill_transfer")(network_skill_transfer.receipt_write_failed())
    if outcome.stamps_refused:
        return (
            f"{target_id} could not be adopted here because its origin stamps could not "
            "be lowered to unverified; nothing was changed"
        )
    return (
        f"{target_id} could not be adopted here because a session with that id "
        "already exists on this device; nothing was changed"
    )


def _validated_session_id(value: Any) -> str:
    """Keep opaque legacy ids, but never let one become path syntax.

    The storage validator deliberately does not impose the current hex-id mint on
    older sessions. Its refusal is translated to the move protocol's malformed-
    request error at the receiving boundary.
    """
    from local_operator.network.store import safe_component
    from local_operator.network.types import MeshRefusal

    try:
        return safe_component(value)
    except MeshRefusal:
        # Translate the storage contract to the move protocol's malformed-request
        # error without coercing a non-string into a different identifier.
        raise _peer_error(
            "bad_request", "a move needs a conversation id without path syntax"
        ) from None


def _is_handoff_directory(path: Path) -> bool:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        # lstat can follow some reparse tags on Windows. Read the entry's own
        # attributes first so only ordinary directories can lead to handoff mutations.
        get_attributes = ctypes.WinDLL("kernel32", use_last_error=True).GetFileAttributesW
        get_attributes.argtypes = (wintypes.LPCWSTR,)
        get_attributes.restype = wintypes.DWORD
        attributes = get_attributes(os.fspath(path))
        if attributes == 0xFFFFFFFF:  # INVALID_FILE_ATTRIBUTES
            raise ctypes.WinError(ctypes.get_last_error())
        if attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            return False
    return stat.S_ISDIR(path.lstat().st_mode)


def _contained_handoff_path(
    root: Path,
    path: Path,
    *,
    parent_parts: tuple[str, ...],
    leaf: str,
    create_parent: bool = False,
    require_leaf: bool = False,
) -> Path | None:
    """Resolve one handoff directory only through real directories.

    Resolve the operator-selected ``root`` once. Check each existing component
    below it, including the leaf: reject the Windows reparse-point attribute
    before requiring directory mode with ``lstat``. An absent final ``sessions``
    directory may be created, but no missing staging path is made.

    These checks are not filesystem-namespace locking against another same-UID
    process replacing components between the final check and the following syscall.
    """
    from local_operator.network.store import safe_component
    from local_operator.network.types import MeshRefusal

    try:
        safe_component(leaf)
    except MeshRefusal:
        return None
    try:
        lexical = Path(os.path.abspath(root))
        # THE ROOT'S OWN SPELLING IS NOT A TRUST QUESTION (macOS /var -> /private/var,
        # an isolation mktemp root): resolve the anchor once and compare the caller's
        # spelling against it. Check the components below that anchor separately.
        anchor = lexical.resolve(strict=True)
        if not stat.S_ISDIR(anchor.stat().st_mode):
            return None
        parent = anchor.joinpath(*parent_parts)
        candidate = parent / leaf
        if Path(os.path.abspath(path)) != lexical.joinpath(*parent_parts) / leaf:
            return None
        current = anchor
        for component in parent_parts:
            current = current / component
            if create_parent:
                try:
                    current.mkdir()
                except FileExistsError:
                    pass
            if not _is_handoff_directory(current):
                return None
        try:
            if not _is_handoff_directory(candidate):
                return None
        except FileNotFoundError:
            if require_leaf:
                return None
        return candidate
    except (OSError, ValueError, RuntimeError):
        return None


def _promote(server: "RelayServer", staging: Path, target_id: str) -> _PromoteOutcome:
    """``os.replace(staging, sessions/<id>)`` — the ONE atomic promote (§6.3 step 16).

    One rename, on one filesystem (both are under the config root), so the session
    directory, its stamp and its lineage marker appear in a single step. A scanner
    that listed the store one syscall earlier sees nothing, not half a session.

    A TARGET IN THE WAY REFUSES — EXCEPT A BARE REMNANT. An id that already has a
    directory here is the one thing a promote must never write over, so a real
    session (or anything that could be one) answers ``_PROMOTE_REFUSED`` and the
    caller words the refusal. The single exception is the corpse ``_bare_remnant``
    describes:
    a reader's leftover holding no conversation, whose strict-predicate match is
    the ONLY license this function has to clear it (measured 2026-09-29; the
    recall stranded on exactly that remnant).

    WHAT IS DELIBERATELY NOT HERE, because the design's step 17 says to do it and
    the code says otherwise: ``claim_session``. It writes ``.session.pid`` naming
    ``os.getpid()`` — which for a relay is a live process that holds no transcript
    lease at all. The successor runtime's ``acquire_session_lease`` reads that
    mirror and refuses while the holder looks alive (``session_lease.py:374-380``),
    and ``fork_session`` documents the same trap arriving through its own door
    ("the marker left behind names the parent as the fork's live owner"). So the
    lease stays unclaimed and the FIRST runtime to engage claims it, which is
    exactly what happens to a session that has just been resumed.
    """
    target = _contained_handoff_path(
        Path(server.root),
        Path(server.root) / "sessions" / target_id,
        parent_parts=("sessions",),
        leaf=target_id,
        create_parent=True,
    )
    source = _contained_handoff_path(
        Path(server.root),
        staging,
        parent_parts=("network", "staging"),
        leaf=staging.name,
        require_leaf=True,
    )
    if target is None or source is None:
        logger.warning(
            "mobility: refusing to adopt %s: staging and destination must be real "
            "directories beneath the configured staging and sessions roots",
            target_id,
        )
        return _PROMOTE_REFUSED
    from local_operator.network import move_team

    # Recovery can reach here without prepare, so also require a binding on
    # the staged copy itself. Never trust the staging name or a stale check.
    try:
        move_team.check_promotion(server.root, source)
    except move_team.TeamIdentityRefused as refusal:
        return _PromoteOutcome(ok=False, carry=None, team_refusal=str(refusal))
    if is_link(target):
        return _PROMOTE_REFUSED
    if target.exists():
        # A BARE REMNANT IS NOT AN OWNER (measured 2026-09-29 — see
        # ``_bare_remnant`` for the shape). A corpse holds nothing a session
        # could lose: it is the leftover of a READER (a viewer's cut-off verdict
        # on the device that does not own the id), and the recall arriving with
        # the verified copy — which is then the ONLY complete copy anywhere — is
        # exactly the moment it must not be refused. Anything else in the way
        # refuses exactly as before; nothing is ever cleared without the strict
        # predicate in ``_bare_remnant`` agreeing, and the removal goes through
        # ``cleanup.remove_session_dir`` — the ONE rmtree of a session directory
        # in this codebase (``tests/unit/session/test_no_session_deletion.py``
        # fails the build on any other), whose guards refuse an unmarked store.
        # The store is marked first, the same authority ``_remove_handed_away``
        # exercises for the hand-back this device decided: a promote's target
        # store is one this device is adopting INTO, which is the same claim
        # ``session_factory`` makes when it marks a store it created.
        if not _bare_remnant(target):
            return _PROMOTE_REFUSED
        from local_operator.session.cleanup import (
            MESH_REMNANT_POLICY,
            mark_store,
            remove_session_dir,
        )

        mark_store(target.parent)
        try:
            cleared = remove_session_dir(
                target,
                config_dir=server.root,
                policy=MESH_REMNANT_POLICY,
                reason="mesh-recall: cleared a bare remnant so the verified copy could land",
                actor="mesh:promote",
            )
        except OSError as exc:
            # AN I/O FAILURE REFUSES, IT DOES NOT RAISE — the contract this call
            # site kept when it wrapped its own ``rmtree``, and ``apply_cleanup``
            # wraps the same call in the same shape for the same reason.
            # ``remove_session_dir`` does not catch its own rmtree, and an
            # exception escaping a relay's frame handler drops the control
            # connection, which the caller reads as ``relay_unavailable`` — "a
            # wedged relay" — about a relay that is serving (PR #1756 round 3,
            # MINOR). A promote must never write over what it could not clear,
            # so warn and leave the remnant where it is.
            logger.warning("mobility: a bare remnant at %s could not be cleared: %s", target, exc)
            return _PROMOTE_REFUSED
        if not cleared:
            # The guard refused (or the target moved under us): the remnant is
            # still in the way, and a promote must never write over what it
            # could not clear — refuse exactly as before.
            return _PROMOTE_REFUSED
        logger.info(
            "mobility: cleared a bare remnant (no session content) at %s so the "
            "verified copy of %s could land",
            target,
            target_id,
        )
    # The copied sidecar was just checked against the source digest. Pin it in
    # staging, before any other normalization or the single publication rename:
    # a failed write leaves the original verified bytes available for recovery.
    from local_operator.resume import (
        ATTACHMENT_SIDECAR_NAME,
        read_session_attachment,
        record_session_skill_manifest,
    )
    from local_operator.skills.manifest import skill_transfer_receipt

    attachment = read_session_attachment(source)
    has_snapshot = attachment is not None and attachment.skill_manifest is not None
    if (
        attachment is not None
        and attachment.skill_manifest is not None
        and not attachment.skill_manifest_pinned
    ):
        try:
            # The original member participates in the source's digest. Keep
            # its exact bytes until the stage has atomically become the session.
            os.link(source / ATTACHMENT_SIDECAR_NAME, source / _SKILL_PIN_ORIGINAL)
            record_session_skill_manifest(
                source, attachment.skill_manifest, pinned=True, strict=True
            )
        except (OSError, TypeError, ValueError) as exc:
            logger.warning("mobility: could not pin the skill snapshot of %s: %s", target_id, exc)
            return _PromoteOutcome(ok=False, carry=None, skill_pin_refused=True)
    # IMPORTED STAMPS ARE EVIDENCE ONLY (mesh-origin-stamp M-4, R2-1). Every mesh
    # origin stamp in the copy is lowered to ``verified: false`` BEFORE the one
    # atomic promote, whoever minted it: a session shed A→D and recalled D→A can
    # carry rows D wrote claiming ``stamped_by=A``, and nothing at rest proves
    # otherwise. Done in staging so the live session never appears with a stamp
    # still "verified"; a failure refuses the adoption rather than land one.
    #
    # ``Exception``, not ``OSError`` (security review S-1): the staging copy is
    # peer-authored, so the walk can fail in ways no file API predicts — a
    # compressed journal it refuses (``ImportStampsRefused``), or a row crafted to
    # break the parser. An exception escaping here escapes the relay's frame
    # handler and drops the control connection, which the caller misreads as
    # ``relay_unavailable`` (see the remnant note above); a refusal keeps it
    # replying. Nothing has been replaced yet, so the live store is untouched and
    # the partly lowered staging copy stays outside ``sessions/`` with the rest
    # of a refused move.
    from local_operator.network.origin import downgrade_stamps

    try:
        downgrade_stamps(source)
    except Exception as exc:  # noqa: BLE001 — any failure must refuse, see above
        logger.warning(
            "mobility: could not lower the imported origin stamps of %s: %s", target_id, exc
        )
        return _PROMOTE_STAMPS_REFUSED
    # THE CARRIED ``cwd.json`` IS VALIDATED IN STAGING, BEFORE THE ONE ATOMIC PROMOTE
    # (security review #4403, S2). It names a path on the SENDER; remapped under THIS
    # device's home, canonical and contained (``carry.contained_cwd``), or blanked —
    # and only then does the directory become readable as a local session, so no
    # reader ever sees an unvalidated sender path as this session's cwd. FAIL CLOSED:
    # a record that can be neither remapped nor blanked refuses the adoption, exactly
    # like the stamps above (nothing replaced yet; the staging copy stays out).
    try:
        from local_operator.network import carry as _carry
        from local_operator.network import workset_move as _wm

        _carry.remap_cwd_record(
            source, target_id, home=str(_wm.home_of(server)), config_root=server.root
        )
    except Exception as exc:  # noqa: BLE001 — any failure refuses, see above
        logger.warning("mobility: could not validate %s's carried cwd record: %s", target_id, exc)
        return _PROMOTE_REFUSED
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(str(source), str(target))
    except OSError as exc:
        logger.warning("mobility: could not adopt %s on this device: %s", target_id, exc)
        return _PROMOTE_REFUSED
    # ``ready.json`` is the move's own boot marker, not session content: it exists
    # so a crash before the promote can be settled, and inside the session it would
    # be a file every future reader has to learn to ignore. IT IS READ FIRST, and
    # for a second reason: it is the only carrier of whether the conversation was
    # ARCHIVED where it came from (the ``archived`` field), and the archive index is
    # device-scoped — so the bit cannot be re-derived here, and a session archived on
    # one device arrived unarchived on the other until this read existed.
    ready_path = target / "ready.json"
    try:
        ready_doc = json.loads(ready_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # Absent (a replica promote never wrote one) or unreadable: not-archived is
        # the same answer a store that never archived anything gives, and a promote
        # must never fail because bookkeeping could not be read.
        ready_doc = {}
    (target / _SKILL_PIN_ORIGINAL).unlink(missing_ok=True)
    ready_path.unlink(missing_ok=True)
    # THE STORE MARKER, which is what makes this directory REMOVABLE later.
    # ``remove_session_dir`` refuses a store that carries no marker, and the marker
    # is written where a session is CREATED (``session_factory`` calls
    # ``cleanup.mark_store``); a destination that has never created one — a freshly
    # paired second machine, which is the case mobility exists for — therefore had
    # no marker, and the copy it adopted could never be deleted. Measured
    # 2026-09-26 on the two-device rig: device B adopted a session, then handed it
    # back on a recall; the source-side commit wrote its tombstone, called
    # ``remove_session_dir`` and logged ``cleanup="pending"`` (the refusal is
    # logged at WARNING), so B KEPT the directory — the same id on two devices,
    # both listing it as a local conversation, which is exactly INV-1. Marking the
    # store is the honest statement that this device now IS a session store: it
    # holds one.
    from local_operator.session.cleanup import mark_store

    mark_store(target.parent)
    # AND THE ID IS THIS DEVICE'S AGAIN, so any tombstone naming somewhere else is
    # now a lie about a session this device holds. Measured 2026-09-26 (session-
    # mobility audit, probe 8): A handed `bc371569005d` to B, recalled it, and A
    # held the directory with `mesh.json home_device: A` WHILE its tombstone index
    # still said the id had moved to B — the state the audit's wedged session was
    # found in, where three verb paths disagreed about where it lived (a local
    # `--resume` routed the user to the peer, `move --to peer` answered
    # "already lives on this device", and `--to local` answered "already_local").
    # A tombstone and a directory for one id are never both true, and the promote
    # is the instant the directory becomes true.
    from local_operator.network.projection import forget_tombstone

    forget_tombstone(target_id, config_dir=server.root)
    # AND THE ARCHIVE STATE COMES BACK WITH IT. The operator's requirement: a
    # session archived on the device it left must still be archived on the device it
    # arrives on — otherwise a conversation the user deliberately hid reappears in
    # the default listing of the machine they moved it to. The index is
    # device-scoped (``session/archived.py``), and the source's own entry is pruned
    # at read once its directory is gone, so this is the whole hand-off: one write
    # here, no coordination with the source afterwards.
    if bool(ready_doc.get("archived")):
        from local_operator.session.archived import set_archived

        set_archived(server.root, target_id, True)
    # THE STATE CARRY-OVER, at the integrate (design note §5.3's ``promote`` step).
    # The session's derived indexes — ``wakes/<sid>.json``, ``monitors/<sid>.json``
    # — live OUTSIDE the session directory and were never part of the copy; the
    # transcript that just landed carries the source of truth (its
    # ``wake_schedules``/``monitor_schedules`` custom entries), so this cold
    # rebuild re-derives both from it — and that is what makes a carried daily
    # wake visible to THIS device's supervisor rather than only after someone
    # opens the session. Best effort by construction: a rebuild that failed
    # leaves indexes that self-heal on the next open, while raising here would
    # strand a verified copy mid-promote (see ``network/carry.py`` for the whole
    # ordering contract, including the named ``[commit → promote-rebuild]`` gap).
    carry_block: dict[str, Any] | None = None
    from local_operator.network import carry

    # THE HOST-SPECIFIC HALF OF THE CARRY, immediately before the rebuild that reads
    # it: the marker's cwd belongs to the device the conversation came FROM, and the
    # indexes rebuilt below take their cwd from that marker (``carry.resolve_cwd``).
    # Rewriting after the rebuild would leave both indexes naming a directory this
    # device does not have. The transcript is never edited — the copy was verified
    # byte-for-byte against it, and a cwd is host state rather than conversation.
    cwd_report: dict[str, str] = {}
    try:
        cwd_report = carry.rewrite_host_cwd(
            target,
            target_id,
            config_dir=server.root,
            # WHAT THE SOURCE RECORDED, for the session that has no marker of its own
            # (a TUI-created one carries no ``desktop.json``): the move wrote it into
            # ``ready.json`` at the prepare, and this is the one moment it can become
            # this host's marker. Absent for an older peer, which then behaves exactly
            # as it did before.
            source_cwd=str(ready_doc.get("source_cwd") or ""),
        )
    except Exception:  # noqa: BLE001 — a mapping this could not compute must not fail a promote
        logger.warning("mobility: could not map %s's cwd for this host", target_id, exc_info=True)
    monitor_cwds: dict[str, int] = {}
    # Before the rebuild, after the cwd rewrite: the session's own monitor load
    # reads this to treat carried cwds as foreign even under a shared home path.
    carry.mark_moved_in(target)
    try:
        report = carry.rebuild_indexes(server.root, target_id)
        wakes = int(report.get("wakes") or 0)
        monitor_cwds = dict(report.get("monitor_cwds") or {})
        logger.info("mobility: rebuilt derived state for %s: %s", target_id, report)
    except Exception:  # noqa: BLE001 — the indexes self-heal; a promote must not fail here
        logger.warning("mobility: could not rebuild derived state for %s", target_id, exc_info=True)
        wakes = 0
    if wakes > 0:
        # §5.3's ``ensure`` step: a carried wake needs the supervisor on THIS
        # device to fire with no runtime open. Only wakes need it — monitors
        # are armed by a running scheduler, not by the supervisor.
        #
        # AND THE OUTCOME IS CARRIED, NOT MERELY LOGGED (the carried-wake drill,
        # two real devices: a moved session carried its daily wake while this
        # device's supervisor sat loaded-but-stopped, and the overdue wake fired
        # only after somebody ran `lop wake install` by hand — nothing in the
        # flow had said a word). The block's own function owns the whole outcome —
        # install/start, verify, and the loud fallback copy when it is not running
        # — so that copy has ONE definition (``network/carry.py``) and this call
        # site cannot end in silence or in a failed promote.
        carry_block = carry.move_carry_block(server.root, wakes, str(_own_block(server)["name"]))
    if cwd_report:
        # ADDITIVE INSIDE AN ALREADY-OPTIONAL BLOCK: a move whose cwd was usable here
        # reports nothing new, and one that was mapped says both paths so the user is
        # told where their conversation now opens.
        carried = dict(carry_block or {})
        carried["cwd"] = cwd_report
        carry_block = carried
    if monitor_cwds:
        # Each carried monitor's own cwd, mapped by the same rule (2026-11-13: three
        # monitors kept the Mac's /Users/damian and failed their first check on the
        # node). ``fallback`` counts the ones re-armed at the session's cwd here.
        carry_block = {**(carry_block or {}), "monitor_cwds": monitor_cwds}
    try:
        projects_block = carry.adopt_projects(
            server.root, target_id, ready_doc.get("projects") or []
        )
    except Exception:  # noqa: BLE001 — a project merge must not fail a verified promote
        logger.warning("mobility: could not adopt %s's projects", target_id, exc_info=True)
        projects_block = {}
    if projects_block:
        carry_block = {**(carry_block or {}), "projects": projects_block}
    team_block = carry.attachment_resolution(server.root, target)
    if team_block:
        carry_block = {**(carry_block or {}), "team": team_block}
    # THE WORKING SET'S VERIFIED STAGING FOLLOWS THE SESSION (PR B): renamed into
    # ``network/workset-in/<id>/`` with its ``pending.json`` here, at the promote, so a
    # reconcile that adopts a staged copy after a crash carries the files too. The
    # restore itself runs later (after ``done``); a failure here leaves the staging for
    # the next promote attempt or the age sweep, never a failed promote.
    try:
        from local_operator.network import workset_move

        workset_move.promote_incoming(server.root, target_id)
    except Exception:  # noqa: BLE001 — the session is promoted; the files wait
        logger.warning("mobility: could not promote %s's working set", target_id, exc_info=True)
    # Kept OUT of ``carry_block``: that block is the wake-carry receipt and stays
    # ``None`` for a promote that adopted nothing (see ``_PromoteOutcome``).
    return _PromoteOutcome(
        ok=True,
        carry=carry_block,
        skill_selection=skill_transfer_receipt("pinned" if has_snapshot else "local_routing"),
    )


def _roll_back_destination(server: "RelayServer", session_id: str, staging: Path) -> None:
    """Sweep a staging directory whose move was refused. Never touches ``sessions/``.

    A REFUSED move is DONE from this device's side: leaving the bytes would make a
    retry resume against a plan that no longer describes them, and the whole
    staging tree is disposable by construction — it exists only between ``prepare``
    and the promote.
    """
    import shutil

    from local_operator.network.types import MeshRefusal
    from local_operator.session.placement import clear_handoff_entry

    try:
        _validated_session_id(session_id)
    except MeshRefusal:
        logger.error("mobility: refusing rollback for an unsafe conversation id")
        return
    safe_staging = _contained_handoff_path(
        Path(server.root),
        staging,
        parent_parts=("network", "staging"),
        # THE DIRECTORY ACTUALLY HANDED OVER. A ``--keep`` copy stages under a MINTED
        # id, so validating the SOURCE session id here refused the sweep of every
        # failed copy while the refusal sentence said the copy was discarded. The
        # leaf is what this call is about; ``session_id`` stays the journal key.
        leaf=Path(staging).name,
    )
    if safe_staging is None:
        logger.error(
            "mobility: refusing to sweep unsafe staging path %s; expected one real "
            "directory beneath %s",
            staging,
            Path(server.root) / "network" / "staging",
        )
        return
    clear_handoff_entry(server.root, session_id)
    try:
        shutil.rmtree(safe_staging)
    except OSError:
        logger.debug("mobility: could not sweep %s", staging, exc_info=True)
    # The working set's partial staging (``<sid>.workset/``) goes with it: a refused
    # move is done from this side, and its ``.part`` files describe a plan that no
    # longer exists. Contained by construction (``workset_move.incoming_staging``).
    from local_operator.network import workset_move

    # ``home``: a primary THIS move cloned for the working set is removed too (security
    # review #4245 S1c) — only one whose marker names this session and lease.
    workset_move.discard_incoming(
        server.root, Path(staging).name, home=workset_move.home_of(server)
    )
    _audit(server, AUDIT_ROLLED_BACK, session_id, "")


def _report_destination_rollback(
    transport: "LinkTransport", session_id: str, lease_epoch: str, code: str
) -> None:
    """Tell the OWNER this device rolled its copy back, so its journal does not park.

    THE ONE-SIDED ROLLBACK THIS CLOSES (live 2026-10-25): the destination swept its
    staging and cleared its own entry, and the source kept
    ``{"role": "source", "phase": "prepared"}`` forever — its only reapers are a
    relay that reconciles an entry written by ANOTHER instance (the instance rule
    exists so a slow peer does not lose a live handoff), so a healthy relay cannot
    clear its own entry, and every later attempt is refused ``in_progress`` naming a
    phase nobody will advance. ``mesh-session-mobility.md`` §6.5's table has no row
    for "the destination gave up" because it assumed the source would hear of it.

    BEST EFFORT AND BOUNDED SHORT, exactly like the ``refused`` report: the owner
    answers from memory in microseconds, a miss leaves today's state (the entry, and
    the source's own ``prepare`` sentence naming it), and this thread has already
    decided to sweep its bytes — a report that cannot be sent must not keep the
    staging alive or fail the refusal the user is waiting on.

    ``lease_epoch`` IS SENT BECAUSE AN ENTRY IS NOT ENOUGH TO CLEAR. A report can
    cross a later move of the same id on the same link; the epoch is what the source
    compares, so a stale report can never clear a newer handoff.
    """
    frame = {
        "op": "net_session_move",
        "phase": "rollback",
        "session_id": session_id,
        "lease_epoch": lease_epoch,
        "code": code,
    }
    try:
        transport.ask(frame, timeout=REFUSAL_REPORT_TIMEOUT_S)
    except Exception:  # noqa: BLE001 — sent again by ``rollback_tick_step``
        progress_for(transport.server).owe_rollback(str(transport.link.device_id), frame)
        logger.debug(
            "mobility: could not report the rolled-back copy of %s to its owner",
            session_id,
            exc_info=True,
        )


def rollback_tick_step(server: "RelayServer", device_id: str) -> None:
    """Send again every rollback report ``device_id`` never acknowledged.

    A LOST REPORT MUST NOT LEAVE THE OWNER LOCKED while its link stays up: nothing else
    can tell it the copy was dropped. Memory is enough, because the two ways to lose it
    both close the link, and a closed link makes the owner release the entry itself
    (``_on_link_closed``). Any answer ends it: ``kept`` means a newer move owns the entry.
    """
    owed = progress_for(server).owed_rollbacks(device_id)
    if not owed:
        return
    link = server._link_for(device_id)  # noqa: SLF001 — no dial: a dead link needs no report
    for frame in owed:
        if link is not None:
            try:
                LinkTransport(server, link, str(frame["session_id"])).ask(
                    dict(frame), timeout=REFUSAL_REPORT_TIMEOUT_S
                )
            except Exception:  # noqa: BLE001 — still owed; the next tick asks again
                logger.debug("mobility: a rollback report is still undelivered", exc_info=True)
                continue
        progress_for(server).rollback_delivered(device_id, frame)


# Its own cadence: a member whose definitions push is parked still has to be told.
setattr(rollback_tick_step, "independent_cadence", True)


def expire_for_peer(
    root: Path,
    session_id_hint: str,
    *,
    instance: str,
    to_device: str,
    link_id: str = "",
    release_unbound: bool = True,
) -> list[str]:
    """Clear entries a dead link stranded: this instance's ``prepared``, that device.

    THE SOURCE'S OWN REAPER, and the second half of §6.5's missing row. A ``prepared``
    entry is normally left alone — it is the state of a copy happening right now, and
    the instance rule exists to protect exactly that — but a copy cannot outlive the
    link it travels over: every phase of a move arrives as a frame on that link, so
    once it is closed, nothing can advance the entry on that transport — not
    ``ready``, not the destination's ``rollback``, not
    ``done``. Leaving it parks the conversation: the engage guard refuses it and
    ``prepare`` refuses every retry ``in_progress`` naming a phase nobody will
    advance, until a relay restart clears it (measured 2026-09-26 and again
    2026-10-25 on ``81b9f802851d``).

    WHICH LINK, NOT WHICH DEVICE (QA round 1, Q1). ``link_id`` is the link whose
    death this is, and only an entry that RECORDED that link is released by it: two
    links to one peer are a normal state on this mesh (both ends may dial), and the
    copy rides exactly one of them, so a device-level rule kept a dead move's entry
    alive whenever any OTHER link happened to exist — the wedge this reaper exists to
    close, reached on a healthy relay. An entry with NO recorded link was written
    before the binding existed (an older build, or a journal edited by hand), and can
    only answer the device-level question, so ``release_unbound`` decides it: the
    caller passes ``True`` only when no link to that device remains.

    THREE CONDITIONS, ALL REQUIRED, each a way this could otherwise do damage:

    * the entry is ``prepared`` — after ``handing-off`` the commit is monotone by
      rule, and a rollback there is the one thing the protocol forbids (§6.5);
    * the entry's ``to_device`` is the device the dead link carried;
    * the entry was written by THIS relay instance — another instance's in-flight
      move is not ours to abandon, the same rule ``reconcile`` applies.

    Clears the journal only: no byte of the session directory is touched, which is
    what makes ``prepared → rollback`` free (nothing was moved yet). The conversation
    stays here, cold, and the next attempt prepares it again.
    """
    from local_operator.session.placement import (
        HANDOFF_PHASE_PREPARED,
        clear_handoff_entry,
        read_handoff_journal,
    )

    if not to_device:
        return []
    try:
        entries = read_handoff_journal(Path(root))
    except Exception:  # noqa: BLE001 — an unreadable journal is the guard's refusal
        return []
    cleared: list[str] = []
    for session_id, entry in sorted(entries.items()):
        if session_id_hint and session_id != session_id_hint:
            continue
        if str(entry.get("role") or "source") != "source":
            continue
        if str(entry.get("phase") or "") != HANDOFF_PHASE_PREPARED:
            continue
        if str(entry.get("to_device") or "") != to_device:
            continue
        if str(entry.get("instance_id") or "") != instance:
            continue
        if link_id:
            recorded = str(entry.get("link_id") or "")
            if recorded and recorded != link_id:
                # THE MOVE RIDES ANOTHER LINK; this death is not its business.
                continue
            if not recorded and not release_unbound:
                continue
        try:
            clear_handoff_entry(Path(root), session_id)
        except OSError:
            logger.debug(
                "mobility: could not clear the prepared entry for %s", session_id, exc_info=True
            )
            continue
        cleared.append(session_id)
    return cleared


# ---------------------------------------------------------------------------
# The source's half: status, prepare, ready, done, invite
# ---------------------------------------------------------------------------


def settle_promoted_handoff(root: Path, session_id: str) -> bool:
    """Clear a destination-side handoff entry whose session has ALREADY ARRIVED.

    THE ONE FACT THE INSTANCE RULE CANNOT SEE, and the reason the ``p1c`` probe still
    reproduced as written (review round 2, data-integrity items). An entry left by a
    relay that is still running is deliberately skipped by every recovery path — a live
    relay may be driving a handoff right now — but a destination entry whose session
    directory EXISTS with a transcript is not a handoff in progress: it is a handoff that
    finished. It can only be left in that state by a promote that landed and then failed
    (or died) before its cleanup, which is exactly the window between ``os.replace`` and
    ``clear_handoff_entry``. Before this, the conversation was present and usable on this
    device and every engage was refused with "This conversation is being received from
    device-a; it will be available when the move finishes" until the relay itself
    restarted.

    WHY THIS CANNOT ROLL A LIVE MOVE BACK: the promote happens only after the owner has
    answered ``committed``, and until it happens there is no session directory to find.
    The phase is required to be ``handing-off`` as well, so a ``prepared`` entry (the state
    a destination holds while its copy is still being made) is never touched.

    AND THE BYTES STILL STAGED FOR THIS ID SAY IT HAS NOT ARRIVED (review round 4). A
    session directory plus a transcript is NOT sufficient evidence: ``session_factory``'s
    opener calls ``recover_stale_handoff`` and then the handoff guard, so a recovery that
    settled the entry on that evidence alone disarmed the refusal it runs immediately
    before — a destination entry whose verified copy is still in ``network/staging``
    (the owner may already have deleted its own bytes, so that copy is the only one left)
    was cleared instead of refused. ``_promote`` is ONE ``os.replace``, so a promote that
    landed consumed this device's staging directory; a staging directory that is still
    here is a handoff that has not finished, whatever else is on disk.

    ``ready.json`` goes with it: the marker is the move's own bookkeeping, and a promote
    that died before deleting it would otherwise leave it inside a conversation the user
    opens (``_reconcile_destination`` removes it for the same reason).
    """
    from local_operator.session.placement import clear_handoff_entry, handoff_in_flight

    try:
        entry = handoff_in_flight(root, session_id)
    except Exception:  # noqa: BLE001 — an unreadable journal is the guard's refusal
        return False
    if not entry or str(entry.get("role") or "source") != "destination":
        return False
    if str(entry.get("phase") or "") != "handing-off":
        return False
    target = Path(root) / "sessions" / session_id
    # ANY physical form: the destination HAS arrived when its transcript exists,
    # and a compressed copy is a arrived conversation, not a missing one. The
    # plain name would leave the finished handoff entry in flight forever.
    from local_operator.session import compression

    if not compression.has_transcript(target):
        return False
    from local_operator.network import sync as sync_mod

    # STAGED BYTES OUTRANK A PRESENT SESSION DIRECTORY (see the docstring's last
    # paragraph). ``staging_dir``/``NETWORK_DIRNAME`` are the sync plane's own names, so
    # they are read from it rather than re-spelled here — a second spelling of the store
    # layout is how this check would drift away from the thing it is checking.
    if sync_mod.staging_dir(Path(root), session_id).exists():
        return False
    (target / _SKILL_PIN_ORIGINAL).unlink(missing_ok=True)
    (target / "ready.json").unlink(missing_ok=True)
    clear_handoff_entry(root, session_id)
    logger.info(
        "mobility: %s had already arrived on this device; cleared the finished handoff entry",
        session_id,
    )
    return True


def _attempt_token(value: Any) -> int | None:
    """A move attempt's token as it crossed the wire, or ``None`` when absent.

    Absent is a REAL case and not corruption: a peer from before the token
    existed sends no key at all, and the owner then scopes the refusal no further
    than the pre-token behaviour did (see ``_Progress.note_refusal``). A present
    but unusable value is treated the same way rather than as a reason to drop a
    refusal the peer did produce.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def _source_refused(
    server: "RelayServer", link: "PeerLink", frame: dict[str, Any]
) -> dict[str, Any]:
    """The DESTINATION's refusal of a move this device invited, reported back.

    WHY THIS PHASE EXISTS (QA round 1, Q4a). An offload's inviter watches its OWN
    durable progress and never asks the destination (``_offload``): the destination
    drives the copy, so the only thing the source can honestly report is what its own
    files say. That rule breaks for a REFUSAL, which writes nothing here — so the
    inviter sat out its whole budget and answered "the outcome is unconfirmed" for a
    move that never happened. Measured on 2026-09-24 with the desktop's own view
    holding the session: this device's refusal — the viewer sentence
    (``VIEWED_MOVE_REFUSAL``) — was produced in 3 ms and reached the user 9 times out
    of 9 as a 60 s timeout reading "the request was sent, so the move may have
    happened".

    NOTHING IS TRUSTED BEYOND WHICH WAY THE WAIT ENDS. It changes no state and
    survives no further than the waiting call: the refusal is recorded in memory for
    the one front end that is waiting (:class:`_Progress.note_refusal`), and it can
    only SHORTEN a wait — the committed path is checked first on both sides, so a
    refusal that crosses a commit in flight is ignored rather than reported over it.
    The recording is keyed by the device that sent it, so a member that did not
    receive this move cannot end it.

    The sentence is carried VERBATIM. This side never saw the guard that fired, and a
    paraphrase here would be the second sentence table for one condition that §8.2
    exists to prevent.

    The reply says ``recorded`` rather than ``refused`` on purpose: ``refused`` is
    :meth:`LinkTransport.ask`'s sentinel for a REFUSED OP, so a handler answering with
    it would make the reporting device raise on its own notification.
    """
    session_id = str(frame["session_id"])
    progress_for(server).note_refusal(
        session_id,
        code=str(frame.get("code") or "refused"),
        message=str(frame.get("message") or "the other device refused the move"),
        from_device=str(getattr(link, "device_id", "") or ""),
        # WHICH ATTEMPT REFUSED, read off the invite's own token echoed back (R4-1).
        # A peer that sends none is stamped against the attempt in progress, which
        # keeps an older peer working exactly as before.
        attempt=_attempt_token(frame.get("attempt")),
    )
    return {"result": "recorded", "session_id": session_id}


def _queue_projection(root: Path, session_id: str) -> dict[str, Any] | None:
    """The queued move's record for status answers, or ``None`` (tolerant).

    A status answer must not fail on a corrupt record: the read's own contract
    already treats unreadable as absent, and this wrapper only keeps the import
    and any surprise out of the answer path.
    """
    try:
        from local_operator.network import move_queue

        return move_queue.payload(move_queue.read_record(root, session_id))
    except Exception:  # noqa: BLE001 — see the docstring
        logger.debug("mobility: could not read the queue record for %s", session_id, exc_info=True)
        return None


def _after_source_commit(root: Path, session_id: str) -> None:
    """The derived-state cleanup that belongs to a SUCCESSFUL source commit.

    ONE function for the two places a commit completes — ``_source_commit``'s
    happy path and ``_complete_handoff``'s crash recovery — so the F5 ordering
    (§5.3: prune only after the directory is really gone) cannot drift between
    them, and so the queue record folds to ``resumed`` on the same step that
    observes the commit. Best effort: the commit has landed either way, and the
    indexes self-heal on the next open (``network/carry.py``).

    IT MUST RUN WHATEVER THE TOMBSTONE DID (review round 3, R3-1): the queue fold
    below is this function's, and a record left live here is one the queue driver
    fails terminally, after which no reconcile can repair it.
    """
    try:
        from local_operator.network import carry, move_queue

        carry.prune_after_commit(root, session_id)
        move_queue.note_committed(root, session_id)
    except Exception:  # noqa: BLE001 — derived state; the commit already landed
        logger.warning(
            "mobility: could not clear derived state for %s after its commit",
            session_id,
            exc_info=True,
        )


def _settle_source_commit(
    root: Path,
    session_id: str,
    *,
    device_id: str,
    device_name: str,
    network_id: str,
) -> bool:
    """The commit's durable half: tombstone, journal clear, F5 prune. NEVER raises.

    THE COMMIT POINT IS THE RENAME, NOT THIS FUNCTION (review round 2, R2-1). Every
    caller gets here with the directory already out of ``sessions/`` and the
    destination already told to expect a commit, so a raise here must not become the
    relay's ``op: error`` frame: ``LinkTransport.ask`` reads that as
    ``Moved("refused")``, and a refusal makes the destination clear its entry and
    sweep the VERIFIED STAGING it holds — which is the only copy left once this one
    is gone. So each step is individually guarded and the outcome is returned.

    THE TOMBSTONE DECIDES WHAT COMES NEXT FOR THE JOURNAL, not for the commit: without
    it the id is not durably the destination's, so the journal is LEFT AT
    ``handing-off`` — the phase forbids a rollback — and :func:`_complete_handoff`
    writes it on the next reconcile. ``True`` means the tombstone landed; the steps
    after it are derived state and the commit holds either way.

    THE DERIVED-STATE STEP RUNS ON EVERY COMMIT, tombstone or not (review round 3,
    R3-1). It is the only caller of ``move_queue.note_committed``, and that fold is
    what takes a queued move's record from ``copying`` to ``resumed``. Skipping it
    when the tombstone write fails leaves the record live, and the queue driver's
    tombstone-only watch then folds it terminally ``failed`` after ``COPY_WATCH_S``
    — "this device still holds the conversation" — while the directory here is gone
    and the destination holds the only copy. Terminal is write-once, so the reconcile
    that later writes the tombstone cannot repair the record. The rename already
    proved what the fold records, so the tombstone's outcome must not gate it; the
    journal is the one thing still kept back, because it is how reconcile knows to
    write the tombstone it did not get to write.
    """
    from local_operator.network.projection import write_tombstone
    from local_operator.session.placement import clear_handoff_entry

    tombstoned = True
    try:
        write_tombstone(
            session_id,
            device_id=device_id,
            device_name=device_name,
            network_id=network_id,
            config_dir=root,
        )
    except Exception:  # noqa: BLE001 — a commit reported as a refusal loses the only copy
        tombstoned = False
        logger.exception(
            "mobility: %s left the store but its tombstone could not be written; the "
            "journal stays handing-off so reconcile completes the handoff",
            session_id,
        )
    else:
        try:
            clear_handoff_entry(root, session_id)
        except Exception:  # noqa: BLE001 — a stale entry is cleared from the tombstone
            logger.exception(
                "mobility: %s committed but its journal entry could not be cleared; the "
                "next reconcile clears it from the tombstone",
                session_id,
            )
    # The directory is gone, so the source's derived state goes with it — the same F5
    # prune the ordinary commit runs, or the moved session's wakes would stay armed on
    # a device that no longer holds it, and its queue record would stay live for the
    # driver to fail. Already best effort internally; the guard is this function's own
    # promise that no failure here reaches the wire.
    try:
        _after_source_commit(root, session_id)
    except Exception:  # noqa: BLE001 — derived state; the commit already landed
        logger.exception(
            "mobility: %s committed but its derived state could not be cleared", session_id
        )
    return tombstoned


def _note_committed(server: "RelayServer", session_id: str, to_device: str) -> None:
    """Record a commit's phase and audit — never raises (review round 2, R2-1).

    ``progress_for(...).note`` releases the in-memory waiter an inviter is blocked on
    and ``_audit`` is a never-raise by its own contract; the guard here is the same
    rule one level down: no bookkeeping may turn a commit into a refusal frame.
    """
    try:
        progress_for(server).note(session_id, "committed")
        _audit(server, AUDIT_COMMITTED, session_id, to_device)
    except Exception:  # noqa: BLE001 — see the docstring
        logger.exception(
            "mobility: %s committed but its progress note or audit could not be recorded",
            session_id,
        )


def _source_cancel_queue(
    server: "RelayServer", link: "PeerLink", frame: dict[str, Any]
) -> dict[str, Any]:
    """``--cancel-queued`` reached the source: cancel under the record's lock.

    The cancel ALWAYS runs on the record's device (a request from the other end
    is forwarded by its relay's local verb), so there is one implementation of
    the terminal decision and the same flock serialises it with the driver's
    transitions and the runtime's pause claim (§2.3 F3, frozen).
    """
    from local_operator.network import move_queue

    session_id = str(frame["session_id"])
    record, outcome = move_queue.cancel(server.root, session_id)
    answer = _queue_cancel_answer(session_id, record, outcome)
    if answer.get("result") == "cancelled":
        _audit(server, AUDIT_PREPARE, session_id, link.device_id, mode="queue-cancel")
    return answer


def _queue_cancel_answer(
    session_id: str, record: dict[str, Any] | None, outcome: str
) -> dict[str, Any]:
    """One cancel outcome, spoken once: the wire answer and the local verb both use it.

    ``outcome`` is :func:`move_queue.cancel`'s own vocabulary: ``cancelled``
    (the wanted state), ``already`` (terminal; a second press of a cancelled
    queue is reported as done, not as an error), ``too_late`` (past
    ``paused``: the runtime owns the outcome), ``absent`` (no record here).
    """
    from local_operator.network import move_queue

    phase = str((record or {}).get("phase") or "")
    if outcome == "cancelled" or (outcome == "already" and phase == "cancelled"):
        return {
            "result": "cancelled",
            "phase": "cancelled",
            "queue": move_queue.payload(record),
            "session_id": session_id,
        }
    if outcome == "too_late":
        return {
            "result": "refused",
            "code": "in_progress",
            "message": (
                f"the move of {session_id} has already started (phase: {phase or 'paused'}); "
                "it cannot be cancelled now"
            ),
            "session_id": session_id,
        }
    if outcome == "absent":
        return {
            "result": "refused",
            "code": "no_holder",
            "message": f"no queued move of {session_id} is pending on this device",
            "session_id": session_id,
        }
    return {
        "result": "refused",
        "code": "in_progress",
        "message": (
            f"the queued move of {session_id} already finished (phase: {phase or 'unknown'}); "
            "there is nothing to cancel"
        ),
        "session_id": session_id,
    }


def _cancel_refusal(session_id: str, code: str, message: str) -> dict[str, Any]:
    """``_move_refusal`` widened for the cancel verb's mixed shapes.

    ``_cancel_queued`` answers with several receipt shapes beside refusals — a
    cancel receipt, a forwarded word from the owner — so its own annotation is
    the plain dict every caller already parses. This is the ONE place that
    widening is spelled (a TypedDict is not a ``dict`` to a type checker), so
    the six return sites read exactly like the rest of the family.
    """
    return {**_move_refusal(session_id, code, message)}


def _cancel_queued(server: "RelayServer", session_id: str) -> dict[str, Any]:
    """The local verb's ``cancel_queue``: cancel here, or forward to the owner.

    A cancel is reachable from EITHER end of a move (the recalling device has no
    record — the record is the source's), so the forwarding is not a special
    case: it is the normal path for a recall, exactly as the cancel is local for
    an offload. Both end in the same :func:`_queue_cancel_answer` word.
    """
    from local_operator.network import move_queue

    record, outcome = move_queue.cancel(server.root, session_id)
    if outcome != "absent":
        answer = _queue_cancel_answer(session_id, record, outcome)
        if answer.get("result") == "cancelled":
            return {
                "ok": True,
                "session_id": session_id,
                "phase": "cancelled",
                "queue": answer.get("queue") or {},
            }
        return _cancel_refusal(
            session_id,
            str(answer.get("code") or "refused"),
            str(answer.get("message") or "the queued move could not be cancelled"),
        )

    try:
        owner_device, owner_name = resolve_remote_owner(server, session_id)
    except Moved as refusal:
        if refusal.code == "already_local":
            # Ours, and no record: this device is the source and nothing is
            # queued for the id — the honest answer is that there is nothing to
            # cancel anywhere this device can see.
            return _cancel_refusal(
                session_id,
                "no_holder",
                f"no queued move of {session_id} is pending here or on any device that holds it",
            )
        return _cancel_refusal(session_id, refusal.code, refusal.message or "nothing was changed")
    if not owner_device or owner_device == server.identity.device_id:
        return _cancel_refusal(
            session_id,
            "no_holder",
            f"no queued move of {session_id} is pending here or on any device that holds it",
        )
    link = _link_for_move(server, owner_device, owner_name)
    transport = LinkTransport(server, link, session_id)
    try:
        answer = transport.ask(
            {
                "op": "net_session_move",
                "phase": "cancel_queue",
                "session_id": session_id,
            }
        )
    except Moved as refusal:
        return _cancel_refusal(session_id, refusal.code, refusal.message or "nothing was changed")
    if str(answer.get("result") or "") == "cancelled":
        return {
            "ok": True,
            "session_id": session_id,
            "phase": "cancelled",
            "queue": answer.get("queue") if isinstance(answer.get("queue"), dict) else {},
        }
    return _cancel_refusal(
        session_id,
        str(answer.get("code") or "refused"),
        str(answer.get("message") or "the queued move could not be cancelled"),
    )


def _source_status(
    server: "RelayServer", link: "PeerLink", frame: dict[str, Any]
) -> dict[str, Any]:
    """What the owner knows about an id the destination is asking about.

    Answers the tombstone for an id this device handed away, which is what makes
    §6.5's recovery table work: a destination that crashed after the commit asks
    here, and the answer — "not mine any more, and it is yours" — is the commit.

    AND IT IS THE COMMIT ONLY FOR THE DEVICE IT NAMES (review round 2, MAJOR). The
    record carries its taker (``tombstone["device_id"]``), so the same answer is not
    true for a device the handoff was not made to: one that still holds a verified
    copy of an earlier, rolled-back attempt would read "yours" as permission to promote
    it, and two devices would each hold a promoted copy of one id. The asker is the
    link's admitted identity (:func:`_asking_device`) — never a field the asker writes
    — and a mismatch is a refusal that says where the id went instead.

    THE REACHABILITY OF A MISMATCH IS NOT WHAT MAKES THIS WORTH DOING: a peer frame
    for an id this device no longer owns is already scoped by ``authorizer._move_scope``
    to the device the record names, so the ask is normally refused a layer earlier. The
    handler is gated anyway, because the two-layer agreement is exactly what a future
    change to one of them breaks, and this is the layer that produces the answer.
    """
    from local_operator.session.archived import archived_ids

    session_id = str(frame["session_id"])
    if _owned_here(server, session_id):
        from local_operator.mobile.attach_client import find_runtime_record
        from local_operator.session.placement import handoff_in_flight

        record, _pid = find_runtime_record(server.root, session_id)
        entry = None
        try:
            entry = handoff_in_flight(server.root, session_id)
        except Exception:  # noqa: BLE001 — the journal's own refusal text is elsewhere
            entry = None
        queue = _queue_projection(server.root, session_id)
        if queue is not None and str(queue.get("phase") or "") not in (
            "resumed",
            "failed",
            "cancelled",
        ):
            # READING THE RECORD STARTS ITS DRIVER (design clause 5). The record is
            # durable; the thread that advances it lives in the relay process that
            # accepted the request, so a restart — or a status read from the device
            # that can see the record but not its thread — used to leave the move
            # frozen at ``queued`` while the surface said it was progressing. The
            # start is idempotent (``move_queue.start_driver`` no-ops for a live
            # thread), so a status read can never spawn a second driver.
            try:
                from local_operator.network import move_queue

                move_queue.start_driver(server, session_id)
            except Exception:  # noqa: BLE001 — a status answer must not fail on housekeeping
                logger.warning(
                    "mobility: could not restart the queued move's driver for %s",
                    session_id,
                    exc_info=True,
                )
        return {
            "result": "state",
            "owner": True,
            "busy": record is not None,
            # THE ARCHIVE BIT TRAVELS WITH THE STATE ANSWER. It is device-scoped
            # (``session/archived.py`` writes this device's own index), so the only
            # place a destination can learn it is from the device that has it — and
            # the operator named archiving as a thing that must hold on the remote
            # session (review round 1, MINOR 1).
            "archived": session_id in archived_ids(server.root),
            "pending": entry,
            # THE QUEUE RECORD, when one is pending for this id (additive, §5.4):
            # the requesting surface reads the same record its own device cannot
            # see — this answer is the one path it has to it. ``None`` when
            # there is no queued move, which is every ordinary session.
            "queue": queue,
            "session_id": session_id,
        }
    tombstone = _tombstone(server.root, session_id)
    if tombstone:
        if str(tombstone.get("device_id") or "") == _asking_device(link, frame):
            return {
                "result": "tombstone",
                "owner": False,
                "tombstone": tombstone,
                "session_id": session_id,
            }
        # A RECORD FOR SOMEBODY ELSE IS NOT A REFUSAL TO ANSWER (review round 2,
        # MAJOR): it says where the id went, and the asker may be holding the only
        # bytes of an older attempt under the same id. The sentence is the module's
        # own for that state (``_tombstone_recovery_clause``) rather than a second
        # wording of it, and it names the device the record names.
        return {
            "result": "refused",
            "code": "not_owner",
            "message": (
                f"this device does not hold {session_id} any more"
                + _tombstone_recovery_clause(server, session_id)
            ),
            "session_id": session_id,
        }
    return {
        "result": "refused",
        "code": "not_owner",
        "message": f"this device does not hold {session_id}",
        "session_id": session_id,
    }


class _SessionRolesUnreadable(RuntimeError):
    """The conversation's ``roles`` tree exists but cannot be read.

    FAIL CLOSED (agent/QA round 1, M5/R-M5): a check that answers "no roles" for
    an unreadable tree lets the commit delete definitions it never saw. The
    refusal says which store failed; the remedy is to make it readable, or to
    take the explicit ``--drop-session-roles`` path (which stashes it).
    """


def _session_role_definitions(root: str | Path, session_id: str) -> list[str]:
    """The human names of the conversation's role/team definitions, sorted.

    Read through the SAME scoped registries a session builds (``profile_scope``),
    so a row this version can create is a row this check can see. A tree that
    exists but cannot be read RAISES ``_SessionRolesUnreadable``: the alternative
    (an empty answer) is a gate that fails open on exactly the condition that
    hides definitions.
    """
    from local_operator.agents import AgentRegistry
    from local_operator.profile_scope import SESSION_ROLES_DIRNAME
    from local_operator.teams import TeamRegistry

    base = Path(root) / "sessions" / session_id / SESSION_ROLES_DIRNAME
    if not base.exists():
        return []
    names: list[str] = []

    def _unparsed(store_dir: Path, suffix: str, parsed: int) -> Path | None:
        """The first row file on disk that the registry did NOT parse.

        THE STORES LOG AND SKIP a corrupt row (``invalid agent metadata in <id>``),
        so a list that came back short is indistinguishable from a clean tree by
        its length alone. This counts the marker files the registry OUGHT to have
        parsed and compares with what it returned, which turns a silent skip into
        the gate's own refusal (round 3, item 1).

        COUNT-BASED, not id-based, on purpose (round 3): a row's YAML ``id`` need
        not equal its directory name (a copied or hand-edited store), so matching
        names would refuse a perfectly parseable tree. Dot-prefixed siblings are
        skipped for the same reason — the team store stages writes under a
        temporary `.name` directory that no registry lists.
        """
        if not store_dir.is_dir():
            return None
        markers = sorted(
            child / suffix
            for child in store_dir.iterdir()
            if child.is_dir() and not child.name.startswith(".") and (child / suffix).is_file()
        )
        if len(markers) <= parsed:
            return None
        # NAME THE FILE THE WALK FAILED ON (round 4), not just the first marker:
        # parse each one and return the first that is not valid YAML. When every
        # file parses but a row still failed validation, the count is the only
        # honest statement, so the first marker is reported as the candidate.
        from local_operator.yaml_io import yaml_safe_load

        for marker in markers:
            try:
                yaml_safe_load(marker.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001 — this is the offending file
                return marker
        return markers[0]

    try:
        store = AgentRegistry(base, initialize=False, migrate=False)
        agents = list(store.list_agents())
        unparsed = _unparsed(base / "agents", "agent.yml", len(agents))
        if unparsed is not None:
            raise _SessionRolesUnreadable(
                f"the role store at {base / 'agents'} holds a file that does not parse: "
                f"{unparsed}"
            )
        names.extend(str(row.name) for row in agents)
    except _SessionRolesUnreadable:
        raise
    except Exception as exc:  # noqa: BLE001 — turned into a refusal, never a pass
        raise _SessionRolesUnreadable(
            f"the role store at {base / 'agents'} could not be read ({exc})"
        ) from exc
    try:
        teams = list(TeamRegistry(base).list_teams())
        unparsed = _unparsed(base / "teams", "team.yml", len(teams))
        if unparsed is not None:
            raise _SessionRolesUnreadable(
                f"the team store at {base / 'teams'} holds a file that does not parse: "
                f"{unparsed}"
            )
        names.extend(str(team.name) for team in teams)
    except _SessionRolesUnreadable:
        raise
    except Exception as exc:  # noqa: BLE001 — turned into a refusal, never a pass
        raise _SessionRolesUnreadable(
            f"the team store at {base / 'teams'} could not be read ({exc})"
        ) from exc
    return sorted(name for name in names if name)


#: Where a ``--drop-session-roles`` move puts the definitions it cannot carry.
#: DEVICE-LEVEL, outside every session directory: the commit deletes the session
#: tree, and nothing (sync, retention, cleanup) owns or walks this root. It holds
#: user-authored definitions, so the only removal path is the user's own.
DROPPED_ROLES_DIRNAME = "dropped-session-roles"


def session_roles_stash_path(root: str | Path, session_id: str) -> Path:
    """The directory a dropped move stashes this conversation's definitions in.

    Deterministic from the device root and the session id, with a numeric suffix
    when a previous drop already used the name (a conversation can be moved back
    and dropped again; overwriting a stash would delete earlier definitions).
    Nothing else for the same id can race it: one handoff per session at a time.
    """
    base = Path(root) / DROPPED_ROLES_DIRNAME
    candidate = base / session_id
    suffix = 2
    while candidate.exists():
        candidate = base / f"{session_id}-{suffix}"
        suffix += 1
    return candidate


def _role_names_in(store_dir: Path) -> list[str]:
    """The definition names inside one ``roles`` tree, by the same registries.

    Used for the stash record; a failure degrades to no names rather than
    blocking the move, because the directory itself is what was preserved.
    """
    from local_operator.agents import AgentRegistry
    from local_operator.teams import TeamRegistry

    names: list[str] = []
    try:
        store = AgentRegistry(store_dir, initialize=False, migrate=False)
        names.extend(str(row.name) for row in store.list_agents())
    except Exception:  # noqa: BLE001 — the record is advisory
        pass
    try:
        names.extend(str(team.name) for team in TeamRegistry(store_dir).list_teams())
    except Exception:  # noqa: BLE001 — the record is advisory
        pass
    return sorted(name for name in names if name)


def _stash_session_roles(root: str | Path, session_id: str) -> Path | None:
    """Move ``<session>/roles`` to the device stash BEFORE the tree is deleted.

    THE COMMIT DELETES THE SESSION DIRECTORY (``_remove_handed_away``), and v1
    does not carry ``roles/`` in the copy set — so a drop move that did not stash
    first would delete definitions no other device holds, while the notice said
    they "stayed". A directory RENAME on one filesystem leaves them in exactly
    one of the two places even if the process dies mid-commit; a write failure
    RAISES so the caller treats the commit as not-cleaned instead of deleting
    past it.
    """
    from local_operator.profile_scope import SESSION_ROLES_DIRNAME

    source = Path(root) / "sessions" / session_id / SESSION_ROLES_DIRNAME
    if not source.is_dir():
        return None
    target = session_roles_stash_path(root, session_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(str(source), str(target))
    (target / "stash.json").write_text(
        json.dumps(
            {
                "session_id": session_id,
                "at": time.time(),
                "reason": "mesh move with --drop-session-roles: v1 does not carry roles",
                "definitions": _role_names_in(target),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return target


def _unstash_session_roles(root: str | Path, session_id: str) -> None:
    """Put a stashed ``roles/`` tree back after a commit was refused.

    A REFUSAL MUST CHANGE NOTHING, and the stash is a RENAME out of the session: a
    move that stashed and then could not hand the directory away would leave the
    conversation without definitions whose departure nothing reported. Best effort
    and logged — the refusal's own answer does not depend on it, and a stash that
    cannot be moved back is the same recoverable state ``--drop-session-roles``
    produces deliberately (``session_roles_stash_path`` still names it).
    """
    from local_operator.profile_scope import SESSION_ROLES_DIRNAME

    stash = session_roles_stash_path(root, session_id)
    if not stash.is_dir():
        return
    source = Path(root) / "sessions" / session_id / SESSION_ROLES_DIRNAME
    if source.exists():
        return
    try:
        source.parent.mkdir(parents=True, exist_ok=True)
        os.replace(str(stash), str(source))
    except OSError:
        logger.warning(
            "mobility: could not restore the stashed session roles for %s",
            session_id,
            exc_info=True,
        )


def _session_roles_notice(
    count: int, device_name: str, stash: Path | None, *, kept: bool = False, future: bool = False
) -> str:
    """The receipt sentence for definitions a drop move left behind.

    States the count, the DEVICE, and where they are: the EXACT stash path for a
    deleting move, the still-running source conversation for ``--keep``. The
    location is what makes the promise checkable — without it "stayed on this
    device" is unfalsifiable, and the failure this finding measured was exactly
    that the words were true of nothing.
    """
    noun = "definition" if count == 1 else "definitions"
    if kept:
        return (
            f"{count} session role/team {noun} "
            f"{'remains' if count == 1 else 'remain'} in the source conversation on "
            f"{device_name} (--keep leaves it running) — a mesh move does not carry "
            "them in this version."
        )
    where = f"at {stash}" if stash is not None else "under the dropped-session-roles root"
    # ONE CONCEPT WORD (round 3, U9): "stash" across the flag's prose, the
    # refusal, the receipt and this notice. The earlier wording mixed
    # stayed/dropped/not deleted for the same act, which reads as three
    # different outcomes.
    #
    # THE TENSE IS THE CALLER'S (U12): a queued move has not run yet, so its
    # notice is future — "will be stashed". And the verb agrees with the count
    # (round 3): `1 … definition was stashed`, `2 … definitions were stashed`.
    if future:
        verb = "will be stashed"
    else:
        verb = "was stashed" if count == 1 else "were stashed"
    return (
        f"{count} session role/team {noun} {verb} on {device_name} {where} — a "
        "mesh move does not carry them in this version. The stash holds the definition "
        "files and a stash.json record of what it contains; to use them again, recreate "
        "the roles and teams on the destination and copy their instructions from that "
        "directory."
    )


def _session_roles_refusal(
    server: "RelayServer", session_id: str, names: list[str]
) -> dict[str, Any]:
    """Refuse a move that would leave the conversation's definitions behind.

    The default is the refusal (LOH-9 S2): a move deletes the source's directory,
    so a conversation with session roles would silently lose definitions that no
    other device holds — the opposite of "never silently lost". The message NAMES
    them (a count alone leaves the user guessing which role is at risk) and names
    the two ways forward, including the explicit opt-out.
    """
    listed = ", ".join(repr(name) for name in names)
    stash = session_roles_stash_path(server.root, session_id)

    return {
        "result": "refused",
        "code": "session_roles",
        "message": (
            f"this conversation owns {len(names)} session "
            f"{'definition' if len(names) == 1 else 'definitions'} ({listed}), and a "
            "mesh move does not carry "
            f"{'it' if len(names) == 1 else 'them'} in this version. Either stay on this "
            "device, "
            "or re-run with --drop-session-roles: the definitions will then be stashed "
            f"at {stash} on this device, and the receipt names that path."
        ),
        "session_id": session_id,
    }


# ---------------------------------------------------------------------------
# The working-set consent gate (docs/design/move-working-set.md §3, §4 P1/P3, §11)
# ---------------------------------------------------------------------------


def _consent_frame(working_set: Mapping[str, Any] | None) -> dict[str, Any]:
    """The wire form of the user's consent:
    ``{surface, version, confirm, without, decisions}``.

    ONE SPELLING for every hop (request → relay → invite → prepare → queue record →
    resume invite), so a hop that forwards it cannot drop a field the gate reads.
    ``confirm`` is a scope digest or ``None``; ``without`` is the explicit "leave the
    working set behind" consent (``--without-working-set``). ``surface`` is the
    consenting surface's token from :data:`CONSENT_SURFACES` (anything else becomes
    ``""``): CLAIMED by the requester and forwarded as given, never verified, so it
    attributes the audit row and proves nothing about who consented. ``decisions`` maps
    a folder to ``take`` or ``leave`` (``workset.DECISIONS``) and only ever settles an
    ``unclear`` row. A hop too old to know it drops it, and the owner then asks again.
    """
    from local_operator.network.workset import WORKSET_TRANSFER_VERSION

    raw = working_set if isinstance(working_set, Mapping) else {}
    confirm = str(raw.get("confirm") or "").strip()
    surface = str(raw.get("surface") or "")
    return {
        # WHO CONSENTED, for the owner's audit row only (``AUDIT_WORKSET_CONSENT``).
        # Additive: an older hop drops it and the audit row says "unattributed"; the
        # gate never reads it.
        "surface": surface if surface in CONSENT_SURFACES else "",
        # THIS BUILD'S working-set protocol, re-stamped at every hop on purpose: the
        # prepare frame a DESTINATION sends therefore says what the destination
        # speaks, which is the one fact the owner's carry decision needs
        # (``_peer_workset_version``). PR A sent ``1`` here.
        "version": WORKSET_TRANSFER_VERSION,
        "confirm": confirm or None,
        "without": bool(raw.get("without") or False),
        "decisions": _decisions(raw.get("decisions")),
    }


def _decisions(raw: Any) -> dict[str, str]:
    """The well-formed ``take``/``leave`` answers in ``raw``; peer input, so bounded."""
    from local_operator.network.workset import DECISIONS

    if not isinstance(raw, Mapping):
        return {}
    return {
        str(path): str(answer)
        for path, answer in list(raw.items())[:256]
        if isinstance(path, str) and 0 < len(path) <= 1024 and answer in DECISIONS
    }


def _peer_workset_version(raw: Any) -> int:
    """The working-set protocol version a PEER's frame states (``0`` when absent).

    Read from the RAW frame, before ``_consent_frame`` re-stamps it with this build's
    own number. ``>= workset.WORKSET_TRANSFER_MIN_VERSION`` means the peer can receive the
    files (PR B); anything lower keeps PR A's "confirmed, files stay" behaviour.
    """
    if not isinstance(raw, Mapping):
        return 0
    try:
        return int(raw.get("version") or 0)
    except (TypeError, ValueError):
        return 0


def _workset_manifest(
    server: "RelayServer",
    session_id: str,
    *,
    to_device: str,
    to_name: str = "",
    carries: bool = False,
    decisions: Mapping[str, str] | None = None,
    preview: bool = False,
) -> Any:
    """The owner's manifest for ``session_id`` → ``to_device``.

    FAIL CLOSED (manager ruling, 2026-11-18, reversing a fail-open first cut): a
    manifest that cannot be computed is exactly the silent-loss case the gate exists
    to stop, so any failure — a ``git status`` that errors, a repository git cannot
    list, a bug here — becomes :class:`workset.WorksetUnknown`, which the gate turns
    into a ``working_set_unknown`` refusal naming the step. Logged at WARNING with the
    exception; the explicit escape is ``--without-working-set``.
    """
    from dataclasses import replace

    from local_operator.network import workset, workset_move

    try:
        rejected: list[str] = []
        cwd = _source_session_cwd(server, session_id, rejected=rejected)
        manifest = workset.compute_manifest(
            Path(server.root),
            session_id,
            to_device=to_device,
            to_name=to_name or server._member_name(to_device),  # noqa: SLF001
            home=workset_move.home_of(server),
            cap=workset.cap_bytes(Path(server.root)),
            cwd_hint=cwd,
            cwd_rejected=tuple(rejected),
            from_device=server.identity.device_id,
            from_name=str(server._own_label()),  # noqa: SLF001
            decisions=decisions,
            preview=preview,
        )
        # A CWD GAP WITH NOTHING PLANNED CARRIES NOTHING (``Manifest.cwd_gap``): the
        # mentioned worktrees are never planned, so the honest plan is "they stay
        # here" whatever the destination could take. Saying so is also what makes
        # ``--yes`` refuse it (#4380's ``carry_unavailable``) instead of consenting
        # to a carrying plan that would send nothing.
        stays = (manifest.empty and manifest.needs_answer) or (
            not manifest.planned and manifest.cwd_rejected
        )
        return replace(manifest, carries_files=bool(carries) and not stays)
    except workset.WorksetUnknown:
        logger.warning(
            "mobility: the working-set manifest for %s could not be read",
            session_id,
            exc_info=True,
        )
        raise
    except Exception as exc:  # noqa: BLE001 — re-raised as the one fail-closed type
        logger.warning(
            "mobility: the working-set manifest for %s failed", session_id, exc_info=True
        )
        raise workset.WorksetUnknown("manifest", "", type(exc).__name__) from exc


def _workset_block(
    server: "RelayServer",
    session_id: str,
    *,
    to_device: str,
    to_name: str = "",
    carries: bool = False,
    decisions: Mapping[str, str] | None = None,
    local: bool = False,
) -> dict[str, Any]:
    """The manifest as a wire block for a preflight or a refusal: the §3.4 block, or
    the ``state: "unknown"`` block when it cannot be read (never an empty "all clear").

    ``local`` is True only for a preview shown on THIS device. It adds what a folder the
    session merely mentions holds; a preview for another device says only that some
    mentioned folder has unsaved work, never which or how much."""
    from local_operator.network import workset

    try:
        manifest = _workset_manifest(
            server,
            session_id,
            to_device=to_device,
            to_name=to_name,
            carries=carries,
            decisions=decisions,
            preview=True,
        )
    except workset.WorksetUnknown as failure:
        unknown = _workset_unknown_block(server, failure, to_device=to_device, to_name=to_name)
        return unknown
    block: dict[str, Any] = manifest.to_dict()
    details = manifest.local_details()
    if local:
        block.update(details)
    elif details:
        block["mentioned_unsaved"] = True
    return block


def _workset_keep_gate(
    server: "RelayServer",
    session_id: str,
    *,
    to_device: str,
    consent: Mapping[str, Any] | None,
    to_name: str = "",
    consent_present: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """``(refusal, block)`` for a ``--keep`` copy: what the fork arrives without.

    A keep copy retires nothing and the source keeps every worktree, so an ordinary
    working set is not gated (manager ruling, 2026-11-18) — but the copy on the
    destination is a fork WITHOUT the work, and the receipt must say so plainly
    rather than let a silent fork look complete: ``consent: "not_applicable_keep"``,
    ``transferred: false``, each worktree ``left_behind``. ``(None, None)`` when the
    session has no working set.

    REJECTED CWD RECORDS ARE ALSO GATED: their metadata-only rows say the files
    stay without ever reading the rejected folder. Copying must not bypass that
    files-stay choice just because the source keeps running.

    THE CWD GAP IS GATED LIKE A MOVE (review #4403, R1-M1/U8/Q-1; coordinator ruling
    1). With no record of where the session worked, its mentioned folders may be the
    very work the user means to continue on the destination, and a fork that arrives
    without them is the "move, then find the work missing" outcome the gate exists to
    prevent. The keep dry run already said ``confirmation_required: true``, so the
    real command must ask too: the gap goes through :func:`_workset_gate_full` with
    the same consent (``--confirm-working-set``/``--without-working-set``, and
    ``--yes``'s #4380 rules on the CLI), and its block — ``cwd_known: false`` plus
    ``mentioned`` — rides the answer so the receipt names the folders.
    """
    from local_operator.network import workset

    try:
        manifest = _workset_manifest(server, session_id, to_device=to_device, to_name=to_name)
    except workset.WorksetUnknown as failure:
        block = _workset_unknown_block(server, failure, to_device=to_device, to_name=to_name)
        block["transferred"] = False
        block["consent"] = "not_applicable_keep"
        return None, block
    if manifest.cwd_gap or manifest.cwd_rejected or (manifest.empty and manifest.needs_answer):
        refusal, arrival, _manifest = _workset_gate_full(
            server,
            session_id,
            to_device=to_device,
            consent=consent,
            to_name=to_name,
            consent_present=consent_present,
            transfer=False,
        )
        if arrival is not None:
            # Additive: tells the receipt this block describes a COPY (the fork lacks
            # the folders) rather than a move (``workset_text.receipt_lines``).
            arrival["mode"] = "keep"
        return refusal, arrival
    if manifest.empty:
        return None, None
    block = workset.arrival_block(manifest)
    block["consent"] = "not_applicable_keep"
    return None, block


def _workset_unknown_block(
    server: "RelayServer", failure: Any, *, to_device: str, to_name: str = ""
) -> dict[str, Any]:
    """The ``working_set`` block of a ``working_set_unknown`` refusal: no manifest, the
    failing step and repository (home-relative) — never the exception text, which can
    carry paths outside home or git's own stderr."""
    from local_operator.network import workset

    return {
        "version": workset.WORKSET_VERSION,
        "state": "unknown",
        "destination": {
            "device_id": to_device,
            "name": to_name or server._member_name(to_device),  # noqa: SLF001
        },
        "source": {
            "device_id": server.identity.device_id,
            "name": str(server._own_label()),  # noqa: SLF001
        },
        "failure": {
            "step": str(getattr(failure, "step", "") or "manifest"),
            # The CLASS of git's error (``workset.GIT_FAILURE_CAUSES``), never its
            # text (review U6 within security S3's "codes only" rule).
            "cause": str(getattr(failure, "cause", "") or "git_error"),
            "repo": (
                workset.home_relative(failure.repo, Path.home())
                if getattr(failure, "repo", "")
                else ""
            ),
        },
    }


def _workset_refusal(
    session_id: str, code: str, block: dict[str, Any], *, to_label: str
) -> dict[str, Any]:
    """One gate refusal in the in-ack shape ``LinkTransport.ask`` turns into ``Moved``.

    The sentence is the relay's English fallback (every relay sentence is); surfaces
    render their own localized text from ``code`` + the ``working_set`` numbers.
    """
    totals = block.get("totals") or {}
    # QA Q5: the PLANNED count (``totals.worktrees``, what the summary shows), not every
    # row — a left-behind row is listed but is not one the move has to carry.
    count = (
        int(totals.get("worktrees") or 0)
        if "worktrees" in totals
        else sum(1 for row in block.get("worktrees") or [] if row.get("state") == "planned")
    )
    commits = int(totals.get("unpushed_commits") or 0)
    dirty = int(totals.get("dirty_files") or 0)
    # THE CWD GAP HAS ITS OWN SENTENCE (UX #4403, U3 / QA Q-3). Nothing is planned, so
    # the count sentence below read "worked in 0 git worktrees (0 unpushed commits, 0
    # uncommitted files) … Review them": a contradiction an agent reading this
    # English fallback cannot act on. The truth is that the cwd is unknown and the
    # mentioned folders would stay.
    cwd_gap = block.get("cwd_known") is False and bool(block.get("mentioned")) and not count
    messages = {
        "working_set_unconfirmed": (
            (
                "this conversation's working folder is not recorded, so lop cannot tell "
                "whether the git folders it mentions on this device hold its work; nothing "
                f"was moved to {to_label}. Review them with `lop sessions move <id> --to "
                "<device> --dry-run`, then leave them here with --confirm-working-set "
                "<scope_digest> or --without-working-set."
            )
            if cwd_gap
            else (
                f"this conversation worked in {count} git "
                f"{'worktree' if count == 1 else 'worktrees'} on this device "
                f"({commits} unpushed {'commit' if commits == 1 else 'commits'}, "
                f"{dirty} uncommitted {'file' if dirty == 1 else 'files'}) that the move has "
                f"to account for before it goes to {to_label}. Nothing was moved. Review them "
                "with `lop sessions move <id> --to <device> --dry-run`, then confirm with "
                "--confirm-working-set <scope_digest> or leave them here with "
                "--without-working-set (an older lop that cannot do either must be updated)."
            )
        ),
        "working_set_unclear": (
            "this conversation ran commands in folders that hold unsaved work, and lop "
            "cannot tell whether they are its own: "
            + ", ".join(
                str(row.get("path") or "")
                for row in block.get("worktrees") or []
                if row.get("state") == "unclear"
            )
            + f". Nothing was moved to {to_label}. The user decides about each one: "
            "--take-folder <path> sends it, --leave-folder <path> leaves it here"
        ),
        "working_set_changed": (
            "the working files changed since they were confirmed (a worktree, a withheld "
            f"file or the destination differs), so nothing was moved to {to_label}; review "
            "the fresh list and confirm again"
        ),
        "working_set_unknown": (
            "this device could not read the git state of the working files this "
            # No internal ``step`` here (review U6): the repository and git's
            # reason class are what a person can act on; the step stays in the block.
            f"conversation uses (repository: "
            f"{(block.get('failure') or {}).get('repo') or 'unknown'}), so it "
            f"cannot say what a move to {to_label} would leave behind and nothing was "
            "moved. Fix that repository, or re-run with --without-working-set to move "
            "the conversation and leave every working file on this device."
        ),
        "working_set_over_cap": (
            f"the working files are larger than this device sends in one move "
            f"({int(totals.get('bytes') or 0)} bytes, cap "
            f"{int(totals.get('cap_bytes') or 0)}), so nothing was moved"
        ),
    }
    return {
        "result": "refused",
        "code": code,
        "message": messages.get(code, "the working files were not confirmed, so nothing moved"),
        "session_id": session_id,
        "working_set": block,
    }


def _workset_gate(
    server: "RelayServer",
    session_id: str,
    *,
    to_device: str,
    consent: Mapping[str, Any] | None,
    to_name: str = "",
    consent_present: bool = True,
    transfer: bool = False,
    stays_reason: str = "kept_as_confirmed",
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """``(refusal, arrival_block)`` for a ``move`` of ``session_id`` to ``to_device``.

    The two-value form every caller that does not stage the transfer uses; see
    :func:`_workset_gate_full` for the contract.
    """
    refusal, arrival, _manifest = _workset_gate_full(
        server,
        session_id,
        to_device=to_device,
        consent=consent,
        to_name=to_name,
        consent_present=consent_present,
        transfer=transfer,
        stays_reason=stays_reason,
    )
    return refusal, arrival


def _workset_gate_full(
    server: "RelayServer",
    session_id: str,
    *,
    to_device: str,
    consent: Mapping[str, Any] | None,
    to_name: str = "",
    consent_present: bool = True,
    transfer: bool = False,
    stays_reason: str = "kept_as_confirmed",
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, Any]:
    """``(refusal, arrival_block, manifest_to_transfer)`` for a move to ``to_device``.

    THE SERVER-SIDE CONSENT CHECK (design §4 P1/P3). Runs on the OWNER, which is the
    only device that can read the worktrees, with ``to_device`` the AUTHENTICATED
    destination id (the prepare link's peer, or the id an offload resolved) — the
    digest covers it, so consent shown for one device can never authorise another
    (security lead, 2026-11-18). ``(None, None, None)`` → an empty working set: the
    move proceeds exactly as before and its receipt carries no ``working_set`` key.

    PR A HAS NO TRANSFER, and the arrival block says so (``transferred: false``,
    each planned worktree ``left_behind``/``not_transferred``). SEAM FOR THE TRANSFER
    HALF: where ``manifest.carries_files`` is true it stages the planned worktrees
    after P3 and binds their artifact digests to the lease epoch
    (``workset._artifact_binding``); the over-cap refusal below is live only then,
    because a cap on bytes that are not sent would refuse moves for nothing.

    ``consent_present=False`` is a prepare frame with NO ``working_set`` key at all: the
    destination asking to pull predates the gate and drops the user's answer on the
    way (review R3, round 1). Every requester of this build sends the key on every
    prepare (``_destination_move``), so its absence is not "unconfirmed" — asking the
    user to confirm again could never succeed — but ``working_set_unsupported``
    naming the device that must be updated. A session with no working files still
    moves, so a chat-only move to an older peer keeps working during a rollout.
    THE CARRY DECISION (PR B). ``transfer`` says the destination speaks the transfer
    protocol (its prepare's consent ``version`` >= ``WORKSET_TRANSFER_MIN_VERSION``). The
    manifest is then computed with ``carries_files: true``, which is a scope-digest
    input (``workset._artifact_binding``). The consent decides, never the build:

    * consent == the carrying digest → the files are sent (third return = the
      manifest the caller snapshots and stages);
    * consent == the NON-carrying digest (the user saw "they stay on this device",
      e.g. a preflight answered by an older owner path) → the move proceeds WITHOUT
      sending them, exactly as the user agreed; consent to keep files here never
      authorises sending them (operator, 2026-11-18);
    * ``transfer`` false but consent == the carrying digest (the user saw "they will be
      sent", then the grant was revoked or the destination is older) → refused
      ``working_set_changed``: "sent" has to be true before the conversation goes.

    The over-cap refusal is live only when the files are actually sent: a cap on bytes
    that stay here would refuse moves for nothing.
    """
    from dataclasses import replace

    from local_operator.network import workset

    given = _consent_frame(consent)
    try:
        manifest = _workset_manifest(
            server,
            session_id,
            to_device=to_device,
            to_name=to_name,
            carries=transfer,
            decisions=given["decisions"],
        )
    except workset.WorksetUnknown as failure:
        unknown = _workset_unknown_block(server, failure, to_device=to_device, to_name=to_name)
        if not consent_present:
            return _workset_outdated_peer(session_id, unknown, to_device=to_device), None, None
        if given["without"]:
            # The explicit escape: the user said "leave whatever is there behind".
            unknown["consent"] = "without"
            unknown["transferred"] = False
            return None, unknown, None
        label = str(unknown["destination"]["name"] or to_device)
        refusal = _workset_refusal(session_id, "working_set_unknown", unknown, to_label=label)
        return refusal, None, None
    # An empty manifest passes ungated, EXCEPT a cwd gap (``Manifest.cwd_gap``): with no
    # record of where the session worked, its mentioned worktrees may be the work a
    # move would strand (coordinator retest, v0.111.4), so consent is required even
    # though nothing is planned. Riding the ordinary refusal is what puts it behind
    # every existing surface's confirmation, ``--yes``'s #4380 rules included.
    if not manifest.needs_answer:
        return None, None, None
    block = manifest.to_dict()
    label = manifest.to_name or to_device
    if not consent_present:
        return _workset_outdated_peer(session_id, block, to_device=to_device), None, None
    if given["without"]:
        arrival = workset.arrival_block(
            replace(manifest, carries_files=False), reason="kept_as_confirmed"
        )
        arrival["consent"] = "without"
        return None, arrival, None
    if manifest.unclear:
        # BEFORE THE DIGEST: a digest says the list was read, not what to do with a
        # folder nobody has decided about.
        refusal = _workset_refusal(session_id, "working_set_unclear", block, to_label=label)
        return refusal, None, None
    if not given["confirm"]:
        refusal = _workset_refusal(session_id, "working_set_unconfirmed", block, to_label=label)
        return refusal, None, None
    if given["confirm"] != block["scope_digest"]:
        other = replace(manifest, carries_files=not manifest.carries_files)
        if given["confirm"] != workset.scope_digest(other):
            refusal = _workset_refusal(session_id, "working_set_changed", block, to_label=label)
            return refusal, None, None
        if not manifest.carries_files and stays_reason != "kept_as_confirmed":
            # The preview said these files would be sent, and the destination has now said
            # why it cannot take them. Sending less than was promised strands work, so ask
            # again. The default reason is an offload's own first look, before it has asked.
            refusal = _workset_refusal(session_id, "working_set_changed", block, to_label=label)
            return refusal, None, None
        # Same scope, the other carry answer: honour the narrower one (see above).
        manifest = replace(manifest, carries_files=False)
        block = manifest.to_dict()
    if manifest.carries_files and manifest.over_cap:
        refusal = _workset_refusal(session_id, "working_set_over_cap", block, to_label=label)
        return refusal, None, None
    if manifest.carries_files:
        # The files travel: the destination rewrites each row from what it restored
        # (``workset_move.arrival_receipt``); until then nothing has arrived.
        arrival = dict(block)
        arrival["consent"] = "confirmed"
        arrival["transferred"] = False
        arrival["state"] = "transferring"
        return None, arrival, manifest
    arrival = workset.arrival_block(manifest, reason=stays_reason)
    arrival["consent"] = "confirmed"
    return None, arrival, None


def _workset_outdated_peer(
    session_id: str, block: dict[str, Any], *, to_device: str
) -> dict[str, Any]:
    """The ``working_set_unsupported`` refusal for a DESTINATION too old to forward
    the user's consent (review R3): the block names that device under
    ``update_device`` so every surface says which machine to update."""
    destination = block.get("destination") if isinstance(block.get("destination"), dict) else {}
    name = str((destination or {}).get("name") or to_device)
    block = dict(block)
    block["state"] = "unsupported"
    block["update_device"] = {"device_id": to_device, "name": name, "role": "destination"}
    return {
        "result": "refused",
        "code": "working_set_unsupported",
        "message": (
            f"{name} runs an older lop that cannot pass on your answer about this "
            "conversation's working files, so nothing was moved; update lop on "
            f"{name} and try again"
        ),
        "session_id": session_id,
        "working_set": block,
    }


def _source_workset_preflight(
    server: "RelayServer", link: "PeerLink", frame: dict[str, Any]
) -> dict[str, Any]:
    """``net_session_move {phase: "workset_preflight"}``: the manifest, READ-ONLY.

    The recall's preflight (design §3.1, §10): the requester is the destination, so
    the manifest is computed for the LINK's authenticated device id — never for a
    ``to_device`` the frame names. Nothing is retired, journaled or written; it rides
    the ``net_session_move`` op, so the relay's ``move`` capability check already
    admitted the caller (design §8.2 (a)). An owner older than this phase answers
    ``unknown move phase``, which the requester reports as ``working_set_unsupported``.
    """
    from local_operator.network import workset

    session_id = str(frame["session_id"])
    if not _owned_here(server, session_id):
        return {
            "result": "refused",
            "code": "not_owner",
            "message": f"this device does not hold {session_id} any more",
            "session_id": session_id,
        }
    # The ASKER is the destination of a recall; it states its working-set protocol on
    # the frame, so the manifest says whether the files would travel to it. An older
    # asker sends no version and is shown "they stay" (PR A), which is what happens.
    block = _workset_block(
        server,
        session_id,
        to_device=link.device_id,
        carries=_peer_workset_version(frame.get("working_set"))
        >= workset.WORKSET_TRANSFER_MIN_VERSION,
        decisions=_consent_frame(frame.get("working_set"))["decisions"],
    )
    _note_team_bridge_use(server, session_id, block)
    _audit(
        server,
        AUDIT_WORKSET_PREFLIGHT,
        session_id,
        link.device_id,
        **workset.manifest_summary(block),
    )
    return {"result": "preflight", "session_id": session_id, "working_set": block}


def _note_team_bridge_use(server: "RelayServer", session_id: str, block: dict[str, Any]) -> None:
    """Mark a block whose session evidently uses Team Bridge (``team_bridge_used``).

    Computed by the OWNER (it holds the transcript and the bridge store); the
    destination's probe reads it to decide whether its own enrolment is worth a
    warning. Additive and absent when false, so an older reader sees no change.
    """
    from local_operator.network import workset_probe

    if block.get("worktrees") and workset_probe.session_uses_team_bridge(
        Path(server.root), session_id
    ):
        block["team_bridge_used"] = True


def _destination_workset_probe(
    server: "RelayServer", link: "PeerLink", frame: dict[str, Any]
) -> dict[str, Any]:
    """``net_session_move {phase: "workset_probe"}``, served by the DESTINATION.

    The owner asks, before the user confirms, whether THIS device can fetch and push
    each worktree's remote with its own credentials and which toolchains it lacks
    (``workset_probe`` module docstring: URL allowlist, no remote writes, no prompts).
    Read-only and journal-free, so it runs before the reconcile like
    ``workset_preflight``. An older destination answers ``unknown move phase``, which
    the asker turns into ``clone_check: "unknown_destination"`` — never a failure.
    """
    from local_operator.network import workset_probe

    session_id = str(frame.get("session_id") or "")
    # ADMISSION BEYOND ``move`` (security S1, round 1). The authorizer's carve-out
    # lets any ``move`` member reach this phase for an id this device does not own,
    # which made it a git-transport SSRF and credential oracle. Three bounds:
    #
    # 1. OWNER BINDING, AS FAR AS THIS DEVICE CAN KNOW IT WITHOUT DIALLING. The
    #    asker must be the session's owner. A session this device itself holds
    #    cannot be the asker's to move here, so that is refused outright. For any
    #    other id the authoritative owner lives in the federated listing, which is a
    #    fan-out that refreshes membership and dials every peer — the asker
    #    included, while it waits on this answer — so it is NOT read per probe.
    #    What admits the rest is the ``move`` capability plus the bounds below.
    # 2. A RATE LIMIT per asking device (``workset_probe.PROBE_RATE_LIMIT``).
    # 3. AN AUDIT ROW per probe (hosts and result codes only), and the probe's own
    #    host policy and fixed answer codes (``workset_probe`` S1 notes), so what a
    #    peer can learn is "public host X answered class Y", recorded here.
    if session_id and _owned_here(server, session_id):
        return {
            "result": "refused",
            "code": "not_owner",
            "message": "this device holds that conversation; only its owner may ask",
        }
    if workset_probe.rate_limited(link.device_id):
        _audit(
            server,
            AUDIT_WORKSET_PROBE,
            session_id,
            link.device_id,
            refused="rate_limited",
            outcome="rate_limited",
        )
        return {"result": "refused", "code": "rate_limited", "message": "too many probes"}
    try:
        answer = workset_probe.run_probe(Path(server.root), frame)
    except Exception:  # noqa: BLE001 — a probe bug reads as "could not check"
        logger.warning("mobility: the working-set probe failed", exc_info=True)
        _audit(
            server,
            AUDIT_WORKSET_PROBE,
            session_id,
            link.device_id,
            refused="probe_error",
            outcome="error",
        )
        return {"result": "refused", "code": "refused", "message": "probe failed"}
    # IMPORT AUTHORITY, STATED BEFORE CONSENT (security-lead ruling, #4245): whether
    # THIS device's row for the authenticated asker carries ``workset_import``. The
    # asker's manifest then says the files will NOT be imported when it is absent.
    from local_operator.network import workset_move

    answer["import_granted"] = workset_move.import_granted(
        server.root, link.device_id, network_id=str(getattr(link, "network_id", "") or "")
    )
    _audit(
        server,
        AUDIT_WORKSET_PROBE,
        session_id,
        link.device_id,
        **workset_probe.audit_summary(frame, answer),
    )
    return {"result": "probed", **answer}


def _probe_destination(
    server: "RelayServer",
    block: dict[str, Any],
    session_id: str,
    *,
    target_device: str,
    target_name: str,
    here: bool,
    asked: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fold the destination's reachability/prerequisite answer into ``block``.

    ``asked`` (QA Q7, #4245): a dict shared by the calls of ONE preflight. The first
    call stores the destination's answer (or its absence) there and a recompute of the
    same manifest reuses it, so the destination is asked once per preflight — a
    refused or rate-limited answer used to be asked again, and audited twice.

    ``here`` is the recall: THIS device is the destination, so it probes itself.
    Otherwise the peer is asked over its link. Any failure to get an answer (an older
    peer's ``unknown move phase``, an unreachable link, a timeout) reads as
    ``unknown_destination`` on every row — a preflight never fails because the
    destination could not be asked. Blocks with no worktree, or an ``unknown`` /
    ``unsupported`` manifest, are returned untouched.
    """
    from local_operator.network import workset_probe

    if not block.get("worktrees") or block.get("state") in ("unknown", "unsupported"):
        return block
    frame = workset_probe.probe_request(
        block, session_id=session_id, team_bridge=bool(block.get("team_bridge_used"))
    )
    network_id = ""
    if asked is not None and "answer" in asked:
        answer = asked["answer"]
        network_id = str(asked.get("network_id") or "")
    elif here:
        answer: dict[str, Any] | None = workset_probe.run_probe(Path(server.root), frame)
        # THE RECALL IS ITS OWN IMPORT AUTHORITY (``workset_move.IMPORT_CAPABILITY``):
        # the operator confirming this manifest is at the device the files land on.
        answer["import_granted"] = True
    else:
        try:
            link = _link_for_move(server, target_device, target_name)
            network_id = str(getattr(link, "network_id", "") or "")
            answer = LinkTransport(server, link, session_id).ask(
                frame, timeout=workset_probe.ASK_TIMEOUT_S
            )
        except Moved as refusal:
            logger.info(
                "mobility: %s did not answer the working-set probe: %s",
                target_name or target_device,
                refusal.message,
            )
            answer = None
        except Exception:  # noqa: BLE001 — "could not check" is the honest answer
            logger.info("mobility: the working-set probe ask failed", exc_info=True)
            answer = None
        if answer is not None and answer.get("result") != "probed":
            answer = None
    if asked is not None and "answer" not in asked:
        asked["answer"] = dict(answer) if isinstance(answer, dict) else None
        asked["network_id"] = network_id
    if isinstance(answer, dict):
        # ``apply_probe`` reads the answer; a fresh copy keeps the cached one intact.
        answer = dict(answer)
    # The remedy names the DESTINATION (``share github --with <it>``): the peer on an
    # offload, this device on a recall. Built here, never taken from the answer (S3),
    # and by DEVICE ID, never the peer-chosen name (S10: a name is shell input).
    own = str(server.identity.device_id)
    destination = own if here else target_device
    block = workset_probe.apply_probe(block, answer, device_id=destination)
    probe = block.get("destination_probe")
    if (
        not here
        and isinstance(probe, dict)
        and probe.get("state") == "answered"
        # Only a destination that CAN receive files is told it has not been allowed
        # to; an older one's "files stay" is already its protocol version's answer.
        and int(probe.get("working_set_version") or 0) >= _workset_min_version()
        and probe.get("import_granted") is not True
    ):
        # THE DESTINATION HAS NOT ALLOWED THIS DEVICE TO SEND IT FILES (security-lead
        # ruling, #4245): the user is told BEFORE consenting, with the one command
        # that changes it — run ON THE DESTINATION, naming this device by id. Built
        # here from ids this device knows, never from the answer.
        from local_operator.network import workset_move

        block["import"] = {
            "granted": False,
            "remedy": workset_move.import_remedy(network_id, own),
        }
    return block


def _workset_min_version() -> int:
    from local_operator.network import workset

    return int(workset.WORKSET_TRANSFER_MIN_VERSION)


def _ask_workset_preflight(
    transport: "LinkTransport",
    session_id: str,
    owner_device: str,
    owner_name: str,
    *,
    record: bool = True,
    decisions: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Ask a REMOTE owner for its manifest; the recall's preflight (design §10).

    ``record`` keeps the answer as the rows this device's operator read (S13); it is
    ``False`` for ``_recall``'s compatibility probe, whose answer nobody reads.

    An owner older than the phase answers ``unknown move phase`` as a bare error
    frame (``wire.refusal_frame`` drops the code), so that sentence is the only
    signal there is; it becomes ``working_set_unsupported`` with an ``unsupported``
    block naming the device, which the surfaces render as "<device> must be updated
    to carry working files".
    """
    from local_operator.network import workset

    try:
        answer = transport.ask(
            {
                "op": "net_session_move",
                "phase": "workset_preflight",
                "session_id": session_id,
                # This device's protocol, so the owner can say whether files travel.
                "working_set": {
                    "version": workset.WORKSET_TRANSFER_VERSION,
                    "decisions": dict(decisions or {}),
                },
            }
        )
    except Moved as refusal:
        if "unknown move phase" in str(refusal.message or ""):
            block = workset.Manifest(
                to_device=transport.server.identity.device_id,
                to_name=str(transport.server._own_label()),  # noqa: SLF001
                state="unsupported",
                # THE KEEPER IS NAMED AS ``source`` too (review U11, round 2): every
                # surface reads the device that keeps the files from ``source``
                # (``workset_text.source_label``), so a block naming only ``owner``
                # rendered the consent checkbox as "stay on ?".
                from_device=owner_device,
                from_name=owner_name,
            ).to_dict()
            block["owner"] = {"device_id": owner_device, "name": owner_name}
            raise Moved(
                "working_set_unsupported",
                f"{owner_name or owner_device} runs a lop that cannot tell which working "
                "files this conversation uses, so nothing was moved; update lop there, or "
                "re-run with --without-working-set to move the conversation and leave any "
                "working files on that device",
                working_set=block,
            ) from refusal
        raise
    raw = answer.get("working_set")
    # THE OWNER'S BLOCK IS PEER INPUT (security S11, round 3): scrubbed of every
    # probe-owned field and any recipe this build would not write BEFORE a surface
    # can render it — ``_probe_destination`` returns ``unknown``/``unsupported``
    # blocks untouched, so ``apply_probe``'s own strip is not enough on its own.
    from local_operator.network.workset_probe import scrub_peer_block

    block = scrub_peer_block(copy.deepcopy(raw)) if isinstance(raw, dict) else {}
    # S13 (#4245 security round 3): what the operator here is about to read is the
    # only evidence of what a recall may write into this home; keep it by digest.
    if record:
        _record_recall_scope(transport, session_id, block)
    return block


def _record_recall_scope(
    transport: "LinkTransport", session_id: str, block: Mapping[str, Any] | None
) -> None:
    """Keep an owner's block as the rows THIS device's operator read (S13).

    Called only where the block is the one rendered here: the ``--dry-run``
    preflight, and the owner's ``working_set_unconfirmed``/``working_set_changed``
    refusal a recall without (or with a stale) confirmation gets — which is what the
    operator copies the digest from on the no-dry-run path. Never from ``_recall``'s
    compatibility probe (#4245 round 4, M1): its answer is not shown to anyone, so
    recording it let the owner speak for the operator on the confirmed run itself.
    ``record_confirmable`` also recomputes the digest from the rows, so even a
    recorded block cannot widen what a digest names.
    """
    from local_operator.network import workset_move

    if not isinstance(block, Mapping):
        return
    try:
        workset_move.record_confirmable(
            Path(transport.server.root),
            session_id,
            block,
            self_device=str(transport.server.identity.device_id),
        )
    except AttributeError:
        # A transport without a relay behind it (a unit double) has no home to keep it.
        pass
    except (OSError, ValueError, workset_move.WorksetTransferRefused):
        # Fail closed later, not here: without the record the recall carries no files.
        logger.warning("mobility: could not record %s's preflight", session_id, exc_info=True)


def _workset_preflight_local(
    server: "RelayServer",
    session_id: str,
    *,
    to: str,
    decisions: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The ``--dry-run`` answer: ``{ok, dry_run, session_id, working_set}``, nothing moved.

    Offload (``--to <peer>``): this device owns the session, so the manifest is
    computed here for the peer's resolved device id. Recall (``--to local``): the
    remote owner computes it over the link, for THIS device's authenticated id.
    ``confirmation_required`` is the one boolean a surface branches on: an empty
    manifest moves exactly as before, a non-empty one needs the scope digest.
    """
    target_device = target_name = ""
    if to == "local":
        if _owned_here(server, session_id):
            raise Moved("already_local", f"{session_id} is already on this device")
        owner_device, owner_name = resolve_remote_owner(server, session_id)
        link = _link_for_move(server, owner_device, owner_name)
        if _peer_predates_worksets(link):
            raise _outdated_owner(owner_device, owner_name)
        transport = LinkTransport(server, link, session_id)
        try:
            block = _ask_workset_preflight(
                transport, session_id, owner_device, owner_name, decisions=decisions
            )
        except Moved as refusal:
            if refusal.code != "working_set_unsupported" or refusal.working_set is None:
                raise
            block = refusal.working_set
    else:
        if not _owned_here(server, session_id):
            raise Moved(
                "third_device",
                f"{session_id} does not live on this device, so it cannot be moved FROM here",
            )
        target_device, target_name = _resolve_typed_peer(server, to)
        # CARRY FIRST, THEN ASK: the destination's probe answer (below) states the
        # working-set protocol it speaks; one that cannot receive files gets the
        # manifest recomputed as "they stay here", so the dialog never promises a
        # transfer an older destination will not take. Should the destination change
        # between this preflight and the prepare, the gate's narrowing rule still
        # moves the session WITHOUT the files and the receipt says so — never the
        # reverse.
        block = _workset_block(
            server,
            session_id,
            to_device=target_device,
            to_name=target_name,
            carries=True,
            decisions=decisions,
            local=True,
        )
        _note_team_bridge_use(server, session_id, block)
    # DESTINATION REACHABILITY, BEFORE THE CONFIRMATION (live Mac -> node2 move,
    # 2026-11-18): the destination answers for its own credentials and toolchains;
    # the flags ride the block the user confirms. Not a digest input (see
    # ``workset_probe``), so a probe that flaps never refuses a confirmed move.
    unprobed = copy.deepcopy(block)
    asked: dict[str, Any] = {}
    block = _probe_destination(
        server,
        block,
        session_id,
        target_device=target_device,
        target_name=target_name,
        here=to == "local",
        asked=asked,
    )
    if to != "local" and block.get("carries_files"):
        from local_operator.network import workset as _ws_mod

        probe = block.get("destination_probe")
        spoken = (
            int((probe or {}).get("working_set_version") or 0) if isinstance(probe, dict) else 0
        )
        # No ``workset_import`` grant for this device on the destination: the files
        # cannot be imported there, so the manifest the user confirms says they stay
        # (the session-only move stays available, security-lead ruling #4245).
        granted = isinstance(probe, dict) and probe.get("import_granted") is True
        if spoken < _ws_mod.WORKSET_TRANSFER_MIN_VERSION or not granted:
            # RESTATED, NOT RE-READ: only the carry answer differs, and reading every
            # repository again doubled the slowest part of a preview.
            block = {**unprobed, "carries_files": False}
            block["scope_digest"] = _ws_mod.block_scope_digest(block, to_device=target_device)
            block = _probe_destination(
                server,
                block,
                session_id,
                target_device=target_device,
                target_name=target_name,
                here=False,
                asked=asked,
            )
    # ``unknown`` and ``unsupported`` need a decision too: only --without-working-set
    # proceeds past either, so the surface must show them rather than "nothing here".
    required = bool(block.get("worktrees")) or block.get("state") in ("unsupported", "unknown")
    # Unknown cwd with mentioned worktrees (``Manifest.cwd_gap``): nothing is planned,
    # but they may be the session's real work, so the user decides (retest, v0.111.4).
    required = required or bool(block.get("cwd_known") is False and block.get("mentioned"))
    # Folders the session's commands name that hold unsaved work (``Manifest.named_work``),
    # and stashes or side branches where they ran.
    required = required or bool(block.get("named_unsaved") or block.get("only_here"))
    preview: dict[str, Any] = {
        "ok": True,
        "dry_run": True,
        "session_id": session_id,
        "confirmation_required": required,
        "working_set": block,
    }
    if to != "local":
        # Additive: how many subagents travel, and every one that stays and why.
        from local_operator.network import tree_move

        subagents = tree_move.preview_block(server, session_id, to=target_name or to)
        if subagents is not None:
            preview[tree_move.PREVIEW_KEY] = subagents
    _record_promise(server, session_id, block, to_device=target_device or _device_id(server))
    return preview


def _device_id(server: "RelayServer") -> str:
    return str(server.identity.device_id)


def _record_promise(
    server: "RelayServer", session_id: str, block: Mapping[str, Any] | None, *, to_device: str
) -> None:
    """Keep what the list shown here said would be sent, so the transfer can be held to it
    (``workset_move.broken_promises``)."""
    from local_operator.network import workset_move

    if not isinstance(block, Mapping):
        return
    try:
        workset_move.record_promise(server.root, session_id, block, to_device=to_device)
    except (OSError, ValueError, workset_move.WorksetTransferRefused):
        logger.warning("mobility: could not record %s's preview", session_id, exc_info=True)


def _arrival_active(server: "RelayServer", session_id: str, *, resuming: bool) -> bool:
    """Whether a move of ``session_id`` is a move of an ACTIVE conversation.

    Active means any of: the move was QUEUED and is now resuming at its safe point
    (the user asked to move mid-work), or the conversation or any session in its
    subagent tree (``workset.session_tree``) wrote a transcript row within the last
    ``DEFAULT_KEEP_ALIVE_SECONDS`` (defined in ``session/runtime/types.py`` and
    re-exported by ``session/runtime/process.py``, 300 s). That
    window is the codebase's own "a person is involved with this runtime" bound —
    the post-viewer residency a runtime keeps before it drains — so a conversation
    inside it is one the user (or a running subagent) was just using. A finished
    ``--wait`` busy move lands inside it by construction (its turn just ended).

    Reads the LAST row's ``ts`` (the transcript's own row clock), never the file
    mtime: a copy, a touch or a sync rewrite moves an mtime without a turn. Never
    raises; anything unreadable is "not active", which keeps today's cold arrival.
    """
    if resuming:
        return True
    try:
        # From ``types``, never ``process``: the relay must not import a session
        # owner (test_relay_e2e::test_the_relay_never_becomes_a_session_owner).
        from local_operator.session.runtime.types import DEFAULT_KEEP_ALIVE_SECONDS

        root = Path(server.root)
        horizon = time.time() - float(DEFAULT_KEEP_ALIVE_SECONDS)
        from local_operator.network import tree_move

        # The tree seam, not the receipt walk alone (``tree_move.enumerate_members``).
        for member in tree_move.enumerate_members(root, session_id):
            if _last_row_ts(root / "sessions" / member / "transcript.jsonl") >= horizon:
                return True
    except Exception:  # noqa: BLE001 — unknown is "not active" (cold, as before)
        logger.debug("mobility: could not tell whether %s is active", session_id, exc_info=True)
    return False


def _last_row_ts(path: Path) -> float:
    """The ``ts`` of the last transcript row that has one (tail read, 64 KiB), else 0."""
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 65536))
            tail = handle.read()
    except OSError:
        return 0.0
    for raw in reversed(tail.splitlines()):
        try:
            row = json.loads(raw)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("ts"), int | float):
            return float(row["ts"])
    return 0.0


def _source_session_cwd(
    server: "RelayServer",
    session_id: str,
    *,
    durable_hints: bool = True,
    rejected: list[str] | None = None,
) -> str:
    """The working directory this device's copy of ``session_id`` was last used in.

    WHY THIS EXISTS (the owner's report, clause 4): a session the TUI created and
    nothing else touched may carry no ``desktop.json`` at all, and its cwd then
    lives only where the DESTINATION cannot see it — in this device's wake index or
    in the discovery record of the runtime that has it open. A move whose copy
    carried neither arrived with no marker, so ``carry.rebuild_indexes`` resolved
    the cwd to the session DIRECTORY: a path that exists on every device and means
    nothing, which is how a moved conversation opened in an empty folder.

    THE ORDER IS THE AUTHORITY ORDER, and each step answers a different shape:

    1. the wake index (``wakes.store.read_entry``) — what this device's supervisor
       last read, kept in step by every arm and present for a scheduled session;
    2. ``carry.resolve_cwd`` — the session's own ``desktop.json`` marker, which
       travels in the copy set when it exists;
    3. the live runtime's discovery record (``find_runtime_record``) — the only
       record of an open session whose marker was never written;
    4. ``cwd.json`` (``session.creation.CWD_RECORD_NAME``) — written at birth and on
       each runtime start, so an IDLE exec/TUI session still answers;

    Every step passes the same S-2 ``usable`` rule.

    THE SESSION DIRECTORY IS NOT A CWD: ``resolve_cwd`` returns it as its last
    resort, so it is filtered out here rather than sent as a value the destination
    would write into a marker as though it meant something. Returns ``""`` when
    nothing usable is known, which is what makes the prepare answer carry no
    ``cwd`` key and the destination invent no marker.
    """
    from local_operator.network import workset_move as _wm

    return _session_cwd_at(
        Path(server.root),
        session_id,
        home=_wm.home_of(server),
        durable_hints=durable_hints,
        rejected=rejected,
    )


def _session_cwd_at(
    root: Path,
    session_id: str,
    *,
    home: Path | str | None = None,
    durable_hints: bool = True,
    rejected: list[str] | None = None,
) -> str:
    """:func:`_source_session_cwd` by config root, for a caller with no relay server
    object (``request_move``'s stale-relay check runs in the CLI process).

    ``home`` is the home the move resolves the working set under
    (``workset_move.home_of``); the durable hints (step 4) must be contained
    under it. Default: this user's home.

    ``durable_hints=False`` stops after the three LEGACY sources (security review
    #4403, S1). The value this returns is also what the prepare sends as the wire
    ``cwd`` — which the destination may adopt as its ``desktop.json`` marker and
    wake-index cwd (``carry.rewrite_host_cwd``) with only the legacy "keep a path
    that exists here" rule. ``cwd.json`` is a new source whose
    value may have arrived from another device, so they must never reach that path:
    the wire callers pass ``False``, and the destination gets ``cwd.json`` through
    the copy set instead, where its promote contains it (``carry.remap_cwd_record``).
    Discovery (the manifest's seeds) validates all four. ``rejected``, when
    supplied, collects reason CODES only after every candidate fails. It is a
    display-only consent signal, never an alternate cwd or discovery input; a
    valid later candidate suppresses earlier refusals. Wire callers return above
    disclosure and retain their historical authority unchanged.
    """
    session_dir = root / "sessions" / session_id
    home_text = str(home) if home is not None else str(Path.home())

    rejected_values: list[str] = []

    def usable(value: Any) -> str:
        """``value`` as an absolute path, or "" to fall through to the next source.

        ABSOLUTE OR NOTHING (security S-2, round 9). A ``.`` or ``~/proj`` recorded
        in the wake index is truthy, so it used to win and HIDE the absolute cwd the
        marker or runtime record held — and a relative path resolves against the
        RELAY's own cwd, not the session's, so it seeds the wrong tree. ``~`` is
        expanded here (this process runs as the session's user, on its device);
        anything still relative after that is not a cwd this device can read.
        """
        if not isinstance(value, str) or not value.strip():
            return ""
        try:
            expanded = os.path.expanduser(value.strip())
            if Path(expanded) == session_dir:
                return ""  # resolve_cwd's fallback is absence, not a recorded cwd
            rejected_values.append(value)
            if not os.path.isabs(expanded) or (durable_hints and not value.isprintable()):
                return ""
        except (OSError, ValueError):  # a path this host cannot even spell
            rejected_values.append(value)
            return ""
        return expanded

    from local_operator.network import carry as carry_mod

    # THE THREE LEGACY SOURCES, in order. Each is read independently (one that cannot
    # be read is skipped, never fatal) so discovery below can try the next when the
    # first is unusable.
    legacy: list[str] = []
    try:
        from local_operator.wakes import store as wake_store

        entry = wake_store.read_entry(root, session_id) or {}
        wake_cwd = entry.get("cwd")
        # A chat-only wake may use "." without recording a working directory.
        # Only this source owns the sentinel; relative cwd records still refuse.
        if wake_cwd != ".":
            legacy.append(usable(wake_cwd))
    except Exception:  # noqa: BLE001 — a cwd is never worth a failed move
        logger.debug("mobility: could not read %s's wake index cwd", session_id, exc_info=True)
    try:
        legacy.append(usable(carry_mod.resolve_cwd(session_dir)))
    except Exception:  # noqa: BLE001
        logger.debug("mobility: could not read %s's desktop marker", session_id, exc_info=True)
    try:
        from local_operator.mobile.attach_client import find_runtime_record

        record, _pid = find_runtime_record(root, session_id)
        legacy.append(usable(record.cwd) if record is not None else "")
    except Exception:  # noqa: BLE001
        logger.debug("mobility: could not read %s's runtime record", session_id, exc_info=True)
    legacy = [value for value in legacy if value]
    if not durable_hints:
        # THE WIRE RESOLVER IS UNCHANGED (security review #4403 r2, S4): the first
        # absolute legacy value, exactly what a destination's marker rule has always
        # received. Only discovery below validates and falls through.
        return legacy[0] if legacy else ""

    # DISCOVERY VALIDATES EACH LEGACY CANDIDATE (security review #4403 r2, S4). A
    # stale marker (a folder since removed, a path adopted from another device) used
    # to win just by being absolute, and so HID a valid ``cwd.json`` behind it: the
    # manifest then saw an unusable seed, kept the gap, and the session's real
    # worktree stayed mention-only. Each legacy value must now pass the same
    # ``carry.contained_cwd`` rule the durable hints do. The value returned keeps its
    # recorded spelling (not the realpath): the prepare sends it home-relative, which
    # a symlinked home spelling must not change.
    lexical_home = os.path.abspath(home_text)
    canonical_home: str | None = None

    def under_discovery_home(lexical: str) -> bool:
        nonlocal canonical_home
        if lexical == lexical_home or lexical.startswith(lexical_home.rstrip(os.sep) + os.sep):
            return True
        # A durable record may already be canonical even when HOME is a symlink.
        # Resolve only the trusted home here, never the candidate: lexical admission
        # still precedes the same containment check, and disclosure never probes a path.
        if canonical_home is None:
            try:
                canonical_home = os.path.realpath(home_text)
            except (OSError, ValueError):
                canonical_home = lexical_home
        return lexical == canonical_home or lexical.startswith(
            canonical_home.rstrip(os.sep) + os.sep
        )

    def discovery_cwd(value: str) -> str:
        if not value or not under_discovery_home(os.path.abspath(value)):
            return ""
        return carry_mod.contained_cwd(value, home=home_text, config_root=root)

    for value in legacy:
        if discovery_cwd(value):
            return value
    # THE DURABLE RECORD: idle exec/TUI sessions have no legacy source once their
    # runtime exits. Verify the sidecar and contain its cwd before discovery can run
    # git or read file facts there, just as for each legacy candidate above.
    try:
        from local_operator.session.creation import read_session_cwd

        # 4. ``cwd.json``, written at birth and on every runtime start/change, and
        # validated at arrival by both import doors (``carry.remap_cwd_record``).
        found = usable(read_session_cwd(session_dir))
        found = discovery_cwd(found)
        if found:
            return found
    except Exception:  # noqa: BLE001
        logger.debug("mobility: could not read %s's cwd record", session_id, exc_info=True)
    # Rejection is disclosure, NEVER cwd authority. Collect only a disposition,
    # with no recorded bytes: even a protected/malformed path can contain secrets.
    # A later valid candidate wins above, preserving discovery and wire authority.
    if rejected is not None and rejected_values:
        rejected.append("unsafe_path")
        for value in rejected_values:
            # Lexical only: do not resolve/stat a rejected target to explain it.
            # Symlink/ownership/protected-path refusals stay the generic safe code.
            if not value.isprintable() or not os.path.isabs(value):
                continue
            if not under_discovery_home(os.path.abspath(value.strip())):
                rejected[-1] = "outside_home"
                break
    # Exhausted validated sources means UNKNOWN, never a rejected legacy value.
    # Transcript rows (including inherited fork checkpoints) are content, not cwd
    # authority. Older sessions acquire a durable record when their runtime starts.
    return ""


def _handoff_in_progress_refusal(server: "RelayServer", session_id: str) -> dict[str, Any] | None:
    """The ``in_progress`` refusal for a session THIS device's journal holds mid-handoff.

    ONE answer for every route, because the state is this device's own durable fact:
    the destination's ``prepare`` asks it here (:func:`_source_prepare`), and the
    OWNER's own offload asks it before it dials (:func:`_offload`). The offload used
    to learn it only through the destination — invite, then the destination's
    ``status``/``prepare`` back to this device, then its ``refused`` report — four
    asks over one link, so a link that died on the way (a ``replaced`` eviction, a
    peer closing under load) turned this device's own, legible ``phase: prepared``
    into "that device is unreachable (no answer on its link)", blaming the peer for
    a state the asker was holding (CI main 43143140065, 2026-11-12). ``None`` means
    no handoff is in flight here after a reconcile, so the move may proceed.
    """
    from local_operator.session.placement import handoff_in_flight

    try:
        existing = handoff_in_flight(server.root, session_id)
    except Exception:  # noqa: BLE001 — an unreadable journal refuses elsewhere
        existing = None
    if existing and str(existing.get("phase") or "") in ("prepared", "handing-off"):
        # Reconcile a stale entry before refusing, then re-read: a journal entry
        # left by a crash is exactly what `--wait`'s retry must be able to clear.
        reconcile(server.root, server=server, only=session_id)
        try:
            existing = handoff_in_flight(server.root, session_id)
        except Exception:  # noqa: BLE001
            existing = None
        if existing:
            # A HALF-MOVED SESSION HAS TO BE LEGIBLE FROM THE REFUSAL ALONE. The entry
            # this device is holding may be a handoff that is genuinely under way, or
            # one whose destination died — and until it is settled, every route to
            # this conversation answers the same sentence. Measured on the two-device
            # rig 2026-09-26 (probe 9): the destination's relay was killed mid-copy,
            # A answered ``deadline_exceeded`` with "Nothing was deleted: this device
            # still holds the conversation", and SEVEN retries over ten minutes then
            # read "a handoff ... is already in progress on this device" with no way
            # to tell what was wrong or what to do; the same move landed the moment
            # A's relay restarted. The phase and the age are the two facts that make
            # the state legible (``prepared`` = no bytes were committed anywhere;
            # ``handing-off`` = monotone, the destination owns the outcome), so they
            # are NAMED here rather than left for the user to infer from a JSON
            # journal. The recovery the design's §6.5 table would apply to a stale
            # entry written by a DEAD relay is deliberately not applied here — this
            # entry's writer is alive — and that gap is recorded, not guessed at.
            phase = str(existing.get("phase") or "")
            age = _handoff_age(existing)
            # THE DEVICE, NOT "this device": on the destination's route the reader
            # is the DESTINATION, so "this device" named the wrong machine and its
            # remedy (restart the destination's relay) cleared nothing. Naming the
            # holder reads correctly on the owner's own offload route too. The
            # journal is device-local, so the holder for an entry here is always
            # this relay's own device.
            holder = str(server._own_label())  # noqa: SLF001
            # THE ESCAPE IS NAMED, because it is not derivable from the state. An
            # entry written by this device's LIVE relay is skipped by every reconcile
            # (the instance rule that stops a merely slow peer losing an in-flight
            # handoff), so no amount of retrying clears it and no other verb does
            # either: what clears it is making the writer instance stale, after which
            # the next attempt reconciles it at ``prepared`` and rolls it back
            # (measured 2026-09-26: seven retries over ten minutes read this sentence;
            # the same move landed the moment the source's relay restarted). Review
            # round 1's ruling is a user-facing abandon verb, and this clause is its
            # prerequisite: a person can act on the state they can read.
            return {
                "result": "refused",
                "code": "in_progress",
                "message": (
                    "a handoff of that conversation is already in progress on "
                    f"{holder} (phase: {phase or 'unknown'}, {age}), so nothing was "
                    f"changed. If the move does not finish on its own, restart the "
                    f"relay on {holder} (`lop network restart`), then try the move again."
                ),
                "session_id": session_id,
            }
    return None


def _source_prepare(
    server: "RelayServer", link: "PeerLink", frame: dict[str, Any]
) -> dict[str, Any]:
    """Quiesce, journal, and hand the destination a manifest. NO mutation yet.

    Every validation is before the first mutation, and the busy refusal leaves both
    devices untouched (§6.3 step 2/3) — which is what makes ``--wait`` a re-probe
    rather than a resumed half-move.

    A PREPARED ANSWER CARRIES ``cwd`` WHEN THIS DEVICE KNOWS ONE — the working
    directory the conversation was last used in, read by ``_source_session_cwd``
    (wake index, then the session's own marker, then a live runtime's record). It
    is ADDITIVE: an older peer ignores it, and the key is absent when nothing
    usable is known. The destination turns it into ``ready.json``'s ``source_cwd``
    and, at the promote, into the ``desktop.json`` a session with no marker of its
    own could never otherwise have.
    """
    from local_operator.network import move_team
    from local_operator.network import sync as sync_mod
    from local_operator.session.placement import (
        HANDOFF_PHASE_PREPARED,
        write_handoff_entry,
    )

    session_id = str(frame["session_id"])
    to_device = str(frame.get("to_device") or link.device_id)
    mode = str(frame.get("mode") or "move")
    keep = mode == "keep"
    if not _owned_here(server, session_id):
        return {
            "result": "refused",
            "code": "not_owner",
            "message": f"this device does not hold {session_id} any more",
            "session_id": session_id,
        }

    def team_offer() -> dict[str, Any] | None:
        return move_team.source_offer(
            server.root,
            Path(server.root) / "sessions" / session_id,
            supported=frame.get(move_team.KEY) == move_team.CAPABILITY,
        )

    def team_refusal(error: move_team.TeamIdentityRefused) -> dict[str, Any]:
        return {
            "result": "refused",
            "code": move_team.CODE,
            "message": str(error),
            "session_id": session_id,
        }

    try:
        expected_team = team_offer()
    except move_team.TeamIdentityRefused as error:
        return team_refusal(error)
    # THE SUBAGENT TREE (``tree_move``), read before ANY mutation: a session with
    # children moves as one transaction or not at all. The paths that cannot carry
    # children yet (``--keep``, a recall, an older destination) refuse HERE, so the
    # parent never leaves without its subagents. A childless session reads an empty
    # tree and takes every path exactly as before.
    from local_operator.network import tree_move

    try:
        tree = tree_move.read_tree(Path(server.root), session_id)
    except tree_move.TreeRefused as undecided:
        return {
            "result": "refused",
            "code": undecided.code,
            "message": undecided.sentence,
            "session_id": session_id,
        }
    tree_ids = tree.members
    tree_present = [
        child for child in tree_ids[1:] if (Path(server.root) / "sessions" / child).is_dir()
    ]
    tree_refusal = ""
    if tree_present:
        if keep:
            tree_refusal = tree_move.REASON_KEEP_UNSUPPORTED
        elif bool(frame.get(tree_move.RECALL_KEY) or False):
            tree_refusal = tree_move.REASON_RECALL_UNSUPPORTED
        elif tree_move.TREE_MOVE_CAPABILITY not in tuple(getattr(link, "capabilities", ()) or ()):
            tree_refusal = tree_move.REASON_DESTINATION_TOO_OLD
    if tree_refusal:
        device = (
            str(server._own_label())  # noqa: SLF001
            if tree_refusal != tree_move.REASON_DESTINATION_TOO_OLD
            else (server._member_name(link.device_id) or link.device_id)  # noqa: SLF001
        )
        return {
            "result": "refused",
            "code": tree_refusal,
            "message": tree_move.refusal_sentence(
                tree_refusal, count=len(tree_present), device=device
            ),
            "session_id": session_id,
        }
    tree_travelling: list[str] = []
    tree_left: list[dict[str, str]] = []
    if not keep:
        tree_left = [
            {"session_id": child, "reason": tree_move.REASON_UNPROVEN} for child in tree.unproven
        ]
    if not keep and len(tree_ids) > 1:
        tree_travelling, declined = tree_move.check_members(server, session_id, tree_ids)
        tree_left = declined + tree_left
        # The rest of the parent's own "would this lose anything" questions, per child,
        # and whether the answer fits one record: all BEFORE a runtime is retired.
        for child in tree_travelling:
            try:
                sync_mod.assert_complete(Path(server.root) / "sessions" / child)
                child_roles = _session_role_definitions(server.root, child)
            except sync_mod.SyncRefused as incomplete:
                return {
                    "result": "refused",
                    "code": incomplete.code,
                    "message": f"{child}: {incomplete.message}",
                    "session_id": session_id,
                }
            except _SessionRolesUnreadable as unreadable:
                return {
                    "result": "refused",
                    "code": "session_roles_unreadable",
                    "message": f"{child}: {unreadable}",
                    "session_id": session_id,
                }
            if child_roles and not bool(frame.get("drop_session_roles") or False):
                refused_roles = _session_roles_refusal(server, child, child_roles)
                return {**refused_roles, "session_id": session_id}
        too_big = tree_move.answer_refusal(
            len(tree_travelling),
            tree_move.source_rows(
                Path(server.root),
                session_id,
                "0" * 71,  # a plan id's length ("sha256:" + 64 hex)
                {child: {"plan_id": "0" * 71} for child in tree_travelling},
                tree_left,
                tree,
            ),
        )
        if too_big:
            return {
                "result": "refused",
                "code": tree_move.REASON_TOO_LARGE,
                "message": too_big,
                "session_id": session_id,
            }
    # THE ROLE-DEFINITION GATE (LOH-9 S2). The copy set excludes ``roles/`` for
    # v1, so this is the one place that can stop a deleting move from losing
    # definitions no other device has. It runs for BOTH modes (a ``--keep`` copy
    # would arrive without them too) and after ownership, so a third device's
    # ask still answers ``not_owner``.
    drop_session_roles = bool(frame.get("drop_session_roles") or False)
    try:
        session_roles = _session_role_definitions(server.root, session_id)
    except _SessionRolesUnreadable as unreadable:
        return {
            "result": "refused",
            "code": "session_roles_unreadable",
            "message": (
                "this conversation's session roles could not be read, so this device "
                f"cannot tell whether moving it would lose them: {unreadable}. Nothing "
                "was moved. Make that directory readable, or re-run with "
                "--drop-session-roles to move the conversation and stash the tree under "
                "this device's dropped-session-roles directory."
            ),
            "session_id": session_id,
        }
    if session_roles and not drop_session_roles:
        return _session_roles_refusal(server, session_id, session_roles)
    # THE STASH PATH IS PART OF THE PROMISE. The commit runs on THIS device after
    # the copy verifies, so the path is computed here and carried to the
    # destination's receipt — deterministic, because one handoff per session is
    # in flight at a time (the journal refuses a second).
    roles_stash = (
        str(session_roles_stash_path(server.root, session_id))
        if (session_roles and drop_session_roles and not keep)
        else ""
    )
    refused = _handoff_in_progress_refusal(server, session_id)
    if refused is not None:
        return refused
    # A QUEUED MOVE IS A PENDING HANDOFF TOO (§5.4), so it is checked before
    # anything else can start a second copy. The SAME request is idempotently
    # accepted (a re-delivery, a ``--wait`` re-probe); a DIFFERENT one is refused
    # with the record's own state — two queued copies of one id is the same
    # double-writer class the journal check above refuses. ``--queue`` with
    # ``--keep`` is deliberately a no-op: a keep copy does not retire the source,
    # so there is no safe point to wait for and the copy proceeds as today.
    queue_requested = bool(frame.get("queue") or False)
    request_id = str(frame.get("request_id") or "")
    from local_operator.network import move_queue

    try:
        queued = move_queue.read_record(server.root, session_id)
    except Exception:  # noqa: BLE001 — the read's own contract: unreadable is absent
        queued = None
    if queued is not None and not move_queue.is_terminal(queued):
        same_request = bool(request_id) and request_id == str(queued.get("request_id") or "")
        # THE DRIVER'S OWN COMMIT (§5.4): the source relay that owns this queue
        # record re-enters the ordinary move machinery to start the copy, and it
        # is the ONLY prepare allowed past this guard while the record is live.
        # Two conditions fence it: the record's OWN request id (the transfer
        # key, so a fresh id cannot claim this door) and a phase at or past the
        # safe point — before ``paused`` the session still serves, and a copy
        # then would be the double-writer INV-1 forbids.
        phase_now = str(queued.get("phase") or "")
        resuming = bool(frame.get("resume_queued") or False) and phase_now in (
            move_queue.QUEUE_PHASE_PAUSED,
            move_queue.QUEUE_PHASE_COPYING,
        )
        if not (same_request and resuming):
            if same_request:
                # A re-delivery, a ``--wait`` re-probe: the SAME request is
                # idempotently answered with the record's current state.
                return {
                    "result": "queued",
                    "phase": phase_now or "queued",
                    "queue": move_queue.payload(queued),
                    "session_id": session_id,
                }
            return {
                "result": "refused",
                "code": "in_progress",
                "message": (
                    f"a move of {session_id} is already queued for the next safe point "
                    f"(phase: {phase_now or 'queued'}); cancel the queued move first "
                    "if you meant a different one"
                ),
                "session_id": session_id,
            }
    # WAS THE CONVERSATION ACTIVE? Read BEFORE the retire below quiets it, and only
    # for a real move (a keep copy forks; nothing is resumed). The destination uses
    # it to engage on arrival and hand the model one continuation note
    # (``_arrival_resume``) unless the user said ``--no-engage-on-arrival``.
    arrival_active = not keep and _arrival_active(
        server, session_id, resuming=bool(frame.get("resume_queued") or False)
    )
    # P1 — THE WORKING-SET CONSENT GATE, BEFORE THE RETIRE (design §4). Cheap (git
    # reads only), nothing mutated, so an unconfirmed move costs the user nothing: the
    # conversation keeps serving. ``to_device`` is the LINK's authenticated id — the
    # destination is the device asking to pull — so a digest confirmed for another
    # device answers ``working_set_changed``. A queued move's resume reaches here too,
    # with the consent its record stored, and is re-judged on the then-current tree.
    # ``--keep`` is not gated (it retires nothing and the source keeps every worktree)
    # EXCEPT for a cwd gap, which ``_workset_keep_gate`` asks about in the keep branch.
    workset_consent = _consent_frame(
        frame.get("working_set") if isinstance(frame.get("working_set"), dict) else None
    )
    # An ABSENT key is an older destination, not an unconfirmed move (review R3).
    consent_present = isinstance(frame.get("working_set"), dict)
    # Does THIS destination receive files? Its own stated protocol, read before the
    # consent frame above re-stamped it (``_peer_workset_version``).
    from local_operator.network import workset as _workset_mod

    # ...and whether it ACCEPTS them from this device: a destination without a
    # ``workset_import`` grant for us says ``import: false`` on its prepare, and the
    # files then stay here (the narrowing rule in ``_workset_gate``). The destination
    # enforces this itself (``workset_move.destination_transfer``); reading it here
    # only keeps an honest owner from offering what will be refused.
    raw_frame_ws = frame.get("working_set")
    raw_ws: dict[str, Any] = raw_frame_ws if isinstance(raw_frame_ws, dict) else {}
    workset_transfer = (
        _peer_workset_version(frame.get("working_set")) >= _workset_mod.WORKSET_TRANSFER_MIN_VERSION
        and raw_ws.get("import") is not False
    )
    # QA Q3: when the files stay, the receipt says WHY in this build's terms.
    if _peer_workset_version(frame.get("working_set")) < _workset_mod.WORKSET_TRANSFER_MIN_VERSION:
        workset_stays_reason = "unsupported_by_peer"
    elif raw_ws.get("import") is False:
        workset_stays_reason = "import_not_granted"
    else:
        workset_stays_reason = "kept_as_confirmed"
    workset_arrival: dict[str, Any] | None = None
    if not keep:
        refused_ws, workset_arrival = _workset_gate(
            server,
            session_id,
            to_device=link.device_id,
            consent=workset_consent,
            consent_present=consent_present,
            transfer=workset_transfer,
            stays_reason=workset_stays_reason,
        )
        if refused_ws is not None:
            return refused_ws
    if keep:
        # ``--keep`` MUTATES NOTHING here: no retirement, no journal, no tombstone.
        # The destination mints its own id and copies; the source keeps running, so
        # this is a read of the copy set with a lease still held (hence the copy's
        # torn-tail tolerance, §7.4).
        #
        # THE ``--keep`` WINDOW, STATED EXPLICITLY (review round 1 asked for this to
        # be documented or removed). There is no grace period and no fence in this
        # branch, and nothing that could be removed to make one: the copy is served
        # from a LIVE runtime, so a turn that lands while the copy is in flight may
        # be absent from the copy while present on the source. The window is
        # therefore the COPY'S OWN DURATION — ~1 s for a session of a few hundred KB
        # over loopback on this workstation, and bounded by the transfer rather than
        # by a timer. (``_require_current_plan`` refuses a plan the source has moved
        # past and ``sync_from`` re-plans up to ``SYNC_REPLAN_ATTEMPTS`` times, so a
        # source that keeps writing produces a refusal rather than a splice.) What
        # makes the result safe is that the copy is a FORK by construction: the
        # destination stamps ``origin: fork`` and writes ``fork-boundary.json``, so
        # an off-by-one row boundary is a divergence point, not a corruption (§7.4).
        #
        # What the fork arrives WITHOUT: always stated when there is a working set,
        # and gated only for a cwd gap (see ``_workset_keep_gate``). Asked FIRST, before
        # the copy set is read or the prepare audited, so a refused keep costs nothing.
        refused_keep, keep_workset = _workset_keep_gate(
            server,
            session_id,
            to_device=link.device_id,
            consent=workset_consent,
            consent_present=consent_present,
        )
        if refused_keep is not None:
            return refused_keep
        manifest = sync_mod.build_manifest(
            server.root,
            session_id,
            have=frame.get("have") or {},
            attachments_dir=Path(server.root) / "attachments",
        )
        _audit(server, AUDIT_PREPARE, session_id, link.device_id, mode="keep", keep=True)
        keep_answer: dict[str, Any] = {
            "result": "prepared",
            "phase": "prepared",
            # A REAL EPOCH, NOT "" (review round 1, m1; QA round 1, Q2). A keep copy
            # journals nothing on this device, so an empty epoch was "correct" here
            # and travelled to the destination's rollback report — where the source
            # used to read an empty epoch as a WILDCARD. Minting one keeps every
            # epoch-carrying frame non-empty, so the source can require a match
            # without any sender having to special-case a copy.
            "lease_epoch": new_lease_epoch(),
            "mode": "keep",
            "manifest": manifest,
            move_team.KEY: expected_team,
            # The destination states what stayed behind, in the receipt it builds
            # (see ``MoveCarryBlock.session_roles``); 0 means none, which is every
            # ordinary move.
            "session_roles": len(session_roles),
            "session_roles_stash": roles_stash,
            "session_id": session_id,
        }
        # What the fork arrives WITHOUT (``keep_workset``, gated above).
        if keep_workset is not None:
            keep_answer["working_set"] = keep_workset
        # ADDITIVE, and absent when nothing usable is known (see the docstring).
        # LEGACY SOURCES ONLY on the wire (S1): see ``_session_cwd_at``'s ``durable_hints``.
        keep_cwd = _source_session_cwd(server, session_id, durable_hints=False)
        if keep_cwd:
            keep_answer["cwd"] = keep_cwd
        return keep_answer
    # BEFORE ANY WORK AND BEFORE THE RETIRE: does this directory hold anything the
    # copy set cannot carry? Asking here costs a directory listing and refuses a
    # move that would delete unaccounted-for content without stopping the
    # conversation or copying a byte; the commit asks again, because a file can
    # appear in between (B-M2).
    try:
        sync_mod.assert_complete(Path(server.root) / "sessions" / session_id)
    except sync_mod.SyncRefused as incomplete:
        return {
            "result": "refused",
            "code": incomplete.code,
            "message": incomplete.message,
            "session_id": session_id,
        }
    # THE ARCHIVE IS MADE PLAIN BEFORE ANY MEMBER IS DIGESTED (review round 3, M-1).
    # The digest below runs while the source can still be writing — that ordering is
    # what keeps the stop short — and the bytes it must describe are the ones the
    # WIRE carries, which are plain (``sync.restore_transcript``). A compressed
    # session digested before the restore stamped ``transcript.jsonl.gz`` as the
    # transcript member; ``stamps_valid`` then saw the restore retire that archive
    # and answered ``busy`` on every attempt, so the move could never complete. The
    # completeness check above runs first, so this restores only a session this
    # device has already agreed to carry. Cost: the decompression the plan would
    # have paid one step later anyway.
    session_directory = Path(server.root) / "sessions" / session_id
    if not sync_mod.restore_transcript(session_directory):
        from local_operator.session import compression

        archive = compression.archive_path(session_directory)
        if archive is not None:
            # THE ARCHIVE IS THERE AND DID NOT DECODE. Nothing has been journaled,
            # stopped or deleted yet, so this is a clean refusal — and it must not
            # fall through to the plan's own "no transcript yet, try again in a few
            # seconds", which for a damaged archive never comes true.
            reason = compression.unreadable_archive_error(session_directory)
            return {
                "result": "refused",
                "code": "transcript_unreadable",
                "message": (
                    f"{session_id} holds a compressed transcript this device could not "
                    f"decode ({reason or archive.name}), so it was not moved. The file is "
                    "untouched; restoring a copy of it from a backup, or reading it with "
                    "the build that compressed it, is the way to recover it."
                ),
                "session_id": session_id,
            }
    # THE CWD IS READ BEFORE THE RETIRE, because one of its three sources is the
    # runtime's own discovery record: after the retire there is no process left to
    # ask, and a queued move that resumes here would then lose the only value a
    # marker-less session has. Nothing is mutated by the read.
    # LEGACY SOURCES ONLY (security review #4403, S1): this value becomes the wire
    # ``cwd`` the destination may adopt as its marker, so the durable hints stay out
    # of it — they travel as ``cwd.json``, which the destination's promote contains.
    source_cwd = _source_session_cwd(server, session_id, durable_hints=False)
    # THE EXPENSIVE PASS RUNS BEFORE THE CONVERSATION IS STOPPED (review round 2, MAJOR
    # 2). Every member of the copy set is digested here — the one pass a move cannot avoid,
    # because the commit compares digests derived from these bytes — and only then is the
    # local runtime retired. Stopping first made a 1.9 GB scratchpad hold the session shut
    # for the whole digest, and then for the copy as well; now the stop covers the copy
    # plus a stat-level re-check, which is the only part that has to be quiescent.
    # THE MOVE'S TAIL RULE, ASKED FOR RATHER THAN ASSERTED. Three ``whole_transcript=True``
    # literals used to sit in this file, and NONE of them changed what the destination
    # receives — that is decided by the wire purpose in ``sync._plan`` (review round 3,
    # MINOR 2: reverting all three here passes every torn-tail cell; reverting the
    # predicate below fails them). All four sites now derive the answer from
    # ``sync.whole_transcript_for``, so "fixing the wrong one" is no longer possible: the
    # source's own prepare-vs-commit comparison and the plan a destination reads are keyed
    # on the same predicate.
    stamps = sync_mod.member_stamps(
        server.root,
        session_id,
        attachments_dir=Path(server.root) / "attachments",
        whole_transcript=sync_mod.whole_transcript_for(sync_mod.COPY_PURPOSE_MOVE),
    )
    outcome = _retire_local_runtime(server.root, session_id)
    if outcome["result"] in ("retired", "cold") and tree_travelling:
        # A RUNNING SUBAGENT IS A TURN IN FLIGHT. In-process children already made
        # the parent's retire answer ``busy``; this catches a child engaged as its
        # own runtime. Same verdict, same branch below: refused, or queued with
        # ``--queue`` (the driver waits on ``tree_move.writer_present``). Nothing
        # here stops, cancels or re-labels the child's job.
        running = tree_move.running_member(Path(server.root), tree_travelling)
        if running is not None:
            child, child_outcome = running
            outcome = {
                "result": child_outcome["result"],
                "sentence": tree_move.running_sentence(
                    child, str(child_outcome.get("sentence") or child_outcome["result"])
                ),
            }
    if outcome["result"] != "retired" and outcome["result"] != "cold":
        tree_lines, tree_block = tree_move.planned(
            tree_travelling,
            tree_left,
            tree.unlisted,
            to=str(server._member_name(to_device) or to_device),  # noqa: SLF001
            source=str(server._own_label()),  # noqa: SLF001
        )
        if queue_requested and outcome["result"] != "too_old":
            # THE QUEUED MOVE (design note §5.4): instead of today's refusal, record
            # the intent DURABLY ON THIS DEVICE — the record must survive the
            # requester's window closing, so its writer is this relay — and start
            # the driver that takes it the rest of the way: deliver the intent to
            # the runtime, wait for the boundary, then run the copy as today.
            #
            # ``too_old`` is deliberately NOT queued: the runtime cannot hold the
            # intent, so the queue would be a promise nobody keeps. It falls
            # through to the refusal below, whose code names the reload.
            #
            # ORDERING (F5, §5.3): nothing durable about the handoff exists yet —
            # no journal entry, no copy, no deletion — so an enqueue that fails is
            # a clean refusal, and the queue record itself is the only state this
            # step creates. The prune of the derived indexes happens at a
            # SUCCESSFUL commit, never here.
            try:
                record, _created = move_queue.enqueue(
                    server.root,
                    session_id,
                    to_device=to_device,
                    to_name=server._member_name(to_device),  # noqa: SLF001
                    request_id=request_id or f"move-{session_id}-{int(time.time() * 1000)}",
                    requested_by=str(frame.get("requester") or link.device_id),
                    engage_on_arrival=bool(frame.get("engage_on_arrival") or False),
                    no_engage_on_arrival=bool(frame.get("no_engage_on_arrival") or False),
                    drop_session_roles=drop_session_roles,
                    session_roles=len(session_roles) if drop_session_roles else 0,
                    session_roles_notice=(
                        _session_roles_notice(
                            len(session_roles),
                            device_name=server._own_label(),  # noqa: SLF001
                            stash=session_roles_stash_path(server.root, session_id),
                            kept=False,
                            future=True,
                        )
                        if drop_session_roles and session_roles
                        else ""
                    ),
                    # The resume prepare runs long after this frame is gone, so the
                    # user's consent rides the intent exactly like the role opt-out.
                    working_set=workset_consent,
                    # Said when the move is ACCEPTED: by the time it runs, the
                    # conversation is gone from the screen that asked.
                    subagents_notice="\n".join(tree_lines),
                    subagents=tree_block if tree_lines else None,
                )
            except Exception as exc:  # noqa: BLE001 — a record that cannot be written is a refusal
                return {
                    "result": "refused",
                    "code": "refused",
                    "message": (
                        f"the move could not be queued ({exc}), so nothing was changed; "
                        "try again"
                    ),
                    "session_id": session_id,
                }
            if request_id and str(record.get("request_id") or "") != request_id:
                # Lost the enqueue race to a different request: same refusal as the
                # pre-check, with the winner's state named.
                return {
                    "result": "refused",
                    "code": "in_progress",
                    "message": (
                        f"a move of {session_id} is already queued for the next safe "
                        f"point (phase: {str(record.get('phase') or 'queued')})"
                    ),
                    "session_id": session_id,
                }
            move_queue.start_driver(server, session_id)
            progress_for(server).note(session_id, "queued")
            _audit(server, AUDIT_PREPARE, session_id, link.device_id, mode="queue")
            queued_receipt: dict[str, Any] = {
                "result": "queued",
                "phase": str(record.get("phase") or "queued"),
                "queue": move_queue.payload(record),
                "session_id": session_id,
            }
            if workset_arrival is not None:
                # What the queued move will (not) carry, stated when it is accepted.
                queued_receipt["working_set"] = workset_arrival
            if session_roles and drop_session_roles:
                # THE PROMISE THE QUEUED MOVE MAKES (M3): the very line the run
                # will print later, in the tense that is true NOW — the stash does
                # not exist yet, but the path is deterministic and the flag is
                # durable on the record.
                queued_receipt["carry"] = {
                    "session_roles": len(session_roles),
                    "session_roles_notice": _session_roles_notice(
                        len(session_roles),
                        str(server._own_label()),  # noqa: SLF001
                        session_roles_stash_path(server.root, session_id),
                        future=True,
                    ),
                }
            return queued_receipt
        return {
            "result": "refused",
            # THE REFUSAL TAXONOMY SPLIT (scout-state-ui Q3): ``viewed_elsewhere`` is
            # the reserved code this producer never emitted — a front end could not
            # offer "Queue vs Wait" for the two different blockers because both read
            # ``busy``. ``busy`` (a turn) keeps "Wait for the turn to finish";
            # ``viewed_elsewhere`` (a viewer or a lease holder) gains "Move at the
            # next step"; ``not_implemented`` names the reload an old runtime needs.
            "code": {
                "viewed": "viewed_elsewhere",
                "too_old": "not_implemented",
            }.get(str(outcome["result"]), "busy"),
            "message": outcome["sentence"] or "this conversation is busy, so nothing was changed",
            "session_id": session_id,
        }
    if not keep:
        # READ AGAIN NOW THAT NOTHING CAN ADD TO IT. The first read was taken while the
        # parent could still launch a subagent; one born since would stay behind with
        # nobody saying so. Nothing has been written yet, so this refusal is free.
        try:
            settled = tree_move.read_tree(Path(server.root), session_id)
            moved_on = settled.members != tree.members or settled.unproven != tree.unproven
            why = ("tree_changed", tree_move.changed_sentence()) if moved_on else None
        except tree_move.TreeRefused as undecided:
            why = (undecided.code, undecided.sentence)
        if why is not None:
            return {
                "result": "refused",
                "code": why[0],
                "message": why[1],
                "session_id": session_id,
            }
    if not sync_mod.stamps_valid(
        Path(server.root) / "sessions" / session_id,
        session_id,
        Path(server.root) / "attachments",
        stamps,
    ):
        # THE RETIRE ITSELF MOVES THE COPY SET, so a stale stamp here can be this
        # operation's OWN doing rather than a concurrent writer. Measured live
        # 2026-10-25 (81b9f802851d on lop-remote-node-2): the digest was taken at
        # 20:04:07, the runtime was retired, and ITS exit path then wrote
        # ``runtime-exit.json`` and appended a closing ``frontend_state_checkpoint_v1``
        # row at 20:05:16.235 — the row's mtime is restored (``preserve_mtime``) but its
        # SIZE is not, and ``stamps_valid`` compares both. The move therefore refused
        # ``busy`` ("the conversation changed…") for a change it had caused itself, on
        # a session whose turn had finished 30 s earlier.
        #
        # ABSORBED ONCE THE RETIRE IS CONFIRMED, AND THAT IS WIDER THAN "ATTRIBUTED"
        # (review round 1, m2). The re-digest runs when the runtime THIS CALL RETIRED
        # left its own exit record — an attribution the journal supports — but the
        # re-stamp then covers whatever is on disk NOW, which can include a write this
        # call did not cause. That is deliberate rather than an oversight, and it is
        # safe for a reason the journal cannot express: nothing here decides what gets
        # copied. The manifest is rebuilt from the re-stamped set, and the commit
        # compares the destination's ``content_digest`` against a FRESH digest of these
        # bytes under the handoff epoch — so a write that lands in the window is either
        # inside the copy or refused at commit. Refusing here instead only moves the
        # refusal earlier, and it cost the operator a ``busy`` on a session whose turn
        # had finished 30 s earlier.
        #
        # WHAT IS STILL REFUSED: a change nothing can account for at all — no runtime
        # was retired (``cold``), or the exit record does not cover that run — which is
        # the pre-existing ``busy`` path, pinned by
        # ``test_a_source_that_changes_while_it_is_being_prepared_is_refused``.
        # ``test_a_write_nothing_here_caused_is_absorbed_once_the_retire_is_confirmed``
        # pins this looser half so a later reader does not "fix" it back.
        if not sync_mod.stamps_valid(
            Path(server.root) / "sessions" / session_id,
            session_id,
            Path(server.root) / "attachments",
            stamps,
        ) and _departed_runtime_explains(
            Path(server.root) / "sessions" / session_id, int(outcome.get("pid") or 0)
        ):
            stamps = sync_mod.member_stamps(
                server.root,
                session_id,
                attachments_dir=Path(server.root) / "attachments",
                whole_transcript=sync_mod.whole_transcript_for(sync_mod.COPY_PURPOSE_MOVE),
            )
        if not sync_mod.stamps_valid(
            Path(server.root) / "sessions" / session_id,
            session_id,
            Path(server.root) / "attachments",
            stamps,
        ):
            # NOTHING HAS BEEN JOURNALED AND NOTHING DELETED, so the honest answer is
            # still "ask again": ``--wait`` already re-probes.
            return {
                "result": "refused",
                "code": "busy",
                "message": (
                    "the conversation changed while this device was preparing to hand it "
                    "over, so nothing was changed; try again"
                ),
                "session_id": session_id,
            }
    # P3 — THE SAME GATE ON THE QUIESCENT TREE (design §4): the retire above waited
    # for the runtime to stop, so this manifest is the one the move would act on. A
    # scope that changed since the user confirmed (a new worktree, a new withheld
    # file) is refused before the journal is written — nothing journaled, nothing
    # deleted, the same honest "ask again" as the busy refusal above. Run even when P1
    # found nothing: a worktree the session entered during the retire's wait counts.
    refused_ws, workset_arrival, workset_manifest = _workset_gate_full(
        server,
        session_id,
        to_device=link.device_id,
        consent=workset_consent,
        consent_present=consent_present,
        transfer=workset_transfer,
        stays_reason=workset_stays_reason,
    )
    if refused_ws is not None:
        return refused_ws
    # The attachment can change before the runtime is retired. Re-read it
    # with the writer stopped, before committing to a copy plan.
    try:
        expected_team = team_offer()
    except move_team.TeamIdentityRefused as error:
        return team_refusal(error)
    lease_epoch = new_lease_epoch()
    if workset_arrival is not None:
        # THE CONSENT ROW, BEFORE THE TRANSFER STARTS (security ruling, offload
        # --yes fix): the surface that consented, the digest the gate just matched
        # and the carry decision it took, bound to this lease epoch. Never raises.
        _audit(
            server,
            AUDIT_WORKSET_CONSENT,
            session_id,
            link.device_id,
            # "unattributed", never "operator": a missing surface (an older hop, a
            # caller that did not say) proves nothing about who consented.
            surface=str(workset_consent.get("surface") or "") or "unattributed",
            consent=str(workset_arrival.get("consent") or ""),
            digest=str(workset_consent.get("confirm") or ""),
            carry_decision="carry" if workset_manifest is not None else "stay",
            lease_epoch=lease_epoch,
        )
    # P4 — SNAPSHOT THE CONFIRMED WORKTREES (design §4, PR B). After the retire and the
    # P3 re-check, before the journal: private refs + new objects only, never HEAD, the
    # index or a working file. The handoff entry binds the confirmed scope, this epoch,
    # the destination and the immutable snapshot ids (``workset.transfer_binding``);
    # every later ``workset_plan``/``workset_fetch`` is authorised against it.
    workset_bound: dict[str, Any] | None = None
    workset_offer: dict[str, Any] | None = None
    if workset_manifest is not None:
        from local_operator.network import workset_move

        try:
            workset_bound, workset_offer = workset_move.source_prepare(
                server,
                session_id,
                workset_manifest,
                lease_epoch=lease_epoch,
                to_device=link.device_id,
                cwd=_source_session_cwd(server, session_id),
            )
        except Exception as exc:  # noqa: BLE001 — refused before anything is journaled
            logger.warning(
                "mobility: could not snapshot %s's working set", session_id, exc_info=True
            )
            workset_move.discard_outgoing(server.root, session_id)
            return {
                "result": "refused",
                "code": "working_set_transfer_failed",
                "message": (
                    f"this device could not snapshot the working files ({type(exc).__name__}), "
                    "so nothing was moved and this device still holds the conversation"
                ),
                "session_id": session_id,
            }
    manifest = sync_mod.build_manifest(
        server.root,
        session_id,
        have=frame.get("have") or {},
        attachments_dir=Path(server.root) / "attachments",
        whole_transcript=sync_mod.whole_transcript_for(sync_mod.COPY_PURPOSE_MOVE),
        stamps=stamps,
    )
    # Each travelling child is restored to its plain transcript (the parent's own
    # rule) and its plan id journaled, so the commit can re-derive every member and
    # crash recovery knows the whole tree (``tree_move.JOURNAL_MEMBERS_KEY``).
    tree_members = tree_move.prepare_children(Path(server.root), tree_travelling, tree_left)
    tree_rows: dict[str, Any] = {}
    if len(tree_ids) > 1 or tree_left:
        tree_rows = tree_move.source_rows(
            Path(server.root),
            session_id,
            str(manifest.get("plan_id") or ""),
            tree_members,
            tree_left,
            tree,
        )
        # Again with the real manifest beside it, still before anything is journaled.
        too_big = tree_move.answer_refusal(len(tree_members), tree_rows, manifest)
        if too_big:
            if workset_bound is not None:
                from local_operator.network import workset_move

                workset_move.discard_outgoing(server.root, session_id)
            return {
                "result": "refused",
                "code": tree_move.REASON_TOO_LARGE,
                "message": too_big,
                "session_id": session_id,
            }
    write_handoff_entry(
        server.root,
        session_id,
        {
            **(
                {tree_move.JOURNAL_MEMBERS_KEY: tree_members, "network_id": str(link.network_id)}
                if tree_members
                else {}
            ),
            "role": "source",
            "phase": HANDOFF_PHASE_PREPARED,
            "to_device": to_device,
            "to_name": server._member_name(to_device),  # noqa: SLF001
            "lease_epoch": lease_epoch,
            "mode": "move",
            "requester": link.device_id,
            # THE TRANSPORT IS BOUND TO THIS LINK (QA Q1/Q4), not merely this peer.
            # A replacement cannot continue its copy; closing this link releases
            # prepared so a retry can start afresh, even while another link is alive.
            # A real PeerLink always has this id. Do not default a missing attribute
            # to an unbound entry: that would silently restore the device-wide rule.
            "link_id": str(link.link_id),
            "plan_id": str(manifest.get("plan_id") or ""),
            # WHAT THE SOURCE WILL COMPARE THE DESTINATION'S COPY AGAINST, recorded
            # now and recomputed at the commit. ``sync.copy_content_digest`` derives
            # it from THIS device's own bytes, which is the property that makes the
            # comparison mean something: the destination reports a digest it
            # computed from ITS bytes over the same function, and the two are equal
            # only if the copy is complete (review round 1, M-2).
            "content_digest": sync_mod.copy_content_digest(
                Path(server.root) / "sessions" / session_id,
                session_id,
                Path(server.root) / "attachments",
            ),
            # WHICH RELAY WROTE THIS (see ``reconcile``): without it an entry is
            # indistinguishable from one a crashed process left, and the reconcile
            # would roll back a move that is still running.
            "instance_id": str(server.instance_id),
            "at": time.time(),
            # THE WORKING-SET BINDING (PR B), present only when files travel: the
            # ``workset_*`` phases and the commit trust the journal this digest names.
            **({"working_set": workset_bound} if workset_bound else {}),
        },
    )
    progress_for(server).note(session_id, "prepared")
    _audit(server, AUDIT_PREPARE, session_id, link.device_id, mode="move")
    answer: dict[str, Any] = {
        "result": "prepared",
        "phase": "prepared",
        "lease_epoch": lease_epoch,
        "mode": "move",
        "manifest": manifest,
        "session_roles": len(session_roles),
        "session_roles_stash": roles_stash,
        "session_id": session_id,
    }
    answer[move_team.KEY] = expected_team
    if source_cwd:
        answer["cwd"] = source_cwd
    if workset_arrival is not None:
        # ADDITIVE: the destination copies it into its receipt; an older one ignores it.
        answer["working_set"] = workset_arrival
    # Kept on THIS relay too, for the offload's own receipt (``resume_requested``):
    # the destination's engage outcome never returns, so this reading is all the
    # source can report. Recorded for false as well, so the value is this move's.
    progress_for(server).note_arrival_active(session_id, arrival_active)
    if arrival_active:
        # ADDITIVE and absent when false: an older destination ignores it and keeps
        # today's cold arrival.
        answer["arrival_active"] = True
    if workset_offer is not None:
        # What the destination needs for W1–W5 (repos, snapshot ids, tips). Sent only to
        # a destination that said it speaks the transfer protocol.
        answer["workset_transfer"] = workset_offer
    # THE SESSION'S LINKED PROJECTS TRAVEL WITH IT (2026-11-13: a session moved to
    # lop-remote-node-2 found "no project named secret-guardrails-relax" there — the
    # project store is per-device). Additive: an older destination ignores the key.
    # The rows are read, never removed: other sessions here may still link them.
    from local_operator.network import carry as _carry

    linked_projects = _carry.linked_project_rows(server.root, session_id)
    if linked_projects:
        answer["projects"] = linked_projects
    answer.update(tree_rows)
    return answer


def _remove_handed_away(root: Path, session_id: str, to_device: str) -> bool:
    """Remove a session this device has handed to another, by the ONE rm path.

    THE STORE MARKER IS WHY THIS IS A FUNCTION rather than three call sites. A
    destination that has never CREATED a session carries no
    ``.local-operator-store`` marker in its ``sessions/`` — ``session_factory``
    writes it at creation — and ``remove_session_dir`` refuses an unmarked store,
    correctly: that guard is what stops cleanup from walking into a directory that
    is not a session store. But a store holding a session ADOPTED BY A MOVE *is* a
    session store, and this device knows that better than any scanner: it adopted
    the directory, stamped it with ``mesh.json``, and on a later hand-back is the
    one handing it away. Measured 2026-09-26 on the two-device loopback rig:
    without this, the recall's commit wrote its tombstone, called
    ``remove_session_dir``, logged ``cleanup="pending"``, and LEFT THE DIRECTORY
    BEHIND — the same id then live on two devices, each listing it as a local
    conversation, which is exactly INV-1.

    ``mark_store`` is idempotent and best-effort, and it is called from here rather
    than from ``remove_session_dir`` for the reason that function's own note gives
    ("the policy must not be able to authorise its own target"): this is the
    product path that decided the session lives here, which is the same authority
    ``session_factory`` exercises when it marks a store it just created.
    """
    from local_operator.session.cleanup import (
        MESH_MOVE_POLICY,
        mark_store,
        remove_session_dir,
    )

    directory = Path(root) / "sessions" / session_id
    if not directory.is_dir():
        # ABSENT IS GONE — THE DESIRED POST-STATE (design clause 1). The commit
        # renames the directory into ``network/handed-away/`` and only then writes the
        # tombstone, so a crash in between leaves exactly this: no directory, journal
        # still open. The earlier answer, ``False`` ("cleanup pending"), made
        # ``reconcile`` retry forever and left the launch guard latched on an id whose
        # conversation had already left.
        return True
    mark_store(directory.parent)
    # NEVER DELETE DEFINITIONS THIS MOVE DOES NOT CARRY. The stash runs for every
    # removing commit, not only the drop-flagged ones: recovery paths (a crashed
    # prepare, a reconcile) have no frame to read the flag from, and an older
    # peer never sent it at all. A failure leaves the directory in place, which
    # is the existing ``cleanup_pending`` outcome — never a delete past it.
    try:
        _stash_session_roles(root, session_id)
    except OSError:
        logger.warning(
            "mobility: could not stash %s's session roles; leaving the directory",
            session_id,
            exc_info=True,
        )
        return False
    return remove_session_dir(
        directory,
        config_dir=root,
        policy=MESH_MOVE_POLICY,
        reason=f"mesh-move: handed to {to_device}",
        actor=f"mesh:{to_device}",
    )


def _retire_moved_follow_chain(root: Path, chain: str) -> None:
    """Retire a team-follow chain once no session here is enrolled on it (review R6).

    Follow state never travels with a move, so after the commit the chain only
    serves sessions still on this device. When none remain it is tombstoned:
    no longer advertised to the HEAD, and never reusable by a later enrolment.
    Best effort AFTER the commit: a failure leaves an advertised but unused
    chain (the pre-fix state), never a refused commit.
    """
    from local_operator.network import team_follow_adoption as follow
    from local_operator.network.move_team import followed_chain_id

    try:
        sessions = root / "sessions"
        for other in sessions.iterdir() if sessions.is_dir() else ():
            if other.is_dir() and followed_chain_id(other) == chain:
                return
        follow.retire(root, chain)
    except Exception:  # noqa: BLE001 — the commit already happened
        logger.warning("mobility: could not retire team follow chain %s", chain, exc_info=True)


def _commit_tree_members(
    server: "RelayServer",
    session_id: str,
    entry: Mapping[str, Any],
    to_device: str,
    network_id: str,
) -> None:
    """Hand off every carried child after the parent committed; never raises.

    A commit already landed, so nothing here may turn it into a refusal frame
    (the destination answers a refusal by sweeping its copy). A child that could
    not be removed keeps its tombstone and journal entry for reconcile.
    """
    from local_operator.network import tree_move

    carried = [str(c) for c in entry.get(tree_move.CARRIED_KEY) or []]
    if not carried:
        return
    try:
        tree_move.commit_members(
            server, session_id, entry, carried, to_device=to_device, network_id=network_id
        )
    except Exception:  # noqa: BLE001 — the child entries stay; reconcile finishes them
        logger.exception("mobility: carried subagents of %s were not all handed off", session_id)


def _source_commit(
    server: "RelayServer", link: "PeerLink", frame: dict[str, Any]
) -> dict[str, Any]:
    """:func:`_source_commit_claimed`, with every subagent claim released on every exit."""
    from local_operator.network import tree_move

    claims: list[Any] = []
    try:
        return _source_commit_claimed(server, link, frame, claims)
    finally:
        tree_move.release_members(claims)


def _source_commit_claimed(
    server: "RelayServer", link: "PeerLink", frame: dict[str, Any], claims: list[Any]
) -> dict[str, Any]:
    """The owner decides, and only the owner (§6.3 step 12-15).

    Monotone: after the journal says ``handing-off`` there is no rollback, and a
    repeated ``ready`` is answered ``committed`` from the tombstone. That is what
    makes the destination's retry safe against a commit whose reply was lost.
    """
    from local_operator.network import sync as sync_mod
    from local_operator.session.placement import (
        HANDOFF_PHASE_HANDING_OFF,
        clear_handoff_entry,
        handoff_in_flight,
        write_handoff_entry,
    )

    session_id = str(frame["session_id"])
    to_device = str(link.device_id)
    tombstone = _tombstone(server.root, session_id)
    if tombstone and str(tombstone.get("device_id") or "") == to_device:
        # Already committed, and the destination is retrying because it never
        # heard. The tombstone IS the answer (§6.5).
        return {
            "result": "committed",
            "phase": "committed",
            "lease_epoch": str(tombstone.get("lease_epoch") or ""),
            "session_id": session_id,
        }
    try:
        entry = handoff_in_flight(server.root, session_id)
    except Exception:  # noqa: BLE001 — the journal's refusal text is the CLI's
        entry = None
    if not entry:
        return {
            "result": "refused",
            "code": "not_owner",
            "message": (
                f"this device has no handoff of {session_id} in progress, so nothing was "
                "handed over"
            ),
            "session_id": session_id,
        }
    if str(entry.get("to_device") or "") not in ("", to_device):
        return {
            "result": "refused",
            "code": "not_authorised",
            "message": "that handoff belongs to another device, so nothing was changed",
            "session_id": session_id,
        }
    directory = Path(server.root) / "sessions" / session_id
    if str(entry.get("phase") or "") == HANDOFF_PHASE_HANDING_OFF and not directory.exists():
        # THE CRASH WINDOW AFTER THE COMMIT POINT (clause 1): the journal says
        # ``handing-off``, the directory already left ``sessions/``, and the
        # tombstone was never written. Completing the handoff is the only legal
        # direction — a rollback is forbidden from this phase by rule — and the
        # digests below are NOT recomputed: there is no directory left to hash, and
        # the destination has already been told to expect a commit. Every write below
        # is guarded: a commit reported as a refusal would make the destination sweep
        # the verified copy it holds (review round 2, R2-1).
        _settle_source_commit(
            Path(server.root),
            session_id,
            device_id=to_device,
            device_name=server._member_name(to_device),  # noqa: SLF001
            network_id=link.network_id,
        )
        # The tree committed with the parent's rename; finish every carried child.
        _commit_tree_members(server, session_id, entry, to_device, str(link.network_id))
        _note_committed(server, session_id, to_device)
        return {
            "result": "committed",
            "phase": "committed",
            "lease_epoch": str(entry.get("lease_epoch") or ""),
            "session_id": session_id,
        }
    # The SAME predicate the plan used, so a commit cannot disagree with the plan it is
    # completing about whether the transcript travelled whole.
    current = sync_mod.plan_id(
        server.root,
        session_id,
        attachments_dir=Path(server.root) / "attachments",
        whole_transcript=sync_mod.whole_transcript_for(sync_mod.COPY_PURPOSE_MOVE),
    )
    directory = Path(server.root) / "sessions" / session_id
    # WHAT THE DESTINATION SAYS IT HOLDS, and what this device's own bytes hash to
    # over the SAME function. Both are needed: ``plan_id`` is the SOURCE-state
    # digest (has the source moved on since it was prepared?), the content digest is
    # derived from a directory's bytes on each end and is therefore the only value
    # that can prove the copy is complete (review round 1, M-2).
    reported = str(frame.get("content_digest") or "")
    expected = sync_mod.copy_content_digest(
        directory, session_id, Path(server.root) / "attachments"
    )
    refusal_code = ""
    refusal_cause = ""
    refusal_message = ""
    if current != str(entry.get("plan_id") or ""):
        # A DIGEST MISMATCH IS A ROLLBACK, NOT A FAILURE (§6.3 step 12): this device
        # still holds an intact directory and no writer, so `prepared` is cleared
        # and the session simply stays here.
        refusal_code = "digest_mismatch"
        refusal_cause = "source_changed"
        refusal_message = (
            "the copy did not verify against what this device served: the conversation "
            "changed while it was being copied, so nothing was moved"
        )
    elif not reported or reported != expected:
        # M-2: THE OWNER COMPARES CONTENT IT CAN RE-DERIVE, NOT A STRING IT HANDED
        # OUT. The old check accepted any non-empty value, so a zeroed digest and a
        # copy truncated to 100 of 2,580 bytes both committed and deleted the source.
        refusal_code = "digest_mismatch"
        refusal_cause = "destination_content"
        refusal_message = (
            "the copy the destination holds does not match the bytes this device "
            "served, so nothing was moved and this device still holds the conversation"
        )
    elif not _workset_ready_ok(server, session_id, entry, frame):
        # THE WORKING SET'S OWN DIGEST (PR B): the canonical path -> artifact mapping
        # the destination verified must equal the one this device journaled for THIS
        # epoch, exactly as ``content_digest`` is compared for the session's bytes.
        refusal_code = "digest_mismatch"
        refusal_cause = "workset_content"
        refusal_message = (
            "the working files the destination holds do not match what this device "
            "staged for this move, so nothing was moved and this device still holds "
            "the conversation and every working file"
        )
    else:
        # B-M1, AND IT IS THE POINT OF THE WHOLE COMMIT: ``prepare`` checked the
        # lease, and a process can take it in between — every way the product opens
        # a session (``lop -r``, ``lop exec``, the TUI's in-process open, a booting
        # runtime) acquires it directly, so the engage guard alone cannot stop them.
        # This is the LAST check before the only delete, and it fails closed: a
        # holder that cannot be PROVEN dead refuses the move and is named.
        from local_operator.mobile.attach_client import find_runtime_record

        _record, record_pid = find_runtime_record(server.root, session_id)
        busy = _lease_refusal(server.root, session_id, record_pid)
        if busy:
            refusal_code = "busy"
            refusal_cause = "lease_taken_after_prepare"
            refusal_message = busy
        else:
            # THE COPY SET HAS TO ACCOUNT FOR WHAT IS ABOUT TO BE DELETED (B-M2).
            # A name neither list covers is a file type the copy set has never been
            # taught, and "not copied, then deleted" is data loss with nothing to
            # recover it from — which is how ``scratchpad/`` and ``created_at.json``
            # were destroyed. Refusing is the only answer that cannot lose it.
            try:
                sync_mod.assert_complete(directory)
            except sync_mod.SyncRefused as incomplete:
                refusal_code = incomplete.code
                refusal_cause = "unlisted_content"
                refusal_message = incomplete.message
    # EVERY MEMBER OF THE TREE IS RE-DERIVED BEFORE ANY SOURCE COPY IS REMOVED
    # (``tree_move``). The ready frame's per-member map must cover exactly what the
    # destination staged; one child that does not verify refuses the whole commit,
    # and this branch removes nothing, so the source keeps the entire tree.
    from local_operator.network import tree_move

    tree_offered = entry.get(tree_move.JOURNAL_MEMBERS_KEY) or {}
    raw_digests = frame.get(tree_move.DIGESTS_KEY)
    tree_reported: dict[str, str] = {}
    if not refusal_code and tree_offered:
        if not isinstance(raw_digests, dict):
            refusal_code = "digest_mismatch"
            refusal_cause = "member_content"
            refusal_message = tree_move.missing_map_sentence()
        else:
            tree_reported = {
                str(k): str(v or "") for k, v in raw_digests.items() if str(k) != session_id
            }
            failed = tree_move.verify_digest_map(server, entry, tree_reported)
            if failed is not None:
                refusal_code, refusal_message = failed
                refusal_cause = "member_content"
    if refusal_code:
        clear_handoff_entry(server.root, session_id)
        progress_for(server).note(session_id, "prepared")
        _audit(server, AUDIT_ROLLED_BACK, session_id, to_device, cause=refusal_cause)
        return {
            "result": "refused",
            "code": refusal_code,
            "message": refusal_message,
            "session_id": session_id,
        }
    if tree_offered:
        # Hashing a whole tree takes long enough for this move's link to die, and that
        # releases the entry (``expire_for_peer``). The destination may then have been
        # told the conversation stayed here, so a commit now would be a second answer.
        live = handoff_in_flight(server.root, session_id) or {}
        if str(live.get("lease_epoch") or "") != str(entry.get("lease_epoch") or ""):
            return {
                "result": "refused",
                "code": "not_owner",
                "message": (
                    f"this device has no handoff of {session_id} in progress, so nothing was "
                    "handed over"
                ),
                "session_id": session_id,
            }
    entry = dict(entry)
    entry["phase"] = HANDOFF_PHASE_HANDING_OFF
    entry["at"] = time.time()
    if tree_offered:
        # THE CARRIED MEMBER LIST is journaled AT the commit point, and each child
        # gets its own handing-off entry right after, so a crash anywhere later
        # leaves every member named on disk; reconcile decides each child from the
        # parent's fate (``tree_move.resolve_member_entry``).
        entry[tree_move.CARRIED_KEY] = sorted(tree_reported)
        entry.setdefault("network_id", str(link.network_id))
    write_handoff_entry(server.root, session_id, entry)
    if tree_offered:
        tree_move.write_member_entries(Path(server.root), session_id, entry)
        opened = tree_move.claim_members(Path(server.root), entry, claims)
        if opened:
            clear_handoff_entry(server.root, session_id)
            tree_move.clear_member_entries(Path(server.root), entry)
            progress_for(server).note(session_id, "prepared")
            _audit(server, AUDIT_ROLLED_BACK, session_id, to_device, cause="member_opened")
            return {
                "result": "refused",
                "code": "busy",
                "message": tree_move.opened_sentence(opened),
                "session_id": session_id,
            }
    progress_for(server).note(session_id, "handing_off")
    _audit(server, AUDIT_HANDING_OFF, session_id, to_device)

    from local_operator.session import cleanup as cleanup_mod

    # THE DEFINITIONS ARE STASHED BEFORE THE DIRECTORY LEAVES (blocker Q-2), and this
    # is load-bearing on this path: ``_remove_handed_away`` used to do it as part of
    # its delete, and the commit no longer calls it — the quarantine below is the
    # removal. A stash that cannot be written REFUSES the move exactly as a failed
    # handoff does: a conversation whose role/team definitions were dropped at the
    # commit point has lost data nothing else holds, and ``--drop-session-roles`` is
    # the only flag that authorises leaving them behind (and it still stashes them).
    try:
        _stash_session_roles(server.root, session_id)
    except OSError:
        logger.warning(
            "mobility: could not stash %s's session roles; refusing the move",
            session_id,
            exc_info=True,
        )
        # A partial stash (the rename landed, its record write failed) is put back:
        # the helper is a no-op when there is nothing to restore.
        _unstash_session_roles(server.root, session_id)
        clear_handoff_entry(server.root, session_id)
        tree_move.clear_member_entries(Path(server.root), entry)
        progress_for(server).note(session_id, "prepared")
        _audit(server, AUDIT_ROLLED_BACK, session_id, to_device, cause="cleanup_refused")
        return {
            "result": "refused",
            "code": "cleanup_refused",
            "message": (
                f"this device could not hand {session_id} away, so nothing was moved and "
                "this device still holds the conversation"
            ),
            "session_id": session_id,
        }

    # THE COMMIT POINT, AND IT IS THE RENAME — NOT THE TOMBSTONE. Every validation
    # above this line has passed, so from here the move is decided; taking the
    # directory OUT of ``sessions/`` atomically is what makes "exactly one copy"
    # structural rather than eventual. The old order wrote the tombstone first and
    # deleted afterwards, and a delete the guards refused still answered
    # ``committed`` — the destination adopted, and one id was live on two devices
    # (docs/design/mesh-move-outcome.md clause 1).
    # Read before the rename takes the directory away; acted on only after the
    # commit (a rolled-back move keeps the session enrolled here).
    from local_operator.network.move_team import followed_chain_id

    retiring_chain = followed_chain_id(directory)
    try:
        handoff = cleanup_mod.hand_off_session_dir(
            directory,
            config_dir=Path(server.root),
            reason=(
                f"mesh-move: {session_id} was verified complete on "
                f"{server._member_name(to_device) or to_device}; the destination adopts "
                "only after this rename"
            ),
            actor=f"mesh:{to_device}",
        )
    except OSError as exc:
        # THE HELPER REPORTS ITS OWN FAILURES; this catch is the safety net for the
        # one OSError it cannot (a marker write, a measurement). Nothing has been told
        # to anybody yet, so the move rolls back exactly as a refusal does.
        logger.warning(
            "mobility: could not quarantine %s for %s; rolling the move back",
            session_id,
            to_device,
            exc_info=True,
        )
        handoff = cleanup_mod.HandOffOutcome(False, f"the directory could not be renamed: {exc}")
    if not handoff.handed and directory.exists():
        # NOTHING HAS BEEN TOLD TO ANYBODY, so a rollback here is free: the journal
        # is cleared, the session is ``prepared`` again, and the source still holds
        # the whole conversation. The refusal NAMES the state instead of reporting a
        # commit whose local half did not happen — and names the CAUSE, so the person
        # reading it can act on it (QA round 1, Q-4).
        _unstash_session_roles(server.root, session_id)
        clear_handoff_entry(server.root, session_id)
        tree_move.clear_member_entries(Path(server.root), entry)
        progress_for(server).note(session_id, "prepared")
        _audit(server, AUDIT_ROLLED_BACK, session_id, to_device, cause="cleanup_refused")
        return {
            "result": "refused",
            "code": "cleanup_refused",
            "message": (
                f"this device could not hand {session_id} away ({handoff.reason}), so "
                "nothing was moved and this device still holds the conversation"
            ),
            "session_id": session_id,
        }
    # THE COMMIT IS THE RENAME ABOVE: from here the answer is ``committed`` whatever
    # the bookkeeping does (review round 2, R2-1). A tombstone that cannot be written
    # leaves the journal at ``handing-off`` — reconcile completes it — and nothing
    # else in this tail may turn a commit into a refusal frame, because the
    # destination answers a refusal by sweeping the only copy left.
    _settle_source_commit(
        Path(server.root),
        session_id,
        device_id=to_device,
        device_name=server._member_name(to_device),  # noqa: SLF001
        network_id=link.network_id,
    )
    # Children leave only now, once the whole tree has committed (the parent's
    # rename above is the tree's commit point).
    _commit_tree_members(server, session_id, entry, to_device, str(link.network_id))
    _note_committed(server, session_id, to_device)
    if retiring_chain is not None:
        _retire_moved_follow_chain(Path(server.root), retiring_chain)
    if isinstance(entry.get("working_set"), dict):
        # MARK, NEVER DELETE (design §8.6): the departure journal + ``lop-moved.json``
        # per transferred worktree. Best effort inside; a recall trusts only this
        # device's journal, never the marker alone.
        from local_operator.network import workset_move

        workset_move.mark_departed(server, session_id, to_device)
        progress_for(server).note_workset_sent(session_id, to_device=to_device)
    return {
        "result": "committed",
        "phase": "committed",
        "lease_epoch": str(entry.get("lease_epoch") or ""),
        "session_id": session_id,
    }


def _workset_ready_ok(
    server: "RelayServer", session_id: str, entry: Mapping[str, Any], frame: Mapping[str, Any]
) -> bool:
    """Does ``ready``'s ``workset_digest`` match this move's journal? (see the caller)

    A move whose entry bound no working set matches only an ABSENT digest, so a
    destination cannot smuggle a claim onto a move that sent nothing; an unreadable
    journal is a mismatch (fail closed: the source keeps everything).
    """
    from local_operator.network import workset_move

    try:
        return workset_move.ready_digest_matches(
            server.root, session_id, entry, str(frame.get("workset_digest") or "")
        )
    except Exception:  # noqa: BLE001 — cannot prove it, so it does not commit
        logger.warning("mobility: could not check %s's working-set digest", session_id)
        return False


def _source_rollback(
    server: "RelayServer", link: "PeerLink", frame: dict[str, Any]
) -> dict[str, Any]:
    """The DESTINATION says it threw its copy away; clear the ``prepared`` entry.

    WHY THIS PHASE EXISTS (the other half of the wedge, 2026-10-25). §6.5's table
    rolls a source back when IT reconciles, but only for an entry a DIFFERENT relay
    instance wrote — the instance rule that stops a merely slow peer losing a live
    handoff. A destination whose copy failed on a live link therefore left the source
    holding ``prepared`` with no way out: the source could not clear its own entry
    (health), and the destination's retry was refused ``in_progress``. Measured
    2026-10-25: the destination rolled back and the source stayed parked for hours.

    IT ONLY CLEARS WHAT IT CAN PROVE IS THE SAME MOVE: ``lease_epoch`` must be present
    and equal to the entry's, the entry must still be ``prepared`` (a ``handing-off``
    entry is monotone, §6.5 — a commit may already own the bytes), it must name THIS
    device as the destination, and it must be this relay instance's own entry. Every
    mismatch answers ``kept`` rather than an error: this is a notification, and a
    stale one must not surface as a failure of the move that superseded it.

    The reply says ``cleared``/``kept`` rather than ``refused`` on purpose —
    ``refused`` is ``LinkTransport.ask``'s sentinel for a refused op.
    """
    from local_operator.session.placement import (
        HANDOFF_PHASE_PREPARED,
        clear_handoff_entry,
        handoff_in_flight,
    )

    session_id = str(frame.get("session_id") or "")
    device_id = str(getattr(link, "device_id", "") or "")
    try:
        entry = handoff_in_flight(server.root, session_id)
    except Exception:  # noqa: BLE001 — an unreadable journal is not a reason to fail this
        logger.debug("mobility: could not read the journal for %s", session_id, exc_info=True)
        return {"result": "kept", "session_id": session_id}
    if not entry:
        return {"result": "cleared", "session_id": session_id}
    if str(entry.get("phase") or "") != HANDOFF_PHASE_PREPARED:
        return {"result": "kept", "phase": str(entry.get("phase") or ""), "session_id": session_id}
    if str(entry.get("to_device") or "") not in ("", device_id):
        return {"result": "kept", "session_id": session_id}
    if str(entry.get("instance_id") or "") not in ("", str(server.instance_id)):
        return {"result": "kept", "session_id": session_id}
    epoch = str(frame.get("lease_epoch") or "")
    # AN EMPTY EPOCH IS NOT A WILDCARD (review round 1, m1; QA round 1, Q2). The
    # comparison used to be ``if epoch and epoch != entry_epoch``, so a frame that
    # carried NO epoch passed it — and an empty epoch was reachable: a ``--keep``
    # prepare answered ``lease_epoch: ""`` and both failure branches of
    # ``_destination_move`` reported a rollback for keep copies too. A keep copy and
    # a move of the same id to the same device at once therefore let the keep's
    # epoch-less report empty the live move's journal. The epoch is what makes a
    # report provable, so a frame without one is now refused like a wrong one.
    if not epoch or epoch != str(entry.get("lease_epoch") or ""):
        return {"result": "kept", "session_id": session_id}
    try:
        clear_handoff_entry(server.root, session_id)
    except OSError:
        return {"result": "kept", "session_id": session_id}
    progress_for(server).note(session_id, "prepared")
    _audit(
        server,
        AUDIT_ROLLED_BACK,
        session_id,
        device_id,
        cause=str(frame.get("code") or "destination_rolled_back"),
    )
    logger.info("mobility: %s released by %s's rollback", session_id, device_id)
    # The move's own outgoing artifacts go with it (the snapshot refs stay; harmless).
    from local_operator.network import workset_move

    workset_move.discard_outgoing(server.root, session_id)
    return {"result": "cleared", "session_id": session_id}


def _on_link_closed(server: "RelayServer", link: Any, reason: str) -> None:
    """A peer link closed: release the ``prepared`` move that was riding it.

    THE MOVE'S OWN LINK IS THE QUESTION (QA round 1, Q1). "Is any link to that device
    alive?" answers the wrong thing: the transport is bound to ONE ``PeerLink``, and
    its outstanding frames fail when that link closes even if a second link is alive.
    The entry records the link it rides (see ``_source_prepare``), and only that
    link's death releases it.

    ``replaced`` IS ALSO THE DEATH OF THE COPY (QA round 2, Q4). A newer link from the
    same peer proves reachability, not continuity: ``LinkTransport`` still holds the
    evicted link, so the copy fails and its best-effort ``rollback`` cannot arrive on
    a replacement. Rebinding the journal therefore parks ``prepared`` forever behind
    a link that carries no move. Releasing it is reversible: the source keeps its
    bytes and a retry starts a fresh prepare over a live link.

    A RELAY THAT IS STOPPING IS NOT ASKED, and that is the same rule ``link_closed``
    itself applies before it reports a lost peer: every link goes at shutdown, and
    releasing entries here would turn an ordinary restart into a rollback of a move
    that was merely interrupted. The next instance reconciles them as another
    instance's leftovers, which is the recovery that already exists.
    """
    device_id = str(getattr(link, "device_id", "") or "")
    # THE PRECEDENCE IS SPELLED, not left to ``and`` binding over a mixed condition.
    stopping = getattr(server, "_stop", None)
    if not device_id or (stopping is not None and stopping.is_set()):  # noqa: SLF001
        return
    # STRICT, LIKE THE WRITER IN ``_source_prepare``: every caller is
    # ``RelayServer.link_closed`` handing a real ``PeerLink``, which always has an id.
    # A tolerated absence would read as ``""``, and ``expire_for_peer`` treats ``""``
    # as "no link given" and falls back to the device-level release — the rule Q1
    # replaced. A missing id must fail loudly in the hook runner, which logs it.
    link_id = str(link.link_id)
    cleared = expire_for_peer(
        server.root,
        "",
        instance=str(server.instance_id),
        to_device=device_id,
        link_id=link_id,
        # NO LINK LEFT: the only case where an entry written before the binding
        # existed can be answered at all.
        release_unbound=server._link_for(device_id) is None,  # noqa: SLF001
    )
    if cleared:
        logger.warning(
            "mobility: released %s after the link to %s closed (%s): the copy could not "
            "have finished; the conversation stays here, cold",
            ", ".join(cleared),
            device_id,
            reason,
        )


def _source_done(server: "RelayServer", link: "PeerLink", frame: dict[str, Any]) -> dict[str, Any]:
    """The destination's best-effort confirmation. One event, no state change.

    It also carries the destination's scheduled-state block when the move carried
    wakes (see ``MoveCarryBlock``) — knowable at the destination as part of the
    promote, so it rides this frame; recorded here so the inviter's receipt can
    report it. Additive on the wire: a destination from before this key sends
    none, and a malformed one is ignored rather than allowed to fail the
    completion it arrived with.
    """
    session_id = str(frame["session_id"])
    carry_block = frame.get("carry")
    if isinstance(carry_block, dict) and carry_block:
        progress_for(server).note_carry(session_id, carry_block)
    from local_operator.network import tree_move

    subagents = tree_move.checked_block(frame.get(tree_move.BLOCK_KEY))
    if subagents is not None:
        progress_for(server).note_subagents(session_id, subagents)
    if isinstance(carry_block, dict) and isinstance(
        carry_block.get(tree_move.NOTICE_CARRY_KEY), str
    ):
        # A QUEUED move's asker reads the record, not this frame: replace what the
        # accept promised with what actually happened.
        from local_operator.network import move_queue

        try:
            move_queue.note_subagents(
                server.root, session_id, carry_block[tree_move.NOTICE_CARRY_KEY], subagents
            )
        except Exception:  # noqa: BLE001 — a note must never fail the completion below
            logger.warning("mobility: could not update %s's queue record", session_id)
    ws_outcome = frame.get("working_set")
    if isinstance(ws_outcome, dict):
        # Kept raw here and reduced to closed row states against THIS device's own
        # rows at the receipt (``workset_move.source_receipt``), never displayed as sent.
        progress_for(server).note_workset(
            session_id, copy.deepcopy(ws_outcome), from_device=link.device_id
        )
    progress_for(server).note(session_id, "done")
    progress_for(server).signal_done(session_id, _attempt_token(frame.get("attempt")))
    _audit(server, AUDIT_DONE, session_id, link.device_id)
    # The served artifacts are no longer needed once the destination says done AND no
    # handoff of this id is in flight here (a stale ``done`` must not strand a live
    # transfer). The departure journal and the snapshot refs are kept (design §8.6).
    from local_operator.network import workset_move
    from local_operator.session.placement import handoff_in_flight

    try:
        if not handoff_in_flight(server.root, session_id):
            workset_move.discard_outgoing(server.root, session_id)
    except Exception:  # noqa: BLE001 — housekeeping; sweep_staging ages it out
        logger.debug("mobility: could not discard %s's served artifacts", session_id)
    return {"result": "done", "session_id": session_id}


def _destination_invite(
    server: "RelayServer", link: "PeerLink", frame: dict[str, Any]
) -> dict[str, Any]:
    """``O`` asks US to pull: the offload's first hop (build plan §1.1).

    Acked IMMEDIATELY and the pull runs on a thread this module starts. It cannot
    run here: this handler is serving the very link the pull must ask over, and
    ``PeerLink.request`` refuses that shape by design (it would wait on a reply
    only this thread could deliver). A new thread is not serving anything, so it
    may ask.
    """
    from local_operator import fork as fork_mod
    from local_operator.session.placement import (
        HANDOFF_PHASE_PREPARED,
        write_handoff_entry,
    )

    # Direct callers use this handler too; do not rely on the dispatcher alone.
    session_id = _validated_session_id(frame.get("session_id"))
    keep = bool(frame.get("keep"))
    # THE ``--wait`` THAT WAS DROPPED HERE. The destination's own flow re-probes a
    # busy owner every ``MOVE_WAIT_POLL_S`` for as long as it is given (the loop in
    # ``_destination_move``), and this handler passed ``wait_s=0.0`` unconditionally —
    # so an OFFLOAD never re-probed, whatever ``lop sessions move --to <peer> --wait
    # N`` the user typed, while the recall route (which passes ``wait_s`` through)
    # did. Measured on the two-device rig 2026-09-26: a session whose mock runtime
    # was parked in a 45 s ``sleep`` answered ``--wait 120`` with ``busy`` in 5.09 s,
    # the turn still running, against the guide's "re-checks ... every five seconds,
    # up to the design's thirty minutes". The term is the OWNER's (it is the side
    # that refuses), so it travels with the invite, bounded by the same cap the CLI
    # applies.
    wait_s = _wait_seconds(frame.get("wait_s"))
    # THE MOVE'S ONE OPT-IN, CARRIED LIKE ``wait_s`` AND FOR THE SAME REASON: the step
    # it configures runs HERE (this device is the destination), so a flag that stopped
    # at the inviter would be a promise nobody keeps. Read with ``bool(...or False)``
    # so a peer older than this field — which sends no key at all — arrives cold,
    # exactly as it did before the flag existed.
    engage_on_arrival = bool(frame.get("engage_on_arrival") or False)
    # THE OPT-OUT from the active-move resume (``_arrival_resume``); absent reads
    # False, so an older peer gets the new default, never a refusal.
    no_engage_on_arrival = bool(frame.get("no_engage_on_arrival") or False)
    # THE CARRY OF THE SESSION'S AUTO AUTHORITY (§6 defect 2), read off the invite
    # like every other optional field on it: absent reads off, which is what an
    # older source sends and what every session that never asked for full-auto
    # carries. The DESTINATION's runtime re-checks the grant at engage, so this
    # bit only ever decides whether that check is asked at all.
    unattended = bool(frame.get("unattended") or False)
    # THE QUEUE FLAG AND ITS REQUEST ID, carried like ``wait_s`` and for the same
    # reason: the step they configure runs on the SOURCE (the queue record is the
    # source's), so a flag that stopped at the inviter would be a promise nobody
    # keeps. Absent reads False/"" — the older-peer half of the contract.
    queue = bool(frame.get("queue") or False) and not keep
    request_id = str(frame.get("request_id") or "")
    # THE QUEUE'S OWN COMMIT (§5.4): the source relay that owns the record sends
    # this invite to START the copy it promised; the flag rides with the id so
    # the source's guard admits exactly this pull (see ``_source_prepare``).
    resume_queued = bool(frame.get("resume_queued") or False)
    # LOH-9 S2: the inviter's explicit opt-out from the source's role-definition
    # gate travels to the prepare this destination sends; absent reads False.
    drop_session_roles = bool(frame.get("drop_session_roles") or False)
    # THE INVITE'S ATTEMPT TOKEN, echoed on the refusal this device may send back
    # (R4-1): the owner can then tell THIS move's refusal from an earlier attempt's
    # sentence about the same session. Absent from an older source — no token
    # travels, and the owner scopes no further than it did before the token existed.
    invite_attempt = _attempt_token(frame.get("attempt"))
    # The inviter's working-set consent, forwarded verbatim into the prepare: the
    # gate that reads it runs on the OWNER, which is the device that invited us.
    raw_consent = frame.get("working_set")
    invite_consent = raw_consent if isinstance(raw_consent, dict) else None
    owner_device = link.device_id
    owner_name = server._member_name(owner_device)  # noqa: SLF001
    if not keep and _owned_here(server, session_id):
        return {
            "result": "refused",
            "code": "not_owner",
            "message": f"{session_id} already lives on this device, so nothing was changed",
            "session_id": session_id,
        }
    new_id = fork_mod.new_session_id() if keep else ""
    if not keep:
        write_handoff_entry(
            server.root,
            session_id,
            {
                "role": "destination",
                "phase": HANDOFF_PHASE_PREPARED,
                "from_device": owner_device,
                "to_device": server.identity.device_id,
                "mode": "move",
                "instance_id": str(server.instance_id),
                "at": time.time(),
            },
        )

    def _release_invite_entry() -> None:
        """Drop the ``prepared`` entry written above when nothing came of the invite.

        Only while it still says ``prepared``: ``_destination_move`` advances it before it
        sends ``ready``, so an entry past that may describe the last copy and stays.
        """
        from local_operator.session.placement import (
            clear_handoff_entry,
            handoff_in_flight,
        )

        try:
            entry = handoff_in_flight(server.root, session_id) or {}
        except Exception:  # noqa: BLE001 — worst case the reconcile sweeps it
            entry = {}
        if (
            str(entry.get("role") or "") == "destination"
            and str(entry.get("phase") or "") == HANDOFF_PHASE_PREPARED
            and str(entry.get("instance_id") or "") == str(server.instance_id)
        ):
            clear_handoff_entry(server.root, session_id)

    def _run() -> None:
        transport = LinkTransport(server, link, session_id)
        try:
            result, refusal, _target = _destination_move(
                server,
                session_id,
                transport=transport,
                keep=keep,
                wait_s=wait_s,
                owner_device=owner_device,
                owner_name=owner_name,
                asked=True,
                # THE ID THE ACK ALREADY CARRIED, so the copy is adopted under the id
                # the inviter was told about rather than a second, unreachable one.
                adopt_under_id=new_id,
                engage_on_arrival=engage_on_arrival,
                no_engage_on_arrival=no_engage_on_arrival,
                unattended=unattended,
                queue=queue,
                request_id=request_id,
                resume_queued=resume_queued,
                drop_session_roles=drop_session_roles,
                working_set=invite_consent,
                invite_attempt=invite_attempt,
            )
        except Exception:  # noqa: BLE001 — the inviter polls durable state, not this
            logger.debug("mobility: invited pull of %s failed", session_id, exc_info=True)
            _release_invite_entry()
            return
        if result is not None and str(result.get("phase") or "") in MOVE_QUEUE_PHASES:
            # THE QUEUE ACCEPTED IT: nothing is staged here and the copy has not
            # started. Clear the destination journal entry written above — leaving a
            # ``prepared`` destination entry would make this device's engage guard
            # refuse an id whose bytes are still entirely the source's, and it would
            # outlive a CANCELLED queue (the entry has no timeout). The queue's own
            # record is the pending state, and it lives on the source.
            _release_invite_entry()
            return
        # NOTHING IS SIGNALLED *LOCALLY*, and that is still right: the inviter watches
        # its OWN durable progress (the tombstone, or this device's `done` handler),
        # never this thread, and a notification from a worker the inviter cannot observe
        # would be a second, weaker source of truth for the same fact.
        #
        # A REFUSAL IS THE EXCEPTION, and it has to cross the link to be visible at all
        # (QA round 1, Q4a). A refusal writes nothing on the inviter's disk — that is
        # what makes it a refusal — so an inviter watching only its files sits out its
        # whole budget and then answers "the outcome is unconfirmed" for a move that
        # never started. Measured on 2026-09-24: this device refused in 3 ms (the
        # session was open in another client) and the user was told 60 s later that the
        # move might have happened. The owner is told here, over the same link it
        # invited on, which is the only channel that carries the fact.
        if result is None and refusal is not None:
            logger.info("mobility: invited pull of %s refused: %s", session_id, refusal["message"])
            _release_invite_entry()
            try:
                transport.ask(
                    {
                        "op": "net_session_move",
                        "phase": "refused",
                        "session_id": session_id,
                        "code": str(refusal.get("code") or "refused"),
                        "message": str(refusal.get("message") or "this device refused the move"),
                        # THE ATTEMPT IT ANSWERS, so the owner's wait ends only if
                        # that is still the attempt waiting (R4-1).
                        **({"attempt": invite_attempt} if invite_attempt is not None else {}),
                    },
                    # A NOTIFICATION, NOT AN OP WITH A BUDGET: the owner answers from
                    # memory in microseconds, and the move op's own slow-op deadline
                    # (the copy's) would hold this worker for a minute if the owner
                    # were gone. A miss is harmless — the inviter still has its own
                    # deadline — so this is bounded short rather than generously.
                    timeout=REFUSAL_REPORT_TIMEOUT_S,
                )
            except Exception:  # noqa: BLE001 — an unreported refusal is the old behaviour
                logger.debug(
                    "mobility: could not report the refusal of %s to the owner",
                    session_id,
                    exc_info=True,
                )

    threading.Thread(target=_run, name=f"mesh-move-pull-{session_id}", daemon=True).start()
    return {
        "result": "accepted",
        "phase": "prepared",
        "mode": "keep" if keep else "move",
        "new_session_id": new_id if keep else "",
        "session_id": session_id,
    }


# ---------------------------------------------------------------------------
# Lifecycle on a peer: archive / restore / delete run on the OWNER
# ---------------------------------------------------------------------------


def _lifecycle_on_owner(
    server: "RelayServer", link: "PeerLink", frame: dict[str, Any]
) -> dict[str, Any]:
    """Archive/restore/delete a session THIS device owns, at a peer's request.

    ROUTED, NOT REPLICATED (design §8): the guards, the confirmation semantics, the
    retention interaction and the wake-index pruning stay in one place, on the
    device that owns the disk. A second ``rmtree`` of a session directory anywhere
    else in the tree is what ``tests/unit/session/test_no_session_deletion.py``
    exists to prevent.
    """
    from local_operator.session import archived
    from local_operator.session.cleanup import delete_session

    action = str(frame.get("action") or "")
    session_id = str(frame.get("session_id") or "")
    if not session_id:
        # SAME RULE AS THE MOVE OP: a frame that cannot be understood is a protocol
        # error (the family's MeshRefusal), while a refusal it CAN understand - a
        # delete the owner's guards refuse - travels as a ``refused`` document whose
        # code a front end branches on.
        raise _peer_error("bad_request", "a lifecycle request needs a conversation id")
    actor = f"mesh:{link.device_id}"
    if action in ("archive", "unarchive"):
        wanted = bool(frame.get("archived", action == "archive"))
        if not (Path(server.root) / "sessions" / session_id).is_dir():
            return {
                "refused": True,
                "code": "session_lifecycle_refused",
                "message": f"this device does not hold {session_id}",
            }
        changed, evicted = archived.archive_change(server.root, session_id, wanted)
        return {
            "ok": True,
            "action": "archive" if wanted else "unarchive",
            "session_id": session_id,
            "changed": changed,
            "evicted": list(evicted),
            "message": (
                f"{'Archived' if wanted else 'Restored'} {session_id} on this device."
                if changed
                else f"{session_id} was already {'archived' if wanted else 'restored'} here."
            ),
        }
    if action == "delete":
        # ``confirmed`` IS REQUIRED ON THE PEER HOP exactly as it is on the HTTP
        # route (design §8.1): a delete dispatched without it is a DRY RUN — the
        # owner runs its own rehearsal and deletes nothing.
        outcome = delete_session(
            server.root,
            session_id,
            actor=actor,
            dry_run=not bool(frame.get("confirmed")),
        )
        if not outcome.found:
            return {
                "refused": True,
                "code": "session_not_found",
                "message": f"this device does not hold {session_id}",
            }
        if outcome.refusal:
            return {
                "refused": True,
                "code": "session_delete_refused",
                "message": outcome.refusal,
                "session_id": session_id,
            }
        if not bool(frame.get("confirmed")):
            return {
                "ok": True,
                "action": "delete",
                "session_id": session_id,
                "deleted": False,
                "confirmed": False,
                "children": outcome.children,
                "message": outcome.rehearsal(),
            }
        return {
            "ok": True,
            "action": "delete",
            "session_id": session_id,
            "deleted": outcome.deleted,
            "confirmed": True,
            "children": outcome.children,
            "message": f"Deleted {outcome.label} on this device.",
        }
    return {
        "refused": True,
        "code": "session_lifecycle_refused",
        "message": f"this build does not know the action {action!r}",
    }


def _receipt_on_owner(
    server: "RelayServer", link: "PeerLink", frame: dict[str, Any]
) -> dict[str, Any]:
    """Clear one read receipt THIS device holds, at a peer's request.

    The same routing rule the lifecycle verbs run (design §8): the unread mark
    lives in the OWNER's own attention store, so the device that shows the row
    asks here and the owner acknowledges it through
    ``acknowledge_session_receipt`` — the SAME function the owner's desktop
    daemon runs locally, so the two ends cannot drift.

    The verdicts a caller ACTS on travel inside the ack as data, like the
    lifecycle refusals: ``superseded_completion_token`` and the store's unknown
    token are the receipt's own vocabulary (a renderer re-arms on them), and a
    session this device does not hold is a refusal document rather than a
    protocol error — the projection that named this device can be a minute
    stale.
    """
    from local_operator.session.attention import (
        SupersededCompletionToken,
        acknowledge_session_receipt,
    )

    session_id = str(frame.get("session_id") or "")
    token = str(frame.get("token") or "")
    if not session_id:
        # SAME RULE AS THE MOVE AND LIFECYCLE OPS: a frame this device cannot
        # understand is a protocol error (the family's MeshRefusal), while the
        # refusals a caller acts on - a stale token, an id this device does not
        # hold - travel as documents whose codes a front end branches on.
        raise _peer_error("bad_request", "a receipt needs a conversation id")
    try:
        state = acknowledge_session_receipt(
            server.root, session_id, token, human=frame.get("human") is True
        )
    except KeyError:
        return {
            "refused": True,
            "code": "session_receipt_refused",
            "message": f"this device does not hold {session_id}",
        }
    except SupersededCompletionToken as refusal:
        return {"refused": True, "code": refusal.code, "message": str(refusal)}
    except ValueError as refusal:
        # The store's own unknown-token verdict ("unknown completion token") and
        # nothing else: the write path raises ValueError for exactly that.
        return {"refused": True, "code": "unknown_completion_token", "message": str(refusal)}
    return {"ok": True, "session_id": session_id, "state": state}


# ---------------------------------------------------------------------------
# Resolving the owner, and the peer plumbing the local verbs share
# ---------------------------------------------------------------------------


def resolve_remote_owner(server: "RelayServer", session_id: str) -> tuple[str, str]:
    """Which DEVICE holds ``session_id``, from the federated listing.

    Asked of this device's own relay, which is the only process holding links: a
    cold session on a peer is still a row (``local_session_rows``), which is what
    makes "recall the idle session I left on the build box" a thing this can do at
    all. Raises :class:`Moved` when nobody owns it.
    """
    listing = server.federated_rows()
    rows = listing.get("sessions") or []
    for row in rows:
        if str(row.get("session_id") or "") != session_id:
            continue
        if str(row.get("locality") or "") == "local":
            raise Moved("already_local", "")
        peer = row.get("peer") or {}
        device_id = str(peer.get("device_id") or "")
        if not device_id:
            continue
        if not peer.get("reachable", True):
            raise Moved(
                "unreachable",
                f"{peer.get('name') or device_id} is not answering right now"
                + (f" (last seen {int(peer.get('age_s') or 0)}s ago)" if peer.get("age_s") else "")
                + "; nothing was changed",
            )
        return device_id, str(peer.get("name") or "")
    # NO ROW HOLDS IT — BUT WHICH SILENCE IS IT? The fan-out emits NO rows for a peer
    # that did not answer (§8.3: a listing must not show phantom rows), so an id that
    # lived on an unreachable device looks exactly like an id nobody ever had. The
    # operator's report was this state reported as a move that had happened; the
    # honest answer names the device that would know and says nothing was changed
    # (docs/design/mesh-move-outcome.md clause 2).
    silent: list[str] = []
    peers = listing.get("peers") or {}
    for device_id, block in peers.items():
        if not isinstance(block, dict) or block.get("reachable", True):
            continue
        silent.append(str(block.get("name") or device_id))
    if silent:
        # AT MOST TWO NAMES, then a count: a network of ten dark devices must not
        # turn one refusal into a paragraph.
        named = ", ".join(silent[:2])
        if len(silent) > 2:
            named += f" and {len(silent) - 2} others"
        tail = (
            "if that device holds it, retry when it is back"
            if len(silent) == 1
            else "if one of them holds it, retry when that device is back"
        )
        raise Moved(
            "unreachable",
            f"{named} did not answer, so {session_id} could not be handed over and nothing "
            f"was changed; {tail}.",
        )
    # Its OWN code, distinct from the per-peer ``unreachable`` above (design
    # review round 1, D1): the two sentences have DIFFERENT remedies — a device
    # that stopped answering may recover on its own, while "no row at all" is
    # answered by looking at THIS device's own staging area — and the sync
    # clause that names a staged copy must compose onto the latter only, where
    # the named verb can actually complete.
    raise Moved(
        "no_holder",
        f"no device in this network holds {session_id}, so nothing was moved",
    )


def _tombstone_recovery_clause(server: "RelayServer", session_id: str) -> str:
    """What to add to a "not this device's to move" refusal when we handed it on.

    The unconditional sentence those refusals used to carry — "run this from the
    device that holds it" — names a device that can hold NOTHING: a destination that
    committed the handoff here and then died before its promote holds the only copy in
    ``network/staging/<id>`` and has no session to show for it. This device is the one
    that tombstoned the id, so it is the one that knows where the id went; the clause
    says that, and says what to run THERE (QA round 1, Q1).
    """
    tombstone = _tombstone(server.root, session_id)
    if not tombstone:
        return ""
    device_id = str(tombstone.get("device_id") or "")
    if not device_id:
        return ""
    name = str(tombstone.get("device_name") or "") or server._member_name(device_id)  # noqa: SLF001
    return (
        f". This device handed {session_id} to {name or device_id}; if it is not there "
        f"yet, its verified copy is in that device's `network/staging/{session_id}`, and "
        f"`lop sessions move {session_id} --to local` THERE adopts it"
    )


def staged_copy_clause(server: "RelayServer", session_id: str) -> str:
    """What to add to a "no device holds this id" refusal when a VERIFIED copy
    is sitting in this device's own staging area (§6.5's last row).

    THE FACT THE REFUSAL USED TO HIDE (measured 2026-09-29, the recall strand):
    after a recall whose promote was refused, the staged copy was the only
    complete copy in existence — and `lop sessions sync <id>` answered "no device
    in this network holds <id>, so nothing was moved", denying bytes this device
    was holding. The clause names the directory and the one verb that adopts it.

    Added ONLY when ``ready.json`` is present (a copy verified against the
    owner's cut), so it can never point at an empty or unverified staging
    directory. Public rather than private because the sync plane's refusal is
    the caller the operator's report is about.
    """
    from local_operator.network import sync as sync_mod

    staging = sync_mod.staging_dir(Path(server.root), session_id)
    if not (staging / "ready.json").is_file():
        return ""
    return (
        f". This device holds a verified copy of it in `network/staging/{session_id}`; "
        f"`lop sessions move {session_id} --to local` here adopts it"
    )


def adopt_staged_if_mine(
    server: "RelayServer", session_id: str
) -> SessionMoveResult | SessionMoveRefusal | None:
    """§6.5 row 5, asked for BY THE USER on the device that holds the staged copy.

    THE GAP THIS CLOSES, measured on the two-device rig 2026-09-27 (QA round 1, Q1):
    with the owner tombstoned and a verified ``network/staging/<id>/ready.json`` here,
    a relay restart adopted nothing and ``move <id> --to local`` answered "no device
    in this network holds <id>" — so the only copy of the conversation was on no
    device's listing and no verb could reach it. The destination's own journal entry
    is written by THIS device's live relay, and ``reconcile`` skips an entry its own
    live instance wrote (the guard that keeps a genuinely in-flight handoff safe from
    a reconcile racing it). That guard is right for a move nobody is driving; when the
    owner has already tombstoned the id there is no move in flight on either side, and
    a user asking this device for that id is the one moment the destination can act.

    The proof is unchanged and is not re-derived here: ``_reconcile_destination`` asks
    the owner named in ``ready.json`` for the id's fate and promotes ONLY on a
    tombstone that names this device.

    THAT CLAUSE IS ENFORCED, AND IT IS WHY THIS FUNCTION CAN RETURN A REFUSAL (review
    round 2, MAJOR): the record's own ``device_id`` is read on this side before anything
    is promoted, and a record naming another device comes back as
    ``action: not_mine`` — answered with the refusal its detail names rather than
    swallowed into the generic "no device in this network holds <id>" the caller would
    otherwise fall back to, which told a user holding the only verified copy of a
    conversation that no device had it.
    """
    from local_operator.network import sync as sync_mod

    staging = sync_mod.staging_dir(server.root, session_id)
    try:
        ready = json.loads((staging / "ready.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    owner = str(ready.get("owner_device") or "")
    if not owner:
        return None
    entry = {"role": "destination", "phase": "handing_off", "from_device": owner}
    try:
        report = _reconcile_destination(server.root, session_id, entry, server=server)
    except Moved:
        return None
    if str(report.get("action") or "") == "not_mine" and isinstance(report.get("refusal"), dict):
        # THE RECORD NAMED SOMEBODY ELSE, and this refusal travels OUT of here: the user
        # asked THIS device for the id, and the fact they need is that the copy here is
        # not this device's to adopt — logged only, it reached them as "no device in
        # this network holds <id>" (review round 2, MAJOR).
        return cast(SessionMoveRefusal, report["refusal"])
    if str(report.get("action") or "") != "promoted":
        # LOGGED, not swallowed: this refusal is the difference between "there is nothing
        # to adopt here" and "there is a verified copy here and this device would not
        # take it", and only the report says which (QA round 2, R1: the rig answered the
        # generic `unreachable` while the copy sat in staging).
        logger.info("mobility: staged copy of %s not adopted: %s", session_id, report)
        return None
    return cast(
        SessionMoveResult,
        {
            "ok": True,
            "session_id": session_id,
            "new_session_id": session_id,
            "mode": "move",
            "from_device": _device_block(server, owner),
            "to_device": _own_block(server),
            "phase": "committed",
            "phases": [
                {"phase": "prepared", "at": time.time()},
                {"phase": "handing_off", "at": time.time()},
                {"phase": "committed", "at": time.time()},
            ],
            "recovered": True,
            "carry": {"skill_selection": report["skill_selection"]},
        },
    )


def _link_for_move(server: "RelayServer", device_id: str, name: str) -> "PeerLink":
    link = server._ensure_link(device_id)  # noqa: SLF001 — the one dial seam
    if link is None:
        label = name or server._member_name(device_id)  # noqa: SLF001
        raise Moved("unreachable", _unreachable(label))
    return link


def _move_phases(server: "RelayServer", session_id: str) -> list[MovePhaseStamp]:
    """What this move went THROUGH: the durable stamps, plus what memory saw.

    A UNION, NOT A PREFERENCE (QA round 1 integration, Q-INT-3). The two sources are
    partial in different directions, and a receipt that took disk whenever disk had
    anything at all reported an offload as ``['committed']`` (0.75) — so a renderer
    drawing progress from this list showed every offload stuck at three quarters,
    while the model documents ``prepared`` 0.25 … ``done`` 1.0 and a recall
    publishes all four:

    * the JOURNAL and the TOMBSTONE survive a restart but forget what is behind a
      completed commit — an offload's journal entry is cleared once the source is
      retired, so all the disk can still prove is the tombstone, and the phases
      before it are gone;
    * ``_Progress`` recorded the transitions the journal cannot prove afterwards
      (see its own docstring: after the commit the journal is gone, and ``committed``
      cannot be re-derived from a file that no longer says it) but it dies with the
      process, so it is the weaker half after a restart rather than in general.

    ORDERED BY THE CONTRACT (``MOVE_RESULT_PHASES``), never by ``at``:
    :func:`_phases_from_disk` synthesises its timestamps when it READS, so a disk
    stamp can carry a later time than a memory stamp for an earlier phase, and
    sorting by time would put ``committed`` after ``done``. Where both have a phase,
    memory's stamp wins — its ``at`` is when the transition happened rather than when
    somebody looked.
    """
    order = {phase: index for index, phase in enumerate(MOVE_RESULT_PHASES)}
    stamps: dict[str, MovePhaseStamp] = {}
    for stamp in _phases_from_disk(server.root, session_id):
        stamps.setdefault(str(stamp.get("phase") or ""), stamp)
    for stamp in progress_for(server).phases(session_id):
        stamps[str(stamp.get("phase") or "")] = stamp
    stamps.pop("", None)
    return sorted(stamps.values(), key=lambda stamp: order.get(str(stamp["phase"]), len(order)))


def _phases_from_disk(root: Path, session_id: str) -> list[MovePhaseStamp]:
    """Rebuild what a restarted relay can still prove about a move, in order."""
    from local_operator.session.placement import handoff_in_flight

    phases: list[MovePhaseStamp] = []
    try:
        entry = handoff_in_flight(root, session_id)
    except Exception:  # noqa: BLE001 — an unreadable journal is the launch guard's refusal
        entry = None
    if entry is not None:
        at = float(entry.get("at") or time.time())
        phases.append({"phase": "prepared", "at": at})
        if str(entry.get("phase") or "") == "handing-off":
            phases.append({"phase": "handing_off", "at": at})
    if _tombstone(root, session_id):
        phases.append({"phase": "committed", "at": time.time()})
    return phases


# ---------------------------------------------------------------------------
# Reconcile (§6.5)
# ---------------------------------------------------------------------------


def reconcile(
    root: Path,
    *,
    server: "RelayServer | None" = None,
    only: str = "",
    own_instance: str = "",
    include_own: bool = False,
) -> list[dict[str, Any]]:
    """Apply §6.5's recovery table to the entries a PREVIOUS process left behind.

    THE INSTANCE RULE, and it is the difference between recovery and sabotage.
    Every entry records the ``instance_id`` of the relay that wrote it, and a
    reconcile SKIPS its own instance's entries. An entry in this file is not
    evidence of a crash: ``prepared`` is the normal state of a move whose copy is
    being made right now, and a reconcile that treated it as a leftover rolled back
    LIVE handoffs — it did, on every ``ready``, until this rule existed. An entry
    from ANOTHER instance is a different animal: that relay is gone (or is not this
    one), so the table applies to it exactly as the design says.

    ``server`` is optional because the DESTINATION branch needs a link to ask the
    owner what happened; with ``server=None`` — which is what a handler for a
    request from that same peer must pass, or it would be asking over the link it
    is serving — only the durable local facts are applied.
    """
    from local_operator.session.placement import read_handoff_journal

    # HOUSEKEEPING FIRST, and best effort: quarantined handoffs are trees a completed
    # commit renamed out of ``sessions/`` and could not delete. They are outside the
    # store, so leaving them is safe; the sweep is what stops a stuck deletion from
    # growing without bound. It must never stop a recovery — the entries below are
    # the ones a user is waiting on.
    try:
        from local_operator.session import cleanup as cleanup_mod

        cleanup_mod.sweep_handed_away(Path(root))
    except Exception:  # noqa: BLE001 — housekeeping is never worth a failed reconcile
        logger.debug("mobility: could not sweep handed-away handoffs", exc_info=True)

    owner_instance = own_instance or (str(server.instance_id) if server is not None else "")
    try:
        entries = read_handoff_journal(root)
    except Exception as exc:  # noqa: BLE001 — the journal's own reader names the file
        logger.warning("mobility: cannot read the handoff journal: %s", exc)
        return [{"session_id": "", "action": "unreadable", "detail": str(exc)}]
    report: list[dict[str, Any]] = []
    for session_id, entry in sorted(entries.items()):
        if only and session_id != only:
            continue
        wrote = str(entry.get("instance_id") or "")
        if not include_own and owner_instance and wrote == owner_instance:
            report.append(
                {"session_id": session_id, "action": "in_flight", "phase": entry.get("phase")}
            )
            continue
        if str(entry.get("role") or "source") == "source":
            report.append(_reconcile_source(root, session_id, entry, server=server))
        else:
            report.append(_reconcile_destination(root, session_id, entry, server=server))
    return report


def _reconcile_source(
    root: Path, session_id: str, entry: dict[str, Any], *, server: "RelayServer | None"
) -> dict[str, Any]:
    """The source's half of the table: roll back at ``prepared``, complete after."""
    from local_operator.network import tree_move

    if entry.get(tree_move.TREE_ROOT_KEY):
        # A carried child: its fate is the parent's (§6.5 for a tree).
        member = tree_move.resolve_member_entry(Path(root), session_id, entry)
        if member is not None:
            return member
    if entry.get(tree_move.CARRIED_KEY) and str(entry.get("phase") or "") != "prepared":
        # Re-journal every carried child (idempotent) BEFORE the parent resolves,
        # so no crash between the two can lose a member; then decide them after.
        tree_move.write_member_entries(Path(root), session_id, entry)
        report = _reconcile_source_one(root, session_id, entry, server=server)
        tree_move.resolve_carried(Path(root), entry)
        return report
    return _reconcile_source_one(root, session_id, entry, server=server)


def _reconcile_source_one(
    root: Path, session_id: str, entry: dict[str, Any], *, server: "RelayServer | None"
) -> dict[str, Any]:
    from local_operator.session.placement import clear_handoff_entry

    to_device = str(entry.get("to_device") or "")
    directory = Path(root) / "sessions" / session_id
    tombstone = _tombstone(root, session_id)
    if str(entry.get("phase") or "") == "prepared" and not tombstone:
        # NOTHING WAS COMMITTED, so the session is still ours and simply cold. No
        # write to the directory at all: that asymmetry — rollback is free,
        # `handing-off` never rolls back — is what makes the protocol safe under
        # two generals (§6.5).
        clear_handoff_entry(root, session_id)
        return {"session_id": session_id, "action": "rolled_back", "phase": "prepared"}
    if not tombstone:
        # ``handing-off`` and no tombstone: the crash landed between the journal
        # write and the tombstone. COMPLETE it — the phase says the destination was
        # told to expect a commit, so the owner may not change its mind now.
        return _complete_handoff(root, session_id, entry)

    if directory.is_dir():
        removed = _remove_handed_away(root, session_id, to_device)
        if not removed:
            return {"session_id": session_id, "action": "cleanup_pending", "phase": "committed"}
        clear_handoff_entry(root, session_id)
        return {"session_id": session_id, "action": "cleaned", "phase": "committed"}
    clear_handoff_entry(root, session_id)
    return {"session_id": session_id, "action": "cleared", "phase": "committed"}


def _complete_handoff(root: Path, session_id: str, entry: dict[str, Any]) -> dict[str, Any]:
    """Finish a commit the relay died in the middle of (§6.5 row 3).

    ORDER MATTERS EVEN HERE, which is the point of the clause-1 rewrite: a recovery
    that wrote the tombstone first and then found it could not take the directory
    away would have told the destination to adopt a second copy. So the rename is
    attempted first, and its failure rolls the handoff back while no tombstone
    exists to make that illegal. A tombstone that IS present was written by a build
    (or a run) that already passed the commit point; there the only honest answer is
    ``cleanup_pending`` — the id is the destination's and this device's leftover is
    swept later.
    """
    from local_operator.session import cleanup as cleanup_mod
    from local_operator.session.placement import (
        HANDOFF_PHASE_HANDING_OFF,
        clear_handoff_entry,
    )

    to_device = str(entry.get("to_device") or "")
    entry = dict(entry)
    entry["phase"] = HANDOFF_PHASE_HANDING_OFF
    from local_operator.session.placement import write_handoff_entry

    write_handoff_entry(root, session_id, entry)
    directory = Path(root) / "sessions" / session_id
    handoff = cleanup_mod.HandOffOutcome(True, "the directory was already gone")
    if directory.exists():
        # THE DEFINITIONS GO TO THE STASH FIRST, the same guarantee the live commit
        # gives: a recovery that renamed the tree away without stashing would delete
        # definitions ``--drop-session-roles`` promised to keep (it stashes them too).
        try:
            _stash_session_roles(root, session_id)
            handoff = cleanup_mod.hand_off_session_dir(
                directory,
                config_dir=Path(root),
                reason=f"mesh-move: completing a committed handoff of {session_id}",
                actor=f"mesh:{to_device}",
            )
        except OSError as exc:
            logger.warning(
                "mobility: could not quarantine %s while completing its handoff: %s",
                session_id,
                exc,
                exc_info=True,
            )
            handoff = cleanup_mod.HandOffOutcome(
                False, f"the directory could not be renamed: {exc}"
            )
        if not handoff.handed:
            logger.warning(
                "mobility: %s stayed in the store while completing its handoff: %s",
                session_id,
                handoff.reason,
            )
            _unstash_session_roles(root, session_id)
    if not handoff.handed and directory.exists():
        if _tombstone(root, session_id):
            # THE ID IS ALREADY THE DESTINATION'S, so a rollback would be a lie about
            # a commit that happened; the leftover directory is this device's cleanup.
            return {
                "session_id": session_id,
                "action": "cleanup_pending",
                "phase": "committed",
            }
        # NOTHING WAS TOLD TO ANYBODY, so the handoff is undone rather than
        # half-done: the phase returns to ``prepared`` and the session stays here.
        clear_handoff_entry(root, session_id)
        return {"session_id": session_id, "action": "rolled_back", "phase": "prepared"}
    # THE RENAME ABOVE IS THE COMMIT POINT, so nothing from here may raise (review
    # round 2, R2-1). The tombstone is the only step whose failure changes the answer:
    # without it the id is not durably the destination's, so the journal keeps saying
    # ``handing-off`` (a rollback would be a lie about a commit that happened) and the
    # next reconcile writes it — which is why this reports ``cleanup_pending`` rather
    # than an error the inviter would read as a refusal.
    settled = _settle_source_commit(
        root,
        session_id,
        device_id=to_device,
        device_name=str(entry.get("to_name") or ""),
        network_id=str(entry.get("network_id") or ""),
    )
    if not settled:
        return {
            "session_id": session_id,
            "action": "cleanup_pending",
            "phase": "committed",
        }
    return {
        "session_id": session_id,
        "action": "completed",
        "phase": "committed",
    }


def _reconcile_destination(
    root: Path, session_id: str, entry: dict[str, Any], *, server: "RelayServer | None"
) -> dict[str, Any]:
    """The destination's half: promote what the owner already committed.

    Requires a link to ask the owner, because the tombstone is the only durable
    proof that the handoff may be adopted — so with ``server=None`` (a handler
    serving the very link it would have to ask over) this reports the entry as
    still in flight rather than guessing. The staging directory is exempt from the
    GC while this entry exists: those verified bytes are the only copy of a
    conversation the owner may already have deleted.

    THREE ANSWERS, and the middle one is what makes the two-generals problem
    survivable: the owner's tombstone naming US means promote; the owner still
    holding the id means it rolled back, so this device drops the entry and keeps
    the bytes (a retry resumes them); no answer at all means wait, because both a
    promote and a rollback would be guesses about another device's disk.

    AND A FOURTH, WHICH IS A REFUSAL (review round 2, MAJOR): a record that names
    ANOTHER device is not this device's commit. It is the same answer as "no answer"
    in one respect — nothing here may be promoted — and the opposite in another: the
    fate is decided, so the report says so (``action: not_mine``) and carries the
    refusal the user's verb returns, rather than dropping the entry in silence and
    leaving the caller to answer "no device holds <id>" about bytes this device is
    holding (see ``_tombstone_names_this_device``).
    """
    from local_operator.network import sync as sync_mod
    from local_operator.session.placement import clear_handoff_entry

    staging = sync_mod.staging_dir(root, session_id)
    owner = str(entry.get("from_device") or "")
    if not (staging / "ready.json").is_file():
        # Nothing verified was ever written here, so a rollback is free — and the
        # source's own reconcile reaches the same conclusion from its side.
        #
        # THE ONE CASE WHERE STAGING IS ABSENT AND THE SESSION EXISTS ANYWAY (§6.5
        # row 5, and M-3's second half): a promote that reached ``os.replace`` and
        # died before ``_promote`` could delete its own boot marker leaves
        # ``ready.json`` INSIDE the session directory. That marker is not content
        # (``sync.EXCLUDED_ENTRIES`` says so) and this is the only moment anything
        # still knows it is ours, so it goes here rather than lingering in a
        # conversation the user will open.
        target = Path(root) / "sessions" / session_id
        (target / _SKILL_PIN_ORIGINAL).unlink(missing_ok=True)
        (target / "ready.json").unlink(missing_ok=True)
        clear_handoff_entry(root, session_id)
        return {"session_id": session_id, "action": "rolled_back", "phase": "prepared"}
    if server is None:
        return {"session_id": session_id, "action": "waiting", "phase": "handing_off"}
    link = server._ensure_link(owner)  # noqa: SLF001 — the one dial seam
    if link is None:
        return {"session_id": session_id, "action": "waiting", "phase": "handing_off"}
    transport = LinkTransport(server, link, session_id)
    try:
        status = transport.ask(
            {
                "op": "net_session_move",
                "phase": "status",
                "session_id": session_id,
                "to_device": server.identity.device_id,
            }
        )
    except Moved as refusal:
        if refusal.code in ("unreachable", "not_owner"):
            return {"session_id": session_id, "action": "waiting", "phase": "handing_off"}
        raise
    if str(status.get("result") or "") != "tombstone":
        # The owner still holds it, so the move was rolled back (or never
        # committed). The entry goes; the verified bytes STAY, so a retry resumes
        # instead of copying a transcript again.
        clear_handoff_entry(root, session_id)
        if str(status.get("result") or "") == "state" and not status.get("pending"):
            # THE CHILDREN'S COPIES GO. ``ready.json`` exempts a folder from every sweep
            # because it may be the last copy; here the owner has just said it holds the
            # conversation with no move of it in flight, and children leave only after
            # their parent, so it holds them all. One folder was tolerable, a tree is not.
            from local_operator.network import tree_move

            tree_move.sweep_staged_members(server, staging)
        return {"session_id": session_id, "action": "rolled_back", "phase": "prepared"}
    tombstone = status.get("tombstone") or {}
    if not _tombstone_names_this_device(server, tombstone):
        # THE RECORD NAMES ANOTHER DEVICE (review round 2, MAJOR). This device holds
        # verified bytes of a handoff that no longer describes it — the owner has
        # handed the same id on — and promoting them would give one id two owners,
        # the older copy winning. Measured on this head 2026-09-27: with the record
        # naming a third device, `move <id> --to local` on the old receiver refuses and
        # leaves the copy in place; and a peer that answers the existence-only way —
        # what this handler did before the fix, and what any build without the check
        # still does — is refused HERE, by this branch (cell 2 of
        # tests/unit/network/test_mobility_promotion_identity.py promotes on the
        # pre-fix code and refuses here).
        clear_handoff_entry(root, session_id)
        return {
            "session_id": session_id,
            "action": "not_mine",
            "phase": "prepared",
            "refusal": _adopt_elsewhere_refusal(server, session_id, tombstone),
        }
    result, refusal, _target = _finish_from_tombstone(server, session_id, owner_device=owner)
    if result is None:
        return {
            "session_id": session_id,
            "action": "waiting",
            "phase": "handing_off",
            "detail": (refusal or {}).get("message", ""),
        }
    selection = (result.get("carry") or {}).get("skill_selection")
    return {
        "session_id": session_id,
        "action": "promoted",
        "phase": "committed",
        "skill_selection": selection,
    }


def sweep_staging(root: Path, *, max_age_s: float = STAGING_MAX_AGE_S) -> list[str]:
    """Age-capped sweep of abandoned staging directories. NEVER touches ``sessions/``.

    ``ready.json`` exempts a directory whatever its age: it is a VERIFIED copy of a
    session the owner may already have deleted, so it is the last copy in existence
    and its age is not evidence that nobody wants it (design §7; §13 Q6 bounds the
    grace and asks the user after it, which this build reports rather than decides).
    """
    import shutil

    root_staging = Path(root) / "network" / "staging"
    swept: list[str] = []
    try:
        children = list(root_staging.iterdir())
    except OSError:
        return swept
    cutoff = time.time() - max_age_s
    for child in children:
        if not child.is_dir():
            continue
        if (child / "ready.json").is_file():
            continue
        # Review R5: ``<sid>.workset/`` (the verified working-set artifacts and their
        # ``pending.json``) is kept exactly as long as its ``<sid>/`` is: a session
        # copy kept for adoption must not be promoted without its working files.
        if (
            child.name.endswith(".workset")
            and (root_staging / child.name.removesuffix(".workset") / "ready.json").is_file()
        ):
            continue
        try:
            if child.stat().st_mtime >= cutoff:
                continue
            shutil.rmtree(child)
        except OSError:
            logger.debug("mobility: could not sweep %s", child, exc_info=True)
            continue
        swept.append(child.name)
    # The owner's served working-set artifacts (``workset-out/<sid>/``) by the same age,
    # skipping any id a handoff is still in flight for. ``<sid>.workset/`` incoming
    # staging is a child of ``staging/`` and is already covered by the loop above.
    from local_operator.network import workset_move

    swept.extend(
        f"workset-out/{name}" for name in workset_move.sweep_outgoing(root, max_age_s=max_age_s)
    )
    return swept


# ---------------------------------------------------------------------------
# The relay's handlers
# ---------------------------------------------------------------------------


def _peer_error(code: str, message: str) -> Exception:
    """A MALFORMED-FRAME refusal, as the family's own exception.

    Deliberately NOT the ``result: refused`` document the expected refusals travel
    in: a frame this device cannot make sense of is a protocol error, and the two are
    kept apart because a front end BRANCHES on the refusal documents' codes while a
    refusal frame deliberately carries only a sentence (``wire.refusal_frame``).
    """
    from local_operator.network.types import MeshRefusal

    return MeshRefusal(code, message)


def make_handler(
    server: "RelayServer",
) -> Any:
    """``net_session_move``, ``net_session_lifecycle`` and ``net_session_receipt``.

    ``net_session_receipt`` rides beside them: it is the same routing rule (the
    owner runs its own store write), so it is built and registered here rather
    than growing a second slice for one verb.

    Registering the lifecycle op HERE is how the relay's own stale refusal retires
    without editing ``relay.py`` (its module docstring still lists
    ``net_session_lifecycle`` among the not-implemented names; the hook replaces
    the handler, which is what a peer can observe).
    """

    def _move(link: "PeerLink", frame: dict[str, Any]) -> dict[str, Any]:
        phase = str(frame.get("phase") or "")
        session_id = _validated_session_id(frame.get("session_id"))
        if phase == "invite":
            return _destination_invite(server, link, frame)
        if phase == "refused":
            # BEFORE the reconcile below, on purpose: this frame ends a wait rather
            # than touching the journal, so reconciling for it would be recovery work
            # done for a move that was refused.
            return _source_refused(server, link, frame)
        if phase == "workset_preflight":
            # READ-ONLY, so before the reconcile for the same reason as ``refused``:
            # a preflight must never do recovery work for a move nobody started.
            return _source_workset_preflight(server, link, frame)
        if phase == "workset_probe":
            # The DESTINATION's half of the preflight; read-only for the same reason.
            return _destination_workset_probe(server, link, frame)
        if phase in ("workset_plan", "workset_fetch"):
            # THE WORKING-SET TRANSFER (PR B), before the reconcile: both are reads of
            # a move THIS relay is serving right now (its own ``prepared`` entry, which
            # the reconcile skips anyway), and ``workset_fetch`` arrives once per 512 KiB
            # chunk — a journal recovery pass per chunk would be pure cost. Each is
            # authorised against the current move's journal inside ``workset_move``.
            from local_operator.network import workset_move

            if phase == "workset_plan":
                return workset_move.serve_plan(server, link, frame)
            return workset_move.serve_fetch(server, link, frame)
        if phase == "cancel_queue":
            # THE QUEUE'S CANCEL, and it runs before the reconcile for the same
            # reason ``refused`` does: it is a durable-RECORD op and must be able
            # to answer "no queued move is pending" without recovery work for a
            # move that never was. It reaches a device that still owns the id, so
            # the ordinary ownership rule already scoped it.
            return _source_cancel_queue(server, link, frame)
        # ONE TARGETED RECONCILE, before anything else: this is where a
        # destination's post-crash retry completes an interrupted commit on this
        # side, and where a stale `prepared` is cleared so the retry can proceed.
        # ``server=None`` on purpose — this handler IS serving the link the
        # reconcile would have to ask over.
        try:
            reconcile(
                server.root, server=None, only=session_id, own_instance=str(server.instance_id)
            )
        except Exception:  # noqa: BLE001 — recovery is best effort; the phase decides
            logger.debug("mobility: reconcile of %s failed", session_id, exc_info=True)
        if phase == "status":
            return _source_status(server, link, frame)
        if phase == "prepare":
            with progress_for(server).working(session_id):
                return _source_prepare(server, link, frame)
        if phase == "ready":
            return _source_commit(server, link, frame)
        if phase == "done":
            return _source_done(server, link, frame)
        if phase == "rollback":
            return _source_rollback(server, link, frame)
        raise _peer_error("bad_request", f"unknown move phase {phase!r}")

    def _lifecycle(link: "PeerLink", frame: dict[str, Any]) -> dict[str, Any]:
        return _lifecycle_on_owner(server, link, frame)

    def _receipt(link: "PeerLink", frame: dict[str, Any]) -> dict[str, Any]:
        return _receipt_on_owner(server, link, frame)

    return {
        "net_session_move": _move,
        "net_session_lifecycle": _lifecycle,
        "net_session_receipt": _receipt,
    }


# ---------------------------------------------------------------------------
# The local verbs (control socket)
# ---------------------------------------------------------------------------


def local_move_handler(server: "RelayServer") -> Any:
    """The ``session_move`` local op: recall, offload, recover, reconcile."""

    def _handle(
        frame: dict[str, Any],
    ) -> SessionMoveResult | SessionMoveRefusal | dict[str, Any]:
        action = str(frame.get("action") or "")
        if action == "reconcile":
            swept = sweep_staging(server.root)
            return {
                "ok": True,
                "reconciled": reconcile(server.root, server=server),
                "swept": swept,
            }
        if action == "recover":
            return _recover_from_replica(server, str(frame.get("session_id") or ""))
        session_id = str(frame.get("session_id") or "")
        if not session_id:
            return _move_refusal(session_id, "not_owner", "no conversation was named")
        if action == "cancel_queue":
            # THE QUEUE'S LOCAL VERB: cancel here when the record is here (the
            # offload case) or forward to the owner (the recall case) — see
            # ``_cancel_queued``. Handled before the reconcile below so a cancel
            # never pays recovery work: it touches one record, not a journal.
            return _cancel_queued(server, session_id)
        keep = bool(frame.get("keep"))
        wait_s = float(frame.get("wait_s") or 0.0)
        # THE FLAG IS READ AS ``bool``, so a client older than it sends nothing and an
        # older DESTINATION that never learned the key ignores it: absent reads as
        # False on both hops, which is the default-off contract stated at
        # ``SessionMoveResult``. A non-bool (a string from a hand-rolled client) is
        # not a direction to engage either — the same reading every other optional
        # field on this frame gets.
        engage_on_arrival = bool(frame.get("engage_on_arrival") or False)
        # THE OPT-OUT from the active-move resume (``_arrival_resume``); absent reads
        # False, so an older peer gets the new default, never a refusal.
        no_engage_on_arrival = bool(frame.get("no_engage_on_arrival") or False)
        # THE QUEUE FLAG AND ITS ID, read as ``bool``/``str`` with the same
        # absent-reads-false contract as ``engage_on_arrival`` above.
        queue = bool(frame.get("queue") or False)
        request_id = str(frame.get("request_id") or "")
        # The queue record's own commit rides in the same shape (§5.4); a bare
        # move never sets it, so its absence is exactly today's behaviour.
        resume_queued = bool(frame.get("resume_queued") or False)
        # LOH-9 S2: the explicit opt-out from the source's role-definition gate.
        # Absent reads False, so an older caller gets the protective default.
        drop_session_roles = bool(frame.get("drop_session_roles") or False)
        to = str(frame.get("to") or "local")
        # THE WORKING-SET CONSENT (design §11.1) and the read-only PREFLIGHT. The dry
        # run answers BEFORE the reconcile on purpose: it must not do recovery work,
        # write a journal or retire anything — it is how a surface learns what to show.
        raw_consent = frame.get("working_set")
        consent = raw_consent if isinstance(raw_consent, dict) else None
        if bool(frame.get("dry_run") or False):
            try:
                return _workset_preflight_local(
                    server, session_id, to=to, decisions=_consent_frame(consent)["decisions"]
                )
            except Moved as refusal:
                return _move_refusal(session_id, refusal.code or "unreachable", refusal.message)
        try:
            reconcile(server.root, server=server, only=session_id)
        except Exception:  # noqa: BLE001 — recovery is best effort
            logger.debug("mobility: reconcile before a move failed", exc_info=True)
        try:
            if to == "local":
                return _recall(
                    server,
                    session_id,
                    keep=keep,
                    wait_s=wait_s,
                    engage_on_arrival=engage_on_arrival,
                    no_engage_on_arrival=no_engage_on_arrival,
                    queue=queue,
                    drop_session_roles=drop_session_roles,
                    request_id=request_id,
                    resume_queued=resume_queued,
                    working_set=consent,
                )
            return _offload(
                server,
                session_id,
                to=to,
                keep=keep,
                wait_s=wait_s,
                engage_on_arrival=engage_on_arrival,
                no_engage_on_arrival=no_engage_on_arrival,
                queue=queue,
                request_id=request_id,
                drop_session_roles=drop_session_roles,
                working_set=consent,
            )
        except Moved as refusal:
            # THE CONTROL CONNECTION MAY NOT DIE ON A MOVEMENT FAILURE. Every
            # ``ask`` the recall/offload path makes can raise ``Moved`` on a dead
            # or refusing peer, and an escape here unwound the relay's
            # ``mesh-control-conn`` thread — the CLI then reported
            # ``relay_unavailable`` about a relay that was still serving, which is
            # exactly the "wedged relay" a failed move may not impersonate. The
            # callers below already turn the peer's answers into refusals; this is
            # the last arm, and it never swallows anything but ``Moved``.
            logger.warning(
                "mobility: %s of %s failed on the peer link (%s); answering a "
                "refusal instead of dropping the control connection",
                "recall" if to == "local" else "offload",
                session_id,
                refusal.code or "unreachable",
                exc_info=True,
            )
            return _move_refusal(
                session_id,
                refusal.code or "unreachable",
                refusal.message,
                changed=False,
            )

    return _handle


def _recall(
    server: "RelayServer",
    session_id: str,
    *,
    keep: bool,
    wait_s: float,
    engage_on_arrival: bool = False,
    no_engage_on_arrival: bool = False,
    queue: bool = False,
    request_id: str = "",
    resume_queued: bool = False,
    drop_session_roles: bool = False,
    working_set: dict[str, Any] | None = None,
) -> SessionMoveResult | SessionMoveRefusal:
    """``--to local``: this device is the destination and pulls.

    ``engage_on_arrival`` travels straight through to ``_destination_move`` because
    THIS device is both the requester and the destination on this route — the flag
    asks for an engage here, and nothing has to cross a link to carry it.
    """
    from local_operator.network import sync as sync_mod
    from local_operator.network.types import MeshRefusal

    try:
        _validated_session_id(session_id)
    except MeshRefusal as exc:
        return _move_refusal(session_id, "bad_request", str(exc))

    if _owned_here(server, session_id):
        return _move_refusal(
            session_id,
            "already_local",
            f"{session_id} is already on this device, so nothing was moved",
        )
    if not keep:
        tombstone = _tombstone(server.root, session_id)
        if tombstone and str(tombstone.get("device_id") or "") == server.identity.device_id:
            # THIS DEVICE ALREADY WON THE ID (§6.5 row 5). The owner's tombstone is
            # the commit, so there is nothing left to ask it for.
            return _finish_from_ready(
                server, session_id, owner_device=str(tombstone.get("device_id") or "")
            )
    try:
        owner_device, owner_name = resolve_remote_owner(server, session_id)
    except Moved as refusal:
        if refusal.code == "already_local":
            return _move_refusal(
                session_id,
                "already_local",
                f"{session_id} is already on this device, so nothing was moved",
            )
        # BEFORE ANY TALK OF REPLICAS OR OF GIVING UP: this device may hold the ONLY
        # copy — the destination of a handoff whose promote never ran (QA round 1, Q1).
        adopted = adopt_staged_if_mine(server, session_id)
        if adopted is not None:
            return adopted
        # NOTHING SYNCED AND THE OWNER IS GONE: offer the replica (§1.6's last row).
        replica = sync_mod.replica_summary(server.root, session_id)
        if replica:
            age = max(0.0, time.time() - float(replica.get("last_synced_at") or 0.0))
            return _move_refusal(
                session_id,
                "unreachable",
                f"{refusal.message} This device has a copy synced {_age_words(age)}. "
                "Recover it as a new session with `--from-replica`; it may be missing "
                "the last turns.",
                changed=False,
            )
        return _move_refusal(session_id, "unreachable", refusal.message)
    try:
        link = _link_for_move(server, owner_device, owner_name)
    except Moved as refusal:
        return _move_refusal(session_id, "unreachable", refusal.message)
    if not keep and _peer_predates_worksets(link):
        # Whatever the flags say: that owner cannot refuse over subagents either, so
        # "leave the files" would still strand work nobody was told about.
        old = _outdated_owner(owner_device, owner_name)
        return _move_refusal(session_id, old.code, old.message, working_set=old.working_set)
    transport = LinkTransport(server, link, session_id)
    if not keep and not _consent_frame(working_set)["without"]:
        # AN OWNER OLDER THAN THE GATE WOULD MOVE THE CONVERSATION AWAY FROM ITS
        # WORKTREES WITHOUT A WORD (design §4.3). One read-only preflight tells: an
        # owner that does not know the phase is refused ``working_set_unsupported``
        # here, and only the explicit ``--without-working-set`` proceeds against it.
        try:
            # ``record=False`` (#4245 round 4, M1): this answer is a version probe
            # nobody reads, so it must not become "what the operator confirmed".
            _ask_workset_preflight(transport, session_id, owner_device, owner_name, record=False)
        except Moved as refusal:
            if refusal.code == "working_set_unsupported":
                return _move_refusal(
                    session_id,
                    refusal.code,
                    refusal.message,
                    working_set=refusal.working_set,
                )
            # Any other failure is the move's own to report on its next ask.
            logger.debug("mobility: working-set preflight of %s failed", session_id)
    result, refusal, _target = _destination_move(
        server,
        session_id,
        transport=transport,
        keep=keep,
        wait_s=wait_s,
        owner_device=owner_device,
        owner_name=owner_name,
        engage_on_arrival=engage_on_arrival,
        no_engage_on_arrival=no_engage_on_arrival,
        queue=queue,
        request_id=request_id,
        resume_queued=resume_queued,
        drop_session_roles=drop_session_roles,
        working_set=working_set,
    )
    return result or refusal or _move_refusal(session_id, "unreachable", "the move did not finish")


def _finish_from_ready(
    server: "RelayServer", session_id: str, *, owner_device: str
) -> SessionMoveResult | SessionMoveRefusal:
    """A tombstone already names this device: adopt the verified copy (§6.5).

    No peer is asked and none needs to be: the owner's own durable record is the
    whole proof that the handoff may be adopted, which is exactly why this works
    when the owner has since gone away.
    """
    from local_operator.network import sync as sync_mod

    staging = sync_mod.staging_dir(server.root, session_id)
    if (staging / "ready.json").is_file():
        result, refusal, _target = _finish_from_tombstone(
            server, session_id, owner_device=owner_device
        )
        return (
            result
            or refusal
            or _move_refusal(session_id, "unreachable", "the handoff did not finish")
        )
    return _move_refusal(
        session_id,
        "no_replica",
        f"{session_id} was handed to this device, and the copy this device made is gone; "
        "nothing was changed",
        phase_reached="handing_off",
        changed=True,
    )


class _NullTransport:
    """A transport that refuses to ask anything.

    The tombstone path needs NO peer: the owner's own durable record is the whole
    proof that the handoff may be adopted. A class rather than ``None`` so an
    unexpected call fails loudly instead of silently returning nothing.
    """

    link: Any = None

    def ask(self, frame: dict[str, Any]) -> dict[str, Any]:
        raise Moved(
            "unreachable",
            f"this device needs no peer to finish that handoff ({frame.get('phase')!r} was "
            "never asked)",
        )


def _peer_may_not_take(
    link: "PeerLink", session_id: str, *, device_id: str, label: str
) -> SessionMoveRefusal | None:
    """A refusal for a peer this device does not admit to move, or ``None``.

    WHY THE INVITER LOOKS BEFORE IT INVITES (QA delta, Q-D3). Every frame a pull
    sends lands on THIS device and is authorised here against the invited peer's own
    member row (``authorizer.Authorizer.check``), so a peer holding only ``drive``
    has all of them refused here. Before this check that refusal was produced where
    nothing was waiting for it: the invite went out, the peer's first ask was refused
    at t+0.4 s, and the user was told 31.77 s later that the move "did not finish in
    time" with the advice to ask again — advice no retry can satisfy, because a
    capability is a decision and asking again gets the same answer. Measured on two
    real devices, the peer admitted ``drive``.

    ``link.role_capabilities()`` is the SAME row the authoriser decides on, resolved
    from the current member record rather than captured at admission (see
    ``PeerLink.role_capabilities``), so this cannot refuse a move the authoriser would
    have admitted. It is a pre-check and not a second guard: what it removes is the
    WAIT, never the decision, which stays in the authoriser.

    THE COMMAND IN THE REMEDY NAMES THE DEVICE **ID**, and that is not cosmetic (Aida
    round 2, finding 1): ``lop network member grant`` takes an id — ``cli._cmd_member_caps``
    passes ``args.device`` straight to ``set_member_capabilities``, which matches
    ``record.member(device_id)`` — while the name/tail resolver
    (``cli._resolve_device``) is wired into ``credential share`` and not into this verb.
    Measured through the real handler with a peer named ``laptop``: the name form
    answers rc=1 ``laptop is not an active member of …`` and grants nothing, the id form
    answers rc=0. So the advice prints the id and the sentence keeps the NAME as prose,
    which is the one distinction that makes the remedy runnable.
    """
    if "move" in link.role_capabilities():
        return None
    return _move_refusal(
        session_id,
        "not_authorised",
        f"{label} may not take sessions from this device (it does not hold the 'move' "
        f"capability here), so {session_id} was not offered to it. Grant it with "
        f"`lop network member grant <network> {device_id} move` if that was the intent.",
    )


def _offload(
    server: "RelayServer",
    session_id: str,
    *,
    to: str,
    keep: bool,
    wait_s: float,
    engage_on_arrival: bool = False,
    no_engage_on_arrival: bool = False,
    queue: bool = False,
    request_id: str = "",
    drop_session_roles: bool = False,
    working_set: dict[str, Any] | None = None,
) -> SessionMoveResult | SessionMoveRefusal:
    """``--to <peer>``: this device owns the session and asks the peer to pull.

    THE INVITE PHASE, and why it is not a push (§1.1): a push-shaped second path
    would double the copy code and its verification. ``O`` asks ``D`` to "pull this
    from me"; ``D`` acks and runs the SAME destination flow a recall runs. What
    this side then watches is its OWN durable progress — the journal it wrote and
    the tombstone it will write — because asking the destination would be a request
    over the link this device may be serving, and because the phases it must report
    are the ones it can prove.
    """
    from local_operator.network.types import MeshRefusal

    try:
        _validated_session_id(session_id)
    except MeshRefusal as exc:
        return _move_refusal(session_id, "bad_request", str(exc))
    if not _owned_here(server, session_id):
        if (Path(server.root) / "sessions" / session_id).is_dir():
            return _move_refusal(
                session_id,
                "not_owner",
                f"{session_id} is not this device's to move; run this from the device that "
                "holds it" + _tombstone_recovery_clause(server, session_id),
            )
        return _move_refusal(
            session_id,
            "third_device",
            f"{session_id} does not live on this device, so it cannot be moved FROM here; "
            "run this from the device that holds it"
            + _tombstone_recovery_clause(server, session_id),
        )
    try:
        target_device, target_name = _resolve_typed_peer(server, to)
    except Moved as refusal:
        return _move_refusal(session_id, refusal.code or "unreachable", refusal.message)
    if target_device == server.identity.device_id:
        return _move_refusal(
            session_id,
            "already_local",
            f"{session_id} is already on this device, so nothing was moved",
        )
    # A HANDOFF THIS DEVICE IS ALREADY HOLDING IS ANSWERED HERE, BEFORE ANY DIAL.
    # It is this device's own durable journal, so its legibility must not depend on
    # the link: through the destination it came back only after four asks over one
    # link, and a link lost on the way read "that device is unreachable" for a
    # session parked at ``phase: prepared`` HERE (see _handoff_in_progress_refusal).
    # Same reconcile, same code, same sentence as the round trip; ``--wait`` never
    # re-probes ``in_progress`` (only ``busy``), so answering it early loses nothing.
    # The session-roles gate answers FIRST on the round trip (_source_prepare), so a
    # session it would refuse is left to that path rather than reordered here.
    try:
        roles_block = bool(_session_role_definitions(server.root, session_id)) and not (
            drop_session_roles
        )
    except _SessionRolesUnreadable:
        roles_block = True
    if not roles_block:
        held = _handoff_in_progress_refusal(server, session_id)
        if held is not None:
            return _move_refusal(session_id, "in_progress", str(held["message"]))
    # THE WORKING-SET GATE, HERE AND FIRST (design §4 P1, §11.1). This device is the
    # owner, so it can answer without dialling: a non-empty manifest the user did not
    # confirm (or confirmed for a different scope or device) is refused before the
    # destination is even asked, with the manifest on the refusal for the surface to
    # render. ``target_device`` is the id this relay resolved from its own member
    # table — the authenticated destination the digest binds to. The source prepare
    # runs the same gate again (P1 + P3 on the quiescent tree), which is the check an
    # older inviter or a third party cannot skip.
    offload_consent = _consent_frame(working_set)
    offload_workset: dict[str, Any] | None = None
    if keep:
        refused_keep, offload_workset = _workset_keep_gate(
            server,
            session_id,
            to_device=target_device,
            to_name=target_name,
            consent=offload_consent,
        )
        if refused_keep is not None:
            return _move_refusal(
                session_id,
                str(refused_keep["code"]),
                str(refused_keep["message"]),
                working_set=refused_keep.get("working_set"),
            )
    else:
        refused_ws, offload_workset = _workset_gate(
            server,
            session_id,
            to_device=target_device,
            to_name=target_name,
            consent=offload_consent,
        )
        if refused_ws is not None:
            _record_promise(
                server, session_id, refused_ws.get("working_set"), to_device=target_device
            )
            return _move_refusal(
                session_id,
                str(refused_ws["code"]),
                str(refused_ws["message"]),
                working_set=refused_ws.get("working_set"),
            )
    try:
        link = _link_for_move(server, target_device, target_name)
    except Moved as refusal:
        return _move_refusal(session_id, "unreachable", refusal.message)
    if offload_consent["decisions"] and _peer_predates_worksets(link):
        # It would drop the answers from the prepare it sends back, and the user would be
        # asked the same question again after answering it.
        who = target_name or target_device
        return _move_refusal(
            session_id,
            "working_set_unsupported",
            f"{who} runs an older lop that cannot pass on your answers about these folders, "
            f"so nothing was moved; update lop on {who}, then try again",
            working_set={
                "state": "unsupported",
                "update_device": {
                    "device_id": target_device,
                    "name": target_name,
                    "role": "destination",
                },
            },
        )
    progress = progress_for(server)
    # ONE TOKEN PER ATTEMPT (R4-1): the refusal that ends this wait must be the one
    # THIS invite produced. The token travels with the invite and comes back on the
    # refused frame, so a sentence remembered from an earlier try answers nothing
    # here (``_Progress.begin_attempt``).
    attempt = progress.begin_attempt(session_id)
    # THE PRE-CHECK SITS BELOW THE BOOKKEEPING, not above it (Aida round 2, finding 3):
    # every other exit from this function has already cleared the session's in-memory
    # phases and refusal, and an early return that skipped that would be the one path
    # leaving a stale refusal on a session this device never asked about.
    blocked = _peer_may_not_take(
        link, session_id, device_id=target_device, label=target_name or target_device
    )
    if blocked is not None:
        return blocked
    # Read the authenticated hello/challenge advert on the very link that will
    # carry the invite, not pairing or member records: reconnecting (including
    # after a downgrade) gets a new handshake, so no old yes carries forward.
    # net_definitions state is admin-gated; reading it here would impose admin
    # on a move-authorized peer. Neither authorization check is changed.
    # Silence is not consent: no advert on this link fails closed. Admission
    # proves "cannot participate" without the advert; the wait proves "not
    # credited" without the matching echo. Neither stands in for the other.
    from local_operator.network.wire import SESSION_MOVE_ATTEMPT_V1

    if SESSION_MOVE_ATTEMPT_V1 not in link.capabilities:
        return _move_refusal(
            session_id,
            "peer_cannot_confirm_attempts",
            f"{target_name or target_device} does not advertise move attempt token support. "
            "Upgrade that peer to a version that advertises move attempt token support, "
            "or move the session to a device that advertises support.",
        )
    # NOTHING IS APPLIED ON THE DESTINATION BEFORE THIS INVITE (review round 4,
    # R4-2). The invite is not authority to install anything there — not roles or
    # teams, and not the standing-instructions singleton either: "the empty
    # selectors only install instructions today" is an argument about the current
    # arguments, not about the mechanism, and ``definitions.apply_bundle`` is that
    # mechanism. Independent reconciliation owns those writes, and arrival checks
    # the destination's RECORDED authority before the copy is admitted.
    transport = LinkTransport(server, link, session_id)
    # THE CARRY IS READ FROM THIS DEVICE'S OWN STAMP OR ITS SAVED MODE, and it has
    # to be: the source holds the session, so the source is the only device that can
    # say whether the session was created with accepted full-auto authority OR runs
    # unattended on this device by the operator's own standing choice
    # (``tool_approval_mode: auto``). Two halves, one bit:
    #
    # * the STAMP records authority accepted at the door (a create or a move here
    #   under an accepted ``unattended`` request);
    # * the SAVED MODE covers the sessions that never went through such a door —
    #   "a moved auto session stays auto on the node" (design §6 defect 2): a
    #   session running with no routine re-prompts HERE must keep doing so THERE,
    #   and the read goes through the ONE derivation a session started here would
    #   resolve (``session_factory.saved_tool_approval_is_auto`` →
    #   ``ConfigManager.tool_approval_decision``, the same seam the headless gate and the spawned
    #   handles seed from), so the carry cannot drift from the mode this device
    #   actually applies. Its ONE stated gap: a LIVE session's gate can also be
    #   pinned per session (an explicit ``--yolo``, or ``/approvals`` typed in the
    #   session), and those pins live only inside the runtime process — no surface
    #   reachable from the relay reads them, so a pin without the saved mode travels
    #   as off. Everything the carry asks for is still only a REQUEST at the
    #   destination: the stamp is a carry, never the authority, and the destination
    #   re-checks its own ``unattended`` grant for this device at every engage
    #   (``serving._carried_auto_authority``) — a revoked grant takes effect there,
    #   which is what bounds trust.
    #
    # It travels with the invite (below) because the step it configures — the
    # destination's runtime construction — runs there. A MISSING key reads as off at
    # the destination: an older source sends none and an older destination ignores
    # it, both default-off.
    from local_operator.session.placement import read_stamp

    _stamp_here = read_stamp(server.root, session_id)
    _unattended = bool(_stamp_here is not None and _stamp_here.unattended)
    if not _unattended:
        from local_operator.session_factory import saved_tool_approval_is_auto

        _unattended = saved_tool_approval_is_auto(server.root)
    # THE MONITORS NOTICE'S ONE INPUT, READ HERE BECAUSE THE COMMIT BELOW DELETES THE
    # INDEX IT LIVES IN: how many monitors THIS device holds for the session. One small
    # file read (``carry.monitor_count``), and it feeds the up-front half of the carry
    # contract on the receipt — a monitor's observations are device-local, so a move
    # re-baselines them (see ``MoveCarryBlock``: what does not travel is the state).
    from local_operator.network import carry

    monitors_here = carry.monitor_count(server.root, session_id)
    try:
        accepted = transport.ask(
            {
                "op": "net_session_move",
                "phase": "invite",
                "session_id": session_id,
                "keep": keep,
                # THE ATTEMPT THIS INVITE BELONGS TO (R4-1), echoed back on any
                # refusal this move produces: without it the owner can only guess
                # which attempt a sentence answers, and guessing wrong ends a fresh
                # attempt with an old refusal. The live advert was required at
                # admission; only the matching echo can confirm this attempt.
                "attempt": attempt,
                # THE OWNER'S WAIT TRAVELS WITH THE INVITE: the re-probe happens
                # where the busy answer is produced (the destination's loop), so
                # a ``--wait`` that stops at this device is a promise nobody keeps.
                "wait_s": wait_s,
                # ... AND SO DOES THE ENGAGE, for exactly the same reason: the runtime
                # is started by the device that adopts the conversation, which is the
                # one this frame is addressed to. SENT ON EVERY INVITE, never only when
                # true: the key is present whatever its value, and a MISSING key reads as
                # off — the older-peer half of the contract, which is what
                # ``request_move`` sends the same field for on the way in.
                "engage_on_arrival": engage_on_arrival,
                "no_engage_on_arrival": no_engage_on_arrival,
                # THE QUEUE REQUEST, carried to the destination because the step it
                # configures runs on the SOURCE through the destination's prepare
                # frame: the pull IS how the source learns of a queued move from
                # this route (`_source_prepare` records the intent). Absent reads
                # False for an older peer.
                "queue": bool(queue) and not keep,
                "request_id": request_id,
                # LOH-9 S2: the step it configures (the source's role-definition
                # gate) runs on the SOURCE, so the flag must travel with the
                # invite — the destination folds it into its prepare.
                "drop_session_roles": bool(drop_session_roles),
                # The working-set consent, for the same reason: the gate that reads
                # it is the source prepare the destination's pull triggers.
                "working_set": offload_consent,
                "to_device": target_device,
                # THE SESSION'S AUTO AUTHORITY TRAVELS WITH THE INVITE, for the same
                # reason as the two fields above: the runtime it would be applied at
                # is constructed on the device this frame is addressed to. Sent on
                # every invite so the key's presence does not depend on a boolean.
                "unattended": _unattended,
            }
        )
    except Moved as refusal:
        return _move_refusal(session_id, refusal.code or "unreachable", refusal.message)
    new_id = str(accepted.get("new_session_id") or "")
    budget = move_bound_s(wait_s, keep=keep)
    outcome, refusal = _await_own_progress(
        server,
        session_id,
        budget=budget,
        invited=target_device,
        attempt=attempt,
        running=(
            (lambda: _handoff_running(server, session_id)) if offload_consent["confirm"] else None
        ),
    )
    if outcome == "queued":
        # THIS DEVICE (the source) QUEUED IT (design note §5.4): the pull ran, the
        # prepare answered "queued", and the durable intent now lives here. Read
        # the record back for the receipt rather than inventing a placeholder — it
        # was written before the answer went out.
        from local_operator.network import move_queue

        queued_record = move_queue.payload(move_queue.read_record(server.root, session_id)) or {}
        return _queued_receipt(
            session_id,
            queued_record,
            keep=keep,
            from_block=_own_block(server),
            to_block=_device_block(server, target_device, target_name),
            root=server.root,
        )
    if outcome == "done":
        phases = _move_phases(server, session_id)
        # THE HISTORY IS RENDERED, NEVER DRESSED UP (the false-success fix, 2026-09-29).
        # A done outcome with nothing on disk or in memory is an INCONSISTENT state:
        # ``_source_done`` notes ``done`` in memory BEFORE it signals, so the record
        # cannot be empty unless the bookkeeping lost the move. What it must not do is
        # INVENT the missing steps — the old fallback read an EMPTY list as
        # ``prepared`` + ``committed`` and reported instant success for a move that
        # never ran (live 2026-09-29: two stamps 3.8 µs apart under a ``committed``).
        # ``done`` is the one phase the completion signal itself attests; the steps
        # before it are not fabricated.
        if not phases:
            phases = [{"phase": "done", "at": time.time()}]
        if str(phases[-1]["phase"]) not in MOVE_OPENABLE_PHASES:
            phases.append({"phase": "done", "at": time.time()})
        # ``cast`` because the document is assembled field by field and pyright
        # cannot narrow a literal to the contract's TypedDict: the shape is pinned by
        # `test_the_session_move_contract_is_frozen` and parsed by the TUI (slice V).
        result_doc: dict[str, Any] = {
            "ok": True,
            "session_id": session_id,
            "new_session_id": new_id or session_id,
            "mode": "keep" if keep else "move",
            "from_device": _own_block(server),
            "to_device": _device_block(server, target_device, target_name),
            "phase": str(phases[-1]["phase"]),
            "phases": phases,
            # The SOURCE's own commit is what this receipt reports (the destination
            # ran the pull), so reaching the done outcome with a committed phase is
            # the completed state — an ordinary offload that reached here. A queued
            # one returned above with ``in_progress``.
            "state": "completed",
        }
        # THE CARRY, MERGED ON THIS SIDE (§ ``MoveCarryBlock``): the destination's half
        # arrived on the ``done`` frame — wakes carried plus the supervisor's verified
        # state, including the LOUD fallback when it is not running — and this side adds
        # the monitor half from its own count (``monitors_here``, read before the
        # commit). Older peers may send none; the source names that fallback.
        from local_operator.skills.manifest import (
            skill_transfer_receipt,
            skill_transfer_status,
        )

        carry_block = progress.carry(session_id) or {}
        # An older destination completes without this additive field. Move
        # completion alone confirms neither a pin nor a local routing decision.
        reported = skill_transfer_status(carry_block.get("skill_selection"))
        carry_block["skill_selection"] = skill_transfer_receipt(reported or "unconfirmed")
        if monitors_here > 0:
            carry_block.setdefault("monitors", monitors_here)
            carry_block["monitors_notice"] = carry.monitors_notice(monitors_here)
        if carry_block:
            result_doc["carry"] = carry_block
        subagents = progress.subagents(session_id)
        if subagents is not None:
            result_doc["subagents"] = subagents
        if offload_workset is not None:
            ws_answer = progress.workset(session_id, from_device=target_device)
            if ws_answer is not None or progress.workset_sent(session_id, to_device=target_device):
                # THE FILES WERE SENT (the prepare bound them and this device
                # committed): the receipt reports the DESTINATION's answer, or
                # "outcome unknown — check there", never this device's pre-invite
                # block, which read as "stayed" (#4245). Whether files travel is
                # decided at the prepare, after this block was computed.
                from local_operator.network import workset_move

                offload_workset = workset_move.source_receipt(
                    offload_workset,
                    ws_answer,
                    sent_digest=str(offload_consent.get("confirm") or ""),
                )
            result_doc["working_set"] = offload_workset
        # WHAT THIS DEVICE ASKED THE DESTINATION TO DO ON ARRIVAL (UI #1978 QA Q-1).
        # The engage is the destination's post-``done`` work and its outcome is never
        # sent back (by design: ``done`` must not wait on a runtime spawn), so an
        # offload's ``engagement`` stays absent = outcome unknown — never a faked
        # ``engaged``. Without this block a surface read that absence as "nothing is
        # running there", which is false for an ACTIVE move the destination resumes by
        # default. The rule mirrors the destination's own (``_destination_move``:
        # ``auto_resume = arrival_active and not keep and not no_engage_on_arrival``,
        # engage when that or ``engage_on_arrival``), fed by the reading this device's
        # prepare took and sent. A REQUEST receipt: an older destination that ignores
        # ``arrival_active`` would not resume, and this side cannot tell.
        arrival_was_active = progress.arrival_active(session_id)
        resume_reason = (
            "active"
            if arrival_was_active and not keep and not no_engage_on_arrival
            else "asked" if engage_on_arrival else ""
        )
        if resume_reason:
            result_doc["resume_requested"] = {
                "reason": resume_reason,
                "session_id": new_id or session_id,
            }
        return cast(SessionMoveResult, result_doc)
    phases = _move_phases(server, session_id)
    reached = phases[-1]["phase"] if phases else None
    if outcome == "committed":
        # THE COMMIT HAPPENED HERE AND THE HANDOFF DID NOT FINISH (QA round 1, Q1).
        # This device retired its copy on the destination's ``ready`` — the copy was
        # verified, which is what the commit means — and the destination then never
        # confirmed the promote. What the user needs is not a success line but the
        # facts only this device has: the id left here, and the two states a missing
        # confirmation can be, with the one check that tells them apart. The answer is
        # a REFUSAL with ``changed: true`` on purpose: from here the move is unfinished,
        # and a front end that branched on ``ok`` would open a session that may not be
        # on the other device yet.
        #
        # BOTH STATES ARE NAMED, BECAUSE THIS SIDE CANNOT TELL THEM APART (QA round 2,
        # Q1). No ``done`` frame means EITHER that the destination promoted and the frame
        # was lost, OR that it died before promoting and its verified bytes are still in
        # staging. The sentence used to assert the second — "its verified copy is in that
        # device's ``network/staging/<id>``" — in both, which names a directory that is
        # EMPTY after a promote: measured 2026-09-27 on the two-device rig with the
        # promote rename frozen so the frame is lost, staging was 0 bytes, the
        # destination listed the conversation with its transcript, and the verb the
        # sentence named answered ``already_local``. So the reader is handed the check
        # that decides the state — the destination's own listing — and the verb is named
        # only INSIDE the branch it can act on: on the promoted side it is a no-op by the
        # time it can run (the destination adopts the copy on restart and answers
        # ``already_local``).
        return _move_refusal(
            session_id,
            "unconfirmed",
            f"{session_id} was handed to {target_name or target_device} and this device "
            "has retired its copy, but that device never confirmed it as a conversation; "
            f"check that device's listing first. If {session_id} is there, the move "
            "finished and only its confirmation was lost. If it is not there, its "
            f"verified copy is in that device's `network/staging/{session_id}`, and "
            f"`lop sessions move {session_id} --to local` THERE adopts it",
            phase_reached=reached,
            changed=True,
        )
    if refusal is not None:
        # THE DESTINATION REFUSED, so this is a DEFINITE outcome and not a deadline:
        # the sentence is the refusing device's own (this side never saw the guard
        # that fired, and a paraphrase would be a second sentence table for one
        # condition — §8.2), and the wait ended when it arrived rather than at the
        # budget (QA round 1, Q4a). ``changed`` is read from THIS device's own phases
        # by the same rule the deadline path below uses: the refusal is about whether
        # a retry is safe, and only the disk this device holds can answer that.
        code, message = refusal
        refused_workset: dict[str, Any] | None = None
        if code == "working_set_transfer_failed":
            refused_workset = progress.take_notice(session_id)
        if code in WORKSET_REFUSAL_CODES:
            # The source prepare's P3 refused (the scope changed during the retire's
            # wait). The refusal crossed two hops as code + sentence only, and this
            # device IS the owner, so the fresh manifest is recomputed here.
            refused_workset = _workset_block(
                server, session_id, to_device=target_device, to_name=target_name
            )
        return _move_refusal(
            session_id,
            code,
            message,
            phase_reached=reached,
            changed=bool(reached and reached != "prepared"),
            working_set=refused_workset,
        )
    deadline_code = (
        "move_attempt_unconfirmed" if outcome == "move_attempt_unconfirmed" else "deadline_exceeded"
    )
    if keep:
        return _move_refusal(
            session_id,
            deadline_code,
            f"{target_name or target_device} is still copying {session_id}"
            + (f" as {new_id}" if new_id else "")
            + ". Nothing on this device changed, and asking again would make another copy.",
            phase_reached=reached,
            changed=True,
        )
    who = target_name or target_device
    if reached != "committed" and _handoff_running(server, session_id):
        # NOT "NOTHING HAPPENED": it is happening. The wait ended, the move did not.
        return _move_refusal(
            session_id,
            deadline_code,
            f"the move of {session_id} to {who} is still running and may finish by itself, so "
            f"do not start it again. When `lop sessions --peer {who} --all` lists it, it is done",
            phase_reached=reached,
            working_set={
                "state": "still_running",
                "session_id": session_id,
                "destination": {"device_id": target_device, "name": target_name},
            },
        )
    # Read now, not assumed: a move can finish between the last look and this sentence.
    held = (Path(server.root) / "sessions" / session_id).is_dir()
    return _move_refusal(
        session_id,
        deadline_code,
        f"{who} did not finish taking {session_id} in time. "
        + (
            "This device has already committed the handoff, so ask again rather than "
            "retrying from scratch."
            if reached == "committed"
            else (
                "Nothing was deleted: this device still holds the conversation."
                if held
                else f"This device no longer holds the conversation; look for it on {who}."
            )
        ),
        phase_reached=reached,
        changed=bool(reached and reached != "prepared") or not held,
    )


def _handoff_running(server: "RelayServer", session_id: str) -> bool:
    """Whether this device is handing ``session_id`` over right now: its prepare (the
    folder checks and the snapshots) is executing, or the journal holds an unfinished
    handoff, which the link that owns it releases when it closes."""
    from local_operator.session.placement import handoff_in_flight

    if progress_for(server).is_working(session_id):
        return True
    try:
        entry = handoff_in_flight(server.root, session_id)
    except Exception:  # noqa: BLE001 — an unreadable journal refuses elsewhere
        return False
    return isinstance(entry, dict) and str(entry.get("role") or "source") == "source"


def _await_own_progress(
    server: "RelayServer",
    session_id: str,
    *,
    budget: float,
    invited: str = "",
    attempt: int | None = None,
    running: Callable[[], bool] | None = None,
) -> tuple[str, tuple[str, str] | None]:
    """Wait for this device's own side of an invited move to reach ``done``.

    Watches the DURABLE facts (the journal and the tombstone) rather than asking
    anybody: the invite's whole design is that the destination drives, so the only
    thing the source can honestly report is what its own files say.

    FOUR OUTCOMES, and the middle two are why this returns a word rather than a
    bool (QA round 1, Q1, plus the queue). ``"done"`` is the destination's frame
    that says it PROMOTED, which is the only answer that means the conversation is
    openable there. ``"committed"`` is this device having retired its copy and
    tombstoned the id to a peer that never confirmed: the bytes are in that peer's
    staging and the move is unfinished. ``"queued"`` is the SOURCE having accepted
    a queued move (``--queue``): the intent is durable on this device and the copy
    has not started, so the caller renders the queue's receipt rather than either
    of the other two claims (design note §5.4; the marker is noted by
    ``_source_prepare``'s enqueue branch, in this process). ``"none"`` is nothing
    happened here. Answering ``committed`` as if it were ``done`` is how a receipt
    came to claim a finished move for a conversation the destination never opened —
    measured on the two-device rig 2026-09-27: with the receiver SIGKILLed after
    its ``ready`` (so the owner commits) the answer was ``phase: done`` for an id
    that was then on NO device's listing, with its only copy in staging.

    THE TOMBSTONE NO LONGER ENDS THE WAIT BY ITSELF — it starts the confirmation
    window the bound already carries: ``move_bound_s`` is ``wait_s +
    OFFLOAD_CONFIRM_WAIT_S``, so the last ``OFFLOAD_CONFIRM_WAIT_S`` of the budget IS
    the window for the destination's ``done``, and a wait that returned at the
    tombstone never spent it. A ``done`` frame that is merely LOST therefore costs the
    window rather than the budget, and the healthy path is unchanged: the frame
    arrives in milliseconds and ends the wait immediately.

    THE ONE THING DISK CANNOT SAY is that the destination REFUSED — a refusal writes
    nothing here, so a wait that only watched files sat out its whole budget and then
    reported an unknown outcome for a move that never started (QA round 1, Q4a:
    60 s spent on a refusal that arrived in 3 ms). That device reports it over the
    link (``_source_refused``), and the second half of this return value is that
    answer, noticed within one poll (0.2 s).

    ``invited`` names the device this move was invited to, so a refusal can only end
    the wait it belongs to. A refusal is consulted ONLY while nothing has committed
    here, because a handoff that committed has an answer a late refusal must not
    overwrite. Before commit, an expired tokenized wait reports its own named
    refusal, not a purported answer from the invited device.

    ``running`` (a move that sends files): past the budget the wait goes on while it says
    the handoff is under way, up to ``OFFLOAD_RUNNING_WAIT_S`` more.
    """
    deadline = time.monotonic() + max(0.0, budget)
    longest = deadline + (OFFLOAD_RUNNING_WAIT_S if running is not None else 0.0)
    progress = progress_for(server)
    committed_at: float | None = None
    while True:
        if progress.wait_for(session_id, "queued", 0.0):
            # THE SOURCE QUEUED IT (design note §5.4): the intent is durable here
            # and the copy has not started — a DISTINCT word, so the caller
            # renders the queued receipt rather than claiming a finished move or
            # reporting that nothing happened. Non-blocking: the marker is set by
            # ``_source_prepare`` in this same process before the pull's answer
            # was written, so there is no race to lose.
            return "queued", None
        if progress.wait_done(session_id, attempt, 0.05 if committed_at else 0.2):
            return "done", None
        now = time.monotonic()
        if committed_at is None:
            if _tombstone(server.root, session_id):
                committed_at = now
            else:
                # SCOPED TO THIS ATTEMPT (R4-1): the caller's token, so a refusal
                # that answered an earlier try cannot end this wait.
                refusal = progress.refusal(session_id, from_device=invited, attempt=attempt)
                if refusal is not None:
                    return "none", refusal
                if now >= deadline and not (now < longest and running is not None and running()):
                    # The deadline is local evidence, not a refusal from the peer:
                    # neither an unattributed nor a different attempt's outcome
                    # can confirm this wait or decide its refusal code.
                    return ("move_attempt_unconfirmed" if attempt is not None else "none"), None
                continue
        # Committed, now or earlier: hold the confirmation window, then answer. A move that
        # was waited for past its budget commits late, so its window runs from the commit;
        # measured from the start it would already be over.
        if now >= min(longest, committed_at + OFFLOAD_CONFIRM_WAIT_S):
            return "committed", None


def _recover_from_replica(
    server: "RelayServer", session_id: str
) -> SessionMoveResult | SessionMoveRefusal:
    """``--from-replica``: a new-id fork of the last synced copy (§1.6, §6.5)."""
    from local_operator.network import sync as sync_mod
    from local_operator.network import tree_move

    try:
        promoted = sync_mod.promote_replica(server.root, session_id)
    except sync_mod.SyncRefused as refusal:
        return _move_refusal(session_id, refusal.code, refusal.message)
    return cast(
        SessionMoveResult,
        {
            "ok": True,
            "session_id": session_id,
            "new_session_id": promoted["session_id"],
            "mode": "keep",
            "from_device": _device_block(server, str(promoted.get("owner_device") or "")),
            "to_device": _own_block(server),
            "phase": "committed",
            "phases": [
                {"phase": "prepared", "at": time.time()},
                {"phase": "committed", "at": time.time()},
            ],
            "recovered": True,
            # Always true, whether or not the session had any: a replica does not
            # record subagents, so this device cannot tell.
            "carry": {tree_move.NOTICE_CARRY_KEY: tree_move.recovery_notice()},
            # A replica promote is a new-id COPY of bytes this device holds; the
            # source was never asked to retire anything, so nothing is in flight.
            "state": "completed",
        },
    )


def _resolve_typed_peer(server: "RelayServer", target: str) -> tuple[str, str]:
    """A peer NAME or id as typed on the command line, resolved to an id.

    ``server._resolve_peer`` is the mesh's own resolver (it refuses an ambiguous
    name rather than guessing), and this maps its ``MeshRefusal`` into this
    module's refusal channel so the CLI has one error shape to render.
    """
    from local_operator.network.types import MeshRefusal

    try:
        device_id = server._resolve_peer(target)  # noqa: SLF001
    except MeshRefusal as refusal:
        raise Moved(refusal.code, refusal.sentence) from refusal
    return device_id, server._member_name(device_id)  # noqa: SLF001


def local_lifecycle_handler(server: "RelayServer") -> Any:
    """The ``session_lifecycle`` local op: archive/restore/delete on a peer."""

    def _handle(frame: dict[str, Any]) -> dict[str, Any]:
        action = str(frame.get("action") or "")
        session_id = str(frame.get("session_id") or "")
        peer = str(frame.get("peer") or "")
        confirmed = bool(frame.get("confirmed"))
        if action not in ("archive", "unarchive", "delete"):
            return {
                "ok": False,
                "code": "unknown_action",
                "message": f"this build does not know the action {action!r}",
                "session_id": session_id,
            }
        try:
            device_id, name = _resolve_typed_peer(server, peer)
        except Moved as refusal:
            return {
                "ok": False,
                "code": refusal.code,
                "message": refusal.message,
                "session_id": session_id,
            }
        try:
            link = _link_for_move(server, device_id, name)
        except Moved as refusal:
            return {
                "ok": False,
                "code": "unreachable",
                "message": refusal.message,
                "session_id": session_id,
            }
        request: dict[str, Any] = {
            "op": "net_session_lifecycle",
            "action": action,
            "session_id": session_id,
            "confirmed": confirmed,
        }
        if action == "archive":
            request["archived"] = True
        elif action == "unarchive":
            request["archived"] = False
        try:
            detail = LinkTransport(server, link, session_id).ask(request)
        except Moved as refusal:
            return {
                "ok": False,
                "code": refusal.code or "unreachable",
                "message": refusal.message,
                "session_id": session_id,
            }
        if detail.get("refused"):
            return {
                "ok": False,
                "code": str(detail.get("code") or "session_lifecycle_refused"),
                "message": str(detail.get("message") or "the owner refused that"),
                "session_id": session_id,
                **{
                    key: value
                    for key, value in detail.items()
                    if key not in ("refused", "code", "message")
                },
            }
        return dict(detail)

    return _handle


def local_receipt_handler(server: "RelayServer") -> Any:
    """The ``session_receipt`` local op: clear one read receipt on its owner.

    The same three-step shape as ``local_lifecycle_handler`` beside it: resolve
    the peer the caller typed, dial its link, ask ``net_session_receipt``. The
    receipt's own verdicts (superseded / unknown token) are documents inside the
    ack; a genuinely refused frame crosses as this module's ``Moved``.
    """

    def _handle(frame: dict[str, Any]) -> dict[str, Any]:
        session_id = str(frame.get("session_id") or "")
        token = str(frame.get("token") or "")
        peer = str(frame.get("peer") or "")
        try:
            device_id, name = _resolve_typed_peer(server, peer)
        except Moved as refusal:
            return {
                "ok": False,
                "code": refusal.code,
                "message": refusal.message,
                "session_id": session_id,
            }
        try:
            link = _link_for_move(server, device_id, name)
        except Moved as refusal:
            return {
                "ok": False,
                "code": "unreachable",
                "message": refusal.message,
                "session_id": session_id,
            }
        request: dict[str, Any] = {
            "op": "net_session_receipt",
            "session_id": session_id,
            "token": token,
        }
        if frame.get("human") is True:
            request["human"] = True
        try:
            detail = LinkTransport(server, link, session_id).ask(request)
        except Moved as refusal:
            return {
                "ok": False,
                "code": refusal.code or "unreachable",
                "message": refusal.message,
                "session_id": session_id,
            }
        if detail.get("refused"):
            return {
                "ok": False,
                "code": str(detail.get("code") or "session_receipt_refused"),
                # Name the device rather than a bare "the owner": this sentence
                # is composed next to the device's own name, and an
                # antecedentless "owner" reads as a second party (design round
                # 1, D4).
                "message": str(detail.get("message") or f"{name or device_id} did not clear it"),
                "session_id": session_id,
            }
        return dict(detail)

    return _handle


# ---------------------------------------------------------------------------
# The CLI's entry points
# ---------------------------------------------------------------------------


def request_move(
    session_id: str,
    *,
    to: str,
    keep: bool = False,
    wait_s: float = 0.0,
    root: Path | None = None,
    from_replica: bool = False,
    engage_on_arrival: bool = False,
    no_engage_on_arrival: bool = False,
    queue: bool = False,
    drop_session_roles: bool = False,
    confirm_working_set: str = "",
    without_working_set: bool = False,
    dry_run: bool = False,
    consent_surface: str = "",
    folder_decisions: Mapping[str, str] | None = None,
) -> SessionMoveResult | SessionMoveRefusal | MoveDryRun:
    """Move (or with ``keep``, copy) ``session_id`` to the device named by ``to``.

    ``to`` is a peer name or device id, or ``"local"`` to recall a session to this
    device. ``wait_s`` re-polls a busy source every 5 s for up to that long
    (``--wait N``). Returns one of the two contract shapes above and never raises
    for a refusal.

    ``engage_on_arrival`` asks the DESTINATION to start the conversation's runtime as
    soon as the copy lands, so it is live there without a first prompt (the engage is
    a separate act on a move that has already committed; see
    ``_arrival_engagement``). Default off, and it changes nothing when off.

    ``queue`` asks the SOURCE to accept the move of a busy session as a durable
    QUEUED move (design note §5.4) instead of refusing: the owner holds the intent,
    waits for its writer's next safe point, announces attached clients, and runs the
    copy itself. The receipt reports phase ``queued`` with the record in its
    ``queue`` block, and the move continues even after this CLI exits. Its request
    id is minted HERE and travels with the request, so a retried command is the same
    request rather than a second queue entry. Ignored with ``keep`` (a copy does not
    retire the source, so it has no safe point to wait for).

    RUN THROUGH THIS DEVICE'S RELAY, not by opening a peer link here: the relay
    owns the links and is the only process that speaks the mesh, and a second
    implementation of the protocol in a CLI would be a second thing to get wrong.
    A missing relay is a REFUSAL naming the remedy, never a silent no-op.

    THE WORKING SET (docs/design/move-working-set.md §11.1). ``dry_run`` asks the
    owner for the session's git working set and moves nothing: the answer is
    ``{ok: True, dry_run: True, confirmation_required, working_set}``. A move whose
    working set is non-empty is refused ``working_set_unconfirmed`` (with the manifest)
    unless it carries ``confirm_working_set`` — the ``working_set.scope_digest`` the
    user was shown — or the explicit ``without_working_set`` "leave it behind".
    ``folder_decisions`` maps each folder reported ``unclear`` to ``take`` or ``leave``;
    without an answer for every one the move is refused ``working_set_unclear``.
    v1 has NO opt-in for history secrets (security ruling, 2026-11-18): a worktree
    whose unpushed history holds secret-shaped material is listed as withheld.
    """
    from local_operator.network import relay, store

    resolved = Path(root) if root is not None else None
    record = store.find_own_relay(resolved)
    if record is None:
        return _relay_refusal(session_id, "relay_unavailable", _relay_message())
    # FAIL CLOSED ON A RELAY OLDER THAN THIS CLI (review R1, round 1). The relay is
    # a long-lived process that keeps the build it started with across an update,
    # and one that predates the working-set gate reads neither ``dry_run`` nor
    # ``working_set``: a preflight sent to it MOVED the conversation, ungated, away
    # from its worktrees. Same shape as ``_EXCLUSIVE_MOVE_CAPABILITY``: refuse, and
    # name the restart.
    #
    # EVERY GATED MOVE, NOT ONLY ONE CARRYING A DRY RUN OR A CONSENT (review R9,
    # round 2). Forwarding a plain move "because that relay always did" let the TUI
    # discard this refusal from its preflight and then send exactly that plain move:
    # on an offload the owner IS this stale relay, which has no gate, so the
    # conversation left its worktrees with no card and no warning — the loss the gate
    # exists to prevent. Two shapes are not gated and still go through: a ``keep``
    # copy (the source keeps everything) and a recovery (``from_replica`` promotes
    # bytes already on this disk; no owner's worktrees are involved, and a current
    # relay does not gate it either).
    consenting = bool(dry_run or confirm_working_set or without_working_set)
    gated = consenting or not (keep or from_replica)
    if gated and not _relay_serves_workset_gate(record):
        # A MOVE WITH NOTHING TO CARRY STILL GOES THROUGH (coordinator ruling, PR
        # #4241 merge gate): the stale relay's ungated move loses nothing when there
        # is no working set, so it moves exactly as it did before the gate. A consent
        # (``confirm``/``without``) can never be carried by that relay, so it stays
        # refused. The restart remedy is honest in this branch: it is THIS device's
        # relay that is older than this lop.
        offload = to != "local" and not from_replica
        recall = to == "local" and not from_replica
        consent_given = bool(confirm_working_set or without_working_set)
        root_dir = resolved if resolved is not None else _config_root()
        if offload and not consent_given and _nothing_to_carry_here(root_dir, session_id):
            if dry_run:
                # ANSWERED HERE, NEVER SENT (review M1, round 9): the stale relay reads
                # no ``dry_run`` and would run the preflight as a real move. This
                # device IS the offload's owner, so its own empty manifest is the
                # owner's answer — the same shape ``_workset_preflight_local`` gives —
                # and the TUI, which always dry-runs first, goes on to the plain move
                # below instead of stopping a chat-only ``/move`` on a restart remedy.
                return MoveDryRun(
                    ok=True,
                    dry_run=True,
                    session_id=session_id,
                    confirmation_required=False,
                    working_set={},
                )
            if queue:
                # NOT A QUEUED ONE (security S-1, round 9): emptiness is judged NOW,
                # but a queued move runs at the source's next safe point, inside a
                # relay with no gate — worktrees made in between would leave
                # unchecked. A queued offload keeps the restart refusal.
                return _relay_refusal(session_id, "relay_restart_required", RELAY_RESTART_MESSAGE)
        elif recall and not consenting and not queue:
            # A PLAIN RECALL IS FORWARDED, AS BEFORE THE GATE (review M1, round 9).
            # Emptiness cannot be read here (the owner is remote), but it need not
            # be: the stale relay's ``prepare`` carries no ``working_set`` key, and a
            # current owner reads that absence as an older destination
            # (``_workset_gate(consent_present=False)``) — an empty set moves, a
            # non-empty or unreadable one is refused ``working_set_unsupported``
            # before anything is retired. An owner older than the gate checks nothing
            # through a current relay either, so forwarding adds no exposure. Still
            # refused: a recall DRY RUN (that relay would run it as a real recall,
            # and this device cannot answer it without the owner) and a QUEUED recall
            # (its resume is not a path this build can prove re-runs the owner gate).
            pass
        else:
            return _relay_refusal(session_id, "relay_restart_required", RELAY_RESTART_MESSAGE)
    action = "recover" if from_replica else ("recall" if to == "local" else "offload")
    # THE CALLER'S OWN ENVELOPE IS THE RELAY'S BOUND PLUS ITS MARGIN, and both terms
    # come from ``move_hold_s`` so the two cannot drift: a caller that gives up FIRST
    # does not report a slow move, it reports ``relay_unavailable`` — "this device's
    # relay could not be asked" — while the relay is still working.
    #
    # THE TERM IS PER SHAPE, and the recall is why: a recall copies the transcript with
    # the DESTINATION running the copy, so it is bounded by ``KEEP_COPY_WAIT_S`` (300 s)
    # rather than the offload's 30 s confirmation window. Charging every shape the
    # offload's term made this caller give up at 130 s on a recall that was still
    # copying, and report ``relay_unavailable`` about work in flight.
    #
    # A RECOVERY (``from_replica``) IS NEITHER SHAPE and passes ``to=""``: it promotes
    # bytes already on this disk with no peer in the loop, so it keeps the confirm-sized
    # term it has always had rather than borrowing a copy's.
    hold = move_hold_s(
        wait_s,
        keep=bool(keep),
        to="" if from_replica else str(to),
        files=bool(confirm_working_set) and not keep and not from_replica,
    )
    timeout = max(60.0, MOVE_OP_DEADLINE_S + hold + MOVE_CONTROL_SLACK_S)
    reply = relay.control_request(
        record,
        "session_move",
        timeout=timeout,
        action=action,
        session_id=session_id,
        to=str(to),
        keep=bool(keep),
        wait_s=float(wait_s or 0.0),
        # SENT ON EVERY REQUEST, never only when true: the destination reads a missing
        # key and a false one the same way (off), and a frame whose shape depends on a
        # boolean is one a future reader has to prove is not load-bearing.
        engage_on_arrival=bool(engage_on_arrival),
        no_engage_on_arrival=bool(no_engage_on_arrival),
        # THE QUEUE FLAG, same contract, PLUS A REQUEST ID minted here — the
        # outbound half of the idempotence seam (`--queue` twice is one intent;
        # a second attempt after a failure gets a new id). Never sent with
        # ``keep``: the source ignores it there, and an honest frame does not
        # carry a flag the other end must know to disregard.
        queue=bool(queue) and not keep,
        request_id=(f"cli-{session_id}-{int(time.time() * 1000)}" if (queue and not keep) else ""),
        # THE EXPLICIT OPT-OUT FROM THE ROLE-DEFINITION GATE (LOH-9 S2). Sent on
        # every request, never only when true, so the frame's shape does not
        # depend on a boolean; absent on an older relay reads False.
        drop_session_roles=bool(drop_session_roles),
        # THE USER'S CONSENT, in the one wire spelling every hop forwards.
        working_set=_consent_frame(
            {
                "confirm": confirm_working_set,
                "without": bool(without_working_set),
                "decisions": dict(folder_decisions or {}),
                # Attribution for the owner's consent audit row (CONSENT_SURFACES).
                "surface": consent_surface,
            }
        ),
        dry_run=bool(dry_run),
    )
    if reply is None:
        return _relay_refusal(session_id, "relay_unavailable", _relay_message())
    detail = reply.get("detail")
    if reply.get("op") != "ack" or not isinstance(detail, dict):
        return _relay_refusal(
            session_id,
            str(reply.get("code") or "relay_refused"),
            str(reply.get("message") or "this device's relay refused the move"),
        )
    if detail.get("ok"):
        return detail  # type: ignore[return-value]
    shaped: SessionMoveRefusal = {
        "ok": False,
        "code": str(detail.get("code") or "relay_refused"),
        "message": str(detail.get("message") or "the move was refused"),
        "session_id": session_id,
        "phase_reached": detail.get("phase_reached"),  # type: ignore[typeddict-item]
        "changed": bool(detail.get("changed", False)),
    }
    if isinstance(detail.get("working_set"), dict):
        shaped["working_set"] = detail["working_set"]
    return shaped


def request_move_cancel(
    session_id: str, *, root: Path | None = None
) -> SessionMoveResult | SessionMoveRefusal:
    """``lop sessions move --cancel-queued <id>``: stop a not-yet-started queue.

    Works from EITHER end of a move: the local verb cancels on the device that
    holds the record, and forwards to the owner when asked from the other side
    (a recall has no local record), so the caller never has to know which device
    it is on. Idempotent: cancelling a cancelled queue answers with the state the
    caller wanted, not an error.

    Refused once the move is past ``paused`` (the design's point of no return:
    the runtime has latched and announced; the conversation is leaving) — the
    refusal names the phase. Runs through this device's relay for the same
    reason :func:`request_move` does.
    """
    from local_operator.network import relay, store

    resolved = Path(root) if root is not None else None
    record = store.find_own_relay(resolved)
    if record is None:
        return _relay_refusal(session_id, "relay_unavailable", _relay_message())
    reply = relay.control_request(
        record,
        "session_move",
        timeout=max(60.0, MOVE_OP_DEADLINE_S),
        action="cancel_queue",
        session_id=session_id,
    )
    if reply is None:
        return _relay_refusal(session_id, "relay_unavailable", _relay_message())
    detail = reply.get("detail")
    if reply.get("op") != "ack" or not isinstance(detail, dict):
        return _relay_refusal(
            session_id,
            str(reply.get("code") or "relay_refused"),
            str(reply.get("message") or "this device's relay refused to cancel the queued move"),
        )
    if detail.get("ok"):
        return detail  # type: ignore[return-value]
    return {
        "ok": False,
        "code": str(detail.get("code") or "relay_refused"),
        "message": str(detail.get("message") or "the queued move could not be cancelled"),
        "session_id": session_id,
        "phase_reached": detail.get("phase_reached"),  # type: ignore[typeddict-item]
        "changed": bool(detail.get("changed", False)),
    }


def _relay_refusal(session_id: str, code: str, message: str) -> SessionMoveRefusal:
    return {
        "ok": False,
        "code": code,
        "message": message,
        "session_id": session_id,
        "phase_reached": None,
        "changed": False,
    }


def _relay_message() -> str:
    from local_operator.network.cli import _relay_unavailable_message

    return _relay_unavailable_message()


def lifecycle(
    session_id: str,
    *,
    action: LifecycleAction,
    peer: str,
    confirmed: bool = False,
    root: Path | None = None,
) -> dict[str, object]:
    """Archive, restore or delete a session that lives on ``peer``.

    Runs the OWNER's own implementation (``archived.archive_change`` /
    ``cleanup.delete_session``) over ``net_session_lifecycle``; a delete without
    ``confirmed`` is the owner's dry run. Returns ``{"ok", "code", "message", ...}``
    in the family's shape.
    """
    from local_operator.network import relay, store

    resolved = Path(root) if root is not None else None
    record = store.find_own_relay(resolved)
    if record is None:
        return {"ok": False, "code": "relay_unavailable", "message": _relay_message()}
    reply = relay.control_request(
        record,
        "session_lifecycle",
        timeout=LIFECYCLE_OP_DEADLINE_S * 3,
        action=action,
        session_id=session_id,
        peer=peer,
        confirmed=bool(confirmed),
    )
    if reply is None:
        return {"ok": False, "code": "relay_unavailable", "message": _relay_message()}
    detail = reply.get("detail")
    if reply.get("op") != "ack" or not isinstance(detail, dict):
        return {
            "ok": False,
            "code": str(reply.get("code") or "relay_refused"),
            "message": str(reply.get("message") or "this device's relay refused that"),
        }
    return dict(detail)


def receipt(
    session_id: str,
    *,
    token: str,
    peer: str,
    root: Path | None = None,
    human: bool = False,
) -> dict[str, object]:
    """Clear one read receipt on ``peer``, where the conversation (and its mark) lives.

    Runs the OWNER's own acknowledgement over ``net_session_receipt``; returns
    ``{"ok", ...}`` in the family's shape (``state`` on success, the refusal's
    code and sentence otherwise). ``peer`` is a name or a device id, exactly as
    ``lifecycle`` takes it.
    """
    from local_operator.network import relay, store

    resolved = Path(root) if root is not None else None
    record = store.find_own_relay(resolved)
    if record is None:
        return {"ok": False, "code": "relay_unavailable", "message": _relay_message()}
    reply = relay.control_request(
        record,
        "session_receipt",
        timeout=RECEIPT_CONTROL_TIMEOUT_S,
        session_id=session_id,
        token=token,
        peer=peer,
        **({"human": True} if human else {}),
    )
    if reply is None:
        return {"ok": False, "code": "relay_unavailable", "message": _relay_message()}
    detail = reply.get("detail")
    if reply.get("op") != "ack" or not isinstance(detail, dict):
        return {
            "ok": False,
            "code": str(reply.get("code") or "relay_refused"),
            "message": str(reply.get("message") or "this device's relay refused that"),
        }
    return dict(detail)


def _age_words(seconds: float) -> str:
    """A duration a person reads, for the one sentence that names an age."""
    if seconds < 90:
        return f"{int(seconds)}s ago"
    if seconds < 5400:
        return f"{int(seconds / 60)} min ago"
    if seconds < 172800:
        return f"{int(seconds / 3600)}h ago"
    return f"{int(seconds / 86400)}d ago"


def install(server: "RelayServer") -> None:
    """Register this slice's peer ops and local verbs on ``server``.

    ``net_session_move`` is SLOW — ``prepare`` retires a runtime and waits for its
    record to go, far past the 10 s inline budget. ``net_session_lifecycle`` is
    slow too: the owner's delete runs an in-use probe that forks ``ps`` and
    ``lsof`` before it removes anything.

    AND IT REGISTERS A START HOOK. Recovery existed and was correct and NOTHING
    CALLED IT: the crash tests passed only because they invoked ``reconcile`` by
    hand, so in the product a stale ``prepared`` entry left by a dead relay blocked
    the owner's own conversation until somebody happened to run another move, and a
    destination that died just after its rename stayed stuck (review round 1,
    M-3). A relay starting on a root a previous relay died in is the one moment
    guaranteed to happen, so the hook runs the table there: ``sweep_staging`` for
    abandoned copies, then ``reconcile`` scoped away from this instance's own
    in-flight entries.
    """
    from local_operator.network import definitions

    definitions.add_tick_step(rollback_tick_step)
    server.register_ops(
        make_handler(server),
        local_handlers={
            "session_move": local_move_handler(server),
            "session_lifecycle": local_lifecycle_handler(server),
            "session_receipt": local_receipt_handler(server),
        },
        slow={
            "net_session_move": MOVE_OP_DEADLINE_S,
            "net_session_lifecycle": LIFECYCLE_OP_DEADLINE_S,
        },
        on_start={"mobility-recovery": lambda: _start_recovery(server)},
        # A LINK THAT DIES STRANDS ITS MOVE (§6.5's missing row). Registered here
        # rather than detected on the next attempt because nothing else runs in the
        # meantime: the source's own engage guard refuses the conversation and its
        # ``prepare`` refuses a retry, so without this hook the wedge is permanent
        # until a relay restart.
        on_link_closed={
            "mobility-stranded-move": lambda link, reason: _on_link_closed(server, link, reason)
        },
    )


def _start_recovery(server: "RelayServer") -> list[dict[str, Any]]:
    """The relay-start hook: journal recovery, then the move queue's drivers.

    ORDER IS DELIBERATE: ``recover_on_start`` settles half-moved journals first, so
    a session a queued move is about to touch is not also being recovered; the
    queue reconciliation then restarts drivers for records that were live when the
    relay died — §5.4's "the record survives, and re-arms" — which is what makes a
    queued move outlive the window that asked for it, and the relay process.
    """
    from local_operator.network import move_queue

    recovered = recover_on_start(server)
    try:
        move_queue.reconcile_on_start(server)
    except Exception:  # noqa: BLE001 — a queue that cannot reconcile must not stop recovery
        logger.warning("mobility: could not reconcile the move queue", exc_info=True)
    return recovered


def recover_on_start(server: "RelayServer") -> list[dict[str, Any]]:
    """``reconcile`` + ``sweep_staging`` for a relay that has just started.

    Runs on the relay's own start-hook thread (never inline in ``start()``): the
    destination branch asks the owner over a link, and a relay whose start-up
    waited for another machine would make every ``lop`` command's cost depend on
    that machine. Nothing here is on the critical path of a move — an entry it
    cannot settle stays in the journal and the next attempt picks it up.
    """
    try:
        from local_operator.session import cleanup as cleanup_mod

        cleanup_mod.sweep_handed_away(Path(server.root))
    except Exception:  # noqa: BLE001 — housekeeping, same contract as the sweep above
        logger.debug("mobility: could not sweep handed-away handoffs", exc_info=True)
    try:
        swept = sweep_staging(server.root)
        report = reconcile(server.root, server=server)
    except Exception:  # noqa: BLE001 — housekeeping is never worth a dead relay
        logger.debug("mobility: recovery at relay start failed", exc_info=True)
        return []
    # A working set that arrived but did not finish restoring (``pending_restore``)
    # is retried here — idempotent per worktree (design §4 phase 4).
    try:
        from local_operator.network import workset_move

        workset_move.resume_pending(server)
    except Exception:  # noqa: BLE001 — same contract as the recovery above
        logger.debug("mobility: working-set restore retry failed", exc_info=True)
    if swept or any(str(row.get("action")) not in ("in_flight",) for row in report):
        logger.info("mobility: recovery at relay start: swept=%s %s", swept, report)
    return report
