"""The push worker: the mobile daemon's emit loop (push/ack-sync S5 of ADR 0006).

The slice plan's S5 row is the specification, and ADR 0006's §2.1 (the chain and
its cursors), §2.3 (who decides that a push may be raised) and §3.4 (the two
idempotency keys) are the rules this module implements. It lives in the mobile
daemon because that is the always-on process that owns ``attention.db`` and
serves the phone — NOT the tunnel service, whose 10 s control-plane poll exists
for the relay's reachability, so coupling push to it would mean "stop the tunnel,
stop the pushes" (§2.1).

**Why a worker at all, and why it is not a banner loop.** ``unseen`` is a LEVEL
(ADR §Context 1), so a worker with no position either re-pushes every historical
completion after a restart or silently drops what arrived while it was down. The
answer is two durable cursors with a baseline at enablement, plus the
acknowledgement map as a third, in-memory delta — the same shape the desktop feed
already uses (ADR §2.1). Everything below is one of those three inputs, one of
the §2.3 gates, or the queue that carries an emit to the cloud.

Three decisions are load-bearing and each one has a trap it avoids:

- **Detection is structural, never a count.** A tick in which a publish and an
  ack land together leaves any derived count *equal*, so a count rule would emit
  nothing for the case the attention emit exists for (ADR §2.1, round 2 M1).
  ``published_since``/``superseded_since``/``acknowledgement_map`` are three
  separate reads, so "which conversation moved" is answered by the read that saw
  it rather than inferred from a total.

- **A cursor advances when an item RESOLVES, and an emit-bearing item resolves
  only on the cloud's accept.** A presence-deferred item (§2.3) is still ahead of
  its cursor, so a daemon restart re-considers it instead of losing it. An item
  that needs no emit at all — a row the operator asked not to be told about
  (``notify`` false), a completion already read on another surface, a computer
  with no live device to deliver to — resolves without an emit, because the
  alternative is a cursor pinned forever on a row no push will ever describe.
  What the ADR forbids is advancing on *consideration* of a would-be emit, and
  this module is careful to keep those two apart.

- **The cursor is the durable position; the queue is derived from it.** The
  pending backlog IS the region behind the cursor (ADR §2.1), so nothing about an
  in-flight emit needs its own storage: a refusal is retried on the wire with the
  same key, and a restart re-derives the item from the cursor and re-emits it
  with a key the cloud's ``Idempotency-Key`` turns into a duplicate ``202``
  rather than a duplicate push. The two exceptions, stated where they matter,
  are the attention emit's SEQUENCE key and the digest's WINDOW ID (§3.4), which
  are the keys that cannot be re-derived from a record — see
  :meth:`PushWorker._mint_emit` and :meth:`PushWorker._digest`.

**The transport is a seam, and it is injected.** No route emits these shapes yet
(S7 is the cloud lane), so the worker is built against a callable: the tests pass
a recorder, a stub control plane answers ``202``/``5xx`` on demand, and the real
cloud call — the outbound POST to ``/v1/tunnels/{tunnel_id}/push/events``
authenticated as the connector's credential — binds here when it exists. The
worker owns no URL and no header spelling beyond the idempotency key it hands
over: route, auth and retry transport are the transport's business, exactly as
:class:`local_operator.mobile.push_credentials.CredentialTransport` argues for the
report block.

**What this module deliberately does NOT do.** It does not touch ``deliveries``:
the phone is not a rung of the local banner ladder and ``claim_delivery`` is
untouched, because a claim is per conversation and per machine, so a push that
claimed would silence the desktop banner on this machine and a desktop claim
would silence the phone (ADR §2.3, decision 1). It NEVER acknowledges anything:
the attention emit is a consequence of a read that already moved, so
:meth:`PushWorker.note_ack` takes the acting device's id and writes no receipt —
the route acks, and the worker only asks the OTHER devices to re-read (S6). That
nudge emits nothing itself: the pass that follows reads the store and does the
emitting, so §3.1's "the nudge consumes the change" is kept in OUTCOME — at most
one emit per change, with the entry's detector state advanced by the pass —
rather than in the entry's literal spelling of an immediate emit that the next
tick then has to suppress; there is no immediate emit here to duplicate. And it
does not decide WHO the cloud wakes: the ``Idempotency-Key`` and the payloads
come from ``push_payload`` (S3's freeze), the ``exclude`` list is carried
verbatim, and the per-device skip belongs to the emit-side gate in the cloud,
fed by the S4c report block.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

from local_operator.asks import store as ask_store
from local_operator.config import read_config_values
from local_operator.mobile import push_devices as mobile_push_devices
from local_operator.mobile import push_handles
from local_operator.mobile.push_credentials import with_sound_readiness
from local_operator.mobile.push_payload import (
    SOUND_CUSTOM_FIELD,
    TYPE_COMPLETION,
    TYPE_DIGEST,
    URGENCY_HIGH,
    ask_emit_key,
    ask_payload,
    attention_emit_key,
    attention_payload,
    completion_emit_key,
    completion_payload,
    digest_emit_key,
    digest_payload,
    emit_body,
    notification_emit_key,
    notification_payload,
    push_sound,
)
from local_operator.notifications import routing as push_routing
from local_operator.notifications.catalog_view import selected_push_stem
from local_operator.notifications.store import (
    PSEUDO_SESSION_IDS,
    SYSTEM_KEY_PREFIXES,
    NotificationStore,
)
from local_operator.session.attention import AttentionStore
from local_operator.session.runtime.presence import (
    PRESENCE_TTL_S,
    DesktopPresence,
    desktop_attending_session,
    desktop_presence,
)

logger = logging.getLogger(__name__)

#: The worker's durable position, directly under ``config_dir()`` beside the
#: daemon's other owner-private state (``mobile-seen.json``,
#: ``mobile-push-devices.json``, ``push-handle.key``).
PUSH_WORKER_STATE_NAME = "mobile-push-worker.json"

#: The coalescing ceiling, and it is the SAME number the desktop feed and the
#: TUI's background announcer hold (``server/utils/desktop_feed.BURST_LIMIT``,
#: "shared with the TUI's per-tick cap and asserted equal by a test"). It is
#: spelled here as a literal rather than imported for the reason the TUI spells
#: it too: the mobile daemon must not grow an import edge into the desktop feed's
#: module for one integer, and ``tests/unit/mobile/test_push_worker.py`` asserts
#: the two constants are equal, which is the guard an import would only move.
BURST_LIMIT = 3

#: THE PRESENCE DEFERRAL HAS NO TIME BOUND, and that AMENDS ADR 0006 §2.3
#: decision 2 (the amendment text lands in local-operator-mobile, owned by
#: session 316765a40496; this file only implements it). The ADR's 5-minute
#: window (``DEFERRAL_WINDOW_S``, now retired) released a deferred completion
#: while the desktop was STILL attended — i.e. it pushed exactly the banners the
#: desktop had deliberately not raised. The operator, 2026-11-15 on TestFlight
#: 1067: "It still seems like a lot of routine wakes and task completions are
#: notifying… I feel like I'm still seeing more notifications on mobile than I
#: see pop up on desktop." The rule this file now holds is PHONE <= DESKTOP: a
#: deferred completion leaves only when the presence lapses and it is still
#: unseen and unannounced; a read drops it, a desktop banner (a ``deliveries``
#: claim) drops it, and an attended window showing its own conversation drops
#: it (:meth:`PushWorker._settle_deferred`). It is still a delay and not a
#: silent loss for the case the window existed for — the user walks away with
#: unread work the desktop never announced — because the lapse releases it.

#: The desktop feed's burst WINDOW (``desktop_feed.ITEM_BURST_WINDOW_S``):
#: at most ``BURST_LIMIT`` singles per window, then one digest, then nothing
#: until the next window. A literal for the same reason ``BURST_LIMIT`` is one,
#: and asserted equal by the same test. Per-window rather than per-pass because
#: a trickle (one completion per 2 s scan) never exceeds a per-pass limit, so
#: the phone banner'd every item of a burst the desktop capped at 3 + 1 digest.
BURST_WINDOW_S = 10.0

#: How often a deferred item re-reads the presence. It is the presence TTL and
#: not an independent number on purpose: a desktop lease stops being believed one
#: TTL after its last beat, so re-checking sooner than that would only re-read a
#: value that cannot have changed, and re-checking later would hold a push past
#: the moment the gate it is waiting on has already opened.
PRESENCE_RECHECK_S = PRESENCE_TTL_S

#: ADR 0008 §3.3 rule 4: input must land STRICTLY more than this long after the
#: worker first observed a desktop surface (a banner claim, or the card on
#: screen) for that input to count as "seen at the desk". Two seconds absorbs
#: the input that was already in flight when the banner appeared (the user was
#: mid-keystroke), which says nothing about whether they looked at it.
SEEN_GRACE_S = 2.0

#: The wire retry (§2.1, round 2 m1(b)): three attempts over ~2 minutes with the
#: SAME idempotency key, then one drop and one log line. The interval is derived
#: rather than spelled twice, so the two bounds cannot drift apart.
EMIT_RETRY_ATTEMPTS = 3
EMIT_RETRY_WINDOW_S = 2 * 60
EMIT_RETRY_INTERVAL_S = EMIT_RETRY_WINDOW_S / (EMIT_RETRY_ATTEMPTS - 1)

#: The most ``exclude`` ids the cloud accepts on one emit. Not a tuning knob: it
#: mirrors agent-server's ``internal/sessionpush/wire.go`` ``validateExclude``,
#: which refuses a longer list outright (``400 exclude/max_10``), so an emit
#: carrying 11 ids is not narrowed by the cloud but lost. ``_preference_gate``
#: keeps every body it sends within it.
MAX_EXCLUDE_IDS = 10

#: The emit kinds this worker composes. A DIGEST is the coalesced catch-up of
#: more than ``BURST_LIMIT`` eligible baseline rows (§2.1); an ATTENTION emit
#: is a badge correction raised because a read moved somewhere on this machine;
#: a NOTIFICATION emit carries a high-priority ``notifications.db`` row (parked
#: gate or explicit urgent agent ``notify``) on the ``completion`` wire shape.
EVENT_COMPLETION = "completion"
EVENT_DIGEST = "digest"
EVENT_ATTENTION = "attention"
EVENT_NOTIFICATION = "notification"
#: A queued ask pushed at the moment it is raised (``asks/``), as opposed to the
#: end-of-run ``completion`` that says "this run is waiting on you".
EVENT_ASK = "ask"

#: The ask ledger's two states (see ``WorkerCursors.asks``).
ASK_PUSHED = "p"
ASK_SKIPPED = "s"

#: How long a ledger row outlives its ask's disappearance from the index. The
#: index keeps a settled ask for ``asks.store.LATE_WINDOW_S`` (7 days), so a row
#: older than that and absent from the index can never be seen again.
ASK_LEDGER_KEEP_MS = 7 * 24 * 3600 * 1000

#: Hard ceiling on the ledger, oldest evicted first. Eight open asks per session
#: (``asks.policy.OPEN_ASK_CAP``) over a week stays far below it; it exists so a
#: pathological machine cannot grow ``mobile-push-worker.json`` without bound.
ASK_LEDGER_MAX = 2048

#: Per-item cooldown for keyed ``notify(priority="high")`` updates (``revision > 1``)
#: matching ``notifications/store.py::BANNER_COOLDOWN_MS`` so recurring watchers
#: cannot buzz the phone every few minutes. First emissions (``revision == 1``)
#: and parked gates (``gate:*``) bypass this cooldown.
NOTIFICATION_PUSH_COOLDOWN_S = 30 * 60

#: Inbox read-sync scan over ``notifications.db`` (all priorities and read
#: states): page size, max pages per tick (so a large write backlog cannot stall
#: one pass), and the in-memory ``{item_id: (is_read, is_dismissed)}`` baseline cap.
INBOX_READ_BATCH = 256
INBOX_READ_MAX_BATCHES = 4
INBOX_READ_MARKS_CAP = 16384

#: Each kind's value IS its ``type`` on the wire (a test asserts the three
#: against ``push_payload``), and the three are deliberately not one form with
#: flags: a completion names a record, an attention emit corrects the badge
#: SILENTLY, and a digest is the visible coalesced catch-up.


def state_path(config_dir: Path) -> Path:
    """The cursor file's path under one config root.

    Public because the daemon's refusal log names it: "which file" is the first
    question a reader of that line asks — the same rule the device registry and
    the handle key state for their own stores.
    """
    return config_dir / PUSH_WORKER_STATE_NAME


@dataclass
class WorkerCursors:
    """The worker's durable position, and the only state a restart inherits.

    ``publication_cursor`` and ``supersede_cursor`` are the two cursors §2.1
    names: a heal moves neither ``MAX(sequence)`` nor ``SUM(acknowledged)``, so
    the publication cursor can never see it and the supersede log is a read of
    its own. ``attention_sequence`` is §3.4's machine-minted monotone counter for
    attention emits — persisted here rather than derived, because a key that
    could be re-used for a different emit would let the cloud's dedupe swallow a
    real push. ``enabled_at`` records the instant the baseline was taken, which
    is what makes "nothing from before enabling is ever pushed" checkable rather
    than implied. ``digest_window`` is the pending coalescing window's identity
    (see its own comment), and it is the one field here that is not a position.
    """

    publication_cursor: int = 0
    supersede_cursor: int = 0
    attention_sequence: int = 0
    enabled_at: float = 0.0
    #: Durable sequence cursor over ``notifications.db`` (``items.seq``).
    #: Seeded to ``NotificationStore.high_water()`` on fresh baseline and when
    #: upgrading an older state file that predates this key, so an upgrade
    #: never replays historical inbox rows and never re-baselines ``attention.db``.
    notification_cursor: int = 0
    #: Durable sequence cursor over ``notifications.db`` ``items.seq`` for the
    #: cross-device READ/DISMISS invalidation scan. Separate from
    #: ``notification_cursor`` (which tracks only unannounced high-priority
    #: banners) so neither loop can advance past rows the other still needs.
    #: Seeded to ``high_water()`` on fresh baseline and when missing from an
    #: older state file, so startup and upgrade never emit a historical burst.
    inbox_read_cursor: int = 0
    #: Internal upgrade marker set only by :meth:`from_json` when an existing
    #: file lacks ``inbox_read_cursor``; consumed once by :meth:`PushWorker._load`.
    _inbox_read_cursor_missing: bool = field(default=False, repr=False, compare=False)
    #: Internal upgrade marker set only by :meth:`from_json` when an existing
    #: file lacks ``notification_cursor``; consumed once by :meth:`PushWorker._load`.
    _notification_cursor_missing: bool = field(default=False, repr=False, compare=False)
    #: The pending coalescing window: ``{emit_id, publications, supersedes}``.
    #:
    #: DURABLE, and that is a contract requirement rather than tidiness (§3.4 at
    #: ``5da35710``): a digest is the one VISIBLE emit, so a restart mid-window
    #: that re-minted its ``emit_id`` would put a second banner in front of the
    #: user — the cloud dedupes on the key alone, and it may have delivered the
    #: first one and lost the ``202``. THE CAVEAT THIS FIELD CLOSES IS THE
    #: WINDOW'S, NOT THE ATTENTION EMIT'S (round 3, R13): the attention sequence
    #: is persisted with the cursor, so a restart RESUMES it rather than
    #: re-minting. What the cursor only DERIVES is this window, which is exactly
    #: why the id has to be stored for the one visible type.
    digest_window: dict[str, Any] | None = None
    #: The ask-raise ledger: ``"<session_id>/<ask_id>" -> [state, handled_at_ms]``
    #: where ``state`` is :data:`ASK_PUSHED` (the cloud accepted its push) or
    #: :data:`ASK_SKIPPED` (no push will ever be sent for it: held and then seen
    #: at the desk, answered/withdrawn/timed out before it could go, no device,
    #: or present before this worker was enabled).
    #:
    #: A LEDGER OF IDS, NOT A SEQUENCE CURSOR, because an ask has no monotone
    #: position the way an ``attention.db`` publication or a ``notifications.db``
    #: row does; its identity is ``(session, ask id)``. It is the durable half of
    #: "one push per ask": a restart reads it back and an ask in it is never
    #: considered again, exactly as a cursor makes a resolved position
    #: unreachable. An ask NOT in it that is still open is re-derived and re-sent
    #: under the same :func:`ask_emit_key`, which the cloud turns into a duplicate
    #: ``202`` — the same replay story the cursors tell.
    asks: dict[str, list[Any]] = field(default_factory=dict)
    #: Internal upgrade marker set only by :meth:`from_json` when the file has no
    #: usable ``asks`` ledger; consumed once by :meth:`PushWorker._load`, which
    #: seeds the ledger with every ask that already exists so an upgrade never
    #: pushes history.
    _asks_missing: bool = field(default=False, repr=False, compare=False)

    def as_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "publication_cursor": self.publication_cursor,
            "supersede_cursor": self.supersede_cursor,
            "attention_sequence": self.attention_sequence,
            "enabled_at": self.enabled_at,
            "notification_cursor": self.notification_cursor,
            "inbox_read_cursor": self.inbox_read_cursor,
            "digest_window": self.digest_window,
        }
        # NOT written until the ledger has been seeded: a file that said
        # ``"asks": {}`` would, after a crash between the baseline and the seed,
        # read back as "an empty ledger" and push every open ask as new.
        if not self._asks_missing:
            # A COPY: ``_save`` compares against the last snapshot it wrote, and a
            # shared dict would be mutated under that snapshot and never differ.
            data["asks"] = {key: list(entry) for key, entry in self.asks.items()}
        return data

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> WorkerCursors:
        """Read a stored position, refusing anything that is not one.

        A value that is not an ``int`` is refused rather than coerced: the
        cursors are compared against SQLite's own integers, and a coerced
        ``None`` — "the file was half-written" — would silently read as 0, i.e.
        as "push everything this machine has ever recorded". The caller
        re-baselines on the refusal instead, which is the safe direction.
        """
        fields: dict[str, Any] = {}
        for name in ("publication_cursor", "supersede_cursor", "attention_sequence"):
            value = data.get(name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"push worker state has no usable {name!r}")
            fields[name] = value
        enabled_at = data.get("enabled_at")
        if not isinstance(enabled_at, (int, float)) or isinstance(enabled_at, bool):
            raise ValueError("push worker state has no usable 'enabled_at'")
        fields["enabled_at"] = float(enabled_at)
        if "notification_cursor" in data:
            notif_cursor = data.get("notification_cursor")
            if (
                not isinstance(notif_cursor, int)
                or isinstance(notif_cursor, bool)
                or notif_cursor < 0
            ):
                raise ValueError("push worker state has no usable 'notification_cursor'")
            fields["notification_cursor"] = notif_cursor
            fields["_notification_cursor_missing"] = False
        else:
            # Upgrade path: older state files lack notification_cursor. Keep the
            # existing attention.db cursors intact and let _load() seed from
            # NotificationStore.high_water().
            fields["notification_cursor"] = 0
            fields["_notification_cursor_missing"] = True
        if "inbox_read_cursor" in data:
            inbox_cursor = data.get("inbox_read_cursor")
            if (
                not isinstance(inbox_cursor, int)
                or isinstance(inbox_cursor, bool)
                or inbox_cursor < 0
            ):
                raise ValueError("push worker state has no usable 'inbox_read_cursor'")
            fields["inbox_read_cursor"] = inbox_cursor
            fields["_inbox_read_cursor_missing"] = False
        else:
            # Upgrade path: older state files lack inbox_read_cursor. Keep the
            # existing attention.db and notification_cursor positions intact
            # and let _load() seed from NotificationStore's current high_water.
            fields["inbox_read_cursor"] = 0
            fields["_inbox_read_cursor_missing"] = True
        fields["digest_window"] = _usable_digest_window(data.get("digest_window"))
        ledger = _usable_ask_ledger(data.get("asks"))
        if ledger is None:
            # Absent (a file from before push-on-raise) or unusable: seed from
            # what exists rather than treat every open ask as new.
            fields["asks"] = {}
            fields["_asks_missing"] = True
        else:
            fields["asks"] = ledger
        return cls(**fields)


def _usable_ask_ledger(value: object) -> dict[str, list[Any]] | None:
    """The persisted ask ledger, or ``None`` when it is absent or not usable.

    ``None`` means "re-seed from the live ask index", never "empty": an empty
    ledger would read every open ask as newly raised and push the whole backlog.
    A malformed row is a malformed file for the same reason.
    """
    if not isinstance(value, Mapping):
        return None
    ledger: dict[str, list[Any]] = {}
    for key, entry in value.items():
        if (
            not isinstance(key, str)
            or not isinstance(entry, list)
            or len(entry) != 2
            or entry[0] not in (ASK_PUSHED, ASK_SKIPPED)
            or not isinstance(entry[1], int)
            or isinstance(entry[1], bool)
        ):
            return None
        ledger[key] = [entry[0], entry[1]]
    return ledger


def _usable_digest_window(value: object) -> dict[str, Any] | None:
    """The persisted coalescing window, or ``None`` when it is not usable.

    DROPPED rather than refused, unlike every other field here: refusing the file
    re-baselines the cursors, which re-pushes this machine's whole backlog to
    save one window's identity. Losing the identity costs at most one duplicate
    banner for a window that was mid-flight when the file was written — and the
    positions are what make it usable, so a window without them is not a window
    at all.
    """
    if not isinstance(value, Mapping):
        return None
    emit_id = value.get("emit_id")
    publications = value.get("publications")
    supersedes = value.get("supersedes")
    if not isinstance(emit_id, str) or not emit_id:
        return None
    if not isinstance(publications, list) or not isinstance(supersedes, list):
        return None
    if not all(isinstance(seq, int) and not isinstance(seq, bool) for seq in publications):
        return None
    if not all(isinstance(seq, int) and not isinstance(seq, bool) for seq in supersedes):
        return None
    return {"emit_id": emit_id, "publications": publications, "supersedes": supersedes}


@dataclass(frozen=True)
class EmitAccepted:
    """The cloud took the emit (§3.1's ``202 {emit_id, accepted_at}``)."""

    emit_id: str
    accepted_at: int


@dataclass(frozen=True)
class EmitRefused:
    """The cloud did not take it: a 5xx, a timeout, or any non-``202``.

    Deliberately one shape for every refusal. §2.1's retry policy is a wire
    retry of the SAME key, so the worker does not act on the status — a 500 and
    a timeout cost the same attempt — but the status is carried because it is
    the whole of what one log line can usefully say after the third one.
    """

    status: int


class PushEmitTransport(Protocol):
    """Where one emit goes, and what the cloud answered.

    ``body`` is the §3.2 emit body (the payload, plus the report block when the
    caller has its coalescer wired) and ``idempotency_key`` is §3.4's key for
    this exact emit. A retry re-invokes this with the same key and the same body,
    which is what makes the cloud's ``Idempotency-Key`` collapse it into a
    duplicate ``202`` rather than a duplicate push.

    THE TRANSPORT MUST BOUND ITS OWN CALL (review round 1, m3). §2.1's retry
    rule counts "a cloud refusal or timeout" as one failure mode, and this
    Protocol is synchronous: a call that blocks forever blocks the worker's
    thread, which is the daemon's 2 s scan's thread. The bound is the
    transport's because only the transport knows its own client (this repo's
    outbound Radient calls carry ``timeout=30``; ``daemon.py`` also cuts the
    scan loose with ``PUSH_TICK_TIMEOUT_S``, and the worker admits one pass at a
    time so a late pass can never meet a second one).
    """

    def __call__(
        self, body: Mapping[str, Any], *, idempotency_key: str
    ) -> EmitAccepted | EmitRefused: ...


@dataclass(frozen=True)
class EmitRecord:
    """One emit this worker attempted, for the caller to log or assert on.

    ``accepted`` is the cloud's verdict; ``status`` is its HTTP status (0 when a
    transport could not be reached at all, which the real transport reports the
    same way a refusal because §2.1's policy is identical for both).
    """

    kind: str
    idempotency_key: str
    accepted: bool
    status: int


@dataclass
class _PendingEmit:
    """One emit that has not been ACCEPTED yet — the region behind the cursor.

    ``body`` is composed on the first attempt and kept, because ``emit_id`` is
    the machine's identity for one emit (§3.2): re-composing on a retry would
    hand the cloud a different id for the same event and defeat its dedupe. The
    key is fixed when the item is created for the same reason.

    ``deferred_since`` is set only for a presence-deferred item, and it is what
    makes the deferral a delay rather than a drop: the item is still pending, so
    it is still ahead of its cursor. Nothing time-bounds it any more; the
    presence lapse, a read, or a desktop claim ends it (see ``BURST_WINDOW_S``'s
    neighbour comment for the amendment).
    """

    key: str
    kind: str
    publications: tuple[int, ...] = ()
    supersedes: tuple[int, ...] = ()
    notifications: tuple[int, ...] = ()
    notification_item_id: str = ""
    notification_revision: int = 0
    notification_key: str = ""
    #: An ``EVENT_ASK`` item's subject: the owning session, the ask id and its
    #: ledger key. Empty for every other kind.
    ask_session: str = ""
    ask_id: str = ""
    ask_created_at: int = 0
    #: Set only when the cloud ACCEPTED the emit, so :meth:`PushWorker._resolve`
    #: can tell "pushed" from "decided not to push" when it writes the ask ledger.
    accepted: bool = False
    high_urgency: bool = False
    body: dict[str, Any] | None = None
    attempts: int = 0
    first_attempt_at: float | None = None
    last_attempt_at: float | None = None
    deferred_since: float | None = None
    #: ADR 0008 rule 4: the wall-clock time this worker FIRST observed positive
    #: evidence that the desktop surfaced the held item (``delivered`` or
    #: ``attending``). In memory on purpose: ``deliveries`` needs no schema
    #: change, and a restart merely re-observes the evidence on its next pass
    #: (a later ``surfaced_at`` only makes the drop more conservative).
    surfaced_at: float | None = None
    #: The machine's identity for this emit (§3.2), minted when the item is
    #: created — at WINDOW-CLOSE for a digest, because its key is derived from it.
    emit_id: str = ""
    #: The conversations this emit names, so a deferral can be re-evaluated
    #: against the store (an ack terminates it early — §2.3).
    conversations: tuple[str, ...] = ()
    #: The devices that must NOT be woken by this emit — §3.2's ``exclude``, and
    #: the device that just acknowledged when the nudge path named one. Empty
    #: means "exclude nobody", which is what a TICK-detected change sends because
    #: it never knows who acked. It rides the ATTENTION emit only: §3.2 permits
    #: the field on a digest and never requires it there, and a digest's trigger
    #: is a burst rather than an ack.
    exclude: tuple[str, ...] = ()

    @property
    def sequences(self) -> tuple[int, ...]:
        """Every position this emit covers, across both cursors."""
        return self.publications + self.supersedes


class PushWorker:
    """One tick per scan: read the deltas, apply the gates, emit the backlog.

    Constructed by whoever arms push on this machine. Every collaborator that
    touches the outside world is injected — the attention store, the presence
    read, the device registry, the report block, the unread count and the clock
    — so the whole state machine is exercisable without a cloud, a desktop app
    or a device, which is exactly the hedge the plan takes for S5 ("tested
    against a stub control plane", ``docs/push-plan.md`` §"Order, and why" 3).
    """

    def __init__(
        self,
        *,
        store: AttentionStore,
        transport: PushEmitTransport,
        config_dir: Path,
        computer: str,
        clock: Callable[[], float] = time.time,
        presence: Callable[[], bool] | None = None,
        desk: Callable[[], DesktopPresence] | None = None,
        live_devices: Callable[[], Sequence[str]] | None = None,
        report_block: Callable[[], Sequence[Mapping[str, Any]]] | None = None,
        unread_count: Callable[[], int | None] | None = None,
        attending: Callable[[str], bool] | None = None,
        preferences: Callable[[], Mapping[str, Mapping[str, Any]]] | None = None,
        notification_store: NotificationStore | None = None,
    ) -> None:
        """``computer`` is the opaque per-account handle §3.2 carries.

        Injected for the reason ``CredentialReport`` injects it: it is the
        account's name for this machine rather than the machine's, so nothing
        here can mint it. ``presence``/``live_devices``/``unread_count`` default
        to the machine-local reads §2.3 names, each behind a parameter so a test
        can put the gate in the state under test instead of manufacturing a
        desktop lease or a registered phone.

        ``live_devices`` answers §2.3's gate 4 with the live devices' IDS rather
        than a yes/no, because S6 has a second question for the same read: which
        devices a correction would actually reach once §3.2's ``exclude`` has
        been subtracted (`[]` is "no device this machine may deliver to").

        ``unread_count`` is the DAEMON'S LISTING count
        (``SessionTable.listing_unread_count``) whenever a daemon composes this
        worker — the lane passes it — so the push's number is the badge's number.
        It answers ``None`` when the listing could not be read, and the alert
        then makes no count claim (``push_payload.wire_count``). Leaving it
        unset falls back to :meth:`_store_count`, which is for a daemon-less
        caller ONLY: on 2026-11-14 the production lane left it unset and the
        operator's first push read "Task complete · 47502 conversations need
        you" — that census over a long-lived machine's lifetime history.

        ``report_block`` is the S4c coalescer's ``piggyback(CARRIER_EMIT)``. It
        is OPTIONAL and the body falls back to the bare §3.2 payload rather than
        an empty block: an empty block is a claim about every device ("nothing
        has changed") that a worker with no coalescer has not made and must not
        invent.
        """
        self.store = store
        self.transport = transport
        self.config_dir = config_dir
        self.computer = computer
        self._clock = clock
        #: The presence read. ``desk`` is the production shape (ADR 0008): the
        #: whole uncached ``DesktopPresence``, so one read per pass answers
        #: desk activity, deliverable kinds and the legacy focus flag together.
        #: ``presence`` is the older bool seam ("is a window attended"), kept so
        #: the legacy focus rule stays directly testable; injecting it pins the
        #: worker to that rule, as an app without desk fields does.
        self._legacy_presence = presence
        self._desk = desk if desk is not None else _desktop_presence_uncached
        #: ``session_id -> bool``: is an attended desktop window showing it?
        #: UNCACHED by default for the reason ``_desktop_presence_uncached`` is: a True
        #: here DROPS the completion, a terminal decision.
        self._attending = (
            attending
            if attending is not None
            else (lambda session_id: desktop_attending_session(session_id, cached=False))
        )
        #: The per-window burst budget (see ``BURST_WINDOW_S``). In memory: a
        #: restart opens a fresh window, as the desktop feed's restart does.
        self._window_started = float("-inf")
        self._window_singles = 0
        self._window_digested = False
        self._live_devices = live_devices if live_devices is not None else self._live_device_ids
        # Whether gate 4 was injected (a test seam). The preview gate derives the
        # live list from its own single registry load in production
        # (:meth:`_previews_allowed`); only an injected list overrides that.
        self._live_devices_injected = live_devices is not None
        self._report_block = report_block
        #: The devices' resolved push preferences (``push_devices.
        #: device_preferences``); injectable beside ``live_devices`` because an
        #: injected live list names devices the registry does not hold.
        self._preferences = preferences
        self._notification_store_override = notification_store
        self._unread_count = unread_count if unread_count is not None else self._store_count
        self._cursors = WorkerCursors()
        self._loaded = False
        #: What the last successful write put on disk, so an unchanged position
        #: costs no rename (see :meth:`_save`).
        self._written: dict[str, Any] | None = None
        #: The last ``data.sound`` read from a GOOD config (see :meth:`_sound`),
        #: kept so a torn read repeats the user's choice instead of the default.
        self._last_sound: tuple[str, str | None] | None = None
        #: The single-claimant guard over one pass (see :meth:`tick`).
        self._pass = threading.Lock()
        #: The highest positions READ this run, so the cursor can move to them
        #: once nothing is pending above them (see :meth:`_advance`).
        self._seen_publication = 0
        self._seen_supersede = 0
        self._seen_notification = 0
        #: Items whose emit is not accepted yet — the pending backlog.
        self._pending: dict[str, _PendingEmit] = {}
        #: Sequences already resolved that sit ABOVE the cursor, because a
        #: still-pending item below them holds the cursor back. Without this the
        #: next tick would re-emit them: the reads are "everything newer than the
        #: cursor", not "everything not yet done".
        self._resolved_publications: set[int] = set()
        self._resolved_supersedes: set[int] = set()
        self._resolved_notifications: set[int] = set()
        #: Per-item accepted push timestamps (wall clock) enforcing the 30-min
        #: cooldown on keyed watcher updates (``revision > 1``).
        self._notified_item_at: dict[str, float] = {}
        #: This pass's open asks by ledger key, read once per tick from the
        #: derived ask index. ``None`` until the first successful read, and left
        #: at its last value when a read fails (a failed read must not look like
        #: "every ask was withdrawn" and cancel what is pending).
        self._open_asks: dict[str, dict[str, Any]] | None = None
        #: Whether THIS pass's read of the index succeeded. A pending ask push is
        #: held while it is False: sending on the previous pass's view could push
        #: an ask that was withdrawn since, and dropping it would lose a live one.
        self._open_asks_fresh = False
        #: The previous tick's ``{conversation: acknowledged}``. In-memory on
        #: purpose (see :meth:`_load`).
        self._acks: dict[str, int] = {}
        #: ``item_id -> (is_read, is_dismissed)`` for rows already observed (or
        #: snapshotted at baseline/load). Seeded on load so a desktop ``read`` on
        #: a pre-existing unread item is caught as a CHANGE on its very first
        #: move after worker start, while rows written before load never emit.
        self._inbox_read_marks: dict[str, tuple[bool, bool]] = {}
        #: The ``(device, conversation, acknowledged)`` hints a ``/seen`` nudge has
        #: left since the last pass. The ONE piece of state an off-tick thread may
        #: write (the route's), so it carries its own lock and is held for a
        #: set-add only — it must never be able to block a pass, and a pass must
        #: never block on it while holding a store read.
        self._nudge_lock = threading.Lock()
        self._nudge_exclude: set[tuple[str, str, int]] = set()

    # -- the tick ------------------------------------------------------------

    def tick(self, *, now: float | None = None) -> list[EmitRecord]:
        """One pass: refresh the position, apply the gates, drain what may go.

        ``now`` is injectable because every bound here is a duration, and a test
        that sleeps five minutes to prove a five-minute window is a test nobody
        runs. Returns the emits attempted in this pass (accepted or not), which
        is what the daemon logs and what a test asserts on.

        ONE PASS AT A TIME. The daemon drives this from a worker thread and cuts
        the scan loose if the pass outlives its bound, so a still-running pass
        must not meet a second one: the queue, the cursors and the minted key
        space are single-claimant state, and a second pass would re-attempt items
        the first is holding. A tick that cannot claim the pass does nothing and
        says so at debug level; the next scan interval retries.
        """
        if not self._pass.acquire(blocking=False):
            logger.debug("push worker tick skipped: a pass is still running")
            return []
        try:
            stamp = self._clock() if now is None else now
            self._load(stamp)
            gate = self._desk_gate(stamp)
            self._collect(stamp, gate)
            self._settle_deferred(stamp, gate)
            records = self._drain(stamp, gate.active)
            self._advance(stamp)
            self._save()
            return records
        finally:
            self._pass.release()

    def _load(self, now: float) -> None:
        """Read the durable position, or BASELINE it on first use.

        Write-lazy, like ``push_handles``' key: the file appears the first time
        the worker actually runs, never at construction, so a daemon that never
        gets a transport leaves no state behind.

        **Three outcomes, and each is a different decision:**

        - **no file** — this is ENABLEMENT. The baseline is taken now and
          nothing before it is ever pushed: ``publication_cursor`` is the store's
          own ``MAX(sequence)``, ``supersede_cursor`` is the newest retained
          supersede, and the acknowledgement map is snapshotted. This is the one
          moment at which "everything the store already holds" is deliberately
          not pushed, and it is why the cursors exist at all.
        - **a readable file** — a restart. The cursors come back as they were, so
          the backlog behind them is re-considered and nothing already accepted
          is re-emitted. The ACKNOWLEDGEMENT SNAPSHOT is re-baselined from the
          store, deliberately: it is not one of the two durable cursors, and a
          restart that replayed every receipt the machine ever wrote would fire
          one badge correction per historical ack. An ack that landed while the
          daemon was down is not lost — it is exactly what the app's next read
          already sees, and the badge is not carried on a push at all (§1.5).
        - **an unreadable file** — one bounded log line and the baseline is
          taken again. Refusing to run would stop every push on this machine for
          a corrupt handful of integers, which is the silent stop §4 forbids; the
          cost of re-baselining is bounded and named in the line itself.
        """
        if self._loaded:
            return
        path = state_path(self.config_dir)
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            self._baseline(now)
        except OSError as exc:
            logger.warning("push worker re-baselined at %s: %s", path, exc)
            self._baseline(now)
        else:
            try:
                self._cursors = WorkerCursors.from_json(json.loads(raw))
            except (ValueError, TypeError) as exc:
                logger.warning(
                    "push worker re-baselined at %s: the stored position is unusable (%s)",
                    path,
                    exc,
                )
                self._baseline(now)
            else:
                self._acks = self.store.acknowledgement_map()
                notif_store = self._notification_store()
                # Seed the in-memory read/dismiss map from the SAME store snapshot
                # as the high water. Unlike ``self._acks`` (re-baselined from the
                # whole map on every restart), ``inbox_read_cursor`` IS durable:
                # rows in ``(inbox_read_cursor, snapshot_hw]`` already hold their
                # current state in ``marks`` so the first pass advances over them
                # quietly (no restart burst, matching ``_acks``), while any write
                # landing AFTER the snapshot has ``seq > snapshot_hw`` and differs
                # from ``marks`` for an existing id — so it cannot be missed.
                marks, snapshot_hw = notif_store.read_state_marks_with_high_water(
                    limit=INBOX_READ_MARKS_CAP
                )
                self._inbox_read_marks = marks
                upgraded = False
                if self._cursors._notification_cursor_missing:
                    self._cursors.notification_cursor = notif_store.high_water()
                    self._cursors._notification_cursor_missing = False
                    upgraded = True
                if self._cursors._inbox_read_cursor_missing:
                    self._cursors.inbox_read_cursor = snapshot_hw
                    self._cursors._inbox_read_cursor_missing = False
                    upgraded = True
                if upgraded:
                    # Persist the upgraded cursor(s) without touching attention.db positions.
                    self._written = None
                else:
                    # Record what is already on disk, so the write-skip in
                    # :meth:`_save` is armed from the first tick: without this the
                    # first tick after every restart rewrites an identical file.
                    self._written = self._cursors.as_json()
        self._loaded = True

    def _notification_store(self) -> NotificationStore:
        if self._notification_store_override is not None:
            return self._notification_store_override
        return NotificationStore(self.config_dir)

    def _baseline(self, now: float) -> None:
        """Take the position that makes "nothing from before enabling" true."""
        revision = self.store.revision()
        # ``superseded_since(0)`` is a bounded read by construction: the store
        # prunes ``supersede_log`` to its newest 256 rows, and the newest row is
        # the only thing the baseline needs.
        superseded = self.store.superseded_since(0)
        notif_store = self._notification_store()
        marks, inbox_hw = notif_store.read_state_marks_with_high_water(limit=INBOX_READ_MARKS_CAP)
        self._cursors = WorkerCursors(
            publication_cursor=int(revision[0]),
            supersede_cursor=int(superseded[-1]["sequence"]) if superseded else 0,
            attention_sequence=0,
            enabled_at=now,
            notification_cursor=notif_store.high_water(),
            inbox_read_cursor=inbox_hw,
            # Seeded by the first :meth:`_collect_asks` of this same pass.
            _asks_missing=True,
        )
        self._inbox_read_marks = marks
        self._acks = self.store.acknowledgement_map()
        self._save()

    # -- the /seen nudge -----------------------------------------------------

    def note_ack(self, *, device_id: str, conversation: str, acknowledged: int) -> None:
        """A ``/seen`` landed: this device acted, on this conversation (ADR §3.1).

        A HINT, not an emit: the caller has already written the receipt, and the
        correction is a consequence of that read moving rather than a second ack
        path — so nothing here acknowledges, writes a receipt or touches a
        ``deliveries`` row, and the next pass decides from the store whether
        there is anything to correct. What the hint buys is §3.2's ``exclude``:
        without it a tick-detected change cannot name the acting device ("absent
        means exclude nobody"), so the device the user just read on would be
        woken to re-read state it already has.

        BOTH HALVES ARE CARRIED, and they are what make the exclusion exact
        rather than approximate. A hint is a claim about ONE change, and the pass
        applies it only when that change is one it is actually carrying: the
        conversation must have moved in the read being diffed, and the receipt's
        own ``acknowledged`` value must be the one that read returned. Without
        them a hint that outlived its change would be subtracted from whatever
        change came next — on another conversation (review round 1, m1) or on a
        NEWER receipt of the same one (review round 2, m2), where the acting
        devices would both be excluded and, with no device left, the correction
        dropped outright.

        NOT CONSUMED HERE, and that is the point of the split. The pass takes the
        hints BEFORE it reads the acknowledgement map, so a hint it takes always
        describes a receipt written before that read — the receipt precedes the
        nudge, because the route acks first — and therefore a change in the map
        that pass diffs. The one case that order alone cannot cover (a receipt an
        earlier pass already consumed while its nudge was still in flight) is
        covered by the two match terms above: the hint matches neither a later
        pass's movement of that conversation nor a newer receipt of it, so it is
        spent rather than applied, the acting device is corrected like every other
        device, and a correction is never dropped for lack of a recipient — one
        benign extra silent wake, the window §3.1 states, and the badge is right
        on its next read either way.

        ``device_id``, ``conversation`` and ``acknowledged`` are the worker's own
        vocabulary: the conversation is the store key (``session/<id>``), not a
        handle, and ``acknowledged`` is the value the receipt moved it to
        (``state()["revision"][1]`` — the same watermark
        ``acknowledgement_map()`` returns), so a later receipt on that
        conversation is a DIFFERENT value and cannot match this hint. A desk ack
        sends no hint at all — the TUI and the desktop write straight into the
        store and the tick detects them — which is the same thing as a device
        list that excludes nobody.
        """
        if not device_id or not conversation:
            return
        with self._nudge_lock:
            self._nudge_exclude.add((device_id, conversation, int(acknowledged)))

    def _take_nudged_devices(self) -> set[tuple[str, str, int]]:
        """The ``(device, conversation, acknowledged)`` hints left since the last pass.

        ONE CALL PER PASS, taken BEFORE the acknowledgement-map read and cleared
        whether or not anything moved: a hint describes the change the pass is
        about to read, and one held over would describe a pass that has already
        happened.
        """
        with self._nudge_lock:
            taken = set(self._nudge_exclude)
            self._nudge_exclude.clear()
        return taken

    # -- the three deltas ----------------------------------------------------

    def _desk_gate(self, now: float) -> "_DeskGate":
        """Read the presence ONCE for this pass and decide which rule applies.

        ADR 0008 §3.3 version skew: a reporter that sends desk fields gets the
        desk rule; a presence with NO desk report (an app older than
        ``features.desk_presence``, or the legacy bool seam) keeps today's
        focus rule for one release. After that release the legacy branch goes
        and "no desk report" reads as unknown, i.e. notify.
        """
        if self._legacy_presence is not None:
            return _DeskGate(active=bool(self._legacy_presence()), legacy=True)
        presence = self._desk()
        if not presence.desk_reported:
            return _DeskGate(active=presence.attended, legacy=True)
        return _DeskGate(
            active=presence.desk_active(now),
            legacy=False,
            presence=presence,
            last_input_at=presence.last_input_at(now),
        )

    def _collect(self, now: float, gate: "_DeskGate") -> None:
        """Refresh the pending set from the three reads, and gate it.

        Positions that need no emit are RESOLVED here rather than returned: the
        cursor's job is to be the durable position, and this method is the only
        one that knows which of the positions it just read will never carry an
        emit.
        """
        # Gate 4 is a property of the COMPUTER, not of the row (§2.3), so it is
        # read once per pass: a computer with no device it may deliver to has
        # nothing to emit for, and every candidate below resolves rather than
        # waits (see :meth:`_live_device_ids` for why it is a skip, not a
        # deferral). The IDS are read rather than a yes/no because the
        # attention emit below subtracts §3.2's ``exclude`` from them.
        devices = self._live_devices()
        deliverable = bool(devices)

        # Positions a PENDING emit already speaks for. A digest covers a whole
        # batch, and while it is in the queue the rows it covers must not be
        # re-derived as fresh candidates: re-deriving them mints a second,
        # different key for one batch, which is exactly the duplicate §3.4's
        # ``Idempotency-Key`` exists to prevent (review round 1, B1). The rows are
        # still re-EVALUATED below — the ack path depends on that — only the
        # re-creation is skipped.
        covered = {sequence for item in self._pending.values() for sequence in item.sequences}

        # 1. The supersede cursor first, because a heal is the one change the
        #    publication cursor cannot see (ADR §2.1): a correction rewrites the
        #    row in place and moves neither ``MAX(sequence)`` nor
        #    ``SUM(acknowledged)``.
        entries = self.store.superseded_since(self._cursors.supersede_cursor)
        if entries:
            newest = int(entries[-1]["sequence"])
            # THE STORE PRUNES ITS OWN HEAL LOG (``supersede_log`` keeps its
            # newest 256 rows), so a downtime longer than that loses the identity
            # of the oldest heals while ``revision()`` still reports that heals
            # happened. The condition is computable from this read alone: the
            # rows are contiguous seqs, so anything past the cursor that is not
            # in the list was pruned. The response is the ADR's own — re-baseline
            # to the newest, say ONE line naming what could not be carried, and
            # do not sweep: a lost heal identity costs one push correction, and
            # the badge is read from the machine and is right on the next read.
            lost = newest - self._cursors.supersede_cursor - len(entries)
            if lost > 0:
                logger.warning(
                    "push worker re-baselined the supersede cursor to %d: %d heal(s) "
                    "were pruned before it could carry them",
                    newest,
                    lost,
                )
                self._cursors.supersede_cursor = newest
                self._seen_supersede = max(self._seen_supersede, newest)
                entries = []
        for entry in entries:
            sequence = int(entry["sequence"])
            self._seen_supersede = max(self._seen_supersede, sequence)
            if sequence in self._resolved_supersedes:
                continue
            conversation = str(entry["conversation"])
            if not deliverable or not self._is_candidate(conversation):
                self._discard_positions(supersedes=(sequence,))
                continue
            if sequence in covered:
                continue
            self._add_completion(conversation, supersedes=(sequence,), now=now, gate=gate)

        # 2a. Asks raised mid-run. Before the publications so that, when an ask
        #     and the end-of-run completion of the run that raised it land in one
        #     pass, the ask is already pending (or in the ledger) when the
        #     completion asks whether the ask has spoken for it.
        self._collect_asks(now, gate, deliverable=deliverable)

        # 2. The publication cursor: new completions.
        for row in self.store.published_since(self._cursors.publication_cursor):
            sequence = int(row["sequence"])
            self._seen_publication = max(self._seen_publication, sequence)
            if sequence in self._resolved_publications:
                continue
            conversation = str(row["conversation"])
            if not deliverable or not self._is_candidate(conversation):
                self._discard_positions(publications=(sequence,))
                continue
            if sequence in covered:
                continue
            self._add_completion(conversation, publications=(sequence,), now=now, gate=gate)

        # 2b. The notification cursor: high-priority local inbox items (parked
        #     gates and explicit agent notify(priority="high")). Uses its own
        #     sequence namespace independent of attention.db.
        covered_notifications = {
            seq for item in self._pending.values() for seq in item.notifications
        }
        notif_limit = 64
        notif_store = self._notification_store()
        notif_rows, notif_high_water = notif_store.high_priority_since_with_high_water(
            self._cursors.notification_cursor, limit=notif_limit
        )
        for row in notif_rows:
            seq = int(row["seq"])
            self._seen_notification = max(self._seen_notification, seq)
            if seq in self._resolved_notifications:
                continue
            notif_kind = _notification_push_kind(str(row.get("key") or ""))
            session_id = str(row.get("session_id") or "")
            if (
                not deliverable
                or notif_kind is None
                or not self._is_notification_candidate(session_id)
            ):
                self._discard_positions(notifications=(seq,))
                continue
            if seq in covered_notifications:
                continue
            self._add_notification(row, notif_kind=notif_kind, seq=seq, now=now, gate=gate)
        # When fewer than ``notif_limit`` matching rows were returned, every seq
        # up to ``notif_high_water`` in the same WAL snapshot was either handled
        # above or is non-high / already read / dismissed. Advancing
        # ``_seen_notification`` lets ``_advance`` move ``notification_cursor``
        # past quiet tails instead of rescanning them every tick.
        if len(notif_rows) < notif_limit:
            self._seen_notification = max(self._seen_notification, notif_high_water)

        # 3. The acknowledgement map, diffed against the last tick. An ack is a
        #    durable change to the same watermark ``unseen`` is computed from, and
        #    the phone has to be told to re-read: that is the attention emit.
        #    ``exclude`` comes from the nudges the ``/seen`` route left since this
        #    pass's predecessor — a tick-detected change (the TUI's or the
        #    desktop's ack) never knows who acknowledged, and sends none (§3.2).
        #
        #    THE HINTS ARE TAKEN BEFORE THE MAP IS READ, and that order is what
        #    makes a hint mean something. A route acks its receipt and only then
        #    nudges, so a hint taken here describes a receipt written before this
        #    read, and its change is therefore in the map being diffed. Taking it
        #    after the read would let a receipt that landed inside the gap sit in
        #    ``exclude`` while its conversation sits outside ``acked``, which is
        #    how one change's actor gets skipped on another change's correction
        #    (review round 1, m1).
        hints = self._take_nudged_devices()
        current = self.store.acknowledgement_map()
        acked = sorted(
            conversation
            for conversation, value in current.items()
            if self._acks.get(conversation) != value
        )
        self._acks = current
        # ... and each hint is applied ONLY to the change it names, because the
        # order above cannot cover the case where a hint outlives its own change:
        # a pass that read the receipt and consumed it while the nudge was still
        # in flight. Two terms, and both are needed. The conversation must be one
        # this read moved, or a spent hint would be subtracted from somebody
        # else's change (review round 1, m1); and the value must be the one this
        # read returned, or a hint survives a NEWER receipt on the same
        # conversation, excludes a device that did not cause that later read, and
        # — with every live device excluded — drops the correction outright
        # (review round 2, m2).
        moved = set(acked)
        exclude = {
            device
            for device, conversation, acknowledged in hints
            if conversation in moved and current.get(conversation) == acknowledged
        }
        # §3.2's exclusion, applied where it means something: the recipients are
        # the live devices MINUS the ones that just acted, so a correction
        # addressed at nobody is not sent at all — "an ack with no other device
        # emits nothing", because the only device that could render it already
        # has the state it would be asked to re-read. The change is still
        # consumed either way: ``self._acks`` has moved above, which is what
        # keeps the same ack from being emitted again on the next pass (the
        # detector state §3.1 says the nudge consumes).
        #
        # NOT GATED BY PRESENCE, deliberately (QA round 1, O-1). §2.3's presence
        # gate is a DEFERRAL for a completion banner, and it cannot apply to an
        # emit whose trigger IS the ack; this form carries no ``alert``, so a
        # desktop window being attended is no reason to leave every other device
        # stale. The ADR's own Q5/Q6 read it the same way — gate 1 (``unseen``)
        # cannot suppress a correction that exists because the read moved.
        #
        # ONE EMIT PER PASS, not one per changed conversation (QA round 1, O-2):
        # the form names no conversation and carries no record, so N frames would
        # be N identical silent wakes telling each device to do the same one
        # thing — re-read the machine — which is what §2.1's "at most one emit per
        # change" asks for. A shape that needs per-conversation addressing would
        # be a different emit type, not this one.
        # 3b. Inbox read/dismiss state on ``notifications.db``. Viewing or
        #     dismissing inbox items on desktop writes ``read_rev``/``dismissed_at``
        #     (re-stamping ``items.seq``) WITHOUT touching ``attention.db``
        #     receipts, and phones otherwise keep stale blue dots and banners.
        #     Reuse the same silent ``attention`` wake as a "re-read your inbox
        #     and reconcile" hint — no new wire shape, so ``count`` stays the
        #     listing unread count and no ``alert`` is ever attached.
        inbox_read_moved = False
        inbox_cursor = self._cursors.inbox_read_cursor
        for _batch in range(INBOX_READ_MAX_BATCHES):
            inbox_rows, batch_hw = notif_store.changes_since_with_high_water(
                inbox_cursor, limit=INBOX_READ_BATCH
            )
            if not inbox_rows:
                break
            for inbox_row in inbox_rows:
                inbox_cursor = max(inbox_cursor, int(inbox_row["seq"]))
                item_id = str(inbox_row["id"])
                # Compare the BOOLEAN read/dismiss verdict, not raw ``read_rev``:
                # a content update bumps ``revision`` past ``read_rev`` (making
                # the row unread again) without moving ``read_rev``, and a
                # repeat write to an already-unread row changes neither flag.
                state = (
                    int(inbox_row["read_rev"]) >= int(inbox_row["revision"]),
                    inbox_row["dismissed_at"] is not None,
                )
                previous = self._inbox_read_marks.get(item_id)
                if previous is None:
                    # First sighting of a NEW row after baseline is creation,
                    # not a read-state move (section 2b owns pushing new urgent
                    # rows). Record its baseline so a LATER read/dismiss of it
                    # IS caught. Never evict tracked ids: evicting would turn a
                    # known item back into "first sighting" and hide its next
                    # change, so past the cap extra new ids simply go untracked.
                    if len(self._inbox_read_marks) < INBOX_READ_MARKS_CAP:
                        self._inbox_read_marks[item_id] = state
                    continue
                if previous != state:
                    inbox_read_moved = True
                    self._inbox_read_marks[item_id] = state
            if len(inbox_rows) < INBOX_READ_BATCH:
                # Fewer than a full page: the snapshot held nothing else past
                # ``inbox_cursor`` up to ``batch_hw``, so skip any quiet tail.
                inbox_cursor = max(inbox_cursor, batch_hw)
                break
        # Advance ``inbox_read_cursor`` independently of ``notification_cursor``
        # and once folded into ``_inbox_read_marks`` above — the same detector-
        # state rule as ``self._acks = current`` at line 1043. An unaccepted
        # ``EVENT_ATTENTION`` stays in ``_pending`` under its own idempotency
        # key and is retried by ``_drain``; re-reading consumed ``seq`` rows
        # every tick would instead mint fresh keys for one logical change.
        self._cursors.inbox_read_cursor = max(self._cursors.inbox_read_cursor, inbox_cursor)

        # When ``inbox_read_moved`` is true, do NOT carry ``attention.db``'s
        # actor ``exclude`` hints: an inbox read's actor is unknown to this scan
        # (the ``/seen`` nudge may belong to a different change), and waking
        # every live device — the actor's own idempotent reconcile included —
        # is safe whereas excluding a device that missed the read is not.
        effective_exclude = set() if inbox_read_moved else exclude
        recipients = [device for device in devices if device not in effective_exclude]
        if (acked or inbox_read_moved) and recipients:
            key = self._mint_emit()
            self._pending.setdefault(
                key,
                _PendingEmit(
                    key=key,
                    kind=EVENT_ATTENTION,
                    emit_id=uuid.uuid4().hex,
                    exclude=tuple(sorted(effective_exclude)),
                ),
            )

    # -- asks raised mid-run ---------------------------------------------------

    def _read_open_asks(self) -> dict[str, dict[str, Any]] | None:
        """Every OPEN ask on this machine by ledger key, or ``None`` if unreadable.

        The hook, and why it is this one: an ask raised mid-run is written to
        ``asks.jsonl`` and the derived index (``<config>/asks/<session>.json``) by
        whichever process raised it (``AskQueue._refresh`` rewrites the entry on
        every change), and the index is exactly what the phone's asks sheet and
        the desktop's ``/asks`` route read. The worker already runs on the daemon's
        2 s scan, so one more cheap directory read per pass sees every raise
        without a new thread, a new store or an edit in the queue. The read
        applies the deadline against NOW (``asks.store`` re-derives a stale
        ``open``), so a timed-out ask is not open here.

        Team Bridge requests and cross-session relay rows are not conversation
        asks of this session (their own owners notify), so they are left out.
        """
        # ``unreadable=set()`` is what makes a failed read OBSERVABLE: without it
        # ``index_asks`` swallows a directory or entry that cannot be read and
        # answers as if it were empty, which this worker would then take for
        # "every ask was withdrawn" and resolve held pushes as moot.
        unreadable: set[str] = set()
        try:
            rows = ask_store.index_asks(self.config_dir, unreadable=unreadable)
        except OSError as exc:
            logger.warning("push worker could not read the ask index: %s", exc)
            return None
        if unreadable:
            logger.warning(
                "push worker could not read %d ask index entr%s; holding ask pushes this pass",
                len(unreadable),
                "y" if len(unreadable) == 1 else "ies",
            )
            return None
        open_asks: dict[str, dict[str, Any]] = {}
        for row in rows:
            if row.get("status") != ask_store.STATUS_OPEN:
                continue
            if row.get("relay") or ask_store.is_native_bridge_request(row):
                continue
            session_id = str(row.get("session_id") or "")
            ask_id = str(row.get("ask_id") or "")
            if not session_id or not ask_id:
                continue
            open_asks[f"{session_id}/{ask_id}"] = dict(row)
        return open_asks

    def _collect_asks(self, now: float, gate: "_DeskGate", *, deliverable: bool) -> None:
        """Queue one push for each open ask this worker has not considered.

        ONE PUSH PER ASK, ONCE: an ask is considered exactly when it is first
        seen open and absent from the ledger. It then either becomes a pending
        emit (ledger written when that emit resolves) or is written to the ledger
        as skipped right here. Everything else that can change about it — answered,
        withdrawn, timed out — is handled by :meth:`_settle_deferred` and
        :meth:`_compose`, which drop the pending emit.
        """
        current = self._read_open_asks()
        if current is None:
            self._open_asks_fresh = False
            return
        self._open_asks_fresh = True
        self._open_asks = current
        stamp = int(now * 1000)
        ledger = self._cursors.asks
        if self._cursors._asks_missing:
            # Enablement or an upgrade: everything open now was raised before
            # this worker could push it, so none of it is pushed (the baseline's
            # rule, for asks).
            for key in current:
                ledger.setdefault(key, [ASK_SKIPPED, stamp])
            self._cursors._asks_missing = False
        pending_asks = {
            item.ask_session + "/" + item.ask_id
            for item in self._pending.values()
            if item.kind == EVENT_ASK
        }
        for key, row in sorted(
            current.items(), key=lambda pair: int(pair[1].get("created_at") or 0)
        ):
            if key in ledger or key in pending_asks:
                continue
            session_id = str(row["session_id"])
            if not deliverable or not self._is_notification_candidate(session_id):
                ledger[key] = [ASK_SKIPPED, stamp]
                continue
            self._add_ask(row, now=now, gate=gate)
        self._prune_ask_ledger(current, stamp)

    def _prune_ask_ledger(self, current: Mapping[str, Any], stamp: int) -> None:
        """Bound the ledger: drop rows whose ask is gone for good, then the oldest."""
        ledger = self._cursors.asks
        pending = {
            item.ask_session + "/" + item.ask_id
            for item in self._pending.values()
            if item.kind == EVENT_ASK
        }
        for key, (_state, handled_at) in list(ledger.items()):
            if (
                key not in current
                and key not in pending
                and stamp - handled_at > ASK_LEDGER_KEEP_MS
            ):
                del ledger[key]
        # Never an ask that is still open or pending: forgetting it would read it
        # as newly raised and re-send it. The open set is already bounded
        # (``OPEN_ASK_CAP`` per session), so this cannot be pinned open forever.
        overflow = len(ledger) - ASK_LEDGER_MAX
        if overflow > 0:
            evictable = [key for key in ledger if key not in current and key not in pending]
            for key in sorted(evictable, key=lambda k: ledger[k][1])[:overflow]:
                del ledger[key]

    def _add_ask(self, row: Mapping[str, Any], *, now: float, gate: "_DeskGate") -> None:
        """Queue the push for one newly raised ask, held unless it is Urgent.

        THE HOLD is the completion's (ADR 0008 rule 1, PHONE <= DESKTOP): while a
        person is at an active desk that can banner, the phone says nothing and
        the item waits for the presence to lapse (:meth:`_due`) or for the desk to
        have shown it (:meth:`_settle_deferred`). THE EXCEPTION is an Urgent ask
        (``urgent`` on the row — a deadline of 15 minutes or less, derived by
        ``asks.policy.is_urgent``): it expires before a lapsed presence would
        release it, so holding it is the same as losing it, and it is pushed
        even while the desktop is attended. ``attention: always`` bypasses the
        hold for the same reason it does for every other needs-you item.
        """
        session_id = str(row["session_id"])
        ask_id = str(row["ask_id"])
        key = ask_emit_key(session_id, ask_id)
        if key in self._pending:
            return
        item = _PendingEmit(
            key=key,
            kind=EVENT_ASK,
            conversations=(f"session/{session_id}",),
            emit_id=uuid.uuid4().hex,
            high_urgency=True,
            ask_session=session_id,
            ask_id=ask_id,
            ask_created_at=int(row.get("created_at") or 0),
        )
        self._pending[key] = item
        if bool(row.get("urgent")):
            return
        attention = self._attention_mode()
        holds = gate.holds(None, origin="", needs_user=True, attention=attention) or (
            not gate.legacy
            and gate.active
            and attention != "always"
            and self._attending(session_id)
        )
        if holds:
            item.deferred_since = now

    def _asks_covered(self, session_id: str | None) -> bool:
        """Whether every open ask of this session has already been pushed or queued.

        The end-of-run ``needs_user`` completion says "this run is waiting on
        you", which a push for the ask itself already said. When EVERY open ask of
        the session is pushed (ledger) or on its way (pending), the completion
        would be a second banner for the same question, so it is not sent. If
        any open ask is not covered — never seen, skipped, or none open at all —
        the completion keeps its own rules, exactly as before.
        """
        if not session_id or not self._open_asks:
            return False
        keys = [key for key in self._open_asks if key.startswith(f"{session_id}/")]
        if not keys:
            return False
        pending = {
            item.ask_session + "/" + item.ask_id
            for item in self._pending.values()
            if item.kind == EVENT_ASK
        }
        return all(
            key in pending or self._cursors.asks.get(key, [""])[0] == ASK_PUSHED for key in keys
        )

    def _is_candidate(self, conversation: str) -> bool:
        """Whether a moved conversation needs the phone told about it.

        Gates 1 and 2 of §2.3, in order: ``unseen`` still true for the
        completion, and ``notify`` — the flag the store COMPUTES per run and the
        worker must never derive. Gate 3 (presence) is not asked here because its
        answer is a deferral rather than a decision, and gate 4 (a live device)
        is a property of the computer rather than of the row.
        """
        state = self.store.state(conversation)
        # ADR 0009 §3 push-worker edit 1. ``row_is_routable`` is unseen, a
        # notifiable kind, and ``needs_user`` OR ``notify``: a run that ended on
        # an ask it opened is a candidate WHATEVER ``notify`` says (a wake run
        # ending on ``ask_user`` has ``notify = False``). The stamp already means
        # "opened in this run's window", so no dedup is added here: a later run
        # ending with the same ask open carries ``needs_user = 0`` and falls
        # through to ``notify`` like any row.
        if not push_routing.row_is_routable(state):
            return False
        # The ROUTING rule per computer: a non-mobile completion is a candidate
        # only under ``completions_scope: all``, a needs-you row only under
        # ``attention != never``; errors route whatever their origin. The master
        # and category switches stay with ``_preference_gate``. A non-candidate
        # resolves without an emit and the cursor advances (module header).
        if not push_routing.any_device_routes_row(
            state, self._device_preferences(), self._live_devices()
        ):
            return False
        return self._desktop_would_announce(
            conversation, state.get("kind"), mobile=push_routing.is_mobile_origin(state)
        )

    def _is_notification_candidate(self, session_id: str) -> bool:
        """Whether a local ``notifications.db`` high-priority item may push."""
        if (
            not session_id
            or session_id in PSEUDO_SESSION_IDS
            or session_id in (".", "..")
            or Path(session_id).name != session_id
        ):
            return False
        preferences = self._device_preferences()
        defaults = mobile_push_devices.PREFERENCE_DEFAULTS
        if not any(
            preferences.get(str(device), defaults).get("attention", "away") != "never"
            for device in self._live_devices()
        ):
            return False
        from local_operator.session.runtime.serving import session_may_announce

        directory = self.config_dir / "sessions" / session_id
        handle = SimpleNamespace(transcript=SimpleNamespace(directory=directory))
        return session_may_announce(handle)

    def _device_preferences(self) -> dict[str, dict[str, Any]]:
        """The registry's resolved switches; unreadable imposes no preference.

        "No preference" is the absent-defaults (``PREFERENCE_DEFAULTS``), so an
        unreadable registry still routes by the operator's policy defaults
        rather than silencing or widening anything.
        """
        if self._preferences is not None:
            return {str(key): dict(value) for key, value in self._preferences().items()}
        try:
            return mobile_push_devices.device_preferences(self.config_dir)
        except (mobile_push_devices.PushRegistryCorrupt, OSError):
            return {}

    def _attention_mode(self) -> str:
        """The computer's ``attention`` mode for the hold: ``always`` wins.

        Completion emits fan out to every device of the computer, so the most
        permissive live device decides, exactly as ``completions`` does: one
        phone set to "Always" gets a needs-you item at once.
        """
        preferences = self._device_preferences()
        defaults = mobile_push_devices.PREFERENCE_DEFAULTS
        modes = {
            preferences.get(str(device), defaults).get("attention", "away")
            for device in self._live_devices()
        }
        return "always" if "always" in modes else "away"

    def _desktop_would_announce(
        self, conversation: str, kind: Any, *, mobile: bool = False
    ) -> bool:
        """The desktop banner's OWN gates, asked of a pushed completion (parity).

        WHY: the operator, 2026-11-14 — "only notify under the same circumstances
        that the UI notifies … It seems to be now giving me notification spam on
        every single completed task". The store's ``notify`` flag (gate 2 above)
        already settles wake/monitor triggers, peer-only runs, ``no_reply`` quiet
        ends and the proactive veto, but the desktop's completion banner
        (``serving.SessionRuntime._announce_completion``) refuses three more
        cases the push lane never asked about, and on a machine running dozens
        of delegated agent sessions the second one is the spam:

        1. ``notifications_enabled()`` False — the env kill switch or the
           config flag (``tui/notify.py``);
        2. ``session_may_announce`` False — a session the operator's own
           listings hide (subagent, exec worker, agent-opened run), judged by
           ``resume.is_user_session`` on the transcript dir's ``origin.json``;
        3. ``kind`` outside ``BRIDGE_NOTIFIABLE_KINDS`` (complete/error/retired).

        Each is the SAME function or constant the desktop calls, never a
        re-derivation, so the two surfaces cannot drift. The session handle the
        desktop predicate takes is shaped here from ``<config>/sessions/<id>`` —
        the layout ``mobile.daemon._durable_user_session_dir`` and the listing
        address — and a conversation that is not a ``session/<id>`` identity has
        no directory: ``session_may_announce``'s own documented answer for that
        is YES ("a question that cannot be put must not silence a banner"), so it
        is followed here rather than invented. Runs on the worker's thread with
        a config read and one small file read; nothing touches the loop.
        """
        from local_operator.server.utils.desktop_sessions import BRIDGE_NOTIFIABLE_KINDS
        from local_operator.session.runtime.serving import session_may_announce
        from local_operator.tui.notify import notifications_enabled

        if kind not in BRIDGE_NOTIFIABLE_KINDS:
            return False
        # ADR 0009 §3 edit 1: a MOBILE-origin row skips only the desktop's own
        # kill switch. A user who turned desktop banners off still wants the
        # phone to hear about what they started there; the kind gate and
        # ``session_may_announce`` (a hidden subagent stays hidden) still apply.
        if not mobile and not notifications_enabled():
            return False
        session_id = _session_id_of(conversation)
        directory = (
            self.config_dir / "sessions" / session_id
            # The daemon's own traversal guard (``_durable_user_session_dir``).
            if session_id not in (None, "", ".", "..") and Path(session_id).name == session_id
            else None
        )
        handle = SimpleNamespace(transcript=SimpleNamespace(directory=directory))
        return session_may_announce(handle)

    def _add_completion(
        self,
        conversation: str,
        *,
        publications: tuple[int, ...] = (),
        supersedes: tuple[int, ...] = (),
        now: float,
        gate: "_DeskGate",
    ) -> None:
        """Queue one completion emit, or defer it behind the presence gate.

        The key is composed HERE and not at send time, because §3.4's recipe is
        the record's CONTENT (``sha256(completion_token ‖ anchor_id ‖ kind)``):
        composing it early is what makes a heal mint a DIFFERENT key, so the
        correction is a new delivery that idempotency cannot swallow. A deferred
        item is moved to the back of the queue's attention by carrying
        ``deferred_since`` — the emit must be composed at the moment it is
        actually sent, because §3.2's ``count`` is "the machine's unread count at
        composition time".
        """
        state = self.store.state(conversation)
        token = state.get("completion_token")
        anchor = state.get("anchor_id")
        kind = state.get("kind")
        if not isinstance(token, str) or not isinstance(anchor, str) or not isinstance(kind, str):
            # A conversation whose state holds no completion cannot be described
            # on the wire, and there is nothing to retry: it is resolved so the
            # cursor moves rather than being pinned on a row the store cannot
            # name.
            self._resolved_publications |= set(publications)
            self._resolved_supersedes |= set(supersedes)
            return
        origin = str(state.get("origin") or "")
        needs_user = bool(state.get("needs_user"))
        is_high = needs_user or kind == "error"
        key = completion_emit_key(token, anchor, kind)
        existing = self._pending.get(key)
        if (
            existing is None
            and needs_user
            and kind == "complete"
            and self._asks_covered(_session_id_of(conversation))
        ):
            # Push-on-raise already told the phone about every question this run
            # is waiting on; the end-of-run banner would be the same ask twice.
            self._resolved_publications |= set(publications)
            self._resolved_supersedes |= set(supersedes)
            return
        if existing is None:
            existing = _PendingEmit(
                key=key,
                kind=EVENT_COMPLETION,
                conversations=(conversation,),
                # The machine's identity for this emit (§3.2), minted with the
                # item and reused by every retry: it is what the cloud's delivery
                # record is keyed on, so it must not move between attempts of one
                # emit.
                emit_id=uuid.uuid4().hex,
                high_urgency=is_high,
            )
            self._pending[key] = existing
        else:
            existing.high_urgency = existing.high_urgency or is_high
        existing.publications += tuple(
            sequence for sequence in publications if sequence not in existing.publications
        )
        existing.supersedes += tuple(
            sequence for sequence in supersedes if sequence not in existing.supersedes
        )
        if (
            push_routing.is_mobile_origin(state)
            and existing.attempts == 0
            and self._attending(_session_id_of(conversation) or "")
        ):
            # ADR 0009 §3 edit 3: a mobile-origin item is never held, and the
            # ONE presence fact that suppresses it is rung 1: its card is on an
            # attended desktop window right now, in front of the user.
            self._resolve(existing)
            return
        # ADR 0008 rule 1: hold only when a person is at the desk AND this desk
        # can banner the kind. A desk that cannot (no feed, permission denied,
        # kind not advertised) is G10: the phone is the only surface left.
        # ADR 0009 narrows it by origin and the ``attention`` preference.
        if (
            gate.holds(
                kind,
                origin=origin,
                needs_user=needs_user,
                attention=self._attention_mode(),
            )
            and existing.deferred_since is None
        ):
            existing.deferred_since = now
        if existing.deferred_since is not None:
            self._absorb_superseded(conversation, existing)

    def _add_notification(
        self,
        row: Mapping[str, Any],
        *,
        notif_kind: str,
        seq: int,
        now: float,
        gate: "_DeskGate",
    ) -> None:
        """Queue one high-priority ``notifications.db`` emit or defer behind presence."""
        item_id = str(row.get("id") or "")
        revision = int(row.get("revision") or 1)
        notif_key = str(row.get("key") or "")
        session_id = str(row.get("session_id") or "")
        if not item_id or not session_id:
            self._discard_positions(notifications=(seq,))
            return
        is_gate = notif_key.startswith("gate:")
        # Prune expired cooldown stamps so the dict stays bounded by recent bursts.
        self._notified_item_at = {
            known_id: ts
            for known_id, ts in self._notified_item_at.items()
            if now - ts < NOTIFICATION_PUSH_COOLDOWN_S
        }
        # Keyed watcher updates (revision > 1, non-gate) honour the 30-min per-item
        # cooldown so recurring monitors cannot buzz the phone every few minutes.
        if revision > 1 and not is_gate:
            last_sent = self._notified_item_at.get(item_id)
            if last_sent is not None and now - last_sent < NOTIFICATION_PUSH_COOLDOWN_S:
                self._discard_positions(notifications=(seq,))
                return
        attention = self._attention_mode()
        # Legacy presence (no desk idle/lock fields): if the user is focused on
        # this session, a parked gate card is already in band right in front of
        # them. Under ADR 0008 desk presence (``gate.legacy == False``), never
        # discard on arrival — defer so ``_settle_deferred`` enforces
        # ``surfaced_at + SEEN_GRACE_S`` and still emits if the user walked away
        # with the window open.
        if (
            is_gate
            and gate.legacy
            and gate.active
            and attention != "always"
            and self._attending(session_id)
        ):
            self._discard_positions(notifications=(seq,))
            return
        key = notification_emit_key(item_id, revision)
        existing = self._pending.get(key)
        if existing is None:
            existing = _PendingEmit(
                key=key,
                kind=EVENT_NOTIFICATION,
                conversations=(f"session/{session_id}",),
                emit_id=uuid.uuid4().hex,
                notification_item_id=item_id,
                notification_revision=revision,
                notification_key=notif_key,
                high_urgency=True,
            )
            self._pending[key] = existing
        if seq not in existing.notifications:
            existing.notifications += (seq,)
        # Fold older never-attempted revisions of the same inbox item so only
        # the newest revision emits while the cursor waits for it.
        for other_key, other in list(self._pending.items()):
            if (
                other is existing
                or other.kind != EVENT_NOTIFICATION
                or other.first_attempt_at is not None
                or other.notification_item_id != item_id
            ):
                continue
            existing.notifications += tuple(
                s for s in other.notifications if s not in existing.notifications
            )
            del self._pending[other_key]
        # Under ADR 0008, defer attending gates even if ``not presence.delivers(None)``
        # because the gate card renders in-band inside the focused window;
        # ``_settle_deferred`` resolves on post-surface input or gate resolution,
        # and releases to the phone once the desk goes away unanswered.
        holds = gate.holds(
            None,
            origin="",
            needs_user=True,
            attention=attention,
        ) or (
            is_gate
            and not gate.legacy
            and gate.active
            and attention != "always"
            and self._attending(session_id)
        )
        if holds and existing.deferred_since is None:
            existing.deferred_since = now

    def _absorb_superseded(self, conversation: str, keep: _PendingEmit) -> None:
        """Fold this conversation's OLDER never-attempted completions into ``keep``.

        BOUNDED STATE, now that a deferral has no time limit. INVARIANT: at most
        ONE never-attempted completion per conversation is pending, so the
        deferred set is bounded by the number of distinct conversations that are
        unseen, ``notify``, and unannounced by the desktop — each of which a
        read, a desktop claim or the presence lapse ends. An older completion of
        the same conversation is already stale by construction (``_compose``
        refuses a key the record has moved past), so pushing it is never right;
        its positions move into ``keep`` rather than being resolved, so the
        cursor still waits for the item that actually speaks for them.
        """
        for key, item in list(self._pending.items()):
            if (
                item is keep
                or item.kind != EVENT_COMPLETION
                or item.first_attempt_at is not None
                or item.conversations != (conversation,)
            ):
                continue
            keep.publications += tuple(p for p in item.publications if p not in keep.publications)
            keep.supersedes += tuple(p for p in item.supersedes if p not in keep.supersedes)
            del self._pending[key]

    def _settle_deferred(self, now: float, gate: "_DeskGate") -> None:
        """End the deferrals the desktop has already answered: phone <= desktop.

        TWO RULES, chosen per pass by :meth:`_desk_gate`:

        - DESK RULE (ADR 0008 §3.3 rule 4, an app that sends desk fields): the
          evidence below no longer drops on its own. It stamps ``surfaced_at``,
          and the item is dropped only once trusted input lands STRICTLY after
          ``surfaced_at + SEEN_GRACE_S``. That is what fixes G2: a banner shown
          to an empty desk is followed by no input, so the item stays held and
          rule 5 releases it to the phone once the desk goes away.
        - LEGACY FOCUS RULE (no desk report, one release only): the evidence
          drops at once, exactly as #4101 shipped and as described below.

        Run every pass, BEFORE the drain, so a presence lapse never releases an
        item the desktop has dealt with. Two ways the desktop answers, and both
        RESOLVE the item (a drop, not a loss — the desktop is where the user is):

        1. RUNG 1 — an attended window is SHOWING this conversation. Mirrors
           ``desktop_feed.DesktopFeed._focus_policy_for``
           (``local_operator/server/utils/desktop_feed.py`` — the
           ``if presence.attending(session_id): return None`` branch): the card
           is in band on its own stream and the desktop raises nothing, so the
           phone raises nothing either, now or after the user leaves. Both read
           the SAME predicate, ``DesktopPresence.attending``. This also covers
           the feed's bridged-conversation skip (``if identity in bridged:
           continue``): a bridged session the user is looking at is rung 1 here.
        2. ANNOUNCED — a desktop surface claimed the toast
           (``AttentionStore.delivered``). For a session the window is NOT
           showing, ``_focus_policy_for`` answers ``"always"``: the desktop
           banners it and that banner claims the token. The user at the desk was
           told; repeating it on the phone when they walk away is the duplicate.

        What stays deferred is what the desktop has NOT announced (e.g. a
        bridged session whose renderer frame is ``when_unfocused`` while another
        window is focused); the presence lapse releases those, still unseen.
        """
        for item in list(self._pending.values()):
            if item.kind == EVENT_ASK:
                self._settle_ask(item, now, gate)
                continue
            if item.kind == EVENT_NOTIFICATION:
                row = self._notification_store().get_item(item.notification_item_id)
                if (
                    row is None
                    or row.get("dismissed_at") is not None
                    or int(row.get("read_rev") or 0) >= item.notification_revision
                    or int(row.get("revision") or 0) > item.notification_revision
                ):
                    self._resolve(item)
                    continue
                if item.deferred_since is None:
                    continue
                conversation = item.conversations[0] if item.conversations else ""
                session_id = _session_id_of(conversation) or ""
                is_gate = item.notification_key.startswith("gate:")
                announced = int(row.get("delivered_rev") or 0) >= item.notification_revision
                if gate.legacy:
                    if announced or (is_gate and gate.active and self._attending(session_id)):
                        self._resolve(item)
                    continue
                if item.surfaced_at is None and (
                    announced or (is_gate and self._attending(session_id))
                ):
                    item.surfaced_at = now
                if (
                    item.surfaced_at is not None
                    and gate.last_input_at is not None
                    and gate.last_input_at > item.surfaced_at + SEEN_GRACE_S
                ):
                    self._resolve(item)
                continue
            if item.kind != EVENT_COMPLETION or item.deferred_since is None:
                continue
            conversation = item.conversations[0] if item.conversations else ""
            session_id = _session_id_of(conversation) or ""
            token = self.store.state(conversation).get("completion_token")
            announced = isinstance(token, str) and self.store.delivered(conversation, token)
            if gate.legacy:
                if announced or (gate.active and self._attending(session_id)):
                    self._resolve(item)
                continue
            # Positive evidence only, never an inference from time: the banner
            # claimed, or the card is on an attended window right now.
            if item.surfaced_at is None and (announced or self._attending(session_id)):
                item.surfaced_at = now
            if (
                item.surfaced_at is not None
                and gate.last_input_at is not None
                and gate.last_input_at > item.surfaced_at + SEEN_GRACE_S
            ):
                self._resolve(item)

    def _settle_ask(self, item: _PendingEmit, now: float, gate: "_DeskGate") -> None:
        """Drop a pending ask push the world has moved past; end its hold if seen.

        An ask that is no longer OPEN — answered on any surface, declined,
        dismissed, withdrawn by the asker, or past its deadline — is dropped, held
        or not, and never sent: a push for a question nobody can answer any more
        is noise. Only a SUCCESSFUL read of the ask index counts as "no longer
        open"; a failed read leaves the item pending (see ``_open_asks``).

        A held ask follows the same two rules as a held completion, on the one
        piece of positive evidence an ask has — the card is on an attended window
        (rung 1): the legacy rule drops it at once, the desk rule drops it only
        once input lands strictly after the grace. An ask has no desktop banner
        claim to read, so there is no "announced" arm.
        """
        if self._open_asks_fresh and f"{item.ask_session}/{item.ask_id}" not in (
            self._open_asks or {}
        ):
            self._resolve(item)
            return
        if item.deferred_since is None:
            return
        attending = self._attending(item.ask_session)
        if gate.legacy:
            if gate.active and attending:
                self._resolve(item)
            return
        if item.surfaced_at is None and attending:
            item.surfaced_at = now
        if (
            item.surfaced_at is not None
            and gate.last_input_at is not None
            and gate.last_input_at > item.surfaced_at + SEEN_GRACE_S
        ):
            self._resolve(item)

    # -- the emit ------------------------------------------------------------

    def _drain(self, now: float, desk_active: bool) -> list[EmitRecord]:
        """Send what may go now, oldest first, and close out what cannot.

        Order matters at the edges: the completions go before the badge
        correction, so a tick that carries both tells the phone about the work
        before it tells it to re-read.
        """
        records: list[EmitRecord] = []
        for _key, item in self._emissions(now, desk_active):
            # An earlier emit in this same pass may have resolved this item (the
            # ack path drops a whole batch), so membership is re-checked here.
            if item.key in self._pending:
                records.append(self._attempt(item, now))
        return records

    def _emissions(self, now: float, desk_active: bool) -> list[tuple[str, _PendingEmit]]:
        """The queue in the order it must leave, applying the burst rule.

        More than the window's remaining ``BURST_LIMIT`` budget of eligible
        completions in ONE pass become a
        single digest rather than four banners (ADR §2.1's "catch-up is bounded
        and coalesced"; the same ceiling the desktop feed holds). The digest
        replaces the batch rather than following the first ``BURST_LIMIT`` of it,
        which is what "emits one digest push naming the count" asks for, and it
        is the difference between a phone that buzzes three times on a reconnect
        and one that buzzes once.

        A completion still inside its presence deferral is NOT eligible and does
        not count toward the burst: it is not a banner that was coalesced, it is
        a banner whose gate has not opened.

        EVERY kind goes through :meth:`_due`, the digest included. A digest is a
        first-class retryable item with its own key (§2.1's retry rule is one
        rule, not one per shape), and an attention correction that ignored the
        interval would spend the frozen budget roughly twenty times faster on the
        one emit whose key cannot be re-derived from the record (review round 1,
        m1).
        """
        ready_urgent = [
            (key, item)
            for key, item in self._pending.items()
            if item.high_urgency
            and item.kind in (EVENT_COMPLETION, EVENT_NOTIFICATION, EVENT_ASK)
            and (item.kind != EVENT_ASK or self._open_asks_fresh)
            and self._due(item, now, desk_active)
        ]
        # Notifications, then asks (oldest raise first), then completions. An ask
        # is NEVER folded into a digest and spends none of the burst budget, like
        # every other high-priority Needs-you item: two asks in a row are two
        # pushes, and the open-ask cap (``OPEN_ASK_CAP``) is what bounds a flood.
        ready_urgent.sort(
            key=lambda pair: (
                {EVENT_NOTIFICATION: 0, EVENT_ASK: 1}.get(pair[1].kind, 2),
                (
                    pair[1].ask_created_at
                    if pair[1].kind == EVENT_ASK
                    else (
                        min(pair[1].notifications or pair[1].sequences)
                        if (pair[1].notifications or pair[1].sequences)
                        else 0
                    )
                ),
                pair[0],
            )
        )
        ready_completions = [
            (key, item)
            for key, item in self._pending.items()
            if item.kind == EVENT_COMPLETION
            and not item.high_urgency
            and self._due(item, now, desk_active)
        ]
        others = [
            (key, item)
            for key, item in self._pending.items()
            if item.kind in (EVENT_ATTENTION, EVENT_DIGEST) and self._due(item, now, desk_active)
        ]

        # Only baseline completions that have NEVER been on the wire may fold
        # into a digest. High-priority Needs-you items (gates, asks, urgent
        # notices, errors) are NEVER folded into a generic digest.
        fresh = [(key, item) for key, item in ready_completions if item.first_attempt_at is None]
        # THE DESKTOP'S PER-WINDOW BUDGET (``desktop_feed`` BURST, "per WINDOW,
        # not per tick"). INVARIANT: within one ``BURST_WINDOW_S`` the phone
        # raises at most ``BURST_LIMIT`` fresh completion banners plus ONE
        # digest — never more than the desktop's own 3 singles + 1 digest, so a
        # trickle cannot out-buzz the desk, and deferred items released together
        # on a presence lapse fold exactly as a fresh burst does. Retries are not
        # counted: they are the same emit, already budgeted.
        if now - self._window_started >= BURST_WINDOW_S:
            self._window_started = now
            self._window_singles = 0
            self._window_digested = False
        if fresh and self._window_digested:
            # The window already said "N more"; later items wait for the next
            # window, still pending and still re-gated, as the desktop holds them.
            held = {key for key, _item in fresh}
            ready_completions = [pair for pair in ready_completions if pair[0] not in held]
            fresh = []
        if len(fresh) > BURST_LIMIT - self._window_singles:
            digest = self._digest(fresh)
            if digest is not None:
                key, item = digest
                folded = {old_key for old_key, _member in fresh}
                for old_key in folded:
                    self._pending.pop(old_key, None)
                self._pending[key] = item
                self._window_digested = True
                remaining = [(key, item) for key, item in ready_completions if key not in folded]
                return [*ready_urgent, *remaining, (key, item), *others]
        self._window_singles += len(fresh)
        ordered = sorted(
            ready_completions,
            key=lambda pair: min(pair[1].sequences) if pair[1].sequences else 0,
        )
        return [*ready_urgent, *ordered, *others]

    def _digest(
        self,
        members: list[tuple[str, _PendingEmit]],
    ) -> tuple[str, _PendingEmit] | None:
        """Fold a batch of eligible completions into ONE digest emit.

        THE THIRD TYPE, AND IT IS VISIBLE ON PURPOSE (ADR §2.1's burst rule, as
        the lane ruled it on 2026-10-01). §3.2 fixes the attention form's
        envelope as a silent, best-effort wake, so a coalesced catch-up riding it
        would arrive with no banner, no body and no count a user could read — the
        opposite of "one digest push naming the count". ``type: "digest"`` is
        the signal, and the ALERT object the machine composes (a house state plus
        the count) is the text the user reads.

        THE ID IS MINTED HERE, WHEN THE WINDOW CLOSES, and it is PERSISTED in the
        state file — a restart that re-folds this same window must wear the SAME
        key (§3.4 at ``5da35710``). That is what makes an attempt the
        same emit: a key re-derived per attempt would hand one batch a new
        identity on every pass, so a cloud that delivered but lost its ``202``
        could not dedupe, and the cursor would pin behind a batch that keeps
        wearing new names (review round 1, B1). The window's identity is the SET
        OF POSITIONS it speaks for; a batch that has grown is a different window
        and mints its own id, so a genuine second burst is never deduped away.

        A batch with no sequence behind it (only possible if two members share a
        key, which §3.4's content recipe makes a collision) is refused rather
        than emitted: an emit that would not move a cursor is an emit that would
        be re-sent forever.
        """
        publications = tuple(sequence for _key, item in members for sequence in item.publications)
        supersedes = tuple(sequence for _key, item in members for sequence in item.supersedes)
        if not publications and not supersedes:
            return None
        emit_id = self._window_emit_id(publications, supersedes)
        key = digest_emit_key(emit_id, self.computer)
        # The batch is formed from members that are all ready to go NOW, so the
        # digest inherits no deferral of its own: every member's gate has already
        # opened, and re-deferring the set would hold a push past the bound the
        # window exists to enforce.
        conversations = tuple(
            conversation for _key, item in members for conversation in item.conversations
        )
        return key, _PendingEmit(
            key=key,
            kind=EVENT_DIGEST,
            publications=publications,
            supersedes=supersedes,
            conversations=conversations,
            emit_id=emit_id,
        )

    def _window_emit_id(self, publications: tuple[int, ...], supersedes: tuple[int, ...]) -> str:
        """The emit id for this window: the persisted one when it IS this window.

        SAMENESS IS THE POSITION SET, exactly (§3.4). A restart mid-window
        re-reads the same rows behind the same cursor, so the persisted
        ``emit_id`` is reused and the retry wears the key the cloud may already
        have seen. A batch that has grown, or that is a later burst, is a
        DIFFERENT window and mints its own id — reusing the id there would let
        the cloud dedupe a delivery whose update the user never saw, which is the
        opposite failure.

        Persisted at mint time rather than at the end of the pass, because the
        wire attempt happens between the two: a process that dies after the cloud
        took the emit and before the pass closed would otherwise come back with
        no memory of which identity it used.
        """
        pending = self._cursors.digest_window
        if isinstance(pending, dict) and (
            pending.get("publications") == list(publications)
            and pending.get("supersedes") == list(supersedes)
        ):
            return str(pending["emit_id"])
        emit_id = uuid.uuid4().hex
        self._cursors.digest_window = {
            "emit_id": emit_id,
            "publications": list(publications),
            "supersedes": list(supersedes),
        }
        self._save()
        return emit_id

    def _due(self, item: _PendingEmit, now: float, desk_active: bool) -> bool:
        """Whether this item may be attempted NOW.

        Three cases, and they are the whole of the scheduling policy:

        - a deferred completion is due ONLY when the presence is gone (ADR 0008
          rule 5: ``desk_active`` false — idle past the threshold, locked,
          stale or untrusted; or, under the one-release legacy rule, focus
          lost). No separate time bound: under the desk rule the operator's
          ``away_after_s`` IS the bound. The other ways a deferral ends never
          reach here: an ack makes it a non-candidate, so ``_collect``
          discarded it (:meth:`_discard_positions`), and "seen at the desk"
          resolved it in :meth:`_settle_deferred`;
        - an item that has never been attempted is due as soon as it exists;
        - anything already attempted retries on the wire interval, with the same
          key. An item that has exhausted its attempts is resolved by
          :meth:`_attempt`, so it never reaches this test again.
        """
        if item.deferred_since is not None:
            return not desk_active
        if item.last_attempt_at is None:
            return True
        return now - item.last_attempt_at >= EMIT_RETRY_INTERVAL_S

    def _attempt(self, item: _PendingEmit, now: float) -> EmitRecord:
        """One wire attempt, and the bookkeeping the cursor depends on.

        A refusal does NOT move a cursor (§2.1: it advances only on the cloud's
        accept), which is what makes a refused push survive a restart. The item
        is retried with the same key until the attempts or the window are spent,
        and then it is dropped with ONE log line so the cursor can never be
        blocked forever by one undeliverable item.
        """
        if item.body is None:
            body = self._compose(item)
            if body is None:
                self._resolve(item)
                return EmitRecord(
                    kind=item.kind, idempotency_key=item.key, accepted=False, status=0
                )
            item.body = body
        if item.first_attempt_at is None:
            item.first_attempt_at = now
        item.attempts += 1
        item.last_attempt_at = now
        started = time.monotonic()
        verdict = self.transport(dict(item.body), idempotency_key=item.key)
        _log_wire_attempt(item, verdict, time.monotonic() - started)
        if isinstance(verdict, EmitAccepted):
            if item.kind == EVENT_NOTIFICATION and item.notification_item_id:
                self._notified_item_at[item.notification_item_id] = now
            item.accepted = True
            self._resolve(item)
            return EmitRecord(kind=item.kind, idempotency_key=item.key, accepted=True, status=202)
        if item.attempts >= EMIT_RETRY_ATTEMPTS or (
            item.first_attempt_at is not None and now - item.first_attempt_at > EMIT_RETRY_WINDOW_S
        ):
            logger.warning(
                "push worker dropped a %s emit after %d attempts (last status %s): %s",
                item.kind,
                item.attempts,
                verdict.status,
                item.key,
            )
            self._resolve(item)
        return EmitRecord(
            kind=item.kind,
            idempotency_key=item.key,
            accepted=False,
            status=verdict.status,
        )

    def _compose(self, item: _PendingEmit) -> dict[str, Any] | None:
        """Build the §3.2 emit body for one item, or ``None`` if it cannot be.

        Composed at the first attempt rather than when the item was queued, so
        ``count`` is the machine's unread count at the moment of composition
        (§3.2's field table) — a deferred item may sit for hours, and a
        count taken when it was queued would be a number the phone reads as
        current.
        """
        count = self._count()
        emit_id = item.emit_id or uuid.uuid4().hex
        payload: dict[str, Any]
        # The digest's member kinds, for the preference gate below; empty for
        # the other two forms (a completion carries its own ``kind``).
        digest_kinds: Sequence[str] = ()
        # ADR 0009: the member rows themselves, so the preference gate judges
        # each by its routing category (origin, ``needs_user``), not by kind.
        route_states: list[Mapping[str, Any]] = []
        sound, sound_custom = self._sound()
        if item.kind == EVENT_COMPLETION:
            conversation_identity = item.conversations[0] if item.conversations else ""
            session_id = _session_id_of(conversation_identity)
            handle = self._handle(session_id)
            state = self.store.state(conversation_identity)
            route_states = [state]
            token = state.get("completion_token")
            anchor = state.get("anchor_id")
            kind = state.get("kind")
            if handle is None or not isinstance(token, str) or not isinstance(kind, str):
                return None
            if completion_emit_key(token, str(anchor), kind) != item.key:
                # The record moved on since the key was minted: this item's
                # content no longer exists, so its emit is stale by
                # construction. Resolved, not re-keyed — the move that changed
                # the content has its own cursor read and its own emit.
                return None
            # FLOOR AT 1 (PR #3989 review R1). The snapshot ``count`` reads was
            # built before this tick collected the item, so a completion
            # published in between is missing from it — and when it is the only
            # unread conversation the banner would read "0 conversations need
            # you". The candidacy gate already proved THIS conversation is
            # unseen and listed, so 1 is a true lower bound. ``None`` (the
            # degraded read) stays ``None``: inventing a number there is exactly
            # what the degraded form refuses.
            completion_count = None if count is None else max(1, count)
            needs_user = bool(state.get("needs_user"))
            is_high = needs_user or kind == "error"
            wire_kind = "ask" if (needs_user and kind == "complete") else kind
            payload = completion_payload(
                computer=self.computer,
                conversation=handle,
                completion_token=token,
                kind=wire_kind,
                emit_id=emit_id,
                count=completion_count,
                sound=sound,
                sound_custom=sound_custom,
                # The alert names the session and previews the turn (operator
                # request, 2026-11-14), composed by the desktop's own composer
                # from this directory — only when every live phone allows
                # previews (``_previews_allowed``) AND the desktop's privacy
                # switch is on (applied inside compose). This runs on the tick's
                # worker thread, never the event loop, because compose reads
                # the transcript.
                session_dir=_session_dir_of(self.config_dir, session_id),
                previews=self._previews_allowed(),
                urgency=URGENCY_HIGH if is_high else None,
            )
        elif item.kind == EVENT_NOTIFICATION:
            row = self._notification_store().get_item(item.notification_item_id)
            if (
                row is None
                or row.get("dismissed_at") is not None
                or int(row.get("read_rev") or 0) >= item.notification_revision
                or int(row.get("revision") or 0) > item.notification_revision
            ):
                return None
            notif_kind = _notification_push_kind(str(row.get("key") or ""))
            session_id = str(row.get("session_id") or "")
            handle = self._handle(session_id)
            if notif_kind is None or handle is None:
                return None
            # Route strictly under category ``attention`` (enabled + attention != never),
            # independent of the ``completions`` switch.
            route_states = [{"kind": notif_kind, "needs_user": True}]
            notif_count = None if count is None else max(1, count)
            payload = notification_payload(
                computer=self.computer,
                conversation=handle,
                item_id=item.notification_item_id,
                revision=item.notification_revision,
                kind=notif_kind,
                emit_id=emit_id,
                count=notif_count,
                sound=sound,
                sound_custom=sound_custom,
                session_dir=_session_dir_of(self.config_dir, session_id),
                session_name=str(row.get("session_title") or ""),
                detail=_notification_detail(row, notif_kind),
                previews=self._previews_allowed(),
            )
        elif item.kind == EVENT_ASK:
            # Re-read at composition: an ask answered, withdrawn or timed out in
            # the moment since it was queued is not pushed.
            row = (self._open_asks or {}).get(f"{item.ask_session}/{item.ask_id}")
            handle = self._handle(item.ask_session)
            if row is None or handle is None:
                return None
            route_states = [{"kind": "ask", "needs_user": True}]
            ask_count = None if count is None else max(1, count)
            payload = ask_payload(
                computer=self.computer,
                conversation=handle,
                ask_id=item.ask_id,
                emit_id=emit_id,
                count=ask_count,
                sound=sound,
                sound_custom=sound_custom,
                session_dir=_session_dir_of(self.config_dir, item.ask_session),
                detail=_first_question(row),
                previews=self._previews_allowed(),
            )
        elif item.kind == EVENT_DIGEST:
            # The coalesced catch-up: a set, so it names no conversation and
            # carries no record field — and its own TYPE, which is what makes it
            # a visible alert rather than the attention form's silent wake. The
            # alert's leading phrase is the SET's honest state, so the members'
            # kinds are read here (the batch is small by construction, and this
            # runs once per emit rather than once per pass).
            kinds: list[str] = []
            for conversation in item.conversations:
                member_state = self.store.state(conversation)
                route_states.append(member_state)
                member_kind = member_state.get("kind")
                if isinstance(member_kind, str):
                    kinds.append(member_kind)
            digest_kinds = kinds
            payload = digest_payload(
                computer=self.computer,
                count=count,
                emit_id=emit_id,
                kinds=kinds,
                sound=sound,
                sound_custom=sound_custom,
            )
        else:
            # The badge correction: it stands for no record at all and carries a
            # count and nothing the app could deep-link to.
            payload = attention_payload(
                computer=self.computer,
                count=count,
                emit_id=emit_id,
                # ``None``, not ``[]``: §3.2 reads "absent means exclude nobody",
                # and an empty list would be a second spelling of it. A tick-
                # detected change has nothing here at all.
                exclude=list(item.exclude) if item.exclude else None,
            )
        gated = self._preference_gate(payload, digest_kinds, route_states=route_states)
        if gated is None:
            return None
        payload = gated
        rows = list(self._report_block()) if self._report_block is not None else None
        if SOUND_CUSTOM_FIELD in payload:
            # The cloud picks the custom file PER DEVICE, so an emit naming one
            # must say, for every device it may reach, whether that device holds
            # it — including when no coalescer is wired (the block is then the
            # readiness rows alone, each a real registry fact).
            rows = self._with_readiness(rows or [], payload[SOUND_CUSTOM_FIELD])
        # An EMPTY block is sent as no block: the wired coalescer answers [] on
        # the common tick where nothing is due, and ``"devices": []`` would be a
        # second spelling of "absent" on a wire the cloud decodes strictly.
        if not rows:
            return payload
        return emit_body(payload, rows)

    def _with_readiness(
        self, rows: Sequence[Mapping[str, Any]], sound_custom: str
    ) -> list[dict[str, Any]]:
        """``rows`` plus ``sound_custom_ready`` per live device; never raises.

        An unreadable registry yields every row marked NOT ready rather than an
        exception: not-ready plays the ``sound`` fallback, which is the honest
        answer when the machine cannot tell, and a push must never stall on it.
        """
        try:
            facts = mobile_push_devices.credential_facts(self.config_dir)
        except (mobile_push_devices.PushRegistryCorrupt, OSError):
            facts = []
        return with_sound_readiness(rows, facts, sound_custom, now=self._clock())

    def _sound(self) -> tuple[str, str | None]:
        """``(data.sound, data.sound_custom)`` for the emit being composed; never raises.

        Read at composition, like ``count``: the sound section is LIVE, so a
        change in /settings applies to the next push without a daemon restart,
        and ``read_config_values`` memoises an unchanged file to one fstat.

        A read that fails (``None``: a torn editor save, a bad byte) repeats the
        LAST GOOD value, as that reader's contract asks ("keep what it had"): a
        user who turned sound off must not hear Soft pulse because a save raced
        a push. The default is used only when no good read has happened yet.
        Waiting for a clean read instead would delay a banner the user is
        waiting for, and an exception here would stall every queued emit
        (#3405 R1-M1), so anything unexpected degrades the same way.

        The second value is ``data.sound_custom`` (``c_<sha16>``, or ``None``),
        read under the same rule: the custom stem needs the custom index as well
        as the config, and both are remembered together from the last good read
        so a torn read cannot pair one setting's sound with another's stem.
        """
        try:
            values = read_config_values(self.config_dir)
            if values is not None:
                self._last_sound = (push_sound(values), selected_push_stem(values))
        except Exception:  # noqa: BLE001 — a sound setting must never block a push
            logger.warning("push worker could not read the sound setting", exc_info=True)
        if self._last_sound is not None:
            return self._last_sound
        return push_sound({}), None

    def _handle(self, session_id: str | None) -> str | None:
        """The conversation handle for one session id, or ``None``.

        Minted through ``push_handles`` so there is one spelling of the recipe —
        the push's ``conversation`` is the same handle the aggregate read serves
        and the deep link resolves — and a key this build cannot use leaves the
        item unresolvable rather than emitting a conversation the phone could
        never open. One bounded line and no ``exc_info``, the log hygiene the
        handle module states for its refusal.
        """
        if session_id is None:
            return None
        try:
            handles = push_handles.conversation_handles(self.config_dir, [session_id])
        except (push_handles.PushHandleKeyCorrupt, OSError) as exc:
            logger.warning(
                "push worker has no conversation handle (%s): %s",
                push_handles.key_path(self.config_dir),
                exc,
            )
            return None
        return handles[0] if handles else None

    # -- positions -----------------------------------------------------------

    def _resolve(self, item: _PendingEmit) -> None:
        """Close an item: it is accepted, or it is decided not to be sent.

        A digest takes its window's identity with it — §3.4 at ``5da35710`` clears
        it on the same three exits the completion path uses
        (the cloud's ``202``, the third failure, the drop-with-log), and this
        path adds its own: the gate that made the item moot. Leaving the id
        behind would let the NEXT burst wear a key the cloud has already seen,
        and its dedupe would swallow a real banner.
        """
        self._pending.pop(item.key, None)
        self._resolved_publications |= set(item.publications)
        self._resolved_supersedes |= set(item.supersedes)
        self._resolved_notifications |= set(item.notifications)
        if item.kind == EVENT_ASK:
            # The ledger is the ask's cursor: written on EVERY exit (accepted,
            # dropped, moot) so a resolved ask is never considered again, and
            # tagged so the end-of-run path can tell "pushed" from "skipped".
            self._cursors.asks[f"{item.ask_session}/{item.ask_id}"] = [
                ASK_PUSHED if item.accepted else ASK_SKIPPED,
                int(self._clock() * 1000),
            ]
        if item.kind == EVENT_DIGEST:
            self._cursors.digest_window = None

    def _advance(self, now: float) -> None:
        """Move each cursor over everything resolved behind its lowest blocker.

        The cursor is a POSITION, not a count of emits, so it can only move to
        the largest position such that everything at or below it is resolved.
        Nothing may be skipped over: an item still pending at position *n* holds
        the cursor at *n-1*, which is exactly what makes a deferred or refused
        push survive a restart (§2.1).
        """
        publications = [
            sequence for item in self._pending.values() for sequence in item.publications
        ]
        supersedes = [sequence for item in self._pending.values() for sequence in item.supersedes]
        notifications = [
            sequence for item in self._pending.values() for sequence in item.notifications
        ]
        # With nothing pending, the cursor moves to the newest position this pass
        # actually read — otherwise it would never move at all, the resolved set
        # above it would grow with the machine's history, and every tick would
        # re-scan the same rows.
        if publications:
            self._cursors.publication_cursor = min(publications) - 1
        else:
            self._cursors.publication_cursor = max(
                self._cursors.publication_cursor, self._seen_publication
            )
        if supersedes:
            self._cursors.supersede_cursor = min(supersedes) - 1
        else:
            self._cursors.supersede_cursor = max(
                self._cursors.supersede_cursor, self._seen_supersede
            )
        if notifications:
            self._cursors.notification_cursor = min(notifications) - 1
        else:
            self._cursors.notification_cursor = max(
                self._cursors.notification_cursor, self._seen_notification
            )
        # Resolved-but-above-the-cursor bookkeeping is dropped below the cursor:
        # it exists only to stop a re-emit while a lower item is pending, so it
        # is bounded by the backlog rather than by the machine's history.
        self._resolved_publications = {
            sequence
            for sequence in self._resolved_publications
            if sequence > self._cursors.publication_cursor
        }
        self._resolved_supersedes = {
            sequence
            for sequence in self._resolved_supersedes
            if sequence > self._cursors.supersede_cursor
        }
        self._resolved_notifications = {
            sequence
            for sequence in self._resolved_notifications
            if sequence > self._cursors.notification_cursor
        }

    def _discard_positions(
        self,
        *,
        publications: tuple[int, ...] = (),
        supersedes: tuple[int, ...] = (),
        notifications: tuple[int, ...] = (),
    ) -> None:
        """Resolve positions that no longer need an emit, and the items over them.

        Two callers, one rule. A position read for the first time and found
        ineligible (``notify`` off, already read, no device to deliver to) never
        had an item, and resolving the position is the whole of it. A position
        whose PENDING item has just stopped being eligible — an ack landed while
        the item sat in its presence deferral — must take the item with it, or
        the deferral would keep a push alive for something the user has already
        read. That is ADR §2.3's "the deferral terminates early on an ack", and
        it is a DROP rather than an emit: pushing a completion the user has read
        is the noise the gate exists to prevent, so it is not logged as a loss.
        """
        self._resolved_publications.update(publications)
        self._resolved_supersedes.update(supersedes)
        self._resolved_notifications.update(notifications)
        for _key, item in list(self._pending.items()):
            if (
                set(publications) & set(item.publications)
                or set(supersedes) & set(item.supersedes)
                or set(notifications) & set(item.notifications)
            ):
                self._resolve(item)

    def _mint_emit(self) -> str:
        """Mint the idempotency key the ATTENTION emit wears (ADR §3.4).

        The other two kinds are keyed elsewhere, each from what makes a retry the
        same emit: a completion on the record's CONTENT (``push_payload``), and a
        digest on the id minted when its coalescing window closed
        (:meth:`_digest`). The attention emit has neither — there is no record and
        no set — so its key is the machine's monotone sequence, PERSISTED as it
        is minted. That is the safer of the two possible orders: reserving the
        number before the attempt means two different emits can never wear one
        key, which is the property the cloud's dedupe rests on. The cost is
        stated rather than implied — an attention emit refused and then abandoned
        by a restart is not re-emitted under its old key, and it does not need to
        be: the badge is read from the machine and is right on the app's next
        read §1.5.
        """
        self._cursors.attention_sequence += 1
        self._save()
        return attention_emit_key(self._cursors.attention_sequence)

    # -- the machine-local gates --------------------------------------------

    def _preference_gate(
        self,
        payload: dict[str, Any],
        digest_kinds: Sequence[str],
        *,
        route_states: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any] | None:
        """Apply the devices' push preferences to one composed payload.

        Returns the payload to send (possibly with a widened ``exclude``), or
        ``None`` when no live device wants it — the caller then resolves the
        item exactly as it does a stale one, so the cursor still moves.

        Why: the operator asked for it verbatim — "there should be notification
        preferences in the settings, I have no way to turn off notifications or
        turn off certain types of notifications so now I just have to deal with
        notification spam until this setting is available". iOS cannot filter a
        remote push on the device, so the filter lives here, where the emit is
        decided. The switches and their defaults are
        ``push_devices.PREFERENCE_KEYS``.

        Category mapping: a completion's ``kind`` ``error`` is ``errors``; every
        other kind (``complete``, ``retired``, and also ``interrupted`` and
        ``closed``) is ``completions``. A digest is the set of its members'
        categories (no readable member kind counts as ``completions``). The
        attention correction belongs to no category: only ``enabled`` governs it.

        THE PER-COMPUTER LIMITATION, stated rather than implied: the cloud's
        wire forbids ``exclude`` on a completion emit (§3.2), and the cloud fans
        a completion out to every device of the computer. So a completion is
        gated per COMPUTER: skipped when NO live device wants its category, sent
        as today when at least one does — which means a device that turned a
        category off still receives it while another device of the same
        computer keeps it on. True per-device filtering of completions needs a
        cloud change and is deferred to it. The attention and digest forms DO
        permit §3.2's ``exclude`` ("the devices that must NOT be woken"), so
        there the devices that do not want the emit are added to it, and the
        emit is skipped only when nobody is left.

        THE EXCLUDE CAP: the cloud refuses more than ``MAX_EXCLUDE_IDS``
        exclude ids. When widening would cross it, the emit falls back to the
        per-computer rule above for that one emit: it goes out carrying only
        the ack-hint excludes it already had (capped too), so a device that
        opted out may be woken, rather than the whole emit being refused.

        Kept apart from ``_is_candidate`` and the count on purpose: those are
        the store's gates, these are the device's. A missing or unreadable
        registry imposes no preference (the pre-preferences behaviour) rather
        than silencing the phone; gate 4's live list still decides whether
        there is a device at all, and since that list reads the same registry,
        an unreadable registry leaves it empty and the item resolves unsent.

        Only rows in gate 4's live list are consulted: ``live`` comes from
        :meth:`_live_device_ids`, which keeps ``STATE_LIVE`` rows alone, so a
        row the unpair path tombstoned (``revoke_linked`` sets ``revoked_at``)
        is never counted as a device that wants a push, whatever its switches.
        """
        preferences = self._device_preferences()
        everything: dict[str, Any] = dict(mobile_push_devices.PREFERENCE_DEFAULTS)
        live = self._live_devices()
        emit_type = payload.get("type")

        def wants(device: str, categories: set[str]) -> bool:
            switches = preferences.get(device, everything)
            return switches["enabled"] and any(switches[name] for name in categories)

        def wants_rows(device: str) -> bool:
            # ADR 0009 §3 edit 4: a ``needs_user`` row answers to ``attention``
            # and is never judged by ``completions``; a completion answers to
            # ``completions`` AND its scope. ``push_routing`` is the predicate
            # the desktop asks too, so the two cannot drift.
            switches = preferences.get(device, everything)
            return any(push_routing.device_wants_row(switches, row) for row in route_states)

        categories: set[str]
        if emit_type == TYPE_COMPLETION:
            if route_states:
                return payload if any(wants_rows(device) for device in live) else None
            categories = {_preference_category(str(payload.get("kind", "")))}
            return payload if any(wants(device, categories) for device in live) else None
        by_rows = emit_type == TYPE_DIGEST and bool(route_states)
        if by_rows:
            categories = set()
        elif emit_type == TYPE_DIGEST:
            categories = {_preference_category(kind) for kind in digest_kinds} or {"completions"}
        else:
            # Attention: no category, the master switch alone. An empty set
            # would make ``wants`` always False, so the switch is asked direct.
            categories = set()
        excluded: set[str] = {str(device) for device in payload.get("exclude") or ()}
        for device in live:
            if device in excluded:
                continue
            keep = (
                wants_rows(device)
                if by_rows
                else (
                    wants(device, categories)
                    if categories
                    else preferences.get(device, everything)["enabled"]
                )
            )
            if not keep:
                excluded.add(device)
        if not [device for device in live if device not in excluded]:
            return None
        if len(excluded) > MAX_EXCLUDE_IDS:
            # A body past the cloud's cap is refused whole (``exclude/max_10``),
            # which would silence the devices that DO want it. Degrade instead to
            # the per-computer rule the completion form already lives with: the
            # gate above has proved some live device wants this emit, so send it
            # with just the ack-hint excludes, themselves capped. The cost is an
            # opted-out device possibly being woken, which beats dropping a
            # wanted emit. Sorted before the cut so the kept ids are stable.
            hinted = sorted({str(device) for device in payload.get("exclude") or ()})
            trimmed = {key: value for key, value in payload.items() if key != "exclude"}
            if hinted:
                trimmed["exclude"] = hinted[:MAX_EXCLUDE_IDS]
            return trimmed
        if excluded:
            # Sorted for a stable body: the body is kept across retries, but a
            # deterministic order keeps two composes of one item identical.
            return {**payload, "exclude": sorted(excluded)}
        return payload

    def _previews_allowed(self) -> bool:
        """Whether a completion banner may carry the session's name and a preview.

        The PHONES' half of the two-switch consent rule (operator decision,
        2026-11-14, PR #3990 comment 6881635039; the desktop's half,
        ``display.notification_session_name``, is applied inside compose):
        previews are on by default, and true here only when EVERY live device
        resolves ``preferences.previews`` to true (missing means true, as for
        every switch in ``push_devices.PREFERENCE_KEYS``).

        Every, not any: the cloud fans a completion out to all of the
        computer's devices and forbids ``exclude`` on that form (§3.2), so the
        only way to honour one phone's "off" is a generic banner for all. What
        is at stake is text Radient's cloud keeps for 14 days (agent-server
        ``session_push_emits``) and that crosses APNs/FCM, so this fails CLOSED:
        an unreadable registry, or no live device at all, answers False. (No
        live device means the emit is not sent anyway; False keeps the answer
        from being a vacuous "all of none agreed".)

        ONE REGISTRY LOAD (security review r2, N-1): the live list and the
        switches come from the same :func:`push_devices.preview_snapshot`, so a
        registration landing mid-gate cannot produce a live device with no
        switch on record. Should a live device still have no row (an injected
        gate-4 list, or a foreign registry), it counts as previews OFF — the
        race defaults to the generic banner. That is NOT the same as a row
        that exists without a ``previews`` key: such a row is an older app's,
        and the operator's rule keeps it on (``resolved_preferences``).
        """
        try:
            live_rows, previews = mobile_push_devices.preview_snapshot(self.config_dir)
        except (mobile_push_devices.PushRegistryCorrupt, OSError):
            return False
        live = list(self._live_devices()) if self._live_devices_injected else live_rows
        if not live:
            return False
        return all(previews.get(str(device), False) for device in live)

    def _live_device_ids(self) -> list[str]:
        """Gate 4 of §2.3: which devices this machine may deliver to.

        The ADR's own words are "the worker skips such a device entirely — no
        emit is attempted for it", and a computer whose every device is marked or
        expired therefore has nothing to emit FOR. This is a skip and not a
        deferral: a row held back for a device that does not exist yet would
        pin the cursor until one is registered, and "nothing from before
        enabling is ever pushed" is the rule the design already chose.

        The IDS rather than a count, because §3.2's ``exclude`` is subtracted
        from exactly this list: an excluded device is a device, so "are there
        devices?" is the wrong question once a nudge has named one — the right
        one is "is there one LEFT", and only the identities can answer it.

        An unreadable registry is treated as "no device is live" rather than
        raised: this runs on the ~2 s scan, and a per-tick traceback is the log
        noise the device registry warns about — the register and list routes
        already answer the operator loudly.
        """
        try:
            facts = mobile_push_devices.credential_facts(self.config_dir)
            push_ids = mobile_push_devices.push_token_device_ids(self.config_dir)
        except (mobile_push_devices.PushRegistryCorrupt, OSError):
            return []
        # Custody-only rows (location custody enrolled without a push token)
        # have no push_handle_digest: they are NEVER push delivery targets.
        return [
            str(fact["device_id"])
            for fact in facts
            if fact.get("state") == mobile_push_devices.STATE_LIVE
            and bool(fact.get("credential_live"))
            and str(fact["device_id"]) in push_ids
        ]

    def _count(self) -> int | None:
        """§3.2's ``count``: the machine's unread count at composition time.

        ``None`` is "unknown" (a degraded listing), carried through to the
        payload builders rather than coerced here: a coerced 0 would print
        "0 conversations need you" on a banner announcing a completion.
        """
        value = self._unread_count()
        if value is None:
            return None
        return max(0, int(value))

    def _store_count(self) -> int:
        """The no-daemon fallback unread count: a census over this machine's own store.

        NEVER THE PRODUCTION SOURCE. The census counts every conversation the
        store has ever published a completion for and not acked — on a
        long-lived machine that is lifetime history, and it is how the
        2026-11-14 banner came to read "47502 conversations need you" when the
        operator's real unread count was a handful. ``PushLane`` now passes the
        listing count; this stays only so the worker runs with no daemon.

        INTERIM, and named as such: §1.4's badge population is the LISTING's rows
        in the listing's snapshot, and the daemon already has that implementation
        (``SessionTable.unread_block``, S1) — a caller that has it passes
        ``unread_count`` and the push's number matches the badge exactly. The
        census here is the same question asked of the store without the listing's
        origin filter, so it can only over-count (a subagent-only or scheduled
        conversation), never under-count, and it is what keeps this module
        runnable with no daemon at all. The read is O(completions) and happens
        only when an emit is composed.
        """
        acks = self.store.acknowledgement_map()
        newest: dict[str, int] = {}
        for row in self.store.published_since(0):
            conversation = str(row["conversation"])
            if not _is_conversation_identity(conversation):
                continue
            newest[conversation] = int(row["sequence"])
        return sum(
            1 for conversation, sequence in newest.items() if sequence > acks.get(conversation, 0)
        )

    # -- the durable position ------------------------------------------------

    # -- the queue -----------------------------------------------------------

    def pending(self) -> int:
        """How many emits are queued right now.

        The backlog behind the cursor IS the queue (ADR §2.1), so this number is
        the ADR's own boundedness claim made readable: a caller — or a test —
        asserts it is flat rather than reaching into the private map.
        """
        return len(self._pending)

    def pass_held(self) -> bool:
        """Whether a pass is running right now (the single-claimant guard's state).

        Read from INSIDE a pass, where the interesting fact is that the guard is
        held: a cell that only asserts a nested pass emitted nothing cannot tell
        the guard apart from any other reason it would have had nothing to do
        (review round 2, R2-1 — the re-entrancy cell was green with the guard
        removed, because the in-flight item was not due).
        """
        return self._pass.locked()

    def _save(self) -> None:
        """Atomic 0600 write of the cursors: same discipline as the registry.

        The whole file is written every time, and it is tiny, so there is no
        partial-write case to reason about; the replace plus the pre-replace
        chmod is what keeps a reader from seeing a half-written position or a
        briefly world-readable one.

        SKIPPED WHEN NOTHING MOVED. The tick runs every ``SCAN_INTERVAL_S``
        (~2 s) and most ticks change no position, so an unconditional write would
        be a rename per tick for no durability at all.
        """
        data = self._cursors.as_json()
        if data == self._written:
            return
        path = state_path(self.config_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, tmp_name = tempfile.mkstemp(
            dir=str(path.parent), prefix=f".{PUSH_WORKER_STATE_NAME}.", suffix=".tmp"
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(self._cursors.as_json(), handle, separators=(",", ":"))
            os.chmod(tmp_name, 0o600)
            os.replace(tmp_name, path)
            self._written = data
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise


def _log_wire_attempt(
    item: _PendingEmit, verdict: EmitAccepted | EmitRefused, latency_s: float
) -> None:
    """ONE INFO line per wire attempt: the durable local record of what pushed.

    WHY: the 2026-11-15 audit of "more notifications on mobile than on desktop"
    found no local emit record at all (0 push lines in ``mobile.log``) and had to
    reconstruct 17 pushes from the attention store. This line is that record.

    PRIVACY CONSTRAINT: identifiers and counters only — the emit kind, the local
    conversation key(s) (``session/<id>``, a store key already in this machine's
    logs), the first 8 chars of the emit id, the payload's unread ``count``, the
    attempt number, the outcome and the latency. NEVER the alert title/body,
    previews, the idempotency key, push handles, device ids or tokens: the body
    is not formatted here at all, only ``count`` is lifted out of it.
    """
    body = item.body or {}
    count = body.get("count")
    if isinstance(verdict, EmitAccepted):
        outcome = "accepted"
    else:
        outcome = f"refused status={verdict.status}"
    conversations = ",".join(item.conversations[:BURST_LIMIT]) or "-"
    if len(item.conversations) > BURST_LIMIT:
        conversations += f",+{len(item.conversations) - BURST_LIMIT}"
    logger.info(
        "push emit kind=%s conversation=%s emit=%s count=%s attempt=%d outcome=%s latency_ms=%d",
        item.kind,
        conversations,
        (item.emit_id or "-")[:8],
        count if isinstance(count, int) else "-",
        item.attempts,
        outcome,
        round(latency_s * 1000),
    )


def _preference_category(kind: str) -> str:
    """The preference switch a completion ``kind`` answers to.

    ``error`` is the only ``errors`` kind; ``complete``/``retired`` are
    completions by the contract, and ``interrupted``/``closed`` ride the
    ``completions`` switch too (documented on ``push_devices.PREFERENCE_KEYS``).
    """
    return "errors" if kind == "error" else "completions"


@dataclass(frozen=True)
class _DeskGate:
    """One pass's presence verdict: hold, release, and rule 4's input time.

    ``active`` is ``desk_active(now)`` under the desk rule, or window focus under
    the legacy rule; it is the value ``_due`` releases on (rule 5). Read once
    per pass so every item in the pass is judged against the same instant.
    Never logged beyond the boolean (ADR 0008 §3.1 privacy).
    """

    active: bool
    legacy: bool
    presence: DesktopPresence | None = None
    last_input_at: float | None = None

    def holds(
        self,
        kind: str | None,
        *,
        origin: str = "",
        needs_user: bool = False,
        attention: str = "away",
    ) -> bool:
        """Rule 1: hold an arriving completion of ``kind``?

        The legacy rule held on focus regardless of kind and is kept verbatim
        for its one release. The desk rule also needs this desk to be able to
        banner the kind (G10), else the phone is the only surface that can.

        ADR 0009 §3 edit 2 narrows WHICH items the rule applies to. A
        mobile-origin item is never held: the phone is where that work was
        started. A needs-you item under ``attention: always`` is pushed at once.
        Everything else (non-mobile needs-you under ``away``, non-mobile errors,
        and non-mobile completions under ``completions_scope: all``) keeps ADR
        0008's hold.
        """
        if origin == push_routing.ORIGIN_MOBILE:
            return False
        if needs_user and attention == "always":
            return False
        if not self.active:
            return False
        if self.legacy or self.presence is None:
            return True
        return self.presence.delivers(kind)


def _desktop_presence_uncached() -> DesktopPresence:
    """The worker's production presence read: the whole lease, UNCACHED.

    UNCACHED, deliberately: ``desktop_presence``'s docstring reserves that for
    a caller whose decision is terminal, and every decision this gate takes is
    terminal in the direction that matters (a two-second-stale "at the desk"
    holds a push the user already walked away from; a stale "seen" drops it).

    The TUI viewer record is NOT consulted, and that is ADR 0006's correction
    (review M3): "a TUI is running on this machine" says nothing about whether a
    phone in a pocket should be told. The TUI-only desk probe is ADR 0008
    slice 4, and it will report through the same desk shape.
    """
    return desktop_presence(cached=False)


def _is_conversation_identity(conversation: str) -> bool:
    """Whether a store key names a conversation the app can be shown.

    The identity is ``<namespace>/<id>`` (``attention.conversation_identity``),
    and only the ``session`` namespace is a conversation a phone lists:
    ``agent/<id>`` is the durable namespace the ADR's §1.2 population excludes.
    """
    return conversation.startswith("session/")


def _session_id_of(conversation: str) -> str | None:
    """The directory name behind a conversation identity, or ``None``.

    The mint takes a session id (``push_handles.conversation_handles`` builds
    ``session/<id>`` from it), so the inverse is a parsing job and not a
    filesystem one — which is what lets a push be composed for a conversation
    whose directory has since been archived.
    """
    namespace, _, session_id = conversation.partition("/")
    if namespace != "session" or not session_id:
        return None
    return session_id


def _notification_push_kind(key: str) -> str | None:
    """Map a local ``notifications.db`` row's key to its push kind, or ``None``.

    Strict local ownership: accept parked local gates (``gate:approval:*``,
    ``gate:ask:*``) and explicit agent ``notify(priority="high")`` rows (keys
    outside :data:`SYSTEM_KEY_PREFIXES`); exclude forwarded remote rows and
    Team Bridge rows (their own owners emit their pushes).
    """
    if key.startswith("gate:approval:"):
        return "approval"
    if key.startswith("gate:ask:"):
        return "ask"
    if any(key.startswith(prefix) for prefix in SYSTEM_KEY_PREFIXES):
        return None
    return "urgent"


def _first_question(row: Mapping[str, Any]) -> str:
    """The text a push says for an ask: its first question, or ``""``.

    EMPTY FOR A SECRET QUESTION. The prose names the credential being requested
    ("Paste your OpenAI key"), and a lock-screen banner must not enumerate which
    of the user's keys a session is missing — the rule the blocking gate follows
    (``serving`` announces a secret question with no detail). The empty detail
    falls back to the house "needs your answer" copy.
    """
    questions = row.get("questions")
    if not isinstance(questions, list) or not questions:
        return ""
    first = questions[0]
    if not isinstance(first, Mapping) or first.get("secret"):
        return ""
    return str(first.get("question") or "").strip()


def _notification_detail(row: Mapping[str, Any], notif_kind: str) -> str:
    """Extract the push detail line for one ``notifications.db`` row."""
    from local_operator.tui.notify import BODIES

    title = str(row.get("title") or "").strip()
    if notif_kind in ("approval", "ask"):
        # ``raise_gate_item`` writes the state category (``"Input required"``)
        # into ``body_md`` and falls back ``title`` to ``BODIES[kind]`` when the
        # gate has no safe detail (e.g. a secret prompt). Treat that fallback as
        # empty detail so ``completion_alert`` uses the clean empty-detail copy.
        if not title or title == BODIES.get(notif_kind):
            return ""
        return title
    body_md = str(row.get("body_md") or "").strip()
    excerpt = next((line.strip() for line in body_md.splitlines() if line.strip()), "")
    if (
        title
        and excerpt
        and excerpt.lower() != title.lower()
        and not title.lower().startswith(excerpt.lower())
    ):
        return f"{title} — {excerpt}"
    return title or excerpt


def _session_dir_of(config_dir: Path, session_id: str | None) -> Path | None:
    """The session directory a completion alert is composed from, or ``None``.

    ``<config_dir>/sessions/<id>`` is the layout the desktop feed composes from
    (``desktop_feed.sessions_dir``). The id must be a bare name — the same check
    ``daemon._durable_user_session_dir`` applies — so a malformed store key can
    never point compose's reads outside the sessions tree. A missing directory is
    fine: compose degrades to its nameless fallback.
    """
    if not session_id or session_id in (".", "..") or Path(session_id).name != session_id:
        return None
    return config_dir / "sessions" / session_id
