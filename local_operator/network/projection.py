"""The remote session projection: resolving an owner, and the viewer's client.

This module is the one ``mesh-transport-identity.md`` §2.3 reserves for session
mobility, and it implements ``mesh-session-mobility.md`` §2 (resolving the owner)
and §3 (the projection) from the viewer's side.

THREE THINGS LIVE HERE, AND WHY THEY ARE ONE MODULE.

1. **``resolve_owner``** — the §2.1 first-match-wins order that answers "which
   device owns this conversation, and is it me?". It is the only place the
   question is answered, so a listing, a resume, a `/stop` and a delete all
   route the same way.
2. **``RemoteOwner``** — the injected collaborator of §3.1 for a session whose
   runtime is on a peer. It answers exactly the three questions the facade asks
   (where, how to start, how to dial) and nothing else, which is what keeps
   ``AttachedSession`` transport-agnostic: "No other member of ``AttachedSession``
   learns about the mesh" (§3.1) is the falsifiable statement a reviewer checks.
3. **``RemoteSessionClient``** — an ``AttachClient`` whose endpoint is THIS
   device's relay rather than the runtime (§3.2). Everything except ``connect``
   is inherited untouched, because every other method is a *frame*: the relay
   forwards frames, it does not implement a parallel API.

THE ZERO-PEER PROPERTY (R16, spine §10 topology 0). Nothing in this module runs
for a device with no network: a facade built with no ``owner`` uses ``LocalOwner``
(``session/owner.py``), and ``resolve_owner`` answers from the local store without
touching the relay when no catalogue is supplied. That is asserted with a spy on
the relay entry point rather than by inspection, in
``tests/unit/session/test_owner_seam.py::test_a_facade_with_no_owner_gets_the_local_one_and_records_nothing``
(this module's own test file, ``tests/unit/network/test_projection.py``, covers
the CATALOGUE — the read side — against a real relay's reply).

NAMES IT DOES NOT INVENT. The peer-side ops are the transport's
(``net_catalog``, ``net_forward``, ``net_session_move`` …) plus the three the
mobility design adds (``net_session_create``, ``net_session_engage``,
``net_session_stop``). The LOCAL ops this module drives are the transport's
§2.5 set (``stream_open``/``stream_send``/``stream_close``) plus five
``peer_*`` names declared in ``network/types.py``: the local control surface has
its own vocabulary on purpose (a name in ``LOCAL_OPS`` may never appear in
``OP_CAPABILITY``, which ``authorizer.op_tables_are_total`` enforces), and a
viewer asking its OWN relay to ask a peer is a local act with a local name.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol, runtime_checkable

from local_operator import paths
from local_operator.mobile.attach_client import (
    _READ_LIMIT_BYTES,
    ACK_TIMEOUT_S,
    DESKTOP_WATCH_CAPABILITY,
    EVENT_MUTE_CAPABILITY,
    EXCLUSIVE_MOVE_CAPABILITY,
    INPUT_MODE_CAPABILITY,
    OVERSIZED_FRAME_REASON,
    AttachClient,
    _projection_from_json,
)
from local_operator.network.types import (
    PEER_NUMBER_CEILING,
    peer_number,
    peer_whole_int,
    row_needs_claim,
)
from local_operator.notification_claims import (
    TEAM_NOT_ATTACHED_FIELD,
    TEAM_NOT_ATTACHED_SOURCE_FIELD,
    TEAM_NOT_ATTACHED_STORAGE_PREFIX,
    NoticeClaim,
    RemoteTeamRestore,
    ReplyClaim,
    is_team_not_attached_key,
    is_team_restore_session_id,
    team_not_attached_block,
    team_restore_source,
)
from local_operator.session.owner import SessionSeed
from local_operator.session.placement import (
    SessionPlacement,
    local_placement,
    read_stamp,
)
from local_operator.session.runtime.types import (
    JOURNAL_ORDER_CAPABILITY,
    MESH_PEER_MESSAGE_CAPABILITY,
    OPERATOR_SIGNATURE_CAPABILITY,
    PEER_JOURNAL_SOURCE_CAPABILITY,
    PEER_JOURNAL_SOURCE_FLAG,
    SessionRecord,
)
from local_operator.supplements.contract import SUPPLEMENTS_CAPABILITY

logger = logging.getLogger(__name__)

#: THIS BUILD'S SIDE OF THE COMPLETE-CONTRACT GATE: the receiver vocabulary —
#: the desktop DTOs and the strict omission every marshal path owes an old
#: viewer — carries the peer-source field family (docs/DESKTOP_API.md "Complete
#: peer-source contract"). A constant rather than a runtime probe because "does
#: this build know the family" is a BUILD question: a build without the reader
#: does not ship this declaration either. The dynamic half remains the OWNER's
#: advertised capability string, checked per dial below.
PEER_SOURCE_RECEIVER_SUPPORTED = True

# ---------------------------------------------------------------------------
# The local op vocabulary this module drives (declared in network/types.py)
# ---------------------------------------------------------------------------

OP_PEER_ROWS = "peer_session_rows"
OP_PEER_FACTS = "peer_session_facts"
OP_PEER_CREATE = "peer_session_create"
OP_PEER_ENGAGE = "peer_session_engage"
OP_PEER_STOP = "peer_session_stop"
#: The stored-journal read (design ``docs/design/mesh-cold-read-stored-history.md``):
#: the page a peer serves off its OWN disk, which is what a cold read renders now
#: that "no runtime" no longer means "no rows". The local name is this device's
#: own relay being told to ask outward — the same boundary the four above sit on —
#: and the peer-scope half is ``net_session_history``.
OP_PEER_HISTORY = "peer_session_history"
OP_STREAM_OPEN = "stream_open"
OP_STREAM_SEND = "stream_send"
OP_STREAM_CLOSE = "stream_close"

#: The tombstones file, beside the rest of the mesh state (§1.2): every device
#: that has handed a session away keeps one, so a moved-away id is answerable
#: rather than merely absent.
TOMBSTONES_NAME = "tombstones.json"

#: How long a row served from a peer's answer is honoured before it is stale.
#: The transport's cache owns the fan-out TTL (§9.4); this is the fence around
#: a row that has already been read, and it exists so a viewer can say
#: ``unreachable`` with an age rather than rendering old facts as live.
ROW_TTL_S = 24 * 3600.0

OwnerKind = Literal["local", "remote", "unreachable", "unknown"]


# ---------------------------------------------------------------------------
# Refusal codes (one place, so a --json consumer and the tests agree)
# ---------------------------------------------------------------------------

#: Codes, in the operator's language alongside. Every one refuses CLOSED: the
#: resolver answers "unknown" rather than "local" when it cannot tell, because
#: engaging a successor for an id nobody owns is how a moved-away session gets
#: resurrected locally (§2.1 step 4).
CODE_OWNERSHIP_REFUSED = "session.ownership_refused"
CODE_PEER_UNREACHABLE = "session.peer_unreachable"
CODE_NO_OWNER = "session.no_owner"
CODE_NOT_IN_NETWORK = "session.not_in_network"
CODE_RELAY_UNAVAILABLE = "session.relay_unavailable"
CODE_PEER_REFUSED = "session.peer_refused"


class ProjectionRefusal(Exception):
    """A refusal with a machine ``code`` and a sentence for the operator.

    The same two-parts discipline ``network.types.MeshRefusal`` keeps, and for
    the same reason: the code is what a ``--json`` consumer branches on and
    what the tests key on, the sentence is what a person reads.
    """

    def __init__(self, code: str, sentence: str) -> None:
        super().__init__(sentence)
        self.code = code
        self.sentence = sentence


#: The marker for "the row did not carry this key at all", which is a DIFFERENT answer from
#: a key that is present and unreadable (``None``, ``0``, ``""``): absent means the peer says
#: nothing about the field, so the value this client was built with survives; present means
#: the peer made a claim, and an unreadable claim falls to that field's fail-safe.
_ABSENT = object()

#: The ``age_s`` a peer row carries when its own value could not be read. The age is a
#: LOWER BOUND on staleness, so the fallback is the largest number this protocol accepts
#: (``PEER_NUMBER_CEILING``) rather than 0: a garbled age must not read as "seen seconds
#: ago". Used as both the default and the cap, so every unreadable spelling — a string, a
#: negative, a 401-digit integer, a missing key — lands on the same value.
AGE_UNKNOWN_S = float(PEER_NUMBER_CEILING)


def _peer_age(value: Any) -> float:
    """``age_s`` from a peer: unreadable, AND A CLAIMED ZERO, both mean UNKNOWN.

    WHY ZERO IS ON THE STALE SIDE (review round 3, NIT 3). Every unreadable spelling lands
    on ``AGE_UNKNOWN_S``, which renders as "last seen a very long time ago" — except ``0``,
    which parses and renders as "just now", the one reading that makes a stale peer look
    fresh. ``0`` is exactly what the pre-validator spelling ``float(value or 0.0)`` wrote
    for an age it did not know, so a mixed fleet can still send it, and a device cannot
    truthfully send it: the value is the age of the peer's process, and 0.0 s means it
    started within this microsecond. Fail safe on the ambiguous value.
    """
    age = peer_number(value, default=AGE_UNKNOWN_S, maximum=AGE_UNKNOWN_S)
    return AGE_UNKNOWN_S if age <= 0 else age


def _peer_last_user(value: Any) -> float | None:
    """``last_user_at`` from a peer: a positive number, or NO claim (``None``).

    NUMBER-OR-ABSENT is the sidebar lane's contract for this key (the desktop
    sidebar's RUNNING order reads it, falling back to ``created_at`` then
    catalogue order), and this is its parse at the mesh boundary: the value is
    read through the same ``peer_number`` every numeric peer claim goes through,
    so bools (``float(True)`` is the ``1.0``-into-1970 hazard this field's
    siblings were cleaned of), ``NaN``, infinities, negatives, containers and
    unreadable spellings all land where an absent key lands, while the
    numeric-string spelling a mixed fleet can still send is accepted. A claimed
    zero is no claim too — the refusal the renderer applies (``last_user_at <=
    0`` is "no claim", never 1970) — and nothing is ever minted here.
    """
    number = peer_number(value, default=0.0)
    return number if number > 0 else None


# ---------------------------------------------------------------------------
# The peer catalogue seam (the transport's network/catalog.py implements it)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PeerFacts:
    """One peer device, as this device knows it right now."""

    device_id: str
    name: str = ""
    network_id: str = ""
    reachable: bool = False
    reason: str = ""
    age_s: float = 0.0


def _attention_block(value: Any) -> tuple[str, str] | None:
    """``attention: {token, outcome}`` as ``(token, outcome)``, else no claim.

    A peer's row is input from another machine: anything but a dict with a
    non-empty string token is NO claim (never a raise, never a coerced value),
    which is also what an older owner's row — no key at all — reads as.
    """
    if not isinstance(value, dict):
        return None
    token = value.get("token")
    if not isinstance(token, str) or not token:
        return None
    outcome = value.get("outcome")
    return token[:128], (outcome if isinstance(outcome, str) else "")[:32]


#: The most notice blocks one row may carry, read side. It matches the owner's
#: cap (``remote_attention.NOTICES_ON_WIRE``) and is spelled here, not
#: imported, so the projection keeps no import edge into the notifications
#: package; a test asserts the two equal. A row claiming more is cut to the
#: first (newest) ones rather than refused, so one over-long list costs only
#: its tail.
NOTICES_MAX = 8


def _notices_block(value: Any) -> tuple[NoticeClaim, ...] | None:
    """The bounded ordinary ``notices`` list."""

    # Drop a malformed entry on its own; an empty result is the same as the
    # missing key of an older owner.
    if not isinstance(value, list):
        return None
    parsed = tuple(
        block for block in (_notice_block(item) for item in value[:NOTICES_MAX]) if block
    )
    return parsed or None


def _notice_block(value: Any) -> NoticeClaim | None:
    """One legacy titled notice, never a typed claim.

    Same refusal rule as :func:`_attention_block`; the revision must be a real
    positive integer (a bool is not one) because it is the episode identity the
    origin dedupes on. ``at`` (the owner item's own time, epoch ms; added
    2026-11-13) is OPTIONAL: an older owner sends none and it reads as ``0`` —
    "cannot prove it is new" — which the origin's no-backfill rule refuses
    (``notifications/remote_attention``), never a refused block.
    """
    if not isinstance(value, dict):
        return None
    key, revision = value.get("key"), value.get("revision")
    if not isinstance(key, str) or not key:
        return None
    if type(revision) is not int or revision < 1:
        return None
    priority, at = value.get("priority"), value.get("at")
    if {"kind", "code", "team_id"}.intersection(value):
        return None  # No downgrade of an old or malformed typed claim to prose.
    title = value.get("title")
    if (
        is_team_not_attached_key(key)
        or key.strip().startswith(TEAM_NOT_ATTACHED_STORAGE_PREFIX)
        or not isinstance(title, str)
        or not title
    ):
        return None
    at_ms = at if isinstance(at, int) and not isinstance(at, bool) and at > 0 else 0
    return (
        key[:256],
        revision,
        (priority if isinstance(priority, str) else "normal"),
        title[:200],
        at_ms,
    )


def _binding_name(binding: Any, key: str) -> str:
    """One name out of a peer row's ``binding`` block, or ``""`` (no claim).

    The block is a PEER's claim and is read defensively, the way every other
    federated field is: an absent block (a build older than the key), a block
    that is not an object, or a name that is not a non-empty string all land on
    ``""``. Bounded at 256 characters because a name is display text and a peer
    is not trusted to keep it short (team and profile names are far shorter).
    """
    if not isinstance(binding, dict):
        return ""
    value = binding.get(key)
    if not isinstance(value, str):
        return ""
    return value.strip()[:256]


def _binding_team_attached(binding: Any) -> bool | None:
    """The owner's ``team_attached`` claim, or ``None`` (no claim).

    Only a real bool beside a named team counts: an owner on a build older than
    the key omits it, and a truthy string or number from a peer is not a claim
    this device may read as either answer.
    """
    if not _binding_name(binding, "team"):
        return None
    value = binding.get("team_attached")
    return value if isinstance(value, bool) else None


@dataclass(frozen=True)
class PeerRow:
    """One of a peer's session rows, RE-ADDRESSED at our relay.

    ``peers`` is the topology's peer block on the federated row (§9.2):
    ``{device_id, name, network_id, reachable, age_s}``. It is part of the row
    here rather than assembled by the caller because the merge in
    ``session/catalog.py`` must be able to file a row under a device without
    inferring anything from an id's shape.
    """

    session_id: str
    device_id: str
    device_name: str = ""
    network_id: str = ""
    conversation_name: str = ""
    cwd: str = ""
    model_label: str = ""
    pid: int = 0
    kind: str = "daemon"
    state: str = ""
    # Additive claims from mixed-version peers: wait defaults to not parked;
    # nullable work counts stay unknown, never an invented measured zero.
    waiting_on: int = 0
    jobs_running: int | None = None
    subagents_running: int | None = None
    subagents_queued: int | None = None
    busy: bool = False
    #: WHAT a person is being waited on (``"approval"``/``"ask"``), the same
    #: ``str | None`` the LOCAL row publishes (``SessionRecord.pending``, carried
    #: through ``info/collect``): the federated row may not change a field's TYPE,
    #: because one client reads the local and the remote rows together and a bool
    #: beside a string is a second vocabulary for one fact. An absent or empty
    #: value is no claim, never ``False``.
    pending: str | None = None
    detached: bool = False
    capabilities: tuple[str, ...] = ()
    #: The peer's claim, as an epoch; ``0.0`` is NO claim (unreadable / absent /
    #: non-numeric) — the codebase's unknown-timestamp spelling, which every
    #: renderer's ``<= 0`` rule refuses. NOT the epoch-plus-a-second ``1.0`` it
    #: used to carry: that tested as "an old peer", but it was a REAL-looking
    #: epoch — the desktop sidebar dated it "56y", it slipped the ``<= 0``
    #: refusals, and the create-reply seed spelled the same claim ``0.0``, so
    #: the two readers disagreed about one claim (QA round 1 on #2044).
    started: float = 0.0
    #: When the person last sent this session a message, as an epoch — the
    #: desktop sidebar's RUNNING-order clock (``session/last_user.py`` is the
    #: origin's reading of it; ``mtime``/``created_at``'s unit). ``None`` is NO
    #: claim: absent, null, a bool, garbage, a negative or a claimed zero all
    #: land here (``_peer_last_user``/``peer_number``), and the consumer's
    #: fallback chain — ``created_at``, then catalogue order — runs on. Never
    #: minted here.
    last_user_at: float | None = None
    age_s: float = 0.0
    reachable: bool = True
    placement: SessionPlacement = field(default_factory=local_placement)
    origin: dict[str, Any] = field(default_factory=dict)
    archived: bool | None = None
    #: The team / agent the session is attached to ON THE PEER (its own
    #: ``attachment.json``, stamped by ``relay._row_binding``). ``""`` is NO
    #: CLAIM: a peer whose build predates the ``binding`` key omits it, and that
    #: must read as "unknown" — the same null a local unattached row publishes —
    #: never as a guessed team. Carried so the origin's sidebar can draw the
    #: team badge on a remote row exactly as on a local one.
    team: str = ""
    agent: str = ""
    #: Whether ``team`` is in force ON THE PEER, as its runtime last observed it
    #: (``relay._row_binding``'s ``team_attached``). ``None`` is NO CLAIM — an
    #: owner predating the key, or one that has not observed this team yet.
    team_attached: bool | None = None
    # Admission uses the OWNER runtime's advertised build and provider inventory,
    # never the origin's registry defaults. None is unknown; () is known empty.
    version: str = ""
    source_ref: str = ""
    native_provider_ids: tuple[str, ...] | None = None
    #: The origin-only completion/notice facts (``notifications/remote_attention``),
    #: parsed by :func:`_attention_block`/:func:`_notices_block`. ``None`` is no claim.
    attention: tuple[str, str] | None = None
    reply_attention: ReplyClaim | None = None
    notices: tuple[NoticeClaim, ...] | None = None
    #: ``attention_unknown: true`` — the owner's completion read failed, so a
    #: missing ``attention`` says nothing (R2-m2). Only a real ``True`` counts.
    attention_unknown: bool = False
    #: ``asks_unknown: true`` — the owner's ASK-log read failed, so a missing
    #: ``remote-ask:`` notice says nothing (PR #3934 R1-2). Only a real ``True``.
    asks_unknown: bool = False
    #: ``pending_queued: true`` — the ``pending`` claim is the ask QUEUE's
    #: listing fact, not a parked gate (PR #3934 Q1/R1-3): a member paints the
    #: badge but raises no park row for it. Absent (every older owner, whose
    #: ``pending`` only ever meant a gate) reads ``False``, i.e. a gate.
    pending_queued: bool = False
    team_restore: RemoteTeamRestore | None = None

    @property
    def peer_block(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "name": self.device_name,
            "network_id": self.network_id,
            "reachable": self.reachable,
            "age_s": self.age_s,
        }

    def to_record(self) -> SessionRecord:
        """A ``SessionRecord`` for the facade, carrying the PEER's facts.

        The facade needs a record because it is the shape every viewer path
        already handles (``record.pid``, ``record.cwd``, ``record.version``).
        ``control_port``/``control_key`` are left at zero DELIBERATELY: the
        owner's real control key never leaves the owning device (§3.2), and a
        zero here is a value that cannot be dialled by accident.
        """
        return SessionRecord(
            pid=self.pid or 0,
            kind=self.kind if self.kind in ("tui", "exec", "daemon") else "daemon",
            session_id=self.session_id,
            conversation_name=self.conversation_name,
            cwd=self.cwd,
            model_label=self.model_label,
            control_port=0,
            control_key="",
            # The no-claim STAYS a no-claim (``0.0``), NOT ``time.time()``: "just
            # now" is the one reading that makes an unreadable claim look BRAND
            # NEW, and it was this spell that once forced the field's sentinel to
            # be a truthy epoch — which the sidebar then dated "56y" (QA round 1
            # on #2044). Zero here is the facade's own "no time" answer.
            started_at=self.started,
            capabilities=list(self.capabilities),
            version=self.version,
            source_ref=self.source_ref,
            native_provider_ids=(
                list(self.native_provider_ids) if self.native_provider_ids is not None else None
            ),
            waiting_on=self.waiting_on,
            jobs_running=self.jobs_running,
            subagents_running=self.subagents_running,
            subagents_queued=self.subagents_queued,
            busy=self.busy,
            pending=self.pending,
            detached=self.detached,
        )

    @staticmethod
    def from_json(
        data: dict[str, Any],
        *,
        device_id: str,
        device_name: str = "",
        local_catalogue: bool = False,
    ) -> PeerRow:
        def _bool(key: str) -> bool:
            return bool(data.get(key))

        # An older relay may forward a stale record on its first reaping scan.
        # The pid is gone: old counts must not resurrect waiting/delegating even
        # after the state mapper correctly makes this row cold. A genuinely
        # wedged live pid keeps its diagnostic snapshot unchanged.
        stale = str(data.get("state") or "") == "stale"
        typed = None
        if local_catalogue and not stale:
            # Only the local relay's filtered catalogue can attest the issuing
            # hop. Never accept this metadata in a create reply or other row.
            source = team_restore_source(data.get(TEAM_NOT_ATTACHED_SOURCE_FIELD))
            claim = team_not_attached_block(data.get(TEAM_NOT_ATTACHED_FIELD))
            if (
                source is not None
                and source.device_id == device_id
                and claim is not None
                and is_team_restore_session_id(data.get("session_id"))
            ):
                typed = RemoteTeamRestore(claim, source)
        return PeerRow(
            session_id=str(data.get("session_id") or ""),
            device_id=device_id,
            device_name=device_name,
            network_id=str(data.get("network_id") or ""),
            conversation_name=str(data.get("conversation_name") or ""),
            cwd=str(data.get("cwd") or ""),
            model_label=str(data.get("model_label") or ""),
            version=data["version"] if isinstance(data.get("version"), str) else "",
            source_ref=data["source_ref"] if isinstance(data.get("source_ref"), str) else "",
            native_provider_ids=(
                tuple(data["native_provider_ids"])
                if isinstance(data.get("native_provider_ids"), list)
                and all(isinstance(item, str) and item for item in data["native_provider_ids"])
                else None
            ),
            # EVERY NUMBER HERE IS THE PEER'S CLAIM (QA round 2, one slice over:
            # ``pid: "abc"`` raised ``ValueError`` into this reader, so one listed peer
            # broke the listing for all of them, and ``pid: 10**400`` was ACCEPTED as a
            # pid). ``peer_number``/``peer_int`` are the mesh's one validator for that
            # boundary — the same two helpers the credentials slice reads its frames with.
            #
            # THE FALLBACK DIRECTION IS THE POINT: a pid that could not be read becomes 0
            # ("no pid this device can dial"), never a value that looks live; an ``age_s``
            # becomes the stalest number this protocol can carry, never a fresh-looking 0;
            # a ``started`` that cannot be read becomes NO claim — ``0.0`` — never ``1.0``
            # and never a minted epoch. The old default here was ``1.0`` ("the epoch plus
            # a second", so the record facade could not spell it as "just now"), and it
            # was wrong for the reason it looked safe: the desktop sidebar DATES any
            # real-looking value, so ``1.0`` read "56y" and slipped every ``<= 0`` refusal,
            # while the create-reply seed spelled the same claim ``0.0`` (QA round 1 on
            # #2044). ``to_record`` below keeps the no-claim instead of re-spelling it,
            # which is what makes zero safe here again; a claim that IS a number stays the
            # peer's claim, even an implausibly old one.
            pid=peer_whole_int(data.get("pid"), default=0),
            kind=str(data.get("kind") or "daemon"),
            state=str(data.get("state") or ""),
            waiting_on=0 if stale else peer_whole_int(data.get("waiting_on"), default=0),
            jobs_running=(
                peer_whole_int(data["jobs_running"], default=0)
                if not stale and data.get("jobs_running") is not None
                else None
            ),
            subagents_running=(
                peer_whole_int(data["subagents_running"], default=0)
                if not stale and data.get("subagents_running") is not None
                else None
            ),
            subagents_queued=(
                peer_whole_int(data["subagents_queued"], default=0)
                if not stale and data.get("subagents_queued") is not None
                else None
            ),
            busy=False if stale else _bool("busy"),
            pending=row_needs_claim(state=data.get("state"), pending=data.get("pending")),
            detached=_bool("detached"),
            capabilities=tuple(str(item) for item in (data.get("capabilities") or ())),
            started=peer_number(data.get("started"), default=0.0),
            last_user_at=_peer_last_user(data.get("last_user_at")),
            age_s=_peer_age(data.get("age_s")),
            reachable=bool(data.get("reachable", True)),
            placement=SessionPlacement.from_json(data.get("placement")),
            origin=dict(data["origin"]) if isinstance(data.get("origin"), dict) else {},
            archived=(bool(data["archived"]) if isinstance(data.get("archived"), bool) else None),
            team=_binding_name(data.get("binding"), "team"),
            agent=_binding_name(data.get("binding"), "agent"),
            team_attached=_binding_team_attached(data.get("binding")),
            # A STALE row's runtime is gone, so its live notice claim is too; the
            # completion is a stored fact and rides either way.
            attention=_attention_block(data.get("attention")),
            reply_attention=ReplyClaim.parse(data.get("reply_attention")),
            notices=None if stale else _notices_block(data.get("notices")),
            attention_unknown=data.get("attention_unknown") is True,
            asks_unknown=data.get("asks_unknown") is True,
            pending_queued=data.get("pending_queued") is True,
            team_restore=typed,
        )

    def to_row_json(self) -> dict[str, Any]:
        """The federated ROW this device shows for a peer's session (§9.2/§9.3).

        ``locality`` and ``peer`` are required on a remote row and ``peer`` is
        ``null`` on a local one — the transport's shape, and the reason a client
        can group by ``peer.name`` without ever inferring remoteness from an id.
        """
        return {
            "session_id": self.session_id,
            "conversation_name": self.conversation_name,
            "cwd": self.cwd,
            "model_label": self.model_label,
            "pid": self.pid,
            "kind": self.kind,
            "state": self.state,
            "waiting_on": self.waiting_on,
            "jobs_running": self.jobs_running,
            "subagents_running": self.subagents_running,
            "subagents_queued": self.subagents_queued,
            "busy": self.busy,
            "pending": self.pending,
            "detached": self.detached,
            "capabilities": list(self.capabilities),
            "version": self.version,
            "source_ref": self.source_ref,
            "native_provider_ids": (
                list(self.native_provider_ids) if self.native_provider_ids is not None else None
            ),
            "started": self.started,
            "last_user_at": self.last_user_at,
            "age_s": self.age_s,
            "locality": "remote",
            "peer": self.peer_block,
            "placement": self.placement.to_json(),
            "origin": dict(self.origin) or None,
            "last_synced_at": None,
            "binding": {
                "agent": self.agent or None,
                "team": self.team or None,
                # Omitted, never null, when the owner made no claim: the key's
                # absence is the older-owner spelling every reader already knows.
                **({"team_attached": self.team_attached} if self.team_attached is not None else {}),
            },
        }


@runtime_checkable
class PeerCatalog(Protocol):
    """The catalogue fan-out seam (§9.4), which the transport's ``catalog.py`` owns.

    This module CONSUMES it and does not re-implement its cache: the TTL cache,
    the 60 s peer-to-peer cadence and the delta op are the transport slice's, and
    a second cache here would be a second staleness rule for one fact.
    """

    def peers(self) -> list[PeerFacts]: ...

    def rows(self, device_id: str = "") -> list[PeerRow]: ...

    def row(self, session_id: str) -> PeerRow | None: ...


class RelayPeerCatalog:
    """A LIVE read-through of this device's relay: one ``net_catalog`` fan-out.

    Deliberately not a cache. The transport owns ``network/catalog.py`` and its
    24 h/2 s staleness rules, and this class is the seam it will implement; until
    then a live read is the honest answer — every row it returns is one the peer
    just answered, which is strictly fresher than a cached row and never claims
    more than it can prove. A peer that does not answer contributes no row at
    all rather than a stale one (§8.3).
    """

    def __init__(self, root: Path | None = None) -> None:
        self._root = root
        self._rows: list[PeerRow] | None = None

    # -- the relay call -----------------------------------------------------

    def _call(self, op: str, **fields: Any) -> dict[str, Any] | None:
        """One control call to this device's relay, with the ANSWER unwrapped.

        THE REPLY IS AN ENVELOPE, NOT THE ANSWER (QA round 10, Q-R10-1). The
        relay frames every control reply as ``{"op": "ack", "req", "detail"}``
        (``relay._control_connection``), and this method used to hand that
        envelope straight back while both readers below asked IT for
        ``peers``/``sessions``. Both were ``None`` on every call, so
        ``peers()`` returned ``[]``, ``_load()`` returned ``[]``, and
        ``peer_session_rows()`` returned ``()`` on every device that has a
        relay — the remote rows the sidebar's locality marks and the ``/resume``
        guard all read. It survived a green suite
        because every producer test stood a fake in for this class, so
        ``_call`` was never exercised against a real reply.

        Unwrapping HERE rather than in the two readers keeps one unwrap for the
        one envelope: ``_relay_call`` is this module's own spelling of "run one
        local op and give me its detail", and the session-owner half of this
        file already goes through it. A second unwrap in ``peers()`` would be
        the copy that drifts when the envelope changes.

        THE BUDGET IS THE LISTING'S, NOT THE SOCKET DEFAULT (5 s). The relay
        fans out to the peers behind this op and bounds its own probe at
        ``relay.LISTING_PROBE_BUDGET_S``; a client that gave up first would
        return "no peers" for a mesh whose peer simply took longer than the
        default — the same silent-empty answer, one layer down, and the reason
        ``network/cli.py``'s listing calls wait out the relay's own budget.
        """
        from local_operator.network import relay

        return _relay_call(self._root, op, timeout=relay.LISTING_CLIENT_TIMEOUT_S, **fields)

    # -- the protocol -------------------------------------------------------

    def read_snapshot(self) -> tuple[list[PeerFacts], list[PeerRow]] | None:
        """One genuine catalogue reply, or no evidence about who is visible."""
        detail = self._call(OP_PEER_ROWS)
        if (
            detail is None
            or detail.get("ok") is not True
            or not isinstance(detail.get("peers"), dict)
            or not isinstance(detail.get("sessions"), list)
        ):
            # Losing the local relay (or receiving a refusal) is not the same
            # as its successful answer with no visible peers or rows.
            return None
        return self._parse_peers(detail), self._parse_rows(detail)

    def peers(self) -> list[PeerFacts]:
        return self._parse_peers(self._call(OP_PEER_ROWS) or {})

    @staticmethod
    def _parse_peers(detail: dict[str, Any]) -> list[PeerFacts]:
        raw_peers = detail.get("peers")
        peers: dict[str, Any] = raw_peers if isinstance(raw_peers, dict) else {}
        return [
            PeerFacts(
                device_id=str(device_id),
                name=str(block.get("name") or ""),
                network_id=str(block.get("network_id") or ""),
                reachable=bool(block.get("reachable")),
                reason=str(block.get("reason") or ""),
                age_s=_peer_age(block.get("age_s")),
            )
            for device_id, block in peers.items()
            if isinstance(block, dict)
        ]

    def rows(self, device_id: str = "") -> list[PeerRow]:
        if self._rows is None:
            self._rows = self._load()
        if not device_id:
            return list(self._rows)
        return [row for row in self._rows if row.device_id == device_id]

    def row(self, session_id: str) -> PeerRow | None:
        for row in self.rows():
            if row.session_id == session_id:
                return row
        return None

    def _load(self) -> list[PeerRow]:
        return self._parse_rows(self._call(OP_PEER_ROWS) or {})

    @staticmethod
    def _parse_rows(detail: dict[str, Any]) -> list[PeerRow]:
        rows: list[PeerRow] = []
        for item in detail.get("sessions") or ():
            if not isinstance(item, dict):
                continue
            raw_peer = item.get("peer")
            peer: dict[str, Any] = raw_peer if isinstance(raw_peer, dict) else {}
            rows.append(
                PeerRow.from_json(
                    item,
                    device_id=str(peer.get("device_id") or ""),
                    device_name=str(peer.get("name") or ""),
                    local_catalogue=True,
                )
            )
        return rows


# ---------------------------------------------------------------------------
# Tombstones — the third durable carrier's read side (§1.2, §6.3)
# ---------------------------------------------------------------------------


def tombstones_path(config_dir: Path | None = None) -> Path:
    from local_operator.network.identity import network_root

    root = Path(config_dir) if config_dir is not None else paths.config_dir()
    return network_root(root) / TOMBSTONES_NAME


def read_tombstones(config_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Every resent session id → where it went. Unreadable reads as empty.

    Empty is the safe answer: a tombstone that cannot be read costs one
    "unknown" row, while a tombstone INVENTED from a corrupt file would route a
    command at a device that never held the session.
    """
    try:
        data = json.loads(tombstones_path(config_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    raw_entries = data.get("sessions")
    entries: dict[str, Any] = raw_entries if isinstance(raw_entries, dict) else data
    return {str(key): value for key, value in entries.items() if isinstance(value, dict)}


def write_tombstone(
    session_id: str,
    *,
    device_id: str,
    device_name: str = "",
    network_id: str = "",
    config_dir: Path | None = None,
) -> Path:
    """Record that ``session_id`` was handed to ``device_id``.

    Read-modify-write of the whole file, and that is acceptable here for the
    reason ``archived.py`` gives for refusing the same shape: this file is
    written by the ONE device that handed the session away, at the commit of a
    move, and at no other time (§6.3) — it is not a per-listing write path.

    The root is created HERE, by the writer, 0700: ``tombstones_path`` resolves a
    path and must not create one (the reader above answers "nothing moved" on a
    machine that has never moved a session), and a bare ``mkdir(parents=True)``
    for the root would take the umask's mode.

    THE FILE IS 0600 AS WELL, staged and renamed (:func:`_write_tombstones`). It
    used to be a bare ``write_text``, which takes the umask and made this the only
    non-0600 file in the network plane — ``-rw-r--r--`` beside 0600 records,
    secrets and invites, holding the same class of content (review round 1, R1-2;
    QA Q-2).
    """
    from local_operator.network.identity import ensure_network_root

    root = Path(config_dir) if config_dir is not None else paths.config_dir()
    ensure_network_root(root)
    path = tombstones_path(config_dir)
    entries = read_tombstones(config_dir)
    entries[session_id] = {
        "device_id": device_id,
        "device_name": device_name,
        "network_id": network_id,
        "moved_at": time.time(),
    }
    _write_tombstones(path, entries)
    return path


def _write_tombstones(path: Path, entries: dict[str, Any]) -> None:
    """Publish the tombstone map 0600, staged then renamed into place.

    TWO PROPERTIES, and each had a cheaper shape that was wrong:

    * the mode is set AT CREATION, not after it. A following ``os.chmod`` leaves a
      window in which the file is world-readable, and the content is device ids
      and the session ids handed to them (review round 1, R1-2);
    * the write is atomic. A truncated tombstone reads as "nothing ever moved",
      which would re-offer a session that now lives on another device — the same
      reasoning ``definitions.py`` gives for staging its own index rather than
      reaching for ``store``'s private writer.
    """
    payload = json.dumps({"version": 1, "sessions": entries}, indent=2, sort_keys=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def forget_tombstone(session_id: str, *, config_dir: Path | None = None) -> bool:
    """Drop one tombstone (the reverse of a move). Returns whether one was there.

    Same staged 0600 write as :func:`write_tombstone` (review round 1, R1-2).
    """
    entries = read_tombstones(config_dir)
    if session_id not in entries:
        return False
    entries.pop(session_id, None)
    path = tombstones_path(config_dir)
    try:
        _write_tombstones(path, entries)
    except OSError:
        return False
    return True


# ---------------------------------------------------------------------------
# Resolving the owner (§2.1)
# ---------------------------------------------------------------------------


class OwnerLocation(NamedTuple):
    """Where a conversation's owner is, for a caller that may not reach it.

    ``kind`` is the ROW's classification, not ``RuntimeLocality``:
    ``"unreachable"`` and ``"unknown"`` mean "the peer has not answered" and
    "nobody we can see owns this", and the ``"another-machine"`` widening of
    §1.3 does not touch this union (nor does it replace this value).
    """

    kind: OwnerKind
    session_id: str
    device_id: str = ""
    device_name: str = ""
    record: SessionRecord | None = None
    reason: str = ""

    @property
    def is_local(self) -> bool:
        return self.kind == "local"

    @property
    def is_remote(self) -> bool:
        return self.kind == "remote"

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "session_id": self.session_id,
            "device_id": self.device_id,
            "device_name": self.device_name,
            "reason": self.reason,
        }


def self_device_id(config_dir: Path | None = None) -> str:
    """This device's mesh id, or ``""`` when it has no identity file.

    ``identity.load`` and NOT ``load_or_mint``: a listing that minted a device
    key would give a device that never joined a network an identity as a side
    effect, which is both surprising and a durable write on a read path.
    """
    try:
        from local_operator.network import identity

        root = Path(config_dir) if config_dir is not None else paths.config_dir()
        loaded = identity.load(root)
    except Exception:  # noqa: BLE001 — an unreadable identity is "no identity"
        return ""
    return str(getattr(loaded, "device_id", "") or "")


def has_local_session(config_dir: Path, session_id: str) -> bool:
    return (Path(config_dir) / "sessions" / session_id).is_dir()


def resolve_owner(
    session_id: str,
    *,
    config_dir: Path,
    catalog: PeerCatalog | None = None,
) -> OwnerLocation:
    """Which device owns ``session_id`` — first match wins (§2.1).

    1. **The local store is authoritative for "is it here"**, and the stamp is
       what stops "here" from being read as "mine": a directory whose
       ``mesh.json`` names another device is a leftover a move must not have
       left (the crash window of §6.5), and resolving it as LOCAL is exactly how
       a moved-away session gets resurrected on the device it left.
    2. **Tombstone.** A moved-away id is answerable rather than merely absent.
    3. **The peer catalogue**, if one was supplied and has answered.
    4. **Nothing** → ``unknown``. NEVER ``local``: a mesh viewer must not engage
       a successor for an id nobody owns (§2.1 step 4).

    With ``catalog=None`` — the no-network case — steps 3 cannot run, so the
    answer costs one local ``is_dir`` and one tombstone read, and no relay is
    dialled. That is the zero-peer regression, and the test asserts it with a spy
    rather than by reading this comment.
    """
    config_dir = Path(config_dir)
    if not session_id:
        return OwnerLocation(
            kind="unknown",
            session_id="",
            reason="No conversation id was given.",
        )
    self_id = self_device_id(config_dir)

    # -- 1. the local store -------------------------------------------------
    if has_local_session(config_dir, session_id):
        stamp = read_stamp(config_dir, session_id)
        home = stamp.home_device if stamp is not None else ""
        # ``home == self_id`` is the whole test, and "we have no identity" does NOT
        # make another device's stamp ours — a stamp naming somebody else is the
        # leftover a handoff leaves in its crash window (§6.5), and resolving it
        # locally is how a moved-away session gets resurrected on the device it
        # left. The one exception is a device id WE used to have: a key rotation
        # changes the fingerprint and keeps the old id on the row's
        # ``previous_ids``, so an older stamp still on disk is still ours.
        if not home or home == self_id or home in _our_previous_ids(self_id, config_dir):
            record = None
            try:
                from local_operator.mobile.attach_client import find_runtime_record

                record, _pid = find_runtime_record(config_dir, session_id)
            except Exception:  # noqa: BLE001 — a scan failure is not an ownership answer
                record = None
            return OwnerLocation(
                kind="local",
                session_id=session_id,
                device_id=self_id,
                record=record,
            )
        # A directory stamped to another device: continue to the tombstone,
        # which is what a handoff leaves behind and what settles this.

    # -- 2. tombstone -------------------------------------------------------
    entry = read_tombstones(config_dir).get(session_id)
    if entry:
        device_id = str(entry.get("device_id") or "")
        device_name = str(entry.get("device_name") or "")
        members = _member_device_ids(self_id, config_dir)
        # A CURRENT MEMBER, or nobody: a tombstone naming a device we are not (or
        # are no longer) in a network with is answered "no longer in the network",
        # which is the honest sentence and not a guess that it is still there.
        if device_id and device_id in members:
            return OwnerLocation(
                kind="remote",
                session_id=session_id,
                device_id=device_id,
                device_name=device_name,
                reason=(
                    f"This conversation was moved to {device_name or device_id}."
                    if device_id
                    else ""
                ),
            )
        return OwnerLocation(
            kind="unknown",
            session_id=session_id,
            device_id=device_id,
            device_name=device_name,
            reason=(
                f"This conversation was moved to {device_name or device_id}, which is no "
                "longer in the network."
            ),
        )

    # -- 3. the peer catalogue ---------------------------------------------
    if catalog is not None:
        row = catalog.row(session_id)
        if row is not None:
            if row.reachable:
                return OwnerLocation(
                    kind="remote",
                    session_id=session_id,
                    device_id=row.device_id,
                    device_name=row.device_name,
                    record=row.to_record(),
                )
            return OwnerLocation(
                kind="unreachable",
                session_id=session_id,
                device_id=row.device_id,
                device_name=row.device_name,
                record=row.to_record(),
                reason=(
                    f"{row.device_name or row.device_id} is not answering right now"
                    + (f" (last seen {int(row.age_s)}s ago)" if row.age_s else "")
                    + "."
                ),
            )

    # -- 4. nothing ---------------------------------------------------------
    return OwnerLocation(
        kind="unknown",
        session_id=session_id,
        reason="No device in this network holds that conversation.",
    )


def _our_previous_ids(self_id: str, config_dir: Path) -> set[str]:
    """Device ids THIS device used to have, from its own member rows.

    A key rotation mints a new fingerprint (transport §3.3) and keeps the old id
    on the member row for a bounded window, so a session stamped before a
    rotation must not become unresolvable here.
    """
    if not self_id:
        return set()
    try:
        from local_operator.network import store

        records = store.list_networks(config_dir)
    except Exception:  # noqa: BLE001 — an unreadable store means no history known
        return set()
    previous: set[str] = set()
    for record in records:
        row = record.member(self_id)
        if row is not None:
            previous.update(str(item) for item in (row.previous_ids or ()))
    previous.discard(self_id)
    return previous


def _member_device_ids(self_id: str, config_dir: Path) -> set[str]:
    """Every OTHER device in any network this device is in, plus this one.

    Read from the network records rather than from reachability: a tombstone
    naming a member that is merely offline is still a member, and answering
    "no longer in the network" for it would be both wrong and alarming.
    """
    try:
        from local_operator.network import store

        records = store.list_networks(config_dir)
    except Exception:  # noqa: BLE001 — an unreadable store is "no members known"
        return set()
    ids: set[str] = {self_id} if self_id else set()
    for record in records:
        for member in record.active_members():
            ids.add(member.device_id)
    return ids


# ---------------------------------------------------------------------------
# The remote owner and its client (§3.1, §3.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RemoteSessionFacts:
    """A peer session's facts, plus the endpoint that reaches them.

    ``control_port``/``control_key`` are the LOCAL RELAY's, because that is what
    the viewer's client dials (§3.2). The owner's real control key never leaves
    the owning device — the peer relay supplies it on its own dial.
    """

    session_id: str
    device_id: str
    device_name: str = ""
    network_id: str = ""
    pid: int = 0
    conversation_name: str = ""
    cwd: str = ""
    model_label: str = ""
    capabilities: tuple[str, ...] = ()
    protocol: int = 0
    version: str = ""
    source_ref: str = ""
    native_provider_ids: tuple[str, ...] | None = None
    state: str = ""
    reachable: bool = True
    control_port: int = 0
    control_key: str = ""
    relay_device: str = ""

    @classmethod
    def from_row(
        cls,
        row: PeerRow,
        *,
        relay_port: int = 0,
        relay_key: str = "",
        relay_device: str = "",
    ) -> RemoteSessionFacts:
        return cls(
            session_id=row.session_id,
            device_id=row.device_id,
            device_name=row.device_name,
            network_id=row.network_id,
            pid=row.pid,
            conversation_name=row.conversation_name,
            cwd=row.cwd,
            model_label=row.model_label,
            capabilities=row.capabilities,
            version=row.version,
            source_ref=row.source_ref,
            native_provider_ids=row.native_provider_ids,
            state=row.state,
            reachable=row.reachable,
            control_port=relay_port,
            control_key=relay_key,
            relay_device=relay_device,
        )

    def record(self) -> SessionRecord:
        return SessionRecord(
            pid=self.pid or 0,
            kind="daemon",
            session_id=self.session_id,
            conversation_name=self.conversation_name,
            cwd=self.cwd,
            model_label=self.model_label,
            control_port=self.control_port,
            control_key=self.control_key,
            capabilities=list(self.capabilities),
            version=self.version,
            source_ref=self.source_ref,
            native_provider_ids=(
                list(self.native_provider_ids) if self.native_provider_ids is not None else None
            ),
        )

    def seed(self) -> SessionSeed:
        return SessionSeed(
            name=self.conversation_name,
            model_label=self.model_label,
            cwd=self.cwd,
            device_name=self.device_name,
        )


class RemoteOwner:
    """``SessionOwner`` for a session whose runtime lives on a peer (§3.1).

    The three questions, answered over the mesh:

    * ``locate`` asks the peer, through this device's relay, whether a runtime
      holds the session there — reproducing BOTH of
      ``find_runtime_record``'s states, because ``_bind_under_lock`` branches on
      the difference between "no owner" and "an owner that published no record".
    * ``engage`` asks the peer to make one exist. It carries NO prompt: warming
      is ``net_session_engage``'s whole job, and a prompt smuggled into an
      engage would be a second way to start a turn.
    * ``make_client`` returns ``RemoteSessionClient``, whose endpoint is the
      local relay.
    """

    def __init__(
        self,
        *,
        config_dir: Path,
        session_id: str,
        facts: RemoteSessionFacts,
        root: Path | None = None,
    ) -> None:
        self._config_dir = Path(config_dir)
        self._session_id = session_id
        self._facts = facts
        self._root = root

    @property
    def facts(self) -> RemoteSessionFacts:
        return self._facts

    @property
    def placement(self) -> SessionPlacement:
        """``peer``, with the owning device and its network (§5.2).

        A remote owner is by definition not this device's placement, and saying
        so here is what makes ``AttachedSession.runtime_locality`` answer
        ``"another-machine"`` without the facade learning a second fact.
        """
        return SessionPlacement(
            mode="peer",
            network_id=self._facts.network_id,
            home_device=self._facts.device_id,
        )

    def seed(self) -> SessionSeed:
        return self._facts.seed()

    def locate(self) -> tuple[SessionRecord | None, int | None]:
        """The peer's answer, re-addressed (§3.4).

        ``(facts, pid)`` when the peer reports a runtime, ``(None, None)`` when
        it reports none, and ``(None, pid)`` when it reports a claim with no
        published record — the third registry state the bind loop distinguishes.
        A peer that cannot be asked raises nothing: it degrades to "no owner",
        which is what the bind loop's retry is for, and the row's own
        ``unreachable`` classification is what a surface reports to the user.
        """
        detail = _relay_call(
            self._root, OP_PEER_FACTS, peer=self._facts.device_id, session_id=self._session_id
        )
        if not detail:
            return None, None
        pid = detail.get("pid")
        pid_value = int(pid) if isinstance(pid, int) and pid > 0 else None
        if not detail.get("owned"):
            return None, pid_value
        row = detail.get("record")
        if not isinstance(row, dict):
            return (None, pid_value) if pid_value else (None, None)
        facts = _refresh_facts(self._facts, row)
        self._facts = facts
        if not detail.get("published", True):
            return None, pid_value
        return facts.record(), pid_value or facts.pid or None

    async def engage(self, *, cwd: str, warm: Any = None, **kwargs: Any) -> None:
        """Ask the peer to warm the session. Carries no prompt (§2.2).

        ``cwd`` is forwarded only when the CALLER supplied one: a remote viewer
        must not invent a path on another machine. Omission stays empty until
        the peer's spawn resolver chooses its recorded destination, or HOME if
        there is no recorded move (§5.3 step 2). ``warm`` is ignored by
        design — its fields are the local spawn's model choice, and the peer
        decides its own.

        A COLD WAKE IS SPAWNED, so this is the one engage with a wait worth
        deriving rather than inheriting: ``relay.engage_client_bound_s()`` is the
        relay's own hop budget for a spawn plus the trip back (85 s at the
        defaults).
        """
        from local_operator.network import relay

        bound = relay.engage_client_bound_s()
        # OFF THE LOOP, and not optional. ``_relay_call`` is a blocking socket
        # round trip bounded by ``bound`` (85 s), and this coroutine runs on the
        # daemon's one event loop, which serves every HTTP route — local sessions
        # included. Called inline it froze all of them for the whole wake: a fake
        # relay answering after 2.0 s stalled the loop 2.17 s (measured), and the
        # desktop lease-warm loop re-fires this for a visible remote pane, so a
        # slow peer wake could arm it repeatedly. ``locate`` and
        # ``peer_stored_history_page`` are already handed to ``asyncio.to_thread``
        # by their callers; this was the one blocking call made from inside an
        # ``async def`` here (``connect`` uses asyncio streams). The default
        # executor is safe: the thread does one socket round trip, holds no lock
        # and no shared state, and the socket's own timeout bounds its lifetime —
        # a cancelled awaiter abandons the thread but never strands it past
        # ``bound``. The pool is capped (min(32, cpu + 4) workers), so a burst of
        # that many CONCURRENT wakes would queue other ``to_thread`` users for the
        # wake's duration — still strictly better than the inline call, which
        # froze every route for one wake; one wake per distinct remote session
        # (the lease-warm loop is single-flight per pane) keeps real bursts far
        # under the cap. Shutdown trade-off: the default executor is joined when
        # the loop closes or the interpreter exits, so a wake still in flight at
        # daemon exit can hold a clean stop for up to ``bound`` — no worse than
        # the inline call, which blocked for the same time. The 2.0 s -> 2.17 s
        # stall figure comes from the remote-session audit's own harness (a fake
        # relay answering after 2.0 s; reproduced in the PR that introduced this
        # line, #2136). No timeout or contract change.
        detail = await asyncio.to_thread(
            _relay_call,
            self._root,
            OP_PEER_ENGAGE,
            # AN ENGAGE-SHAPED BUDGET, never the control socket's 5 s default: a
            # client that gives up FIRST reports NO ANSWER rather than a slow wake.
            timeout=bound,
            peer=self._facts.device_id,
            session_id=self._session_id,
            cwd=cwd or "",
        )
        if detail is None:
            peer_label = self._facts.device_name or self._facts.device_id
            raise ProjectionRefusal(
                CODE_RELAY_UNAVAILABLE,
                f"No answer from this device's network relay in {bound:.0f}s, so the "
                f"session on {peer_label} could not be started. A session that has "
                "gone cold has to start a runtime on that device before it can "
                "answer, and that is the slow half of this call — send it again, "
                "which starts it. If the retry is silent too, that is this device's "
                "relay: `/network doctor` diagnoses it.",
            )
        if not detail.get("engaged"):
            sentence = str(detail.get("detail") or detail.get("message") or "the peer refused")
            if isinstance(detail, _RelayRefusal) and detail.no_reply:
                # NO ANSWER IS NOT A REFUSAL. THIS device's relay had no link ("so
                # it was not asked") or sent and heard nothing back ("stopped
                # answering before it replied"). Folding that into
                # ``session.peer_refused`` made an overloaded peer read as one that
                # said no, and the mesh send queue dropped a message it should have
                # kept (PR #4956 review B1). ONLY the relay's own typed marker counts:
                # a PEER that returns ``peer_unreachable`` itself has answered, and
                # stays ``session.peer_refused`` (review W2-m2).
                raise ProjectionRefusal(CODE_PEER_UNREACHABLE, sentence)
            raise ProjectionRefusal(CODE_PEER_REFUSED, sentence)

    def make_client(self, on_projection: Any, on_disconnected: Any, **kwargs: Any) -> Any:
        return RemoteSessionClient(on_projection, on_disconnected, facts=self._facts, **kwargs)


def _refresh_facts(facts: RemoteSessionFacts, row: dict[str, Any]) -> RemoteSessionFacts:
    """The peer's live answer, folded into the facts a client was built from.

    ``replace`` preserves client addressing and descriptive seed fields. Runtime
    admission evidence is different: each reply replaces the prior owner's build
    and provider claims, including an absent/invalid claim. Retaining a previous
    runtime's positive inventory would authorize a switch its successor cannot serve.
    """
    # A KEY THAT IS PRESENT IS THE PEER'S CLAIM, whatever it holds; a key that is ABSENT is
    # not a claim at all. The old ``row.get("pid") or facts.pid or 0`` collapsed the two, so
    # a row that explicitly said ``pid: 0`` or ``pid: null`` (this session has no pid here)
    # resurrected the pid from the previous refresh — a value that was true minutes ago and
    # may look live now.
    row_pid = row.get("pid", _ABSENT)
    row_protocol = row.get("protocol", _ABSENT)
    # Share the catalogue's validation, but never its seed fallback: an older or
    # replacement owner omitting support evidence withdraws the cached claim.
    current = PeerRow.from_json(row, device_id=facts.device_id)
    return replace(
        facts,
        version=current.version,
        source_ref=current.source_ref,
        native_provider_ids=current.native_provider_ids,
        # ABSENT IS NOT UNREADABLE (the distinction the old ``or`` chain lost): a row that
        # does not restate ``pid`` leaves the value this client was built with, while a row
        # that restates it with something that cannot be read CLEARS it — an unreadable pid
        # must not leave the previous one looking live, and a 401-digit one must not become
        # a pid at all.
        pid=peer_whole_int(facts.pid if row_pid is _ABSENT else row_pid, default=0),
        conversation_name=str(row.get("conversation_name") or facts.conversation_name),
        cwd=str(row.get("cwd") or facts.cwd),
        model_label=str(row.get("model_label") or facts.model_label),
        capabilities=tuple(str(item) for item in (row.get("capabilities") or facts.capabilities)),
        # Same rule, and here the direction matters for a CHOICE: the attach path refuses a
        # peer below protocol 2, so an unreadable revision falls to 0 — the oldest thing
        # this protocol can be — rather than to whatever number would select the newest
        # path.
        protocol=peer_whole_int(
            facts.protocol if row_protocol is _ABSENT else row_protocol, default=0
        ),
        state=str(row.get("state") or facts.state),
        reachable=True,
    )


def remote_owner_for(
    session_id: str,
    *,
    config_dir: Path,
    row: PeerRow,
    root: Path | None = None,
) -> RemoteOwner:
    """Build the remote owner for one row, with the RELAY's endpoint filled in.

    The endpoint is read here rather than passed by the caller because a caller
    that had to supply it would be a caller that knows where this device's relay
    is — which is the one fact the projection exists to keep in one place. A
    device with no relay running gets zeroes, which is a client that cannot
    connect rather than one that connects somewhere unintended.
    """
    from local_operator.network import store

    relay_record = store.find_own_relay(root)
    facts = RemoteSessionFacts.from_row(
        row,
        relay_port=int(getattr(relay_record, "control_port", 0) or 0),
        relay_key=str(getattr(relay_record, "control_key", "") or ""),
        relay_device=str(getattr(relay_record, "device_id", "") or ""),
    )
    return RemoteOwner(config_dir=config_dir, session_id=session_id, facts=facts, root=root)


def refuses_view(code: str, message: str) -> bool:
    """Whether an owner's refusal says this device may not view its sessions.

    THE CODE ALONE CANNOT ANSWER THIS. The owner's authoriser refuses without a
    code on purpose (``wire.refusal_frame``), and so do answers that say nothing
    about access: a session that no longer lives there, a link still reconciling
    its epoch, a relay that is stopping or already busy. A stream open labels all
    of them ``not_authorised``. The capability sentence is the evidence, the same
    one ``files._owner_refusal`` reads; ``not_a_member`` is the one code that says
    it by itself. An unrecognised refusal is therefore NOT a denial: callers fall
    back to their owner-unavailable answer, which serves nothing retained either.
    """
    return code == "not_a_member" or "does not hold the 'view' capability" in message


class RemoteStreamRefusal(ConnectionError):
    """An explicit mesh rejection, not an ambiguous missing owner ack.

    This is not a failed dial: dropping its code made an answered runtime refusal
    look like an unreachable device. It remains a ConnectionError so existing
    bind teardown runs, while callers that report the result keep the real code.
    ``view_denied`` is :func:`refuses_view` for this refusal.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.view_denied = refuses_view(code, message)


class PeerViewDenied(Exception):
    """The owner answered a stored read, and the answer is that view is not granted."""


class RemoteNoReply(RuntimeError):
    """THIS device's relay handed a frame on and the owner relay never answered.

    Neither a refusal nor "never sent": the owner may already have acted on it
    (PR #4956 review W2-M1). Raised ONLY for the local relay's positive
    ``mesh_no_reply`` marker (``relay._forward_stream_frame``), which the relay
    strips from every peer push, so an owner cannot claim it. A ``RuntimeError``
    subclass so every existing reader keeps today's behaviour; the mailbox send
    reads it as its own, ambiguous outcome (``cli._deliver_mailbox``).
    """


# #4057 mobile readers and #4060 pilot reporting must recognize ONE refusal:
# retaining the reviewed pilot spelling as an alias preserves both callers'
# isinstance checks, including errors raised by mobile's reply-error hook.
RemoteStreamRefused = RemoteStreamRefusal


class RemoteSessionClient(AttachClient):
    """An ``AttachClient`` whose endpoint is the LOCAL relay, not the runtime.

    Only ``connect`` is overridden. Everything else — ``prompt``, ``steer``,
    ``abort``, ``slash_result``, ``approval_answer``, ``ask_answer``,
    ``history_page``, ``set_model``, ``set_effort``, ``complete_aside``,
    ``credential``, ``variables``, ``job_trajectory`` — is inherited untouched,
    because it is a FRAME and the relay forwards frames (§3.2). That inheritance
    is the whole point of R-IF-1's pass-through mode: a second client would be a
    second front-end path, which the spine forbids.

    TWO FACTS THIS CLASS RESPECTS, both from §3.2's diagram:

    * the viewer's per-connection auth fields (``events``, ``frontend_state``,
      ``display_window``, ``slash_consumers``, ``surface``) ride the
      ``stream_open`` frame, not a second auth frame — they are per-connection
      facts (§3.5) and the peer relay needs them to build ITS dial;
    * the owner-side control KEY is never sent by this client. The frame carries
      no key at all, and the peer relay supplies it on the dial it makes — so
      this process cannot leak a key it was never given.
    """

    def __init__(
        self,
        on_projection: Any,
        on_disconnected: Any,
        *,
        facts: RemoteSessionFacts,
        **kwargs: Any,
    ) -> None:
        super().__init__(on_projection, on_disconnected, locality="remote", **kwargs)
        self._facts = facts
        self._stream_id = ""
        #: Whether THIS dial declared the complete peer-source contract (set in
        #: ``connect`` from the same gate that writes the auth fields). The
        #: facade reads it to decide whether owner order wakes may seed its
        #: retained domain — a viewer that declared nothing can never vouch,
        #: and a local client with no such property reads False.
        self.peer_journal_source_declared = False

    def _raise_for_reply_error(self, reply: dict[str, Any]) -> None:
        code = reply.get("mesh_refusal_code")
        if reply.get("op") == "error" and isinstance(code, str) and code:
            raise RemoteStreamRefusal(code, str(reply.get("message") or "mesh refusal"))
        if reply.get("op") == "error" and reply.get("mesh_no_reply") is True:
            raise RemoteNoReply(str(reply.get("message") or "no reply"))
        super()._raise_for_reply_error(reply)

    async def connect(self, record: SessionRecord, session_id: str) -> None:
        """Open a forwarded stream to the owner and consume its welcome.

        The gates mirror ``AttachClient.connect``'s, one for one, because they
        are about the OWNER's build and the owner is the peer's runtime: a
        desktop surface still needs ``DESKTOP_WATCH_CAPABILITY``, the protocol
        still has to be >= 2, and ``display_window`` is still negotiated against
        the owner's advertised capabilities. A remote dial that skipped them
        would fail differently from a local one for no reason a user could see.
        """
        capabilities = record.capabilities or list(self._facts.capabilities)
        if self._surface == "desktop" and DESKTOP_WATCH_CAPABILITY not in capabilities:
            raise ConnectionError("This session needs a runtime update before desktop attachment.")
        if record.protocol < 2:
            raise ConnectionError(f"owner runs protocol v{record.protocol}; attach needs >= 2")
        if not self._facts.control_port:
            raise ConnectionError(
                "This device's network relay is not running, so a session on another "
                "device cannot be reached from here."
            )
        self._session_id = session_id
        self.received_after_welcome = False
        self._drain_phrase = ""
        self._attention_supported = "completion-ack-v1" in capabilities
        self._event_mute_supported = EVENT_MUTE_CAPABILITY in capabilities
        # MAY THIS OWNER STORE THE INPUT ANNOTATION — the same per-dial gate
        # AttachClient.connect applies (its comment carries the rule), spelled
        # here because this connect MIRRORS that one rather than delegating to
        # it: the gate is about the OWNER's build, whichever door dialed, and
        # a peer that did not advertise input-mode-v1 must receive frames
        # byte-identical to the pre-feature ones. The omission of this line
        # was what CI's shard caught while the wake-path fix was under review
        # (agent review round 1, R1-1 remediation): without it the inherited
        # builders fall back to "no capability" and silently strip the pair
        # for remote sessions even when the owner IS carriage-capable.
        self._input_mode_supported = bool(INPUT_MODE_CAPABILITY) and (
            INPUT_MODE_CAPABILITY in capabilities
        )
        self._exclusive_move_supported = EXCLUSIVE_MOVE_CAPABILITY in capabilities
        # MAY A MESH ``send`` USE THE OWNER'S MAILBOX (``peer_message``) — read off
        # the OWNER's welcome like its neighbours; see ``MESH_PEER_MESSAGE_CAPABILITY``.
        self._mesh_peer_message_supported = MESH_PEER_MESSAGE_CAPABILITY in capabilities
        # THE SIGNATURE GATE — the mirror a remote dial needs on its own
        # account, not for parity alone: a mesh viewer never holds the spawn
        # capability (the peer's runtime was not started by this process), so
        # an operator signature is the ONLY route an authority-increasing
        # frame (``slash``, ``slash_result``, ``approval_answer``) has from
        # here — and ``_present_operator_signature`` short-circuits BEFORE
        # asking for a challenge unless this flag resolves True. Left at its
        # False default, every remote allow went out silently unsigned while
        # the surface still looked complete.
        #
        # The read is the OWNER's, exactly as at ``AttachClient.connect``: a
        # runtime with no anchor still advertises, verifies and refuses, so
        # absence means an OLDER owner — and re-resolving per dial is what
        # makes a reconnect to a successor with a different build re-answer
        # the question rather than inherit this dial's verdict.
        self._operator_signature_supported = OPERATOR_SIGNATURE_CAPABILITY in capabilities
        try:
            reader, writer = await asyncio.open_connection(
                "127.0.0.1", int(self._facts.control_port), limit=_READ_LIMIT_BYTES
            )
        except OSError as exc:
            raise ConnectionError(f"the local relay is unreachable: {exc}") from exc
        self._reader = reader
        self._writer = writer
        auth: dict[str, Any] = {}
        if self._events:
            auth["events"] = True
            # THE COMPLETE CONTRACT GATES THE WHOLE PEER ORDER DECLARATION, and
            # that is a correction rather than a widening: this dial used to
            # declare ``journal_order`` against any runtime advertising
            # ``journal-order-v1``, which asks a peer runtime for the LOCAL
            # order vocabulary without the complete peer contract behind it —
            # a partial request whose facts a peer viewer has no negotiated
            # path to settle. Both keys ride together, and only when the OWNER
            # advertises BOTH strings; otherwise NEITHER is declared and the
            # attach carries no new peer order request at all.
            declared = (
                PEER_SOURCE_RECEIVER_SUPPORTED
                and JOURNAL_ORDER_CAPABILITY in capabilities
                and PEER_JOURNAL_SOURCE_CAPABILITY in capabilities
            )
            if declared:
                auth["journal_order"] = True
                # LITERAL, not ``PEER_JOURNAL_SOURCE_FLAG``: the allowlist
                # guard scans these declarations as SYNTAX, and a computed key
                # is invisible to it — a declaration written that way could
                # ship inert and the guard would never say so
                # (test_dial_allowlist). The literal is pinned to the constant
                # by the vocabulary test.
                auth["peer_journal_source"] = True
            # THE ATTACHMENT'S OWN HALF OF THE GATE, exposed viewer-locally for
            # the facade's retention: the flag says THIS dial actually declared
            # the complete contract, re-derived on every connect (a redial to a
            # successor with different capabilities re-answers the question
            # rather than inheriting the last verdict) and False whenever the
            # gate fails, which is the fail-closed direction.
            self.peer_journal_source_declared = declared
        if self._frontend_state:
            auth["frontend_state"] = True
        if self._display_window and "display-history-window-v1" in capabilities:
            auth["display_window"] = True
            if "display-history-audit-v1" in capabilities:
                auth["display_history_audit"] = True
            # The entry-time twin of the audit declaration above, on the same
            # fail-closed reading: this viewer can read the ``{entry id: ts}``
            # join, and an owner that does not advertise the string never sends
            # it, so an older viewer's page model is never handed a field it
            # forbids.
            if "display-history-entry-times-v1" in capabilities:
                auth["display_history_entry_times"] = True
            if "display-history-peer-cycle-records-v1" in capabilities:
                auth["display_history_peer_cycle_records"] = True
        if self._slash_consumers is not None:
            auth["slash_consumers"] = list(self._slash_consumers)
        # The remote dial's half of the ``supplements-v1`` gate, mirrored here
        # for the same reason ``_input_mode_supported`` is (see the comment on
        # that assignment above): this connect does not delegate to
        # ``AttachClient.connect``, so an omission would silently mean "this
        # viewer cannot render supplements" for every mesh session. The relay
        # forwards the field (``network.dial.AUTH_FIELDS``) and the peer's
        # runtime ANDs it with its own capability, exactly as on a local dial.
        if self._supplements and SUPPLEMENTS_CAPABILITY in capabilities:
            auth["supplements"] = True
        if self._surface == "desktop":
            auth["surface"] = "desktop"
        writer.write(json.dumps({"key": self._facts.control_key, "client": "cli"}).encode() + b"\n")
        writer.write(
            json.dumps(
                {
                    "op": OP_STREAM_OPEN,
                    "req": 1,
                    "peer": self._facts.device_id,
                    "session_id": session_id,
                    "auth": auth,
                }
            ).encode()
            + b"\n"
        )
        await writer.drain()
        try:
            raw_opening = await asyncio.wait_for(reader.readline(), ACK_TIMEOUT_S)
            opening = json.loads(raw_opening.decode())
        except TimeoutError as exc:
            raise ConnectionError("the local relay did not answer") from exc
        except ValueError as exc:
            raise ConnectionError("the local relay sent a malformed frame") from exc
        if not isinstance(opening, dict) or opening.get("op") != "ack":
            failure = opening if isinstance(opening, dict) else {}
            message = str(failure.get("message") or "the relay refused to open that stream")
            if not isinstance(opening, dict):
                raise ConnectionError(message)
            # A received codeless refusal is the owner's deliberately opaque
            # permission answer. The local relay now labels silence explicitly,
            # so defaulting THIS answer to not_authorised does not turn a dead
            # transport into a phone permission error (#4057 / #4060 M1).
            raise RemoteStreamRefused(str(failure.get("code") or "not_authorised"), message)
        raw_detail = opening.get("detail")
        detail: dict[str, Any] = raw_detail if isinstance(raw_detail, dict) else {}
        self._stream_id = str(detail.get("stream") or "")
        # From here the socket IS the session pipe: the next frame the owner
        # sends is its welcome projection, exactly as it is for a local attach.
        # The identity check below is unchanged (attach_client.py's connect
        # documents it) — which is the whole reason the relay may not merge two
        # viewers onto one upstream connection.
        try:
            first = await asyncio.wait_for(reader.readline(), timeout=ACK_TIMEOUT_S)
        except TimeoutError as exc:
            # Admission already consumed the runtime's welcome on the owner.
            # Its forwarding hop now being silent is not evidence of a busy
            # runtime, even though the local attach's welcome timeout is.
            from local_operator.mobile.attach_client import (
                RemoteStreamUnresponsiveError,
            )

            raise RemoteStreamUnresponsiveError(
                "the session's state did not arrive after the connection was accepted"
            ) from exc
        except ValueError as exc:
            raise ConnectionError(OVERSIZED_FRAME_REASON) from exc
        if not first:
            raise ConnectionError(
                f"the peer serving that session closed the stream "
                f"({self._facts.device_name or self._facts.device_id})"
            )
        try:
            frame = json.loads(first.decode("utf-8", "replace"))
        except ValueError as exc:
            raise ConnectionError("the remote owner sent a malformed frame") from exc
        if frame.get("op") not in ("projection", "welcome"):
            raise ConnectionError(f"the remote owner replied {frame.get('op')!r}, not its state")
        projection = _projection_from_json(frame.get("data") or {}, record)
        if projection.session_id != session_id:
            raise ConnectionError(
                f"the peer moved to another conversation ({projection.session_id})"
            )
        self._connected = True
        self._reader_task = asyncio.get_running_loop().create_task(self._pump())
        self._on_projection(projection)


class HiddenHistoryWalk:
    """Follow an older owner's raw cursor only when it served no display rows.

    An old owner can spend a whole page on a now-hidden row type. The client
    was never given that row's ID, so it cannot make the next request itself.
    Use the same READ-sized relay budget for the compatibility walk and reject
    repeated or missing cursors rather than claiming that history ended.
    """

    def __init__(self, cursor: str | None) -> None:
        from local_operator.network.relay import session_history_client_bound_s

        self._deadline = time.monotonic() + session_history_client_bound_s()
        self._seen = {cursor}

    def advance(self, entries: list[Any], *, forward: bool = False) -> str | None:
        if not entries or time.monotonic() >= self._deadline:
            return None
        edge = entries[-1] if forward else entries[0]
        cursor = edge.get("id") if isinstance(edge, dict) else None
        if not isinstance(cursor, str) or not cursor or cursor in self._seen:
            return None
        self._seen.add(cursor)
        return cursor


def peer_stored_history_page(
    root: Path | None,
    *,
    device_id: str,
    session_id: str,
    before_id: str | None = None,
    limit: int = 100,
    open_frame: bool = False,
    journal_order: bool = False,
    order_ids: list[str] | None = None,
    peer_journal_source: bool = False,
) -> dict[str, Any] | None:
    """One page of a PEER's stored journal, or ``None`` when it cannot be served.

    THE COLD READ'S SOURCE. A session another device owns has no wire window until
    its owner has a runtime, and a deliberately STOPPED one never will — so the
    page comes from the owner's own durable journal, served by the owner's
    relay through the same reader the owner's local ``/history`` uses. Nothing is
    started on the peer and nothing is written here: the ask is one local op on
    this device's relay, which forwards it (see ``network/relay.py``).

    ``None`` HAS ONE MEANING: THIS PAGE CANNOT BE SERVED — there is no relay on
    this device, the peer refused, the hop expired, or the answer was not a page.
    It is deliberately NOT collapsed into an empty page, because "no rows" and
    "no answer" are different facts about a conversation and the caller has to be
    able to say so (``cursor_missing``). A refusal and a silent relay are one
    answer here for the same reason: from a reader's seat both mean the stored
    page did not arrive, and the peer's refusal sentence is not a sentence about
    this device's history.

    THE ONE EXCEPTION IS :class:`PeerViewDenied`: the owner answered, and its
    answer is that this device may not view the conversation. A caller holding
    rows from an earlier stream has to act on that, so it is raised rather than
    folded into "no page".

    ``open_frame`` ASKS FOR THE OPEN-FRAME PAGE of ``DESKTOP_API.md`` §"The open
    frame" — the turn-aligned, paint-only page, built by the OWNER's read once
    its facts half lands. The ask is the KEY'S PRESENCE, carried
    only when true: a caller that did not ask sends today's frame byte-for-byte,
    so an owner older than the flag reads its familiar request unchanged. The
    reply's optional run facts (``runs``, ``runs_state``, ``head_cut``) are
    passed through UNCHANGED when the owner produced them — and are absent
    otherwise, which is the only shape any owner produces today.

    BLOCKING — it dials this device's relay's control socket. Callers on a loop
    must hand it to ``asyncio.to_thread``.
    """
    from local_operator.network import relay

    reply = _relay_call(
        root,
        OP_PEER_HISTORY,
        # READ-SIZED, derived from the hop it has to outlast rather than guessed:
        # a client that gives up first reports no answer about a relay still
        # working, and the reader would then mark a servable page unservable.
        timeout=relay.session_history_client_bound_s(),
        peer=device_id,
        session_id=session_id,
        before_id=before_id or None,
        limit=int(limit),
        # THE ASK IS THE KEY'S PRESENCE (``validate_open_frame`` in
        # ``network/relay.py`` owns the spelling on both halves): a caller that
        # did not ask sends today's frame, byte-for-byte.
        **({"open_frame": True} if open_frame else {}),
        **({"journal_order": True, "order_ids": order_ids} if journal_order else {}),
        # THE COMPLETE DECLARATION RIDES ONLY WHEN ASKED FOR: absent, this
        # relay forwards today's bytes to the owner exactly as it always has.
        **({PEER_JOURNAL_SOURCE_FLAG: True} if peer_journal_source else {}),
    )
    if (
        reply
        and reply.get("refused")
        and refuses_view(str(reply.get("code") or ""), str(reply.get("detail") or ""))
    ):
        raise PeerViewDenied(str(reply.get("detail") or ""))
    if not reply or reply.get("refused"):
        return None
    entries = reply.get("entries")
    if not isinstance(entries, list):
        return None
    page: dict[str, Any] = {
        "entries": entries,
        "has_more": bool(reply.get("has_more")),
        "cursor_missing": bool(reply.get("cursor_missing")),
        "has_newer": reply.get("has_newer"),
    }
    # THE OPTIONAL RUN FACTS: passed through UNCHANGED when the owner produced
    # them, and absent otherwise (``runs``/``runs_state``/``head_cut`` of
    # DESKTOP_API.md §"The open frame"). Absent keeps the answer's key set — and
    # every byte — exactly today's; PRESENT means present, so an empty ``runs``
    # list or ``head_cut: false`` is carried verbatim rather than dropped by a
    # truthiness test.
    for key in ("runs", "runs_state", "head_cut"):
        if key in reply:
            page[key] = reply[key]
    if journal_order:
        # TWO NEGOTIATIONS, EACH WITH ITS OWN WHOLE ANSWER.
        #
        # COMPLETE (the request declared ``peer_journal_source``): the owner's
        # own state rides through — ``ready`` / ``building`` / ``unavailable``
        # — but ONLY behind the per-response ACK. A reply without
        # ``peer_journal_source: true`` is not a complete result: an owner
        # relay that did not negotiate the contract answers its familiar page,
        # and surfacing that as source facts would be exactly the manufacture
        # this contract forbids. Under the complete gate a ``building`` answer
        # is settleable (the availability lane is the wake), so it is carried
        # honestly rather than degraded.
        #
        # LEGACY (no declaration): ``unsupported``, byte-identically to before
        # this change. The installed UI sends ``journal_order`` without the new
        # declaration, and its peer pages must not activate ordering that has
        # no negotiated wake behind it.
        if peer_journal_source and reply.get(PEER_JOURNAL_SOURCE_FLAG) is True:
            for key in (
                "journal_order_state",
                "journal_generation",
                "journal_ordinals",
                "journal_missing_ids",
                "reconcile",
                PEER_JOURNAL_SOURCE_FLAG,
            ):
                if key in reply:
                    page[key] = reply[key]
            page.setdefault("journal_order_state", "unsupported")
        else:
            page["journal_order_state"] = "unsupported"
    return page


def peer_source_read(
    root: Path | None,
    *,
    device_id: str,
    session_id: str,
    purpose: str,
    order_ids: list[str] | None = None,
    expected_generation: str | None = None,
) -> dict[str, Any] | None:
    """One typed source purpose (``metadata``/``payload``) on the stored hop.

    THE COMPLETE DECLARATION IS SENT AND THE OWNER'S ACK IS REQUIRED. A reply
    without ``peer_journal_source: true`` is not a complete result — an older
    owner relay answers its familiar page, and a capable owner's relay degrades
    honestly to ``unsupported`` — so this returns ``None`` for it and the
    caller states ``unsupported`` rather than surfacing a page as source
    facts. The owner's own answer is already page-shaped (the frozen four-key
    envelope plus source facts), so a successful reply is passed through whole.

    ``availability`` never rides this door; the bridge's coalesced wait is
    :func:`peer_source_availability`.

    BLOCKING — dials this device's relay control socket. Callers on a loop hand
    it to ``asyncio.to_thread``.
    """
    from local_operator.network import relay

    reply = _relay_call(
        root,
        OP_PEER_HISTORY,
        # The SAME read-sized bound every stored read pays: the owner's
        # purposes answer off its resident index or its deferred lane, never a
        # spawn, and a client that gave up first would report no answer about
        # a relay still working.
        timeout=relay.session_history_client_bound_s(),
        peer=device_id,
        session_id=session_id,
        source_read=purpose,
        **{PEER_JOURNAL_SOURCE_FLAG: True},
        # THE PURPOSE CARRIES THE PAGE OPT-IN BESIDE ITS IDS, end to end: the
        # relay's stored-hop forward keeps ``order_ids`` beside a truthy
        # ``journal_order`` (its own shape rule), and a purpose whose ids are
        # dropped at that seam answers a factless "ready" that nothing names —
        # the silently-degraded read QA round 1 (Q1) reproduced through the
        # product's own door. The ids ARE the lookup; the opt-in is how they
        # travel.
        **({"journal_order": True, "order_ids": order_ids} if order_ids else {}),
        **({"expected_journal_generation": expected_generation} if expected_generation else {}),
    )
    if not reply or reply.get("refused"):
        return None
    if reply.get(PEER_JOURNAL_SOURCE_FLAG) is not True:
        return None
    return reply


def peer_source_availability(root: Path | None, *, device_id: str, session_id: str) -> str:
    """One bounded availability wait through the owner's deferred lane.

    Returns one of the contract's three signals — ``ready`` / ``unavailable``
    / ``unsupported`` — and NEVER a generation or a row: availability is a
    wake decision, and the authoritative read is what mints a domain. A missing
    relay or expired hop reads as ``unavailable``. A refusal has no authorized
    source contract and returns ``unsupported`` like an absent ACK, so a revoked
    grant cannot establish a supported failed wave on the awaiting bridge.

    BLOCKING — dials this device's relay control socket. Callers on a loop hand
    it to ``asyncio.to_thread``.
    """
    from local_operator.network import relay

    reply = _relay_call(
        root,
        OP_PEER_HISTORY,
        # OUTLASTS THE OWNER'S OWN WAIT (``SOURCE_AVAILABILITY_WAIT_S``) BY THE
        # SAME CLIENT MARGIN EVERY READ PAYS: the owner answers at its bound,
        # and a client that gave up first would report no answer about a relay
        # that answered.
        timeout=relay.session_history_client_bound_s(),
        peer=device_id,
        session_id=session_id,
        source_read="availability",
        **{PEER_JOURNAL_SOURCE_FLAG: True},
    )
    if not reply:
        return "unavailable"
    if reply.get("refused") or reply.get(PEER_JOURNAL_SOURCE_FLAG) is not True:
        return "unsupported"
    return "ready" if reply.get("source_available") is True else "unavailable"


class _RelayRefusal(dict):  # type: ignore[type-arg]
    """``_relay_call``'s shape for this device's relay answering ``error``.

    A plain dict to every existing reader. ``no_reply`` is the relay's own
    ``mesh_no_reply`` marker (set only for its ``_PeerNoReply``/``_PeerNotAsked``:
    no authoritative peer reply), kept OFF the dict so nothing a peer writes into
    an ack's detail can claim it (PR #4956 review W2-m2).
    """

    no_reply: bool = False


def _relay_call(root: Path | None, op: str, **fields: Any) -> dict[str, Any] | None:
    """Run one local op on this device's relay, or ``None`` when there is none.

    ``None`` and a refusal are kept distinct all the way up: "I could not ask"
    and "the peer said no" are different sentences to an operator, and collapsing
    them is how a broken relay reads as a refused session.
    """
    from local_operator.network import relay, store

    record = store.find_own_relay(root)
    if record is None:
        return None
    reply = relay.control_request(record, op, **fields)
    if reply is None:
        return None
    if reply.get("op") == "error":
        # The CODE rides along (additive: readers that only branch on ``refused``
        # are unchanged). Whether THIS device's relay heard no authoritative peer
        # answer rides on the TYPE (``_RelayRefusal.no_reply``), never on a key: an
        # ack's ``detail`` below is the peer's own dict and could carry any key.
        refusal = _RelayRefusal(
            refused=True,
            detail=str(reply.get("message") or "the relay refused"),
            code=str(reply.get("code") or ""),
        )
        refusal.no_reply = reply.get("mesh_no_reply") is True
        return refusal
    detail = reply.get("detail")
    return detail if isinstance(detail, dict) else {"value": detail}
