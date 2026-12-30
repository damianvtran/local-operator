"""Sessions OTHER devices hold, as rows THIS device's list can render.

WHY THIS MODULE EXISTS, and why it is not a second projection. ``mesh-ui.md``
§1.3 landed the sidebar's ``⇄`` locality mark and the picker's
``locality``/``owner_*`` columns against a CONTRACT FIXTURE, because the
producer was not in that slice — the review recorded it twice (round 4 MINOR 3:
"the ``⇄`` has no remote-row producer"; design round 1: "the producer is not
merely a rendering follow-up; it is what makes the slice's own action
observable"). ``/new remote <peer>`` is the one WRITE the slice ships, and
without this module the session it creates exists nowhere the user can see it.
This is the missing producer: the relay's peer projection, turned into the
``SessionRow``s every surface already knows how to paint. (The per-device
HEADING those rows once filed under retired with the operator's convergence: a
remote row takes the ordinary bins — see ``tui/session_sidebar._unpinned_rank``.)

READ-ONCE, BOUNDED, AND NEVER A DIAL FROM A FRAME. The rows come from
``RelayPeerCatalog``, which is ONE control call to THIS device's own relay (the
relay fans out to the peers over the links it already holds) — never one socket
per row, and never from the paint path. Two things keep it off the frame:

* a TTL (``_TTL_S``), because the sidebar polls every two seconds and a listing
  that dials peers does not belong on a two-second timer;
* the zero-peer short circuit, which is the same property
  ``network/projection.py`` states for itself: a device with no relay record
  reads its own disk and returns nothing, issuing no call at all. That is what
  keeps a machine outside any mesh — every existing install, and every test and
  capture — byte-identical to before.

NOTHING HERE RAISES. A listing that cannot read the projection is a listing
without peer rows, not a broken sidebar: the failure this file must not repeat is
a swallowed read rendering as "there is nothing there", which is why an empty
result is the honest answer and the caller has no error path to forget.

TWO FIELDS ARE RESOLVED HERE, at the producer, so every surface that paints a
remote row gets one answer: the membership's network NAME
(``owner_network_name``, for the tooltip's device-AND-network clause —
``_network_names`` carries its why) and the row's ordering birth
(``created_at``, stamped from the peer's ``started`` claim — the row
construction carries that why).
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from dataclasses import replace
from itertools import count
from pathlib import Path
from time import time as _wall_time
from typing import Any, NamedTuple

from local_operator.notification_claims import (
    NoticeClaim,
    RemoteTeamRestore,
    TeamRestoreSource,
    is_team_not_attached_key,
)
from local_operator.resume import UNTITLED_CONVERSATION, SessionRow
from local_operator.session.catalog import live_state_from_flags

#: How long one projection answer is reused. Chosen against the sidebar's own
#: two-second poll: long enough that a peer listing is a rare event, short enough
#: that a session created on a peer (``/new remote``) surfaces while the user is
#: still looking at the list it should appear in.
_TTL_S = 20.0
#: The same bound, public for callers that schedule their own refresh against
#: :func:`listing_age_s` rather than letting a read dial inline.
LISTING_TTL_S = _TTL_S


@dataclass(frozen=True)
class ListingSnapshot:
    """One answer shared by list polls and Open, including routing-only evidence."""

    started: float
    rows: tuple[SessionRow, ...]
    unanswered: tuple[UnansweredPeer, ...]
    # The inbox compares wall-clock read start to its rows' updated_at; the
    # monotonic clock above is only for TTL.
    read_at_ms: int
    # Session id -> previously seen devices not settled by this read. No rows
    # or old labels ride here: this can veto an ID-only selection, never grant it.
    unconfirmed: Mapping[str, frozenset[str]] = dataclass_field(default_factory=dict)
    read_order: int = 0
    # Failed polls still start the TTL. A later create can add a row, but
    # only a catalogue answer can back that row's bare-id uniqueness.
    has_catalogue: bool = False


# Keyed by config root; a poll and Open share one publication, never a second
# discovery or a separate freshness rule for the routing evidence.
_CACHE: dict[str, ListingSnapshot] = {}
_READ_ORDER = count(1)
_CACHE_LOCK = threading.Lock()


@dataclass
class TeamRestorePull:
    """Attempt state for ONE authenticated relay read, not a cache generation."""

    listing: tuple[SessionRow, ...]
    claims: tuple[tuple[str, RemoteTeamRestore], ...]
    # Only genuine catalogue replies can tell an absent VIEW slot from a peer
    # that never answered. A seeded row can veto but cannot supply this fact.
    answered: frozenset[str]
    attempted: bool = False
    refused_views: set[tuple[str, str]] = dataclass_field(default_factory=set)


_TYPED_PULLS: dict[str, TeamRestorePull] = {}


def take_team_restore_pull(root: Path, rows: object) -> TeamRestorePull | None:
    """Each genuine pull authorizes one attempt, even across local watchers."""
    with _CACHE_LOCK:
        pull = _TYPED_PULLS.get(str(root))
        if pull is None or not pull.claims or pull.listing is not rows or pull.attempted:
            return None
        pull.attempted = True
        return pull


def current_team_restore_pull(
    root: Path, pull: TeamRestorePull, *, session_id: str, holder: str
) -> bool:
    """A newer read or an independently observed conflict can veto, not grant."""
    with _CACHE_LOCK:
        return _TYPED_PULLS.get(str(root)) is pull and not any(
            row.id == session_id and row.owner_device != holder for row in pull.listing
        )


class TeamRestoreView(NamedTuple):
    row: SessionRow
    source: TeamRestoreSource
    pull: TeamRestorePull


class HeldTeamRestoreView(NamedTuple):
    view: TeamRestoreView | None = None
    source: TeamRestoreSource | None = None
    denied: bool = False


def held_team_restore_view(root: Path, session_id: str, issuer: str) -> HeldTeamRestoreView:
    """Peek at exact VIEW evidence; no answer from the issuer is not a denial."""
    key = str(root)
    with _CACHE_LOCK:
        cached, pull = _CACHE.get(key), _TYPED_PULLS.get(key)
        if cached is None:
            return HeldTeamRestoreView()
        if pull is not None and (session_id, issuer) in pull.refused_views:
            return HeldTeamRestoreView(denied=True)
        fresh = time.monotonic() - cached.started < _TTL_S
        rows = [row for row in cached.rows if row.id == session_id]
        if (fresh or cached.started == float("-inf")) and any(
            row.owner_device != issuer for row in rows
        ):
            return HeldTeamRestoreView(denied=True)
        if pull is None or pull.listing is not cached.rows:
            return HeldTeamRestoreView()
        source = next(
            (
                typed.source
                for sid, typed in pull.claims
                if sid == session_id and typed.source.device_id == issuer
            ),
            None,
        )
        if not fresh or issuer not in pull.answered:
            # The previous authenticated source can identify a local revocation;
            # only a fresh VIEW-checked slot can authorize a transcript read.
            return HeldTeamRestoreView(source=source)
        if source is None or len(rows) != 1 or not rows[0].reachable:
            return HeldTeamRestoreView(denied=True)
        return HeldTeamRestoreView(TeamRestoreView(rows[0], source, pull), source)


def refuse_team_restore_view(view: TeamRestoreView) -> None:
    """An explicit refusal supersedes this held snapshot, not a later genuine poll."""
    with _CACHE_LOCK:
        view.pull.refused_views.add((view.row.id, view.source.device_id))


def _wall_ms() -> int:
    """This device's wall clock in ms, the clock the inbox's ``updated_at`` uses.

    Its own seam, apart from the module's ``time`` (which tests replace with a
    monotonic-only stand-in to drive the TTL), so moving one clock never
    breaks the other.
    """
    return int(_wall_time() * 1000)


def clear_cache() -> None:
    """Forget every cached read. For tests: a fixture's rows must not leak on."""
    with _CACHE_LOCK:
        _CACHE.clear()
        _TYPED_PULLS.clear()


class UnansweredPeer(NamedTuple):
    """A device in this device's networks that did not answer a listing read.

    THE DEVICE THAT IS GONE NEEDS A NAME OF ITS OWN (UX round 3, U16). The
    relay already reports this — ``_fan_out_catalog`` contributes a
    ``reachable: false`` block with a reason and NO rows for a peer that does not
    reply, precisely so "the device exists and is switched off" is sayable — and
    this module used to DROP it, because it only ever returned rows. The sidebar
    reads rows, so a peer that stopped answering lost its whole section, and the
    user's six sessions disappeared with nothing said: "my peer has no
    sessions" and "my peer is gone" were one picture.

    ``reason`` is the relay's own sentence. It is carried rather than formatted
    away because the tooltip on a REAL row shows it (``session_sidebar``'s
    ``location`` line) and the two must say the same thing about the same state.
    """

    device_id: str
    name: str
    reason: str


def read_listing(
    root: Path | None = None,
    *,
    now: float | None = None,
    ttl_s: float = _TTL_S,
    catalog: object | None = None,
) -> tuple[tuple[SessionRow, ...], tuple[UnansweredPeer, ...]]:
    """ONE listing read, handing back BOTH halves: the rows and the silence.

    WHY THIS IS A FUNCTION RATHER THAN TWO CALLS (agent review round 1, R-1).
    The two halves are one relay answer, and a caller that needs both used to
    ask twice — ``peer_session_rows`` then ``unanswered_peers`` — which is only
    the same read while the first one completes inside the TTL: the cache entry
    carries the moment the read STARTED (``_read_all``), and a listing that
    spends its own documented budget (``relay.LISTING_CLIENT_TIMEOUT_S``, which
    equals ``_TTL_S``) is exactly the case this exists for — a member that
    black-holes, i.e. the silence a resolution miss must consult. The second
    call then re-dialled, and the re-dial's ROWS were discarded by
    ``unanswered_peers``, so an id the listing had just been seen to hold could
    answer "not a peer's". Both failures are impossible here by construction:
    one call, one read, one answer.

    ``ttl_s=0`` on a resolution miss is the ONE FORCED READ those seams pay, so
    both halves describe the same fan-out. Callers that want one half keep
    :func:`peer_session_rows` and :func:`unanswered_peers`, which are now this
    function's two projections.
    """
    snapshot = read_listing_snapshot(root, now=now, ttl_s=ttl_s, catalog=catalog)
    return snapshot.rows, snapshot.unanswered


def read_listing_snapshot(
    root: Path | None = None,
    *,
    now: float | None = None,
    ttl_s: float = _TTL_S,
    catalog: object | None = None,
) -> ListingSnapshot:
    """Read the listing and its routing vetoes as a single snapshot."""
    key = "" if root is None else str(root)
    moment = time.monotonic() if now is None else now
    cached = _CACHE.get(key)
    if cached is not None and ttl_s > 0 and moment - cached.started < ttl_s:
        return cached
    return _read_all(root, catalog, moment, key)


def listing_age_s(root: Path | None = None, *, now: float | None = None) -> float | None:
    """Seconds since the cached listing for ``root`` was read; ``None`` when there is none.

    A cache PEEK, never a read: it lets a caller that must not wait on a fan-out
    (the mobile relay's list frames, ``mobile.daemon._PeerRowsRefresher``) decide
    whether to refresh in the background and answer from the entry meanwhile.
    An entry that only :func:`seed_peer_row` wrote answers ``inf``: it was never a
    listing, so it must be treated exactly like no listing at all.
    """
    cached = _CACHE.get("" if root is None else str(root))
    if cached is None:
        return None
    moment = time.monotonic() if now is None else now
    return moment - cached.started


def cached_listing(
    root: Path | None = None, *, fresh_only: bool = False
) -> tuple[tuple[SessionRow, ...], tuple[UnansweredPeer, ...]] | None:
    """The cached ``(rows, unanswered)`` for ``root``, or ``None``; a PEEK, never a read.

    Lets a background refresher tell "the read brought news" from "the read
    confirmed what every open frame already shows" (PR #4020 agent review, R2):
    the entry is stamped with the read's START, so a read that takes the TTL
    lands already stale, and ringing the list for an unchanged answer made the
    open stream's rebuild start the next read, back to back.

    ``fresh_only`` checks the timestamp of the exact snapshot returned. A
    separate age check could certify stale rows with a concurrent poll's clock.
    """
    cached = cached_listing_snapshot(root, fresh_only=fresh_only)
    return (cached.rows, cached.unanswered) if cached is not None else None


def cached_listing_snapshot(
    root: Path | None = None, *, fresh_only: bool = False
) -> ListingSnapshot | None:
    """Peek at the exact snapshot Open may route from, without a second read."""
    cached = _CACHE.get("" if root is None else str(root))
    if cached is None or (fresh_only and time.monotonic() - cached.started >= LISTING_TTL_S):
        return None
    return cached


def listing_read_at_ms(root: Path | None, rows: object) -> int | None:
    """When the read that produced ``rows`` started (wall clock, ms), else ``None``.

    Answers only for the very tuple :func:`read_listing` handed out for
    ``root`` (identity, not equality): any other sequence — a rebuilt list, a
    test's rows, a cache entry replaced by a newer read since — has no known
    age, and ``None`` is the safe answer for the one caller
    (``remote_attention.settle_unclaimed_done_items``, QA round 2 Q3), which
    settles nothing from a listing of unknown age. An entry seeded by
    :func:`seed_peer_row` reports 0, older than any row.
    """
    cached = _CACHE.get("" if root is None else str(root))
    if cached is None or cached.rows is not rows:
        return None
    return cached.read_at_ms


def peer_session_rows(
    root: Path | None = None,
    *,
    now: float | None = None,
    ttl_s: float = _TTL_S,
    catalog: object | None = None,
    cached_only: bool = False,
) -> tuple[SessionRow, ...]:
    """Every session another device is holding, as rows for THIS device's list.

    ONE ROW PER (DEVICE, SESSION). A device that shares two networks with this
    one is still one holder, not two. Conversely, two devices can report the
    same id; keeping both rows lets a routing caller refuse that ambiguity.

    Returns ``()`` — not ``None``, and without raising — for every reason there is
    nothing to show: no network on this device, no relay record, a relay that did
    not answer, or a projection that came back empty. The caller paints the list
    it has.

    ``catalog`` is the injection seam for a test or a future transport-owned
    catalogue (``network/projection.PeerCatalog``); production passes nothing and
    gets this device's own relay.

    ``cached_only=True`` reads strictly from the in-memory listing cache
    (:func:`cached_listing_snapshot`) without EVER dialling the relay, even
    when the cache is empty or holds a seeded ``started=-inf`` snapshot.
    """
    if cached_only:
        cached = cached_listing_snapshot(root)
        return cached.rows if cached is not None else ()
    return read_listing(root, now=now, ttl_s=ttl_s, catalog=catalog)[0]


def unanswered_peers(
    root: Path | None = None,
    *,
    now: float | None = None,
    ttl_s: float = _TTL_S,
    catalog: object | None = None,
) -> tuple[UnansweredPeer, ...]:
    """Peers this device could not reach for the last listing read.

    One answer with :func:`peer_session_rows`, not a second read: the relay
    reports the device that did not reply beside the rows the others did, so both
    functions read the same cache entry and a caller that asks for both cannot
    see a peer listed and missing at the same instant.

    It does not require a prior poll: "nobody polled yet" is not evidence that
    every peer answered. A cold call reads, exactly as an empty cache makes
    :func:`peer_session_rows` read.

    The result is a peer the relay NAMED as unanswered — nothing here guesses
    from an absent section, which would report every peer with no sessions as
    gone.
    """
    return read_listing(root, now=now, ttl_s=ttl_s, catalog=catalog)[1]


def peer_session_row(session_id: str, root: Path | None = None) -> SessionRow | None:
    """Cache-only existence probe: a row, not a resolution of its owner.

    Callers that route an operation must inspect every holder, not use this
    first match. The orphan guard only needs to know there is a cached row.
    """
    cached = _CACHE.get("" if root is None else str(root))
    if cached is None:
        return None
    for row in cached.rows:
        if row.id == session_id:
            return row
    return None


def peer_session_holders(session_id: str, root: Path | None = None) -> list[SessionRow]:
    """Every cached holder for ``session_id``. Never reads, never dials."""
    cached = _CACHE.get("" if root is None else str(root))
    return session_holders(session_id, cached.rows) if cached is not None else []


def session_holders(session_id: str, rows: Iterable[SessionRow]) -> list[SessionRow]:
    """One remote row per device, from this one listing or cache snapshot.

    Memberships can duplicate a device; two *device IDs* holding the same
    session (even under the same name) are a conflict, not duplicates.
    """
    holders: list[SessionRow] = []
    seen: set[str] = set()
    for row in rows:
        if row.id != session_id or not row.is_remote:
            continue
        device = row.owner_device
        if not device or device in seen:
            continue
        seen.add(device)
        holders.append(row)
    return holders


class _OneOwnerCatalog:
    """The ``PeerCatalog`` seam over ONE owner's exact-id answer.

    Exists so :func:`owner_session_row` builds its row through :func:`_read`, the
    listing's own row construction, rather than a second spelling of a remote
    row that could drift from what the sidebar and the pilot verbs read.
    """

    def __init__(self, facts: Any, row: Any) -> None:
        self._facts = facts
        self._row = row

    def peers(self) -> list[Any]:
        return [self._facts]

    def rows(self, device_id: str = "") -> list[Any]:
        return [self._row] if device_id in ("", self._row.device_id) else []

    def row(self, session_id: str) -> Any:
        return self._row if self._row.session_id == session_id else None


def owner_session_row(
    session_id: str, owner_device: str, root: Path | None = None
) -> SessionRow | None:
    """``owner_device``'s OWN answer about ``session_id``: its row, or ``None``.

    WHY A LISTING IS NOT ENOUGH (2026-12-20, node2 -> the Mac). The federated
    listing carries every LIVE session a peer holds but only its newest
    ``CATALOG_SCAN_LIMIT`` (200) STORED ones: that cap bounds the cost of a
    poll, it is not a statement about what the peer holds. An hourly report to a
    real, idle session on a 2,070-session Mac missed the capped list and was
    refused ``session_unknown`` three hours running. So a caller that already
    knows WHICH device it means asks that device about the one id
    (``peer_session_facts`` -> ``net_catalog`` carrying ``session_id``), and
    the owner answers from its own disk with no cap (``RelayServer.
    _one_session_catalog``), under the same visibility rules as its listing.
    After that question "not listed" is the owner's word, not the cap's.

    AN ANSWER IS BOUND TO ``owner_device``: the row must name that device and
    that id, or it is no answer. ``_ctl_peer_facts`` already filters the same
    way; checking again here keeps an older local relay (or any other answer
    shape) from ever routing this id to a different device.

    VERSION SKEW STAYS SAFE BY CONSTRUCTION. An owner that predates
    ``wire.REMOTE_CATALOG_SESSION_ID_V1`` is sent today's frame and answers its
    capped listing, which the relay filters to this id: a stored row past its
    cap is still ``None`` there, exactly the answer that owner gives today.

    ``None`` is every non-answer: no relay here (no call is made), an id that is
    not one path component (never put on the wire), an owner that did not
    answer, refused, or answered without a row. A caller wanting to tell those
    apart has the listing's own ``unanswered`` half for silence. Blocking (one
    loopback control call bounded by the listing's own client budget): call off
    the loop.
    """
    from local_operator.session.catalog import session_directory_name

    if not owner_device or not session_directory_name(session_id):
        return None
    if _open_catalog(root, None) is None:
        # The zero-peer property: a device with no relay issues no call.
        return None
    try:
        from local_operator.network import relay
        from local_operator.network.projection import (
            OP_PEER_FACTS,
            PeerFacts,
            PeerRow,
            _relay_call,
        )

        detail = _relay_call(
            root,
            OP_PEER_FACTS,
            peer=owner_device,
            session_id=session_id,
            timeout=relay.LISTING_CLIENT_TIMEOUT_S,
        )
    except Exception:  # noqa: BLE001 - a failed ask is no answer, never a raise
        return None
    if not isinstance(detail, dict) or detail.get("owned") is not True:
        return None
    record = detail.get("record")
    if not isinstance(record, dict) or record.get("session_id") != session_id:
        return None
    block = record.get("peer")
    if not isinstance(block, dict) or str(block.get("device_id") or "") != owner_device:
        return None
    facts = PeerFacts(
        device_id=owner_device,
        name=str(block.get("name") or ""),
        network_id=str(block.get("network_id") or ""),
        reachable=bool(block.get("reachable")),
        reason=str(block.get("reason") or ""),
    )
    peer_row = PeerRow.from_json(record, device_id=owner_device, device_name=facts.name)
    rows, _unanswered, _replied = _read(root, _OneOwnerCatalog(facts, peer_row))
    return next(
        (row for row in rows if row.id == session_id and row.owner_device == owner_device),
        None,
    )


def seed_peer_row(root: Path | None, row: SessionRow) -> None:
    """Merge a KNOWINGLY-LIVE peer row into the cache, for resolutions to find.

    WHY THIS EXISTS (the operator-blocking defect, 2026-10-06). ``/new remote
    <peer>`` is answered by the peer's mint: the id in that reply names a
    conversation that exists. But every other local route resolves ids through
    the cached listing (``remote_open``), and a listing read a moment before
    the create cannot contain the id — so the message sent to the
    just-created conversation was refused with "This conversation no longer
    exists, so your message wasn't sent", and the id resolved only when the
    next federated sidebar read landed. The create's own reply is authoritative
    local knowledge, so the route that holds it merges the row in here. Lookups
    find it without a dial when already owner-bound or backed by a fresh
    listing. Without either, an ID-only open must discover whether another
    device also holds that id.

    MERGE; A ONE-ROW ENTRY NEVER ANSWERS A LISTING. A cache entry is this
    module's ONE answer about the whole mesh, so it is only ever built from a
    read — except here, where a row is KNOWN rather than read. With a listing
    already cached, the row merges into it, keeping its age (``moment``) and its
    unanswered peers: the row is visible on the next poll, and the poll's own
    refresh schedule is untouched. With NO listing yet, the entry is stamped
    ALREADY-STALE (``-inf``): the cache-only lookup answers from it, and every
    TTL-respecting read — the sidebar's poll, the silent-peer read — sees it
    expire immediately and pays its read in full, exactly as it would on a cold
    cache. That is the property a one-row entry must never be able to break:
    "device D holds this row" is what the create proved; "and nothing else" it
    did not.

    SAME DEVICE, SAME ID REPLACES — one conversation, one row, the same
    (device, id) key ``_read`` de-duplicates by — while a same-id row for
    ANOTHER device is the different conversation ``_read`` keeps separate.
    ``unanswered`` rides as-is when merging: it is a fact about the last LISTING
    read, and a create is not one.
    """
    key = "" if root is None else str(root)
    device = str(row.owner_device or "")
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached is None:
            # Wall time 0: a create is not a listing, so this entry may never
            # settle a forwarded row (``listing_read_at_ms``).
            _CACHE[key] = ListingSnapshot(float("-inf"), (row,), (), 0)
            return
        rows = cached.rows
        merged: list[SessionRow] = []
        replaced = False
        for existing in rows:
            if existing.id == row.id and str(existing.owner_device or "") == device:
                merged.append(row)
                replaced = True
            else:
                merged.append(existing)
        if not replaced:
            merged.append(row)
        listing = tuple(merged)
        _CACHE[key] = replace(cached, rows=listing)
        pull = _TYPED_PULLS.get(key)
        if pull is not None and pull.listing is rows:
            # Preserve the authenticated claims/attempt of the original read.
            # A locally seeded row cannot add a claim or trigger a retry.
            pull.listing = listing


def select_peer_session(
    target: str, rows: Iterable[SessionRow]
) -> tuple[SessionRow | None, tuple[SessionRow, ...]]:
    """Resolve one id-or-name target to a SINGLE fetched peer row. Pure; no I/O.

    THE ONE SPELLING of "which session did they mean" for every surface that
    reaches a peer's sessions from here (the pilot verbs and the session-plane
    verbs on ``lop network sessions`` today; the tools that import this helper
    directly in the companion slice). The semantics mirror the local resolver
    (``mobile/peer_send.resolve_peer_target``) minus the tiers that name local
    rows only — a pid, the stored-session fallback, and the team role
    vocabulary — none of which exist on the rows this reads.

    The tiers, in order:

    * an EXACT whole-value match — conversation name first, then session id —
      resolves silently: a full name or id is evidence, not a guess. More than
      one exact match is REFUSED with the candidates rather than picked
      between (the wrong-recipient hazard the local exact tier exists for);
    * a case-insensitive SUBSTRING of either field resolves when it is the only
      match, and is refused WITH the candidates when it is not.

    Returns ``(row, ())`` for a resolution, ``(None, candidates)`` for an
    ambiguity (EXACT-tier ambiguities are ordered by the field that matched,
    then by input order; substring ambiguities keep input order), and
    ``(None, ())`` for no match.

    THE CWD-BASENAME ARM IS ABSENT BY DATA, not by choice: the local resolver
    also matches a row's working-directory basename, and the row shape this
    module publishes (``resume.SessionRow``) carries no cwd — the projection
    read at ``_read`` drops it — so there is no third field to read here. A
    third address field is a row/wire change, not a selector one.
    """
    needle = (target or "").strip().lower()
    ordered = list(rows)
    if not needle:
        return None, ()
    exact = [
        (rank, order, row)
        for order, row in enumerate(ordered)
        if (rank := _exact_field_rank(row, needle)) is not None
    ]
    if len(exact) > 1:
        exact.sort(key=lambda item: (item[0], item[1]))
        return None, tuple(row for _rank, _order, row in exact)
    if len(exact) == 1:
        return exact[0][2], ()
    matches = tuple(row for row in ordered if _address_contains(row, needle))
    if len(matches) > 1:
        return None, matches
    if len(matches) == 1:
        return matches[0], ()
    return None, ()


def _address_fields(row: SessionRow) -> tuple[str, str]:
    """The fields a target matches against, in precedence order.

    ``name`` then ``id`` — the local resolver's field order with the cwd arm
    dropped, because a peer row has no cwd to read (see
    :func:`select_peer_session`). The order is load-bearing in the exact tier:
    it is the rank a multiple-exact-match refusal sorts its candidates by.
    """
    return (str(row.name or ""), str(row.id or ""))


def _address_contains(row: SessionRow, needle: str) -> bool:
    """Whether ``needle`` is a SUBSTRING of any addressed field.

    ``needle`` arrives lowercased by the caller.
    """
    return any(needle in field.lower() for field in _address_fields(row))


def _exact_field_rank(row: SessionRow, needle: str) -> int | None:
    """The precedence rank of the first field that EQUALS ``needle``, else None.

    Whole-value equality, not containment (``manager`` must not exactly match
    ``team: manager``), and case-insensitively: a name is typed by a person.
    ``needle`` arrives already lowercased by the caller.
    """
    for rank, field in enumerate(_address_fields(row)):
        if field.lower() == needle:
            return rank
    return None


class RemotePark(NamedTuple):
    """One LIVE parked request on a peer device, as the origin sees it.

    The origin cannot answer a remote ALLOW — the OWNER takes one only as a
    signature from a device the operator has paired with it (a challenge minted
    there, answered with its key), so the requesting device's own gesture is
    refused by the owner's runtime by design. What a park is worth at the origin
    is the FACT that a person is needed on ``device``: this is the tuple every
    origin surface composes from — the toast, the OS banner, and the card hint's
    device name.

    ``device_name`` can be empty (a peer that never reported a name), so a
    reader falls back to ``device_id`` exactly as the lifecycle router does
    (``app._remote_owner_facts``' label). ``name`` is the conversation title,
    which is what the banner's TITLE should say while its body says the state.
    """

    session_id: str
    device_id: str
    device_name: str
    kind: str
    name: str


def park_edges(
    previous: Mapping[tuple[str, str], str],
    rows: Iterable[SessionRow],
    *,
    unanswered: Iterable[str] = (),
) -> tuple[tuple[RemotePark, ...], dict[tuple[str, str], str]]:
    """New park EPISODES among ``rows``, and the map to pass back next read.

    Pure: no writes, no dials, no cache. Edges are read off the SAME peer rows
    the sidebar already polls (``_TTL_S``-cached, one relay call per TTL), so a
    park announces itself on the origin with no wire change and no new timer —
    the freshness budget is the caller's poll plus that row cache.

    ONE EPISODE PER (device, session, kind), and the key carries the DEVICE as
    well as the id because the two are not interchangeable: a session id is
    meant to be unique across the mesh (``relay._op_session_create`` keeps two
    devices from minting one id), but if one ever appears twice the two rows
    are two conversations — a map keyed on the id alone would let the first
    device's park swallow the second's notice, the same cross-device collapse
    ``_read`` refuses to make.

    * appear — a key or a kind the previous read did not carry: fire once.
    * kind change (ask -> approval) — a new episode, because it is a new
      remedy (the approval needs a presence gesture; an ask does not).
    * clear — the key leaves the returned map; the caller owns the card that
      said otherwise (the notice is withdrawn, never left to contradict the
      answer that ended the park).
    * re-park after a clear — the key is absent from ``previous``, so it fires
      again: one notice per episode, and a second park IS a second episode.
    * SILENCE — ``unanswered`` names the devices that did not answer this read
      (``peer_rows.unanswered_peers``), and a key belonging to one of them is
      CARRIED into the returned map rather than cleared: a refused or
      timed-out read is not the answer landing, and treating it as one would
      withdraw the card and then re-announce the same live park the moment the
      peer recovered (agent review round 1, MINOR-1). When the device answers
      again, an absent key is a real clear and a present one with the same kind
      is no edge — so the episode survives the outage without a second notice.
      A WHOLE-RELAY failure is the RESIDUAL, stated rather than hidden:
      ``_read``'s empty answer delivers neither rows nor names, so an outage and
      an all-clear are indistinguishable at this seam and this helper READS IT
      AS A CLEAR — the caller withdraws the card, and the same park fires again
      as a second episode once the relay answers. Distinguishing the two needs
      an answered/not-answered signal out of ``_read`` itself; that is recorded
      as the follow-up (round-2 review NIT-1, PR body), not claimed as handled.

    THE STORED-HALF CAVEAT, and it is the discriminator rather than a filter
    here: a park counts only when ``pending`` is present AND ``live_state`` is
    non-empty. The catalogue's STORED half translates an unread completion
    into ``pending:"ask"`` (``relay.py``; the row's state reads ``stored``),
    and ``_live_state`` maps that word to ``""`` because no runtime is behind
    the row — treating it as a park would announce a turn that finished on the
    peer hours ago and needs nobody. A LIVE parked row always carries a state
    word from the four ``_live_state`` passes through, so the discriminator
    cannot drop a real park; the helper's tests pin both fixture shapes.
    """
    current: dict[tuple[str, str], str] = {}
    fresh: dict[tuple[str, str], RemotePark] = {}
    for row in rows:
        kind = str(row.pending or "")
        if not kind or not row.live_state:
            continue
        if getattr(row, "pending_queued", False):
            # The ask QUEUE's claim (``_sync_queued_ask_pending``), not a parked
            # gate: a listing fact for the "needs" badge, never a park (PR #3934
            # Q1). A park here paged EVERY member with a TUI for a question on
            # a session it did not start; the origin is told instead by the
            # forwarded ``remote-ask:`` rows, one per ask. Keyed on the owner's
            # flag rather than on the forwarded notices so a BLOCKING gate that
            # parks beside open queued asks still parks (R1-3).
            continue
        key = (str(row.owner_device or ""), row.id)
        current[key] = kind
        fresh[key] = RemotePark(
            session_id=row.id,
            device_id=str(row.owner_device or ""),
            device_name=str(row.owner_device_name or ""),
            kind=kind,
            name=str(row.name or ""),
        )
    state = dict(current)
    silent = {str(device_id) for device_id in unanswered}
    for key, kind in previous.items():
        if key not in state and key[0] in silent:
            state[key] = kind
    edges = tuple(fresh[key] for key, kind in current.items() if previous.get(key) != kind)
    return edges, state


class RemoteNotice(NamedTuple):
    """One NEW (or newly revised) ``notify`` item on a peer, for that session."""

    session_id: str
    device_id: str
    device_name: str
    key: str
    revision: int
    priority: str
    title: str
    name: str
    #: The owner item's own time (epoch ms, the owner's clock), or 0 when the
    #: owner did not say (an older build). The origin raises only a notice newer
    #: than its first-seen baseline and writes it at this time (2026-11-13).
    at_ms: int = 0
    #: ``SessionRow.remote_started_by_agent_on``: the device whose agent started
    #: the session, for a forwarded ask's body. ``""`` is no label (the plain
    #: "runs on <device>" body). Display-only.
    started_by_agent_on: str = ""


def _carry_silent(
    previous: Mapping[Any, object],
    state: dict[Any, Any],
    unanswered: Iterable[str],
) -> None:
    """``park_edges``' SILENCE rule, shared: a silent device's episodes are carried.

    A refused or timed-out read is not the completion being acknowledged or the
    notice going away; dropping the key would settle the origin's row and then
    re-raise the same episode when the device answered again. The whole-relay
    failure residual ``park_edges`` documents applies identically here, and the
    store's ``episode`` digest is what makes its re-raise a no-op rather than a
    duplicate (``notifications/remote_attention``).
    """
    silent = {str(device_id) for device_id in unanswered}
    for key, value in previous.items():
        if key not in state and key[0] in silent:
            state[key] = value


#: One tracked notice: ``(device, session, owner item key)``.
NoticeKey = tuple[str, str, str]


def notice_edges(
    previous: Mapping[NoticeKey, int],
    rows: Iterable[SessionRow],
    *,
    unanswered: Iterable[str] = (),
) -> tuple[tuple[RemoteNotice, ...], dict[NoticeKey, int]]:
    """New notice EPISODES among ``rows``: a new owner item key or a new revision.

    KEYED PER OWNER ITEM, ``(device, session, item key)`` -> revision (review
    round 1, M2). A row now carries a bounded LIST of the owner's newest unread
    items, and each is its own episode: keying per session made two notices
    inside one listing TTL replace each other, so a ``high`` "Tests failed"
    followed by a ``normal`` "Deploy done" lost the high one. The silence rule
    is the one ``_carry_silent`` applies (it reads ``key[0]``, the
    device, which this key keeps first). A notice that leaves the map is NOT
    settled by the caller: the owner's item going read there says nothing about
    whether the operator saw the forwarded row here, so the origin's row keeps
    its own read/dismiss marks.
    """
    current: dict[NoticeKey, int] = {}
    fresh: dict[NoticeKey, RemoteNotice] = {}
    for row in rows:
        device_id = str(row.owner_device or "")
        # OLDEST FIRST (review round 2, R2-m1): the wire list is newest first,
        # and the origin stamps ``updated_at`` in write order, so raising in
        # wire order put the newest notice BELOW the older one in the inbox.
        for claim in reversed(row.remote_notices or ()):
            if (
                not claim
                or not claim[0]
                or is_team_not_attached_key(claim[0])
                or not isinstance(claim[3], str)
            ):
                continue
            key = (device_id, row.id, claim[0])
            current[key] = int(claim[1])
            fresh[key] = RemoteNotice(
                session_id=row.id,
                device_id=device_id,
                device_name=str(row.owner_device_name or ""),
                key=claim[0],
                revision=int(claim[1]),
                priority=claim[2] or "normal",
                title=claim[3],
                name=_chosen_name(row),
                # A 4-tuple (a parse older than ``at``) has no time: 0.
                at_ms=int(claim[4]) if len(claim) > 4 else 0,
                started_by_agent_on=str(getattr(row, "remote_started_by_agent_on", "") or ""),
            )
    state: dict[NoticeKey, int] = dict(current)
    _carry_silent(previous, state, unanswered)
    edges = tuple(fresh[key] for key, value in current.items() if previous.get(key) != value)
    return edges, state


def _attested_notices(
    peer_row: Any,
    owner_device: str = "",
    bound_nodes: frozenset[str] = frozenset(),
) -> tuple[NoticeClaim, ...] | None:
    """The row's forwarded notices, minus ``notify`` items it may not raise here.

    THE ORIGIN RE-APPLIES THE OWNER'S DEFAULT-DENY (operator rule, 2026-11-14:
    only a deliberate ``notify`` or an ask reaches the dashboard; agent/worker
    session progress must not). The owner filters in
    ``remote_attention.stamp_rows_for_viewer``, but the owner is another device
    and may run a build older than that filter — which is exactly how five
    agent-lane workers on lop-remote-node-2 reached this inbox after v0.103.0.
    Applying the same predicate to the row's own ``origin`` here makes the rule
    hold as soon as THIS device updates. Open asks (``remote-ask:``) always
    pass: a question still waiting on the operator is never withheld.

    A SESSION STARTED ON ITS OWNER (no foreign ``origin.source_device``) reaches
    this device only over the operator binding (``network.operator_binding``):
    no owner build before the binding put notices on such a row, so the legacy
    flood this filter guards against cannot arrive on one. Its ``notify`` items
    pass — only from an owner this device presented its proof to
    (``bound_nodes``: ``operator_binding.bound_devices``, the active nodes this
    Mac onboarded or holds a signed credential card for, so a co-member it
    never bound cannot raise one) and unless
    the row itself says an agent started it. The owner already
    applied ``remote_attention.is_non_agent_session`` (manager rule,
    2026-11-15: ``notify`` from operator- or node-started NON-AGENT sessions
    reaches the operator's device; agent-started stays on the node).
    """
    notices = getattr(peer_row, "notices", None)
    if not notices:
        return notices
    from local_operator.notifications.remote_attention import (
        ASK_NOTICE_PREFIX,
        origin_is_operator_started,
    )

    origin = getattr(peer_row, "origin", None)
    ordinary = origin_is_operator_started(origin) or (
        owner_device in bound_nodes and _started_on_owner(origin, owner_device)
    )
    return tuple(
        claim
        for claim in notices
        if claim and (ordinary or str(claim[0]).startswith(ASK_NOTICE_PREFIX))
    )


def _bound_nodes(root: Path) -> frozenset[str]:
    """Mesh ids this device binds (its operator-binding presentees). Never raises.

    ``bound_devices``, not ``onboarded_devices`` (PR #4030 QA R3, Q4): a node
    bound by a credential card has no onboarding record, and must not be told
    "forwarded" by its binding while this listing drops its notify.
    """
    try:
        from local_operator.network.operator_binding import bound_devices

        return bound_devices(root)
    except Exception:  # noqa: BLE001 — no binding, no started-on-owner notices
        return frozenset()


def _agent_starter_label(origin: Any, names: Mapping[str, str]) -> str:
    """The name of the device whose AGENT started a row's session, or ``""``.

    WHY: a forwarded ask from an agent-started session (the agent-child leg of
    ``remote_attention.signed_card_target``) otherwise reads exactly like one
    from a session the operator opened. Derived HERE, on the receiving device,
    from what it already holds rather than from a new wire field: the owner's
    stamp ``origin`` (``kind`` and ``source_device``, which the owner wrote from
    the creating link's authenticated device id, ``relay`` peer create) and THIS
    device's own names for device ids (``names``: its identity plus the peers
    answer). A peer create carries no starter session id or agent name
    (``source_session_id: ""``), so the device is the most specific honest
    answer, and no peer-supplied free text is ever shown. Display-only: routing
    reads ``origin`` through ``remote_attention.notice_origin``, never this.

    ``""`` — the caller keeps the plain body — when the origin is not a mapping,
    is not ``kind: agent``, names no source device, or names one this device
    cannot put a name to (an id is not a label a reader can use).
    """
    from local_operator.notifications.remote_attention import notice_origin

    source, agent_child = notice_origin(origin)
    if not agent_child or not source:
        return ""
    return str(names.get(source) or "")


def _device_names(root: Path | None, peers: Mapping[str, Any]) -> dict[str, str]:
    """Device id -> human name, from THIS device's identity and peers answer.

    This device's own identity is included because the usual starter of an
    agent-child session is an agent running HERE (the operator's Mac), and a
    device does not list itself among its peers. Guarded on ``root`` for the
    same reason as ``_network_names``: a root-less call is a test's injected
    catalogue and must not read the developer's real identity. Never raises.
    """
    names = {device_id: str(getattr(facts, "name", "") or "") for device_id, facts in peers.items()}
    if root is None:
        return names
    try:
        from local_operator.network import identity

        mine = identity.load(root)
    except Exception:  # noqa: BLE001 — no identity, no self label
        return names
    if mine is not None and mine.device_id and mine.name:
        names[mine.device_id] = mine.name
    return names


def _started_on_owner(origin: Any, owner_device: str) -> bool:
    """A row the owner itself started, and nothing on it says an AGENT did.

    ``origin`` empty (no stamp) or naming the owner as its source; an agent
    kind or a ``started_by: agent`` attestation denies (default-deny, #4001).
    """
    from local_operator.notifications.remote_attention import (
        AGENT_ORIGIN_KIND,
        STARTED_BY_FIELD,
    )

    if not origin:
        return True
    if not isinstance(origin, dict):
        return False
    if str(origin.get("kind") or "") == AGENT_ORIGIN_KIND:
        return False
    if str(origin.get(STARTED_BY_FIELD) or "") == AGENT_ORIGIN_KIND:
        return False
    source = str(origin.get("source_device") or "")
    return not source or (bool(owner_device) and source == owner_device)


def _chosen_name(row: SessionRow) -> str:
    """The conversation's name, or ``""`` for the placeholder a peer never chose.

    ``_read`` paints a nameless peer row ``Untitled conversation``; a forwarded
    row's title must fall back to the house title instead of a placeholder
    pretending to be a name.
    """
    name = str(row.name or "")
    return "" if name == UNTITLED_CONVERSATION else name


def _carry_unconfirmed(
    previous: ListingSnapshot | None,
    unanswered: tuple[UnansweredPeer, ...],
    *,
    has_reply: bool,
) -> dict[str, frozenset[str]]:
    """Keep positive observations a new catalogue did not settle."""
    if previous is None or (has_reply and not unanswered):
        return {}
    # In a genuine reply only a currently visible but unanswered peer can
    # leave its old observation unsettled. An absent row from an answering
    # peer is absence *in this visible catalogue*, not proof of disk deletion.
    # Without the relay's reply, even the current set of visible peers is unknown.
    silent = {peer.device_id for peer in unanswered}
    pending = {
        sid: set(devices & silent if has_reply else devices)
        for sid, devices in previous.unconfirmed.items()
    }
    for row in previous.rows:
        if row.is_remote and row.owner_device and (not has_reply or row.owner_device in silent):
            pending.setdefault(row.id, set()).add(row.owner_device)
    return {sid: frozenset(devices) for sid, devices in pending.items() if devices}


def _read_all(
    root: Path | None, catalog: object | None, moment: float, key: str
) -> ListingSnapshot:
    """Publish one relay answer and its routing observations together."""
    # Sequence at the start, not the finish: two calls can share a clock tick.
    with _CACHE_LOCK:
        order = next(_READ_ORDER)
    # The read start is conservative for ``listing_read_at_ms``.
    read_at_ms = _wall_ms()
    rows, unanswered, replied = _read(root, catalog)
    answered = replied or frozenset()
    # Only _read's real relay reply can project a typed claim. Include all
    # holders from that same reply, not just those carrying the typed slot.
    typed_rows = (
        [row for row in rows if row.remote_team_restore is not None] if catalog is None else []
    )
    owners: dict[str, set[str]] = {row.id: set() for row in typed_rows}
    if owners:
        for row in rows:
            if row.id in owners:
                owners[row.id].add(row.owner_device)
    claims = tuple(
        (row.id, typed)
        for row in typed_rows
        if row.reachable
        and len(owners[row.id]) == 1
        and (typed := row.remote_team_restore) is not None
        and typed.source.device_id == row.owner_device
    )
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached is not None and cached.read_order > order:
            # The initiating Open must not route from a superseded reply either.
            return cached
        snapshot = ListingSnapshot(
            moment,
            rows,
            unanswered,
            read_at_ms,
            _carry_unconfirmed(cached, unanswered, has_reply=replied is not None),
            order,
            # An injected catalogue can also provide rows/silence, without
            # the real relay's visibility witness used to clear old vetoes.
            has_catalogue=replied is not None or bool(rows or unanswered),
        )
        _CACHE[key] = snapshot
        previous = _TYPED_PULLS.get(key)
        # Reachability failure cannot clear an explicit VIEW refusal. A
        # later genuine answer from that issuer can supersede it as before.
        refused = (
            {pair for pair in previous.refused_views if pair[1] not in answered}
            if previous is not None
            else set()
        )
        if answered or refused:
            _TYPED_PULLS[key] = TeamRestorePull(rows, claims, answered, refused_views=refused)
        else:
            _TYPED_PULLS.pop(key, None)
        return snapshot


def _team_attached(peer_row: object) -> bool | None:
    """The owner's ``team_attached`` claim beside a named team, else ``None``.

    ``PeerRow.from_json`` already admits only a bool beside a team; this re-checks
    because the catalogue seam takes any row object, and a claim with no team to
    be about is no claim (the desktop's ``binding`` would otherwise say a team
    that is ``null`` is attached).
    """
    value = getattr(peer_row, "team_attached", None)
    if not isinstance(value, bool) or not str(getattr(peer_row, "team", "") or ""):
        return None
    return value


def _last_user_epoch(peer_row: object) -> float | None:
    """The peer's ``last_user_at`` claim, or ``None`` — NO claim — for anything else.

    NUMBER-OR-ABSENT is the sidebar lane's contract for this key, and this reads
    it the same way the desktop's carry half does (``desktop_mesh.py``, through
    ``peer_number``): a positive finite number rides; a bool (``isinstance(True,
    int)`` is True — the ``float(True)``-into-1970 hazard this field's siblings
    were cleaned of), a string, a negative, a non-finite value or a claimed zero
    is no claim, landing exactly where a missing key lands. The parse
    (``PeerRow.from_json``) is the FIRST refusal; this is the belt for the
    shapes no parse produced — a raw row-object from another catalogue
    implementation, or a test double.
    """
    value = getattr(peer_row, "last_user_at", None)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        return None
    return number


def _started_epoch(peer_row: object) -> float:
    """The peer's ``started`` claim as an epoch — or ``0.0``, NO claim, for anything else.

    ONE READING FOR BOTH consumers in ``_read`` (the row's ``mtime`` and its
    ``created_at``), because the two must not disagree about when the peer says
    the row began.

    WHY A BOOL IS REFUSED RATHER THAN COERCED (operator report).
    The live half of a federated listing published ``SessionRecord.started`` —
    the "has run a real turn" BOOL — under this key, and ``float(True)`` is
    ``1.0``: an epoch second into 1970, rendered by the desktop sidebar as
    "56y" and filed under "Older". ``bool`` is excluded explicitly because
    ``isinstance(True, int)`` is True: a claim that is not a number is NO
    claim, and it lands where a missing key lands — ``0.0``, "an unknown start
    sorts last" — never minted into an epoch. The type check is also what
    keeps this reader's "nothing here raises" contract for a string claim: a
    bare ``float()`` here raised for a non-numeric claim and silently minted
    an epoch for a numeric-looking one.

    THE PARSE IS THE FIRST REFUSAL NOW (``PeerRow.from_json`` reads an
    unreadable claim as the no-claim ``0.0``); this is the belt for the shapes
    no parse produced — a raw row-object from another catalogue implementation,
    or a test double (QA round 1 on #2044: doubles were all this guard saw).
    """
    value = getattr(peer_row, "started", 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value or 0.0)


def _open_catalog(root: Path | None, catalog: object | None) -> object | None:
    """The relay catalogue to read, or ``None`` when there is none to ask.

    Shared by :func:`_read` and :func:`peer_pid_rows` so both keep the SAME
    zero-peer gate: a device with no relay record issues no call at all.
    """
    if catalog is not None:
        return catalog
    try:
        from local_operator.network import store
    except Exception:  # pragma: no cover - the mesh package is always importable
        return None
    try:
        if store.find_own_relay(root) is None:
            # NO RELAY, NO WORK: the zero-peer property, measured as "did
            # this process issue a call" rather than asserted in a comment.
            return None
    except Exception:  # noqa: BLE001 - an unreadable store is no projection
        return None
    try:
        from local_operator.network.projection import RelayPeerCatalog

        return RelayPeerCatalog(root)
    except Exception:  # noqa: BLE001
        return None


class PeerPidRow(NamedTuple):
    """One remote session row whose owner reports ``pid``, with its liveness.

    ``owner_device``/``owner_device_name`` deliberately mirror
    :class:`~local_operator.resume.SessionRow`'s spelling: the send tool's
    session-id route (``_execute_send_routed``) reads exactly those two
    attributes off a holder, so a live match can ride that route unchanged.
    """

    session_id: str
    owner_device: str
    owner_device_name: str
    #: True only when the owner answered THIS read and its row is a running
    #: session (``busy``/``idle``/``attached``) — see :func:`peer_pid_rows`.
    live: bool
    #: Why a non-live row is not live, in words; ``""`` for a live row.
    not_live_reason: str = ""


#: The liveness tokens a pid match may be ROUTED to. ``wedged`` is excluded on
#: purpose: it means the owner has a record whose heartbeat stopped, and a pid
#: is a guess-prone address (pids recycle) — a guessed address must not land on
#: a session nobody is answering for. ``""`` (stored/stale/cold) has no process
#: behind it at all, so the pid it carried names nothing any more.
_ROUTABLE_STATES = frozenset({"busy", "idle", "attached"})


def peer_pid_rows(
    pid: int, root: Path | None = None, *, catalog: object | None = None
) -> list[PeerPidRow]:
    """Every remote row whose owner reports ``pid``, from ONE FRESH read.

    WHY A PID NEEDS THIS. A pid is device-local: ``send(pid=N)`` scans only this
    device's registry, yet ``sessions`` lists remote rows WITH their owner's pid,
    which invites exactly that call. This answers "which remote session, if any,
    does that pid name" so the caller can route by session id or refuse with the
    candidates.

    WHY FRESH, NEVER THE ROW CACHE. The cached listing (``_CACHE``, reused for
    ``LISTING_TTL_S``) carries no pid, and even if it did a cached pid may have
    been recycled since it was read. This is the same forced read
    (``ttl_s=0``) the session-id miss already pays: the relay asks each peer
    live (``RelayServer``'s listing), so only the owner's CURRENT answer can
    match — a row whose owner no longer reports ``pid`` simply is not here, and
    an entry older than the catalogue's own freshness bound never reaches the
    decision. Liveness is then the facts that read already carries, never a new
    timeout: the owner's peer block must be ``reachable`` and the row's state
    (read through :func:`_live_state`, the listing's own reading) must be a
    running token in ``_ROUTABLE_STATES``.

    Every failure is an empty answer (this module's rule), and a device with no
    relay issues no call (:func:`_open_catalog`).
    """
    if pid <= 0:
        return []
    catalog = _open_catalog(root, catalog)
    if catalog is None:
        return []
    try:
        peers = {peer.device_id: peer for peer in catalog.peers()}  # type: ignore[attr-defined]
        raw = catalog.rows()  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - a refused or timed-out relay is no rows
        return []
    matches: list[PeerPidRow] = []
    seen: set[tuple[str, str]] = set()
    for peer_row in raw:
        try:
            row_pid = int(getattr(peer_row, "pid", 0) or 0)
        except (TypeError, ValueError):
            continue
        session_id = str(getattr(peer_row, "session_id", "") or "")
        device_id = str(getattr(peer_row, "device_id", "") or "")
        if row_pid != pid or not session_id or not device_id:
            continue
        if (device_id, session_id) in seen:
            continue
        seen.add((device_id, session_id))
        facts = peers.get(device_id)
        name = str(getattr(facts, "name", "") or getattr(peer_row, "device_name", "") or "")
        state = _live_state(peer_row)
        if facts is None or not getattr(facts, "reachable", False):
            reason = "its device did not answer this read"
        elif state not in _ROUTABLE_STATES:
            reason = f"it is {state or 'not running'} there"
        else:
            reason = ""
        matches.append(
            PeerPidRow(
                session_id=session_id,
                owner_device=device_id,
                owner_device_name=name or device_id,
                live=not reason,
                not_live_reason=reason,
            )
        )
    return matches


def _read(
    root: Path | None, catalog: object | None
) -> tuple[tuple[SessionRow, ...], tuple[UnansweredPeer, ...], frozenset[str] | None]:
    """Rows, silence, and genuine replies (``None`` without a relay answer)."""
    opened = _open_catalog(root, catalog)
    if opened is None:
        return (), (), None
    from local_operator.network.projection import RelayPeerCatalog

    snapshot = (
        getattr(opened, "read_snapshot", None)
        if catalog is None and type(opened) is RelayPeerCatalog
        else None
    )
    try:
        if snapshot is not None:
            reply = snapshot()
            if reply is None:
                return (), (), None
            facts, raw = reply
        else:
            facts = opened.peers()  # type: ignore[attr-defined]
            raw = opened.rows()  # type: ignore[attr-defined]
        peers = {peer.device_id: peer for peer in facts}
    except Exception:  # noqa: BLE001 - a refused or timed-out relay is no rows
        return (), (), None
    if not peers:
        return (), (), frozenset() if snapshot is not None else None
    # The membership names for the tooltip's device-AND-network clause, read
    # ONCE per listing (this whole read is TTL-cached above). Guarded on
    # ``root`` because a root-less call is a test's injected-catalogue call and
    # must not wander into the developer's real store; production always names
    # its root.
    network_names = _network_names(root) if root is not None else {}
    bound_nodes = _bound_nodes(root) if root is not None else frozenset()
    device_names = _device_names(root, peers)
    rows: list[SessionRow] = []
    # Key by (owner_device, session_id), not id alone: a cross-device collision
    # is a routing ambiguity the reader must see, not silently collapse. Within
    # that key the first non-stored row wins, then a stored fallback if necessary.
    seen: set[tuple[str, str]] = set()
    # The relay can answer with a stored fallback before a live row for the
    # same device/id (for example through two shared network memberships). The
    # previous first-wins pass kept that fallback and painted an executing
    # session idle. Prefer any non-stored measurement first; stable sorting
    # retains first-wins for otherwise equivalent membership duplicates. The
    # device remains in the key so two devices claiming one id stay visible.
    for peer_row in sorted(raw, key=lambda row: getattr(row, "state", "") == "stored"):
        session_id = str(getattr(peer_row, "session_id", "") or "")
        device_id = str(getattr(peer_row, "device_id", "") or "")
        if not session_id or (device_id, session_id) in seen:
            continue
        facts = peers.get(device_id)
        if facts is None:
            # A row from a device the peers answer did not include: the two
            # halves of one projection disagree, so this device cannot say where
            # the session lives and must not guess a heading for it.
            continue
        seen.add((device_id, session_id))
        rows.append(
            SessionRow(
                session_id,
                _started_epoch(peer_row),
                # ONE NAME FOR ONE CONDITION, shared with the local half
                # (design round 2, D14). This fell back to the session's own
                # 12-hex id while a nameless row THIS device holds paints
                # ``Untitled conversation`` (``session/catalog.py``), so one
                # missing name read two ways on the same screen — and the id
                # was on the row a reader can least resolve by looking around
                # them.
                str(getattr(peer_row, "conversation_name", "") or UNTITLED_CONVERSATION),
                live_state=_live_state(peer_row),
                waiting_on=getattr(peer_row, "waiting_on", 0),
                jobs_running=getattr(peer_row, "jobs_running", None),
                subagents_running=getattr(peer_row, "subagents_running", None),
                subagents_queued=getattr(peer_row, "subagents_queued", None),
                pending=getattr(peer_row, "pending", None),
                kind=str(getattr(peer_row, "kind", "") or ""),
                locality="remote",
                owner_device=facts.device_id,
                owner_device_name=facts.name,
                owner_network_name=network_names.get((facts.device_id, facts.network_id), ""),
                reachable=bool(facts.reachable),
                unreachable_reason=str(facts.reason or ""),
                # THE START IT CLAIMS IS ALSO ITS ORDERING BIRTH (operator
                # convergence, 2026-10-05). The federated row carries no
                # conversation birth, and ranking every remote row at
                # ``created_at=0`` parked each one at the BOTTOM of its bin —
                # a soft form of the per-device segregation the merged bins
                # exist to remove. ``started`` is the only per-row time the
                # wire has, it is already this row's ``mtime`` (its age
                # column), and an unknown start — missing, or a claim that is
                # not a number (``_started_epoch``) — sorts last, the honest
                # direction. See ``resume.SessionRow.created_at``.
                created_at=_started_epoch(peer_row),
                # THE ORDERING CLOCK THE RUNNING SECTION ACTUALLY READS, carried
                # when the peer claimed one (number-or-absent, the sidebar
                # lane's contract; ``_last_user_epoch`` says why zero and bools
                # are refused). The origin computes it with the same reader the
                # local half uses (``session/last_user.py``), so a running
                # remote row and a running local row order by one clock.
                last_user_at=_last_user_epoch(peer_row),
                # The OWNER's attachment, carried so the desktop row can draw the
                # same team badge a local row draws. ``getattr`` with a default for
                # the same reason as the readers above: a catalogue double or an
                # older implementation may not carry the field, and that is no
                # claim rather than an error.
                team=str(getattr(peer_row, "team", "") or ""),
                agent=str(getattr(peer_row, "agent", "") or ""),
                # Whether that team is IN FORCE on the owner. Only a real bool is
                # a claim (``PeerRow`` already refused anything else); a double or
                # an older parse without the attribute is ``None``, no claim.
                team_attached=_team_attached(peer_row),
                # The origin-only facts (``notifications/remote_attention``); a
                # catalogue double or an older parse has neither attribute, which
                # is no claim.
                remote_attention=getattr(peer_row, "attention", None),
                remote_reply=getattr(peer_row, "reply_attention", None),
                remote_notices=_attested_notices(peer_row, facts.device_id, bound_nodes),
                remote_team_restore=(
                    getattr(peer_row, "team_restore", None) if snapshot is not None else None
                ),
                remote_attention_unknown=bool(getattr(peer_row, "attention_unknown", False)),
                pending_queued=bool(getattr(peer_row, "pending_queued", False)),
                remote_asks_unknown=bool(getattr(peer_row, "asks_unknown", False)),
                remote_started_by_agent_on=_agent_starter_label(
                    getattr(peer_row, "origin", None), device_names
                ),
            )
        )
    # THE PEERS THAT DID NOT ANSWER, and the exclusion is by DEVICE rather than
    # by row: a peer the relay marked unreachable contributes no rows, so the two
    # sets are disjoint by construction — but a device that both answered an
    # earlier read and failed this one would otherwise be reported twice, once as
    # a section with rows and once as a silent heading. `answered` is what makes
    # that impossible without asking the relay twice.
    answered = {row.owner_device for row in rows}
    unanswered = tuple(
        UnansweredPeer(device_id=device_id, name=str(facts.name or ""), reason=str(facts.reason))
        for device_id, facts in peers.items()
        if not facts.reachable and device_id not in answered
    )
    replied = frozenset(device_id for device_id, facts in peers.items() if facts.reachable)
    return tuple(rows), unanswered, replied if snapshot is not None else None


def _network_names(root: Path) -> dict[tuple[str, str], str]:
    """``(device_id, network_id)`` → the membership's network NAME.

    WHY THE READER RESOLVES IT. The federated row carries the network's ID
    only, and a 32-hex id is not a name a person reads — the tooltip's location
    clause reads "the device AND the network" (operator convergence,
    2026-10-05), so a name has to come from somewhere. This device's own
    membership records are the only store that can answer, and they are read
    through ``known_peers`` (``network/peers.py``), the module that already
    resolves "a peer device as a person sees it" for ``/new remote``'s
    autofill, rather than by re-deriving the record layout here. A device in
    two networks yields one entry per membership, which is why the key carries
    the network as well as the device.

    THE FAILURE IS AN EMPTY ANSWER, as everywhere in this module: an unreadable
    store contributes no names (the clause is then omitted), never a broken
    listing.
    """
    try:
        from local_operator.network.peers import known_peers

        return {
            (peer.device_id, peer.network_id): peer.network_name
            for peer in known_peers(root)
            if peer.network_name
        }
    except Exception:  # noqa: BLE001 — a listing never raises for a name it lacks
        return {}


def _live_state(peer_row: object) -> str:
    """The peer's own state token, in THIS list's vocabulary.

    ``SessionRow.live_state`` is the token ``row_state_mark`` ranks: ``busy``,
    ``idle``, ``attached``, ``wedged`` or ``""``. The federated row's ``state`` is
    the peer's own word for the same thing (``to_row_json``), so it is passed
    through when it is one of the four. Two of the peer's other words are decided
    here instead:

    * ``stored`` — the relay's word for a session that exists on the peer with NO
      runtime behind it (``RelayPeerCatalog._stored_rows``, which stamps each such
      row ``detached: True`` because nothing can be watching a session that is not
      running). That is the same condition the local half paints with an empty
      ``live_state`` — a cold row, no claim — so it must not reach the flag ladder
      below: that ladder answers for a RUNNING session, and letting a stored row
      into it made the peer group claim a live, watched session that does not
      exist.
    * anything else — derived from the two booleans the transport does define,
      through the SAME reading the local half uses
      (``session.catalog.live_state_from_flags``), so the two halves of one list
      cannot answer "is this running, and is anyone watching it" differently. In
      particular ``detached`` means NOBODY IS WATCHING: a live but unwatched peer
      session is ``idle``, never ``attached``.
    """
    state = str(getattr(peer_row, "state", "") or "")
    # Mixed-version relays can forward the first reaping scan's dead record.
    # A gone pid is cold, never the wedged diagnostic that says process alive.
    if state == "stale":
        return ""
    if state in ("busy", "idle", "attached", "wedged"):
        return state
    if state == "stored":
        return ""
    return live_state_from_flags(peer_row)
