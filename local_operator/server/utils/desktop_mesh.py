"""The desktop's mesh reads, over THIS device's own relay (``features.peers``).

WHY A MODULE RATHER THAN CODE IN THE ROUTES. Three routes answer from the same two
relay reads (the peer table and the federated session rows), and a fourth joins
them per network. Written in the routes, each would open its own control connection
and its own copy of the collapse/gloss rules; here there is one seam that speaks to
the relay on the desktop's behalf, and the routes are HTTP plus a refusal mapping.

THE AUTHORISATION RULE, stated once because all three mutating routes share it.
Every peer is reached THROUGH this device's relay: this process never dials a peer,
never learns an endpoint from a renderer and holds no mesh key of its own
(``mesh-ui.md`` §2.2). The control socket is loopback-only and key-authenticated
with the 0600 record, so asking it is the operator's own act — the desktop token
gate is the outermost boundary and the relay's authoriser is the inner one. That is
deliberate rather than incidental: a renderer must not be able to do anything from
HTTP that the operator could not do from their own shell, and it must not be able to
do less in a way that invents a second policy. So these calls are the SAME ops the
CLI's verbs run (``net_invite``/``net_member_rm``/``session_move``), with the same
defaults, and every decision — who may be admitted, whether a member may be revoked,
whether a move is allowed — stays in the relay, together with the sentence a
refusal carries.

WHAT A PEER ROW MAY EXPOSE. A device id, a human name the peer chose, the transport's
reachability verdict and its glossed reason, a last-seen stamp, and a session COUNT.
Nothing a peer did not publish: no addresses beyond the member row the operator's own
network record already holds, no credentials, no transcript content. The count is
taken from the same cached projection the sidebar groups on, so a heading and this
catalogue cannot disagree on one screen.

ZERO-PEER COST IS ENFORCED, NOT ASSUMED. Every entry point here checks
:func:`has_any_network` FIRST, which is a read-only ``is_dir`` that never creates
``<config>/network``: a machine in no network answers an empty list having opened no
socket and written no file, which is what keeps every existing install byte-identical
and is the property ``session/peer_rows.py`` states for itself.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Literal

from local_operator.network.types import (
    MeshRefusal,
    peer_number,
    unattended_fallback_notice,
)

# GLOSSING IS CALLED DIRECTLY, NOT THROUGH A HELPER, and that is a guard's requirement
# rather than a style choice: ``tests/unit/network/test_reason_surfaces.py`` counts a
# ``reason`` read as glossed only when it is an argument of one of the project's three
# gloss functions. A local wrapper is invisible to that walk, so a read routed through
# one reads as an UNGLOSSED leak even while it glosses — which would force a declaration
# admitting the very thing this module must not do.
from local_operator.resume import peer_reason_words

logger = logging.getLogger(__name__)

#: ALWAYS ``None``, and this is a measurement rather than a placeholder.
#:
#: The contract declares ``rtt_ms: number | null`` and the renderer draws ``—`` for
#: null. The transport DOES measure a connect latency, but only inside a probe or a
#: ``doctor`` handshake (``relay.probe_candidates``/``_handshake``'s ``latency_ms``)
#: and it is printed, never persisted: neither ``peer_status`` nor ``network_detail``
#: carries it, and nothing on a link records a round trip. The only way to publish a
#: number here would be for THIS route to dial every peer on every poll — the
#: renderer polls at ``PEER_POLL_MS`` (30 s), so that would be a probe per row every
#: 30 s per client, to fill one hover-card field. That is a worse answer than an
#: absent one, and inventing a plausible figure is worse still. So the field is
#: published, honest, and null until the transport records a real one (the follow-up
#: is a ``latency_ms`` on the member/peer row, which is P0's file).
RTT_MS: float | None = None

#: The phase → progress table the transfer receipt publishes. A STEP count, not a
#: measure: the renderer draws a progress bar and there is no byte fraction to
#: report, so each phase answers "how far along the monotone list am I".
_PHASE_PROGRESS: dict[str, float] = {
    "prepared": 0.25,
    "handing_off": 0.5,
    "committed": 0.75,
    "done": 1.0,
}

#: How long the fast mesh verbs (mint an invite, revoke a member) may take. The
#: relay's own ops write one record under its lock and queue frames, so this is
#: generous rather than tight; a listing read uses the relay's listing budget
#: instead, because it dials every member.
_VERB_TIMEOUT_S = 20.0


def has_any_network(root: Path | None = None) -> bool:
    """Whether this device is in any network AT ALL, without creating anything.

    ``store.networks_dir`` mkdirs, which is right for a writer and wrong for a
    reader: a desktop route must not be the reason ``~/.local-operator/network``
    appears on a machine that has never joined one.
    """
    from local_operator.paths import config_dir

    return ((Path(root) if root is not None else config_dir()) / "network" / "networks").is_dir()


def _relay_record(root: Path | None) -> Any:
    """This install's live relay record, or ``None`` — and NOTHING is created here.

    ``find_own_relay`` scans ``run/peers``, which used to mkdir it: this call made
    ``GET /v1/desktop/networks`` create ``run/`` and ``run/peers/`` on a machine
    that had never run a relay (review round 1, R1-1). The fix is at the SOURCE —
    ``registry.scan`` resolves without creating and answers ``[]`` for an absent
    directory — so this reader inherits the property rather than guarding for it,
    which is the difference between this call site and the two in
    ``desktop_feed`` that had to compensate by hand.
    """
    from local_operator.network import store

    return store.find_own_relay(root)


def relay_unavailable() -> MeshRefusal:
    """The family's own "no relay answered" refusal, sentence included.

    Reusing ``network.cli``'s message rather than composing one here is the point:
    it distinguishes "the relay is not running" from "it is running and has stopped
    reporting" by reading the record, and a second copy would be free to drift from
    what the CLI's verbs say about the same machine.
    """
    from local_operator.network.cli import _relay_unavailable_message

    return MeshRefusal("relay_unavailable", _relay_unavailable_message())


def _call(root: Path | None, op: str, *, timeout: float, **fields: Any) -> dict[str, Any]:
    """One control op on this device's relay, or a refusal naming the remedy.

    The relay's refusal crosses with its OWN code and sentence: the peer (or the
    relay) is the only party that can see which guard fired, and re-deriving a
    sentence on this side is how two surfaces come to disagree about the remedy.
    """
    from local_operator.network import relay as relay_mod

    record = _relay_record(root)
    if record is None:
        raise relay_unavailable()
    reply = relay_mod.control_request(record, op, timeout=timeout, **fields)
    if reply is None:
        raise relay_unavailable()
    if reply.get("op") == "error":
        raise MeshRefusal(
            str(reply.get("code") or "relay_refused"),
            str(reply.get("message") or "this device's relay refused that"),
        )
    detail = reply.get("detail")
    return detail if isinstance(detail, dict) else {"value": detail}


def _listing_call(root: Path | None, op: str, **fields: Any) -> dict[str, Any]:
    """A read that fans out to peers, under the relay's own listing budget.

    THE CLIENT'S BOUND MUST OUTLAST THE RELAY'S (``relay.LISTING_PROBE_BUDGET_S``):
    a client that gave up first would report "no peers" about a mesh whose peer was
    simply slower than the default, which is the silent-empty answer one layer down.
    """
    from local_operator.network import relay as relay_mod

    return _call(root, op, timeout=relay_mod.LISTING_CLIENT_TIMEOUT_S, **fields)


def peer_catalogue(root: Path | None = None) -> dict[str, Any]:
    """``GET /v1/desktop/peers``: one row per OTHER device, deduped across networks.

    ONE ROW PER DEVICE (Addendum 2, A). ``relay.peer_status`` answers per network
    MEMBERSHIP — a device in two networks appears twice — and a renderer grouping on
    those rows draws two sections holding the same chats. Membership-per-network is
    the Networks tab's question (:func:`network_topology`), which keeps it per
    network on purpose; this catalogue is the flat one the sidebar needs.

    ``session_count`` COMES FROM THE SIDEBAR'S OWN SET. It is counted from
    ``session.peer_rows.peer_session_rows`` — the TTL-cached projection the chat list
    groups on — rather than from a second fan-out, so the peer heading and this row
    are one answer rather than two reads that can disagree about a mesh that is
    moving. That read is shared with an ``include_peers`` listing, so one poll costs
    one fan-out, not two.

    AND IT COUNTS SESSIONS (QA round 1, Q1): that projection returns one row per
    SESSION, so a device sharing two networks with this one counts its conversations
    once. Counting memberships instead — summing what the per-network tables say —
    reported 4 for a peer holding 2, for every reader of this field, while the sidebar
    (which counts its own grouped rows) said 2.
    """
    from local_operator.session import peer_rows

    if not has_any_network(root):
        return {"self_device_id": None, "peers": [], "degraded": []}

    table = _listing_call(root, "net_peer_ls")
    # COUNTED AS A SET OF IDS PER DEVICE, not as a tally of rows: the property this
    # field reports is "how many conversations does that device hold", and a tally
    # counts whatever the producer hands over. The producer de-duplicates by id for the
    # same reason (``session.peer_rows.peer_session_rows``), so this is the second half
    # of one rule rather than a second rule — QA round 1, Q1 measured 4 here for a
    # device holding 2 conversations it shared two networks with.
    #
    # Reuse any already-cached peer listing (fresh OR stale while
    # ``_DesktopPeerRowsRefresher`` refreshes off-path) instead of blocking
    # ``lop-io-mesh`` in a redundant 12 s ``net_catalog`` fan-out on
    # ``GET /v1/desktop/peers``. Cold/seeded-only caches still perform one read.
    held: dict[str, set[str]] = {}
    age = peer_rows.listing_age_s(root)
    listing_kwargs: dict[str, Any] = (
        {"cached_only": True} if age is not None and math.isfinite(age) else {}
    )
    for row in peer_rows.peer_session_rows(root, **listing_kwargs):
        device = str(getattr(row, "owner_device", "") or "")
        session_id = str(getattr(row, "id", "") or "")
        if device and session_id:
            held.setdefault(device, set()).add(session_id)
    counts = {device: len(ids) for device, ids in held.items()}

    collapsed: dict[str, dict[str, Any]] = {}
    for entry in table if isinstance(table, list) else table.get("value") or []:
        if not isinstance(entry, dict):
            continue
        device_id = str(entry.get("device_id") or "")
        if not device_id:
            continue
        reachable = bool(entry.get("reachable"))
        seen = _as_float(entry.get("last_seen_at"))
        current = collapsed.get(device_id)
        if current is None:
            # THE VERSION LINE IS FORWARDED VERBATIM, both keys present on every
            # row (the both-values rule `reachable` follows, §2.6): `net_peer_ls`
            # computed them from the link its own probe already made, and this
            # route only forwards what it read. An empty `{}`/`[]` is "not known"
            # — an older relay, or a peer that did not answer — and must survive
            # as that, never be filled in with a default here.
            build = entry.get("build")
            capabilities = entry.get("capabilities")
            collapsed[device_id] = {
                "device_id": device_id,
                "name": str(entry.get("name") or ""),
                # TRUE IF ANY SHARED NETWORK REACHED IT: the row answers "is this
                # device there", which is a fact about the device and not about the
                # network it happened to be listed under.
                "reachable": reachable,
                "unreachable_reason": (
                    "" if reachable else peer_reason_words(str(entry.get("reason") or ""))
                ),
                "last_seen_at": seen,
                "session_count": counts.get(device_id, 0) if reachable else None,
                "rtt_ms": RTT_MS,
                "build": dict(build) if isinstance(build, dict) else {},
                "capabilities": list(capabilities) if isinstance(capabilities, list) else [],
                # FORWARDED VERBATIM (``network.redial``): the relay's own verdict on
                # a lost link, so the sidebar says "Reconnecting…" inside the grace
                # window and "Link down" only once the relay escalated. Absent from an
                # older relay; ``_redial_block`` turns that into ``None``.
                "redial": _redial_block(entry.get("redial")),
            }
            continue
        if reachable and not current["reachable"]:
            current["reachable"] = True
            current["unreachable_reason"] = ""
            current["session_count"] = counts.get(device_id, 0)
            current["redial"] = _redial_block(entry.get("redial"))
        elif not reachable and not current["reachable"] and not current["unreachable_reason"]:
            # The FIRST non-empty reason wins: every entry for one device describes
            # the same condition, and a device unreachable in one network and never
            # attempted in another would otherwise report the weaker sentence.
            current["unreachable_reason"] = peer_reason_words(str(entry.get("reason") or ""))
        if not current["name"]:
            current["name"] = str(entry.get("name") or "")
        # Same rule for the version line: the first row that KNOWS wins, so a
        # device reachable in one network and dark in another still reports its
        # stamp rather than whichever membership happened to be collapsed first.
        if not current["build"] and isinstance(entry.get("build"), dict):
            current["build"] = dict(entry["build"])
        if not current["capabilities"] and isinstance(entry.get("capabilities"), list):
            current["capabilities"] = list(entry["capabilities"])
        if seen is not None and (current["last_seen_at"] is None or seen > current["last_seen_at"]):
            current["last_seen_at"] = seen

    self_device_id = ""
    for record in _networks(root):
        self_device_id = str(record.self_device_id or "")
        if self_device_id:
            break
    return {
        "peers": [collapsed[device] for device in sorted(collapsed)],
        "self_device_id": self_device_id or None,
        "degraded": [],
    }


#: The redial keys the renderer may read; anything else a relay adds stays in
#: ``lop network peers --json`` rather than widening this route's contract.
_REDIAL_KEYS = (
    "state",
    "attempts",
    "lost_at",
    "last_frame_at",
    "next_retry_at",
    "last_error",
    "grace_until",
)


def _redial_block(raw: Any) -> dict[str, Any] | None:
    """The relay's ``redial`` block, filtered to the published keys, or ``None``.

    ``None`` means "this relay does not report redial state" (an older build), which
    the renderer must read as "no claim" and keep its previous behaviour — never as
    ``connected``.
    """
    if not isinstance(raw, dict) or not isinstance(raw.get("state"), str):
        return None
    block = {key: raw[key] for key in _REDIAL_KEYS if key in raw}
    if isinstance(block.get("last_error"), str):
        # The relay's cause token (``timeout``, ``peer_closed_silently``,
        # ``connect_failed:TimeoutError``) in words, like ``unreachable_reason``.
        block["last_error"] = peer_reason_words(block["last_error"]) if block["last_error"] else ""
    return block


def _networks(root: Path | None) -> list[Any]:
    """This device's network records, or ``[]``. Read here so nothing else mkdirs."""
    if not has_any_network(root):
        return []
    from local_operator.network import store

    return store.list_networks(root)


def _as_float(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _superseded(entry: dict[str, Any], active_rows: list[dict[str, Any]]) -> bool:
    """Whether an INACTIVE member row is the old identity of an active member.

    The re-join signature, and only that: the row is not active, and some active
    member of the same network carries the same name (case-insensitive, trimmed)
    or shares a routable endpoint with it. Either is enough because a re-join
    keeps the machine's name and, on a fixed host, its advertised endpoints,
    while a rename alone leaves the endpoints. A row with neither in common is a
    plain revocation and is kept. This is a DISPLAY heuristic, not identity:
    nothing here grants, merges or burns anything, so a false match costs one
    revoked node on the Mesh tab, never a membership fact.
    """
    if entry.get("active"):
        return False
    name = str(entry.get("name") or "").strip().casefold()
    endpoints = _identifying_endpoints(entry)
    for row in active_rows:
        if row.get("device_id") == entry.get("device_id"):
            continue
        if name and str(row.get("name") or "").strip().casefold() == name:
            return True
        if endpoints & _identifying_endpoints(row):
            return True
    return False


def _identifying_endpoints(row: dict[str, Any]) -> set[str]:
    """A member's endpoints minus the loopback ones, which name no machine.

    Every device can advertise ``127.0.0.1:4097`` (the default port on a relay
    bound to loopback), so an overlap there says nothing about two rows being one
    machine and would hide an unrelated revocation.
    """
    kept: set[str] = set()
    for value in row.get("endpoints") or []:
        text = str(value or "")
        host = text.rsplit(":", 1)[0].strip("[]").lower()
        if text and host not in {"::1", "localhost"} and not host.startswith("127."):
            kept.add(text)
    return kept


def network_topology(root: Path | None = None) -> dict[str, Any]:
    """``GET /v1/desktop/networks``: per NETWORK members, never collapsed.

    A DEVICE IN TWO NETWORKS STAYS TWO MEMBERSHIPS (Addendum 2's reason for the
    per-network shape): the graph draws one node with two edges, and a flat
    per-device list cannot express the second edge at all.

    ``network_detail`` IS THE SOURCE for a running relay — it refreshes the member
    table by contacting peers first, so "how many members" is answered with its
    provenance rather than from a stale snapshot. It does NOT publish
    ``last_seen_at``, which the contract asks for, so that one field is read from
    the same record the relay just refreshed: the record is one file on this disk,
    and a member list built from two sources would be a second table.

    WITH NO RELAY the tab still answers, from this device's own record: the reach
    flags say ``reachable: false`` with the relay's absence named, because "I cannot
    ask anyone" is what a user opening the Networks tab on a stopped relay needs to
    read, and a 503 there would hide the networks they can see.
    """
    records = _networks(root)
    topology: list[dict[str, Any]] = []
    self_device_id = ""
    relay_up = _relay_record(root) is not None
    #: KEYED BY ``(network_id, device_id)``, NOT BY DEVICE. The peer table is one
    #: entry per MEMBERSHIP, and collapsing it here would make a device reachable in
    #: one network and unreachable in another report the same verdict on both edges —
    #: the per-network collapse this route exists NOT to do. (The peer CATALOGUE
    #: collapses them on purpose; the two reads answer different questions.)
    peer_table: dict[tuple[str, str], dict[str, Any]] = {}
    if relay_up:
        try:
            raw = _listing_call(root, "net_peer_ls")
            for entry in raw if isinstance(raw, list) else raw.get("value") or []:
                if isinstance(entry, dict) and entry.get("device_id"):
                    peer_table[(str(entry.get("network_id") or ""), str(entry["device_id"]))] = (
                        entry
                    )
        except MeshRefusal:
            # A refused peer table costs the reach columns, not the tab: the member
            # lists below still come from each record, and every member then reads
            # reachable: false with the reason named.
            relay_up = False

    for record in records:
        detail: dict[str, Any] = {}
        if relay_up:
            try:
                detail = _call(root, "net_show", timeout=_VERB_TIMEOUT_S, network=record.network_id)
            except MeshRefusal:
                detail = {}
        if not detail:
            # The local half: same shape, this device's own table, no live probe.
            detail = {
                "network_id": record.network_id,
                "name": record.name,
                "epoch": record.epoch,
                "trust": record.trust,
                "members_detail": [
                    {
                        "device_id": member.device_id,
                        "name": member.name,
                        "role": member.role,
                        "capabilities": list(member.capabilities),
                        "active": member.active,
                        "suspect": member.suspect,
                        "endpoints": list(member.endpoints),
                    }
                    for member in record.members
                ],
            }
        if not self_device_id:
            self_device_id = str(record.self_device_id or detail.get("self_device_id") or "")
        members: list[dict[str, Any]] = []
        active_rows = [
            entry
            for entry in detail.get("members_detail") or []
            if isinstance(entry, dict) and entry.get("active")
        ]
        for entry in detail.get("members_detail") or []:
            if not isinstance(entry, dict):
                continue
            device_id = str(entry.get("device_id") or "")
            is_self = bool(device_id) and device_id == str(record.self_device_id)
            # A SUPERSEDED TOMBSTONE IS NOT A SECOND DEVICE. A machine that re-joined
            # after its old identity was removed has the SAME name and endpoints under
            # a new id, and the removed row stays in the record (``MemberRecord``
            # keeps it so the burn is auditable). Passed through, the new-chat picker
            # drew it as a second ``cloud-node-1`` reading "unreachable" and headed
            # the section "2 devices" for one peer (measured on damian-mesh,
            # 2026-10-21). So an inactive row is dropped when an ACTIVE member of the
            # same network is evidently the same machine (:func:`_superseded`).
            #
            # A PLAIN REVOCATION STAYS, marked ``active: false``: the Mesh tab draws
            # it on purpose (a dashed edge, "· N revoked", the revoked label), and
            # dropping every tombstone erased that state (review round 1, R1/Q1).
            # Selectable surfaces (the new-chat picker) exclude ``active: false``
            # themselves.
            #
            # THIS DEVICE'S OWN ROW STAYS even when it looks superseded: a device
            # removed by another member still needs to see its own revoked
            # membership, and that is a fact about where the reader stands.
            if not is_self and _superseded(entry, active_rows):
                continue
            member = record.member(device_id)
            reach = peer_table.get((record.network_id, device_id)) or {}
            reachable = bool(reach.get("reachable")) if relay_up else False
            # THREE CASES, decided before the gloss rather than after, because the
            # gloss NEVER returns empty (``peer_reason_words("")`` is "it did not
            # answer") and would therefore swallow the third case's sentence.
            if relay_up and reachable:
                reason = ""
            elif relay_up:
                # GLOSSED AT THE READ, never later: the guard that walks these modules
                # accepts a ``reason`` read only as an argument of the project's own
                # gloss function, so a raw read captured into a variable and glossed
                # afterwards reads as a leak.
                reason = peer_reason_words(str(reach.get("reason") or ""))
            else:
                # THIS FILE'S OWN PROSE, authored for the person reading the tab and
                # not a transport token: it says why nothing could be asked at all.
                reason = "the relay is not running, so no device was asked"
            if is_self:
                # THIS DEVICE IS HERE, and the relay never probed itself: the peer table
                # skips the device that owns the table, so a join that read absence as
                # "unreachable" drew the node for THIS machine as a dead device with
                # "it did not answer" beside it (measured on a live single-device
                # network). Reachability of oneself is not a probe result — it is what
                # "self" means — and ``self_device_id`` on the same answer is how the
                # renderer knows which node this is.
                reachable, reason = True, ""
            members.append(
                {
                    "device_id": device_id,
                    "name": str(entry.get("name") or ""),
                    "role": str(entry.get("role") or ""),
                    "capabilities": [str(item) for item in entry.get("capabilities") or []],
                    "active": bool(entry.get("active")),
                    "suspect": bool(entry.get("suspect")),
                    "endpoints": [str(item) for item in entry.get("endpoints") or []],
                    "last_seen_at": member.last_seen_at if member is not None else None,
                    "reachable": reachable,
                    "reason": "" if reachable else reason,
                }
            )
        topology.append(
            {
                # THE IDENTITY COMES FROM THE RECORD WE ASKED FOR, never from the
                # answer: the relay resolves a name to an id we already hold, and a
                # row keyed by whatever came back would file a network under the
                # wrong id the first time one answer described another network.
                "network_id": record.network_id,
                "name": str(detail.get("name") or record.name),
                "epoch": int(detail.get("epoch") or record.epoch),
                "trust": str(detail.get("trust") or record.trust),
                "members": members,
            }
        )
    return {"networks": topology, "self_device_id": self_device_id or None}


def remote_session_rows(
    root: Path | None,
    *,
    pins: set[str] | frozenset[str],
    query: str | None = None,
    ttl_s: float | None = None,
    cached_only: bool = False,
) -> list[dict[str, Any]]:
    """Every session another device holds, as rows THIS desktop's list can paint.

    THE FLAT FIELDS ARE THE CONTRACT (Addendum 2, B): ``locality`` plus
    ``owner_device``/``owner_device_name``/``reachable``/``unreachable_reason`` on the
    row itself. The renderer groups and labels from those, and the nested transport
    block is deliberately NOT published here — a grouped-by-nested-block list filed
    every remote row under one heading in the first review.

    EVERY ROW CARRIES ALL SIX FIELDS, LOCAL VALUES INCLUDED, which is the merge rule
    the whole row shape follows: a client's merge is "an absent key is not a claim",
    so a row that MOVED home would otherwise keep a stale ``remote`` mark and stay
    filed under a peer it no longer lives on.

    ``pinned`` is read from THIS device's pin index because that is the store the
    desktop's own pin control writes; ``placement``/``origin`` are ``null`` because
    the federated row this reads does not carry the owner's stamp (see the module's
    report note) — a null is no claim, where the peer's home device guessed would be
    a wrong one.

    ``query`` filters by name and id exactly as the local search does (case-folded
    substring), and never by body: a peer's transcript is not on this disk, so a
    remote hit is never reported as a ``body_match``.

    ``ttl_s=None`` preserves the listing's default TTL (dialling on stale);
    ``cached_only=True`` projects strictly from ``peer_rows``'s in-memory cache
    without ever dialling the relay (even for seeded ``started=-inf`` entries or
    a concurrently cleared cache), so event-loop callers can never block on a
    relay socket.
    """
    from local_operator.session.peer_rows import peer_session_rows

    if not has_any_network(root):
        return []
    needle = (query or "").strip().casefold()
    rows: list[dict[str, Any]] = []
    listing_kwargs: dict[str, Any] = {}
    if cached_only:
        listing_kwargs["cached_only"] = True
    elif ttl_s is not None:
        listing_kwargs["ttl_s"] = ttl_s
    for row in peer_session_rows(root, **listing_kwargs):
        session_id = str(getattr(row, "id", "") or "")
        name = str(getattr(row, "name", "") or "")
        if needle and needle not in name.casefold() and needle not in session_id.casefold():
            continue
        reachable = bool(getattr(row, "reachable", True))
        # THE SIDEBAR LANE'S CLOCK, CARRIED WHEN THE PEER CLAIMS ONE (number-or-
        # absent): a real epoch is forwarded under the same key, and anything
        # else — absent, bool (``peer_number`` refuses it), garbage — is
        # OMITTED, never minted and never a null, so the renderer falls back to
        # ``created_at``, then catalogue order. The value's own producer (the
        # relay-side transcript scan) is a later slice; this half only carries a
        # claim across.
        last_user_at = peer_number(getattr(row, "last_user_at", None), default=0.0)
        emitted: dict[str, Any] = {
            "id": session_id,
            "name": name,
            "mtime": float(getattr(row, "mtime", 0.0) or 0.0),
            # THE ROW'S BIRTH, from the SAME resolved value as ``mtime``: the
            # producer stamps both from the peer's ``started`` claim (see
            # ``session/peer_rows._started_epoch``), and the LOCAL half's rows
            # already carry ``created_at`` — so a remote row that omitted it was
            # the one row a client's merge could never settle. ``0.0`` is the
            # no-claim, in the same direction ``mtime`` lands it.
            "created_at": float(getattr(row, "created_at", 0.0) or 0.0),
            "preview": "",
            "pinned": session_id in pins,
            # The PEER's own answer when it sent one; a peer does not offer an
            # archived session in its listing at all, so anything else is the
            # honest False rather than a claim that it is unarchived.
            "archived": bool(getattr(row, "archived", False)),
            "degraded": [],
            "waiting_on": row.waiting_on,
            "jobs_running": row.jobs_running,
            "subagents_running": row.subagents_running,
            "subagents_queued": row.subagents_queued,
            # The same orthogonal Running fact the local half publishes, derived
            # by the same property from the PEER's projected counts (a stale
            # peer's counts are already nulled by the projection, so a row this
            # device cannot vouch for never claims work).
            "background_work": row.background_work,
            "live_state": row.live_state,
            "locality": "remote",
            "owner_device": str(getattr(row, "owner_device", "") or ""),
            "owner_device_name": str(getattr(row, "owner_device_name", "") or ""),
            "reachable": reachable,
            "unreachable_reason": (
                ""
                if reachable
                else peer_reason_words(str(getattr(row, "unreachable_reason", "") or ""))
            ),
            "placement": None,
            "origin": None,
            "last_synced_at": None,
            "active": bool(row.pending or row.live_state or row.waiting_on > 0),
            # The transport's own state token, in this list's vocabulary
            # (``session.catalog.live_state_from_flags``'s four words), or "" for
            # a cold row — the same spellings the local half publishes.
            "status": {
                "code": _remote_status_code(row),
                "label": _remote_status_label(row),
            },
            # THE OWNER'S ANSWER (operator report, 2026-10-21): this used to be a
            # constant ``None``/``None``, so a remote session running under a team
            # painted no team badge while the identical local session painted one.
            # The peer stamps its own sidecar onto the row (``relay._row_binding``);
            # a peer too old to send it is the same ``None`` as before — no claim,
            # never a guess about a store this device does not hold.
            "binding": {
                "agent": str(getattr(row, "agent", "") or "") or None,
                "team": str(getattr(row, "team", "") or "") or None,
                # WHETHER THAT TEAM IS IN FORCE ON THE OWNER (operator decision,
                # 2026-12-07: a remote session that dropped its team after the
                # definition was edited must show it). The owner keeps the team's
                # NAME after a refused restore, so ``team`` alone painted a
                # detached worker as attached. OMITTED — never ``null`` — when the
                # owner made no claim (an older build, or no team): the renderer
                # merges rows with "an absent key is not a claim", and an older
                # owner's row must read exactly as it did before this key existed.
                **_team_attached_claim(row),
            },
        }
        # A peer catalogue exposes only the current human read target. The
        # origin still sends the exact observed token back to its owner.
        reply = getattr(row, "remote_reply", None)
        if reply is not None:
            current = reply.sequence and reply.sequence == reply.published
            emitted["attention"] = {
                "conversation_id": f"session/{session_id}",
                "revision": [reply.published, reply.acknowledged],
                "unseen": reply.published > reply.acknowledged,
                "completion_token": reply.token if current else None,
                "anchor_id": reply.anchor if current else None,
                "kind": reply.kind if current else None,
                "human_unread": (
                    {
                        "sequence": reply.sequence,
                        "completion_token": reply.token,
                        "anchor_id": reply.anchor,
                        "kind": reply.kind,
                        "at_ms": reply.at_ms,
                    }
                    if reply.sequence
                    else None
                ),
            }
        if last_user_at > 0:
            emitted["last_user_at"] = last_user_at
        rows.append(emitted)
    return rows


def _team_attached_claim(row: Any) -> dict[str, bool]:
    """``{"team_attached": <bool>}`` for a row whose owner reported it, else ``{}``.

    ``getattr`` with a default: a test double or an older ``SessionRow`` has no
    field, which is no claim. A non-bool is no claim either (never ``bool(x)``).
    """
    value = getattr(row, "team_attached", None)
    if not isinstance(value, bool) or not str(getattr(row, "team", "") or ""):
        return {}
    return {"team_attached": value}


def _remote_status_code(row: Any) -> str:
    """The ``status.code`` a remote row publishes, from the peer's own two flags.

    A peer's row is decorated by its OWN catalogue: ``live_state`` (whose four words
    ``row_state_mark`` ranks) and ``pending``. This publishes the same precedence the
    local half uses, through the one function that owns it, so a remote row and a
    local row cannot answer "is this running, and is anyone watching it" differently.
    """
    from local_operator.session.catalog import status_of

    code, _label = status_of(row, None)
    return code


def _remote_status_label(row: Any) -> str:
    from local_operator.session.catalog import status_of

    _code, label = status_of(row, None)
    return label


def create_on_peer(
    root: Path | None,
    peer: str,
    *,
    cwd: str = "",
    model: dict[str, Any] | None = None,
    target: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Mint a conversation ON ``peer``, through this device's relay.

    THE PEER MINTS THE ID and takes the runtime: this device asks its own relay to
    ask the peer, exactly as ``lop network sessions --create`` does, so there is one
    implementation of "a session this device does not host" and the id the peer
    answers with is the id both ends use from then on.

    ``cwd`` IS FORWARDED, and it names a directory ON THE PEER (QA round 1, Q9). The
    renderer's field is the one the pane shows, whose hint for a chosen peer reads
    "Must exist on <peer>" — and this module used to drop the value, so the promise
    was never kept: a path that did not exist over there was accepted with a 200 and
    the conversation started in the peer's home directory, which for an agent that
    runs commands is the wrong place to be. The PEER validates it (it is the only
    device that can stat that disk) and refuses with a sentence naming itself, so a
    bad directory is a refusal rather than a silent relocation. An EMPTY ``cwd`` is
    the "the peer decides" case, and the peer's decision is its own home.

    ``target`` IS forwarded too, and that is the change this signature exists for.
    A chosen agent or team is exactly the kind of context the user expects to
    survive the device boundary, and the peer can resolve the name because the
    relay reconciles the definition on the way (``definitions.push_to_peer``) —
    including when the peer is a CLEAN install that has never seen it. Refusing the
    pick here, as this route did while definitions could not travel, is the
    behaviour that left the user to "pick the target after moving it home".

    The desktop's ``kind`` is the PROFILE vocabulary (``agent`` names a role, a
    specialist or a packaged seed — ``server/utils/desktop_profiles.py``), so it maps
    to the frame's ``profile`` rather than to the legacy ``agent_name`` slot. Those are
    two different things on the wire and only one of them is what the picker offers.

    No first prompt is sent: the desktop's ``/new`` opens a conversation, and a prompt
    from this device would be work the user has not asked for yet.

    THE SAVED MODE SUPPLIES THE IMPLIED UNATTENDED REQUEST (remote-onboarding §6
    defect 2, the desktop half): when the origin's ``tool_approval_mode`` resolves
    ``auto``, the create asks the peer for an unattended session exactly as the local
    equivalent would run — the operator's standing "no routine re-prompts", read
    through the ONE derivation (``session_factory.saved_tool_approval_is_auto`` →
    ``ConfigManager.tool_approval_decision``). An IMPLIED request that a peer without the grant
    refuses (``not_permitted``) FALLS BACK to an attended create and carries
    ``unattended_notice`` in the reply — an unattended send must not dead-end in a
    failed create — while nothing durable is left behind by the refusal
    (``relay._op_session_create`` raises above the mint). The fallback's retry is a
    CHANGED BODY and therefore a changed intent, issued as a fresh call rather than a
    replay of the refused frame; the desktop receipt layer's ``Unclaimed`` discipline
    reads the refusal the same way (nothing behind, the id stays usable).
    """
    # ONE PLACE BUILDS THE FRAME'S FIELDS, so the three that travel cannot drift
    # apart: ``cwd`` is ALWAYS forwarded (empty is the documented "the peer decides"
    # case, and the peer is the only party that can resolve it), ``model`` only when
    # the caller named one, and the pick in the vocabulary the picker itself uses.
    fields: dict[str, Any] = {"peer": peer, "cwd": cwd}
    if model is not None:
        fields["model"] = dict(model)
        # THE LEVEL IN BOTH SPELLINGS, for a peer on an OLDER build (operator
        # report, 2026-10-21). The owner's ``set_model`` hop read only
        # ``model["effort"]`` before this release while the route hands this
        # function ``reasoning_effort``, so a peer that has not upgraded dropped
        # every chosen level and ran the model's seed. The owner now reads
        # ``reasoning_effort`` first (``relay._set_model_on``); the legacy key is
        # what makes the choice survive against a peer that has not. Never
        # overrides an ``effort`` a caller already set.
        level = model.get("reasoning_effort")
        if isinstance(level, str) and level and not fields["model"].get("effort"):
            fields["model"]["effort"] = level
    if target is not None:
        name = str(target.get("name") or "")
        if str(target.get("kind") or "") == "team":
            fields["team"] = name
        else:
            fields["profile"] = name

    # THE IMPLIED REQUEST, READ FROM THIS DEVICE'S SAVED MODE (see the docstring).
    # Function-local import like every other composition-root reach in this module:
    # the mesh surface must not drag the session factory onto its import graph.
    from local_operator.session_factory import saved_tool_approval_is_auto

    implied_yolo = saved_tool_approval_is_auto(root)

    from local_operator.network.relay import CREATE_CLIENT_BOUND_S

    def _create(yolo: bool) -> dict[str, Any]:
        # ONE BUILDER FOR BOTH ATTEMPTS, so the fallback differs in nothing but the
        # request itself. ``yolo`` is OMITTED when False — the attended body is
        # byte-for-byte today's, which is what keeps a config-``ask`` device's
        # create (and the fallback) indistinguishable from the pre-change call.
        attempt: dict[str, Any] = dict(fields)
        if yolo:
            attempt["yolo"] = True
        return _call(
            root,
            "peer_session_create",
            # A spawn plus its first admission, the CLI's own budget for this verb. A
            # PROMPTLESS create no longer waits for the spawn at all (the peer warms the
            # runtime in the background and answers with the id), so this budget is the
            # one that covers the prompt-ful case; see ``relay._op_session_create``.
            # ...plus the relay's confirm-by-key window after a lost reply
            # (``relay.CREATE_CLIENT_BOUND_S``): giving up first loses the id.
            timeout=CREATE_CLIENT_BOUND_S,
            **attempt,
        )

    if not implied_yolo:
        return _create(False)
    try:
        return _create(True)
    except MeshRefusal as refusal:
        if refusal.code != "not_permitted":
            raise
        # FALL BACK, ATTENDED. The implication came from the file, not from a user
        # gesture on this request, so an ungranted peer must not turn the implied
        # wish into a FAILED create; the notice says what will happen instead and
        # the one grant that changes it. The retry is safe on every durable side:
        # the refusal is raised above the mint (nothing on the peer), and the
        # desktop receipt's ``Unclaimed`` path treats it as "leaves nothing
        # behind", releasing the caller's id for exactly this kind of retry.
        detail = _create(False)
        notice = unattended_fallback_notice(peer)
        logger.info(
            "create on %s: the unattended request was refused (%s); created attended",
            peer,
            str(refusal),
        )
        return {**detail, "unattended_notice": notice}


def remote_owner(root: Path, session_id: str) -> tuple[str, str] | None:
    """``(device_id, name)`` when another device holds ``session_id``, else ``None``.

    Reads the SAME producer the sidebar's poll fills (``session.remote_open``'s
    ``remote_row_for``), so a row the user can see is a row this can act on: the
    cache answers for free on the path every archive/delete takes, and one relay read
    is paid only when this device holds no directory for the id. A local session is
    never asked about, which is what keeps the local path's cost unchanged.

    Blocking: the caller must run it off the event loop.
    """
    from local_operator.session.remote_open import remote_row_for

    row = remote_row_for(session_id, root)
    if row is None:
        return None
    return str(row.owner_device), str(row.owner_device_name or "")


def lifecycle_on_owner(
    root: Path | None,
    session_id: str,
    *,
    #: The OWNER's verbs, spelled here rather than imported from ``network.mobility``:
    #: that module pulls the whole relay and is not a boot-closure import, and these
    #: three names are the family's own (``LifecycleAction``).
    action: Literal["archive", "unarchive", "delete"],
    peer: str,
    confirmed: bool = False,
) -> dict[str, Any]:
    """Archive, restore or delete a session that lives on ``peer``.

    ROUTED, NOT REPLICATED: the owner runs its own ``archive_change``/``delete_session``
    (``mobility.lifecycle``), so the guards, the confirmation semantics and the wake
    pruning stay on the device that owns the disk. A second ``rmtree`` of a session
    directory anywhere else is what ``test_no_session_deletion`` exists to prevent.

    A refusal comes back as ``{"ok": False, "code", "message"}`` in the family's
    shape; the caller maps it to a status and keeps the sentence.
    """
    from local_operator.network import mobility

    return mobility.lifecycle(session_id, action=action, peer=peer, confirmed=confirmed, root=root)


def receipt_on_owner(
    root: Path | None,
    session_id: str,
    *,
    token: str,
    peer: str,
    human: bool = False,
) -> dict[str, Any]:
    """Clear a read receipt on ``peer``, where the conversation (and its mark) lives.

    ROUTED, NOT REPLICATED, exactly as ``lifecycle_on_owner`` above: the unread
    mark is written by the owner's runtime into the OWNER's own attention store,
    so a cold local write for a peer's id could only 404 — the operator-reported
    defect this exists for — about a conversation the user can see. The owner
    runs its own acknowledgement (``mobility.receipt`` over
    ``net_session_receipt``; one implementation, shared with the owner's desktop
    daemon: ``session.attention.acknowledge_session_receipt``).

    A refusal comes back as ``{"ok": False, "code", "message"}`` in the family's
    shape — including the receipt's own verdicts (``superseded_completion_token``,
    the store's unknown-token code), which the caller re-raises as the LOCAL
    exceptions so one condition gets one answer on both paths.
    """
    from local_operator.network import mobility

    return mobility.receipt(session_id, token=token, peer=peer, root=root, human=human)


def invite(root: Path | None, network: str, *, role: str, device: str = "") -> dict[str, Any]:
    """Mint an invite and answer with the FILE PATH its token was written to.

    THE TOKEN IS NEVER RETURNED. The relay writes it to
    ``<config>/network/outbox/<id>.invite`` and answers with the path — the CLI's own
    rule, whose reason is that a token in a JSON payload is a token in a transcript
    — and this route keeps it, so the desktop hands the user a path to read rather
    than a secret to paste into a chat window.

    NO LOCAL FALLBACK: minting appends an invite row to a record the relay's own
    loops write, and the CLI's offline half re-implements that write. A second
    implementation of it here is exactly the drift the relay exists to prevent, so a
    machine with no relay is told to start one.
    """
    return _call(
        root,
        "net_invite",
        timeout=_VERB_TIMEOUT_S,
        network=network,
        role=role,
        device_id=device,
    )


def remove_member(root: Path | None, network: str, device: str) -> dict[str, Any]:
    """Revoke a member and rotate the network secret, through the relay.

    The typed confirmation is checked by the ROUTE against the network's name (see
    ``routes/desktop_mesh``), because the confirmation is a human act and the relay
    has no business holding a sentence a person typed. This function is the write
    itself: the tombstone, the rotation and the queued frames all happen on the
    relay, which owns the record's lock.

    TIMEOUT: ``REMOVAL_CLI_TIMEOUT_S``, not the shared 20 s verb budget — the
    relay's ending exchange before the tombstone is probe + a 25 s budget by
    construction, and a 20 s wait would surface a timeout for a removal that did
    complete (review round 2, F1's sizing, applied to the second caller of this
    op).
    """
    from local_operator.network.credentials.sync import REMOVAL_CLI_TIMEOUT_S

    return _call(
        root,
        "net_member_rm",
        timeout=REMOVAL_CLI_TIMEOUT_S,
        network=network,
        device_id=device,
    )


def resolve_network(root: Path | None, target: str) -> Any:
    """One network by id or name, refusing an ambiguous name rather than guessing.

    The CLI's rule, including its wording: two networks may share a display name by
    design, so an ambiguous argument names the candidates instead of picking one.
    """
    from local_operator.network import store

    records = _networks(root)
    if not target:
        if len(records) == 1:
            return records[0]
        raise MeshRefusal(
            "ambiguous_network",
            "name a network: this device is in "
            + (", ".join(record.name for record in records) or "none"),
        )
    matches = store.match_networks(records, target)
    if not matches:
        raise MeshRefusal("unknown_network", f"this device is not in a network called {target!r}")
    if len(matches) > 1:
        raise MeshRefusal(
            "ambiguous_network",
            f"{target!r} matches {len(matches)} networks; use the network id",
        )
    return matches[0]


def transfer(
    session_id: str,
    *,
    to: str,
    keep: bool = False,
    wait_s: float = 0.0,
    root: Path | None = None,
    confirm_working_set: str = "",
    without_working_set: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Move (or ``keep``-copy) a conversation, through ``mobility.request_move``.

    THE CLI'S OWN ENTRY POINT, deliberately: it already owns the action choice
    (recall/offload), the budget a slow retirement needs, and the refusal shapes a
    front end branches on. A route that composed its own ``session_move`` frame would
    be a second caller of the relay's most destructive local verb, and the two would
    drift the first time a phase changed.

    Blocking, and its caller must run it off the event loop: the relay holds this call
    for the whole move — a retire, a copy and a confirmation — which is seconds, and
    up to ``wait_s`` longer when the source is busy.
    """
    from local_operator.network import mobility

    return dict(
        mobility.request_move(
            session_id,
            to=to,
            keep=keep,
            wait_s=wait_s,
            root=root,
            confirm_working_set=confirm_working_set,
            without_working_set=without_working_set,
            dry_run=dry_run,
            # Attribution for the owner's consent audit row: the digest here is the
            # one the desktop move card showed (its ``confirmedDigest``). A CLAIM, not
            # proof: any local caller of this API is recorded as "desktop".
            consent_surface="desktop",
        )
    )


def transfer_receipt(
    result: dict[str, Any], *, session_id: str, keep: bool, to: str
) -> dict[str, Any]:
    """The move's result as the ONE answer the renderer consumes (Addendum 1, item 4).

    ``phases`` carries the monotone phase list with a progress step and the OTHER
    end of the move per phase. A per-phase device is not something the move records
    (a stamp is a name and a time), so ``peer`` is the move's other end throughout:
    the destination for an offload, the source for a recall. That is the fact the row
    being moved is about — which device it is moving to or from — and it is why the
    receipt's own ``owner_device`` is the destination rather than a per-phase tally.

    ``source_retired`` is true only for a COMPLETED move: a ``keep`` copy is minted at
    the destination and the source is untouched by design, and an ``in_progress``
    receipt (a queued move, or a committed handoff not yet adopted) must never tell a
    surface "the copy here is gone" — the move that reported exactly that changed
    nothing (``docs/design/mesh-move-outcome.md``, Surfaces).
    """
    phases = [
        {
            "phase": str(stamp.get("phase") or ""),
            # A phase this build does not know gets 0.0: the renderer's bar must not
            # claim a completion nobody reported.
            "peer": str((result.get("to_device") or {}).get("device_id") or to),
            "progress": _PHASE_PROGRESS.get(str(stamp.get("phase") or ""), 0.0),
        }
        for stamp in result.get("phases") or []
        if isinstance(stamp, dict)
    ]
    mode = str(result.get("mode") or ("keep" if keep else "move"))
    # ONE derivation, shared with the CLI: a receipt that predates ``state`` is
    # completed only when its last phase is openable and it carries no queue block —
    # never because it was merely ok.
    from local_operator.network import mobility

    state = mobility.move_receipt_state(result)
    return {
        "phases": phases,
        "locality": "local" if to == "local" else "remote",
        "owner_device": str((result.get("to_device") or {}).get("device_id") or ""),
        "source_retired": state == "completed" and mode == "move",
        "session_id": session_id,
        "new_session_id": str(result.get("new_session_id") or session_id),
        "mode": "keep" if mode == "keep" else "move",
        "state": state,
        # Verbatim and absent-as-None: the renderer reads it only when present.
        "working_set": (
            result.get("working_set") if isinstance(result.get("working_set"), dict) else None
        ),
        "engagement": (
            result.get("engagement") if isinstance(result.get("engagement"), dict) else None
        ),
        # Verbatim too: an offload's request record (the outcome is the destination's
        # and never returns), so the dialog says it was asked to resume, not that
        # nothing runs there.
        "resume_requested": (
            result.get("resume_requested")
            if isinstance(result.get("resume_requested"), dict)
            else None
        ),
    }
