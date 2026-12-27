"""The mesh's vocabulary: record shapes, capability names, op tables, refusals.

WHY THIS MODULE IS STDLIB-ONLY. ``local_operator/cli.py`` imports the network
package to register ``lop network``, so every ``lop`` invocation including
``--version`` pays whatever this module imports. Nothing here may reach
``cryptography`` (the handshake), ``socket``/``threading`` (the relay) or
``yaml`` (the config store): the same import-light contract
``session/runtime/types.py`` carries, and the reason its constants are imported
from it rather than re-spelled here.

TWO VERSIONS, DELIBERATELY SEPARATE.
:data:`MESH_PROTOCOL_VERSION` is the LINK protocol — the handshake, the
transcript and the record framing in ``wire.py``/``handshake.py``. It moves only
when one of those three changes. ``PROTOCOL_VERSION`` (imported, never
re-spelled) is the SESSION control protocol the local runtimes speak; the relay
carries it through as ``session_protocol`` and never interprets a session frame,
so a mixed-version fleet degrades per op through the existing unknown-op rule
rather than at the link. Adding a session-level op therefore moves neither
number, and adding a link feature moves neither either — that is what the
capability strings below are for.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Iterable, Literal

if TYPE_CHECKING:  # the crypto module is function-local at runtime; this is a type only
    from local_operator.network.wire import LinkKeys

# The session control protocol, imported rather than copied: a second literal
# here is a second thing to forget to bump, and this module is already on the
# CLI startup path with that module for other reasons (it is stdlib-only).
from local_operator.session.runtime.types import PROTOCOL_VERSION

#: The LINK protocol: the handshake frames, the transcript construction and the
#: AEAD record framing. Bumped for a change to any of those three and for
#: nothing else — a new op is a new string in a dispatch table, and an old peer
#: answers ``error: unknown op`` exactly as it does on the session plane.
MESH_PROTOCOL_VERSION = 1

#: Directory (under the config root) holding one record per live mesh RELAY.
#:
#: A FOURTH namespace for the reason ``run/serve`` is a second one: every reader
#: of ``run/mobile`` treats each file there as a SESSION, and ``SessionRecord.kind``
#: is a ``Literal`` those readers pass through unvalidated, so a relay record
#: dropped in beside them would surface as a phantom session with an empty
#: ``session_id`` and no error anywhere. A relay record carries ``network_id``,
#: ``device_id``, ``epoch`` and endpoints — facts a session record must not carry
#: and a session reader would misread. It is also not a ``run/serve`` record:
#: that answers "which install is serving HTTP", this answers "which install is
#: on the mesh, as whom, and on which networks". One install can have either,
#: both, or neither.
#:
#: It lives HERE rather than beside ``RUN_DIRNAME``/``SERVE_RUN_DIRNAME``/
#: ``HOST_RUN_DIRNAME`` in ``session/runtime/types.py`` because this slice may
#: not edit that module; the registry path is parameterised by dirname, so the
#: namespace works identically from here. See ``store.py`` for the accessors.
PEERS_RUN_DIRNAME = "run/peers"

# ---------------------------------------------------------------------------
# Numbers that arrived from a PEER
# ---------------------------------------------------------------------------

#: The largest number a peer may send for ANY field (``2**53``): the biggest integer a
#: JSON number keeps exactly in every implementation, and far above any real value here
#: (a millisecond timestamp is ~1.8e12). A value above it is not one this protocol
#: produces, so it is treated as over the cap rather than trusted.
PEER_NUMBER_CEILING = 2**53


def peer_number(value: Any, *, default: float = 0, maximum: float | None = None) -> float:
    """A number a PEER sent, or ``default`` — TOTAL: no input raises, none is out of range.

    LIFTED, NOT REINVENTED: this is the credentials slice's ``peer_number`` (commit
    ``8d001f254``, review round 4 on that branch), moved into the mesh's own vocabulary
    module because two slices need it and a second spelling of the rule is exactly how the
    tenth call site was missed the first time. Anything that changes here changes there.

    WHY THIS EXISTS (QA round 2, and review round 2 m1 before it): every numeric field on
    a broker frame, a grant, a refusal or a pulled placement document was read with a bare
    ``int(...)``/``float(...)``, so one ``"abc"`` from a peer (or a build that spells a
    field differently) raised ``ValueError`` in the handler — the reply came back ``null``
    and the borrower read a crash as "owner offline". The boundary is where a value stops
    being the peer's claim and becomes this device's input, so it is validated HERE, once,
    for every field. The federated listing is the same boundary one slice over: a peer's
    ``pid: "abc"`` used to raise into the listing's own reader, so a listed peer could
    break the listing for every other peer in it.

    AN ``int`` NEVER GOES THROUGH ``float`` (review round 4, R4-M1 and R4-n1).
    ``json.loads`` turns a 309-digit number into an ``int``, and ``float()`` of that raises
    ``OverflowError`` — which is not ``ValueError``, so it escaped every caller and brought
    the ``null`` reply back. Comparing ints as ints also keeps them exact: the float
    round-trip turned ``2**53 + 1`` into ``2**53``.

    Accepted: a finite ``int``/``float`` or a numeric string in ``[0, 2**53]``. A ``bool``,
    a container, ``NaN``, an infinity, a negative number or anything unparseable yields
    ``default``. A value over ``maximum`` — or over :data:`PEER_NUMBER_CEILING` — yields
    ``maximum`` when the field has one (a clamp, so an over-long timeout becomes the
    LONGEST allowed, never the shorter default) and ``default`` when it has none (every
    such field's default is its fail-safe: an expired grant, the floor revision, epoch 0).
    """
    if isinstance(value, bool) or value is None:
        return default
    number: int | float
    if isinstance(value, (int, float)):
        number = value
    elif isinstance(value, str):
        text = value.strip()
        try:
            # An integer string parses as an int, exactly; only a non-integer string takes
            # the float path (where "1e400" is ``inf`` and refused below).
            number = int(text)
        except ValueError:
            try:
                number = float(text)
            except ValueError:
                return default
    else:
        return default
    if isinstance(number, float) and not math.isfinite(number):
        return default
    if number < 0:
        return default
    if number > PEER_NUMBER_CEILING or (maximum is not None and number > maximum):
        return maximum if maximum is not None else default
    return number


def peer_int(value: Any, *, default: int = 0, maximum: int | None = None) -> int:
    """:func:`peer_number` for a field the protocol defines as an integer.

    ``int()`` of the result cannot overflow: :func:`peer_number` returns nothing above
    :data:`PEER_NUMBER_CEILING`, and it is already finite.
    """
    return int(peer_number(value, default=default, maximum=maximum))


def peer_whole_int(value: Any, *, default: int = 0, maximum: int | None = None) -> int:
    """:func:`peer_int` for a field the protocol defines as a WHOLE number.

    ``peer_int`` floors a float, which is right for a duration and wrong for anything that
    NAMES something: a peer's ``pid: 1.5`` floored to ``1`` fabricates a plausible process
    id (and ``1`` is a real one), and a ``protocol: 2.5`` floored to ``2`` would SELECT the
    newest path the attach gate guards — both are the "a bad value must not win" failure
    this boundary exists to prevent. A whole number, or an integer string, is accepted; a
    fractional one is not a value this protocol can have sent, so it falls to ``default``.
    """
    number = peer_number(value, default=float(default))
    return int(number) if float(number).is_integer() else default


# ---------------------------------------------------------------------------
# Capabilities and roles
# ---------------------------------------------------------------------------

#: The ONE capability vocabulary (convergence round, authoritative): thirteen
#: names, no synonyms. ``broker:request``, ``broker:grant`` and ``member:admin``
#: were draft names and are not implemented.
#:
#: ``approve`` and ``unattended`` joined in the remote-onboarding slice (a):
#: ``approve`` gates who may ATTEMPT an allow for a session on this device (ask
#: for a signing challenge; the signature still decides admission), and
#: ``unattended`` is the right to start sessions here without a per-card gate.
#: Both are granted PER MEMBER: no ``read``/``drive`` role carries them — an
#: ``admin`` member holds every capability except the receiver-local
#: ``workset_import`` (``ROLE_CAPABILITIES``), so a
#: consumer reads the member row rather than a role name — and both are in
#: :data:`GRANTABLE_CAPABILITIES`.
#:
#: ``update`` joined in S1 of the mesh rolling updates
#: (``mesh-rolling-updates.md`` §2): the right for a granted peer to ask THIS
#: device to install a strictly newer published build. It names the BOUND, not
#: just the act — the peer never delivers code, never names a ref and never runs
#: a command; it names a version this device resolves through its OWN channel.
#: Peer-initiated relay recovery uses this same self-decided lifecycle grant:
#: restarting only this relay is narrower than replacing its build, still probes
#: busy sessions, and gives the requester no shell or fleet-wide authority. The
#: capability's public words name both acts so the recovery right is not hidden.
#: Like the two onboarding scopes it is granted PER MEMBER — no NON-ADMIN role
#: carries it (the blanket ``admin`` role holds the full vocabulary by
#: construction, for every capability), so adding it to ``read``/``drive``
#: cannot silently widen every existing member of those roles — and it is
#: a :data:`SELF_DECIDED_SCOPES` member, because the decision governs this
#: device's own install.
CAPABILITIES: frozenset[str] = frozenset(
    {
        "list",
        "view",
        "prompt",
        "steer",
        "stop",
        "slash",
        "delete",
        "move",
        "broker_credential",
        "approve",
        "unattended",
        "update",
        "workset_import",
        "admin",
    }
)

#: What an invite's ``--role`` grants. Resolved AT ADMISSION and stored on the
#: member row rather than derived at read time, so a later change to this table
#: cannot retroactively widen an existing member's authority — the failure a
#: derived-at-read-time design gets wrong.
ROLE_CAPABILITIES: dict[str, frozenset[str]] = {
    # Read-only is FIRST-CLASS, not a degenerate drive: "let my laptop see the
    # fleet" is a common and much safer ask than "let it drive everything".
    "read": frozenset({"list", "view"}),
    "drive": frozenset({"list", "view", "prompt", "steer", "stop", "slash"}),
    # ``admin`` is the full vocabulary EXCEPT ``workset_import`` (security-lead
    # ruling on #4245, 2026-11-18): accepting a peer's working files and the writes
    # they make into this device's home is a permission the RECEIVING operator
    # grants on purpose, separate from session mobility. An admin invite is minted
    # to administer the network; were it to imply file import, every admin pairing
    # (most pairings of one's own second machine) would silently accept repositories
    # and branches from that peer, which is exactly the coupling the ruling refuses.
    # Granted per member on the receiving device instead (``SELF_DECIDED_SCOPES``).
    "admin": CAPABILITIES - {"workset_import"},
}

ROLES: tuple[str, ...] = ("read", "drive", "admin")

#: Roles an invite may name. Deliberately includes ``admin``: an operator
#: pairing their own second machine needs it, and the human SAS step is what
#: makes the grant deliberate.
INVITE_ROLES: tuple[str, ...] = ("read", "drive", "admin")

#: The one non-default invite credential-offer policy (``--no-credential-offers``).
#: A string rather than a bool so the token/record field can grow a value later
#: without a second field, and so an UNKNOWN value is refusable by name instead
#: of coercing to truthy/falsy.
CREDENTIAL_OFFERS_NONE = "none"
#: Every policy this build understands; ``""`` is the default (legacy) ceremony.
CREDENTIAL_OFFER_POLICIES: tuple[str, ...] = ("", CREDENTIAL_OFFERS_NONE)


def capabilities_for_role(role: str) -> frozenset[str]:
    """The capability set a role grants, or :class:`KeyError` for an unknown role.

    Raising rather than defaulting is the point: an unknown role silently
    resolving to ``read`` or to ``admin`` is a grant nobody decided.
    """
    if role not in ROLE_CAPABILITIES:
        raise KeyError(f"unknown role {role!r}; known roles are {', '.join(ROLES)}")
    return ROLE_CAPABILITIES[role]


#: What a POOL member's stored capability set may be, AT MOST (R-I11,
#: ``mesh-compute-pool.md`` §3.5, ratified Item 3). A pool member has no human at
#: its end — its admission is a token plus provider attestation (§3.2, A8.1) — so
#: every authority a device join asks a person to confirm is one it must never
#: hold, however a grant was written.
#:
#: AN ALLOWLIST, NOT A DENYLIST (security review round 1, MAJOR 1). The denylist
#: this replaced named four forbidden names, so every capability ADDED LATER —
#: ``approve``, ``unattended`` and ``update`` already existed and were simply not
#: listed, and a privileged one in a future build would land on pool invites and
#: admitted pool rows by default. A name nobody has invented yet cannot be
#: excluded by name, so the rule is the small set a borrowed machine actually
#: needs: it runs the sessions placed on it (``list``, ``view``, ``prompt``,
#: ``steer``, ``stop``, ``slash``) and dials the owner's credential broker
#: (``broker_credential``, the session-scoped borrow path of §3.5). What is not
#: listed is not granted.
POOL_ALLOWED_CAPABILITIES: frozenset[str] = frozenset(
    {"list", "view", "prompt", "steer", "stop", "slash", "broker_credential"}
)

#: The privileged names, kept as an exported DENYLIST for readers and tests that
#: ask "may a pool member do X" — never as the enforcement rule, which is
#: :data:`POOL_ALLOWED_CAPABILITIES`. ``trust`` is not in :data:`CAPABILITIES` today
#: (re-admission is ``admin``); it is listed because this set states a POLICY about
#: what a pool member may ever hold, and a capability that reappears under one of
#: these names must be covered the day it is added rather than the day someone
#: notices.
POOL_FORBIDDEN_CAPABILITIES: frozenset[str] = frozenset(
    {"admin", "trust", "delete", "move", "approve", "unattended", "update"}
)

#: The two roles a pool member may be minted as. ``admin`` is excluded on purpose
#: (code review round 1, MAJOR 1): membership authority is granted by an invite a
#: PERSON accepts at both ends, and a pool member's end has nobody to hold it.
POOL_MEMBER_ROLES: tuple[str, ...] = ("read", "drive")

# THE TWO SETS MUST NOT INTERSECT, and this is a static fact of the two literals
# above rather than a runtime condition: the assertion is here so a future edit
# that adds a privileged name to the allowlist fails at import (and in the suite)
# instead of shipping.
assert POOL_ALLOWED_CAPABILITIES.isdisjoint(
    POOL_FORBIDDEN_CAPABILITIES
), "a capability cannot be both allowed and forbidden for a pool member"
assert (
    POOL_ALLOWED_CAPABILITIES <= CAPABILITIES
), "the pool allowlist names a capability this build does not have"


def clamp_pool_capabilities(capabilities: Iterable[str]) -> list[str]:
    """``capabilities`` INTERSECTED with :data:`POOL_ALLOWED_CAPABILITIES` (R-I11).

    ALLOWLIST, NEVER A DENYLIST (security review round 1, MAJOR 1): a privileged
    name — ``admin``, ``delete``, ``move``, ``approve``, ``unattended``,
    ``update``, or anything a later build adds — cannot reach a pool invite or an
    admitted pool row, because the only way in is to be on the allowlist.

    REMOVE, NEVER REFUSE: a too-wide pool invite is a mistake an operator makes
    with a flag, and the useful answer is the narrow member it describes — not a
    refusal that leaves them holding a token. (``admin`` is the one exception, and
    ``invite.mint`` refuses that role by name before reaching here: it is
    membership authority, not a capability to narrow.) The strip is silent here,
    and ``member_admitted``'s audit row carries the resulting set, so the
    reduction is answerable after the fact.

    Applied at MINT (``invite.mint``, so the saved row, the token's own copy and
    the joiner's view agree) and again at ADMISSION (``relay``, so a record or
    token written another way still cannot admit one) — the same two-seat
    discipline ``capabilities_under_policy`` states for the credential policy.
    Sorted and de-duplicated so every caller stores one spelling of a set.
    """
    return sorted({str(capability) for capability in capabilities} & POOL_ALLOWED_CAPABILITIES)


# ---------------------------------------------------------------------------
# The session row's ``pending`` vocabulary
# ---------------------------------------------------------------------------

#: WHAT A PERSON IS BEING WAITED ON, and the ONE spelling of it.
#:
#: ``SessionRecord.pending`` owns this vocabulary (``approval`` / ``ask`` /
#: ``None``; see ``session/runtime/types.py``): ``lop sessions`` prints the value
#: raw in its NEEDS column and the sidebar maps it to "Approval needed"/"Answer
#: needed", so a second spelling for one fact shows up as a column nobody can
#: read. The federated row carries the SAME strings (§9.2) — and from LIVE
#: records only, the same source the local row reads. The stored half of a
#: catalogue carries NO claim: a stored session has no runtime and no gate to
#: answer, and an earlier cut that synthesised ``NEEDS_ASK`` from the owner's
#: ``unseen`` flag painted a permanent "needs you" into every sidebar that no
#: surface could clear (the row carries no completion token, so no receipt can
#: name the completion — the 2026-10-07 correction). The unread fact lives in
#: the OWNER's attention store, where its own surfaces — and any viewer that
#: opens the conversation — can see and clear it. :func:`row_needs_claim` is
#: the one reader that enforces the stored half's no-claim rule on the
#: consuming side, so rows from pre-correction producers read identically.
NEEDS_APPROVAL = "approval"
NEEDS_ASK = "ask"


def normalise_pending(value: object) -> str | None:
    """The ONE reader of a ``pending`` value, whichever producer wrote it.

    A STRING IS THE CONTRACT and ``None`` is "no claim", never ``False``: the
    field is read by the federated listing, the sidebar and the picker, and a
    truthy NON-string reaching any of them is how ``lop sessions --all-peers``
    died with ``TypeError: object of type 'bool' has no len()`` (QA round 7,
    Q-R7-1) — the crashing row carried ``True``, because a producer had answered
    "is there an unread completion" in the field that asks "what is needed".

    A BOOLEAN is therefore TRANSLATED rather than echoed: the only build that
    ever wrote one wrote it from that same ``unseen`` flag, so ``True`` reads as
    :data:`NEEDS_ASK` — the claim it meant — while ``"True"`` (the
    stringification a reviewer flagged) can no longer be produced. ``False``,
    ``None``, an empty string and anything that is neither a string nor a bool
    are all "no claim".
    """
    if isinstance(value, bool):
        return NEEDS_ASK if value else None
    if not isinstance(value, str):
        return None
    return value.strip() or None


def row_needs_claim(*, state: object, pending: object) -> str | None:
    """The ONE reader of a ROW's needs claim: only an answerable live runtime.

    ``pending`` answers "what is a person being waited on" — a parked gate on a
    runtime that can be answered (``approval``/``ask``) — and a stored session
    has NO runtime, so a claim on its row names a waiting that cannot be
    answered and a mark nothing can clear: the row carries no completion token,
    so no receipt can name the completion behind it, and it is delivered by
    every federated listing to every sidebar. A producer that predates the
    2026-10-07 correction still mints such claims (an ``"ask"`` synthesised
    from the owner's ``unseen`` flag, or the legacy bool that preceded it);
    they are dropped HERE, at the row boundary, so a mixed-version fleet paints
    one row one way — the rule is the reader's, not each renderer's.

    The phantom-approval case also includes wedged owners: an older relay can
    retain pending="approval" after its heartbeat stops, but that owner cannot
    answer the gate. Drop known non-live states here so mixed-version fleets
    are protected even when producer-side normalization is absent. An absent
    state retains the legacy reader contract; it is not evidence of death.
    """
    if str(state or "").strip() in {"stored", "wedged", "stale"}:
        return None
    return normalise_pending(pending)


# ---------------------------------------------------------------------------
# A cold row whose runtime is being constructed
# ---------------------------------------------------------------------------

#: How long a session may sit between "an engage started constructing its runtime"
#: and "that runtime published its record" before the wait stops being a boot.
#:
#: ONE NUMBER FOR BOTH ENDS OF ONE WAIT (PR #4572 QA Q6). The sender's
#: ``lop network sessions --send`` waits this long for a cold-booted runtime to
#: publish (``network.cli.PILOT_COLD_BOOT_BUDGET_S`` re-exports it, #4470/#4572),
#: and the OWNER classifies its own constructing rows with it
#: (``relay.RelayServer._boot_row_state``): a row the owner still calls
#: ``starting`` is one the sender is still prepared to wait for, and the moment
#: the sender gives up ("still starting … message NOT queued") is the moment the
#: owner starts calling it ``not_responding``. It mirrors the local engage's own
#: cold-start allowance (``session.runtime.launch.DEFAULT_DEADLINE_S``), which is
#: not imported here because this module is stdlib-only by contract (see the
#: module docstring) and ``launch`` is not.
REMOTE_COLD_BOOT_BUDGET_S = 30.0

#: A cold row's ``boot_state`` while a process HOLDS its transcript lease but has
#: not published a run record yet — an engage was accepted and a runtime is
#: booting. Before this, the owner listed it ``stored`` (pid 0, "not running"),
#: byte-identical to a session stopped on purpose, so a sender told "still
#: starting" could not tell a boot from a stop or a wedge. The row's ``state``
#: stays ``stored`` (see ``relay.RelayServer._boot_row_state`` for the
#: mixed-version reason); this is an additive claim beside it.
ROW_STATE_STARTING = "starting"

#: The same constructing row once it has been constructing for longer than
#: :data:`REMOTE_COLD_BOOT_BUDGET_S`: the process holding the lease is alive, but
#: no runtime has come up in the time a boot takes, so it is reported as not
#: answering rather than as a boot that will finish.
ROW_STATE_NOT_RESPONDING = "not_responding"

#: Both ``boot_state`` values. The row they ride is still ``stored`` for every
#: reader that branches on liveness: no record, no pid a viewer can dial, no
#: answerable gate, never filed under Running and never ``published``. Only the
#: words a person reads differ (``resume.session_row_state_words``).
BOOT_ROW_STATES = frozenset({ROW_STATE_STARTING, ROW_STATE_NOT_RESPONDING})


def row_without_stored_claims(row: dict[str, Any]) -> dict[str, Any]:
    """The row a MACHINE payload may carry: ``row_needs_claim`` applied to a dict.

    The text renderers refuse a stored row's claim per render; a consumer
    reading a payload dict verbatim would not, so the sessions tool's
    ``details`` and the network CLI's ``--json`` route their rows through here
    rather than each re-deriving the rule (agent review round 1, F1). The
    original dict is returned unchanged when its claim is already clean — the
    common path allocates nothing — and a legacy spelling is REWRITTEN to the
    canonical one, so a consumer never has to normalise a claim it reads.
    """
    raw = row.get("pending")
    needs = row_needs_claim(state=row.get("state"), pending=raw)
    if raw == needs:
        return row
    fixed = dict(row)
    fixed["pending"] = needs
    return fixed


# ---------------------------------------------------------------------------
# Op vocabularies
# ---------------------------------------------------------------------------

#: The peer-scope ops: relay → relay over an authenticated MEMBER link. The
#: session-plane ops travelled by ``net_forward`` are ``ControlOp`` values and
#: are deliberately absent here (see :data:`INNER_OP_CAPABILITY`).
#:
#: ``net_stream`` is the ONE name this slice adds beyond the design's vocabulary,
#: and it is a CARRIER rather than a new capability surface: ``net_forward``
#: carries one frame and returns its reply, which cannot express a viewer
#: connection (a welcome, then a continuous stream of events with the viewer's
#: frames interleaved). Its capability row is ``view`` — the act of opening is a
#: read — and every frame written down it is resolved through
#: :data:`INNER_OP_CAPABILITY` exactly as ``net_forward``'s inner frame is, so it
#: is not a way round the capability model.
NET_OPS: tuple[str, ...] = (
    "net_reconcile",
    "net_catalog",
    "net_member_list",
    "net_epoch",
    "net_leave",
    "net_panic",
    "net_trust",
    "net_identity_rotate",
    "net_forward",
    "net_stream",
    "net_sync",
    # One file out of one session this device owns, by digest-framed chunks
    # (network/files.py; docs/design/mesh-file-transfer.md S1).
    "net_file_get",
    # One file INTO one session this device owns: begin / chunk / commit, landing in the
    # device's attachment store and the session's ``scratchpad/received/``
    # (network/file_put.py; docs/design/mesh-file-transfer.md S2).
    "net_file_put",
    # A peer session's Files index, answered by the owner (network/file_index.py;
    # docs/design/remote-files-parity.md §2).
    "net_session_files",
    # One transcript-NAMED file, by row identity and P2 proof, served from an
    # owner-sealed snapshot (network/mentioned_file_serve.py). Registered only
    # when ``mentioned_file_serving`` is on; otherwise the relay's not-implemented
    # fallback answers it.
    "net_mentioned_file",
    "net_broker",
    "net_session_lifecycle",
    "net_session_receipt",
    "net_session_move",
    "net_session_create",
    # The create's idempotency read (``network/create_keys.py``): a requester that
    # lost a create's reply asks whether its own key made a session. Peer-scope,
    # names no session id, and answers only keys the ASKING device sent.
    "net_session_create_lookup",
    "net_session_engage",
    "net_session_stop",
    # THE IDLE-ONLY STOP (``relay._op_session_stop_idle``): its own name rather than
    # a ``mode`` of ``net_session_stop`` because the legacy op's ladder may signal,
    # and an owner too old to know a new mode would silently run that ladder. An
    # unknown OP is refused by the owner's authoriser before any handler runs, so
    # a mismatched build fails closed. Negotiated by ``wire.SESSION_STOP_IDLE_V1``.
    "net_session_stop_idle",
    # THE OWNER'S OWN STORED JOURNAL, read over the relay (mesh-cold-read-
    # stored-history.md, slice D5-core). Its own name rather than a phase of
    # ``net_session_engage`` because it starts NOTHING on the peer: it is the
    # read a cold session's viewer used to answer as an empty page, served from
    # the owner's own stored session journal under the same semantics the
    # owner's own ``/history`` uses. Capability ``view``, the same row
    # ``net_session_engage`` and ``net_sync`` carry — the act of opening a
    # conversation is a read — and its frame names a ``session_id``, so the
    # authoriser's session-scope rule decides ownership at the chokepoint: a
    # session this device does not hold is a REFUSAL, never an empty page.
    "net_session_history",
    # THE REMOTE PEEK (network/peek.py): the owner runs the local peek's bounded
    # readers (session/peek.py) on its own journal — head, cursors, search,
    # digest, stored sessions. Same shape as ``net_session_history``: names a
    # ``session_id`` (so the session-scope chokepoint decides ownership),
    # capability ``view``, starts nothing.
    "net_session_peek",
    # AGENT AND TEAM DEFINITIONS (definitions.py). A peer-scope op of its own
    # rather than part of a session op: a definition is install-wide
    # configuration with no owner device, and a create that named one had
    # nothing on the far end to resolve it against until this existed.
    "net_definitions",
    # PEER READINESS (readiness.py). The peer reports its OWN install facts —
    # operator authority, git identity, user-scope MCP surface, and the default
    # model's credential path — so a viewer can answer "can this peer complete
    # an offload" without writing anything anywhere. Read-only, and the same
    # least authority `net_catalog` needs: it reads files this device's own
    # user account can already read.
    "net_readiness",
    # MCP SERVER DEFINITIONS (mcpdefs.py). The third install-wide sync after
    # agents and teams: a peer with no user-scope MCP servers cannot run the
    # workloads an offload assumes, and the rows this op installs can spawn
    # commands — which is why it is its own named op, with its own capability
    # row (``admin``, the same decision ``net_definitions`` records above) and
    # its own audit event, rather than a section inside that bundle.
    "net_mcp_defs",
    # THE OPERATOR BINDING (operator_binding.py): the operator's device presents
    # an onboarding decision the operator already signed; this device verifies it
    # against its root-owned anchor and stores it. Self-authenticating — the
    # signature, not the sender's role, is the authority — so it rides ``list``.
    "net_operator_binding",
    # USER SKILLS (skillsync.py): one skill directory per apply, packaged with
    # the hub's untrusted-safe bundle. Its own op for the reasons mcpdefs gives
    # (different payload, size class and apply semantics) and its own
    # capability row below.
    "net_skills",
    "net_memory",
    # MESH ROLLING UPDATES (mesh-update-propagation.md §3; mesh-rolling-
    # updates.md §2). One peer-scope op, apply-or-answer: the origin names ONLY a
    # target identity — the version it just moved to, plus its own build ref as
    # identity (never fetched) — and the member validates, probes its own idle
    # state and may install from ITS OWN channel. It is the one op in this table
    # whose capability (``update``) is refused by THIS device's own row for the
    # requester, which is why the origin learns the grant from the answer rather
    # than by reading a table it cannot see.
    "net_update",
    # Peer-initiated relay recovery (meshrestart.py). The same self-decided
    # ``update`` grant covers this narrower lifecycle act: no role gains it, the
    # member probes its own busy sessions, and only its own relay is restarted.
    "net_restart",
    "net_bye",
    "ping",
)

#: The pairing ceremony's ops. They are NOT in :data:`OP_CAPABILITY` and this is
#: deliberate: a pair-phase link has no member row yet, so there is nothing to
#: authorise against — its authorisation IS the invite validation plus the two
#: human confirmations. Dispatch refuses them outside phase ``pair``, and a test
#: asserts the two directions of that rule. ``net_pair_offer`` (the both-ends
#: join screen's share list) is the newest member and the same rule is its whole
#: version gate: a member link refuses it, and a peer that never advertised
#: ``wire.PAIR_OFFER_V1`` is never sent it.
NET_PAIR_OPS: tuple[str, ...] = (
    "net_pair_ready",
    "net_pair_abort",
    "net_pair_result",
    "net_pair_offer",
)

#: The relay's LOCAL control-socket ops (viewer → relay, authorised by the
#: control key of the peers record). These never reach a peer link: a name from
#: this tuple appearing in :data:`OP_CAPABILITY` is a bug, not a gap, and the
#: totality test asserts both directions.
#:
#: THE ``peer_*`` NAMES ARE THIS SLICE'S, and they are deliberately not ``net_*``:
#: the local surface has its own vocabulary so a reader can tell from the frame
#: alone which boundary it crossed (the ``stream_*`` precedent), and a viewer
#: asking ITS OWN relay to ask a peer is a local act. ``peer_session_create`` /
#: ``_engage`` / ``_stop`` are the client half of the design's three peer ops;
#: ``peer_session_rows`` and ``peer_session_facts`` are the catalogue and the
#: resolver's live read.
LOCAL_OPS: tuple[str, ...] = (
    "net_status",
    "net_ls",
    "net_show",
    "net_init",
    "net_rename",
    "net_rm",
    "net_invite",
    # The policy-carrying mint (``lop network invite --no-credential-offers``).
    # A SEPARATE NAME rather than a field on ``net_invite`` so a relay that
    # predates the policy refuses it unserved instead of ignoring the field and
    # minting a credential-offering invite (PR #4233 review round 1, S2).
    "net_invite_policy",
    # The pool-grant mint (``lop network invite --pool``). A SEPARATE NAME for
    # the same reason as ``net_invite_policy``: a relay built before ``--pool``
    # ignores an unknown ``member_kind`` field and mints a ``device`` invite.
    "net_invite_pool",
    # Pinned control-plane attestation keys (``lop network attestation-key add/rm``).
    # Local acts on this device's ``NetworkRecord.attestation_keys``, never wire ops.
    "net_attestation_key_add",
    "net_attestation_key_rm",
    "net_join",
    "net_member_rm",
    "net_peer_ls",
    "net_disconnect",
    "net_panic_local",
    "net_trust_local",
    "net_log",
    "net_doctor",
    "stream_open",
    "stream_send",
    "stream_close",
    "peer_session_rows",
    "peer_session_facts",
    "peer_session_create",
    "peer_session_engage",
    "peer_session_stop",
    # The idle-only stop's local half (``relay._ctl_peer_stop_idle``): it checks the
    # link advertises ``wire.SESSION_STOP_IDLE_V1`` before sending anything, and
    # never falls back to ``peer_session_stop``. Local name, so it may never appear
    # in ``OP_CAPABILITY``; the peer-scope half is the ``net_session_stop_idle`` row.
    "peer_session_stop_idle",
    # The client half of ``net_session_history`` (same boundary rule as the four
    # above): a viewer asking ITS OWN relay to fetch a page of a peer's stored
    # journal. A local name, so it may never appear in ``OP_CAPABILITY`` — the
    # peer-scope half is the ``net_session_history`` row.
    "peer_session_history",
    # The remote peek's local half (network/peek.py); ``net_session_peek`` is
    # the peer-scope half, so this name may never appear in ``OP_CAPABILITY``.
    "peer_session_peek",
    # The readiness report (readiness.py): a VIEWER asks its own relay whether
    # one peer (or every peer) can complete work offloaded to it — the link's
    # own reachability, then the peer's install facts. A local op by the
    # ``peer_*`` boundary rule above: the ask is this device's own relay being
    # told to look and to ask outward; the peer-scope half is ``net_readiness``.
    "peer_readiness",
    # The on-demand half of the definitions sync (definitions.py): reach every
    # linked peer, or one named peer, and bring its definitions up to date.
    # A local op because it is this device's own relay being told to talk
    # outward — the same boundary `peer_session_create` sits on.
    "definitions_sync",
    # P0 PLUMBING (mesh build plan §0 finding 3): the LOCAL half of a capability
    # grant. A member row's capabilities are resolved at admission and every
    # device keeps its OWN copy (``relay.adopt_members`` rule 2), so widening what
    # a peer may do HERE is a write to this device's row and nothing else — a
    # local act with a local name, never a wire op.
    "net_member_caps",
    # THE OTHER LOCAL HALF of a member row (naming design §3.1): a device renaming
    # ITSELF. One row, this device's own, and no peer's agreement is needed — so it
    # is the same local-op boundary as the line above, never a wire op. The peer
    # side is Rule N1 in ``relay.adopt_members``, which needs no op of its own.
    "net_identity_name",
    # The three verbs the later slices serve (§1.3). Declared here, in P0, so the
    # totality rule ("a LOCAL_OPS name never appears in OP_CAPABILITY") already
    # holds for them and no slice has to edit this tuple: the names are this
    # tree's local vocabulary, deliberately not ``net_*`` (``relay.py``'s
    # control-handler comment gives the rule).
    "session_move",
    "session_sync",
    # ``lop network files pull``: ask THIS device's relay to pull one file from a
    # peer's session. Local for the family's reason: the link lives in the relay.
    "session_file_pull",
    # ``lop network files push``: ask THIS device's relay to push one staged local file
    # into a peer's session. Local for the same reason: the link lives in the relay.
    "session_file_push",
    # The desktop's ask for a peer session's Files index (remote-files-parity.md §2).
    "peer_session_files",
    "session_lifecycle",
    "session_receipt",
    # The credential broker's leg 1 (runtime → its own relay, §2.3).
    "credential_grant",
    "credential_catalogue",
    "credential_report",
    # One frame of a git or merge request operation, for the device that runs it
    # (``credentials/forge``). Local: the link to that device lives in the relay.
    "credential_forge",
    "credential_placement",
    # The mint-revoke contract's operator half (github adapter, F4): the CLI's
    # ``credential revoke`` tells THIS device's relay to DELETE the outstanding
    # GitHub tokens for one ``(key, holder)`` immediately — the same local-op
    # boundary as the three leg-1 verbs, a different direction of travel.
    "credential_revoke",
    # The share push (credentials/share_push.py): the CLI's ``credential share``
    # asks THIS device's relay to hand the new placement row to its holder now —
    # local because the link to the holder lives in the relay process.
    "credential_share_push",
    # The renewal claim and the owner's post-renewal push (mesh-credential-renewal
    # §B.3 R3): an owner process asks THIS device's relay to talk to the renewing
    # node — local because the link to it lives in the relay process.
    "credential_claim",
    "credential_lend_push",
    # The member-side repair pull (mesh-mcp-credentials.md §4): a local act by the
    # same boundary rule — this device's own relay is told to pull one copy from
    # its owner now, and the link it needs lives in that process.
    "credential_sync_pull",
    # The MCP definition sync's on-demand half (mcpdefs.py): reach every linked
    # peer, or one named peer, and bring its user-scope MCP servers up to date.
    # A local op for the same reason ``definitions_sync`` is one — this device's
    # own relay being told to talk outward.
    "mcp_defs_sync",
    # The skill sync's on-demand half (``lop network skills push``), local for
    # the ``definitions_sync`` reason: this device's relay talking outward.
    "skills_sync",
    # The single-peer update's client half (meshupdate.py): a viewer asking ITS
    # OWN relay to ask a peer to move to this device's build. A local act by the
    # ``peer_*`` boundary rule — the peer-scope half is ``net_update``.
    "peer_update",
    # The client half of ``net_restart``: this device's relay asks one named
    # peer, then reconnects to verify the new instance rather than claiming an
    # accepted request restarted anything.
    "peer_restart",
)

#: The phases ``net_session_move`` carries (§1.3 of the build plan). Declared
#: next to the op tables because the AUTHORISER reads them: ``status``, ``ready``
#: and ``done`` must still reach a device that has already TOMBSTONED the id (the
#: §6.5 recovery — the destination asks the source what happened), and ``invite``
#: reaches the DESTINATION, which by definition does not own the id yet. See
#: ``authorizer.Authorizer._session_scope`` for the carve-outs.
MOVE_PHASES: tuple[str, ...] = ("status", "prepare", "ready", "done", "invite", "rollback")

#: Move phases the SOURCE must answer for an id it has already handed away. A
#: ``prepare`` is deliberately absent: preparing a session this device no longer
#: holds is exactly the double-writer INV-1 forbids, so the scope rule refuses it.
MOVE_PHASES_AFTER_HANDOFF: frozenset[str] = frozenset({"status", "ready", "done"})

#: Capabilities ``lop network member grant`` may add to a peer's LOCAL row.
#: ``admin`` is absent ON PURPOSE: admin is a role granted by an admin invite and a
#: human SAS step (``INVITE_ROLES``), and a one-line CLI verb that could mint one
#: would be a way round that ceremony. ``broker_credential`` IS grantable — it is
#: what ``credential share`` writes on the owner (§2.2) — but only by a device
#: whose own row holds ``admin``, which is the "stays admin-only" rule: the
#: capability is never in a non-admin ROLE, and only an admin may hand it out.
#: The ONE carve-out is the write-authorization set beside this table
#: (:data:`SELF_DECIDED_SCOPES`): the two onboarding scopes are what the
#: deciding device records in a PEER's row in its own record, so it needs no
#: admin row for exactly those.
#:
#: ``approve`` and ``unattended`` are grantable per member: no ``read``/``drive``
#: role carries them — the blanket ``admin`` role holds the full vocabulary — and
#: adding either to a non-admin role silently would widen every existing member
#: the day this table changed. They are the onboarding scopes the operator ticks
#: on the approval card ("grant: approve", "trust: unattended sessions").
#: ``approve`` gates who may ATTEMPT an allow; ``unattended`` gates a session
#: that starts with no card at all.
GRANTABLE_CAPABILITIES: frozenset[str] = frozenset(
    {
        "list",
        "view",
        "prompt",
        "steer",
        "stop",
        "slash",
        "delete",
        "move",
        "broker_credential",
        "approve",
        "unattended",
        # Per member, and no NON-ADMIN role carries it: adding ``update`` to
        # ``read`` or ``drive`` would widen every existing member of that role
        # the day this table changed. The blanket ``admin`` role holds the full
        # vocabulary by construction, as it does for every capability.
        "update",
        # Per member, on the RECEIVING device, and in no role (not even ``admin``):
        # see ``ROLE_CAPABILITIES`` and ``CAPABILITY_WORDS``.
        "workset_import",
    }
)

#: The capability names the DECIDING device may write into a PEER's row in its
#: OWN record without an admin row (F7). ``approve`` and ``unattended`` are the
#: onboarding scopes: trust decisions about THIS device's own files and sessions
#: ("may the
#: laptop start sessions on THIS box"), and every consumer resolves them from this
#: device's own member row per use (``relay.PeerLink.role_capabilities`` → the
#: authoriser chokepoint, the ``yolo`` create gate, the forwarded approval
#: challenge, the carried-auto engage). The design makes the receiver-side grant
#: the whole mechanism ("one node-side grant is sufficient",
#: ``mesh-remote-onboarding.md`` §2.8) and no wire op can write another device's
#: copy — so the blanket admin requirement in
#: :func:`relay.set_member_capabilities` left the deciding device itself unable to
#: record a decision it had already made with its operator (§3.3 step 9 runs the
#: grant on the node). Every capability outside this set keeps the admin-only
#: write rule; ``broker_credential`` and the role caps explicitly.
#:
#: ``workset_import`` (security-lead ruling on #4245, 2026-11-18) is the same kind
#: of decision: "may this peer send working files — repositories, branches,
#: uncommitted changes — into THIS device's home". It is checked here, against
#: the AUTHENTICATED source of a move (``workset_move.import_authorised``), never
#: on the sender, so the device the writes land on is the one that records it.
SELF_DECIDED_SCOPES: frozenset[str] = frozenset(
    {"approve", "unattended", "update", "workset_import"}
)

#: What each capability lets the peer DO, in words, for ``member grant/revoke``'s
#: human output. A capability name alone ("broker_credential") does not tell the
#: operator what they just allowed.
CAPABILITY_WORDS: dict[str, str] = {
    "list": "see this device's sessions",
    "view": "watch a session here",
    "prompt": "send prompts to a session here",
    "steer": "steer a running turn here",
    "stop": "stop a session here",
    "slash": "run slash commands in a session here",
    "delete": "archive or delete a session here",
    "move": "move sessions to or from this device",
    "broker_credential": "borrow this device's logins",
    "approve": "answer approval prompts for sessions here",
    "unattended": "start sessions here without approval prompts",
    # The words name the BOUND, not just the act (mesh-rolling-updates.md §2): a
    # capability row that only said "update this device" would read as an open
    # authority over the install, and the whole reason a standing grant is
    # defensible here is the narrowness below.
    "update": (
        "install a newer build here from this device's own update channel, or restart "
        "only this device's relay for recovery, when this peer asks"
    ),
    # Names the WRITES, not just the transfer: the grant lets a moved session's
    # repositories and changes be cloned and restored under this device's home.
    # Never implied by ``move`` (which moves only the conversation without it).
    "workset_import": (
        "send a moved session's working files (repositories, branches, uncommitted "
        "changes) into this device's home"
    ),
    "admin": "administer the network",
}

#: The capability each peer-scope op requires. ``None`` means "an authenticated
#: member at the current epoch, no capability needed" and exists for exactly one
#: op — ``net_bye``, the graceful teardown, which every member may always send.
OP_CAPABILITY: dict[str, str | None] = {
    "net_reconcile": "list",
    "net_catalog": "list",
    "net_member_list": "list",
    "net_epoch": "admin",
    # ``net_leave`` is ``list``: a member announcing its own departure is the
    # cheapest honest signal there is, and gating it higher would leave a
    # read-only member unable to leave cleanly.
    "net_leave": "list",
    # ``net_panic`` is ``list`` on purpose: any member that DETECTS a compromise
    # must be able to raise the alarm. The DoS that enables is bounded (it forces
    # a re-admit, it leaks and destroys nothing) and it is audited with the
    # sender's id; a suppressed alarm costs the network, a false one costs an
    # operator action. The rotation an ADMIN panic carries is adopted only from a
    # sender holding rotation authority (``relay.apply_epoch``), so a non-admin
    # frame can alarm but cannot choose a new epoch or secret.
    "net_panic": "list",
    # ``net_trust`` is ``admin``: the convergence round's one capability
    # vocabulary has no ``trust`` member, so re-admitting a network after a panic
    # is an administrative act rather than a capability of its own.
    "net_trust": "admin",
    "net_identity_rotate": "admin",
    "net_forward": None,  # resolved to the INNER op's capability; see effective_op
    # ``net_stream`` needs ``view`` to OPEN a pipe, and every frame written down
    # that pipe is resolved through INNER_OP_CAPABILITY at the receiving relay —
    # so a read-only member may open a stream and may not prompt through it.
    "net_stream": "view",
    "net_sync": "view",
    # ``view`` WIDENS NOTHING: ``net_sync`` above already serves this session's whole
    # ``scratchpad/`` tree and its referenced attachments to any view member, so one
    # file out of that same set is a narrower read of bytes the role already reads
    # (mesh-file-transfer.md, Decision 2). A drive-only pull is a one-row narrowing.
    "net_file_get": "view",
    # ``prompt`` (a drive member): a push WRITES into a session the owner is running,
    # and a drive member can already put content into one (a prompt with images). A
    # ``view``/``list`` member is refused by the chokepoint before the handler runs, so
    # a read-role push stages nothing (mesh-file-transfer.md, Decision 2).
    "net_file_put": "prompt",
    # ``view`` WIDENS NOTHING either: the listing is metadata of the journal ``net_sync``
    # already serves a view member, and every byte still goes through ``net_file_get``.
    "net_session_files": "view",
    # ``view`` is the TRANSPORT row only: every phase also needs the owner's live
    # P1 file-device approval for this exact requester key and native account,
    # plus P2's transcript proof. A view member without that approval is refused.
    "net_mentioned_file": "view",
    "net_broker": "broker_credential",
    "net_session_lifecycle": "delete",
    # ``view``, the same row the stream plane's ``acknowledge_attention`` carries
    # (see :data:`INNER_OP_CAPABILITY`): clearing the OWNER's own read receipt is
    # a session-scoped write whose narrowest words are viewing — the
    # 36-character completion token is what bounds who may do it, not the
    # capability — and it deletes nothing, so the ``delete`` row its lifecycle
    # sibling holds would be false about it.
    "net_session_receipt": "view",
    "net_session_move": "move",
    # The three the mobility design adds (§2.2): creating a session IS a prompt
    # (it admits one), warming a cold one is a read, and the kill switch is its
    # own capability.
    "net_session_create": "prompt",
    # ``prompt``, the create's own row: only a member that may create may ask what
    # its create made, and the answer is scoped to keys that member sent.
    "net_session_create_lookup": "prompt",
    "net_session_engage": "view",
    "net_session_stop": "stop",
    # ``stop``, the legacy stop's own row, and deliberately NO new capability or
    # grant: the idle-only stop is strictly weaker than what ``stop`` already
    # authorises (it can only end an owner that latches itself idle, and never
    # signals), so every member who may stop may do this, and a ``read`` member is
    # refused at the authoriser's chokepoint exactly as for ``net_session_stop``.
    "net_session_stop_idle": "stop",
    # ``view``, and the conservative end of the choice for the same reason the
    # three above it record theirs: a member that may WATCH a session here may
    # read the bytes its runtime would have served anyway. It adds no new
    # authority — the same rows already cross the wire whenever a runtime is warm
    # — and it writes nothing on either device, so ``prompt`` (which would let a
    # viewer start a turn) is broader than the act needs.
    "net_session_history": "view",
    # ``view`` for the reason the row above records: a peek reads the same
    # journal bytes ``net_session_history`` already serves, through bounded
    # readers, and writes nothing on either device.
    "net_session_peek": "view",
    # ``admin``, and the conservative choice is deliberate. Installing a
    # definition writes DURABLE, install-wide state on the receiving device and
    # changes what every FUTURE session there resolves by name — which is
    # broader than the one conversation a ``prompt``-level caller asked for. The
    # vocabulary has no ``configure`` member, and ``admin`` is what
    # ``net_identity_rotate`` and ``net_trust`` already use for "a change to
    # this install", so a role that may not re-admit a network may not rewrite
    # its agents either. A ``drive`` peer is therefore told, in words, that the
    # definition could not be sent and why — never silently sent with the
    # create and dropped.
    "net_definitions": "admin",
    # ``list``, the same least authority ``net_catalog`` needs. The op READS
    # this device's own install facts — the operator anchor's level, the global
    # git identity, the user-scope mcp.json and the credential rows behind its
    # servers, the configured default model — and answers names only (never
    # credential material; ``readiness.py`` carries the sanitisation). None of
    # those files is readable only to root or to the daemon, so a member that
    # may look at this device's catalogue may look at its readiness too.
    "net_readiness": "list",
    # ``list``, the least authority there is: the frame's authority is the
    # operator's ES256 signature verified against this device's ROOT-OWNED anchor
    # (``network/operator_binding.py``), never the sender's role, and the only
    # write is a 0600 cache of that self-verifying proof, re-verified on use.
    "net_operator_binding": "list",
    # ``admin``, the same decision as ``net_definitions`` and for the same
    # reason: installing a server writes DURABLE, install-wide state that can
    # spawn commands for every FUTURE session, which is broader than any one
    # conversation. A ``drive`` peer is told, in words, that the row could not
    # be sent and why — never silently dropped.
    "net_mcp_defs": "admin",
    # ``admin``, the definitions decision: a skill is durable install-wide
    # instruction text every FUTURE session on the receiver may load, broader
    # than any one conversation.
    "net_skills": "admin",
    # Memory changes durable all-scope state, shared only with peers already
    # authorised by this receiver to rewrite agents/MCP definitions.
    "net_memory": "admin",
    # ``update`` — the receiver-side grant (mesh-rolling-updates.md §2). NOT
    # ``admin``: the grant is per member and governs THIS device's own install,
    # which is the same class as the two onboarding scopes, not a change to the
    # network. It is the only capability in this table whose holder is decided
    # by the RECEIVING device's own member row — a refusal is how the origin
    # learns the grant is absent (``not_authorised``), quoted by name into the
    # ``no_grant`` skip.
    "net_update": "update",
    # Relay recovery is the same receiver-side, self-decided lifecycle grant as
    # an update, not ``admin`` (a network decision) or ``stop`` (one session).
    "net_restart": "update",
    "net_bye": None,
    "ping": "list",
}

#: The capability each SESSION-plane op needs when it arrives wrapped in
#: ``net_forward``. Every ``ControlOp`` name must appear here, which is what
#: makes "a new op cannot be added without deciding who may call it" true; the
#: totality test fails by name.
#:
#: Two of these are judgement calls the design left open, resolved toward the
#: CONSERVATIVE end and recorded here so a reviewer can disagree with a reason:
#: ``variables`` (the live eval-kernel namespace) and ``complete_aside`` (an
#: authoritative off-record provider request) are ``prompt``-level, because both
#: spend the peer's context or mutate its live state; ``resume_session`` (rebind
#: the runtime to another transcript) and ``new_conversation`` are ``prompt`` and
#: ``stop`` respectively, because a peer must not be able to silently repoint a
#: session that is mid-turn — a viewer that owns the session tree enough to
#: resume another conversation is driving it, so ``prompt``/``stop`` bound the
#: damage without inventing a capability the spine does not name.
INNER_OP_CAPABILITY: dict[str, str] = {
    # prompt — "start/continue a turn, answer an approval or an ask"
    "prompt": "prompt",
    "approval_answer": "prompt",
    # Local-desktop location fix/cancel answers or cancels a permission prompt,
    # the same act as ``approval_answer`` — hence ``prompt`` at the relay seam
    # (a row-less op is refused ``unknown_op`` and closes the viewer's stream).
    # This row gates ONLY the relay seam: inner admission stays in the session
    # runtime's own location-authority gate (``_location_authority_admitted``),
    # which demands the spawner's RAM capability proof or an already-proven
    # local connection, never admits ``*_local`` by courier HMAC alone, and
    # refuses every other caller with ``operator_authority_required`` (prompt
    # stays parked, socket stays open). The local attach client also strips
    # the RAM proof field before sending, so mesh callers cannot inject it.
    "location_provide_local": "prompt",
    "location_cancel_local": "prompt",
    # THE MATERIAL A REMOTE ALLOW IS MADE FROM (remote-onboarding §2.8). The
    # challenge is what a surface SIGNS with, so the member that may ask for one
    # is the member that may ATTEMPT an allow on this device — hence ``approve``,
    # a capability name of its own rather than ``prompt``: a viewer able to send
    # prompts must not thereby be handed signing material. This row is what the
    # RELAY checks; the runtime still refuses a signature-less allow, and the
    # signature decides admission. It replaces the deliberate absence this table
    # recorded before slice (a) — see the tail note below.
    "operator_challenge": "approve",
    "ask_answer": "prompt",
    # The QUEUED ask's three verbs (asks/, design ``docs/design/ask-nonblocking.md``
    # §2.4). ``ask_respond`` is the blocking ``ask_answer`` verb under its new
    # name — answering an ask is the same act either way. ``ask_decline`` and
    # ``ask_dismiss`` are the same act's two refusals ("the agent is told" and
    # "no reply was sent"), so they ride the identical capability: a relayed
    # viewer able to answer an ask one way must not be refused the other two,
    # or the op family is half-broken over the relay — which is exactly what
    # happened while these three had no row and fell to the refuse-closed
    # default (review round 1, BLOCKER 1).
    "ask_respond": "prompt",
    # ``bridge_decide`` is the queued ask's answering verb for a screened org
    # request (Team Bridge H5c): the human's approve/deny, sent by the surface
    # that owns the card. Same act as ``ask_respond`` and the same capability —
    # the relayed viewer that may answer an ask is the one that may answer this
    # one, and without a row it refused-closed (which is how this table was
    # found to be missing it: tests/unit/network/test_stream_op_gate.py).
    "bridge_decide": "prompt",
    # ``ask_revise`` rides the SAME capability as its three siblings: a surface
    # that may answer an ask one way must not be refused the amend window for it.
    # That is the argument that put the other three rows here, and it applies
    # unchanged to the fourth — the alternative is a relayed viewer whose answer
    # can be given but never revised.
    "ask_revise": "prompt",
    "ask_decline": "prompt",
    "ask_dismiss": "prompt",
    "set_model": "prompt",
    "set_effort": "prompt",
    # A sign-in moving a session off a model it can no longer run. It lands on the
    # SAME capability as ``set_model``, the local verb with the identical effect:
    # anyone who may choose this session's model may also repair it onto the
    # default the user just made reachable, and the owner re-checks every term
    # (selection unchanged, idle, old provider still stranded, new one accessible)
    # before applying anything.
    "rehome_if_current": "prompt",
    "new_conversation": "prompt",
    "complete_aside": "prompt",
    "peer_message": "prompt",
    # ``peer_set_model`` is main's newer sibling of ``peer_message`` (a peer
    # switching THIS session's model over the control frame, added after this
    # table was written). It lands on the SAME capability as its two nearest
    # rows: ``set_model``, the local verb with the identical effect, and
    # ``peer_message``, the peer verb beside it. Without a row it is refused
    # closed on the relay's inner-frame path (``unknown_op``), which is how a
    # peer's switch would fail rather than how it would be authorised.
    "peer_set_model": "prompt",
    "variables": "prompt",
    # steer
    "steer": "steer",
    "recall_steer": "steer",
    # stop — "abort, cancel, stop (the kill switch), retire_if_pristine"
    "abort": "stop",
    "cancel": "stop",
    # The post-turn job rail's ONE mechanism (video programme §2.2, contract
    # §4.1): cancel ONE background job by id, landing on the same engine call
    # ``jobs op='cancel'`` makes. ``stop`` — the same family as ``cancel``
    # directly above: stopping a job this session started is a stop of its
    # work, not a change to the install (``admin``) nor a driver's choice of
    # what it runs (``prompt``); a member that may stop the session may stop
    # one of its jobs. Load-bearing even though the v1 relay mounts no
    # rendered control: the design's delegated-surface carrier rides the
    # mesh, and without a row ``net_forward`` refused the op closed (review
    # round 1, R1-1).
    "job_cancel": "stop",
    "stop": "stop",
    "retire_if_pristine": "stop",
    "resume_session": "stop",
    # slash
    "slash": "slash",
    # view — reading the session
    "snapshot": "view",
    "profile_action_status": "view",  # Identity-bound read only; never activation authority.
    "watch": "view",
    "unwatch": "view",
    # list — liveness only
    "ping": "list",
    # THE OPS A REAL VIEWER SENDS THAT ARE NOT IN ``ControlOp`` (mesh slice V).
    # The totality test above keys on the ``ControlOp`` literal, but the runtime's
    # dispatch serves more than that literal names — the payload ops an
    # ``AttachedSession`` issues on every bind and every routed slash. Without a
    # row here the relay refused each one ("has no capability decision"), so a
    # remote viewer could prompt but could not page history, sync its canonical
    # state, or run one routed slash command (`/rename`, `/model`, `/goal` all
    # travel as ``slash_result``). Measured over two real relays with a real peer
    # Session. Each is the NARROWEST capability already covering its effect, and
    # an op NOT listed here is still refused — ``_accept_stream_frame`` answers
    # ``unknown_op`` for a missing row (relay.py, "has no capability decision").
    #
    # Every op here acts on the session the STREAM is bound to: the frame carries
    # no session id of its own, and the peer relay's dial is to that one runtime's
    # socket (``_session_scope`` authorised the id at ``stream_open``).
    #
    # view — reads, and presence hints; none mutates the conversation.
    "frontend_sync": "view",  # the canonical state the welcome already carries
    "history_page": "view",  # older transcript pages; `view` already streams them live
    "job_trajectory": "view",  # a background job's own transcript page, read-only
    "watch_job": "view",  # subscribe to a job's events; no effect on the job
    "unwatch_job": "view",  # the matching unsubscribe
    "viewer_watch": "view",  # "someone is displaying this" — residency hint only
    "desktop_watch": "view",  # the desktop's presence lease — same hint, other surface
    # A GRANTABLE WITHDRAWAL, and the decision is on the merits rather than on
    # symmetry with the row above it. ``desktop_withdraw`` is the desktop's own
    # "the pane left, for real" signal, added to the runtime by
    # ``session/attached.py::withdraw_desktop_watch`` — which REFUSES every other
    # surface in words ("only a desktop viewer can withdraw a desktop lease") and
    # is called when the bridge's last live watch lease for THIS session has run
    # out (``server/utils/desktop_sessions.py::_withdraw_last_lease``). It is the
    # withdrawal half of the ``desktop_watch`` lease: same connection, same hint,
    # and main deliberately gave it its own op because no ``desktop_watch`` shape
    # can carry it (every accepted beat renews the memory, ``(False, False)``
    # included, so withdrawing is the only way to LOWER the answer).
    #
    # REACHABLE FROM A REMOTE DESKTOP SURFACE, which is why this is a decision
    # rather than a formality. ``session_dial.dial_owner`` authenticates as
    # ``client: "attach"`` and forwards the VIEWER's own fields, ``surface``
    # among them (``dial.py`` AUTH_FIELDS; ``projection.py`` sets
    # ``auth["surface"] = "desktop"`` for a desktop surface and already requires
    # ``DESKTOP_WATCH_CAPABILITY`` of one). So the mesh's dial lands on the owner
    # as ``kind == "attach", surface == "desktop"`` and passes the runtime's own
    # shape gate for this op exactly as its ``desktop_watch`` beats pass it. The
    # branch supports that surface on purpose; the table must not contradict it.
    #
    # THE EFFECT IS A PRESENCE HINT AND NOTHING ELSE. It clears the session-scoped
    # ``_desktop_attach_seen`` memory and this connection's lease, which
    # ``attached_surfaces()`` alone reads for the model-facing answer — no
    # transcript, no durable state, no action, no credential. ``view`` ("watch a
    # session here") is the narrowest capability whose words cover a viewer ending
    # its own announcement that it is watching, so this is the same call the
    # ``event_mute``/``event_unmute`` pair two rows down already records: a pair
    # split across two decisions leaves the viewer unable to say the thing the
    # other half depends on.
    #
    # THE COST, RECORDED RATHER THAN GLOSSED (the ``acknowledge_attention`` row
    # below sets this precedent). The memory is SESSION-scoped, not per-connection,
    # so a remote desktop viewer's withdrawal also clears the fact for the owner's
    # own surfaces, and the model can read "no interface is attached" while the
    # operator's local pane is mounted. That falsehood is bounded by the local
    # bridge's own next beat, which renews it, and by the same 45 s TTL — it is a
    # hint's worth of churn, corrected rather than durable.
    #
    # WHAT REFUSING WOULD COST, and this is what settles it. A missing row is not a
    # dropped hint: ``_forward_stream_frame`` (relay.py) writes the ``unknown_op``
    # error back and CLOSES the stream. ``session/attached.py``'s ``_dial`` REPLAYS
    # this op on the fresh connection whenever a recorded withdrawal exists or the
    # recorded lease is not live, so the refusal would land on the stream that
    # re-dial had just opened — the viewer's own reconnect would kill itself, and
    # every reconnect after it, rather than costing one hint. A view-only
    # member holding ``desktop_watch`` may say "I am showing this"; to withhold
    # its matching "I have stopped" would gag a signal it already holds the
    # authority to send.
    "desktop_withdraw": "view",
    # event_mute and its UNMUTE are a PAIR and must never be split across two
    # decisions. Both do the same thing to the same connection — ``event_mute``
    # stops delta-grade frames on THIS one, ``event_unmute`` resumes them — so
    # the narrowest capability covering either covers both. Round 1 shipped the
    # mute alone, and the omission was worse than a refused optimisation:
    # ``_forward_stream_frame`` (relay.py) writes an ``unknown_op`` error back
    # and CLOSES the stream, so a viewer that parked its event controller and
    # unparked it lost the whole session stream, silently and one-way.
    # Reachable from a real viewer, not in theory: ``EventController.set_parked``
    # → ``AttachedSession.set_event_mute`` → ``RemoteSessionClient`` → this op,
    # and the runtime advertises ``EVENT_MUTE_CAPABILITY`` unconditionally
    # (session/runtime/server.py ``_welcome_frame``). The pair is pinned by
    # ``tests/unit/network/test_stream_op_gate.py``, which derives the ops a
    # viewer sends from ``mobile/attach_client.py`` rather than listing them —
    # the hand-written list is what missed this row.
    "event_mute": "view",  # stop sending THIS connection deltas; affects nobody else
    "event_unmute": "view",  # the matching resume, on the same connection
    # ``view``, and for the same reason as the mute pair: the op writes ONE
    # number onto the SENDING connection's own record (``conn.tui_input_at_ms``,
    # session/runtime/server.py), so it changes nothing any other viewer or the
    # owner's own state can observe. It carries no content either — an epoch
    # millisecond and nothing else, because the ladder asks only "is the
    # operator here NOW" — so ``view`` (the capability that already opens this
    # stream) is the narrowest word that covers it, and no narrower row exists.
    # Without this row the relay refused it closed, and the stream with it
    # (test_stream_op_gate.py found it: R6-1's ``activity`` had no decision).
    "activity": "view",  # this connection's own input freshness; timestamp only
    # session-scoped WRITE, not a per-viewer mark: it clears the OWNER's own
    # attention state (serving.py ``acknowledge_attention`` →
    # ``Session.acknowledge_attention``), and the runtime then pushes the new
    # state to EVERY viewer (server.py ``_schedule_push``) — so one peer's
    # viewer clears the mark the owner's desktop is showing. ``view`` is the
    # narrowest capability whose WORDS cover that (the 36-character completion
    # token is what bounds who may do it, not the capability), and the row says
    # so rather than claiming a local-only effect. Round 1's comment claimed a
    # per-viewer mark the op does not have.
    "acknowledge_attention": "view",  # clears session-scoped attention for every viewer
    # slash — the authoritative slash seam. The owner's own dispatch decides what
    # each command does and refuses the terminal-only ones
    # (serving.py ``run_slash_authoritative`` / ``slash``: "terminal-only here").
    #
    # ``slash`` IS NOT THE WHOLE STORY FOR EVERY VERB: three of the commands the
    # owner's dispatch answers with a real ACTION — ``/archive``, ``/unarchive``
    # and ``/delete`` — produce exactly the effect ``delete`` is reserved for
    # (``OP_CAPABILITY["net_session_lifecycle"]``, ``CAPABILITY_WORDS["delete"]``),
    # so they are gated on ``delete`` at the point where the verb is chosen.
    # See :data:`DELETE_SCOPED_SLASH` for why that gate cannot live in this
    # table: the table authorises the SEAM, and only the dispatch knows which
    # verb travelled down it.
    "slash_result": "slash",
    # prompt — session-scoped WRITES. The threshold is design §3.3: a member that
    # may prompt can already make the agent (which has a shell) do each of these.
    #
    # fork_snapshot copies THE STREAM'S OWN session into a new id on the OWNER's
    # store and returns only ``{fork_id, parent_id, busy, incomplete}``
    # (session.py:6012 ``Session.fork_snapshot``; server.py:5917 refuses any frame
    # field but ``message``, so no other session or path can be named). It exposes
    # no content the stream's `view` does not already carry, and the fork stays on
    # the owner, readable only through that owner's own authorisation.
    "fork_snapshot": "prompt",
    # credential / mcp_credentials are WRITE-ONLY toward the owner: they carry a
    # value IN and return only names and outcomes, never material. Proof:
    # session/credential_ops.py:59/:66 (``list``/``names`` → key names and a
    # source label), :81 (``persist`` → key + outcome sentence), the ``store`` arm
    # (→ key + replaced); mcp/credentials.py:129-130 (``store_credentials`` →
    # ``saved_ids``/``failed_ids``/``code``); serving.py ``credential_op``'s
    # docstring ("The value is never logged, never journalled, and never
    # returned"). Borrowing a token FROM the owner is a different act and needs
    # ``broker_credential`` (the credentials slice); nothing here reads one out.
    "credential": "prompt",
    "mcp_credentials": "prompt",
    # record_shell appends a `! cmd` receipt row to the transcript (a turn-shaped
    # write); adopt_aside adds an aside's turns to the conversation.
    "record_shell": "prompt",
    "adopt_aside": "prompt",
    # register_secret_redaction accepts ONE value and adds it to the owner's
    # redaction set — it only makes the owner scrub more; it returns ``True`` and
    # nothing is read back (serving.py:1205 ``register_secret_redaction``: "never a
    # credential, never an announcement, never a log line").
    "register_secret_redaction": "prompt",
    # stop — ends work or ends the runtime.
    "cancel_subagents": "stop",  # the second-Esc path: cancels this session's children
    # retire_now / refresh_if_idle CANNOT INTERRUPT WORK IN FLIGHT: both go
    # through ``RuntimeServer._retire_for`` (server.py:5540), which asks the
    # handle's own idle predicate (``may_refresh``) first and answers
    # ``kept: <reason>`` for a busy runtime (server.py:5569) — a wrong "retire"
    # costs a cold start, never a turn. ``retire_now {exclusive}`` additionally
    # refuses while another viewer is attached.
    "retire_now": "stop",
    "refresh_if_idle": "stop",
    # ``queue_move`` is ``retire_now`` DEFERRED (mesh slice (d), the queued
    # move): it installs a durable intent that retires this runtime at the next
    # turn boundary — the actor that may retire NOW may certainly schedule the
    # same retirement for later, and the frame is the source relay's follow-
    # through of a move the source already accepted (the relay holds the queue
    # record and names the destination on the frame). Same authority as the
    # immediate verb beside it; without a row the relay refuses it
    # ``unknown_op`` and CLOSES the stream, which would break the intent's
    # re-delivery after a runtime restart — the one property (idempotent
    # re-arm) the queue exists for.
    "queue_move": "stop",
    # TURN SUPPLEMENTS ("Highlights", memo §2.7): the lazy read and the three
    # controls an ``AttachedSession`` facade sends once the two-half
    # ``supplements-v1`` gate admitted it. All four need rows or a real
    # viewer's stream dies on them: ``_forward_stream_frame`` refuses an op
    # with no decision AND CLOSES the stream, and the READ rides the mount
    # path (``_request_supplement_reads``), so a missing row would kill a
    # viewer's whole session stream over a cosmetic read.
    #
    # Each value is the narrowest capability already covering its effect, the
    # row-per-effect rule this table states above. ``supplements_for`` is
    # ``view`` — it reads the session's own journal rows (the
    # ``history_page``/``job_trajectory`` class). ``supplement_cancel`` is
    # ``stop``: "cancel" is listed in that capability's own words, and
    # ``cancel_subagents`` is the same verb one family over — cancelling this
    # session's own background work. ``supplement_steer`` is ``steer`` (it
    # injects the instruction the next attempt runs with).
    # ``supplement_restart`` rides ``steer`` too: a steer already cuts the
    # in-flight attempt and starts version + 1, so a surface that may perform
    # the stronger act cannot be refused the retry with the previous
    # instruction — the ``queue_move`` rule ("the actor that may retire NOW
    # may certainly schedule the same retirement for later").
    "supplements_for": "view",
    "supplement_cancel": "stop",
    "supplement_steer": "steer",
    "supplement_restart": "steer",
    # THE OPERATOR→SUBAGENT FAMILY (docs/SUBAGENT_COMPOSER.md §3.3): five
    # job-addressed ops on the PARENT runtime that act on ONE of its children.
    # The rule for every row is the same, and it is the rule the parent's own
    # verbs already follow: a peer may never do THROUGH a child what it could
    # not do to the parent with the equivalent verb, so each child op rides
    # EXACTLY the capability of its parent-level sibling — never a weaker one,
    # and never a new name. Without these rows the whole family refused closed
    # (``unknown_op``) on ``net_forward``, which the totality test named
    # (``test_every_control_op_has_an_inner_capability``, merge-gate run
    # 46644179023): reachable from every local surface, unreachable over a peer
    # link. The runtime arm (session/runtime/server.py ``_CHILD_RECEIPT_OPS``)
    # stamps a forwarded ``child_input`` with the CONNECTION's ``owner_typed``/
    # ``mesh_origin``/``input_surface`` exactly as ``prompt``'s arm does, so the
    # row the child receives carries the peer's taint, not the parent's (§8).
    #
    # ``child_input`` is ``prompt`` — the sibling of ``prompt``: operator-grade
    # input that starts or continues the child's turn. Its ``delivery`` modes
    # (steer/queue/both) are the parent ``prompt``'s own busy-send vocabulary,
    # authorised on ``prompt`` there too, so the row sits at the parent's
    # tier rather than inventing a split. Deliberately NOT weaker although a child
    # is "smaller" than the parent: ``resume: true`` RELAUNCHES a settled child
    # on its stored transcript and ``model`` picks what it runs on, which is
    # the same act as prompting the parent into spawning a subagent — a member
    # that may do that may do this, and one that may not must not reach it one
    # family over.
    "child_input": "prompt",
    # ``child_set_model`` is ``prompt``, the tier of ``set_model``/``set_effort``
    # /``peer_set_model`` — the parent verbs with the identical effect (choose
    # what a runtime runs on and at which effort rung); the model/effort pair
    # is validated by the parent's own switch before anything is applied.
    "child_set_model": "prompt",
    # ``child_recall`` is ``steer``, mirroring ``recall_steer``: it unsends ONE
    # queued steering row from the child by ``command_id`` — the same act, one
    # level down, and no stronger than the steer it withdraws.
    "child_recall": "steer",
    # ``child_pause`` is ``stop``, mirroring ``job_cancel``/``cancel_subagents``
    # (the same child, stopped the non-resumable way): pausing a child ends its
    # work in flight, which is ``stop``'s own word — not a driver's choice of
    # what it runs (``prompt``). A pause is RESUMED only through ``child_input
    # {resume: true}``, which sits on ``prompt`` above, so a ``stop``-only
    # member cannot bounce a child.
    "child_pause": "stop",
    # ``child_status`` is ``view``: a read-only snapshot of ONE child (status,
    # paused/streaming/queued/input_ready, model label, effort and its ladder,
    # ``session_id``) — the same fields the roster rows ``frontend_sync`` and the
    # mobile projection already carry at ``view`` (``frontend_state._with_lineage``,
    # ``mobile/projection.py`` ``composer_facts`` fold), plus the per-model effort
    # rungs and audio flag, which are catalogue facts about the model, not
    # about the operator. It names no transcript content (``job_trajectory``,
    # also ``view``, is the read for that) and mutates nothing.
    "child_status": "view",
    # AN OP WITH NO ROW IS REFUSED WHEN FORWARDED, and that is the
    # deliberate-absence mechanism this table used for ``operator_challenge``
    # until slice (a): "it produces material a surface uses to SIGN as the
    # operator, and no capability in the transport's set grants a peer that
    # authority." The row above now admits it on ``approve``, because a remote
    # ALLOW cannot be made AT ALL without a challenge crossing the mesh for a
    # signature. What keeps the original concern closed is admission rather
    # than transport: the signature is verified locally against the anchor,
    # challenges are single-use and count-bounded, and a member without
    # ``approve`` cannot be handed one. A future op that mints signing material
    # gets the same decision explicitly, here or nowhere.
}


#: The routed slash commands whose EFFECT the peer vocabulary already reserves
#: for ``delete``.
#:
#: ``/archive``, ``/unarchive`` and ``/delete`` write the OWNER's archive index
#: and its session store — the same acts as ``net_session_lifecycle``
#: (``OP_CAPABILITY["net_session_lifecycle"] == "delete"``, whose words are
#: "archive or delete a session here"). They reach the owner as ROUTED slash
#: commands, and every carrier of those is authorised on ``slash`` — a ``drive``
#: role holds ``slash`` and ``delete`` is not part of it. So over the mesh, a
#: member that may not take the lifecycle lane could take the same action through
#: a routed slash command, and the only thing that ever refused it was the
#: owner's LIVE-LEASE guard — which a session whose writer has exited does not
#: have.
#:
#: TWO CARRIERS, ONE RULE. ``slash_result`` returns a typed receipt and ``slash``
#: renders one; both are admitted on ``slash``, so a gate on either alone leaves
#: the effect one door over. Round 1's first fix sat on ``slash_result`` only, and
#: a ``drive`` member's imaged ``{"op": "slash", "command": "archive"}``
#: still archived the owner's session — measured over two real relays.
#:
#: WHY THE GATE IS NOT A TABLE ROW. ``INNER_OP_CAPABILITY`` authorises the SEAM:
#: the frames that arrive are ``slash_result`` and ``slash``, and every routed
#: command travels under them. Which VERB was typed is only known at the dispatch
#: that chooses it, so the check belongs there — held here, beside the vocabulary
#: it reads, because THREE hosts answer this way (``ServingSessionHandle`` in
#: ``session/runtime/serving.py``, ``OperatorApp`` in ``tui/app.py``, and
#: ``TuiSessionHandle`` in ``mobile/tui_handle.py``, whose carrier runs the line in
#: the owner's own terminal rather than reaching a dispatcher at all) and a second
#: copy of the set is free to drift on one host alone. Round 2 found that the
#: terminal carrier cannot be closed by naming effects at all — it reaches the
#: terminal's WHOLE local verb set, ``/move --to`` and ``/exit`` included — so round
#: 3 replaced the naming with a LANE decision (``/move`` and friends go to the typed
#: dispatcher, which has no branch for them, rather than to a refusal list:
#: :func:`may_run_slash_in_the_owners_terminal`). This set stays what the three
#: ROUTED hosts check, and what the terminal carrier checks for a delete-scoped verb
#: before letting a capable member run it there.
DELETE_SCOPED_SLASH: frozenset[str] = frozenset({"archive", "unarchive", "delete"})


def may_run_delete_scoped_slash(locality: str | None, capabilities: frozenset[str] | None) -> bool:
    """Whether a client at ``locality`` holding ``capabilities`` may run one.

    A LOCAL client is a process on this machine asked by its own user — the pane
    that owns its own gate — and is allowed, the same way the approval gate
    treats a caller whose ``may_loosen`` it can answer for itself. A RELAYED
    client is allowed only if the CONNECTION proved ``delete``: these verbs
    archive or delete a session on THIS owner, so a member the lifecycle lane
    refuses must not reach the same effect down this one.

    ``None`` is "the caller has not said", and it FAILS CLOSED — the direction
    the ``may_loosen`` default takes one call over, and the only safe reading of
    "unknown authority" for a verb that writes the owner's store. ``None`` covers
    BOTH the locality and the capability, because a caller that forwarded one and
    not the other has told us nothing it can prove. Any locality that is not
    ``"local"`` is treated as relayed for the same reason: a gate whose default is
    "allow" is not a gate, which is the property every forgotten forward in this
    slice has violated so far.
    """
    if locality == "local":
        return True
    return "delete" in (capabilities or frozenset())


def delete_scope_refusal_sentence(command: str) -> str:
    """The ONE sentence both slash hosts give for a delete-scoped verb refused.

    Written once because both hosts need it and neither may drift: a session is
    owned either by a detached runtime (``ServingSessionHandle._slash_result``)
    or by the TUI (``OperatorApp._slash_result``), a follower may reach either,
    and the two refuse the SAME act — so the receipt has to read the same
    whichever host answered, the rule this repo keeps for every host pair.

    It names the capability and no remedy on purpose: neither host can see who
    the operator is or which device would have to grant it, and a viewer told to
    ask for something it cannot name has been handed a task instead of a fact.
    It also says what the CONNECTION did not resolve rather than what it holds,
    because the callers refused here are not all mesh members: the phone sends
    ``locality="remote"`` with no capability set at all, so a sentence claiming it
    "holds 'slash' without 'delete'" would be false about the caller it is told to
    (agent review round 3, R3-4).
    """
    return (
        f"/{command} archives or deletes a session on this machine, which needs the "
        "'delete' capability. This connection did not resolve it, so the command was "
        "refused and nothing was changed."
    )


def delete_scope_refusal(
    command: str, locality: str | None, capabilities: frozenset[str] | None
) -> str | None:
    """The ONE refusal for a delete-scoped verb this connection may not run.

    ``None`` means "may run". The three routed hosts ask this and wrap the sentence
    in their own shape (a ``SlashResult`` for the two dispatchers, a receipt for the
    terminal carrier), which is why the decision and the words live here and not in
    each host: they were copied into three places in round 1, and R2-5 asked for one.

    A RELAYED caller with NO capability set fails closed here, and that half is not
    implied by the locality half — ``capabilities=None`` means "not said", not
    "said none", and both refuse. Round 3's review found the surviving mutation on
    exactly this asymmetry, so see the cells in ``test_stream_op_gate.py`` and
    ``test_serving.py`` that pin it.

    ``command`` must already be the registry PRIMARY name. This module is
    stdlib-only by contract — ``cli.py`` imports the network package for every
    ``lop`` invocation, ``--version`` included — and ``slash_commands`` pulls in the
    TUI's autocomplete tables, so alias resolution stays with the caller. Every
    host resolves first (round 1's review verified that for the routed carriers).
    """
    if command not in DELETE_SCOPED_SLASH:
        return None
    if may_run_delete_scoped_slash(locality, capabilities):
        return None
    return delete_scope_refusal_sentence(command)


def unattended_fallback_notice(peer: str = "") -> str:
    """The notice a create carries when its IMPLIED unattended request was refused.

    THE FALLBACK'S SENTENCE, written once because two surfaces produce it — the
    CLI's ``network sessions --create`` and the desktop's ``create_on_peer`` — and
    they must not drift (the rule ``delete_scope_refusal_sentence`` states for its
    own pair). It exists because the request it explains was IMPLIED: the origin's
    ``tool_approval_mode: auto``, not an explicit ask. An implied request that
    dead-ended in a failed create would make an unattended send the one thing
    unattended cannot do, so the create falls back ATTENDED and this sentence says
    what that means: this conversation asks, here is how its cards are answered,
    and here is what the grant it names actually changes.

    THE GRANT'S TRUE SCOPE (design round 1, D1/D5). ``unattended`` is a
    create/move-time carry, not a live switch: the fallback's create runs without
    ``yolo``, so the receiver stamps the session attended (``stamp.unattended =
    False``, ``relay._op_session_create``) and the carried-auto construction
    needs that stamp — a grant made AFTER this refusal governs FUTURE sends from
    this device and cannot quiet the conversation this notice is attached to. The
    sentence must not imply otherwise, or an operator who makes the grant
    expecting THIS session to go quiet is surprised — exactly the failure the
    round-1 review named.

    THE REMEDY IS THE REFUSAL'S OWN VERB AND NOUN ("approve setup for <device> in
    the Mesh tab", ``relay._op_session_create``), because it IS that refusal's
    remedy: one grant, made once, on the device that would run the session — and
    the location is said out loud ("in the Mesh tab on <device>") because the
    reader is on the REQUESTER's machine and must not have to infer whose tab
    (design round 1, D4). Two surfaces sending the operator to two different
    places would be worse than either sentence alone.

    ``peer`` is the device as the REQUESTER typed it (a name or an id); empty
    falls back to the description the refusal uses for an unnamed device.
    """
    named = str(peer or "").strip()
    if named:
        subject = f"{named} has not granted"
        remedy = f"approve setup for {named} in the Mesh tab on {named}"
    else:
        subject = "the device that would run the session has not granted"
        remedy = "approve that device's setup in the Mesh tab on that device"
    return (
        f"created attended: {subject} this device 'unattended', so this "
        "conversation will ask for approvals there — answer its card from an "
        "attached viewer, or from a device its operator has granted 'approve'. "
        "The grant covers future sends from this device, not this conversation: "
        f"its operator makes it — {remedy}."
    )


#: The slash commands a RELAYED connection may run through the ONE carrier that
#: types the line into the OWNER's own terminal.
#:
#: WHY A LIST AT ALL, WHEN EVERYTHING ELSE IS ROUTED. The other carriers answer
#: from a dispatcher whose verb set is known and gated per verb (``slash_result`` →
#: ``ServingSessionHandle._slash_result`` / ``OperatorApp._slash_result``). This
#: carrier is different in kind: it hands the line to the owner's LOCAL command
#: dispatch (``OperatorApp._run_slash_command``), where the verbs are the
#: terminal's own — ``/exit`` ends the owner's app, ``/update`` rebuilds its
#: install, ``/resume``/``/new``/``/clear`` drive its session store, and
#: ``/move <id> --to <device>`` hands a session's custody to another device or
#: copies its whole transcript there with ``--keep``. That set is not enumerable
#: from here and it grows, so a denylist is always one round behind: naming three
#: verbs closed three verbs, and the fourth was a review's blocker.
#:
#: SO A RELAYED COMMAND THAT IS NOT LISTED HERE GOES TO THE TYPED DISPATCHER
#: rather than being refused (:func:`may_run_slash_in_the_owners_terminal` decides
#: which lane a command gets). That is what keeps the operator's PHONE working: the
#: phone composer sends every typed ``/…`` line as the ``slash`` op
#: (``mobile/web/src/components/composer.tsx``), and the phone daemon authenticates
#: with ``"locality": "remote"`` and no capabilities (``mobile/daemon.py``), so a
#: refusal here is a refusal for the phone. The dispatcher is the right lane for it
#: because it gates per verb, answers with a typed receipt, and has NO branch for
#: ``/move``, ``/exit`` or ``/update`` — the verbs that made this carrier dangerous
#: — so those come back as its own honest sentence.
#:
#: WHY THESE THREE. ``goal`` and ``compact`` are the set the RUNTIME host runs down
#: this same op (``ServingSessionHandle.slash`` runs them and answers
#: "terminal-only here" for everything else), so a follower's un-imaged command is
#: run by both hosts alike instead of one host running in its terminal what the
#: other refuses; both are session-scoped work with no machine-local effect.
#: ``stop`` is the kill switch, and it is the one verb in this family the routed
#: dispatcher has no branch for — so it stays here, and its SCOPE is pinned
#: separately below. Round 4 (V4-1) measured why that pin is load-bearing: this lane
#: hands over the WHOLE LINE, and ``/stop``'s local handler is argument-sensitive,
#: so a relayed ``/stop all`` armed the owner's machine-wide fan-out on the caller's
#: screen and ``/stop <pid>`` reached a session the caller does not host.
#: ``CAPABILITY_WORDS["stop"]`` is "stop a session here", SINGULAR: the argument
#: forms name the fleet or another session, which no row in the mesh vocabulary
#: grants a relayed caller.
#:
#: THE IMAGED TWIN USES THE SAME RULE, because the rule is about the CARRIER — does
#: this reach a terminal — not about the frame's payload.
RELAYED_TERMINAL_SLASH: frozenset[str] = frozenset({"goal", "compact", "stop"})

#: The subset of :data:`RELAYED_TERMINAL_SLASH` whose ARGUMENTS change WHAT IT ACTS
#: ON, and which a relayed caller may therefore run only in its BARE, session-scoped
#: form (round 4, V4-1).
#:
#: ``/stop`` bare is the kill switch for the session the caller is looking at — the
#: one session this carrier is attached to, and exactly what ``stop``'s capability
#: words promise. ``/stop all`` sweeps every agent on the machine (``_stop_all`` in
#: ``tui/app.py``), ``/stop <pid>`` resolves through the send vocabulary to another
#: session, and a flag is answered with a remedy that names both. The other two
#: verbs in the set are not here on purpose: ``/goal <text>`` acts on THIS session
#: (it submits a turn for it) and ``/compact`` takes no argument that changes its
#: target.
ARG_SCOPED_TERMINAL_SLASH: frozenset[str] = frozenset({"stop"})


def may_run_slash_in_the_owners_terminal(
    command: str,
    locality: str | None,
    capabilities: frozenset[str] | None = None,
    *,
    args: str = "",
) -> bool:
    """Whether this connection's command may be TYPED INTO the owner's terminal.

    THREE WAYS TO BE ALLOWED, and nothing else is:

    * a LOCAL caller — it is the user's own terminal, and ``/exit`` must still exit;
    * a relayed command in :data:`RELAYED_TERMINAL_SLASH` — the session-scoped set
      the runtime host runs down this same op — in its BARE form when it is also in
      :data:`ARG_SCOPED_TERMINAL_SLASH`;
    * a delete-scoped verb the connection RESOLVED (``delete``), because those have
      no other lane that keeps their receipt: the routed dispatcher would archive on
      the owner and answer with a typed notice, while the caller that holds the
      capability asked this carrier and has always got ``ran /archive``.

    ``args`` is READ, because the LANE is chosen by the LINE and not by the verb: this
    carrier types the whole line into the owner's local dispatch, whose handlers are
    argument-sensitive. Round 4 (V4-1) measured the cost of a verb-only test — a
    relayed ``/stop all`` reached ``_stop_all`` and ``/stop <pid>`` reached another
    session — so a verb whose arguments change its target is allowed here only when it
    carries none. It is KEYWORD-ONLY for that reason (round 5, R5-2): a positional
    caller cannot reach the bare form by accident, because the argument that decides
    the scope must be named at the call site rather than remembered. A default only
    some callers honour is how a forgotten forward goes unnoticed; this one cannot be
    omitted silently AND silently mean "bare", which is the permissive reading for the
    one verb it governs. The argument form is not refused BY THIS MODULE: it falls out of the
    terminal lane and takes the routed dispatcher, which has no ``stop`` branch and
    answers with its own honest sentence.

    THE DEFAULT IS THE FIX, NOT THE LIST. ``locality`` is ``None`` when a caller did
    not forward the connection's facts, and ``None`` is read as RELAYED — so a
    carrier that forgets to pass them routes to the dispatcher rather than into the
    owner's terminal. Round 1 shipped the opposite reading
    (``locality: str = "local"``), which made every forgotten forward permissive:
    V2 survived its first fix that way, and a ``drive`` member's ``/move --to``
    survived its second.

    ``command`` must already be the registry PRIMARY name; see
    :func:`delete_scope_refusal` for why this module cannot resolve it.
    """
    if locality == "local":
        return True
    if command in RELAYED_TERMINAL_SLASH:
        # Bare only for the argument-scoped subset: the line's ARGUMENTS are what
        # widen its scope, and a verb-only test cannot see them (V4-1).
        if command in ARG_SCOPED_TERMINAL_SLASH and args.strip():
            return False
        return True
    return command in DELETE_SCOPED_SLASH and may_run_delete_scoped_slash(locality, capabilities)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


class ControlRequestTimeout(TimeoutError):
    """Local-only timeout metadata, never a wire refusal or a secret payload."""

    def __init__(self, timeout_s: float) -> None:
        self.timeout_s = timeout_s
        super().__init__("the local control reply did not arrive within its existing deadline")


class ControlRequestUnsent(ConnectionError):
    """The op frame never left this device, so the relay cannot have acted on it.

    WHY A SEPARATE SIGNAL (security review round 3, S-R3-1). ``control_request``
    answers ``None`` both when no relay took the connection and when the reply was
    lost AFTER the op was written — and those two mean opposite things to a caller
    reporting a terminal answer: the first is "nothing was recorded", the second is
    "the relay may well have recorded it". Only a caller that opts in
    (``report_unsent=True``) gets this raised, so every existing ``None`` reader is
    unchanged. Local-only: never a wire refusal, never carries a payload.
    """

    def __init__(self) -> None:
        super().__init__("no relay accepted the control request, so it was never sent")


class MeshRefusal(Exception):
    """A refusal that carries a machine ``code`` and a sentence for the operator.

    EVERY refusal path refuses CLOSED and names its reason in the operator's
    language: the code is what the audit log and the tests key on, the sentence
    is what a person reads. The two are separate because the sentence is often
    NOT what the peer is told — an authorisation refusal tells the peer only that
    it was refused, while the local audit record keeps the real cause.
    """

    def __init__(self, code: str, sentence: str) -> None:
        super().__init__(sentence)
        self.code = code
        self.sentence = sentence

    def __str__(self) -> str:  # pragma: no cover - Exception's own repr is enough
        return self.sentence


class Refusal(MeshRefusal):
    """The authoriser's refusal (``authorizer.Authorizer.check``)."""


class HandshakeRefusal(MeshRefusal):
    """A handshake step refused. The socket closes with no reply frame."""


class PairingRefusal(MeshRefusal):
    """A pairing step refused (invite validation, SAS, admission)."""


class JoinParkUnanswered(MeshRefusal):
    """A parked join ran out of time with no answer: exit ``3``, not exit ``1``.

    Exit 3 is the design's "a human decision is required" (``mesh-ui.md`` §1.4.3) and
    every other refusal is exit 1, so the two cannot be the same object. It is a
    ``MeshRefusal`` subclass so the ``--json`` body keeps the ``code``/``message``
    shape every consumer already parses, and it is a DISTINCT class so nothing else
    on this path can be reported as a missing human by accident.
    """


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

MemberKind = Literal["device", "pool"]
#: The same two values as a runtime tuple, for the ONE place a string off the wire
#: has to be checked against them: :func:`local_operator.network.invite.decode`.
#: Kept beside the ``Literal`` so a third kind cannot be added to one and not the
#: other.
MEMBER_KINDS: tuple[str, ...] = ("device", "pool")
MemberLifecycle = Literal["active", "provisioning", "draining", "expired"]
TrustState = Literal["active", "untrusted", "disconnected"]
InviteState = Literal["minted", "redeemed", "consumed"]
LinkPhase = Literal["member", "reconcile", "pair"]
Outcome = Literal["ok", "refused", "failed", "partial", "admitted", "aborted"]

#: The three trust states as a runtime set, mirrored by the reader below — which
#: is the ONE place a string becomes a :data:`TrustState`, whether it arrived in
#: another device's frame or on an operator's command line. The set is exported so
#: a future caller can ask "is this one of them" without restating the list.
TRUST_STATES: frozenset[str] = frozenset({"active", "untrusted", "disconnected"})


def trust_state(value: object) -> TrustState:
    """``value`` as a :data:`TrustState`, or :class:`MeshRefusal` naming it.

    One reader means one refusal code and one sentence instead of one per caller,
    and it is deliberately EXACT rather than coercing: a trust value that cannot
    be read must never be quietly promoted to ``"active"``, which is the one
    direction where mis-reading it would matter. The refusal is ``bad_trust``,
    the code every caller that used to validate this by hand already raised, so
    moving the check here changes no contract — it removes the copies.
    """
    if value == "active":
        return "active"
    if value == "untrusted":
        return "untrusted"
    if value == "disconnected":
        return "disconnected"
    raise MeshRefusal("bad_trust", f"unknown trust state {value!r}")


@dataclass
class MemberRecord:
    """One device's membership in one network.

    A REMOVED MEMBER IS A TOMBSTONE, never a deleted row: ``removed_at`` is set,
    ``lifecycle`` is ``expired``, and the id can never be re-added. Tombstones
    make revocation auditable and make a re-pair a genuinely new identity; the
    ``removed_ids`` list on the network record is what actually enforces the
    burn, so pruning the row after the retention window cannot un-burn the id.
    """

    device_id: str
    #: The member's Ed25519 public key, base64url — the thing every later
    #: handshake is verified against. An id is a name, never authority.
    public_key: str = ""
    name: str = ""
    kind: MemberKind = "device"
    lifecycle: MemberLifecycle = "active"
    role: str = "drive"
    #: Resolved at admission and stored, never derived at read time.
    capabilities: list[str] = field(default_factory=list)
    added_at: float = field(default_factory=time.time)
    added_by: str = ""
    #: ``self`` (this device created the network), ``invite``, or ``rotation``.
    added_via: str = "invite"
    endpoints: list[str] = field(default_factory=list)
    last_seen_at: float | None = None
    #: The ``host:port`` this device last saw the member's link ARRIVE from, with
    #: the member's own declared listen port substituted for the ephemeral source
    #: port. A FALLBACK dial candidate only, never a declaration: when every
    #: declared endpoint has gone stale (an EC2 stop/start moved the public IP and
    #: the row can only heal on a completed handshake), the address the member
    #: actually reached us from is the best evidence of where it is now
    #: (2026-10-21, cloud-node-1). Local to this device: not relayed in member
    #: lists as an endpoint, and absent on rows from older builds.
    observed_endpoint: str = ""
    last_seen_instance: str = ""
    #: How many times a second live process has claimed this device id outside
    #: the restart grace window — the copied-key detector's evidence.
    duplicate_count: int = 0
    suspect: bool = False
    #: Device ids this row was known by before a key rotation, kept for a bounded
    #: window so a link that authed at the old id is not cut mid-turn.
    previous_ids: list[str] = field(default_factory=list)
    #: The rotation STATEMENT that produced this row (``identity.rotation_statement``,
    #: signed by the old key), or ``{}`` when the row was never rotated. It is the
    #: continuity proof, and it rides on the row because the row is the only place a
    #: peer that never saw the ``net_identity_rotate`` frame can get it: the member
    #: table is a snapshot, and a table delivered after a rotation otherwise shows a
    #: device as a new id with no way to tell that from an impostor claiming a
    #: member's name with a new key (QA round 16, Q16-1). Additive: a build that does
    #: not know the field drops it on parse (``_known``) and simply cannot retire the
    #: superseded row, which is where this codebase was before it existed.
    rotation_proof: dict[str, Any] = field(default_factory=dict)
    rotated_at: float | None = None
    removed_at: float | None = None
    removed_by: str | None = None
    #: THE HARD STOP a POOL member is admitted with (``mesh-compute-pool.md`` §3.3), an
    #: absolute epoch on the ADMITTING device's own clock — the same clock enforcement
    #: reads, so no two-host comparison ever enters. Set once at admission from the SAVED
    #: pool invite's own ``expires_at`` (never from the token's claim: a holder can re-tag
    #: an edited payload), stored rather than derived because the invite row it came from
    #: may be pruned. ``None`` for a device: a person admitted that member by comparing a
    #: code, and nothing the mesh can read retires it. Local: a peer's member-list pull
    #: must not be able to move or clear an existing row's stop (``SYNC_DIGEST_LOCAL_FIELDS``).
    expires_at: float | None = None

    def is_expired(self, now: float | None = None) -> bool:
        """True once this row's hard stop has been reached (pool members only).

        ``now`` is for a caller that already read the clock and must ask about several
        rows at ONE instant (the expiry sweep); every other reader takes the wall clock,
        because the stop is absolute on this device and this is where it is enforced.

        THE STOP APPLIES TO A POOL ROW ONLY: a device was admitted by a person comparing
        a code and carries no stop, so ``kind != "pool"`` answers False whatever
        ``expires_at`` holds — a stray number in a peer's field must not brick it.

        NEVER RAISES ON A MALFORMED VALUE: ``expires_at`` that is not a finite number
        (a string, a list, a bool, NaN/inf) got there by some route that bypassed
        ``from_json``'s normalisation, and a pool row whose stop cannot be read is not a
        live grant — fail closed (expired) rather than raise out of ``active`` into the
        heartbeat sweep. ``None`` (the absent stop of every device row) fails closed
        too: a pool admission always stores the saved invite's stop, so a pool row
        without one is not a grant; ``from_json`` normalises a malformed pool stop to
        ``0.0`` so the stored value itself is JSON-valid and already past.
        """
        if self.kind != "pool":
            return False
        value = self.expires_at
        if value is None:
            return True
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return True
        if isinstance(value, float) and not math.isfinite(value):
            return True
        return (time.time() if now is None else now) >= value

    @property
    def active(self) -> bool:
        """A live member: not removed, in a live lifecycle, and not past its hard stop."""
        return self.removed_at is None and self.lifecycle != "expired" and not self.is_expired()

    def has(self, capability: str) -> bool:
        return capability in self.capabilities

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(data: dict[str, Any]) -> MemberRecord:
        fields = _known(MemberRecord, data)
        # A peer's JSON can carry ``null`` or a list where this field expects an
        # object, and a row that fails to parse is a member this device forgets — so
        # an unusable proof degrades to "no proof", never to a raise.
        if not isinstance(fields.get("rotation_proof"), dict):
            fields["rotation_proof"] = {}
        # ``previous_ids`` IS NORMALISED TOO: a peer's row can carry ``null``, which the
        # unpack in ``_rotation_retirements`` raised on and skipped a panic's trust half.
        previous = fields.get("previous_ids")
        fields["previous_ids"] = (
            [item for item in previous if isinstance(item, str)]
            if isinstance(previous, (list, tuple))
            else []
        )
        # ``expires_at`` IS NORMALISED ONCE HERE, at the parse seam: a peer's row can
        # carry anything in the field (a string, a list, a bool, NaN/inf), and left
        # as-is it raised out of ``is_expired``/``active`` for every later reader — one
        # malformed row was enough to stop the heartbeat sweep (and with it publish and
        # the audit flush) for every network on the relay. A POOL row fails closed to
        # ``0.0`` (already past, and JSON-valid where ``-inf`` is not); a DEVICE row's
        # expiry is meaningless and becomes ``None`` so a stray field cannot brick it.
        # ``None`` itself is kept as-is: a device row's normal state, while a pool row
        # without a stop reads expired (``is_expired`` fails closed).
        expiry = fields.get("expires_at")
        if expiry is not None and (
            isinstance(expiry, bool)
            or not isinstance(expiry, (int, float))
            or (isinstance(expiry, float) and not math.isfinite(expiry))
        ):
            fields["expires_at"] = 0.0 if fields.get("kind") == "pool" else None
        return MemberRecord(**fields)


#: The two stages of an INVITER's pairing record (the Mesh approvals card, design §3.1).
#: ``awaiting_joiner``: the ceremony is parked but the joiner's person has not yet
#: typed this device's code there, so the inviter's person has nothing to answer
#: (the card shows the code; every answer to it is refused ``pairing_not_ready``
#: and expiry ends it). ``awaiting_confirmation``: the
#: joiner's transcription arrived and matched; this side's person may now answer.
#: A record written before stages existed reads as ``awaiting_confirmation``, which
#: is exactly what it was.
PAIR_STAGE_AWAITING_JOINER = "awaiting_joiner"
PAIR_STAGE_AWAITING_CONFIRMATION = "awaiting_confirmation"


def new_pairing_nonce() -> str:
    """A fresh per-ceremony (and per-stage) nonce for a pairing card.

    WHY. An app attestation for a pairing answer binds this value (see
    ``network.pairing_attest``), so an attestation made for one ceremony — or for
    the stage-1 card of this one — can never answer another: a retry of the same
    invite parks a new record with a new nonce. It is not a secret; it is a
    freshness tag the desktop API exposes on the card row.
    """
    import secrets

    return secrets.token_hex(16)


@dataclass
class PendingPairing:
    """An inbound pairing waiting for the INVITER's human to confirm the code.

    WHY THIS EXISTS ON DISK. The inviter's second hand (design §5.3: "B
    transcribes, A compares") happens on a device whose relay is usually a
    launchd daemon with no terminal. The code therefore has to be somewhere a
    human can reach it: this record is written the instant the transcript is
    fixed, the relay prints it when it HAS a terminal, and otherwise the operator
    answers with ``lop network confirm``, which reads this record and writes the
    decision beside it.

    ``sas`` is in here and nowhere else. It is a value derived from THIS device's
    own handshake and it is what the human compares — so it lives in a 0600 file
    under a 0700 directory for the seconds the ceremony lasts, is never sent to
    the peer in either direction (§5.3), and never reaches the audit log (the
    never-log list covers it). The record is deleted with the decision.
    """

    invite_id: str
    network_id: str
    network_name: str
    joiner_device_id: str
    joiner_name: str
    #: THIS device's derivation, and the value its human must see on the other
    #: device's screen.
    sas: str
    fingerprint: str
    #: What the joiner's human typed, from the ``net_pair_ready`` frame. Kept so
    #: the inviter's human compares two values rather than trusting one.
    transcribed: str = ""
    peer_addr: str = ""
    issued_at: float = field(default_factory=time.time)
    expires_at: float = 0.0
    #: The rendered question, so every surface (the relay's log, `lop network
    #: confirm`, `--json`) shows the SAME words. Rendering it twice is how two
    #: prompts drift apart.
    prompt: str = ""
    #: The share list this relay SENT this joiner (the ``net_pair_offer`` items),
    #: so the confirm screen, `--json` and the inline prompt all render the list
    #: the joiner was shown rather than re-enumerating a store that may have
    #: drifted. ``offer_state`` says which case this record is (see
    #: ``credentials.offers``): ``"sent"`` (the list below is authoritative),
    #: ``"skipped_peer_unsupported"`` (the joiner's build cannot be shown one),
    #: or ``""`` for a record from before this field — read as "no list to show".
    offer: list[dict[str, Any]] = field(default_factory=list)
    offer_state: str = ""
    #: Which card stage this is (``PAIR_STAGE_*`` above). Schema 3; ``_known`` keeps
    #: an older reader tolerant of the new keys, and an older record (no key) is
    #: stage 2, which is what every pre-stage record was.
    stage: str = PAIR_STAGE_AWAITING_CONFIRMATION
    #: The invite's role, so the card can say "as <role>" without a second read.
    role: str = ""
    #: Per-ceremony, per-stage freshness tag an app attestation binds
    #: (:func:`new_pairing_nonce`). ``""`` on a pre-schema-3 record.
    nonce: str = ""
    #: WHICH CEREMONY wrote this record: one value for both stages, minted once by the
    #: pair listener (security review round 1, S-R1-3). The record is keyed by invite
    #: only, and a retryable refusal releases the invite BEFORE the refusing thread's
    #: cleanup runs, so a second ceremony can park the same key in between; cleanup
    #: removes a record (and a :class:`PairDecision`) only when this matches its own.
    #: ``""`` on a record from before this field.
    ceremony: str = ""
    schema: int = 3

    def seconds_left(self, now: float | None = None) -> float:
        return max(0.0, self.expires_at - (time.time() if now is None else now))

    def is_open(self, now: float | None = None) -> bool:
        return self.seconds_left(now) > 0.0

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(data: dict[str, Any]) -> PendingPairing:
        return PendingPairing(**_known(PendingPairing, data))


@dataclass
class PairDecision:
    """The inviter's human answer to a :class:`PendingPairing`.

    ``admit`` is only ever written when BOTH transcriptions matched this device's
    derivation — the joiner's (in the frame) and the inviter's human (here) — so a
    single mistyped digit anywhere ends the ceremony, and the invite is consumed
    either way.
    """

    invite_id: str
    decision: Literal["admit", "decline"]
    matched: bool = False
    reason: str = ""
    answered_by: str = "human"
    answered_at: float = field(default_factory=time.time)
    #: The keys the owner chose to SERVE, as a REDUCTION of the offered list on the
    #: pending record (§3.3): the default is every ``share: true`` row, so a
    #: y/N-only flow (the inline prompt, an older CLI) behaves as "accept what was
    #: offered", and only removal is ever accepted — additions are refused where
    #: this is written (``_ctl_pair_confirm``, ``_cmd_confirm``). Admission reads
    #: this and INTERSECTS it with the offer actually sent, so an out-of-band write
    #: cannot widen the ceremony either.
    shares: list[str] = field(default_factory=list)
    #: The :attr:`PendingPairing.ceremony` this answers, stamped by the relay from
    #: the live record it answered under the record lock. The decision poll ignores a
    #: decision for ANOTHER ceremony, the terminal-decision latch refuses a second
    #: answer to the same one, and cleanup removes only its own. ``""`` = an
    #: out-of-band or pre-field write, read as "the ceremony parked now".
    ceremony: str = ""
    schema: int = 2

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(data: dict[str, Any]) -> PairDecision:
        return PairDecision(**_known(PairDecision, data))


@dataclass
class PairPreApproval:
    """An onboarding approval answering ONE future pairing in advance (§3.3).

    WHY A SEPARATE RECORD AND NOT AN UNSTAMPED :class:`PairDecision` (security
    review round 2, S-R2-1). ``lop network approvals run`` mints an invite and
    must pre-answer the inviter's confirm, because nobody watches that ceremony.
    It used to write a generic, unstamped decision, and the relay had to keep
    "an unstamped decision written before the ceremony started" at the stage-2
    flip to let it through. That rule could not tell the approval apart from any
    other unstamped write (a terminal ``lop network confirm`` with no relay
    running, a decision left over from an earlier ceremony on the same invite),
    and it leaned on a wall-clock comparison. A distinct record kind, in a
    distinct file, removes the ambiguity: the flip clears EVERY generic decision
    it finds, and only this record may stand in for a person.

    THE BINDING. It names the invite, the network and the device that is meant
    to redeem it. The relay consumes it at the stage-2 flip, under the record
    lock that every park, flip and answer of the invite holds, and only when the
    authenticated joiner IS ``joiner_device_id``. Consuming means deleting it and
    writing a :class:`PairDecision` stamped with the live ceremony, so it is
    honoured once and through the one decision path. Onboarding writes it only
    when it knows the joiner's mesh id (from the card, or the node's own
    ``identity show`` before the join). A brand-new host mints its identity
    inside ``lop network join``, so no pre-approval is written for it and its
    ceremony parks a card for a person instead (fail closed).

    The wire code compare still runs before the flip, so a pre-approval never
    admits a device whose transcription did not match. It expires with the
    invite (``expires_at``) and is otherwise removed only by the onboarding run
    that wrote it, never by a relay ceremony's stage-1 cleanup: a stage-1 failure
    leaves it for the invite's automated retry.
    """

    invite_id: str
    network_id: str
    joiner_device_id: str
    answered_by: str
    expires_at: float
    issued_at: float = field(default_factory=time.time)
    schema: int = 1

    def is_open(self, now: float | None = None) -> bool:
        return (time.time() if now is None else now) < self.expires_at

    def matches(self, *, invite_id: str, network_id: str, joiner_device_id: str) -> bool:
        """Whether this approval answers THAT joiner on THAT invite, and nothing else.

        An empty ``joiner_device_id`` never matches: an approval that does not name
        its device would admit whoever redeems the token first.
        """
        return bool(self.joiner_device_id) and (
            self.invite_id == invite_id
            and self.network_id == network_id
            and self.joiner_device_id == joiner_device_id
        )

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(data: dict[str, Any]) -> PairPreApproval:
        return PairPreApproval(**_known(PairPreApproval, data))


@dataclass
class PendingJoin:
    """A pairing THIS device started from an invite and has not confirmed yet.

    WHY THIS EXISTS ON DISK, on the joining side. The joiner's half of the human
    step is a transcription too — a person reads six digits off the INVITER's
    screen and types them here — and the socket that ceremony runs on belongs to
    the process that dialled it. An agent has no terminal to type at and cannot
    hold one turn open for the minutes two people need, so the ceremony is two
    invocations: ``lop network join @<token> --park`` opens it, writes this record
    and waits, and ``lop network join --confirm <code>`` records the answer from
    wherever the human is (the inviter's half has the same shape: a
    :class:`PendingPairing` answered by ``lop network confirm``).

    THE SOCKET IS WHY THIS IS A WAIT AND NOT A RESUME, and it is the constraint
    the whole record is built around: the code is derived from the LIVE transcript,
    so a second dial is a different ceremony with a different code. A phase two
    that re-dialled could only compare a code against a stale derivation, which is
    exactly the property the code exists to provide, so the confirmation has to
    reach the process that derived it. ``pid`` is what lets the answering
    invocation tell an open ceremony from one whose process is already gone, and
    ``result`` is what lets it report what actually happened rather than a claim
    that something did.

    ``sas`` is derived from this device's own handshake, and BOTH devices derive the
    same digits — that equality is the check, not a coincidence. The value therefore
    does travel: the joining device sends its transcription inside a frame sealed with
    the session key (``handshake.pair_ready_frame``, compared in ``relay.py``'s
    ``net_pair_ready``). What it never does is appear in cleartext on the wire, in a
    log line, in an error message or in the audit log, and it lives in a 0600 file
    under a 0700 directory for the seconds the ceremony lasts. Its security was never
    secrecy in the first place: it rests on a person having read it off the other
    device's screen. The earlier wording here ("never sent to the peer in either
    direction") was false and is the premise agent review round 1 corrected (semantic
    finding 2).
    """

    invite_id: str
    network_id: str
    network_name: str
    inviter_device_id: str
    inviter_name: str
    #: THIS device's derivation — the digits its human must find on the other
    #: screen, and what an answer's ``code`` is checked against before it travels.
    sas: str
    fingerprint: str
    #: Whether the human was asked for the fingerprint (``--verify``) rather than the
    #: six digits. The parked ceremony compares what it was asked for; the wire still
    #: carries the digits, which are this device's own derivation either way.
    verify: bool = False
    #: The process holding the socket. Zero once the ceremony has finished.
    pid: int = 0
    issued_at: float = field(default_factory=time.time)
    expires_at: float = 0.0
    #: ``awaiting_confirmation`` while open; ``joined`` or ``refused`` once the
    #: ceremony has an outcome, which the answering invocation reads from here.
    status: str = "awaiting_confirmation"
    #: The success payload ``_cmd_join`` emits, exactly as it would have printed it.
    result: dict[str, Any] = field(default_factory=dict)
    #: The same payload's human lines, so one rendering is not invented twice.
    result_lines: list[str] = field(default_factory=list)
    #: The share list the owner sent (the offer frame's items), stashed by phase
    #: one so phase two and any later reader see the same list the human saw.
    #: ``offer_state`` is the joiner's vocabulary from ``credentials.offers``:
    #: ``"listed"``/``"empty"`` when the owner advertised the capability,
    #: ``"absent"`` when it did not, ``""`` for a record from before the field.
    offers: list[dict[str, Any]] = field(default_factory=list)
    offer_state: str = ""
    error_code: str = ""
    message: str = ""
    #: Per-ceremony freshness tag an app attestation for this card binds
    #: (:func:`new_pairing_nonce`); ``""`` on a record parked by an older build,
    #: which the Mesh approvals card then shows but cannot answer.
    nonce: str = ""
    #: The invite's role, from the token's envelope, so the joiner's card can say
    #: "as <role>" (QA round 1, Q1). ``""`` on a record parked by an older build.
    role: str = ""
    schema: int = 2

    def seconds_left(self, now: float | None = None) -> float:
        return max(0.0, self.expires_at - (time.time() if now is None else now))

    def is_open(self, now: float | None = None) -> bool:
        """Whether the ceremony can still take an answer.

        An outcome keeps it readable past its window: the invocation that answers
        a ceremony has to be able to read what the ceremony did.
        """
        if self.status != "awaiting_confirmation":
            return True
        return self.seconds_left(now) > 0.0

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(data: dict[str, Any]) -> PendingJoin:
        return PendingJoin(**_known(PendingJoin, data))


@dataclass
class JoinAnswer:
    """The joining device's human answer to a :class:`PendingJoin`.

    ``code`` is what the human typed after reading the OTHER device's screen. It is
    checked against the parked record's own derivation before it is written, and
    that check is a typo guard rather than the admission decision: the inviter still
    compares the value that arrives on the wire with its own derivation, so a code
    that matches locally and disagrees there ends the ceremony exactly as it does
    today. A code that does NOT match locally is refused without writing anything,
    which leaves the ceremony open — the difference between a mistyped digit and a
    spent invite, and the reason the local check exists.
    """

    invite_id: str
    decision: Literal["admit", "decline"]
    code: str = ""
    answered_by: str = "human"
    answered_at: float = field(default_factory=time.time)
    schema: int = 1

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(data: dict[str, Any]) -> JoinAnswer:
        return JoinAnswer(**_known(JoinAnswer, data))


@dataclass
class InviteRecord:
    """One minted invite, and its single-use state.

    ``state`` is on disk, so a relay restart mid-pairing cannot be used to replay
    an invite: ``redeemed`` is written the instant a valid redemption arrives
    (before any human sees anything) and ``consumed`` when the ceremony ends in
    EITHER outcome.
    """

    invite_id: str
    minted_at: float = field(default_factory=time.time)
    #: The epoch the token was minted at. A rotation during the invite's life
    #: invalidates it (``invite_epoch_stale``), and the comparison needs the minted
    #: epoch stored rather than re-derived from the token, which the inviter no
    #: longer has by the time it admits.
    epoch: int = 0
    #: A DURATION, not an absolute expiry, so no cross-host clock comparison ever
    #: enters pairing: the inviter enforces freshness against its own clock.
    ttl_s: float = 600.0
    role: str = "drive"
    #: ``device`` (the ordinary invitation, a human at both ends) or ``pool`` —
    #: the A8.1 grant whose joiner has no screen and which is therefore admitted on
    #: provider attestation INSTEAD of this device's human card (§3.2). The row is
    #: the authority, not the token's copy of it, for the same reason
    #: ``credential_offers`` is: a token holder can re-tag an edited payload.
    member_kind: MemberKind = "device"
    capabilities: list[str] = field(default_factory=list)
    hosts: list[str] = field(default_factory=list)
    state: InviteState = "minted"
    #: OPTIONAL device binding (convergence round): when set, only that device id
    #: may redeem the token. Empty means unbound — the ordinary invitation case.
    device_id: str = ""
    redeemed_by: str = ""
    redeemed_at: float | None = None
    outcome: str = ""
    #: How many CODE guesses this invite has spent: incremented by
    #: :func:`local_operator.network.invite.release` when a ceremony failed on a code
    #: that was compared and disagreed. A delay does not spend one (no guess was made),
    #: and neither does anything that consumes the token outright — a decline or a
    #: device-id conflict ends it, and ``consume`` does not touch this field.
    #: :func:`local_operator.network.invite.failures_exhausted` reads it against
    #: :data:`local_operator.network.invite.PAIRING_MAX_FORGIVEN_FAILURES`, and it lives
    #: on the record so a relay restart cannot hand the same token a fresh budget.
    attempts: int = 0
    #: The invite-level credential-offer policy (``lop network invite
    #: --no-credential-offers``): ``""`` is the default ceremony (the owner builds
    #: and sends its share list), :data:`CREDENTIAL_OFFERS_NONE` means the owner
    #: never enumerates its store for this pairing, sends an explicit EMPTY list,
    #: and grants nothing. THIS ROW IS THE AUTHORITY, not the token: the token's
    #: tag is keyed by the network secret it carries, so any holder can re-tag an
    #: edited payload, and the owner therefore enforces what it SAVED at mint. A
    #: row written before the field existed loads as ``""`` — legacy invites keep
    #: their old meaning. Independent of ``role``: a read invite still offers by
    #: default, and read-only rigs are told (docs) to pass the flag.
    credential_offers: str = ""

    @property
    def offers_credentials(self) -> bool:
        """Whether this invite's ceremony may build, send or grant credentials."""
        return self.credential_offers != CREDENTIAL_OFFERS_NONE

    @property
    def expires_at(self) -> float:
        """The expiry as the MINTING device's clock sees it — local convenience.

        Never transmitted (the envelope carries ``ttl_s``) and never compared
        across hosts; it exists so a prompt or a listing can say "10 minutes".
        """
        return self.minted_at + self.ttl_s

    def is_fresh(self, now: float) -> bool:
        return now < self.expires_at

    def listed_state(self, now: float) -> str:
        """``state`` as a listing should print it: a dead ``minted`` row says ``expired``.

        ``state`` is the single-use ledger and never moves on expiry (nothing
        redeemed or consumed the token), so a listing that printed it verbatim
        called a token that redemption already refuses (``not is_fresh``)
        ``minted`` — 24 of them on one record, 2026-10-21. Display-only: the
        stored state, and every decision made on it, is unchanged.
        """
        return "expired" if self.state == "minted" and not self.is_fresh(now) else self.state

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(data: dict[str, Any]) -> InviteRecord:
        return InviteRecord(**_known(InviteRecord, data))


@dataclass
class NetworkRecord:
    """One network on this device: membership, epoch, trust, invites.

    THE SECRET IS NOT HERE. It lives in a sibling ``<network_id>.secrets.json``
    so that the record — which ``lop network show --json`` dumps, which the
    desktop route returns, and which a future syncer copies — has no field a
    surface has to remember to redact. That inversion is the same one the secret
    store enforces: no surface returns a value to the model.
    """

    network_id: str
    name: str
    epoch: int = 1
    schema: int = 1
    created_at: float = field(default_factory=time.time)
    created_by: str = ""
    #: Increments on every write and is carried in epoch broadcasts, so a
    #: receiver can tell "I already have this" from "this is newer". It is NOT a
    #: Lamport clock for the member list — the epoch's ``min(device_id)`` rule is
    #: what makes concurrent rotations converge.
    sequence: int = 0
    trust: TrustState = "active"
    untrusted_reason: str = ""
    self_device_id: str = ""
    self_role: str = "admin"
    self_capabilities: list[str] = field(default_factory=list)
    #: ``{address, port, advertised: [...]}`` — what this device publishes.
    listen: dict[str, Any] = field(default_factory=dict)
    #: epoch → the device id that initiated the rotation. The tie-break for
    #: concurrent rotations reads this, and it is also the rotation lock.
    rotations: dict[str, str] = field(default_factory=dict)
    members: list[MemberRecord] = field(default_factory=list)
    #: A join in progress: ``{invite_id, device_id, public_key, name, role,
    #: started_at}``. Kept so a crash mid-ceremony leaves a visible pending row
    #: rather than a half-written member.
    pending: list[dict[str, Any]] = field(default_factory=list)
    invites: list[InviteRecord] = field(default_factory=list)
    #: Ids burned forever by a removal, kept even after the tombstone row is
    #: pruned — this list is what actually prevents a re-admission.
    removed_ids: list[str] = field(default_factory=list)
    #: Refused-by-peers evidence: a device that was removed while offline learns
    #: it on its next dial, and says so rather than showing a healthy network it
    #: cannot reach.
    stale: str = ""
    #: Unix seconds before which a second LOCAL rotation is refused
    #: (``rotation_in_progress``).
    rotation_lock_until: float = 0.0
    #: ``{key_id: unpadded-URL-safe-base64 32-byte Ed25519 public key}`` — the
    #: provisioning control plane's signing keys, pinned on the OPERATOR's device
    #: when they configure a provider once, locally (``mesh-compute-pool.md``
    #: §3.2). They are what a pool joiner's attestation is verified against, so a
    #: network with none can admit no pool member at all (fail closed, never
    #: "unpinned means trusted"). Empty for every network that has never
    #: configured a provider, which is every device network — the default is what
    #: keeps an existing record readable by this build and by older ones.
    attestation_keys: dict[str, str] = field(default_factory=dict)

    def member(self, device_id: str) -> MemberRecord | None:
        for row in self.members:
            if row.device_id == device_id or device_id in row.previous_ids:
                return row
        return None

    def active_members(self) -> list[MemberRecord]:
        return [row for row in self.members if row.active]

    def invite(self, invite_id: str) -> InviteRecord | None:
        for row in self.invites:
            if row.invite_id == invite_id:
                return row
        return None

    def self_member(self) -> MemberRecord | None:
        return self.member(self.self_device_id)

    def is_burned(self, device_id: str) -> bool:
        return device_id in self.removed_ids

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["members"] = [row.to_json() for row in self.members]
        payload["invites"] = [row.to_json() for row in self.invites]
        return payload

    @staticmethod
    def from_json(data: dict[str, Any]) -> NetworkRecord:
        fields = _known(NetworkRecord, data)
        # A peer's JSON can carry ``null`` or a list where the pinned key set is
        # expected. An unreadable set degrades to EMPTY — which admits no pool
        # member — rather than raising on a record every other surface still needs.
        if not isinstance(fields.get("attestation_keys"), dict):
            fields["attestation_keys"] = {}
        fields["members"] = [
            MemberRecord.from_json(row)
            for row in data.get("members") or []
            if isinstance(row, dict)
        ]
        fields["invites"] = [
            InviteRecord.from_json(row)
            for row in data.get("invites") or []
            if isinstance(row, dict)
        ]
        # A JSON object with non-string keys (``{"7": "d_…"}``) is what this
        # round-trips to, and it must stay a dict: the epoch lookup is by string.
        rotations = data.get("rotations")
        if isinstance(rotations, dict):
            fields["rotations"] = {str(key): str(value) for key, value in rotations.items()}
        return NetworkRecord(**fields)


@dataclass
class SecretState:
    """The two retained epoch secrets. Never more than two, by construction.

    ``current`` authenticates member links; ``previous`` is accepted ONLY for a
    ``reconcile``-phase handshake, so a stolen old secret is worth one rotation
    generation and nothing else. A third is dropped on rotation.
    """

    network_id: str
    epoch: int
    secret: str = ""  # base64url(32), current epoch
    previous_epoch: int | None = None
    previous_secret: str = ""
    schema: int = 1

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": self.schema,
            "network_id": self.network_id,
            "current": {"epoch": self.epoch, "secret": self.secret},
        }
        if self.previous_epoch is not None and self.previous_secret:
            payload["previous"] = {
                "epoch": self.previous_epoch,
                "secret": self.previous_secret,
            }
        return payload

    def rotate(self, new_secret: str, new_epoch: int) -> None:
        """Adopt a new epoch, keeping exactly one generation of history."""
        self.previous_epoch = self.epoch
        self.previous_secret = self.secret
        self.epoch = new_epoch
        self.secret = new_secret

    @staticmethod
    def from_json(data: dict[str, Any]) -> SecretState:
        current = data.get("current") or {}
        previous = data.get("previous") or {}
        if not isinstance(current, dict) or not isinstance(previous, dict):
            raise ValueError("secrets file: 'current'/'previous' must be objects")
        return SecretState(
            network_id=str(data.get("network_id") or ""),
            epoch=int(current.get("epoch") or 0),
            secret=str(current.get("secret") or ""),
            previous_epoch=int(previous["epoch"]) if previous.get("epoch") is not None else None,
            previous_secret=str(previous.get("secret") or ""),
            schema=int(data.get("schema") or 1),
        )


@dataclass
class PeerRecord:
    """The relay's discovery record, published under ``run/peers``.

    The file is keyed by pid and mode 0600 inside a 0700 directory, exactly like
    a session record, so the ``control_key`` it carries is protected by the
    account and the loopback control socket needs no credential of its own.

    TWO ABSENCES, AS PROPERTIES: it never contains the device private key, and
    it never contains a network secret. Its docstring says so because "a record
    that is dumped by every status command" is the natural place for someone to
    add a helpful field.
    """

    pid: int
    #: A constant, present so a reader that globbed the wrong directory sees it.
    kind: str = "relay"
    protocol: int = MESH_PROTOCOL_VERSION
    #: What the local session runtimes speak — passed through, never interpreted.
    session_protocol: int = PROTOCOL_VERSION
    device_id: str = ""
    #: Operator-set, cosmetic, never authority.
    device_name: str = ""
    #: Per-process: minted at relay start and bound into the handshake transcript.
    instance_id: str = ""
    control_port: int = 0
    control_key: str = ""
    #: ``{address, port, advertised: [...]}``
    listen: dict[str, Any] = field(default_factory=dict)
    networks: list[dict[str, Any]] = field(default_factory=list)
    links: int = 0
    #: Link feature strings (``mesh-net-v1``, ``credential-broker-v1``, …).
    capabilities: list[str] = field(default_factory=list)
    version: str = ""
    source_ref: str = ""
    install_root: str = ""
    #: The file THIS relay's stdout/stderr actually append to, read from its own
    #: fd 1 at start (``relay._own_output_path``). The supervisor opens that file,
    #: not the relay, and from a path the reader's environment cannot recompute: a
    #: CLI with its own ``LOCAL_OPERATOR_CONFIG_DIR`` derived ``<its config>/logs``
    #: and printed a log that nothing writes. ``""`` when stdout is not a file (a
    #: terminal, a journal socket) or from an older relay; a reader then falls
    #: back. A location, not a secret, so it may ride a record dumped by status.
    log_path: str = ""
    started_at: float = field(default_factory=time.time)
    heartbeat_at: float = field(default_factory=time.time)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(data: dict[str, Any]) -> PeerRecord:
        # Tolerate unknown keys: a record written by a newer binary must not break
        # an older reader mid-upgrade, the same contract every record here keeps.
        return PeerRecord(**_known(PeerRecord, data))


def _known(cls: type[Any], data: dict[str, Any]) -> dict[str, Any]:
    """Drop keys this build does not know, so a newer peer's record still parses.

    Shared rather than repeated because it is the forward-compatibility contract
    of every record in this module, and four copies of it are four places to get
    the ``pid``/``heartbeat_at`` requirement subtly wrong.
    """
    known = set(cls.__dataclass_fields__)
    return {key: value for key, value in data.items() if key in known}


# ---------------------------------------------------------------------------
# Link-scoped types (the authoriser's inputs and outputs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LinkContext:
    """Everything the authoriser is allowed to know about one link.

    Frozen and self-contained so a refusal can be reasoned about from the
    context alone: the epoch the link authed at, the capabilities resolved from
    the MEMBER ROW at admission (not recomputed from the role now), and the phase
    that decides which ops exist at all.
    """

    link_id: str
    device_id: str
    instance_id: str
    network_id: str
    epoch: int
    capabilities: frozenset[str]
    phase: LinkPhase
    peer_addr: str = ""


@dataclass(frozen=True)
class Granted:
    """The authoriser's answer: what was admitted, for the audit record."""

    action: str
    session_id: str | None = None
    capability: str | None = None


@dataclass
class HandshakeResult:
    """What both roles end up holding after ``welcome``.

    ``sas`` is derived and never transmitted; ``transcript`` is kept because the
    fingerprint a human may compare is a function of it, and ``keys`` is the
    only thing that can decrypt a record on this link.
    """

    role: Literal["dialer", "listener"]
    peer_device_id: str
    peer_instance_id: str
    peer_public_key: str
    network_id: str
    epoch: int
    phase: LinkPhase
    link_id: str
    #: ``wire.LinkKeys``. Typed through ``TYPE_CHECKING`` so this module stays free
    #: of the ``cryptography`` import while still being precise at a call site.
    keys: LinkKeys
    sas: str
    transcript_hash: str
    session_protocol: int = PROTOCOL_VERSION
    peer_build: dict[str, Any] = field(default_factory=dict)
    peer_capabilities: list[str] = field(default_factory=list)
    # Keep the local MAC-covered advertisement without changing raw peer semantics.
    local_capabilities: list[str] = field(default_factory=list)
    network_name: str = ""
    #: True iff THIS handshake authenticated the peer against its STORED key: the
    #: listener checked the dialer's auth sig+MAC (``verify_auth``), or the dialer
    #: checked the listener's welcome proof and that the peer is the device it
    #: meant to reach (``verify_welcome``); a join's key is bound by the token's
    #: fingerprint. ``RelayServer._admit_link`` refuses a link where this is False,
    #: which is the one structural gate in front of every link consumer (mesh trust
    #: audit G1-G4). Defaults False so a result nobody verified is never trusted.
    #: Carried onto ``PeerLink.peer_verified`` and MAC-bound into the relay→runtime
    #: proof's block (``network/origin.py``), so a stamp can say "verified" only for a
    #: link whose peer identity was actually proved (mesh-origin-stamp design §2 rule 3).
    peer_verified: bool = False
