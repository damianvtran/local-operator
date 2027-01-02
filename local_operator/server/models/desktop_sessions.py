"""Additive HTTP response models over the canonical runtime's own state schema.

Keep FrontendSync and SlashResult shared with attach clients. A parallel HTTP
projection would drop new runtime fields and turn unknown accounting into zeros.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer

from local_operator.session.frontend_state import FrontendSync, SlashResult
from local_operator.session.runtime.types import reported_subagent_count


class OpenedBy(BaseModel):
    """WHO opened an agent workstream: the frozen ``{agent, label, session}`` object.

    A MODEL rather than ``dict[str, str | None]`` so the three names the desktop
    sidebar (local-operator-ui #448) is written against live in the published
    schema and are ENFORCED at validation: with a free-form dict a producer-side
    rename or an extra key passed silently and surfaced as an empty label in
    another repository (PR #1436 agent review round 1, F4).

    ``extra="forbid"`` is the enforcement half. Every member is REQUIRED-BUT-
    NULLABLE rather than defaulted: the producer (``resume.workstream_opened_by``)
    always writes all three, ``None`` where a member could not be read, so a
    missing key is a producer bug to fail on, not a value to fill. The JSON is
    byte-identical to the dict it replaces — same three keys, same order.
    """

    model_config = ConfigDict(extra="forbid")
    agent: str | None
    label: str | None
    session: str | None


#: Why a temporary chat is being kept past its window (``session.temporary.HOLD_CODES``).
TemporaryHold = Literal[
    "running",
    "on_screen",
    "open_ask",
    "armed_wake",
    "armed_monitor",
    "unread_mail",
    "operator_hold",
    "unseen_result",
    "unsaved_files",
    "linked",
    "cannot_verify",
]


class TemporaryInfo(BaseModel):
    """A TEMPORARY chat's retention facts (``session/temporary.py``).

    ``deletes_at`` is ``null`` while a ``hold`` keeps the chat; ``idle_minutes``
    is the window in force. Carried as ``temporary`` on every row and snapshot,
    where ``null`` is the explicit "not temporary" (``archived``'s rule: an
    absent key is not a claim).
    """

    marked_at: float
    idle_minutes: int
    deletes_at: float | None
    hold: TemporaryHold | None


class WorkspaceRestReceipt(BaseModel):
    """Positive-only cold observation, not part of normal row/status merging."""

    model_config = ConfigDict(extra="forbid")
    version: Literal[1]
    epoch: str
    revision: str


class SessionRow(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    name: str
    mtime: float
    # Omitted on legacy/default reads and whenever the targeted check cannot
    # prove rest. An absent receipt in the current response vetoes cleanup.
    workspace_rest: WorkspaceRestReceipt | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: The session's most recent assistant reply, condensed for a list row, or
    #: ``""`` when it has none yet.
    #:
    #: Read from the canonical transcript, which is where a canonical session's
    #: conversation actually lives. A conversation list that rendered the legacy
    #: agent record's ``last_message`` said "No messages yet" about sessions
    #: holding a full transcript, because nothing on this path ever writes that
    #: field (design D19).
    preview: str = ""
    #: Whether the sidebar has this conversation pinned: ALWAYS PRESENT, with
    #: both values, on every row.
    #:
    #: IT MUST NEVER BE OMITTED, and the renderer is why: its row merge is
    #: ``{...current, ...incoming}`` under the rule "an absent key is not a
    #: claim", so a row that arrived without ``pinned`` would leave a stale
    #: optimistic ``true`` in place forever — the pin glyph and the section
    #: membership would outlive a successful unpin made anywhere else. Sending
    #: both values is what makes a list read SETTLE the field.
    #:
    #: REQUIRED rather than defaulted, for that same reason: a projection that
    #: forgot to fill it fails loudly here at validation, instead of publishing
    #: an omitted key whose absence the client is entitled to read as no claim.
    #:
    #: The renderer's ``SessionCatalogueRow`` is this shape's hand-written
    #: mirror, so this key is a change to a second file as well as this one.
    pinned: bool
    # Both keys serialize even for untagged/remote rows; absence cannot clear
    # an optimistic client assignment. Local projection supplies both explicitly.
    tags: list[dict[str, str]] = Field(default_factory=list)
    primary: str | None = None
    # Local rows always supply a token, including "0" for empty assignments.
    # Remote owners do not publish this local store's revision; omit, not invent.
    tags_revision: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: -- THE MESH'S FIVE KEYS (mesh-session-mobility.md §9.2). Additive and
    #: defaulted, so every existing client reads exactly what it read before;
    #: they are DECLARED here rather than left to ``extra="allow"`` so the shape
    #: a renderer can rely on is written down where the rest of it is.
    #:
    #: ``locality`` and ``peer`` are the transport's two, and ONLY ``locality`` is a
    #: field every row carries an answer in: ``"local"`` for a row on this device,
    #: ``"remote"`` for one another device holds. ``peer`` is ``null`` on the rows THIS
    #: model describes, both halves: ``remote_session_rows`` mints each remote row from
    #: the flat fields and never sets the nested block, because a client that grouped by
    #: ``peer.name`` filed every remote row under one heading in the first review
    #: (Addendum 2 B), and this device's own catalogue publishes ``"peer": None`` beside
    #: its flat fields. So a reader must take ``peer: null`` as "this row carries no
    #: nested block" and never as "this row is local": ``locality`` is the only field
    #: that answers which it is, and it is always present.
    #:
    #: AND IT IS NOT A CLAIM ABOUT EVERY SURFACE (QA delta, Q-D5). The transport's own
    #: federated row REQUIRES the block and carries it on every remote row
    #: (``network/projection.py::to_row_json``) — that is the shape ``lop network
    #: sessions --peer/--all-peers --json`` prints, and the shape ``cli.sessions_command``
    #: reads ``peer.name`` from for its PEER column. Two shapes on purpose: this model and
    #: the renderer that mirrors it group from the FLAT fields, the federated row carries
    #: the block, and an earlier revision of this comment generalised this surface's rule
    #: to "the federated listing" in both directions (first wrong about remote rows,
    #: Q-INT-5; then wrong about the listing, Q-D5).
    locality: Literal["local", "remote", "cloud"] = "local"
    peer: dict[str, Any] | None = None
    #: -- THE FLAT LOCALITY FIELDS (mesh build plan, Addendum 2 B). The renderer
    #: groups and labels from THESE, not from the nested ``peer`` block: with only
    #: the nested shape every remote row was filed under one heading, because the
    #: client reads ``owner_device`` and nothing else. They are declared here —
    #: rather than left to ``extra="allow"`` — for the reason ``pinned`` gives:
    #: this model is the contract a renderer mirrors by hand.
    #:
    #: PRESENT WITH A VALUE ON EVERY ROW, local ones included (``""``/``""``/
    #: ``True``/``""``), which is the merge rule the row shape follows everywhere:
    #: a client's merge is "an absent key is not a claim", so a row that MOVED home
    #: would otherwise keep its stale ``remote`` mark and stay filed under a peer it
    #: no longer lives on.
    owner_device: str = ""
    owner_device_name: str = ""
    #: Whether the owning device answered THIS poll (always true for a local row).
    reachable: bool = True
    #: One sentence when ``reachable`` is false, in the backend's words — the
    #: relay's protocol tokens are glossed at this boundary
    #: (``resume.peer_reason_words``) so no renderer keeps a glossary of its own.
    unreachable_reason: str = ""
    #: Where the session runs (``local``/``peer``/``pool``) and the policy that
    #: governs it, from the session's own ``mesh.json``. Always present for a row
    #: this build writes, so a reader can tell "local" from "written by a build
    #: that does not know about the mesh" (§5.1).
    placement: dict[str, Any] | None = None
    #: How it got here: ``moved`` (id preserved, ownership transferred) or
    #: ``fork`` (a ``--keep`` copy). ``None`` is no provenance claim, and the row
    #: then shows no "copy of…" subtitle.
    origin: dict[str, Any] | None = None
    #: R22's visible half: when this device last pulled a ``--keep`` copy it does
    #: not own. ``None`` on a row this device holds.
    last_synced_at: float | None = None
    #: Whether this conversation is archived: ALWAYS PRESENT, with both values,
    #: on every row — `pinned`'s rule and `pinned`'s reason.
    #:
    #: ARCHIVE AND PIN ARE INDEPENDENT FACTS ABOUT ONE ROW, which is why this is
    #: a second key rather than a state of the first. A conversation can be both
    #: (archived while pinned) and the two mean different things: pinned says
    #: where the row SORTS, archived says whether the row is OFFERED at all. A
    #: renderer that folded them into one field could not represent the case a
    #: user creates in two presses, and would have to invent an answer for it.
    #:
    #: An archived row reaches a client ONLY from a listing that asked for it
    #: (``include_archived=true``). The key is required rather than defaulted for
    #: the reason `pinned` is required: a projection that forgot it would publish
    #: an absence the client is entitled to read as no claim, and an archived
    #: conversation would sit in the ordinary list with nothing saying so.
    archived: bool
    #: The temporary-chat object, or ``null`` (not temporary). ALWAYS PRESENT:
    #: defaulted so a remote row from an older peer still validates, and a
    #: default still serialises. Only a listing that asked
    #: (``include_temporary=true``) can carry a non-null one.
    temporary: TemporaryInfo | None = None
    #: How many of this session's OWN delegated children are running, and how
    #: many are parked waiting for a capacity slot — or ``null`` when nothing
    #: reported them.
    #:
    #: DECLARED HERE RATHER THAN LEFT TO ``extra="allow"``. The pair does reach a
    #: client either way — the row is built from ``SessionRow._asdict()`` in
    #: ``server.utils.desktop_sessions`` — but this model IS the contract a client
    #: mirrors by hand (the app's own ``SessionCatalogueRow``), and a count the
    #: contract does not name is one a renderer cannot know to draw, or to leave
    #: alone. ``null`` is the wire's "not reported" and must never be read as
    #: ``0``: zero is a measurement that says there are no children.
    #:
    #: NORMALISED AT THE EDGE, through the one shared rule
    #: (``session.runtime.types.reported_subagent_count``) rather than by a
    #: pydantic coercion. A record is written by whatever process owns it and
    #: ``from_json`` validates nothing, so a damaged value is possible; and here
    #: the difference between degrading and failing is the whole conversation
    #: list, because a validation error on ONE row fails the response. An
    #: unusable value becomes ``null`` — which every client already handles —
    #: instead of a 500 the list cannot survive. The same rule runs in
    #: ``info.collect`` and in the sidebar's ``resume._counted``.
    #: Additive wait presence; nullable job counts distinguish no report from zero.
    waiting_on: int = 0
    jobs_running: int | None = None
    subagents_running: int | None = None
    subagents_queued: int | None = None
    #: TRUE WHILE THIS SESSION OWNS LIVE WORK — a running or queued subagent, a
    #: running background job, or a parked ``wait`` — whatever ``status.code``
    #: says (``resume.SessionRow.background_work``, the one derivation).
    #:
    #: WHY A SEPARATE FIELD AND NOT A CODE. ``status.code`` is one rung of a
    #: precedence ladder: ``complete``, ``attached`` and a draining ``idle`` all
    #: outrank ``delegating``, so a client that filed Running by code alone lost
    #: every such session the moment its turn ended (operator report,
    #: 2026-11-07). This flag is the Running-section input a client ORs with its
    #: code rule; the four counts above are what a tooltip spells. Local rows
    #: derive it from the live record, remote rows from the peer's projected
    #: counts, and every live ``session_status`` frame repeats it beside the
    #: counts so the 1 -> 0 edge is one frame.
    #:
    #: DEFAULTED ``False``: an unknown count can never claim work, and an older
    #: producer that omits the key reads as "no claim", which a client already
    #: treats as the code-only rule it had before.
    background_work: bool = False

    #: When the PERSON last sent this conversation a message: epoch SECONDS
    #: (the same unit as ``mtime``/``created_at``), or ``null``.
    #:
    #: WHY IT EXISTS. The desktop sidebar's Running section orders by this
    #: clock instead of activity: ``mtime`` advances when ANY row lands, so a
    #: response streaming in re-sorts the section under the cursor (measured on
    #: the operator's store: 9 of 47 Running reorders under ``mtime`` over
    #: 235 s against 0 of 47 under this clock). The value is computed by
    #: ``session.last_user`` for exactly the rows the UI files under Running
    #: (``server.utils.desktop_sessions.RUNNING_STATUS_CODES``).
    #:
    #: ALWAYS PRESENT, BOTH VALUES — `pinned`'s rule and `pinned`'s reason: the
    #: renderer's merge is ``{...current, ...incoming}`` under "an absent key is
    #: not a claim", so a row that stopped carrying it would leave a stale value
    #: standing. Unlike `pinned` it is DEFAULTED rather than required, because
    #: ``null`` is a real answer ("unknown"), not a missed fill: it means no
    #: live runtime on the row, no typed user row found, or the reader's scan
    #: cap was hit — never "they never sent anything", and never a claim this
    #: build can always make (the transcript read is best-effort by design).
    #: Same shape as its mesh siblings (``opened_by``/``placement``/``origin``):
    #: a row this build cannot answer for carries the null rather than an
    #: omission.
    #:
    #: REMOTE ROWS carry the peer's claim whenever the peer computes one (the
    #: mesh producer half: ``network/relay.py`` computes it on outbound peer
    #: rows); a peer that predates it omits the key entirely, and a peer row
    #: whose transcript holds no typed user send holds the declared default. A
    #: client reads null/absent as "fall back to the row's creation time",
    #: which is also what it does before the first user message exists.
    last_user_at: float | None = None

    @field_validator("jobs_running", "subagents_running", "subagents_queued", mode="before")
    @classmethod
    def _a_reported_count(cls, value: Any) -> int | None:
        """Refuse an unusable count the way every other reader does."""
        return reported_subagent_count(value)

    #: WHO opened this conversation when an AGENT opened it on the operator's
    #: behalf — ``{"agent": str | None, "label": str | None,
    #: "session": str | None}`` — and ``None`` for every ordinary row.
    #:
    #: ADDITIVE AND FROZEN, for the same reason `degraded` is: the sidebar that
    #: renders the attribution is written against exactly these three names in
    #: another repository, so a rename here would surface as an empty label
    #: rather than as an error anyone sees (``resume.OPENED_BY_KEYS`` owns the
    #: list and the reasoning).
    #:
    #: A NULLABLE OBJECT rather than an omission, which is the opposite of
    #: `pinned`'s rule and deliberately so: ``pinned`` is a state the user
    #: TOGGLES, so an absent key would leave a stale optimistic value standing,
    #: while this is an immutable fact about how the session began and a client
    #: that never renders it is unaffected. ``None`` therefore means "nobody
    #: machine-opened this" and is the answer on every row that is not an agent
    #: workstream.
    #:
    #: Populated ONLY for a workstream row (``resume.ORIGIN_AGENT_WORKSTREAM``).
    #: The 2026-09-18 incident was a machine-started session being
    #: indistinguishable from one the operator opened; a visible workstream
    #: without this would repeat it with the row merely visible instead of
    #: hidden.
    opened_by: OpenedBy | None = None

    #: The bound agent's registry id and its profile picture's sha256, so a
    #: renderer draws ``/v1/agents/{agent_id}/avatar?v=<avatar_sha256>`` without
    #: a per-row fetch (contract: ``local_operator.agent_avatar``). Resolved from
    #: the session's ``attachment.json`` agent NAME through a memoised
    #: name -> id index (``agent_avatar.session_row_fields``); Aida's session
    #: resolves through her own attachment, or ``aida.state`` when it is absent.
    #:
    #: BOTH ALWAYS PRESENT on a local row, ``null`` when unbound or pictureless:
    #: the renderer's merge is "an absent key is not a claim", so a removal must
    #: be stated or the old picture stays painted. A remote row carries the
    #: peer's claim (its ``agent_id`` is THAT device's id; the picture bytes are
    #: not reachable from here, so a client draws the glyph unless the row is
    #: local). Defaulted rather than required: additive to older peers.
    agent_id: str | None = None
    avatar_sha256: str | None = None


class ScopedAsk(BaseModel):
    """The scope a page was ASKED for, echoed back on the answer.

    Echoed rather than inferred because a page can land after the operator
    collapsed the group that asked for it: the client must be able to attribute
    an answer to the request that produced it from the answer itself, not from
    the ordering of its own promises (two scope fetches can be in flight, and the
    one that returns first is not necessarily the one that asked first).

    ``name`` is the display name the request carried -- NOT a live team or
    profile: the operator renames and deletes teams, and a session's stored
    ``attachment.json`` keeps the name it was attached under.
    (``resume.read_session_attachment``'s docstring is explicit that the stored
    name is a historical fact.)
    """

    model_config = ConfigDict(extra="forbid")
    kind: Literal["team", "agent"]
    name: str


class ScopeTotal(BaseModel):
    """One group's conversation count, for a collapsed row's badge.

    ``active`` counts the group's rows that the listing files under Active
    (``CatalogEntry.active``: pending, unseen, or live), so a group's badge can
    carry both numbers without the client recomputing either.
    """

    model_config = ConfigDict(extra="forbid")
    kind: Literal["team", "agent"]
    name: str
    total: int
    active: int


class ScopeCounts(BaseModel):
    """How many conversations the listing holds, in total and per group.

    THE POPULATION IS THE ONE THE PANEL CAN DRAW: **visible sessions that are not
    archived**. Every default list in the app hides archived conversations, and
    the defect this whole change answers was a number that disagreed with the
    rows it sat beside -- a badge inflated by rows no default list can show is a
    badge that invites a person into an empty group. So ``total``, ``active``,
    ``unbound`` and every ``scopes[]`` entry all describe that one population,
    while the answer's ``sessions`` still obeys the request's own
    ``include_archived``: a client that asked for archived rows gets them, and
    the counts do not move.

    Present only when the request asked for it (``with_counts=true``), because
    the census costs one ``attachment.json`` read per visible session -- memoized
    in ``session.catalog._BINDING_MEMO``, so a second call on an unchanged store
    pays only stats, but a cold one is a real cost on a large store and a client
    that does not draw counts must not pay it.

    ``unbound`` is its own number rather than a ``scopes`` entry: a session with
    no ``attachment.json`` binding belongs to no group, and folding it into one
    would invent a group the renderer never draws.

    ``scopes`` is sorted by ``(-total, kind, name)`` so two reads of one store
    cannot order the same counts differently.
    """

    model_config = ConfigDict(extra="forbid")
    total: int
    active: int
    unbound: int
    scopes: list[ScopeTotal]


class SessionList(BaseModel):
    """One page of conversations, plus what could NOT be read while building it.

    ``degraded`` names the live-decoration sources whose read failed for this
    page (see ``session.catalog.DECORATION_SOURCES``), and it exists because
    ``active: false`` on a row is ambiguous without it: those fields are
    DEFAULTS when their source could not be read, and a defaulted verdict is
    indistinguishable from a measured one at the client. A renderer that shows
    "nothing is running" over it is asserting a negative the server never
    established, which is how a swallowed failure read to the operator as "all
    my active chats disappeared".

    Empty when everything was read. Additive and defaulted, so a client that
    ignores it behaves byte-for-byte as it does today; the field is always
    PRESENT rather than omitted when empty, so a client can tell "nothing to
    report" from "this server is too old to know".

    ``sessions`` IS MORE THAN THE PAGE, deliberately, and the consequence is
    part of the contract: **``len(sessions)`` may exceed ``limit``**. It carries
    the newest ``limit`` conversations AND every RUNNING conversation below the
    page — a row whose ``status_code`` is ``approval``, ``answer``, ``busy``,
    ``wedged`` or ``delegating`` — on the head answer AND on every scoped one,
    because it is the array a client REPLACES its rows with: the ranking puts
    completed outcomes above work in progress, so a page bound can leave a live
    turn out of the answer entirely, and the client cannot ask again for a row it
    was never handed (measured on the store: a busy turn at rank 51 of a 50-row
    head, behind 46 unread completions). On the head answer only it ALSO carries
    every pinned conversation the page did not reach: a pinned conversation
    parked in a sibling field would be one the client does not hold until it
    learns about that field, and on a store larger than the page (the ordinary
    case; 5,267 sessions against a 500-row page on the operator's) the pin would
    then have no row, no count and no trace anywhere in the app. A SCOPED answer
    cannot speak for the pinned set — the client settles its pin facts from the
    head answer — and a pinned extra there would be a row outside the scope that
    asked for it.

    The additions are ordinary rows in the page's own order — the order the
    answer itself is in, continued below the page, NOT pin recency, which the
    store also holds and which would put a second ordering authority inside one
    section — and a pinned extra carries ``pinned: true``, so a client sections
    it with no new field and no sort. A running extra is marked as nothing: a
    client reads its running set off the very ``status.code`` these rows carry.
    ``limit`` and ``truncated`` describe the PAGE ONLY.

    The CLIENT half of that decision cannot be tested from this repository: there
    is no in-tree consumer of this route, so what is pinned here is the shape the
    app is handed, not the rendering it does with it. The boundary is worth
    knowing before someone reads a green suite as coverage of the feature.
    """

    sessions: list[SessionRow]
    #: Whether the ranking held more rows than the PAGE — the same question it
    #: has always answered, and deliberately not "rows this answer does not
    #: carry": the extras appended for pins and for running rows are rows the
    #: client is being handed, not history it is missing, and this flag is what a
    #: client uses to decide whether more exists to fetch.
    truncated: bool = False
    limit: int = 100
    degraded: list[str] = Field(default_factory=list)
    #: The position to resume this scope from, or ``None`` when this page is the
    #: last one. OPAQUE to the client: it is the ranking tuple of the page's last
    #: row plus the scope it was minted for, and the client only ever hands it
    #: back.
    #:
    #: INVARIANT, asserted by tests: ``(next_cursor is not None) == truncated``.
    #: ``next_cursor`` is not a restatement of ``truncated`` — ``truncated`` is a
    #: boolean and this is the value needed to fetch the next page — which is why
    #: no separate ``has_more`` was added beside it.
    #:
    #: Minted from the last row of the PAGE and never from an appended off-page
    #: pin, because a pin below the page is not a position in the scope's
    #: continuation: resuming from it would skip every row between the page's end
    #: and that pin.
    next_cursor: str | None = None
    #: Your cursor could not be used, so THIS ANSWER IS THE SCOPE'S FIRST PAGE.
    #:
    #: Not an error: a malformed token, one from an unknown version, and one
    #: minted for a different scope are all answered the same way, and the remedy
    #: is the same for all three — re-read from the top. This mirrors
    #: ``HistoryPage.cursor_missing`` exactly (``server.utils.desktop_sessions``),
    #: including its reasoning that a client which lost its place must be able to
    #: tell "the store moved" from "your token is unusable".
    cursor_missing: bool = False
    #: The scope this page was asked for, or ``None`` for the head listing.
    scope: ScopedAsk | None = None
    #: The per-group census, present only when ``with_counts=true`` asked for it.
    counts: ScopeCounts | None = None
    #: The ONE-TIME notice that delegated sessions (subagent and background
    #: runs) were cleaned up, or ``None``. Carried by EVERY listed read until the
    #: renderer acknowledges it (``POST /v1/desktop/delegated-cleanup-notice/ack``
    #: flips the on-disk ``notice_acknowledged`` flag); a read must never consume
    #: it, because this route is polled by many callers — including the app's own
    #: attach and auth probes, which must not eat the band before the renderer
    #: renders it (``session.delegated_retention``; the TUI keeps its
    #: consume-on-show read). ``message`` is the finished text; render it as a
    #: notice, once. Additive and defaulted: a client that ignores it behaves as
    #: it always has.
    delegated_cleanup_notice: dict[str, Any] | None = None

    # THE FOUR FIELDS ABOVE ARE ADDITIVE AND ALWAYS PRESENT, which is the whole
    # compatibility promise stated precisely: a request that sends none of
    # ``scope_kind``/``scope_name``/``cursor``/``with_counts`` gets exactly the
    # ``sessions``/``truncated``/``limit``/``degraded`` it has always got, and the
    # four new fields sit at their defaults (``null``, ``false``, ``null``,
    # ``null``). PRESENT rather than omitted, on the precedent the ``degraded``
    # comment above states: a client must be able to tell "this answer is not
    # paged" from "this server is too old to page it", and the capability map's
    # ``session_catalogue_page`` key is what makes that question askable BEFORE
    # the request rather than only after it.
    #
    # A DAEMON THAT PREDATES THESE FIELDS IS INDISTINGUISHABLE FROM AN ABSENT
    # KEY: every one is defaulted, so a client that never learned the key sees the
    # same listing it always saw.


class SessionSearchRow(BaseModel):
    """One past conversation the search admitted, and WHY it did.

    Deliberately not a :class:`SessionRow`: this is the answer to a SEARCH, so
    it carries the two facts only the search can know and a renderer cannot
    recompute. ``rank`` is the relevance tier the row matched in (0 name, 1 id,
    2 body, 3 soft — see ``local_operator.session.session_search``), decided
    against the body digest index, which the client does not have; the order of
    ``sessions`` already follows it, but sending the tier lets a client merge
    these rows into a list it holds locally without losing the ordering. And
    ``body_match`` says the conversation is why the row surfaced, so a client
    can label it instead of showing a row with no visible reason for being in
    the results.

    ``rank`` IS NOT MEANINGFUL WHEN ``query`` IS EMPTY. An empty query is the
    store listing — every session, newest first — and nothing matched anything,
    so the tier is the constant 0 rather than "this matched on its name". A
    client that merges on ``rank`` must therefore treat an empty ``query`` as
    "no ranking", which is also why the desktop renderer never sends one: its
    search box is a filter, and an empty box is the unfiltered list it already
    has.

    ``name``/``mtime``/``forked`` come along for the same reason the phone's
    payload carries them: a client that has never listed this session (a store
    larger than its own page, a row created since its last poll) can still
    render and open it.
    """

    id: str
    name: str
    mtime: float
    # A Cloud hit can be the only row the renderer has. Keep its two clocks
    # separate and leave local and peer response shapes untouched.
    conversation_activity_at: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    created_at: str | None = Field(default=None, exclude_if=lambda value: value is None)
    forked: bool = False
    rank: int
    body_match: bool = False
    #: Whether this conversation is pinned: ALWAYS PRESENT, both values, on every
    #: row — the same rule, and the same reason, as :attr:`SessionRow.pinned`.
    #:
    #: NOT OPTIONAL HERE EVEN THOUGH THE SEARCH IS A DIFFERENT QUESTION. A client
    #: that synthesises a row from a search hit — which the app does, for a
    #: conversation beyond the 500 rows its own page holds — would otherwise
    #: render a pinned conversation in an ordinary section with no Pinned section
    #: at all, and offer a pin control whose press is an idempotent no-op that
    #: cannot repair the row (the pin is already true server-side, so the next
    #: search answers the same way). An absent key there is not a neutral choice:
    #: the client reads it as "no claim", so the omission is what makes the state
    #: permanently wrong on that surface.
    #:
    #: REQUIRED rather than defaulted, like the list row's: a projection that
    #: forgot it fails loudly here instead of shipping an omission the client is
    #: entitled to read as no claim.
    pinned: bool
    #: Whether this conversation is archived: ALWAYS PRESENT, both values, on
    #: every hit — `pinned`'s rule, and this key's own reason for existing is
    #: stronger here than on the catalogue.
    #:
    #: A SEARCH HIT IS THE ONE ROW A CLIENT CAN SYNTHESISE THAT THE CATALOGUE
    #: NEVER SENT, so the archived fact has to travel with it: the store's
    #: default search does not return archived conversations at all, which means
    #: every hit a client sees from a default search is ``false`` — and a hit
    #: from an ``include_archived=true`` search is the only way it learns
    #: otherwise. Dropping the key would make the two answers indistinguishable
    #: to a client merging hits into the rows it holds.
    archived: bool
    #: -- THE FLAT LOCALITY FIELDS, the catalogue's six keys on the search's own
    #: row (Addendum 2, B). DECLARED RATHER THAN LEFT TO ``extra``, and that is
    #: the whole reason they are here: this model does not allow extras, so a
    #: projection that set them would have had them SILENTLY DROPPED from the
    #: answer — the client would see a search hit with no ``locality`` while the
    #: same conversation carried one in the catalogue, which is exactly the
    #: disagreement the field exists to prevent.
    locality: Literal["local", "remote", "cloud"] = "local"
    owner_device: str = ""
    owner_device_name: str = ""
    reachable: bool = True
    unreachable_reason: str = ""
    #: Always ``null``: search never returns a temporary chat. Present so a row a
    #: client synthesises from a hit carries the key like every other row.
    temporary: TemporaryInfo | None = None


class SessionSearch(BaseModel):
    """A search answer: the matching rows, best first, and the query they
    answer.

    ``query`` is echoed rather than assumed: a client debounces keystrokes, so
    responses arrive out of order, and it must be able to tell which of its
    queries this is the answer to without trusting arrival order.
    """

    sessions: list[SessionSearchRow]
    query: str = ""
    limit: int = 100


class CreatedSessionModel(BaseModel):
    """Whether the model a create ASKED for reached the runtime, and why not.

    ONE PRODUCER'S PAIR, so one model: the peer's create reports ``applied`` together
    with the sentence for whatever it could not do (a runtime that is still joining, a
    ``set_model`` that refused), and ``detail`` is that device's own words passed
    through verbatim — an empty ``detail`` is "nothing to report", never "no reason".

    ``applied=False`` is an ORDINARY answer and not a failure of the create: with no
    first prompt there is nothing that needs a runtime yet, which is the whole of Q4b.
    """

    applied: bool = False
    detail: str = ""


class CreatedSession(BaseModel):
    binding: dict[str, str | None] = Field(default_factory=dict)
    session_id: str
    replayed: bool = False
    #: Who the new conversation runs as, for a create that named an agent or a team,
    #: plus the two facts a renderer cannot derive: whether the profile's
    #: instructions were actually applied, and what the session is running on when a
    #: profile overrode a requested model. ``None`` for a create that named neither —
    #: so the local path's answer and every older client's body are unchanged.
    #:
    #: A NAMED FIELD rather than a loose key: the route returns through this model,
    #: which drops what it does not declare, so an undeclared dict would have reached
    #: the client as nothing and the peer's honest half ("its instructions are not
    #: attachable") would have been silently lost.
    identity: dict[str, Any] | None = None
    #: THE RUNTIME IS STILL JOINING (QA round 1, Q4b). The conversation exists, the id
    #: is durable and the caller owns it, but no owner has come up to answer a prompt
    #: yet: a prompt sent now is REFUSED by the peer (``OwnerUnreachable``), so a
    #: surface that offers one is offering a failure.
    #:
    #: IT HAS TO BE DECLARED HERE TO EXIST AT ALL. This route declares
    #: ``response_model=CRUDResponse[CreatedSession]``, so FastAPI validates the reply
    #: against this model — a field the producer sends and this model does not declare
    #: is SILENTLY DROPPED on the way out. The peer has answered with
    #: ``warming: true, admitted: false, model: {applied: false}`` since Q4b and a
    #: desktop client saw none of it: this class is the boundary where the whole
    #: feature keeps losing fields, which is why every one of them is here.
    warming: bool = False
    #: Whether the device that HOSTS the conversation has an owner for it yet. READ IT
    #: WITH ``warming``, because the two absences are not the same fact:
    #:
    #: * ``admitted=False, warming=True`` — still joining. Ask again shortly; the
    #:   conversation is fine and the model will be applied when the runtime arrives.
    #: * ``admitted=False, warming=False`` — the peer could not bring a runtime up at
    #:   all, and ``detail`` is its own sentence about why.
    #:
    #: ``True`` is the LOCAL answer and every path that has no peer admission gate: a
    #: conversation created here is held by this process and is promptable at once, so
    #: a client that read the default as "not ready" would disable a composer that
    #: works.
    admitted: bool = True
    #: The peer's OWN sentence about the create, verbatim and ``""`` when it reported
    #: nothing. It carries the complaints ``warming``/``admitted`` cannot — an engage
    #: that failed after the directory existed — which is the third field of the same
    #: producer reply and would otherwise be dropped at this boundary too.
    detail: str = ""
    #: The model result (``applied``/``detail``), defaulting to "nothing was asked for
    #: and nothing was applied" — which is what a local create with no ``model`` field
    #: honestly reports.
    model: CreatedSessionModel = Field(default_factory=CreatedSessionModel)
    #: THE UNATTENDED FALLBACK'S SENTENCE, ``""`` for every create that did not need
    #: one (remote-onboarding §6 defect 2). It is non-empty exactly when the origin's
    #: saved ``tool_approval_mode: auto`` implied a ``yolo`` request the peer refused
    #: (``not_permitted`` — no ``unattended`` grant) and the create fell back ATTENDED:
    #: the sentence says the conversation will prompt for approvals there and names
    #: the one grant that stops it. THE RENDERER DOES NOT DRAW IT YET — declared here
    #: so the value SURVIVES the response model instead of being silently dropped
    #: (the boundary rule this class's own comments keep re-stating), and so a later
    #: UI reads it without a wire change.
    unattended_notice: str = ""


class DraftReceipt(BaseModel):
    """The id a mint hands the new-chat pane (spec §1.1).

    ``draft_id`` is the ``uuid4().hex[:12]`` session-id shape, and it is the
    ONLY thing this answer carries: the renderer threads it into its ``/events``
    subscription, its ``/watch`` beats, its warm and finally its create, and no
    other fact about the draft is ever exposed on this wire.
    """

    draft_id: str
    #: Set by the receipt journal when this answer was replayed rather than
    #: re-run (``DesktopReceipts.run``), exactly as ``CreatedSession`` does. It
    #: MUST be declared: FastAPI validates the reply against this model as the
    #: route's ``response_model``, so an undeclared ``replayed`` is silently
    #: dropped on the way out, and a StrictMode retry — the very retry this
    #: receipt exists for — would be indistinguishable from a fresh mint.
    replayed: bool = False


#: The FOUR keys a history row has always carried, and the EXACT shape the child
#: transcript route serves: ``child_transcript`` returns
#: ``TranscriptEntry.to_json()`` verbatim, and that route's own pins assert the
#: four keys. Its own model, rather than the classifying one below, for two
#: reasons that are one commitment — a surface that never classifies a row must
#: not begin claiming a classification nobody computed, and ``ts`` is never null
#: here, so the desktop surface's nullable widening stays scoped to the surface
#: that actually needs it.
class TranscriptEntryEnvelope(BaseModel):
    id: str
    ts: float
    type: str
    payload: dict[str, Any]


#: The closed vocabulary a DESKTOP history row uses to say WHERE its ``ts`` came
#: from — the wire's own honesty about a stamp it may not have.
#:
#: ``entry``     the row's true entry time (seconds); safe to order by and display.
#: ``unstated``  no instant exists for the row (``ts`` is ``null``): order by
#:               position/arrival and display no time. Never default it to zero.
#: ``served``    a transport arrival approximation, NOT a stated instant: never
#:               order it as a clock and never display it as the message's time.
#:               This is the value an UNNEGOTIATED renderer keeps receiving.
#:
#: An ABSENT ``ts_source`` means a legacy daemon: keep today's behaviour. Written
#: down as a consumer contract in ``docs/DESKTOP_API.md``.
HistoryTsSource = Literal["entry", "unstated", "served"]


class RowTruncation(BaseModel):
    """The marker on a clipped history row (``session.row_clip.clip_row``)."""

    #: Byte length of the FULL row: what ``GET .../history/rows/{ref}``
    #: reassembles to (compact JSON of the desktop wire row, UTF-8).
    bytes_total: int = Field(ge=0)
    #: UTF-8 byte length (same unit as ``bytes_total``) of the row as served,
    #: compact JSON, without this marker. Budgets are measured on the wire.
    shown_bytes: int = Field(ge=0)
    #: Opaque and bound to this session; ``None`` when no ref could be minted
    #: (a peer's row clipped by its owner, which this device cannot fetch).
    ref: str | None
    #: Which bound clipped it: the open frame's page budget or the bare
    #: ``/history`` page's.
    reason: Literal["open_frame_cap", "history_cap"]
    #: True when the payload was WITHHELD rather than cut: a non-message row
    #: (the frontend checkpoint) is not meaningful half-present.
    omitted: bool | None = Field(default=None, exclude_if=lambda value: value is None)


class HistoryEntry(BaseModel):
    """A desktop history row: the envelope's four keys plus its stamp's provenance.

    DELIBERATELY NOT a subclass of :class:`TranscriptEntryEnvelope`, on the rule
    :class:`MessageAdmission` states for its own fields: ``ts`` widens to ``None``
    here, and pyright's ``reportIncompatibleVariableOverride`` refuses a field
    type that changes in a subclass — correctly, because an inherited field would
    advertise a non-null instant on the one surface that deliberately admits it
    may not have one. A field type is the API contract, so this one is stated in
    full rather than narrowed.
    """

    id: str
    #: WIDENED to ``None`` for the ``unstated`` case below. A row whose entry time
    #: the owner cannot prove carries ``null`` rather than a fabricated instant —
    #: but only to a renderer that asked for it (``entry_ts=1``); a renderer that
    #: did not keeps today's serve-stamp, so this widening changes no existing
    #: client's bytes. The desktop renderer already reads ``entry.ts ?? 0``.
    ts: float | None
    type: str
    payload: dict[str, Any]
    #: REQUIRED, WITH NO DEFAULT, and that is the point rather than a style choice.
    #: A default would be SERIALISED by the response model onto every row whose
    #: producer never classified it, so a page could claim ``entry`` by omission —
    #: exactly the value a producer must not be able to assert without computing
    #: it. Making it required pushes the decision to every producer, and the
    #: "field absent" case that remains meaningful belongs to OLD DAEMONS on the
    #: wire, which only the consumer can see and no model default can express.
    #: ``extra`` on this model is pydantic's ``ignore``, so an older renderer drops
    #: the key and keeps today's behaviour. See ``HistoryTsSource``.
    ts_source: HistoryTsSource
    # Source position is distinct from time and only emitted for an opted-in
    # reader with a verified page/index view. None must not add strict DTO keys
    # to legacy responses (the same exclude_if policy as open-frame facts).
    journal_seq: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    #: Sparse execution-invocation boundary marker emitted (``True``) on the
    #: first paintable work/trigger row of a new wake, scheduled task, peer,
    #: monitor, or job invocation. Omitted when absent/False so non-opening
    #: rows carry zero extra wire bytes.
    invocation_start: bool | None = Field(default=None, exclude_if=lambda value: not value)
    #: PRESENT ONLY ON A CLIPPED ROW (``session.row_clip``; ``docs/DESKTOP_API.md``
    #: §"Clipped rows"): the row was larger than its read's per-row budget, so
    #: its content is a projection and the full row is one ref fetch away. Absent
    #: on every row that fits, so an unclipped page keeps today's bytes.
    truncated: RowTruncation | None = Field(default=None, exclude_if=lambda value: value is None)


class HistoryRowRange(BaseModel):
    """``GET /v1/desktop/sessions/{id}/history/rows/{ref}``: one byte range of a full row."""

    bytes_total: int = Field(ge=0)
    offset: int = Field(ge=0)
    #: The limit APPLIED — the request's, clamped to ``ROW_RANGE_MAX_BYTES``.
    limit: int = Field(ge=1)
    length: int = Field(ge=0)
    eof: bool
    #: Standard base64 of the range's bytes; a range may split a UTF-8
    #: character, so decode after concatenating, never per range.
    data: str


class RunFacts(BaseModel):
    """One run's facts, for a client that must draw its bar before the turn is
    fully loaded.

    THE COUNTS ARE FILLED ONLY FOR A SETTLED RUN, and that is the honesty this
    model exists to carry rather than a default anyone should read past: a live
    tail's rows are still arriving, so a number taken now is one the client would
    have to correct in front of the reader — exactly the after-paint change the
    open frame exists to remove. An unsettled run is still LISTED (a client needs
    to know which run it is and that it is live) with its counts absent, and a
    client keeps its own fold for it.

    ``complete`` is false only when the index could not read a row body inside
    this run, which makes the counts a lower bound. Measured on this machine: 0
    of 65,755 tool rows across the twelve largest journals exceed that limit.
    """

    #: The client's own run identity: the closing answer's id when the run has
    #: one, else its last row's id (``runsOf`` in the desktop renderer), so a bar
    #: can be matched against the run it already holds.
    run_key: str
    #: The run's opening USER row, absent for a run with no user row (a wake or
    #: hub run). This is the id a client matching by ``opening_user_id`` uses,
    #: and the one the page's extension guarantees is on the page when
    #: ``head_cut`` is false.
    opening_user_id: str | None = None
    closing_answer_id: str | None = None
    settled: bool
    outcome: str | None = None
    complete: bool = True
    started_ts: float
    ended_ts: float
    #: Absent together whenever ``settled`` is false — see the class note.
    action_count: int | None = None
    failed_count: int | None = None
    #: Absent (``null``) rather than ``0`` when NO row of the run reported a
    #: duration: the desktop's own ``workedSeconds`` states null for that case,
    #: and a bar that prints "0s" where the fold prints nothing is the kind of
    #: disagreement this contract exists to remove.
    worked_seconds: float | None = None
    #: The subset of ``action_count`` / ``worked_seconds`` that the desktop HIDES
    #: when ``display.hide_cross_session`` is on — ``send`` tool rows, classified
    #: by the same arm as ``cross-session-visibility.ts::visibleRecords``. Additive
    #: and documented for the client that hides them; a client with the setting off
    #: ignores both.
    cross_session_action_count: int | None = None
    cross_session_worked_seconds: float | None = None


class CollapsedSegmentMedia(BaseModel):
    """Attachment-backed picture media ref hydrated for a collapsed segment's FoldMedia strip.

    Base64 data URLs are never stored in SQLite or emitted here — legacy inline
    base64 media rows stay pinned verbatim in ``HistoryPage.entries``.
    """

    id: str
    attachment: str | None = None
    mime_type: str
    kind: str | None = None
    width: int | None = None
    height: int | None = None
    size_bytes: int | None = None
    duration_s: float | None = None
    name: str | None = None
    source_url: str | None = None


class CollapsedSegmentActionBucket(BaseModel):
    """Language-neutral tool-op histogram for client-side i18n foldSummary/foldCountSegments."""

    name: str
    op: str | None = None
    count: int


class CollapsedSegmentQuietGroup(BaseModel):
    """Structured quiet-group summary matching desktop ``QuietGroup`` (without rowIds)."""

    key: str
    family: Literal["peer", "wake", "monitor", "job", "mixed"]
    count: int
    first_ts: float | None = None
    last_ts: float | None = None
    senders: list[dict[str, Any]] = Field(default_factory=list)
    actions: int
    failed: int
    open: bool
    reply_requested: int | None = None
    steered: int | None = None


class CollapsedSegment(BaseModel):
    """One collapsed work/quiet segment within a condensed history page.

    ``first_id`` is the first PAINTING record key (TurnSummary anchorRecordId),
    while ``[span_start_id..span_end_id]`` is the inclusive raw journal span
    (including any leading empty tool-call-only assistant row so lazy expand
    restores ``argsByCall`` without an extra lookup).
    """

    id: str
    run_key: str
    segment_key: str
    first_id: str
    span_start_id: str
    span_end_id: str
    first_seq: int | None = None
    last_seq: int | None = None
    first_ts: float
    last_ts: float
    row_count: int
    paintable_count: int
    saw_work: bool
    is_step: bool
    closes_quietly: bool = False
    quiet_close_id: str | None = None
    invocation_start: bool | None = Field(
        default=None,
        exclude_if=lambda value: not value,
    )
    after_answer: bool = False
    completed: bool = False
    has_narration_rows: bool = False
    all_cross_session: bool = False
    label_kind: dict[str, str] | None = None
    action_count: int
    failed_count: int
    worked_seconds: float | None = None
    partial: bool = False
    complete: bool = True
    cross_session_action_count: int = 0
    cross_session_worked_seconds: float | None = None
    action_buckets: list[CollapsedSegmentActionBucket] = Field(default_factory=list)
    intents: list[str] = Field(default_factory=list)
    group: CollapsedSegmentQuietGroup | None = None
    internal: dict[str, Any] | None = None
    media: list[CollapsedSegmentMedia] = Field(default_factory=list)
    media_count: int = 0
    stamp_ts: float | None = None
    carries_turn_head: bool = False
    has_internal_origin: bool = False
    exits_receipt_context: bool = False
    receipt_sender: str | None = Field(default=None, exclude_if=lambda value: value is None)


class HistorySpanPage(BaseModel):
    """One bounded forward chunk of raw rows for ``GET .../history/span`` lazy bar expand."""

    entries: list[HistoryEntry]
    has_more_in_span: bool
    next_after_id: str | None = None
    remaining_rows: int = 0
    journal_generation: str | None = Field(default=None, exclude_if=lambda value: value is None)
    journal_order_state: Literal["ready", "building", "unsupported", "unavailable"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    inline_ui: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)


class HistoryPage(BaseModel):
    #: This conversation's own fork boundary in Unix seconds, independent of
    #: which rows the page contains. Never infer one from a title or a row.
    forked_at: float | None = Field(default=None, exclude_if=lambda value: value is None)
    #: THE COMPLETE PEER-SOURCE FACTS (docs/DESKTOP_API.md "Complete peer-source
    #: contract"), each ABSENT unless the request declared
    #: ``peer_journal_source`` and the authenticated owner ACKed: an old
    #: renderer's page therefore carries no new key at all. ``exclude_if``
    #: (rather than a default) keeps today's bytes for every legacy answer,
    #: exactly as the open-frame and journal-order fields already do.
    #:
    #: ``peer_journal_source`` IS THE PER-RESPONSE ACK: true only when this
    #: answer is a complete result under the negotiated contract. A client
    #: must treat its absence as ``unsupported`` — never infer completeness
    #: from the presence of any other key.
    peer_journal_source: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The expected-generation mismatch correction: the caller's loaded bodies
    #: belong to another domain, the answer names the current generation so a
    #: re-read is owed, and the generation is NOT an authority to install.
    reconcile: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The payload purpose's per-ID partition over the requested set, plus the
    #: named companion dependencies (bodies carry the requested rows; companion
    #: conversation payloads ride ``dependency_entries`` and are named here so
    #: no consumer confuses them with requested rows). ``source_retry_ids`` is
    #: the explicit smaller-batch retry, never a silent truncation.
    source_present_ids: list[str] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    source_missing_ids: list[str] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    source_unavailable_ids: list[str] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    source_remaining_ids: list[str] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    source_retry_ids: list[str] | None = Field(default=None, exclude_if=lambda value: value is None)
    source_dependency_ids: list[str] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: Companion bodies for the named dependencies, same row shape as entries
    #: (see ``_wire_entry`` on the owner): only ever present on a payload
    #: answer, and only for ids that ``source_dependency_ids`` names.
    dependency_entries: list["HistoryEntry"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    journal_generation: str | None = Field(default=None, exclude_if=lambda value: value is None)
    journal_order_state: Literal["ready", "building", "unsupported", "unavailable"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Bounded same-session lookup for already-loaded rows outside this page:
    # in particular a cached send that aged out before the viewer subscribed.
    # Missing ids are named, not assigned fabricated ordinals.
    journal_ordinals: dict[str, int] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    journal_missing_ids: list[str] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Absent for legacy viewers, never a condition of serving a prose page.
    inline_ui: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)

    entries: list[HistoryEntry]
    has_more: bool
    cursor_missing: bool
    #: Anchored reads only (design §D4): a row newer than this page's newest
    #: exists beyond it. ``None`` on every other read, whose contract does not
    #: bound the newer side — a ``before_id`` page has newer rows above it by
    #: construction, so a ``False`` there would be a claim the reader never
    #: made. The frozen wire (design §D9) draws the field as optional for
    #: exactly this reason, and an older client ignores a key it does not know.
    has_newer: bool | None = None
    #: The open frame's per-run facts, its freshness state and its honest cut
    #: flag — ABSENT unless the request carried ``open_frame=1`` (see
    #: ``docs/DESKTOP_API.md`` §"The open frame"). ``None`` rather than a default
    #: so an older renderer's page carries no new key AT ALL: the promise is
    #: byte-for-byte, and a defaulted field would serialise as ``null`` on every
    #: page and break it.
    #: The open frame's three keys, ABSENT unless the request carried
    #: ``open_frame=1`` (see ``docs/DESKTOP_API.md`` §"The open frame").
    #:
    #: ``exclude_if`` RATHER THAN A SERIALIZER, and the reason is the published
    #: schema (review round 1, F7): a ``mode="wrap"`` serializer returns
    #: ``dict[str, Any]``, and pydantic then publishes this model as
    #: ``{"additionalProperties": true, "type": "object"}`` — so the properties
    #: this contract is made of would vanish from ``docs/openapi.json`` the next
    #: time it is regenerated. ``exclude_if`` omits the JSON key when the value is
    #: unset AND leaves the model's schema intact: the promise is byte-for-byte
    #: (no new key on an older client's page) and the documented shape at once.
    #: ``has_newer`` keeps its existing ``null`` — that is today's shape, and only
    #: these three are conditional.
    runs: list[RunFacts] | None = Field(default=None, exclude_if=lambda value: value is None)
    #: ``ready`` | ``building`` | ``unavailable`` | ``unsupported``. ``building``
    #: means an index scan was started and THIS answer carries no facts; a client
    #: keeps its own condensation and the next frame will have them.
    runs_state: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: True when the extension was refused or a cap cut rows from the page: the
    #: oldest run on the page has no opening user row on it, and ``runs`` is where
    #: that run's true size lives. False only when the page's oldest row IS a user
    #: row — an anchored page reports True as soon as a cap dropped rows from it,
    #: because a jump window never claims its oldest run is whole.
    head_cut: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Condensed transcript loading fields — ABSENT unless the request carried
    #: ``condensed=1`` so ``condensed=0`` legacy responses stay byte-identical.
    condensed: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    condensed_state: Literal["indexed", "streaming", "unsupported"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    collapsed_segments: list[CollapsedSegment] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    next_before_id: str | None = Field(default=None, exclude_if=lambda value: value is None)


#: How a child's transcript read ended, when the absence of rows needs naming.
#:
#: ``pending`` and ``gone`` are the two DIFFERENT absences a reader must not
#: conflate (design § 9.1): ``pending`` is a child whose directory exists and
#: whose ``transcript.jsonl`` does not, so a reader offers "nothing yet" and
#: re-probes on the next pulse; ``gone`` is a missing directory, which is
#: final, so a reader stops asking. ``ready`` covers a file that exists even
#: when it holds no rows — an empty page and an unwritten child are not the
#: same fact, and only the filesystem can tell them apart.
ChildTranscriptState = Literal["ready", "pending", "gone"]


#: Every answer the tool-call diff pager can give (``tools/diff_archive``):
#: ``archived`` carries rows; the rest are explicit no-rows answers, so a
#: reader never says "not recorded" about a diff that was captured.
ToolCallDiffState = Literal[
    "archived", "oversized", "withheld", "unavailable", "evicted", "not_recorded", "inline"
]


class ToolCallDiffPage(BaseModel):
    """One page of a write/edit call's COMPLETE, source-redacted diff.

    The frozen v1 contract the desktop renderer pages through. ``rows`` are
    unified-diff rows verbatim (the nameless ``--- ``/``+++ `` pair first), so
    the renderer's existing green/red classifier applies unchanged.
    A row too large for one page continues on the next through the
    server-issued ``(next_start, next_offset)`` cursor: ``offset`` is a
    code-point offset into the row's body (after its diff marker), every
    fragment starts with the row's original marker, and the client joins
    fragments of one row (``start + i``) by appending later fragments minus
    their marker. ``next_offset`` > 0 means the last fragment is partial; both
    cursors are ``None`` only at the end. ``clipped_rows`` is kept for wire
    compatibility and is always ``[]`` (nothing is ever cut away).
    """

    state: ToolCallDiffState
    start: int
    offset: int
    total_rows: int
    rows: list[str]
    hunk_header: str | None
    next_start: int | None
    next_offset: int | None
    clipped_rows: list[int]


class ChildTranscriptPage(BaseModel):
    """One page of a CHILD's transcript, in the parent's own envelope.

    Derived by the backend and by nothing else (design § 9.1): the two stores
    that know a subagent exists are not witnesses to whether it has written,
    so a renderer inferring ``state`` from a roster row's status would report a
    running child as readable the moment it is registered.

    DELIBERATELY NOT a subclass of :class:`HistoryPage`, one level up from
    :class:`HistoryEntry`'s own note and for the same reason: this page's
    ``entries`` are the RAW journal envelope the child route serves verbatim, so
    inheriting the parent's row type would either 500 the route or (worse)
    materialise a classification onto rows nobody classified.
    """

    entries: list[TranscriptEntryEnvelope]
    has_more: bool
    cursor_missing: bool
    state: ChildTranscriptState
    #: EXCLUDED rather than defaulted (remediation round 1, Q1). A child read
    #: has no anchored mode — the route takes no ``around_id`` — so the
    #: newer-side question is never asked here, and the inherited default would
    #: otherwise serialize as a ``null`` on every child page: a shape change to
    #: an envelope that predates this field and is not part of §D9's extension.
    #: The child shape has its own pins asserting the four keys exactly (unit:
    #: ready/pending/gone; e2e: a real subagent's transcript), and keeping them
    #: green is the point — an absent key and a null key are different
    #: contracts, and only the parent page's contract gained this question.
    has_newer: bool | None = Field(default=None, exclude=True)


#: What one rail tick is: a user message or a completed agent turn (design D1).
CheckpointKind = Literal["user", "completion"]

#: A completion tick's outcome. ``open`` is the live tail that has no evidence
#: of settling yet — the rail paints it as an in-progress dot rather than a tick
#: (D1). The other three are the attention marker's own kinds.
CheckpointOutcome = Literal["complete", "error", "interrupted", "open"]

#: The manifest's own lifecycle state (D9). ``unsupported`` is the peer/remote
#: degradation (D4): v1 derives checkpoints from THIS device's journal only.
CheckpointIndexState = Literal["ready", "building", "stale", "error", "unsupported"]

#: The naming overlay's state (D2/D9). ``pending`` is what the rail polls on.
CheckpointNamingState = Literal["ready", "pending", "unavailable"]


class CheckpointNaming(BaseModel):
    """The naming overlay for one completion checkpoint (D2/D9).

    ``ready`` carries a generated name and summary; ``pending`` is the
    pre-generation state the rail polls on; ``unavailable`` is the failure /
    cooldown state. Non-ready states carry null ``name``/``summary`` rather
    than omitting the keys — this surface's nullable fields are all plain
    nulls (``cold_reason``, ``replayed``), and the UI contract ships in
    lockstep.
    """

    state: CheckpointNamingState
    name: str | None = None
    summary: str | None = None


class CheckpointEntry(BaseModel):
    """One rail tick: a user message or a completed agent turn (D1).

    ``id`` is a REAL journal entry id — the user row, or the turn's closing
    ANSWER row (its last assistant message row with non-empty content; the
    collapse branch's ``closingAnswerId`` semantics — falling back to the last
    message row only when the turn has no answer) — so click-to-jump needs no
    translation and forks keep their checkpoints. ``seq`` is the journal row
    ordinal (0-based), which places ticks proportionally in the rail; ``turn``
    is 1-based. ``outcome`` is null unless the turn's own completion marker
    carried a kind, and ``open`` on the live unsettled tail. ``naming`` is
    present on completions only — user ticks have nothing to name.
    """

    id: str
    kind: CheckpointKind
    turn: int
    ts: float
    seq: int
    text: str
    outcome: CheckpointOutcome | None = None
    naming: CheckpointNaming | None = None


class CheckpointIndex(BaseModel):
    """The manifest's own state block (D9).

    ``ready`` is a fresh cache; ``building`` means a refresh is in flight and
    ``checkpoints`` carries the previous scan where one exists; ``error`` means
    the last refresh failed and is inside its cooldown; ``stale`` is reserved
    for a manifest deliberately served out of date (no caller emits it today);
    ``unsupported`` is a peer conversation.

    ``built_at`` is the index cache file's mtime — the moment the served scan
    was written, not the moment this request read it.
    """

    state: CheckpointIndexState
    built_at: float | None = None


class CheckpointManifest(BaseModel):
    """``GET /v1/desktop/sessions/{session_id}/checkpoints`` (D9)."""

    session_id: str
    index: CheckpointIndex
    checkpoints: list[CheckpointEntry]


class CheckpointWarmReceipt(BaseModel):
    """``POST /v1/desktop/sessions/{session_id}/checkpoints/warm`` (D9).

    ``accepted`` are the ids the call took ownership of — the request's ids
    echoed back, or the ids the rail-open default selection chose — so a
    caller that sent none learns which ticks to watch. ``pending`` are the
    subset still waiting for a name (queued, in flight, or named-but-stale
    and regenerating); an id already named, or one inside its failure
    cooldown, is accepted but NOT pending, and the rail's poll stops on it.
    """

    accepted: list[str]
    pending: list[str]


#: What one find hit matched (D3/D9): a casefolded literal substring of what
#: was said (``exact``), or the bounded soft tier (``soft`` — prefix,
#: token-AND, or edit distance <= 2 on 4+ character tokens).
FindTier = Literal["exact", "soft"]

#: The find answer's lifecycle state (D9). ``building`` means the index scan is
#: in flight and ``hits`` is whatever the previous scan held (``partial``);
#: ``error`` is a failed refresh inside its cooldown; ``unsupported`` is the
#: peer/remote degradation (D4) — a peer's journal is not on this device, so v1
#: cannot derive a searchable index for it, and the renderer hides find there.
FindState = Literal["ready", "building", "error", "unsupported"]


class FindHit(BaseModel):
    """One message the query matched, with the snippet the results list renders.

    ``ranges`` are match offsets RELATIVE TO ``snippet`` (non-overlapping,
    oldest first, at most five), so a client marks ``snippet[start:end]``
    without knowing the window offset. They are always present — empty for a
    soft hit, which has no literal occurrence of the query by construction.
    ``role`` is the wire vocabulary (``user``/``agent``); the stored docs say
    ``assistant``, and the translation happens server-side so both clients
    read the same word.
    """

    id: str
    role: Literal["user", "agent"]
    ts: float
    snippet: str
    ranges: list[tuple[int, int]]
    tier: FindTier


class SessionFind(BaseModel):
    """``GET /v1/desktop/sessions/{session_id}/find`` (D9).

    ``query`` is echoed rather than assumed: the renderer debounces its input,
    so responses can arrive out of order and it must be able to tell which of
    its queries this answers. ``partial`` is True exactly when ``hits`` were
    ranked from an index that does not reflect the journal's current tail
    (``building``), never as a substitute for the ``truncated`` flag, which
    reports the hit list itself being cut at ``limit``.
    """

    query: str
    state: FindState
    partial: bool
    hits: list[FindHit]
    truncated: bool


#: Why a child job's live window could not be handed over, when its absence
#: needs naming. A TOKEN, not a sentence: the copy belongs to the surface.
#:
#: ``no-owner`` is the runtime half — no owner is attached, the owner is too old
#: for the subscription op, or the connection dropped while the window was being
#: fetched. It is RETRYABLE: the reader re-asks on its next pulse. ``unsupported``
#: is the job half — this job type records no trajectory at all, so there is
#: nothing to follow and the reader must stop asking. The two must not be folded
#: into one: a reader cannot tell them apart from the rows alone (both are empty),
#: and polling forever on ``unsupported`` is the same defect as giving up on
#: ``no-owner``.
ChildTrajectoryUnavailable = Literal["no-owner", "unsupported"]


class ChildTrajectoryWindow(BaseModel):
    """One child job's retained trajectory window, seeded by a subscribe.

    The desktop reader's live path (design § 1, D1.1): ``POST``ing this route
    both loads the window and subscribes the connection to its appends, so the
    reply IS the seed rather than an acknowledgement of one. A client that had
    to fetch and then subscribe would lose whatever landed between the two calls.

    The fields are the runtime's own fetch op's (``job_trajectory``) plus the two
    that only a failed load needs, and the identity rule is why ``base_seq`` is
    here at all: the rows rotate out of the front of a bounded window, so list
    position is not identity — ``base_seq`` is the ``_lo_seq`` stamp of
    ``rows[0]``, and a reader applies an append iff its stamp is greater than the
    watermark this seed established. That is what makes the seed/append
    interleave safe without the reader having to care which arrived first.

    ``total`` and ``trajectory_length`` BOTH count the window this reply carries,
    and they are equal by construction: after a successful load the reply IS the
    whole retained window (the pager loops until the owner's ``total`` is
    reached), so "what this reply carries" and "what the runtime retains for the
    job" are the same window — and the roster row's own ``trajectory_length``,
    which is the follower's COPY of the runtime's number, is not reused for it.
    That copy drifts in both directions and the reply must not: it lags the window
    this call just read, and it is inflated by the duplicated rows the seed
    deduplicates (measured: a reply publishing it reported a count matching
    neither its rows nor the runtime's, in a window that was OVER-counted rather
    than partial). A client that wants the runtime's own figure reads the roster
    row it already has; the reply is about the rows it hands over.

    ``watchers`` and ``joined`` say what this call did to the session's shared
    count, because every POST increments and one DELETE releases one: a client
    that re-seeds without unmounting (a rotation, a double mount) accumulates a
    reference it cannot otherwise observe. ``joined`` is the boolean form of
    ``watchers > 1``. An unavailable reply carries ``0`` and ``False``.
    """

    rows: list[dict[str, Any]] = Field(default_factory=list)
    base_seq: int | None = None
    total: int = 0
    trajectory_length: int = 0
    watchers: int = 0
    joined: bool = False
    available: bool
    reason: ChildTrajectoryUnavailable | None = None


class ChildTrajectoryRelease(BaseModel):
    """What one reader's release left behind for a child job's window.

    ``watchers`` is the count still held on the session's shared bridge, and
    ``watching`` is its nonzero form for a client that only wants the boolean.
    Both are published because the count is the fact and the boolean is the
    convenience: a client that had assumed its release was the last one can see
    that another window is still reading the same child, which is the one case
    where nothing about its own close is observable on screen.
    """

    watching: bool
    watchers: int


class SnapshotPayload(BaseModel):
    """The snapshot frame's body: canonical state, the durable page, and WHY.

    ``cold`` is the boolean every renderer already reads. The two fields beside
    it make the answer ACTIONABLE rather than merely honest, and both are
    additive — an older backend omits them, and the documented fallback for a
    reader that predates them is ``cold ? "no-runtime" : null``, which is what
    every client assumed before this existed.

    * ``cold_reason`` — which of the three cases a cold read is: no pid holds
      the session's transcript lease (``no-runtime``); one does and did not
      deliver canonical state (``owner-silent``); or the record is finishing work
      in flight first (``owner-leaving``). ``None`` when the frame is live. A
      TOKEN, not a sentence: the copy belongs to the surface, the same discipline
      the error ladder's ``code`` follows.
    * ``attaching`` — an authenticated dial is retained and its canonical state
      has not arrived yet. The reads keep answering from disk meanwhile, and the
      sync that lands later publishes the rollover the renderer already handles
      for an epoch change.

    Defaulted rather than required so a payload built by a host that does not
    track the distinction (an in-process one, a test's stand-in) still validates:
    ``cold_reason`` defaults to ``None`` and ``attaching`` to ``False``.
    """

    frontend: FrontendSync
    history: HistoryPage
    cold: bool
    cold_reason: Literal["no-runtime", "owner-silent", "owner-leaving"] | None = None
    attaching: bool = False
    #: The conversation's temporary-chat object, or ``null`` (not temporary).
    temporary: TemporaryInfo | None = None


class DraftPreviewPayload(BaseModel):
    """The strip's readings for a conversation that does not exist yet.

    The SAME canonical projection a cold session publishes (``bridge.state()``),
    so the renderer keeps one arithmetic path and the draft's chips are computed
    by the code that will compute them a moment later for the real session.

    What is deliberately absent is the rest of a snapshot: no ``session_id``
    (there is none — ``frontend.snapshot.session_id`` is empty), no history page
    and no ``cold`` flag. This payload is handed to the status strip ONLY and
    never admitted to the canonical store, so a renderer must not treat it as a
    session it can address.
    """

    frontend: FrontendSync


class SessionSnapshot(BaseModel):
    session_id: str
    epoch: str
    seq: int = Field(ge=0)
    type: Literal["snapshot"]
    payload: SnapshotPayload


#: The three dispositions an admission receipt can report, declared ONCE for
#: both sides of the wire: the model below serialises them, and the route that
#: builds the receipt types its own outcome (and its status constants) with this
#: same alias, so a status the model would reject cannot be constructed in the
#: first place — it is a pyright error at the constant rather than a pydantic
#: failure at response time, on the caller's side of the wire (review round 3,
#: NIT-2). ``MessageAdmission`` deliberately does NOT use it: that route awaits
#: its acknowledgement and can only ever answer ``admitted``.
AdmissionStatus = Literal["admitted", "pending", "failed"]


class AdmissionDetail(BaseModel):
    """What a host reports about one request's admission to the owner.

    ``status`` is the ONE-WORD answer to "did the owner take this text", and it
    is the field a renderer branches on, so it has to be TRUE rather than
    reassuring: a request nobody has accepted is NOT ``admitted``.

    * ``admitted`` — the owner acknowledged the admission. ``detail`` is
      normally the owner's own sentence, passed through verbatim.
    * ``pending`` — the acknowledgement had not arrived when the receipt was
      sent. The request was written to the owner's connection; whether it was
      taken is unknown, and the frame a later FAILURE arrives on
      (``admission.failed``, ``DESKTOP_API.md``) is how the UI learns otherwise.
    * ``failed`` — the owner (or the transport) answered with an error. The
      request was NOT admitted, so the caller may issue a new one.

    A host that CANNOT observe an owner acknowledgement — an in-process one, or
    one whose owner answers synchronously — is free to report only ``admitted``
    (and raise) rather than pretending to a wait it never made: see
    ``MessageAdmission`` below for the ``/messages`` route, which awaits its ack
    in full.
    """

    status: AdmissionStatus
    duplicate: bool
    detail: str


class MessageAdmission(BaseModel):
    """The ``/messages`` route's receipt: ONE disposition, because it waits.

    Deliberately NOT a subclass of :class:`AdmissionDetail`, and the reason is
    the one thing a subclass would get wrong: narrowing a mutable field's
    ``Literal`` in a subclass is not a narrowing at all (pyright's
    ``reportIncompatibleVariableOverride`` says so, and it is right), so the
    inheritance would advertise ``pending``/``failed`` on a route that awaits its
    acknowledgement to completion and can therefore answer neither — it returns
    ``admitted``, ``queued`` (a busy owner's inbox, or a brand-new empty local
    conversation with no pending team/agent attachment whose first prompt was
    queued rather than held across its cold boot) or raises the 503 ladder in
    ``errors()``. A field type here is
    the API contract for the Electron implementers, so it states what this route
    can actually produce.
    """

    #: ``queued`` is the durable inbox answer, from one of two doors: a busy
    #: owner that did not acknowledge inside the control envelope
    #: (``routes.desktop_sessions._queue_or_refuse``), or a brand-new empty local
    #: conversation with no pending team/agent attachment whose first prompt is
    #: queued before its runtime boots (``_queue_cold_first_prompt``). Not in the
    #: transcript yet -- the renderer
    #: paints it pending, never failed -- and a retry of the same request id
    #: replays this receipt rather than queueing twice. The cold-start door's
    #: detail is "queued for the next runtime — it will run it", not the busy
    #: owner's wording, because the session is not busy; it has no runtime yet.
    status: Literal["admitted", "queued"]
    duplicate: bool
    detail: str
    command_id: str
    replayed: bool = False


class OwnerCommandResult(SlashResult):
    admission: AdmissionDetail | None = None


class NativeField(BaseModel):
    name: str
    kind: Literal["text", "secret", "choice", "sessions", "boolean"]
    value: Any = None
    required: bool = False
    choices: list[str] = Field(default_factory=list)


class NativeAction(BaseModel):
    kind: Literal["native_action"]
    destination: str
    session_id: str
    args: str
    fields: list[NativeField] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)


class CommandReceipt(BaseModel):
    command: str
    result: NativeAction | OwnerCommandResult
    replayed: bool = False


class AnswerReceipt(BaseModel):
    detail: str
    #: Set on an ask ANSWER or REVISION (``features.ask_consent_bearing``);
    #: ``None`` on a DECLINE (never consent, whatever proof it carried: PR #4127
    #: QA Q2) and on every other receipt this model carries (a gate answer, a
    #: dismissal, a signed bridge decision), where the question does not arise.
    #: True only when this backend presented the runtime's operator-capability
    #: proof with the answer (it started that runtime), so the runtime stamped a
    #: trusted surface; False means it stamped ``unverified``: recorded, settles
    #: the ask, but never delete/move consent. WHY (incident a-48e3, 2026-11-16):
    #: a card answer to a runtime the wake supervisor started looked identical to
    #: a consenting one. Server-computed, never echoed from the request.
    consent_bearing: bool | None = None
    #: DURABLE ACCEPTANCE (202): the answer was fsynced as an intent and the
    #: background applier applies it in acceptance order (``utils/answer_intents``).
    #: ``state`` moves ``pending`` → ``applied`` / ``failed``; the outcome is also
    #: published as the ``answer_intent`` feed frame and readable at
    #: ``GET /v1/desktop/answer-intents``. Absent (None) on the synchronous
    #: receipts this model carried before, so every existing 200 body is unchanged.
    state: str | None = None
    intent_id: str | None = None
    seq: int | None = None
    #: True when the POST matched an already-recorded identical intent (a client
    #: retry after a dropped response): nothing was recorded or applied twice.
    replayed: bool = False


class WatchReceipt(BaseModel):
    lease_seconds: Literal[45]


class WarmReceipt(BaseModel):
    """What a speculative engage found, at the moment it answered.

    A STATE, NOT AN OUTCOME. ``warming`` says an engage is under way, and says
    nothing about whether it will succeed — by the time it settles this request
    is long finished. The surface that must report an engage failure is the
    send, which engages again through the same lock and has a user waiting on
    the answer; reporting it twice would put a spawn error in front of someone
    who has so far only typed a character.

    ``cold`` is therefore reserved for "nothing was started", not for "something
    was started and failed", and it rides a 200 like the other two: a warm the
    user did not request must never become an error they have to read.

    ``cold`` IS CURRENTLY UNREACHABLE, and is published anyway. The bridge
    starts a task unconditionally once the viewer is cold and no engage is in
    flight, so today every answer is ``warm`` or ``warming``; whether a runtime
    could actually start (no provider, no model) is a question only the spawn
    itself answers, and it answers it after this response is gone. The member
    stays because it is the honest name for a refusal this route may later
    learn to make cheaply — and because a client that already accepts three
    states costs nothing, while widening the union later would be a contract
    change every renderer has to be taught. Do not narrow it to two.
    """

    state: Literal["warm", "warming", "cold"]


class InterruptReceipt(BaseModel):
    """What an interrupt did, and what the owner said about it.

    THE RUNG BETWEEN "keep going" AND THE KILL SWITCH. ``interrupted`` means
    the owner stopped work that was there and left the session, its runtime and
    its process alive; ``idle`` means there was nothing to stop — a COLD session
    (never engaged, deliberately not spawned to answer this) or one sitting
    between turns. Neither word is decoration: a caller told ``interrupted`` has
    been told something happened, so the route answers ``idle`` whenever
    ``_work_is_running`` says nothing would be stopped rather than reporting a
    press that found an empty session as a press that stopped something.
    ``idle`` rides a 200 like every other honest answer here: a user pressing
    Stop on a session that has already settled has not made a mistake, and
    answering them with an error would put a failure in front of a press that
    succeeded.

    ``receipt`` is the RUNTIME's own sentence, verbatim and never composed
    here. It counts what actually settled and names anything that refused to
    die, which is knowledge only the owner has: a follower that re-worded it
    would be guessing at the number it is refusing to parse. It is ``""`` for
    ``idle`` because there is no owner sentence to report — an invented one
    would be the same class of overstatement the receipt itself is written to
    avoid.

    ``children_running`` and ``background_jobs`` are read off the follower's
    published roster, AFTER the interrupt when there was one, so the surface can
    word its own notice ("2 subagents are still running") without parsing prose.
    They are the follower's view at answer time and can lag the owner by a delta,
    so they are copy inputs and never authority — the receipt is. Split by job
    type because the two have different remaining levers: subagents die with the
    turn, a backgrounded ``bash`` job was deliberately never touched. On an
    ``idle`` answer they are not zeros by default either: nothing was stopped, so
    they describe what IS running, which is how a build that this rung
    deliberately spares is still visible beside an ``idle`` status.
    """

    status: Literal["interrupted", "idle"]
    receipt: str
    children_running: int
    background_jobs: int
    #: Set by the receipt journal when this answer was replayed rather than
    #: re-run (``DesktopReceipts.run``), and declared for the same reason
    #: ``MoveReceipt`` declares it: FastAPI validates the reply against this
    #: model as the route's ``response_model``, so an undeclared ``replayed``
    #: is silently dropped on the way out.
    replayed: bool = False


class JobCancelReceipt(BaseModel):
    """What a job cancel was ACKNOWLEDGED as, and nothing more.

    THE PRESS IS AN ACKNOWLEDGEMENT, NOT AN OUTCOME — the honesty rule every
    surface keeps (design spec §2.1): ``cancelled`` here means the session's
    manager received the cancel and signalled the job's runner; the row itself
    paints ``cancelled`` only when its own settle lands. That is also why
    there is no status field: after ``AsyncJobManager.cancel`` returns, the
    manager row reads ``cancelled`` while the runner is still unwinding, and
    any word about the job's state would be a claim this moment cannot
    support — the job row's next wire state is the outcome's own evidence.

    The UI reads no field off this receipt (its call site is typed
    ``unknown`` and converges on the canonical re-read either way); the
    fields exist for the route's tests and any later reader, not for a
    surface to paint from.
    """

    job_id: str
    cancelled: bool


class SupplementReceipt(BaseModel):
    """What a supplement control op was ACKNOWLEDGED as, in the runtime's own words.

    THE THREE OPS behind the Highlights block's controls (``cancel``,
    ``steer``, ``restart``; memo §2.7). ``receipt`` is the RUNTIME's word,
    verbatim and never composed or re-worded here -- the
    ``InterruptReceipt.receipt`` rule, one family over -- and its vocabulary is
    the closed set the runtime's ops answer with:

    * ``cancelled``        -- the running attempt was cut; a ``cancelled`` row
      is written (the row's own settle is the outcome's durable evidence,
      exactly as it is for a job cancel above);
    * ``steering``         -- the steer was ACCEPTED: the in-flight attempt was
      cut and version + 1 starts with the instruction, or -- when the named job
      was not the running one -- the request is QUEUED behind the running job
      (memo §2.9, depth 1; a newer request replaces the queued one). The word
      is the same either way BY DESIGN (the runtime's own test pins the queued
      case to ``steering``): the surface paints acceptance, never a claim that
      the new version started immediately;
    * ``restarting``       -- the restart was accepted, same queue rule;
    * ``already finished`` -- the NEUTRAL receipt for a job this op cannot act
      on: one that settled, one the runtime forgot, or a pair its identity gate
      refuses. The neutrality is deliberate (memo §2.7, reusing image-gen's
      ``ALREADY_FINISHED_NOTE``, which "must never wear the error ink or
      glyph"): a surface that lost a race with the job's own end must not be
      told something happened. A STALE JOB ID IS REFUSED BY THIS RECEIPT,
      never resolved onto a newer job -- the runtime's identity gate decides,
      and the route adds no lookup of its own.

    ``op``/``anchor``/``job`` echo the request's own identity so a caller can
    key a receipt to the pair it sent without correlating arrays: ``anchor`` is
    the answer the row rides under and ``job`` is the id the press named. Like
    ``JobCancelReceipt``'s fields, these exist for the route's tests and any
    later reader; the shipped UI reads none of them, converging on the live
    events and the canonical re-read either way.
    """

    op: Literal["cancel", "steer", "restart"]
    anchor: str
    job: str
    receipt: str


class MoveReceipt(BaseModel):
    """What a working-directory change did, and where it left the session.

    ``cwd`` is the directory now IN FORCE (absolute, normalised) and ``label``
    is the backend's own home-aware rendering of it. Both are returned because
    they are different facts: the caller compares the absolute path against the
    value the frontend state stream later reports, and prints the label, and
    only the process that owns the session knows how to spell ``~``.
    """

    cwd: str
    label: str
    #: ``set_working_directory``'s own vocabulary -- a COLD viewer is a field
    #: assignment and a BOUND one is a runtime rebind -- plus one route-level
    #: value, ``unchanged``, for a target the session is already in. Deliberately
    #: NOT a new enum to learn elsewhere: the two moved outcomes are the words
    #: the facade already returns, and ``unchanged`` is the receipt the TUI
    #: already prints for the same case ("already in ~/x").
    outcome: Literal["cold", "rebound", "unchanged"]
    #: Whether the move was about to make the user WAIT when it was sampled --
    #: i.e. ``AttachedSession.move_will_wait()`` immediately before the call.
    #: A HINT with the same status the TUI gives it, and deliberately NOT
    #: load-bearing for the UI, which cannot use a pre-call sample to narrate
    #: anything: it learns this value after the move has already happened.
    #: It is here so an operator (and the route's tests) can tell "the session
    #: restarted" from "the field moved under an engage that then failed".
    will_wait: bool
    #: Set by the receipt journal when this answer was replayed rather than
    #: re-run (``DesktopReceipts.run``), exactly as ``CreatedSession`` and
    #: ``CommandReceipt`` do. It MUST be a declared field and not merely a key
    #: the journal adds: FastAPI validates the reply against this model as the
    #: route's ``response_model``, so an undeclared ``replayed`` is silently
    #: dropped on the way out and a replay becomes indistinguishable from a
    #: fresh run. For a move that matters more than for a create: a client that
    #: cannot tell would narrate a restart that did not happen twice.
    replayed: bool = False


class NotificationClaim(BaseModel):
    """Whether THIS surface may raise the banner for one completion.

    ``false`` is an ordinary answer, not an error: another observer on this
    machine (a TUI watching the same session) claimed it first, or the token is
    unknown to the store. Either way the caller's correct behaviour is the
    same — stay quiet — so the distinction is deliberately not reported.

    Says nothing about whether the user READ anything: the claim writes the
    delivery watermark only, and the sidebar's unseen mark survives it.
    """

    claimed: bool


class PinState(BaseModel):
    """What a session's pin is, after the write that set it.

    Typed rather than ``dict[str, Any]`` for the reason ``AttentionState``
    gives below: the renderer's hand-written copy of this shape cannot drift
    from the authority silently.

    ``pinned`` echoes the state the caller ASKED for, not delta information —
    the request carries a desired state, so an idempotent retry returns exactly
    what the first call returned and the client can reconcile on it.
    """

    session_id: str
    pinned: bool


class ArchiveState(BaseModel):
    """What a session's archive is, after the write that set it.

    ``set_pin``'s shape deliberately, down to the field names: this is the same
    kind of verb on the same kind of address (a per-session flag the client
    reconciles its row on), so a renderer's pin handler and its archive handler
    are the same handler with a different flag rather than two conventions.

    Typed rather than ``dict[str, Any]`` for the reason :class:`PinState` gives:
    the renderer's hand-written copy of this shape cannot drift from the
    authority silently.

    ``archived`` echoes the state the caller ASKED for, not delta information —
    the request carries a desired state, so an idempotent retry returns exactly
    what the first call returned.
    """

    session_id: str
    archived: bool


class TemporaryState(BaseModel):
    """A conversation's temporary state after ``POST …/temporary``.

    ``ArchiveState``'s shape, except the flag is the row's full object read
    back from the store (``null`` after Keep), so the client reconciles the
    countdown as well as the flag.
    """

    session_id: str
    temporary: TemporaryInfo | None


class DeletedSession(BaseModel):
    """What a completed deletion reports: the id, and that it happened.

    NO CHILD COUNT HERE, deliberately, and the omission is the interface rather
    than an oversight: this answer is receipt-free and idempotent-adjacent (a
    retry after a lost response answers 404, which the client reads as "it is
    gone"), and every additional field is a field a retry cannot reproduce. The
    blast radius belongs in the CONFIRMATION a user reads before the request,
    which is where the TUI states it in words (see ``OperatorApp._cmd_delete``).

    ``deleted`` is always true: this model is only constructed on the success
    path, and a refusal is a 409 carrying a sentence instead.
    """

    session_id: str
    deleted: bool


class HumanUnread(BaseModel):
    """The latest still-unread direct outcome, even beneath newer ambient work."""

    sequence: int
    completion_token: str
    anchor_id: str
    kind: Literal["complete", "error"]
    at_ms: int


class AttentionState(BaseModel):
    """The shared read watermark, mirrored by the UI's `CompletionAttention`.

    Typed rather than `dict[str, Any]` so the renderer's hand-written copy of
    this shape cannot drift from the authority silently: the field set is the
    contract both sides agree on.
    """

    conversation_id: str
    completion_token: str | None
    anchor_id: str | None
    kind: Literal["complete", "error", "interrupted", "closed", "retired"] | None
    unseen: bool
    #: ``[published, acknowledged]`` -- monotonic per conversation, and
    #: independent of the runtime epoch, so it orders a conversation's own states
    #: rather than depending on arrival order.
    #:
    #: NOT a merge key: a heal deliberately REPUBLISHES a corrected state under
    #: the SAME pair, so a client that dropped an update whose revision did not
    #: advance would discard exactly the correction the heal exists to deliver.
    #: The bridge republishes on full-state inequality, and no client currently
    #: reads this field; it is a diagnostic ordering hint, and any future
    #: consumer must treat an equal pair as "possibly changed", never as stale.
    revision: list[int]
    human_unread: HumanUnread | None = None
    #: Absent on the cold list path; only a live runtime can answer it.
    supported: bool | None = None


class PresenceReceipt(BaseModel):
    """The acknowledgment of one delivery-presence beat.

    A receipt rather than a boolean because the client has to know WHEN to beat
    again, and deriving that from a value it hardcoded is how the two sides end
    up disagreeing about the lease after one of them is tuned. The server owns
    the TTL, so the server states it.
    """

    lease_seconds: int


class PresenceKinds(BaseModel):
    """Which notification kinds a connected desktop app claims it can deliver.

    ITS OWN MODEL because it is its own promise, narrower than "the app is
    reachable". The machine-wide feed carries COMPLETIONS ONLY, so a presence
    that claimed every kind would silence a background session's parked `ask`
    with nothing to replace it — the gate cards ride a per-session bridge the
    app holds only for the session it is displaying. Naming the kinds makes that
    limitation part of the wire rather than a property of today's feed.
    """

    can_notify_kinds: list[str]


class StoredFile(BaseModel):
    """One uploaded attachment, as the composer receives it back.

    The client holds this record while a file sits on the composer chip and
    sends ONLY its ``digest`` (plus display fields) in ``Prompt.files``: the
    bytes never ride the 900 kB control frame. ``path`` is the ORIGIN path the
    client supplied — provenance the transcript keeps — while
    ``stored_path`` is the retained copy inside the attachment store, which
    is what survives the user moving or deleting the original.

    The sidecar behind these fields deliberately stores only MIME and size
    (contract amendment 7): a repeat upload of identical bytes returns THIS
    send's name/path, never an earlier selection's.
    """

    digest: str
    name: str | None = None
    mime_type: str
    bytes: int
    path: str | None = None
    stored_path: str
    width: int | None = None
    height: int | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_dimensions(self, handler: Any, info: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            if data.get("width") is None:
                data.pop("width", None)
            if data.get("height") is None:
                data.pop("height", None)
        return data
