"""Opt-in display pages of the runtime's canonical durable replay.

The journal may contain hundreds of MB of ignored host checkpoints while its
conversation is only a few KB. Reuse the resident canonical replay, not a second
index or the live model context. Signed cursors name a replay cut, never a path;
appends preserve that cut, while prune/compaction/folding require reconciliation.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Callable, Iterable, Literal, Sequence, TypeGuard

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    model_serializer,
    model_validator,
)

from local_operator.harness.rows import (
    ask_gate_diverted_call_ids,
    is_harness_chrome,
    is_harness_notice_row,
    is_hidden_tool_message,
    is_internal_transcript_notice,
    without_ask_gate_divert,
)
from local_operator.harness.types import (
    AgentMessage,
    CustomMessage,
    Message,
    TextContent,
)
from local_operator.session.inline_ui_text import (
    INLINE_UI_IMAGE_GRID_V1,
    INLINE_UI_PROVIDER_LOGIN_V1,
    INLINE_UI_V1,
    project_inline_ui,
)
from local_operator.session.page_cache import retained_bytes
from local_operator.session.transcript import (
    audit_slice,
    collect_prunes,
    context_cut_index,
    context_preserved_turn_ids,
    first_message_index,
)

if TYPE_CHECKING:
    from local_operator.session.transcript import Transcript, TranscriptEntry

DISPLAY_HISTORY_CAPABILITY = "display-history-window-v1"

#: Separate from the capability above, and it MUST stay separate. That one is a
#: presence flag with no version handshake, so it cannot express "this runtime
#: also pages pre-compaction history". :class:`DisplayHistoryWindow` forbids
#: extra fields, so a runtime that emitted ``audit``/``audit_available`` to a
#: viewer built before those fields existed would fail that viewer's validation
#: and turn into a FAILED ATTACH — not a degraded one. Mixed builds against one
#: sessions directory are routine here (the global uv-tool runtime is updated
#: independently of a repo checkout's venv), so this is a live rollout hazard
#: rather than a theoretical one. The runtime emits the new fields only to a
#: viewer that negotiated this string.
DISPLAY_HISTORY_AUDIT_CAPABILITY = "display-history-audit-v1"

#: The ENTRY-TIME carriage: the ``{entry id: entry ts}`` join for the rows a
#: page carries. A THIRD string, separate from the two above for the reason they
#: are separate from each other — ``DisplayHistoryWindow`` forbids extra fields,
#: so a page carrying ``entry_times`` to a viewer built before the field existed
#: fails that viewer's validation and turns the attach into a FAILED ATTACH (the
#: hazard the audit comment above names). The runtime emits the field (with its
#: data) only to a viewer that negotiated this string.
DISPLAY_HISTORY_ENTRY_TIMES_CAPABILITY = "display-history-entry-times-v1"
# Separate negotiation: older DisplayHistoryWindow DTOs forbid unknown keys.
DISPLAY_HISTORY_PEER_CYCLE_CAPABILITY = "display-history-peer-cycle-records-v1"
DISPLAY_HISTORY_MESSAGES = 120
DISPLAY_HISTORY_BYTES = 512 * 1024

#: THE PEER VIEWER'S BOUNDED FORM OF AN OVERSIZED GROUP. A group larger than the
#: whole page budget answers ``full_required`` — "replay the transcript locally" —
#: which is exact for a viewer on THIS machine and impossible for one on another
#: device: a remote facade cannot read a journal it does not hold, so it refused
#: the bind outright ("this session's newest history is too large to send
#: here"), and because a mesh ``send``/``peek`` rides the same bound viewer, ONE
#: big newest row (a pasted log, a large tool result) made the whole session
#: unreachable from every other device — messages included. The bounded form
#: keeps every row of the group (ids, roles, tool-call ids and names, so the
#: page stays gap-free and the cursor still resolves) and cuts only the BODY of
#: rows too large to ride, with :data:`TRUNCATED_ENTRY_MARKER` naming the size
#: and the remedy. It is built ONLY when the exact page escalated, and served
#: only to a non-local viewer (``RuntimeServer`` decides by the connection's
#: locality), so a local viewer keeps today's exact replay byte for byte.
PEER_BOUNDED_MIN_MESSAGE_BYTES = 4 * 1024
TRUNCATED_ENTRY_MARKER = (
    "[truncated: this entry is {size:,} bytes, too large to show on this device; "
    "open the conversation on the device that holds it for the full entry]"
)

# Per RUNTIME, not per viewer: a fleet of sessions must not retain a full replay
# per speculative attach. Admission examines only the already bounded page,
# never walks the whole canonical history merely to decide whether to cache it.
#
# The byte instrument this cache sizes entries with used to live here and now
# lives in ``session/page_cache.py`` (``retained_bytes``): two caches needing the
# same walk is one cache too many for two copies of it, and the page cache needs
# the ``dataclass`` branch this one never did — its pages are plain dataclasses,
# not pydantic models, so a walk without that branch would account a 2 MiB page
# as a few dozen bytes.
DISPLAY_PAGE_CACHE_ENTRIES = 4
DISPLAY_PAGE_CACHE_BYTES = 2 * 1024 * 1024
_CACHE_CONTAINER_ALLOWANCE = 4096


class DisplayHistoryWindow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "reset", "full_required"] = "ok"
    conversation_id: str
    # Wire compat for the ``owner_epoch`` → ``runtime_epoch`` rename. Reads
    # accept BOTH keys, but the wire keeps emitting ``owner_epoch`` this
    # release: the DTO is ``extra="forbid"`` and crosses the socket, a
    # pre-rename viewer's DTO knows only ``owner_epoch``, and mixed-version
    # attach is supported — emitting the new key would fail that viewer's
    # ``model_validate`` on every page and break the attach outright (worse
    # than the degrade the rename was hedging against). The field therefore
    # stays named ``owner_epoch`` — ``model_dump`` emits the field name on
    # every wire route — and flips to ``runtime_epoch`` (name, emit, and
    # dropping the old validation choice together) in the release after this
    # PR, once no pre-rename viewer can attach.
    owner_epoch: str = Field(validation_alias=AliasChoices("owner_epoch", "runtime_epoch"))
    history_generation: int
    through_id: str | None
    messages: list[AgentMessage] = Field(default_factory=list)
    before_token: str | None = None
    snapshot_token: str | None = None
    has_more: bool = False
    total_message_count: int = 0
    theme_turn_count: int = 0
    opener_text: str = ""
    start: int = 0
    # Only seed identities already durable at this cut. These are NOT painted
    # IDs: older unseen messages must remain pageable without being suppressed.
    durable_seed_ids: list[str] = Field(default_factory=list)
    durable_seed_tool_ids: list[str] = Field(default_factory=list)
    #: This page carries PRE-COMPACTION rows: real history the model can no
    #: longer see. Its ``start`` is a journal coordinate, not a position in the
    #: context replay, so a consumer must not compare the two (see
    #: ``AttachedSession.load_older_display_page``, whose contiguity check is a
    #: context-coordinate assertion and is skipped for these pages).
    audit: bool = False
    #: Older rows exist behind the context cut and are reachable by paging.
    #: Lets the viewer say "earlier history above" at the moment the context
    #: phase drains, rather than claiming the conversation starts there.
    audit_available: bool = False
    #: ``{entry id: entry ts}`` for every row THIS page CARRIES, shipped only to
    #: a viewer that negotiated
    #: :data:`DISPLAY_HISTORY_ENTRY_TIMES_CAPABILITY`. The wire carries MESSAGES,
    #: not journal rows, and a message has no entry time of its own — so the only
    #: honest way a reader downstream can stamp a wire row with the moment it was
    #: WRITTEN (rather than the moment it was served) is for the owner to ship the
    #: join. The message id IS the entry id (``transcript.encode_message_payload``),
    #: so this is a plain id lookup for the reader.
    #:
    #: A row ABSENT from this map has NO provable entry time: it was subtracted
    #: from the display replay (a hidden wake delivery, a diverted ask), or it
    #: arrived live after the page. The honest reading of that absence is
    #: "unstated", never the reader's own clock — see ``DESKTOP_API.md``'s entry
    #: envelope and its consumer contract.
    #:
    #: It is a plain defaulted field so an owner that emitted pages before this
    #: existed serializes the byte-shape it always did; for an OLDER VIEWER the
    #: strip helper alongside the audit one is the belt to that braces.
    entry_times: dict[str, float] = Field(default_factory=dict)
    # Specialized renderer metadata is not an AgentMessage/provider payload.
    # Absence stays absent on direct/legacy pages, not a new default null key.
    peer_cycle_display_records: dict[str, Any] | None = None
    inline_ui: dict[str, Any] | None = None
    # Sync assembles a larger frame than history_page. Defer this sidecar
    # until the runtime knows the selected page and the actual frame budget.
    _sync_inline_ui: dict[str, Any] | None = PrivateAttr(default=None)

    @model_serializer(mode="wrap")
    def _omit_absent_sidecars(self, handler: Any) -> dict[str, Any]:
        payload = handler(self)
        if self.peer_cycle_display_records is None:
            payload.pop("peer_cycle_display_records", None)
        if self.inline_ui is None:
            payload.pop("inline_ui", None)
        return payload

    @model_validator(mode="before")
    @classmethod
    def _collapse_epoch_alias(cls, data: Any) -> Any:
        """Accept the epoch under either key, including both at once.

        ``AliasChoices`` consumes only the FIRST match and the model forbids
        extras, so a payload carrying ``owner_epoch`` AND ``runtime_epoch``
        raised ``extra_forbidden`` on the second key instead of validating.
        That is the one shape a producer mid-rename can emit — the old key for
        viewers that have not flipped, the new one for those that have — and a
        hard failure there breaks the attach outright. Collapse the pair to
        the single key the field reads.

        ``runtime_epoch`` wins when both are present: a payload that carries it
        comes from the newer producer, so its value is the authoritative one,
        and the alternative is honouring a key the rename is retiring. Delete
        with ``AliasChoices`` on the flip release.

        A ``mode="before"`` validator is handed the CALLER's object, not a
        pydantic-owned copy, so popping and assigning here would mutate the
        dict the caller passed to ``model_validate`` in place — the caller
        would lose ``runtime_epoch`` and see ``owner_epoch`` silently
        overwritten. Today's sole caller passes a fresh dict, but a caller
        that reuses a payload (validating one dict against two models, or
        logging it after validation) would be corrupted. Copy before
        rewriting.
        """
        if isinstance(data, dict) and "runtime_epoch" in data:
            data = dict(data)
            data["owner_epoch"] = data.pop("runtime_epoch")
        return data

    @property
    def runtime_epoch(self) -> str:
        """Runtime-internal name for the epoch while the wire key is held back.

        The wire emits ``owner_epoch`` this release (see the field above), so
        the FIELD carries the old name while the rename's internal callers —
        the capture path's parameter and claims, plus the tests — already use
        ``runtime_epoch``. This bridge keeps both names readable until the
        flip release swaps the field name and drops this property. Drop after
        the release that follows this PR.
        """
        return self.owner_epoch


#: Fields the audit capability introduced. Stripped for a viewer that did not
#: negotiate :data:`DISPLAY_HISTORY_AUDIT_CAPABILITY`; see its comment for why
#: emitting them unconditionally is an attach failure rather than noise.
AUDIT_WIRE_FIELDS = ("audit", "audit_available")


def strip_audit_fields(payload: dict[str, Any], *, audit_capable: bool) -> dict[str, Any]:
    """Drop the audit fields from a serialized page for an older viewer.

    THE one place that decision is implemented, mutating in place and returning
    the same dict so it composes with either kind of caller. A page reaches the
    wire by THREE routes, and every one of them must strip:

    * the attach sync push frame (``server.py``, ``_handle_auth``),
    * the ``history_page`` RPC (``_dispatch_payload``),
    * the ``frontend_sync`` RPC (``_dispatch_payload``), which an older viewer
      calls on every history refresh.

    Stripping in only some of them yields a viewer that attaches cleanly and
    then fails later — on its first scroll up, or on the first refresh after
    the runtime appends a row — which is a worse failure than any single route
    breaking on its own. Round 1 review found the third route unstripped after
    this docstring had asserted there were two: if a fourth is ever added,
    update this list in the same commit.
    """
    if not audit_capable:
        for name in AUDIT_WIRE_FIELDS:
            payload.pop(name, None)
    return payload


#: Fields the entry-time capability introduced. Stripped for a viewer that did
#: not negotiate :data:`DISPLAY_HISTORY_ENTRY_TIMES_CAPABILITY`; see its comment
#: for why emitting them unconditionally is an attach failure rather than noise.
ENTRY_TIME_WIRE_FIELDS = ("entry_times",)


def strip_entry_time_fields(
    payload: dict[str, Any], *, entry_times_capable: bool
) -> dict[str, Any]:
    """Drop the entry-time join from a serialized page for an older viewer.

    The exact discipline of :func:`strip_audit_fields`, and it applies on the
    SAME three routes (the attach push frame and the ``history_page`` /
    ``frontend_sync`` RPCs in ``server.py``): the hazard is the same one at the
    same nesting level — the page model forbids extras, so a viewer built before
    ``entry_times`` existed rejects a page that carries it, which is a FAILED
    ATTACH rather than a degrade. Mutates in place and returns the same dict so it
    composes with either kind of caller.
    """
    if not entry_times_capable:
        for name in ENTRY_TIME_WIRE_FIELDS:
            payload.pop(name, None)
    return payload


#: Message-level fields the input-mode carriage introduced (see
#: ``harness.types.Message``). Stripped for a viewer that did not negotiate
#: ``INPUT_MODE_CAPABILITY`` — the same hazard as ``AUDIT_WIRE_FIELDS`` one
#: nesting level deeper: these keys serialize on EVERY message (the nulls
#: included), and a pre-carriage viewer's ``Message`` forbids extras, so an
#: unstripped page or event is a hard ValidationError on that viewer — a
#: FAILED ATTACH, not a degrade. Only the WIRE drops them; the durable row
#: keeps them.
INPUT_WIRE_MESSAGE_FIELDS = ("input_mode", "input_path")


def strip_input_message(payload: Any) -> bool:
    """Pop the carriage fields from one serialized message, in place.

    Returns whether anything moved, so a caller rebuilding an envelope can
    pass the original through when there is nothing to strip. ``Any`` because
    the carriers are JSON containers by the time this runs: a non-dict entry
    (a custom row, a future encoding) is left alone rather than raising
    inside a relay.
    """
    if not isinstance(payload, dict):
        return False
    moved = False
    for name in INPUT_WIRE_MESSAGE_FIELDS:
        if name in payload:
            del payload[name]
            moved = True
    return moved


def strip_input_from_event(payload: Any) -> None:
    """Pop them from every message-bearing field of one serialized event.

    The message events carry a whole message under ``message``; a ``messages``
    list is walked too so a future batch-shaped event cannot reintroduce the
    hazard. In place — callers that must preserve a SHARED frame copy first
    (see ``server._strip_input_from_relay_frame``).
    """
    if not isinstance(payload, dict):
        return
    strip_input_message(payload.get("message"))
    messages = payload.get("messages")
    if isinstance(messages, list):
        for message in messages:
            strip_input_message(message)


def strip_input_metadata(payload: dict[str, Any], *, input_capable: bool) -> dict[str, Any]:
    """Drop the carriage fields from every message carrier a payload serializes.

    The counterpart of :func:`strip_audit_fields` for a message-level shape:
    ``input_mode``/``input_path`` ride EVERY serialized message, so "strip the
    page" means walking the carriers this wire has — a display page's
    ``messages`` list (the ``history_page`` reply), the same list nested under
    a sync payload's ``display_history``, and the sync payload's in-flight
    seed (``snapshot.live_events``), whose event dicts serialize a ``message``
    under the same model. ONE helper for all of them because stripping in only
    some yields a viewer that attaches cleanly and then fails on its first
    scroll or refresh — the audit precedent's own warning, one level deeper.

    Mutates in place and returns the same dict, so it composes with either
    serialization route.
    """
    if input_capable:
        return payload
    messages = payload.get("messages")
    if isinstance(messages, list):
        for message in messages:
            strip_input_message(message)
    display_history = payload.get("display_history")
    if isinstance(display_history, dict):
        nested = display_history.get("messages")
        if isinstance(nested, list):
            for message in nested:
                strip_input_message(message)
    snapshot = payload.get("snapshot")
    if isinstance(snapshot, dict):
        events = snapshot.get("live_events")
        if isinstance(events, list):
            for event in events:
                strip_input_from_event(event)
    return payload


def strip_peer_cycle_fields(payload: dict[str, Any], *, peer_cycle_capable: bool) -> dict[str, Any]:
    """Strip the optional field on ALL three old-client history wire routes."""
    if not peer_cycle_capable:
        payload.pop("peer_cycle_display_records", None)
    return payload


def wire_payload(
    window: DisplayHistoryWindow,
    *,
    audit_capable: bool,
    entry_times_capable: bool = False,
    peer_cycle_capable: bool = False,
) -> dict[str, Any]:
    """Serialize a page for one viewer, honouring what that viewer negotiated."""
    return strip_peer_cycle_fields(
        strip_entry_time_fields(
            strip_audit_fields(window.model_dump(mode="json"), audit_capable=audit_capable),
            entry_times_capable=entry_times_capable,
        ),
        peer_cycle_capable=peer_cycle_capable,
    )


def _sign(payload: dict[str, Any], key: bytes) -> str:
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    data = base64.urlsafe_b64encode(raw).decode()
    return data + "." + hmac.new(key, data.encode(), hashlib.sha256).hexdigest()


def _verify(token: str, key: bytes) -> dict[str, Any]:
    if len(token) > 4096:
        raise ValueError("invalid history token")
    try:
        data, signature = token.split(".")
        expected = hmac.new(key, data.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            raise ValueError("invalid history token")
        value = json.loads(base64.urlsafe_b64decode(data))
        if not isinstance(value, dict):
            raise ValueError("invalid history token")
        return value
    except (ValueError, TypeError) as exc:
        raise ValueError("invalid history token") from exc


class _DisplayWindowCache:
    """Private detached page templates; no model/context consumer sees them."""

    def __init__(self) -> None:
        self.entries: OrderedDict[tuple[object, ...], tuple[DisplayHistoryWindow, int]] = (
            OrderedDict()
        )
        self.retained_bytes = 0

    def get(self, key: tuple[object, ...]) -> DisplayHistoryWindow | None:
        cached = self.entries.get(key)
        if cached is None:
            return None
        self.entries.move_to_end(key)
        # Rendering and seed annotation mutate returned models. A shared cached
        # Message would poison later attaches and violate replay's ownership.
        return cached[0].model_copy(deep=True)

    def put(self, key: tuple[object, ...], page: DisplayHistoryWindow) -> None:
        size = retained_bytes((key, page), DISPLAY_PAGE_CACHE_BYTES - _CACHE_CONTAINER_ALLOWANCE)
        if size is None:
            return
        previous = self.entries.pop(key, None)
        if previous is not None:
            self.retained_bytes -= previous[1]
        while self.entries and (
            len(self.entries) >= DISPLAY_PAGE_CACHE_ENTRIES
            or self.retained_bytes + size > DISPLAY_PAGE_CACHE_BYTES - _CACHE_CONTAINER_ALLOWANCE
        ):
            _, (_, removed) = self.entries.popitem(last=False)
            self.retained_bytes -= removed
        self.entries[key] = (page.model_copy(deep=True), size)
        self.retained_bytes += size


def display_window(
    transcript: Transcript,
    *,
    conversation_id: str,
    # Held at ``owner_epoch`` for one release: the runtime-side callers pass
    # this by keyword from ``session.py``, whose owner is the remaining
    # owner→runtime identifier pass, not this wire-compat PR. The value flows
    # into the ``runtime_epoch`` DTO field and token claims below.
    owner_epoch: str,
    through_id: str | None,
    before: str | None = None,
    anchor: str = "",
    max_messages: int = DISPLAY_HISTORY_MESSAGES,
    max_wire_bytes: int = DISPLAY_HISTORY_BYTES,
    durable_seed_tools: frozenset[str] = frozenset(),
    bound_oversized: bool = False,
    inline_ui_sidecars: bool = False,
    inline_ui_provider_login: bool = False,
    inline_ui_image_grid: bool = False,
) -> DisplayHistoryWindow:
    """Reuse exact bounded display requests, never the mutable public replay.

    A signed ``before`` token owns its cut, irrespective of the newer cursor
    the caller passes beside it. The token itself is part of the key, so no
    validation is bypassed: only the exact request already validated at this
    generation/epoch can hit. Invalid/reset requests are never retained.
    """
    cache = transcript._display_window_cache
    if cache is None:
        cache = transcript._display_window_cache = _DisplayWindowCache()
    key = (
        conversation_id,
        owner_epoch,
        transcript._history_generation,
        transcript._history_page_key,
        None if before is not None else through_id,
        # The paging PHASE needs no key term of its own: it is carried inside
        # the signed ``before`` token, which is already keyed here, and the two
        # phases mint structurally different token payloads. So a context page
        # and an audit page can never collide on one key, and — because the
        # phase is only ever read from a signature this runtime minted — a viewer
        # cannot ask for audit rows without having been handed a cursor to them.
        before,
        anchor,
        max_messages,
        max_wire_bytes,
        durable_seed_tools,
        # A bounded page and the exact page for the same cut are different
        # answers; sharing a slot would hand a local viewer the cut rows.
        bound_oversized,
        inline_ui_sidecars,
        inline_ui_provider_login,
        inline_ui_image_grid,
    )
    cached = cache.get(key)
    if cached is not None:
        return cached
    inline_ui_sources: dict[str, Message] | None = {} if inline_ui_sidecars else None
    page = _capture_display_window(
        transcript,
        conversation_id=conversation_id,
        runtime_epoch=owner_epoch,
        through_id=through_id,
        before=before,
        anchor=anchor,
        max_messages=max_messages,
        max_wire_bytes=max_wire_bytes,
        durable_seed_tools=durable_seed_tools,
        bound_oversized=bound_oversized,
        inline_ui_sources=inline_ui_sources,
    )
    # Replay creates fresh models, but nested JSON-ish tool/provider payloads
    # may still share children with journal dictionaries. The mutable display
    # response must own those children even on a cold or non-admitted request.
    # Copy only the selected page, never the whole canonical history.
    page = page.model_copy(deep=True)
    from local_operator.harness.peer_cycle_display import BUILDING, attach_page_records

    page = attach_page_records(page, transcript, max_wire_bytes=max_wire_bytes)
    if inline_ui_sources:
        _attach_page_inline_ui(
            page,
            inline_ui_sources,
            max_wire_bytes=max_wire_bytes,
            provider_login=inline_ui_provider_login,
            image_grid=inline_ui_image_grid,
        )
    # A page whose peer-cycle proof is still ``building`` (no current index
    # was in memory; the refresh is armed, not awaited) is served but NOT
    # cached: the cache key is the cut, which the refresh does not move, so a
    # cached copy would pin "not ready" for every later read of this cut.
    proof = page.peer_cycle_display_records
    building = isinstance(proof, dict) and proof.get("status") == BUILDING
    if page.status != "reset" and not building:
        cache.put(key, page)
    return page


#: Marks a backward cursor as belonging to the audit phase rather than to the
#: context replay. Carried inside the SIGNED token, so a viewer cannot ask for
#: an audit page it was not handed a cursor for.
_AUDIT_PHASE = "audit"


def _audit_entry_cursor(transcript: Transcript) -> str | None:
    """Entry id the audit phase resumes from, or ``None`` if nothing precedes.

    Returns an ENTRY ID, never a journal index, and the token signs that id for
    the same reason ``TranscriptPage`` addresses rows by id: ``compact_file``
    rewrites the journal in place, so an integer offset minted before a
    compaction points at a different row afterwards \u2014 it does not fail, it
    silently lies. An id that no longer resolves is detectable, and the resolve
    failure is answered with ``status="reset"`` so the viewer re-syncs.
    """
    entries = transcript._entries
    cut = context_cut_index(entries, quiet=True)
    if getattr(transcript, "has_prefix", False) is True:
        # Suffix-only load: the resident list starts at the cut's anchor, so the
        # cut is resolved in it, and "a message precedes the cut" is the prefix
        # flag the open computed. Same id the eager scan returns, no re-read.
        if not transcript.prefix_flag("has_message"):
            return None
        return entries[cut].id if cut < len(entries) else _AUDIT_TAIL_CURSOR
    first = first_message_index(entries)
    # Nothing precedes the context replay: this conversation really does begin
    # where the context phase ends, and the chain terminates there as before.
    if first is None or first >= cut:
        return None
    return entries[cut].id if cut < len(entries) else _AUDIT_TAIL_CURSOR


#: The audit window's first cursor when the context cut sits past the last
#: journal row (an empty kept suffix). Distinct from an entry id so it cannot
#: collide with one.
_AUDIT_TAIL_CURSOR = "\x00audit-tail"


def _hoisted_turn_ids(
    transcript: Transcript, entries: Sequence[TranscriptEntry] | None = None
) -> frozenset[str]:
    """Cached :func:`context_preserved_turn_ids` for the current journal state.

    Cached because it is asked once per audit page and is not cheap: it runs the
    same shed/cap filter the context replay does, over a scan of the whole entry
    list, and measured 88 ms on the 231 MB reference journal — which would have
    dominated a page that otherwise costs ~8 ms and put this feature outside its
    budget on exactly the sessions it exists for.

    Keyed on ``_history_generation``, which the transcript already bumps on
    every compaction and prune — the only events that can change which turns are
    hoisted. An append cannot, because only the LATEST compaction's payload is
    read and appending does not create one.
    """
    generation = transcript._history_generation
    cached = transcript._audit_hoisted_cache
    if cached is not None and cached[0] == generation:
        return cached[1]
    resolved = frozenset(
        context_preserved_turn_ids(entries if entries is not None else transcript._entries)
    )
    transcript._audit_hoisted_cache = (generation, resolved)
    return resolved


def _capture_audit_window(
    transcript: Transcript,
    *,
    envelope: dict[str, Any],
    claims: dict[str, Any],
    max_messages: int,
    max_wire_bytes: int,
    inline_ui_sources: dict[str, Message] | None,
) -> DisplayHistoryWindow:
    """One backward page of PRE-COMPACTION history.

    Deliberately a separate function from :func:`_capture_display_window`
    rather than a branch inside it, mirroring the split in
    :func:`~local_operator.session.transcript.replay_entries`: the two phases
    answer different questions ("what may the model see" vs "what did the
    conversation contain") and share no coordinate space. This one's ``start``
    is a JOURNAL index; that one's is a position in the context replay. Fusing
    them would make every later edit have to remember which coordinate it is
    holding, and the first one to forget reintroduces the unreachable-history
    defect from the other side.

    The counts this page does NOT touch are as load-bearing as the rows it
    returns. ``total_message_count``, ``theme_turn_count`` and ``opener_text``
    stay CONTEXT-derived and are left at their defaults here, because the TUI
    reads the first as a monotonic context-growth signal for its presentation
    cache and the second as the growth gate for conversation retitling.
    Inflating them by an audit depth of 17,000 rows would invalidate every
    cached presentation and re-fire the retitle gate across every session on
    the machine.
    """
    # Audit pages are the one display path that needs prefix rows in full:
    # ``entries()`` reads them back (counted). Off the boot path — only a reader
    # scrolling above the compaction cut gets here. A paged offset reader is the
    # follow-up (design brief §6 split).
    entries = transcript.entries()
    cursor = str(claims.get("end_entry_id") or "")
    if cursor == _AUDIT_TAIL_CURSOR:
        end_index = len(entries)
    else:
        end_index = next((i for i, entry in enumerate(entries) if entry.id == cursor), -1)
        # The signed id no longer resolves: ``compact_file`` replaced the file
        # under an outstanding cursor. Reset is the honest answer — the viewer
        # re-syncs and re-pages rather than being handed rows from a coordinate
        # space that no longer exists.
        if end_index < 0:
            return DisplayHistoryWindow(status="reset", **envelope)
    first = first_message_index(entries)
    if first is None or end_index <= first:
        return DisplayHistoryWindow(
            **envelope,
            messages=[],
            before_token=None,
            has_more=False,
            start=end_index,
            audit=True,
            audit_available=False,
        )
    prunes = collect_prunes(entries)
    # The one place the two phases can OVERLAP. The context page re-emits the
    # latest compaction's ``preserved_user_turns`` at its head, under the
    # ORIGINAL row ids — and those same rows sit below the cut, where this
    # phase replays them in place. Delivered twice, the TUI's mount-time id
    # dedupe drops the second, so the visible symptom is a row that is silently
    # MISSING from the audit page rather than one shown twice. Suppress the
    # audit copy: the reader has already been shown that row by the context
    # page it scrolled through to get here.
    hoisted = _hoisted_turn_ids(transcript, entries)
    messages, indices, window_start = audit_slice(
        entries,
        transcript._attachments,
        end_index=end_index,
        limit=max_messages,
        prunes=prunes,
    )
    # The audit phase serves stored rows verbatim, so a hidden wake delivery
    # (a patience fire) survives here as its CustomMessage — subtract it by the
    # same entry-id set the context phase uses. The context phase's own arm is
    # above; both phases must agree about which rows a viewer never sees.
    hidden_ids = _hidden_wake_entry_ids(transcript)
    if hidden_ids:
        kept = [
            (message, index)
            for message, index in zip(messages, indices)
            if str(getattr(message, "id", "")) not in hidden_ids
        ]
        messages = [message for message, _ in kept]
        indices = [index for _, index in kept]
    # A hidden tool's OWN rows — the patience arm's call/result pair — are no
    # store shapes here but rendered ``Message``s, so the fire's id-set arm
    # cannot see them: the two-shape rule in ``harness.rows`` does (R2-1).
    # Owner-side, like the fire: every viewer build, old included, receives
    # clean rows. The audit row for a tool result carries its ``tool_name``
    # and the call row its ``tool_calls``, exactly as the context phase sees
    # them, so both phases ask the one predicate.
    kept = [
        (message, index)
        for message, index in zip(messages, indices)
        if not is_hidden_tool_message(message)
    ]
    messages = [message for message, _ in kept]
    indices = [index for _, index in kept]
    # THE ASK GATE's divert rows (design docs/design/ask-gate.md §3): a
    # diverted ask leaves NO user-visible trace, so the owner subtracts BOTH
    # of its rows here — the marked result by the message predicate and the
    # call chip by the call-id set those results name — and every viewer
    # build, old included, receives clean rows. The same owner-side shape the
    # patience pair and the wake fire above take, and the reason it must be
    # owner-side: a plan-less client cannot read a marker it predates.
    divert_ids = ask_gate_diverted_call_ids(messages)
    if divert_ids:
        kept = []
        for message, index in zip(messages, indices):
            stripped = without_ask_gate_divert(message, divert_ids)
            if stripped is None:
                continue
            kept.append((stripped, index))
        messages = [message for message, _ in kept]
        indices = [index for _, index in kept]
    if hoisted:
        kept = [
            (message, index)
            for message, index in zip(messages, indices)
            if message.id not in hoisted
        ]
        messages = [message for message, _ in kept]
        indices = [index for _, index in kept]
    # Trim from the LEFT to fit the frame budget, so the page stays contiguous
    # with the cursor it was fetched for and the next cursor is simply the row
    # this page begins at. Matches the context phase, which also drops whole
    # groups off its left edge rather than truncating prose.
    used = 0
    keep = 0
    for offset in range(len(messages) - 1, -1, -1):
        source = messages[offset]
        messages[offset] = _history_prose_message(source)
        cost = _message_wire_bytes(messages[offset]) + 1
        if used + cost > max_wire_bytes - 8192 and keep:
            break
        used += cost
        keep += 1
        if inline_ui_sources is not None and _inline_ui_source(source):
            inline_ui_sources[source.id] = source
    if not keep and messages:
        # A single row exceeds the whole frame budget. The context phase
        # answers this with ``full_required``, which escalates to a local
        # replay; that escalation is meaningless here (it would rebuild the
        # model's history, which does not contain this row at all). Return the
        # oversized row alone instead — one row over budget is a frame the
        # transport will refuse, but returning nothing strands the chain.
        keep = 1
    trimmed = bool(keep) and keep < len(messages)
    if keep:
        messages = messages[len(messages) - keep :]
        indices = indices[len(indices) - keep :]
    # Where the NEXT page resumes. Normally the window's own left edge, so the
    # chain advances by a whole window even when this page delivered nothing —
    # which happens for real, when every row in the window was a hoisted
    # preserved turn the context phase already showed. Minting the cursor from
    # the surviving rows instead would re-mint the cursor this page was fetched
    # with, and the chain would spin on one window forever: a hang, not a wrong
    # answer.
    #
    # The exception is a page the BYTE budget trimmed. There the rows below the
    # kept ones were dropped for size, not because they were already shown, so
    # the next page must resume at the first row kept or they are skipped.
    start = indices[0] if (trimmed and indices) else window_start
    more = start > first
    before_token = (
        _sign(
            dict(envelope, phase=_AUDIT_PHASE, end_entry_id=entries[start].id),
            transcript._history_page_key,
        )
        if more
        else None
    )
    return DisplayHistoryWindow(
        **envelope,
        messages=messages,
        before_token=before_token,
        has_more=more,
        start=start,
        audit=True,
        audit_available=more,
        # The audit phase serves stored journal rows verbatim, so their entry
        # times are the owner's own and the join is total here too — the desktop
        # reader pages back INTO these rows, and a page without the join would
        # make them all "unstated" for no reason.
        entry_times=_entry_time_join(entries, messages),
    )


def _hidden_wake_entry_ids(transcript: Transcript) -> frozenset[str]:
    """Entry ids of every hidden wake delivery in this journal.

    ONE scan feeding both display phases, so the context replay and the audit
    replay cannot come to different answers about which rows a viewer never
    sees. Keyed on entry ID because that is the identity the render carries
    through (``convert_to_llm`` passes the custom message's id onto the user
    message it mints, and the audit phase serves the stored row as-is).

    O(journal) but only over in-memory entries, and only for journals that
    contain one; the common case is a walk that finds nothing. Cheap enough to
    run per page, which is what keeps it honest — a cached set would need
    invalidation on every append.
    """
    from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE
    from local_operator.session.transcript import projection_entries

    ids: set[str] = set()
    # wake_prompt is a keep-set type, so prefix rows are in the projection.
    for entry in projection_entries(transcript):
        payload = entry.payload
        if str(payload.get("custom_type", "")) != WAKE_PROMPT_MESSAGE_TYPE:
            continue
        details = payload.get("details")
        if isinstance(details, dict) and details.get("hidden"):
            ids.add(entry.id)
    return frozenset(ids)


def _entry_time_join(
    entries: Sequence[TranscriptEntry], messages: Sequence[AgentMessage]
) -> dict[str, float]:
    """``{entry id: entry ts}`` for the rows a page CARRIES, and nothing more.

    WHY NOT THE WHOLE JOURNAL: the display window is bounded
    (``DISPLAY_HISTORY_MESSAGES`` / ``DISPLAY_HISTORY_BYTES``) and the join is
    sized to what rides the page — at most ~120 pairs (~2 KB) against a journal
    that can hold 17,000 entries. The scan of ``entries`` is the same O(journal)
    walk :func:`_hidden_wake_entry_ids` already pays per page, so this adds no new
    order and the map stays inside the frame budget that already guards the page.

    TOTAL OVER WHAT THE PAGE CARRIES, and only over that: every rendered row is
    minted from a journal entry and keeps its id (``convert_to_llm`` passes the
    custom message's id on; ``encode_message_payload`` writes the entry id as the
    message id), so a carried row always resolves. A row the display replay
    SUBTRACTED — a hidden wake delivery, a diverted ask's chips — is ABSENT from
    both the page and this map: absent, not joinless.
    """
    carried = {str(getattr(message, "id", "")) for message in messages}
    carried.discard("")
    return {entry.id: entry.ts for entry in entries if entry.id in carried}


def _carried_entry_times(
    transcript: Transcript, messages: Sequence[AgentMessage]
) -> dict[str, float]:
    """:func:`_entry_time_join` for the context phase, prefix rows included.

    A suffix-only load keeps only rows from the newest compaction's anchor
    resident, yet the context replay hoists that compaction's preserved user
    turns, which precede the anchor, onto the page. Joining over the resident
    list alone dropped their times (PR #4591 review R1), so ask the transcript,
    whose open scan kept a ``ts`` for every prefix row (no re-read). Doubles
    without the method keep the old resident-list join.
    """
    resolve: Callable[[Iterable[str]], dict[str, float]] | None = getattr(
        transcript, "entry_times_for", None
    )
    if not callable(resolve):
        return _entry_time_join(transcript._entries, messages)
    return resolve(str(getattr(message, "id", "")) for message in messages)


def _inline_ui_source(message: AgentMessage) -> TypeGuard[Message]:
    return (
        isinstance(message, Message)
        and message.role == "assistant"
        and message._inline_ui_source_version == 1
    )


def _history_prose_message(message: AgentMessage) -> AgentMessage:
    # Project before measuring or truncating the page so a widget never eats
    # the prose budget or leaks as a partial fence. Replay still owns the source.
    if not _inline_ui_source(message):
        return message
    source = message.text
    text = project_inline_ui(
        source,
        streaming=False,
        source_version=message._inline_ui_source_version,
        capabilities=frozenset(),
    )["text"]
    if text == source:
        return message

    # Join before projection so a fence spanning content blocks cannot escape.
    content = []
    first_text = True
    for block in message.content:
        if not isinstance(block, TextContent):
            content.append(block)
        elif first_text:
            if text:
                content.append(block.model_copy(update={"text": text}))
            first_text = False
    return message.model_copy(update={"content": content})


def _attach_page_inline_ui(
    page: DisplayHistoryWindow,
    sources: dict[str, Message],
    *,
    max_wire_bytes: int,
    provider_login: bool = False,
    image_grid: bool = False,
) -> None:
    from local_operator.session.runtime.inline_ui_egress import (
        _attach,
        fit_optional_carrier,
        strip_null_inline_ui_rows,
    )

    # Fit optional metadata after selection and peer-cycle records. A rich
    # viewer must get exactly the same page and cursor as a prose-only viewer.
    budget = max_wire_bytes - 8192 - len(json.dumps(page.model_dump(mode="json")).encode())
    if budget <= 0:
        return
    capabilities = {INLINE_UI_V1}
    if provider_login:
        capabilities.add(INLINE_UI_PROVIDER_LOGIN_V1)
    if image_grid:
        capabilities.add(INLINE_UI_IMAGE_GRID_V1)
    valid_rows: list[tuple[Message, Message]] = []
    original_messages: dict[str, Any] = {}
    for row in page.messages:
        source = sources.get(row.id)
        if source is None or not isinstance(row, Message):
            continue
        projection = project_inline_ui(
            source.text,
            streaming=False,
            source_version=source._inline_ui_source_version,
            capabilities=frozenset(capabilities),
        )
        if projection["text"] != row.text:
            # Bounded peer rows can have a shortened body; the original
            # offsets are not a valid contract for that replacement text.
            continue
        valid_rows.append((row, source))
        widgets = projection.get("inline_ui", {}).get("widgets", [])
        if widgets:
            original_messages[row.id] = {
                "version": 1,
                "text": projection["text"],
                "widgets": widgets,
            }
    original = page.model_dump(mode="json")
    if original_messages:
        original["inline_ui"] = {"version": 1, "messages": original_messages}

    def fit_base(base: dict[str, Any]) -> dict[str, Any]:
        extras: dict[str, Any] = {}
        for row, source in valid_rows:
            # Recompute the base projection rather than filtering an already
            # evicted superset. Provider metadata above is restoration input only.
            projection = project_inline_ui(
                source.text,
                streaming=False,
                source_version=source._inline_ui_source_version,
                capabilities=frozenset({INLINE_UI_V1}),
            )
            trial = extras.copy()
            _attach(trial, row.id, projection, include_text=True)
            if len(json.dumps(trial).encode()) <= budget:
                extras = trial
        base_out = {key: value for key, value in base.items() if key != "inline_ui"}
        if "inline_ui" in extras:
            base_out["inline_ui"] = extras["inline_ui"]
        return base_out

    restored = fit_optional_carrier(
        original,
        provider_login=provider_login,
        image_grid=image_grid,
        fit_base=fit_base,
        fits=lambda candidate: len(json.dumps({"inline_ui": candidate.get("inline_ui")}).encode())
        <= budget,
    )
    page.inline_ui = strip_null_inline_ui_rows(restored.get("inline_ui"))


def _message_wire_bytes(message: AgentMessage) -> int:
    """The bytes one row costs on the display socket (same rule as the page loop)."""
    return len(json.dumps(message.model_dump(mode="json")).encode())


def _text_prefix_within(text: str, max_bytes: int) -> str:
    """The longest-ish prefix of ``text`` whose JSON-escaped form fits ``max_bytes``.

    Halving rather than an exact search: escaping can grow a character up to six
    bytes (``\\uXXXX``), so a character count is not a byte count, and the prefix
    is a courtesy preview rather than content anybody depends on.
    """
    if max_bytes <= 0:
        return ""
    prefix = text[:max_bytes]
    while prefix and len(json.dumps(prefix).encode()) > max_bytes:
        prefix = prefix[: len(prefix) // 2]
    return prefix


def bounded_display_message(message: AgentMessage, max_bytes: int) -> AgentMessage:
    """``message`` itself when it fits ``max_bytes``, else a marked, bounded copy.

    The copy keeps the row's IDENTITY — ``id``, role, timestamp, tool-call ids
    and names, ``tool_call_id``/``tool_name``/``is_error``/``stop_reason`` — so
    paging, tool-card pairing and dedupe by id keep working, and replaces the
    body with a text preview plus :data:`TRUNCATED_ENTRY_MARKER`. Media blocks are
    dropped rather than cut (a half base64 image is corrupt, not shorter), tool
    arguments are emptied, and ``provider_payload`` (replay-only, never painted)
    is dropped. Never mutates ``message``: the original is the canonical row.
    """
    size = _message_wire_bytes(message)
    if size <= max_bytes:
        return message
    marker = TRUNCATED_ENTRY_MARKER.format(size=size)
    if isinstance(message, Message):
        text = "".join(block.text for block in message.content if isinstance(block, TextContent))
        preview = _text_prefix_within(text, max(0, max_bytes // 2 - len(marker) - 256))
        body = f"{preview}\n\n{marker}" if preview else marker
        return message.model_copy(
            update={
                "content": [TextContent(text=body)],
                "tool_calls": [
                    call.model_copy(update={"arguments": {}, "raw_arguments": None})
                    for call in message.tool_calls
                ],
                "provider_payload": None,
            }
        )
    if isinstance(message, CustomMessage):
        update: dict[str, Any] = {"details": {"truncated": marker}}
        if isinstance(getattr(message, "content", None), str):
            update["content"] = marker
        return message.model_copy(update=update)
    return message


def _bounded_group(group: Sequence[AgentMessage], budget: int) -> list[AgentMessage]:
    """``group`` with each row cut to an equal share of ``budget`` (floor-bounded)."""
    share = max(PEER_BOUNDED_MIN_MESSAGE_BYTES, budget // max(1, 2 * len(group)))
    return [bounded_display_message(message, share) for message in group]


def _capture_display_window(
    transcript: Transcript,
    *,
    conversation_id: str,
    runtime_epoch: str,
    through_id: str | None,
    before: str | None = None,
    anchor: str = "",
    max_messages: int = DISPLAY_HISTORY_MESSAGES,
    max_wire_bytes: int = DISPLAY_HISTORY_BYTES,
    durable_seed_tools: frozenset[str] = frozenset(),
    bound_oversized: bool = False,
    inline_ui_sources: dict[str, Message] | None = None,
) -> DisplayHistoryWindow:
    """Return complete replay rows, with tool call/result groups kept together.

    A single group larger than the byte budget explicitly requests the existing
    full local replay path. It is never replaced by a prefix or marked complete.
    The authenticated attach has already established access to that transcript.
    """
    generation = transcript._history_generation
    envelope: dict[str, Any] = dict(
        conversation_id=conversation_id,
        runtime_epoch=runtime_epoch,
        history_generation=generation,
        through_id=through_id,
    )
    claims = None
    if before is not None:
        claims = _verify(before, transcript._history_page_key)
        if claims.get("conversation_id") != conversation_id:
            raise ValueError("history token belongs to another conversation")
        # Wire compat: tokens minted before the ``owner_epoch`` →
        # ``runtime_epoch`` rename carry the old claims key, and a mismatch
        # here reads as status="reset" — a silent window reset plus a
        # full-replay refetch, not an error — so read old-then-new. Drop the
        # ``owner_epoch`` read after the release that follows this PR.
        claims_epoch = claims.get("owner_epoch")
        if claims_epoch is None:
            claims_epoch = claims.get("runtime_epoch")
        if claims_epoch != runtime_epoch or claims.get("history_generation") != generation:
            return DisplayHistoryWindow(status="reset", **envelope)
        through_id = claims.get("through_id")
        envelope["through_id"] = through_id
        if claims.get("phase") == _AUDIT_PHASE:
            return _capture_audit_window(
                transcript,
                envelope=envelope,
                claims=claims,
                max_messages=max_messages,
                max_wire_bytes=max_wire_bytes,
                inline_ui_sources=inline_ui_sources,
            )
    try:
        history = transcript.build_llm_history(through_id=through_id) if through_id else []
    except ValueError:
        return DisplayHistoryWindow(status="reset", **envelope)
    # Agent guidance has no display seat. Remove it before computing positions,
    # counts and byte budgets; dropping it in the viewer would lose visible rows
    # at a page boundary. The owner still builds the model's replay separately.
    history = [
        message
        for message in history
        if not is_internal_transcript_notice(getattr(message, "custom_type", None))
    ]
    # HIDDEN WAKE DELIVERIES ARE SUBTRACTED FROM THE DISPLAY REPLAY, not from
    # the model's (design §8.2.2 item 4). ``build_llm_history`` is the model's
    # replay, in which a wake delivery legitimately appears as a user turn —
    # that is how the fire reaches the agent — but a hidden (patience) fire
    # must reach ONLY the agent. ``convert_to_llm`` carries the custom
    # message's id onto the rendered user message, so the ids we collected off
    # the journal find their renders here, one for one.
    hidden_ids = _hidden_wake_entry_ids(transcript)
    if hidden_ids:
        history = [
            message for message in history if str(getattr(message, "id", "")) not in hidden_ids
        ]
    # The arm's OWN tool rows (the call and its result) are a second shape the
    # fire's id-set cannot see — rendered ``Message``s, not wake customs — and
    # they must be subtracted for the same reason (R2-1: without this the
    # owner→viewer window served ``tool_calls=[patience]`` / ``tool_name=
    # 'patience'`` rows straight to desktop clients). Display-only: the model's
    # replay keeps the pair, or the agent cannot see the wait it armed.
    history = [message for message in history if not is_hidden_tool_message(message)]
    # THE ASK GATE's divert rows (design docs/design/ask-gate.md §3), the
    # context phase's arm of the same owner-side subtraction the audit phase
    # above runs: a diverted ask's RESULT (the marker) and its CALL chip both
    # go, so every viewer build renders nothing for it. The model's own
    # replay is untouched — it is built by the session, not from this page,
    # and the model must read the decision-point note.
    divert_ids = ask_gate_diverted_call_ids(history)
    if divert_ids:
        cleaned: list[AgentMessage] = []
        for message in history:
            stripped = without_ask_gate_divert(message, divert_ids)
            if stripped is not None:
                cleaned.append(stripped)
        history = cleaned
    # These identities belong to the SAME durable cut as the page. Derive
    # them before discarding the full replay, including on an oversized page;
    # a subscribing session must not reconstruct history a second time.
    seed_tool_ids = (
        [
            str(message.tool_call_id)
            for message in history
            if isinstance(message, Message)
            and message.role == "tool"
            and message.tool_call_id in durable_seed_tools
        ]
        if durable_seed_tools
        else []
    )
    total = len(history)
    end = int(claims["position"]) if claims is not None else total
    if end < 0 or end > total:
        raise ValueError("invalid history page position")
    # Message.tool_results are rendered on their preceding call's card. Do not
    # split that group across pages, or a settled call looks interrupted until
    # an unrelated scroll fetch happens to supply the result.
    result_positions = {
        message.tool_call_id: index
        for index, message in enumerate(history)
        if isinstance(message, Message) and message.role == "tool"
    }
    boundaries = [0]
    paired_through = -1
    for index, message in enumerate(history):
        if index > paired_through and index and getattr(message, "role", "") != "tool":
            boundaries.append(index)
        for call in getattr(message, "tool_calls", ()):
            paired_through = max(paired_through, result_positions.get(call.id, index))
    boundaries.append(total)
    if anchor:
        wanted = next(
            (
                index
                for index, message in enumerate(history)
                if message.id == anchor
                or any("tool:" + call.id == anchor for call in getattr(message, "tool_calls", ()))
            ),
            None,
        )
        if wanted is None:
            return DisplayHistoryWindow(status="reset", **envelope)
        # Include the anchor and a real viewport's worth after it. The TUI can
        # page in either direction using the snapshot token without guessing IDs.
        end = next((b for b in boundaries if b >= min(total, wanted + max_messages // 2)), total)
    start = end
    selected: list[AgentMessage] = []
    used = 0
    for left in reversed([b for b in boundaries if b < end]):
        group = [_history_prose_message(message) for message in history[left:start]]
        # Match the socket's JSON encoding, including escaped non-ASCII text;
        # a character budget or UTF-8-only estimate understates that frame.
        cost = sum(_message_wire_bytes(m) + 1 for m in group)
        if (
            bound_oversized
            and not selected
            and not anchor
            and used + cost > max_wire_bytes - 8192
            and len(group) <= max_messages
        ):
            # THE PEER VIEWER'S ANSWER to the one case below that escalates
            # (see ``PEER_BOUNDED_MIN_MESSAGE_BYTES``): the newest group cannot
            # ride whole, so its rows ride bounded and marked instead of the page
            # escalating to a local replay the remote viewer cannot perform. Only
            # the FIRST group selected, and never an anchored read, so every
            # other group is exact and older pages are reached by the same token.
            group = _bounded_group(group, max_wire_bytes - 8192)
            cost = sum(_message_wire_bytes(m) + 1 for m in group)
        if used + cost > max_wire_bytes - 8192 or len(selected) + len(group) > max_messages:
            if not selected or (
                anchor
                and not any(
                    m.id == anchor
                    or any("tool:" + c.id == anchor for c in getattr(m, "tool_calls", ()))
                    for m in selected
                )
            ):
                # One group is larger than the whole frame budget, so the
                # reader escalates to a local replay of the model's history.
                # That replay reaches the start of the CONTEXT phase and stops
                # there — so hand it the audit cursor on the way out, or the
                # pre-compaction rows become unreachable for exactly the
                # sessions most likely to contain an oversized group. The
                # cursor stays valid across the escalation because it names an
                # entry id, not a position in the chain being abandoned.
                audit_entry = _audit_entry_cursor(transcript)
                return DisplayHistoryWindow(
                    status="full_required",
                    durable_seed_tool_ids=seed_tool_ids,
                    before_token=(
                        _sign(
                            dict(envelope, phase=_AUDIT_PHASE, end_entry_id=audit_entry),
                            transcript._history_page_key,
                        )
                        if audit_entry is not None
                        else None
                    ),
                    audit_available=audit_entry is not None,
                    **envelope,
                )
            break
        if inline_ui_sources is not None:
            for source in history[left:start]:
                if _inline_ui_source(source):
                    inline_ui_sources[source.id] = source
        selected[0:0] = group
        used += cost
        start = left
        if len(selected) >= max_messages:
            break
    token_fields = dict(envelope)
    snapshot_token = _sign(dict(token_fields, position=total), transcript._history_page_key)
    # The audit handoff. When the context replay is drained, the conversation
    # does NOT necessarily begin here: everything before the compaction cut is
    # still on disk, and before this it was simply unaddressable (measured on
    # the reference journal: 327 of 17,349 rows reachable). Mint a cursor into
    # the audit phase instead of terminating the chain.
    audit_entry = _audit_entry_cursor(transcript) if not start else None
    audit_available = audit_entry is not None
    if start:
        before_token = _sign(dict(token_fields, position=start), transcript._history_page_key)
    elif audit_entry is not None:
        before_token = _sign(
            dict(token_fields, phase=_AUDIT_PHASE, end_entry_id=audit_entry),
            transcript._history_page_key,
        )
    else:
        before_token = None
    return DisplayHistoryWindow(
        **envelope,
        messages=selected,
        # The id→ts join over the rows THIS page carries, so a reader downstream
        # can stamp a wire row with its true entry time instead of its serve time.
        # Through the transcript, not ``_entries``: on a suffix-only load the
        # page also carries hoisted preserved turns, which are PREFIX rows.
        entry_times=_carried_entry_times(transcript, selected),
        durable_seed_tool_ids=seed_tool_ids,
        before_token=before_token,
        snapshot_token=snapshot_token,
        has_more=before_token is not None,
        total_message_count=total,
        start=start,
        audit_available=audit_available,
        # The retitle gate counts CONVERSATION turns, and a harness notice is
        # not one: a carried-forward notice copy inflated this figure by eight
        # on the session this fixes, and the gate reads the number, not the
        # rows, so an inflated unit retitles on nothing the operator said.
        theme_turn_count=sum(
            getattr(m, "role", "") in ("user", "assistant") and not is_harness_notice_row(m)
            for m in history
        ),
        # The opener names the conversation, and a title is read by a person.
        # A row the harness wrote is not the user's opening prompt (see
        # ``harness/rows.py``), so it must not title a thread "[model switch]
        # You are now running as …" — nor the elision notice, whose text reads
        # "[... harness-injected message(s) ... were also dropped; these were not
        # authored by the user]" and was the title on the reported session. The
        # rows an older build already wrote are why this checks provenance
        # rather than trusting the role alone.
        #
        # ``total_message_count`` is deliberately NOT filtered: it is the unit
        # the reader's paging is checked against, so it has to keep counting
        # exactly the rows delivered.
        opener_text=next(
            (
                m.text[:256]
                for m in history
                if isinstance(m, Message)
                and m.role == "user"
                and not is_harness_notice_row(m)
                and not is_harness_chrome(m.text)
            ),
            "",
        ),
    )
