"""Team Bridge taint latch and the egress tier decision (finding S-38, slice 1).

WHY THIS EXISTS
---------------
Team Bridge delivers text written by people outside this machine (another
tenant's member, a guest in a shared room) into a session's context: as a
``team_bridge_message`` card, or as a ``bridge`` tool result that carries
inbound message or room text (a mailbox body, a room page, a shared-history
page; see :func:`bridge_result_is_inbound` for the exact rule). A directory
listing, a send receipt and an error notice do not count.
Screening (``team_bridge/client.py``) is a probabilistic first layer. When an
injected instruction gets through it, the cheapest exfiltration route was the
read-tier web tools: ``web_fetch``, ``read https://…``, ``web_search`` and
``web_read`` never reached the approval gate, so in ``ask`` mode a model could
put a secret into a URL with nobody asked. The rules, threat model and
accepted risks are written down in ``docs/security/team-bridge-egress.md``.

STATUS, IN THE ONLY WORDS ALLOWED: closed for ask mode; accepted risk in
auto/yolo. A session running auto -- the ``tool_approval_mode: auto`` machine
default or its own ``/approvals auto`` (one rule since #3928) -- or ``--yolo``,
or one whose host declared an unattended ``--tools`` inventory
naming the tool, still runs these calls unattended. That is a recorded
product decision, not an oversight; do not describe this module as closing
S-38 outright.

WHAT IT DOES
------------
* **The latch** (:class:`BridgeTaintLatch`). A session latches the first time
  inbound bridge content reaches it, and never unlatches: only ``/new`` or a fresh
  session starts clean. Taint has no epoch shorter than the session, because
  the hostile text survives the turn, compaction, pruning, the assistant's
  restatement of it and anything fetched while tainted. The
  state is persisted as one host bookkeeping row
  (:data:`BRIDGE_TAINT_LATCH_TYPE`) in the append-only transcript, so it rides
  resume, fork and ``/move`` with no new sidecar. Custom bookkeeping entries
  never render to the model (``Transcript.append_custom``). A full re-scan of
  the in-memory journal is the backstop for a failed row write or a
  transcript that predates this module.
* **The seam** (:func:`escalate_for_bridge_taint`). Called from the loop's
  ONE tier decision (``harness/loop.py`` ``_runner_result``). It may only
  raise a tier, or refuse; it never lowers one.
* **The card rules** (:func:`requires_person`, :func:`session_grant_covers`).
  Every card raised in a latched session is Allow/Deny only and no mode change
  answers a parked one. An auto grant covers a latched session whichever
  scope it came from (#3928): the latch suspends no grant.
* **Propagation between sessions.** The latch follows bridge text wherever it
  is carried, in both directions:

  - PUSH: a ``hub`` send/steer/ask from a latched session stamps the child
    message (:data:`BRIDGE_TAINT_DETAILS_KEY`), and a live parent/child pair is
    linked so whichever latches first latches the other (:func:`link_latches`)
    -- a child's report always flows to its parent, and a parent can write
    anything into a running child.
  - PULL: any tool result that carries ANOTHER session's transcript content
    (``sessions`` peek in every mode, a mesh peek or mesh reply, ``read``/
    ``grep`` of a file under another session's directory) is a source when
    that session is latched -- or when its state cannot be determined, which
    is every mesh peer today, because no peer reports it (fail closed).
    The stamp is :data:`BRIDGE_TAINT_DETAILS_KEY` in the result's
    ``details``; it feeds the same latch, it is not a second gate.

FAIL-CLOSED INVARIANT. Nothing on this path catches an exception
and carries on as "clean". An error deriving taint means tainted; an error
classifying a call means ``write``; an unparseable target means egress. The
codebase's habitual ``except Exception: logger.debug(...)`` wrapper is
forbidden here (a guard test greps for it).
"""

from __future__ import annotations

import ipaddress
import logging
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

#: The host bookkeeping row that records the latch. Written once per session,
#: at the first source (or at a latched parent's child spawn). A custom ENTRY
#: (``Transcript.append_custom``), so it never enters LLM context.
BRIDGE_TAINT_LATCH_TYPE = "bridge_taint_latch"

#: The card type a screened inbox delivery is appended as
#: (``harness/message_types.py``). Restated here, not imported, because this
#: leaf module must not import the team-bridge package (the loop imports us).
TEAM_BRIDGE_MESSAGE_TYPE = "team_bridge_message"

#: The ``tool_name`` of the Team Bridge tool. A result of this tool is a source
#: only when :func:`bridge_result_is_inbound` says it carries inbound text: the
#: name alone no longer decides (a directory listing, a send receipt and a
#: refusal latched sessions that had read nothing a teammate wrote). Anything the
#: allowlist does not positively recognise still counts, so a new op or a shape
#: change fails closed.
BRIDGE_TOOL_NAME = "bridge"

#: The ``details`` key that marks a message (a tool result, or a host card
#: such as a ``hub_message``) as carrying another latched session's content.
#: Only ever written as ``True``: a clean result carries no key, so untainted
#: rows stay byte-identical.
BRIDGE_TAINT_DETAILS_KEY = "bridge_taint"

#: The ``details`` key that marks a ``bridge`` tool result (or external
#: ``team_bridge_message`` card) as having read content from an external
#: (cross-tenant Crossing) channel. Used by both :func:`bridge_result_is_inbound`
#: (so external reads always latch the egress gate) and
#: :func:`entry_has_external_read_taint` (so external channel content can never
#: drive mutating Crossing ops or privileged owner actions without explicit
#: fresh owner intent).
EXTERNAL_READ_TAINT_KEY = "external_read_taint"

Tier = Literal["read", "write", "exec"]

#: WHERE the latch's content came from (UX round 1, U1). It picks the WORDING
#: of the card notice and the refused-auto receipt, and nothing else (the
#: paused-auto notice it also worded was retired with #3928; its i18n keys
#: stay until a separate cleanup): every tier, card and grant decision reads only
#: ``latched`` (a guard test asserts the decision is identical for both
#: kinds). Without it, a reply from the user's OWN laptop over the mesh was
#: announced as "a message from a teammate's agent", which made an accurate
#: warning look wrong.
#:
#: * ``agent_message`` -- a Team Bridge card or a ``bridge`` tool result
#:   carrying inbound text reached THIS session directly.
#: * ``other_session`` -- the content arrived through another session or
#:   device: a ``sessions`` peek, a mesh reply or peek, a ``read``/``grep``
#:   under another session's directory, a spill or archive copy, or a
#:   parent/child link. That session may itself hold an Agent message (or be
#:   undeterminable, which counts), so its copy says "may contain".
#:
#: ``agent_message`` wins when both latched: it is the stronger, more specific
#: statement and it is true. It is also the reading of an older latch row
#: with no kind, so a transcript written before this field keeps its wording.
SOURCE_AGENT_MESSAGE = "agent_message"
SOURCE_OTHER_SESSION = "other_session"
SourceKind = Literal["agent_message", "other_session"]
_SOURCE_KINDS: frozenset[str] = frozenset({SOURCE_AGENT_MESSAGE, SOURCE_OTHER_SESSION})

#: The latch row's ``details`` key carrying the kind. Additive inside version
#: 1: a reader that does not know it ignores it, and a row without it reads
#: as ``agent_message``.
LATCH_ROW_KIND_KEY = "source_kind"

#: Search providers whose wire shape is a plain index lookup (verified in
#: security round 2: DDG HTML POST, Brave ``/res/v1/web/search``, SerpAPI
#: ``engine=google``). An ALLOWLIST, so a provider added later starts on the
#: safe side. SearXNG joins only when its endpoint is loopback/private
#: (:func:`index_only_provider`). Every other id -- tavily, deepseek,
#: perplexity, exa, parallel -- is an answer engine or live crawler, which can
#: itself dereference an attacker URL (S-43).
INDEX_ONLY_PROVIDERS: frozenset[str] = frozenset({"brave", "serpapi", "duckduckgo"})

#: Per-tool op allowlists for the durable cross-session writers (S-44). Under
#: taint every op NOT listed escalates to ``write``: a planted instruction in a
#: project description or an agent profile is read later by a clean session.
#: An allowlist so a new op starts gated. ``team`` is deliberately absent: its
#: account-scope writes already pass ``_authorize_account_profile_write``,
#: which is stricter (team-bridge-egress.md: "Seam") -- adding it here would be a second gate.
DURABLE_WRITER_READ_OPS: Mapping[str, frozenset[str]] = {
    "project": frozenset({"list", "show"}),
    "library": frozenset({"stats", "list", "get", "conventions"}),
    "agent": frozenset({"list", "show", "search", "org_list"}),
    "tags": frozenset({"list"}),
    "skill": frozenset({"list", "show"}),
}

#: The refusal for a search an approval could not make meaningful (S-53):
#: approval never widens the provider set, so a forced answer-engine provider
#: or an empty filtered chain is refused with no card. Model-facing text.
SEARCH_PROVIDER_REFUSAL = (  # i18n: ignore model-facing tool refusal
    "answer-engine and live-crawl search providers are unavailable while this "
    "conversation holds a message from a teammate's agent (Agent messages); "
    "configure an index-only provider "
    "(brave, serpapi, duckduckgo, or a private searxng) or start a new session"
)

#: Internal URL schemes ``read`` resolves locally (``tools/builtin.py``). Any
#: other ``scheme://`` target is treated as egress: fail closed.
_LOCAL_READ_SCHEMES = frozenset(
    {"skill", "spill", "tool", "guide", "mcp", "scratchpad", "file", "artifact", "library"}
)

#: A host-shaped token, three alternatives:
#:
#: * two or more dot-separated labels ending in a letter-led TLD-like label,
#:   Unicode labels included (``\w`` is Unicode-aware on ``str`` patterns, so an
#:   IDNA host typed in its native script matches as well as its ``xn--`` form);
#: * an IPv4 literal (``93.184.216.34``), whose last label is all digits;
#: * an IPv6-looking run of at least two colons (``2001:db8::1``).
#:
#: Deliberately broad -- ``Next.js``, ``README.md`` and a ``10:30:00`` clock
#: time match, which are counted false positives, because a DNS-exfil host
#: (``<canary>.atk.test``) must never slip through.
_HOST_TOKEN = re.compile(
    r"[\w-]+(?:\.[\w-]+)*\.[^\W\d_][\w-]*"
    r"|\b\d{1,3}(?:\.\d{1,3}){3}\b"
    r"|[0-9A-Fa-f]{0,4}(?::[0-9A-Fa-f]{0,4}){2,7}"
)


# -- sources -------------------------------------------------------------------


def details_stamped(details: Any) -> bool:
    """Whether a ``details`` mapping carries the cross-session taint stamp."""
    return isinstance(details, Mapping) and details.get(BRIDGE_TAINT_DETAILS_KEY) is True


def stamp_details(details: dict[str, Any] | None, latched: bool) -> dict[str, Any] | None:
    """Add the taint stamp to a result's ``details`` when ``latched``.

    Never writes ``False``: a clean result keeps exactly the details it had.
    """
    if not latched:
        return details
    stamped = dict(details or {})
    stamped[BRIDGE_TAINT_DETAILS_KEY] = True
    return stamped


def _tool_payload_stamped(provider_payload: Any) -> bool:
    # ``Message.from_tool_result`` keeps a result's details under
    # ``provider_payload["details"]`` (harness bookkeeping, never sent to a
    # provider), so that is where the stamp lands on a live tool message.
    return isinstance(provider_payload, Mapping) and details_stamped(
        provider_payload.get("details")
    )


#: ``details`` keys that carry text a person outside this machine wrote. A refusal
#: or an ``ack`` result with one of them is not the harmless shape it looks like.
_BODY_KEYS = ("content", "text")


def bridge_result_is_inbound(provider_payload: Any) -> bool:
    """Whether a ``bridge`` tool result carries inbound text, judged by its shape.

    ``provider_payload["details"]`` is the tool's own outcome dict (see
    ``Message.from_tool_result``), the same on a live message and on its durable
    row, so the live check and the resume scan share this one rule. It returns
    ``False`` only for a shape the tool builds with no teammate-written body:

    * a refusal: ``ok`` false, no ``content``/``text`` (``_error``, owner_changed);
    * a write receipt: ``ok`` true and a ``receipt_stage`` string (send, reply,
      dm, channel_post), or the reply guard's ``skipped`` duplicate result;
    * an ``ack`` result: ``state`` working/done, no ``content``/``text``;
    * a ``channel_create`` result: ``state`` ``created`` with a ``conversation_id``;
    * a directory listing: ``ok`` true and a ``members`` list.

    Everything else (``take_up``, history and thread pages, ``react``,
    ``channels``, private room rosters, the shared reads, a missing, empty or
    unrecognised ``details``)
    returns ``True``: a new op or a changed shape fails closed. The receipt,
    ``members`` and ``skipped`` shapes are therefore load-bearing; an op that
    returns inbound text must never reuse them (``team_bridge/tool.py``
    ``_post_receipt``).

    Known residual, accepted on the operator's instruction: a directory listing
    and an error notice can quote short strings other people chose (display and
    endpoint names). See ``docs/security/team-bridge-egress.md``.
    """
    details = provider_payload.get("details") if isinstance(provider_payload, Mapping) else None
    if not isinstance(details, Mapping) or not details:
        return True
    if details.get(EXTERNAL_READ_TAINT_KEY) is True:
        return True
    ok = details.get("ok")
    has_body = any(key in details for key in _BODY_KEYS)
    if ok is False:
        return has_body
    if ok is not True:
        return True
    if isinstance(details.get("receipt_stage"), str):
        return False
    if details.get("skipped") is True:
        return False
    if details.get("state") in ("working", "done") and not has_body:
        return False
    if details.get("state") == "created" and isinstance(details.get("conversation_id"), str):
        return False
    if isinstance(details.get("members"), list):
        return False
    return True


def message_is_taint_source(message: Any) -> bool:
    """Whether one live message carries Team Bridge content into context.

    Dispatches on the concrete type FIRST. This runs over every live message
    on every tool call of a clean session, and a ``getattr`` miss on a
    pydantic ``Message`` (it has no ``custom_type``) goes through pydantic's
    ``__getattr__`` and raises internally -- about 5 µs per message, which put
    tens of milliseconds on each call of a long session (review R2). Unknown
    shapes still take the duck-typed path so they are judged, never skipped.
    """
    from local_operator.harness.types import CustomMessage, Message

    if isinstance(message, Message):
        if message.role != "tool":
            return False
        if message.tool_name == BRIDGE_TOOL_NAME and bridge_result_is_inbound(
            message.provider_payload
        ):
            return True
        return _tool_payload_stamped(message.provider_payload)
    if isinstance(message, CustomMessage):
        return message.custom_type == TEAM_BRIDGE_MESSAGE_TYPE or details_stamped(message.details)
    if getattr(message, "custom_type", None) == TEAM_BRIDGE_MESSAGE_TYPE:
        return True
    if details_stamped(getattr(message, "details", None)):
        return True
    if getattr(message, "role", None) != "tool":
        return False
    payload = getattr(message, "provider_payload", None)
    if getattr(message, "tool_name", None) == BRIDGE_TOOL_NAME and bridge_result_is_inbound(
        payload
    ):
        return True
    return _tool_payload_stamped(payload)


def message_source_kind(message: Any) -> SourceKind | None:
    """The source kind of one live message, or ``None`` when it is no source.

    :meth:`BridgeTaintLatch.observe` calls this for every live message, a
    clean session's included, but it delegates to
    :func:`message_is_taint_source` first and returns ``None`` for a
    non-source, so it only costs more than that check on a source. A Bridge
    card or an inbound ``bridge`` result is an Agent message; any other source is a
    stamp, which only cross-session routes write.
    """
    if not message_is_taint_source(message):
        return None
    if getattr(message, "custom_type", None) == TEAM_BRIDGE_MESSAGE_TYPE:
        return SOURCE_AGENT_MESSAGE
    # The same predicate as the source test, so a bridge row that is a source
    # only by its stamp is not mislabelled as an Agent message.
    if (
        getattr(message, "role", None) == "tool"
        and getattr(message, "tool_name", None) == BRIDGE_TOOL_NAME
        and bridge_result_is_inbound(getattr(message, "provider_payload", None))
    ):
        return SOURCE_AGENT_MESSAGE
    return SOURCE_OTHER_SESSION


def latch_row_kind(payload: Mapping[str, Any]) -> SourceKind:
    """The kind a latch row records; an old row (or an unknown value) is ``agent_message``.

    Only a ``str`` is looked up (S-R5-1): a forged list or dict value would
    raise ``TypeError`` on the set lookup, and a raise here used to stop the
    durable scan before ``mark()``. Anything else reads as the stronger
    ``agent_message`` wording.
    """
    details = payload.get("details")
    kind = details.get(LATCH_ROW_KIND_KEY) if isinstance(details, Mapping) else None
    if isinstance(kind, str) and kind in _SOURCE_KINDS:
        return kind  # type: ignore[return-value]
    return SOURCE_AGENT_MESSAGE


def entry_source_kind(entry_type: str, payload: Mapping[str, Any]) -> SourceKind | None:
    """The source kind of one durable row (the latch row included), or ``None``."""
    if not entry_is_taint_source(entry_type, payload):
        return None
    if entry_type == "custom":
        return latch_row_kind(payload)
    if payload.get("custom_type") == TEAM_BRIDGE_MESSAGE_TYPE:
        return SOURCE_AGENT_MESSAGE
    if (
        payload.get("role") == "tool"
        and payload.get("tool_name") == BRIDGE_TOOL_NAME
        and bridge_result_is_inbound(payload.get("provider_payload"))
    ):
        return SOURCE_AGENT_MESSAGE
    return SOURCE_OTHER_SESSION


def entry_is_taint_source(entry_type: str, payload: Mapping[str, Any]) -> bool:
    """Whether one durable transcript row is a source, or the latch row itself."""
    if entry_type == "custom":
        return payload.get("custom_type") == BRIDGE_TAINT_LATCH_TYPE
    if entry_type != "message":
        return False
    if payload.get("custom_type") == TEAM_BRIDGE_MESSAGE_TYPE:
        return True
    if details_stamped(payload.get("details")):
        return True
    if payload.get("role") != "tool":
        return False
    provider_payload = payload.get("provider_payload")
    if payload.get("tool_name") == BRIDGE_TOOL_NAME and bridge_result_is_inbound(provider_payload):
        return True
    return _tool_payload_stamped(provider_payload)


def entry_has_external_read_taint(entry_type: str, payload: Mapping[str, Any]) -> bool:
    """Whether one transcript row carries content from an external Crossing channel.

    Matches:
    * a ``bridge`` tool result whose outcome ``details`` carries
      ``external_read_taint: True`` (any read from an ``external: true`` channel
      or a Crossing listing);
    * a ``team_bridge_message`` card whose ``details`` marks ``external_channel``
      or ``bridge_receipt.conversation.external`` as ``True``.
    """
    if entry_type != "message" or not isinstance(payload, Mapping):
        return False
    if payload.get("custom_type") == TEAM_BRIDGE_MESSAGE_TYPE:
        details = payload.get("details")
        if not isinstance(details, Mapping):
            return False
        if details.get(EXTERNAL_READ_TAINT_KEY) is True or details.get("external_channel") is True:
            return True
        receipt = details.get("bridge_receipt")
        if isinstance(receipt, Mapping):
            conv = receipt.get("conversation")
            if isinstance(conv, Mapping) and conv.get("external") is True:
                return True
        return False
    if payload.get("role") == "tool" and payload.get("tool_name") == BRIDGE_TOOL_NAME:
        provider_payload = payload.get("provider_payload")
        details = provider_payload.get("details") if isinstance(provider_payload, Mapping) else None
        return isinstance(details, Mapping) and details.get(EXTERNAL_READ_TAINT_KEY) is True
    return False


class BridgeTaintLatch:
    """The session's monotonic Team Bridge taint state.

    ``entries`` returns the transcript's durable rows as ``(type, payload)``
    pairs for the backstop scan; ``write_row`` persists the latch row (it may
    raise -- the latch is set in memory regardless and a warning is logged).
    """

    def __init__(
        self,
        *,
        inherited: bool = False,
        entries: Callable[[], Iterable[tuple[str, Mapping[str, Any]]]] | None = None,
        mirror: bool = False,
    ) -> None:
        self.inherited = bool(inherited)
        #: A VIEWER's copy of the owner's latch (``AttachedSession``), marked
        #: from the owner's per-card ``bridge_latched`` flag. It drives the
        #: viewer's card redraw only: the owner announces the latch-time notice
        #: through its own notice stream, so a host must not announce it again
        #: for a mirror, and the owner's runtime stays the enforcer.
        self.mirror = bool(mirror)
        self._latched = self.inherited
        #: Wording only (see :data:`SOURCE_AGENT_MESSAGE`). A child inheriting a
        #: latched parent's taint got it through another session.
        self._kind: SourceKind | None = SOURCE_OTHER_SESSION if self.inherited else None
        self._entries = entries
        #: Whether the durable journal is known to carry the latch row.
        self.row_present = False
        #: Whether the backstop scan has completed once WITHOUT error. A
        #: scan that raised is never cached as clean (§3.6): it is retried.
        self._scanned = False
        #: Memo of the live message list already scanned by :meth:`observe`.
        #: The loop's context list is append-only between tool calls; this
        #: records that list's identity and the exact objects observed so the
        #: next clean call scans only the newly appended suffix. A different
        #: list, a pop/truncation or any replaced prefix object falls back to
        #: a full scan (see ``observe``).
        self._seen_messages: object | None = None
        self._seen_prefix: tuple[Any, ...] = ()
        #: Called once, with no argument, the moment the latch first sets in
        #: this process (the latch-time notice and grant suspension hang here).
        self.on_latched: list[Callable[[], None]] = []

    @property
    def latched(self) -> bool:
        """The cached state only (no scan). Use :meth:`is_latched` to decide."""
        return self._latched

    @property
    def kind(self) -> SourceKind:
        """Which notice wording applies. ``agent_message`` when unknown (the old wording)."""
        return self._kind or SOURCE_AGENT_MESSAGE

    def mark(self, kind: SourceKind = SOURCE_AGENT_MESSAGE) -> bool:
        """Set the latch. Returns True when this call is what set it.

        ``kind`` is wording only. The default is ``agent_message`` so a caller
        that names no source keeps the pre-kind wording; every cross-session
        route passes ``other_session``. A later ``agent_message`` upgrades an
        ``other_session`` latch (and clears ``row_present`` so the writer
        records the stronger kind); nothing ever downgrades it.
        """
        if self._latched:
            if kind == SOURCE_AGENT_MESSAGE and self._kind != SOURCE_AGENT_MESSAGE:
                self._kind = SOURCE_AGENT_MESSAGE
                self.row_present = False
            return False
        self._latched = True
        self._kind = kind
        for callback in list(self.on_latched):
            # A callback failure must not unset or hide the latch; it is
            # reported loudly, never at debug.
            try:
                callback()
            except Exception:  # noqa: BLE001 - the latch stays set; logged at warning
                logger.warning("bridge taint latch callback failed", exc_info=True)
        return True

    def observe(self, messages: Iterable[Any]) -> bool:
        """Latch on any source among live messages. Returns the latched state."""
        if self._latched and self._kind == SOURCE_AGENT_MESSAGE:
            return True
        # An ``other_session`` latch keeps looking, for wording only: a direct
        # Agent message later upgrades the kind. That costs the same pass a
        # clean session pays on every call.
        if isinstance(messages, (list, tuple)):
            count = len(messages)
            if count == 0:
                # The no-argument default is ``observe(())``: callers such as
                # ``is_latched()`` and ``context_is_latched(ctx)`` ask about the
                # durable latch without passing the live list. An empty scan
                # finds no source and must not throw away the memo that makes
                # the next real tool-call scan incremental (review N1).
                if messages == ():
                    return self._latched
                if messages is not self._seen_messages:
                    self._seen_messages = messages
                    self._seen_prefix = ()
                return self._latched
            prefix = self._seen_prefix
            if (
                self._seen_messages is messages
                and count >= len(prefix)
                and all(seen is current for seen, current in zip(prefix, messages, strict=False))
            ):
                start = len(prefix)
            else:
                start = 0
            for index in range(start, count):
                kind = message_source_kind(messages[index])
                if kind is not None:
                    self._seen_messages = messages
                    self._seen_prefix = tuple(messages)
                    self.mark(kind)
                    if kind == SOURCE_AGENT_MESSAGE:
                        return True
            self._seen_messages = messages
            self._seen_prefix = tuple(messages)
            return self._latched
        for message in messages:
            kind = message_source_kind(message)
            if kind is not None:
                self.mark(kind)
                if kind == SOURCE_AGENT_MESSAGE:
                    return True
        return self._latched

    def observe_entries(self, rows: Iterable[tuple[str, Mapping[str, Any]]]) -> bool:
        """Latch on any source among durable rows (commit observer / scan)."""
        row_kind: SourceKind | None = None
        for entry_type, payload in rows:
            if not entry_is_taint_source(entry_type, payload):
                continue
            # S-R5-1: the row IS a source, so the latch sets whatever the kind
            # lookup does. The kind is wording only; a lookup that raises on a
            # tampered row falls back to the stronger wording instead of
            # skipping ``mark()`` and leaving the cached state unlatched.
            try:
                kind = entry_source_kind(entry_type, payload) or SOURCE_AGENT_MESSAGE
            except Exception:  # noqa: BLE001 - wording only; the latch is still set below
                logger.warning(
                    "bridge taint source kind unreadable; using agent_message", exc_info=True
                )
                kind = SOURCE_AGENT_MESSAGE
            if entry_type == "custom":
                if row_kind != SOURCE_AGENT_MESSAGE:
                    row_kind = kind
            self.mark(kind)
            if self._kind == SOURCE_AGENT_MESSAGE:
                # Stop at the first Agent message (R6): the latch is monotonic
                # and this kind is final, so the rest of the journal cannot
                # change either answer. An ``other_session`` hit keeps reading,
                # for WORDING only -- the gate already has its answer. Whether
                # the row already exists is checked separately, in O(1), by
                # the writer.
                break
        if row_kind is not None and row_kind == self._kind:
            # The durable row already says what the latch says; a row with a
            # weaker kind than the latch now holds is rewritten.
            self.row_present = True
        return self._latched

    def is_latched(self, live_messages: Iterable[Any] = ()) -> bool:
        """Decide taint for one call. Never fails open.

        Order: the cached latch; the live context the model actually saw (a
        bridge result from earlier in THIS turn may not be durable yet); then,
        once per session object, a full scan of the durable journal from row 0
        (not the bounded provenance scan, which stops at 400 rows -- T13).
        """
        if self._latched:
            if self._kind != SOURCE_AGENT_MESSAGE:
                # Wording only, never the decision: the call is latched
                # whatever this finds. Guarded because §3.6 forbids an error
                # here from reaching the caller as anything but "latched".
                try:
                    self.observe(live_messages)
                except Exception:  # noqa: BLE001 - wording only; the latch stays set
                    logger.warning("bridge taint kind upgrade failed", exc_info=True)
            return True
        try:
            if self.observe(live_messages):
                return True
            if not self._scanned and self._entries is not None:
                self.observe_entries(self._entries())
                self._scanned = True
            elif self._entries is None:
                self._scanned = True
        except Exception:  # noqa: BLE001 - §3.6: an error deriving taint means tainted
            logger.warning(
                "bridge taint derivation failed; treating this call as tainted",
                exc_info=True,
            )
            return True
        return self._latched

    def latch_row_details(self) -> dict[str, Any]:
        return {"version": 1, "inherited": self.inherited, LATCH_ROW_KIND_KEY: self.kind}


def link_latches(parent: BridgeTaintLatch, child: BridgeTaintLatch) -> Callable[[], None]:
    """Make a live parent/child pair latch together; returns the unlink.

    A child spawned before its parent latched otherwise stays clean for life
    while the latched parent can still write bridge-derived text into it
    (``hub`` send/steer are read-tier; review R1, S-67). And everything a
    latched child produces -- its report, a ``hub`` reply, a ``wait`` or
    ``jobs peek`` result -- reaches the parent. Linking both ways closes every
    such channel at once instead of stamping each result. ``mark`` is
    idempotent and monotonic, so the mutual subscription cannot recurse.
    Each latch writes its own row on its next commit.
    """
    if parent.latched:
        child.mark(SOURCE_OTHER_SESSION)
    elif child.latched:
        parent.mark(SOURCE_OTHER_SESSION)

    # The linked side got its taint THROUGH the other session: wording only.
    def parent_cb() -> None:
        child.mark(SOURCE_OTHER_SESSION)

    def child_cb() -> None:
        parent.mark(SOURCE_OTHER_SESSION)

    parent.on_latched.append(parent_cb)
    child.on_latched.append(child_cb)

    def unlink() -> None:
        # Filtered in place rather than ``list.remove``: each callback is a
        # closure unique to this link, so dropping every identical entry is the
        # same effect, the call stays idempotent without a ValueError arm, and
        # the session-deletion guard (tests/unit/session/test_no_session_deletion.py)
        # has no ``<path>.remove`` call shape to mistake for a directory removal.
        for latch, callback in ((parent, parent_cb), (child, child_cb)):
            latch.on_latched[:] = [cb for cb in latch.on_latched if cb is not callback]

    return unlink


#: Bytes that a source row must contain (compact JSON as the journal writes
#: it, with a tolerated space after the colon). Used only as a prefilter so a
#: clean target costs one regex pass over the file; every hit is parsed and
#: judged by :func:`entry_is_taint_source`, so a mention of these words in
#: ordinary text is not a source.
_SOURCE_NEEDLES = re.compile(rb"team_bridge_message|bridge_taint|\"tool_name\":\s*\"bridge\"")


def session_directory_latched(directory: Any) -> bool:
    """Whether the session stored at ``directory`` holds bridge content.

    For a PULL from another session (``sessions`` peek, ``read``/``grep`` of
    its files). The WHOLE journal is judged, not the peeked window: the
    window can hold the assistant's restatement of an instruction whose
    source row sits much earlier. A session with no transcript has nothing
    to pull (``False``). Any other failure -- unreadable file, archive that
    will not open, a matched row that will not parse -- means latched.
    """
    import json
    import mmap
    from pathlib import Path

    from local_operator.session.transcript import _resolved_transcript_path

    try:
        path = _resolved_transcript_path(Path(directory), read_only=True)
        if path is None:
            return False
        with open(path, "rb") as handle:
            if handle.seek(0, 2) == 0:
                return False
            with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as view:
                position = 0
                while True:
                    match = _SOURCE_NEEDLES.search(view, position)
                    if match is None:
                        return False
                    start = view.rfind(b"\n", 0, match.start()) + 1
                    end = view.find(b"\n", match.end())
                    if end < 0:
                        end = len(view)
                    line = bytes(view[start:end]).strip()
                    position = end + 1
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        # The last line of a live journal can be mid-append;
                        # anything else that names a source and will not
                        # parse is undecidable, so it counts.
                        if end == len(view):
                            continue
                        return True
                    payload = row.get("payload") if isinstance(row, Mapping) else None
                    if isinstance(payload, Mapping) and entry_is_taint_source(
                        str(row.get("type") or ""), payload
                    ):
                        return True
    except FileNotFoundError:
        return False
    except Exception:  # noqa: BLE001 - §3.6: an undeterminable target means latched
        logger.warning(
            "bridge taint of session %s could not be determined; treating as latched",
            directory,
            exc_info=True,
        )
        return True


#: Tools whose ``path`` argument reads file CONTENT. ``glob`` returns names
#: only, so it is not here.
_CONTENT_READ_TOOLS = frozenset({"read", "grep"})


def _sessions_root() -> Any:
    from local_operator.paths import config_dir

    return (config_dir() / "sessions").resolve()


def _valid_session_id(session_id: str) -> bool:
    from pathlib import PurePath

    return (
        bool(session_id)
        and PurePath(session_id).name == session_id
        and session_id
        not in (
            ".",
            "..",
        )
    )


def _transcript_missing(directory: Any) -> bool:
    """Whether ``directory`` holds no resolvable transcript. Raises on error."""
    from pathlib import Path

    from local_operator.session.transcript import _resolved_transcript_path

    try:
        return _resolved_transcript_path(Path(directory), read_only=True) is None
    except FileNotFoundError:
        return True


def _session_dir_latched(session_id: str) -> bool:
    """Whether the store session ``session_id`` is latched. Fail-closed.

    An id that cannot name a directory directly under the sessions root (empty,
    a separator, ``..``) is not a known owner, so it counts as latched. A
    session directory with no transcript is clean HERE (S-60: a read of the
    session's own files finds nothing to pull); content held ELSEWHERE whose
    owner has no transcript is judged by :func:`_owned_copy_latched`.
    """
    if not _valid_session_id(session_id):
        return True
    return session_directory_latched(_sessions_root() / session_id)


def _owned_copy_latched(session_id: str, copy: Any = None) -> bool:
    """Whether content OWNED by ``session_id`` but stored outside its session
    directory (a spill entry, a decompressed archive copy) is latched.

    FAIL-CLOSED on a missing owner (review S-72 / Y1). The content exists, so
    an owner with no session directory, a deleted directory, or a directory
    with no transcript does not mean "nothing to pull" (that S-60 rule fits a
    read of the directory itself); it means the content's provenance is
    unknown, and unknown counts as latched. The opt-in ``session/cleanup.py``
    can remove a latched session while the shared 64 MiB spill store and the
    decompressed cache keep its content, which is exactly this case.

    ``copy`` is the decompressed copy's own directory: when the owner's journal
    is gone, the byte-identical copy IS that journal, so it is scanned instead
    of being counted blind; a copy with no transcript of its own counts.
    """
    if not _valid_session_id(session_id):
        return True
    directory = _sessions_root() / session_id
    try:
        if not _transcript_missing(directory):
            return session_directory_latched(directory)
        if copy is not None and not _transcript_missing(copy):
            return session_directory_latched(copy)
    except Exception:  # noqa: BLE001 - §3.6: an undeterminable owner means latched
        logger.warning("owner %s of stored content could not be judged", session_id, exc_info=True)
    return True


def _spill_digest_latched(digest: str, reader_id: str = "") -> bool:
    """Whether the spill entry ``digest`` came from a latched session.

    The spill store is shared by every session (``tools/spill.py``) and
    ``_read_spill`` has no owner check, so a spill is judged by the session
    its metadata names (``SpillMeta.session_id``). FAIL-CLOSED on an unknown
    owner (review S-68): an evicted entry, missing or unreadable metadata, or
    an empty ``session_id`` (entries written by a host with no session) all
    count as latched -- the content's provenance is what is unknown, and
    "unknown" is the case the latch exists for. The cost is that a clean
    session reading an ownerless spill asks on its next egress. A spill the
    READER itself wrote is not a pull (this is only asked while the reader is
    clean), which keeps a session's ordinary read-back of its own output free.
    """
    try:
        from local_operator.tools.spill import SPILL_SCHEME, get_store

        meta = get_store().stat(f"{SPILL_SCHEME}{digest}")
        if meta is None:
            return True
        owner = str(meta.session_id or "")
        if owner and owner == reader_id:
            return False
        return _owned_copy_latched(owner)
    except Exception:  # noqa: BLE001 - §3.6: an undeterminable owner means latched
        logger.warning("spill owner of %s could not be determined", digest, exc_info=True)
        return True


#: Ignore files ripgrep reads (in the search root, below it AND in every parent
#: of it) whose ``!`` whitelist un-hides a hidden directory. Measured on rg
#: 14/15 (review S-71): ``!.local-operator`` in a ``.ignore`` or ``.rgignore``
#: in the root or a parent, or in a ``.gitignore`` inside a git work tree, makes
#: ``rg CANARY ~`` reach ``~/.local-operator/sessions``.
_WHITELIST_IGNORE_FILES = (".ignore", ".rgignore", ".gitignore")


def _ignore_file_may_whitelist(directory: Any) -> bool:
    """Whether ``directory`` carries anything that can un-hide a hidden dir.

    A ``.git`` entry counts outright: inside a work tree rg also honours
    ``.git/info/exclude`` and the user's global excludes file, both measured
    to whitelist, and neither is cheap to locate exactly. An ignore file
    counts when any line is a ``!`` negation (a file without one cannot
    whitelist anything); one that cannot be read counts.
    """
    if (directory / ".git").exists():
        return True
    for name in _WHITELIST_IGNORE_FILES:
        file = directory / name
        if not file.is_file():
            continue
        try:
            text = file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return True
        if any(line.lstrip().startswith("!") for line in text.splitlines()):
            return True
    return False


def _ancestor_search_skips(resolved: Any, tree: Any, arguments: Mapping[str, Any]) -> bool:
    """Whether a recursive search rooted at ``resolved`` provably skips ``tree``.

    ``resolved`` is a strict ancestor of ``tree``. Both grep engines skip a
    hidden directory they were not named into, so with the default
    ``~/.local-operator`` a plain ``grep ~`` never reaches the stores and is
    not a pull. That holds ONLY while nothing un-hides the directory (review
    S-71), so the exemption is withheld -- the search counts as a pull -- when:

    - no component between ``resolved`` and ``tree`` is hidden (a non-hidden
      custom config dir, review X1);
    - the call sets ANY ``include``: rg treats a ``-g`` glob that matches the
      hidden directory's own name (``*``, ``*.*``, ``**``, ``**/*``) as a
      whitelist, and deciding which globs can match is a parser this seam
      should not carry, so every include is treated as one that may;
    - an ignore file in ``resolved``, any parent of it, or a non-hidden
      directory on the way down may whitelist the folder
      (:func:`_ignore_file_may_whitelist`).

    ``RIPGREP_CONFIG_PATH`` (a config carrying ``--hidden``) needs no rule here:
    the grep tool passes ``--no-config`` (``tools/builtin.py``
    ``_ripgrep_scan``). The Python fallback walk prunes every hidden directory
    before it consults includes or ignore rules, so these conditions are
    conservative for it, never short.
    """
    parts = tree.relative_to(resolved).parts
    hidden_at = next((i for i, part in enumerate(parts) if part.startswith(".")), None)
    if hidden_at is None:
        return False
    include = arguments.get("include")
    if include is not None and include != "":
        return False
    on_the_way = [resolved.joinpath(*parts[:i]) for i in range(1, hidden_at + 1)]
    for directory in (*reversed(resolved.parents), resolved, *on_the_way):
        try:
            if _ignore_file_may_whitelist(directory):
                return False
        except OSError:
            return False
    return True


def cross_session_read_latched(tool_name: str, arguments: Any, tool_context: Any) -> bool:
    """Whether a ``read``/``grep`` call pulls a latched session's content.

    A session's content is reachable through four file spellings, and each is
    that session's content as surely as a ``sessions`` peek is (reviews S-60,
    X1, S-68):

    - ``<config>/sessions/<id>/...`` -- its journal and its own files;
    - ``<config>/cache/decompressed/<id>/...`` -- the byte-identical copy
      ``transcript_for_read`` materialises for an archived session
      (``session/compression._cache_root``), judged as ``sessions/<id>``;
    - the shared spill store, ``<config>/spill/<digest>.*`` or
      ``spill://<digest>``, judged by the owner its metadata names
      (fail-closed on an unknown owner, :func:`_spill_digest_latched`);
    - any of those three trees' ROOT, or an ANCESTOR of one (the config dir
      itself, ``<config>/cache``, or a path above the config dir unless the
      search provably skips the hidden config dir,
      :func:`_ancestor_search_skips`):
      a recursive search over many sessions' content is undecidable without
      scanning all of them, so it counts as latched, unconditionally. That is
      a superset of "a latched session exists under that root"; the cost is
      a card on the next egress after such a search in a clean store.

    ``grep`` with no ``path`` searches ``"."``, so the effective path is
    judged. A path naming none of these is not a pull. Never raises: a path
    that will not resolve is judged by its literal spelling and counts if
    that names one of the stores.
    """
    if tool_name not in _CONTENT_READ_TOOLS or not isinstance(arguments, Mapping):
        return False
    raw = arguments.get("path")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raw = "."
    if not isinstance(raw, str):
        return False
    raw = raw.strip()
    reader = str(getattr(tool_context, "session_id", "") or "")
    if raw.startswith("spill://"):
        digest = raw[len("spill://") :].split("?", 1)[0].strip()
        return _spill_digest_latched(digest, reader)
    if "://" in raw:
        return False
    from pathlib import Path

    try:
        from local_operator.paths import config_dir

        config = config_dir().resolve()
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            cwd = getattr(tool_context, "cwd", None)
            candidate = Path(cwd or ".") / candidate
        resolved = candidate.resolve()
    except Exception:  # noqa: BLE001 - §3.6: undecidable; judged by its spelling
        logger.warning("cross-session read path could not be resolved", exc_info=True)
        return any(word in raw for word in ("sessions", "decompressed", "spill"))
    sessions = config / "sessions"
    decompressed = config / "cache" / "decompressed"
    spills = config / "spill"
    for tree in (sessions, decompressed, spills):
        if resolved == tree:
            return True
        if tree.is_relative_to(resolved):
            # ``resolved`` is an ancestor. At or below the config dir it was
            # named into explicitly, so nothing hidden is skipped on the way.
            if resolved.is_relative_to(config) or not _ancestor_search_skips(
                resolved, tree, arguments
            ):
                return True
    if resolved.is_relative_to(sessions):
        return _session_dir_latched(resolved.relative_to(sessions).parts[0])
    if resolved.is_relative_to(decompressed):
        # A copy of ``sessions/<id>``'s archive, judged as that session; when
        # the session is gone the copy itself is scanned (S-72, fail closed).
        session_id = resolved.relative_to(decompressed).parts[0]
        return _owned_copy_latched(session_id, decompressed / session_id)
    if resolved.is_relative_to(spills):
        # ``<digest>.txt`` (content) or ``<digest>.json`` (metadata); a stray
        # file there names no entry and has no owner, so it counts.
        return _spill_digest_latched(Path(resolved.relative_to(spills).parts[0]).stem, reader)
    return False


def latch_of(tool_context: Any) -> BridgeTaintLatch | None:
    return getattr(tool_context, "bridge_taint", None) if tool_context is not None else None


def context_is_latched(tool_context: Any, live_messages: Iterable[Any] = ()) -> bool:
    """Whether the session behind ``tool_context`` is latched. Fail-closed.

    A context with no latch object at all is a host that does not track taint
    (a bare test host, an SDK embedder): it is judged by the live messages
    alone, which is what that host gave the model.
    """
    latch = latch_of(tool_context)
    try:
        if latch is None:
            inherited = bool(getattr(tool_context, "inherited_bridge_taint", False))
            return inherited or any(message_is_taint_source(m) for m in live_messages)
        return latch.is_latched(live_messages)
    except Exception:  # noqa: BLE001 - §3.6: an error deriving taint means tainted
        logger.warning("bridge taint lookup failed; treating as tainted", exc_info=True)
        return True


# -- the classifier --------------------------------------------------------------


def has_host_token(text: Any) -> bool:
    """Whether search text carries a URL or a host-shaped token (fail-closed)."""
    if not isinstance(text, str):
        return True
    if "://" in text:
        return True
    return _HOST_TOKEN.search(text) is not None


def read_target_is_egress(path: Any) -> bool:
    """Whether a ``read`` target leaves the machine. Undecidable means yes."""
    if not isinstance(path, str):
        return True
    stripped = path.strip()
    if "://" not in stripped:
        return False
    scheme = stripped.split("://", 1)[0].strip().lower()
    if scheme in _LOCAL_READ_SCHEMES:
        return False
    return True


def private_endpoint(url: Any) -> bool:
    """Whether a SearXNG endpoint is loopback/private by its LITERAL address.

    No DNS lookup: a hostname is not resolved here (a resolution in a policy
    predicate is slow and rebinding-prone), so only an IP literal or
    ``localhost`` qualifies. Anything else is public -- fail closed.
    """
    if not isinstance(url, str) or not url.strip():
        return False
    try:
        host = urlsplit(url.strip()).hostname
    except ValueError:
        return False
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_private


def index_only_provider(provider: str, *, searxng_endpoint: Any = None) -> bool:
    if provider in INDEX_ONLY_PROVIDERS:
        return True
    return provider == "searxng" and private_endpoint(searxng_endpoint)


def filter_index_only(chain: Sequence[str], *, searxng_endpoint: Any = None) -> list[str]:
    """Tighten-only: remove non-index-only providers, never add or reorder."""
    return [p for p in chain if index_only_provider(p, searxng_endpoint=searxng_endpoint)]


@dataclass(frozen=True)
class EgressDecision:
    """What the seam decided for one call.

    ``taint_raised`` is True only when THIS module raised the tier.
    ``refusal`` is a model-facing reason to refuse the call outright, with no
    card (S-58): an approval could not make it meaningful.
    """

    tier: Tier
    taint_raised: bool = False
    bridge_latched: bool = False
    refusal: str | None = None
    #: True when THIS call latched the session by pulling a latched session's
    #: content (``cross_session_read_latched``). The loop stamps the call's
    #: result with it (review S-70): the in-memory latch writes its own row
    #: only on the next commit, and a crash in that window -- or a third
    #: session peeking this one first -- would otherwise see the pulled text
    #: with no source row. A stamped result row IS a source row.
    pulled: bool = False


_TIER_RANK = {"read": 0, "write": 1, "exec": 2}


def _raise_to_write(tier: str) -> Tier:
    if _TIER_RANK.get(tier, 2) >= _TIER_RANK["write"]:
        return tier if tier in _TIER_RANK else "exec"  # type: ignore[return-value]
    return "write"


#: Resolves the effective search chain for a tool context, and the SearXNG
#: endpoint, as ``(chain, searxng_endpoint)``. Installed by the web_search
#: package at import (``web_search/tool.py``) so this leaf does not import it.
SearchChainResolver = Callable[[Any], tuple[list[str], Any]]
_search_chain_resolver: SearchChainResolver | None = None


def install_search_chain_resolver(resolver: SearchChainResolver) -> None:
    global _search_chain_resolver
    _search_chain_resolver = resolver


def _classify(
    tool_name: str, tier: Tier, arguments: Mapping[str, Any], tool_context: Any
) -> tuple[Tier, str | None]:
    """The tainted-session tier for one call. May raise; the caller fails closed."""
    if tool_name == "web_fetch":
        return "write", None
    if tool_name == "places":
        # ``approval_tier="read"`` only because no local state is mutated, but
        # every call POSTs query/address text and origin/destination/near coords
        # (including device GPS for ``near="me"``) to the Radient Maps wrapper,
        # which forwards them to Google Places / Routes / Geocoding (a third
        # party) and spends the operator's Radient balance. Unlike ``web_search``
        # against index-only providers there is no public-index tier to exempt:
        # a latched session asks a person before sending bridge-derived text or
        # location coordinates to Google.
        return "write", None
    if tool_name in {"inspect_command", "inspect_target", "eval", "browser_inspect"}:
        # The completion verifiers' shell reads, read-only eval kernel, and
        # loopback CDP browser inspector:
        # ``inspect_command`` (evaluation/completion_verifier.py) runs on the
        # task machine and in its ``audit`` mode (no working bwrap) nothing
        # unshares the network; ``inspect_target`` (evaluation/guest_worker.py)
        # also runs a local shell command without network unsharing; read-only
        # ``eval`` (tools/eval.py, ``approval_tier="read"``) enforces filesystem
        # read-only via Linux Landlock or PEP 578 audit hooks, neither of which
        # filters outbound TCP sockets (S-38); ``browser_inspect``
        # (harness/contract_verifier.py) reads live local browser DOM/screenshots
        # via loopback CDP. Normal ``eval`` has ``approval_tier="exec"`` and
        # short-circuits before ``_classify``. Treat read-tier ``eval`` and
        # ``browser_inspect`` as egress while latched so untrusted bridge
        # context cannot exfiltrate.
        return "write", None
    if tool_name == "read":
        if read_target_is_egress(arguments.get("path")):
            return "write", None
        return tier, None
    if tool_name in ("web_search", "web_read"):
        resolver = _search_chain_resolver
        if resolver is None:
            raise RuntimeError("search chain resolver not installed")
        chain, endpoint = resolver(tool_context)
        filtered = filter_index_only(chain, searxng_endpoint=endpoint)
        forced = arguments.get("provider")
        needs_search = tool_name == "web_search" or bool(arguments.get("search"))
        if needs_search and not filtered:
            return tier, SEARCH_PROVIDER_REFUSAL
        if forced is not None and forced not in filtered:
            return tier, SEARCH_PROVIDER_REFUSAL
        if tool_name == "web_read":
            # Its answering step is an auxiliary model call over the pages,
            # and ``urls`` fetches arbitrary hosts; neither is provably
            # index-only, so it always asks while latched (team-bridge-egress.md: "Search
            # providers").
            return "write", None
        if has_host_token(arguments.get("query")):
            return "write", None
        return tier, None
    read_ops = DURABLE_WRITER_READ_OPS.get(tool_name)
    if read_ops is not None:
        if arguments.get("op") not in read_ops:
            return _raise_to_write(tier), None
        return tier, None
    return tier, None


def escalate_for_bridge_taint(
    tool_name: str,
    tier: Tier,
    arguments: Any,
    tool_context: Any,
    live_messages: Iterable[Any] = (),
) -> EgressDecision:
    """The seam: raise (or refuse) a tier for a call in a latched session.

    Pure apart from the latch lookup. Never lowers ``tier``. Any exception in
    the classifier escalates to ``write`` (§3.6).
    """
    latched = context_is_latched(tool_context, live_messages)
    pulled = False
    if not latched and cross_session_read_latched(tool_name, arguments, tool_context):
        # A PULL: this call reads a latched session's files. Latch before it
        # runs (one call early is the safe side); the session writes its own
        # row on the next commit.
        latch = latch_of(tool_context)
        if latch is not None:
            latch.mark(SOURCE_OTHER_SESSION)
        latched = True
        pulled = True
    if latched and tool_name in ("web_search", "web_read") and latch_of(tool_context) is None:
        # A host with no latch object is judged by its live messages here,
        # but the search-provider filter (``web_search/tool.py``) sees no
        # messages. Record the decision on the context so the two agree; if
        # it cannot be recorded the filter would run unrestricted, so the
        # call is refused instead (review M3, fail closed).
        try:
            if tool_context is None:
                raise TypeError("no tool context to carry the latch")
            tool_context.inherited_bridge_taint = True
        except Exception:  # noqa: BLE001 - §3.6: could not pass the latch on; refuse
            logger.warning("could not record bridge taint on the tool context", exc_info=True)
            return EgressDecision(tier=tier, bridge_latched=True, refusal=SEARCH_PROVIDER_REFUSAL)
    if not latched:
        return EgressDecision(tier=tier)
    if tier != "read":
        # Already gated; only the card policy (bridge_latched) changes.
        return EgressDecision(tier=tier, bridge_latched=True, pulled=pulled)
    try:
        args = arguments if isinstance(arguments, Mapping) else {}
        if not isinstance(arguments, Mapping):
            raise TypeError("arguments are not a mapping")
        raised, refusal = _classify(tool_name, tier, args, tool_context)
    except Exception:  # noqa: BLE001 - §3.6: an error classifying a call means write
        logger.warning(
            "bridge egress classification failed for %s; escalating to write",
            tool_name,
            exc_info=True,
        )
        return EgressDecision(tier="write", taint_raised=True, bridge_latched=True, pulled=pulled)
    if refusal is not None:
        return EgressDecision(tier=tier, bridge_latched=True, refusal=refusal, pulled=pulled)
    return EgressDecision(
        tier=raised, taint_raised=raised != tier, bridge_latched=True, pulled=pulled
    )


# -- the card and grant rules ------------------------------------------------------


def requires_person(title: str, *, bridge_latched: bool) -> bool:
    """Whether a pending card must be answered by a person, never a mode.

    The ONE predicate every card-side discharge site reads (R8): an account
    profile save, or any card raised while the session is latched.
    """
    from local_operator.harness.approval import never_auto_approved

    return never_auto_approved(title) or bool(bridge_latched)


GrantScope = Literal["session", "global"]


@dataclass(frozen=True)
class ApprovalGrant:
    """Which auto a gate holder is running under, and where it came from.

    ``scope`` is provenance: ``session`` for the conversation's own choice,
    ``global`` for the machine default or a run pin. No rule reads it since
    #3928 -- both scopes cover a latched session alike -- and the post-latch
    ``granted_while_latched`` stamp it used to travel with is gone, because
    the only thing it decided (a session grant surviving the latch) is now
    true of every session grant.
    """

    auto: bool = False
    scope: GrantScope = "session"
    implicit_local: bool = False


NO_GRANT = ApprovalGrant()


def session_grant_covers(
    grant: ApprovalGrant | None, *, title: str, sensitive_reference: bool = False
) -> bool:
    """Whether an auto grant answers a NEW call without a card (§4.2.1).

    Deliberately blind to the latch and to the grant's scope (#3928). Until
    then a SESSION auto granted before the latch was void once the session
    latched while the machine-default auto kept covering calls: two sessions
    with the same taint got opposite outcomes, and a deliberate per-session
    choice was trusted LESS than the machine default with no argument for
    it. Voiding global auto too would gate every session on the machine
    after any peer message. So both are honoured, and the latch's protection
    stays where it does the work: the read-tier egress gate
    (:func:`escalate_for_bridge_taint`), ``bridge_ack`` on a routed
    loosening, the Allow/Deny-only latched card, and the dangerous-delete
    guard's judge, which never takes bridge or peer text as consent. ``ask``
    is untouched: no grant, so every latched call still reaches the card.

    So under either kind of auto this answers the call the egress gate raised
    without a card: the read-tier egress protection applies to ``ask``
    sessions, and an auto session keeps the other three protections.
    """
    from local_operator.harness.approval import never_auto_approved

    if grant is None or not grant.auto:
        return False
    # The fresh default grants ordinary foreground work, not consent to carry
    # a sensitive reference into a provider request. An explicit grant is unchanged.
    if grant.implicit_local and sensitive_reference:
        return False
    return not never_auto_approved(title)


# -- copy ---------------------------------------------------------------------------
#
# Resolved per call (never materialised at import) so a live language move
# follows. Lazily imported: this leaf is imported by the loop, and the i18n
# package must not become an import-time dependency of the tier seam.


def _copy(name: str, **params: str) -> str:
    from local_operator.i18n.keys import wire_bridge_taint as keys
    from local_operator.i18n.text import tr

    return tr("wire.bridge_taint")(getattr(keys, name)(**params))


def source_kind_of(holder: Any) -> SourceKind:
    """The wording kind for a session, a tool context or a latch.

    Never raises and never affects a decision: anything it cannot read gets
    ``agent_message``, the pre-kind wording.
    """
    try:
        latch = holder
        if not isinstance(latch, BridgeTaintLatch):
            latch = getattr(holder, "bridge_taint_latch", None)
        if not isinstance(latch, BridgeTaintLatch):
            latch = getattr(holder, "bridge_taint", None)
        if isinstance(latch, BridgeTaintLatch):
            return latch.kind
    except Exception:  # noqa: BLE001 - wording only: fall back to the old copy
        logger.warning("bridge taint source kind unreadable", exc_info=True)
    return SOURCE_AGENT_MESSAGE


def _kind_copy(name: str, source: Any) -> str:
    # Whole sentences per kind (separate keys), never a kind word formatted
    # into one sentence, so every locale translates a complete statement.
    if source_kind_of(source) == SOURCE_OTHER_SESSION:
        return _copy(f"{name}_other_session")
    return _copy(name)


def card_notice_kind(detail: Any) -> SourceKind:
    """The latch kind an owner's card detail was stamped with (viewer side).

    The wire carries the kind only as the kind-selected ``bridge_card_notice``
    line the owner prefixes to a latched card's detail (S-46), so a viewer
    reads it back from there rather than gaining a wire field. Wording only:
    anything unrecognised is ``agent_message``, the pre-kind wording.
    """
    try:
        head = str(detail or "").split("\n", 1)[0]
        if head and head == _copy("card_notice_other_session"):
            return SOURCE_OTHER_SESSION
    except Exception:  # noqa: BLE001 - wording only: fall back to the old copy
        logger.warning("bridge card notice kind unreadable", exc_info=True)
    return SOURCE_AGENT_MESSAGE


def bridge_card_notice(source: Any = None) -> str:
    """The line every approval card carries while the session is latched (S-46).

    ``source`` is the session (or its latch / tool context); it chooses the
    wording by :data:`SOURCE_AGENT_MESSAGE` kind and nothing else.
    """
    return _kind_copy("card_notice", source)


def card_options_off_notice() -> str:
    """Why a latched TUI card has no Allow all / ``S`` / ``G``, and the way back.

    Names only exits that work on every surface today: a typed
    ``/approvals auto`` in the terminal (desktop and phone carry no
    ``bridge_ack`` yet) and ``/new``.
    """
    return _copy("card_options_off")


def ack_refused_notice(source: Any = None) -> str:
    """The receipt detail when ``approvals auto`` lacks ``bridge_ack`` (§4.2.2)."""
    return _kind_copy("ack_refused", source)


# -- the full target on a latched card (S-46) ------------------------------------

#: Tools whose card must show the egress target IN FULL while latched: the
#: egress-capable read tools (including ``places``, whose ``query``/``near`` /
#: ``origin`` arguments can exceed or carry newlines past the 500-char JSON
#: summary clip), ``browser`` (its describer shows a URL, but ``evaluate``
#: code and form values can carry a payload past it), and the two schedulers
#: whose single approval arms unattended future calls (``monitor``/``wake``).
FULL_TARGET_TOOLS = frozenset(
    {
        "web_fetch",
        "read",
        "web_search",
        "web_read",
        "monitor",
        "wake",
        "browser",
        "places",
    }
)

#: Render bound for the full-target line, not a policy threshold: RFC 9110
#: §4.1 recommends senders and recipients support URIs of at least 8000
#: octets, so 8192 shows any URL a server would plausibly accept. Longer text
#: is still clipped with the sanitizer's marker, never silently.
FULL_TARGET_LIMIT = 8192


def full_target_line(tool_name: str, arguments: Any) -> str:
    """The untruncated call arguments for a latched card, or ``""``.

    The tool's own one-line summary is clipped at 500 characters for an
    ordinary card; a hostile URL hides its payload past that clip. Serialised
    canonically and sanitised to one line (no control sequences, no forged
    second prompt), exactly as the ordinary summary is.
    """
    import json

    from local_operator.ansi import sanitize_prompt_line

    if tool_name not in FULL_TARGET_TOOLS:
        return ""
    try:
        rendered = json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        rendered = repr(arguments)
    return sanitize_prompt_line(rendered, limit=FULL_TARGET_LIMIT)


#: ``sanitize_prompt_line``'s default clip for the ordinary summary.
_SUMMARY_LIMIT = 500


def _argument_scalars(value: Any) -> Iterable[str]:
    if isinstance(value, Mapping):
        for item in value.values():
            yield from _argument_scalars(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _argument_scalars(item)
    elif isinstance(value, bool) or value is None:
        return
    else:
        yield str(value)


def latched_card_summary(summary: str, tool_name: str, arguments: Any) -> str:
    """The summary a latched card shows: the ordinary one, plus the full
    request ONLY when the ordinary one hides part of it (S-46).

    ``web_fetch`` has no describer, so its summary is already the raw
    arguments, and ``browser``'s describer prints the URL: appending the full
    line repeated the target, which wrapped a long URL far enough to scroll
    Deny off the card (design D4). So the line is added only when the summary
    was clipped, or some argument value does not appear in it verbatim -- a
    value with a newline, a control character or a hidden tail is exactly one
    that does not, so the safe direction is kept. Labelled, so the reader
    knows this is the part to check (copy C6).
    """
    full = full_target_line(tool_name, arguments)
    if not full:
        return summary
    clipped = len(summary) >= _SUMMARY_LIMIT - 1
    if not clipped and all(value in summary for value in _argument_scalars(arguments)):
        return summary
    return f"{summary}. {_copy('full_request', request=full)}"
