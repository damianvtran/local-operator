"""Typed, parse-don't-validate records for the team-bridge metadata path (H2).

WHAT LIVES HERE. The values the store may persist and the wire projections
that produce them. Two hard rules, both from the frozen contract (§13.9's
"operational metadata … no body cache" and the H2 handoff's privacy list):

1. **No content.** Nothing here holds a body, excerpt, summary, sender name or
   email, raw model reason, token or HTTP error detail. Projections WHITELIST
   the metadata fields; everything else on a server item is dropped by
   construction, not by a redaction pass. The ONE exception is
   :class:`MemberCandidate`, which carries a member's ``display_label`` —
   because a name -> member resolution cannot be done without the name it is
   matching. It is a TRANSIENT in-memory candidate set handed to
   :func:`resolve_member_by_name`, it is never a durable record of this module,
   and the delivery-side half that does persist an attempt
   (``team_bridge.recipient_resolution``) states its own narrower data set there.
2. **Distinct types for distinct cursors.** ``InboxCursor`` is an OPAQUE
   server string; ``FeedSeq`` is an integer. They are never interchangeable
   (H2 handoff: "never interchange them") — the constructor functions here
   are the only sanctioned way to mint either, and they refuse the other's
   shape, so a swap is a type error at the call site rather than a silent
   misordered resume.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import unicodedata
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, NewType, TypedDict
from urllib.parse import urlsplit

# WHY the two imports differ from the branch's original pair: ``quote`` /
# ``unquote`` left with #2856 (durable refs no longer carry display labels, so
# nothing here percent-encodes them); ``UUID`` arrived with #2828's canonical
# account shape and is still required by ``is_account_id``.
from uuid import UUID

__all__ = [
    "ATTACHMENT_ID_PATTERN",
    "CONVERSATION_ID_PATTERN",
    "InvalidSendRecipient",
    "RECIPIENT_ARGUMENT_MAX_CHARS",
    "decode_recipient_argument",
    "RECIPIENT_ACCOUNT_SHAPE",
    "RECIPIENT_ENDPOINT_SHAPE",
    "RECIPIENT_KEYS",
    "RECIPIENT_NAME_SHAPE",
    "RECIPIENT_TEACHING",
    "ReplyWindowParams",
    "SCOPE_ALLOWLIST",
    "SCOPE_CONVERSATION",
    "SEND_RECIPIENT_DESCRIPTION",
    "MemberCandidate",
    "NAMED_CANDIDATES_MAX",
    "NameResolution",
    "RecipientNameRefused",
    "ResolutionScope",
    "is_account_id",
    "resolve_member_by_name",
    "reply_window_params",
    "validate_member_mention",
    "validate_recipient_shape",
    "validate_send_recipient",
    "SCREENING_CATEGORIES",
    "ACK_TARGETS",
    "RECEIPT_ACK_TARGETS",
    "AckTarget",
    "ConversationFeedRef",
    "FeedSeq",
    "InboxCursor",
    "InboxPage",
    "MessageRef",
    "OwnerSnapshot",
    "ScreeningReceipt",
    "TeamBridgeTypeError",
    "feed_seq",
    "format_bridge_cite",
    "inbox_cursor",
    "is_conversation_message_id",
    "parse_conversation_ref_value",
    "project_events_batch",
    "project_inbox_page",
    "project_message_ref",
    "INTEGRATION_SENDER_KIND",
    "sender_class",
    "VAULT_ID_PATTERN",
    "VAULT_ITEM_ID_PATTERN",
    "VAULT_ITEMS_MAX_PER_MESSAGE",
    "VAULT_CONSOLE_ORIGIN",
    "VaultItemPill",
    "validate_vault_items",
    "vault_items_from_card",
    "parse_vault_item_pills",
    "format_vault_item_hints",
    "CROSSING_REQUEST_ID_PATTERN",
    "CROSSING_OUTBOUND_APPROVAL_ID_PATTERN",
    "CROSSING_INBOUND_APPROVAL_ID_PATTERN",
    "CROSSING_TENANT_ID_PATTERN",
    "CROSSING_OUTBOUND_POLICIES",
    "CROSSING_INBOUND_POLICIES",
    "CROSSING_CREDENTIAL_DIRECTIONS",
    "CROSSING_CREDENTIAL_MODES",
    "CROSSING_REQUEST_MODES",
    "CROSSING_REQUEST_DIRECTIONS",
    "CROSSING_REQUEST_STATUSES",
    "CROSSING_CHANNEL_STATUSES",
    "CROSSING_OUTBOUND_APPROVAL_STATUSES",
    "CROSSING_INBOUND_APPROVAL_STATUSES",
    "CROSSING_REFRESH_EVENT_TYPES",
    "ConnectedTenantView",
    "ConversationCrossingFields",
    "ParticipantCrossingFields",
    "UnreadSummaryCrossingFields",
    "OutboundApprovalPending",
    "BridgeCrossingSummaryView",
    "BridgeCrossingCandidateTenantView",
    "BridgeCrossingRequestView",
    "BridgeCrossingRequestsView",
    "BridgeCrossingChannelView",
    "BridgeCrossingChannelsView",
    "BridgeCrossingDisconnectView",
    "BridgeOutboundApprovalView",
    "BridgeOutboundApprovalsView",
    "BridgeInboundApprovalView",
    "BridgeInboundApprovalsView",
    "crossing_enabled_from_status",
    "crossing_unread_counts",
    "parse_conversation_crossing",
    "parse_participant_crossing",
    "parse_outbound_approval_pending",
    "is_outbound_approval_pending",
    "parse_avatar_version",
    "format_external_organization",
    "remember_external_tenant_name",
    "lookup_external_tenant_name",
]

#: The minted conversation-id family: ``bcv_`` + 8..64 lowercase base36 chars.
#: ONE definition shared by the desktop route guard (S-RSA-5) and the agent
#: tool: both interpolate a caller-supplied id into an upstream path, so a
#: second copy is a drift risk, not a style choice. Kept here (not in the
#: route module) because this module has no httpx/server imports.
CONVERSATION_ID_PATTERN = r"^bcv_[0-9a-z]{8,64}$"
_CONVERSATION_ID_RE = re.compile(CONVERSATION_ID_PATTERN)

#: The hub-minted image attachment id (``batt_`` + a UUID). Shared by the
#: client, the desktop routes and the agent tool for the same reason as the
#: conversation pattern: each interpolates the id into an upstream path, and
#: the grammar's job is to prove it cannot reshape that path (no ``/``, ``.``,
#: ``%`` or ``?``), not to re-implement the hub's mint.
ATTACHMENT_ID_PATTERN = r"^batt_[0-9A-Za-z-]{8,64}$"

#: Radient Vault item reference carrier on Team Bridge messages (VAULT.md §10.1,
#: C4 Addendum S-10). Shape-only validation: never probes Vault existence and
#: never carries plaintext values.
VAULT_ID_PATTERN = r"^vlt_[0-9a-f]{24}$"
VAULT_ITEM_ID_PATTERN = r"^vit_[0-9a-f]{24}$"
VAULT_ITEMS_MAX_PER_MESSAGE = 10
_VAULT_ID_RE = re.compile(VAULT_ID_PATTERN)
_VAULT_ITEM_ID_RE = re.compile(VAULT_ITEM_ID_PATTERN)


@dataclass(frozen=True)
class VaultItemPill:
    """One structured Radient Vault item reference on an incoming Bridge message.

    Carries ONLY identifiers (never plaintext credentials, names, or secrets).
    """

    vault_id: str
    item_id: str
    kind: Literal["vault_item"] = "vault_item"

    def to_dict(self) -> dict[str, str]:
        return {"kind": "vault_item", "vault_id": self.vault_id, "item_id": self.item_id}

    def agent_hint(self) -> str:
        return (
            "Vault reference only. If independently authorized and the tool offers it: "
            f'secret(op="vault_resolve", vault_id="{self.vault_id}", item_id="{self.item_id}")'
        )

    def console_url(self) -> str:
        """The human click target: the Radient console's item page.

        Metadata first there; the value only on a separate deliberate click,
        behind the console's own sign-in and access checks. Ids only, so the
        link carries no secret.
        """
        return f"{VAULT_CONSOLE_ORIGIN}/dashboard/vaults/{self.vault_id}/items/{self.item_id}"


#: The console that serves :meth:`VaultItemPill.console_url`.
VAULT_CONSOLE_ORIGIN = "https://console.radienthq.com"
#: One :meth:`VaultItemPill.agent_hint` line, anchored. The card text is
#: host-authored by ``build_conversation_card`` and every free-text label on it
#: is folded to one line behind its own key prefix, so only the hint itself can
#: produce a full line in this grammar (the ``_THREAD_ROOT_LINE`` precedent).
_VAULT_HINT_LINE = re.compile(
    r"^Vault reference only\. If independently authorized and the tool offers it: "
    r'secret\(op="vault_resolve", vault_id="(vlt_[0-9a-f]{24})", item_id="(vit_[0-9a-f]{24})"\)$',
    re.MULTILINE,
)


def vault_items_from_card(card_text: Any) -> tuple[VaultItemPill, ...]:
    """The vault pills a host-authored conversation card names, for display.

    Display only (a pill is an id pair, never a grant): surfaces that hold the
    card row but not its connector metadata render the same pills the agent
    was told about. Deduplicated and bounded like :func:`parse_vault_item_pills`.
    """

    if not isinstance(card_text, str) or "vault_resolve" not in card_text:
        return ()
    pills: list[VaultItemPill] = []
    for vault_id, item_id in _VAULT_HINT_LINE.findall(card_text):
        pill = VaultItemPill(vault_id=vault_id, item_id=item_id)
        if pill not in pills:
            pills.append(pill)
        if len(pills) >= VAULT_ITEMS_MAX_PER_MESSAGE:
            break
    return tuple(pills)


def validate_vault_items(items: Any) -> list[dict[str, str]]:
    """Validate outgoing ``vault_items`` refs: 1..10 distinct ``{vault_id, item_id}`` pairs.

    Returns ``[]`` when ``items`` is ``None`` or empty so callers can omit the
    key from JSON payloads for wire backward compatibility. Refuses unknown keys
    (so no plaintext secret field can be smuggled), malformed ids, duplicates,
    or more than :data:`VAULT_ITEMS_MAX_PER_MESSAGE` items.
    """

    if items is None:
        return []
    if isinstance(items, (str, bytes, Mapping)) or not isinstance(items, Sequence):
        raise TeamBridgeTypeError("vault_items must be a list of {vault_id, item_id} objects")
    if not items:
        return []
    if len(items) > VAULT_ITEMS_MAX_PER_MESSAGE:
        raise TeamBridgeTypeError(f"at most {VAULT_ITEMS_MAX_PER_MESSAGE} vault_items per message")
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entry in items:
        if not isinstance(entry, Mapping):
            raise TeamBridgeTypeError("each vault_item must be a {vault_id, item_id} object")
        keys = set(entry.keys())
        if keys == {"kind", "vault_id", "item_id"}:
            if entry.get("kind") != "vault_item":
                raise TeamBridgeTypeError("vault_item kind must be 'vault_item'")
        elif keys != {"vault_id", "item_id"}:
            raise TeamBridgeTypeError("each vault_item must contain only vault_id and item_id")
        vault_id = entry.get("vault_id")
        item_id = entry.get("item_id")
        if (
            not isinstance(vault_id, str)
            or not isinstance(item_id, str)
            or _VAULT_ID_RE.fullmatch(vault_id) is None
            or _VAULT_ITEM_ID_RE.fullmatch(item_id) is None
        ):
            raise TeamBridgeTypeError(
                "vault_items require valid vault_id (vlt_<24 hex>) and item_id (vit_<24 hex>)"
            )
        pair = (vault_id, item_id)
        if pair in seen:
            raise TeamBridgeTypeError("vault_items must not contain duplicate (vault_id, item_id)")
        seen.add(pair)
        out.append({"vault_id": vault_id, "item_id": item_id})
    return out


def parse_vault_item_pills(raw: Any) -> tuple[VaultItemPill, ...]:
    """Parse incoming ``vault_items: [{kind:'vault_item', vault_id, item_id}]``.

    Drops malformed or unknown-kind entries instead of crashing a page read,
    strips any extra keys so plaintext can never pass through, deduplicates by
    ``(vault_id, item_id)``, and enforces :data:`VAULT_ITEMS_MAX_PER_MESSAGE`.
    """

    if not isinstance(raw, list) or not raw:
        return ()
    pills: list[VaultItemPill] = []
    seen: set[tuple[str, str]] = set()
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("kind") != "vault_item":
            continue
        vault_id = entry.get("vault_id")
        item_id = entry.get("item_id")
        if (
            not isinstance(vault_id, str)
            or not isinstance(item_id, str)
            or _VAULT_ID_RE.fullmatch(vault_id) is None
            or _VAULT_ITEM_ID_RE.fullmatch(item_id) is None
        ):
            continue
        pair = (vault_id, item_id)
        if pair in seen:
            continue
        seen.add(pair)
        pills.append(VaultItemPill(vault_id=vault_id, item_id=item_id))
        if len(pills) >= VAULT_ITEMS_MAX_PER_MESSAGE:
            break
    return tuple(pills)


def format_vault_item_hints(pills: Sequence[VaultItemPill]) -> str:
    """Render agent-facing resolve instructions for parsed Vault item pills."""

    return "\n".join(pill.agent_hint() for pill in pills)


#: The conversation-message id family (``bcmsg_`` + lowercase base36), and the
#: kind token the feed ref uses to carry a conversation delivery. Both are
#: shared by the projection and the parser so a ref cannot be written in one
#: spelling and read in another.
_CONVERSATION_MESSAGE_ID = re.compile(r"^bcmsg_[0-9a-z]{1,64}$")
CONVERSATION_FEED_KIND = "conversation_id"
CONVERSATION_FEED_TYPE = "message_available"

#: §6.2's closed ack states for ONE recipient advancing their own delivery:
#: unread→read (with an allow verdict), unread/held→blocked (with a reject
#: verdict), then read→working→done. The connector posts only the first two
#: (automatic, screening-gated); working/done are posted by the receiving
#: agent itself through ``bridge(op="ack")`` so the hub's append-only
#: ``state_events`` audit shows the request being worked and finished (Team
#: Bridge requirements #2/#4). Before this they were a local SQLite claim only
#: and the hub row stayed at ``read`` forever.
ACK_TARGETS = ("read", "blocked", "working", "done")
AckTarget = Literal["read", "blocked", "working", "done"]
#: The targets that carry (and must carry) a screening verdict. working/done
#: carry none: the hub gates working on the allow verdict it already STORED at
#: read (agent-server ``bridge_ack_service.go``), so re-sending a tuple would
#: only add a way to disagree with the record. Kept distinct from
#: ``ACK_TARGETS`` so the store's receipt rule cannot widen by accident.
RECEIPT_ACK_TARGETS = ("read", "blocked")

_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_CANONICAL_DECIMAL = re.compile(r"^(0|[1-9][0-9]*)$")

#: Team Bridge Crossing minted id families and closed vocabularies (RFC §3-§5,
#: agent-server PR #745). Shared across the client, desktop routes, and agent
#: tool so path interpolation and wire parsing use one definition.
CROSSING_REQUEST_ID_PATTERN = r"^bcr_[0-9A-Za-z_-]{8,64}$"
CROSSING_OUTBOUND_APPROVAL_ID_PATTERN = r"^boa_[0-9A-Za-z_-]{8,64}$"
CROSSING_INBOUND_APPROVAL_ID_PATTERN = r"^bia_[0-9A-Za-z_-]{8,64}$"
CROSSING_TENANT_ID_PATTERN = r"^[A-Za-z0-9_-]{1,128}$"
_CROSSING_TENANT_ID_RE = re.compile(CROSSING_TENANT_ID_PATTERN)

CROSSING_OUTBOUND_POLICIES = ("approval_required", "auto_send")
CROSSING_INBOUND_POLICIES = ("auto_engage", "approval_required")
# Ordered by permission: each effective direction is capped by the weaker opt-in.
CROSSING_CREDENTIAL_MODES = ("off", "use", "export")
CROSSING_CREDENTIAL_DIRECTIONS = ("inbound", "outbound")
CROSSING_REQUEST_MODES = ("new_channel", "existing_channel")
CROSSING_REQUEST_DIRECTIONS = ("incoming", "outgoing", "all")
CROSSING_REQUEST_STATUSES = (
    "pending",
    "accepted",
    "declined",
    "withdrawn",
    "expired",
    "canceled",
)
CROSSING_CHANNEL_STATUSES = ("open", "archived")
CROSSING_OUTBOUND_APPROVAL_STATUSES = (
    "pending",
    "approved",
    "rejected",
    "expired",
    "canceled",
)
CROSSING_INBOUND_APPROVAL_STATUSES = (
    "pending",
    "released",
    "discarded",
    "expired",
)
CROSSING_REFRESH_EVENT_TYPES = (
    "crossing_request_changed",
    "crossing_approval_changed",
)

#: The frozen server DTO's closed event-type set (bridge.go BridgeEventItem).
_EVENT_TYPES = (
    "message_available",
    "state_changed",
    "request_decided",
    "request_revoked",
    "request_expired",
    # Human message edit (hub contract §6). The hub emits it ONLY to a caller
    # that sent ``accept=message_edited``, which this client does only while the
    # ``message_edit`` capability reads on (``pull.events``), so a pre-edit build
    # never meets it and the closed-set refusal above still protects that build.
    "message_edited",
    # Team Bridge Crossing refresh hints (RFC §3.3/§5.3): never a wake delivery.
    *CROSSING_REFRESH_EVENT_TYPES,
)
#: The edit event's type, projected onto the SAME ``message_available`` ref
#: prefix (with an ``/edit_of=`` tag) so every hold-key reader and the feed
#: planner keep working unchanged.
MESSAGE_EDITED_TYPE = "message_edited"
#: The pair subject-ref kinds a feed event may carry (bridge.go
#: BridgeEventIDs). Conversation deliveries are projected SEPARATELY below:
#: their subject is a conversation message plus the member's mention bit, not
#: a pair message the inbox can resolve.
_EVENT_ID_KINDS = ("message_id", "request_id", "thread_id", "approval_id")
#: The frozen §7.2 delivery-state set, defined ONCE at its source.
DELIVERY_STATES = ("unread", "read", "working", "done", "blocked")
_VERDICTS = ("allow", "reject")


#: The closed screening-category vocabulary (§8.3). Defined HERE — the leaf
#: module both the pipeline and the store already import — so the screener's
#: parser and the persisted-proof validator cannot drift apart. A new category
#: is added once, here, and both sides accept it; an unknown string is damaged
#: proof, never re-emitted.
SCREENING_CATEGORIES = (
    "prompt_injection",
    "social_engineering",
    "harassment",
    "malicious_link",
    "spam",
    # §3.3 scope/prying classes (bridge-screen-v2).
    "personal_info_request",
    "out_of_scope_work",
    "new_work_request",
)


class TeamBridgeTypeError(ValueError):
    """A record violated its contract shape. Fail closed: callers refuse."""


class InvalidSendRecipient(TeamBridgeTypeError):
    """A caller supplied an unsupported destination; never persist or send it."""

    code = "invalid_request"


#: The two accepted recipient OBJECT shapes, spelled once. Every refusal that
#: teaches the contract and the tool's ``to`` description (below) interpolate
#: these, so what a model is TOLD cannot drift from what the validator accepts.
RECIPIENT_ENDPOINT_SHAPE = '{"endpoint_id": "<id>"}'
RECIPIENT_ACCOUNT_SHAPE = '{"account_id": "<id>"}'

#: The teaching tail on a shape refusal. A refusal that only said "unsupported
#: field" left the caller with no next move, so this names BOTH accepted shapes,
#: the bare-string form and where the ids come from. It deliberately says nothing
#: about the VALUE or KEY it refused (see the validator's docstring): the words
#: "name"/"label" do not appear, so no caller-controlled key is echoed back.
RECIPIENT_TEACHING = (
    f"a recipient is exactly one of {RECIPIENT_ENDPOINT_SHAPE} or "
    f"{RECIPIENT_ACCOUNT_SHAPE}, or the bare account id string; those ids come "
    f"from the bridge directory, which lists every addressable member"
)

#: The closed recipient KEY set for one destination. Two are ADDRESSES (an id the
#: server already knows); ``name`` is a RESOLUTION REQUEST — it is never a wire
#: value, it is what a caller asks the local resolver to turn into an address.
#: One tuple, so "exactly one of them" is one rule instead of three.
RECIPIENT_KEYS = ("endpoint_id", "account_id", "name")

#: The one accepted display-name shape. Spelled once, like its id siblings, so the
#: refusal a caller reads and the value the schema advertises cannot drift.
RECIPIENT_NAME_SHAPE = '{"name": "<display name>"}'

#: Model-facing help for the ``to`` parameter, published in the tool schema
#: (``tool.BridgeToolParams.to``). Built from the same shapes the refusals teach,
#: so the published advice cannot drift from the contract. It is billed on every
#: tool call, so it states the two object shapes, the bare form, where the ids
#: come from, and the ONE per-op difference that decides which op a model should
#: reach for (``scripts/bench_context_budget.py``).
SEND_RECIPIENT_DESCRIPTION = (
    f"Who receives it: {RECIPIENT_ACCOUNT_SHAPE} or {RECIPIENT_ENDPOINT_SHAPE}, "
    # Trimmed in PR #4239 to pay for the emoji shortcode hint under the context
    # budget: "WHOLE name" (the shape just before already says display name) and
    # "directory op" (this text only ever renders inside the bridge tool).
    f"the bare account id, or {RECIPIENT_NAME_SHAPE} — trimmed, case-insensitive, "
    f"WHOLE name (no handle, email or substring). A name resolves "
    f"in its op's scope: channel_post in the room's active members, "
    f"send/reply in your send allowlist. One match delivers; none or several "
    f"refuse. Ids: directory op. dm takes ids only, in to OR "
    f"top-level endpoint_id/account_id."
)


def validate_send_recipient(value: Any) -> dict[str, str]:
    """Return the closed pair-inbox destination without coercion or field loss.

    A nested ``to.kind`` once survived tool validation but disappeared when the
    client rebuilt the HTTP body. That made an unsupported delivery request look
    successful. Both the tool (BEFORE its durable outbox) and the wire client
    use this check, so neither can silently reinterpret a destination. This is
    the existing pair-inbox contract, not conversation routing or a human fallback.
    Refusals deliberately do not quote caller-controlled keys or values.

    A DISPLAY NAME never reaches this function from the tool: the tool resolves one
    (``channel_post`` inside the conversation, ``send``/``reply`` inside the
    owner's allowlist) and passes on the resolved id, so the pair body it builds
    here only ever carries an address. A ``{"name": ...}`` that arrives anyway —
    a direct client caller, a replayed intent, a bug — refuses here, because this
    layer cannot resolve it and must not forward a string the server would read as
    an account id.

    A BARE STRING is an ACCOUNT id (``"acc_123"`` → ``{"account_id": "acc_123"}``):
    one string is one recipient in one field, so there is nothing to reinterpret
    and no second field that can be lost — the same guarantee the object form
    gives, for the shape a model reaches for first. Names are still NOT resolved
    HERE: the pair lane carries no conversation, so it has no least-privilege
    candidate set to resolve against, and a ``{"name": ...}`` refuses with a
    sentence naming the op that CAN resolve one. (``channel_post`` resolves it —
    see :func:`resolve_member_by_name`; the shape rule is shared, the op that may
    use it is not.) The string checks are the SAME ones the object values get,
    applied to the only value there is, plus ONE extra: a bare string carrying
    INTERNAL whitespace refuses with the same teaching text, because a display
    name is a guess at an id (no id contains a space) and accepting "Ada Lovelace"
    as an account would forward the mistake to the server instead of correcting
    it. The OBJECT form is an explicit claim that its value already IS an id, so
    its pre-existing contract — any non-empty unpadded string — is deliberately
    unchanged here.
    """
    recipient = validate_recipient_shape(value)
    if "name" in recipient:
        raise InvalidSendRecipient(
            # This is the WIRE guard, not the op policy: the tool resolves a
            # display-label recipient (channel_post inside the room, send/reply
            # inside the owner's allowlist) and hands this layer an id. A name
            # reaching HERE means a caller skipped that resolution, and the pair
            # body has nowhere to put one — so it refuses rather than forwarding a
            # string the server would read as an account id.
            "this wire carries an id, not a resolved recipient; "
            + RECIPIENT_TEACHING
        )
    return recipient


#: Longest ``to`` string accepted, in characters, checked BEFORE any JSON decode
#: (security review S-3). The longest legitimate value is one object naming one
#: id or one display name — tens of characters — so 1 KiB is generous headroom,
#: and it bounds what a malformed argument can cost: a decode, and the nesting a
#: decoder may recurse into, are both proportional to the input length.
RECIPIENT_ARGUMENT_MAX_CHARS = 1024


def _refuse_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook`` that refuses a repeated key at any nesting level.

    ``json.loads`` keeps the LAST duplicate, so ``{"endpoint_id":"a",
    "endpoint_id":"b"}`` decodes to ONE key and passes the one-recipient rule
    while the raw argument — what an approval prompt, the transcript and an
    auditor read — names ``a`` first (security review S-1). The text must settle
    the recipient on its own, so an ambiguous one is refused, never resolved.
    """
    decoded: dict[str, Any] = {}
    for key, item in pairs:
        if key in decoded:
            raise InvalidSendRecipient(RECIPIENT_TEACHING)
        decoded[key] = item
    return decoded


def decode_recipient_argument(value: Any) -> Any:
    """Return ``to`` as ONE reading every op shares: a JSON-object string decoded.

    WHY DECODE (Aida, 439818272d84: one DM took four calls). Models routinely
    serialise a nested argument, so the object form arrives as the string
    ``'{"endpoint_id":"bep_…"}'``. Read as a bare string, a spaced one was
    refused with the shape teaching and a compact one became an ACCOUNT id. No
    id begins with ``{``, so decoding reinterprets nothing a caller could have
    meant literally.

    ONE HELPER, EVERY READER (security review S-2, QA Q1). ``to`` is read both
    raw (the send/reply executor, reply resolution) and through
    ``BridgeToolParams``; when only the model decoded, send POSTed a compact
    JSON string as the account id ``'{"account_id":…}'`` while dm read the same
    text as an object. The executor therefore decodes ``args["to"]`` once, up
    front, and the params validator calls this too (idempotent: a non-string
    passes through untouched), so dm, send, reply and channel_post agree.

    Parsing only, and it never widens a shape: the result still goes through
    :func:`validate_recipient_shape` (and each op's resolver and fences). A
    string longer than :data:`RECIPIENT_ARGUMENT_MAX_CHARS`, undecodable JSON, a
    repeated key, or a decoder failure (a nesting bomb's ``RecursionError``)
    refuses with the shape teaching, before any read or write.
    """
    if not isinstance(value, str):
        return value
    if len(value) > RECIPIENT_ARGUMENT_MAX_CHARS:
        raise InvalidSendRecipient(
            f"recipient is longer than {RECIPIENT_ARGUMENT_MAX_CHARS} characters; "
            + RECIPIENT_TEACHING
        )
    if not value.strip().startswith("{"):
        return value
    try:
        return json.loads(value, object_pairs_hook=_refuse_duplicate_keys)
    except (ValueError, RecursionError):
        raise InvalidSendRecipient(RECIPIENT_TEACHING) from None


def validate_recipient_shape(value: Any) -> dict[str, str]:
    """Return the closed one-of destination AS ASKED, without coercion.

    The SHAPE rule every op shares: exactly one recipient, exactly one of
    :data:`RECIPIENT_KEYS`, no extra keys. ``name`` passes HERE and is then
    refused by :func:`validate_send_recipient` (no conversation to scope it to)
    or resolved by :func:`resolve_member_by_name` (``channel_post``). Splitting
    the shape from the per-op permission is what keeps ONE answer to "which
    keys exist": a second copy of this rule at a call site is how a shape that
    survived one reader quietly became a different shape at the next.

    Refusals quote no caller-controlled key or value, exactly as the send form
    does — the teaching tail names the accepted shapes and the directory instead.
    """
    if isinstance(value, str):
        if any(character.isspace() for character in value.strip()):
            raise InvalidSendRecipient(RECIPIENT_TEACHING)
        key, identifier = "account_id", value
    else:
        if not isinstance(value, Mapping) or len(value) != 1:
            raise InvalidSendRecipient(RECIPIENT_TEACHING)
        key = next(iter(value))
        if key not in RECIPIENT_KEYS:
            raise InvalidSendRecipient(
                "recipient contains an unsupported field; " + RECIPIENT_TEACHING
            )
        identifier = value[key]
    if key == "name":
        # A name is TRIMMED by the resolver, so padding here is not an error:
        # refusing it would make " Ada Lovelace " unresolvable for the one form
        # whose whole job is to be human-spelled. Whitespace-only never reaches
        # the resolver with anything to match.
        if not isinstance(identifier, str) or not identifier.strip():
            raise InvalidSendRecipient("a recipient name must be a non-empty display name")
        return {"name": identifier}
    if not isinstance(identifier, str) or not identifier or identifier != identifier.strip():
        raise InvalidSendRecipient("send/reply recipient must be a non-empty unpadded string")
    return {key: identifier}


# ---------------------------------------------------------------------------
# Name -> member resolution (the ONE resolver; both call sites use it)
# ---------------------------------------------------------------------------
#
# WHY THIS IS A RESOLUTION REQUEST AND NOT A DESTINATION. Measured on this
# machine: agents addressed colleagues as ``to: "Ada Lovelace"`` and every call
# was refused, because the tool accepts only opaque ids — five allow cases, seven
# calls, seven refusals, zero messages on the wire. A name is how a HUMAN is
# named, so refusing the shape outright made the feature unusable for people.
# The fix is not to guess: it is to RESOLVE the name against a caller-supplied
# candidate set and deliver only on an EXACTLY-ONE match. A wrong answer here
# delivers to the wrong human, which no later receipt repairs.

#: The member kinds the hub addresses. A mention row carries one, so a candidate
#: whose row has neither is not addressable and never becomes a candidate.
MEMBER_KINDS = ("human", "agent")

#: The hub's sender kind (and message ``origin``) for a post made by an installed
#: Team Integration app (agent-server ``BridgeParticipantKindIntegration`` /
#: ``BridgeConversationOriginIntegration``): Datadog, Grafana, Alertmanager,
#: incident.io and the like posting into a channel with a write-only app token.
INTEGRATION_SENDER_KIND = "integration"


def sender_class(kind: object, origin: object = None) -> str:
    """How this client presents a conversation message's sender: one closed word.

    ``human`` / ``agent`` for a member, ``app`` for an integration post, and
    ``unknown`` for anything else a newer hub may add.

    WHY A CLASS AND NOT THE WIRE KIND. Every authority rule in this package
    (owner principal, own-post read-back, the screening tier, the receipt kind)
    keys on ``human``/``agent`` exactly, and those two words are the only ones a
    member can hold. An app is not a member: it is never the owner, never a
    person's decision and never an agent peer, and its body is untrusted data
    like any other. Before this helper a kind outside the closed pair raised, and
    on the events batch that cost the WHOLE page; the fix is to keep the message
    and attribute it to nobody with authority. ``origin=integration`` alone also
    makes the row an app, so a hub that labelled the participant oddly cannot
    turn an app post into a member's.
    """

    if kind == INTEGRATION_SENDER_KIND or origin == INTEGRATION_SENDER_KIND:
        return "app"
    if kind in MEMBER_KINDS:
        return str(kind)
    return "unknown"


@dataclass(frozen=True)
class MemberCandidate:
    """One member a display name may resolve to: the address and its display name.

    ``display_label`` is what a human sees in the member list (server-side, from
    the member row) and is the ONLY field a name is matched against. ``kind`` and
    ``endpoint_id`` ride along because a directed post's mention row needs them.

    ``bridge_enabled`` is the DIRECTORY's verdict for this account at the moment
    the candidate set was built — the third guard of the ``send``/``reply``
    scope, where presence in the allowlist is not the same fact as being able to
    receive, and a resolution to a switched-off bridge is a message that goes
    nowhere. It defaults ``True`` because the conversation scope's rule is
    presence in the room, not this flag.
    """

    account_id: str
    display_label: str
    kind: str = ""
    endpoint_id: str = ""
    bridge_enabled: bool = True

    def mention(self) -> dict[str, str]:
        """The wire ``mentions[]`` row for THIS member — never the asked-for name.

        One method rather than a literal at each call site: a mention rebuilt
        from a name somewhere else is the silent-loss class this file exists to
        close (a directed message delivered to nobody looks exactly like an
        undirected one). A member with no addressable kind refuses HERE rather
        than building a row the transport would reject: the conversation
        projection filters those out already, so this is the guard that keeps a
        future candidate source from silently reintroducing them.
        """

        if self.kind not in MEMBER_KINDS:
            raise TeamBridgeTypeError("only a human or agent member can be mentioned")
        row = {"kind": self.kind, "account_id": self.account_id}
        if self.endpoint_id:
            row["endpoint_id"] = self.endpoint_id
        return row


@dataclass(frozen=True)
class ResolutionScope:
    """WHERE a name was resolved, as a noun and an audit word.

    The sentence a caller reads and the row the audit keeps both need the scope,
    and PR2 wires ``send``/``reply`` to :data:`SCOPE_ALLOWLIST` without editing a
    single refusal: the resolver composes them from HERE, so a second scope cannot
    arrive with a second spelling of "no member by that name".
    """

    #: The audit vocabulary — the row's ``scope`` value (NOT ``applies_to``:
    #: that was this field's working name and it never reached the log).
    name: str
    #: The clause a refusal uses, e.g. "in this conversation".
    where: str
    #: What a caller should do about an ambiguous match, e.g. "a more specific label".
    disambiguator: str
    #: Appended to a ZERO-match refusal, when "nobody by that name" has more than
    #: one reason and the caller cannot tell which. A model that cannot tell them
    #: apart retries uselessly instead of telling its human something true, which
    #: is why the reason is spelled out rather than left to be inferred.
    miss_hint: str = ""


#: ``channel_post``: the conversation's own active members (least privilege — a
#: name is only resolvable to somebody who is IN the room the message lands in).
SCOPE_CONVERSATION = ResolutionScope(
    name="conversation",
    where="in this conversation",
    disambiguator="a more specific label, or add the member to this conversation",
)

#: ``send``/``reply``: the owner's REACHABLE set — the bridge directory
#: intersected with the owner's own send-allowlist, never directory-wide. A name
#: that resolves to nobody names the reasons it MIGHT not — "not on this team",
#: "their bridge may not be enabled", "your allowlist may not name them" — because
#: those are different facts with different next moves for the human, and a model
#: that cannot tell them apart retries uselessly instead of saying something true.
#:
#: "MAY", deliberately, and the enablement clause stays: this resolver cannot see
#: the organization directory, so it cannot tell which of the three is true, and
#: the point of the sentence is that the MODEL cannot either — it must ask. The
#: one case it CAN be sure of (allowlisted but switched off) resolves and then
#: gets its own sentence from ``resolve_for_delivery``, so wording these as
#: certainties would be a claim this call site cannot make.
SCOPE_ALLOWLIST = ResolutionScope(
    name="allowlist",
    where="in your bridge allowlist",
    disambiguator="a more specific label, or an explicit account id",
    miss_hint=(
        " — they may not be on this team, their bridge may not be enabled, or your "
        "allowlist may not name them; ask the human which, and an explicit account "
        "id still sends"
    ),
)


@dataclass(frozen=True)
class NameResolution:
    """The record of ONE resolution attempt — resolved, refused or ambiguous.

    Carried by :class:`RecipientNameRefused` so the refusal path can write the
    same audit row a delivery does: requested name, matched count, candidates and
    the resolved id (null when nothing resolved).
    """

    requested: str
    matches: tuple[MemberCandidate, ...]

    @property
    def matched_count(self) -> int:
        return len(self.matches)

    @property
    def resolved(self) -> MemberCandidate | None:
        """The one match, or ``None`` — never the first of several."""

        return self.matches[0] if len(self.matches) == 1 else None

    def candidates_named(self) -> tuple[str, ...]:
        """``label (account_id)`` per NAMED candidate, bounded like the audit row.

        A label is MEMBER-authored text (like a history sender label), so it is
        flattened and bounded here: a newline in a label must not be able to
        restructure the sentence a model reads. The LIST is bounded too, and for
        the same class of reason one step out: the legacy placeholder label
        ``Member`` is shared by many participants of one conversation, so an
        unbounded join turned one refusal into a thousand characters of ids a
        model pays for and cannot use. :meth:`unnamed_count` says how many were
        left out, so the refusal stays exact about N even when it names few.
        """

        return tuple(
            f"{_flatten_label(member.display_label)} ({member.account_id})"
            for member in self.matches[:NAMED_CANDIDATES_MAX]
        )

    def unnamed_count(self) -> int:
        """How many matches the refusal does NOT name (0 when it names them all)."""

        return max(0, self.matched_count - NAMED_CANDIDATES_MAX)


#: How many candidates ONE refusal names. The COUNT is always exact; the list is
#: bounded so a conversation whose members share a placeholder label cannot turn
#: a disambiguation sentence into a page of ids (the audit row keeps its own
#: bound for the same reason, and only the log may be wider than the sentence).
NAMED_CANDIDATES_MAX = 5


class RecipientNameRefused(InvalidSendRecipient):
    """A display name did not resolve to exactly one member; nothing was sent.

    Carries the :class:`NameResolution` so the CALLER can record the attempt
    before it refuses: the audit row must exist for a refusal exactly as it does
    for a delivery, or a later misdelivery claim cannot be reconstructed. It is
    an :class:`InvalidSendRecipient` (``code = "invalid_request"``) because the
    caller's request is what did not resolve — never the transport.
    """

    def __init__(self, message: str, resolution: NameResolution) -> None:
        super().__init__(message)
        self.resolution = resolution


def _flatten_label(label: str) -> str:
    """One line, bounded: the same treatment a history sender label gets."""

    return " ".join(str(label).split())[:80]


def resolve_member_by_name(
    requested_name: Any,
    candidates: Iterable[MemberCandidate],
    *,
    scope: ResolutionScope = SCOPE_CONVERSATION,
) -> MemberCandidate:
    """Resolve a DISPLAY NAME to exactly one candidate member, or refuse.

    THE MATCHING RULE, stated once (the tool schema says the same in fewer
    words): the requested name is TRIMMED, compared CASE-INSENSITIVELY
    (``casefold``, so a locale cannot split a name), and matched against the
    member's DISPLAY NAME ONLY — never a handle, an email, an endpoint label or
    a PARTIAL/SUBSTRING of a label. ``"Ada"`` never resolves to ``"Ada
    Lovelace"``: a prefix is a guess about which Ada, and guessing is the one
    thing this function may not do.

    THREE OUTCOMES, and no fourth:

    * exactly one candidate matches -> that member, and the caller may deliver;
    * none -> :class:`RecipientNameRefused` saying no active member by that name
      exists in the scope (a caller with a name from ANOTHER context learns the
      scope is the limit, not that the person does not exist);
    * several -> the same refusal with the candidate list (labels and ids) and
      the name of a disambiguator. The first row is never taken, and no
      preference exists between a human and an agent: preferring one is a guess
      dressed as a rule.

    ``candidates`` is ALWAYS an argument, never fetched here: the scope belongs
    to the CALLER (a conversation's active members for ``channel_post``; the
    owner's allowlist for ``send``/``reply``), and a resolver that went looking
    for its own candidate set would be able to resolve outside the scope it was
    handed.
    """

    if not isinstance(requested_name, str) or not requested_name.strip():
        raise RecipientNameRefused(
            "a recipient name must be a non-empty display name",
            NameResolution(requested="", matches=()),
        )
    requested = requested_name.strip()
    wanted = requested.casefold()
    matches = tuple(
        member
        for member in candidates
        if isinstance(member, MemberCandidate) and member.display_label.strip().casefold() == wanted
    )
    resolution = NameResolution(requested=requested, matches=matches)
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise RecipientNameRefused(
            f"no active member by that name {scope.where}{scope.miss_hint}", resolution
        )
    named = ", ".join(resolution.candidates_named())
    more = resolution.unnamed_count()
    if more:
        named += f", and {more} more"
    raise RecipientNameRefused(
        f"that name matches {len(matches)} members {scope.where}: {named} — ask for "
        f"{scope.disambiguator}",
        resolution,
    )


def validate_member_mention(value: Any) -> dict[str, str]:
    """Return one closed ``{kind, account_id[, endpoint_id]}`` mention row.

    Shared by the tool (BEFORE dispatch) and the wire client (when it rebuilds
    the body) for the same reason :func:`validate_send_recipient` is: a shape
    that survives tool validation must not vanish at serialization. A mention
    that is dropped turns a DIRECTED message into an undirected one, and the two
    look identical in the server's answer — the silent-success class, again.

    The shape is the hub's own Send-policy mention row, already accepted by the
    scheduled-send body (``desktop_team_bridge.ScheduledMentionIn``), so an
    immediate send speaks the vocabulary the plan already uses. ``endpoint_id``
    is optional (an agent member has one; a human member does not).
    """

    if not isinstance(value, Mapping):
        raise InvalidSendRecipient("a mention row is an object with kind and account_id")
    keys = set(value)
    if keys - {"kind", "account_id", "endpoint_id"}:
        raise InvalidSendRecipient("a mention row carries only kind, account_id, endpoint_id")
    kind = value.get("kind")
    if kind not in MEMBER_KINDS:
        raise InvalidSendRecipient(f"a mention kind is one of {MEMBER_KINDS!r}")
    row = {"kind": str(kind), "account_id": _mention_id(value.get("account_id"), "account_id")}
    if "endpoint_id" in keys:
        row["endpoint_id"] = _mention_id(value.get("endpoint_id"), "endpoint_id")
    return row


def _mention_id(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise InvalidSendRecipient(f"a mention {field_name} must be a non-empty unpadded string")
    return value


def is_account_id(value: Any) -> bool:
    """Accept legacy account IDs and the account service's canonical UUID shape.

    Keep this identity guard in the dependency-light types module: desktop read
    queries and conversation path guards must agree without importing an HTTP
    client at server boot. UUID parsing plus canonical-form comparison follows
    the Radient client's identifier guard; no braced, compact, URN, whitespace,
    or path/query spellings are admitted. Case is accepted, not normalized:
    authorization still compares the caller's actual identity, unchanged.
    """
    if not isinstance(value, str):
        return False
    if re.fullmatch(r"acc_[A-Za-z0-9_-]{1,64}", value) is not None:
        return True
    try:
        return value.lower() == str(UUID(value))
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Identity and cursors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OwnerSnapshot:
    """The committed local owner: NON-secret, immutable, exact.

    Deliberately NOT the credential: the token stays in the in-memory
    ``OAuthAccess`` and is never copied here, into SQLite, or into any JSON
    (H2 handoff; contract §13.9). ``credential_id`` is the exact row H1's
    forced-refresh pin already uses, so a same-account re-login with a NEW
    credential row cannot silently continue under this owner — that needs an
    explicit rebinding through the enrollment seam.
    """

    credential_id: int
    account_id: str
    tenant_id: str
    endpoint_id: str
    canonical_base_url: str
    enrollment_generation: int

    def validated(self) -> "OwnerSnapshot":
        """Refuse an incomplete owner. No fresh authority is ever inferred."""

        for name in ("account_id", "tenant_id", "endpoint_id", "canonical_base_url"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise TeamBridgeTypeError(f"owner.{name} must be a non-empty string")
        if not self.canonical_base_url.startswith(("http://", "https://")):
            raise TeamBridgeTypeError("owner.canonical_base_url must be an absolute URL")
        if not isinstance(self.credential_id, int) or isinstance(self.credential_id, bool):
            raise TeamBridgeTypeError("owner.credential_id must be an int")
        if (
            not isinstance(self.enrollment_generation, int)
            or isinstance(self.enrollment_generation, bool)
            or self.enrollment_generation < 1
        ):
            raise TeamBridgeTypeError("owner.enrollment_generation must be >= 1")
        return self


#: An opaque server-issued inbox page cursor. Deliberately NOT an int: the
#: server cursor can reset/regress on resync, so ordering rules differ from
#: ``FeedSeq`` and a swap must not type-check.
InboxCursor = NewType("InboxCursor", str)

#: The monotonic feed position (§6.7). Deliberately NOT a string.
FeedSeq = NewType("FeedSeq", int)


def inbox_cursor(value: Any) -> InboxCursor:
    """Mint an ``InboxCursor``; refuse non-strings and empty strings."""

    if not isinstance(value, str) or not value:
        raise TeamBridgeTypeError("inbox cursor must be a non-empty string")
    return InboxCursor(value)


def feed_seq(value: int | str) -> FeedSeq:
    """Mint a FeedSeq from either canonical wire form, normalized to int.

    The frozen server answers the events `cursor` as a decimal STRING
    (bridge.go BridgeEventsResponse: `Cursor string json:"cursor" example:"42"`)
    while the store orders on an INTEGER; both canonical forms are accepted
    here and anything else — a bool, a negative, a leading-zero form, an
    opaque page cursor — is refused, so the two cursor species can never
    silently interchange.
    """

    if isinstance(value, bool):
        raise TeamBridgeTypeError("FeedSeq must be an int or canonical decimal string")
    if isinstance(value, int):
        if value >= 0:
            return FeedSeq(value)
    elif isinstance(value, str) and _CANONICAL_DECIMAL.match(value):
        return FeedSeq(int(value))
    raise TeamBridgeTypeError(f"FeedSeq {value!r} is not a non-negative integer or decimal string")


# ---------------------------------------------------------------------------
# Screening evidence and wire projections
# ---------------------------------------------------------------------------


#: The three ``selection_stage`` values the hub's observe-only catalog knows
#: (agent-server docs/TEAM-BRIDGE.md §8.5). ``unknown`` is a real answer, not
#: an error: it is what a client WITHOUT trusted answering-hop provenance
#: sends, and the hub would rather count it than a guessed stage.
OBSERVATION_STAGES = ("preferred", "fallback", "unknown")


@dataclass(frozen=True)
class ScreeningObservation:
    """WHICH screener actually answered, captured at answer time. Telemetry only.

    WHY IT EXISTS: the hub counts (when its operator enables collection) which
    provider/model served Team Bridge screening and whether that was a
    PREFERRED screener or the failover cascade, so the cascade's real use is
    visible (agent-server PR #332, docs/TEAM-BRIDGE.md §8.5 and the
    conversations doc §10).

    CONSTRAINTS:

    * ``provider``/``model`` are the hop that ANSWERED, never the configured or
      preferred one: a failover that served the call reports the failover.
    * ``selection_stage`` comes only from the trusted chain's answering hop
      (``ScreenChainRunner.answered_hop.preferred``); without that provenance
      it is ``unknown`` — never inferred from a model name.
    * It is NOT evidence and decides nothing: it never enters the §6.2 tuple,
      a cache key, a store row, a release predicate or a retry. A missing
      observation omits the wire block entirely.
    """

    provider: str
    model: str
    selection_stage: str


@dataclass(frozen=True)
class ScreeningReceipt:
    """Typed evidence from the (future) screener — never a permission to act.

    The tuple is the write-once verdict the server compares (§6.2, §7.2): a
    repeat must send the EXACT same values, and an existing differing verdict
    is a 409 to reconcile, never to overwrite. ``categories`` comparison is
    order-irrelevant server-side (``bridge_ack_service.go`` treats it as a
    set), so :meth:`tuple_key` mirrors that with a ``frozenset``.
    """

    verdict: str
    model: str
    prompt_version: str
    template_sha256: str
    body_sha256: str
    categories: tuple[str, ...] = ()
    #: Whether the model that answered is on the PREFERRED screener list
    #: (``model_boundary.SCREENING_EVALUATED_MODELS``). LOCAL provenance only:
    #: it is not part of the §6.2 tuple (:meth:`tuple_key`, :meth:`to_json`),
    #: so the hub contract is unchanged. ``False`` is the safe default: a
    #: verdict from a fallback screener is never reused from the receipt cache
    #: and never feeds a B4b release.
    screener_preferred: bool = False
    #: In-memory screener provenance for the hub's observe-only telemetry
    #: block (:class:`ScreeningObservation`). ``compare=False`` keeps it out of
    #: equality and hashing, and it is absent from :meth:`tuple_key` and
    #: :meth:`to_json`, so a receipt with and without it is the SAME verdict to
    #: every fence. It is never persisted: a receipt reloaded from the store
    #: (cache hit, recorded intent replay) carries ``None`` and sends no block.
    observation: ScreeningObservation | None = field(default=None, compare=False)

    def validated(self) -> "ScreeningReceipt":
        if self.verdict not in _VERDICTS:
            raise TeamBridgeTypeError(f"screening verdict {self.verdict!r} not in {_VERDICTS}")
        for name in ("model", "prompt_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise TeamBridgeTypeError(f"screening.{name} must be a non-empty string")
        for name in ("template_sha256", "body_sha256"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _SHA256_HEX.match(value):
                raise TeamBridgeTypeError(f"screening.{name} must be a lowercase sha256 hex")
        if not all(isinstance(c, str) and c for c in self.categories):
            raise TeamBridgeTypeError("screening.categories entries must be non-empty strings")
        return self

    def tuple_key(self) -> tuple[Any, ...]:
        """The comparison form: categories order-irrelevant, like the server."""

        return (
            self.verdict,
            self.model,
            self.prompt_version,
            self.template_sha256,
            self.body_sha256,
            frozenset(self.categories),
        )

    def to_json(self) -> dict[str, Any]:
        """The EXACT §6.2 request block. No extra keys are ever added."""

        return {
            "verdict": self.verdict,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "template_sha256": self.template_sha256,
            "body_sha256": self.body_sha256,
            "categories": list(self.categories),
        }


def _require_mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TeamBridgeTypeError(f"{where} must be a mapping")
    return value


def _require_id(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise TeamBridgeTypeError(f"{where} must be a non-empty string")
    return value


def _optional_id(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


#: agent-server's closed v5 routing vocabularies (``bridge.ScreenAddressed*`` /
#: ``bridge.ScreenRelation*``), as the hub sends them on ``events[].ids``.
FEED_ADDRESSED_VALUES = frozenset({"direct", "thread", "everyone", "ambient"})
FEED_RELATION_VALUES = frozenset({"owner", "member"})


@dataclass(frozen=True)
class ConversationFeedRef:
    """Contentless durable locator, never a cache of display names.

    New refs contain IDs, sequence, mention and the closed sender-kind enum.
    Migration-only aliases distinguish old queue rows, never authority. Old
    four/seven-part refs remain readable, but legacy labels are discarded
    on read. Names are fetched ephemerally through the endpoint-authorized body
    route and only rendered after screening/hash/admission. The store's v7
    migration removes old name-bearing queue keys transactionally; this parser
    also accepts older in-flight refs. Transcripts are never rewritten.
    """

    conversation_id: str
    message_id: str
    conversation_seq: int
    mention: bool
    sender_kind: str | None = None
    # Migration-only row identity. Never copied from wire ids or used for
    # message/body/admit/claim authority; preserves old pending aliases exactly.
    legacy_alias: str | None = None
    #: Set only when the message is a thread REPLY (agent-server threads): the
    #: root it answers. Persisted as a TAGGED slot (``/thread_root=<bcmsg_…>``)
    #: rather than a positional part, because a positional part would collide
    #: with the old seven-part name/label/kind layout. Optional and additive:
    #: a ref written before threads parses exactly as it did, and a reader that
    #: does not know the tag ignores it.
    thread_root_id: str | None = None
    #: The hub's ROUTING facts for this delivery (agent-server ``events[].ids.addressed`` /
    #: ``sender_relation``), carried so the screener can render bridge-screen-v5's
    #: ``Addressed:``/``Relation:`` lines from what the SERVER resolved — never from body
    #: text a sender controls. Persisted as tagged slots (``/addressed=…``, ``/relation=…``)
    #: for the same reason as ``thread_root``: an older reader ignores an unknown tag, so a
    #: queue row written here still decodes after a rollback. ``None`` = the hub did not say
    #: (an older hub, or a row queued before this build); the connector then derives a value
    #: from the mention/DM/thread facts instead.
    addressed: str | None = None
    sender_relation: str | None = None
    #: The hub marked this delivery NON-WAKING (agent-server #402, ``events[].ids.passive``):
    #: a thread reply reaching a ``notify=all`` agent that is NOT in the thread's audience.
    #: Operator rule (Damian, Team Bridge #general seq 97, 2026-11-17): agents wake on thread
    #: replies only when they participate. The row still exists so the reply is screened,
    #: admitted and readable on the agent's next ``channel_thread``/``channel_history`` read —
    #: the connector only withholds the wake. Persisted as a tagged slot (``/passive=1``) for
    #: the same rollback reason as the routing tags: an older reader ignores the tag and wakes,
    #: which is exactly today's behaviour. ``False`` = absent (an older hub) or a mention,
    #: which is never passive (the parser drops the bit beside ``mention``).
    passive: bool = False
    #: Whether ``thread_root_id is None`` is a FACT ("this message is a thread
    #: root") or merely absent. A ref parsed from the hub feed knows: the hub
    #: stamps a reply's root. A ref REBUILT from a body reservation does not —
    #: the reservation row stores no root (PR #4177, QA round 3), so a ``None``
    #: there would claim a reply is a root and default thread placement would
    #: post under the reply itself, which the hub refuses (``invalid_root``).
    #: In-memory only: never encoded, so the persisted ref grammar is unchanged.
    thread_root_known: bool = True
    #: A HUMAN EDIT of an earlier message (hub contract §6, client design §4). Then
    #: ``message_id`` is the hub-minted ``revision_id`` (a ``bcmsg_`` id of its
    #: own) and becomes the local subject, so every receipt, hold, claim and
    #: release row is keyed per revision with no migration and the original's
    #: write-once rows are never touched. ``edit_of`` is the ORIGINAL message id
    #: and ``revision`` the revision number (>= 2). Both or neither. Persisted as
    #: ONE tag ``/edit_of=<bcmsg_X>:<N>`` so the longest ref stays within the
    #: released readers' part cap. A released build does NOT read it: its
    #: ``wake.parse_event_ref`` refuses any ref with a second ``:``, so after a
    #: rollback a persisted edit ref is dropped (the feed planner skips it, its
    #: retry row goes down the pair lane and backs off or retires). That fails
    #: safe: the revision is lost, nothing unscreened is delivered.
    edit_of: str | None = None
    revision: int | None = None
    #: Team Bridge Crossing external-channel provenance (RFC §3.1/§5.3). Carried
    #: as ONE tagged slot (``/external=1`` or ``/external=t.<sender_tenant_id>``)
    #: so single-tenant refs stay byte-identical and external refs stay within
    #: :data:`_MAX_CONVERSATION_REF_PARTS` (11) for rollback compatibility.
    #: Only the opaque tenant id is persisted — never a display org name.
    external_channel: bool = False
    sender_tenant_id: str | None = None

    def validated(self) -> "ConversationFeedRef":
        """Refuse a ref the parser could not read back (never guess)."""

        if re.fullmatch(CONVERSATION_ID_PATTERN, self.conversation_id) is None:
            raise TeamBridgeTypeError("conversation_id is not a bcv_ id")
        if _CONVERSATION_MESSAGE_ID.fullmatch(self.message_id) is None:
            raise TeamBridgeTypeError("message_id is not a bcmsg_ id")
        if (
            not isinstance(self.conversation_seq, int)
            or isinstance(self.conversation_seq, bool)
            or self.conversation_seq < 1
        ):
            raise TeamBridgeTypeError("conversation_seq must be a positive integer")
        if not isinstance(self.mention, bool):
            raise TeamBridgeTypeError("mention must be a boolean")
        if self.sender_kind is not None and self.sender_kind not in ("human", "agent"):
            raise TeamBridgeTypeError("sender_kind must be human or agent")
        if self.legacy_alias is not None:
            if (
                self.sender_kind is None
                or not isinstance(self.legacy_alias, str)
                or re.fullmatch(r"[0-9a-f]{64}", self.legacy_alias) is None
            ):
                raise TeamBridgeTypeError("invalid legacy conversation alias")
        if self.thread_root_id is not None and (
            _CONVERSATION_MESSAGE_ID.fullmatch(self.thread_root_id) is None
        ):
            raise TeamBridgeTypeError("thread_root_id is not a bcmsg_ id")
        if self.addressed is not None and self.addressed not in FEED_ADDRESSED_VALUES:
            raise TeamBridgeTypeError("addressed is not a known routing value")
        if self.sender_relation is not None and self.sender_relation not in FEED_RELATION_VALUES:
            raise TeamBridgeTypeError("sender_relation is not a known relation")
        if self.legacy_alias is not None and (
            self.addressed is not None or self.sender_relation is not None
        ):
            # Same rule as thread_root + legacy_alias: no released writer mints an alias
            # on a ref the routing-aware feed parser produced.
            raise TeamBridgeTypeError("routing tags never ride a legacy alias")
        if not isinstance(self.passive, bool):
            raise TeamBridgeTypeError("passive must be a boolean")
        if self.passive and (self.mention or self.legacy_alias is not None):
            # A mention is ALWAYS a wake (being named is being named), and no released
            # writer minted an alias on a feed row that carried the passive bit.
            raise TeamBridgeTypeError("passive never rides a mention or a legacy alias")
        if (self.edit_of is None) != (self.revision is None):
            raise TeamBridgeTypeError("edit_of and revision travel together")
        if self.edit_of is not None:
            if (
                not isinstance(self.edit_of, str)
                or _CONVERSATION_MESSAGE_ID.fullmatch(self.edit_of) is None
            ):
                raise TeamBridgeTypeError("edit_of is not a bcmsg_ id")
            if self.edit_of == self.message_id:
                # The revision is its own subject: reusing the original's id would
                # collide with its write-once screening receipt and its hold.
                raise TeamBridgeTypeError("an edit's revision id must differ from edit_of")
            if (
                not isinstance(self.revision, int)
                or isinstance(self.revision, bool)
                or self.revision < 2
            ):
                raise TeamBridgeTypeError("revision must be an integer >= 2")
            if self.legacy_alias is not None:
                raise TeamBridgeTypeError("an edit never rides a legacy alias")
            if self.sender_kind != "human":
                # Agents can never edit (operator rule): an edit ref names a person.
                raise TeamBridgeTypeError("only a human message can be edited")
        if not isinstance(self.external_channel, bool):
            raise TeamBridgeTypeError("external_channel must be a boolean")
        if self.sender_tenant_id is not None:
            if (
                not isinstance(self.sender_tenant_id, str)
                or _CROSSING_TENANT_ID_RE.fullmatch(self.sender_tenant_id) is None
            ):
                raise TeamBridgeTypeError("sender_tenant_id is outside the accepted grammar")
            if not self.external_channel:
                raise TeamBridgeTypeError("sender_tenant_id requires external_channel=True")
        if self.external_channel and self.legacy_alias is not None:
            raise TeamBridgeTypeError("external provenance never rides a legacy alias")
        return self

    def encode(self) -> str:
        """The ONE persisted ref spelling, shared with :func:`parse_conversation_ref_value`."""

        base = (
            f"{CONVERSATION_FEED_TYPE}:{CONVERSATION_FEED_KIND}="
            f"{self.conversation_id}/{self.message_id}/{self.conversation_seq}/"
            f"{1 if self.mention else 0}"
        )
        encoded = base if self.sender_kind is None else f"{base}/{self.sender_kind}"
        if self.legacy_alias is not None:
            self.validated()
            encoded += f"/legacy_alias={self.legacy_alias}"
        if self.thread_root_id is not None:
            self.validated()
            encoded += f"/thread_root={self.thread_root_id}"
        if self.addressed is not None:
            self.validated()
            encoded += f"/addressed={self.addressed}"
        if self.sender_relation is not None:
            self.validated()
            encoded += f"/relation={self.sender_relation}"
        if self.passive:
            self.validated()
            encoded += "/passive=1"
        if self.edit_of is not None:
            self.validated()
            encoded += f"/edit_of={self.edit_of}:{self.revision}"
        if self.external_channel:
            self.validated()
            if self.sender_tenant_id is not None:
                encoded += f"/external=t.{self.sender_tenant_id}"
            else:
                encoded += "/external=1"
        return encoded


#: The most ``/``-separated parts a conversation feed ref may carry. The
#: longest shape the grammar can produce is the 4 fixed locator parts, the
#: optional positional sender kind, and the six known tags
#: (``legacy_alias``, ``thread_root``, ``addressed``, ``relation``,
#: ``passive``, ``edit_of``) — 4 + 1 + 6 = 11. ``encode`` emits at most 10,
#: because its own rules refuse the alias-plus-routing/passive/edit
#: combinations the grammar states separately. Deliberately NOT raised with
#: ``passive`` or ``edit_of``: released readers cap at 11, and every ref this
#: build writes (at most 10 parts) still fits under their cap after a
#: rollback, with one part of slack for an unknown future tag.
#: The total only needs to stop a ref from growing without limit; the
#: positional slots are bounded separately.
_MAX_CONVERSATION_REF_PARTS = 11


def parse_conversation_ref_value(value: str) -> ConversationFeedRef | None:
    """Decode a conversation feed ref value; ``None`` means malformed (skip, never guess).

    Four parts is the original locator; five adds the closed sender kind.
    Six adds a migration-only legacy_alias=<sha256> slot. Seven is the old
    name/label/kind layout: discard both name slots and derive a stable alias
    from the EXACT full old key's UTF-8 bytes. This preserves distinct pending
    states even when names were the only difference. It is a name-derived
    operational digest, NOT anonymization, authority or forensic erasure.
    Tags (``thread_root``, ``addressed``, ``relation``) may follow the
    positionals and add parts beyond seven; the encoder emits up to
    eight for a threaded reply carrying all three.
    """

    if not isinstance(value, str):
        return None
    parts = value.split("/")
    if len(parts) < 4 or len(parts) > _MAX_CONVERSATION_REF_PARTS:
        return None
    conversation_id, message_id, seq_text, mention_text = parts[:4]
    if _CANONICAL_DECIMAL.fullmatch(seq_text) is None:
        return None
    if mention_text not in ("0", "1"):
        return None
    # Tagged vs positional: a segment carrying ``=`` is a NAME=value tag and is
    # never read as a positional slot. That is what makes the shape extensible —
    # ``thread_root=`` (and anything a later release adds) rides beside the
    # existing parts instead of changing what a 6- or 7-part ref means. An
    # unknown tag is IGNORED, never rejected: a reader that predates a tag must
    # still decode the ref rather than dropping a durable queue row.
    positional: list[str] = []
    tags: dict[str, str] = {}
    seen_tag = False
    for segment in parts[4:]:
        if "=" in segment:
            name, _, tagged = segment.partition("=")
            tags[name] = tagged
            seen_tag = True
            continue
        if seen_tag:
            # A POSITIONAL after a tag is the ambiguity the old parser refused
            # (``legacy_alias=<hash>/human``): the tag would have to mean two
            # different things depending on order. Tags may follow positionals,
            # never precede one.
            return None
        positional.append(segment)

    kind: str | None = None
    if "legacy_alias" in tags:
        # A KNOWN tag with an invalid value is malformed, not "no alias": the
        # empty/mis-sized alias exists precisely to keep two rows distinct.
        if re.fullmatch(r"[0-9a-f]{64}", tags["legacy_alias"]) is None:
            return None
    legacy_alias = tags.get("legacy_alias") or None
    if len(positional) == 3:
        # The OLD seven-part layout: name, label, kind. The names are discarded
        # (they are a name cache and a privacy regression) and the alias is
        # derived from the EXACT full old key's bytes, so two pending rows that
        # differed only by display name stay distinct.
        if tags:
            return None
        kind = positional[2] or None
        original = f"{CONVERSATION_FEED_TYPE}:{CONVERSATION_FEED_KIND}={value}"
        try:
            legacy_alias = hashlib.sha256(original.encode("utf-8")).hexdigest()
        except UnicodeEncodeError:
            return None
    elif len(positional) == 1:
        kind = positional[0] or None
    elif len(positional) > 1:
        return None

    if "thread_root" in tags:
        # A KNOWN tag with an EMPTY value is a refusal, like an empty
        # ``legacy_alias=``: "present but blank" is a malformed writer, not a
        # ref that happens to have no thread root.
        if not tags["thread_root"]:
            return None
        # And a thread root only exists on a ref that states its sender kind.
        # ``validated()`` cannot express this — kind is optional on every other
        # shape — so the grammar states it here: 4-form + ``/thread_root=``
        # would otherwise parse and round-trip while meaning "reply from
        # nobody", which no writer produces.
        if len(positional) != 1:
            return None
    if "thread_root" in tags and "legacy_alias" in tags:
        # REFUSED ON PURPOSE. A reply is written by the threads path, which
        # never mints migration aliases; a ref carrying both is a combination
        # no released writer can produce. Accepting it would quietly widen the
        # grammar to every tag combination, and a widened grammar is how a
        # reader starts honouring shapes nobody ever meant to persist.
        return None
    thread_root_id = tags.get("thread_root") or None
    # Routing tags: a KNOWN tag must carry a known value (``validated`` refuses
    # anything else, so a damaged row reads as malformed, never as "ambient").
    if "addressed" in tags and tags["addressed"] not in FEED_ADDRESSED_VALUES:
        return None
    if "relation" in tags and tags["relation"] not in FEED_RELATION_VALUES:
        return None
    # ``passive`` has ONE spelling (``encode`` writes ``1``); anything else under the
    # known name is a damaged row and reads as malformed, never as "wake" or "quiet".
    if "passive" in tags and tags["passive"] != "1":
        return None
    edit_of: str | None = None
    revision: int | None = None
    if "edit_of" in tags:
        # ONE spelling, ``<bcmsg_X>:<N>`` with N canonical decimal. A known tag
        # with a malformed value is a damaged row and reads as malformed, never as
        # a plain arrival: dropping the tag would lose the "this is an edit" fact.
        original, sep, revision_text = tags["edit_of"].partition(":")
        if not sep or _CANONICAL_DECIMAL.fullmatch(revision_text) is None:
            return None
        edit_of, revision = original, int(revision_text)
    #: Team Bridge Crossing external-channel provenance (RFC §3.1/§5.3). Carried
    #: as ONE tagged slot (``/external=1`` or ``/external=t.<sender_tenant_id>``)
    #: so single-tenant refs stay byte-identical and external refs stay within
    #: :data:`_MAX_CONVERSATION_REF_PARTS` (11) for rollback compatibility.
    #: Only the opaque tenant id is persisted — never a display org name.
    external_channel = False
    sender_tenant_id: str | None = None
    if "external" in tags:
        ext_val = tags["external"]
        if ext_val == "1":
            external_channel = True
        elif ext_val.startswith("t.") and _CROSSING_TENANT_ID_RE.fullmatch(ext_val[2:]):
            external_channel = True
            sender_tenant_id = ext_val[2:]
        else:
            return None
    try:
        return ConversationFeedRef(
            conversation_id=conversation_id,
            message_id=message_id,
            conversation_seq=int(seq_text),
            mention=mention_text == "1",
            sender_kind=kind,
            legacy_alias=legacy_alias,
            thread_root_id=thread_root_id,
            addressed=tags.get("addressed") or None,
            sender_relation=tags.get("relation") or None,
            passive="passive" in tags,
            edit_of=edit_of,
            revision=revision,
            external_channel=external_channel,
            sender_tenant_id=sender_tenant_id,
        ).validated()
    except TeamBridgeTypeError:
        return None


def is_conversation_message_id(value: str) -> bool:
    """Whether ``value`` is a BARE conversation-message id (``bcmsg_…``).

    The connector's hold retry needs this distinction: a bare ``bcmsg_`` id
    cannot name its conversation, so it must never be re-driven through the
    pair spine (which would ask the hub for a pair message that does not
    exist). Shares the ONE id grammar the ref validator uses.
    """

    return isinstance(value, str) and _CONVERSATION_MESSAGE_ID.fullmatch(value) is not None


def format_bridge_cite(
    conversation_id: str,
    message_id: str | None = None,
    *,
    thread_root_id: str | None = None,
) -> str | None:
    """Build a canonical closed-grammar ``bridge://`` citation URI, or ``None``.

    Validates every supplied identifier against the exact conversation and
    message ID patterns shared across core and UI so malformed, partial, or
    untrusted text can never leak into a model-facing ``cite:`` line.
    """

    if (
        not isinstance(conversation_id, str)
        or _CONVERSATION_ID_RE.fullmatch(conversation_id) is None
    ):
        return None
    if message_id is not None and not is_conversation_message_id(message_id):
        return None
    if thread_root_id is not None and not is_conversation_message_id(thread_root_id):
        return None
    if message_id is None:
        if thread_root_id is not None:
            return f"bridge://{conversation_id}/{thread_root_id}"
        return f"bridge://{conversation_id}"
    if thread_root_id is not None and thread_root_id != message_id:
        return f"bridge://{conversation_id}/{thread_root_id}/{message_id}"
    return f"bridge://{conversation_id}/{message_id}"


@dataclass(frozen=True)
class MessageRef:
    """The metadata mirror row for ONE inbox item — never its content.

    Mirrors exactly the handoff's ``deliveries`` fact list: ids, hashes,
    observed state, request bookkeeping. The projection below is the ONLY
    constructor from wire data, and it whitelists: a body, sender display
    block, ``events`` object or arbitrary sidecar on the server item is
    dropped rather than stored.
    """

    message_id: str
    thread_id: str
    tenant_id: str
    message_type: str | None
    body_hash: str | None
    seq: int | None
    origin: str | None
    delivery_state: str
    state_at: str | None
    sender_account_id: str | None
    sender_endpoint_id: str | None
    recipient_account_id: str | None
    recipient_endpoint_id: str | None
    request_state: str | None = None
    request_expires_at: str | None = None
    request_ref: str | None = None

    def validated(self) -> "MessageRef":
        if self.delivery_state not in DELIVERY_STATES:
            raise TeamBridgeTypeError(
                f"delivery state {self.delivery_state!r} not in {DELIVERY_STATES}"
            )
        if self.body_hash is not None and not _SHA256_HEX.match(self.body_hash):
            raise TeamBridgeTypeError("body_hash must be a lowercase sha256 hex when present")
        return self


@dataclass(frozen=True)
class InboxPage:
    """One typed inbox page: projections + the server's next-page cursor."""

    items: tuple[MessageRef, ...] = field(default_factory=tuple)
    next_cursor: InboxCursor | None = None
    counts: Mapping[str, int] | None = None


def _project_item(item: Mapping[str, Any]) -> MessageRef:
    """Whitelist ONE server item (``{message, delivery, thread, sender}``).

    §6.2's inbox response nests these; the single-message read shares the
    shape. Required: message id + thread id + tenant id + delivery state.
    Everything else is optional metadata, and anything NOT named below —
    including ``message.body`` — is deliberately never read.
    """

    message = _require_mapping(item.get("message"), "item.message")
    raw_delivery = item.get("delivery")
    if raw_delivery is None:
        # A sender reading their own message gets delivery:null (bridge_read.go
        # BridgeMessageItem). That is NOT a recipient view and carries no
        # delivery state, so H2 refuses it rather than filing a phantom row.
        raise TeamBridgeTypeError("item.delivery is null: not a recipient view")
    delivery = _require_mapping(raw_delivery, "item.delivery")
    raw_thread = item.get("thread")
    thread: Mapping[str, Any] = raw_thread if isinstance(raw_thread, Mapping) else {}
    message_id = _require_id(message.get("id") or message.get("_id"), "item.message.id")
    # The frozen server DTO has NO tenant_id on the message: the tenant rides
    # the thread block (bridge_read.go: BridgeThreadDetail.TenantID), so the
    # verified thread value is the normalization source — never an invented
    # field on the message.
    thread_id = _require_id(
        message.get("thread_id") or message.get("threadId") or thread.get("id"),
        "thread_id",
    )
    tenant_id = _require_id(
        message.get("tenant_id") or message.get("tenantId") or thread.get("tenant_id"),
        "tenant_id",
    )
    state = delivery.get("state")
    if not isinstance(state, str) or state not in DELIVERY_STATES:
        raise TeamBridgeTypeError(f"item.delivery.state {state!r} not in {DELIVERY_STATES}")
    raw_sender = item.get("sender")
    sender: Mapping[str, Any] = raw_sender if isinstance(raw_sender, Mapping) else {}
    raw_recipient = message.get("recipient")
    recipient: Mapping[str, Any] = (
        _require_mapping(raw_recipient, "message.recipient")
        if isinstance(raw_recipient, Mapping)
        else {}
    )
    raw_request = message.get("request")
    request: Mapping[str, Any] = raw_request if isinstance(raw_request, Mapping) else {}
    seq = message.get("seq")
    body_hash = message.get("body_hash") if isinstance(message.get("body_hash"), str) else None
    origin = message.get("origin") if isinstance(message.get("origin"), str) else None
    message_type = message.get("type") if isinstance(message.get("type"), str) else None
    if isinstance(seq, bool) or not isinstance(seq, int):
        seq = None
    return MessageRef(
        message_id=message_id,
        thread_id=thread_id,
        tenant_id=tenant_id,
        message_type=message_type,
        body_hash=body_hash,
        seq=seq,
        origin=origin,
        delivery_state=state,
        state_at=_optional_id(delivery.get("state_at") or delivery.get("stateAt")),
        sender_account_id=_optional_id(sender.get("account_id") or sender.get("accountId")),
        sender_endpoint_id=_optional_id(sender.get("endpoint_id") or sender.get("endpointId")),
        recipient_account_id=_optional_id(
            recipient.get("account_id") or recipient.get("accountId")
        ),
        recipient_endpoint_id=_optional_id(
            recipient.get("endpoint_id") or recipient.get("endpointId")
        ),
        request_state=(request.get("state") if isinstance(request.get("state"), str) else None),
        request_expires_at=(
            request.get("expires_at") if isinstance(request.get("expires_at"), str) else None
        ),
        request_ref=(
            request.get("request_ref") if isinstance(request.get("request_ref"), str) else None
        ),
    ).validated()


def project_inbox_page(result: Mapping[str, Any]) -> InboxPage:
    """The §6.2 inbox result → typed page. Refuses a non-list ``items``.

    A malformed page is a REFUSAL, not a partial adoption: half a page merged
    under a checkpoint that claims it is complete is exactly the bug the
    checkpoint exists to prevent.
    """

    result = _require_mapping(result, "inbox result")
    items = result.get("items")
    if not isinstance(items, list):
        raise TeamBridgeTypeError("inbox result.items must be a list")
    if not all(isinstance(entry, Mapping) for entry in items):
        # One malformed entry refuses the WHOLE page: adopting the valid
        # subset while recording a checkpoint either loses backlog (claimed
        # complete) or poisons the cursor. Nothing is persisted before this
        # projection returns, so refusal means zero rows and zero checkpoint
        # movement (H2-Q3).
        raise TeamBridgeTypeError("inbox result.items entries must all be mappings")
    raw_cursor = result.get("next_cursor")
    if raw_cursor is None:
        cursor = None
    elif isinstance(raw_cursor, str) and raw_cursor:
        cursor = inbox_cursor(raw_cursor)
    else:
        # A present-but-invalid cursor must refuse: silently reading it as
        # "terminal" is exactly the backlog-loss bug (H2-Q3).
        raise TeamBridgeTypeError("inbox result.next_cursor must be null or an opaque string")
    counts = result.get("counts")
    clean_counts: dict[str, int] | None = None
    if isinstance(counts, Mapping):
        clean_counts = {
            str(key): value
            for key, value in counts.items()
            if isinstance(value, int) and not isinstance(value, bool)
        }
    return InboxPage(
        items=tuple(_project_item(item) for item in items),
        next_cursor=cursor,
        counts=clean_counts,
    )


def project_message_ref(result: Mapping[str, Any]) -> MessageRef:
    """The single-message read: the same nested shape as ONE inbox item."""

    return _project_item(_require_mapping(result, "message result"))


def project_events_batch(result: Mapping[str, Any]) -> tuple[FeedSeq, tuple[str, ...], bool]:
    """The §6.7 events answer → (cursor, refs, resync flag). Strict, refs-only.

    The frozen DTO answers `cursor` as a canonical decimal STRING and
    `events` as `{type, ids{message_id?,request_id?,thread_id?}, at}`
    objects that "carry refs only — never message text" (bridge.go). This
    projection keeps that promise client-side: each event becomes ONE
    canonical ref string built ONLY from whitelisted scalar ids, the type is
    checked against the closed set, and every other key (a future server
    addition, or a garbled payload) is never read, stringified or persisted.
    An empty event list is the resync signal.
    """

    result = _require_mapping(result, "events result")
    events = result.get("events")
    if not isinstance(events, list):
        raise TeamBridgeTypeError("events result.events must be a list")
    refs: list[str] = []
    for index, raw in enumerate(events):
        if not isinstance(raw, Mapping):
            raise TeamBridgeTypeError(f"events[{index}] must be a mapping")
        event_type = raw.get("type")
        if not isinstance(event_type, str) or event_type not in _EVENT_TYPES:
            raise TeamBridgeTypeError(
                f"events[{index}].type {event_type!r} is not in the closed set"
            )
        ids = raw.get("ids")
        if not isinstance(ids, Mapping):
            raise TeamBridgeTypeError(f"events[{index}].ids must be a mapping")
        if event_type in CROSSING_REFRESH_EVENT_TYPES:
            # Crossing refresh hints (``crossing_request_changed``,
            # ``crossing_approval_changed``) carry metadata ids such as
            # ``approval_id``/``request_id`` alongside ``conversation_id``.
            # Handle them BEFORE the conversation delivery branch so they NEVER
            # enter the message-delivery or wake path.
            preferred = (
                ("approval_id", "conversation_id", "request_id")
                if event_type == "crossing_approval_changed"
                else ("request_id", "conversation_id", "approval_id")
            )
            subject_kind = None
            subject = None
            for kind in preferred:
                value = ids.get(kind)
                if value is None or value == "":
                    continue
                if not isinstance(value, str):
                    raise TeamBridgeTypeError(f"events[{index}].ids.{kind} must be a string")
                if subject is None:
                    subject_kind, subject = kind, value
            if subject is None:
                raise TeamBridgeTypeError(
                    f"events[{index}].ids carries no subject ref for {event_type}"
                )
            at = raw.get("at")
            if not isinstance(at, str) or not at:
                raise TeamBridgeTypeError(f"events[{index}].at must be a non-empty string")
            refs.append(f"{event_type}:{subject_kind}={subject}")
            continue
        if event_type == MESSAGE_EDITED_TYPE and "conversation_id" not in ids:
            # Edits exist only on conversation messages; never a pair-lane subject.
            raise TeamBridgeTypeError(f"events[{index}] message_edited carries no conversation_id")
        if "conversation_id" in ids:
            # THE CONVERSATION SUBJECT (design D6). It is a distinct lane, not
            # a pair message with extra keys: route it as its own ref so the
            # connector can never hand it to the pair inbox reader. An empty
            # value is malformed, never a fallback to the pair lane.
            if event_type not in (CONVERSATION_FEED_TYPE, MESSAGE_EDITED_TYPE):
                raise TeamBridgeTypeError(
                    f"events[{index}] carries conversation_id on {event_type!r}"
                )
            conversation_id = ids.get("conversation_id")
            message_id = ids.get("message_id")
            if not isinstance(conversation_id, str) or not isinstance(message_id, str):
                raise TeamBridgeTypeError(f"events[{index}].ids conversation refs must be strings")
            raw_seq = ids.get("conversation_seq")
            if isinstance(raw_seq, bool) or not isinstance(raw_seq, (int, str)):
                raise TeamBridgeTypeError(
                    f"events[{index}].ids.conversation_seq must be an integer"
                )
            seq_text = str(raw_seq)
            if _CANONICAL_DECIMAL.fullmatch(seq_text) is None:
                raise TeamBridgeTypeError(
                    f"events[{index}].ids.conversation_seq must be canonical decimal"
                )
            mention = ids.get("mention", False)
            if not isinstance(mention, bool):
                raise TeamBridgeTypeError(f"events[{index}].ids.mention must be a boolean")
            # The server omits ``mention`` when false (Go's ``omitempty`` on a
            # bool), so an absent bit is a NON-mention delivery, not a
            # malformed one.
            # Wire labels are deliberately not read: feed/hold refs survive
            # restart and must not become a persistent name cache. Only the
            # closed provenance enum may accompany the locator.
            kind = ids.get("sender_kind")
            if kind is not None and kind not in MEMBER_KINDS:
                # An app (``integration``) or a newer hub's kind: DROP the class
                # rather than refuse the batch. Refusing cost every other event on
                # the page; keeping the word would widen the persisted ref grammar
                # (``validated`` stays human/agent so a rollback still decodes).
                # A class-less ref names nobody, and the body read that follows
                # restates the sender for screening, which still runs.
                kind = None
            # Thread routing fact (``omitempty`` on the server): ``thread_root_id``
            # was already on the wire (agent-server threads) but never carried
            # into the ref, so a reply's card could not name its thread. An old
            # hub omits it and the ref is the pre-contract shape.
            thread_root_id = ids.get("thread_root_id") or ids.get("reply_to_message_id") or None
            if thread_root_id is not None and not isinstance(thread_root_id, str):
                raise TeamBridgeTypeError(f"events[{index}].ids.thread_root_id must be a string")
            if thread_root_id is not None and kind is None:
                # The ref grammar ties a thread root to a stated sender kind;
                # a hub that sends one without the other gets the pre-thread
                # card rather than an unencodable ref.
                thread_root_id = None
            # Routing facts for bridge-screen-v5 (``omitempty`` on the server). A value
            # outside the closed vocabulary — a newer hub's addition — is DROPPED, never
            # refused: the message still screens, under a derived value or v2, rather than
            # costing the whole events page. A missing relation beside a stated
            # ``addressed`` is the hub's "member" (its documented default), resolved at
            # render time so the ref records only what the hub actually said.
            addressed = ids.get("addressed")
            if not isinstance(addressed, str) or addressed not in FEED_ADDRESSED_VALUES:
                addressed = None
            relation = ids.get("sender_relation")
            if not isinstance(relation, str) or relation not in FEED_RELATION_VALUES:
                relation = None
            # Non-waking delivery (agent-server #402, ``omitempty``): honoured ONLY as the
            # literal ``true`` and never beside a mention. Anything else — absent (an older
            # hub), a wrong type, or a mention — falls back to WAKING, today's behaviour:
            # an unwanted wake costs one ``no_reply`` turn, a wrongly silenced one costs a
            # reply the agent was owed. Dropped rather than refused, like ``addressed``, so
            # one odd value never costs the whole events page.
            passive = ids.get("passive") is True and not mention
            raw_sender_tenant_id = ids.get("sender_tenant_id")
            sender_tenant_id = (
                raw_sender_tenant_id
                if isinstance(raw_sender_tenant_id, str)
                and _CROSSING_TENANT_ID_RE.fullmatch(raw_sender_tenant_id) is not None
                else None
            )
            external_channel = ids.get("external_channel") is True or sender_tenant_id is not None
            raw_sender_tenant_name = ids.get("sender_tenant_name")
            if (
                external_channel
                and isinstance(raw_sender_tenant_name, str)
                and raw_sender_tenant_name.strip()
            ):
                # Ephemeral in-memory org display name ONLY (never persisted in
                # the durable feed ref or SQLite) so the screener's
                # ``{{organization}}`` slot renders "<Sender Org> (external)".
                remember_external_tenant_name(
                    raw_sender_tenant_name,
                    sender_tenant_id=sender_tenant_id,
                    conversation_id=conversation_id,
                    message_id=message_id,
                )
            at = raw.get("at")
            if not isinstance(at, str) or not at:
                raise TeamBridgeTypeError(f"events[{index}].at must be a non-empty string")
            edit_of: str | None = None
            revision: int | None = None
            if event_type == MESSAGE_EDITED_TYPE:
                # The REVISION is the local subject (client design §4): its own
                # ``bcmsg_`` id keys every receipt/hold/release row, so the
                # original's write-once evidence is never reused or rewritten.
                # ``conversation_seq`` is the original's (the edit takes only a
                # cursor position) and the routing facts above are the original
                # delivery's, copied by the hub, never recomputed from new text.
                revision_id = ids.get("revision_id")
                if (
                    not isinstance(revision_id, str)
                    or _CONVERSATION_MESSAGE_ID.fullmatch(revision_id) is None
                ):
                    raise TeamBridgeTypeError(
                        f"events[{index}].ids.revision_id must be a bcmsg_ id"
                    )
                raw_revision = ids.get("revision")
                if (
                    isinstance(raw_revision, bool)
                    or not isinstance(raw_revision, (int, str))
                    or _CANONICAL_DECIMAL.fullmatch(str(raw_revision)) is None
                    or int(raw_revision) < 2
                ):
                    raise TeamBridgeTypeError(
                        f"events[{index}].ids.revision must be an integer >= 2"
                    )
                if kind != "human":
                    # Agents never edit (operator rule; hub §3). An edit naming a
                    # non-person is DROPPED rather than refusing the page: the
                    # original stays exactly as delivered, which is the invariant.
                    continue
                edit_of, revision = message_id, int(raw_revision)
                message_id = revision_id
            refs.append(
                ConversationFeedRef(
                    conversation_id=conversation_id,
                    message_id=message_id,
                    conversation_seq=int(seq_text),
                    mention=mention,
                    sender_kind=kind,
                    thread_root_id=thread_root_id,
                    addressed=addressed,
                    sender_relation=relation,
                    passive=passive,
                    edit_of=edit_of,
                    revision=revision,
                    external_channel=external_channel,
                    sender_tenant_id=sender_tenant_id,
                )
                .validated()
                .encode()
            )
            continue
        subject_kind: str | None = None
        subject: str | None = None
        for kind in _EVENT_ID_KINDS:
            value = ids.get(kind)
            if value is None or value == "":
                continue
            if not isinstance(value, str):
                raise TeamBridgeTypeError(f"events[{index}].ids.{kind} must be a string")
            if subject is None:
                subject_kind, subject = kind, value
        if subject is None:
            raise TeamBridgeTypeError(f"events[{index}].ids carries no subject ref")
        at = raw.get("at")
        if not isinstance(at, str) or not at:
            raise TeamBridgeTypeError(f"events[{index}].at must be a non-empty string")
        refs.append(f"{event_type}:{subject_kind}={subject}")
    raw_cursor = result.get("cursor")
    if raw_cursor is None:
        raise TeamBridgeTypeError("events result.cursor is required on a 200 answer")
    cursor = feed_seq(raw_cursor)
    # Resync is the hub's EMPTY page, not an empty projection: a page whose only
    # event was a dropped non-human edit is an ordinary advance, never a resync.
    return cursor, tuple(refs), not events


class ReplyWindowParams(TypedDict, total=False):
    """Per-key types survive keyword expansion into both client signatures.

    A homogeneous int|str dictionary loses which value belongs to which keyword:
    validation at runtime does not narrow **kwargs for a static caller. Optional
    keys also preserve omitted legacy hints instead of manufacturing defaults.
    """

    limit: int
    after_seq: int
    before_seq: int
    order: Literal["asc", "desc"]


def reply_window_params(
    *,
    limit: int | str | None = None,
    after_seq: int | str | None = None,
    before_seq: int | str | None = None,
    order: str | None = None,
) -> ReplyWindowParams:
    """The shared member/owner thread query contract, without synthetic defaults.

    Legacy after is inclusive/ascending; backward before is exclusive/descending.
    Never manufacture after=0 for a newest request: the hub rejects mixed modes.
    Keeping raw parsing here makes the two HTTP routes and direct client agree.
    """
    result: ReplyWindowParams = {}
    for name, raw, minimum, maximum in (
        ("limit", limit, 1, 100),
        ("after_seq", after_seq, 0, (1 << 63) - 1),
        ("before_seq", before_seq, 1, (1 << 63) - 1),
    ):
        if raw is None:
            continue
        if isinstance(raw, bool) or not (
            isinstance(raw, int) or isinstance(raw, str) and re.fullmatch(r"[0-9]+", raw)
        ):
            raise ValueError("invalid thread paging query")
        value = int(raw)
        if value < minimum or maximum is not None and value > maximum:
            raise ValueError("invalid thread paging query")
        if name == "limit":
            result["limit"] = value
        elif name == "after_seq":
            result["after_seq"] = value
        else:
            result["before_seq"] = value
    if order == "asc":
        result["order"] = "asc"
    elif order == "desc":
        result["order"] = "desc"
    elif order is not None:
        raise ValueError("invalid thread paging query")
    if (
        (after_seq is not None and before_seq is not None)
        or (before_seq is not None and order == "asc")
        or (after_seq is not None and order == "desc")
    ):
        raise ValueError("conflicting thread paging modes")
    return result


# ---------------------------------------------------------------------------
# Team Bridge Crossing wire models, helpers, and ephemeral org-name cache
# ---------------------------------------------------------------------------

_EXTERNAL_ORG_SUFFIX = " (external)"
_EXTERNAL_ORG_FALLBACK = "External organization"
_EXTERNAL_ORG_MAX_CHARS = 200
_DISALLOWED_UNICODE_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})
_PROMPT_DELIM_RE = re.compile(r"[{}[\]<>`]")

_EXTERNAL_TENANT_NAME_LOCK = threading.Lock()
_EXTERNAL_TENANT_NAMES_BY_MSG: OrderedDict[tuple[str, str], str] = OrderedDict()
_EXTERNAL_TENANT_NAMES_BY_TENANT: OrderedDict[str, str] = OrderedDict()
_EXTERNAL_TENANT_CACHE_MAX = 512


def _sanitize_external_org_text(raw: str) -> str:
    """Strip Unicode controls/bidi/tags/surrogates and template/markup delimiters."""

    try:
        raw.encode("utf-8")
    except UnicodeEncodeError:
        return ""
    stripped = "".join(
        " " if unicodedata.category(ch) in _DISALLOWED_UNICODE_CATEGORIES else ch for ch in raw
    )
    stripped = _PROMPT_DELIM_RE.sub(" ", stripped)
    return " ".join(stripped.split())


def format_external_organization(sender_org: str | None) -> str:
    """Sanitize an external sender organization name for ``{{organization}}``.

    Strips all Unicode Cc/Cf/Cs/Zl/Zp controls (including bidi overrides,
    zero-width chars, C1 controls, and tag chars), fails closed on lone
    surrogates, strips template/markup delimiters, collapses whitespace, avoids
    repeated ``(external)`` suffixing, bounds length to 200 chars, and always
    ends with ``" (external)"`` so existing screening templates identify
    cross-tenant senders without bumping ``ScreeningVersion``.
    """

    cleaned = ""
    if isinstance(sender_org, str):
        cleaned = _sanitize_external_org_text(sender_org)
        while cleaned.lower().endswith("(external)"):
            cleaned = cleaned[: -len("(external)")].strip()
    if not cleaned:
        cleaned = _EXTERNAL_ORG_FALLBACK
    max_prefix = _EXTERNAL_ORG_MAX_CHARS - len(_EXTERNAL_ORG_SUFFIX)
    if len(cleaned) > max_prefix:
        cleaned = cleaned[:max_prefix].rstrip()
    return f"{cleaned}{_EXTERNAL_ORG_SUFFIX}"


def remember_external_tenant_name(
    tenant_name: str,
    *,
    sender_tenant_id: str | None = None,
    conversation_id: str | None = None,
    message_id: str | None = None,
) -> None:
    """Record an ephemeral external organization name in memory (never on disk)."""

    if not isinstance(tenant_name, str) or not tenant_name.strip():
        return
    cleaned = _sanitize_external_org_text(tenant_name)[:_EXTERNAL_ORG_MAX_CHARS]
    if not cleaned:
        return
    with _EXTERNAL_TENANT_NAME_LOCK:
        if conversation_id and message_id:
            key = (conversation_id, message_id)
            _EXTERNAL_TENANT_NAMES_BY_MSG[key] = cleaned
            _EXTERNAL_TENANT_NAMES_BY_MSG.move_to_end(key)
            while len(_EXTERNAL_TENANT_NAMES_BY_MSG) > _EXTERNAL_TENANT_CACHE_MAX:
                _EXTERNAL_TENANT_NAMES_BY_MSG.popitem(last=False)
        if sender_tenant_id:
            _EXTERNAL_TENANT_NAMES_BY_TENANT[sender_tenant_id] = cleaned
            _EXTERNAL_TENANT_NAMES_BY_TENANT.move_to_end(sender_tenant_id)
            while len(_EXTERNAL_TENANT_NAMES_BY_TENANT) > _EXTERNAL_TENANT_CACHE_MAX:
                _EXTERNAL_TENANT_NAMES_BY_TENANT.popitem(last=False)


def lookup_external_tenant_name(
    *,
    sender_tenant_id: str | None = None,
    conversation_id: str | None = None,
    message_id: str | None = None,
) -> str | None:
    """Look up an ephemeral external organization name captured from a feed event."""

    with _EXTERNAL_TENANT_NAME_LOCK:
        if conversation_id and message_id:
            found = _EXTERNAL_TENANT_NAMES_BY_MSG.get((conversation_id, message_id))
            if found:
                return found
        if sender_tenant_id:
            return _EXTERNAL_TENANT_NAMES_BY_TENANT.get(sender_tenant_id)
    return None


@dataclass(frozen=True)
class ConnectedTenantView:
    """One organization connected to an external Crossing shared channel (PR #745)."""

    tenant_id: str
    tenant_name: str
    role: str
    status: str
    is_self: bool = False


@dataclass(frozen=True)
class ConversationCrossingFields:
    """Additive Crossing fields on ``BridgeConversationView`` (backwards-compatible)."""

    external: bool = False
    tenant_access_state: str = ""
    tenant_can_post: bool | None = None
    agent_outbound_policy: str = ""
    agent_inbound_policy: str = ""
    connected_tenants: tuple[ConnectedTenantView, ...] = ()


@dataclass(frozen=True)
class ParticipantCrossingFields:
    """Additive Crossing/avatar fields on participant & message sender views."""

    tenant_id: str = ""
    tenant_name: str = ""
    avatar_url: str = ""
    endpoint_id: str = ""
    agent_name: str = ""


@dataclass(frozen=True)
class UnreadSummaryCrossingFields:
    """Additive Crossing pending counts on ``GET /messaging/unread`` responses."""

    pending_crossing_requests: int = 0
    pending_crossing_outbound_approvals: int = 0
    pending_crossing_inbound_approvals: int = 0

    @property
    def total_pending(self) -> int:
        return (
            self.pending_crossing_requests
            + self.pending_crossing_outbound_approvals
            + self.pending_crossing_inbound_approvals
        )


@dataclass(frozen=True)
class OutboundApprovalPending:
    """Parsed HTTP 202 Accepted staging response on external agent sends."""

    approval_id: str
    expires_at: str
    status: Literal["pending_approval"] = "pending_approval"

    def to_dict(self) -> dict[str, str]:
        return {
            "status": self.status,
            "approval_id": self.approval_id,
            "expires_at": self.expires_at,
        }


class BridgeCrossingSummaryView(TypedDict):
    pending_incoming_count: int
    pending_outbound_approvals: int
    pending_inbound_approvals: int


class BridgeCrossingCandidateTenantView(TypedDict, total=False):
    tenant_id: str
    tenant_name: str
    role: str
    entitled: bool
    entitlement_source: str
    trial_eligible: bool
    trial_reason: str
    trial_days: int


class BridgeCrossingRequestView(TypedDict, total=False):
    id: str
    direction: str
    mode: str
    source_tenant_id: str
    source_tenant_name: str
    source_account_id: str
    initiator_label: str
    conversation_id: str
    proposed_channel_name: str
    note: str
    target_email: str
    target_tenant_id: str
    result_conversation_id: str
    status: str
    existing_external_orgs: list[str]
    last_sent_at: str
    resend_count: int
    created_at: str
    updated_at: str
    expires_at: str
    decided_at: str | None
    review_role: str
    escalated_tenant_id: str
    escalated_tenant_name: str
    escalated_for_recipient_label: str
    escalated_for_recipient_email: str
    escalated_orgs: list[dict[str, Any]]


class BridgeCrossingRequestsView(TypedDict, total=False):
    requests: list[BridgeCrossingRequestView]
    candidate_tenants: list[BridgeCrossingCandidateTenantView]


class BridgeCrossingChannelView(TypedDict, total=False):
    id: str
    tenant_id: str
    local_name: str
    topic: str
    status: str
    tenant_access_state: str
    tenant_can_post: bool
    role: str
    agent_outbound_policy: str
    agent_inbound_policy: str
    connected_tenants: list[dict[str, Any]]
    own_members: list[dict[str, Any]]
    external_members: list[dict[str, Any]]
    created_at: str
    last_message_at: str


class BridgeCrossingChannelsView(TypedDict):
    channels: list[BridgeCrossingChannelView]


class BridgeCrossingDisconnectView(TypedDict, total=False):
    conversation_id: str
    disconnected_tenant_id: str
    promoted_host_tenant_id: str


class BridgeOutboundApprovalView(TypedDict, total=False):
    id: str
    tenant_id: str
    conversation_id: str
    channel_name: str
    owner_account_id: str
    sender_kind: str
    actor_endpoint_id: str
    agent_name: str
    via_mcp_client: str
    via_mcp_client_kind: str
    body: str
    body_hash: str
    thread_root_id: str
    mentions: list[dict[str, Any]]
    attachment_ids: list[str]
    file_ids: list[str]
    status: str
    committed_message_id: str
    created_at: str
    expires_at: str
    decided_at: str | None


class BridgeOutboundApprovalsView(TypedDict):
    approvals: list[BridgeOutboundApprovalView]


class BridgeInboundApprovalView(TypedDict, total=False):
    id: str
    tenant_id: str
    conversation_id: str
    channel_name: str
    message_id: str
    seq: int
    owner_account_id: str
    endpoint_ids: list[str]
    sender: dict[str, Any]
    body_preview: str
    body: str
    status: str
    created_at: str
    expires_at: str
    decided_at: str | None


class BridgeInboundApprovalsView(TypedDict):
    approvals: list[BridgeInboundApprovalView]


def _non_neg_int(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return 0


def crossing_enabled_from_status(payload: Any) -> bool:
    """Whether a hub ``GET /messaging/status`` payload enables Team Bridge Crossing."""

    return isinstance(payload, Mapping) and payload.get("crossing_enabled") is True


def crossing_unread_counts(payload: Any) -> UnreadSummaryCrossingFields:
    """Extract additive Crossing pending counts from ``GET /messaging/unread``."""

    if not isinstance(payload, Mapping):
        return UnreadSummaryCrossingFields()
    return UnreadSummaryCrossingFields(
        pending_crossing_requests=_non_neg_int(payload.get("pending_crossing_requests")),
        pending_crossing_outbound_approvals=_non_neg_int(
            payload.get("pending_crossing_outbound_approvals")
        ),
        pending_crossing_inbound_approvals=_non_neg_int(
            payload.get("pending_crossing_inbound_approvals")
        ),
    )


def parse_conversation_crossing(raw: Any) -> ConversationCrossingFields:
    """Parse additive Crossing metadata on a conversation view (backwards-compatible)."""

    if not isinstance(raw, Mapping):
        return ConversationCrossingFields()
    external = raw.get("external") is True
    tenant_access_state = (
        raw["tenant_access_state"] if isinstance(raw.get("tenant_access_state"), str) else ""
    )
    raw_can_post = raw.get("tenant_can_post")
    tenant_can_post = raw_can_post if isinstance(raw_can_post, bool) else None
    outbound = (
        raw["agent_outbound_policy"]
        if isinstance(raw.get("agent_outbound_policy"), str)
        and raw["agent_outbound_policy"] in CROSSING_OUTBOUND_POLICIES
        else ""
    )
    inbound = (
        raw["agent_inbound_policy"]
        if isinstance(raw.get("agent_inbound_policy"), str)
        and raw["agent_inbound_policy"] in CROSSING_INBOUND_POLICIES
        else ""
    )
    tenants: list[ConnectedTenantView] = []
    raw_tenants = raw.get("connected_tenants")
    if isinstance(raw_tenants, list):
        for entry in raw_tenants:
            if not isinstance(entry, Mapping):
                continue
            tid = entry.get("tenant_id")
            if not isinstance(tid, str) or not tid:
                continue
            tenants.append(
                ConnectedTenantView(
                    tenant_id=tid,
                    tenant_name=str(entry.get("tenant_name") or ""),
                    role=str(entry.get("role") or ""),
                    status=str(entry.get("status") or ""),
                    is_self=entry.get("is_self") is True,
                )
            )
    return ConversationCrossingFields(
        external=external,
        tenant_access_state=tenant_access_state,
        tenant_can_post=tenant_can_post,
        agent_outbound_policy=outbound,
        agent_inbound_policy=inbound,
        connected_tenants=tuple(tenants),
    )


def parse_participant_crossing(raw: Any) -> ParticipantCrossingFields:
    """Parse additive Crossing/avatar fields on a participant or message sender view."""

    if not isinstance(raw, Mapping):
        return ParticipantCrossingFields()
    return ParticipantCrossingFields(
        tenant_id=raw["tenant_id"] if isinstance(raw.get("tenant_id"), str) else "",
        tenant_name=raw["tenant_name"] if isinstance(raw.get("tenant_name"), str) else "",
        avatar_url=raw["avatar_url"] if isinstance(raw.get("avatar_url"), str) else "",
        endpoint_id=raw["endpoint_id"] if isinstance(raw.get("endpoint_id"), str) else "",
        agent_name=raw["agent_name"] if isinstance(raw.get("agent_name"), str) else "",
    )


def parse_outbound_approval_pending(result: Any) -> OutboundApprovalPending | None:
    """Parse a 202 Accepted outbound staging payload, or ``None`` if not one."""

    if not isinstance(result, Mapping):
        return None
    if result.get("status") != "pending_approval":
        return None
    approval_id = result.get("approval_id")
    if not isinstance(approval_id, str) or not approval_id.strip():
        return None
    expires_at = result.get("expires_at")
    return OutboundApprovalPending(
        approval_id=approval_id.strip(),
        expires_at=expires_at if isinstance(expires_at, str) else "",
    )


def is_outbound_approval_pending(result: Any) -> bool:
    """Whether ``result`` is a 202 Accepted outbound approval staging response."""

    return parse_outbound_approval_pending(result) is not None


_AVATAR_VERSION_RE = re.compile(r"^[0-9a-f]{16}$")
_AVATAR_ENDPOINT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def parse_avatar_version(
    avatar_url: str | None,
    *,
    kind: Literal["account", "endpoint"] | None = None,
    target_id: str | None = None,
) -> str | None:
    """Extract the validated 16-hex ``v`` parameter from a relative hub avatar URL.

    Accepts strictly ``/v1/accounts/<account_id>/avatar?v=<16-hex>`` and
    ``/v1/messaging/endpoints/<endpoint_id>/avatar?v=<16-hex>`` with no extra
    query parameters, no fragment, and no path traversal segments.
    """

    if not isinstance(avatar_url, str) or not avatar_url.startswith("/"):
        return None
    parts = urlsplit(avatar_url)
    if parts.scheme or parts.netloc or parts.fragment:
        return None
    path = parts.path
    extracted_kind: Literal["account", "endpoint"] | None = None
    extracted_id = ""
    if path.startswith("/v1/accounts/") and path.endswith("/avatar"):
        extracted_kind = "account"
        extracted_id = path[len("/v1/accounts/") : -len("/avatar")]
        if "/" in extracted_id or not is_account_id(extracted_id):
            return None
    elif path.startswith("/v1/messaging/endpoints/") and path.endswith("/avatar"):
        extracted_kind = "endpoint"
        extracted_id = path[len("/v1/messaging/endpoints/") : -len("/avatar")]
        if "/" in extracted_id or _AVATAR_ENDPOINT_ID_RE.fullmatch(extracted_id) is None:
            return None
    else:
        return None
    if kind is not None and extracted_kind != kind:
        return None
    if target_id is not None and extracted_id != target_id:
        return None
    if not parts.query.startswith("v="):
        return None
    version = parts.query[2:]
    if _AVATAR_VERSION_RE.fullmatch(version) is None or parts.query != f"v={version}":
        return None
    return version
