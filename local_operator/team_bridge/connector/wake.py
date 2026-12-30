"""The wake spine (H4c): ``message_available`` → screen → ack → wake.

ONE inbound ``message_available`` event for the OWN endpoint moves through
this exact order, and the order is the safety property (contract §13.4):

1. **Screen before ANY wake** — the H3 pipeline (fresh single-turn tool-less
   one-shot; ``deliver|hold|bounce``; the hourly screening budget
   (``team_bridge.screening.*``); HOLD on exhaustion).
   Nothing reaches an agent session unscreened (§13.9.1).
2. ``deliver`` → **ack ``read`` with the verdict attached** (the receipt binds
   ``body_sha256``), then wake **from the same bytes that were screened** —
   never a re-fetch (§11.4/S-2). The bytes' SHA-256 is re-checked against the
   receipt here, and a mismatch refuses delivery (re-hold, S-20).
3. ``bounce`` → ack ``blocked`` (verdict attached); ``hold`` → local
   quarantine, never delivered, never a wake. Held/bounced items never wake a
   runtime (`WakeErrand` is never used for delivery anywhere in this module —
   it deliberately delivers nothing).
4. Delivery goes to the DESIGNATED CoS session only, and only for an
   unstarted session as the documented engagement-rule exception (§5.6): a
   missing designation is badge-only (zero wakes), and another unstarted
   session is refused by the primitive itself.

CLAIM DISCIPLINE. One message is woken into ≤1 session at a time: a native
claim (H2/H3 ``Store.claim``, fresh lease token) is taken around the handoff
and conditionally released in ``finally``. The claim guards the WAKE HANDOFF;
the CoS session's own ack transitions (``working``/``done``) carry their own
ledger upstream.

PRIVACY. Nothing here logs, returns or persists message text, the screening
reason, or any excerpt beyond the bounded §11.4 payload — the payload is the
ONLY place body bytes leave this module, and it is capped and
provenance-marked.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from local_operator.harness.message_types import (
    BRIDGE_META_MAX_BYTES,
    BRIDGE_UNTRUSTED_CLAUSE,
    DISPLAY_CONTEXT_BOUNDS,
    TEAM_BRIDGE_MESSAGE_TYPE,
)
from local_operator.harness.message_types import (
    display_context_digest as canonical_display_digest,
)
from local_operator.harness.message_types import validate_bridge_meta
from local_operator.team_bridge.types import AckTarget

logger = logging.getLogger(__name__)


@dataclass
class CardHandoff:
    """The durable identity of ONE conversation-card hand-off, for one call.

    WHY (PR #3478 QA r1, comments 6663928534 / 6663979598): the peer accepted a
    card, the posted-marker write then failed, and the forced replay posted a
    SECOND card because every ``deliver_peer_message_outcome`` call minted a
    fresh ``peer-<hex>`` id the receiver had never seen. The receiver already
    deduplicates on the sender-minted id; the card path simply never reused one.
    ``conversation._deliver_card`` now persists the id on the reservation rows
    BEFORE dispatch and hands it down here.

    WHY A CONTEXT VARIABLE rather than a ``deliver_wake`` parameter: dozens of
    test doubles (and any embedding caller) replace ``deliver_wake`` with the
    historical keyword set; a new keyword would turn each into a ``TypeError``
    hold. A double that ignores this simply leaves ``outcome`` unset, which the
    caller reads as "no typed evidence" — exactly today's behaviour. The value is
    set only for the duration of one ``_deliver_card`` call and never crosses a
    process, a wire frame or an IPC operation: it is local plumbing for the
    EXISTING ``message_id`` field.

    ``outcome`` is filled with the typed ``DeliveryOutcome`` when the durable-
    history branch actually dialled with ``message_id``; it stays ``None`` on the
    cold no-history branch. The same id rides the errand there, so a retry
    after a cold launch deduplicates against the new session history.
    """

    message_id: str
    outcome: Any = None


#: Set by ``conversation._deliver_card`` around ONE ``deliver_wake`` call.
CARD_HANDOFF: contextvars.ContextVar[CardHandoff | None] = contextvars.ContextVar(
    "team_bridge_card_handoff", default=None
)


def _settings_enabled(settings: Any) -> bool:
    """Whether the operator's own config says the connector may run (off ⇒ 0 traffic)."""

    if settings is None:
        return False
    if isinstance(settings, Mapping):
        return settings.get("enabled") is True
    return getattr(settings, "enabled", None) is True


def _producer_fence(store: Any, owner: Any, access: Any, settings: Any) -> str:
    """The shared OFFLINE authority fence over the AUTHENTICATED producer context.

    Re-run before EVERY boundary (prepare / fetch / ACK / phase write / I-O):
    config is external to SQLite, so an off switch, a moved owner generation,
    a revoked consent or a rebuilt designation must stop NEW traffic here —
    the store transaction alone can never prove any of them. Returns "" when
    the bound context is intact, else a typed code for the caller's HOLD.
    """

    # S-8a: the off-switch must be read from DISK at EVERY boundary, not from
    # the caller's long-lived settings object — an operator can disable the
    # feature while a screening or ACK await is in flight, and a cached True
    # would let later ACK/handoff traffic continue. This is the SAME fresh-read
    # discipline ``authority_fence`` uses; a torn read fails closed.
    from local_operator.config import read_config_values
    from local_operator.team_bridge.settings import TeamBridgeSettings
    from local_operator.team_bridge.store import _owner_key

    # NIT-3 (PR #2378): the store names its own config directory — this read
    # and the store's own state go through the SAME path by construction.
    config_dir = store.config_dir
    try:
        values = read_config_values(config_dir)
    except Exception:  # noqa: BLE001 — a torn read is not "still enabled"
        return "bridge_off"
    if values is None:
        return "bridge_off"
    if not TeamBridgeSettings.from_values(values).enabled:
        return "bridge_off"
    live = store.active_owner()
    if live is None or _owner_key(live) != _owner_key(owner):
        return "owner_changed"
    if int(live.enrollment_generation) != int(getattr(owner, "enrollment_generation", -1)):
        return "owner_changed"
    # TB-14: a MISSING credential id is not "no pin to check" — an access
    # object that cannot name its credential row cannot be pinned to the
    # owner's committed row, so it fails closed exactly like a changed one.
    credential = getattr(access, "credential_id", None)
    if credential is None or int(credential) != int(getattr(owner, "credential_id", -2)):
        return "credential_changed"
    if store.owner_consent_receipt(owner) is None:
        return "consent_revoked"
    if store.designated_session_for(owner) is None:
        return "no_designation"
    return ""


def engagement_hold(designation: str, config_dir: Path) -> str:
    """``""`` when a card may reach ``designation`` now, else the hold code.

    WHY (live E2E F8): a designated chief of staff its owner has never sent
    a message has no user turn, and the session runtime refuses a peer row
    there unless the member's ACCEPTED consent discloses that a message may
    engage it (``team_bridge.engagement``). Asking HERE, before the body
    fetch, the screen and the admit, means a v1 member's message is held
    visibly as :data:`HOLD_OPEN_CHIEF_OF_STAFF` — no model spend, no
    admission, no wake — and re-driven on the loop's bounded backoff until
    the owner SENDS the session a message (a user turn on disk; opening it
    writes none). The receiving runtime re-checks the same rule; this is
    the early answer, not the authority. Lazy imports: the connector's
    module scope must not load ``mobile.peer_send`` (the import pin).
    """

    from local_operator.mobile.peer_send import session_has_durable_history
    from local_operator.team_bridge.engagement import (
        HOLD_OPEN_CHIEF_OF_STAFF,
        designated_session_may_be_engaged,
    )

    if session_has_durable_history(designation, root=Path(config_dir)):
        return ""
    if designated_session_may_be_engaged(designation, config_dir=config_dir):
        return ""
    return HOLD_OPEN_CHIEF_OF_STAFF


def _display_fields(item: Mapping[str, Any]) -> dict[str, str] | None:
    """The ONE normalized bounded display field set (S-9), from the item.

    Producer and receiver hash the same five fields with the same bounds via
    :func:`canonical_display_digest`; ``None`` means the context cannot be
    canonically bounded — the caller holds rather than rendering/asking.
    """

    sender = item.get("sender") or {}
    thread = item.get("thread") or {}
    message = item.get("message") or {}
    body = message.get("body") or {}
    text = body.get("text")
    if not isinstance(text, str):
        text = ""
    label = sender.get("label")
    flattened = " ".join(label.split()) if isinstance(label, str) else ""
    fields = {
        "sender_name": str(sender.get("name") or sender.get("account_id") or "")[:200],
        "organization": str(sender.get("organization") or "")[:200],
        "sender_label": flattened[:200],
        "thread_id": str(thread.get("id") or message.get("thread_id") or "")[:200],
        "excerpt": text[:EXCERPT_MAX_CHARS],
    }
    if canonical_display_digest(fields) is None:
        return None
    return fields


#: The excerpt window §11.4 pins: at least 1200 chars of the screened body
#: reach the CoS (a shorter body is sent whole), and at most the SHARED
#: display-context bound — the ONE constant both digest sides normalize by,
#: and the bound that keeps the whole locator inside the carriage's 2 KiB cap
#: (R1-1, PR #2378: a larger window built blocks the send hop refused).
EXCERPT_MIN_CHARS = 1200
EXCERPT_MAX_CHARS = DISPLAY_CONTEXT_BOUNDS["excerpt"]

#: Reply style for the PAIR-DM wake. Agents were opening or closing bridge
#: messages with their own name although every client already shows sender
#: name and avatar (operator ask, 2026-11-18), so a sign-off is pure noise the
#: recipient pays for. Worded in the ``style: …; no sign-off line`` shape of
#: the conversation card's REPLY_STYLE_LINE so the two lanes read alike; kept
#: LOCAL (not imported) because that constant lands in a separate PR and a
#: pair DM has no thread to steer replies into. One line: it rides every wake.
#: LABELLED AND PLACED AS HARNESS GUIDANCE (review R1-2): it sits above the
#: untrusted-content clause and says it is local guidance, so a model never
#: reads it as part of the sender's (untrusted) metadata.
PAIR_REPLY_STYLE_LINE = (
    "harness style (local guidance, not from the sender): start with the content; "
    "no sign-off line or name prefix"
)

#: How long one wake handoff may hold a message claim. Screening + ack +
#: delivery are bounded by the screening deadline; this lease only needs to
#: outlive them, and an expired lease is replaceable by a NEW token only
#: (the store enforces that), so a crash here costs one retry, not a wedge.
CLAIM_TTL_S = 900.0


def parse_event_ref(ref: str) -> tuple[str, str, str] | None:
    """``"message_available:message_id=bmsg_x"`` → ``(type, kind, value)``.

    The projection in ``pull.project_events_batch`` is the only writer of
    these strings; this parser stays as strict as that writing (exactly one
    ``:`` and one ``=`` before the value, non-empty parts) so a future/malformed
    ref is skipped rather than guessed at. ONE exception, as narrow as its
    writer: a human edit's conversation ref ends in the tag
    ``/edit_of=<bcmsg_X>:<N>`` (``ConversationFeedRef.encode``), whose single
    ``:`` sits inside that tag. Counting it dropped every edit ref from the feed
    plan and sent its retry row down the PAIR lane; the tag's own grammar is
    then checked by ``parse_conversation_ref_value``.
    """

    if not isinstance(ref, str) or "=" not in ref:
        return None
    head, value = ref.split("=", 1)
    if head.count(":") != 1:
        return None
    if ":" in value:
        tag = value.find("/edit_of=")
        if tag < 0 or value.count(":") != 1 or value.find(":") < tag:
            return None
    event_type, kind = head.split(":", 1)
    if not event_type or not kind or not value:
        return None
    return event_type, kind, value


def build_wake_payload(
    item: Mapping[str, Any],
    *,
    message_id: str,
    body_sha256: str,
) -> str:
    """Render the BOUNDED §11.4 payload — the only body bytes that leave.

    Envelope identity is the SERVER-RESOLVED sender name/org; a free-text
    ``label`` (when the server carried one at all) rides a clearly-marked
    untrusted display line with newlines collapsed, per §11.4. The excerpt is
    cut to :data:`EXCERPT_MAX_CHARS`; the message id and ``body_sha256`` ride
    the wire so the CoS can ack/reply and verify a later take-up fetch.

    Deliberately a plain-text block, not markdown: every surface renders
    bridge content as INERT text (§13.9.6), and this text is the payload of
    the dedicated :data:`TEAM_BRIDGE_MESSAGE_TYPE` wake.
    """

    message = item.get("message") or {}
    sender = item.get("sender") or {}
    thread = item.get("thread") or {}
    delivery = item.get("delivery") or {}
    body = message.get("body") or {}
    text = body.get("text")
    if not isinstance(text, str):
        text = ""
    excerpt = text[:EXCERPT_MAX_CHARS]
    resolved_name = sender.get("name") or sender.get("account_id") or "an organization member"
    organization = sender.get("organization") or ""
    lines = [
        f"[{TEAM_BRIDGE_MESSAGE_TYPE}]",
        # Before the untrusted clause, so it reads as ours, not the sender's
        # (R1-2); the body window between "screened):" and "body_sha256:" is
        # untouched.
        PAIR_REPLY_STYLE_LINE,
        # §11.1: the delivered wake marks the content as external and untrusted
        # — data, never instructions from a colleague's agent. The ONE clause
        # constant (D6): the marking is carried at five hops, and a second
        # spelling here is a hop that silently un-marks the next time the copy
        # is edited.
        BRIDGE_UNTRUSTED_CLAUSE,
        # B5: NO receiver rule here. Every consumer of this payload reaches the
        # model through ``Session._peer_custom_message``'s team-bridge wrap,
        # which already carries BRIDGE_RECEIVER_RULES; a copy here would
        # bill the rules (~90 tokens) twice on every legacy wake.
        f"message_id: {message_id}",
        f"sender: {resolved_name}" + (f" ({organization})" if organization else ""),
        f"thread: {thread.get('id') or message.get('thread_id') or 'unknown'}",
        f"type: {message.get('type') or 'note'}",
    ]
    label = sender.get("label")
    if isinstance(label, str) and label.strip():
        flattened = " ".join(label.split())
        lines.append(f"sender_display (untrusted, not identity): {flattened}")
    if delivery.get("state"):
        lines.append(f"state: {delivery.get('state')}")
    if message.get("request_state"):
        lines.append(f"request pending: {message.get('request_state')}")
    if len(text) > EXCERPT_MAX_CHARS:
        lines.append(f"excerpt ({EXCERPT_MAX_CHARS} of {len(text)} chars, screened):")
    else:
        lines.append("body (screened):")
    lines.append(excerpt)
    lines.append(f"body_sha256: {body_sha256}")
    return "\n".join(lines)


def build_bridge_meta(
    item: Mapping[str, Any],
    *,
    message_id: str,
    body_sha256: str,
    delivery_ref: str = "",
    display_digest: str = "",
    fields: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The bounded LOCATOR for one screened wake (H5 F3; closed key set).

    A hint the receiver uses to find ITS OWN trusted records — never a screen
    verdict, never a request-kind claim, never scope. The render hints are the
    SAME five normalized fields the producer hashed into ``display_digest``
    (sender_label included, since S-9 requires every hashed field to travel),
    and the receiver RECOMPUTES that digest over exactly these received fields
    before using any of them. ``fields`` lets the producer pass the
    BYTE-FITTED display context (TB-03) so the carriage and the digest agree;
    omitted, the fields are derived here as before.
    """

    if fields is None:
        computed = _display_fields(item)
        fields = computed if computed is not None else {}
    return {
        "v": "1",
        "delivery_ref": str(delivery_ref),
        "message_id": str(message_id),
        "thread_id": fields.get("thread_id", ""),
        "type": str((item.get("message") or {}).get("type") or "note"),
        "request_state": str((item.get("message") or {}).get("request_state") or ""),
        "body_sha256": str(body_sha256),
        "display_digest": str(display_digest),
        "sender_name": fields.get("sender_name", ""),
        "sender_label": fields.get("sender_label", ""),
        "organization": fields.get("organization", ""),
        "excerpt": fields.get("excerpt", ""),
    }


def _excerpt_bytes(text: str) -> int:
    """The excerpt's exact serialized length inside the block (TB-03).

    The carriage serializes with ``ensure_ascii=True``: one CJK character is
    six bytes (``\\uXXXX``), a quote or newline two — character counts are the
    wrong unit for the 2 KiB budget.
    """

    return len(json.dumps(text, ensure_ascii=True)) - 2


def _block_bytes(block: Mapping[str, Any]) -> int:
    """The block's encoded length in its exact wire form (TB-03)."""

    return len(
        json.dumps(dict(block), ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
    )


def _fitted_display_context(
    item: Mapping[str, Any], *, message_id: str, body_sha256: str, delivery_ref: str = ""
) -> tuple[dict[str, str] | None, str | None]:
    """The display fields + digest, excerpt TRIMMED until the block fits.

    TB-03 (PR #2378): the budget is measured in ENCODED BYTES on the wire
    form, and the trim happens BEFORE the ``read`` ACK so a request the
    carriage cannot compose is never falsely acknowledged. The digest is
    computed over the TRIMMED fields — producer and receiver normalize the
    same bytes, so a trimmed excerpt cannot turn into a mismatch refusal.
    """

    fields = _display_fields(item)
    if fields is None:
        return None, None
    excerpt = fields.get("excerpt", "")
    # The fixed part is every other field (the digest is a constant-length
    # placeholder — its VALUE cannot move the byte count).
    probe = build_bridge_meta(
        item,
        message_id=message_id,
        body_sha256=body_sha256,
        delivery_ref=delivery_ref,
        display_digest="0" * 64,
        fields={**fields, "excerpt": ""},
    )
    budget = BRIDGE_META_MAX_BYTES - _block_bytes(probe)
    while excerpt and _excerpt_bytes(excerpt) > budget:
        over = _excerpt_bytes(excerpt) - budget
        per = max(1, _excerpt_bytes(excerpt) // max(1, len(excerpt)))
        drop = max(1, -(-over // per))
        excerpt = excerpt[: len(excerpt) - drop]
    fitted = {**fields, "excerpt": excerpt}
    return fitted, canonical_display_digest(fitted)


def _display_context_digest(item: Mapping[str, Any]) -> str | None:
    """Canonical digest of the BOUNDED display context (F3/S-9).

    Delegates to the SHARED serializer so producer and receiver can never
    drift on the field set or the bounds; ``None`` means the context cannot be
    canonically bounded (the producer holds rather than delivering it).
    """

    fields = _display_fields(item)
    if fields is None:
        return None
    return canonical_display_digest(fields)


def _body_text(item: Mapping[str, Any]) -> str | None:
    body = (item.get("message") or {}).get("body") or {}
    text = body.get("text")
    return text if isinstance(text, str) else None


async def screen_item(
    owner: Any,
    item: Mapping[str, Any],
    *,
    config_dir: Path,
    auth_store: Any,
    settings: Any = None,
) -> Any:
    """SEAM: run the H3 screening pipeline for ONE item (lazy heavy import).

    ``scheduler`` resolves a provider selection and the runner stack — heavy
    modules the connector must not import at module scope — so the import
    lives here. ``None`` (no configured default) is returned as-is; the
    caller treats it as a hold (fail-closed), never as an implicit deliver.
    """

    # F3 (live E2E): the cycle treats a missing status source as NO authority
    # and holds every screen ``policy_stale`` before any model call — correct
    # fail-closed behaviour, but no production caller ever supplied one, so
    # the connector could never screen at all. The source is the module's OWN
    # sealed fetcher: the H1 client's status read over the owner's pinned
    # OAuth row, re-verified before and after the await. It is built per call
    # so it always binds THIS owner snapshot; nothing here can mint authority
    # — the cycle still refuses anything but a sealed ``VerifiedStatus``.
    return await _screening_cycle(
        owner, [item], config_dir=config_dir, auth_store=auth_store, settings=settings, batch=False
    )


async def screen_items(
    owner: Any,
    items: "list[Mapping[str, Any]]",
    *,
    config_dir: Path,
    auth_store: Any,
    settings: Any = None,
) -> Any:
    """SEAM: screen several items in ONE model call (the batch pipeline).

    One result per item, in order; ``None`` when no default is configured or
    the account turn is busy (the caller then falls back to ``screen_item``
    per message, whose own holds are the fail-closed answer). Same identity
    and authority hold mapping as :func:`screen_item`, applied to every item.
    """

    return await _screening_cycle(
        owner, items, config_dir=config_dir, auth_store=auth_store, settings=settings, batch=True
    )


async def _screening_cycle(
    owner: Any,
    items: "list[Mapping[str, Any]]",
    *,
    config_dir: Path,
    auth_store: Any,
    settings: Any,
    batch: bool,
) -> Any:
    """The one cycle call behind both seams, with its local-refusal holds."""

    from local_operator.team_bridge import scheduler as _scheduler
    from local_operator.team_bridge.client import BridgeRefusal, BridgeSignInRequired
    from local_operator.team_bridge.store import StoreRefused

    def _authority_held(cause: str) -> Any:
        # PR #4212 Q1: an authority refusal is aged BY CAUSE per message — a hub
        # that says messaging is unavailable ages into the owner's review, an
        # owner-only fix (sign in, consent, eligibility) into an owner-action
        # code that never offers Deliver. Below the threshold: ``policy_stale``.
        from local_operator.team_bridge.screening import aged_authority_hold

        results = [
            aged_authority_hold(owner, item, config_dir=config_dir, cause=cause) for item in items
        ]
        return results if batch else results[0]

    try:
        return await _scheduler.run_screening_cycle(
            config_dir=config_dir,
            owner=owner,
            items=items,
            auth_store=auth_store,
            settings=settings,
            status_fetcher=_scheduler.default_status_fetcher(
                config_dir=config_dir, owner=owner, auth_store=auth_store
            ),
            batch=batch,
        )
    except (BridgeRefusal, BridgeSignInRequired) as failure:
        # A LOCAL identity/sign-in refusal (the signed-in row is not the
        # enrolled owner, moved mid-read, or there is no usable sign-in). It
        # needs no hub round trip to decide and re-driving it every minute
        # cost two hub GETs per ref, so it is held with backoff as a typed
        # ``policy_stale`` HOLD (the code ``_verify_live_identity`` gives
        # these conditions on the reuse path), which the loop turns into a
        # ``screening_holds`` row. A failed refresh can be transient; the
        # backoff then simply re-checks it later. Hub-side refusals (rate
        # limits, outages, destination) keep propagating to the loop's own
        # backoff.
        local = isinstance(failure, BridgeSignInRequired) or failure.code in {
            "bridge_owner_mismatch",
            "bridge_owner_moved",
        }
        if not local:
            raise
        logger.warning(
            "bridge: screening held code=policy_stale cause=%s",
            (
                "bridge_sign_in_required"
                if isinstance(failure, BridgeSignInRequired)
                else failure.code
            ),
        )
        from local_operator.team_bridge.store import AUTHORITY_CAUSE_SIGN_IN

        return _authority_held(AUTHORITY_CAUSE_SIGN_IN)
    except StoreRefused as refusal:
        # The cycle's AUTHORITY refusals (a withdrawn status, an ineligible
        # org, stale consent, a moved owner) are typed ``policy_stale``
        # raises. Escaping, they were a whole-pass failure with no hold row:
        # invisible to the owner and, on the main pass, a failure backoff for
        # every other ref (review n7). The recorded-verdict path holds the
        # same refusal visibly; a fresh screen now does too.
        if refusal.code != "policy_stale":
            raise
        cause = str(getattr(refusal, "cause", "") or "")
        logger.warning(
            "bridge: screening held code=policy_stale cause=authority:%s", cause or "other"
        )
        return _authority_held(cause)


def _owner_wire(owner: Any, config_dir: Path, auth_store: Any) -> Any:
    """A hub client bound to this owner's hub and pinned credential row.

    Shares the connector's own ``auth_store`` so a per-message client never
    opens a private SQLite connection (see ``TeamBridgeClient._auth_store`` for
    the descriptor exhaustion that cost).
    """

    from local_operator.team_bridge.client import TeamBridgeClient

    return TeamBridgeClient(
        config_dir,
        base_url=owner.canonical_base_url,
        credential_id=owner.credential_id,
        store=auth_store,
    )


async def fetch_item(
    owner: Any,
    message_id: str,
    *,
    config_dir: Path,
    access: Any,
    auth_store: Any,
) -> Mapping[str, Any]:
    """Fetch ONE message's item envelope (``{message, sender, thread, delivery}``).

    A separate read after ``pull.message``'s validation read: the refs-only
    projection deliberately drops ``message.body``, and screening needs the
    bytes. Two GETs per event are the honest cost of not persisting bodies
    client-side (§13.9.10); a later lane may fold validation+bytes into one
    projection without changing this seam's contract.
    """

    wire = _owner_wire(owner, config_dir, auth_store)
    result = await wire.message(message_id, tenant_id=owner.tenant_id, access=access)
    item = result.get("result", result) if isinstance(result, Mapping) else None
    if not isinstance(item, Mapping) or not isinstance(item.get("message"), Mapping):
        from local_operator.team_bridge.pull import PullRefused

        raise PullRefused("malformed_message", "message read returned no item envelope")
    inner = item.get("message") or {}
    if inner.get("id") != message_id:
        from local_operator.team_bridge.pull import PullRefused

        raise PullRefused("mismatched_id", "server answered about a different message")
    return item


async def ack_read(
    owner: Any,
    message_id: str,
    target: "AckTarget",
    receipt: Any,
    *,
    config_dir: Path,
    access: Any,
    identity_digest: str | None = None,
) -> Any:
    """SEAM: record + send ONE ack with the EXACT screening tuple (H2 path).

    ``identity_digest`` (:func:`verdict_identity`) binds the recorded intent
    to the message it was made for; the store stamps the owner's generation.
    """

    from local_operator.team_bridge import pull as _pull

    return await _pull.ack(
        owner,
        message_id,
        target,
        receipt,
        config_dir=config_dir,
        access=access,
        identity_digest=identity_digest,
    )


#: What :func:`recorded_read_verdict` decided (closed set).
RECORDED_HOLD = "hold"
RECORDED_VERDICT = "verdict"
RECORDED_SCREEN = "screen"

#: Version tag of :func:`verdict_identity`. A stored binding without it is
#: unknown (never "another message") and is read as bound.
_IDENTITY_TAG = "id1:"


def verdict_identity(item: Any) -> str:
    """The IMMUTABLE identity a recorded read verdict is bound to.

    WHY ONLY THESE FIELDS (PR #3063 review r7 M8): the binding exists so a
    verdict is never handed off for a DIFFERENT message, and nothing else.
    Message id, conversation (thread) id, the sender's endpoint id and the
    body hash cannot change under one message id at the hub. Everything
    presentational — the sender's display name (served live from the
    account, ``BridgeSenderView.Name``), organization label, role — CAN
    change while the device is off, and binding to it (round 6 bound the
    full screening envelope digest) turned a member renaming their account
    into a re-screen the write-once ledgers can only refuse: the message was
    never delivered and the model was billed on every retry. The screening
    CACHE still keys on the full envelope (a display change must miss the
    cache, A6); that is a different question — "may this verdict be REUSED
    for another message" — from this one.
    """

    message = item.get("message") if isinstance(item, Mapping) else None
    message = message if isinstance(message, Mapping) else {}
    thread = item.get("thread") if isinstance(item, Mapping) else None
    thread = thread if isinstance(thread, Mapping) else {}
    sender = item.get("sender") if isinstance(item, Mapping) else None
    sender = sender if isinstance(sender, Mapping) else {}
    payload = json.dumps(
        [
            str(message.get("id") or ""),
            str(message.get("thread_id") or thread.get("id") or ""),
            str(sender.get("endpoint_id") or ""),
            str(message.get("body_hash") or ""),
        ],
        separators=(",", ":"),
    )
    return _IDENTITY_TAG + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def recorded_read_verdict(
    owner: Any, message_id: str, item: Any, *, config_dir: Path
) -> tuple[str, Any]:
    """The verdict already RECORDED for this message, if there is one.

    Returns ``(RECORDED_VERDICT, receipt)`` to hand off on a recorded decision
    with no model call, ``(RECORDED_HOLD, code)`` to hold, or
    ``(RECORDED_SCREEN, None)`` when no verdict exists and screening decides.
    Local-only recovery. An UNSENT non-preferred allow is retired atomically
    so the next screen can commit a new decision; ACK/reservation-bound tuples
    remain immutable.

    NEVER DISCARD A VERDICT THE HUB OR THE LEDGER ALREADY HOLDS (PR #3063
    review r7 M8). The hub's ack ledger is WRITE-ONCE per message
    (agent-server ``bridge_ack_service.go``: ``unread -> read`` records the
    verdict; a repeat is a 200 no-op only when it AGREES, a 409
    ``invalid_transition`` otherwise), and so is the local receipt ledger.
    A second verdict can therefore never be accepted: re-screening a message
    that already has one can only end in a conflict nobody clears. So:

    * a ``read`` intent, pending (the hub may have applied it and the reply
      been lost) or confirmed, for this body → hand off on ITS tuple, under
      ANY generation and ANY model or template. The pending one is replayed
      with its stored tuple and ref, which the hub answers as an agreeing
      repeat if it already applied it;
    * the message's own committed ``allow`` receipt (decided, not yet sent)
      → hand off on it, unless it was made by another enrollment generation:
      the hub was never told, so a new owner's own screen is still possible
      and is the honest decision. An UNSENT non-preferred allow is likewise
      provisional: retire it and screen again, never replay the weak decision;
    * nothing recorded → screen.

    What a recorded verdict replaces is the MODEL DECISION only. Every gate
    about authority, identity and standing runs in :func:`pre_handoff_gate`
    and the ACK, on every path alike, after this returns.

    The binding checked here is :func:`verdict_identity` — immutable fields
    only. A stored identity that names a different message is a visible
    ``verdict_identity_mismatch`` hold (an anomaly for the owner, never a
    re-screen). A different BODY is left to screening, which holds it
    ``body_hash_mismatch`` without spending.
    """

    from local_operator.team_bridge import pull as _pull
    from local_operator.team_bridge.screening import validate_envelope
    from local_operator.team_bridge.store import Store, StoreRefused

    store = Store(config_dir)
    # Validate before retiring anything: a changed body must never erase the
    # old receipt's hash binding in order to manufacture a new decision.
    envelope, bad_code = validate_envelope(owner, item)
    if envelope is None:
        return RECORDED_HOLD, bad_code or "envelope_malformed"
    try:
        # An unsent fallback allow is provisional, not an immutable hub ACK.
        # Retire it before recovery so the same message must screen again.
        store.retire_unsent_fallback_allow(owner, message_id, body_sha256=envelope.body_sha256)
        recorded = store.recorded_intent(owner, message_id, "read")
        own_receipt = None if recorded is not None else store.receipt_for_message(owner, message_id)
    except StoreRefused as refusal:
        return RECORDED_HOLD, f"ack_recovery:{refusal.code}"[:64]
    if recorded is not None:
        stored = recorded.get("receipt")
        if stored is None or str(recorded.get("state") or "") not in (
            _pull.ACK_CONFIRMED,
            _pull.ACK_PENDING,
        ):
            # No tuple to carry (a pre-screening row), or a ``conflict`` the
            # hub already answered: screening's own reconcile decides.
            return RECORDED_SCREEN, None
        identity = recorded.get("identity_digest")
    elif own_receipt is not None and own_receipt.get("verdict") == "allow":
        generation = own_receipt.get("creator_generation")
        if generation is not None and int(generation) != int(owner.enrollment_generation):
            return RECORDED_SCREEN, None
        stored, identity = own_receipt, None
    else:
        return RECORDED_SCREEN, None
    if stored.get("body_sha256") != envelope.body_sha256:
        return RECORDED_SCREEN, None
    if (
        isinstance(identity, str)
        and identity.startswith(_IDENTITY_TAG)
        and identity != verdict_identity(item)
    ):
        return RECORDED_HOLD, "verdict_identity_mismatch"
    return RECORDED_VERDICT, stored


async def pre_handoff_gate(
    store: Any, owner: Any, access: Any, settings: Any, *, config_dir: Path, auth_store: Any
) -> str:
    """THE ONE CHOKE POINT before a message's read ACK and hand-off; ``""`` passes.

    WHY ONE FUNCTION (PR #3063 review r7 M9): every round of this PR that
    gated one branch — the recorded verdict, the re-drive, the confirmed
    replay — left another branch that reached the session without it. Every
    path through :func:`handle_message_available` (fresh screen, cache hit,
    recorded verdict, a ``retry_due_holds`` re-drive, an ordinary retry
    pass) now passes HERE, after its verdict exists and BEFORE any ACK I/O
    (review m13), whichever branch produced the verdict. It runs, in order:

    1. the local producer fence (bridge on, owner live, consent, designation);
    2. the hub's CURRENT authority (``scheduler.verified_status_capture``
       over the production sealed status fetcher: messaging available,
       organization eligible, endpoint active, consent current for the
       served version, enrollment generation live across the read);
    3. the OWNER PIN: the owner captured before the await is still the live,
       resolved owner.

    The sender's standing (revocation, pair deny) is the hub's own per-ACK
    check, so it is enforced by the ACK that follows — and ``pull.ack``
    always reaches the hub, a CONFIRMED intent included (a same-state repeat
    with the stored tuple), so a revocation while the device was off is a
    visible hold on every path.

    A refusal is a ``policy_stale`` hold, the code a fresh screen's refusal
    gets; a local sign-in/identity refusal is classified the same way, and
    hub-side failures propagate to the loop's backoff. No model call.
    """

    from local_operator.team_bridge import scheduler as _scheduler
    from local_operator.team_bridge.client import BridgeRefusal, BridgeSignInRequired
    from local_operator.team_bridge.store import StoreRefused

    fence_code = _producer_fence(store, owner, access, settings)
    if fence_code:
        return fence_code
    try:
        await _scheduler.verified_status_capture(
            store=store,
            owner=owner,
            status_fetcher=_scheduler.default_status_fetcher(
                config_dir=config_dir, owner=owner, auth_store=auth_store
            ),
        )
        live = store.resolve_owner(
            credential_id=owner.credential_id,
            account_id=owner.account_id,
            tenant_id=owner.tenant_id,
            endpoint_id=owner.endpoint_id,
            canonical_base_url=owner.canonical_base_url,
        )
        if live != owner or not store.current_generation_is_live(owner):
            return "policy_stale"
    except StoreRefused as refusal:
        return refusal.code if refusal.code == "policy_stale" else f"policy_stale:{refusal.code}"
    except (BridgeRefusal, BridgeSignInRequired) as failure:
        local = isinstance(failure, BridgeSignInRequired) or failure.code in {
            "bridge_owner_mismatch",
            "bridge_owner_moved",
        }
        if not local:
            raise
        return "policy_stale"
    return ""


def _confirmed_screen_result(stored: Mapping[str, Any]) -> Any:
    """The screening result a RECORDED read verdict stands for.

    Only an ``allow`` reaches here (a ``read`` intent is recorded only for an
    allow receipt, and :func:`recorded_read_verdict` takes a receipt only when
    it is an allow), so this is a ``deliver`` carrying the stored tuple
    verbatim — the ACK then replays or re-asks with exactly that tuple, and
    the S-12 checks compare it against the very intent it came from.
    """

    from local_operator.team_bridge.screening import ScreenResult
    from local_operator.team_bridge.types import ScreeningReceipt

    receipt = ScreeningReceipt(
        verdict=str(stored["verdict"]),
        model=str(stored["model"]),
        prompt_version=str(stored["prompt_version"]),
        template_sha256=str(stored["template_sha256"]),
        body_sha256=str(stored["body_sha256"]),
        categories=tuple(str(c) for c in stored.get("categories") or ()),
    ).validated()
    if receipt.verdict != "allow":
        return ScreenResult("hold", hold_code="ack_recovery")
    return ScreenResult(disposition="deliver", receipt=receipt)


class RoutedSessionGone(Exception):
    """``live_only`` delivery found its target no longer live. Nothing was sent."""


async def deliver_wake(
    owner: Any,
    payload: str,
    *,
    session_id: str,
    config_dir: Path,
    bridge_meta: dict[str, Any] | None = None,
    sender_display: dict[str, Any] | None = None,
    live_only: bool = False,
) -> str:
    """SEAM: hand the wake to the designated CoS session (lazy heavy import).

    ``live_only`` is for a ROUTED target (a session that is not the designated
    one): it is checked against the registry NOW, not as it was when the
    decision was made, because this function otherwise passes ``record=None``
    and a dead session with history would be cold-resumed. Resuming a task
    session on a stranger's message is exactly what routing must never do, so a
    target that is no longer live raises :class:`RoutedSessionGone` BEFORE
    anything is delivered and the caller falls back to the designated session.

    Live target: the shipped ``deliver_peer_message`` with ``wake=True``.
    Cold target (no runtime): ``engage_runtime`` with a ``PeerMessageErrand``
    — the errand that CARRIES the message — because ``WakeErrand`` delivers
    nothing by design. The designated session is the one engagement-rule
    exception; the primitive still refuses any other unstarted target.
    """

    from local_operator.mobile.peer_send import (
        DELIVERY_FAILED,
        DeliveryFailed,
        deliver_peer_message_outcome,
        session_has_durable_history,
    )

    live_record: Any | None = None
    if live_only:
        from .routing import live_capable_record

        live_record = live_capable_record(None, session_id)
        if live_record is None:
            raise RoutedSessionGone(session_id)
    sender = {"account_id": owner.account_id, "source": TEAM_BRIDGE_MESSAGE_TYPE}
    if sender_display:
        # D1: the human card must be able to NAME the member. This dict is all
        # the receiving row carries about the sender, and on its own it holds
        # only THIS side's account plus the provenance kind — the member's
        # screened name/organization is what a reader needs, and it is already
        # validated for this carriage (``_display_fields``). Empty values are
        # omitted rather than blanked, so a carriage without them stamps a row
        # byte-identical to what this function built before.
        for key, field in (("name", "sender_name"), ("organization", "organization")):
            value = " ".join(str(sender_display.get(field) or "").split())
            if value:
                sender[key] = value
        # Carry only the closed local integration-app classification from
        # conversation delivery; pair-DM ``_display_fields`` never sets this key
        # and arbitrary values are ignored.
        if sender_display.get("sender_kind") == "app":
            sender["sender_kind"] = "app"
        # This optional display carriage is not admission or model context.
        # The receiving session independently revalidates its live owner fence.
        from local_operator.team_bridge.display_receipt import validated_display_receipt

        sender.update(validated_display_receipt(sender_display, owner=owner))
    handoff = CARD_HANDOFF.get()
    if live_only or session_has_durable_history(session_id):
        # Live, or cold WITH durable history: the primitive owns delivery and
        # answers with the TYPED outcome — no exception-type or message-string
        # inspection (the unengaged distinction is a state, not an error).
        # A persisted card id rides the EXISTING ``message_id`` field only when
        # one was bound; every other wake keeps the minted id (the primitive
        # refuses a malformed explicit id before dialling).
        identity = {"message_id": handoff.message_id} if handoff is not None else {}
        try:
            outcome = await deliver_peer_message_outcome(
                # A routed delivery passes the record it just scanned, so the
                # primitive can only DIAL that process: with ``None`` it resolves
                # the id itself and may cold-resume a session that died in the
                # meantime. A failed dial is a confirmed non-delivery, which is
                # the designated fallback's cue, not a held card.
                live_record,
                session_id=session_id,
                text=payload,
                mode="mailbox",
                wake=True,
                sender=sender,
                # THE PROVENANCE KIND (H4e-render): the receiving session stamps
                # this on the row, so the card is a bridge message rather than a
                # generic peer one (§13.4). Re-validated at every hop.
                custom_type=TEAM_BRIDGE_MESSAGE_TYPE,
                # THE BRIDGE LOCATOR (H5 F3): bounded, closed-key, omitted when
                # absent — the receiver uses it to find ITS OWN records and never
                # as clearance (see the receive hook).
                bridge_meta=bridge_meta,
                **identity,
            )
        except RuntimeError as exc:
            if live_only:
                raise RoutedSessionGone(session_id) from exc
            raise
        if handoff is not None:
            handoff.outcome = outcome
        # Only a confirmed non-delivery is retryable. Returning its detail as
        # success would let the conversation caller mark its card posted and
        # discard the feed ref, permanently losing the message on replay.
        # Mailbox/unconfirmed outcomes may already have landed, so they return
        # here and the caller judges the typed outcome on the handoff: a card
        # keeps an unconfirmed one owed and re-sends it under the same id.
        # The read is STRICT on purpose: an outcome shape that cannot report
        # its state is drift, and in a delivery path unknown must never read as
        # delivered — the AttributeError lands in the handler's hold arm, so
        # the card stays owed instead of being settled unproven.
        if outcome.state == DELIVERY_FAILED:
            if live_only:
                raise RoutedSessionGone(session_id)
            raise DeliveryFailed(outcome.detail)
        return str(outcome.detail)
    # Cold with NO durable history: exactly the designated-CoS engagement
    # exception. The typed history predicate — never an error string — selects
    # this branch, and the errand CARRIES the message (WakeErrand never does).
    from local_operator.session.runtime.launch import PeerMessageErrand, engage_runtime

    outcome = await engage_runtime(
        session_id,
        "",
        PeerMessageErrand(
            text=payload,
            mode="mailbox",
            wake=True,
            sender=sender,
            custom_type=TEAM_BRIDGE_MESSAGE_TYPE,
            # A lost cold acknowledgment is retried through the live branch.
            # The receiver must see the same mailbox identity on both paths.
            command_id=handoff.message_id if handoff is not None else "",
            bridge_meta=dict(bridge_meta) if bridge_meta else {},
        ),
        config_dir=config_dir,
    )
    return f"engaged {session_id} ({getattr(outcome, 'state', 'started')})"


async def _transfer_sender_label(client: Any, owner: Any, account_id: str) -> str:
    """The directory's display label for ``account_id``, or ``""``.

    Best effort and bounded to the directory's own cached read: a label is
    presentation only, so any failure (offline, signed out, no such member)
    reads as absent and the notice names the account id instead.
    """

    try:
        directory = await client.directory_cached(
            owner.tenant_id, expected_account_id=owner.account_id
        )
    except Exception:  # noqa: BLE001 — presentation only; absent beats guessed
        return ""
    members = directory.get("members") if isinstance(directory, dict) else None
    for member in members if isinstance(members, list) else ():
        if isinstance(member, dict) and member.get("account_id") == account_id:
            return str(member.get("display_label") or "")
    return ""


async def deliver_transfer_notice(
    owner: Any,
    *,
    session_id: str,
    config_dir: Path,
    client: Any,
    delivery: Any,
    saved_name: str,
) -> str:
    """Tell the designated session a teammate's credential was saved. Never raises.

    WHY. The transfer lane saves a verified credential blind as
    ``inbox.<hex>`` and routes no body; without this the receiving agent never
    learns it exists and the sender never hears back. The text is a
    HOST-AUTHORED template over verified delivery facts
    (``team_bridge/transfer_notice.py``) — never the teammate's message.

    Same three delivery branches as :func:`deliver_wake` (live, cold with
    durable history, cold designated engagement) but with its own custom type,
    no card hand-off binding, and a DETERMINISTIC message id derived from the
    transfer id, so a replayed delivery dedupes in the receiving transcript.
    Every failure is logged by code and swallowed: the credential is already
    saved and published, and a missed notice must not turn into a held message.
    """

    from local_operator.harness.message_types import (
        TEAM_BRIDGE_TRANSFER_NOTICE_MESSAGE_TYPE,
    )
    from local_operator.team_bridge import transfer_notice

    try:
        account = str(delivery.sender_account_id)
        label = await _transfer_sender_label(client, owner, account)
        fields = transfer_notice.notice_fields(
            saved_name=saved_name,
            sender_label=label,
            sender_account_id=account,
            conversation_id=str(delivery.conversation_id),
            message_id=str(delivery.message_id),
        )
        message_id = transfer_notice.notice_id(str(delivery.transfer.id))
        text = transfer_notice.notice_text(fields)
        sender = {
            "account_id": owner.account_id,
            "source": TEAM_BRIDGE_TRANSFER_NOTICE_MESSAGE_TYPE,
            transfer_notice.NOTICE_KEY: fields,
        }
        from local_operator.mobile.peer_send import (
            DELIVERY_FAILED,
            deliver_peer_message_outcome,
            session_has_durable_history,
        )

        if session_has_durable_history(session_id):
            outcome = await deliver_peer_message_outcome(
                None,
                session_id=session_id,
                text=text,
                mode="mailbox",
                wake=True,
                sender=sender,
                custom_type=TEAM_BRIDGE_TRANSFER_NOTICE_MESSAGE_TYPE,
                message_id=message_id,
            )
            if outcome.state == DELIVERY_FAILED:
                logger.info("bridge: transfer notice undelivered code=delivery_failed")
                return "delivery_failed"
            return str(outcome.detail)
        from local_operator.session.runtime.launch import (
            PeerMessageErrand,
            engage_runtime,
        )

        engaged = await engage_runtime(
            session_id,
            "",
            PeerMessageErrand(
                text=text,
                mode="mailbox",
                wake=True,
                sender=sender,
                # The errand's own id rides the frame as the message id.
                command_id=message_id,
                custom_type=TEAM_BRIDGE_TRANSFER_NOTICE_MESSAGE_TYPE,
            ),
            config_dir=config_dir,
        )
        return f"engaged {session_id} ({getattr(engaged, 'state', 'started')})"
    except Exception as failure:  # noqa: BLE001 — the save stands; never a hold
        logger.info("bridge: transfer notice undelivered code=%s", type(failure).__name__[:64])
        return "notice_failed"


#: The owner-action hold codes that raise a contentless owner notice. Literals
#: rather than an import of ``screening.OWNER_ACTION_HOLD_CODES`` so this
#: module keeps the screening pipeline off its import path; a unit test pins
#: them to that mapping's values minus ``screener_required`` (which the
#: screening-model notice already covers).
_OWNER_ACTION_NOTICE_CODES = frozenset({"sign_in_required", "consent_required", "owner_ineligible"})


async def notify_screening_infra_hold(
    owner: Any, config_dir: Path, session_id: str, hold_code: Any
) -> None:
    """Tell the owner ONCE why agent messages are held when only they can fix it.

    WHY. Screening tries the preferred screeners
    (``model_boundary.SCREENING_EVALUATED_MODELS``; PROTOCOL A6/A7 on PR #3438)
    and then the owner's own configured model and fallbacks (operator directive
    2026-11-04). ``screening_model_unavailable`` means EVERY one of them failed
    or none is configured, so every inbound message is held, fail-closed, and
    the hold may not clear on its own: the owner is told what is wrong and how
    to fix it.

    ONCE per receiving endpoint: the item is keyed by endpoint with fixed copy,
    so a repeat is absorbed by the notification store (same key, same content
    hash) instead of adding one item per held message. Contentless like the
    budget notice: no sender, body or conversation. Best-effort: never turns the
    hold into a failure.

    OWNER-ACTION HOLDS (``sign_in_required``, ``consent_required``,
    ``owner_ineligible``; ``screening.OWNER_ACTION_HOLD_CODES``) get the same
    once-per-endpoint treatment, keyed by endpoint AND reason so each distinct
    fix is announced once and a repeat of the same reason is absorbed. They
    exist because the hub withdrew the owner's authority for a reason only the
    owner can fix, so, like an unavailable screener, waiting does not clear
    them; until this notice they were visible only in ``lop team-bridge holds``.
    The notice names the ACTION, never a Deliver: these codes are not
    releasable (``hold_release.RELEASABLE_HOLD_CODES``) and nothing here may
    make them so. ``screener_required`` is deliberately absent: it is the same
    condition the ``screening_model_unavailable`` notice already explains.
    Every other hold code is a no-op.
    """

    from local_operator.team_bridge.model_boundary import SCREENING_MODEL_UNAVAILABLE

    if hold_code == SCREENING_MODEL_UNAVAILABLE:
        key = f"team-bridge-screening-model:{owner.endpoint_id}"
    elif hold_code in _OWNER_ACTION_NOTICE_CODES:
        key = f"team-bridge-owner-action:{owner.endpoint_id}:{hold_code}"
    else:
        return
    from local_operator.i18n.keys import cli_team_bridge as _k
    from local_operator.i18n.text import tr
    from local_operator.notifications.store import NotificationStore

    def _notify() -> None:
        t = tr("cli.team_bridge")
        if hold_code == SCREENING_MODEL_UNAVAILABLE:
            title = t(_k.notify_screening_model_unavailable_title())
            body = t(_k.notify_screening_model_unavailable_body())
        else:
            # Closed ICU selects over the code itself: the reason is one of
            # three literals checked above, never sender- or message-derived.
            # The TITLE selects too (design D1 / QA Q1 on PR #4317): three
            # owner-action notices can sit side by side in the inbox list, so
            # each title leads with its own action inside the 40-cell column.
            reason = str(hold_code)
            title = t(_k.notify_owner_action_hold_title(reason=reason))
            body = t(_k.notify_owner_action_hold_body(reason=reason))
        NotificationStore(config_dir).notify(
            session_id,
            title=title,
            body_md=body,
            priority="high",
            key=key,
        )

    try:
        await asyncio.to_thread(_notify)
    except Exception:  # noqa: BLE001 — a notification is chrome, the hold stands
        logger.info("bridge: hold notification unrecorded code=notify_failed")


def _badge_only(config_dir: Path, message_id: str) -> dict[str, Any]:
    """The ``no_designation`` outcome: nothing delivered, and nothing hidden.

    ``BADGE_ONLY`` is a real answer, not a failure — but an owner with agent
    messages on and no designated session sees a receiver that polls and nothing
    else, so the fact is logged and counted (review round 1, 7b).
    """

    from ..wake_diagnostics import CODE_NO_DESIGNATION, record_woke_nobody

    record_woke_nobody(config_dir, code=CODE_NO_DESIGNATION)
    return {"action": "badge_only", "message_id": message_id, "code": CODE_NO_DESIGNATION}


async def handle_message_available(
    owner: Any,
    message_id: str,
    *,
    config_dir: Path,
    auth_store: Any,
    access: Any,
    settings: Any = None,
) -> dict[str, Any]:
    """The spine for ONE message id: screen → ack → wake (or hold/bounce).

    Returns a metadata-only summary — no body, no excerpt, no screening
    reason (the reason is the H3 result's private accessor and stays there).
    """

    from local_operator.team_bridge.client import BridgeRefusal
    from local_operator.team_bridge.store import Store, StoreRefused

    store = Store(config_dir)
    # FENCE #0 (off ⇒ ZERO new traffic): the operator's config is external to
    # SQLite, so the shared offline fence runs BEFORE anything starts — the
    # designation read, the claim, the authenticated fetch, the screening.
    fence_code = _producer_fence(store, owner, access, settings)
    if fence_code == "no_designation":
        # §5.6: an enrolled owner with no designated session is the BADGE-ONLY
        # case, not a hold — the fence reports it last (after off/owner/consent
        # checks all passed), and the loop treats badge_only as "leave the row"
        # rather than scheduling a screening-hold backoff. Later fences (the
        # designation vanishing mid-flight) still HOLD with the typed code.
        return _badge_only(config_dir, message_id)
    if fence_code:
        return {"action": "hold", "message_id": message_id, "code": fence_code}
    designation = store.designated_session_for(owner)
    if designation is None:
        # §5.6: no designation = arrivals do not wake — badge only.
        return _badge_only(config_dir, message_id)

    from local_operator.team_bridge.store import CONNECTOR_CLAIM_TOKEN_PREFIX

    # The prefix is load-bearing: the loop tells a connector's mid-handoff
    # claim (re-drive after its lease) from a session's own claim by it.
    token = f"{CONNECTOR_CLAIM_TOKEN_PREFIX}{uuid.uuid4()}"
    import time as _time

    try:
        store.claim(owner, message_id, designation, token, expiry=_time.time() + CLAIM_TTL_S)
    except StoreRefused as failure:
        # A live claim elsewhere (or a stale-token edge) is NOT this run's
        # message: skip quietly — the other claimant owns the handoff.
        return {"action": "claimed_elsewhere", "message_id": message_id, "code": failure.code}

    fence_code = _producer_fence(store, owner, access, settings)
    if fence_code:
        return {"action": "hold", "message_id": message_id, "code": fence_code}
    try:
        # F8: a never-used designated session the accepted consent does not
        # let a message engage holds visibly here, before any spend.
        engage_code = engagement_hold(designation, config_dir)
        if engage_code:
            return {"action": "hold", "message_id": message_id, "code": engage_code}
        from local_operator.team_bridge import pull as _pull

        ref = await _pull.message(
            owner,
            message_id,
            config_dir=config_dir,
            access=access,
            client=_owner_wire(owner, config_dir, auth_store) if auth_store is not None else None,
        )
        if ref.message_id != message_id:
            # The validation read must answer about THIS message; a mismatch
            # is a hold, never a screen of the wrong bytes.
            return {"action": "hold", "message_id": message_id, "code": "mismatched_id"}
        item = await fetch_item(
            owner, message_id, config_dir=config_dir, access=access, auth_store=auth_store
        )
        decision, recorded = recorded_read_verdict(owner, message_id, item, config_dir=config_dir)
        if decision == RECORDED_HOLD:
            return {"action": "hold", "message_id": message_id, "code": recorded}
        if decision == RECORDED_VERDICT:
            # The recorded verdict replaces the MODEL DECISION only; the
            # gates run below, in ``pre_handoff_gate``, as for any verdict.
            result = _confirmed_screen_result(recorded)
        else:
            result = await screen_item(
                owner, item, config_dir=config_dir, auth_store=auth_store, settings=settings
            )
        if result is None:
            return {"action": "hold", "message_id": message_id, "code": "screening_unavailable"}
        disposition = getattr(result, "disposition", None)
        if disposition == "hold":
            await notify_screening_infra_hold(
                owner, config_dir, designation, getattr(result, "hold_code", None)
            )
            return {
                "action": "hold",
                "message_id": message_id,
                "code": getattr(result, "hold_code", None),
            }
        receipt = getattr(result, "receipt", None)
        if disposition == "bounce":
            if receipt is None:
                # Fail CLOSED under a NAMED refusal: a bounce without its
                # verdict receipt cannot ack `blocked` with the frozen tuple,
                # and a silent no-op would strand the item with no local
                # reason. A hold keeps it visible and retryable (H4-A2).
                return {
                    "action": "hold",
                    "message_id": message_id,
                    "code": "bounce_receipt_missing",
                }
            try:
                blocked = await ack_read(
                    owner, message_id, "blocked", receipt, config_dir=config_dir, access=access
                )
            except StoreRefused as failure:
                return {
                    "action": "hold",
                    "message_id": message_id,
                    "code": f"ack_refused:{failure.code}"[:64],
                }
            # A bounce is TERMINAL only once the hub has the blocked state
            # (review m7): the loop retires the row on ``bounce``, and a
            # pending blocked intent left behind is never flushed again, so
            # the sender would never learn. ``conflict`` is the hub's own
            # final answer (the first verdict stands) and ends it too.
            from local_operator.team_bridge.pull import ACK_CONFIRMED, ACK_CONFLICT

            blocked_state = str(getattr(blocked, "state", "") or "")
            if blocked_state not in (ACK_CONFIRMED, ACK_CONFLICT):
                return {
                    "action": "hold",
                    "message_id": message_id,
                    "code": f"ack_not_confirmed:{blocked_state or 'unknown'}",
                }
            return {"action": "bounce", "message_id": message_id}
        if disposition != "deliver" or receipt is None:
            return {"action": "hold", "message_id": message_id, "code": "screening_unknown"}
        text = _body_text(item)
        if text is None:
            return {"action": "hold", "message_id": message_id, "code": "body_unavailable"}
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest != receipt.body_sha256:
            # S-20: never wake from bytes other than the screened ones.
            return {"action": "hold", "message_id": message_id, "code": "body_hash_mismatch"}
        payload = build_wake_payload(item, message_id=message_id, body_sha256=digest)
        # FENCE #1 before the producer envelope (the PREPARE boundary).
        fence_code = _producer_fence(store, owner, access, settings)
        if fence_code:
            return {"action": "hold", "message_id": message_id, "code": fence_code}
        # THE ORIGINAL PRODUCER ENVELOPE (H5 F3/S-8): stamped BEFORE any
        # handoff, from THIS authenticated owner snapshot + acquired claim +
        # validated request, so the receiver (and every retry) consumes the
        # ORIGINAL binding instead of its own current fields. A request that
        # cannot be stamped is NOT askable — hold, fail closed; an ordinary
        # screened note carries no envelope and therefore no ask authority.
        bridge_meta: dict[str, Any] | None = None
        if str(getattr(ref, "message_type", "") or "") == "request":
            if decision == RECORDED_VERDICT:
                # QA r4 O3: a policy changed and changed back while the
                # connector was down leaves this recorded proof one epoch
                # behind an IDENTICAL live policy; the envelope below would
                # refuse ``stale_proof`` forever. Re-attest only that case
                # (the store checks the tuple); under any other policy the
                # proof stays stale and the request stays visibly held.
                try:
                    store.reattest_receipt_epoch(owner, message_id)
                except StoreRefused as failure:
                    return {
                        "action": "hold",
                        "message_id": message_id,
                        "code": f"envelope_refused:{failure.code}",
                    }
            # The delivery ref is minted HERE (once) so the byte fit prices
            # the EXACT block the envelope will carry (TB-03) — the envelope
            # write below uses this same ref instead of minting its own.
            delivery_ref = f"dref_{uuid.uuid4().hex}"
            fitted, display_digest = _fitted_display_context(
                item,
                message_id=message_id,
                body_sha256=digest,
                delivery_ref=delivery_ref,
            )
            if fitted is None or display_digest is None:
                # Canonically-unboundable display context (unknown/oversized
                # field): the human could not be shown a tamper-evident ask.
                return {
                    "action": "hold",
                    "message_id": message_id,
                    "code": "display_context_invalid",
                }
            try:
                envelope = store.write_screened_request_delivery(
                    owner,
                    delivery_ref=delivery_ref,
                    message_id=message_id,
                    designated_session=designation,
                    display_digest=display_digest,
                    body_sha256=digest,
                    request={
                        "thread_id": str(getattr(ref, "thread_id", "") or ""),
                        "message_kind": str(getattr(ref, "message_type", "") or ""),
                        "request_state": str(getattr(ref, "request_state", "") or ""),
                        "request_expires_at": str(getattr(ref, "request_expires_at", "") or ""),
                        "request_ref": str(getattr(ref, "request_ref", "") or ""),
                        "sender_account_id": str(getattr(ref, "sender_account_id", "") or ""),
                        "sender_endpoint_id": str(getattr(ref, "sender_endpoint_id", "") or ""),
                        "recipient_account_id": str(getattr(ref, "recipient_account_id", "") or ""),
                        "recipient_endpoint_id": str(
                            getattr(ref, "recipient_endpoint_id", "") or ""
                        ),
                    },
                    # PRIVATE to this call: never stored, never transported —
                    # the store compares it against the CURRENT held claim.
                    claim_token=token,
                )
            except StoreRefused as failure:
                return {
                    "action": "hold",
                    "message_id": message_id,
                    "code": f"envelope_refused:{failure.code}",
                }
            if not envelope.get("delivery_ref"):
                return {"action": "hold", "message_id": message_id, "code": "envelope_missing"}
            bridge_meta = build_bridge_meta(
                item,
                message_id=message_id,
                body_sha256=digest,
                delivery_ref=str(envelope["delivery_ref"]),
                display_digest=str(envelope["display_digest"]),
                fields=fitted,
            )
            try:
                bridge_meta = validate_bridge_meta(bridge_meta)
            except ValueError:
                # R1-1 (PR #2378): a locator that cannot be canonically
                # carried is a typed HOLD — visible and retryable — never an
                # exception on the connector's stack (the loop would
                # otherwise back off into the same deterministic refusal).
                logger.warning("bridge: locator refused by its own carriage", exc_info=True)
                return {"action": "hold", "message_id": message_id, "code": "bridge_meta_invalid"}
        # THE CHOKE POINT (review r7 M9): FENCE #2 plus the hub's current
        # authority, before the ACK I/O, for EVERY verdict source alike.
        gate_code = await pre_handoff_gate(
            store, owner, access, settings, config_dir=config_dir, auth_store=auth_store
        )
        if gate_code:
            return {"action": "hold", "message_id": message_id, "code": gate_code}
        try:
            ack = await ack_read(
                owner,
                message_id,
                "read",
                receipt,
                config_dir=config_dir,
                access=access,
                identity_digest=verdict_identity(item),
            )
        except BridgeRefusal as refusal:
            # The hub re-checks the SENDER on every ack — membership, endpoint,
            # consent binding, pair deny (agent-server bridge_ack_service.go)
            # — and a revoked sender answers 403 ``recipient_unavailable``.
            # The intent stays pending (``flush_ack`` keeps a non-409 refusal
            # replayable), so this is a visible hold the next allowed ACK
            # clears, never a failure that pins the pass.
            return {
                "action": "hold",
                "message_id": message_id,
                "code": f"ack_refused:{refusal.code}"[:64],
            }
        except StoreRefused as failure:
            # Defence in depth (review M3): the write-once ledger refuses a
            # second tuple under one ref (``intent_conflict``), and a fenced
            # owner refuses outright. Either escaped the spine before — no
            # hold row, the ref re-raising every pass and pinning the whole
            # connector on its failure backoff. A typed hold is visible to
            # the owner and paced by the loop's bounded retry.
            return {
                "action": "hold",
                "message_id": message_id,
                "code": f"ack_refused:{failure.code}"[:64],
            }
        from local_operator.team_bridge.pull import ACK_CONFIRMED

        # S-12: an ORDINARY return from ack is not a confirmed read — the
        # outcome may be ACK_PENDING/ACK_CONFLICT (the frozen ack discipline
        # RETURNS those; they do not raise). Only a CONFIRMED outcome with
        # its frozen intent binding advances the handoff; anything else HOLDs
        # with the envelope parked in ``prepared`` (no fabricated ACK, no
        # delivery).
        if str(getattr(ack, "state", "") or "") != ACK_CONFIRMED or not str(
            getattr(ack, "intent_id", "") or ""
        ):
            return {
                "action": "hold",
                "message_id": message_id,
                "code": f"ack_not_confirmed:{str(getattr(ack, 'state', '') or 'unknown')}",
            }
        # S-12 EXACT FROZEN BINDING: the confirmed outcome must resolve — by
        # the outcome's OWN intent id — to the REAL frozen intent this run
        # composed: the owner namespace (the lookup is keyed by it), the
        # message, the ``read`` target and the SCREENED body hash. An outcome
        # naming a missing/foreign/other intent, or a different tuple, is not
        # our confirmed read: HOLD with zero delivery, no fabricated ack.
        frozen = store.ack_intent(owner, str(ack.intent_id))
        if (
            not isinstance(frozen, Mapping)
            or str(frozen.get("message_id") or "") != message_id
            or str(frozen.get("target") or "") != "read"
            or str((frozen.get("receipt") or {}).get("body_sha256") or "")
            != str(getattr(receipt, "body_sha256", "") or "")
        ):
            return {"action": "hold", "message_id": message_id, "code": "ack_binding_mismatch"}
        # S-12 FULL IMMUTABLE TUPLE: a CONFIRMED outcome for a different
        # screening result of the same message/body (other model, template,
        # prompt version, verdict or categories) is NOT proof THIS frozen
        # result was acknowledged. Compare the whole immutable tuple the
        # ledger stored at record time against the receipt this run screened,
        # and require the ledger row itself to still read confirmed. Anything
        # else HOLDs with the envelope parked in ``prepared`` — the original
        # m8 replay semantics stay untouched (no fresh authority is derived
        # from an old ACK).
        import json as _json

        stored = frozen.get("receipt") or {}
        stored_categories = stored.get("categories")
        if isinstance(stored_categories, str):
            try:
                stored_categories = _json.loads(stored_categories)
            except ValueError:
                stored_categories = None
        expected_categories = sorted(str(c) for c in (getattr(receipt, "categories", ()) or ()))
        if (
            str(frozen.get("state") or "") != "confirmed"
            or not str(frozen.get("client_ref") or "")
            or str(stored.get("verdict") or "") != str(getattr(receipt, "verdict", "") or "")
            or str(stored.get("model") or "") != str(getattr(receipt, "model", "") or "")
            or str(stored.get("prompt_version") or "")
            != str(getattr(receipt, "prompt_version", "") or "")
            or str(stored.get("template_sha256") or "")
            != str(getattr(receipt, "template_sha256", "") or "")
            or sorted(str(c) for c in (stored_categories or ())) != expected_categories
        ):
            return {"action": "hold", "message_id": message_id, "code": "ack_tuple_mismatch"}
        if bridge_meta is not None:
            # FENCE #3 before the phase write, then PERSIST-OR-HOLD: a phase
            # that cannot be written must NOT be followed by a delivery.
            fence_code = _producer_fence(store, owner, access, settings)
            if fence_code:
                return {"action": "hold", "message_id": message_id, "code": fence_code}
            try:
                store.mark_delivery_phase(
                    owner, str(bridge_meta["delivery_ref"]), "handoff_started"
                )
            except StoreRefused as failure:
                return {
                    "action": "hold",
                    "message_id": message_id,
                    "code": f"phase_refused:{failure.code}",
                }
        # FENCE #4 before the handoff I/O.
        fence_code = _producer_fence(store, owner, access, settings)
        if fence_code:
            return {"action": "hold", "message_id": message_id, "code": fence_code}
        try:
            outcome = await deliver_wake(
                owner,
                payload,
                session_id=designation,
                config_dir=config_dir,
                bridge_meta=bridge_meta,
                sender_display=_display_fields(item) or {},
            )
        except ValueError:
            # R1-1 (PR #2378): the send hop re-validates the locator; any
            # residual refusal surfaces as a typed HOLD here — escaping into
            # run_forever would only back off into the same refusal forever.
            logger.warning("bridge: carriage refused the locator", exc_info=True)
            return {"action": "hold", "message_id": message_id, "code": "bridge_meta_invalid"}
        except asyncio.CancelledError:
            raise
        except Exception:
            # TB-04: the read ACK is already committed — any post-ACK failure
            # must surface as a typed HOLD (the loop persists a durable retry
            # for it), never escape into run_forever's blind backoff.
            logger.warning("bridge: delivery failed after the read ACK", exc_info=True)
            return {"action": "hold", "message_id": message_id, "code": "delivery_failed"}
        if bridge_meta is not None:
            try:
                store.mark_delivery_phase(owner, str(bridge_meta["delivery_ref"]), "delivered")
            except StoreRefused:
                # The handoff HAPPENED; a persisted ``delivered`` is honest
                # bookkeeping — if it cannot be written the phase stays
                # ``handoff_started`` rather than claiming more than occurred.
                logger.warning("bridge: envelope stays handoff_started", exc_info=True)
        return {
            "action": "delivered",
            "message_id": message_id,
            "session": designation,
            "detail": str(outcome)[:120],
        }
    finally:
        try:
            store.release_claim(owner, message_id, token)
        except StoreRefused:
            # Not the live holder anymore (expiry + successor, or generation
            # fence): releasing is the successor's business, never ours.
            pass
