"""Closed display-only carriage; deliberately separate from admission authority."""

from typing import Any

# Only the new session-display leaf uses this restriction; legacy labels and
# authority/source fields retain their existing validation contract.
SESSION_DISPLAY_BIDI_CONTROLS = frozenset(
    "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)


def validated_display_receipt(carriage: dict[str, Any], *, owner: Any) -> dict[str, Any]:
    """Return optional presentation facts, never an authority descriptor."""
    # A carriage can cross a mailbox/spool boundary after account switching.
    # Binding the display facts prevents old tenant labels riding a new owner;
    # it deliberately does not make this locator a grant to read any content.
    if owner is None:
        return {}
    receipt = carriage.get("bridge_receipt")
    source = carriage.get("bridge_receipt_source")
    if not isinstance(receipt, dict) or not isinstance(source, dict):
        return {}
    if set(receipt) - {"v", "sender", "conversation", "attachment_count"}:
        return {}
    if type(receipt.get("v")) is not int or receipt.get("v") != 1:
        return {}
    source_keys = {
        "account_id",
        "tenant_id",
        "endpoint_id",
        "conversation_id",
        "message_ids",
        "conversation_seq",
    }
    # A REVISION card (human message edit) also names the original it revises
    # and its revision number; both or neither, on a single-message card only.
    edit_keys = {"edit_of", "revision"}
    if set(source) not in (source_keys, source_keys | edit_keys):
        return {}
    for key in ("account_id", "tenant_id", "endpoint_id", "conversation_id"):
        value = source[key]
        if not _label(value, 240) or (
            key != "conversation_id" and value != getattr(owner, key, None)
        ):
            return {}
    mids = source["message_ids"]
    if (
        not isinstance(mids, list)
        or not 1 <= len(mids) <= 200
        or any(not _label(mid, 240) for mid in mids)
    ):
        return {}
    if not _count(source["conversation_seq"]):
        return {}
    if edit_keys <= set(source) and (
        not _label(source["edit_of"], 240)
        or not _count(source["revision"])
        or source["revision"] < 2
        or len(mids) != 1
    ):
        return {}
    sender = receipt.get("sender", {})
    conversation = receipt.get("conversation", {})
    if not isinstance(sender, dict) or set(sender) - {
        "name",
        "kind",
        "organization",
        "agent_session",
    }:
        return {}
    session = sender.get("agent_session")
    if "agent_session" in sender and (
        sender.get("kind") != "agent"
        or not isinstance(session, dict)
        or set(session) != {"display_label"}
        or not _label(session.get("display_label"), 240)
    ):
        return {}
    if session is not None and any(
        c in SESSION_DISPLAY_BIDI_CONTROLS for c in session["display_label"]
    ):
        # A hostile optional display must not discard owner-bound provenance
        # or the message. Reject this leaf only, preserving generic presentation.
        sender = {key: value for key, value in sender.items() if key != "agent_session"}
        session = None
    if not isinstance(conversation, dict) or set(conversation) - {"kind", "label", "external"}:
        return {}
    if "external" in conversation and not isinstance(conversation["external"], bool):
        return {}
    if any(not _label(sender[key], 240) for key in ("name", "organization") if key in sender):
        return {}
    if "kind" in sender and sender["kind"] not in ("human", "agent"):
        return {}
    if "label" in conversation and not _label(conversation["label"], 240):
        return {}
    if "kind" in conversation and conversation["kind"] not in ("dm", "group", "channel"):
        return {}
    if "attachment_count" in receipt and not _count(receipt["attachment_count"]):
        return {}
    # Copy the closed leaves so mutation of a sender's dict cannot mutate the
    # persisted receipt or the live event after it has passed this boundary.
    return {
        "bridge_receipt": {
            **receipt,
            "sender": {
                **sender,
                **({"agent_session": dict(session)} if session is not None else {}),
            },
            "conversation": dict(conversation),
        },
        "bridge_receipt_source": {**source, "message_ids": list(mids)},
    }


def _label(value: Any, limit: int) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= limit
        and all(ord(c) >= 32 and not 127 <= ord(c) <= 159 for c in value)
    )


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 1_000_000


def projected_display_receipt(details: dict[str, Any]) -> dict[str, Any]:
    """Schema-check ALREADY persisted receiver details for a display projection.

    Projection never reads a body or grants authority. The session's live fence
    validated the owner before persistence; replay only preserves these same
    bounded facts, never reconstructing a receipt from an advisory sender.
    """
    from types import SimpleNamespace

    source = details.get("bridge_receipt_source")
    if not isinstance(source, dict):
        return {}
    return validated_display_receipt(
        details,
        owner=SimpleNamespace(
            account_id=source.get("account_id"),
            tenant_id=source.get("tenant_id"),
            endpoint_id=source.get("endpoint_id"),
        ),
    )
