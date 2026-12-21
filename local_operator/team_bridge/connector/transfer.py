"""Transfer Inbox v1: recipient-only Bridge metadata, never a Vault grant.

The pinned Bridge classification route validates the immutable original, both
live CoS memberships in the open two-agent DM, opt-ins and publication. The
endpoint history projection additionally requires the recorded allow. Neither
is device proof: only a protected host can verify the evidence chain.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from ..client import TeamBridgeClient
from ..store import StoreRefused
from ..types import ConversationFeedRef, OwnerSnapshot

EMPTY_BODY_HASH = hashlib.sha256(b"").hexdigest()
_TEAM = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")
_PARTY = re.compile(r"[A-Za-z0-9_.:-]{1,128}")


@dataclass(frozen=True, repr=False)
class TransferRef:
    id: str
    receipt_digest: str


@dataclass(frozen=True, repr=False)
class TransferDelivery:
    owner: OwnerSnapshot
    sender_account_id: str
    sender_endpoint_id: str
    conversation_id: str
    message_id: str
    conversation_seq: int
    transfer: TransferRef

    def binding(self) -> str:
        # Neither locator nor receipt goes to the screener. Bind even a changed
        # endpoint, sequence or id paired with an unchanged digest on redrive.
        route = (
            "bridge-transfer-v1",
            self.owner.tenant_id,
            self.owner.account_id,
            self.owner.endpoint_id,
            self.sender_account_id,
            self.sender_endpoint_id,
            self.conversation_id,
            self.message_id,
            self.conversation_seq,
            self.transfer.id,
            self.transfer.receipt_digest,
        )
        return hashlib.sha256(json.dumps(route, separators=(",", ":")).encode()).hexdigest()


#: The lane outcome plus the saved ``inbox.<hex>`` name (see ``confirm``).
TransferOutcome = tuple[Literal["queued", "duplicate", "deleted"], str]
_SAVED_NAME = re.compile(r"inbox\.[0-9a-f]{64}")


@dataclass(frozen=True, repr=False)
class TransferWitness:
    """Host-only acknowledgement. Recheck live authority on every HTTP attempt."""

    delivery: TransferDelivery
    check: Callable[[], bool]


class VerifiedTransferInbox(Protocol):
    """Host assembly only. No setting or tool enables this here.

    Enqueue must atomically deduplicate exact deliveries across restarts, refuse
    conflicting tuples and recheck local authority. The delivery itself is an
    untrusted hint for independent host verification only: no body or teammate
    text is routed to a session. Only AFTER a verified save does the connector
    send the designated session a host-authored notice naming the stored copy.
    """

    def verified_for(self, owner: OwnerSnapshot) -> bool: ...

    async def prepare_admission(
        self, delivery: TransferDelivery, guard: Callable[[], None], *, admitted: bool
    ) -> TransferWitness: ...

    def enqueue(
        self, delivery: TransferDelivery
    ) -> TransferOutcome | Awaitable[TransferOutcome]: ...


async def prepare_admission(
    receiver: VerifiedTransferInbox | None,
    delivery: TransferDelivery,
    guard: Callable[[], None],
    *,
    admitted: bool,
) -> Callable[[], None]:
    """Only a live, exact private return may precede a transfer allow POST."""
    guard()
    if (
        receiver is None
        or not callable(getattr(receiver, "prepare_admission", None))
        or not callable(getattr(receiver, "enqueue", None))
    ):
        raise StoreRefused("transfer_unavailable", "missing transfer witness")
    proof = await receiver.prepare_admission(delivery, guard, admitted=admitted)
    if (
        type(proof) is not TransferWitness
        or proof.delivery != delivery
        or not callable(proof.check)
    ):
        raise StoreRefused("admission_unverified", "transfer witness mismatch")

    def dispatch() -> None:
        guard()
        if proof.check() is not True:
            raise StoreRefused("admission_unverified", "transfer witness unavailable")

    dispatch()
    return dispatch


async def confirm(
    receiver: VerifiedTransferInbox | None,
    delivery: TransferDelivery,
    client: TeamBridgeClient,
    access: Any,
    ref: ConversationFeedRef,
    guard: Callable[[], None],
    allow_guard: Callable[[], None],
) -> TransferOutcome:
    """Verify the admitted delivery, enqueue it, and return ``(state, saved_name)``.

    ``state`` is ``queued`` (saved now), ``duplicate`` (saved before) or
    ``deleted`` (saved before and since removed locally). The name is checked
    against the store's ``inbox.<hex>`` shape so a receiver bug can never hand
    the notice an arbitrary string.
    """
    current, admitted = await read_delivery(
        client, delivery.owner, access, ref, delivery.sender_account_id, delivery.transfer, guard
    )
    if receiver is None or not admitted or current != delivery:
        raise StoreRefused("admission_unverified", "transfer not confirmed")
    allow_guard()
    queued = receiver.enqueue(delivery)
    if isinstance(queued, Awaitable):
        queued = await queued
    if (
        not isinstance(queued, tuple)
        or len(queued) != 2
        or queued[0] not in ("queued", "duplicate", "deleted")
        or not isinstance(queued[1], str)
        or _SAVED_NAME.fullmatch(queued[1]) is None
    ):
        raise StoreRefused("transfer_unavailable", "inbox did not confirm enqueue")
    return queued[0], queued[1]


def _ref(raw: Any) -> TransferRef | None:
    if (
        isinstance(raw, dict)
        and raw.keys() == {"v", "id", "receipt_digest"}
        and type(raw["v"]) is int
        and raw["v"] == 1
        and isinstance(raw["id"], str)
        and re.fullmatch(r"vix_[0-9a-f]{32}", raw["id"])
        and isinstance(raw["receipt_digest"], str)
        and re.fullmatch(r"[0-9a-f]{64}", raw["receipt_digest"])
    ):
        return TransferRef(raw["id"], raw["receipt_digest"])
    return None


def possible_transfer(ref: ConversationFeedRef, owner: OwnerSnapshot) -> bool:
    """Can this locator name a transfer? Missing feed hints cannot rule one out."""
    return (
        ref.sender_kind in (None, "agent")
        and not ref.external_channel
        and ref.sender_tenant_id in (None, owner.tenant_id)
        and ref.thread_root_id is None
        and ref.edit_of is None
        and ref.revision is None
        and not ref.passive
        and not ref.mention
        and ref.addressed in (None, "direct")
        and ref.sender_relation in (None, "member")
    )


def classification(
    row: Mapping[str, Any], ref: ConversationFeedRef, owner: OwnerSnapshot
) -> TransferRef:
    transfer = _ref(row.get("transfer"))
    sender = row.get("sender_account_id")
    # Closed v1 body projection. Even malformed/empty media sets or edit,
    # Crossing, thread, recipient and URL overrides are not harmless additions.
    if (
        transfer is None
        or not row.keys()
        <= {
            "message_id",
            "body",
            "body_hash",
            "transfer",
            "conversation_kind",
            "sender_kind",
            "sender_account_id",
            "conversation_name",
            "sender_label",
        }
        or row.get("body") != ""
        or row.get("body_hash") != EMPTY_BODY_HASH
        or row.get("message_id") != ref.message_id
        or row.get("conversation_kind") != "dm"
        or row.get("sender_kind") != "agent"
        or not isinstance(sender, str)
        or not _PARTY.fullmatch(sender)
        or sender == owner.account_id
        or not _TEAM.fullmatch(owner.tenant_id)
        or not _PARTY.fullmatch(owner.account_id)
        or not _PARTY.fullmatch(owner.endpoint_id)
        or not owner.endpoint_id.startswith("bep_")
        or not possible_transfer(ref, owner)
    ):
        raise StoreRefused("transfer_unverified", "invalid transfer classification")
    ref.validated()
    return transfer


def require_source(
    client: TeamBridgeClient,
    owner: OwnerSnapshot,
    access: Any,
    auth_store: Any,
    inbox: VerifiedTransferInbox | None,
) -> None:
    if inbox is None or inbox.verified_for(owner) is not True:
        raise StoreRefused("transfer_unavailable", "no verified transfer inbox")
    if (
        not isinstance(client, TeamBridgeClient)
        or client.base_url != owner.canonical_base_url
        or client._pinned_credential_id != owner.credential_id
        or client._store is not auth_store
        or access.account_id != owner.account_id
        or access.kind != "oauth"
        or access.credential_invalid
        or not access.access_token
        or access.org_id not in (None, owner.tenant_id)
    ):
        raise StoreRefused("owner_changed", "transfer source changed")
    row = client._pinned_row()
    if (
        row is None
        or row.id != owner.credential_id
        or row.disabled_cause
        or not isinstance(row.data, Mapping)
        or row.data.get("account_id") != owner.account_id
        or row.data.get("org_id") not in (None, owner.tenant_id)
    ):
        raise StoreRefused("credential_changed", "transfer identity changed")


async def read_delivery(
    client: TeamBridgeClient,
    owner: OwnerSnapshot,
    access: Any,
    ref: ConversationFeedRef,
    sender_account_id: str,
    transfer: TransferRef,
    guard: Callable[[], None],
) -> tuple[TransferDelivery, bool]:
    """Resolve the original sender endpoint and confirm only the admitted projection.

    Never use the person-gated conversation GET, a feed assertion, an empty
    body alone or a successful POST as evidence. A null pre-admission body
    permits only the normal write-once verdict, never handoff.
    """
    guard()
    page = await client.conversation_messages(
        ref.conversation_id,
        tenant_id=owner.tenant_id,
        endpoint_id=owner.endpoint_id,
        access=access,
        limit=1,
        before_seq=ref.conversation_seq + 1,
        _transfer_account=owner.account_id,
        pre_http_guard=guard,
    )
    guard()
    rows = page.get("messages")
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise StoreRefused("transfer_unverified", "missing transfer row")
    row = rows[0]
    sender = row.get("sender")
    endpoint = sender.get("endpoint_id") if isinstance(sender, dict) else None
    admitted = row.get("body") == "" and _ref(row.get("transfer")) == transfer
    pending = "body" in row and row["body"] is None and "transfer" not in row
    if (
        not row.keys()
        <= {
            "id",
            "conversation_id",
            "seq",
            "body",
            "body_hash",
            "sender",
            "origin",
            "transfer",
            "created_at",
            "agent_label",
            "reactions",
            "reply_count",
            "last_reply_at",
            "reply_participants",
            "reply_participant_ids",
            "agent_wake",
        }
        or not (admitted or pending)
        or row.get("body_hash") != EMPTY_BODY_HASH
        or row.get("id") != ref.message_id
        or row.get("conversation_id") != ref.conversation_id
        or type(row.get("seq")) is not int
        or row["seq"] != ref.conversation_seq
        or row.get("origin") != "agent"
        or not isinstance(sender, dict)
        or sender.get("kind") != "agent"
        or sender.get("account_id") != sender_account_id
        or sender.get("tenant_id", owner.tenant_id) != owner.tenant_id
        or not isinstance(endpoint, str)
        or not _PARTY.fullmatch(endpoint)
        or not endpoint.startswith("bep_")
        or endpoint == owner.endpoint_id
    ):
        raise StoreRefused("transfer_unverified", "transfer row mismatch")
    return (
        TransferDelivery(
            owner,
            sender_account_id,
            endpoint,
            ref.conversation_id,
            ref.message_id,
            ref.conversation_seq,
            transfer,
        ),
        admitted,
    )
