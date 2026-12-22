"""The operator's own typed request as the approval for one ``vault_share``.

``VAULT_SHARE_GATE`` exists because a prompt-injected agent must not move a
stored credential off this machine. When the operator personally asked for this
send, a card only repeats their question. This module decides, on the host,
whether that is what happened. It adds no trust rule of its own: provenance and
wording are ``harness.owner_turn.decide_transfer``'s, asked through the same
session witness the credential transfer uses, and the one-shot latch is the
transfer's own outbox, so one typed request moves one credential by one route.

A vault adds a question a transfer does not have. The request names one person,
but everyone who can open the vault can read the item, so the request only
stands as approval when the vault's readers are exactly the operator and that
person.

Everything here can only fall back to the card. No answer, an odd answer or an
exception is "not verified", never consent.

GEN 2 ALWAYS GETS THE CARD. There the Authority decides who can open a vault, and
agent-server only serves a copy of its member list. ``POST /vaults/:id/g2-sync``
refreshes that copy but still answers 202 when it left out a live reader it could
not match to an organization account, or one whose removal is pending, and no
field says so. ``/readers`` refuses Gen 2. So nothing this client can call proves
the list is complete, and the names on the card are "at least these". The no-card
path needs a server answer that states completeness.

RESIDUAL (Gen 1): the reader list is a point-in-time answer. The upload does not
carry it, so a member added in the moment between the read and the upload, or
later by the vault's owner, can read the item. Closing that needs a server-side
condition on ``item.create``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from local_operator.harness.owner_turn import OwnerTurnWitness, TransferSnapshot
from local_operator.harness.types import ToolContext
from local_operator.paths import config_dir
from local_operator.secrets.access import open_store
from local_operator.secrets.store import SecretRevision, is_reserved_secret_name
from local_operator.team_bridge.host import admission_refusal, outbound_tool_fence

from . import resolve
from .share import PreparedShare
from .transfer import _labels, _Outbox, _recipient, owner_request_plausible
from .transfer_wire import Party, TransferError, require

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OwnerRequest:
    """A verified request for this credential and person, and who the vault adds."""

    recipient: str
    #: Everyone else who can open the vault, or ``None`` when that is unknown.
    others: tuple[str, ...] | None
    recipient_can_read: bool
    #: Whether that list is known to be everyone. Never true for Gen 2.
    complete: bool
    revision: SecretRevision = field(repr=False)
    session_id: str
    _spend: Callable[[], None] = field(repr=False)

    @property
    def covers_audience(self) -> bool:
        return self.complete and self.others == () and self.recipient_can_read

    def spend(self) -> bool:
        """Use the request up. ``False`` when it changed or was already used."""
        try:
            self._spend()
        except Exception as exc:  # noqa: BLE001 - an unusable request is not consent
            logger.debug("vault_share: owner request not usable (%s)", type(exc).__name__)
            return False
        return True

    def read_pinned(self, name: str, base: Path) -> bytes:
        """The record the operator's request was checked against, or a refusal."""
        return open_store(base).get(
            name, expected_revision=self.revision, session_id=self.session_id
        )


def spend_for_card(context: ToolContext | None) -> bool:
    """Use up the operator's current message before a card asks about it.

    Deliberately independent of :func:`owner_request`: a call that named no
    recipient, or whose directory read failed, still puts that message's question
    to the operator. Otherwise a corrected retry could use the same message to
    skip a card they had just declined. Written before the card, not after the
    answer, so a crash, a second call made while it is open or a failed write
    cannot leave an answered message usable. Uses the transfer's outbox, so
    ``transfer`` honours it too and it survives a restart.

    ``False`` means it could not be recorded, and the caller must stop. No
    judgement is made of what the message says: host state only.
    """
    if context is None or context.owner_turn_witness is None:
        return True  # Nothing typed here can ever stand as approval.
    try:
        require(context.owner_turn_entry is not None and bool(context.session_id))
        assert context.owner_turn_entry is not None and context.session_id is not None
        entry = context.owner_turn_entry()
        require(isinstance(entry, str))
        if entry:  # Otherwise this run has no operator message to use up.
            asked = OwnerTurnWitness(False, entry_id=entry, reason="card")
            _Outbox(config_dir(), context.session_id, asked)
        return True
    except Exception as exc:  # noqa: BLE001 - not recorded, unless it already was
        if isinstance(exc, TransferError) and str(exc) == "transfer_already_attempted":
            return True
        logger.debug("vault_share: message not recorded (%s)", type(exc).__name__)
        return False


async def owner_request(
    context: ToolContext | None, prepared: PreparedShare, recipient: str | None
) -> OwnerRequest | None:
    """The operator's request for exactly this share, or ``None`` for the card."""
    # The request names ONE stored credential. A second stored secret riding
    # along as the username was never asked for, and session credentials keep
    # their own confirmation.
    if (
        context is None
        or not recipient
        or prepared.source_store != "lop_secret"
        or prepared.source_username_secret is not None
        or not callable(getattr(context.variables, "register_redaction", None))
    ):
        return None
    try:
        return await _verify(context, prepared, recipient)
    except Exception as exc:  # noqa: BLE001 - fall back to the card
        logger.debug("vault_share: owner request not verified (%s)", type(exc).__name__)
        return None


async def _verify(
    context: ToolContext, prepared: PreparedShare, recipient: str
) -> OwnerRequest | None:
    name = prepared.source_secret
    selectors = {"name": name, "recipient": recipient}
    # Local facts first: a peer, bridge, wake, job or child turn, or a latest
    # typed row that cannot be this request, costs no network call.
    if not owner_request_plausible(context, selectors):
        return None
    runtime = context.bridge_runtime
    ask = context.owner_turn_witness
    session = context.session_id
    require(runtime is not None and ask is not None and bool(session))
    assert runtime is not None and ask is not None and session is not None
    owner = runtime.owner
    base = config_dir()
    # One organization throughout: the directory that names the recipient must
    # be the one whose vault receives the credential.
    require(owner.tenant_id == prepared.gate.tenant_id)

    members = await _directory(runtime.client, owner)
    sender = SimpleNamespace(team=owner.tenant_id, account=owner.account_id, bep=owner.endpoint_id)
    account, _ = _recipient(members, cast(Party, sender), recipient)

    def stored() -> tuple[TransferSnapshot, SecretRevision]:
        # Names and descriptions only; no value is opened for the caller.
        store = open_store(base)
        records = store.list()
        snapshot = TransferSnapshot(
            name=name,
            recipient=recipient,
            labels=_labels(members),
            secrets=tuple(
                (r.name, r.description) for r in records if not is_reserved_secret_name(r.name)
            ),
            reserved=tuple(r.name for r in records if is_reserved_secret_name(r.name)),
        )
        return snapshot, store.revision(name)

    snapshot, revision = await asyncio.to_thread(stored)
    require(revision.kind == "string")
    command = f"send {name} to {recipient}'s agent"
    witness = ask(command, snapshot)

    def check() -> None:
        require(
            isinstance(witness, OwnerTurnWitness)
            and witness.ok
            and bool(witness.entry_id)
            and type(witness.admission) is int
            and witness.admission > 0
        )
        require(owner_request_plausible(context, selectors))
        require(context.owner_turn_witness is ask and ask(command, snapshot) == witness)
        require(context.bridge_runtime is runtime and runtime.owner == owner)
        require(config_dir() == base and Path(runtime.config_dir) == base)
        require(outbound_tool_fence(runtime) is None)
        require(admission_refusal(runtime, is_read=False) is None)

    def spend() -> None:
        check()
        _Outbox(base, session, witness)  # raises when this request was used before

    check()
    readers = await asyncio.to_thread(_readers, base, prepared)
    allowed = {owner.account_id, account}
    return OwnerRequest(
        recipient=recipient,
        others=(
            None
            if readers is None
            else tuple(label for who, label in readers.items() if who not in allowed)
        ),
        recipient_can_read=readers is not None and allowed <= readers.keys(),
        # Exactly Gen 1: a Gen 1 enrollment cannot upload to a Gen 2 vault (the
        # server refuses its challenge), and any other value is unproven.
        complete=readers is not None and prepared.gate.generation == 1,
        revision=revision,
        session_id=session,
        _spend=spend,
    )


async def _directory(client: Any, owner: Any) -> list[dict[str, Any]]:
    """The organization's full member list, read fresh. A partial one proves nothing."""
    from local_operator.team_bridge.tool import DIRECTORY_MAX

    data = await client.directory(owner.tenant_id, expected_account_id=owner.account_id)
    members = data["members"]
    require(isinstance(members, list) and len(members) < DIRECTORY_MAX)
    require(not data.get("next_cursor") and not data.get("has_more"))
    require(data.get("tenant_id", owner.tenant_id) == owner.tenant_id)
    return members


def _readers(base: Path, prepared: PreparedShare) -> dict[str, str] | None:
    """``{account id: label}`` for everyone who can open the vault, or ``None``.

    Only a manual vault has an explicit member list; a conversation vault's
    readers follow the conversation, so its list cannot be relied on here.
    """
    try:
        client = resolve.default_client_factory(base)
        require(client is not None)
        assert client is not None
        body = client.vault_detail(prepared.vault_id)
        vault, members = body["vault"], body["members"]
        require(vault["id"] == prepared.vault_id)
        require(vault["tenant_id"] == prepared.gate.tenant_id)
        require(vault["scope"] == "manual" and vault["state"] == "active")
        # The server's own count, so a shortened list cannot read as a small one.
        require(type(vault["member_count"]) is int and vault["member_count"] == len(members))
        readers: dict[str, str] = {}
        for member in members:
            who, label = member["account_id"], member.get("display_label")
            require(isinstance(who, str) and bool(who) and who not in readers)
            readers[who] = label if isinstance(label, str) and label.strip() else who
        return readers
    except Exception as exc:  # noqa: BLE001 - unknown readers go to the card
        logger.debug("vault_share: vault readers unknown (%s)", type(exc).__name__)
        return None


__all__ = ["OwnerRequest", "owner_request", "spend_for_card"]
