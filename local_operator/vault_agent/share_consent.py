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

THE ORDER IS THE PROOF. On a Gen 2 vault the share challenge comes first, then
``GET /vaults/:id/readers``, then the share with that same challenge. The challenge
carries the vault's member epoch, so anyone added after it is either in the reader
answer or makes the Authority refuse the share. Asking first and getting a fresh
challenge afterwards would let that person in unseen. A refused or expired
challenge therefore repeats both steps, never one.

Only ``complete: true`` with exactly the two account ids counts; names are for the
card. Gen 1 has no such proof, so it always gets the card.

RESIDUAL: someone the vault's owner adds during or after the share can read the
item, as they could any item already there.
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
from .client import VaultClient
from .share import (
    ChallengeRefused,
    PreparedShare,
    ShareChallenge,
    SharedItem,
    open_share,
)
from .transfer import _labels, _Outbox, _recipient, owner_request_plausible
from .transfer_wire import Party, TransferError, require

logger = logging.getLogger(__name__)

# Why the operator is being asked although they already asked for this send.
NOT_CONFIRMED = "Others may also have access: the full list could not be confirmed."
NOT_CHECKED = "Could not check who else can open this vault."
BUSY = "Could not check who else can open this vault: too many checks just now."


@dataclass(frozen=True)
class Audience:
    """Who else can open the vault, and whether that is known to be everyone."""

    recipient: str
    others: tuple[str, ...] = ()
    recipient_can_read: bool = True
    proven: bool = False
    #: One plain sentence for the card when the answer is not proven.
    reason: str = ""

    @property
    def exact(self) -> bool:
        return self.proven and not self.others and self.recipient_can_read


@dataclass(frozen=True)
class OwnerRequest:
    """A verified request for this credential and person. Not yet a verdict on the vault."""

    recipient: str
    #: Account ids of the operator and the recipient: the only allowed readers.
    allowed: frozenset[str]
    #: ``{account id: label}`` from the directory. For the card, never for a decision.
    labels: dict[str, str] = field(repr=False)
    revision: SecretRevision = field(repr=False)
    session_id: str
    _spend: Callable[[], None] = field(repr=False)

    def spend(self) -> bool:
        """Use the request up. ``False`` when it changed or was already used.

        Asked again by the same call after a refused challenge, it re-checks the
        request but does not count as a second use: nothing was stored.
        """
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
    cannot leave an answered message usable. A subagent's card uses up its parents'
    current messages too: the same person answered it. Uses the transfer's outbox, so
    ``transfer`` honours it too and it survives a restart.

    ``False`` means it could not be recorded, and the caller must stop. No
    judgement is made of what the message says: host state only.
    """
    if context is None or context.owner_turn_witness is None:
        return True  # Nothing typed here can ever stand as approval.
    try:
        require(context.owner_turn_entries is not None)
        assert context.owner_turn_entries is not None
        # Empty when no run here or above holds an operator message.
        for session, entry in context.owner_turn_entries():
            require(bool(session) and bool(entry))
            try:
                asked = OwnerTurnWitness(False, entry_id=entry, reason="card")
                _Outbox(config_dir(), session, asked)
            except TransferError as exc:
                require(str(exc) == "transfer_already_attempted")
        return True
    except Exception as exc:  # noqa: BLE001 - not recorded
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

    spent = False

    def spend() -> None:
        nonlocal spent
        check()
        if not spent:
            _Outbox(base, session, witness)  # raises when this request was used before
            spent = True

    check()
    return OwnerRequest(
        recipient=recipient,
        allowed=frozenset((owner.account_id, account)),
        labels={
            row["account_id"]: row["display_label"]
            for row in members
            if isinstance(row.get("account_id"), str) and isinstance(row.get("display_label"), str)
        },
        revision=revision,
        session_id=session,
        _spend=spend,
    )


async def share_on_request(
    request: OwnerRequest,
    prepared: PreparedShare,
    send: Callable[[ShareChallenge], SharedItem],
) -> SharedItem | Audience:
    """Share with no card, or say what the card must tell the operator.

    Each step is awaited here, so a cancelled call stops before the next one, and
    the request is re-checked on the session's own loop right before the upload.
    """
    base = config_dir()
    if not prepared.gate.is_gen2:
        return await asyncio.to_thread(_unproven, request, prepared, None, NOT_CONFIRMED)
    refused: ChallengeRefused | None = None
    for _ in range(2):
        challenge = await asyncio.to_thread(open_share, base, prepared)
        audience = await asyncio.to_thread(_audience, request, prepared, challenge.client)
        if not audience.exact or not request.spend():
            return audience
        try:
            return await asyncio.to_thread(send, challenge)
        except ChallengeRefused as exc:
            refused = exc  # Nothing was stored, and the readers may have changed.
    assert refused is not None
    raise refused


async def _directory(client: Any, owner: Any) -> list[dict[str, Any]]:
    """The organization's full member list, read fresh. A partial one proves nothing."""
    from local_operator.team_bridge.tool import DIRECTORY_MAX

    data = await client.directory(owner.tenant_id, expected_account_id=owner.account_id)
    members = data["members"]
    require(isinstance(members, list) and len(members) < DIRECTORY_MAX)
    require(not data.get("next_cursor") and not data.get("has_more"))
    require(data.get("tenant_id", owner.tenant_id) == owner.tenant_id)
    return members


def _audience(request: OwnerRequest, prepared: PreparedShare, client: VaultClient) -> Audience:
    """Who the Authority says can open the vault. Call only after the challenge exists."""
    try:
        body = client.vault_readers(prepared.vault_id)
    except Exception as exc:  # noqa: BLE001 - every failure is the card
        status = getattr(exc, "status_code", None)
        logger.debug("vault_share: reader proof unavailable (status %s)", status)
        if status in (403, 404):  # Also a server from before this proof existed.
            return _unproven(request, prepared, client, NOT_CONFIRMED)
        return Audience(request.recipient, reason=BUSY if status == 429 else NOT_CHECKED)
    try:
        readers, proven = _proof(body, prepared.vault_id)
    except Exception as exc:  # noqa: BLE001 - an answer this build cannot read proves nothing
        logger.debug("vault_share: reader proof unreadable (%s)", type(exc).__name__)
        return Audience(request.recipient, reason=NOT_CHECKED)
    return Audience(
        request.recipient,
        others=tuple(request.labels.get(who, who) for who in readers if who not in request.allowed),
        recipient_can_read=request.allowed <= set(readers),
        proven=proven,
        reason="" if proven else NOT_CONFIRMED,
    )


#: The whole Gen 2 manual-vault answer. A key this build does not know may change
#: what the others mean, so anything else is not a proof.
_PROOF_KEYS = frozenset(
    {
        "audience",
        "snapshot",
        "vault_id",
        "generation",
        "complete",
        "reader_account_ids",
        "unmatched_count",
    }
)


def _proof(body: dict[str, Any], vault_id: str) -> tuple[list[str], bool]:
    """``(account ids, complete)`` from one well-formed answer about this vault."""
    require(body.keys() == _PROOF_KEYS)
    require(body["audience"] == "members" and body["snapshot"] == "point_in_time")
    require(body["vault_id"] == vault_id)
    require(type(body["generation"]) is int and body["generation"] == 2)
    readers, complete, unmatched = (
        body["reader_account_ids"],
        body["complete"],
        body["unmatched_count"],
    )
    require(isinstance(readers, list) and all(type(who) is str and who for who in readers))
    require(len(set(readers)) == len(readers))
    require(type(complete) is bool and type(unmatched) is int and unmatched >= 0)
    require(not (complete and unmatched))
    return readers, complete


def _unproven(
    request: OwnerRequest, prepared: PreparedShare, client: VaultClient | None, reason: str
) -> Audience:
    """Name the readers agent-server has on file, for the card only.

    That list can omit a live reader, so it never counts as proof.
    """
    try:
        client = client or resolve.default_client_factory(config_dir())
        require(client is not None)
        assert client is not None
        body = client.vault_detail(prepared.vault_id)
        vault, others = body["vault"], []
        require(vault["id"] == prepared.vault_id)
        require(vault["tenant_id"] == prepared.gate.tenant_id)
        for member in body["members"]:
            who, label = member["account_id"], member.get("display_label")
            require(isinstance(who, str) and bool(who))
            if who not in request.allowed:
                others.append(label if isinstance(label, str) and label.strip() else who)
        return Audience(request.recipient, others=tuple(others), reason=reason)
    except Exception as exc:  # noqa: BLE001 - the card says it is unknown
        logger.debug("vault_share: vault members unknown (%s)", type(exc).__name__)
        return Audience(request.recipient, reason=NOT_CHECKED)


__all__ = ["Audience", "OwnerRequest", "owner_request", "share_on_request", "spend_for_card"]
