"""The operator's own request as the approval for one ``vault_share``.

``VAULT_SHARE_GATE`` exists because a prompt-injected agent must not move a
stored credential off this machine. When the operator personally asked for this
send, a card only repeats their question. This module decides, on the host,
whether that is what happened. The session's ``owner_consent_witness`` answers:
the literal/plain-language transfer witness (``harness.owner_turn.decide_transfer``)
is the fast path, and when it cannot match wording a forked judge reads the
conversation's trusted operator words (typed rows and human ask picks, see
``guardrails.provenance.consent_evidence``) and the share call itself. Every
provenance gate stays the session witness's own, so a peer, Team Bridge, wake,
job, later trigger, subagent or untrusted input never reaches the judge; and the
one-shot latch is the transfer's own outbox, so one request moves one credential
by one route.

A vault adds a question a transfer does not have. The request names one person,
but everyone who can open the vault can read the item, so the request only
stands as approval when the vault's readers are exactly the operator and that
person.

Everything here can only fall back to the card (or, with no vault named, refuse
and say what to ask). No answer, an odd answer or an exception is "not
verified", never consent.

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

SENDING TO A PERSON, WITH NO VAULT NAMED (``request_for_person``, ``send_to_person``).
Nobody picks or approves a vault here, so the operator's verified message is the only
approval there is. It is checked BEFORE the first call that could create a vault or a
grant, and there is no card to fall back to: anything unproven refuses and says what to
ask in chat. The order above still holds, and the vault must also be one nobody was ever
added to (ledger 1 in the Authority-signed challenge).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from local_operator.harness.owner_turn import (
    OwnerTurnWitness,
    TransferSnapshot,
    transfer_command,
)
from local_operator.harness.types import ToolContext
from local_operator.paths import config_dir
from local_operator.secrets.access import open_store
from local_operator.secrets.errors import SecretNotFound
from local_operator.secrets.store import SecretRevision, is_reserved_secret_name
from local_operator.team_bridge.host import admission_refusal, outbound_tool_fence

from . import auto, resolve
from .client import VaultClient
from .resolve import VaultAgentRefusal
from .share import (
    ChallengeRefused,
    PreparedShare,
    ShareChallenge,
    SharedItem,
    ShareDraft,
    bind_share,
    open_share,
)
from .transfer import (
    _labels,
    _Outbox,
    _recipient,
    owner_request_gates,
    owner_request_plausible,
)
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
    #: The recipient's account id, from the directory the request was checked against.
    account: str
    #: Account ids of the operator and the recipient: the only allowed readers.
    allowed: frozenset[str]
    #: ``{account id: label}`` from the directory. For the card, never for a decision.
    labels: dict[str, str] = field(repr=False)
    revision: SecretRevision = field(repr=False)
    session_id: str
    _spend: Callable[[], Awaitable[None]] = field(repr=False)

    async def spend(self) -> bool:
        """Use the request up. ``False`` when it changed or was already used.

        Asked again by the same call after a refused challenge, it re-checks the
        request but does not count as a second use: nothing was stored.
        """
        try:
            await self._spend()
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


class _DirectoryUnavailable(Exception):
    """The Team's member list could not be read whole, so no name in it is certain."""


async def _call_witness(ask: Any, command: str, snapshot: TransferSnapshot) -> Any:
    """One witness verdict; awaits the session's semantic callable when it is async."""
    import inspect

    result = ask(command, snapshot)
    return await result if inspect.isawaitable(result) else result


async def _verify(
    context: ToolContext, prepared: ShareDraft, recipient: str
) -> OwnerRequest | None:
    name = prepared.source_secret
    selectors = {"name": name, "recipient": recipient}
    # Local facts first: a peer, bridge, wake, job or child turn has no host
    # request shape and costs no network call. With the session's semantic
    # consent witness only the shape gates apply here (the judge decides
    # wording); the sync fallback keeps today's cheaper plausibility precheck.
    consent = getattr(context, "owner_consent_witness", None)
    use_consent = callable(consent)
    ask = consent if use_consent else context.owner_turn_witness
    if use_consent:
        if not owner_request_gates(context):
            return None
    elif not owner_request_plausible(context, selectors):
        return None
    runtime = context.bridge_runtime
    session = context.session_id
    require(runtime is not None and callable(ask) and bool(session))
    assert runtime is not None and callable(ask) and session is not None
    owner = runtime.owner
    base = config_dir()
    # One organization throughout: the directory that names the recipient must
    # be the one whose vault receives the credential.
    require(owner.tenant_id == prepared.gate.tenant_id)

    try:
        members = await _directory(runtime.client, owner)
    except Exception as exc:  # noqa: BLE001 - the type is all a caller may learn
        raise _DirectoryUnavailable from exc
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
    witness = await _call_witness(ask, command, snapshot)
    if not (isinstance(witness, OwnerTurnWitness) and witness.ok):
        return None

    async def check() -> None:
        require(
            isinstance(witness, OwnerTurnWitness)
            and witness.ok
            and bool(witness.entry_id)
            and type(witness.admission) is int
            and witness.admission > 0
        )
        require(owner_request_gates(context))
        if use_consent:
            current_consent = getattr(context, "owner_consent_witness", None)
            require(callable(current_consent) and current_consent is ask)
        else:
            require(owner_request_plausible(context, selectors))
            require(context.owner_turn_witness is ask)
        require(await _call_witness(ask, command, snapshot) == witness)
        require(context.bridge_runtime is runtime and runtime.owner == owner)
        require(config_dir() == base and Path(runtime.config_dir) == base)
        require(outbound_tool_fence(runtime) is None)
        require(admission_refusal(runtime, is_read=False) is None)

    spent = False

    async def spend() -> None:
        nonlocal spent
        await check()
        if not spent:
            _Outbox(base, session, witness)  # raises when this request was used before
            spent = True

    await check()
    return OwnerRequest(
        recipient=recipient,
        account=account,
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


async def check_who_asked(
    context: ToolContext | None, *, name: str, second_secret: str | None, recipient: str
) -> None:
    """Refuse a send this person did not ask for, from local facts only.

    Runs before anything that could reach Radient: a peer, Team Bridge, a wake, a monitor
    or a subagent must not even start this computer's setup. Every message that passes
    :func:`request_for_person` passes here; that one still decides, with the Team's
    member list and every stored credential.
    """
    if second_secret is not None:
        raise VaultAgentRefusal(
            "one_credential",
            "One request sends one credential, so nothing was sent. Pass a username that isn't "
            "secret as `username`, or ask the user to request the second credential separately.",
        )
    command = f"send {name} to {recipient}'s agent"
    if transfer_command(command) != ("transfer", name, recipient):
        # No reply could match these, so asking for one would only go in circles.
        raise VaultAgentRefusal(
            "name_not_supported",
            "Nothing was sent. The credential's name must be letters, digits and underscores, and "
            "the teammate's display name only words. Ask the user to store the credential under "
            "such a name, or to use a vault they already share with that person (pass vault_id).",
        )
    if context is None or context.bridge_runtime is None:
        raise auto.bridge_off(config_dir(), sending=True)
    if not callable(
        getattr(context.variables, "register_redaction", None)
    ) or not owner_request_gates(context):
        raise _ask_the_user(command)

    def described() -> str:
        store = open_store(config_dir())
        store.revision(name)  # Raises SecretNotFound. No value is opened.
        return next((r.description or "" for r in store.list() if r.name == name), "")

    try:
        description = await asyncio.to_thread(described)
    except SecretNotFound:
        raise _not_stored(name) from None
    except Exception as exc:  # noqa: BLE001 - closed copy; the type only
        logger.debug("vault_share: store not read (%s)", type(exc).__name__)
        raise _not_checked() from None
    # The session's witness decides whether the operator's own words ask for
    # this share, BEFORE anything that could reach Radient (device/bootstrap
    # setup runs between here and ``_verify``). ``owner_consent_witness`` is the
    # semantic judge; without it the sync witness answers on this snapshot.
    consent_ask = getattr(context, "owner_consent_witness", None)
    if callable(consent_ask):
        witness = await cast(Awaitable[Any], consent_ask(command))
    else:
        only = TransferSnapshot(
            name=name,
            recipient=recipient,
            labels=(recipient,),
            secrets=((name, description),),
        )
        witness = (
            context.owner_turn_witness(command, only)
            if context.owner_turn_witness is not None
            else None
        )
    if not (isinstance(witness, OwnerTurnWitness) and witness.ok):
        raise _ask_the_user(command)


def _ask_the_user(command: str) -> VaultAgentRefusal:
    return VaultAgentRefusal(
        "ask_the_user",
        "Nothing was sent: couldn't confirm from the conversation that the user asked for "
        "this share. Ask them which credential and which person.",
    )


def _needs_sign_in(exc: BaseException) -> bool:
    status, code, _ = resolve._code(exc)
    return status == 403 and code in resolve.SIGN_IN_CODES


def _sign_in(exc: BaseException) -> VaultAgentRefusal:
    known = resolve.refusal_for(config_dir(), exc, operation="share", native=True)
    return VaultAgentRefusal(known.code, f"Nothing was sent. {known}")


def _not_stored(name: str) -> VaultAgentRefusal:
    return VaultAgentRefusal(
        "secret_not_found",
        f"Nothing was sent: no stored credential is named {name}. Check op='list', then ask "
        "the user which one they mean. One held for this session only has to be stored first: "
        f"they can run `lop secret set {name}` in a terminal.",
    )


def _not_checked() -> VaultAgentRefusal:
    return VaultAgentRefusal(
        "not_checked",
        "Nothing was sent: the user's request couldn't be checked on this computer. Try "
        "again in a minute.",
    )


async def request_for_person(
    context: ToolContext | None, draft: ShareDraft, recipient: str
) -> OwnerRequest:
    """The operator's own request for this send, or a refusal that says what to ask.

    A turn started by a peer, Team Bridge, a wake, a monitor or a subagent ends here,
    whatever its text says: ``_verify`` asks the session who typed, not the model.
    """
    name = draft.source_secret
    await check_who_asked(
        context, name=name, second_secret=draft.source_username_secret, recipient=recipient
    )
    assert context is not None and context.bridge_runtime is not None
    runtime = context.bridge_runtime
    if runtime.owner is None or runtime.owner.tenant_id != draft.gate.tenant_id:
        raise VaultAgentRefusal(
            "wrong_team",
            "Nothing was sent: this computer's Vault device belongs to a different Team than Team "
            "Bridge. Ask the user to run `lop vault enroll` for the Team they use now.",
        )
    try:
        request = await _verify(context, draft, recipient)
    except SecretNotFound:
        raise _not_stored(name) from None
    except _DirectoryUnavailable as exc:
        if exc.__cause__ is not None and _needs_sign_in(exc.__cause__):
            raise _sign_in(exc.__cause__) from None
        raise VaultAgentRefusal(
            "directory_unavailable",
            "Nothing was sent: the Team's member list couldn't be read. Try again in a minute.",
        ) from None
    except TransferError as exc:
        if str(exc) == "recipient_unavailable":
            raise VaultAgentRefusal(
                "recipient_unavailable",
                f"Nothing was sent: no one teammate named exactly {recipient} can receive it. "
                "Check the name with `bridge` `directory`. If it is right, ask them to turn on "
                "Team Bridge in Local Operator, then try again.",
            ) from None
        raise VaultAgentRefusal(
            "bridge_unavailable",
            "Nothing was sent: Team Bridge can't act for the user in this session now. Ask them "
            "to check Team Bridge is on and signed in, then to ask again in a new session.",
        ) from None
    except Exception as exc:  # noqa: BLE001 - closed copy; the type only
        logger.debug("vault_share: request not verified (%s)", type(exc).__name__)
        raise _not_checked() from None
    if request is None:
        raise _ask_the_user(f"send {name} to {recipient}'s agent")
    return request


#: Refusals of a grant this call opened itself. Their usual advice is about approving a
#: vault in Console, which is not how this vault works.
_CHANGED_CODES = frozenset(
    {"delegation_required", "challenge_expired", "not_found", "vault_not_found", "no_access"}
)
_UNCERTAIN_CODES = frozenset(
    {
        "outcome_unknown",
        "possibly_released",
        "already_committed",
        "op_aborted",
        "op_not_recorded",
    }
)


async def send_to_person(
    request: OwnerRequest,
    draft: ShareDraft,
    ttl_seconds: int,
    send: Callable[[ShareChallenge], SharedItem],
) -> tuple[SharedItem, bool]:
    """``(item, whether the recipient's device is ready)``, or a refusal.

    Takes the verified ``OwnerRequest`` rather than an account id, so no caller can open
    a vault for someone the operator did not name.
    """
    pair = await asyncio.to_thread(
        partial(auto.open_pair, config_dir(), draft.gate, peer_account_id=request.account)
    )
    prepared = bind_share(
        replace(draft, gate=pair.gate),
        pair.grant,
        vault_id=pair.vault_id,
        ttl_seconds=min(ttl_seconds, pair.grant.max_share_ttl_seconds),
    )
    try:
        outcome = await share_on_request(request, prepared, send, pair=True)
    except VaultAgentRefusal as exc:
        if exc.code in _UNCERTAIN_CODES:
            raise VaultAgentRefusal(
                exc.code,
                "Radient Vault didn't confirm the upload, so there is nothing to pass on. If a "
                "copy was stored, only these two people can open it, and it expires by itself. "
                "Don't retry. Tell the user, and ask them to repeat the request if they still "
                "want to send it.",
            ) from None
        if exc.code == "unavailable":
            raise VaultAgentRefusal(exc.code, auto.TEMPORARY[0]) from None
        if exc.code in resolve.SIGN_IN_CODES or exc.code == "identity_required":
            raise VaultAgentRefusal(exc.code, f"Nothing was sent. {exc}") from None
        if isinstance(exc, ChallengeRefused) or exc.code in _CHANGED_CODES:
            raise VaultAgentRefusal(
                exc.code,
                "Nothing was sent: access to the vault changed while sending. Try once more. If "
                "that fails too, tell the user it wasn't sent.",
            ) from None
        raise
    if isinstance(outcome, SharedItem):
        return outcome, pair.peer_has_device
    if outcome.exact:
        raise VaultAgentRefusal(
            "request_used",
            "Nothing was sent: that request was already used. If the user wants to send it again, "
            "ask them to say so in a new message.",
        )
    if outcome.proven:
        raise VaultAgentRefusal(
            "readers_changed",
            "Nothing was sent: the vault isn't open to exactly the user and "
            f"{request.recipient}. Try once more. If that fails too, tell the user it wasn't "
            "sent.",
        )
    raise VaultAgentRefusal(
        "readers_unknown",
        "Nothing was sent: Radient couldn't confirm who can open the vault. Try again in a few "
        "minutes.",
    )


async def share_on_request(
    request: OwnerRequest,
    prepared: PreparedShare,
    send: Callable[[ShareChallenge], SharedItem],
    *,
    pair: bool = False,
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
        if pair and challenge.verified.ledger != 1:
            # Signed by the Authority: every member change moves it past 1, so this vault
            # is not the untouched two-person one the unsigned answer said it was.
            return Audience(request.recipient, recipient_can_read=False, proven=True)
        audience = await asyncio.to_thread(_audience, request, prepared, challenge.client)
        if not audience.exact or not await request.spend():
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


__all__ = [
    "Audience",
    "OwnerRequest",
    "owner_request",
    "request_for_person",
    "send_to_person",
    "share_on_request",
    "spend_for_card",
]
