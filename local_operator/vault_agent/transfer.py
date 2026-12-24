"""A single current local owner request can authorize one independent DM copy.

The model supplies two selectors, never authority. All identifiers come from
trusted host state, a fresh directory, the reservation and signed evidence.
The owner may ask in plain language ("send Ben the OpenAI key"); the session's
witness binds that row to the selectors (``harness.owner_turn.decide_transfer``).
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import sqlite3
import unicodedata
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from local_operator.harness.owner_turn import (
    REASON_PLAIN_UNVERIFIED,
    OwnerTurnWitness,
    TransferSnapshot,
    transfer_command,
)
from local_operator.harness.types import AbortSignal, ToolContext
from local_operator.paths import config_dir
from local_operator.secrets.access import open_store
from local_operator.secrets.store import is_reserved_secret_name
from local_operator.team_bridge.client import BridgeUnreachable
from local_operator.team_bridge.host import admission_refusal, outbound_tool_fence

from . import crypto, transfer_wire, wire
from .transfer_client import Device, TransferClient
from .transfer_wire import (
    Party,
    Route,
    TransferError,
    Verifier,
    digest,
    domain,
    require,
    scalar,
)

logger = logging.getLogger(__name__)

#: ``TransferError.refused_at`` (set by ``TransferClient.request``) when the
#: Authority denied ``share/prepare`` with a 403: its recipient check, which a
#: teammate without a transfer device fails. Nothing was posted by then.
PREPARE_REFUSED = "prepare"


def available(context: ToolContext | None) -> bool:
    """Local schema hint only. Dispatch independently checks the live proofs."""
    if transfer_wire.BRIDGE_PIN is None or not isinstance(context, ToolContext):
        return False
    runtime = context.bridge_runtime
    if runtime is None:
        return False
    device = getattr(runtime, "transfer_device", None)
    return (
        isinstance(device, Device)
        and not context.ancestor_session_ids
        and context.job_id is None
        and callable(context.owner_turn_witness)
        and context.variables is not None
        and bool(context.session_id)
        and runtime.session_id == context.session_id
        and device.owner == runtime.owner
    )


def owner_request_gates(context: ToolContext | None) -> bool:
    """Local shape gates for an owner-requested transfer or share (no witness call).

    The session shape ``available``/``send`` apply before any owner-turn check:
    a top-level turn (not a child), no job, a host witness callable, the runtime
    bound to this session and no Team Bridge content presented this turn. The
    share path uses these alone before the session's semantic witness decides.
    """
    if not isinstance(context, ToolContext):
        return False
    runtime = context.bridge_runtime
    return not (
        runtime is None
        or context.ancestor_session_ids
        or context.job_id is not None
        or not (
            callable(context.owner_turn_witness)
            or callable(getattr(context, "owner_consent_witness", None))
        )
        or not context.session_id
        or getattr(runtime, "session_id", None) != context.session_id
        or getattr(runtime, "bridge_input_presented", True)
    )


def owner_request_plausible(context: ToolContext | None, args: dict[str, Any]) -> bool:
    """Could this call be the operator's own send request? Local facts only.

    For remedy copy, never for authority. With no device here, ``send`` stops at
    ``available`` before any owner-turn check, so a "sign in, then ask again"
    remedy would otherwise reach a peer/bridge-driven turn, a job or a child
    session and tell it the operator asked. This applies the exact gates the
    real send would apply first, minus the device: ``available``'s session
    shape (top level, no job, a host witness, the runtime bound to this
    session), no Team Bridge content presented this turn (``guard``), and
    phase 1's witness verdict for the canonical command (``decide_transfer``:
    every provenance/taint refusal, a later trigger, or a latest typed row
    that cannot be a request for this name and person fails it). No new
    heuristic: a call failing here would also fail ``send`` before any network.
    """
    if not owner_request_gates(context):
        return False
    assert context is not None
    owner_turn = context.owner_turn_witness
    if not callable(owner_turn):
        return False
    name, recipient = args.get("name"), args.get("recipient")
    if type(name) is not str or type(recipient) is not str:
        return False
    command = f"send {name} to {recipient}'s agent"
    if transfer_command(command) != ("transfer", name, recipient) or is_reserved_secret_name(name):
        return False
    try:
        verdict = owner_turn(command)
    except Exception:  # noqa: BLE001 -- an unreadable witness is "not asked"
        logger.debug("transfer remedy: owner-turn witness unreadable", exc_info=True)
        return False
    return isinstance(verdict, OwnerTurnWitness) and (
        verdict.ok or verdict.reason == REASON_PLAIN_UNVERIFIED
    )


def _recipient(members: list[dict[str, Any]], actor: Party, recipient: str) -> tuple[str, str]:
    # Uniqueness includes disabled or invited names: silently selecting the one
    # reachable homonym would redirect a credential. Never use prefix/fuzzy match.
    def collision_key(label: str) -> str:
        # Canonically equivalent spellings can look identical to the owner.
        # Compatibility/case folding can only veto, never select a recipient.
        normalized = unicodedata.normalize("NFKC", label).strip()
        return unicodedata.normalize("NFKC", normalized.casefold())

    requested = collision_key(recipient)
    matches = []
    accounts: set[str] = set()
    endpoints: set[str] = set()
    for person in members:
        account, label = person["account_id"], person["display_label"]
        scalar("account", account)
        require(isinstance(label, str) and account not in accounts)
        accounts.add(account)
        agent = person.get("agent")
        if agent is not None:
            scalar("bep", agent["endpoint_id"])
            require(agent["endpoint_id"] not in endpoints)
            endpoints.add(agent["endpoint_id"])
        if collision_key(label) == requested:
            matches.append(person)
    if len(matches) != 1:
        raise TransferError("recipient_unavailable")
    person = matches[0]
    agent = person.get("agent")
    if not (
        person["display_label"] == recipient
        and person["bridge_enabled"] is True
        and person["bridge_state"] == "active"
        and person.get("state", "active") == "active"
        and person.get("tenant_id", actor.team) == actor.team
        and agent
        and agent["state"] == "active"
        and person["account_id"] != actor.account
        and agent["endpoint_id"] != actor.bep
    ):
        raise TransferError("recipient_unavailable")
    return person["account_id"], agent["endpoint_id"]


class _Outbox:
    """Durable one-shot latch, including across a crash or session replay.

    Store only opaque references and phase, not proofs, source names, values or
    ciphertext. An ambiguous outcome must never mint another operation. A new
    typed entry is required even when the original process died before upload.
    """

    def __init__(self, base: Path, session: str, witness: OwnerTurnWitness):
        self.path = base / "vault" / "transfer-outbox.db"
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.key = digest(wire.s(session) + wire.s(witness.entry_id))
        self.operation = "vio_" + secrets.token_hex(16)
        self.ref = secrets.token_hex(16)
        with closing(sqlite3.connect(self.path)) as db, db:
            self.path.chmod(0o600)
            db.execute(
                "CREATE TABLE IF NOT EXISTS sends (entry BLOB PRIMARY KEY, admission INTEGER, "
                "operation TEXT UNIQUE, ref TEXT UNIQUE, transfer TEXT, state TEXT)"
            )
            try:
                db.execute(
                    "INSERT INTO sends VALUES (?,?,?,?,NULL,'preparing')",
                    (self.key, witness.admission, self.operation, self.ref),
                )
            except sqlite3.IntegrityError:
                raise TransferError("transfer_already_attempted") from None

    def mark(self, transfer_id: str, state: str) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            updated = db.execute(
                "UPDATE sends SET state=?,transfer=? WHERE entry=? AND operation=? "
                "AND (transfer IS NULL OR transfer=?)",
                (state, transfer_id, self.key, self.operation, transfer_id),
            )
            require(updated.rowcount == 1)


async def send(
    context: ToolContext, args: dict[str, Any], signal: AbortSignal | None
) -> tuple[str, str]:
    """Publish one copy; return ``(transfer_id, recipient display label)``."""
    if not available(context):
        raise TransferError("transfer_unavailable")
    require(set(args) == {"op", "name", "recipient"} and args["op"] == "transfer")
    name, recipient = args["name"], args["recipient"]
    require(type(name) is str and type(recipient) is str)
    command = f"send {name} to {recipient}'s agent"
    require(
        transfer_command(command) == ("transfer", name, recipient)
        and not is_reserved_secret_name(name)
    )
    runtime = context.bridge_runtime
    if runtime is None:
        raise TransferError("transfer_unavailable")
    owner_turn = context.owner_turn_witness
    device: Device = runtime.transfer_device
    client = runtime.client
    session = context.session_id
    base = config_dir()
    sink = context.variables
    register = getattr(sink, "register_redaction", None)
    redactions = getattr(sink, "redaction_values", None)
    if not callable(register) or not callable(redactions):
        raise TransferError("transfer_unavailable")
    if owner_turn is None:
        raise TransferError("owner_request_required")

    def witnessed(verdict: object) -> bool:
        return (
            isinstance(verdict, OwnerTurnWitness)
            and verdict.ok
            and bool(verdict.entry_id)
            and type(verdict.admission) is int
            and verdict.admission > 0
        )

    # Phase 1: the exact typed command, from local facts only (no network).
    witness = owner_turn(command)
    # What every guard() re-asks and must get back unchanged. Before phase 2
    # has a witness it pins phase 1's own refusal verdict: a new taint,
    # trigger or typed row in the meantime is a change, so it refuses.
    pinned: tuple[TransferSnapshot | None, object] = (None, witness)

    def ask(snapshot: TransferSnapshot | None) -> Any:
        return owner_turn(command) if snapshot is None else owner_turn(command, snapshot)

    def guard() -> None:
        if (
            context.owner_turn_witness is not owner_turn
            or ask(pinned[0]) != pinned[1]
            or context.session_id != session
            or not available(context)
            or context.bridge_runtime is not runtime
            or runtime.client is not client
            or runtime.transfer_device is not device
            or context.variables is not sink
            or config_dir() != base
            or Path(runtime.config_dir) != base
            or runtime.bridge_input_presented
            or (signal is not None and signal.aborted)
            or outbound_tool_fence(runtime) is not None
            or admission_refusal(runtime, is_read=False) is not None
        ):
            raise TransferError("transfer_refused")

    if not witnessed(witness) and not (
        isinstance(witness, OwnerTurnWitness) and witness.reason == REASON_PLAIN_UNVERIFIED
    ):
        # A provenance/taint refusal, or a latest row that cannot be a plain
        # request for this name and person: spend no network on it.
        raise TransferError("owner_request_required")
    relay = TransferClient(client, device, guard)
    snapshot: TransferSnapshot | None = None
    members: list[dict[str, Any]] | None = None
    bootstrapped: tuple[Verifier, Party] | None = None
    if not witnessed(witness):
        # Phase 2: the operator asked in their own words. Read the directory
        # and the store listing's METADATA so the witness can bind that row to
        # exactly this credential and this person. ``list`` is the same
        # enumeration the agent's own ``secret list`` uses: names are sealed
        # with their records, so it authenticates each one inside the store,
        # but it returns, audits and logs no value. Nothing is reserved,
        # pinned or read (``get``) before the witness answers, so a refusal
        # here has moved nothing.
        bootstrapped = await relay.bootstrap(base)
        members = await relay.directory()
        records = await asyncio.to_thread(lambda: open_store(base).list())
        snapshot = TransferSnapshot(
            name=name,
            recipient=recipient,
            labels=_labels(members),
            secrets=tuple(
                (record.name, record.description)
                for record in records
                if not is_reserved_secret_name(record.name)
            ),
            reserved=tuple(
                record.name for record in records if is_reserved_secret_name(record.name)
            ),
        )
        del records
        witness = ask(snapshot)
        if not witnessed(witness):
            raise TransferError("owner_request_required")
        pinned = (snapshot, witness)
        guard()
    # Claim this validated entry before the first source lookup. A failed
    # read or directory wait must not let a second call pin a replacement row.
    outbox = _Outbox(base, session, witness)
    # Bind the encrypted record at entry before any network wait. Never use
    # describe/prepare_delete here: even their metadata path opens the value.
    revision = await asyncio.to_thread(lambda: open_store(base).revision(name))
    require(revision.kind == "string")
    verifier, actor = bootstrapped or await relay.bootstrap(base)
    # A plain-language request resolves against the SAME directory its
    # witness was decided on; the exact command reads a fresh one.
    account, bep = _recipient(
        members if members is not None else await relay.directory(), actor, recipient
    )
    op = outbox.operation
    conversation = await relay.dm(actor, account, bep, session)
    reservation = await relay.bridge(
        "reserve",
        team=actor.team,
        device_id=actor.device_id,
        operation_id=op,
        conversation_id=conversation,
        source_bep=actor.bep,
        target_account=account,
        target_bep=bep,
        client_ref=outbox.ref,
    )
    route = Route(
        actor.team,
        actor.account,
        actor.bep,
        actor.team,
        account,
        bep,
        "dm",
        conversation,
        reservation["message_id"],
        outbox.ref,
    )
    intent = {
        "operation_id": op,
        **asdict(route),
        "expires_at": verifier.transport_expiry(),
        "mode": "independent_copy",
    }
    ticket = (await relay.request(verifier, actor, "share", "prepare", op, **intent))["record"]
    transfer_id, key = verifier.upload_key(ticket, actor=actor, intent=intent)
    # A rename, rebind, homonym or withdrawal during prepare is a veto, never
    # a reason to re-resolve onto a different recipient in the same operation.
    fresh = await relay.directory()
    require(_recipient(fresh, actor, recipient) == (account, bep))
    if snapshot is not None:
        # The same holds for the plain-language binding: a new first-name
        # homonym or label now extending into the request vetoes the send.
        require(ask(replace(snapshot, labels=_labels(fresh))) == witness)
    del fresh
    outbox.mark(transfer_id, "ready")
    store = await asyncio.to_thread(open_store, base)
    relay.check()
    verifier.upload_key(ticket, actor=actor, intent=intent)
    # Keep this block synchronous with the last owner check. No model/tool
    # credential injection and no plaintext crosses an async boundary.
    value = store.get(name, expected_revision=revision, session_id=session)
    try:
        require(0 < len(value) <= wire.MAX_SECRET_VALUE_BYTES)
        text = value.decode("utf-8")
        require(bool(text.strip()))
        register(text)
        registered = redactions()
        require(isinstance(registered, list) and text.strip() in registered)
        del registered
        sealed = crypto.hpke_seal(value, key, info=domain("hpke/upload") + wire.y(digest(ticket)))
    finally:
        del value
    del text
    seal_digest = digest(sealed)

    def check_source() -> None:
        # A source may rotate or be deleted during challenge/401 waits. Check
        # the encrypted revision, without reopening the value, at each upload.
        verifier.upload_key(ticket, actor=actor, intent=intent)
        require(store is not None and store.revision(name) == revision)

    async def submit(verb: str, **fields: bytes) -> bytes:
        try:
            return (
                await relay.request(
                    verifier,
                    actor,
                    "share",
                    verb,
                    op,
                    before_dispatch=check_source if verb == "seal" else None,
                    **fields,
                )
            )["record"]
        except BridgeUnreachable:
            # A lost reply is not a failed upload. Ask for the latest signed
            # record, never re-seal; the caller verifies the exact expected link.
            return (
                await relay.request(
                    verifier, actor, "share", "status", op, id=transfer_id, operation_id=op
                )
            )["record"]

    outbox.mark(transfer_id, "uploading")
    pending = await submit("seal", ticket=ticket, sealed=sealed)
    store = None
    verifier.verify_post(route, ticket, pending, seal_digest=seal_digest)
    outbox.mark(transfer_id, "pending")
    commit = (await relay.bridge("commit", ticket=ticket, pending=pending))["commit"]
    verifier.verify_post(route, ticket, pending, seal_digest=seal_digest, commit=commit)
    outbox.mark(transfer_id, "committed")
    published = await submit("publish", ticket=ticket, pending=pending, commit=commit)
    verifier.verify_post(
        route, ticket, pending, seal_digest=seal_digest, commit=commit, published=published
    )
    outbox.mark(transfer_id, "published")
    await _notify_sent(base, session, transfer_id, name, recipient)
    return transfer_id, recipient


def _labels(members: list[dict[str, Any]]) -> tuple[str, ...]:
    # One entry per member, unfiltered: a disabled or invited homonym still
    # makes a first name ambiguous. A non-string label fails closed.
    labels = tuple(person["display_label"] for person in members)
    require(all(isinstance(label, str) for label in labels))
    return labels


async def _notify_sent(
    base: Path, session: str, transfer_id: str, name: str, recipient: str
) -> None:
    """Tell the owner what left, once; metadata only, never the value.

    No confirmation card guards a transfer, so this inbox notice is the
    owner's after-the-fact record of it. It is chrome: a failed write must not
    turn a published transfer into an error the model might "retry". The key
    is the transfer id, so a repeated write collapses into the same item.
    """

    def write() -> None:
        from local_operator.i18n.keys import cli_vault as _k
        from local_operator.i18n.text import tr
        from local_operator.notifications.store import NotificationStore

        t = tr("cli.vault")
        NotificationStore(base).notify(
            session,
            title=t(_k.transfer_sent_title()),
            body_md=t(_k.transfer_sent_body(name=name, recipient=recipient)),
            priority="normal",
            key=f"vault-transfer:{transfer_id}",
        )

    try:
        await asyncio.to_thread(write)
    except Exception:  # noqa: BLE001 -- a notice is chrome; the transfer stands
        logger.info("vault transfer: sent notice unrecorded code=notify_failed")
