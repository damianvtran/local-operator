"""A single current local owner request can authorize one independent DM copy.

The model supplies two selectors, never authority. All identifiers come from
trusted host state, a fresh directory, the reservation and signed evidence.
"""

from __future__ import annotations

import asyncio
import secrets
import sqlite3
import unicodedata
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any

from local_operator.harness.owner_turn import OwnerTurnWitness, transfer_command
from local_operator.harness.types import AbortSignal, ToolContext
from local_operator.paths import config_dir
from local_operator.secrets.access import open_store
from local_operator.secrets.store import is_reserved_secret_name
from local_operator.team_bridge.client import BridgeUnreachable
from local_operator.team_bridge.host import admission_refusal, outbound_tool_fence

from . import crypto, transfer_wire, wire
from .transfer_client import Device, TransferClient
from .transfer_wire import Party, Route, TransferError, digest, domain, require, scalar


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


async def send(context: ToolContext, args: dict[str, Any], signal: AbortSignal | None) -> str:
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
    witness = owner_turn(command)
    if not (
        isinstance(witness, OwnerTurnWitness)
        and witness.ok
        and witness.entry_id
        and type(witness.admission) is int
        and witness.admission > 0
    ):
        raise TransferError("owner_request_required")

    def guard() -> None:
        if (
            context.owner_turn_witness is not owner_turn
            or owner_turn(command) != witness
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

    relay = TransferClient(client, device, guard)
    # Claim this validated entry before even the first source lookup. A failed
    # read or directory wait must not let a second call pin a replacement row.
    outbox = _Outbox(base, session, witness)
    # Bind the encrypted record at entry before any network wait. Never use
    # describe/prepare_delete here: even their metadata path opens the value.
    revision = await asyncio.to_thread(lambda: open_store(base).revision(name))
    require(revision.kind == "string")
    verifier, actor = await relay.bootstrap(base)
    account, bep = _recipient(await relay.directory(), actor, recipient)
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
    require(_recipient(await relay.directory(), actor, recipient) == (account, bep))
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
    return transfer_id
