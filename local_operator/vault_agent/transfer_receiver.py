"""Protected, host-only receiver for an admitted internal DM.

The connector's feed ref / hold is the durable work queue, not a second poller.
A failed or interrupted handoff must replay the signed admission before using
its sealed claim. No receipt, locator or secret travels to a session or tool.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

from local_operator.secrets import access
from local_operator.secrets import inbox as journal
from local_operator.secrets.inbox import ReceiptBinding, ReceiptState
from local_operator.secrets.session import SessionRegistration
from local_operator.team_bridge.client import TeamBridgeClient
from local_operator.team_bridge.connector.transfer import (
    TransferDelivery,
    TransferWitness,
)
from local_operator.team_bridge.store import StoreRefused
from local_operator.team_bridge.types import OwnerSnapshot

from . import crypto, inbox, wire
from .transfer_client import Device, TransferClient
from .transfer_screen import Witness, binding, route_for
from .transfer_wire import Delivery, Party, Verifier, digest, require

#: ``enqueue``'s answer: the lane outcome plus the stored ``inbox.<hex>`` name.
#: ``deleted`` means the copy was saved once and the operator has since removed
#: it, so the host must not announce (or invite use of) a name that is gone.
Outcome = tuple[Literal["queued", "duplicate", "deleted"], str]


@dataclass(frozen=True, repr=False)
class TransferHost:
    """Only the native host can supply both live capabilities. No disk fallback."""

    device: Device
    registration: SessionRegistration

    async def bind(
        self,
        base: Path,
        client: TeamBridgeClient,
        owner: OwnerSnapshot,
        designation: str,
        guard: Callable[[], None],
        allow_guard: Callable[[], None],
    ) -> Receiver:
        try:
            require(isinstance(self.device, Device) and self.device.owner == owner)
            require(isinstance(self.registration, SessionRegistration))
            require(self.registration._session_id == designation)
            await asyncio.to_thread(access._inbox_store, base, self.registration)

            def live_guard() -> None:
                guard()
                require(self.registration._session_id == designation)
                require(self.registration._inbox_snapshot(base) is not None)

            relay = TransferClient(client, self.device, live_guard)
            verifier, actor = await relay.bootstrap(base)
            relay.check()
            return Receiver(base, self, client, verifier, actor, designation, allow_guard)
        except Exception:
            raise StoreRefused("transfer_unavailable", "receiver unavailable") from None


@dataclass(frozen=True, repr=False)
class _Saved:
    release_digest: bytes


@dataclass(frozen=True, repr=False)
class Receiver:
    base: Path
    host: TransferHost
    client: TeamBridgeClient
    verifier: Verifier
    actor: Party
    designation: str
    allow_guard: Callable[[], None]

    def verified_for(self, owner: OwnerSnapshot) -> bool:
        self.host.device.check_current()
        # The connector rechecks this at admission, relay dispatch and local
        # commit. A replacement channel (even for the same PID) is not ours.
        return (
            self.host.device.owner == owner
            and self.host.registration._session_id == self.designation
            and self.host.registration._inbox_snapshot(self.base) is not None
        )

    async def prepare_admission(
        self, delivery: TransferDelivery, guard: Callable[[], None], *, admitted: bool
    ) -> TransferWitness:
        # This is the only signing boundary. The connector supplies its exact
        # allow guard, including the staged intent on a signed redrive.
        def screen() -> TransferWitness:
            require(self.verified_for(delivery.owner))
            relay = TransferClient(self.client, self.host.device, guard)
            witness = self.host.device.witness
            if type(witness) is not Witness:
                raise ValueError("screen_unavailable")
            actor, registration = self.actor, self.host.registration
            recipient = inbox.recipient_digest(
                self.verifier.deployment, actor.team, actor.principal
            )
            ready = inbox.preflight(self.base, registration, recipient)
            require(ready.state is ReceiptState.READY)
            store, _ = access._inbox_store(self.base, registration)
            return witness.confirm(relay, self.verifier, actor, delivery, store, admitted=admitted)

        try:
            return await asyncio.to_thread(screen)
        except Exception:
            raise StoreRefused("transfer_unavailable", "receiver unavailable") from None

    async def enqueue(self, delivery: TransferDelivery) -> Outcome:
        try:
            require(self.verified_for(delivery.owner))
            return await self._consume(delivery)
        except Exception:
            # A closed hold preserves the original ref without logging a relay,
            # store or device diagnostic, even on an ambiguous HTTP outcome.
            raise StoreRefused("transfer_unavailable", "receiver unavailable") from None

    async def _consume(self, hint: TransferDelivery) -> Outcome:
        actor, verifier = self.actor, self.verifier
        registration = self.host.registration
        relay = TransferClient(self.client, self.host.device, self.allow_guard)
        transfer = hint.transfer.id
        receipt = bytes.fromhex(hint.transfer.receipt_digest)
        index = inbox.binding_for(
            verifier.deployment, actor.team, actor.principal, transfer, bytes(32)
        )
        message = digest(index.recipient + wire.s(hint.message_id))

        def acknowledged_binding() -> bytes:
            # Independently recover the sealed record binding after the hub
            # history check. Neither a POST nor its callback is a claim grant.
            store, _ = access._inbox_store(self.base, registration)
            entry = journal._screen_entry(store, index.key)
            if entry is None or entry.message != message or entry.witness:
                raise ValueError("screen_unavailable")
            return entry.binding

        bound = await asyncio.to_thread(acknowledged_binding)
        relay.check()
        delivery = await relay.delivery(actor, hint)
        relay.check()
        # The recipient projection deliberately has no client_ref or revision.
        # Those are the signed reservation's fields, NOT the feed sequence.
        # Independently pin every other route field to the live admitted DM.
        commit = verifier._verify("commit", delivery.commit)
        route = route_for(actor, hint, commit["client_ref"])
        operation, revision = commit["operation_id"], commit["revision"]
        require(revision == 1)
        require(
            bound
            == binding(
                relay, hint, delivery.ticket, delivery.pending, delivery.commit, delivery.published
            )
        )

        def verify(current: Delivery) -> None:
            relay.check()
            verifier.verify_delivery(
                current,
                actor=actor,
                route=route,
                transfer_id=transfer,
                receipt_digest=receipt,
                revision=revision,
            )

        verify(delivery)

        def reserve() -> journal._Claim | ReceiptBinding:
            store, sink = access._inbox_store(self.base, registration)
            relay.check()
            key, _ = crypto.generate_ephemeral_p256_keypair()
            # A refreshed allow may have a later timestamp. Reverify it above,
            # but retry only the *original* admitted bytes and request digest.
            candidate = journal._Claim(
                *index.key,
                message,
                bound,
                os.urandom(16),
                key.private_numbers().private_value.to_bytes(32, "big"),
                delivery.admit,
            )
            with registration._inbox_redactor(self.base) as live:
                require(live is sink)
                return journal._enqueue(store, candidate, guard=relay.check)

        entry = await asyncio.to_thread(reserve)
        if isinstance(entry, ReceiptBinding):
            # The durable journal, not a second claim, recovers an interrupted
            # saved publication (including after deletion of the local copy).
            expected = entry
            result: Literal["queued", "duplicate", "deleted"] = "duplicate"
            # The receipt pins the name; whether the copy still exists is the
            # journal's recovery answer (by record identity, never by name).
            if (
                await asyncio.to_thread(inbox.recover, self.base, registration, expected)
                is ReceiptState.DELETED
            ):
                result = "deleted"
        else:
            delivery = replace(delivery, admit=entry.admit)
            key = crypto.p256_private_key_from_bytes(entry.key)
            rk = crypto.p256_public_key_bytes(key.public_key())
            claim = "vic_" + entry.nonce.hex()

            def before_claim() -> None:
                access._inbox_store(self.base, registration)
                verify(delivery)

            before_claim()
            response = await relay.request(
                verifier,
                actor,
                "resolve",
                "claim",
                operation,
                before_dispatch=before_claim,
                **asdict(delivery),
                claim_id=claim,
                rk=rk,
            )
            expected = inbox.binding_for(
                verifier.deployment,
                actor.team,
                actor.principal,
                transfer,
                digest(response["record"]),
            )
            state = await asyncio.to_thread(
                inbox.receive,
                self.base,
                registration,
                expected,
                verify=lambda: verifier.verify_release(
                    delivery,
                    actor=actor,
                    route=route,
                    transfer_id=transfer,
                    receipt_digest=receipt,
                    revision=revision,
                    claim_id=claim,
                    rk=rk,
                    released=response["record"],
                    sealed=response["sealed"],
                ),
                return_key=key,
                guard=relay.check,
            )
            require(state in (ReceiptState.SAVED, ReceiptState.ALREADY_SAVED, ReceiptState.DELETED))
            result = (
                "queued"
                if state is ReceiptState.SAVED
                else "deleted" if state is ReceiptState.DELETED else "duplicate"
            )

        async def publish(proof: bytes) -> _Saved:
            def before_saved() -> None:
                access._inbox_store(self.base, registration)
                verify(delivery)

            before_saved()
            reply = await relay.request(
                verifier,
                actor,
                "resolve",
                "saved",
                operation,
                before_dispatch=before_saved,
                released=proof,
            )
            relay.check()
            verifier.verify_saved(proof, reply["record"])
            return _Saved(digest(proof))

        relay.check()
        published = await inbox.publish_saved_async(
            self.base, registration, expected, publish=publish, guard=relay.check
        )
        require(published is ReceiptState.PUBLISHED)
        # The exact name ``journal._save`` stored (and ``_recover`` pins): a
        # digest of verified identities only, never sender-controlled copy.
        return result, expected._name()
