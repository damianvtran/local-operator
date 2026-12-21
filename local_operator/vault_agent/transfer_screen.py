"""Recipient-only proof, before asking the app for an admission.

The local allow is the connector's guarded, persisted screening receipt for
this exact classified DM, not a verdict supplied to this module. A terminal
return closes fetch even if its reply was lost. Seal the exact witness in the
claim journal first; never sign a replacement on redrive.
"""

from __future__ import annotations

import base64
import re
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from local_operator.secrets import inbox as journal
from local_operator.secrets.store import SecretStore
from local_operator.team_bridge.connector.transfer import (
    TransferDelivery,
    TransferWitness,
)

from . import crypto, inbox
from . import transfer_tls as tls
from . import wire
from .transfer_client import Device, TransferClient, _json, _object
from .transfer_wire import (
    _PARTY,
    _ROUTE,
    Party,
    Route,
    Verifier,
    digest,
    domain,
    encode,
    require,
    scalar,
    signing_message,
)


def _response(raw: bytes, fields: str) -> dict[str, Any]:
    row = _object(raw)
    require(list(row) == ["ok", *fields.split()] and row["ok"] is True and _json(row) == raw)
    del row["ok"]
    for key in row:
        if key.endswith("_at"):
            scalar("#" + key, row[key])
        else:
            require(type(row[key]) is str)
    return row


def _enrollment_body(
    deployment: str, actor: Party, public: bytes, nonce: str, issued: int, expires: int
) -> bytes:
    require(re.fullmatch(r"vdc_[0-9a-f]{32}", nonce) is not None)
    return (
        domain("device-enroll")
        + scalar("deployment", deployment)
        + encode(_PARTY, asdict(actor))
        + wire.y(crypto.validate_ed25519_public_key(public))
        + wire.s(nonce)
        + wire.n(issued)
        + wire.n(expires)
    )


def _enroll(
    trust: tls.PrivateTrust,
    actor: Party,
    device_pk: bytes,
    sign: Callable[[bytes], bytes],
    check: Callable[[], None],
) -> tls.ScreenChannel:
    # One ephemeral TLS key per exchange. A lost enrollment reply or a later
    # attempt always starts with a fresh challenge, never a replayed proof.
    check()
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes_raw()
    require(device_pk != public and digest(device_pk) == actor.key_thumbprint)
    request = {"team": actor.team, "device_id": actor.device_id, "tls_public_key": public}
    challenge = _response(
        tls.issue(trust, "challenge", _json(request), check), "nonce issued_at expires_at"
    )
    issued, expires = challenge["issued_at"], challenge["expires_at"]

    def current() -> None:
        check()
        require(0 < issued <= time.time() < expires <= issued + 60)

    current()
    body = _enrollment_body(trust.deployment, actor, public, challenge["nonce"], issued, expires)
    message = signing_message("device-enroll", body)
    proof = sign(message)
    require(crypto.verify_ed25519_strict(device_pk, message, proof))
    data = _json(
        {
            **request,
            **challenge,
            "device_signature": proof,
            "tls_signature": key.sign(signing_message("device-tls", body)),
        }
    )
    reply = _response(tls.issue(trust, "enroll", data, current), "certificate expires_at")
    current()
    return tls.ScreenChannel(
        trust, key, crypto.b64url_decode_strict(reply["certificate"]), reply["expires_at"]
    )


def route_for(actor: Party, hint: TransferDelivery, client_ref: str) -> Route:
    return Route(
        actor.team,
        hint.sender_account_id,
        hint.sender_endpoint_id,
        actor.team,
        actor.account,
        actor.bep,
        "dm",
        hint.conversation_id,
        hint.message_id,
        client_ref,
    )


def _context(relay: TransferClient, hint: TransferDelivery) -> bytes:
    return (
        bytes.fromhex(hint.binding())
        + digest(relay.device.activated)
        + wire.n(hint.owner.credential_id)
        + wire.n(hint.owner.enrollment_generation)
    )


def binding(
    relay: TransferClient,
    hint: TransferDelivery,
    ticket: bytes,
    pending: bytes,
    commit: bytes,
    published: bytes,
) -> bytes:
    return digest(
        _context(relay, hint)
        + digest(ticket)
        + digest(pending)
        + digest(commit)
        + digest(published)
    )


def _classification(
    raw: bytes,
    device: Device,
    actor: Party,
    hint: TransferDelivery,
    deployment: str,
    leaf: str,
    pill: bytes,
    started: int,
) -> dict[str, Any]:
    """Rebuild the complete #811 acknowledgement, not a digest chosen by a peer."""
    observed = _object(raw)
    # The protected observer alone sees the release cursor, Original, native
    # session digest and Bridge membership ID. The latter two are not the local
    # credential row, login digest, LOP session ID or Authority member_inc.
    # Constrain their representations; the observer must additionally match
    # them against its live registration before committing this exact record.
    for key in ("Previous", "Session", "Original", "Nonce"):
        value = observed[key]
        require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None)
        require(value != "0" * 64)
    require(observed["Session"] != device.login_digest.hex())
    for key in ("Generation", "Position", "At", "DeliveredAt"):
        value = observed[key]
        require(type(value) is int and 0 < value < 2**63)
    require(started <= observed["DeliveredAt"] <= observed["At"] <= time.time())
    membership = observed["Recipient"]["Membership"]
    scalar("membership", membership)
    record = {
        "Deployment": deployment,
        "Generation": observed["Generation"],
        "Position": observed["Position"],
        "Previous": observed["Previous"],
        "Kind": "fetch",
        "At": observed["At"],
        "Recipient": {
            "Team": actor.team,
            "Account": actor.account,
            "BEP": actor.bep,
            "Membership": membership,
        },
        "Device": actor.device_id,
        "Session": observed["Session"],
        "Leaf": leaf,
        "Activation": digest(device.activated).hex(),
        "Original": observed["Original"],
        "Nonce": observed["Nonce"],
        "Message": hint.message_id,
        "Transfer": hint.transfer.id,
        "Receipt": hint.transfer.receipt_digest,
        "ResponsePill": digest(pill).hex(),
        "Sequence": hint.conversation_seq,
        "Revision": 1,
        "DeliveredAt": observed["DeliveredAt"],
        "HTTPStatus": 200,
        "Signature": None,
    }
    # Byte equality rejects reordered/extended objects, escaped spellings and
    # JSON true/1.0 masquerading as an integer. All strings are ASCII refs.
    require(_json(record) == raw)
    return record


def _verify_fetch(
    raw: bytes,
    relay: TransferClient,
    verifier: Verifier,
    actor: Party,
    hint: TransferDelivery,
    session_expiry: int,
) -> tuple[bytes, bytes, dict[str, str], int]:
    row = _response(raw, "ticket pending commit published nonce fetched_at expires_at")
    ticket, pending, commit, published = (
        crypto.b64url_decode_strict(row[key])
        for key in ("ticket", "pending", "commit", "published")
    )
    # The feed has no client_ref. Derive only that field from verified bytes;
    # every other route field comes from the live classification and history.
    route = route_for(actor, hint, verifier._verify("commit", commit)["client_ref"])
    post = verifier.verify_post(
        route, ticket, pending, seal_digest=None, commit=commit, published=published
    )
    require(post["target"] == actor and post["revision"] == 1 and post["id"] == hint.transfer.id)
    require(digest(pending).hex() == hint.transfer.receipt_digest)
    fetched, expires, nonce = row["fetched_at"], row["expires_at"], row["nonce"]
    require(
        post["published_issued"]
        <= fetched
        <= time.time()
        < expires
        <= min(post["commit_expires"], verifier.transport_expiry(), session_expiry)
    )
    body = (
        domain("screen")
        + wire.s(verifier.deployment)
        + b"".join(wire.y(digest(record)) for record in (ticket, pending, commit, published))
        + wire.s(post["id"])
        + wire.s(post["operation_id"])
        + encode(_ROUTE, asdict(route))
        + wire.n(1)
        + wire.s(actor.device_id)
        + wire.y(digest(relay.device.public_key))
        + scalar("nonce", nonce)
        + wire.n(fetched)
        + wire.s("allow")
        + wire.n(expires)
    )
    request = {
        "team": actor.team,
        "operation_id": post["operation_id"],
        "message_id": hint.message_id,
        "nonce": nonce,
        "decision": "allow",
    }
    return (
        binding(relay, hint, ticket, pending, commit, published),
        signing_message("screen", body),
        request,
        expires,
    )


class Witness:
    """Native capability: no caller-supplied message, key, digest or decision to sign."""

    def __init__(self, sign: Callable[[bytes], bytes]):
        self.__sign = sign
        # The issuer replaces the device's previous TLS registration on renewal.
        self._lock = threading.Lock()

    def confirm(
        self,
        relay: TransferClient,
        verifier: Verifier,
        actor: Party,
        hint: TransferDelivery,
        store: SecretStore,
        *,
        admitted: bool,
    ) -> TransferWitness:
        trust = tls.PRIVATE_TRUST
        if trust is None or trust.deployment != verifier.deployment:
            raise ValueError("screen_unavailable")

        def check() -> None:
            relay.check()
            require(relay.device.witness is self and relay.device.owner == hint.owner)
            require(relay.activated(verifier) == actor and tls.PRIVATE_TRUST is trust)

        with self._lock:
            check()
            index = inbox.binding_for(
                verifier.deployment, actor.team, actor.principal, hint.transfer.id, bytes(32)
            ).key
            message = digest(index[0] + wire.s(hint.message_id))
            context = digest(_context(relay, hint))

            def acknowledged() -> bool:
                # A prior claim or save is replayable only on already-admitted
                # history. It is never authority for another allow POST.
                entry = journal._screen_entry(store, index)
                if entry is None or entry.message != message or entry.witness:
                    raise ValueError("screen_unavailable")
                scope = entry.screen_context
                require(admitted if scope is None else scope == context)
                check()
                # Read the clock last, after journal and live-authority checks.
                # Only confirmed history needs no new time-limited allow POST.
                if not admitted:
                    deadline = entry.screen_expires_at
                    require(deadline is not None and time.time() < deadline)
                return True

            prior = journal._screen_entry(store, index)
            if prior is not None:
                require(prior.message == message)
                if not prior.witness:
                    return TransferWitness(hint, acknowledged)
            channel = _enroll(trust, actor, relay.device.public_key, self.__sign, check)
            sealed = prior.witness if prior is not None else None
            if sealed is None:
                scalar("message_id", hint.message_id)
                scalar("id", hint.transfer.id)
                scalar("#sequence", hint.conversation_seq)
                require(hint.conversation_seq > 0)
                require(re.fullmatch(r"[0-9a-f]{64}", hint.transfer.receipt_digest) is not None)
                ref = {"id": hint.transfer.id, "receipt_digest": hint.transfer.receipt_digest}
                lookup = _json({"team": actor.team, "message_id": hint.message_id, **ref})
                pill = _json({"v": 1, **ref})
                started = int(time.time())

                def acknowledge(ready: bytes) -> bytes:
                    record = _classification(
                        ready,
                        relay.device,
                        actor,
                        hint,
                        trust.deployment,
                        channel.leaf_digest,
                        pill,
                        started,
                    )
                    transcript = signing_message("classification-delivered", _json(record))
                    check()
                    require(record["At"] <= time.time() < channel.expires_at)
                    proof = self.__sign(transcript)
                    require(
                        crypto.verify_ed25519_strict(relay.device.public_key, transcript, proof)
                    )
                    # Unlike the ordinary screen request, the Go []byte member
                    # uses padded standard base64, not the Inbox base64url codec.
                    record["Signature"] = base64.b64encode(proof).decode("ascii")
                    return _json(record)

                channel.deliver(lookup, pill, acknowledge, check)
                raw = channel.post("fetch", lookup, check)
            else:
                raw = sealed[64:]

            def verified() -> tuple[bytes, bytes, dict[str, str], int]:
                check()
                return _verify_fetch(raw, relay, verifier, actor, hint, channel.expires_at)

            bound, transcript, request, expires = verified()
            if prior is None:
                check()
                signature = self.__sign(transcript)
                require(
                    crypto.verify_ed25519_strict(relay.device.public_key, transcript, signature)
                )
                prior = journal._stage_screen(store, index, message, bound, signature + raw, check)
            else:
                require(bound == prior.binding)
                assert sealed is not None
                signature = sealed[:64]
                require(
                    crypto.verify_ed25519_strict(relay.device.public_key, transcript, signature)
                )

            def dispatch() -> None:
                # Re-read trust after signing, local writer waits and TLS setup.
                require(verified() == (bound, transcript, request, expires))

            result = channel.post("return", _json({**request, "signature": signature}), dispatch)
            require(result == b'{"ok":true}')
            journal._ack_screen(store, prior, context, expires, check)
            return TransferWitness(hint, acknowledged)
