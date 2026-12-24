"""Host-only Transfer Inbox client. No key, ticket or signing API on a tool.

Use the Bridge client's strict row guard even for the Vault relay. In particular
neither a second login for the same account nor a 401 can change the binding.
The relay takes just r; the server chooses the Gen2 function and frame.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from local_operator.team_bridge.client import RosterReadBinding, TeamBridgeClient
from local_operator.team_bridge.types import OwnerSnapshot

from . import crypto, transfer_wire, wire
from .client import unique_object, user_agent
from .transfer_wire import (
    REQUESTS,
    Delivery,
    Party,
    TransferError,
    Verifier,
    digest,
    domain,
    encode,
    require,
    scalar,
    signing_message,
)

if TYPE_CHECKING:
    from .transfer_screen import Witness

_PREFIX = "/vaults/transfers/v1/"  # TeamBridgeClient's pinned API base already includes /v1.
_BRIDGE = {
    "reserve": (
        "team device_id operation_id conversation_id source_bep "
        "target_account target_bep client_ref",
        "message_id",
    ),
    "commit": ("@ticket @pending", "@commit"),
    "delivery": (
        "team device_id conversation_id message_id",
        "@ticket @pending @commit @published @admit",
    ),
}


@dataclass(frozen=True, repr=False)
class Device:
    """Provided solely by the native sign-in broker, never by model arguments.

    check_current must raise on logout, login-incarnation change, withdrawal,
    missing capability or inaccessible signer. sign must use the same Team key.
    """

    owner: OwnerSnapshot
    activated: bytes
    login_digest: bytes
    pending_id: str
    public_key: bytes
    check_current: Callable[[], None]
    sign: Callable[[bytes], bytes]
    witness: Witness | None = None


def _json(row: Mapping[str, Any]) -> bytes:
    return json.dumps(
        {k: crypto.b64url_encode(v) if isinstance(v, bytes) else v for k, v in row.items()},
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")


def _object(raw: bytes) -> dict[str, Any]:
    result = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    require(isinstance(result, dict))
    return result


def _response(raw: bytes, fields: str, *, authority: bool) -> dict[str, Any]:
    row = _object(raw)
    # A bare Bridge response is a closed JSON object. Authority records
    # additionally require *byte-identical* compact field order, no escaping.
    if authority:
        require(_json(row) == raw and row.get("ok") is True)
        require(list(row) == ["ok", *(f[1:] for f in fields.split())])
        del row["ok"]
    require(set(row) == {f.lstrip("@") for f in fields.split()})
    for field in fields.split():
        name = field.lstrip("@")
        if field.startswith("@"):
            row[name] = crypto.b64url_decode_strict(row[name])
        scalar(field, row[name])
    return row


class _Message(Protocol):
    @property
    def conversation_id(self) -> str: ...
    @property
    def message_id(self) -> str: ...


class TransferClient:
    def __init__(self, client: TeamBridgeClient, device: Device, check: Callable[[], None]):
        self.client = client
        self.device = device
        self._check = check
        self._binding = RosterReadBinding(device.owner, self._authority)
        self.check()

    def check(self) -> None:
        # The same live account and login must still own the row when we
        # read or sign locally, not merely at adjacent HTTP boundaries.
        self.client._roster_pinned_row(self._binding)

    def _authority(self) -> None:
        pin = transfer_wire.BRIDGE_PIN
        if pin is None:
            raise TransferError("transfer_unavailable")
        owner = self.device.owner.validated()
        require(pin.api_base.startswith("https://") and owner.canonical_base_url == pin.api_base)
        require(pin.not_before <= time.time() < pin.valid_until)
        self._check()
        self.device.check_current()

    async def bootstrap(self, base: Path) -> tuple[Verifier, Party]:
        response = await self.client._authorized(
            "GET",
            "/vaults/agent/bootstrap",
            roster_binding=self._binding,
            max_response_bytes=65_536,
            accept="application/json",
            extra_headers={"User-Agent": user_agent()},
        )
        require(response.status_code == 200)
        verifier = Verifier(_object(response.content), base)
        return verifier, self.activated(verifier)

    def activated(self, verifier: Verifier) -> Party:
        d = self.device
        return verifier.verify_activated(
            d.activated,
            login_digest=d.login_digest,
            pending_id=d.pending_id,
            team=d.owner.tenant_id,
            account=d.owner.account_id,
            bep=d.owner.endpoint_id,
            pk=d.public_key,
        )

    async def _post(
        self,
        path: str,
        body: Mapping[str, Any],
        fields: str,
        *,
        authority: bool,
        guard: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        response = await self.client._authorized(
            "POST",
            _PREFIX + path,
            content=_json(body),
            roster_binding=self._binding,
            pre_http_guard=guard,
            # A proof consumes its challenge even if the reply is a 401. The
            # Bridge refresh helper can only replay identical bytes, so fail
            # closed there. A challenge request itself carries no such proof.
            refresh_on_401="challenge" not in body,
            max_response_bytes=wire.MAX_RESOLVE_RESPONSE_BYTES,
            accept="application/json",
            extra_headers={
                "Cache-Control": "no-store",
                "Content-Type": "application/json",
                "User-Agent": user_agent(),
            },
        )
        if response.status_code != 200:
            refused = TransferError("transfer_unavailable")
            # Closed local fact (an int), never the body: lets ``request`` tell
            # an Authority denial (403) of one proof apart from other failures.
            refused.http_status = response.status_code
            raise refused
        # No proxy error, header diagnostic or refusal payload escapes to the tool.
        require(
            "no-store"
            in {p.strip().lower() for p in response.headers.get("cache-control", "").split(",")}
        )
        return _response(response.content, fields, authority=authority)

    async def bridge(self, verb: str, **body: Any) -> dict[str, Any]:
        request, response = _BRIDGE[verb]
        encode(request, body)
        return await self._post("bridge/" + verb, body, response, authority=False)

    async def delivery(self, actor: Party, route: _Message) -> Delivery:
        """Untrusted input. Call Verifier.verify_delivery BEFORE generating a claim."""
        return Delivery(
            **await self.bridge(
                "delivery",
                team=actor.team,
                device_id=actor.device_id,
                conversation_id=route.conversation_id,
                message_id=route.message_id,
            )
        )

    def _sign(self, kind: str, body: bytes) -> bytes:
        self.check()
        message = signing_message(kind, body)
        signature = self.device.sign(message)
        require(crypto.verify_ed25519_strict(self.device.public_key, message, signature))
        return signature

    async def request(
        self,
        verifier: Verifier,
        actor: Party,
        role: str,
        verb: str,
        operation: str,
        *,
        before_dispatch: Callable[[], None] | None = None,
        **values: Any,
    ) -> dict[str, bytes]:
        """One challenge for exactly these typed bytes. Results still need chain verification."""
        require(
            verb in transfer_wire.ROLES[role] and values.get("operation_id", operation) == operation
        )
        require(actor.key_thumbprint == digest(self.device.public_key))
        require(not ({"team", "device_id", "challenge", "sig"} & values.keys()))
        data = {"team": actor.team, "device_id": actor.device_id, **values}
        request_hash = digest(
            domain("request/" + verb) + encode("team device_id " + REQUESTS[verb], data)
        )
        ts = int(time.time())
        ask = {
            "verb": verb,
            "team": actor.team,
            "device_id": actor.device_id,
            "operation_id": operation,
            "request_digest": request_hash,
            "ts": ts,
        }
        transcript = (
            domain("ask")
            + scalar("deployment", verifier.deployment)
            + encode("verb team device_id operation_id @request_digest #ts", ask)
        )
        challenge = (
            await self._post(
                role + "/challenge",
                {**ask, "sig": self._sign("ask", transcript)},
                "@record",
                authority=True,
            )
        )["record"]

        def guard() -> None:
            if before_dispatch is not None:
                before_dispatch()
            verifier.verify_challenge(
                challenge,
                purpose=role + "-op",
                verb=verb,
                actor=actor,
                operation_id=operation,
                request_digest=request_hash,
                ts=ts,
            )

        guard()
        proof = domain("proof") + wire.y(digest(challenge)) + wire.y(request_hash)
        try:
            return await self._post(
                role + "/" + verb,
                {**data, "challenge": challenge, "sig": self._sign("proof", proof)},
                "@record @sealed" if verb == "claim" else "@record",
                authority=True,
                guard=guard,
            )
        except TransferError as exc:
            # The Authority denied THIS signed verb after accepting its
            # challenge (the sender's own proof was good). For ``prepare`` that
            # is the recipient check: a teammate with no transfer device is
            # refused here, opaquely, before anything is posted. Record which
            # verb, so the tool can suggest the one safe next step.
            if getattr(exc, "http_status", None) == 403:
                exc.refused_at = verb
            raise

    async def directory(self) -> list[dict[str, Any]]:
        from local_operator.team_bridge.tool import DIRECTORY_MAX

        team = self.device.owner.tenant_id
        response = await self.client._authorized(
            "GET", "/messaging/directory", params={"tenant_id": team}, roster_binding=self._binding
        )
        require(response.status_code == 200)
        envelope = _object(response.content)
        data = envelope.get("result", envelope)
        members = data["members"]
        # A capped directory cannot establish uniqueness.
        require(
            isinstance(members, list)
            and len(members) < DIRECTORY_MAX
            and not data.get("next_cursor")
        )
        require(not data.get("has_more") and data.get("tenant_id", team) == team)
        return members

    async def dm(self, actor: Party, account: str, bep: str, session_id: str) -> str:
        members = [
            {"kind": "agent", "account_id": a, "endpoint_id": e}
            for a, e in ((actor.account, actor.bep), (account, bep))
        ]
        response = await self.client._authorized(
            "POST",
            "/messaging/conversations",
            roster_binding=self._binding,
            body={
                "tenant_id": actor.team,
                "kind": "dm",
                "members": members,
                "actor_endpoint_id": actor.bep,
                "origin_session_id": session_id,
            },
        )
        require(response.status_code in (200, 201))
        envelope = _object(response.content)
        data = envelope.get("result", envelope)
        view = data.get("conversation", data)
        require(
            view["kind"] == "dm"
            and not view.get("external")
            and view.get("tenant_id", actor.team) == actor.team
        )
        actual = view["members"]
        require(isinstance(actual, list) and len(actual) == 2)
        require(
            all(
                any(
                    all(m[k] == v for k, v in expected.items()) and m["state"] == "active"
                    for m in actual
                )
                for expected in members
            )
        )
        scalar("conversation_id", view["id"])
        return view["id"]
