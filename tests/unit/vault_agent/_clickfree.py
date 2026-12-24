"""A fake Radient for click-free Vault, and one person's computer.

The server answers over loopback HTTP and checks every device signature. It plays the
Vault session setup v1 contract with the shared vectors' Team, people and derived ids.
Each person has their own HOME: sign-in row, Team Bridge enrollment, secret store and
Vault files are the real ones. All keys, tokens and values are synthetic.

``python -m tests.unit.vault_agent._clickfree start|tool`` runs one step as that person.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from local_operator.vault_agent import crypto, trust, wire

from ._v21_harness import FixtureAuthority

REPO = Path(__file__).parents[3]
VECTORS: dict[str, Any] = json.loads(
    (Path(__file__).parent / "vault_session_setup_v1_vectors.json").read_text(encoding="utf-8")
)
TEAM: str = VECTORS["tenant"]
#: Alice sends to Bob, whose display name is "Ola". Carol is a third member.
ACCOUNTS: dict[str, str] = {name: row["account_id"] for name, row in VECTORS["people"].items()} | {
    "carol": "cccccccc-0000-4000-8000-000000000003"
}
PRINCIPALS: dict[str, str] = {name: row["principal"] for name, row in VECTORS["people"].items()} | {
    "carol": hashlib.sha256(b"carol").hexdigest()
}
LABELS = {"alice": "Alice", "bob": "Ola", "carol": "Carol"}


def bearer(person: str) -> str:
    return "-".join(("fixture", "session", person))


def derived_eid(tenant: str, principal: str, pk32: bytes) -> str:
    text = wire.s("radient-vault-device-eid-v1") + wire.s(tenant) + wire.s(principal)
    return "vep_" + hashlib.sha256(text + wire.y(pk32)).hexdigest()[:32]


def derived_vault(tenant: str, one: str, two: str, number: int = 0) -> str:
    low, high = sorted((one, two))
    text = wire.s("radient-vault-pair-v1") + wire.s(tenant) + wire.s(low) + wire.s(high)
    return "vlt_" + hashlib.sha256(text + wire.n(number)).hexdigest()[:24]


#: Every answer of the server's three setup routes. agent-server's own test writes and checks
#: this file (radient-ml/agent-server 470f8c1c, internal/vaultintegration/testdata/). Copy it
#: again when it changes there; never edit it here. The fixture refuses only with its rows, so
#: a test can't rest on an answer Radient never gives.
ANSWERS: dict[str, list[dict[str, Any]]] = json.loads(
    (Path(__file__).parent / "vault_session_answers.json").read_text(encoding="utf-8")
)["routes"]
DEVICE, PAIR, REVOKE = (
    "/vaults/agent/device",
    "/vaults/agent/pair",
    "/vaults/agent/device/revoke",
)


def refusals(path: str) -> list[dict[str, Any]]:
    return [row for row in ANSWERS["/v1" + path] if row["status"] >= 400]


def reply(row: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    sent = {key: row[key] for key in ("code", "details") if key in row}
    return row["status"], {"error": "Refused."} | sent


def refusal(code: str | None, path: str = DEVICE, **details: Any) -> tuple[int, dict[str, Any]]:
    """The server's own answer with this code on this route."""

    for row in refusals(path):
        if row.get("code") == code and details.items() <= row.get("details", {}).items():
            return reply(row)
    raise LookupError(f"agent-server never answers {code} {details} on {path}")


class Refused(Exception):
    def __init__(self, code: str | None, status: int | None = None, **details: Any) -> None:
        """``status`` is only for the older routes, which the server's file doesn't cover."""
        super().__init__(code)
        self.code, self.status, self.details = code, status, details

    def answer(self, path: str) -> tuple[int, dict[str, Any]]:
        if self.status is not None:
            return self.status, {"code": self.code}
        return refusal(self.code, path, **self.details)


class FakeRadient:
    """agent-server and the Authority behind one loopback port."""

    def __init__(self) -> None:
        self.auth = FixtureAuthority()
        #: Whether anyone is in a Team, and whether the server has the new routes.
        self.member = True
        self.second_team = False
        #: Whose sign-ins a revoke ended.
        self.signed_out: list[str] = []
        self.old_server = False
        #: Seconds this server's clock is ahead of the computer's.
        self.skew = 0
        self.devices: dict[str, dict[str, Any]] = {}
        #: Each person's current membership; a device made under an older one is stale.
        self.tm_inc = dict.fromkeys(ACCOUNTS, 1)
        self.vaults: dict[str, dict[str, Any]] = {}
        self.grants: dict[str, dict[str, Any]] = {}
        self.items: dict[str, dict[str, Any]] = {}
        self.issued: dict[str, dict[str, Any]] = {}
        self.calls: list[str] = []
        self.wire: list[str] = []
        self.user_agents: list[tuple[str, str | None]] = []
        #: ``fail`` may answer in place of the server; ``change`` may alter its answer.
        self.fail: Callable[[str, dict[str, Any]], tuple[int, Any] | None] = lambda path, body: None
        self.change: Callable[[str, dict[str, Any]], dict[str, Any]] = lambda path, answer: answer
        radient = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                path = urlsplit(self.path).path.removeprefix("/v1")
                token = (self.headers.get("Authorization") or "").removeprefix("Bearer ")
                person = next((name for name in ACCOUNTS if bearer(name) == token), "")
                radient.user_agents.append((path, self.headers.get("User-Agent")))
                status, answer = radient.answer(person, path, raw)
                data = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _serve

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def count(self, path: str) -> int:
        return self.calls.count(path)

    def answer(self, person: str, path: str, raw: bytes) -> tuple[int, Any]:
        self.calls.append(path)
        self.wire.append(raw.decode("utf-8", "replace"))
        body = json.loads(raw or b"{}")
        if (failure := self.fail(path, body)) is not None:
            return failure
        if not person:
            return refusal("identity_required")
        try:
            return 200, self.change(path, self.serve(person, path, body))
        except Refused as refused:
            try:
                return refused.answer(path)
            except LookupError as exc:
                self.calls.append(f"FIXTURE FAULT: {exc}")
                return 500, {"code": "fixture_fault"}
        except Exception as exc:  # noqa: BLE001 - a broken fixture must show in the test
            self.calls.append(f"FIXTURE FAULT: {exc!r}")
            return 500, {"code": "fixture_fault"}

    def serve(self, person: str, path: str, body: dict[str, Any]) -> dict[str, Any]:
        now = int(time.time())
        if path == "/me/memberships":
            row = {
                "tenant_id": TEAM,
                "tenant_name": "Acme",
                "role": "member",
                "status": "active",
                "plan": {"status": "active"},
            }
            rows = [row] if self.member else []
            if self.second_team:
                rows.append(row | {"tenant_id": VECTORS["derived"]["other_tenant"]})
            return {"msg": "ok", "result": {"memberships": rows}}
        if path == "/messaging/directory":
            members = [
                {
                    "account_id": account,
                    "display_label": LABELS[name],
                    "bridge_enabled": True,
                    "bridge_state": "active",
                    "agent": {"endpoint_id": f"bep_{name}", "state": "active"},
                }
                for name, account in ACCOUNTS.items()
            ]
            return {"msg": "ok", "result": {"members": members, "tenant_id": TEAM}}
        if path == "/vaults/status":
            return {
                "api_version": "radient-vault-api-v1",
                "delegations_available": False,
                "organizations": [
                    {
                        "tenant_id": TEAM,
                        "eligible": True,
                        "tenant_state": "enabled",
                        "vault_principal": {"state": "none"},
                    }
                ],
                "custody": {
                    "generation": 2,
                    "human_auth_mode": "console_session",
                    "assertion_required": False,
                },
            }
        if path == "/vaults/agent/bootstrap":
            return self.auth.make_bootstrap(valid_until=now + 3600, beacon_valid_until=now + 600)
        if path.startswith("/vaults/agent/device") or path == "/vaults/agent/pair":
            if self.old_server:
                raise Refused(None)
            return {
                "/vaults/agent/device": self._device,
                "/vaults/agent/pair": self._pair,
                "/vaults/agent/device/revoke": self._revoke,
            }[path](person, body, now)
        if path.endswith("/readers"):
            vault_id = path.split("/")[2]
            return {
                "audience": "members",
                "snapshot": "point_in_time",
                "vault_id": vault_id,
                "generation": 2,
                "complete": True,
                "reader_account_ids": sorted(ACCOUNTS[p] for p in self.vaults[vault_id]["people"]),
                "unmatched_count": 0,
            }
        operations = {
            "/vaults/agent/challenge": self._challenge,
            "/vaults/agent/share": self._share,
            "/vaults/agent/resolve": self._resolve,
        }
        if path not in operations:
            raise Refused("not_found", 404)
        return operations[path](person, body, now)

    # -- Vault session setup v1 ----------------------------------------------------

    def _signed(self, pk32: bytes, message: bytes, body: dict[str, Any], now: int) -> None:
        if abs(now + self.skew - body["ts"]) > 60 or not crypto.verify_ed25519_strict(
            pk32, message, crypto.b64url_decode_strict(body["sig"])
        ):
            raise Refused("assertion_invalid")

    def _device(self, person: str, body: dict[str, Any], now: int) -> dict[str, Any]:
        pk32 = crypto.b64url_decode_strict(body["pk"])
        message = wire.device_enrol_sig_message(
            tenant=body["tenant_id"],
            account_id=ACCOUNTS[person],
            pk32=pk32,
            label=body["label"],
            ts_unix=body["ts"],
        )
        self._signed(pk32, message, body, now)
        eid = derived_eid(TEAM, PRINCIPALS[person], pk32)
        device = self.devices.setdefault(
            eid, {"person": person, "pk": pk32, "state": "active", "ae": 1, "row_rev": 1}
        )
        if device["state"] == "revoked":
            raise Refused("device_revoked")
        if device.get("tm_inc", self.tm_inc[person]) != self.tm_inc[person]:
            device["row_rev"] += 1
        device["tm_inc"] = self.tm_inc[person]
        fields = {
            "tenant": TEAM,
            "eid": eid,
            "state": device["state"],
            "ae": device["ae"],
            "row_rev": device["row_rev"],
            "tm_inc": device["tm_inc"],
            "pk32": pk32,
            "generation": 2,
            "floor_serial": 1,
            "krl_epoch": 1,
            "authority_time": now,
            "kid": "kid_intake_01",
        }
        signed = wire.endpoint_receipt_sig_message(**fields, domain=wire.DEVICE_RECEIPT_DOMAIN)
        receipt = {key: value for key, value in fields.items() if key != "pk32"}
        receipt["pk"] = body["pk"]
        from local_operator.vault_agent import keys

        receipt["sig"] = keys.sign_proof(self.auth.intake_seed, signed)
        return {"receipt": receipt}

    def _pair(self, person: str, body: dict[str, Any], now: int) -> dict[str, Any]:
        device = self.devices.get(body["eid"])
        if device is None or device["person"] != person:
            raise Refused("assertion_invalid")
        message = wire.pair_open_sig_message(
            tenant=body["tenant_id"],
            eid=body["eid"],
            grant_id=body["grant_id"],
            peer_account_id=body["peer_account_id"],
            vault_id=body["vault_id"],
            write=body["write"],
            ts_unix=body["ts"],
        )
        self._signed(device["pk"], message, body, now)
        if device["state"] == "revoked":
            raise Refused("device_revoked")
        if device["tm_inc"] != self.tm_inc[person]:
            raise Refused("device_stale")
        if body["grant_id"] in self.grants:
            raise Refused("op_conflict")
        if body["write"]:
            peer = next(name for name, a in ACCOUNTS.items() if a == body["peer_account_id"])
            vault_id = derived_vault(TEAM, PRINCIPALS[person], PRINCIPALS[peer])
            created = vault_id not in self.vaults
            self.vaults.setdefault(vault_id, {"people": [person, peer], "ledger": 1})
        else:
            vault_id, created = body["vault_id"], False
            if person not in self.vaults.get(vault_id, {"people": []})["people"]:
                raise Refused("pair_unavailable")
            peer = next(p for p in self.vaults[vault_id]["people"] if p != person)
        grant = {
            "id": body["grant_id"],
            "eid": body["eid"],
            "ae": device["ae"],
            "tm_inc": device["tm_inc"],
            "fingerprint": wire.key_fingerprint(device["pk"]),
            "vaults": [vault_id],
            "write": body["write"],
            "max_ttl": 604_800,
            "expires_at": now + 3600,
        }
        self.grants[body["grant_id"]] = grant
        ready = any(d["person"] == peer and d["state"] == "active" for d in self.devices.values())
        return {
            "vault_id": vault_id,
            "created": created,
            "peer_has_device": ready,
            "grant": dict(grant),
        }

    def _revoke(self, person: str, body: dict[str, Any], now: int) -> dict[str, Any]:
        """agent-server's rule: with no record of the device, only a sign-out can find out.

        ``by_hand`` is a device the Authority knows and agent-server has no record of. Every
        sign-in ends first unless the body says ``this_device``, which ends only the caller's.
        """
        if set(body) - {"tenant_id", "eid", "this_device", "confirm_sign_out"}:
            raise Refused("invalid_request")
        device = self.devices.get(body["eid"])
        if device is not None and device.get("tenant", TEAM) != body["tenant_id"]:
            device = None
        recorded = device is not None and not device.get("by_hand")
        if recorded:
            known = device is not None and device["person"] == person
        else:
            known = body.get("confirm_sign_out") is True
        if not known:
            raise Refused("not_found", reason="device_not_recorded", signed_out=False)
        self.signed_out.append(f"{person} here" if body.get("this_device") is True else person)
        if device is None or device["person"] != person:
            raise Refused("not_found", signed_out=True)
        device["state"] = "revoked"
        return {"eid": body["eid"], "state": "revoked", "signed_out": True}

    # -- the existing item operations ------------------------------------------------

    def _use(self, body: dict[str, Any], kind: str) -> dict[str, Any]:
        """The live grant this operation names, as the Authority would check it."""
        grant = self.grants.get(body["delegation"])
        if (
            grant is None
            or grant["vaults"] != [body["vault"]]
            or grant["eid"] != body["eid"]
            or grant["write"] is not (kind == "share")
            or self.devices[body["eid"]]["state"] != "active"
        ):
            raise Refused("delegation_required", 403)
        return grant

    def _challenge(self, person: str, body: dict[str, Any], now: int) -> dict[str, Any]:
        self._use(body, body["op_kind"])
        challenge = f"vch_{len(self.issued) + 1:032x}"
        ledger = self.vaults[body["vault"]]["ledger"]
        self.issued[challenge] = {"exp": now + 60, "ledger": ledger}
        return self.auth.sign_challenge(
            challenge_id=challenge,
            op_kind=body["op_kind"],
            tenant=TEAM,
            vault=body["vault"],
            ledger=ledger,
            eid=body["eid"],
            ae=self.devices[body["eid"]]["ae"],
            exp_unix=now + 60,
        )

    def _context(self, body: dict[str, Any]) -> dict[str, Any]:
        issued = self.issued[body["challenge"]]
        if issued["ledger"] != self.vaults[body["vault"]]["ledger"]:
            raise Refused("delegation_required", 403)
        return {
            "tenant": TEAM,
            "vault": body["vault"],
            "eid": body["eid"],
            "ae": body["ae"],
            "delegation_id": body["delegation"],
            "challenge_id": body["challenge"],
            "ledger": int(body["ledger"]),
            "de_epoch": 0,
            "dg_epoch": 0,
            "generation": 2,
            "floor_serial": body["floor_serial"],
            "krl_epoch": body["krl_epoch"],
            "challenge_exp": issued["exp"],
        }

    def _share(self, person: str, body: dict[str, Any], now: int) -> dict[str, Any]:
        self._use(body, "share")
        ctx = wire.ctx_share(
            **self._context(body),
            recipient_pk_sec1=self.auth.share_pk_sec1,
            kind=body["kind"],
            ttl=body["ttl"],
            op_id=body["op"],
        )
        opened = crypto.hpke_open(
            crypto.b64url_decode_strict(body["sealed"]),
            self.auth.share_priv,
            info=wire.info_share(ctx),
        )
        inner = wire.decode_share_inner(opened)
        item = f"vit_{len(self.items) + 1:024x}"
        self.items[item] = {
            "vault": body["vault"],
            "inner": inner,
            "kind": body["kind"],
            "ttl": body["ttl"],
            "expires": now + body["ttl"],
        }
        return self.auth.sign_share_receipt(
            ctx=ctx,
            op_id=body["op"],
            item_id=item,
            value_mac_bytes=inner.value_mac_bytes,
            expires_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now + body["ttl"])),
            authority_time=now,
        )

    def _resolve(self, person: str, body: dict[str, Any], now: int) -> dict[str, Any]:
        self._use(body, "resolve")
        held = self.items.get(body["item"])
        if held is None or held["vault"] != body["vault"]:
            raise Refused("not_found", 404)
        public = crypto.b64url_decode_strict(body["rk"])
        digest_for = partial(wire.resolve_req_digest, rk_sec1=public)
        digest = digest_for(
            op_id=body["op"],
            challenge_id=body["challenge"],
            ledger=int(body["ledger"]),
            vault=body["vault"],
            item=body["item"],
            delegation_id=body["delegation"],
            eid=body["eid"],
            ae=body["ae"],
            krl_epoch=body["krl_epoch"],
            floor_serial=body["floor_serial"],
            ts_unix=body["ts"],
        )
        ctx = wire.ctx_resolve(
            rk_sec1=public,
            item=body["item"],
            req_digest=digest,
            **self._context(body),
        )
        return self.auth.sign_resolve_response(
            ctx=ctx,
            op_id=body["op"],
            item_id=body["item"],
            kind=held["kind"],
            rk_sec1=public,
            name=held["inner"].name,
            value=held["inner"].value.decode(),
            username=(held["inner"].username or b"").decode(),
            expires_at_unix=held["expires"],
            authority_time=now,
        )


# -- one person's computer ---------------------------------------------------------


def make_home(home: Path, person: str, url: str, *, bridge: bool = True) -> Path:
    """A HOME signed in to Radient. Returns its config directory."""

    from local_operator.providers.auth_store import AuthStore

    root = home / "config"
    root.mkdir(parents=True)
    store = AuthStore(root / "auth.db", config_dir=root)
    try:
        row: dict[str, Any] = {"type": "oauth", "account_id": ACCOUNTS[person]}
        row["access"] = bearer(person)
        row["expires"] = int(time.time() * 1000) + 3_600_000
        store.upsert_credential("radient", row)
    finally:
        store.close()
    if bridge:
        turn_bridge_on(root, person, url)
    return root


def sign_in(root: Path, person: str) -> None:
    """The person runs ``lop login radient`` again."""

    _store_sign_in(root, person, authorized_at=time.time_ns())


def refresh_token(root: Path, person: str) -> None:
    """The app refreshes the bearer, as it does about every hour. Not a new sign-in."""

    _store_sign_in(root, person, expires=int(time.time() * 1000) + 7_200_000)


def _store_sign_in(root: Path, person: str, **changes: Any) -> None:
    from local_operator.providers.auth_store import AuthStore

    store = AuthStore(root / "auth.db", config_dir=root)
    try:
        held = store.list_credentials("radient")
        row = dict(held[0].data) if held else {"type": "oauth", "account_id": ACCOUNTS[person]}
        store.upsert_credential("radient", row | {"access": bearer(person)} | changes)
    finally:
        store.close()


def set_bridge_switch(root: Path, on: bool) -> None:
    from local_operator import settings_io
    from local_operator.config import ConfigManager

    enabled = settings_io.BY_KEY["team_bridge.enabled"]
    settings_io.write_setting(ConfigManager(root), enabled, on)


def turn_bridge_on(root: Path, person: str, url: str) -> None:
    """What choosing Enable in the app commits on this computer.

    The caller replaces ``sync_connector_service``: it would install a real service.
    """

    from local_operator.providers.auth_store import AuthStore
    from local_operator.team_bridge.connector import enrollment
    from local_operator.team_bridge.store import OwnerReceipt, OwnerSnapshot, Store

    store = AuthStore(root / "auth.db", config_dir=root)
    try:
        signed_in = store.current_local_oauth_credential("radient", allow_refresh=True)
    finally:
        store.close()
    assert signed_in is not None
    endpoint = f"bep_{person}"
    owner = OwnerSnapshot(signed_in.id, ACCOUNTS[person], TEAM, endpoint, url, 1)
    receipt = OwnerReceipt("bridge_consent_v2", endpoint)
    set_bridge_switch(root, True)
    if (root / "hub").exists():
        enrollment.commit_consent_and_designation(
            owner, receipt, cos_session_id=None, config_dir=root
        )
    else:
        Store(root).commit_enrollment(owner, receipt)


def home_env(root: Path, url: str) -> dict[str, str]:
    """This person's environment only: nothing of the machine running the test."""

    dropped = ("LOP_", "LOCAL_OPERATOR_", "RADIENT_", "SSH_", "PYTEST_", "XPC_")
    return {key: value for key, value in os.environ.items() if not key.startswith(dropped)} | {
        "HOME": str(root.parent),
        "PYTHONPATH": str(REPO),
        "LOCAL_OPERATOR_CONFIG_DIR": str(root),
        "RADIENT_API_BASE_URL": url,
        "RADIENT_ORG_ALLOW_NONCANONICAL_BASE": "1",
        "NO_PROXY": "127.0.0.1",
    }


def run(root: Path, url: str, *command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", *command],
        cwd=root.parent,
        env=home_env(root, url),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=90,
    )


async def call_tool(
    args: dict[str, Any],
    *rows: Any,
    arrange: Callable[[Any, Any], None] = lambda session, context: None,
) -> Any:
    """The ``secret`` tool in a real session on this computer that just received ``rows``.

    Text rows are typed by the person. Anything else is the message it claims to be.
    """

    from local_operator.config import ConfigManager
    from local_operator.harness.types import AbortSignal, Message, ToolContext
    from local_operator.paths import config_dir
    from local_operator.session.session import _APPROVAL_RUN
    from local_operator.team_bridge.host import bridge_runtime_for_session
    from local_operator.tools.secret_tool import build_secret_tool
    from local_operator.variables import VariableStore
    from tests.unit.team_bridge.test_channel_rename_owner_turn import _session

    root = config_dir()
    session = _session(root.parent)
    runtime = bridge_runtime_for_session(
        config_manager=ConfigManager(root), session_id="s_operator"
    )
    if runtime is not None:
        runtime.admission = "admitted"

    async def card(title: str, *_: Any) -> bool:
        raise AssertionError(f"the person was asked: {title}")

    context = ToolContext(
        bridge_runtime=runtime,
        session_id="s_operator",
        owner_turn_witness=session.owner_turn_witness,
        owner_turn_entries=session.owner_turn_entries,
        variables=VariableStore(),
        person_approval=card,
        request_approval=card,
    )
    for row in rows:
        if isinstance(row, str):
            row = Message.user(row)
            session._admit_owner_turn_input(row, input_surface="desktop")
        session._note_run_input(row)
    arrange(session, context)
    origin = _APPROVAL_RUN.set((session, None))
    try:
        tool = build_secret_tool(context)
        assert tool is not None and tool.execute is not None
        return await tool.execute("call", args, AbortSignal(), None, context)
    finally:
        _APPROVAL_RUN.reset(origin)
        await session.dispose()


def start(root: Path) -> None:
    """What the background service does when it starts."""

    from local_operator.hub_org import enrol

    enrol.on_boundary(root, "daemon-start", background=False)


def main() -> int:
    anchor = FixtureAuthority().anchor()
    trust.TrustAnchor.default = classmethod(lambda cls: anchor)  # type: ignore[assignment]
    if sys.argv[1] == "start":
        start(Path(os.environ["LOCAL_OPERATOR_CONFIG_DIR"]))
        return 0
    result = asyncio.run(call_tool(json.loads(sys.argv[2]), *sys.argv[3:]))
    print(result.text)
    return int(bool(result.is_error))


if __name__ == "__main__":
    sys.exit(main())
