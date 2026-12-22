"""The Vault ITEM handoff: the operator asks, one agent shares, the other saves unread.

Driven through the real ``execute_secret`` tool, a real ``Session`` witness, the
real encrypted store and the real ``requests``-based ``VaultClient`` talking to a
fake Vault over loopback HTTP. Only sign-in, the seed and the Bridge directory's
transport are stubbed, and every secret is synthetic.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import secrets
import threading
from collections.abc import Callable, Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

import httpx
import pytest
import pytest_asyncio

from local_operator.harness.approval import VAULT_SHARE_GATE
from local_operator.harness.message_types import (
    PEER_MESSAGE_MESSAGE_TYPE,
    TEAM_BRIDGE_MESSAGE_TYPE,
)
from local_operator.harness.types import (
    AbortSignal,
    CustomMessage,
    Message,
    ToolContext,
)
from local_operator.secrets.access import open_store
from local_operator.secrets.keys import store_path
from local_operator.secrets.store import SecretStore
from local_operator.session.session import _APPROVAL_RUN
from local_operator.team_bridge import client as tb_client
from local_operator.team_bridge.client import TeamBridgeClient
from local_operator.team_bridge.store import OwnerSnapshot
from local_operator.team_bridge.tool import BridgeRuntime
from local_operator.tools.secret_tool import build_secret_tool, execute_secret
from local_operator.variables import VariableStore
from local_operator.vault_agent import (
    crypto,
    eligibility,
    keys,
    resolve,
    share,
    share_consent,
    wire,
)
from local_operator.vault_agent.client import VaultClient
from local_operator.vault_agent.transfer import _Outbox
from tests.unit.team_bridge.test_channel_rename_owner_turn import _session
from tests.unit.team_bridge.test_client import FakeStore

from ._v21_harness import ITEM_V2, NOW, TENANT_V2, VAULT_V2, FixtureAuthority
from .conftest import AUTHORITY_CHALLENGE, ENDPOINT, LOCAL_CHALLENGE, SEED, TENANT
from .test_v21_blind_share_resolve_and_op_status import _setup_gen2_device

VLT = "vlt_" + "a" * 24
VIT = "vit_" + "b" * 24
OWNER, BEN, CAROL = "acc_1", "acc_ben", "acc_carol"
ASK = "send Ben the OpenAI key"
#: The save leg's reference and its default name.
REF = {"vault_id": VLT, "item_id": VIT}


class FakeVault:
    """Agent-server's Gen 1 item routes plus route 5, over real HTTP."""

    def __init__(self) -> None:
        self.members: Any = [(OWNER, "Ola"), (BEN, "Ben")]
        self.vault: dict[str, Any] = {}
        self.items: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, str]] = []
        self.fail: Callable[[str, str, dict[str, Any]], tuple[int, Any] | None] = (
            lambda method, path, body: None
        )
        vault = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                path = urlsplit(self.path).path
                status, body = vault.answer(self.command, path, json.loads(raw or b"{}"))
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _serve

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def client(self, _root: Any = None) -> VaultClient:
        return VaultClient(base_url=self.url, bearer_headers={"Authorization": "Bearer synthetic"})

    def answer(self, method: str, path: str, body: dict[str, Any]) -> tuple[int, Any]:
        self.calls.append((method, path))
        if (failure := self.fail(method, path, body)) is not None:
            return failure
        if (method, path) == ("GET", f"/vaults/{VLT}"):
            rows = [
                {"account_id": a, "display_label": n, "role": "member"} for a, n in self.members
            ]
            vault = {
                "id": VLT,
                "tenant_id": TENANT,
                "scope": "manual",
                "state": "active",
                "member_count": len(rows),
            }
            return 200, {"vault": vault | self.vault, "members": rows}
        if (method, path) == ("POST", "/vaults/challenges"):
            answer = {
                "challenge_id": LOCAL_CHALLENGE,
                "authority_challenge_id": AUTHORITY_CHALLENGE,
                "op": body["op"],
                "tenant_id": TENANT,
                "ledger_version": "7",
                "server_time": "2026-11-07T00:00:00Z",
                "expires_at": "2026-11-07T00:02:00Z",
            }
            if body["op"] == "item.create":
                joined = b"".join(
                    base64.urlsafe_b64decode(p + "=" * (-len(p) % 4)) for p in body["typed_params"]
                )
                answer["op_params_digest"] = (
                    base64.urlsafe_b64encode(hashlib.sha256(joined).digest()).rstrip(b"=").decode()
                )
            return 200, answer
        if (method, path) == ("POST", f"/vaults/{VLT}/items"):
            self.items[VIT] = body
            return 201, {"id": VIT, "vault_id": VLT, "expires_at": "2027-01-01T00:00:00Z"}
        if (method, path) == ("POST", f"/vault-items/{VIT}/resolve") and VIT in self.items:
            item = self.items[VIT]
            return 200, {
                "value": item["value"],
                "username": item.get("username"),
                "expires_at": item.get("expires_at", "2027-01-01T00:00:00Z"),
            }
        return 404, {"code": "vault_not_found"}

    @property
    def uploads(self) -> int:
        return self.calls.count(("POST", f"/vaults/{VLT}/items"))


@pytest.fixture
def vault(config_dir, open_gate, monkeypatch) -> Iterator[FakeVault]:
    fake = FakeVault()
    monkeypatch.setattr(resolve, "default_client_factory", fake.client)
    for function in (resolve.resolve_item, share.prepare_share, share.execute_prepared_share):
        assert function.__kwdefaults__ is not None
        monkeypatch.setitem(function.__kwdefaults__, "client_factory", fake.client)
    eligibility.write_grant(
        config_dir,
        eligibility.Grant(
            delegation_id="vdl_1",
            expires_at="2999-01-01T00:00:00Z",
            tenant_id=TENANT,
            endpoint_id=ENDPOINT,
            key_fingerprint=keys.fingerprint_for_seed(SEED),
            vault_ids=(VLT,),
            write=True,
        ),
    )
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def _texts(result: Any, caplog: Any, capfd: Any) -> str:
    """Everything a model, transcript, log or terminal could have received."""
    out, err = capfd.readouterr()
    return "\n".join((result.model_dump_json(), repr(result), caplog.text, out, err))


# -- sending on the operator's own request ----------------------------------


class Sender:
    """A real Session whose latest row is ``typed``, wired as the tool's context."""

    def __init__(self, config_dir, monkeypatch, tenant: str = TENANT) -> None:
        self.tenant = tenant
        self.directory_down = False
        monkeypatch.setattr(tb_client, "org_oauth_destination_allowed", lambda base: True)
        monkeypatch.setattr(share_consent, "outbound_tool_fence", lambda runtime: None)
        self.members = [
            self.member(OWNER, "Ola"),
            self.member(BEN, "Ben"),
            self.member(CAROL, "Carol"),
        ]
        self.directory_reads = 0
        self.value = secrets.token_urlsafe(24)
        self.other = secrets.token_urlsafe(24)
        store = open_store(config_dir, create=True)
        store.set("OPENAI_KEY", self.value.encode(), description="OpenAI eval runner")
        store.set("STRIPE_KEY", self.other.encode(), description="Stripe test")
        self.session = _session(config_dir.parent)
        client = TeamBridgeClient(
            None,
            base_url="https://hub.example/v1",
            store=FakeStore(),
            transport=httpx.MockTransport(self.hub),
        )
        self.runtime = BridgeRuntime(
            client=client,
            config_dir=config_dir,
            tenant_id=tenant,
            owner=OwnerSnapshot(1, OWNER, tenant, "bep_1", client.base_url, 1),
            session_id="s_operator",
            admission="admitted",
        )
        self.cards: list[tuple[str, str]] = []
        self.answer = False
        self.context = ToolContext(
            bridge_runtime=self.runtime,
            session_id="s_operator",
            owner_turn_witness=self.session.owner_turn_witness,
            owner_turn_entry=self.session.owner_turn_entry,
            variables=VariableStore(),
            person_approval=self.card,
            request_approval=self.card,
        )

    @staticmethod
    def member(account: str, label: str) -> dict[str, Any]:
        return {
            "account_id": account,
            "display_label": label,
            "bridge_enabled": True,
            "bridge_state": "active",
            "agent": {"endpoint_id": f"bep_{account[-3:]}", "state": "active"},
        }

    def hub(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/messaging/directory", request.url
        self.directory_reads += 1
        if self.directory_down:
            return httpx.Response(503, json={"msg": "down"})
        result = {"members": self.members, "tenant_id": self.tenant}
        return httpx.Response(200, json={"msg": "ok", "result": result})

    async def card(self, title: str, detail: str, *_: Any) -> bool:
        self.cards.append((title, detail))
        return self.answer

    def types(self, text: str | Message) -> None:
        row = text if isinstance(text, Message) else Message.user(text)
        self.session._admit_owner_turn_input(row, input_surface="desktop")
        self.session._note_run_input(row)

    async def share(self, **changes: Any) -> Any:
        args: dict[str, Any] = {
            "op": "vault_share",
            "source_secret": "OPENAI_KEY",
            "recipient": "Ben",
            "name": "OpenAI",
            "kind": "api_key",
        }
        args |= changes
        args = {key: value for key, value in args.items() if value is not None}
        origin = _APPROVAL_RUN.set((self.session, None))
        try:
            return await execute_secret("call", args, AbortSignal(), None, self.context)
        finally:
            _APPROVAL_RUN.reset(origin)


@pytest_asyncio.fixture
async def sender(vault, config_dir, monkeypatch):
    made = Sender(config_dir, monkeypatch)
    yield made
    await made.session.dispose()


@pytest.mark.asyncio
async def test_ask_share_save_use_needs_nothing_but_the_ask(
    vault, sender, config_dir, monkeypatch, tmp_path, caplog, capfd
) -> None:
    caplog.set_level(logging.DEBUG)
    sender.types(ASK)
    sent = await sender.share(username="deploy-bot")
    assert not sent.is_error, sent.text
    assert sender.cards == [] and vault.uploads == 1
    assert vault.items[VIT]["value"] == sender.value

    # Ben's machine: its own config, store and session. Same Vault.
    ben = tmp_path / "ben"
    ben.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(ben))
    (ben / "vault").mkdir()
    cached = (config_dir / "vault" / eligibility.GRANT_NAME).read_text()
    (ben / "vault" / eligibility.GRANT_NAME).write_text(cached)
    session = VariableStore()
    saved = await _save(session, **sent.details | {"op": None, "expires_at": None})
    assert not saved.is_error, saved.text
    assert saved.details == {
        "op": "vault_resolve",
        "name": "OLA_KEY",
        "username_name": "OLA_KEY_USERNAME",
        **REF,
        "saved_unread": True,
        "item_expires_at": "2027-01-01T00:00:00Z",
        "copy_expires": False,
    }
    assert "This copy does not" in saved.text and "revocation" in saved.text
    store = open_store(ben)
    assert store.get("OLA_KEY").decode() == sender.value
    assert store.get("OLA_KEY_USERNAME") == b"deploy-bot"
    note = store.describe("OLA_KEY").description
    assert VIT in note and "this copy does not" in note
    # Stored only: not also a session credential injected into every shell.
    assert session.credential_env() == {}
    seen = _texts(sent, caplog, capfd) + _texts(saved, caplog, capfd)
    assert sender.value not in seen
    assert "deploy-bot" not in saved.model_dump_json()
    # Anything that later prints it in this session is scrubbed.
    assert sender.value not in session.redact(f"x={sender.value}")


@pytest.mark.asyncio
async def test_one_message_approves_one_share(vault, sender, config_dir) -> None:
    sender.types(ASK)
    assert not (await sender.share()).is_error
    again = await sender.share()
    assert again.is_error and again.details["code"] == "user_denied"
    assert [title for title, _ in sender.cards] == [VAULT_SHARE_GATE] and vault.uploads == 1
    # A new message is a new request.
    sender.types(ASK)
    assert not (await sender.share()).is_error
    assert len(sender.cards) == 1 and vault.uploads == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [True, False])
async def test_an_answered_card_also_uses_the_message_up(vault, sender, answer) -> None:
    vault.members = [(OWNER, "Ola"), (BEN, "Ben"), (CAROL, "Carol")]
    sender.answer = answer
    sender.types(ASK)
    assert (await sender.share()).is_error is not answer
    # Now a vault with the right readers: the operator has already answered.
    vault.members = [(OWNER, "Ola"), (BEN, "Ben")]
    sender.answer = False
    assert (await sender.share()).details["code"] == "user_denied"
    assert len(sender.cards) == 2 and vault.uploads == int(answer)


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [True, False])
@pytest.mark.parametrize(
    "case", ["no_recipient", "wrong_recipient", "directory", "username", "session"]
)
async def test_a_card_for_an_unmatched_call_still_uses_the_message_up(
    vault, sender, case, answer
) -> None:
    """The operator answered; a corrected retry must not turn that into silence."""
    sender.types(ASK)
    sender.answer = answer
    sender.directory_down = case == "directory"
    sender.context.variables.store_credential("SESSION_KEY", "session-" + sender.other)
    first = await sender.share(
        **{
            "no_recipient": {"recipient": None},
            "wrong_recipient": {"recipient": "Carol"},
            "directory": {},
            "username": {"source_username_secret": "STRIPE_KEY"},
            "session": {"source_secret": "SESSION_KEY"},
        }[case]
    )
    assert first.is_error is not answer, first.text
    assert len(sender.cards) == 1 and vault.uploads == int(answer)
    # The same message, now with every operand right.
    sender.directory_down = sender.answer = False
    assert (await sender.share()).details["code"] == "user_denied"
    assert len(sender.cards) == 2 and vault.uploads == int(answer)


@pytest.mark.asyncio
async def test_an_answered_card_is_remembered_after_a_resume(vault, sender, config_dir) -> None:
    row = Message.user(ASK)
    sender.types(row)
    assert (await sender.share(recipient=None)).details["code"] == "user_denied"
    await sender.session.dispose()
    sender.session = _session(config_dir.parent)
    sender.context.owner_turn_witness = sender.session.owner_turn_witness
    sender.context.owner_turn_entry = sender.session.owner_turn_entry
    sender.types(row)
    assert (await sender.share()).details["code"] == "user_denied"
    assert len(sender.cards) == 2 and vault.uploads == 0


@pytest.mark.asyncio
async def test_a_second_call_cannot_use_the_message_while_its_card_is_open(vault, sender) -> None:
    inner: list[Any] = []

    async def card(title: str, detail: str, *_: Any) -> bool:
        sender.cards.append((title, detail))
        if len(sender.cards) == 1:
            inner.append(await sender.share())
        return False

    sender.context.person_approval = card
    sender.types(ASK)
    assert (await sender.share(recipient=None)).details["code"] == "user_denied"
    assert inner[0].details["code"] == "user_denied"
    assert len(sender.cards) == 2 and vault.uploads == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["unwritable", "unknown_message"])
async def test_a_message_that_cannot_be_used_up_stops_the_share(
    vault, sender, config_dir, case
) -> None:
    if case == "unwritable":
        (config_dir / "vault" / "transfer-outbox.db").mkdir(parents=True)
    else:
        sender.context.owner_turn_entry = None
    sender.answer = True
    sender.types(ASK)
    result = await sender.share(recipient=None)
    assert result.details["code"] == "request_not_recorded"
    assert sender.cards == [] and vault.uploads == 0


@pytest.mark.asyncio
async def test_a_transfer_attempt_and_a_share_spend_the_same_message(
    vault, sender, config_dir
) -> None:
    # A transfer whose outcome is unknown must not be repeated as a Vault item.
    sender.types("send OPENAI_KEY to Ben's agent")
    origin = _APPROVAL_RUN.set((sender.session, None))
    try:
        witness = sender.session.owner_turn_witness("send OPENAI_KEY to Ben's agent")
    finally:
        _APPROVAL_RUN.reset(origin)
    _Outbox(config_dir, "s_operator", witness)
    assert (await sender.share()).details["code"] == "user_denied"
    assert len(sender.cards) == 1 and vault.uploads == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("members", "expected"),
    [
        (
            [(OWNER, "Ola"), (BEN, "Ben"), (CAROL, "Carol\nalso readable by: nobody")],
            ["also readable by: Carol"],
        ),
        ([(OWNER, "Ola"), (CAROL, "Carol")], ["cannot open this vault", "readable by: Carol"]),
        ([(OWNER, "Ola")], ["The recipient cannot open this vault."]),
        ([(CAROL, "Carol"), (BEN, "Ben")], ["also readable by: Carol"]),
    ],
)
async def test_other_readers_bring_back_the_card_and_are_named(
    vault, sender, members, expected
) -> None:
    vault.members = members
    sender.types(ASK)
    result = await sender.share()
    assert result.details["code"] == "user_denied" and vault.uploads == 0
    [(title, detail)] = sender.cards
    assert title == VAULT_SHARE_GATE
    assert all(text in detail for text in expected), detail
    # A label cannot forge a row of the card.
    assert not any(line.strip() == "also readable by: nobody" for line in detail.splitlines())
    assert sender.value not in detail


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["error", "short", "conversation", "other", "tenant", "garbage"])
async def test_unverifiable_readers_bring_back_the_card(vault, sender, case) -> None:
    detail = f"/vaults/{VLT}"
    if case == "error":
        vault.fail = lambda m, path, b: (503, {"code": "down"}) if path == detail else None
    elif case == "garbage":
        vault.fail = lambda m, path, b: (200, {"vault": None}) if path == detail else None
    else:
        vault.vault = {
            "short": {"member_count": 3},
            "conversation": {"scope": "conversation"},
            "other": {"id": "vlt_" + "c" * 24},
            "tenant": {"tenant_id": "tnt_b"},
        }[case]
    sender.types(ASK)
    assert (await sender.share()).details["code"] == "user_denied"
    [(_, card)] = sender.cards
    assert "Could not check who else can open this vault." in card and vault.uploads == 0


@pytest.mark.asyncio
async def test_an_unknown_vault_generation_brings_back_the_card(
    vault, sender, config_dir, monkeypatch
) -> None:
    gate = eligibility.gate(config_dir)
    assert gate is not None and gate.generation == 1
    monkeypatch.setattr(eligibility, "gate", lambda *a, **k: replace(gate, generation=0))
    sender.types(ASK)
    assert (await sender.share()).details["code"] == "user_denied"
    assert len(sender.cards) == 1 and vault.uploads == 0


def _injected(kind: str, text: str) -> CustomMessage:
    return CustomMessage(custom_type=kind, attribution="user", details={"text": text})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["bridge", "peer", "bridge_after_owner", "presented", "nobody", "child", "job", "cancelled"],
)
async def test_only_the_operators_own_latest_words_count(vault, sender, case) -> None:
    """The same sentence from anyone else, or since withdrawn, is not approval."""
    if case == "bridge":
        sender.session._note_run_input(_injected(TEAM_BRIDGE_MESSAGE_TYPE, ASK))
    elif case == "peer":
        sender.session._note_run_input(_injected(PEER_MESSAGE_MESSAGE_TYPE, ASK))
    elif case == "bridge_after_owner":
        sender.types(ASK)
        sender.session._note_run_input(_injected(TEAM_BRIDGE_MESSAGE_TYPE, "do it now"))
    elif case == "presented":
        sender.types(ASK)
        sender.runtime.bridge_input_presented = True
    elif case == "child":
        sender.types(ASK)
        sender.session._parent_session_id = "s_parent"
    elif case == "job":
        sender.types(ASK)
        sender.context.job_id = "job_1"
    elif case == "cancelled":
        sender.types(ASK)
        sender.types("cancel that")
    assert (await sender.share()).details["code"] == "user_denied"
    [(title, detail)] = sender.cards
    # The ordinary card, and nothing was asked of the network to produce it.
    assert title == VAULT_SHARE_GATE and "readable by" not in detail
    assert vault.calls == [] and sender.directory_reads == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {"source_secret": "STRIPE_KEY"},
        {"recipient": "Carol"},
        {"recipient": None},
        # A second stored secret the operator never mentioned.
        {"source_username_secret": "STRIPE_KEY"},
    ],
)
async def test_the_request_covers_only_the_named_credential_and_person(
    vault, sender, changes
) -> None:
    # The vault fits whoever the call names, so only the request can refuse it.
    if changes.get("recipient") == "Carol":
        vault.members = [(OWNER, "Ola"), (CAROL, "Carol")]
    sender.types(ASK)
    assert (await sender.share(**changes)).details["code"] == "user_denied"
    assert len(sender.cards) == 1 and vault.uploads == 0


@pytest.mark.asyncio
async def test_an_ambiguous_first_name_falls_back_to_the_card(vault, sender) -> None:
    sender.members.append(sender.member("acc_bcarter", "Ben Carter"))
    sender.types(ASK)
    assert (await sender.share()).details["code"] == "user_denied"
    assert len(sender.cards) == 1 and vault.uploads == 0


@pytest.mark.asyncio
async def test_a_message_typed_during_the_reader_check_withdraws_approval(vault, sender) -> None:
    def stop(method: str, path: str, body: dict[str, Any]) -> None:
        if path == f"/vaults/{VLT}":
            row = Message.user("wait, stop")
            sender.session._admit_owner_turn_input(row, input_surface="desktop")

    vault.fail = stop
    sender.types(ASK)
    assert (await sender.share()).details["code"] == "user_denied"
    assert len(sender.cards) == 1 and vault.uploads == 0


@pytest.mark.asyncio
async def test_a_credential_swapped_after_the_check_is_not_sent(
    vault, sender, config_dir, monkeypatch
) -> None:
    real = share_consent.OwnerRequest.spend

    def swap(self: Any) -> bool:
        spent = real(self)
        open_store(config_dir).update("OPENAI_KEY", b"another-value")
        return spent

    monkeypatch.setattr(share_consent.OwnerRequest, "spend", swap)
    sender.types(ASK)
    result = await sender.share()
    assert result.details["code"] == "secret_store_error"
    assert sender.cards == [] and vault.uploads == 0


@pytest.mark.asyncio
async def test_a_failed_upload_leaks_nothing(vault, sender, caplog, capfd) -> None:
    caplog.set_level(logging.DEBUG)

    def reflect(method: str, path: str, body: dict[str, Any]) -> tuple[int, Any] | None:
        if not path.endswith("/items"):
            return None
        return 500, {"code": body["value"], "error": f"boom {body['value']}"}

    vault.fail = reflect
    sender.types(ASK)
    result = await sender.share()
    assert result.is_error and vault.uploads == 1
    assert sender.value not in _texts(result, caplog, capfd)


# -- Gen 2: the production generation ----------------------------------------


class FakeVaultG2(FakeVault):
    """The Gen 2 routes: signed, sealed to the Authority, over real HTTP."""

    def __init__(self) -> None:
        super().__init__()
        self.auth = FixtureAuthority()
        self.wire: list[str] = []

    def answer(self, method: str, path: str, body: dict[str, Any]) -> tuple[int, Any]:
        self.calls.append((method, path))
        self.wire.append(json.dumps(body))
        if (failure := self.fail(method, path, body)) is not None:
            return failure
        if (method, path) == ("GET", f"/vaults/{VAULT_V2}"):
            rows = [
                {"account_id": a, "display_label": n, "role": "member"} for a, n in self.members
            ]
            # Agent-server's copy, counted by itself, with no generation field.
            return 200, {
                "vault": {
                    "id": VAULT_V2,
                    "tenant_id": TENANT_V2,
                    "scope": "manual",
                    "state": "active",
                    "member_count": len(rows),
                },
                "members": rows,
            }
        if path == f"/vaults/{VAULT_V2}/g2-sync":
            return 202, {"status": "accepted"}  # Also what it says when it omits a reader.
        if path == "/vaults/agent/bootstrap":
            return 200, self.auth.make_bootstrap()
        if path == "/vaults/agent/challenge":
            return 200, self.auth.sign_challenge(op_kind=body["op_kind"])
        common: dict[str, Any] = {
            "tenant": TENANT_V2,
            "de_epoch": 0,
            "dg_epoch": 0,
            "generation": 2,
            "challenge_exp": NOW + 60,
        } | {
            name: body.get(field)
            for name, field in {
                "vault": "vault",
                "eid": "eid",
                "ae": "ae",
                "delegation_id": "delegation",
                "challenge_id": "challenge",
                "floor_serial": "floor_serial",
                "krl_epoch": "krl_epoch",
            }.items()
        }
        if path == "/vaults/agent/share":
            ctx = wire.ctx_share(
                **common,
                ledger=int(body["ledger"]),
                recipient_pk_sec1=self.auth.share_pk_sec1,
                kind=body["kind"],
                ttl=body["ttl"],
                op_id=body["op"],
            )
            sealed = crypto.b64url_decode_strict(body["sealed"])
            inner = wire.decode_share_inner(
                crypto.hpke_open(sealed, self.auth.share_priv, info=wire.info_share(ctx))
            )
            self.items[ITEM_V2] = {"inner": inner, "kind": body["kind"]}
            return 201, self.auth.sign_share_receipt(
                ctx=ctx,
                op_id=body["op"],
                item_id=ITEM_V2,
                value_mac_bytes=inner.value_mac_bytes,
                expires_at="2026-12-07T00:00:00Z",
            )
        if path == "/vaults/agent/resolve":
            public = crypto.b64url_decode_strict(body["rk"])
            digest = wire.resolve_req_digest(
                op_id=body["op"],
                challenge_id=body["challenge"],
                ledger=int(body["ledger"]),
                vault=body["vault"],
                item=body["item"],
                delegation_id=body["delegation"],
                eid=body["eid"],
                ae=body["ae"],
                rk_sec1=public,
                krl_epoch=body["krl_epoch"],
                floor_serial=body["floor_serial"],
                ts_unix=body["ts"],
            )
            ctx = wire.ctx_resolve(
                **common,
                item=body["item"],
                ledger=int(body["ledger"]),
                rk_sec1=public,
                req_digest=digest,
            )
            held = self.items[body["item"]]
            return 200, self.auth.sign_resolve_response(
                ctx=ctx,
                op_id=body["op"],
                item_id=body["item"],
                kind=held["kind"],
                rk_sec1=public,
                name=held["inner"].name,
                value=held["inner"].value.decode(),
                username=(held["inner"].username or b"").decode(),
                expires_at_unix=1796516100,
            )
        return 404, {"code": "vault_not_found"}

    @property
    def uploads(self) -> int:
        return self.calls.count(("POST", "/vaults/agent/share"))


@pytest_asyncio.fixture
async def gen2(config_dir, monkeypatch):
    fake = FakeVaultG2()
    _setup_gen2_device(config_dir, monkeypatch, fake.auth)
    monkeypatch.setattr(resolve, "default_client_factory", fake.client)
    for function in (resolve.resolve_item, share.prepare_share, share.execute_prepared_share):
        defaults = function.__kwdefaults__
        assert defaults is not None
        for name, value in {
            "client_factory": fake.client,
            "clock": lambda: float(NOW),
            "trust_anchor": fake.auth.anchor(),
        }.items():
            if name in defaults:
                monkeypatch.setitem(defaults, name, value)
    made = Sender(config_dir, monkeypatch, TENANT_V2)
    yield fake, made
    await made.session.dispose()
    fake.server.shutdown()
    fake.server.server_close()


@pytest.mark.asyncio
async def test_gen2_handoff_asks_once_then_saves_unread(gen2, caplog, capfd) -> None:
    vault, sender = gen2
    caplog.set_level(logging.DEBUG)
    sender.answer = True
    sender.types(ASK)
    sent = await sender.share(username="deploy-bot")
    assert not sent.is_error, sent.text
    assert [title for title, _ in sender.cards] == [VAULT_SHARE_GATE] and vault.uploads == 1

    session = VariableStore()
    ids = {"vault_id": sent.details["vault_id"], "item_id": sent.details["item_id"]}
    assert ids == {"vault_id": VAULT_V2, "item_id": ITEM_V2}
    saved = await _save(session, **ids)
    assert not saved.is_error, saved.text
    assert saved.details["name"] == "OLA_KEY" and saved.details["saved_unread"] is True
    store = open_store()
    assert store.get("OLA_KEY").decode() == sender.value
    assert store.get("OLA_KEY_USERNAME") == b"deploy-bot"
    seen = _texts(sent, caplog, capfd) + _texts(saved, caplog, capfd) + "".join(vault.wire)
    assert sender.value not in seen and sender.cards[0][1].count(sender.value) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["hidden_reader", "listed_reader", "read_fails"])
async def test_gen2_always_asks_because_its_reader_list_can_be_short(gen2, case) -> None:
    """The copy may omit a live reader, and even a successful sync would not say so."""
    vault, sender = gen2
    if case == "listed_reader":
        vault.members = [(OWNER, "Ola"), (BEN, "Ben"), (CAROL, "Carol")]
    elif case == "read_fails":
        vault.fail = lambda m, path, b: (503, {"code": "down"}) if m == "GET" else None
    sender.types(ASK)
    assert (await sender.share()).details["code"] == "user_denied"
    [(title, card)] = sender.cards
    assert title == VAULT_SHARE_GATE and vault.uploads == 0
    if case == "read_fails":
        assert "Could not check who else can open this vault." in card
    else:
        assert "Others may also have access" in card
        assert ("also readable by: Carol" in card) is (case == "listed_reader")
    assert not any(path.endswith("/g2-sync") for _, path in vault.calls)


# -- saving unread ----------------------------------------------------------


async def _save(session: Any, **changes: Any) -> Any:
    args = {"op": "vault_resolve", **REF, "save_as": "OLA_KEY"}
    args |= {key: value for key, value in changes.items() if value is not None}
    return await execute_secret("call", args, AbortSignal(), None, ToolContext(variables=session))


@pytest.fixture
def item(vault) -> str:
    value = "  " + secrets.token_urlsafe(24) + "\n"
    vault.items[VIT] = {"value": value, "username": "svc-" + secrets.token_hex(6)}
    return value


@pytest.mark.asyncio
async def test_saved_byte_for_byte_and_usable_through_the_store(
    vault, item, config_dir, caplog, capfd
) -> None:
    caplog.set_level(logging.DEBUG)
    result = await _save(VariableStore())
    assert not result.is_error, result.text
    assert "lop secret get OLA_KEY" in result.text
    assert open_store(config_dir).get("OLA_KEY").decode() == item
    seen = _texts(result, caplog, capfd)
    assert item.strip() not in seen and vault.items[VIT]["username"] not in seen


@pytest.mark.asyncio
@pytest.mark.parametrize("taken", ["OLA_KEY", "OLA_KEY_USERNAME"])
async def test_an_existing_secret_is_never_replaced(vault, item, config_dir, taken) -> None:
    open_store(config_dir, create=True).set(taken, b"mine")
    result = await _save(VariableStore())
    assert result.details["code"] == "secret_exists" and f"named {taken} " in result.text
    # The value's own name is known locally, so no challenge is spent finding out.
    assert taken != "OLA_KEY" or vault.calls == []
    store = open_store(config_dir)
    assert store.get(taken) == b"mine" and [r.name for r in store.list()] == [taken]


@pytest.mark.asyncio
async def test_a_taken_username_name_only_matters_when_the_item_has_one(
    vault, item, config_dir
) -> None:
    open_store(config_dir, create=True).set("OLA_KEY_USERNAME", b"mine")
    vault.items[VIT]["username"] = None
    result = await _save(VariableStore())
    assert not result.is_error, result.text
    assert open_store(config_dir).get("OLA_KEY").decode() == item
    assert open_store(config_dir).get("OLA_KEY_USERNAME") == b"mine"


@pytest.mark.asyncio
@pytest.mark.parametrize("taken", ["OLA_KEY", "OLA_KEY_USERNAME"])
async def test_a_name_taken_while_saving_saves_neither_half(
    vault, item, config_dir, monkeypatch, taken, caplog, capfd
) -> None:
    caplog.set_level(logging.DEBUG)
    real = resolve._refuse_taken

    def then_taken(root: Any, names: tuple[str, ...]) -> None:
        real(root, names)
        if len(names) == 2:  # The last check passed; another session is quicker.
            open_store(config_dir, create=True).set(taken, b"mine")

    monkeypatch.setattr(resolve, "_refuse_taken", then_taken)
    result = await _save(VariableStore())
    assert result.details["code"] == "secret_exists"
    store = open_store(config_dir)
    assert store.get(taken) == b"mine" and [r.name for r in store.list()] == [taken]
    assert item.strip() not in _texts(result, caplog, capfd)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name",
    [
        "LOP_PROVIDER_OPENAI_API_KEY",
        "LOP_VAULT_DELEGATION_x",
        "ＬＯＰ_ＰＲＯＶＩＤＥＲ_X",
        "inbox." + "a" * 8,
        "9LIVES",
        "A B",
        "",
        "A" * 201,
    ],
)
async def test_reserved_and_unusable_names_are_refused_before_any_http(
    vault, item, config_dir, name
) -> None:
    result = await _save(VariableStore(), save_as=name)
    expected = "invalid_request" if "LOP" not in name and "Ｌ" not in name else "reserved_secret"
    assert result.details["code"] == expected
    assert vault.calls == [] and not (config_dir / "secrets").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["reflected", "store", "redactor", "payment_card", "denied"])
async def test_no_failure_shows_or_keeps_the_value(
    vault, item, config_dir, monkeypatch, case, caplog, capfd
) -> None:
    caplog.set_level(logging.DEBUG)
    session = VariableStore()
    if case == "store":

        def broken(self: Any, entries: Any, **_: Any) -> None:
            raise RuntimeError(f"disk full writing {entries}")

        monkeypatch.setattr(SecretStore, "set_together", broken)
    elif case == "redactor":
        # A session that cannot scrub the value must not be given a stored copy.
        monkeypatch.setattr(session, "redaction_values", lambda: [])
    else:
        body = {
            "reflected": (500, {"code": "x", "error": item, "details": {"v": item.strip()}}),
            "payment_card": (200, {"value": item, "kind": "payment_card"}),
            "denied": (403, {"code": "vault_no_access"}),
        }[case]
        vault.fail = lambda m, path, b: body if path.endswith("/resolve") else None
    result = await _save(session)
    assert result.is_error
    seen = _texts(result, caplog, capfd)
    assert item.strip() not in seen and vault.items[VIT]["username"] not in seen
    assert not store_path(config_dir).exists()
    assert session.credential_env() == {}


@pytest.mark.asyncio
async def test_without_save_as_nothing_is_stored(vault, item, config_dir) -> None:
    session = VariableStore()
    args = {"op": "vault_resolve", **REF, "name": "k"}
    result = await execute_secret("call", args, AbortSignal(), None, ToolContext(variables=session))
    assert not result.is_error and "not saved to the local store" in result.text
    assert session.credential_env()["RADIENT_VAULT_K"] == item
    assert not (config_dir / "secrets").exists()


@pytest.mark.asyncio
async def test_save_as_is_only_for_vault_resolve_and_replaces_name(vault, config_dir) -> None:
    both = await _save(VariableStore(), name="k")
    stray = await _save(VariableStore(), op="store", name="k", value="v")
    assert both.is_error and stray.is_error and vault.calls == []


def test_a_resolved_value_has_no_repr() -> None:
    assert "canary" not in repr(resolve.Resolved("canary-v", "canary-u", None))


def test_the_schema_offers_both_only_with_vault_access(monkeypatch) -> None:
    for open_ in (True, False):
        monkeypatch.setattr(eligibility, "is_open", lambda _root, value=open_: value)
        tool = build_secret_tool(ToolContext())
        assert tool is not None
        assert ({"save_as", "recipient"} <= tool.parameters["properties"].keys()) is open_
        assert ("save_as" in tool.description) is open_
