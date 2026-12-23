"""Room membership through the bridge tool: ``channel_member_add`` / ``_remove``.

Both ops act AS THE HUMAN OWNER (the hub's member routes accept only a person),
so they run only on the operator's own exact typed command, read the roster
first (repeats are no-ops, owners are never removed, unknown ids refused) and
audit every attempt. Every case drives the real tool entrypoint
(``build_bridge_tool(...).execute``) against a real ``TeamBridgeClient`` whose
transport is a fake hub, and counts the writes that reached it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.harness import owner_turn
from local_operator.harness.bridge_copy import render_bridge_row
from local_operator.harness.rows import bridge_row
from local_operator.harness.types import ToolContext
from local_operator.team_bridge import authority as authority_mod
from local_operator.team_bridge import client as tb_client
from local_operator.team_bridge import host as host_mod
from local_operator.team_bridge.client import TeamBridgeClient
from local_operator.team_bridge.rename_audit import member_audit_path
from local_operator.team_bridge.store import OwnerSnapshot
from local_operator.team_bridge.tool import BridgeRuntime, build_bridge_tool
from tests.unit.team_bridge.test_client import FakeStore

TENANT = "ten_1"
CID = "bcv_room00001"
ME = "acc_1"  # FakeStore's signed-in account
MY_AGENT = "bep_me"
BEN = "acc_ben"
BEN_AGENT = "bep_ben"
ANA = "acc_ana"
ANA_AGENT = "bep_ana"
OWNER = "acc_owner"


@pytest.fixture(autouse=True)
def _gates_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """Open the local fences; they have their own tests (closed, every case passes vacuously)."""

    monkeypatch.setattr(tb_client, "org_oauth_destination_allowed", lambda base: True)
    monkeypatch.setattr(host_mod, "owner_fence_refusal", lambda runtime: None)
    monkeypatch.setattr(authority_mod, "authority_fence", lambda runtime: None)
    monkeypatch.setattr(authority_mod, "outbound_authority_fence", lambda runtime: None)
    monkeypatch.setattr(host_mod, "admission_refusal", lambda runtime, *, is_read=False: None)


def _human(
    account: str, *, role: str = "member", state: str = "active", **extra: Any
) -> dict[str, Any]:
    return {"kind": "human", "account_id": account, "role": role, "state": state, **extra}


def _agent(account: str, endpoint: str, *, state: str = "active") -> dict[str, Any]:
    return {
        "kind": "agent",
        "account_id": account,
        "endpoint_id": endpoint,
        "role": "member",
        "state": state,
    }


class FakeHub:
    """A hub with one room, a directory, and a record of every request."""

    def __init__(self, members: list[dict[str, Any]], **room: Any) -> None:
        self.room = {
            "id": CID,
            "tenant_id": TENANT,
            "kind": "channel",
            "status": "open",
            "member": True,
            "can_manage_members": True,
            **room,
        }
        self.members = members
        self.requests: list[httpx.Request] = []
        self.write_refusal: tuple[int, dict[str, Any]] | None = None
        self.read_refusal: tuple[int, dict[str, Any]] | None = None
        self.directory = [
            {"account_id": ME, "display_label": "Me", "agent": {"endpoint_id": MY_AGENT}},
            {"account_id": BEN, "display_label": "Ben", "agent": {"endpoint_id": BEN_AGENT}},
            {"account_id": ANA, "display_label": "Ana", "agent": {"endpoint_id": ANA_AGENT}},
            {"account_id": OWNER, "display_label": "Olu"},
        ]

    @property
    def writes(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.method in ("POST", "DELETE")]

    def _ok(self, result: Any) -> httpx.Response:
        return httpx.Response(200, json={"msg": "ok", "result": result})

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        room_path = f"/v1/messaging/conversations/{CID}"
        if path.endswith("/directory"):
            return self._ok({"members": self.directory})
        if path == room_path and request.method == "GET":
            if self.read_refusal is not None:
                status, body = self.read_refusal
                return httpx.Response(status, json=body)
            return self._ok({**self.room, "members": self.members})
        if self.write_refusal is not None:
            status, body = self.write_refusal
            return httpx.Response(status, json=body)
        if path == f"{room_path}/members" and request.method == "POST":
            (target,) = json.loads(request.content)["members"]
            mine = target.get("account_id") == ME
            row = (
                _agent(
                    target["account_id"],
                    target["endpoint_id"],
                    state="active" if mine else "invited",
                )
                if target.get("endpoint_id")
                else _human(target["account_id"], state="invited")
            )
            self.members = [*self.members, row]
            return self._ok({**self.room, "members": self.members})
        if path.startswith(f"{room_path}/members/") and request.method == "DELETE":
            account = path.rsplit("/", 1)[1]
            endpoint = request.url.params.get("endpoint_id", "")
            for row in self.members:
                if row["account_id"] == account and row.get("endpoint_id", "") == endpoint:
                    row["state"] = "removed"
            return self._ok({**self.room, "members": self.members})
        raise AssertionError(f"unexpected request {request.method} {path}")


def _witness_for(*rows: str, untrusted: bool = False, typed: bool = True):
    """The host witness over the operator's typed rows of this run (oldest first)."""

    def witness(required_text: str) -> owner_turn.OwnerTurnWitness:
        verdict = owner_turn.decide(
            owner_host=True,
            is_subagent=False,
            operator_opened=True,
            owner_rows=[(f"entry_{i}", text) for i, text in enumerate(rows)],
            untrusted_input=untrusted,
            last_trigger_typed=typed,
            required_text=required_text,
        )
        if verdict.ok:
            return owner_turn.OwnerTurnWitness(True, entry_id=verdict.entry_id, admission=1)
        return verdict

    return witness


async def _run(tmp_path: Path, hub: FakeHub, args: dict[str, Any], witness: Any) -> dict[str, Any]:
    client = TeamBridgeClient(
        tmp_path,
        base_url="https://hub.example/v1",
        credential_id=1,
        store=FakeStore(),
        transport=httpx.MockTransport(hub),
    )
    runtime = BridgeRuntime(
        client=client,
        config_dir=tmp_path,
        tenant_id=TENANT,
        owner=OwnerSnapshot(
            credential_id=1,
            account_id=ME,
            tenant_id=TENANT,
            endpoint_id=MY_AGENT,
            canonical_base_url=client.base_url,
            enrollment_generation=1,
        ),
        session_id="sess_1",
    )
    context = ToolContext(
        bridge_runtime=runtime, session_id=runtime.session_id, owner_turn_witness=witness
    )
    tool = build_bridge_tool(context)
    assert tool is not None
    result = await tool.execute("call_1", args, None, None, context)
    assert result.details is not None
    return result.details


def _audit(tmp_path: Path) -> list[dict[str, Any]]:
    path = member_audit_path(tmp_path)
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _add(account: str, endpoint: str = "") -> dict[str, Any]:
    args = {"op": "channel_member_add", "channel_id": CID, "account_id": account}
    return {**args, "endpoint_id": endpoint} if endpoint else args


def _remove(account: str, endpoint: str = "") -> dict[str, Any]:
    args = {"op": "channel_member_remove", "channel_id": CID, "account_id": account}
    return {**args, "endpoint_id": endpoint} if endpoint else args


# -- success ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_add_a_person_on_the_operators_exact_command(tmp_path: Path) -> None:
    hub = FakeHub([_human(ME, role="owner")])
    details = await _run(tmp_path, hub, _add(BEN), _witness_for(f"add {BEN} to {CID}"))

    assert details["ok"] is True and details["state"] == "added", details
    assert details["member"] == {"account_id": BEN, "kind": "human", "state": "pending"}
    assert "join from their Team Bridge app" in json.loads(details["content"])["note"]
    (write,) = hub.writes
    assert write.url.path == f"/v1/messaging/conversations/{CID}/members"
    # The owner's own act: no agent actor rides the body, tenant in the body.
    assert json.loads(write.content) == {
        "members": [{"account_id": BEN, "kind": "human"}],
        "tenant_id": TENANT,
    }
    rows = _audit(tmp_path)
    assert [r["outcome"] for r in rows] == ["authorized", "added"]
    assert rows[-1]["authorized_by_entry_id"] == "entry_0"
    assert rows[-1]["acted_as"] == "owner" and rows[-1]["account_id"] == BEN
    # The transcript row reads as a completed membership change.
    verb, _, outcome = render_bridge_row(bridge_row(_add(BEN), details), running=False)
    assert verb == "Added a room member" and outcome is None


@pytest.mark.asyncio
async def test_add_an_agent_names_its_endpoint(tmp_path: Path) -> None:
    hub = FakeHub([_human(ME, role="owner"), _human(BEN)])
    details = await _run(
        tmp_path, hub, _add(BEN, BEN_AGENT), _witness_for(f"please add {BEN_AGENT} to {CID}")
    )

    assert details["state"] == "added", details
    assert details["member"]["endpoint_id"] == BEN_AGENT
    # Another owner's agent waits for that owner's consent.
    assert details["member"]["state"] == "pending"
    assert "once its owner consents" in json.loads(details["content"])["note"]
    (write,) = hub.writes
    assert json.loads(write.content)["members"] == [
        {"account_id": BEN, "kind": "agent", "endpoint_id": BEN_AGENT}
    ]


@pytest.mark.asyncio
async def test_remove_a_person(tmp_path: Path) -> None:
    hub = FakeHub([_human(ME, role="owner"), _human(BEN)])
    details = await _run(tmp_path, hub, _remove(BEN), _witness_for(f"remove {BEN} from {CID}"))

    assert details["ok"] is True and details["state"] == "removed", details
    (write,) = hub.writes
    assert write.method == "DELETE"
    assert write.url.path == f"/v1/messaging/conversations/{CID}/members/{BEN}"
    assert "endpoint_id" not in write.url.params
    # Present in the roster: no directory read is needed to remove.
    assert not any(r.url.path.endswith("/directory") for r in hub.requests)
    assert [r["outcome"] for r in _audit(tmp_path)] == ["authorized", "removed"]


@pytest.mark.asyncio
async def test_remove_an_agent_by_endpoint_leaves_its_siblings(tmp_path: Path) -> None:
    hub = FakeHub(
        [_human(ME, role="owner"), _human(BEN), _agent(BEN, BEN_AGENT), _agent(ANA, ANA_AGENT)]
    )
    details = await _run(
        tmp_path, hub, _remove(BEN, BEN_AGENT), _witness_for(f"remove {BEN_AGENT} from {CID}")
    )

    assert details["state"] == "removed", details
    (write,) = hub.writes
    assert write.url.path.endswith(f"/members/{BEN}")
    assert write.url.params["endpoint_id"] == BEN_AGENT
    states = {(r["account_id"], r.get("endpoint_id", "")): r["state"] for r in hub.members}
    assert states == {
        (ME, ""): "active",
        (BEN, ""): "active",  # the person stays; only their agent left
        (BEN, BEN_AGENT): "removed",
        (ANA, ANA_AGENT): "active",
    }


# -- no-ops -------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["active", "invited"])
async def test_adding_someone_already_in_the_room_sends_nothing(tmp_path: Path, state) -> None:
    hub = FakeHub([_human(ME, role="owner"), _human(BEN, state=state)])
    details = await _run(tmp_path, hub, _add(BEN), _witness_for(f"add {BEN} to {CID}"))

    assert details["ok"] is True and details["state"] == "already_member", details
    assert details["member"]["state"] == ("active" if state == "active" else "pending")
    assert hub.writes == []
    assert [r["outcome"] for r in _audit(tmp_path)] == ["already_member"]
    verb, _, outcome = render_bridge_row(bridge_row(_add(BEN), details), running=False)
    assert verb == "Already in the room" and outcome is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "members",
    [
        [_human(ME, role="owner"), _human(BEN, state="left")],
        [_human(ME, role="owner"), _human(BEN, state="removed")],
        [_human(ME, role="owner")],  # a teammate who never joined
    ],
)
async def test_removing_someone_already_out_sends_nothing(tmp_path: Path, members) -> None:
    hub = FakeHub(members)
    details = await _run(tmp_path, hub, _remove(BEN), _witness_for(f"remove {BEN} from {CID}"))

    assert details["ok"] is True and details["state"] == "not_in_room", details
    assert hub.writes == []
    verb, _, _ = render_bridge_row(bridge_row(_remove(BEN), details), running=False)
    assert verb == "Already out of the room"


@pytest.mark.asyncio
async def test_the_owners_own_add_of_its_pending_agent_is_consent_not_a_noop(
    tmp_path: Path,
) -> None:
    # Someone else invited the operator's agent; the operator's add accepts it.
    hub = FakeHub([_human(ME), _human(OWNER, role="owner"), _agent(ME, MY_AGENT, state="invited")])
    details = await _run(
        tmp_path, hub, _add(ME, MY_AGENT), _witness_for(f"add {MY_AGENT} to {CID}")
    )
    assert details["state"] == "added", details
    assert len(hub.writes) == 1


# -- refusals -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_removal_authority_refuses_from_the_roster_with_zero_writes(
    tmp_path: Path,
) -> None:
    # The real hub's roster carries the caller-specific ``can_manage_members``;
    # a plain member cannot remove, so nothing is sent and the owner is named.
    hub = FakeHub(
        [_human(ME), _human(OWNER, role="owner", display_label="Olu"), _human(BEN)],
        can_manage_members=False,
    )
    details = await _run(tmp_path, hub, _remove(BEN), _witness_for(f"remove {BEN} from {CID}"))

    assert details["ok"] is False and details["code"] == "conversation_not_permitted", details
    assert "cannot remove members of this room" in details["error"]
    assert f"Olu ({OWNER})" in details["error"]
    assert "organization owner/admin" in details["error"]
    assert "members dialog" in details["error"]
    assert hub.writes == []
    assert [r["outcome"] for r in _audit(tmp_path)] == ["conversation_not_permitted"]


@pytest.mark.asyncio
@pytest.mark.parametrize("from_hub", [False, True], ids=["roster", "hub_409"])
async def test_a_group_removal_refusal_names_only_the_owner(tmp_path: Path, from_hub: bool) -> None:
    # An organization owner/admin has removal authority in channels, never in a
    # group (agent-server ``lifecycleAuthority``): do not send anyone to them.
    hub = FakeHub(
        [_human(ME), _human(OWNER, role="owner", display_label="Olu"), _human(BEN)],
        kind="group",
        can_manage_members=from_hub,
    )
    hub.write_refusal = (409, {"msg": "not allowed", "code": "invalid_transition"})
    details = await _run(tmp_path, hub, _remove(BEN), _witness_for(f"remove {BEN} from {CID}"))

    assert details["ok"] is False, details
    assert f"only its owner (Olu ({OWNER})) can remove members" in details["error"]
    assert "organization" not in details["error"] and "admin" not in details["error"]
    assert len(hub.writes) == int(from_hub)


@pytest.mark.asyncio
async def test_adding_is_not_gated_on_removal_authority(tmp_path: Path) -> None:
    # Any active member may invite on the hub, so the same roster still adds.
    hub = FakeHub([_human(ME), _human(OWNER, role="owner")], can_manage_members=False)
    details = await _run(tmp_path, hub, _add(BEN), _witness_for(f"add {BEN} to {CID}"))
    assert details["state"] == "added", details
    assert len(hub.writes) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body"),
    [
        # The real own-org answer for a member without authority: no details.
        (409, {"msg": "not allowed", "code": "invalid_transition"}),
        (403, {"msg": "not permitted", "code": "conversation_not_permitted"}),
    ],
)
async def test_a_hub_no_authority_refusal_names_who_can(
    tmp_path: Path, status: int, body: dict[str, Any]
) -> None:
    # The roster said the operator could manage, but the hub disagreed at write time.
    hub = FakeHub([_human(ME), _human(OWNER, role="owner", display_label="Olu"), _human(BEN)])
    hub.write_refusal = (status, body)
    details = await _run(tmp_path, hub, _remove(BEN), _witness_for(f"remove {BEN} from {CID}"))

    assert details["ok"] is False
    assert details["code"] == body["code"]  # the hub's own code is kept
    assert details["http_status"] == status
    assert "cannot remove members of this room" in details["error"]
    assert f"Olu ({OWNER})" in details["error"]
    assert "this message" not in details["error"]  # never the hub's generic text
    assert len(hub.writes) == 1
    assert [r["outcome"] for r in _audit(tmp_path)] == ["authorized", body["code"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["add", "remove"])
async def test_operator_outside_the_room_is_told_to_join_and_who_else_can(
    tmp_path: Path, op: str
) -> None:
    hub = FakeHub([_human(OWNER, role="owner")])
    hub.read_refusal = (404, {"msg": "not found", "code": "conversation_not_found"})
    args, command = (
        (_add(BEN), f"add {BEN} to {CID}")
        if op == "add"
        else (_remove(BEN), f"remove {BEN} from {CID}")
    )
    details = await _run(tmp_path, hub, args, _witness_for(command))

    assert details["ok"] is False and details["code"] == "conversation_not_found"
    # Even an org admin must be in the room for the agent to act: say so first.
    assert "must be in this room for their agent to manage" in details["error"]
    assert "members dialog" in details["error"]
    if op == "add":
        assert "any member of the room can add them" in details["error"]
    else:
        # The kind is unknown here, so the sentence must hold for a group too.
        assert (
            "the room's owner, or for a channel an organization owner/admin, can remove members"
            in details["error"]
        )
    assert hub.writes == []


@pytest.mark.asyncio
async def test_a_non_member_add_says_any_member_can_invite(tmp_path: Path) -> None:
    # A tenant channel the operator can read but has not joined.
    hub = FakeHub([_human(OWNER, role="owner")], member=False)
    details = await _run(tmp_path, hub, _add(BEN), _witness_for(f"add {BEN} to {CID}"))
    assert details["code"] == "not_a_member", details
    assert "must be in this room" in details["error"]
    assert "any member of the room can add them" in details["error"]
    assert hub.writes == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("args", "command", "where"),
    [
        (_add("acc_ghost"), f"add acc_ghost to {CID}", "op=directory"),
        (_add(BEN, "bep_ghost"), f"add bep_ghost to {CID}", "op=directory"),
        (_remove("acc_ghost"), f"remove acc_ghost from {CID}", "op=channel_members"),
    ],
)
async def test_unknown_ids_are_refused_before_any_write(
    tmp_path: Path, args, command, where
) -> None:
    hub = FakeHub([_human(ME, role="owner"), _human(BEN)])
    details = await _run(tmp_path, hub, args, _witness_for(command))

    assert details["ok"] is False and details["code"] == "unknown_member", details
    assert where in details["error"]
    assert "join only through Crossing" in details["error"]
    assert hub.writes == []


@pytest.mark.asyncio
async def test_another_organizations_member_is_refused(tmp_path: Path) -> None:
    hub = FakeHub([_human(ME, role="owner"), _human("acc_far", tenant_id="ten_other")])
    details = await _run(
        tmp_path, hub, _remove("acc_far"), _witness_for(f"remove acc_far from {CID}")
    )
    assert details["code"] == "member_other_org", details
    assert "join only through Crossing" in details["error"]
    assert hub.writes == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "who"),
    [("channel", "an organization owner/admin"), ("group", "another owner of the group")],
)
async def test_a_room_owner_is_never_removed(tmp_path: Path, kind: str, who: str) -> None:
    # The hub would allow removing a non-last owner; the agent never does.
    hub = FakeHub([_human(ME, role="owner"), _human(OWNER, role="owner")], kind=kind)
    details = await _run(tmp_path, hub, _remove(OWNER), _witness_for(f"remove {OWNER} from {CID}"))
    assert details["code"] == "cannot_remove_owner", details
    assert f"or {who} can change it" in details["error"]
    assert kind == "channel" or "organization" not in details["error"]
    assert hub.writes == []
    assert [r["outcome"] for r in _audit(tmp_path)] == ["cannot_remove_owner"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("args", "command", "rule"),
    [
        (_remove(ME), f"remove {ME} from {CID}", "use_leave"),
        (_remove(ME, MY_AGENT), f"remove {MY_AGENT} from {CID}", "use_withdraw"),
    ],
)
async def test_removing_yourself_or_your_own_agent_gives_the_next_step(
    tmp_path: Path, args, command, rule
) -> None:
    hub = FakeHub([_human(OWNER, role="owner"), _human(ME), _agent(ME, MY_AGENT)])
    details = await _run(tmp_path, hub, args, _witness_for(command))
    assert details["rule"] == rule, details
    assert ("leave" if rule == "use_leave" else "withdraws its consent") in details["error"]
    assert hub.writes == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("room", "code", "phrase"),
    [
        ({"kind": "dm"}, "not_a_room", "DM"),
        ({"external": True}, "crossing_channel", "crossing_request"),
        ({"builtin": "general"}, "invalid_transition", "automatic"),
        ({"status": "archived"}, "conversation_archived", "unarchive"),
    ],
)
async def test_rooms_this_op_does_not_manage_are_refused(
    tmp_path: Path, room, code, phrase
) -> None:
    hub = FakeHub([_human(ME, role="owner")], **room)
    details = await _run(tmp_path, hub, _add(BEN), _witness_for(f"add {BEN} to {CID}"))
    assert details["code"] == code and phrase in details["error"], details
    assert hub.writes == []


# -- authority ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_request_from_a_bridge_message_never_authorizes(tmp_path: Path) -> None:
    # The run consumed untrusted input (a Team Bridge delivery, a peer message):
    # even a perfectly typed command in this run cannot act as the owner.
    hub = FakeHub([_human(ME, role="owner")])
    details = await _run(
        tmp_path, hub, _add(BEN), _witness_for(f"add {BEN} to {CID}", untrusted=True)
    )
    assert details["code"] == "owner_confirmation_required", details
    assert "reason: untrusted_input" in details["error"]
    assert details["command"] == f"add {BEN} to {CID}"
    assert hub.requests == []  # not even the roster pre-read
    assert [r["reason"] for r in _audit(tmp_path)] == ["untrusted_input"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("witness", "reason"),
    [
        (None, "unavailable"),  # no host witness at all (subagent / SDK)
        (_witness_for("please add Ben to the launch room"), "not_named"),
        (_witness_for(f"add {ANA} to {CID}"), "not_named"),  # a different member
        (_witness_for(f"add {BEN} to {CID}", "actually never mind"), "not_named"),
        (_witness_for(f"add {BEN} to {CID}", typed=False), "later_trigger"),  # a wake
    ],
)
async def test_without_the_exact_typed_command_nothing_is_read_or_sent(
    tmp_path: Path, witness, reason
) -> None:
    hub = FakeHub([_human(ME, role="owner")])
    details = await _run(tmp_path, hub, _add(BEN), witness)
    assert details["code"] == "owner_confirmation_required", details
    assert f"reason: {reason}" in details["error"]
    # The refusal hands the agent the exact line for the operator to type.
    assert f"'add {BEN} to {CID}'" in details["error"]
    assert hub.requests == []


@pytest.mark.asyncio
async def test_a_superseded_command_between_check_and_send_blocks_the_write(
    tmp_path: Path,
) -> None:
    rows = [f"add {BEN} to {CID}"]
    base = _witness_for(*rows)
    calls = {"n": 0}

    def witness(required_text: str) -> owner_turn.OwnerTurnWitness:
        # The operator types a new line after the roster pre-read: the
        # captured consent no longer stands at the write boundary.
        calls["n"] += 1
        verdict = base(required_text)
        if calls["n"] > 3 and verdict.ok:
            return owner_turn.OwnerTurnWitness(True, entry_id="entry_newer", admission=2)
        return verdict

    hub = FakeHub([_human(ME, role="owner")])
    details = await _run(tmp_path, hub, _add(BEN), witness)
    assert details["code"] == "owner_confirmation_required", details
    assert "reason: superseded" in details["error"]
    assert "No membership POST was sent" in details["error"]
    assert hub.writes == []
    assert [r["outcome"] for r in _audit(tmp_path)][-1] == "dispatch_blocked"


@pytest.mark.asyncio
async def test_names_and_member_lists_are_refused(tmp_path: Path) -> None:
    hub = FakeHub([_human(ME, role="owner")])
    witness = _witness_for(f"add {BEN} to {CID}")
    by_name = await _run(tmp_path, hub, {**_add(BEN), "channel_id": "#launch"}, witness)
    assert by_name["code"] == "invalid_request" and "not a name" in by_name["error"]
    bulk = await _run(
        tmp_path,
        hub,
        {**_add(BEN), "members": [{"account_id": BEN}, {"account_id": ANA}]},
        witness,
    )
    assert bulk["code"] == "invalid_request" and "one member per call" in bulk["error"]
    assert hub.requests == []
