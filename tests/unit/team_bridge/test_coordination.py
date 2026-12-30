"""Native receiver, actual authenticated tool transport and a disposable screen/admit rig."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.aida.state import write_state
from local_operator.harness.types import ToolContext
from local_operator.team_bridge.client import TeamBridgeClient
from local_operator.team_bridge.connector import coalesce, wake
from local_operator.team_bridge.tool import BridgeRuntime, build_bridge_tool
from tests.unit.team_bridge import test_conversation_delivery as rig
from tests.unit.team_bridge.test_client import FakeRow, FakeStore

LOCAL, BACKUP, WORK, DELIVERY = (x * 64 for x in "abcd")
SESSION = "sess_a"
ROOM = rig.CONVERSATION_ID


def item(**updates: Any) -> dict[str, Any]:
    return {
        "conversation_id": ROOM,
        "work_id": WORK,
        "source_message_id": rig.MESSAGE_ID,
        "root_message_id": rig.MESSAGE_ID,
        "participant_id": LOCAL,
        "delivery_id": DELIVERY,
        "participants": [{"id": LOCAL, "role": "primary"}, {"id": BACKUP, "role": "backup"}],
        "incident": False,
        "epoch": 1,
        "state": "offered",
        "expires_at": (datetime.now(UTC) + timedelta(seconds=119)).isoformat(),
        **updates,
    }


class Pilot:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = root
        self.owner = rig._owner("a", 1)
        self.store = rig._enroll(root, self.owner, SESSION)
        self.enable()
        write_state(root, {"session_id": SESSION})
        self.server = rig.FakeServer(
            notify={"bep_a": "all"}, active={"bep_a": True}, mentioned={"bep_a"}
        )
        self.work = item()
        self.rooms = [ROOM]
        self.registered = False
        self.calls: list[dict[str, Any]] = []
        self.notices: list[tuple[str, str]] = []
        self.events: list[str] = []
        self.paused = False
        self.fail_read = False
        self.uncertain = False
        self.auth = FakeStore(
            rows=[FakeRow(1, data={"access": "fixture", "account_id": self.owner.account_id})]
        )
        self.client = TeamBridgeClient(
            root,
            base_url=self.owner.canonical_base_url,
            credential_id=1,
            store=self.auth,
            transport=httpx.MockTransport(self.wire),
        )
        self.runtime = BridgeRuntime(
            self.client, root, self.owner.tenant_id, self.owner, SESSION, admission="admitted"
        )
        self.ctx = ToolContext(
            bridge_runtime=self.runtime, session_id=SESSION, ancestor_session_ids=()
        )
        self.ctx.bind_bridge_roster_root(SESSION, ())
        self.tool = build_bridge_tool(self.ctx)
        assert self.tool is not None
        monkeypatch.setattr(coalesce, "CONNECTOR_COALESCER", coalesce.WakeCoalescer(window_s=0.0))
        self.legacy, _ = rig._wire_rig(
            monkeypatch, self.server, {"a": (self.owner, root)}, screen_calls=self.events
        )
        monkeypatch.setattr(rig.FakeWire, "coordinate", self.client.coordinate, raising=False)
        monkeypatch.setattr(wake, "engagement_hold", lambda *_: "")
        monkeypatch.setattr(wake, "deliver_wake", self.notify)

    def enable(self, endpoint: str = "bep_a") -> None:
        (self.root / "config.yml").write_text(
            json.dumps(
                {"values": {"team_bridge": {"enabled": True, "coordination_endpoint": endpoint}}}
            )
        )

    async def notify(self, owner: Any, payload: str, **kwargs: Any) -> str:
        assert kwargs["session_id"] == SESSION
        handoff = wake.CARD_HANDOFF.get()
        assert handoff is not None
        self.notices.append((handoff.message_id, payload))
        if self.uncertain:
            raise TimeoutError
        return "posted"

    def wire(self, req: httpx.Request) -> httpx.Response:
        assert req.method == "POST" and req.url.path == "/v1/messaging/coordination"
        assert req.headers["authorization"] == "Bearer fixture"
        data = json.loads(req.content)
        assert data["tenant_id"] == self.owner.tenant_id
        assert data["endpoint_id"] == self.owner.endpoint_id
        self.calls.append(data)
        action = data["action"]
        if self.fail_read:
            return httpx.Response(503, json={})
        if action == "register":
            assert data["protocol"] == "coordination_v1" and data["drained"] is True
            self.registered = True
        if action == "register" or data.get("rooms_only"):
            return self.answer({"managed_conversation_ids": self.rooms, "items": []})
        if not self.registered:
            return httpx.Response(403, json={})
        if action == "inbox":
            return self.answer(
                {
                    "managed_conversation_ids": self.rooms,
                    "items": [] if self.paused else [self.work],
                }
            )
        assert self.server.admits and data["epoch"] == self.work["epoch"]
        assert data["work_id"] == WORK
        self.events.append(action)
        if action == "accept":
            self.work["state"] = "held"
        elif action == "complete":
            self.work["state"] = "answered"
            self.work.pop("untrusted_advice", None)
        elif action in ("decline", "handoff"):
            self.work.update(epoch=self.work["epoch"] + 1, state="observing")
        elif action == "advise" and "body" in data:
            self.work["state"] = "observing"
        return self.answer(self.work)

    @staticmethod
    def answer(data: dict[str, Any]) -> httpx.Response:
        return httpx.Response(200, json={"msg": "OK", "result": data})

    def run(self) -> dict[str, Any]:
        return rig._run(self.owner, self.root)

    def act(self, action: str, context: Any = None, **kwargs: Any) -> dict[str, Any]:
        args = {"op": "coordinate", "action": action, "work_id": WORK, "epoch": 1, **kwargs}

        async def invoke() -> dict[str, Any]:
            assert self.tool is not None
            result = await self.tool.execute("coord", args, None, None, context or self.ctx)
            assert result.details is not None
            return result.details

        return asyncio.run(invoke())


@pytest.fixture
def pilot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Pilot:
    return Pilot(tmp_path, monkeypatch)


def test_screen_admit_wake_once_and_answer(pilot: Pilot) -> None:
    pilot.run()
    assert pilot.server.admits and pilot.registered
    assert pilot.legacy[SESSION] == []
    assert len(pilot.notices) == 1 and WORK in pilot.notices[0][1]
    assert rig.BODY not in pilot.notices[0][1]
    assert not pilot.store.pending_body_reservations_for(pilot.owner, SESSION, limit=1)
    assert not pilot.store.deferred_body_reservations_for(pilot.owner, SESSION, limit=1)
    pilot.run()
    assert len(pilot.notices) == 1
    assert pilot.act("accept")["ok"]
    assert pilot.act("renew")["ok"]
    assert pilot.act("advise", target_id=BACKUP)["ok"]
    pilot.work.update(delivery_id="e" * 64, untrusted_advice="Untrusted text in a private answer")
    pilot.run()
    assert len(pilot.notices) == 2 and "Untrusted text" not in pilot.notices[-1][1]
    status = pilot.act("inbox")
    assert "Untrusted text" in status["content"] and "receipt_stage" not in status
    assert pilot.act("complete", body="The rehearsal is complete.")["ok"]
    assert not pilot.act("complete", body="Duplicate")["ok"]
    assert pilot.events.count("complete") == 1


def test_reverse_handoff_stops_stale_holder(pilot: Pilot) -> None:
    pilot.run()
    assert pilot.act("accept")["ok"]
    assert pilot.act("handoff", target_id=BACKUP)["ok"]
    assert not pilot.act("complete", body="late")["ok"]
    assert "complete" not in pilot.events


def test_assigned_advisor_cannot_claim_or_post(pilot: Pilot) -> None:
    pilot.work["state"] = "advice_requested"
    pilot.run()
    assert not pilot.act("accept")["ok"]
    assert not pilot.act("complete", body="late")["ok"]
    assert pilot.act("advise", body="Check the rehearsal time.")["ok"]


def test_observation_then_offer_retries_same_mailbox_identity(pilot: Pilot) -> None:
    pilot.work["state"] = "observing"
    pilot.run()
    assert not pilot.notices and not pilot.act("accept")["ok"]
    pilot.work.update(state="offered", epoch=2, delivery_id="e" * 64)
    pilot.uncertain = True
    pilot.run()
    pilot.uncertain = False
    pilot.run()
    assert len(pilot.notices) == 2 and pilot.notices[0] == pilot.notices[1]
    assert not pilot.act("accept")["ok"]
    assert pilot.act("decline", epoch=2)["ok"]


def test_holds_pause_and_membership_loss_never_fall_back(pilot: Pilot) -> None:
    pilot.paused = True
    pilot.run()
    assert not pilot.legacy[SESSION] and not pilot.notices
    assert not pilot.act("accept")["ok"]
    pilot.paused = False
    pilot.rooms = []
    pilot.run()
    assert not pilot.notices and not pilot.act("accept")["ok"]
    assert not pilot.legacy[SESSION]


def test_credential_switch_and_child_inheritance_refused(pilot: Pilot) -> None:
    pilot.run()
    calls = len(pilot.calls)
    child = ToolContext(
        bridge_runtime=pilot.runtime, session_id=SESSION, ancestor_session_ids=("parent",)
    )
    tool = build_bridge_tool(child)
    assert tool is not None and "work_id" not in tool.parameters["properties"]
    assert not pilot.act("accept", context=child)["ok"]
    assert not pilot.act("accept", epoch=True)["ok"]
    assert not pilot.act("accept", endpoint_id="other")["ok"]
    assert not pilot.act("accept", body="unexpected")["ok"]
    pilot.auth.rows[0].data["account_id"] = "other"
    assert not pilot.act("accept")["ok"]
    assert len(pilot.calls) == calls


def test_no_admission_no_work(pilot: Pilot) -> None:
    pilot.registered = True
    assert not pilot.act("accept")["ok"]
    pilot.run()
    assert pilot.notices
    pilot.enable("another-endpoint")
    assert not pilot.act("accept")["ok"]


def test_native_incident_policy_applies_before_claim(pilot: Pilot) -> None:
    from local_operator.team_bridge.responders.policy import policy_path

    pilot.work.update(incident=True, severity="sev2", app_id="iap_12345678")
    pilot.run()
    assert not pilot.notices and not pilot.act("accept")["ok"]
    policy = policy_path(pilot.root)
    policy.parent.mkdir(parents=True, exist_ok=True)
    policy.write_text(
        f"version: 1\nresponders:\n  {ROOM}:\n    enabled: true\n"
        f"    consent_version: responder_consent_v1\n    consent_sha256: '{'a'*64}'\n"
        "    autonomy_tier: T0\n    min_severity: sev2\n    allowed_app_ids: [iap_12345678]\n"
    )
    pilot.run()
    assert pilot.notices and pilot.act("accept")["ok"]
    policy.unlink()
    assert not pilot.act("renew")["ok"]


def test_unauthorized_offers_and_legacy_queues(pilot: Pilot) -> None:
    pilot.work.update(expires_at="2000-01-01T00:00:00Z")
    pilot.run()
    assert not pilot.notices and not pilot.act("accept")["ok"]
    assert not pilot.legacy[SESSION]


def test_off_by_default_preserves_ordinary_channel(pilot: Pilot) -> None:
    pilot.enable("")
    pilot.run()
    assert pilot.legacy[SESSION] and not pilot.notices and not pilot.calls


def test_register_waits_for_legacy_turn_and_paused_room_fences_restart(pilot: Pilot) -> None:
    pilot.enable("")
    pilot.run()
    assert pilot.legacy[SESSION] and not pilot.store.coordination_drained(pilot.owner)
    pilot.enable()
    pilot.rooms = []
    pilot.run()
    assert not pilot.registered and any(call.get("rooms_only") for call in pilot.calls)
    pilot.rooms = [ROOM]
    pilot.paused = True
    pilot.run()
    assert pilot.registered and pilot.store.coordination_drained(pilot.owner)
    assert not pilot.notices and len(pilot.legacy[SESSION]) == 1
    assert not pilot.store.pending_body_reservations_for(pilot.owner, SESSION, limit=1)


def test_discovery_failure_never_delivers_a_legacy_card(pilot: Pilot) -> None:
    pilot.fail_read = True
    pilot.run()
    assert not pilot.registered and not pilot.notices and not pilot.legacy[SESSION]
