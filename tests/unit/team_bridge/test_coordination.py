"""Native receiver, actual authenticated tool transport and a disposable screen/admit rig."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from local_operator.aida.state import write_state
from local_operator.harness.types import ToolContext
from local_operator.team_bridge import coordination_channel
from local_operator.team_bridge.client import TeamBridgeClient
from local_operator.team_bridge.connector import coalesce, loop, routing, wake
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
        self.page: list[dict[str, Any]] | None = None
        self.previous: dict[str, dict[str, Any]] = {}
        self.lose_response = ""
        self.rooms = [ROOM]
        self.receiver = coordination_channel.Receiver()
        self.runner = asyncio.Runner()
        self.generation = ""
        self.registrations = 0
        self.registered = False
        monkeypatch.setattr(
            routing,
            "live_capable_record",
            lambda root, session: (
                SimpleNamespace(pid=os.getpid())
                if session == SESSION and root == self.root
                else None
            ),
        )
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
        if action == "register" or data.get("rooms_only"):
            assert "generation" not in data
        if action == "register":
            assert data["protocol"] == "coordination_v1" and data["drained"] is True
            self.registered = True
            self.registrations += 1
            self.generation = f"{self.registrations:032x}"
            return self.answer(
                {"managed_conversation_ids": self.rooms, "items": [], "generation": self.generation}
            )
        if data.get("rooms_only"):
            return self.answer({"managed_conversation_ids": self.rooms, "items": []})
        if not self.registered or data.get("generation") != self.generation:
            return httpx.Response(403, json={})
        if action == "inbox":
            page = self.page if self.page is not None else [self.work]
            if data.get("work_id"):
                current = {**self.previous, self.work["work_id"]: self.work}
                selected = current.get(data["work_id"])
                page = [selected] if selected else []
            return self.answer(
                {"managed_conversation_ids": self.rooms, "items": [] if self.paused else page}
            )
        assert self.server.admits and data["epoch"] == self.work["epoch"]
        assert data["work_id"] == self.work["work_id"]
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
        if self.lose_response == action:
            return httpx.Response(503, json={})
        return self.answer(self.work)

    @staticmethod
    def answer(data: dict[str, Any]) -> httpx.Response:
        return httpx.Response(200, json={"msg": "OK", "result": data})

    def run(self) -> dict[str, Any]:
        return self.runner.run(
            loop.run_iteration(
                self.owner,
                config_dir=self.root,
                access=SimpleNamespace(credential_id=self.owner.credential_id),
                auth_store=None,
                receiver=self.receiver,
            )
        )

    def restart(self) -> None:
        self.receiver.close()
        self.receiver = coordination_channel.Receiver()

    def act(self, action: str, context: Any = None, **kwargs: Any) -> dict[str, Any]:
        args = {"op": "coordinate", "action": action, "work_id": WORK, "epoch": 1, **kwargs}
        if kwargs.get("passive"):
            args = {"op": "coordinate", "action": action}

        async def invoke() -> dict[str, Any]:
            assert self.tool is not None
            result = await self.tool.execute("coord", args, None, None, context or self.ctx)
            assert result.details is not None
            return result.details

        return self.runner.run(invoke())


@pytest.fixture
def pilot(monkeypatch: pytest.MonkeyPatch) -> Iterator[Pilot]:
    from local_operator.secrets import peer

    if not peer.PEER_AUTHENTICATION_SUPPORTED:
        pytest.skip("Local peer credentials are unavailable")
    # Keep the socket and its 3.12 stale name inside this fixture even
    # when the default pytest root exceeds sockaddr_un's length limit.
    with tempfile.TemporaryDirectory(dir="/tmp") as root:
        instance = Pilot(Path(root), monkeypatch)
        try:
            yield instance
        finally:
            instance.receiver.close()
            instance.runner.close()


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
    pilot.run()
    assert pilot.store.coordination_passive(pilot.owner, SESSION) == [(WORK, DELIVERY)]
    assert "observing" in pilot.act("inbox", passive=True)["content"]
    pilot.work.update(state="offered", epoch=2, delivery_id="e" * 64)
    assert WORK not in pilot.act("inbox", passive=True)["content"]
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
        "    budgets:\n      max_alerts_per_hour: 1\n"
    )
    pilot.run()
    assert pilot.notices and pilot.act("accept")["ok"]
    assert pilot.act("advise", target_id=BACKUP)["ok"]
    pilot.work.update(delivery_id="e" * 64, untrusted_advice="Advice returning to holder")
    pilot.run()
    assert len(pilot.notices) == 2
    assert "Advice returning" in pilot.act("inbox")["content"]
    assert pilot.act("renew")["ok"]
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


def test_test_receipt_without_source_is_passive_bounded_and_live(pilot: Pilot) -> None:
    pilot.work.update(
        state="test", incident=False, epoch=0, source_message_id="", root_message_id=""
    )
    pilot.run()
    pilot.run()
    assert not pilot.notices and not pilot.legacy[SESSION]
    assert pilot.store.coordination_passive(pilot.owner, SESSION) == [(WORK, DELIVERY)]
    status = pilot.act("inbox", passive=True)
    assert status["ok"] and WORK in status["content"] and ROOM in status["content"]
    assert "source_message_id" not in status["content"] and BACKUP not in status["content"]
    assert pilot.act("inbox", epoch=0)["ok"] and not pilot.act("accept", epoch=0)["ok"]
    pilot.paused = True
    assert WORK not in pilot.act("inbox", passive=True)["content"]
    for n in range(12):
        pilot.store.coordination_passive(pilot.owner, SESSION, notice=(WORK, f"{n:064x}"))
    assert len(pilot.store.coordination_passive(pilot.owner, SESSION)) == 10


def test_distinct_incident_count_survives_rotation_and_is_room_scoped(pilot: Pilot) -> None:
    from local_operator.team_bridge.responders.policy import policy_path

    policy = policy_path(pilot.root)
    policy.parent.mkdir(parents=True, exist_ok=True)
    policy.write_text(
        f"version: 1\nresponders:\n  {ROOM}:\n    enabled: true\n"
        f"    consent_version: responder_consent_v1\n    consent_sha256: '{'a'*64}'\n"
        "    autonomy_tier: T0\n    min_severity: sev2\n"
        "    budgets:\n      max_alerts_per_hour: 1\n"
    )
    pilot.work.update(incident=True, severity="sev2")
    pilot.run()
    assert pilot.act("accept")["ok"] and pilot.act("complete", body="Done")["ok"]
    pilot.restart()
    other = "e" * 64
    assert pilot.store.coordination_incident_count(pilot.owner, "bcv_01020304", other) == 0
    assert pilot.store.coordination_incident_count(pilot.owner, ROOM, WORK) == 0
    assert pilot.store.coordination_incident_count(pilot.owner, ROOM, other) == 1
    pilot.work.update(work_id=other, delivery_id="f" * 64, state="offered")
    pilot.run()
    assert len(pilot.notices) == 1 and not pilot.act("accept", work_id=other)["ok"]
    assert pilot.events.count("accept") == 1


def test_restart_never_renews_an_old_registration_before_claim_drains(pilot: Pilot) -> None:
    pilot.enable("")
    pilot.run()
    assert pilot.store.claim_body_reservation(
        pilot.owner,
        conversation_id=ROOM,
        message_id=rig.MESSAGE_ID,
        claim_token="test",
        turn_token="turn",
        now=time.time(),
        ttl=120,
    )
    pilot.enable()
    pilot.registered = True
    old = pilot.generation = "d" * 32
    pilot.restart()
    pilot.run()
    assert pilot.calls and all(call.get("rooms_only") is True for call in pilot.calls)
    assert not pilot.notices and not pilot.receiver.generation
    assert not pilot.act("accept")["ok"]
    assert pilot.store.release_body_claim(
        pilot.owner,
        conversation_id=ROOM,
        message_id=rig.MESSAGE_ID,
        claim_token="test",
        now=time.time(),
        reason="claim_lost",
    )
    pilot.run()
    assert pilot.registrations == 1 and pilot.generation != old and pilot.notices
    assert all("generation" not in call for call in pilot.calls if call.get("rooms_only"))
    assert pilot.calls[-1]["generation"] == pilot.generation
    assert pilot.act("accept")["ok"]


def test_rejected_generation_rechecks_drain_and_never_retries_a_write(pilot: Pilot) -> None:
    pilot.run()
    old = pilot.generation
    pilot.registered = False
    assert not pilot.act("accept")["ok"]
    assert not any(call["action"] == "accept" for call in pilot.calls)
    pilot.calls.clear()
    pilot.work.update(state="observing", epoch=2)
    pilot.run()
    assert pilot.registrations == 2 and pilot.generation != old
    assert "register" in [call["action"] for call in pilot.calls]
    assert pilot.calls[-3]["rooms_only"] and pilot.calls[-2]["action"] == "register"
    assert pilot.calls[-1]["generation"] == pilot.generation
    assert not pilot.act("accept")["ok"]
    assert old not in str(pilot.notices)


def test_nonce_served_only_to_the_current_designated_runtime(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    pilot.run()
    path = coordination_channel._path(pilot.root, pilot.owner, SESSION)
    assert path.is_socket() and path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700
    assert pilot.act("inbox")["ok"]
    count = len(pilot.calls)
    monkeypatch.setattr(
        routing, "live_capable_record", lambda *_: SimpleNamespace(pid=os.getppid())
    )
    assert not pilot.act("inbox")["ok"] and len(pilot.calls) == count
    monkeypatch.setattr(routing, "live_capable_record", lambda *_: None)
    assert not pilot.act("inbox")["ok"] and len(pilot.calls) == count
    pilot.restart()
    # Restore the valid peer to prove the listener itself stopped. On
    # Python 3.12 a stale socket name can still exist after close.
    monkeypatch.setattr(routing, "live_capable_record", lambda *_: SimpleNamespace(pid=os.getpid()))
    assert not pilot.act("inbox")["ok"] and len(pilot.calls) == count
    assert not pilot.receiver.generation


def test_insecure_or_stale_socket_cannot_inherit_registration(pilot: Pilot) -> None:
    import socket

    path = coordination_channel._path(pilot.root, pilot.owner, SESSION)
    path.parent.mkdir(mode=0o700)
    try:
        path.parent.chmod(0o755)
        pilot.run()
        assert not pilot.registered and not pilot.notices
        path.parent.chmod(0o700)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as abandoned:
            abandoned.bind(str(path))
        pilot.run()
        assert pilot.registered and pilot.act("inbox")["ok"]
    finally:
        pilot.receiver.close()
        path.unlink(missing_ok=True)
        if path.parent.exists():
            path.parent.rmdir()


def test_platform_without_peer_auth_never_registers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.secrets import peer

    monkeypatch.setattr(peer, "PEER_AUTHENTICATION_SUPPORTED", False)
    pilot = Pilot(tmp_path, monkeypatch)
    try:
        pilot.run()
        assert not pilot.notices and not pilot.legacy[SESSION] and not pilot.registered
        assert not pilot.act("inbox")["ok"]
    finally:
        pilot.receiver.close()
        pilot.runner.close()


def test_missing_uid_cannot_match_a_placeholder_file_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.secrets import peer

    monkeypatch.setattr(peer, "PEER_AUTHENTICATION_SUPPORTED", True)
    monkeypatch.delattr(os, "getuid", raising=False)
    with pytest.raises(RuntimeError, match="requires local peer authentication"):
        coordination_channel._path(tmp_path, rig._owner("a", 1), SESSION)


def _one_claim(pilot: Pilot) -> None:
    from local_operator.team_bridge.responders.policy import policy_path

    policy = policy_path(pilot.root)
    policy.parent.mkdir(parents=True, exist_ok=True)
    policy.write_text(
        f"version: 1\nresponders:\n  {ROOM}:\n    enabled: true\n"
        f"    consent_version: responder_consent_v1\n    consent_sha256: '{'a'*64}'\n"
        "    autonomy_tier: T0\n    min_severity: sev2\n    max_concurrent_claims: 1\n"
    )
    pilot.work.update(incident=True, severity="sev2")


def test_short_inbox_tail_never_certifies_spare_incident_capacity(pilot: Pilot) -> None:
    _one_claim(pilot)
    other = "e" * 64
    held = item(
        incident=True,
        severity="sev2",
        state="held",
        work_id=other,
        delivery_id="f" * 64,
        source_message_id="bcmsg_fade1023",
        root_message_id="bcmsg_fade1023",
    )
    pilot.previous[other] = held
    pilot.page = [held] + [
        item(state="answered", work_id=f"{n:064x}", delivery_id=f"{n+50:064x}") for n in range(49)
    ]
    pilot.run()
    pilot.page = [pilot.work]
    pilot.run()
    assert not pilot.notices and not pilot.act("accept")["ok"]
    assert any(call.get("work_id") == other for call in pilot.calls)
    assert not any(call["action"] == "accept" for call in pilot.calls)
    # A later epoch can still hold the same work and consume the only slot.
    held.update(epoch=2)
    assert not pilot.act("accept")["ok"]
    assert pilot.store.coordination_claims(pilot.owner, pilot.generation, ROOM) == {(other, 2)}
    # A positive, work-specific reconciliation frees capacity on a later pass.
    held.update(state="observing", epoch=3)
    pilot.run()
    assert len(pilot.notices) == 1 and pilot.act("accept")["ok"]
    assert pilot.act("handoff", target_id=BACKUP)["ok"]
    assert not pilot.store.coordination_claims(pilot.owner, pilot.generation, ROOM)


def test_unknown_accept_stays_reserved_until_verified_terminal_work(pilot: Pilot) -> None:
    _one_claim(pilot)
    pilot.run()
    pilot.lose_response = "accept"
    assert not pilot.act("accept")["ok"]
    pilot.lose_response = ""
    assert pilot.store.coordination_claims(pilot.owner, pilot.generation, ROOM) == {(WORK, 1)}
    prior = pilot.work
    other = "e" * 64
    pilot.work = item(work_id=other, delivery_id="f" * 64, incident=True, severity="sev2")
    for state in (None, "offered", "held"):
        if state:
            pilot.previous[WORK] = {**prior, "state": state}
        assert not pilot.act("accept", work_id=other)["ok"]
        assert pilot.events.count("accept") == 1
    pilot.previous[WORK] = {**prior, "state": "answered"}
    assert pilot.act("accept", work_id=other)["ok"]
    assert pilot.events.count("accept") == 2
    assert pilot.act("complete", work_id=other, body="Ready")["ok"]
    assert not pilot.store.coordination_claims(pilot.owner, pilot.generation, ROOM)


def test_racing_claims_and_delayed_release_cannot_overrun_room(pilot: Pilot) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from local_operator.team_bridge.store import Store, StoreRefused

    pilot.run()
    old = pilot.generation
    ready = Barrier(2)

    def take(work: str) -> bool:
        ready.wait(timeout=10)
        try:
            Store(pilot.root).coordination_claims(
                pilot.owner, old, ROOM, acquire=(work, 1), limit=1
            )
        except StoreRefused as exc:
            assert exc.code == "claim_capacity"
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(take, [WORK, "e" * 64]))
    assert sorted(results) == [False, True]
    prior = pilot.store.coordination_claims(pilot.owner, old, ROOM).pop()
    pilot.restart()
    pilot.run()
    new = pilot.generation
    assert new != old
    assert not pilot.store.coordination_claims(pilot.owner, new, ROOM)
    other = (prior[0], 2)
    pilot.store.coordination_claims(pilot.owner, new, ROOM, acquire=other, limit=1)
    with pytest.raises(StoreRefused, match="stale_registration"):
        pilot.store.coordination_claims(pilot.owner, old, ROOM, release=other)
    assert pilot.store.coordination_claims(pilot.owner, new, ROOM, release=prior) == {other}
