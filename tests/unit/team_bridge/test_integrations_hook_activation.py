"""Activation uses the same status-only PATCH twice, under different authority.

The loopback case drives the real TeamBridgeClient (including its OAuth pin and
HTTP serialization), the tool and the durable AskQueue. The server and OAuth row
are fixtures and keyboard answers are simulated: no provider or account is contacted.
"""

from __future__ import annotations

import json
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from typing import Any

import httpx
import pytest

from local_operator.team_bridge.client import TeamBridgeClient
from local_operator.team_bridge.integrations import (
    ASK_TIMEOUT_S,
    QUESTION_ID,
    IntegrationsClient,
)
from tests.unit.team_bridge.test_client import FakeStore
from tests.unit.team_bridge.test_integrations_tool import (
    APP,
    CHANNEL,
    TENANT,
    FakeServer,
    Rig,
)

HOOK = "ihk_" + "b" * 32
CANARY = "bcv_" + "d" * 32
APP_PATH = f"/tenants/{TENANT}/integrations/apps/{APP}"
HOOK_PATH = f"{APP_PATH}/hooks/{HOOK}"
ENABLE = {"op": "enable_hook", "tenant_id": TENANT, "app_id": APP, "hook_id": HOOK}


class HookHub(FakeServer):
    """Model the pinned server's route, status, app revision and commitment checks."""

    def __init__(self):
        super().__init__()
        self.app_status = "active"
        self.revision = 1
        self.prepare_offset = 0
        self.visibility = "full"
        self.prepare_refusal: tuple[int, dict[str, Any]] | None = None
        self.confirm_refusal: tuple[int, dict[str, Any]] | None = None
        self.hook = {
            "id": HOOK,
            "app_id": APP,
            "tenant_id": TENANT,
            "name": "Datadog monitors",
            "vendor": "datadog",
            "status": "off",
            "revision": 1,
            "routes": [{"target_conversation_id": CHANNEL, "match_labels": {}}],
            "unmatched_action": "route_to_canary",
            "canary_conversation_id": CANARY,
            "secrets": [{"slot": "fixture-slot"}],
        }
        self.installations = [
            {"tenant_id": TENANT, "app_id": APP, "conversation_id": c} for c in (CHANNEL, CANARY)
        ]

    def handle(self, method: str, path: str, body: dict[str, Any] | None) -> tuple[int, Any]:
        if path != HOOK_PATH or method != "PATCH":
            status, result = super().handle(method, path, body)
            if status == 200 and path == APP_PATH and method == "GET":
                if self.visibility == "member":
                    return 200, {"visibility": "member", "summary": {"id": APP}, "hooks": []}
                result["app"].update(tenant_id=TENANT, name="Monitoring", revision=self.revision)
                result.update(hooks=[deepcopy(self.hook)], installations=self.installations)
            if status == 200 and path.endswith("/integrations/channels"):
                result["channels"].append(
                    {"id": CANARY, "name": "fallback", "installed_app_ids": [APP]}
                )
            return status, result
        self.calls.append((method, path, body))
        if body == {"status": "on", "prepare": True}:
            if self.prepare_refusal:
                return self.prepare_refusal
            if self.hook["status"] != "off":
                return 400, {"error": "nothing to prepare", "code": "invalid_request"}
            commitment = self._commit("patch_hook")
            commitment["revision"] = self.revision + self.prepare_offset
            return 200, {"prepared": True, "commitment": commitment}
        # A gateway can return 503 after the server has already committed.
        if self.confirm_refusal and self.confirm_refusal[0] < 500:
            return self.confirm_refusal
        assert body and body["status"] == "on"
        assert set(body) <= {"status", "confirmation_commitment", "ask_ref"}
        error = self._consume(body, "patch_hook")
        if error:
            return error
        self.hook["status"] = "on"
        self.hook["revision"] += 1
        self.revision += 1
        return self.confirm_refusal or (200, {"hook": deepcopy(self.hook)})


@pytest.fixture
def rig(tmp_path, monkeypatch):
    instance = Rig(tmp_path, monkeypatch)
    instance.server = HookHub()
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")

    def dispatch(request: httpx.Request) -> httpx.Response:
        status, value = instance.server.handle(
            request.method,
            request.url.path.removeprefix("/v1"),
            json.loads(request.content) if request.content else None,
        )
        envelope = value if status >= 400 else {"msg": "ok", "result": value}
        return httpx.Response(status, json=envelope)

    instance.client = IntegrationsClient(
        TeamBridgeClient(
            base_url="http://127.0.0.1:1/v1",
            store=FakeStore(),
            transport=httpx.MockTransport(dispatch),
        )
    )
    return instance


@pytest.fixture
def loopback(rig):
    """One in-process server, reaped even on an assertion failure."""
    store = FakeStore()

    class Handler(BaseHTTPRequestHandler):
        def dispatch(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = json.loads(raw) if raw else None
            assert self.path.startswith("/v1/")
            value: dict[str, Any]
            if self.headers.get("Authorization") != "Bearer token-1":
                status, value = 401, {"error": "unauthorized", "code": "unauthorized"}
            else:
                status, value = rig.server.handle(self.command, self.path[3:], body)
            envelope = value if status >= 400 else {"msg": "ok", "result": value}
            data = json.dumps(envelope).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            if self.command == "PATCH":
                sent = dict(body or {})
                for key in ("confirmation_commitment", "ask_ref"):
                    if key in sent:
                        sent[key] = "<fixture receipt>"
                if status >= 400:
                    summary: Any = value
                elif value.get("prepared"):
                    summary = {
                        "prepared": True,
                        "action": value["commitment"]["action"],
                        "revision": value["commitment"]["revision"],
                    }
                else:
                    summary = {"hook_id": value["hook"]["id"], "status": value["hook"]["status"]}
                print(f"{self.command} {self.path} {sent} -> HTTP {status} {summary}")

        do_GET = do_PATCH = dispatch

        def log_message(self, format: str, *args: Any) -> None:
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/v1"
        rig.client = IntegrationsClient(TeamBridgeClient(base_url=url, store=store))
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield url, store
        finally:
            server.shutdown()
            thread.join()
            assert not thread.is_alive()


def test_native_receipt_activates_only_the_reviewed_hook_over_http(rig, loopback):
    url, _ = loopback
    unauthenticated = httpx.patch(url + HOOK_PATH, json={"status": "on"}, trust_env=False)
    assert unauthenticated.status_code == 401
    before = rig.call(op="list", tenant_id=TENANT, app_id=APP)
    assert before["hooks"] == [
        {"id": HOOK, "name": "Datadog monitors", "vendor": "datadog", "status": "off"}
    ]
    original = deepcopy(rig.server.hook)

    queued = rig.call(**ENABLE)
    ask_id = queued["ask_id"]
    record = rig.queue.find(ask_id)
    question = record["questions"][0]
    print(f"tool before approval: {queued['state']}; card: {question['question']!r}")
    for name in ("Acme", "Monitoring", "Datadog monitors", "#alerts-prod", "#fallback"):
        assert name in question["question"]
    assert [o["label"] for o in question["options"]] == ["Cancel", "Approve"]
    assert question["options"][1]["description"] == "Channels: #alerts-prod, #fallback"
    assert rig.call(**ENABLE)["state"] == "queued"
    assert [c for c in rig.server.calls if c[0] == "PATCH"] == [
        ("PATCH", HOOK_PATH, {"status": "on", "prepare": True})
    ]
    assert rig.server.hook == original and rig.mutating_calls() == []

    # An in-chat claim folds as answered but isn't user-attributed; the
    # integration seam treats it as a stale answer, not a grant.
    withdrawn = rig.queue.withdraw(
        ask_id, reason="answered_in_chat", answers={QUESTION_ID: ["Approve"]}
    )
    assert withdrawn["ok"]
    refused = rig.call(**ENABLE, ask_id=ask_id)
    assert refused["state"] == "timed_out" and rig.mutating_calls() == []
    print(f"agent withdrawal -> {refused['state']}; mutations={len(rig.mutating_calls())}")
    rig.now[0] += 1
    fresh = rig.call(**ENABLE, reask=True)
    ask_id = fresh["ask_id"]
    rig.answer(ask_id, "Approve")
    for field, value in (
        ("tenant_id", "ten_other"),
        ("app_id", "iap_" + "1" * 32),
        ("hook_id", "ihk_" + "2" * 32),
    ):
        refusal = rig.call(**{**ENABLE, field: value}, ask_id=ask_id)
        assert refusal["state"] == "refused" and rig.mutating_calls() == []
        print(f"different {field} -> {refusal['state']}; mutations={len(rig.mutating_calls())}")

    result = rig.call(**ENABLE, ask_id=ask_id)
    assert result["state"] == "done" and result["hook"]["status"] == "on"
    assert rig.mutating_calls() == [
        (
            "PATCH",
            HOOK_PATH,
            {
                "status": "on",
                "confirmation_commitment": rig.consent(ask_id)["commitment"],
                "ask_ref": f"lop:s1:{ask_id}",
            },
        )
    ]
    assert rig.server.hook == {**original, "status": "on", "revision": original["revision"] + 1}
    assert rig.server.revision == 2 and rig.server.minted == []
    readback = rig.call(op="list", tenant_id=TENANT, app_id=APP)["hooks"]
    assert readback == [{**before["hooks"][0], "status": "on"}]
    print(
        f"tool commit: {result['state']}; GET read-back: {readback}; "
        f"app revision={rig.server.revision}; routes unchanged"
    )
    assert rig.call(**ENABLE)["state"] == "already_on"
    assert rig.call(**ENABLE, ask_id=ask_id)["state"] == "refused"
    assert len(rig.mutating_calls()) == 1 and "fixture-slot" not in rig.transcript_text()


@pytest.mark.parametrize("case", ["cancel", "timed_out", "other_turn", "already_on", "stale"])
def test_no_commit_without_a_current_unchanged_grant(rig, case):
    ask_id = rig.call(**ENABLE)["ask_id"]
    if case == "cancel":
        rig.answer(ask_id, "Cancel")
    elif case == "timed_out":
        rig.now[0] += (ASK_TIMEOUT_S + 1) * 1000
    else:
        rig.answer(ask_id, "Approve", person=case != "other_turn")
    if case == "already_on":
        rig.server.hook["status"] = "on"  # another admin acted after prepare
    if case == "stale":
        rig.server.hook["revision"] += 1
    expected = {"cancel": "declined", "other_turn": "timed_out", "stale": "stale_review"}
    assert rig.call(**ENABLE)["state"] == expected.get(case, case)
    assert rig.mutating_calls() == []
    assert len([c for c in rig.server.calls if c[0] == "PATCH"]) == 1


@pytest.mark.parametrize(
    "case", ["member", "wrong_app", "missing_canary", "draft", "changed_prepare", "405"]
)
def test_invalid_snapshot_or_an_unsupported_api_never_files_a_card(rig, case):
    server = rig.server
    if case == "member":
        server.visibility = "member"
    elif case == "wrong_app":
        server.hook["app_id"] = "iap_" + "0" * 32
    elif case == "missing_canary":
        server.installations.pop()
    elif case == "draft":
        server.app_status = "draft"
    elif case == "changed_prepare":
        server.prepare_offset = 1
    else:
        server.prepare_refusal = (405, {"error": "method not allowed"})
    expected = {"member": "insufficient_role", "405": "unavailable"}
    assert rig.call(**ENABLE)["state"] == expected.get(case, "refused")
    assert rig.queue.records() == [] and rig.mutating_calls() == []


@pytest.mark.parametrize(
    "status,code,expected",
    [
        (401, "unauthorized", "sign_in_required"),
        (403, "insufficient_role", "insufficient_role"),
        (409, "commitment_already_used", "commitment_already_used"),
        (503, "fixture_refusal", "outcome_unknown"),
    ],
)
def test_confirm_patch_is_not_replayed_after_a_refusal(rig, loopback, status, code, expected):
    _, store = loopback
    ask_id = rig.call(**ENABLE)["ask_id"]
    rig.answer(ask_id, "Approve")
    rig.server.confirm_refusal = (status, {"error": "fixture refusal", "code": code})
    assert rig.call(**ENABLE, ask_id=ask_id)["state"] == expected
    assert rig.call(**ENABLE, ask_id=ask_id)["state"] == "refused"
    assert len(rig.mutating_calls()) == 1
    assert not any(forced for _, forced in store.refresh_calls)
    readback = rig.call(op="list", tenant_id=TENANT, app_id=APP)["hooks"][0]["status"]
    assert readback == ("on" if status == 503 else "off")
    print(f"confirmed PATCH -> {expected}; GET read-back={readback}; no PATCH replay")


def test_activation_cannot_edit_destinations_or_take_a_secret_name(rig):
    assert rig.call(**ENABLE, channel_ids=[CHANNEL])["state"] == "invalid"
    assert rig.call(**ENABLE, secret_name="NOT_A_CREDENTIAL_OP")["state"] == "invalid"
    assert not any(c[0] == "PATCH" for c in rig.server.calls)
    assert rig.queue.records() == []
