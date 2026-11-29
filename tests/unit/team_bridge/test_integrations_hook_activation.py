"""Activation uses the same status-only PATCH twice, under different authority.

The loopback case drives the real TeamBridgeClient (including its OAuth pin and
HTTP serialization), the tool and the durable AskQueue. The server and OAuth row
are fixtures and keyboard answers are simulated: no provider or account is contacted.
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from typing import Any

import httpx
import pytest

from local_operator.asks.store import pending_row
from local_operator.asks.surfaces import APP_SIGNATURE_PROOF
from local_operator.harness.types import AskQuestion, AskRowQuestion
from local_operator.i18n.messages import RenderedMessage
from local_operator.team_bridge.client import TeamBridgeClient
from local_operator.team_bridge.integration_consent import IntegrationConsent
from local_operator.team_bridge.integrations import (
    ASK_TIMEOUT_S,
    CONSENT_OP,
    QUESTION_ID,
    AskCopy,
    IntegrationsClient,
    ask_question,
)
from local_operator.tui.widgets.ask_picker import AskPickerScreen
from tests.unit.team_bridge.test_client import FakeStore
from tests.unit.team_bridge.test_integrations_tool import (
    APP,
    CHANNEL,
    TENANT,
    FakeServer,
    Rig,
)

HOOK = "ihk_" + "b" * 32
OTHER_HOOK = "ihk_" + "e" * 32
CANARY = "bcv_" + "d" * 32
APP_PATH = f"/tenants/{TENANT}/integrations/apps/{APP}"
HOOK_PATH = f"{APP_PATH}/hooks/{HOOK}"
ENABLE = {"op": "enable_hook", "tenant_id": TENANT, "app_id": APP, "hook_id": HOOK}


class HookHub(FakeServer):
    """Model the pinned server's route, status, app revision and commitment checks."""

    def __init__(self, clock):
        super().__init__()
        self.clock = clock
        self.tenant_status: dict[str, Any] = {
            "tenant_id": TENANT,
            "tenant_name": "Acme",
            "eligible": True,
        }
        self.manage: bool | None = True
        self.destinations: list[dict[str, Any]] = [
            {"id": CHANNEL, "name": "alerts-prod", "installed_app_ids": [APP]},
            {"id": CANARY, "name": "fallback", "installed_app_ids": [APP]},
        ]
        self.extra_hooks: list[dict[str, Any]] = []
        self.confirmed_read: str | None = None
        self.commitment_lifetime = ASK_TIMEOUT_S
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
        if path not in (HOOK_PATH, f"{APP_PATH}/hooks/{OTHER_HOOK}") or method != "PATCH":
            status, result = super().handle(method, path, body)
            if path == "/messaging/status":
                return 200, {"tenants": [self.tenant_status]}
            if status == 200 and path.endswith("/integrations/channels"):
                result.update(can_manage_integrations=self.manage, channels=self.destinations)
            if status == 200 and path == APP_PATH and method == "GET":
                if self.visibility != "full":
                    return 200, {"visibility": self.visibility, "summary": {"id": APP}, "hooks": []}
                result["app"].update(tenant_id=TENANT, name="Monitoring", revision=self.revision)
                read_hook = deepcopy(self.hook)
                if read_hook["status"] == "on" and self.confirmed_read is not None:
                    if self.confirmed_read == "unavailable":
                        return 503, {"error": "fixture read unavailable"}
                    if self.confirmed_read == "wrong_hook":
                        read_hook["id"] = OTHER_HOOK
                    else:
                        read_hook["status"] = self.confirmed_read
                result.update(
                    hooks=[read_hook, *self.extra_hooks], installations=self.installations
                )
            return status, result
        self.calls.append((method, path, body))
        if body == {"status": "on", "prepare": True}:
            if self.prepare_refusal:
                return self.prepare_refusal
            if self.hook["status"] != "off":
                return 400, {"error": "nothing to prepare", "code": "invalid_request"}
            commitment = self._commit("patch_hook")
            commitment.update(
                revision=self.revision + self.prepare_offset,
                expires_at=datetime.fromtimestamp(
                    self.clock() / 1000 + self.commitment_lifetime, UTC
                ).isoformat(),
            )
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
    instance.server = HookHub(lambda: instance.now[0])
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
            if self.command == "GET" and self.path == f"/v1{APP_PATH}" and status == 200:
                summary = [(hook["id"], hook["status"]) for hook in value["hooks"]]
                print(f"GET {self.path} -> HTTP {status} {summary}")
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


def _answer(rig, ask_id: str, pick: str) -> None:
    assert rig.queue.respond(ask_id, {QUESTION_ID: [pick]}, by="terminal")["ok"]
    rig.answered.add(ask_id)


def test_authorized_activation_observes_canonical_http_readback(rig, loopback):
    _, store = loopback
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
    for term in (
        f"Acme [{TENANT}]",
        f"Monitoring [{APP}]",
        f"Datadog monitors [{HOOK}]",
        f"Channels: #alerts-prod [{CHANNEL}]",
        f"Fallback for unmatched alerts: #fallback [{CANARY}]",
        "Only turns on this automation. Destinations and credentials stay the same.",
    ):
        assert term in question["question"]
    assert [o["label"] for o in question["options"]] == ["Cancel", "Approve"]
    assert rig.call(**ENABLE)["state"] == "queued"
    assert [c for c in rig.server.calls if c[0] == "PATCH"] == [
        ("PATCH", HOOK_PATH, {"status": "on", "prepare": True})
    ]
    assert rig.server.hook == original and rig.mutating_calls() == []

    _answer(rig, ask_id, "Approve")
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
    assert rig.server.calls[-1] == ("GET", APP_PATH, None)
    assert not any(forced for _, forced in store.refresh_calls)
    readback = rig.call(op="list", tenant_id=TENANT, app_id=APP)["hooks"]
    assert readback == [{**before["hooks"][0], "status": "on"}]
    print(
        f"tool commit: {result['state']}; GET read-back: {readback}; "
        f"app revision={rig.server.revision}; routes unchanged"
    )
    assert rig.call(**ENABLE)["state"] == "refused"  # handled action is never prepared again
    assert rig.call(**ENABLE, ask_id=ask_id)["state"] == "refused"
    assert len(rig.mutating_calls()) == 1 and "fixture-slot" not in rig.transcript_text()


@pytest.mark.parametrize("case", ["cancel", "timed_out", "already_on", "stale"])
def test_no_commit_without_a_current_unchanged_grant(rig, case):
    ask_id = rig.call(**ENABLE)["ask_id"]
    if case == "cancel":
        _answer(rig, ask_id, "Cancel")
    elif case == "timed_out":
        # The operator answered within the window; the tool runs after it.
        _answer(rig, ask_id, "Approve")
        rig.now[0] += (ASK_TIMEOUT_S + 1) * 1000
    else:
        _answer(rig, ask_id, "Approve")
    if case == "already_on":
        rig.server.hook["status"] = "on"  # another admin acted after prepare
    if case == "stale":
        rig.server.hook["revision"] += 1
    expected = {"cancel": "declined", "stale": "stale_review"}
    assert rig.call(**ENABLE)["state"] == expected.get(case, case)
    assert rig.call(**ENABLE, reask=True)["state"] == "invalid"
    assert len(rig.queue.records()) == 1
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
def test_confirm_patch_is_not_replayed_after_a_refusal(rig, status, code, expected):
    ask_id = rig.call(**ENABLE)["ask_id"]
    _answer(rig, ask_id, "Approve")
    rig.server.confirm_refusal = (status, {"error": "fixture refusal", "code": code})
    assert rig.call(**ENABLE, ask_id=ask_id)["state"] == expected
    assert rig.call(**ENABLE, ask_id=ask_id)["state"] == "refused"
    assert rig.call(**ENABLE)["state"] == "refused"
    assert rig.call(**ENABLE, reask=True)["state"] == "invalid"
    assert len(rig.queue.records()) == 1 and len(rig.mutating_calls()) == 1
    readback = rig.call(op="list", tenant_id=TENANT, app_id=APP)["hooks"][0]["status"]
    assert readback == ("on" if status == 503 else "off")
    print(f"confirmed PATCH -> {expected}; GET read-back={readback}; no PATCH replay")


@dataclass(frozen=True)
class _Decision:
    """Synthetic folded queue input, not an answer submission or transport probe."""

    by: dict[str, Any] | None
    current_turn: bool = True
    pick: str = "Approve"
    relay: bool = False


@pytest.mark.parametrize(
    "decision, expected",
    [
        (_Decision({"surface": "terminal"}), "granted"),
        (_Decision({"surface": "tui"}), "granted"),
        (_Decision({"surface": "desktop", "proof": APP_SIGNATURE_PROOF}), "granted"),
        (_Decision(None), "not_human"),
        (_Decision({"surface": "unverified"}), "not_human"),
        (_Decision({"surface": "remote"}), "not_human"),
        (_Decision({"surface": "chat"}), "not_human"),
        (_Decision({"surface": "mirror"}), "not_human"),
        (_Decision({"surface": "terminal", "proof": APP_SIGNATURE_PROOF}), "not_human"),
        (_Decision({"surface": "desktop", "mesh_origin": {"verified": True}}), "not_human"),
        (_Decision({"surface": "desktop"}, relay=True), "not_human"),
        (_Decision({"surface": "desktop"}, current_turn=False), "timed_out"),
        (_Decision({"surface": "terminal"}, pick="Okay"), "not_human"),
    ],
)
def test_activation_consent_folds_typed_native_provenance(decision: _Decision, expected: str):
    class PolicyQueue:
        spent = False

        def _now(self) -> int:
            return 1_000

        def records(self):
            return [
                {
                    "ask_id": "fixture-a",
                    "status": "answered",
                    "created_at": 100,
                    "expires_at": 2_000,
                    "consent_used": self.spent,
                    "consent": {
                        "op": CONSENT_OP, "action_key": "fixture-action", "affirm": "Approve"
                    },
                    "answers": {QUESTION_ID: [decision.pick]},
                    "answered_by": decision.by,
                    "relay": {} if decision.relay else None,
                }
            ]

        def mark_consent_used(self, ask_id: str) -> bool:
            assert ask_id == "fixture-a"
            self.spent = True
            return True

    queue = PolicyQueue()
    seam = IntegrationConsent(
        lambda: queue, lambda: {"fixture-a"} if decision.current_turn else set()
    )
    outcome = seam.lookup("fixture-action", native_card=True)
    assert outcome.state == expected and queue.spent is (expected == "granted")
    if queue.spent:
        assert seam.lookup("fixture-action", native_card=True).state == "used"


@pytest.mark.parametrize("state", ["lapsed", "unknown", "nonmember", "unknown_role", "member_view"])
def test_automation_metadata_and_early_already_on_require_eligibility(rig, state):
    rig.server.hook["status"] = "on"
    if state == "lapsed":
        rig.server.tenant_status.update(eligible=False, trial_ended_at="2026-11-18T12:15:00Z")
    elif state == "unknown":
        rig.server.tenant_status.pop("eligible")
    elif state == "nonmember":
        rig.server.manage = False
    elif state == "unknown_role":
        rig.server.manage = None
    else:
        rig.server.visibility = "member"
    expected = {"lapsed": "team_plan_required", "unknown": "unavailable"}.get(
        state, "insufficient_role"
    )
    discovery = rig.call(op="list", tenant_id=TENANT, app_id=APP)
    assert discovery["state"] == expected and "hooks" not in discovery
    assert rig.call(**ENABLE)["state"] == expected
    assert not rig.queue.records() and not rig.mutating_calls()
    if state != "member_view":
        assert not any(path == APP_PATH for _, path, _ in rig.server.calls)
    assert rig.call(op="list", tenant_id=TENANT)["ok"]  # legacy summaries remain available
    status = rig.call(op="status", tenant_id=TENANT)["organizations"][0]
    assert status["state"] == ("ready" if state == "member_view" else expected)


def test_same_name_automations_have_distinct_complete_reviews(rig):
    rig.server.extra_hooks = [{**rig.server.hook, "id": OTHER_HOOK}]
    result = rig.call(op="list", tenant_id=TENANT, app_id=APP)
    assert {h["id"] for h in result["hooks"]} == {HOOK, OTHER_HOOK}
    assert len({h["name"] for h in result["hooks"]}) == 1
    for uid, other in ((HOOK, OTHER_HOOK), (OTHER_HOOK, HOOK)):
        queued = rig.call(**{**ENABLE, "hook_id": uid})
        question = rig.queue.find(queued["ask_id"])["questions"][0]["question"]
        assert f"Datadog monitors [{uid}]" in question and other not in question
        assert f"Channels: #alerts-prod [{CHANNEL}]" in question
        assert f"Fallback for unmatched alerts: #fallback [{CANARY}]" in question
    assert not rig.mutating_calls()


@pytest.mark.parametrize("case", ["unknown_destination", "duplicate_channel", "undrawable_name"])
def test_review_without_complete_destination_names_does_not_prepare(rig, case):
    if case == "unknown_destination":
        rig.server.destinations.pop()
    elif case == "duplicate_channel":
        rig.server.destinations.append(dict(rig.server.destinations[0]))
    else:
        rig.server.hook["name"] = "unprintable\nname"
    assert rig.call(**ENABLE)["state"] == "refused"
    assert not rig.queue.records() and not any(c[0] == "PATCH" for c in rig.server.calls)


@pytest.mark.parametrize("observed", ["unavailable", "off", "wrong_hook"])
def test_confirmed_patch_is_not_done_without_coherent_readback(rig, observed):
    ask_id = rig.call(**ENABLE)["ask_id"]
    _answer(rig, ask_id, "Approve")
    rig.server.confirmed_read = observed
    result = rig.call(**ENABLE, ask_id=ask_id)
    assert result["state"] == "outcome_unknown"
    assert "op=list" in result["message"] and "automatically" in result["message"]
    assert rig.server.calls[-1] == ("GET", APP_PATH, None)
    assert rig.call(**ENABLE)["state"] == "refused"
    assert rig.call(**ENABLE, reask=True)["state"] == "invalid"
    assert len(rig.queue.records()) == 1
    assert len(rig.mutating_calls()) == 1
    assert rig.server.revision == 2 and rig.server.minted == []


def test_activation_card_does_not_outlive_its_prepared_commitment(rig):
    rig.server.commitment_lifetime = 500
    queued = rig.call(**ENABLE)
    assert queued["state"] == "queued"
    receipt = rig.queue.find(queued["ask_id"])
    assert receipt["timeout_s"] == 500
    assert receipt["expires_at"] == datetime.fromisoformat(queued["expires_at"]).timestamp() * 1000


@pytest.mark.parametrize("fallback", ["", f"#fallback [{CANARY}]"])
def test_urdu_activation_presentation_is_host_row_only(rig, monkeypatch, fallback):
    # The catalogue content is audited separately. This fixture pins the
    # transport/layout boundary without requiring a shipping locale receipt.
    def resolve(message):
        channel = message.params["channel"]
        return RenderedMessage(f"متبادل چینل: {channel}۔", "ur")

    monkeypatch.setattr("local_operator.i18n.text.tr_record", lambda _: resolve)
    # tr shares tr_record: keep other messages on their normal resolver.
    monkeypatch.setattr("local_operator.i18n.text.tr", lambda _: lambda message: message.code)
    question, _, _ = ask_question(
        AskCopy(op="enable_hook", app_name="app", org_name="organization", fallback=fallback)
    )
    with pytest.raises(ValueError, match="activation_fallback"):
        AskQuestion.model_validate(question)
    result = rig.seam.file(question, {"action_key": "rtl-fixture"})
    projected = pending_row(rig.queue.find(result.ask_id))
    assert "consent" not in projected
    typed = AskRowQuestion.model_validate(projected["questions"][0])
    assert typed.activation_fallback is not None
    assert typed.activation_fallback.channel == fallback
    assert "\u2066" not in typed.question and "\u2067" not in typed.question
    assert typed.activation_fallback.line in typed.question.splitlines()
    picker = AskPickerScreen([typed], lambda _: None)
    picker.state.revealed = True
    painted = picker._card_text()
    fallback_line = next(line for line in painted.plain.splitlines() if "\u2067" in line)
    if fallback:
        assert f"\u2066{fallback}\u2069" in fallback_line
    else:
        assert "\u2066" not in fallback_line


def test_later_prepare_cannot_refile_a_terminal_action(rig):
    queued = rig.call(**ENABLE)
    _answer(rig, queued["ask_id"], "Cancel")
    record = rig.queue.find(queued["ask_id"])
    # After awaiting prepare, a concurrent call can have a new wording for
    # the same target. Do not depend on the queue's display-text deduplication.
    later = {**record["questions"][0], "question": "Turn on the now-renamed automation?"}
    receipt = rig.seam.file(later, record["consent"], deadline_ms=record["expires_at"])
    assert receipt.state == "unavailable"
    assert len(rig.queue.records()) == 1 and not rig.mutating_calls()


def test_activation_cannot_edit_destinations_or_take_a_secret_name(rig):
    assert rig.call(**ENABLE, channel_ids=[CHANNEL])["state"] == "invalid"
    assert rig.call(**ENABLE, secret_name="NOT_A_CREDENTIAL_OP")["state"] == "invalid"
    assert not any(c[0] == "PATCH" for c in rig.server.calls)
    assert rig.queue.records() == []
