"""Stage A cannot activate an automation; synthetic facts exercise the dormant contract."""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from dataclasses import replace
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from local_operator.asks import store
from local_operator.asks.dismiss import dismiss_cold
from local_operator.asks.queue import AskQueue
from local_operator.asks.store import pending_row
from local_operator.harness.types import AskQuestion, AskRowQuestion
from local_operator.i18n.messages import RenderedMessage
from local_operator.team_bridge.activation_review import (
    ACTIVATION_PURPOSE,
    ACTIVATION_VERSION,
    ActivationDecision,
    ActivationReview,
    CurrentTurnActivationDecision,
    DurableActivationAnswer,
    PreparedActivation,
    VerifiedNativeActivationDecision,
    has_exact_activation_approval,
)
from local_operator.team_bridge.client import TeamBridgeClient
from local_operator.team_bridge.integrations import (
    ASK_TIMEOUT_S,
    CONSENT_OP,
    QUESTION_ID,
    AskCopy,
    IntegrationRefusal,
    IntegrationsClient,
    ask_question,
)
from local_operator.tools.integrations_tool import IntegrationsParams, _Run
from local_operator.tools.registry import create_tools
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
ENABLE = {"op": "enable_hook", "tenant_id": TENANT, "app_id": APP, "hook_id": HOOK}


class HookHub(FakeServer):
    """Model the pinned server's route, status, app revision and commitment checks."""

    def __init__(self):
        super().__init__()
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
        self.revision = 1
        self.visibility = "full"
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
        status, result = super().handle(method, path, body)
        if path == "/messaging/status":
            return 200, {"tenants": [self.tenant_status]}
        if status == 200 and path.endswith("/integrations/channels"):
            result.update(can_manage_integrations=self.manage, channels=self.destinations)
        if status == 200 and path == APP_PATH and method == "GET":
            if self.visibility != "full":
                return 200, {"visibility": self.visibility, "summary": {"id": APP}, "hooks": []}
            result["app"].update(
                tenant_id=TENANT, name="Monitoring", revision=self.revision, status="active"
            )
            result.update(
                hooks=[deepcopy(self.hook), *self.extra_hooks], installations=self.installations
            )
        return status, result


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


@pytest.fixture(params=[False, True], ids=["no-display-marker", "urdu-display-marker"])
def history(rig, request):
    # Historical rows were already appended by an older build. Seeding that
    # plain fixture is not a current activation/answer path.
    ask_id = "a-0101"
    now = rig.now[0]
    consent = {
        "op": CONSENT_OP,
        "integration_op": "enable_hook",
        "affirm": "Approve",
        "action_key": "archived",
    }
    archived = {
        "v": store.EVENT_SCHEMA,
        "kind": store.EVENT_QUEUED,
        "ask_id": ask_id,
        "at": now,
        "expires_at": now + ASK_TIMEOUT_S * 1_000,
        "timeout_s": ASK_TIMEOUT_S,
        "questions": [{"id": QUESTION_ID, "question": "Fixture review"}],
        "consent": consent,
    }
    if request.param:
        archived["questions"][0].update(
            activation_fallback={"source_locale": "ur", "line": "متبادل چینل نہیں", "channel": ""}
        )
    assert store.append_event(rig.queue.session_dir, archived)
    return ask_id, consent


def test_stage_a_registered_executor_cannot_prepare_or_consume(rig, history, monkeypatch, caplog):
    ask_id, _ = history
    assert store.append_event(
        rig.queue.session_dir,
        {
            "v": store.EVENT_SCHEMA,
            "kind": store.EVENT_ANSWERED,
            "ask_id": ask_id,
            "at": rig.now[0],
            "by": {"surface": "desktop"},
            "answers": {QUESTION_ID: ["Approve"]},
        },
    )
    rig.answered.add(ask_id)
    before = store.read_events(rig.queue.session_dir)

    def unexpected(*args, **kwargs):
        pytest.fail("activation reached a client or consent seam")

    monkeypatch.setattr(rig.seam, "lookup", unexpected)
    monkeypatch.setattr(rig.seam, "file", unexpected)
    monkeypatch.setattr(rig.queue, "mark_consent_used", unexpected)
    context = rig.context(integrations_client_factory=unexpected)
    (tool,) = create_tools(context, enabled=["integrations"])
    assert "enable_hook" not in json.dumps(tool.parameters)
    assert "enable_hook" not in tool.description

    async def invoke():
        for args in (ENABLE, {**ENABLE, "ask_id": ask_id}, {"op": "enable_hook"}):
            result = await tool.execute("call-stage-a", args, None, None, context)
            assert result.details is not None and result.details["state"] == "unavailable"

    log_name = "local_operator.team_bridge.activation_review"
    with caplog.at_level("INFO", logger=log_name):
        asyncio.run(invoke())
    observations = [r.message for r in caplog.records if r.name == log_name]
    core_version = observations[0].split()[1]
    assert core_version.startswith("core_version=") and core_version.split("=", 1)[1]
    assert (
        observations == [f"activation_observation {core_version} stage=A outcome=unavailable"] * 3
    )
    assert all(item not in observations[0] for item in (TENANT, APP, HOOK, ask_id))
    assert store.read_events(rig.queue.session_dir) == before
    assert rig.server.calls == []
    assert rig.server.hook["status"] == "off"
    print("integrations: unavailable; HTTP=0, new asks=0, spends=0; old history unchanged")


@pytest.mark.parametrize(
    "state",
    [
        "open",
        "answered",
        "timed_out",
        "late",
        "declined",
        "dismissed",
        "withdrawn",
        "expired",
        "spent",
    ],
)
def test_stage_a_hides_archived_card_without_changing_ordinary_ask(rig, history, state):
    ask_id, consent = history
    if state in ("timed_out", "late"):
        rig.now[0] += (ASK_TIMEOUT_S + 1) * 1000
    elif state == "expired":
        rig.now[0] += (ASK_TIMEOUT_S + store.LATE_WINDOW_S + 1) * 1000
    kind = {
        "answered": store.EVENT_ANSWERED,
        "late": store.EVENT_ANSWERED,
        "declined": store.EVENT_DECLINED,
        "dismissed": store.EVENT_DISMISSED,
        "withdrawn": store.EVENT_WITHDRAWN,
        "spent": store.EVENT_CONSENT_USED,
    }.get(state)
    if kind is not None:
        assert store.append_event(
            rig.queue.session_dir,
            {
                "v": store.EVENT_SCHEMA,
                "kind": kind,
                "ask_id": ask_id,
                "at": rig.now[0],
                "by": {"surface": "desktop"},
                "answers": {QUESTION_ID: ["Approve"]},
            },
        )
    historical = rig.queue.find(ask_id)
    assert historical["status"] == ("open" if state == "spent" else state)
    assert historical["consent_used"] is (state == "spent")
    ordinary = rig.queue.enqueue(
        [{"id": QUESTION_ID, "question": "Ordinary fixture ask"}], ASK_TIMEOUT_S
    )
    assert ordinary["ok"]
    ordinary_id = ordinary["details"]["ask_id"]
    records = rig.queue.records()
    assert {row["ask_id"] for row in records} == {ask_id, ordinary_id}
    # Simulate the still-present index built by an older Core, not the freshly
    # filtered live projection. The shape of the surviving ordinary row agrees.
    store.write_entry(rig.queue._config_dir, "s1", cwd="", asks=[pending_row(r) for r in records])
    assert [r["ask_id"] for r in rig.queue.projection()] == [ordinary_id]
    assert [r["ask_id"] for r in rig.queue.open_records()] == [ordinary_id]
    assert [r["ask_id"] for r in store.outstanding_asks(records)] == [ordinary_id]
    indexed = store.session_asks(rig.queue._config_dir, "s1", now=rig.now[0])
    assert indexed == [{**rig.queue.projection()[0], "session_id": "s1", "cwd": ""}]
    events = store.read_events(rig.queue.session_dir)
    assert not rig.queue.respond(ask_id, {QUESTION_ID: ["Approve"]})["ok"]
    assert not rig.queue.revise(ask_id, {QUESTION_ID: ["Approve"]})["ok"]
    assert not rig.queue.mark_consent_used(ask_id)
    assert not asyncio.run(dismiss_cold(rig.queue._config_dir, "s1", ask_id, now_ms=rig.now[0]))[
        "ok"
    ]
    assert asyncio.run(rig.queue.reconcile()) == []
    assert rig.seam.lookup("archived", ask_id=ask_id).state == "none"
    assert (
        rig.seam.file({"id": QUESTION_ID, "question": "New activation"}, consent).state
        == "unavailable"
    )
    assert store.read_events(rig.queue.session_dir) == events
    assert rig.queue.respond(ordinary_id, {QUESTION_ID: ["Ordinary answer"]})["ok"]


def test_stage_a_watcher_does_not_raise_an_existing_activation(rig, history):
    ask_id, _ = history
    root = rig.queue._config_dir
    watcher = AskQueue(
        rig.queue._session, config_dir=root, session_id="s2", clock=lambda: rig.now[0]
    )
    assert not watcher.enqueue_relay(f"s1/{ask_id}")["ok"]
    old_relay = {
        "v": store.EVENT_SCHEMA,
        "kind": store.EVENT_RELAYED,
        "at": rig.now[0],
        "ask_id": "a-0202",
        "relay": {"session_id": "s1", "ask_id": ask_id},
    }
    assert store.append_event(watcher.session_dir, old_relay)
    events = store.read_events(watcher.session_dir)
    assert not watcher.open_records() and not watcher.projection()
    assert not watcher.respond("a-0202", {QUESTION_ID: ["Approve"]})["ok"]
    assert asyncio.run(watcher.reconcile()) == []
    assert store.read_events(watcher.session_dir) == events


@pytest.mark.parametrize("state", ["lapsed", "unknown", "nonmember", "unknown_role", "member_view"])
def test_automation_metadata_requires_eligibility(rig, state):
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
    assert _review(rig, HOOK).digest() != _review(rig, OTHER_HOOK).digest()


@pytest.mark.parametrize("case", ["unknown_destination", "duplicate_channel", "undrawable_name"])
def test_review_without_complete_destination_names_refuses(rig, case):
    if case == "unknown_destination":
        rig.server.destinations.pop()
    elif case == "duplicate_channel":
        rig.server.destinations.append(dict(rig.server.destinations[0]))
    else:
        rig.server.hook["name"] = "unprintable\nname"
    with pytest.raises(IntegrationRefusal):
        _review(rig, HOOK)
    assert not rig.queue.records() and not rig.mutating_calls()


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


def _review(rig, hook_id=HOOK, *, locale="ur"):
    # Only the pure review builder is exercised. No execution entry point,
    # signed account, settlement or activation transport participates.
    status, detail = rig.server.handle("GET", APP_PATH, None)
    assert status == 200
    run = _Run("fixture-review", IntegrationsParams(op="list"), rig.context(), rig.client)
    run.tenant, run.org = TENANT, "ٹیم"
    app, hook = run.activation_target(detail, {"app_id": APP, "hook_id": hook_id})
    return run.activation_review(
        detail, {"channels": rig.server.destinations}, app, hook, locale=locale
    )


def test_exact_digest_preserves_route_order_and_distinct_shared_fallback(rig):
    rig.server.hook["routes"].insert(0, {"target_conversation_id": CANARY, "match_labels": {}})
    review = _review(rig)
    assert [channel.id for channel in review.destinations] == [CANARY, CHANNEL]
    assert review.fallback == review.destinations[0]
    wire = review.canonical_bytes()
    assert "ٹیم".encode() in wire and json.loads(wire)["source"] == "datadog"
    assert b"secrets" not in wire and b"fixture-slot" not in wire and b"commitment" not in wire
    assert ActivationReview.model_validate_json(wire) == review
    for version in (2, 4, None):
        unsupported = json.loads(wire)
        if version is None:
            del unsupported["version"]
        else:
            unsupported["version"] = version
        with pytest.raises(ValidationError):
            ActivationReview.model_validate_json(json.dumps(unsupported))
    assert review.digest() != _review(rig, locale="en").digest()
    rig.server.hook["routes"].reverse()
    assert review.digest() != _review(rig).digest()
    rig.server.hook.update(unmatched_action="drop", canary_conversation_id="")
    assert _review(rig).fallback is None


@pytest.mark.parametrize(
    "case",
    [
        "exact",
        "missing_host",
        "missing_durable",
        "missing_turn",
        "unqualified_role",
        "old",
        "mixed",
        "stale",
        "expired",
        "cancelled",
        "late",
        "revised",
        "spent",
        "changed_review",
        "wrong_scope",
        "wrong_revision",
        "wrong_hook_revision",
        "wrong_session",
        "wrong_card",
        "deadline",
        "missing_commitment",
    ],
)
def test_activation_fact_comparison_is_purpose_bound_and_read_only(rig, case):
    review = _review(rig)
    prepared = PreparedActivation(
        "s1", "a-0101", TENANT, APP, HOOK, 1, review.hook_revision, review.digest(), 2000, "fixture"
    )
    exact = ActivationDecision(
        ACTIVATION_PURPOSE,
        ACTIVATION_VERSION,
        "s1",
        "a-0101",
        review.digest(),
        "approve",
        "fixture-decision",
    )
    durable = DurableActivationAnswer(exact, "answered", 1200, 1900)
    kwargs = {
        "verified": VerifiedNativeActivationDecision(exact),
        "durable": durable,
        "current_turn": CurrentTurnActivationDecision(exact),
        "now_ms": 1500,
    }
    if case == "missing_host":
        kwargs["verified"] = None
    elif case == "missing_durable":
        kwargs["durable"] = None
    elif case == "missing_turn":
        kwargs["current_turn"] = None
    elif case == "unqualified_role":
        kwargs["verified"] = exact
    elif case == "old":
        kwargs["verified"] = VerifiedNativeActivationDecision(replace(exact, version=2))
    elif case == "mixed":
        kwargs["durable"] = replace(durable, binding=replace(exact, purpose="ordinary"))
    elif case == "stale":
        kwargs["current_turn"] = CurrentTurnActivationDecision(
            replace(exact, decision_id="previous-turn")
        )
    elif case == "expired":
        kwargs["now_ms"] = 1900
    elif case == "cancelled":
        declined = replace(exact, decision="decline")
        kwargs.update(
            verified=VerifiedNativeActivationDecision(declined),
            durable=replace(durable, binding=declined),
            current_turn=CurrentTurnActivationDecision(declined),
        )
    elif case == "late":
        kwargs["durable"] = replace(durable, status="late")
    elif case == "revised":
        kwargs["durable"] = replace(durable, revised=True)
    elif case == "spent":
        kwargs["durable"] = replace(durable, spent=True)
    elif case == "changed_review":
        review = _review(rig, locale="en")
    elif case == "wrong_scope":
        prepared = replace(prepared, hook_id=OTHER_HOOK)
    elif case == "wrong_revision":
        prepared = replace(prepared, app_revision=2)
    elif case == "wrong_hook_revision":
        prepared = replace(prepared, hook_revision=review.hook_revision + 1)
    elif case == "wrong_session":
        prepared = replace(prepared, session_id="s2")
    elif case == "wrong_card":
        prepared = replace(prepared, ask_id="a-0102")
    elif case == "deadline":
        prepared = replace(prepared, expires_at_ms=1800)
    elif case == "missing_commitment":
        prepared = replace(prepared, commitment="")
    reads = list(rig.server.calls)
    assert has_exact_activation_approval(review, prepared, **kwargs) is (case == "exact")
    assert rig.server.calls == reads and rig.queue.records() == []
