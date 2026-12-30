"""Two-loop turn bus tests (design §4.3): bus, ledger, directive precedence, handoff.

The reflex loop (Lane 1) and the background :class:`ComputerSession` share one
per-conversation :class:`TurnBus`: observations/results flow to the brain,
directives flow back and take precedence over the reflex model's own choice
(generation-fenced), and a handoff puts the utterance on the background loop.
Routing is the fast-tier model's decision object — never an utterance keyword.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.computer_use import session as computer_session_mod
from local_operator.computer_use.dual_process import (
    REFLEX_DESKTOP_ACTIONS,
    DesktopContextCache,
    FrontmostContextSnapshot,
    ReflexDecision,
    ReflexHandoff,
    build_reflex_user_prompt,
    classify_launch_track,
    decision_from_directive,
    decision_from_goal_directive,
    deterministic_ack_step,
    evaluate_reflex_safety,
    execute_safe_reflex_action,
    initial_ack_step,
    reflex_handoff,
)
from local_operator.computer_use.policy import ComputerPolicyStore
from local_operator.computer_use.session import ComputerSession
from local_operator.computer_use.turn_bus import (
    ACTION_OWNER_REFLEX,
    ACTION_OWNER_SYSTEM2,
    ActionLedger,
    TurnBus,
    TurnEvent,
    active_conversations,
    close,
    close_all,
    current_directive,
    fingerprint_action,
    get_or_create,
    peek,
    publish_directive,
    render_steering_context,
)
from local_operator.harness.types import (
    AgentEndEvent,
    AgentTool,
    ComputerHudDisplayEvent,
    ComputerTurnSettledEvent,
    Message,
    StreamEndEvent,
    StreamStartEvent,
    StreamTextDelta,
    ToolContext,
    ToolResult,
)
from local_operator.model.configure import build_model_spec
from local_operator.providers.model_tiers import ResolvedModelTiers, TierTarget
from local_operator.session.transcript import Transcript


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")) or name.endswith("_API_KEY"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    monkeypatch.delenv("VERTEX_LOCATION", raising=False)
    close_all()
    yield root
    close_all()


# ---------------------------------------------------------------------------
# TurnBus: publish / wait / generation fencing / registry / bounded memory
# ---------------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_turn_bus_publish_wait_and_bounded_ring() -> None:
    bus = TurnBus("conv-1", maxlen=4)
    assert bus.generation == 0
    first = await bus.publish("observation", {"app_name": "Notes"})
    assert first is not None and first.seq == 1 and first.kind == "observation"
    # A buffered match is returned without waiting.
    got = await bus.wait_for("observation", 0, 0.05)
    assert got is not None and got.seq == 1
    # Nothing new yet: the bounded wait returns None promptly.
    started = time.perf_counter()
    assert await bus.wait_for("result", 0, 0.02) is None
    assert time.perf_counter() - started < 1.0

    async def _later() -> None:
        await asyncio.sleep(0.01)
        await bus.publish("result", {"action_kind": "click", "status": "succeeded"})

    publisher = asyncio.create_task(_later())
    woke = await bus.wait_for("result", 0, 1.0, after_seq=first.seq)
    await publisher
    assert woke is not None and woke.payload["action_kind"] == "click"

    # Waits are capped by max_wait_s: no unbounded waits.
    tiny = TurnBus("conv-cap", max_wait_s=0.01)
    started = time.perf_counter()
    assert await tiny.wait_for("directive", 0, 999.0) is None
    assert time.perf_counter() - started < 0.5

    # Bounded ring: the oldest events fall off.
    ring = TurnBus("conv-ring", maxlen=5)
    for index in range(9):
        await ring.publish("observation", {"i": index})
    assert len(ring) == 5
    assert [ev.seq for ev in ring.events()] == [5, 6, 7, 8, 9]
    assert ring.events()[0].payload["i"] == 4
    # Payload strings are bounded too.
    big = await ring.publish("observation", {"window_title": "x" * 5000})
    assert big is not None and len(str(big.payload["window_title"])) < 700


@pytest.mark.asyncio()
async def test_turn_bus_thread_publish_wakes_waiter() -> None:
    bus = TurnBus("conv-thread")
    waiter = asyncio.create_task(bus.wait_for("directive", 0, 1.0))
    await asyncio.sleep(0.01)
    await asyncio.to_thread(bus.publish_nowait, "directive", {"text": "click Send"})
    event = await asyncio.wait_for(waiter, timeout=1.0)
    assert event is not None and event.text() == "click Send"


@pytest.mark.asyncio()
async def test_generation_fencing_makes_old_directives_inert() -> None:
    bus = TurnBus("conv-gen")
    bus.advance_generation(1)
    old = await bus.publish("directive", {"text": "old step"}, generation=1)
    assert old is not None
    assert bus.current_directive() is old
    assert old.is_current(1) and not old.is_current(2)
    assert bus.advance_generation(2) == 2
    assert bus.current_directive() is None  # superseded -> inert
    assert current_directive(bus, 1) is None
    fresh = await bus.publish("directive", {"text": "new step"})
    assert fresh is not None and fresh.generation == 2
    assert bus.current_directive() is fresh
    assert current_directive(bus, 2) is fresh
    # A registered conversation is resolvable by id; an unregistered one is not.
    assert current_directive("conv-gen") is None
    registered = get_or_create("conv-gen-registered")
    registered.advance_generation(1)
    registered.publish_nowait("directive", {"text": "by id"})
    assert current_directive("conv-gen-registered") is registered.current_directive()
    # The generation never rewinds.
    assert bus.advance_generation(1) == 2


@pytest.mark.asyncio()
async def test_registry_get_or_create_peek_and_close_wakes_waiters() -> None:
    shared = get_or_create("sess-A")
    assert get_or_create("sess-A") is shared
    assert peek("sess-A") is shared
    assert peek("sess-missing") is None
    assert "sess-A" in active_conversations()
    assert get_or_create("sess-B") is not shared

    bus = get_or_create("sess-C")
    waiter = asyncio.create_task(bus.wait_for("directive", 0, 5.0))
    await asyncio.sleep(0.01)
    assert close("sess-C") is True
    assert peek("sess-C") is None
    # close() wakes the waiter instead of leaving it for its 5 s timeout.
    assert await asyncio.wait_for(waiter, timeout=1.0) is None
    assert close("sess-C") is False
    fresh = get_or_create("sess-C")
    assert fresh is not bus and not fresh.closed
    assert await bus.publish("observation", {"x": 1}) is None  # closed bus drops events
    with pytest.raises(ValueError):
        get_or_create("  ")


@pytest.mark.asyncio()
async def test_subscription_cursor_directive_helper_and_steering_context() -> None:
    bus = get_or_create("sess-sub")
    subscription = bus.subscribe("directive")
    assert publish_directive("sess-sub", "click Send", "Send reply") is not None
    event = await subscription.next(0.1)
    assert event is not None
    assert event.payload["text"] == "click Send"
    assert event.payload["plan_hint"] == "Send reply"
    assert await subscription.next(0.0) is None  # cursor moved past the event
    # Publishing never creates a bus: nobody is listening.
    assert publish_directive("nobody-listening", "click Send") is None

    structured = publish_directive(
        "sess-sub",
        "click the Send button",
        "Send",
        action={"action_kind": "click", "x": 10, "y": 20},
    )
    assert structured is not None and structured.payload["action"]["action_kind"] == "click"
    bus.publish_nowait("handoff", {"utterance": "send it", "plan_hint": "Send"})
    note = render_steering_context(bus)
    assert "handoff gen=" in note and "send it" in note


# ---------------------------------------------------------------------------
# ActionLedger: shared dedupe
# ---------------------------------------------------------------------------


def test_action_ledger_dedupes_across_loops_and_stays_bounded() -> None:
    now = [100.0]
    ledger = ActionLedger(maxlen=4, window_s=5.0, clock=lambda: now[0])
    params = {"x": 100, "y": 200}
    assert not ledger.seen("click", "com.apple.Slack", params)
    digest = ledger.mark_reflex("click", "com.apple.Slack", params)
    assert digest == fingerprint_action("click", "com.apple.Slack", params)
    assert ledger.seen("click", "com.apple.Slack", params)
    # Coordinates snap to the quantisation grid: 2 px of jitter is the same click.
    assert ledger.seen("click", "com.apple.Slack", {"x": 98, "y": 199})
    assert not ledger.seen("click", "com.apple.Slack", {"x": 400, "y": 200})
    assert not ledger.seen("click", "com.mozilla.Firefox", params)
    assert ledger.owner_of("click", "com.apple.Slack", params) == ACTION_OWNER_REFLEX
    # Cross-loop: the other loop sees it; the owner's own record is not "other".
    assert ledger.seen_by_other("click", "com.apple.Slack", params, owner=ACTION_OWNER_SYSTEM2)
    assert not ledger.seen_by_other("click", "com.apple.Slack", params, owner=ACTION_OWNER_REFLEX)
    ledger.mark_system2("type", "com.apple.TextEdit", {"text_to_type": "hello"})
    assert ledger.seen_by_other(
        "type", "com.apple.TextEdit", {"text_to_type": "hello"}, owner=ACTION_OWNER_REFLEX
    )
    assert ledger.seen("type", "com.apple.TextEdit", {"text_to_type": "hi"}) is False
    # Beyond the window the same action may run again.
    now[0] += 6.0
    assert not ledger.seen("click", "com.apple.Slack", params)
    # Bounded ring keeps at most maxlen recent entries.
    for index in range(10):
        ledger.mark_reflex("click", "app", {"x": index * 100, "y": 0})
    assert len(ledger.recent()) == 4
    assert len(ledger) == 4
    ledger.clear()
    assert len(ledger) == 0


# ---------------------------------------------------------------------------
# Keyword-free routing: the model decision object decides
# ---------------------------------------------------------------------------


def test_routing_comes_from_model_decision_not_keywords() -> None:
    # Ack copy never scans the utterance for names or cues.
    assert (
        deterministic_ack_step("ask Aida to check the chief of staff inbox", "Aida") == "Thinking…"
    )
    assert (
        initial_ack_step("message the chief of staff", app_name=None, aida_name="Aida") == "On it…"
    )
    assert initial_ack_step("message Aida", app_name="Slack", aida_name="Aida") == "Checking Slack…"
    # Launch track: no utterance cue picks the track — the 220 ms deadline is the gate.
    assert classify_launch_track(
        "ask Aida; plan the trip", has_mini=True, aida_name="Aida", serial_headstart=False
    ) == ("parallel_t0", None)
    assert classify_launch_track("hi", has_mini=True, aida_name="Aida", serial_headstart=True) == (
        "headstart_220ms",
        None,
    )
    assert classify_launch_track(
        "a long sentence? with punctuation; and Aida",
        has_mini=True,
        aida_name="Aida",
        serial_headstart=True,
    ) == ("headstart_220ms", None)
    assert classify_launch_track("anything", has_mini=False, aida_name="Aida") == (
        "no_mini_ack",
        "Thinking…",
    )

    # Handoff is the decision object's own fields: identical utterance, opposite routing.
    utterance = "open Slack and reply to Bob 'on my way'"
    delegate = ReflexDecision(
        intent_class="delegate_or_plan",
        action_kind="hud_answer",
        needs_system2=True,
        hud_step="Checking Slack",
    )
    answer = ReflexDecision(
        intent_class="instant_answer",
        action_kind="hud_answer",
        needs_system2=False,
        hud_text="On it.",
    )
    handoff = reflex_handoff(delegate, utterance=utterance, turn_id="t1", generation=3)
    assert handoff is not None
    assert handoff.plan_hint == "Checking Slack" and handoff.intent_class == "delegate_or_plan"
    assert handoff.utterance == utterance and handoff.generation == 3
    assert reflex_handoff(answer, utterance=utterance, turn_id="t1", generation=3) is None
    # needs_system2 alone (any intent class) also hands off.
    assert (
        reflex_handoff(
            answer.model_copy(update={"needs_system2": True}),
            utterance=utterance,
            turn_id="t1",
            generation=3,
        )
        is not None
    )


def test_decision_from_directive_maps_structured_action_and_fences_generation() -> None:
    event = TurnEvent(
        kind="directive",
        generation=4,
        payload={
            "text": "click Send",
            "plan_hint": "Send the reply",
            "action": {
                "action_kind": "click",
                "x": 40,
                "y": 60,
                "target_app_id": "com.apple.Slack",
            },
        },
    )
    decision = decision_from_directive(event, current_generation=4)
    assert decision is not None
    assert decision.action_kind == "click" and decision.x == 40 and decision.y == 60
    assert decision.intent_class == "safe_immediate_action" and decision.needs_system2 is False
    assert decision.hud_text == "click Send" and decision.hud_step == "Send the reply"
    assert decision.target_app_id == "com.apple.Slack"
    # Stale generation -> inert.
    assert decision_from_directive(event, current_generation=5) is None
    # A text-only directive is prompt context, not a concrete action.
    text_only = TurnEvent(kind="directive", generation=4, payload={"text": "wait for the dialog"})
    assert decision_from_directive(text_only) is None
    # Unknown action kinds are refused.
    bad = TurnEvent(
        kind="directive",
        generation=4,
        payload={"text": "x", "action": {"action_kind": "launch_missiles"}},
    )
    assert decision_from_directive(bad) is None
    # A hud_answer directive defaults to an instant answer carrying its text.
    hud = TurnEvent(
        kind="directive",
        generation=4,
        payload={"text": "it's 3pm", "action": {"action_kind": "hud_answer"}},
    )
    hud_decision = decision_from_directive(hud)
    assert hud_decision is not None
    assert hud_decision.intent_class == "instant_answer" and hud_decision.hud_text == "it's 3pm"
    assert decision_from_directive(None) is None


# ---------------------------------------------------------------------------
# Session-level: directive precedence, stale generation, handoff, shared ledger
# ---------------------------------------------------------------------------


_SNAP = FrontmostContextSnapshot(
    captured_at_ms=int(time.time() * 1000),
    focus_epoch=1,
    app_id="com.apple.Notes",
    app_name="Notes",
    window_title="Scratchpad",
    secure_input=False,
    running_apps=(("com.apple.Notes", "Notes"),),
    active_worker_id=None,
    active_worker_goal=None,
    aida_name=None,
    companion_available=True,
)

_REFLEX_TIERS = ResolvedModelTiers(
    large=TierTarget("anthropic", "claude-opus-5-5", source="session_default"),
    mid=TierTarget("anthropic", "claude-sonnet-5-5", source="same_provider"),
    mini=TierTarget("anthropic", "claude-haiku-4-5-20251001", source="same_provider"),
)


class _ScriptedDesktopCache:
    """Stand-in for DesktopContextCache: one fixed grounded snapshot."""

    def __init__(self, snap: FrontmostContextSnapshot) -> None:
        self.snap = snap

    def peek(self, **_kw: Any) -> FrontmostContextSnapshot | None:
        return self.snap

    async def snapshot(self, **_kw: Any) -> FrontmostContextSnapshot:
        return self.snap

    def start_prewarm(self, **_kw: Any) -> None:
        return None

    async def aclose(self) -> None:
        return None


def _session(
    isolated_env: Path,
    name: str,
    *,
    reflex_body: dict[str, Any] | list[dict[str, Any]],
    s2_delay_s: float = 0.05,
    s2_gate: asyncio.Event | None = None,
    reflex_gate: asyncio.Event | None = None,
) -> tuple[ComputerSession, dict[str, Any]]:
    """Real ComputerSession with a scripted reflex/S2 stream and a grounded snapshot.

    ``reflex_body`` may be a list: each fast-tier call consumes the next body
    (the last one repeats). When ``s2_gate`` is given, the background stream
    stays live until the gate is set (bounded to 5 s); ``reflex_gate`` holds the
    first fast-tier call pending until the gate is set.
    """
    sdir = isolated_env / "sessions" / name
    sdir.mkdir(parents=True)
    bodies = list(reflex_body) if isinstance(reflex_body, list) else [reflex_body]
    seen: dict[str, Any] = {
        "reflex_prompts": [],
        "s2_calls": 0,
        "s2_started": asyncio.Event(),
        "reflex_started": asyncio.Event(),
    }

    async def _stream_fn(request: Any, signal: Any = None) -> Any:
        if getattr(request, "purpose", "") == "computer_reflex":
            seen["reflex_prompts"].append(request.messages[-1].content[0].text)
            body = bodies[min(len(seen["reflex_prompts"]) - 1, len(bodies) - 1)]
            seen["reflex_started"].set()
            if reflex_gate is not None and len(seen["reflex_prompts"]) == 1:
                deadline = time.perf_counter() + 5.0
                while not reflex_gate.is_set() and time.perf_counter() < deadline:
                    if signal is not None and signal.aborted:
                        return
                    await asyncio.sleep(0.005)
            yield StreamStartEvent()
            yield StreamTextDelta(delta=json.dumps(body))
            yield StreamEndEvent(stop_reason="stop")
            return
        seen["s2_calls"] += 1
        seen["s2_started"].set()
        deadline = time.perf_counter() + (5.0 if s2_gate is not None else s2_delay_s)
        while time.perf_counter() < deadline:
            if s2_gate is not None and s2_gate.is_set():
                break
            if signal is not None and signal.aborted:
                return
            await asyncio.sleep(0.005)
        yield StreamStartEvent()
        yield StreamTextDelta(delta="System 2 answer.")
        yield StreamEndEvent(stop_reason="stop")

    cs = ComputerSession(
        transcript=Transcript(sdir),
        model=build_model_spec("anthropic", "claude-opus-5-5"),
        stream_fn=_stream_fn,
        tools=[],
        system_blocks_provider=lambda _m=None: ["Head0", "Head1", "Tail"],
        cwd=str(isolated_env),
    )
    cs._tier_resolver.resolve = lambda *a, **kw: _REFLEX_TIERS  # type: ignore[method-assign]
    return cs, seen


async def _install_cache(cs: ComputerSession, cache: Any) -> None:
    real = cs._desktop_context_cache
    cs._desktop_context_cache = cache
    if real is not None:
        await real.aclose()


@pytest.mark.asyncio()
async def test_directive_takes_precedence_over_reflex_model_choice(isolated_env: Path) -> None:
    cs, seen = _session(
        isolated_env,
        "directive_wins",
        reflex_body={
            "intent_class": "instant_answer",
            "action_kind": "hud_answer",
            "confidence": 0.9,
            "needs_system2": False,
            "hud_step": "Model choice",
            "hud_text": "Model's own answer.",
        },
        s2_delay_s=2.0,
    )
    await _install_cache(cs, _ScriptedDesktopCache(_SNAP))
    bus = get_or_create(cs._session_id)
    bus.advance_generation(1)  # the live generation the first prompt will run at
    directive = publish_directive(
        cs._session_id,
        "Directive answer: 42.",
        "Following plan",
        action={"action_kind": "hud_answer"},
    )
    assert directive is not None
    try:
        await asyncio.wait_for(cs.prompt("What is the answer?"), timeout=5.0)
        # The directive chose; the reflex model was never asked to choose.
        assert seen["reflex_prompts"] == []
        last = cs._context.messages[-1]
        assert isinstance(last, Message) and last.text == "Directive answer: 42."
        results = bus.events("result")
        assert len(results) == 1
        assert results[0].payload["action_kind"] == "hud_answer"
        assert results[0].payload["status"] == "succeeded"
        assert results[0].generation == 1
    finally:
        await cs.dispose()


@pytest.mark.asyncio()
async def test_stale_directive_generation_is_ignored(isolated_env: Path) -> None:
    cs, seen = _session(
        isolated_env,
        "stale_directive",
        reflex_body={
            "intent_class": "instant_answer",
            "action_kind": "hud_answer",
            "confidence": 0.95,
            "needs_system2": False,
            "hud_step": "Model choice",
            "hud_text": "Model's own answer.",
        },
        s2_delay_s=0.05,
    )
    await _install_cache(cs, _ScriptedDesktopCache(_SNAP))
    bus = get_or_create(cs._session_id)
    try:
        await asyncio.wait_for(cs.prompt("First question"), timeout=5.0)
        assert len(seen["reflex_prompts"]) == 1
        last = cs._context.messages[-1]
        assert isinstance(last, Message) and last.text == "Model's own answer."
        # A late directive from the brain arrives at generation 1...
        stale = publish_directive(
            cs._session_id,
            "Stale directive answer.",
            "Old plan",
            action={"action_kind": "hud_answer"},
        )
        assert stale is not None and stale.generation == 1
        # ...then the next utterance advances the generation: it is inert.
        await asyncio.wait_for(cs.prompt("Second question"), timeout=5.0)
        assert len(seen["reflex_prompts"]) == 2
        last = cs._context.messages[-1]
        assert isinstance(last, Message) and last.text == "Model's own answer."
        assert stale.is_current(2) is False
        assert bus.current_directive() is None
    finally:
        await cs.dispose()


@pytest.mark.asyncio()
@pytest.mark.parametrize(
    "utterance", ["reply to Bob on Slack", 'What does "go to Slack" mean? Do not switch apps.']
)
async def test_handoff_publishes_event_and_rides_the_background_turn(
    isolated_env: Path, utterance: str
) -> None:
    cs, seen = _session(
        isolated_env,
        "handoff_real",
        reflex_body={
            "intent_class": "delegate_or_plan",
            "action_kind": "hud_answer",
            "confidence": 0.9,
            "needs_system2": True,
            "hud_step": "Checking Slack",
            "hud_text": "",
        },
        s2_delay_s=0.05,
    )
    # Ranking an app for context cannot turn a mere mention into an action.
    roster = (*_SNAP.running_apps, ("org.sample.Slack", "Slack"))
    await _install_cache(cs, _ScriptedDesktopCache(replace(_SNAP, running_apps=roster)))
    bus = get_or_create(cs._session_id)
    try:
        await asyncio.wait_for(cs.prompt(utterance), timeout=5.0)
        handoffs = bus.events("handoff")
        assert len(handoffs) == 1
        event = handoffs[0]
        assert event.payload["utterance"] == utterance
        assert not bus.events("result")
        assert event.payload["plan_hint"] == "Checking Slack"
        assert event.payload["intent_class"] == "delegate_or_plan"
        assert event.generation == 1
        # The parallel lane-2 turn already carries the utterance: no second queue hop.
        assert event.payload["background_turn_active"] is True
        assert seen["s2_calls"] == 1
        last = cs._context.messages[-1]
        assert isinstance(last, Message) and last.text == "System 2 answer."
        # The reflex loop's observation is on the bus for the background loop.
        observations = bus.events("observation")
        assert observations and observations[0].payload["app_id"] == "com.apple.Notes"
    finally:
        await cs.dispose()


class _FakeBackgroundSession(ComputerSession):
    """Duck-typed background session: real handoff methods, fake ``steer``."""

    def __init__(self, session_id: str) -> None:
        self._session_id = session_id
        self._disposed = False
        self._computer_turn_generation = 2
        self._background_turn_live = False
        self._turn_bus_ref = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self.steered: list[str] = []

    def steer(self, text: str, *args: Any, **kwargs: Any) -> None:
        self.steered.append(text)


@pytest.mark.asyncio()
async def test_handoff_enqueues_utterance_on_background_path_when_idle() -> None:
    fake = _FakeBackgroundSession("sess-handoff-fake")
    bus = get_or_create("sess-handoff-fake")
    bus.advance_generation(2)
    handoff = ReflexHandoff(
        utterance="open TextEdit and type hello",
        plan_hint="Checking TextEdit",
        turn_id="ct-1",
        generation=2,
        intent_class="delegate_or_plan",
        hud_step="Checking TextEdit",
    )
    event = await fake._handoff_to_background(handoff)
    assert event is not None and event.kind == "handoff"
    assert event.payload["background_turn_active"] is False
    assert event.payload["utterance"] == "open TextEdit and type hello"
    assert bus.events("handoff") == [event]
    # The utterance is queued on the background session's steering path.
    for _ in range(3):
        await asyncio.sleep(0)
    assert fake.steered == ["open TextEdit and type hello"]
    close("sess-handoff-fake")


@pytest.mark.asyncio()
async def test_shared_ledger_stops_reflex_repeating_system2_action(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cs, seen = _session(
        isolated_env,
        "ledger_shared",
        reflex_body={
            "intent_class": "safe_immediate_action",
            "action_kind": "scroll",
            "confidence": 0.96,
            "needs_system2": False,
            "hud_step": "Scrolling Notes",
            "hud_text": "Scrolled Notes down.",
            "target_app_id": "com.apple.Notes",
            "x": 512,
            "y": 384,
            "scroll_dx": 0,
            "scroll_dy": -200,
        },
        s2_delay_s=0.05,
    )
    calls: list[dict[str, Any]] = []

    async def _fake_exec_reflex(**kwargs: Any) -> tuple[bool, str | None, str | None]:
        calls.append(kwargs)
        return True, None, None

    monkeypatch.setattr(computer_session_mod, "execute_safe_reflex_action", _fake_exec_reflex)
    await _install_cache(cs, _ScriptedDesktopCache(_SNAP))
    bus = get_or_create(cs._session_id)
    bus.actions.mark_system2("scroll", "com.apple.Notes", {"x": 512, "y": 384, "scroll_dy": -200})
    try:
        await asyncio.wait_for(cs.prompt("Scroll Notes down"), timeout=5.0)
        assert calls == []  # the reflex never repeated the background loop's scroll
        last = cs._context.messages[-1]
        assert isinstance(last, Message) and last.text == "System 2 answer."
        assert seen["s2_calls"] == 1
    finally:
        await cs.dispose()


def test_reflex_prompt_carries_the_current_directive() -> None:
    from local_operator.computer_use.dual_process import (
        REFLEX_SYSTEM_PROMPT,
        build_reflex_user_prompt,
    )

    directive = TurnEvent(
        kind="directive",
        generation=1,
        payload={"text": "click the Send button", "plan_hint": "Send"},
    )
    rendered = build_reflex_user_prompt("send the reply", _SNAP, directive=directive)
    assert (
        "Current directive from the background session (authoritative next step): "
        "click the Send button" in rendered
    )
    assert "Current directive" not in build_reflex_user_prompt("send the reply", _SNAP)
    assert "Current directive from the background session" in REFLEX_SYSTEM_PROMPT


class _HudFakeSession:
    """Minimal host for the computer_hud tool: records HUD emits and directives."""

    def __init__(self) -> None:
        self._disposed = False
        self._pending_hud_steer = None
        self.emitted: list[dict[str, Any]] = []
        self.directives: list[tuple[str, str, dict[str, Any] | None]] = []
        self.goals: list[str | None] = []

    def emit_hud_display(self, **kwargs: Any) -> Any:
        from types import SimpleNamespace

        self.emitted.append(kwargs)
        return SimpleNamespace(hud_seq=len(self.emitted), **kwargs)

    def publish_turn_directive(
        self,
        text: str,
        plan_hint: str = "",
        *,
        action: dict[str, Any] | None = None,
        goal: str | None = None,
    ) -> None:
        self.directives.append((text, plan_hint, action))
        self.goals.append(goal)
        return None


@pytest.mark.asyncio()
async def test_hud_tool_publishes_a_turn_bus_directive() -> None:
    from local_operator.computer_use.hud_tool import build_computer_hud_tool

    fake = _HudFakeSession()
    tool = build_computer_hud_tool(fake)
    ctx = ToolContext(session_id="hud-session")
    result = await tool.execute(
        "tc-hud-1",
        {
            "text": "Opened Slack",
            "state": "answering",
            "step": "Opening Slack",
            "directive": "click the #general channel",
            "plan_hint": "Open channel",
        },
        None,
        None,
        ctx,
    )
    assert not result.is_error
    assert fake.directives == [("click the #general channel", "Open channel", None)]
    # Without a directive the tool publishes nothing on the bus.
    # A structured action rides the directive: the reflex loop executes it directly.
    structured = await tool.execute(
        "tc-hud-3",
        {
            "text": "Opened Slack",
            "state": "answering",
            "step": "Opening Slack",
            "directive": "click Send",
            "plan_hint": "Send",
            "action": {"action_kind": "click", "x": 12, "y": 34},
        },
        None,
        None,
        ctx,
    )
    assert not structured.is_error
    assert fake.directives[-1] == ("click Send", "Send", {"action_kind": "click", "x": 12, "y": 34})
    plain = await tool.execute(
        "tc-hud-2", {"text": "Still working", "state": "answering"}, None, None, ctx
    )
    assert not plain.is_error
    assert fake.directives == [
        ("click the #general channel", "Open channel", None),
        ("click Send", "Send", {"action_kind": "click", "x": 12, "y": 34}),
    ]
    assert fake.goals == [None, None]
    assert len(fake.emitted) == 3


@pytest.mark.asyncio()
async def test_hud_tool_publishes_a_goal_directive() -> None:
    """``computer_hud(goal=...)`` publishes a GOAL directive the fast loop plans."""
    from local_operator.computer_use.hud_tool import build_computer_hud_tool

    fake = _HudFakeSession()
    tool = build_computer_hud_tool(fake)
    ctx = ToolContext(session_id="hud-goal-session")
    goal = "Search OpenTable for 2 at 7pm and select the first slot"
    result = await tool.execute(
        "tc-hud-goal",
        {
            "text": "Booking a table",
            "state": "acting",
            "step": "Booking",
            "plan_hint": "Booking",
            "goal": goal,
            "action": {"target_app_id": "com.google.Chrome"},
        },
        None,
        None,
        ctx,
    )
    assert not result.is_error
    assert fake.directives == [
        (goal, "Booking", {"target_app_id": "com.google.Chrome"}),
    ]
    assert fake.goals == [goal]
    # A plain step directive still carries no goal.
    plain = await tool.execute(
        "tc-hud-goal-2",
        {"text": "opened", "state": "answering", "directive": "click Send"},
        None,
        None,
        ctx,
    )
    assert not plain.is_error
    assert fake.goals[-1] is None


# ---------------------------------------------------------------------------
# Real-path turn listener: directives published after Lane 1 finished
# ---------------------------------------------------------------------------


async def _wait_until(predicate: Any, *, timeout: float = 3.0) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition not met in time")


def _delegate_reflex_body() -> dict[str, Any]:
    return {
        "intent_class": "delegate_or_plan",
        "action_kind": "hud_answer",
        "confidence": 0.9,
        "needs_system2": True,
        "hud_step": "Checking Notes",
        "hud_text": "",
    }


def _click_reflex_body() -> dict[str, Any]:
    return {
        "intent_class": "safe_immediate_action",
        "action_kind": "click",
        "confidence": 0.95,
        "needs_system2": False,
        "hud_step": "Clicking Send",
        "hud_text": "Clicked Send.",
        "target_app_id": "com.apple.Notes",
        "x": 120,
        "y": 240,
    }


async def _wait_lane_done(cs: ComputerSession) -> None:
    await _wait_until(lambda: cs._reflex_task is None or cs._reflex_task.done())


def _recording_exec(monkeypatch: pytest.MonkeyPatch, calls: list[Any]) -> None:
    async def _fake_exec_reflex(**kwargs: Any) -> tuple[bool, str | None, str | None]:
        calls.append(kwargs["decision"])
        return True, None, None

    monkeypatch.setattr(computer_session_mod, "execute_safe_reflex_action", _fake_exec_reflex)


@pytest.mark.asyncio()
async def test_after_lane_text_only_directive_is_resolved_and_executed(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A text-only directive published after Lane 1 finished becomes a tool call."""
    gate = asyncio.Event()
    cs, seen = _session(
        isolated_env,
        "after_lane_text",
        reflex_body=[_delegate_reflex_body(), _click_reflex_body()],
        s2_gate=gate,
    )
    calls: list[Any] = []
    _recording_exec(monkeypatch, calls)
    await _install_cache(cs, _ScriptedDesktopCache(_SNAP))
    bus = get_or_create(cs._session_id)
    task = asyncio.create_task(cs.prompt("reply to Bob on Slack"))
    try:
        await asyncio.wait_for(seen["s2_started"].wait(), timeout=3.0)
        await _wait_lane_done(cs)
        assert calls == [] and len(seen["reflex_prompts"]) == 1
        # The bounded turn listener is live while the background turn is live.
        assert cs._directive_task is not None and not cs._directive_task.done()
        # Text-only directive (what computer_hud publishes) after the lane finished.
        directive = publish_directive(cs._session_id, "click the Send button", "Send reply")
        assert directive is not None and directive.generation == 1
        await _wait_until(lambda: len(calls) == 1)
        gate.set()
        await asyncio.wait_for(task, timeout=5.0)
        assert [str(d.action_kind) for d in calls] == ["click"]
        assert (calls[0].x, calls[0].y) == (120, 240)
        assert len(seen["reflex_prompts"]) == 2
        assert "click the Send button" in seen["reflex_prompts"][1]
        assert "Current directive from the background session" in seen["reflex_prompts"][1]
        results = bus.events("result")
        assert [r.payload["action_kind"] for r in results] == ["click"]
        assert [r.payload["status"] for r in results] == ["succeeded"]
    finally:
        gate.set()
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task
        await cs.dispose()


@pytest.mark.asyncio()
async def test_after_lane_structured_directive_is_executed_without_a_model_call(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A structured directive after the lane finished executes directly."""
    gate = asyncio.Event()
    cs, seen = _session(
        isolated_env,
        "after_lane_structured",
        reflex_body=_delegate_reflex_body(),
        s2_gate=gate,
    )
    calls: list[Any] = []
    _recording_exec(monkeypatch, calls)
    await _install_cache(cs, _ScriptedDesktopCache(_SNAP))
    bus = get_or_create(cs._session_id)
    task = asyncio.create_task(cs.prompt("send the reply"))
    try:
        await asyncio.wait_for(seen["s2_started"].wait(), timeout=3.0)
        await _wait_lane_done(cs)
        directive = publish_directive(
            cs._session_id,
            "click Send",
            "Send reply",
            action={"action_kind": "click", "x": 300, "y": 420, "target_app_id": "com.apple.Notes"},
        )
        assert directive is not None
        await _wait_until(lambda: len(calls) == 1)
        gate.set()
        await asyncio.wait_for(task, timeout=5.0)
        assert [str(d.action_kind) for d in calls] == ["click"]
        assert (calls[0].x, calls[0].y) == (300, 420)
        # Structured directives execute directly: no fast-tier resolution call.
        assert len(seen["reflex_prompts"]) == 1
        assert bus.events("result")[0].payload["action_kind"] == "click"
    finally:
        gate.set()
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task
        await cs.dispose()


@pytest.mark.asyncio()
async def test_stale_generation_directive_is_ignored(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directive from a previous generation never executes; a current one does."""
    gate = asyncio.Event()
    cs, seen = _session(
        isolated_env,
        "stale_generation",
        reflex_body=_delegate_reflex_body(),
        s2_gate=gate,
    )
    calls: list[Any] = []
    _recording_exec(monkeypatch, calls)
    await _install_cache(cs, _ScriptedDesktopCache(_SNAP))
    try:
        # Turn 1 (generation 1) completes.
        gate.set()
        await asyncio.wait_for(cs.prompt("first question"), timeout=5.0)
        # A late directive stamped with the finished generation.
        stale = publish_directive(
            cs._session_id,
            "click an old button",
            "Old plan",
            action={"action_kind": "click", "x": 5, "y": 6},
        )
        assert stale is not None and stale.generation == 1
        # Turn 2 advances the generation: the stale directive is inert.
        seen["s2_started"].clear()
        gate.clear()
        task = asyncio.create_task(cs.prompt("second question"))
        await asyncio.wait_for(seen["s2_started"].wait(), timeout=3.0)
        await _wait_lane_done(cs)
        # Even a directive explicitly stamped with the old generation is ignored.
        publish_directive(
            cs._session_id,
            "click another old button",
            "Old plan",
            action={"action_kind": "click", "x": 7, "y": 8},
            generation=1,
        )
        await asyncio.sleep(0.8)  # several bounded listener slices
        assert calls == []
        assert current_directive(cs._session_id) is None
        # A current-generation directive is still executed in this live turn.
        publish_directive(
            cs._session_id,
            "click Send",
            "Send",
            action={"action_kind": "click", "x": 90, "y": 95},
        )
        await _wait_until(lambda: len(calls) == 1)
        gate.set()
        await asyncio.wait_for(task, timeout=5.0)
        assert [str(d.action_kind) for d in calls] == ["click"]
        assert (calls[0].x, calls[0].y) == (90, 95)
    finally:
        gate.set()
        await cs.dispose()


@pytest.mark.asyncio()
async def test_next_utterance_does_not_swallow_a_current_directive(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A current directive is honoured in its own turn; the next turn is clean."""
    gate = asyncio.Event()
    cs, seen = _session(
        isolated_env,
        "next_utterance",
        reflex_body=_delegate_reflex_body(),
        s2_gate=gate,
    )
    calls: list[Any] = []
    _recording_exec(monkeypatch, calls)
    await _install_cache(cs, _ScriptedDesktopCache(_SNAP))
    try:
        task = asyncio.create_task(cs.prompt("first question"))
        await asyncio.wait_for(seen["s2_started"].wait(), timeout=3.0)
        await _wait_lane_done(cs)
        publish_directive(
            cs._session_id,
            "click Send",
            "Send",
            action={"action_kind": "click", "x": 11, "y": 22},
        )
        await _wait_until(lambda: len(calls) == 1)
        gate.set()
        await asyncio.wait_for(task, timeout=5.0)

        # The next utterance starts a fresh generation: the honoured directive is
        # not re-executed, and it does not leak into the next lane's prompt.
        seen["s2_started"].clear()
        gate.clear()
        next_task = asyncio.create_task(cs.prompt("second question"))
        await asyncio.wait_for(seen["s2_started"].wait(), timeout=3.0)
        gate.set()
        await asyncio.wait_for(next_task, timeout=5.0)
        assert len(calls) == 1
        assert (calls[0].x, calls[0].y) == (11, 22)
        assert len(seen["reflex_prompts"]) == 2
        assert "Current directive" not in seen["reflex_prompts"][1]
    finally:
        gate.set()
        await cs.dispose()


@pytest.mark.asyncio()
async def test_directive_during_lane_model_call_executes_exactly_one_action(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directive landing while Lane 1's model call is pending wins; one action only."""
    gate = asyncio.Event()
    reflex_gate = asyncio.Event()
    cs, seen = _session(
        isolated_env,
        "mid_model_call",
        reflex_body=[_click_reflex_body(), _click_reflex_body()],
        s2_gate=gate,
        reflex_gate=reflex_gate,
    )
    calls: list[Any] = []
    _recording_exec(monkeypatch, calls)
    await _install_cache(cs, _ScriptedDesktopCache(_SNAP))
    task = asyncio.create_task(cs.prompt("click the button"))
    try:
        await asyncio.wait_for(seen["reflex_started"].wait(), timeout=3.0)
        # The lane's model call is pending; the bounded listener is already waiting.
        directive = publish_directive(
            cs._session_id,
            "click Send",
            "Send reply",
            action={
                "action_kind": "click",
                "x": 300,
                "y": 420,
                "target_app_id": "com.apple.Notes",
            },
        )
        assert directive is not None and directive.generation == 1
        await _wait_until(lambda: len(calls) == 1)
        assert (calls[0].x, calls[0].y) == (300, 420)
        # Let Lane 1's own model decision (click 120,240) arrive: the directive
        # already claimed by the listener supersedes it — the lane yields and
        # never runs the model's click.
        reflex_gate.set()
        await asyncio.sleep(0.15)
        assert [(d.x, d.y) for d in calls] == [(300, 420)]
        gate.set()
        await asyncio.wait_for(task, timeout=5.0)
        assert [(d.x, d.y) for d in calls] == [(300, 420)]
        assert len(calls) == 1
    finally:
        reflex_gate.set()
        gate.set()
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task
        await cs.dispose()


# ---------------------------------------------------------------------------
# Goal directives: the background loop hands the fast loop a multi-step goal
# ---------------------------------------------------------------------------


def test_decision_from_goal_directive_maps_goal_and_fences_generation() -> None:
    """A GOAL directive becomes the fast loop's multi-step ``command_goal`` decision."""
    event = TurnEvent(
        kind="directive",
        generation=4,
        payload={
            "text": "book a table",
            "goal": "Search OpenTable for 2 at 7pm and select the first slot",
            "plan_hint": "Booking",
            "action": {"target_app_id": "com.google.Chrome"},
        },
        seq=2,
    )
    decision = decision_from_goal_directive(event, current_generation=4)
    assert decision is not None
    assert decision.action_kind == "command_goal"
    assert decision.goal == "Search OpenTable for 2 at 7pm and select the first slot"
    assert decision.target_app_id == "com.google.Chrome"
    assert decision.needs_system2 is False
    assert decision.intent_class == "safe_immediate_action"
    assert decision.hud_step == "Booking"
    assert decision.action_kind in REFLEX_DESKTOP_ACTIONS
    # Without goal text the event is an ordinary (step) directive, never a goal.
    assert (
        decision_from_goal_directive(
            TurnEvent(kind="directive", generation=4, payload={"text": "click Send"}, seq=3),
            current_generation=4,
        )
        is None
    )
    # A superseded generation is inert.
    assert decision_from_goal_directive(event, current_generation=5) is None


@pytest.mark.asyncio()
async def test_evaluate_reflex_safety_gates_a_command_goal(
    isolated_env: Path,
) -> None:
    """The goal directive rides the same code-enforced reflex safety gate."""
    store = ComputerPolicyStore(isolated_env)
    decision = decision_from_goal_directive(
        TurnEvent(
            kind="directive",
            generation=1,
            payload={"text": "x", "goal": "Search OpenTable"},
            seq=1,
        ),
        current_generation=1,
    )
    assert decision is not None
    verdict = await evaluate_reflex_safety(
        decision=decision,
        snapshot=_SNAP,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
        policy_store=store,
    )
    assert verdict.allowed is True
    assert verdict.normalized_app_id == "com.apple.notes"
    # An empty goal fails closed.
    empty = ReflexDecision(
        intent_class="safe_immediate_action", action_kind="command_goal", goal="  "
    )
    denied = await evaluate_reflex_safety(
        decision=empty,
        snapshot=_SNAP,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
        policy_store=store,
    )
    assert denied.allowed is False
    assert denied.reason == "missing_command_goal"


@pytest.mark.asyncio()
async def test_execute_safe_reflex_action_command_goal_dispatches_op_command() -> None:
    """The goal runs through the real System-1 command op, not one reflex action."""
    decision = ReflexDecision(
        intent_class="safe_immediate_action",
        action_kind="command_goal",
        goal="Search OpenTable for 2 at 7pm and select the first slot",
        target_app_id="com.google.Chrome",
        needs_system2=False,
    )
    dispatched: list[dict[str, Any]] = []

    async def _dispatch(args: dict[str, Any]) -> ToolResult:
        dispatched.append(dict(args))
        return ToolResult(
            tool_call_id="t",
            tool_name="computer",
            content=[],
            details={"ok": True, "stop_reason": "done", "steps": []},
            is_error=False,
        )

    ok, worker_id, err = await execute_safe_reflex_action(
        decision=decision,
        normalized_app_id="com.google.chrome",
        controller=None,
        dispatch=_dispatch,
    )
    assert (ok, worker_id, err) == (True, None, None)
    assert dispatched == [
        {
            "op": "command",
            "command": "Search OpenTable for 2 at 7pm and select the first slot",
            "app_id": "com.google.Chrome",
            "cursor_scope": "desktop",
        }
    ]

    async def _fail(args: dict[str, Any]) -> ToolResult:
        return ToolResult(
            tool_call_id="t",
            tool_name="computer",
            content=[],
            details={"ok": False, "code": "policy_denied"},
            is_error=True,
        )

    ok, worker_id, err = await execute_safe_reflex_action(
        decision=decision,
        normalized_app_id="com.google.chrome",
        controller=None,
        dispatch=_fail,
    )
    assert (ok, err) == (False, "policy_denied")
    # A missing goal never reaches the tool.
    empty = ReflexDecision(
        intent_class="safe_immediate_action",
        action_kind="command_goal",
        goal="",
        target_app_id="com.google.Chrome",
    )
    ok, _, err = await execute_safe_reflex_action(
        decision=empty,
        normalized_app_id="com.google.chrome",
        controller=None,
        dispatch=_dispatch,
    )
    assert (ok, err) == (False, "missing_command_goal")
    assert len(dispatched) == 1


@pytest.mark.asyncio()
@pytest.mark.parametrize("fast_only", [True, False])
async def test_after_lane_goal_directive_runs_the_command_planner_not_the_reflex_model(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch, fast_only: bool
) -> None:
    """A goal directive after Lane 1 finished becomes the multi-step command decision."""
    gate = asyncio.Event()
    cs, seen = _session(
        isolated_env,
        "after_lane_goal",
        reflex_body=_delegate_reflex_body(),
        s2_gate=gate,
    )
    calls: list[Any] = []
    _recording_exec(monkeypatch, calls)
    await _install_cache(cs, _ScriptedDesktopCache(_SNAP))
    if fast_only:
        tiers = replace(_REFLEX_TIERS, fast=_REFLEX_TIERS.mini, mini=None)
        monkeypatch.setattr(cs, "resolve_model_tiers", lambda: tiers)
    bus = get_or_create(cs._session_id)
    goal = "Search OpenTable for 2 at 7pm and select the first slot"
    task = asyncio.create_task(cs.prompt("book a table for two at Hwaro on New Year's Eve"))
    try:
        await asyncio.wait_for(seen["s2_started"].wait(), timeout=3.0)
        await _wait_lane_done(cs)
        assert calls == [] and len(seen["reflex_prompts"]) == 1
        cs.publish_turn_directive(
            goal, "Booking", goal=goal, action={"target_app_id": "com.apple.Notes"}
        )
        await _wait_until(lambda: len(calls) == 1)
        gate.set()
        await asyncio.wait_for(task, timeout=5.0)
        assert [str(d.action_kind) for d in calls] == ["command_goal"]
        assert calls[0].goal == goal
        assert calls[0].target_app_id == "com.apple.Notes"
        # The goal runs the System-1 command planner: no fast-tier decision call.
        assert len(seen["reflex_prompts"]) == 1
        results = bus.events("result")
        assert [r.payload["action_kind"] for r in results] == ["command_goal"]
        assert [r.payload["status"] for r in results] == ["succeeded"]
    finally:
        gate.set()
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task
        await cs.dispose()


@pytest.mark.asyncio()
async def test_goal_directive_outlives_the_background_turn_it_was_handed_over_in(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (review MAJOR-1): a slow GOAL dispatch survives the turn ending.

    A ``command_goal`` runs the System-1 ``computer(op='command')`` planner far
    longer than a single reflex action. When the background brain hands a goal
    over and then answers (``super().prompt()`` returns), the turn finalizer used
    to cancel the directive task — killing the goal mid-dispatch with no result
    and no receipt. The goal now owns a detached task and the finished turn is
    held open until it lands.
    """
    gate = asyncio.Event()
    cs, seen = _session(
        isolated_env,
        "goal_outlives_turn",
        reflex_body=_delegate_reflex_body(),
        s2_gate=gate,
    )
    states: list[str] = []
    decisions: list[Any] = []

    async def _slow_exec(**kwargs: Any) -> tuple[bool, str | None, str | None]:
        decisions.append(kwargs["decision"])
        try:
            await asyncio.sleep(0.3)
        except asyncio.CancelledError:
            states.append("cancelled")
            raise
        states.append("returned")
        return True, None, None

    monkeypatch.setattr(computer_session_mod, "execute_safe_reflex_action", _slow_exec)
    await _install_cache(cs, _ScriptedDesktopCache(_SNAP))
    bus = get_or_create(cs._session_id)
    goal = "Search OpenTable for 2 at 7pm and select the first slot"
    task = asyncio.create_task(cs.prompt("book a table for two at Hwaro"))
    try:
        await asyncio.wait_for(seen["s2_started"].wait(), timeout=3.0)
        ledger = cs._active_ledger
        assert ledger is not None
        await _wait_lane_done(cs)
        cs.publish_turn_directive(
            goal, "Booking", goal=goal, action={"target_app_id": "com.apple.Notes"}
        )
        await _wait_until(lambda: len(decisions) == 1)
        # The background brain answers now: the turn returns while the goal's
        # dispatch (0.3 s) is still in flight. Before the fix this cancelled it.
        gate.set()
        await asyncio.wait_for(task, timeout=5.0)
        assert states == ["returned"]
        assert [str(d.action_kind) for d in decisions] == ["command_goal"]
        assert cs._goal_tasks == set()
        results = bus.events("result")
        assert [r.payload["action_kind"] for r in results] == ["command_goal"]
        assert [r.payload["status"] for r in results] == ["succeeded"]
        assert [r.action_kind for r in ledger.receipts] == ["command_goal"]
        assert [r.status for r in ledger.receipts] == ["succeeded"]
    finally:
        gate.set()
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task
        await cs.dispose()


def test_mentioned_app_survives_roster_truncation_without_growing_the_prompt() -> None:
    apps = [{"app_id": f"org.sample.app{i}", "name": f"App{i}"} for i in range(30)]
    apps.append({"app_id": "org.sample.DeepBlue", "name": "Deep Blue"})
    roster = DesktopContextCache._parse_apps_result({"apps": apps}).running_apps
    snap = replace(_SNAP, running_apps=roster)
    rendered = build_reflex_user_prompt("Switch to deep blue.", snap)
    assert "Deep Blue(org.sample.DeepBlue)" in rendered
    assert rendered.count("(org.sample.") == 8
    assert "partial" in rendered
    assert "Deep Blue" not in build_reflex_user_prompt("Which app is open?", snap)


@pytest.mark.asyncio()
async def test_reflex_acts_while_background_busy_without_classifying_fallbacks(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = asyncio.Event()
    cs, seen = _session(
        isolated_env,
        "fast_before_fork",
        reflex_body={
            "intent_class": "safe_immediate_action",
            "action_kind": "focus_app",
            "target_app_id": "org.sample.DeepBlue",
            "needs_system2": False,
        },
        s2_gate=gate,
    )
    calls: list[Any] = []
    _recording_exec(monkeypatch, calls)
    tiers = replace(_REFLEX_TIERS, fast=_REFLEX_TIERS.mini, mini=None)
    loop = asyncio.get_running_loop()
    tier_started = asyncio.Event()
    classification_calls: list[Any] = []

    def resolve() -> ResolvedModelTiers:
        loop.call_soon_threadsafe(tier_started.set)
        return tiers

    class ColdDesktopCache(_ScriptedDesktopCache):
        async def snapshot(self, **kw: Any) -> FrontmostContextSnapshot:
            # A desktop probe waiting for the independent local tier read
            # cannot finish if we ran the two operations in series.
            await tier_started.wait()
            return await super().snapshot(**kw)

    async def classify(resolved: ResolvedModelTiers) -> tuple[TierTarget, ...]:
        classification_calls.append(resolved)
        return ()

    monkeypatch.setattr(cs, "resolve_model_tiers", resolve)
    monkeypatch.setattr(cs._tier_resolver, "resolve_reflex_candidates", classify)
    roster = (("org.sample.DeepBlue", "Deep Blue"),)
    await _install_cache(cs, ColdDesktopCache(replace(_SNAP, app_id=None, running_apps=roster)))
    try:
        await asyncio.wait_for(
            cs.prompt("Switch to Deep Blue", input_mode="dictated", on_screen=True), timeout=10
        )
        assert not classification_calls
        assert len(seen["reflex_prompts"]) == 1
        assert [d.target_app_id for d in calls] == ["org.sample.DeepBlue"]
        bus = get_or_create(cs._session_id)
        assert not bus.events("handoff")
        assert [r.payload["status"] for r in bus.events("result")] == ["succeeded"]
    finally:
        gate.set()
        await cs.dispose()


@pytest.mark.asyncio()
@pytest.mark.parametrize("race", ["none", "stop", "duplicate"])
async def test_app_opening_copy_is_off_loop_and_shared_with_tool_plan(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch, race: str
) -> None:
    from local_operator.i18n import text

    gate = asyncio.Event()
    cs, _ = _session(
        isolated_env,
        "opening_copy",
        reflex_body={
            "intent_class": "safe_immediate_action",
            "action_kind": "focus_app",
            "target_app_id": "org.sample.DeepBlue",
            "hud_step": "Model-supplied success",
            "needs_system2": False,
        },
        s2_gate=gate,
    )
    await _install_cache(cs, _ScriptedDesktopCache(_SNAP))
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    started, finished = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    render = computer_session_mod._app_text
    labels: list[str] = []
    plans: list[str] = []
    events: list[Any] = []
    cs.subscribe(events.append)

    def cold_render(message: Any) -> str:
        assert threading.get_ident() != loop_thread
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=5)
        labels.append(render(message))
        loop.call_soon_threadsafe(finished.set)
        return labels[-1]

    async def never_execute(*args: Any, **kwargs: Any) -> ToolResult:
        pytest.fail("the host must stay synthetic")

    async def runner(plan: Any, *_args: Any, **_kwargs: Any) -> ToolResult:
        plans.append(plan.intent)
        return ToolResult(
            tool_call_id=plan.call.id,
            content=[],
            details={"apps": [{"app_id": "org.sample.DeepBlue", "frontmost": True}]},
        )

    # Keep the scoped dispatch and real plan, replacing only the host runner.
    cs._tools.append(
        AgentTool(
            name="computer",
            label="Computer",
            description="Test",
            parameters={"type": "object", "properties": {}},
            execute=never_execute,
        )
    )
    cs._wrap_computer_tool_for_dedup()
    monkeypatch.setattr(cs._loop, "_runner_result", runner)
    monkeypatch.setattr(computer_session_mod, "_app_text", cold_render)
    monkeypatch.setattr(text, "_active_locale", "en")
    task = asyncio.create_task(cs.prompt("Switch to Deep Blue", on_screen=True))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert not cs._action_gate.locked()
        assert not plans
        if race == "stop":
            cs.abort()
        elif race == "duplicate":
            cs._turn_bus().actions.mark_system2("focus_app", "org.sample.DeepBlue")
        release.set()
        await asyncio.wait_for(finished.wait(), timeout=5)
        await _wait_lane_done(cs)
        gate.set()
        await asyncio.wait_for(task, timeout=5)
        if race == "none":
            # The same live session must follow a language change on its next action.
            gate.clear()
            monkeypatch.setattr(text, "_active_locale", "fr")
            await asyncio.wait_for(cs.prompt("Switch to Deep Blue", on_screen=True), timeout=10)
            assert len(labels) == 2 and labels[0] != labels[1]
        acting = [
            e.step for e in events if isinstance(e, ComputerHudDisplayEvent) and e.state == "acting"
        ]
        assert plans == acting == (labels if race == "none" else [])
    finally:
        release.set()
        gate.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await cs.dispose()


@pytest.mark.asyncio()
async def test_live_voice_steer_restarts_reflex_only_after_delivery(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new local on-screen steer gets one fast effect while the brain continues."""
    gate = asyncio.Event()
    cs, seen = _session(
        isolated_env,
        "fast_steer",
        reflex_body=[
            _delegate_reflex_body(),
            {
                "intent_class": "safe_immediate_action",
                "action_kind": "focus_app",
                "target_app_id": "org.sample.DeepBlue",
                "target_label": "Deep Blue",
                "needs_system2": False,
            },
        ],
        s2_gate=gate,
    )
    await _install_cache(cs, _ScriptedDesktopCache(_SNAP))
    tiers = replace(_REFLEX_TIERS, fast=_REFLEX_TIERS.mini, mini=None)
    monkeypatch.setattr(cs, "resolve_model_tiers", lambda: tiers)
    calls: list[Any] = []
    _recording_exec(monkeypatch, calls)
    task = asyncio.create_task(cs.prompt("Plan the trip", on_screen=True))
    try:
        await asyncio.wait_for(seen["s2_started"].wait(), timeout=10)
        await _wait_lane_done(cs)
        seen["s2_started"].clear()
        cs.steer("Switch to Deep Blue", input_mode="dictated", on_screen=True)
        assert not calls
        await asyncio.wait_for(seen["s2_started"].wait(), timeout=10)
        await _wait_until(lambda: len(calls) == 1)
        assert [d.target_app_id for d in calls] == ["org.sample.DeepBlue"]
        assert "Switch to Deep Blue" in seen["reflex_prompts"][-1]

        async def duplicate(*args: Any) -> ToolResult:
            pytest.fail("the background loop repeated the focus")

        result = await cs._execute_computer_tool_with_dedup(
            duplicate, "s2", {"op": "apps", "operation": "focus", "app_id": "org.sample.DeepBlue"}
        )
        assert not result.is_error
        assert "already_executed_by_reflex" in str(result.content)
        assert (
            computer_session_mod._map_computer_act_to_reflex_kind(
                {
                    "op": "apps",
                    "operation": "focus",
                    "app_id": "org.sample.DeepBlue",
                    "window_id": "42",
                }
            )[0]
            is None
        )
        # An error or a discovery call leaves the last successful focus
        # intact. An actual intervening switch invalidates that receipt even
        # inside the 5s dedup window: A → B → A must really return to A.
        focused: list[str] = []

        async def switch(call_id: str, params: dict[str, Any], *_args: Any) -> ToolResult:
            if call_id != "failed" and params["operation"] == "focus":
                focused.append(params["app_id"])
            return ToolResult(
                tool_call_id=call_id,
                tool_name="computer",
                content=[],
                is_error=call_id == "failed",
            )

        a = {"op": "apps", "operation": "focus", "app_id": "org.sample.DeepBlue"}
        b = {**a, "app_id": "com.apple.Notes"}
        await cs._execute_computer_tool_with_dedup(switch, "failed", b)
        for operation in ("status", "observe", "apps"):
            await cs._execute_computer_tool_with_dedup(
                switch, "read", {"op": operation, "operation": "list"}
            )
        await cs._execute_computer_tool_with_dedup(duplicate, "still-focused", a)
        await cs._execute_computer_tool_with_dedup(switch, "away", b)
        await cs._execute_computer_tool_with_dedup(switch, "return", a)
        assert focused == ["com.apple.Notes", "org.sample.DeepBlue"]
        gate.set()
        await asyncio.wait_for(task, timeout=10)
        assert len(seen["reflex_prompts"]) == 2
        assert len(calls) == 1
    finally:
        gate.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await cs.dispose()


@pytest.mark.asyncio()
@pytest.mark.parametrize("away", ["none", "focus", "window"])
async def test_background_focus_replay_respects_intervening_actions(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch, away: str
) -> None:
    """The reverse path uses the conversation bus, not the turn receipt list."""
    cs, _ = _session(
        isolated_env,
        "focus_reverse",
        reflex_body={
            "intent_class": "safe_immediate_action",
            "action_kind": "focus_app",
            "target_app_id": "org.sample.DeepBlue",
            "needs_system2": False,
        },
        s2_delay_s=0.5,
    )
    await _install_cache(cs, _ScriptedDesktopCache(_SNAP))
    calls: list[Any] = []
    _recording_exec(monkeypatch, calls)

    async def successful(call_id: str, *_args: Any) -> ToolResult:
        return ToolResult(tool_call_id=call_id, tool_name="computer", content=[], is_error=False)

    try:
        bus = cs._turn_bus()
        a = {"op": "apps", "operation": "focus", "app_id": "org.sample.DeepBlue"}
        await cs._execute_computer_tool_with_dedup(successful, "initial", a)
        if away != "none":
            b = {**a, "app_id": "com.apple.Notes"}
            if away == "window":
                b["window_id"] = "42"
            await cs._execute_computer_tool_with_dedup(successful, "away", b)
        await cs._execute_computer_tool_with_dedup(successful, "read", {"op": "apps"})
        assert bus.actions.seen("focus_app", a["app_id"], owner=ACTION_OWNER_SYSTEM2)
        await asyncio.wait_for(cs.prompt("Switch to Deep Blue", on_screen=True), timeout=5)
        assert [d.target_app_id for d in calls] == ([] if away == "none" else [a["app_id"]])
    finally:
        await cs.dispose()


@pytest.mark.asyncio()
@pytest.mark.parametrize(
    ("outcome", "terminal"),
    [
        ("success", None),
        ("failure", None),
        ("early_failure", None),
        ("recovered", None),
        ("stop", None),
        ("superseded", None),
        ("timeout", None),
        ("model_pending", None),
        ("success", "done"),
        ("failure", "done"),
        ("early_failure", "done"),
        ("failure", "delegated"),
        ("success", "delegated"),
        ("timeout", "done"),
        ("stop", "done"),
        ("superseded", "done"),
        ("failure", "error"),
    ],
)
async def test_steered_action_settles_after_dispatch_not_background_end(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch, outcome: str, terminal: str | None
) -> None:
    """The background answer arrives while the correction is still at the host."""
    gate, started, release, cancelled = (asyncio.Event() for _ in range(4))
    cs, seen = _session(
        isolated_env,
        "steer_race",
        reflex_body=[
            _delegate_reflex_body(),
            {
                "intent_class": "safe_immediate_action",
                "action_kind": "focus_app",
                "target_app_id": "org.sample.DeepBlue",
                "needs_system2": False,
                "hud_step": "Deep Blue focused",
                "hud_text": "Deep Blue focused.",
            },
        ],
        s2_gate=gate,
    )
    await _install_cache(cs, _ScriptedDesktopCache(_SNAP))
    events: list[Any] = []
    cs.subscribe(events.append)

    async def hold() -> None:
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    async def execute(**kwargs: Any) -> tuple[bool, None, str | None]:
        assert outcome != "model_pending", "unclaimed action ran after settlement"
        await hold()
        return (
            (False, None, "frontmost_unverified")
            if outcome in {"failure", "early_failure", "recovered"}
            else (True, None, None)
        )

    monkeypatch.setattr(computer_session_mod, "execute_safe_reflex_action", execute)
    task = asyncio.create_task(cs.prompt("Plan the trip", on_screen=True))
    try:
        await asyncio.wait_for(seen["s2_started"].wait(), timeout=10)
        await _wait_lane_done(cs)
        if outcome == "model_pending":
            invoke = cs._invoke_reflex_candidates

            async def pending(**kwargs: Any) -> Any:
                await hold()
                return await invoke(**kwargs)

            monkeypatch.setattr(cs, "_invoke_reflex_candidates", pending)
        if outcome == "timeout":
            monkeypatch.setattr(computer_session_mod, "DEFAULT_CALL_TIMEOUT_S", 0.05)
        cs.steer("Switch to Deep Blue", input_mode="dictated", on_screen=True)
        await asyncio.wait_for(started.wait(), timeout=10)
        ledger = cs._active_ledger
        assert ledger is not None
        if outcome in {"early_failure", "recovered"}:
            release.set()
            await _wait_until(lambda: bool(ledger.receipts))
        if outcome == "recovered":

            async def recover(call_id: str, *_args: Any) -> ToolResult:
                return ToolResult(
                    tool_call_id=call_id, tool_name="computer", content=[], is_error=False
                )

            await cs._execute_computer_tool_with_dedup(
                recover,
                "retry",
                {"op": "apps", "operation": "focus", "app_id": "org.sample.DeepBlue"},
            )
        # Use the live tool with speech enabled. A genuine error can
        # supersede an optimistic card while the host is still pending.
        if terminal is not None:
            tool = cs._computer_hud_tool
            assert tool is not None
            for state in (("done", "error") if terminal == "error" else (terminal,)):
                result = await tool.execute(
                    f"early-{state}",
                    {
                        "state": state,
                        "text": "Host declined." if state == "error" else "Deep Blue focused.",
                        "speak": True,
                    },
                    None,
                    None,
                    cast(Any, None),
                )
                assert not result.is_error
        after = len(events)
        gate.set()
        await _wait_until(lambda: any(isinstance(e, AgentEndEvent) for e in events[after:]))
        if terminal is not None:
            assert not any(
                isinstance(e, ComputerHudDisplayEvent) and e.state in ("done", "delegated")
                for e in events
            )
        if outcome in {"success", "failure", "stop", "superseded"}:
            assert not any(isinstance(e, ComputerTurnSettledEvent) for e in events)
            assert not cancelled.is_set()
            if outcome == "stop":
                cs.abort()
            elif outcome == "superseded":
                cs.steer("Only tell me about it", on_screen=False)
            else:
                release.set()
        if outcome != "model_pending":
            acting = [
                e for e in events if isinstance(e, ComputerHudDisplayEvent) and e.state == "acting"
            ]
            assert acting
            assert all("focused" not in (e.text + (e.step or "")) for e in acting)
        await asyncio.wait_for(task, timeout=5)
        if outcome in {"success", "failure", "early_failure", "recovered"}:
            assert not cancelled.is_set()
            assert [r.status for r in ledger.receipts] == [
                "succeeded" if outcome == "success" else "failed"
            ]
        else:
            await asyncio.wait_for(cancelled.wait(), timeout=2)
            assert not any(r.status == "succeeded" for r in ledger.receipts)
        settled = [
            e.outcome
            for e in events
            if isinstance(e, ComputerTurnSettledEvent) and e.generation == ledger.generation
        ]
        if outcome == "superseded":
            assert not settled
            assert not any(
                isinstance(e, ComputerTurnSettledEvent) and e.outcome == "stopped" for e in events
            )
        else:
            assert settled == ["stopped" if outcome == "stop" else "complete"]
        errors = [
            e for e in events if isinstance(e, ComputerHudDisplayEvent) and e.state == "error"
        ]
        assert bool(errors) == (outcome in {"failure", "early_failure", "timeout"})
        if terminal == "error":
            assert [e.text for e in errors] == ["Host declined."]
        if terminal is not None:
            done = [
                e
                for e in events
                if isinstance(e, ComputerHudDisplayEvent)
                and e.state in ("done", "delegated")
                and e.generation == ledger.generation
            ]
            assert [(e.state, e.text, e.speak) for e in done] == (
                [(terminal, "Deep Blue focused.", True)] if outcome == "success" else []
            )
            if done or errors:
                card = (done or errors)[0]
                assert events.index(card) < next(
                    i for i, e in enumerate(events) if isinstance(e, ComputerTurnSettledEvent)
                )
    finally:
        gate.set()
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await cs.dispose()


@pytest.mark.asyncio()
@pytest.mark.parametrize("source", ["worker", "remote", "machine", "offscreen", "stop"])
async def test_steer_never_forks_an_unowned_or_stopped_action(
    source: str, isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = asyncio.Event()
    cs, seen = _session(
        isolated_env,
        "restricted_steer",
        reflex_body=[_delegate_reflex_body(), _click_reflex_body()],
        s2_gate=gate,
    )
    await _install_cache(cs, _ScriptedDesktopCache(_SNAP))
    calls: list[Any] = []
    _recording_exec(monkeypatch, calls)
    task = asyncio.create_task(cs.prompt("What is next?", on_screen=True))
    try:
        await asyncio.wait_for(seen["s2_started"].wait(), timeout=10)
        await _wait_lane_done(cs)
        if source == "worker":
            monkeypatch.setattr(cs, "_schedule_worker_steers", lambda *a, **k: ["active"])
        cs.steer(
            "Do not switch to Deep Blue",
            input_mode="dictated",
            on_screen=source != "offscreen",
            machine_input=source == "machine",
            owner_typed=source != "remote",
        )
        if source == "stop":
            cs.abort()
        gate.set()
        await asyncio.wait_for(task, timeout=10)
        assert len(seen["reflex_prompts"]) == 1
        assert not calls
    finally:
        gate.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await cs.dispose()
