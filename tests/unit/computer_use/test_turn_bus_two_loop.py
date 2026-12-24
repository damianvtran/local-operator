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
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.computer_use import session as computer_session_mod
from local_operator.computer_use.dual_process import (
    FrontmostContextSnapshot,
    ReflexDecision,
    ReflexHandoff,
    classify_launch_track,
    decision_from_directive,
    deterministic_ack_step,
    initial_ack_step,
    reflex_handoff,
)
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
    Message,
    StreamEndEvent,
    StreamStartEvent,
    StreamTextDelta,
    ToolContext,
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
    reflex_body: dict[str, Any],
    s2_delay_s: float,
) -> tuple[ComputerSession, dict[str, Any]]:
    sdir = isolated_env / "sessions" / name
    sdir.mkdir(parents=True)
    seen: dict[str, Any] = {"reflex_prompts": [], "s2_calls": 0}

    async def _stream_fn(request: Any, signal: Any = None) -> Any:
        if getattr(request, "purpose", "") == "computer_reflex":
            seen["reflex_prompts"].append(request.messages[-1].content[0].text)
            yield StreamStartEvent()
            yield StreamTextDelta(delta=json.dumps(reflex_body))
            yield StreamEndEvent(stop_reason="stop")
            return
        seen["s2_calls"] += 1
        deadline = time.perf_counter() + s2_delay_s
        while time.perf_counter() < deadline:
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
async def test_handoff_publishes_event_and_rides_the_background_turn(isolated_env: Path) -> None:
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
    await _install_cache(cs, _ScriptedDesktopCache(_SNAP))
    bus = get_or_create(cs._session_id)
    try:
        await asyncio.wait_for(cs.prompt("reply to Bob on Slack"), timeout=5.0)
        handoffs = bus.events("handoff")
        assert len(handoffs) == 1
        event = handoffs[0]
        assert event.payload["utterance"] == "reply to Bob on Slack"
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
        self.directives: list[tuple[str, str]] = []

    def emit_hud_display(self, **kwargs: Any) -> Any:
        from types import SimpleNamespace

        self.emitted.append(kwargs)
        return SimpleNamespace(hud_seq=len(self.emitted), **kwargs)

    def publish_turn_directive(self, text: str, plan_hint: str = "") -> None:
        self.directives.append((text, plan_hint))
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
    assert fake.directives == [("click the #general channel", "Open channel")]
    # Without a directive the tool publishes nothing on the bus.
    plain = await tool.execute(
        "tc-hud-2", {"text": "Still working", "state": "answering"}, None, None, ctx
    )
    assert not plain.is_error
    assert fake.directives == [("click the #general channel", "Open channel")]
    assert len(fake.emitted) == 2
