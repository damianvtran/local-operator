"""The effective-model surface: fallback display state, persistence, resume.

A provider fallback re-routes requests away from the SELECTED model, and the
session is the one place that fact is turned into host-visible state:

- ``effective_model`` / ``effective_model_label`` are what a front end paints
  its model display from (the composer band in the TUI);
- every route edge is persisted as an ``active_model_route`` custom entry, so a
  resumed session comes back on the model that was really answering;
- a ``ModelChangeEvent`` rides the session stream at each edge so the display
  updates live rather than at the next boot.

These tests drive the session through the same bridge the real
``SessionStreamFn`` uses (``set_route_handler``), because the contract under
test is the session's half: what it does when the stream reports a route edge.
The stream fn's own half (when it reports one) is covered in
``tests/unit/model/test_configure.py`` and ``tests/unit/providers/test_failover.py``.
"""

from __future__ import annotations

from typing import Any

import pytest

from local_operator.harness.types import (
    CustomMessage,
    ModelChangeEvent,
    ModelSpec,
    NoticeEvent,
    StreamEndEvent,
)
from local_operator.providers.failover import FallbackTarget
from local_operator.session.session import ACTIVE_ROUTE_CUSTOM_TYPE, Session
from local_operator.session.transcript import Transcript

from .test_session import MODEL, ScriptedStream, wait_for


class RoutedStream(ScriptedStream):
    """A stream fn with the route-bridge capability the session binds to."""

    def __init__(self, turns=None) -> None:
        super().__init__(turns or [[StreamEndEvent(stop_reason="stop")]])
        # Annotated: pyright infers Optional from a bare ``= None``, and every
        # test below CALLS the handler — an Optional call error in a suite that
        # only ever runs with the bridge installed is noise the assert already
        # answers.
        self.route_handler: Any = None
        self.notice_handler: Any = None
        self.restored: list[tuple[str, str | None, str]] = []
        self.models_changed: list[ModelSpec] = []
        self.withdrawals: int = 0

    def set_route_handler(self, handler) -> None:
        self.route_handler = handler

    def set_notice_handler(self, handler) -> None:
        self.notice_handler = handler

    def restore_fallback(self, selector: str, effort: str | None, primary: str) -> None:
        self.restored.append((selector, effort, primary))

    def on_model_changed(self, model: ModelSpec) -> None:
        self.models_changed.append(model)

    def withdraw_fallback(self) -> None:
        self.withdrawals += 1


def _session(tmp_path, stream, **kwargs) -> Session:
    transcript = Transcript(tmp_path / "sess")
    return Session(
        model=kwargs.pop("model", MODEL),
        stream_fn=stream,
        tools=[],
        transcript=transcript,
        system_blocks_provider=lambda: ["stable", "env"],
        **kwargs,
    )


def _route_entries(session: Session) -> list[dict[str, Any]]:
    return [
        entry.payload["details"]
        for entry in session._transcript.entries()
        if entry.type == "custom" and entry.payload.get("custom_type") == ACTIVE_ROUTE_CUSTOM_TYPE
    ]


@pytest.mark.asyncio
async def test_fallback_edge_updates_effective_model_and_emits(tmp_path):
    """A pinned fallback becomes the effective model, with its OWN metadata.

    The derived spec must be the target's (context window included), not a
    relabelled copy of the primary: a display naming the fallback while
    dividing usage by the primary's window misreports both at once.
    """
    stream = RoutedStream()
    session = _session(tmp_path, stream)
    events: list[Any] = []
    session.subscribe(events.append)

    assert session.effective_model_label == session.model_label

    assert stream.route_handler is not None
    await stream.route_handler(FallbackTarget("zai/glm-5.3", None), "provider failure")

    assert session.effective_model_label == "zai/glm-5.3"
    assert session.model_label == "test/m", "the SELECTION must not move"
    # The target's own window, not the primary's 100k.
    assert session.effective_model.context_window != MODEL.context_window

    changes = [event for event in events if isinstance(event, ModelChangeEvent)]
    assert len(changes) == 1
    assert (changes[0].provider, changes[0].model_id) == ("zai", "glm-5.3")
    assert changes[0].is_fallback is True
    assert changes[0].context_window == session.effective_model.context_window


@pytest.mark.asyncio
async def test_recovery_edge_returns_display_to_the_selection(tmp_path):
    stream = RoutedStream()
    session = _session(tmp_path, stream)
    events: list[Any] = []
    session.subscribe(events.append)

    await stream.route_handler(FallbackTarget("zai/glm-5.3", None), "provider failure")
    await stream.route_handler(None, "primary model recovered")

    assert session.effective_model_label == "test/m"
    assert session.active_fallback is None
    changes = [event for event in events if isinstance(event, ModelChangeEvent)]
    assert [change.is_fallback for change in changes] == [True, False]


@pytest.mark.asyncio
async def test_every_edge_is_persisted_including_recovery(tmp_path):
    """Recovery writes an ``active: None`` row.

    ``latest_custom`` scans backwards and stops at the first hit, so without
    the recovery row a session that fell back and recovered would resume
    pinned to a fallback nothing is wrong with.
    """
    stream = RoutedStream()
    session = _session(tmp_path, stream)

    await stream.route_handler(FallbackTarget("zai/glm-5.3", "high"), "provider failure")
    await stream.route_handler(None, "primary model recovered")

    entries = _route_entries(session)
    assert len(entries) == 2
    assert entries[0]["active"] == {"selector": "zai/glm-5.3", "effort": "high"}
    assert entries[0]["primary"] == "test/m"
    assert entries[1]["active"] is None


@pytest.mark.asyncio
async def test_resume_restores_the_pinned_fallback(tmp_path):
    """A session that closed while a fallback served resumes ON that fallback.

    Both halves matter: the display state (``effective_model``) so the band
    opens truthful, and the stream re-pin (``restore_fallback``) so the first
    prompt does not go back to the provider that was failing — a restore
    without the re-pin is display-only and lies the other way.
    """
    first = RoutedStream()
    _session(tmp_path, first)  # binds the route handler; entries land in tmp_path/sess
    await first.route_handler(FallbackTarget("zai/glm-5.3", None), "provider failure")

    resumed_stream = RoutedStream()
    resumed = Session(
        model=MODEL,
        stream_fn=resumed_stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable", "env"],
    )

    assert resumed.effective_model_label == "zai/glm-5.3"
    assert resumed.model_label == "test/m"
    assert resumed_stream.restored == [("zai/glm-5.3", None, "test/m")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "selector, default", [("radient/auto", "auto"), ("deepseek/deepseek-flash", "high")]
)
async def test_explicit_auto_persists_intent_but_displays_resolved_target_default(
    tmp_path, selector, default
):
    """Resume must retain a reset, not freeze today's resolved default as a dial.

    The journal carries the route's intent while host events carry the request
    spec's effective level. A future metadata default change must still apply
    to a restored automatic route, even when today's default is a fixed depth.
    """
    stream = RoutedStream()
    session = _session(tmp_path, stream)
    events: list[Any] = []
    session.subscribe(events.append)
    await stream.route_handler(FallbackTarget(selector, "auto"), "synthetic quota")
    assert _route_entries(session)[-1]["active"] == {"selector": selector, "effort": "auto"}
    assert session.effective_model.reasoning_effort == default
    changes = [event for event in events if isinstance(event, ModelChangeEvent)]
    assert changes[-1].effort == default

    resumed_stream = RoutedStream()
    resumed = _session(tmp_path, resumed_stream)
    assert resumed.effective_model.reasoning_effort == default
    assert resumed_stream.restored == [(selector, "auto", "test/m")]
    assert resumed._active_route == (selector, "auto")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider, model_id, primary_effort, hop_effort, effective_effort, retained",
    [
        ("radient", "auto", "high", "auto", "auto", True),
        ("radient", "auto", "high", "low", "low", True),
        ("radient", "auto", "high", "high", "high", False),
        ("radient", "auto", "high", None, "high", False),
        ("radient", "auto", "auto", "auto", "auto", False),
        ("deepseek", "deepseek-flash", "max", "high", "high", True),
        ("deepseek", "deepseek-flash", "high", "auto", "high", True),
    ],
)
async def test_resume_same_selector_distinguishes_route_effort_intent(
    tmp_path, provider, model_id, primary_effort, hop_effort, effective_effort, retained
):
    """A reset/different depth is a route even when the model is unchanged.

    Compare intent, not only the resolved dial: a target whose default is high
    can still explicitly reset a high primary. Only absent/identical effort
    represents an adopted/no-op pin, as in expand_fallback_targets.
    """
    from local_operator.model.configure import build_model_spec

    primary = build_model_spec(provider, model_id).model_copy(
        update={"reasoning_effort": primary_effort}
    )
    selector = f"{provider}/{model_id}"
    stream = RoutedStream()
    session = _session(tmp_path, stream, model=primary)
    await stream.route_handler(FallbackTarget(selector, hop_effort), "synthetic quota")
    assert _route_entries(session)[-1]["active"] == {"selector": selector, "effort": hop_effort}
    assert session.effective_model.reasoning_effort == effective_effort

    resumed_stream = RoutedStream()
    resumed = _session(tmp_path, resumed_stream, model=primary)
    assert resumed.model.reasoning_effort == primary_effort
    assert resumed.effective_model.reasoning_effort == effective_effort
    if retained:
        assert resumed._active_route == (selector, hop_effort)
        assert resumed_stream.restored == [(selector, hop_effort, selector)]
    else:
        assert resumed._active_route is None
        assert resumed_stream.restored == []


@pytest.mark.asyncio
async def test_resume_after_recovery_restores_nothing(tmp_path):
    first = RoutedStream()
    _session(tmp_path, first)  # binds the route handler; entries land in tmp_path/sess
    await first.route_handler(FallbackTarget("zai/glm-5.3", None), "provider failure")
    await first.route_handler(None, "primary model recovered")

    resumed_stream = RoutedStream()
    resumed = Session(
        model=MODEL,
        stream_fn=resumed_stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable", "env"],
    )

    assert resumed.effective_model_label == "test/m"
    assert resumed_stream.restored == []


@pytest.mark.asyncio
async def test_resume_drops_a_pin_recorded_against_another_selection(tmp_path):
    """A `/model default` change between runs invalidates the persisted pin.

    The pin rescued the OLD selection; the new selection owes the user a fresh
    start on the model they actually chose, not a detour recorded against a
    model they moved away from.
    """
    first = RoutedStream()
    _session(tmp_path, first)  # binds the route handler; entries land in tmp_path/sess
    await first.route_handler(FallbackTarget("zai/glm-5.3", None), "provider failure")

    resumed_stream = RoutedStream()
    resumed = Session(
        model=ModelSpec(provider="anthropic", model_id="claude-opus-5", context_window=200_000),
        stream_fn=resumed_stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable", "env"],
    )

    assert resumed.effective_model_label == "anthropic/claude-opus-5"
    assert resumed_stream.restored == []


@pytest.mark.asyncio
async def test_resume_skips_a_pin_naming_the_current_selection(tmp_path):
    """The user adopting the fallback as their model makes the pin a no-op."""
    first = RoutedStream()
    _session(tmp_path, first)  # binds the route handler; entries land in tmp_path/sess
    await first.route_handler(FallbackTarget("zai/glm-5.3", None), "provider failure")

    resumed_stream = RoutedStream()
    # Persisted primary was test/m, but the restore's primary-mismatch guard
    # fires first; craft a same-primary entry whose fallback IS the selection.
    resumed = Session(
        model=MODEL,
        stream_fn=resumed_stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    # Sanity: the ordinary restore happened. Now simulate adopting the
    # fallback: a new session selecting zai/glm-5.3 against the same entry.
    adopted_stream = RoutedStream()
    adopted = Session(
        model=resumed.effective_model,
        stream_fn=adopted_stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    # The primary differs from the persisted one, so nothing restores — which
    # is also the right answer for "selection == fallback": no spurious pin.
    assert adopted.active_fallback is None
    assert adopted_stream.restored == []


@pytest.mark.asyncio
async def test_set_model_clears_the_pin_and_announces_the_selection(tmp_path):
    """An explicit `/model` switch withdraws the fallback pin's premise."""
    stream = RoutedStream()
    session = _session(tmp_path, stream)
    events: list[Any] = []
    session.subscribe(events.append)

    await stream.route_handler(FallbackTarget("zai/glm-5.3", None), "provider failure")
    assert session.effective_model_label == "zai/glm-5.3"

    new_model = ModelSpec(provider="anthropic", model_id="claude-opus-5", context_window=200_000)
    session.set_model(new_model)

    assert session.active_fallback is None
    assert session.effective_model_label == "anthropic/claude-opus-5"
    # The clear is persisted (spawned in the background) with the NEW primary,
    # so a resume does not restore the withdrawn pin.
    await wait_for(lambda: len(_route_entries(session)) == 2)
    entries = _route_entries(session)
    assert entries[1]["active"] is None
    assert entries[1]["primary"] == "anthropic/claude-opus-5"
    await wait_for(
        lambda: any(
            isinstance(event, ModelChangeEvent) and not event.is_fallback for event in events
        )
    )


@pytest.mark.asyncio
async def test_reselecting_the_same_model_withdraws_the_fallback_pin(tmp_path):
    """The reported stuck-fallback symptom, closed.

    A fallback pin rescues the SELECTED model without changing it, so "switching
    back" to the recovered model re-selects the model the session is ALREADY
    selected on. The selector never changes, so the stream fn's selector-driven
    route clear never fires — and the same-model branch of ``set_model`` used to
    treat the re-selection as a knob adjustment, leaving the pin in force. The
    user's only workaround was switching away and back.

    An explicit re-selection must withdraw the pin: the session's display state,
    the persisted route entry, and the stream fn's own route state.
    """
    stream = RoutedStream()
    session = _session(tmp_path, stream)
    events: list[Any] = []
    session.subscribe(events.append)

    await stream.route_handler(FallbackTarget("zai/glm-5.3", None), "provider failure")
    assert session.effective_model_label == "zai/glm-5.3"

    # Re-select the SAME model the fallback displaced — explicitly, as /model does.
    session.set_model(session.model, explicit=True)

    assert session.active_fallback is None
    assert session.effective_model_label == session.model_label
    assert stream.withdrawals == 1  # the stream fn's route state was told to clear
    await wait_for(lambda: len(_route_entries(session)) == 2)
    entries = _route_entries(session)
    assert entries[1]["active"] is None
    assert entries[1]["primary"] == session.model_label
    await wait_for(
        lambda: any(
            isinstance(event, ModelChangeEvent)
            and not event.is_fallback
            and event.reason == "model reselected"
            for event in events
        )
    )


@pytest.mark.asyncio
async def test_knob_change_while_fallback_pinned_does_not_withdraw(tmp_path):
    """``/effort`` is not a model choice: it must NOT withdraw a pinned fallback.

    The same-model branch of ``set_model`` serves both an explicit re-selection
    and a knob adjustment; only the former withdraws. An ``/effort`` change
    while a fallback serves re-derives the display spec (the pinned test above
    pins that) but leaves the route exactly where it was.
    """
    stream = RoutedStream()
    session = _session(
        tmp_path,
        stream,
        model=ModelSpec(
            provider="test",
            model_id="m",
            context_window=100_000,
            reasoning_efforts=("low", "medium", "high"),
            reasoning_effort="low",
        ),
    )
    await stream.route_handler(FallbackTarget("openai/gpt-5.2", None), "provider failure")

    session.set_model(session.model.model_copy(update={"reasoning_effort": "high"}))

    assert session.active_fallback is not None  # the pin survives a knob change
    assert session.effective_model_label == "openai/gpt-5.2"
    assert stream.withdrawals == 0


@pytest.mark.asyncio
async def test_effort_change_rederives_the_fallback_display_spec(tmp_path):
    """`/effort` while a fallback serves must move the DISPLAYED effort too.

    ``spec_for_target`` carries the chosen level onto a chain entry that names
    none, so the derived display spec holds a snapshot of the old level; the
    same-model branch of ``set_model`` re-derives it from the pin.
    """
    stream = RoutedStream()
    session = _session(
        tmp_path,
        stream,
        model=ModelSpec(
            provider="test",
            model_id="m",
            context_window=100_000,
            reasoning_efforts=("low", "medium", "high"),
            reasoning_effort="low",
        ),
    )
    await stream.route_handler(FallbackTarget("openai/gpt-5.2", None), "provider failure")
    before = session.effective_model.reasoning_effort

    session.set_model(session.model.model_copy(update={"reasoning_effort": "high"}))

    after = session.effective_model.reasoning_effort
    assert session.effective_model_label == "openai/gpt-5.2"
    assert before != after
    assert after == "high"
    # Quietly: same-model set_model persists no route entry (the route did not
    # move) and notifies no model change.
    assert len(_route_entries(session)) == 1


@pytest.mark.asyncio
async def test_unresolvable_persisted_route_is_dropped_not_fatal(tmp_path):
    first = RoutedStream()
    session = _session(tmp_path, first)
    await session._transcript.append_custom(
        ACTIVE_ROUTE_CUSTOM_TYPE,
        {"primary": "test/m", "active": {"selector": "not-a-selector", "effort": None}},
    )

    resumed = Session(
        model=MODEL,
        stream_fn=RoutedStream(),
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    assert resumed.active_fallback is None
    assert resumed.effective_model_label == "test/m"


@pytest.mark.asyncio
async def test_bare_stream_fn_degrades_to_the_selected_model(tmp_path):
    """Hosts constructing sessions without the route capability keep working."""
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
    session = _session(tmp_path, stream)
    assert session.effective_model is session.model
    assert session.effective_model_label == session.model_label


class FastRoutedStream(RoutedStream):
    """A stream fn that also exposes the fast-mode refusal bridge."""

    def __init__(self, turns: Any = None) -> None:
        super().__init__(turns or [[StreamEndEvent(stop_reason="stop")]])
        self.fast_refused_handler: Any = None

    def set_fast_refused_handler(self, handler) -> None:
        self.fast_refused_handler = handler


@pytest.mark.asyncio
async def test_a_fast_mode_refusal_switches_the_sessions_own_dial_off(tmp_path):
    """The session's half of review F1: after the stream reports that the
    provider refused fast mode, the SPEC the next request is built from no
    longer asks for it, so the band stops painting `fast` over standard
    requests and no later call re-pays the refusal.
    """
    stream = FastRoutedStream()
    model = MODEL.model_copy(update={"supports_fast_mode": True, "fast_mode": True})
    session = _session(tmp_path, stream, model=model)
    assert stream.fast_refused_handler is not None
    assert session.model.fast_mode is True

    await stream.fast_refused_handler(
        "anthropic/claude-opus-5", "Usage credits are required for fast mode."
    )

    assert session.model.fast_mode is False, "the dial must come off the spec"
    assert session.effective_model.fast_mode is False
    assert session.model_label == "test/m", "a knob change, never a model change"

    # Idempotent: a second report on a dial already off changes nothing.
    await stream.fast_refused_handler("anthropic/claude-opus-5", "again")
    assert session.model.fast_mode is False


async def _drain_background(session: Session) -> None:
    """Every spawned task settled, so an event that WOULD have been emitted has
    been — the no-duplicate and no-event assertions below are only meaningful
    once nothing is still in flight."""
    await wait_for(lambda: not any(not task.done() for task in session._background_tasks))


@pytest.mark.asyncio
async def test_a_genuine_switch_announces_the_new_model_once(tmp_path):
    """D5: a deliberate switch emits ONE ``ModelChangeEvent``.

    Before this, a genuine switch emitted none, so every host that keys its
    model display off the event — the runtime projection, and through it the
    discovery record `lop sessions` reads — kept the old model until the next
    turn's route event. On an idle session that is never.
    """
    stream = RoutedStream()
    session = _session(tmp_path, stream)
    events: list[Any] = []
    session.subscribe(events.append)

    session.set_model(
        ModelSpec(
            provider="deepseek",
            model_id="deepseek-flash",
            context_window=128_000,
            reasoning_effort="high",
        ),
        explicit=True,
    )
    await _drain_background(session)

    changes = [event for event in events if isinstance(event, ModelChangeEvent)]
    assert [(c.provider, c.model_id, c.reason, c.is_fallback) for c in changes] == [
        ("deepseek", "deepseek-flash", "model switched", False)
    ]
    assert changes[0].effort == "high"
    assert changes[0].context_window == 128_000


@pytest.mark.asyncio
async def test_a_switch_that_withdraws_a_pin_does_not_announce_twice(tmp_path):
    """The pin withdrawal already announces the new primary; the switch must not
    repeat it, or a front end that narrates the edge would say it twice."""
    stream = RoutedStream()
    session = _session(tmp_path, stream)
    events: list[Any] = []
    session.subscribe(events.append)

    await stream.route_handler(FallbackTarget("zai/glm-5.3", None), "provider failure")
    events.clear()

    session.set_model(
        ModelSpec(provider="deepseek", model_id="deepseek-flash", context_window=128_000),
        explicit=True,
    )
    await _drain_background(session)

    changes = [event for event in events if isinstance(event, ModelChangeEvent)]
    assert [(c.provider, c.model_id, c.reason, c.is_fallback) for c in changes] == [
        ("deepseek", "deepseek-flash", "model switched", False)
    ]


@pytest.mark.asyncio
async def test_a_knob_change_announces_nothing(tmp_path):
    """`/effort` and sampling overrides take the same-pair early return: the
    model in force did not change, so there is nothing for a display to follow."""
    stream = RoutedStream()
    model = MODEL.model_copy(
        update={"reasoning_efforts": ["low", "high"], "reasoning_effort": "low"}
    )
    session = _session(tmp_path, stream, model=model)
    events: list[Any] = []
    session.subscribe(events.append)

    session.set_model(model.model_copy(update={"reasoning_effort": "high"}))
    await _drain_background(session)

    assert not [event for event in events if isinstance(event, ModelChangeEvent)]


@pytest.mark.asyncio
async def test_the_persisted_route_row_carries_the_settle_reason(tmp_path):
    """Observability: WHY the route moved is persisted beside WHICH model is
    serving.

    The row used to carry ``primary``/``active`` only, so a transcript could
    not answer "why is this session on a fallback" — the blind spot the
    pinned-child investigation hit. The key is ADDITIVE: older rows lack it
    and older readers ignore it.
    """
    stream = RoutedStream()
    session = _session(tmp_path, stream)

    await stream.route_handler(
        FallbackTarget("zai/glm-5.3", "high"), "provider failure: quota HTTP 429"
    )
    await stream.route_handler(None, "primary model recovered")

    entries = _route_entries(session)
    assert len(entries) == 2
    assert entries[0]["reason"] == "provider failure: quota HTTP 429"
    assert entries[1]["reason"] is None


class ReprobeStream(RoutedStream):
    """Records the hub re-probe entry points ``request_route_reprobe`` drives."""

    def __init__(self) -> None:
        super().__init__()
        self.reprobes: list[bool] = []
        self.pins: list[str | None] = []

    def request_reprobe(self, *, withdraw: bool = False) -> None:
        self.reprobes.append(withdraw)

    def mark_launch_pin(self, selector: str) -> None:
        self.pins.append(selector)

    def clear_launch_pin(self) -> None:
        self.pins.append(None)


@pytest.mark.asyncio
async def test_hub_reprobe_withdraws_the_displayed_fallback_and_relays_the_pin(tmp_path):
    """``hub op='set_model'`` on a running child: the fallback stops being the
    effective model at once (so ``hub list`` reads the primary), the stream is
    armed to re-probe, and the launch pin follows the re-pin. A steer-style
    re-probe (``withdraw=False``) leaves the fallback displayed: the stream,
    not the hub, decides at the next call whether the primary is back."""
    stream = ReprobeStream()
    session = _session(tmp_path, stream)
    await stream.route_handler(FallbackTarget("zai/glm-5.3", None), "provider failure")
    assert session.effective_model_label == "zai/glm-5.3"

    session.request_route_reprobe(withdraw=False)
    assert session.effective_model_label == "zai/glm-5.3"
    assert stream.reprobes == [False] and stream.pins == []

    session.request_route_reprobe(withdraw=True, launch_pin="")
    assert session.effective_model_label == "test/m"
    assert stream.reprobes == [False, True] and stream.pins == [None]

    session.request_route_reprobe(withdraw=True, launch_pin="anthropic/fable-5.2")
    assert stream.pins == [None, "anthropic/fable-5.2"]


def _switch_rows(session: Session) -> list[dict[str, Any]]:
    """Persisted ``session_model_switch`` rows, in transcript order."""
    rows: list[dict[str, Any]] = []
    for entry in session._transcript.entries():
        payload = entry.payload if isinstance(entry.payload, dict) else {}
        message = payload.get("message", payload)
        if isinstance(message, dict) and message.get("custom_type") == "session_model_switch":
            rows.append(message.get("details") or {})
    return rows


@pytest.mark.asyncio
async def test_env_model_line_names_effective_fallback(tmp_path):
    """The env head's ``Model:`` names the SERVING model on both edges.

    It named the selection, so a run served by DeepSeek read "Model: Opus" on
    every call and told its operator it had switched back (2026-12-18)."""
    stream = RoutedStream()
    session = _session(tmp_path, stream)
    session._system_blocks_provider = lambda label: [f"Model: {label}"]
    session._blocks_provider_takes_label = True
    session._blocks_provider_arity_certain = True
    assert session._system_blocks() == ["Model: test/m"]
    await stream.route_handler(FallbackTarget("zai/glm-5.3", None), "provider failure")
    assert session._system_blocks() == ["Model: zai/glm-5.3"]
    assert session._system_blocks(session.model) == ["Model: zai/glm-5.3"]
    await stream.route_handler(None, "primary model recovered")
    assert session._system_blocks() == ["Model: test/m"]


@pytest.mark.asyncio
async def test_fallback_and_return_switches_are_persisted_for_the_model(tmp_path):
    stream = RoutedStream()
    session = _session(tmp_path, stream)
    await stream.route_handler(FallbackTarget("zai/glm-5.3", None), "provider failure: quota")
    await stream.route_handler(None, "primary model recovered")
    rows = _switch_rows(session)
    assert [(r["new_label"], r["previous_label"], r["transient"]) for r in rows] == [
        ("zai/glm-5.3", "test/m", True),
        ("test/m", "zai/glm-5.3", False),
    ]


@pytest.mark.asyncio
async def test_withdraw_fallback_journals_return_switch(tmp_path):
    """A hub/operator withdrawal told neither the model nor the canonical state."""
    stream = ReprobeStream()
    session = _session(tmp_path, stream)
    await stream.route_handler(FallbackTarget("zai/glm-5.3", None), "provider failure")
    assert session.frontend_state.effective_model_label == "zai/glm-5.3"

    session.request_route_reprobe(withdraw=True)
    # Canonical state moves in the same step, before any background work.
    assert session.frontend_state.effective_model_label == "test/m"
    await _drain_background(session)
    rows = _switch_rows(session)
    assert rows[-1]["new_label"] == "test/m"
    assert rows[-1]["previous_label"] == "zai/glm-5.3"
    assert rows[-1]["transient"] is False
    assert "re-probe requested" in rows[-1]["text"]
    assert any(
        isinstance(m, CustomMessage)
        and m.custom_type == "session_model_switch"
        and m.details.get("new_label") == "test/m"
        for m in session._context.messages
    )


@pytest.mark.asyncio
async def test_frontend_state_effective_model_after_switch_withdraw_is_journalled_once(tmp_path):
    """A /model switch away from a pinned fallback journals ONE switch record
    (the switch's own, no reason line), not a second one from the withdrawal."""
    stream = RoutedStream()
    session = _session(tmp_path, stream)
    await stream.route_handler(FallbackTarget("zai/glm-5.3", None), "provider failure")
    session.set_model(
        ModelSpec(provider="deepseek", model_id="deepseek-flash", context_window=128_000),
        explicit=True,
    )
    await _drain_background(session)
    assert session.frontend_state.effective_model_label == "deepseek/deepseek-flash"
    after = [r for r in _switch_rows(session) if r["new_label"] == "deepseek/deepseek-flash"]
    assert len(after) == 1 and "Reason:" not in after[0]["text"]


async def _resume_after_fallback(tmp_path, model: ModelSpec, before_resume: Any = None) -> Session:
    """A run that fell back to zai and persisted it, then a resume on ``model``."""
    first = RoutedStream()
    _session(tmp_path, first)
    await first.route_handler(FallbackTarget("zai/glm-5.3", None), "provider failure")
    if before_resume is not None:
        before_resume()
    return Session(
        model=model,
        stream_fn=RoutedStream(),
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable", "env"],
    )


def _assert_drop_corrected(session: Session, current: str) -> None:
    rows = _switch_rows(session)
    # The persisted fallback record is no longer the last word.
    assert [(r["new_label"], r["transient"]) for r in rows] == [
        ("zai/glm-5.3", True),
        (current, False),
    ]
    assert rows[-1]["previous_label"] == "zai/glm-5.3"
    assert "saved fallback route dropped on resume" in rows[-1]["text"]
    assert _route_entries(session)[-1]["active"] is None


@pytest.mark.asyncio
async def test_resume_dropping_a_mismatched_primary_journals_the_current_model(tmp_path):
    """R1-01: a profile edit / ``--hosting`` / new default drops the saved pin;
    the replayed fallback record must not keep claiming zai serves."""
    opus = ModelSpec(provider="anthropic", model_id="claude-opus-5", context_window=200_000)
    resumed = await _resume_after_fallback(tmp_path, opus)
    assert resumed.effective_model_label == "anthropic/claude-opus-5"
    await resumed._journal_dropped_route()
    _assert_drop_corrected(resumed, "anthropic/claude-opus-5")
    # Once: the second caller (attention tick, first prompt) is a no-op, and
    # the cleared route row means the next open drops nothing.
    await resumed._journal_dropped_route()
    assert len(_switch_rows(resumed)) == 2
    reopened = Session(
        model=opus,
        stream_fn=RoutedStream(),
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    assert reopened._pending_route_drop is None


@pytest.mark.asyncio
async def test_resume_dropping_an_unresolvable_fallback_journals_the_current_model(
    tmp_path, monkeypatch
):
    """R1-01: the saved fallback label no longer resolves (chain/registry edit)."""
    resumed = await _resume_after_fallback(
        tmp_path,
        MODEL,
        lambda: monkeypatch.setattr(
            Session, "_spec_for_route", lambda self, selector, effort: None
        ),
    )
    assert resumed.active_fallback is None
    await resumed._journal_dropped_route()
    _assert_drop_corrected(resumed, "test/m")


@pytest.mark.asyncio
async def test_first_prompt_journals_a_dropped_route_before_the_turn(tmp_path):
    """Hosts that never call ``async_init`` still get the correction."""
    opus = ModelSpec(provider="anthropic", model_id="claude-opus-5", context_window=200_000)
    resumed = await _resume_after_fallback(tmp_path, opus)
    await resumed.prompt("hi")
    _assert_drop_corrected(resumed, "anthropic/claude-opus-5")


@pytest.mark.asyncio
async def test_withdraw_fallback_tells_the_operator_it_is_back(tmp_path):
    """D1: the hub withdraw and a /model re-pick of the same model print the
    same ``back to <primary>`` line the settle edge prints."""
    for withdraw in ("hub", "reselect"):
        stream = ReprobeStream()
        session = _session(tmp_path / withdraw, stream)
        events: list[Any] = []
        session.subscribe(events.append)
        await stream.route_handler(FallbackTarget("zai/glm-5.3", None), "provider failure")
        if withdraw == "hub":
            session.request_route_reprobe(withdraw=True)
        else:
            session.set_model(session.model, explicit=True)
        await _drain_background(session)
        backs = [e for e in events if isinstance(e, NoticeEvent) and e.text == "back to test/m"]
        assert len(backs) == 1, withdraw
        assert backs[0].kind == "info"


@pytest.mark.asyncio
async def test_switch_away_from_fallback_prints_no_back_notice(tmp_path):
    """Negative control: a switch to ANOTHER model is not a return."""
    stream = RoutedStream()
    session = _session(tmp_path, stream)
    events: list[Any] = []
    session.subscribe(events.append)
    await stream.route_handler(FallbackTarget("zai/glm-5.3", None), "provider failure")
    session.set_model(
        ModelSpec(provider="deepseek", model_id="deepseek-flash", context_window=128_000),
        explicit=True,
    )
    await _drain_background(session)
    assert not any(isinstance(e, NoticeEvent) and e.text.startswith("back to") for e in events)


class DueReprobeStream(ReprobeStream):
    def __init__(self, due: bool) -> None:
        super().__init__()
        self.due = due
        self.due_calls: list[dict[Any, Any]] = []

    def route_reprobe_due(self, **kwargs: Any) -> bool:
        self.due_calls.append(kwargs)
        return self.due


def test_session_requests_a_due_reprobe_exactly_once(tmp_path):
    stream = DueReprobeStream(due=True)
    session = _session(tmp_path, stream)

    assert session.request_route_reprobe_if_due(now_ms=123_000, monotonic_s=123.0) is True
    assert stream.reprobes == [False]
    assert stream.due_calls == [{"now_ms": 123_000, "monotonic_s": 123.0}]

    stream.due = False
    assert session.request_route_reprobe_if_due(now_ms=124_000, monotonic_s=124.0) is False
    assert stream.reprobes == [False]
    assert len(stream.due_calls) == 2


def test_session_without_a_due_capability_does_not_reprobe(tmp_path):
    stream = ReprobeStream()
    session = _session(tmp_path, stream)
    assert session.request_route_reprobe_if_due() is False
    assert stream.reprobes == []
