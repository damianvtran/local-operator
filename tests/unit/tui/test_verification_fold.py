"""The completion gate's verification segment, folded: one verify bar per turn.

After the agent's final answer the host's completion gate appends its own user
prompt and the run goes on — more tool calls, more narration, and a CLOSING
SUMMARY that settles with no tool call. Before this, the transcript painted all
of it at full contrast and the closing paragraph read as a SECOND final answer.

These cases pin the rendering half: the verify bar (closed by default, in every
state), what it covers, the ink its prose wears, the answer rule, and the live
and replay derivations agreeing on the same rows.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.tui.app import OperatorApp
from local_operator.tui.events import (
    AssistantDelta,
    AssistantMessageEnd,
    AssistantMessageStart,
    UserMessageStart,
)
from local_operator.tui.widgets.assistant import RAIL, AssistantBlock
from local_operator.tui.widgets.tool_card import ToolCard
from local_operator.tui.widgets.transcript import (
    FoldBarBlock,
    TranscriptView,
    UserBlock,
    WorkingBlock,
)

from .test_app_pilot import FakeSession, _factory

ANSWER = "The timeout is 30 seconds."
GATE_NARRATION = "Let me re-read the config before I claim that."
GATE_SUMMARY = "Re-read the config: the timeout is 30 seconds, confirmed."


def _bars(view: TranscriptView) -> list[FoldBarBlock]:
    return [child for child in view.children if isinstance(child, FoldBarBlock)]


def _verify_bars(view: TranscriptView) -> list[FoldBarBlock]:
    return [bar for bar in _bars(view) if bar.kind == "verify"]


def _bar_shape(bar: FoldBarBlock) -> tuple[str, bool, str]:
    """A bar's kind, state and WORDS — the clock column excluded.

    The clock is the one thing two live/replay derivations cannot agree on to
    the millisecond (a live row is stamped at the moment it settled; a replay
    reads the transcript's own stamp), and it has its own tests.
    """
    return (
        bar.kind,
        bar.expanded,
        bar._row_name() + "|" + "".join(clause.text for clause in bar._clauses(80)),
    )


def _painted(block: AssistantBlock) -> list[str]:
    from textual.content import Content

    visual = block._render()
    assert isinstance(visual, Content)
    return visual.plain.split("\n")


def _message(row_id: str, role: str, text: str, **extra: Any) -> SimpleNamespace:
    fields: dict[str, Any] = {
        "role": role,
        "id": row_id,
        "text": text,
        "tool_calls": None,
        "content": [],
        "custom_type": None,
        "provider_payload": None,
        "stop_reason": "stop",
    }
    fields.update(extra)
    return SimpleNamespace(**fields)


def _gate_history() -> list[Any]:
    """One settled turn whose answer the completion gate re-verified."""
    return [
        _message("u-1", "user", "how long is the timeout?"),
        _message("a-1", "assistant", ANSWER),
        _message(
            "g-1",
            "user",
            "=== FINAL EVIDENCE-GROUNDED VERIFICATION (HOST-COMPUTED GROUND TRUTH) ===",
            provider_payload={
                "harness_injected": True,
                "harness_injection_kind": "completion_gate",
            },
        ),
        # Narration and its tool call are ONE model message, the way a real
        # transcript carries them: that is what classifies it as narration.
        _message(
            "a-2",
            "assistant",
            GATE_NARRATION,
            tool_calls=[SimpleNamespace(id="call-v1", name="read", arguments={"path": "x"})],
            stop_reason="toolUse",
        ),
        _message(
            "t-1",
            "tool",
            "timeout: 30",
            tool_call_id="call-v1",
            is_error=False,
            # The persisted clock the replay restores onto the card.
            provider_payload={"duration_s": 1.0},
        ),
        _message("a-4", "assistant", GATE_SUMMARY),
    ]


async def _boot(pilot, app: OperatorApp) -> None:
    for _ in range(40):
        await pilot.pause()
        if app._session is not None:
            return


async def _settle(pilot, turns: int = 6) -> None:
    for _ in range(turns):
        await pilot.pause()


async def _replay(pilot, app: OperatorApp, history: list[Any]) -> TranscriptView:
    view = app.query_one(TranscriptView)
    app._project_settled_rows(history)
    await _settle(pilot)
    return view


@pytest.mark.asyncio
async def test_a_replayed_gate_segment_folds_under_one_verify_bar() -> None:
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        view = await _replay(pilot, app, _gate_history())

        (bar,) = _verify_bars(view)
        assert bar.fold_depth == 1, "a top-level sibling of the turn bar, never nested"
        assert bar.expanded is False, "the verify bar starts closed in every state"
        assert bar.key == "tf:verify:g-1"

        text = bar._build_row(120).plain
        assert "verified" in text
        assert "1 action" in text and "read" in text

        rows = view.blocks()
        answer = next(b for b in rows if isinstance(b, AssistantBlock) and b.text() == ANSWER)
        closing = next(
            b for b in rows if isinstance(b, AssistantBlock) and b.text() == GATE_SUMMARY
        )
        card = next(b for b in rows if isinstance(b, ToolCard))
        assert answer.display, "the turn's answer stays on screen"
        assert not card.display, "the gate's call is hidden under its bar"
        assert not closing.display, "the gate's closing summary is hidden under its bar"
        assert not any(
            isinstance(b, UserBlock) and "FINAL EVIDENCE-GROUNDED" in b.text() for b in rows
        ), "the injected prompt is never a row"

        # The gate's prose wears trace ink with no rail — it is not an answer.
        assert all(not row.startswith(RAIL) for row in _painted(closing))
        assert closing._fold_muted is True
        assert answer._fold_muted is False


@pytest.mark.asyncio
async def test_opening_the_verify_bar_reveals_the_segment_without_nested_bars() -> None:
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        view = await _replay(pilot, app, _gate_history())

        (bar,) = _verify_bars(view)
        bar.activate()
        await _settle(pilot)

        (still,) = [b for b in _bars(view) if b.kind == "verify"]
        assert still is bar and still.expanded
        rows = view.blocks()
        closing = [b for b in rows if isinstance(b, AssistantBlock)][-1]
        card = next(b for b in rows if isinstance(b, ToolCard))
        assert closing.display and card.display
        assert [b.kind for b in _bars(view)] == ["verify"], "no run/sub bars inside a segment"


@pytest.mark.asyncio
async def test_a_steered_gate_segment_reads_stopped_by_you() -> None:
    history = _gate_history()[:4]  # through the gate's call, then the operator steers
    history.append(_message("u-2", "user", "never mind, do something else"))
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        view = await _replay(pilot, app, history)

        (bar,) = _verify_bars(view)
        text = bar._build_row(120).plain
        assert "stopped" in text
        assert "by you" in text, "the operator's own row closed it"
        assert bar.expanded is False


@pytest.mark.asyncio
async def test_the_verify_bar_appears_the_moment_the_gate_prompt_lands_live() -> None:
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        view = app.query_one(TranscriptView)
        view.append_block(UserBlock("how long is the timeout?"))
        # A turn in flight pins its working line (that is what makes it LIVE).
        view.pin_tail(WorkingBlock("thinking", "thinking", clock=False))
        app.post_message(AssistantMessageStart())
        await pilot.pause()
        app.post_message(AssistantDelta(ANSWER))
        await pilot.pause()
        app.post_message(AssistantMessageEnd(ANSWER, stop_reason="stop", has_tool_calls=False))
        await _settle(pilot)
        assert not _verify_bars(view), "no gate marker yet, no verify bar"

        app.post_message(
            UserMessageStart(
                "=== FINAL EVIDENCE-GROUNDED VERIFICATION (HOST-COMPUTED GROUND TRUTH) ===",
                0,
                "g-live",
                injected=True,
                completion_gate=True,
            )
        )
        await _settle(pilot)
        (bar,) = _verify_bars(view)
        assert bar.key == "tf:verify:g-live"
        assert bar.expanded is False, "the live verify bar is closed too"
        text = bar._build_row(120).plain
        assert "verify" in text
        assert "0 actions" not in text, "a gate with no call yet states no count"


@pytest.mark.asyncio
async def test_live_and_replay_derive_the_same_verify_bar() -> None:
    """The live events and the settled history reach ONE outline."""
    app_live = OperatorApp(lambda: _factory(FakeSession()))
    async with app_live.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app_live)
        view = app_live.query_one(TranscriptView)
        view.append_block(UserBlock("how long is the timeout?"))
        await _settle(pilot)
        for text, stop, calls in ((ANSWER, "stop", False),):
            app_live.post_message(AssistantMessageStart())
            await pilot.pause()
            app_live.post_message(AssistantDelta(text))
            await pilot.pause()
            app_live.post_message(AssistantMessageEnd(text, stop_reason=stop, has_tool_calls=calls))
            await _settle(pilot)
        app_live.post_message(
            UserMessageStart(
                "=== FINAL EVIDENCE-GROUNDED VERIFICATION (HOST-COMPUTED GROUND TRUTH) ===",
                0,
                "g-1",
                injected=True,
                completion_gate=True,
            )
        )
        await _settle(pilot)
        app_live.post_message(AssistantMessageStart())
        await pilot.pause()
        app_live.post_message(AssistantDelta(GATE_NARRATION))
        await pilot.pause()
        app_live.post_message(
            AssistantMessageEnd(GATE_NARRATION, stop_reason="toolUse", has_tool_calls=True)
        )
        card = ToolCard("call-v1", "read", {"path": "x"})
        view.append_block(card)
        card.restore(state="success", result_text="timeout: 30", duration_s=1.0)
        await _settle(pilot)
        app_live.post_message(AssistantMessageStart())
        await pilot.pause()
        app_live.post_message(AssistantDelta(GATE_SUMMARY))
        await pilot.pause()
        app_live.post_message(
            AssistantMessageEnd(GATE_SUMMARY, stop_reason="stop", has_tool_calls=False)
        )
        await _settle(pilot)
        live_bars = [_bar_shape(b) for b in _bars(view)]
        live_hidden = [
            b.display for b in view.blocks() if isinstance(b, (AssistantBlock, ToolCard))
        ]
        live_muted = [b._fold_muted for b in view.blocks() if isinstance(b, AssistantBlock)]

    app_replay = OperatorApp(lambda: _factory(FakeSession()))
    async with app_replay.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app_replay)
        view = await _replay(pilot, app_replay, _gate_history())
        replay_bars = [_bar_shape(b) for b in _bars(view)]
        replay_hidden = [
            b.display for b in view.blocks() if isinstance(b, (AssistantBlock, ToolCard))
        ]
        replay_muted = [b._fold_muted for b in view.blocks() if isinstance(b, AssistantBlock)]

    assert [kind for kind, _, _ in live_bars] == ["verify"]
    assert live_bars == replay_bars
    assert live_hidden == replay_hidden
    assert live_muted == replay_muted == [False, True, True]


@pytest.fixture()
def narration_hidden(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """``display.narration`` OFF through the real config file and reader."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    from local_operator import settings_io
    from local_operator.config import ConfigManager
    from local_operator.tui import settings as tui_settings

    tui_settings.settings_reload()
    settings_io.write_setting(
        ConfigManager(tmp_path), settings_io.BY_KEY["display.narration"], False
    )
    yield tmp_path
    tui_settings.settings_reload()


@pytest.mark.asyncio
async def test_the_narration_toggle_never_hides_the_closing_summary(narration_hidden) -> None:
    """The closing summary is not mid-turn narration: with the toggle OFF the
    gate's narration goes, but the paragraph that says what the check found is
    still in the transcript (under its bar) — hiding it would erase the outcome."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        view = await _replay(pilot, app, _gate_history())

        blocks = view.blocks()
        texts = [b.text() for b in blocks if isinstance(b, AssistantBlock)]
        assert GATE_SUMMARY in texts, "the closing summary survives the narration toggle"
        assert GATE_NARRATION not in texts, "the mid-turn narration is still narration"

        (bar,) = _verify_bars(view)
        assert bar.expanded is False
        bar.activate()
        await _settle(pilot)
        closing = next(
            b for b in blocks if isinstance(b, AssistantBlock) and b.text() == GATE_SUMMARY
        )
        assert closing.display, "opening the bar reveals the closing summary"


@pytest.mark.asyncio
async def test_a_live_verify_bar_counts_the_span_in_the_accent_ink() -> None:
    """The live clock is the accent reading `◐ 12s`: the span since the gate
    prompt landed, ticking off the start stamp alone — no running call needed,
    and a gate that made no call still has its clock."""
    import time as _time

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        view = app.query_one(TranscriptView)
        view.append_block(UserBlock("how long is the timeout?"))
        view.pin_tail(WorkingBlock("thinking", "thinking", clock=False))
        app.post_message(AssistantMessageStart())
        await pilot.pause()
        app.post_message(AssistantDelta(ANSWER))
        await pilot.pause()
        app.post_message(AssistantMessageEnd(ANSWER, stop_reason="stop", has_tool_calls=False))
        await _settle(pilot)
        # The gate prompt landed twelve seconds ago (the view call the live
        # announcer makes, with the same stamp).
        view.note_verification_marker("g-live", started_at=_time.time() - 12.0)
        await _settle(pilot)

        (bar,) = _verify_bars(view)
        text = bar._build_row(120).plain
        assert "verify" in text
        assert "◐" in text and "12s" in text, text
        assert bar.expanded is False


@pytest.mark.asyncio
async def test_the_verify_bar_stands_in_both_display_modes() -> None:
    """By response has no turn bar at all; the verify bar is not a turn bar —
    it is the host's check, and it stands in both layouts, closed."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        view = await _replay(pilot, app, _gate_history())
        assert [b.kind for b in _bars(view)] == ["verify"]

        view.set_display_mode("by-response")
        await _settle(pilot)
        bars = _bars(view)
        assert [b.kind for b in bars] == ["verify"], bars
        assert bars[0].expanded is False
        assert bars[0]._build_row(120).plain.strip().startswith("▸ verified")


class _TimedSession(FakeSession):
    """A session that answers the transcript's own ``{entry id: ts}`` join."""

    def __init__(self, times: dict[str, float]) -> None:
        super().__init__()
        self._entry_times = times

    def history_entry_times(self) -> dict[str, float]:
        return dict(self._entry_times)


def _times(**pairs: float) -> dict[str, float]:
    """Message id -> persisted row time; hyphens spelled as underscores."""
    return {key.replace("_", "-"): value for key, value in pairs.items()}


@pytest.mark.asyncio
async def test_the_replayed_verify_clock_is_the_span_the_transcript_recorded() -> None:
    """14.5 s from the gate row to the closing summary — not the 1.0 s of calls."""
    session = _TimedSession(_times(g_1=1000.0, a_4=1014.5, a_1=990.0))
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        view = await _replay(pilot, app, _gate_history())

        (bar,) = _verify_bars(view)
        text = bar._build_row(120).plain
        assert "verified" in text
        assert "14s" in text, text
        assert "1.0s" not in text, "the clock is the span, not the summed call time"


@pytest.mark.asyncio
async def test_a_zero_call_gate_still_shows_its_clock() -> None:
    """No call ran, so there is no call time — the span still times the check."""
    history = [
        _message("u-1", "user", "what does section 4 say?"),
        _message("a-1", "assistant", ANSWER),
        _message(
            "g-1",
            "user",
            "=== FINAL EVIDENCE-GROUNDED VERIFICATION (HOST-COMPUTED GROUND TRUTH) ===",
            provider_payload={
                "harness_injected": True,
                "harness_injection_kind": "completion_gate",
            },
        ),
        _message("a-4", "assistant", GATE_SUMMARY),
    ]
    session = _TimedSession(_times(g_1=2000.0, a_4=2004.0))
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        view = await _replay(pilot, app, history)

        (bar,) = _verify_bars(view)
        text = bar._build_row(120).plain
        assert "verified" in text
        assert "actions" not in text, "a gate that ran nothing states no count"
        assert "4.0s" in text, text


@pytest.mark.asyncio
async def test_a_real_gate_follow_up_announces_itself_into_the_live_app() -> None:
    """PRODUCER-LEVEL: the loop's own follow-up drain opens the live segment.

    No hand-posted ``UserMessageStart``: a real ``AgentLoop`` runs two calls,
    ``get_follow_up_messages`` hands back a gate-stamped ``Message.user`` at the
    yield boundary, and the loop's events go through the real
    ``EventController`` into a real ``OperatorApp``. The app must have noted the
    marker and mounted the verify bar from that alone.
    """
    from local_operator.harness.loop import AgentLoop, LoopConfig, LoopContext
    from local_operator.harness.types import Message as HarnessMessage
    from local_operator.harness.types import ModelSpec, StreamEndEvent, StreamTextDelta
    from local_operator.tui.events import EventController

    gate = HarnessMessage.user(
        "=== FINAL EVIDENCE-GROUNDED VERIFICATION (HOST-COMPUTED GROUND TRUTH) ===",
        provider_payload={
            "harness_injected": True,
            "harness_injection_kind": "completion_gate",
        },
    )
    queue: list[list[Any]] = [[gate]]

    async def get_follow_ups() -> list[Any]:
        return queue.pop(0) if queue else []

    turns = [
        [StreamTextDelta(delta=ANSWER), StreamEndEvent(stop_reason="stop")],
        [StreamTextDelta(delta=GATE_SUMMARY), StreamEndEvent(stop_reason="stop")],
    ]
    seen: list[Any] = []

    def stream_fn(request: Any, signal: Any) -> Any:
        turn = turns[len(seen)]
        seen.append(turn)

        async def gen():
            for event in turn:
                yield event

        return gen()

    config = LoopConfig(
        model=ModelSpec(provider="test", model_id="m"),
        convert_to_llm=lambda messages: [m for m in messages if isinstance(m, HarnessMessage)],
        stream_fn=stream_fn,
        get_follow_up_messages=get_follow_ups,
    )
    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        controller = EventController(session, app)
        app._controller = controller
        context = LoopContext(tools=[])
        async for event in AgentLoop().run(
            [HarnessMessage.user("how long is the timeout?")], context, config, None
        ):
            controller._on_event(event)
            await pilot.pause()
        await _settle(pilot, 10)

        view = app.query_one(TranscriptView)
        (bar,) = _verify_bars(view)
        assert bar.key == f"tf:verify:{gate.id}", "the loop's own row named the segment"
        assert bar.expanded is False
        assert "verified" in bar._build_row(120).plain
        rows = view.blocks()
        closing = next(
            b for b in rows if isinstance(b, AssistantBlock) and b.text() == GATE_SUMMARY
        )
        assert closing.display is False, "the gate's closing paragraph is covered"
        assert closing._fold_trace is True, "and painted as trace, not as an answer"
        assert app._status is not None and app._status._verifying is False
