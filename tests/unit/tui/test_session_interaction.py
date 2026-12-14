"""The terminal may leave a source without stealing or cancelling its work."""

from __future__ import annotations

import asyncio
import os
from unittest.mock import patch

import pytest

from local_operator.tui.app import OperatorApp
from local_operator.tui.events import CompactionEnded, TurnAbandoned
from tests.e2e.harness import wait_for_adoption
from tests.unit.tui.test_app_pilot import FakeSession, _factory


@pytest.fixture(autouse=True)
def isolate_sources(tmp_path, monkeypatch):
    for key in tuple(os.environ):
        if key.startswith("CMUX_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_NOTIFICATIONS", "1")
    monkeypatch.setenv("LOCAL_OPERATOR_NO_TERMINAL_TITLE", "1")
    monkeypatch.setattr(OperatorApp, "_check_for_update", lambda self: None)


class HeldSession(FakeSession):
    @property
    def goal(self) -> str:
        return "finish the source work"

    def __init__(self, *, fail=False):
        super().__init__()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.fail = fail
        self.recorded_shell = []

    async def prompt(self, text, images=None):
        self.prompts.append(text)
        self.entered.set()
        await self.release.wait()
        if self.fail:
            raise ConnectionError("owner socket unreachable")

    async def record_shell(self, command, result):
        self.recorded_shell.append((command, result))


@pytest.mark.asyncio
async def test_loop_continues_source_and_other_context_stop_does_not_cancel_it():
    first = HeldSession()
    second = FakeSession()
    app = OperatorApp(lambda: _factory(first))
    async with app.run_test(size=(100, 30)) as pilot:
        await wait_for_adoption(app, pilot)
        await pilot.pause()
        source = app._interaction
        task = asyncio.create_task(app._loop_worker(3, source))
        await asyncio.wait_for(first.entered.wait(), 10)
        app._adopt_session(second, replay_history=False)
        app._cmd_loop("stop", lambda body, kind="info": None)
        assert not source.loop.cancelled
        first.release.set()
        await asyncio.wait_for(task, 10)
        assert len(first.prompts) == 3
        assert not second.prompts
        assert not source.loop.running
        assert source.active_workers == 0


@pytest.mark.asyncio
async def test_owner_tools_reserve_one_loop_then_stop_from_inside_its_iteration(tmp_path):
    """Real session and tool, scripted provider: a stop must not join its own turn."""
    from local_operator.harness.types import (
        Message,
        StreamEndEvent,
        StreamEvent,
        StreamTextDelta,
        StreamToolCallDelta,
    )
    from local_operator.session.goal_loop import LOOP_PROMPT
    from tests.unit.session.test_session import ScriptedStream, make_session
    from tests.unit.tui.test_app_pilot import _await_pilot_condition
    from tests.unit.tui.test_goal_panel import _open_card

    def call(key: str, args: str) -> list[StreamEvent]:
        return [
            StreamToolCallDelta(index=0, id=key, name="sessions", argument_delta=args),
            StreamEndEvent(stop_reason="toolUse"),
        ]

    def reply(text: str) -> list[StreamEvent]:
        return [StreamTextDelta(delta=text), StreamEndEvent(stop_reason="stop")]

    stream = ScriptedStream(
        [
            call("set", '{"op":"goal","prompt":"Verify staging"}'),
            call("start", '{"op":"loop","iterations":3}'),
            reply("Loop queued."),
            call("stop", '{"op":"loop","stop":true}'),
            reply("Staging is down; stopping here."),
        ]
    )
    session = make_session(tmp_path, stream)
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        panel = await _open_card(pilot, app, session)
        await session.prompt("Set a goal to verify staging; loop three times, stop if down.")
        assert panel.record[0] == session.goal == "Verify staging"
        assert app._loop_goal_identity(session) == (session.goal_token, "active")
        assert app._loop_goal_serial(session) == session.goal_turn_serial
        assert session.frontend_state.loop == {
            "status": "running",
            "completed": 0,
            "iterations": 3,
            "goal": "",
        }
        # The harness-authored iteration cannot borrow the typed turn's Auto
        # grant. Approve this synthetic stop through the real card, not a stub.
        await _await_pilot_condition(
            pilot, lambda: app._approval is not None and app.focused is app._approval
        )
        await pilot.press("y")
        await _await_pilot_condition(pilot, lambda: not app._loop_running)
        await pilot.pause()  # drain the queued end; no standing judge may take it
        assert not app._loop_running and not app._interaction.goal.judge_in_flight
        assert session.frontend_state.loop == {
            "status": "cancelled",
            "completed": 1,
            "iterations": 3,
            "goal": "",
        }
        user_rows = [
            m.text for m in session.history() if isinstance(m, Message) and m.role == "user"
        ]
        assert user_rows[1:] == [LOOP_PROMPT]
        assert len(stream.requests) == 5
        assert getattr(session.history()[-1], "text", "") == "Staging is down; stopping here."
    await session.dispose()


@pytest.mark.asyncio
async def test_tui_stop_holds_verdict_through_reserving_turn_end(tmp_path):
    from collections.abc import AsyncIterator

    from local_operator.harness.types import StreamEvent
    from tests.e2e.harness import ScriptedStream, text_turn
    from tests.unit.session.test_session import make_session
    from tests.unit.tui.test_app_pilot import _await_pilot_condition

    entered, release = asyncio.Event(), asyncio.Event()
    tape = ScriptedStream([text_turn("Reserved.")])

    async def provider(request, signal=None) -> AsyncIterator[StreamEvent]:
        events = tape(request, signal)
        context = session._context.tool_context
        assert context is not None and context.session_control is not None
        await context.session_control("goal", "set", prompt="Verify staging")
        await context.session_control("loop", "start", iterations=2)
        entered.set()
        await release.wait()
        async for event in events:
            yield event

    session = make_session(tmp_path, provider)
    session.disable_goal_recovery()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await wait_for_adoption(app, pilot)
        job = asyncio.create_task(session.prompt("Set a goal and loop twice."))
        try:
            await _await_pilot_condition(pilot, entered.is_set)
            await app.run_slash_authoritative("loop", "--stop")
            assert session.is_streaming
        finally:
            release.set()
            await job
        await _await_pilot_condition(pilot, lambda: not app._loop_running)
        await pilot.pause()  # drain the posted TurnEnded after the worker exits
        assert not app._interaction.goal.judge_in_flight
        assert session.goal_status == "active" and len(tape.requests) == 1
        loop = session.frontend_state.loop
        assert loop and loop["status"] == "cancelled" and loop["completed"] == 0
    await session.dispose()


@pytest.mark.asyncio
async def test_loop_gate_is_bound_to_the_source_not_sidebar_selection():
    from local_operator.session.goal_loop import LOOP_GOAL_PROMPT
    from tests.unit.tui.test_app_pilot import (
        GoalSession,
        _await_pilot_condition,
        _settle_loop,
    )

    class Owner(GoalSession):
        def set_session_control(self, **callbacks):
            self.controls = callbacks

    first = Owner()
    first.judge_verdicts = ["VERDICT: ACHIEVED\ndone"]
    second = Owner()
    app = OperatorApp(lambda: _factory(first))
    async with app.run_test(size=(100, 30)) as pilot:
        await wait_for_adoption(app, pilot)
        callbacks = first.controls
        control = callbacks["loop"]
        source = app._interaction
        release = asyncio.Event()
        state = control("start", "123", None, release.wait)
        assert state["goal"] == "123" and state["iterations"] is None
        assert app._loop_running and not first.prompts
        with pytest.raises(ValueError, match="already running"):
            control("start", "again", None, release.wait)
        app._adopt_session(second, replay_history=False)
        assert callbacks["available"]()
        await pilot.pause()
        assert not first.prompts
        release.set()
        app._adopt_session(first, replay_history=False)
        assert first.controls is callbacks
        await _settle_loop(pilot, app)
        assert first.prompts == [LOOP_GOAL_PROMPT.format(goal="123")]
        assert not second.prompts
        assert control("status", None, None, release.wait)["status"] == "achieved"
        assert not source.active_workers

        # Operator stop takes precedence even if a successful turn-end is queued.
        release.clear()
        control("start", "do not run", None, release.wait)
        revision = callbacks["loop_revision"]()
        await app.run_slash_authoritative("loop", "--stop")
        assert callbacks["loop_revision"]() != revision
        release.set()
        await _settle_loop(pilot, app)
        assert control("status", None, None, release.wait)["status"] == "cancelled"
        assert len(first.prompts) == 1

        async def interrupted():
            return False

        control("start", "interrupted", None, interrupted)
        await _settle_loop(pilot, app)
        assert control("status", None, None, release.wait)["status"] == "cancelled"
        assert not source.loop.running and len(first.prompts) == 1

        # Replacing even the same goal mid-iteration invalidates the remaining
        # count. It must not be spent on work the operator just changed.
        first.arm_goal("ship")
        first.prompt_gate = asyncio.Event()
        control("start", None, 3, release.wait)
        await _await_pilot_condition(pilot, lambda: len(first.injected_prompts) == 2)
        first.arm_goal("ship")
        first.prompt_gate.set()
        await _settle_loop(pilot, app)
        assert control("status", None, None, release.wait)["status"] == "cancelled"
        assert len(first.prompts) == 2
        source.retired = True
        assert not callbacks["available"]()


@pytest.mark.asyncio
async def test_attached_loop_routes_even_with_legacy_or_empty_capabilities():
    from local_operator.session.frontend_state import (
        CommandScope,
        FrontendSessionState,
        SlashCapability,
    )

    routed = []

    class Viewer(FakeSession):
        frontend_state: FrontendSessionState
        runtime_locality = "this-machine"

        @property
        def set_session_control(self):
            pytest.fail("a viewer must not even be probed for a writer hook")

        async def route_shared_slash(self, command, args, images=()):
            routed.append((command, args))
            return {"kind": "noop"}

    viewer = Viewer()
    # The fake has the entire owner's record surface. Its presence cannot
    # authorize a loop to use that record instead of routing to the writer.
    viewer.arm_goal("not the owner's record")
    viewer.frontend_state = FrontendSessionState(
        session_id=viewer.session_id,
        epoch="owner",
        slash_capabilities=[
            SlashCapability(command="loop", scope=CommandScope.FRONTEND_LOCAL, operation="slash")
        ],
    )
    app = OperatorApp(lambda: _factory(viewer))
    async with app.run_test(size=(100, 30)) as pilot:
        await wait_for_adoption(app, pilot)
        assert app._loop_goal_identity(viewer) == ("", "")
        assert app._loop_goal_serial(viewer) is None
        app._run_slash_command("/loop inspect staging")
        await pilot.pause()
        viewer.frontend_state = viewer.frontend_state.model_copy(update={"slash_capabilities": []})
        app._run_slash_command("/loop --stop")
        await pilot.pause()
        assert routed == [("loop", "inspect staging"), ("loop", "--stop")]
        assert not app._loop_running and not viewer.prompts


@pytest.mark.asyncio
@pytest.mark.parametrize("standing", ["", "Keep my existing objective"])
async def test_attached_temporary_loop_runs_once_on_tui_owner(standing):
    from local_operator.mobile.tui_handle import TuiSessionHandle
    from local_operator.session.frontend_state import (
        FrontendSessionState,
        _slash_capabilities,
    )
    from tests.unit.tui.test_app_pilot import GoalSession, _await_pilot_condition
    from tests.unit.tui.test_cold_slash_binds import _paste_and_enter

    owner = GoalSession()
    if standing:
        owner.arm_goal(standing)
    host = OperatorApp(lambda: _factory(owner))
    async with host.run_test(size=(80, 24)) as hp:
        await wait_for_adoption(host, hp)
        handle = TuiSessionHandle(host)
        routed = []

        class Viewer(GoalSession):
            frontend_state: FrontendSessionState
            runtime_locality = "this-machine"
            owns_runtime = False

            async def route_shared_slash(self, command, args, images=()):
                result = await handle.run_slash_authoritative(command, args, list(images))
                routed.append((command, args, result))
                return result

        viewer = Viewer()
        viewer.frontend_state = FrontendSessionState(
            session_id=viewer.session_id, epoch="owner", slash_capabilities=_slash_capabilities()
        )
        view = OperatorApp(lambda: _factory(viewer))
        async with view.run_test(size=(80, 24)) as vp:
            await wait_for_adoption(view, vp)
            await _paste_and_enter(view, vp, "/loop verify staging")
            await _await_pilot_condition(vp, lambda: bool(routed))
            assert len(routed) == 1 and routed[0][:2] == ("loop", "verify staging")
            assert "looping toward: verify staging" in routed[0][2]["text"], routed
            await _await_pilot_condition(hp, lambda: not host._loop_running)
            assert len(owner.prompts) == owner.judge_calls == 1
            assert "verify staging" in owner.prompts[0]
            assert owner.goal == standing and not view._loop_running and not viewer.prompts
            for typo in ("--stopx", "3e", "0"):
                refusal = await handle.run_slash_authoritative("loop", typo, [])
                assert refusal["style"] == "warning" and not host._loop_running
            assert len(owner.prompts) == 1


@pytest.mark.asyncio
async def test_failed_source_prompt_records_the_failure_on_its_own_source():
    """A failure under a parked source lands on THAT source, never the one in front.

    The boundary-rule shape: the payload does NOT return anywhere by itself —
    the failure record holds it (with `send again` / `edit`), the other
    conversation's composer is untouched, and the failed source's own draft
    stays empty.
    """
    first = HeldSession(fail=True)
    second = FakeSession()
    app = OperatorApp(lambda: _factory(first))
    async with app.run_test(size=(100, 30)) as pilot:
        await wait_for_adoption(app, pilot)
        await pilot.pause()
        source = app._interaction
        app._start_turn("source A message")
        await asyncio.wait_for(first.entered.wait(), 10)
        app._adopt_session(second, replay_history=False)
        app._editor().load_text("source B draft")
        first.release.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert [record.text for record in source.turn.failed_sends] == ["source A message"]
        assert source.turn.failed_sends[0].failure_class == "runtime-gone"
        assert source.draft.text == "", "a failure must not park a draft"
        assert source.unsent == []
        assert app._editor().text == "source B draft"
        assert not second.prompts
        assert source.active_workers == 0


@pytest.mark.asyncio
async def test_hidden_compaction_delivers_held_input_exactly_once_to_source():
    first = HeldSession()
    first.release.set()
    second = FakeSession()
    app = OperatorApp(lambda: _factory(first))
    async with app.run_test(size=(100, 30)) as pilot:
        await wait_for_adoption(app, pilot)
        await pilot.pause()
        source = app._interaction
        source.compaction.active = True
        source.compaction.held_prompt = "accepted by A"
        source.compaction.held_typed = "accepted by A"
        app._adopt_session(second, replay_history=False)
        for _ in range(2):
            event = CompactionEnded("manual", True)
            event.origin = source.controller
            app.post_message(event)
        await pilot.pause()
        await app.workers.wait_for_complete()
        assert first.prompts == ["accepted by A"]
        assert second.prompts == []
        assert not source.compaction.held_prompt
        assert not source.compaction.active


@pytest.mark.asyncio
async def test_late_source_fallback_cannot_retire_current_turn():
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await wait_for_adoption(app, pilot)
        await pilot.pause()
        source = app._interaction
        source.turn.open = True
        app._adopt_session(FakeSession(), replay_history=False)
        app._turn_open = True
        event = TurnAbandoned(source.turn.epoch, aborted=False, error="source failed")
        event.origin = source.controller
        app.post_message(event)
        await pilot.pause()
        assert app._turn_open
        assert not source.turn.open


@pytest.mark.asyncio
async def test_source_usage_never_charges_visible_conversation():
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await wait_for_adoption(app, pilot)
        await pilot.pause()
        source = app._interaction
        app._adopt_session(FakeSession(), replay_history=False)
        with patch("local_operator.tui.app.turn_cost", return_value=1.25):
            app._charge_aside_for(source, object())
        assert source.accounting.total == 1.25
        assert app._total_cost == 0.0


@pytest.mark.asyncio
async def test_bang_settles_and_records_on_hidden_source():
    first = HeldSession()
    second = FakeSession()
    app = OperatorApp(lambda: _factory(first))
    async with app.run_test(size=(100, 30)) as pilot:
        await wait_for_adoption(app, pilot)
        await pilot.pause()
        source = app._interaction
        app._run_shell_command("sleep 0.1; printf source-A")
        worker = source.shell.worker
        app._adopt_session(second, replay_history=False)
        app._shell_card = None
        await asyncio.wait_for(worker.wait(), 20)
        assert len(first.recorded_shell) == 1
        assert "source-A" in first.recorded_shell[0][1].text
        assert not second.prompts
        assert source.shell.worker is None
        assert source.active_workers == 0
        assert app._shell_card is None
