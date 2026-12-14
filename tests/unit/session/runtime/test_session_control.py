"""Hold a real owner turn so human commands can race the model deterministically."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest

from local_operator.harness.types import StreamEvent
from local_operator.resume import (
    ORIGIN_AGENT_WORKSTREAM,
    ORIGIN_FORK,
    ORIGIN_SUBAGENT,
    mark_session_origin,
)
from local_operator.session.goal_loop import MAX_LOOP_ITERATIONS
from local_operator.session.runtime.serving import ServingSessionHandle
from tests.e2e.harness import ScriptedStream, build_session, text_turn
from tests.unit.session.runtime.test_desktop_loop import until


@asynccontextmanager
async def _held_owner(tmp_path, *, fail=False, **origin):
    started, release = asyncio.Event(), asyncio.Event()
    stream = ScriptedStream([text_turn("Request received.")])

    async def held(request, signal=None):
        events = stream(request, signal)
        started.set()
        await release.wait()
        if fail:
            raise RuntimeError("synthetic provider failure")
        async for event in events:
            yield event

    session = build_session(tmp_path / "owner", held)
    session.set_conversation_name("Owner controls")
    session.disable_goal_recovery()
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    # Same transport as exec --control: wrapping a session alone confers nothing.
    assert session._build_tool_context().session_control is None
    handle._bind_session_control()
    turn = asyncio.create_task(session.prompt("Set a goal and run a loop.", **origin))
    try:
        await started.wait()
        context = session._context.tool_context
        assert context is not None
        control = context.session_control
        assert control is not None
        yield session, handle, control
    finally:
        release.set()
        try:
            await turn
            driver = handle._loop_driver()
            if driver.task is not None and not driver.task.cancelled():
                await driver.task
        finally:
            await handle.dispose()
        assert stream.exhausted_at is None, "unexpected extra provider turn"


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", [ORIGIN_FORK, ORIGIN_SUBAGENT, ORIGIN_AGENT_WORKSTREAM])
async def test_only_user_owned_sessions_receive_controls(tmp_path, origin):
    directory = tmp_path / "child"
    directory.mkdir()
    mark_session_origin(directory, origin, parent="parent")
    session = build_session(directory, ScriptedStream([]))
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    try:
        handle._bind_session_control()
        assert bool(session._build_tool_context().session_control) == (origin == ORIGIN_FORK)
        tool = next(t for t in session._tools if t.name == "sessions")
        ops = tool.parameters["properties"]["op"]["enum"]
        assert ("goal" in ops and "loop" in ops) == (origin == ORIGIN_FORK)
    finally:
        await handle.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "interrupt", ["clear", "replace", "done", "queued-stop", "remote", "machine", "injected"]
)
async def test_counted_loop_rechecks_at_each_admission(tmp_path, interrupt):
    entered, release = asyncio.Event(), asyncio.Event()
    manual, resume = asyncio.Event(), asyncio.Event()
    unrelated = {
        "remote": {"owner_typed": False, "input_surface": "remote"},
        "machine": {"owner_typed": False, "machine_input": True},
        "injected": {"harness_injected": True},
    }
    stream = ScriptedStream([text_turn("Progress.")] * (4 if interrupt in unrelated else 3))

    async def provider(request, signal=None) -> AsyncIterator[StreamEvent]:
        events = stream(request, signal)
        if len(stream.requests) == 1:
            context = session._context.tool_context
            assert context is not None and context.session_control is not None
            await context.session_control("goal", "set", prompt="Original objective")
            await context.session_control("loop", "start", iterations=2)
        elif len(stream.requests) == 2:
            entered.set()
            await release.wait()
        else:
            manual.set()
            await resume.wait()
        async for event in events:
            yield event

    session = build_session(tmp_path / "owner", provider)
    session.set_conversation_name("Counted loop")
    session.disable_goal_recovery()
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    handle._bind_session_control()
    user = None
    try:
        await session.prompt("Set this goal and run twice.")
        driver = handle._loop_driver()
        assert driver.task is not None
        await until(entered.is_set)
        if interrupt == "queued-stop" or interrupt in unrelated:
            # Put a different turn ahead of iteration two. Even though the
            # driver is awaiting an iteration, this is NOT an iteration itself.
            user = asyncio.create_task(
                handle.prompt("Stop the loop.", wait_complete=True, **unrelated.get(interrupt, {}))
            )
            await until(lambda: len(handle._prompt_queue) == 2)
            release.set()
            await until(lambda: manual.is_set() and len(handle._prompt_queue) == 2)
            context = session._context.tool_context
            assert context is not None and context.session_control is not None
            if interrupt in unrelated:
                with pytest.raises(ValueError, match="direct user request"):
                    await context.session_control("loop", "stop")
            else:
                await context.session_control("loop", "stop")
            resume.set()
            await user
        elif interrupt == "done":
            session.mark_goal_done()
        elif interrupt == "clear":
            session.delete_goal()
        else:
            session.arm_goal(session.goal)  # Identical text, new token.
        release.set()
        resume.set()
        await driver.task
        if interrupt in unrelated:
            assert driver.state["status"] == "completed" and driver.state["completed"] == 2
            assert len(stream.requests) == 4
        else:
            assert driver.state["status"] == "cancelled" and driver.state["completed"] == 1
            assert len(stream.requests) == (3 if user else 2)
        assert stream.exhausted_at is None
    finally:
        release.set()
        resume.set()
        if user is not None:
            await asyncio.gather(user, return_exceptions=True)
        await handle.dispose()


@pytest.mark.asyncio
async def test_failed_turn_releases_reserved_loop_without_work(tmp_path):
    async with _held_owner(tmp_path, fail=True) as (session, handle, control):
        await control("loop", "start", prompt="Do not retry a failed turn")
        driver = handle._loop_driver()
    assert session._last_turn_outcome == "error"
    assert driver.state["status"] == "cancelled" and driver.state["completed"] == 0


@pytest.mark.asyncio
async def test_goal_revision_and_user_edits_win_even_after_status(tmp_path):
    async with _held_owner(tmp_path, input_surface="mobile", owner_typed=False) as owner:
        session, _, control = owner
        for value in ["", "  ", "--done", "--clear", "x" * 2001, "\ud800"]:
            with pytest.raises(ValueError):
                await control("goal", "set", prompt=value)
        for count in [True, 0, "2", 2.0, MAX_LOOP_ITERATIONS + 1]:
            with pytest.raises(ValueError):
                await control("loop", "start", iterations=count)
        with pytest.raises(ValueError, match="standing goal"):
            await control("loop", "start", iterations=1)
        await control("goal", "set", prompt="First objective")
        token = session.goal_token
        await control("goal", "set", prompt="First objective")
        assert session.goal_token == token and not session.goal_history
        await control("goal", "set", prompt="Second objective")
        assert session.goal_history[0]["status"] == "superseded"
        assert session.edit_goal("Manual correction", expected_revision=session.goal_token)
        assert (await control("goal", "status"))["goal"] == "Manual correction"
        with pytest.raises(ValueError, match="changed"):
            await control("goal", "set", prompt="Stale response")
        with pytest.raises(ValueError, match="changed"):
            await control("loop", "start", iterations=2)
        assert session.goal == "Manual correction"
    with pytest.raises(ValueError):
        await control("goal", "set", prompt="Retired turn")


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", [{"owner_typed": False}, {"harness_injected": True}])
async def test_status_but_no_new_automation_on_non_user_turns(tmp_path, origin):
    async with _held_owner(tmp_path, **origin) as (_, handle, control):
        assert (await control("goal", "status"))["status"] == "idle"
        with pytest.raises(ValueError, match="direct user request"):
            await control("loop", "start", prompt="Start more work")
        with pytest.raises(ValueError, match="direct user request"):
            await control("loop", "stop")
        assert not handle._loop_driver().running


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", ["stop", "abort", "edit", "idle-stop"])
async def test_interrupt_wins_before_the_first_iteration(tmp_path, interrupt):
    async with _held_owner(tmp_path) as (session, handle, control):
        driver = handle._loop_driver()
        if interrupt == "idle-stop":
            await handle.run_slash_authoritative("loop", "--stop", [])
            with pytest.raises(ValueError, match="changed"):
                await control("loop", "start", prompt="Pending")
            return
        state = await control("loop", "start", prompt="123")
        assert state == {"status": "running", "completed": 0, "goal": "123", "iterations": None}
        assert session.frontend_state.loop == state and handle._loop_owns_the_verdict()
        with pytest.raises(ValueError, match="already running"):
            await control("loop", "start", prompt="Duplicate")
        if interrupt == "abort":
            session.abort()
        elif interrupt == "edit":
            session.arm_goal("The user changed direction")
        else:
            await handle.run_slash_authoritative("loop", "--stop", [])
            assert session.is_streaming and not session._abort_requested
    assert driver.state["status"] == "cancelled" and driver.state["completed"] == 0
