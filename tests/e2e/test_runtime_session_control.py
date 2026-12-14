"""Agent-to-owner goal and loop controls through the real turn and frontend paths."""

import asyncio
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import Message
from local_operator.resume import read_goal_record
from local_operator.session.goal_loop import LOOP_PROMPT
from local_operator.session.runtime.serving import spawn_owned_session
from tests.e2e.harness import ScriptedStream, text_turn, tool_call_turn

pytestmark = pytest.mark.e2e


def _control(call_id: str, **arguments: Any) -> list[Any]:
    return tool_call_turn(text="", tool_name="sessions", tool_call_id=call_id, arguments=arguments)


@pytest.mark.asyncio
async def test_owner_agent_sets_goal_and_reserves_loop(workspace: Path, monkeypatch) -> None:
    goal = "Verify the amber receipt and report the row count."
    stream = ScriptedStream(
        [
            _control("set", op="goal", prompt=goal),
            _control("reserve", op="loop", iterations=2),
            text_turn("The goal is set and two iterations are reserved."),
            _control("self-rearm", op="goal", prompt="Overwritten by an automatic iteration"),
            _control("stop", op="loop", stop=True),
            text_turn("The receipt is complete. Stopping early."),
        ]
    )
    handle = await spawn_owned_session(
        asyncio.get_running_loop(), cwd=str(workspace), provider="test", model_id="mock"
    )
    session = handle._session
    session.set_conversation_name("Receipt check")
    monkeypatch.setattr(session, "_stream_fn", stream)
    # This cell tests the owner, not the OS wake supervisor or approval picker.
    monkeypatch.setattr(session, "_ensure_wake_supervisor", lambda: None)
    monkeypatch.setattr(handle, "_auto_approve", True)
    # The runtime subscribes even without a viewer: this installs the real
    # end-of-turn judge. The reserved loop must be its only verdict owner.
    handle.subscribe(lambda: None)
    updates: list[Any] = []
    subscription = await handle.subscribe_frontend(updates.append)
    try:
        await handle.prompt("Set a receipt goal and run two passes.", wait_complete=True)
        driver = handle._loop_driver()
        assert driver.task is not None
        await driver.task
        assert driver.state == {"status": "cancelled", "completed": 1, "iterations": 2, "goal": ""}
        assert not stream.exhausted_at and len(stream.requests) == 6
        assert goal not in "\n".join(stream.requests[0].system_blocks)
        # The production prefix is frozen. The *next model step* gets the
        # standing objective via the authoritative session-state delta, not
        # through the tool receipt or a second user submission.
        assert any(
            "<goal>" in m.text and goal in m.text
            for m in stream.requests[1].messages
            if m.role != "tool"
        )
        assert session.goal == goal and session.goal_status == "active"
        assert (read_goal_record(session._transcript.directory) or {})["goal"] == goal
        assert not session.goal_history
        assert any(u.changes.get("goal") == goal for u in updates)
        states = [u.changes["loop"]["status"] for u in updates if u.changes.get("loop")]
        assert states[0] == "running" and states[-1] == "cancelled"
        assert session.frontend_state.loop == driver.state
        assert session.frontend_state.goal == goal
        messages = [m for m in session.history() if isinstance(m, Message)]
        users = [m.text for m in messages if m.role == "user"]
        assert users == ["Set a receipt goal and run two passes.", LOOP_PROMPT]
        results = {m.tool_call_id: m for m in messages if m.role == "tool"}
        assert [key for key, result in results.items() if result.is_error] == ["self-rearm"]
        assert "direct user request" in results["self-rearm"].text
    finally:
        subscription.unsubscribe()
        await handle.dispose()
