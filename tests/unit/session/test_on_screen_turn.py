"""The on-screen turn (Local Operator Computer's Option+Space HUD): what it changes.

An utterance admitted from Local Operator Computer's own surface reaches the
session with ``on_screen=True`` (``internal`` carriage: ``Prompt.on_screen`` ->
the attach frame -> ``ServingSessionHandle.prompt`` -> ``Session.prompt``). That
turn — and ONLY that turn — carries the request-local directive note and has
the off-screen surfaces withheld from the array, the inventory block and the
loop's ``tool_gate``. The row keeps the operator's words; the directive is
never stored; the next ordinary turn is exactly what it was before.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import (
    AgentEndEvent,
    Message,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolResult,
)
from local_operator.session.input_classifiers import ON_SCREEN_TURN_KEY
from local_operator.session.session import (
    ON_SCREEN_NOTE,
    ON_SCREEN_TOOL_REFUSAL,
    ON_SCREEN_WITHHELD_TOOLS,
)
from tests.unit.session.test_session import MODEL, ScriptedStream, make_session

WORDS = "buy a gift card for my mom"
TYPED = "what time is it"
STEER_WORDS = "no, open Notes instead"


def _tool(name: str) -> Any:
    from local_operator.harness.types import AgentTool

    async def execute(tool_call_id, args, signal, on_update, context):
        return ToolResult(
            tool_call_id=tool_call_id, tool_name=name, content=[TextContent(text="ok")]
        )

    return AgentTool(
        name=name,
        description=name,
        parameters={"type": "object", "properties": {"i": {"type": "string"}}},
        execute=execute,
    )


def _stops(count: int = 4) -> list[list[Any]]:
    return [[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")] for _ in range(count)]


def _session(tmp_path: Path, count: int = 4) -> Any:
    stream = ScriptedStream(_stops(count))
    tools = [_tool("browser"), _tool("computer"), _tool("echo")]
    session = make_session(tmp_path, stream, tools=tools)
    return session


def _offered(request: Any) -> set[str]:
    return {tool.name for tool in request.tools}


def _texts(request: Any) -> list[str]:
    return [m.text for m in request.messages]


def _stored_user_rows(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "sess" / "transcript.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    out: list[dict[str, Any]] = []
    for row in rows:
        payload = row.get("payload")
        if (
            row.get("type") == "message"
            and isinstance(payload, dict)
            and payload.get("role") == "user"
        ):
            out.append(payload)
    return out


@pytest.mark.asyncio
async def test_an_on_screen_turn_carries_the_directive_and_withholds_browser(
    tmp_path: Path,
) -> None:
    session = _session(tmp_path)
    await session.prompt(
        WORDS, input_mode="dictated", input_path="radient_voice_lock_live", on_screen=True
    )
    request = session._stream_fn.requests[0]
    # (a) the directive rides as the LAST, ephemeral message on the request.
    assert _texts(request)[-2:] == [WORDS, ON_SCREEN_NOTE]
    assert request.messages[-1].role == "user"
    # (b) the off-screen surface is neither advertised nor left in the block.
    assert "browser" in {tool.name for tool in session._tools}  # held, not removed
    assert "browser" not in _offered(request)
    assert "echo" in _offered(request)
    # the row keeps the operator's words; the stamp is silent and durable.
    assert all(ON_SCREEN_NOTE not in text for text in _texts(request)[:-1])
    user = next(m for m in session._context.messages if getattr(m, "role", None) == "user")
    assert user.text == WORDS
    assert (user.provider_payload or {}).get(ON_SCREEN_TURN_KEY) is True
    stored = _stored_user_rows(tmp_path)
    assert stored and stored[0]["provider_payload"][ON_SCREEN_TURN_KEY] is True
    assert ON_SCREEN_NOTE not in json.dumps(stored)
    await session.dispose()


@pytest.mark.asyncio
async def test_an_ordinary_turn_is_unchanged(tmp_path: Path) -> None:
    session = _session(tmp_path)
    await session.prompt(TYPED)
    request = session._stream_fn.requests[0]
    assert ON_SCREEN_NOTE not in _texts(request)
    assert "browser" in _offered(request)
    user = next(m for m in session._context.messages if getattr(m, "role", None) == "user")
    assert ON_SCREEN_TURN_KEY not in (user.provider_payload or {})
    await session.dispose()


@pytest.mark.asyncio
async def test_the_directive_rides_the_hud_turn_only_not_the_session(tmp_path: Path) -> None:
    session = _session(tmp_path)
    await session.prompt(
        WORDS, input_mode="dictated", input_path="radient_voice_lock_live", on_screen=True
    )
    await session.prompt(TYPED)
    first, second = session._stream_fn.requests[0], session._stream_fn.requests[-1]
    assert ON_SCREEN_NOTE in _texts(first)
    assert "browser" not in _offered(first)
    # The NEXT ordinary turn on the same (reused) session is back to normal.
    assert ON_SCREEN_NOTE not in _texts(second)
    assert "browser" in _offered(second)
    assert session._withheld_tools_now() == frozenset()
    await session.dispose()


@pytest.mark.asyncio
async def test_browser_is_refused_by_name_on_an_on_screen_turn(tmp_path: Path) -> None:
    executed: list[str] = []

    def executable(name: str) -> Any:
        from local_operator.harness.types import AgentTool

        async def execute(tool_call_id, args, signal, on_update, context):
            executed.append(name)
            return ToolResult(
                tool_call_id=tool_call_id, tool_name=name, content=[TextContent(text="ok")]
            )

        return AgentTool(
            name=name,
            description=name,
            parameters={"type": "object", "properties": {"i": {"type": "string"}}},
            execute=execute,
        )

    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="c1", name="browser", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
            [
                StreamToolCallDelta(index=0, id="c2", name="browser", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream, tools=[executable("browser")])
    await session.prompt(WORDS, input_mode="dictated", on_screen=True)
    # The model called `browser` by name anyway: the gate refused it, typed.
    assert executed == []
    results = [m for m in session._context.messages if isinstance(m, Message) and m.role == "tool"]
    assert results and ON_SCREEN_TOOL_REFUSAL.format(tool="browser") in results[0].text
    # The NEXT ordinary turn on the same session resolves `browser` normally.
    await session.prompt(TYPED)
    assert executed == ["browser"]
    await session.dispose()


def test_the_withheld_set_is_the_off_screen_browser_only() -> None:
    assert ON_SCREEN_WITHHELD_TOOLS == frozenset({"browser"})


@pytest.mark.asyncio
async def test_the_runtime_handle_carries_on_screen_to_the_session(tmp_path: Path) -> None:
    """``ServingSessionHandle.prompt(on_screen=True)`` reaches Session.prompt."""
    import asyncio

    from local_operator.session.runtime.serving import ServingSessionHandle

    session = _session(tmp_path, count=4)
    session.set_conversation_name("HUD")  # No auxiliary naming request in the script.
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    try:
        await handle.prompt(
            WORDS,
            command_id="hud-prompt-1",
            input_mode="dictated",
            input_path="radient_voice_lock_live",
            wait_complete=True,
            on_screen=True,
        )
        request = session._stream_fn.requests[0]
        assert ON_SCREEN_NOTE in _texts(request)
        assert "browser" not in _offered(request)
        user = next(m for m in session._context.messages if getattr(m, "role", None) == "user")
        assert user.provider_payload[ON_SCREEN_TURN_KEY] is True
        # An ordinary handle prompt on the same session carries nothing.
        await handle.prompt(TYPED, command_id="typed-2", wait_complete=True)
        second = session._stream_fn.requests[-1]
        assert ON_SCREEN_NOTE not in _texts(second)
        assert "browser" in _offered(second)
    finally:
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_a_computer_steer_arms_the_directive_for_the_running_turn(tmp_path: Path) -> None:
    session = _session(tmp_path, count=1)
    session.steer(WORDS, input_mode="dictated", on_screen=True)
    drained = await session._drain_steering()
    steer = next(m for m in drained if getattr(m, "role", None) == "user")
    assert steer.provider_payload[ON_SCREEN_TURN_KEY] is True
    # Once the drain folds the steer into the turn's context, the newest real
    # user row is the armed one: the directive rides and browser is withheld.
    session._context.messages.append(steer)
    shaped = session._with_on_screen_note(list(session._context.messages))
    assert shaped[-1].text == ON_SCREEN_NOTE
    assert "browser" in session._withheld_tools_now()
    await session.dispose()


@pytest.mark.asyncio
async def test_admit_prompt_carries_on_screen_in_the_frame_only_when_true() -> None:
    """The attach-client hop: True rides the frame, absent stays byte-identical."""
    from local_operator.session.attached import AttachedSession

    class _Client:
        connected = True

        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []

        async def request_ack_with_duplicate(self, op: str, **fields: Any) -> tuple[str, bool]:
            self.calls.append((op, fields))
            return ("prompt admitted", False)

    async def _bound() -> None:
        return None

    session = AttachedSession.__new__(AttachedSession)
    client = _Client()
    session._client = client  # type: ignore[assignment]
    session._ensure_bound = _bound  # type: ignore[method-assign]
    await session.admit_prompt("on screen", command_id="c1", images=[], on_screen=True)
    await session.admit_prompt("typed", command_id="c2", images=[])
    (op1, f1), (op2, f2) = client.calls
    assert op1 == "prompt"
    assert f1["on_screen"] is True
    assert "on_screen" not in f2


@pytest.mark.asyncio
async def test_the_inventory_block_matches_the_array_on_an_on_screen_turn(tmp_path: Path) -> None:
    """The prompt's "## Available tools" block drops browser with the array."""
    from local_operator.harness.types import Message
    from local_operator.session.session import TOOL_INVENTORY_HEADING

    session = _session(tmp_path)
    block = TOOL_INVENTORY_HEADING + "\nplaceholder"
    assert "browser" in session._reconcile_tool_inventory([block])[0]
    session._context.messages.append(Message.user(WORDS, id="hud-row"))
    session._on_screen_turn_for = "hud-row"
    on_screen_block = session._reconcile_tool_inventory([block])[0]
    assert "browser" not in on_screen_block
    assert "echo" in on_screen_block
    await session.dispose()


def _computer_session(tmp_path: Path, stream: Any, tools: list[Any]) -> Any:
    """A real ``ComputerSession`` (as ``session_factory`` builds for Computer shape)."""
    from local_operator.computer_use.dual_process import FrontmostContextSnapshot
    from local_operator.computer_use.session import ComputerSession
    from local_operator.session.transcript import Transcript

    session = ComputerSession(
        transcript=Transcript(tmp_path / "cs-sess"),
        model=MODEL,
        stream_fn=stream,
        tools=tools,
        system_blocks_provider=lambda *_args: ["stable", "env"],
        cwd=str(tmp_path),
        yolo=True,
    )
    # Seed a fresh frontmost snapshot so the initial HUD ack / snapshot read never
    # waits on a live desktop companion probe.
    if session._desktop_context_cache is not None:
        session._desktop_context_cache.seed(
            FrontmostContextSnapshot(
                captured_at_ms=0,
                focus_epoch=1,
                app_id="com.apple.Notes",
                app_name="Notes",
                window_title="Notes",
                secure_input=False,
                running_apps=(("com.apple.Notes", "Notes"),),
                active_worker_id=None,
                active_worker_goal=None,
                aida_name=None,
                companion_available=False,
            )
        )
    session.set_conversation_name("HUD")
    return session


def _user_rows(session: Any) -> list[Message]:
    return [m for m in session._context.messages if isinstance(m, Message) and m.role == "user"]


def _durable_user_rows(session: Any) -> list[dict[str, Any]]:
    return [
        entry.payload
        for entry in session.transcript.entries()
        if entry.type == "message"
        and isinstance(entry.payload, dict)
        and entry.payload.get("role") == "user"
    ]


@pytest.mark.asyncio
async def test_computer_session_handle_prompt_and_steer_carry_on_screen(
    tmp_path: Path,
) -> None:
    """``ServingSessionHandle`` over a real ``ComputerSession`` reaches ``Session``.

    No signature stubs: the handle's ``inspect.signature`` probe must see
    ``on_screen`` on ``ComputerSession.prompt``/``steer``, and ComputerSession's
    own prompt/steer bodies must forward it so the stamp, the request-local
    directive, the withheld ``browser`` array/inventory and the tool gate all
    engage on ComputerSession turns — then clear on the next ordinary turn.
    """
    from local_operator.session.runtime.serving import ServingSessionHandle

    executed: list[str] = []

    async def execute_browser(tool_call_id: str, *_a: Any, **_k: Any) -> ToolResult:
        executed.append(tool_call_id)
        return ToolResult(tool_call_id=tool_call_id, tool_name="browser", content=[])

    from local_operator.harness.types import AgentTool

    browser = AgentTool(
        name="browser",
        description="browser",
        parameters={"type": "object", "properties": {}},
        execute=execute_browser,
    )
    browser_calls: list[Any] = [
        StreamToolCallDelta(index=0, id="c1", name="browser", argument_delta="{}"),
        StreamEndEvent(stop_reason="toolUse"),
    ]
    stream = ScriptedStream(
        [
            browser_calls,
            [StreamTextDelta(delta="prompt done"), StreamEndEvent(stop_reason="stop")],
            [
                StreamToolCallDelta(index=0, id="c2", name="browser", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="steer done"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="typed done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = _computer_session(tmp_path, stream, [_tool("computer"), browser, _tool("echo")])
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    try:
        # 1. On-screen prompt via the real runtime handle.
        await asyncio.wait_for(
            handle.prompt(
                WORDS,
                command_id="cs-hud-prompt",
                input_mode="dictated",
                input_path="radient_voice_lock_live",
                wait_complete=True,
                on_screen=True,
            ),
            timeout=15,
        )
        p_req1, p_req2 = stream.requests[0], stream.requests[1]
        assert _texts(p_req1)[-2:] == [WORDS, ON_SCREEN_NOTE]
        assert ON_SCREEN_NOTE in _texts(p_req2)
        assert "browser" not in _offered(p_req1)
        assert "browser" not in _offered(p_req2)
        assert {"computer", "echo"} <= _offered(p_req1)
        assert executed == []
        refusals = [
            m.text
            for m in session._context.messages
            if isinstance(m, Message)
            and m.role == "tool"
            and ON_SCREEN_TOOL_REFUSAL.format(tool="browser") in m.text
        ]
        assert len(refusals) == 1
        prompt_user = next(m for m in _user_rows(session) if m.text == WORDS)
        assert (prompt_user.provider_payload or {}).get(ON_SCREEN_TURN_KEY) is True
        stored_prompt = next(r for r in _durable_user_rows(session) if WORDS in json.dumps(r))
        assert stored_prompt["provider_payload"][ON_SCREEN_TURN_KEY] is True
        # Directive never persisted.
        assert ON_SCREEN_NOTE not in json.dumps(_durable_user_rows(session))

        # 2. On-screen steer via the real runtime handle (idle -> steering wake).
        steer_ended = asyncio.get_running_loop().create_future()

        def _on_event(event: Any) -> None:
            if isinstance(event, AgentEndEvent) and not steer_ended.done():
                steer_ended.set_result(None)

        unsubscribe = session.subscribe(_on_event)
        try:
            await asyncio.wait_for(
                handle.steer(
                    STEER_WORDS,
                    command_id="cs-hud-steer",
                    input_mode="dictated",
                    on_screen=True,
                ),
                timeout=15,
            )
            await asyncio.wait_for(steer_ended, timeout=15)
        finally:
            unsubscribe()

        s_req1, s_req2 = stream.requests[2], stream.requests[3]
        assert ON_SCREEN_NOTE in _texts(s_req1)
        assert ON_SCREEN_NOTE in _texts(s_req2)
        assert "browser" not in _offered(s_req1)
        assert "browser" not in _offered(s_req2)
        assert executed == []
        steer_refusals = [
            m
            for m in session._context.messages
            if isinstance(m, Message)
            and m.role == "tool"
            and ON_SCREEN_TOOL_REFUSAL.format(tool="browser") in m.text
        ]
        assert len(steer_refusals) == 2
        steer_user = next(m for m in _user_rows(session) if m.text == STEER_WORDS)
        assert (steer_user.provider_payload or {}).get(ON_SCREEN_TURN_KEY) is True
        stored_steer = next(r for r in _durable_user_rows(session) if STEER_WORDS in json.dumps(r))
        assert stored_steer["provider_payload"][ON_SCREEN_TURN_KEY] is True

        # 3. Ordinary follow-up prompt reverts everything (browser offered again).
        await asyncio.wait_for(
            handle.prompt(
                TYPED, command_id="cs-typed-followup", wait_complete=True, on_screen=False
            ),
            timeout=15,
        )
        assert len(stream.requests) == 5
        t_req = stream.requests[-1]
        assert ON_SCREEN_NOTE not in _texts(t_req)
        assert "browser" in _offered(t_req)
        typed_user = next(m for m in _user_rows(session) if m.text == TYPED)
        assert ON_SCREEN_TURN_KEY not in (typed_user.provider_payload or {})
        assert session._withheld_tools_now() == frozenset()
    finally:
        await handle.dispose()
        await session.dispose()
