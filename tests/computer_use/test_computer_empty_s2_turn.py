"""Regression: a Vertex System 2 Computer turn ending with nothing on the HUD.

Root cause (measured live on google-vertex/gemini-4-neon, 2026-12-19): every
``computer_hud`` result was a ``ToolResult`` WITHOUT ``tool_name``. Gemini's
``functionResponse.name`` is required, so once a ``computer_hud`` row sat in
history Vertex rejected EVERY later request of the session with HTTP 400
``contents[N].parts[0].function_response.name: [REQUIRED_FIELD_MISSING]``. The
next turn's System 2 run died on its first request (steps=1, no tools), and as
System 2 only reaches the HUD through ``computer_hud``, the user saw System 1's
ack and then nothing.

Pinned here, scripted and offline:

* the trigger -- every ``ToolResult`` the Computer surface builds names its tool;
* the wire defence -- a persisted nameless row is named from its paired call, so
  sessions already holding one recover instead of failing forever;
* the end-to-end recovery -- a scripted Vertex-strict provider (it renders the
  REAL Gemini body and rejects an empty name exactly like Vertex) answers turn 2;
* the visible-HUD guarantee -- a failed turn shows a failure card, a plain-text
  answer is mirrored as the ``done`` card, and nothing doubles a card the model
  already showed.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.computer_use.hud_tool import COMPUTER_HUD_TOOL_NAME
from local_operator.computer_use.session import ComputerSession
from local_operator.harness.types import (
    AgentEndEvent,
    ChatRequest,
    ComputerHudDisplayEvent,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamStartEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolCall,
)
from local_operator.i18n.keys import wire_computer_hud as hud_copy
from local_operator.i18n.text import tr
from local_operator.providers.clients import GoogleClient
from local_operator.providers.model_tiers import ResolvedModelTiers, TierTarget
from local_operator.session.transcript import Transcript

_COMPUTER_USE_DIR = Path(__file__).resolve().parents[2] / "local_operator" / "computer_use"
_VERTEX_MODEL = ModelSpec(provider="google-vertex", model_id="gemini-4-neon")
_VERTEX_400 = (
    "invalid request (HTTP 400): The GenerateContentRequest proto is invalid:\n"
    "  * contents[5].parts[0].function_response.name: [REQUIRED_FIELD_MISSING]"
)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")) or name.endswith("_API_KEY"):
            monkeypatch.delenv(name, raising=False)
    return root


# -- the trigger ---------------------------------------------------------------


def test_every_computer_surface_tool_result_names_its_tool() -> None:
    """Static pin: no ``ToolResult(...)`` in ``computer_use`` omits ``tool_name``.

    The history row is built from the result (``Message.tool_result``) and the
    loop does not backfill the name, so a construction site that forgets it
    produces a row Gemini rejects. Seven sites did, all in this package.
    """
    missing: list[str] = []
    for path in sorted(_COMPUTER_USE_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            if name != "ToolResult":
                continue
            keywords = {kw.arg for kw in node.keywords}
            if "tool_name" not in keywords and None not in keywords:
                missing.append(f"{path.name}:{node.lineno}")
    assert missing == []


@pytest.mark.asyncio()
async def test_computer_hud_results_carry_tool_name(isolated_env: Path) -> None:
    sdir = isolated_env / "sessions" / "hudname0001"
    sdir.mkdir(parents=True)
    cs = _computer_session(sdir, _scripted_stream([]))
    try:
        tool = cs._computer_hud_tool
        assert tool is not None and tool.name == COMPUTER_HUD_TOOL_NAME == "computer_hud"
        ok = await tool.execute(
            "c-ok", {"state": "done", "text": "12 apps open"}, None, None, cast(Any, None)
        )
        bad = await tool.execute("c-bad", {"state": "not-a-state"}, None, None, cast(Any, None))
        assert (ok.tool_name, ok.is_error) == ("computer_hud", False)
        assert (bad.tool_name, bad.is_error) == ("computer_hud", True)
        await cs.dispose()
        gone = await tool.execute("c-gone", {"text": "late"}, None, None, cast(Any, None))
        assert (gone.tool_name, gone.is_error) == ("computer_hud", True)
    finally:
        await cs.dispose()


# -- the wire defence -------------------------------------------------------------


@pytest.mark.parametrize("model_id", ["gemini-4-neon", "gemini-2.5-flash"])
def test_gemini_nameless_tool_row_takes_its_paired_call_name(model_id: str) -> None:
    """A persisted nameless row must not brick the session on Gemini."""
    request = ChatRequest(
        model=ModelSpec(provider="google-vertex", model_id=model_id),
        messages=[
            Message.user("List the open apps and show a summary on the HUD."),
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(id="call_apps", name="computer", arguments={"op": "apps"}),
                    ToolCall(id="call_hud", name="computer_hud", arguments={"state": "done"}),
                ],
            ),
            Message(
                role="tool",
                tool_call_id="call_apps",
                tool_name="computer",
                content=[TextContent(text="12 apps")],
            ),
            # The shape every pre-fix ``computer_hud`` row has on disk.
            Message(
                role="tool",
                tool_call_id="call_hud",
                tool_name="",
                content=[TextContent(text='{"ok": true, "hud_seq": 4}')],
            ),
            Message.user("How many have windows?"),
        ],
    )
    body = GoogleClient()._build_body(request)
    responses = [
        part["functionResponse"]
        for content in body["contents"]
        for part in content["parts"]
        if "functionResponse" in part
    ]
    assert [(r["name"], r.get("id")) for r in responses] == [
        ("computer", "call_apps"),
        ("computer_hud", "call_hud"),
    ]


def test_gemini_named_tool_row_keeps_its_own_name() -> None:
    """The backfill only fills a GAP; a row's own name always wins."""
    request = ChatRequest(
        model=_VERTEX_MODEL,
        messages=[
            Message.user("go"),
            Message(role="assistant", tool_calls=[ToolCall(id="c1", name="read", arguments={})]),
            Message(
                role="tool", tool_call_id="c1", tool_name="read", content=[TextContent(text="x")]
            ),
            Message.user("next"),
        ],
    )
    body = GoogleClient()._build_body(request)
    names = [
        part["functionResponse"]["name"]
        for content in body["contents"]
        for part in content["parts"]
        if "functionResponse" in part
    ]
    assert names == ["read"]


# -- end-to-end recovery + the visible-HUD guarantee ------------------------------


@pytest.mark.asyncio()
async def test_vertex_turn_after_computer_hud_answers_and_reaches_the_hud(
    isolated_env: Path,
) -> None:
    """The live repro, scripted: turn 1 calls computer_hud, turn 2 must answer.

    Before the fix turn 2's first request carried ``functionResponse.name=""``,
    the strict provider failed it, and the HUD showed nothing for turn 2.
    """
    sdir = isolated_env / "sessions" / "vertexs2001"
    sdir.mkdir(parents=True)
    script = [
        # Turn 1, request 1: the model answers through the HUD tool.
        _tool_call("call_hud_1", "computer_hud", {"state": "done", "text": "12 apps open."}),
        # Turn 1, request 2: closes the turn.
        _text("12 apps are open."),
        # Turn 2: a plain-text answer (no computer_hud call this time).
        _text("7 of them have windows."),
    ]
    bodies: list[dict[str, Any]] = []
    stream = _scripted_stream(script, vertex_strict=True, bodies=bodies)
    cs = _computer_session(sdir, stream)
    huds, ends = _record(cs)
    try:
        await cs.prompt("List the open desktop apps and display a 1-line summary on the HUD.")
        await cs.prompt("How many of those apps have at least one window?")
        # Read BEFORE dispose drains background tasks: the end-of-turn card
        # must already be delivered when prompt() returns.
        turn2_at_return = [(h.state, h.text) for h in huds if h.generation == 2]
    finally:
        await cs.dispose()

    assert ("done", "7 of them have windows.") in turn2_at_return
    assert [e.error for e in ends] == [None, None]
    # Every functionResponse the wire sent was named (the trigger is gone).
    names = [
        part["functionResponse"]["name"]
        for body in bodies
        for content in body["contents"]
        for part in content["parts"]
        if "functionResponse" in part
    ]
    assert names and all(name == "computer_hud" for name in names)
    turn2 = [h for h in huds if h.generation == 2 and h.source == "system2"]
    assert [(h.state, h.text) for h in turn2] == [("done", "7 of them have windows.")]
    # Turn 1's model-shown card is not doubled by the guarantee.
    turn1_done = [h for h in huds if h.generation == 1 and h.state == "done"]
    assert [h.text for h in turn1_done] == ["12 apps open."]


@pytest.mark.asyncio()
async def test_failed_system2_turn_shows_a_failure_card(isolated_env: Path) -> None:
    """A provider error must never leave the HUD on System 1's ack."""
    sdir = isolated_env / "sessions" / "vertexs2002"
    sdir.mkdir(parents=True)
    cs = _computer_session(sdir, _scripted_stream([_error(_VERTEX_400)]))
    huds, ends = _record(cs)
    try:
        await cs.prompt("How many of those apps have at least one window?")
        states_at_return = [h.state for h in huds]
    finally:
        await cs.dispose()

    assert "error" in states_at_return
    assert len(ends) == 1 and ends[0].error and "REQUIRED_FIELD_MISSING" in ends[0].error
    terminal = [h for h in huds if h.state in ("done", "delegated", "error")]
    _t = tr("wire.computer_hud")
    assert [(h.state, h.source, h.step, h.text) for h in terminal] == [
        (
            "error",
            "system2",
            _t(hud_copy.turn_failed_step()),
            _t(hud_copy.turn_failed_text()),
        )
    ]
    # Localized copy resolved (not the bare key code).
    assert terminal[0].text and not terminal[0].text.startswith("wire.computer_hud")


@pytest.mark.asyncio()
async def test_failed_turn_after_a_terminal_card_adds_nothing(isolated_env: Path) -> None:
    """The guarantee fills a gap; it never replaces an answer already on screen."""
    sdir = isolated_env / "sessions" / "vertexs2003"
    sdir.mkdir(parents=True)
    script = [
        _tool_call("call_hud_1", "computer_hud", {"state": "done", "text": "Done: 3 apps."}),
        _error(_VERTEX_400),
    ]
    cs = _computer_session(sdir, _scripted_stream(script))
    huds, ends = _record(cs)
    try:
        await cs.prompt("Count the apps.")
    finally:
        await cs.dispose()

    assert ends and ends[-1].error
    terminal = [h for h in huds if h.state in ("done", "delegated", "error")]
    assert [(h.state, h.text) for h in terminal] == [("done", "Done: 3 apps.")]


@pytest.mark.asyncio()
async def test_wordless_clean_turn_shows_a_failure_card(isolated_env: Path) -> None:
    """A clean stop with no text, no call and no card is still an empty turn."""
    sdir = isolated_env / "sessions" / "vertexs2004"
    sdir.mkdir(parents=True)
    # Enough blank replies to outlast the loop's own wordless/empty re-asks.
    cs = _computer_session(sdir, _scripted_stream([_text("")] * 4))
    huds, _ends = _record(cs)
    try:
        await cs.prompt("What is open?")
    finally:
        await cs.dispose()
    terminal = [h for h in huds if h.state in ("done", "delegated", "error")]
    assert [h.state for h in terminal] == ["error"]


# -- helpers ---------------------------------------------------------------------


def _computer_session(sdir: Path, stream_fn: Any) -> ComputerSession:
    cs = ComputerSession(
        transcript=Transcript(sdir),
        model=_VERTEX_MODEL,
        stream_fn=stream_fn,
        tools=[],
        system_blocks_provider=lambda _m=None: ["Head0", "Tail"],
        cwd=str(sdir),
    )
    # No mini tier: the ``no_mini_ack`` track (0 ms ack, no reflex call), so the
    # scripted stream serves System 2 only and every HUD terminal is System 2's.
    fixed = ResolvedModelTiers(
        large=TierTarget("google-vertex", "gemini-4-neon", source="session_default"),
        mid=None,
        mini=None,
    )
    cs._tier_resolver.resolve = lambda *a, **kw: fixed  # type: ignore[method-assign]
    return cs


def _record(
    cs: ComputerSession,
) -> tuple[list[ComputerHudDisplayEvent], list[AgentEndEvent]]:
    huds: list[ComputerHudDisplayEvent] = []
    ends: list[AgentEndEvent] = []

    def _on(ev: Any) -> None:
        if isinstance(ev, ComputerHudDisplayEvent):
            huds.append(ev)
        elif isinstance(ev, AgentEndEvent):
            ends.append(ev)

    cs.subscribe(_on)
    return huds, ends


def _text(text: str) -> list[Any]:
    events: list[Any] = [StreamStartEvent()]
    if text:
        events.append(StreamTextDelta(delta=text))
    events.append(StreamEndEvent(stop_reason="stop"))
    return events


def _tool_call(call_id: str, name: str, args: dict[str, Any]) -> list[Any]:
    return [
        StreamStartEvent(),
        StreamToolCallDelta(index=0, id=call_id, name=name, argument_delta=json.dumps(args)),
        StreamEndEvent(stop_reason="toolUse"),
    ]


def _error(message: str) -> list[Any]:
    return [StreamStartEvent(), StreamEndEvent(stop_reason="error", error=message)]


def _scripted_stream(
    script: list[list[Any]],
    *,
    vertex_strict: bool = False,
    bodies: list[dict[str, Any]] | None = None,
) -> Any:
    """Serve ``script`` one response per System 2 request.

    ``vertex_strict`` renders the REAL Gemini body for each request and fails
    it the way Vertex does when any ``functionResponse`` is nameless, so the
    test exercises the wire builder rather than a hand-made assertion.
    """
    queue = list(script)

    async def _stream_fn(request: Any, signal: Any = None) -> Any:
        del signal
        if getattr(request, "purpose", "") == "computer_reflex":
            raise AssertionError("no reflex call expected on the no_mini_ack track")
        if vertex_strict:
            body = GoogleClient()._build_body(request)
            if bodies is not None:
                bodies.append(body)
            for content in body["contents"]:
                for part in content["parts"]:
                    response = part.get("functionResponse")
                    if response is not None and not response.get("name"):
                        yield StreamStartEvent()
                        yield StreamEndEvent(stop_reason="error", error=_VERTEX_400)
                        return
        events = queue.pop(0) if queue else _text("")
        for event in events:
            yield event

    return _stream_fn
