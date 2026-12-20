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
import asyncio
import json
import os
import random
import time
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.computer_use.hud_tool import (
    COMPUTER_HUD_TOOL_NAME,
    HUD_TEXT_MAX_CHARS,
    plain_hud_text,
)
from local_operator.computer_use.session import ComputerSession
from local_operator.harness.intent import INTENT_FIELD, intent_is_injected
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


# -- tidy HUD text: intent argument and markdown ---------------------------------


@pytest.mark.asyncio()
async def test_computer_hud_accepts_the_intent_argument(isolated_env: Path) -> None:
    """A ``computer_hud`` call carrying ``i`` paints its card.

    Every other tool advertises the optional ``i`` intent, so models send it to
    ``computer_hud`` too. Undeclared, it failed ``extra="forbid"`` validation
    and the card never painted (seen live: Vertex turn with ``i`` -> no HUD).
    """
    sdir = isolated_env / "sessions" / "hudintent01"
    sdir.mkdir(parents=True)
    script = [
        _tool_call(
            "call_hud_i",
            "computer_hud",
            {"i": "Updating HUD with open apps", "state": "done", "text": "12 apps open."},
        ),
        _text("12 apps are open."),
    ]
    cs = _computer_session(sdir, _scripted_stream(script))
    tool = cs._computer_hud_tool
    assert tool is not None
    huds, ends = _record(cs)
    try:
        await cs.prompt("List the open apps on the HUD.")
    finally:
        await cs.dispose()
    assert ends and ends[-1].error is None
    tool_rows = [m for m in cs._context.messages if isinstance(m, Message) and m.role == "tool"]
    assert [(m.tool_name, m.is_error) for m in tool_rows] == [("computer_hud", False)]
    terminal = [h for h in huds if h.state in ("done", "delegated", "error")]
    assert [(h.source, h.state, h.text) for h in terminal] == [("system2", "done", "12 apps open.")]
    # Declared the shared way, so the loop lifts ``i`` off before validation.
    assert next(iter(tool.parameters["properties"])) == INTENT_FIELD
    assert intent_is_injected(tool.parameters)


@pytest.mark.parametrize(
    ("raw", "plain"),
    [
        ("**10** of the 12 apps (**9** unique)", "10 of the 12 apps (9 unique)"),
        ("*italic*, _em_, __strong__, ~~gone~~", "italic, em, strong, gone"),
        ("***both***", "both"),
        ("Run `ls -la` now", "Run ls -la now"),
        ("``a ` b``", "a ` b"),
        ("`**raw**` stays literal", "**raw** stays literal"),
        ('[Docs](https://x.y/z "t") and ![alt](u.png)', "Docs and alt"),
        ("[**bold link**](http://a)", "bold link"),
        ("line1\n- **item**\nline3", "line1\n- item\nline3"),
        # Left alone: not emphasis under CommonMark's flanking rules.
        ("snake_case_name and file__name__x", "snake_case_name and file__name__x"),
        ("6 * 7 * 8 = 336", "6 * 7 * 8 = 336"),
        ("* list item", "* list item"),
        ("plain text", "plain text"),
        ("", ""),
    ],
)
def test_plain_hud_text_strips_inline_markdown(raw: str, plain: str) -> None:
    assert plain_hud_text(raw) == plain


@pytest.mark.asyncio()
async def test_hud_paints_plain_text_but_transcript_keeps_markdown(isolated_env: Path) -> None:
    """Both System 2 HUD paths show plain text; the stored answer is untouched."""
    sdir = isolated_env / "sessions" / "hudmarkdown1"
    sdir.mkdir(parents=True)
    answer = "**10** of the 12 apps have `windows` ([details](https://example.test))."
    script = [
        # Turn 1: markdown passed straight to computer_hud.
        _tool_call("call_hud_md", "computer_hud", {"state": "done", "text": "**12** apps open"}),
        _text("Shown on the HUD."),
        # Turn 2: a plain-text markdown answer mirrored by the turn-end guarantee.
        _text(answer),
    ]
    cs = _computer_session(sdir, _scripted_stream(script))
    huds, _ends = _record(cs)
    try:
        await cs.prompt("Count the open apps.")
        await cs.prompt("How many have windows?")
    finally:
        await cs.dispose()
    done = [(h.generation, h.text) for h in huds if h.state == "done"]
    assert done == [
        (1, "12 apps open"),
        (2, "10 of the 12 apps have windows (details)."),
    ]
    stored = [
        getattr(m, "text", "")
        for m in cs._context.messages
        if getattr(m, "role", None) == "assistant"
    ]
    assert stored[-1] == answer


# -- review round 1: compaction, cost bound, card overwrite, steer ---------------


@pytest.mark.asyncio()
async def test_answer_reaches_hud_after_end_of_turn_compaction(isolated_env: Path) -> None:
    """M1: compaction replaces the context before the finalizer runs.

    The answer is read from the run's own end event, so a compacted context
    (here: replaced by one summary row) still puts the answer on the HUD.
    """
    sdir = isolated_env / "sessions" / "hudcompact01"
    sdir.mkdir(parents=True)
    cs = _computer_session(sdir, _scripted_stream([_text("**7** apps have windows.")]))
    compactions: list[int] = []

    async def _compact_everything() -> None:
        compactions.append(len(cs._context.messages))
        cs._context.messages = [Message.user("[summary of earlier conversation]")]

    cs._maybe_compact = _compact_everything  # type: ignore[method-assign]
    huds, _ends = _record(cs)
    try:
        await cs.prompt("How many apps have windows?")
        done_at_return = [(h.state, h.text) for h in huds if h.state == "done"]
    finally:
        await cs.dispose()
    assert compactions, "the simulated compaction must have run"
    assert done_at_return == [("done", "7 apps have windows.")]


@pytest.mark.parametrize(
    "name",
    ["underscores", "backticks", "stars", "brackets", "tildes", "open_em", "spans", "mixed"],
)
def test_plain_hud_text_cost_is_bounded(name: str) -> None:
    """M2: pathological 100k-char inputs finish in well under 50 ms per call."""
    rng = random.Random(5538)
    inputs = {
        "underscores": "_" * 100_000,
        "backticks": "`" * 100_000,
        "stars": "*" * 100_000,
        "brackets": "[" * 100_000,
        "tildes": "~" * 100_000,
        "open_em": "*a _b " * 17_000,
        "spans": "` a" * 34_000,
        "mixed": "".join(rng.choice("_*`~[]()! a\n") for _ in range(100_000)),
    }
    text = inputs[name]
    best = min(_timed(plain_hud_text, text) for _ in range(3))
    assert best < 0.050, f"{name}: {best * 1000:.1f} ms"
    assert len(plain_hud_text(text)) <= 2 * HUD_TEXT_MAX_CHARS


@pytest.mark.asyncio()
async def test_painted_answering_card_is_settled_not_overwritten(isolated_env: Path) -> None:
    """M3: the card System 2 chose stays; the trailing chat line does not replace it."""
    sdir = isolated_env / "sessions" / "hudkeep0001"
    sdir.mkdir(parents=True)
    script = [
        # ``answering`` is the tool's default state: a content card, not terminal.
        _tool_call("call_card", "computer_hud", {"text": "Safari is frontmost with 3 tabs."}),
        _text("I showed it on the HUD."),
    ]
    cs = _computer_session(sdir, _scripted_stream(script))
    huds, _ends = _record(cs)
    try:
        await cs.prompt("What is frontmost?")
    finally:
        await cs.dispose()
    s2 = [(h.state, h.text) for h in huds if h.source == "system2"]
    assert s2 == [
        ("answering", "Safari is frontmost with 3 tabs."),
        ("done", "Safari is frontmost with 3 tabs."),
    ]
    assert all("I showed it" not in h.text for h in huds)


@pytest.mark.asyncio()
async def test_appended_card_is_settled_whole(isolated_env: Path) -> None:
    """An ``append`` card settles with everything it showed, not its last piece."""
    sdir = isolated_env / "sessions" / "hudappend01"
    sdir.mkdir(parents=True)
    script = [
        _tool_call("c1", "computer_hud", {"text": "Safari: 3 tabs."}),
        _tool_call("c2", "computer_hud", {"text": " Notes: 1 window.", "mode": "append"}),
        _text("Done."),
    ]
    cs = _computer_session(sdir, _scripted_stream(script))
    huds, _ends = _record(cs)
    try:
        await cs.prompt("Summarize the open apps.")
    finally:
        await cs.dispose()
    done = [h.text for h in huds if h.state == "done"]
    assert done == ["Safari: 3 tabs. Notes: 1 window."]


@pytest.mark.asyncio()
async def test_steered_turn_ends_with_exactly_one_final_card(isolated_env: Path) -> None:
    """Minor: a steer mid-turn moves the generation; the continuation still
    ends with ONE final card, at the new generation, and the superseded
    generation gets none."""
    sdir = isolated_env / "sessions" / "hudsteer0001"
    sdir.mkdir(parents=True)
    steered = asyncio.Event()
    calls = 0

    async def _stream_fn(request: Any, signal: Any = None) -> Any:
        nonlocal calls
        del signal
        calls += 1
        if calls == 1:
            # A slow first answer, superseded by the steer before it finishes.
            yield StreamStartEvent()
            await steered.wait()
            await asyncio.sleep(0.05)
            yield StreamTextDelta(delta="Stale answer.")
            yield StreamEndEvent(stop_reason="stop")
            return
        for event in _text("Only the total: 12 apps."):
            yield event

    cs = _computer_session(sdir, _stream_fn)
    huds, _ends = _record(cs)

    async def _steer_soon() -> None:
        await asyncio.sleep(0.2)
        cs.steer("Actually just tell me the total.")
        steered.set()

    try:
        steer_task = asyncio.create_task(_steer_soon())
        await cs.prompt("List every open app with its windows.")
        await steer_task
        finals_at_return = [
            (h.generation, h.state, h.text)
            for h in huds
            if h.state in ("done", "delegated", "error")
        ]
    finally:
        await cs.dispose()
    assert cs.turn_generation == 2
    assert finals_at_return == [(2, "done", "Only the total: 12 apps.")]


def _timed(fn: Any, arg: str) -> float:
    started = time.perf_counter()
    fn(arg)
    return time.perf_counter() - started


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
