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
from local_operator.redaction_shapes import REDACTION_MARKER
from local_operator.session.transcript import Transcript
from local_operator.variables import VariableStore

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
    # Scripted turns need no desktop status probe or background prewarm.
    monkeypatch.setattr("local_operator.computer_use.session.DesktopContextCache", lambda **_: None)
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
    events: list[Any] = []
    cs.subscribe(events.append)
    huds, ends = _record(cs)
    try:
        await cs.prompt("How many of those apps have at least one window?")
        states_at_return = [h.state for h in huds]
    finally:
        await cs.dispose()

    _assert_settled(events, "complete")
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
        ("`literal` \ue0000\ue001", "literal 0"),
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
@pytest.mark.parametrize(
    ("prefix", "separator"), [("", " "), (" ", " "), ("\n", "\n"), ("\r\n", "\n")]
)
async def test_appended_card_is_settled_whole(
    isolated_env: Path, prefix: str, separator: str
) -> None:
    """An ``append`` card settles with everything it showed, not its last piece."""
    sdir = isolated_env / "sessions" / "hudappend01"
    sdir.mkdir(parents=True)
    script = [
        _tool_call("c1", "computer_hud", {"text": "Safari: 3 tabs."}),
        _tool_call("c2", "computer_hud", {"text": prefix + "Notes: 1 window.", "mode": "append"}),
        _text("Done."),
    ]
    cs = _computer_session(sdir, _scripted_stream(script))
    huds, _ends = _record(cs)
    try:
        await cs.prompt("Summarize the open apps.")
    finally:
        await cs.dispose()
    done = [h.text for h in huds if h.state == "done"]
    assert done == [f"Safari: 3 tabs.{separator}Notes: 1 window."]


@pytest.mark.asyncio()
@pytest.mark.parametrize("state", ["ack", "thinking", "acting", "answering"])
async def test_settle_only_answering_content_once(isolated_env: Path, state: str) -> None:
    sdir = isolated_env / "sessions" / "hudstate0001"
    sdir.mkdir(parents=True)
    text = "Use `__name__` here." if state == "answering" else "Checking…"
    script = [
        _tool_call("c1", "computer_hud", {"text": text, "state": state}),
        _text("**7** windows are open."),
    ]
    cs = _computer_session(sdir, _scripted_stream(script))
    huds, _ends = _record(cs)
    try:
        await cs.prompt("How many windows?")
    finally:
        await cs.dispose()
    expected = "Use __name__ here." if state == "answering" else "7 windows are open."
    assert [h.text for h in huds if h.state == "done"] == [expected]


@pytest.mark.asyncio()
async def test_redact_before_lossy_markdown_window(isolated_env: Path) -> None:
    sdir = isolated_env / "sessions" / "hudsecret001"
    sdir.mkdir(parents=True)
    cs = _computer_session(sdir, _scripted_stream([]))
    try:
        known = "Plum-Orbit-7741-Quartz-Saddle"
        long_known = "Ocean-Delta-" + "x" * 1600
        cs._variables = VariableStore(env={})
        cs._variables.register_redaction(known)
        cs._variables.register_redaction(long_known)
        # Dropping the URLs moves the edge of the raw window into the painted body.
        links = "[PR](https://example.org/" + "x" * 350 + ") "
        for value in (known, long_known, "ghp_" + "Q7a" * 12, "github_pat_" + "U2g" * 28):
            for delimiter in ("", "`"):
                prefix = (links * 10).ljust(2 * HUD_TEXT_MAX_CHARS - 16) + delimiter
                raw = prefix + value + delimiter + " tail"
                event = cs._build_hud_display(text=raw, state="done")
                assert value[:6] not in event.text
                assert event.text.startswith("PR PR")
                assert len(event.text) <= HUD_TEXT_MAX_CHARS
        # Normalization can assemble a value that the raw pass could not see.
        for raw, needle in (
            (known.replace("Orbit", "**Orbit**"), "Plum-Orbit"),
            ("ghp_`Q7a`" + "Q7a" * 11, "ghp_"),
        ):
            card = cs._build_hud_display(text=raw, step=raw)
            assert needle not in card.text and needle not in (card.step or "")
            assert REDACTION_MARKER in card.text
        # A registered spelling can span even the outer cut at a space.
        spaced = "Canary-Cedar " + "blah " * HUD_TEXT_MAX_CHARS
        cs._variables.register_redaction(spaced)
        card = cs._build_hud_display(text=links * 10 + spaced)
        assert "Canary-Cedar" not in card.text

        # Desktop bounds each append and ellipsizes overflow. Recheck the
        # join before cutting: neither half alone contains the known value.
        cs._variables.register_redaction("Summer Atlas")
        cs._build_hud_display(text="a" * (HUD_TEXT_MAX_CHARS - 7) + " Summer")
        cs._build_hud_display(text="Atlas and more.", mode="append")
        assert cs._turn_s2_card is not None
        body = cs._turn_s2_card.text
        assert len(body) == HUD_TEXT_MAX_CHARS and body.endswith("...")
        assert "Sum" not in body
    finally:
        await cs.dispose()


@pytest.mark.asyncio()
async def test_mask_conflicting_views_and_the_live_append(isolated_env: Path) -> None:
    sdir = isolated_env / "sessions" / "hudmasked001"
    sdir.mkdir(parents=True)
    prefix, suffix = "ghp_" + "Q9b" * 8, "X73CloudNine"
    script = [
        _tool_call("c1", "computer_hud", {"text": "Summer"}),
        _tool_call("c2", "computer_hud", {"text": "Atlas", "mode": "append"}),
        _text("Shown."),
        _text(prefix + f"`{suffix}`"),
        _tool_call("c3", "computer_hud", {"text": prefix + f"**{suffix}**"}),
        _text("Shown."),
    ]
    cs = _computer_session(sdir, _scripted_stream(script))
    cs._variables = VariableStore(env={})
    cs._variables.register_redaction("Summer Atlas")
    cs._variables.register_redaction(prefix + suffix)
    huds, _ = _record(cs)
    try:
        for _i in range(3):
            await cs.prompt("Show the answer.")
        updates = [h for h in huds if h.source == "system2"]
        assert [(h.text, h.mode) for h in updates[:3]] == [
            ("Summer", "replace"),
            (REDACTION_MARKER, "replace"),
            (REDACTION_MARKER, "replace"),
        ]
        assert len(updates[3:]) == 3
        assert all(suffix not in h.text and REDACTION_MARKER in h.text for h in updates[3:])
        assert (
            suffix
            not in cs._build_hud_display(text=prefix + f"[{suffix}](https://example.test)").text
        )
        # URL collapse makes the old outer boundary visible. The space
        # is a raw word boundary but splits the *normalized* known value.
        links = ("[PR](https://example.org/" + "x" * 350 + ") ") * 15
        for edge in (5700, 6000):
            raw = links.ljust(edge - len("**Summer**")) + "**Summer** Atlas tail"
            body = cs._build_hud_display(text=raw).text
            assert "Summer" not in body and REDACTION_MARKER in body
            if edge == 5700:
                assert body.startswith("PR PR")
    finally:
        await cs.dispose()


@pytest.mark.asyncio()
async def test_exhausted_output_limit_is_not_a_deliberate_stop(isolated_env: Path) -> None:
    sdir = isolated_env / "sessions" / "hudcutoff001"
    sdir.mkdir(parents=True)
    cut = [StreamStartEvent(), StreamEndEvent(stop_reason="length")]
    cs = _computer_session(sdir, _scripted_stream([cut] * 15))
    events: list[Any] = []
    cs.subscribe(events.append)
    try:
        await cs.prompt("Count the apps.")
        end = next(e for e in events if isinstance(e, AgentEndEvent))
        assert end.cut_off_cause == "output-limit" and end.error and not end.aborted
        _assert_settled(events, "complete")
        assert [e.state for e in events if isinstance(e, ComputerHudDisplayEvent)] == [
            "ack",
            "error",
        ]
    finally:
        await cs.dispose()


@pytest.mark.asyncio()
@pytest.mark.parametrize("boundary", ["snapshot", "tool", "compact", "agent_end", "marker"])
async def test_steer_is_owned_only_by_the_run_that_consumes_it(
    isolated_env: Path, boundary: str
) -> None:
    """The last drain may be behind us: the real consumer is then a wake."""
    sdir = isolated_env / "sessions" / "hudhandoff01"
    sdir.mkdir(parents=True)
    entered, resume = asyncio.Event(), asyncio.Event()
    fresh_end, settled = asyncio.Event(), asyncio.Event()
    correction = "Only the final count."
    requests: list[list[str]] = []
    events: list[Any] = []

    async def _stream(request: Any, signal: Any = None) -> Any:
        # The turn bus appends an ephemeral user-role context block after
        # the delivered steer. It is not a second user instruction.
        users = [m.text for m in request.messages if m.role == "user" and not m._ephemeral]
        requests.append(users)
        if users and users[-1] == correction:
            reply = _text("Fresh: five.")
        elif boundary == "tool":
            reply = _tool_call("old", "computer_hud", {"text": "Old: seven.", "state": "done"})
        else:
            reply = _text("Old: seven.")
        for event in reply:
            yield event

    async def _pause() -> None:
        if not entered.is_set():
            entered.set()
            await resume.wait()

    async def _observer(ev: Any) -> None:
        if (
            (boundary == "tool" and ev.type == "message_end" and ev.message.tool_calls)
            or (boundary == "marker" and ev.type == "computer_turn_settled")
            or (boundary == "agent_end" and isinstance(ev, AgentEndEvent))
        ):
            await _pause()
        events.append(ev)
        if isinstance(ev, AgentEndEvent) and any(
            getattr(m, "text", "") == "Fresh: five." for m in ev.messages
        ):
            fresh_end.set()
        if ev.type == "computer_turn_settled" and ev.generation == 2:
            settled.set()

    cs = _computer_session(sdir, _stream)
    cs.subscribe(_observer)
    if boundary == "compact":
        cs._maybe_compact = _pause  # type: ignore[method-assign]
    if boundary == "snapshot":
        from unittest.mock import AsyncMock, MagicMock

        cache = MagicMock()
        cache.peek.return_value = None

        async def _snapshot(**kwargs: Any) -> Any:
            await _pause()
            return MagicMock(app_name=None, aida_name=None, companion_available=False)

        cache.snapshot = _snapshot
        cache.aclose = AsyncMock()
        cache.prewarm = AsyncMock()
        cs._desktop_context_cache = cache
    task = asyncio.create_task(cs.prompt("How many windows?", input_surface="desktop"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=10)
        cs.steer(correction, input_surface="desktop", input_mode="dictated")
        if boundary == "snapshot":
            # The wake owns the lock while the original prologue resumes.
            await asyncio.wait_for(fresh_end.wait(), timeout=10)
        resume.set()
        await task
        await asyncio.wait_for(settled.wait(), timeout=10)
        assert requests[-1][-1] == correction
        ack = next(e for e in events if getattr(e, "await_settlement", False) and e.generation == 2)
        second = [
            e for e in events if getattr(e, "turn_id", None) == ack.turn_id and e.generation == 2
        ]
        assert [(e.state, e.text) for e in second if isinstance(e, ComputerHudDisplayEvent)] == [
            ("ack", ""),
            ("done", "Fresh: five."),
        ]
        assert [e.outcome for e in second if e.type == "computer_turn_settled"] == ["complete"]
        assert second[-1].type == "computer_turn_settled"
        assert events.index(second[-2]) > next(
            i for i, ev in enumerate(events) if ev.type == "steering_delivered"
        )
    finally:
        resume.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await cs.dispose()


@pytest.mark.asyncio()
async def test_steered_turn_ends_with_exactly_one_final_card(isolated_env: Path) -> None:
    """Minor: a steer mid-turn moves the generation; the continuation still
    ends with ONE final card, at the new generation, and the superseded
    generation gets none."""
    sdir = isolated_env / "sessions" / "hudsteer0001"
    sdir.mkdir(parents=True)
    started, steered = asyncio.Event(), asyncio.Event()
    calls = 0

    async def _stream_fn(request: Any, signal: Any = None) -> Any:
        nonlocal calls
        del signal
        calls += 1
        if calls == 1:
            # A slow first answer, superseded by the steer before it finishes.
            yield StreamStartEvent()
            started.set()
            await steered.wait()
            yield StreamTextDelta(delta="Stale answer.")
            yield StreamEndEvent(stop_reason="stop")
            return
        for event in _text("Only the total: 12 apps."):
            yield event

    cs = _computer_session(sdir, _stream_fn)
    huds, _ends = _record(cs)
    events: list[Any] = []
    cs.subscribe(events.append)

    async def _steer_soon() -> None:
        await started.wait()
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
    _assert_settled(events, "complete", generations=(1, 2))


def _assert_settled(
    events: list[Any], outcome: str, *, generations: tuple[int, ...] = (1,)
) -> None:
    hud = [ev for ev in events if isinstance(ev, ComputerHudDisplayEvent)]
    acks = [ev for ev in hud if ev.await_settlement]
    assert tuple(ev.generation for ev in acks) == generations
    assert all(ev.source == "system1" and ev.state == "ack" for ev in acks)
    assert acks[0].turn_id and all(ev.turn_id == acks[0].turn_id for ev in hud)
    markers = [ev for ev in events if ev.type == "computer_turn_settled"]
    assert [(ev.turn_id, ev.generation, ev.outcome) for ev in markers] == [
        (acks[-1].turn_id, generations[-1], outcome)
    ]
    assert events.index(markers[0]) > max(
        i for i, ev in enumerate(events) if ev.type in {"computer_hud_display", "agent_end"}
    )


@pytest.mark.asyncio()
async def test_settlement_follows_even_deferred_terminal_tool_delivery(isolated_env: Path) -> None:
    sdir = isolated_env / "sessions" / "huddefer0001"
    sdir.mkdir(parents=True)
    script = [
        _tool_call("c1", "computer_hud", {"text": "7 apps.", "state": "done"}),
        _text("Shown."),
    ]
    cs = _computer_session(sdir, _scripted_stream(script))
    events: list[Any] = []
    ended = asyncio.Event()

    async def _slow_subscriber(ev: Any) -> None:
        if isinstance(ev, ComputerHudDisplayEvent) and ev.state == "done":
            # A slow async observer of the nowait card overlaps the next model step.
            await ended.wait()
        if isinstance(ev, AgentEndEvent):
            ended.set()
        events.append(ev)

    cs.subscribe(_slow_subscriber)
    try:
        await cs.prompt("List apps.")
        _assert_settled(events, "complete")
        assert [e.text for e in events if getattr(e, "state", None) == "done"] == ["7 apps."]
    finally:
        await cs.dispose()


@pytest.mark.asyncio()
@pytest.mark.parametrize("mode", ["abort", "cancel", "exception", "bypass"])
async def test_settlement_non_success_paths(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    sdir = isolated_env / "sessions" / "hudstops0001"
    sdir.mkdir(parents=True)

    async def _stream(request: Any, signal: Any = None) -> Any:
        yield StreamStartEvent()
        if mode == "abort":
            cs.abort()
        yield StreamEndEvent(stop_reason="stop")

    cs = _computer_session(sdir, _stream)
    events: list[Any] = []
    cs.subscribe(events.append)
    try:
        if mode in {"cancel", "exception"}:

            def _fail() -> None:
                if mode == "cancel":
                    raise asyncio.CancelledError()
                raise RuntimeError("tier failure after ack")

            monkeypatch.setattr(cs, "resolve_model_tiers", _fail)
            with pytest.raises(asyncio.CancelledError if mode == "cancel" else RuntimeError):
                await cs.prompt("How many apps?")
        else:
            await cs.prompt("How many apps?", harness_injected=mode == "bypass")
        if mode == "bypass":
            assert not any(ev.type.startswith("computer_") for ev in events)
            return
        _assert_settled(events, "complete" if mode == "exception" else "stopped")
        states = [e.state for e in events if isinstance(e, ComputerHudDisplayEvent)]
        assert states == (["ack", "error"] if mode == "exception" else ["ack"])
    finally:
        await cs.dispose()


@pytest.mark.asyncio()
@pytest.mark.parametrize("dispose", [False, True])
async def test_superseded_finalizer_cannot_settle_a_new_turn(
    isolated_env: Path, dispose: bool
) -> None:
    sdir = isolated_env / "sessions" / "hudfence0001"
    sdir.mkdir(parents=True)
    cs = _computer_session(sdir, _scripted_stream([_text("First."), _text("Second.")]))
    entered, release = asyncio.Event(), asyncio.Event()
    events: list[Any] = []

    async def _observer(ev: Any) -> None:
        events.append(ev)
        if isinstance(ev, ComputerHudDisplayEvent) and ev.text == "First.":
            entered.set()
            await release.wait()

    cs.subscribe(_observer)
    first = asyncio.create_task(cs.prompt("First question"))
    try:
        await entered.wait()
        if dispose:
            await cs.dispose()
        else:
            await cs.prompt("Next question")
    finally:
        release.set()
        await first
        await cs.dispose()
    markers = [e for e in events if e.type == "computer_turn_settled"]
    assert [e.generation for e in markers] == ([] if dispose else [2])


@pytest.mark.asyncio()
async def test_stopped_superseded_turn_withdraws_pending_steer_ack(isolated_env: Path) -> None:
    """A steer ACK whose consuming turn never ran is settled when that turn ends stopped.

    ``steer()`` mints a new turn token and one settlement promise (``ack`` with
    ``await_settlement=True``). If the superseded turn then stops before any
    pipeline drains the queued row, nothing else would ever emit the matching
    ``computer_turn_settled``: the companion card stays on "Updating…" forever.
    """
    sdir = isolated_env / "sessions" / "hudwithdraw1"
    sdir.mkdir(parents=True)
    entered, resume = asyncio.Event(), asyncio.Event()
    correction = "Only the final count."
    requests: list[list[str]] = []
    events: list[Any] = []

    async def _stream(request: Any, signal: Any = None) -> Any:
        # The turn bus appends an ephemeral user-role context block after
        # the delivered steer. It is not a second user instruction.
        users = [m.text for m in request.messages if m.role == "user" and not m._ephemeral]
        requests.append(users)
        reply = _text("Fresh: five.") if users and users[-1] == correction else _text("Old: seven.")
        for event in reply:
            yield event

    async def _observer(ev: Any) -> None:
        if isinstance(ev, AgentEndEvent) and not entered.is_set():
            entered.set()
            await resume.wait()
        events.append(ev)

    cs = _computer_session(sdir, _stream)
    cs.subscribe(_observer)
    task = asyncio.create_task(cs.prompt("How many windows?", input_surface="desktop"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=10)
        cs.steer(correction, input_surface="desktop", input_mode="dictated")
        cs.abort("interrupted")
        resume.set()
        await task
        # The superseded turn's end withdrew the promise before the wake ran.
        markers = [
            e
            for e in events
            if getattr(e, "type", "") == "computer_turn_settled" and e.generation == 2
        ]
        assert [m.outcome for m in markers] == ["stopped"]
        ack = next(e for e in events if getattr(e, "await_settlement", False) and e.generation == 2)
        assert (markers[0].turn_id, markers[0].generation) == (ack.turn_id, ack.generation)
        # The queued row still reaches the wake; it is no longer claimed, so
        # the same generation is never settled a second time.
        for _ in range(250):
            if any(correction in users for users in requests):
                break
            await asyncio.sleep(0.02)
        assert any(correction in users for users in requests)
        await asyncio.sleep(0.1)
        assert [
            e.outcome
            for e in events
            if getattr(e, "type", "") == "computer_turn_settled" and e.generation == 2
        ] == ["stopped"]
    finally:
        resume.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await cs.dispose()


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
