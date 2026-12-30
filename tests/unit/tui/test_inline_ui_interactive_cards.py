"""Tests for ``inline-ui-v1`` interactive ``actions`` and ``preferences`` cards."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from rich.console import Console
from rich.text import Text

from local_operator.harness.types import (
    AskOption,
    AskQuestion,
    Message,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
)
from local_operator.i18n.text import active_locale, set_active_locale
from local_operator.session.attached import deserialize_event
from local_operator.session.inline_ui_text import (
    _ACTION_TARGETS,
    INLINE_UI_V1,
    project_inline_ui,
    terminal_inline_ui,
    terminal_inline_ui_overlay,
)
from local_operator.session.runtime.inline_ui_egress import InlineUiEvents
from local_operator.tui.app import OperatorApp
from local_operator.tui.theme import contrast, current_theme, semantic_color
from local_operator.tui.widgets.assistant import AssistantBlock
from tests.unit.session.test_session import wait_for
from tests.unit.tui.conftest import await_session_boot
from tests.unit.tui.test_app_pilot import FakeSession, _factory


def _fence(payload: dict[str, Any]) -> str:
    return f"Here are next steps:\n\n```lop-ui\n{json.dumps(payload)}\n```\n"


def _project(source: str) -> dict[str, Any]:
    return dict(
        project_inline_ui(
            source,
            streaming=False,
            source_version=1,
            capabilities=frozenset({INLINE_UI_V1}),
        )
    )


def test_actions_card_accepts_all_allowlisted_targets_and_prompts() -> None:
    targets = sorted(_ACTION_TARGETS)
    assert len(targets) == 19
    # Validate every allowlisted target in batches of <= 8 items.
    for start in range(0, len(targets), 8):
        batch = targets[start : start + 8]
        card = {
            "type": "actions",
            "title": "Quick navigation",
            "description": "Jump straight to a section.",
            "items": [
                {"label": f"Open {t}", "description": f"Go to {t}", "target": t} for t in batch
            ],
        }
        projected = _project(_fence(card))
        widgets = projected["inline_ui"]["widgets"]
        assert len(widgets) == 1
        widget = widgets[0]["payload"]
        assert widget["type"] == "actions"
        assert [item["target"] for item in widget["items"]] == batch

    prompt_card = {
        "type": "actions",
        "title": "Starter prompts",
        "items": [
            {"label": "Connect plugins", "prompt": "Help me connect my daily tools"},
            {"label": "Import chats", "target": "settings:imports"},
        ],
    }
    text = terminal_inline_ui(_fence(prompt_card), streaming=False)
    assert "**Starter prompts**" in text
    assert "**Connect plugins**" in text
    assert '(reply: "Help me connect my daily tools")' in text
    assert "(Desktop: Settings → Imports)" in text
    assert "(open settings > imports)" not in text

    top_level_card = {
        "type": "actions",
        "title": "Desktop views",
        "items": [
            {"label": "Browse agents", "target": "agents"},
            {"label": "Open Agent Hub", "target": "agent-hub"},
        ],
    }
    top_text = terminal_inline_ui(_fence(top_level_card), streaming=False)
    assert "(Desktop: Agents)" in top_text
    assert "(Desktop: Agent Hub)" in top_text


@pytest.mark.parametrize(
    "bad_card",
    [
        {
            "type": "actions",
            "title": "Bad target",
            "items": [{"label": "Evil", "target": "https://x"}],
        },
        {
            "type": "actions",
            "title": "Extra top field",
            "extra": "nope",
            "items": [{"label": "Agents", "target": "agents"}],
        },
        {
            "type": "actions",
            "title": "Extra item field",
            "items": [{"label": "Agents", "target": "agents", "extra": "nope"}],
        },
        {
            "type": "actions",
            "title": "Both",
            "items": [{"label": "Both", "target": "agents", "prompt": "hi"}],
        },
        {"type": "actions", "title": "Neither", "items": [{"label": "Nothing"}]},
        {"type": "actions", "title": "Empty", "items": []},
        {
            "type": "actions",
            "title": "Too many",
            "items": [{"label": f"Item {i}", "prompt": f"p{i}"} for i in range(9)],
        },
    ],
)
def test_actions_card_rejects_malformed_shapes(bad_card: dict[str, Any]) -> None:
    projected = _project(_fence(bad_card))
    assert "inline_ui" not in projected


def test_preferences_card_validates_all_field_kinds_and_lowers_to_terminal() -> None:
    card = {
        "type": "preferences",
        "title": "Personalize Local Operator",
        "description": "Tell me how you work so I can save it to global memory.",
        "submitLabel": "Save preferences",
        "fields": [
            {
                "id": "role",
                "label": "Role or main focus",
                "kind": "text",
                "placeholder": "e.g. Staff engineer",
                "default": "Engineer",
            },
            {
                "id": "style",
                "label": "Response style",
                "kind": "single",
                "options": ["Concise", "Detailed"],
                "default": "Concise",
            },
            {
                "id": "tools",
                "label": "Daily tools",
                "kind": "multi",
                "options": ["GitHub", "Linear", "Slack"],
                "default": ["GitHub", "Slack"],
            },
        ],
    }
    projected = _project(_fence(card))
    widgets = projected["inline_ui"]["widgets"]
    assert len(widgets) == 1
    widget = widgets[0]["payload"]
    assert widget["type"] == "preferences"
    assert widget["submitLabel"] == "Save preferences"
    assert [f["id"] for f in widget["fields"]] == ["role", "style", "tools"]

    rendered = terminal_inline_ui(_fence(card), streaming=False)
    assert "**Personalize Local Operator**" in rendered
    assert "**Role or main focus** (e.g. Staff engineer; default: Engineer)" in rendered
    assert "**Response style:** Concise, Detailed (default: Concise)" in rendered
    assert "**Daily tools:** GitHub, Linear, Slack (default: GitHub, Slack)" in rendered

    punctuated = {
        "type": "preferences",
        "title": "Quick check",
        "fields": [
            {
                "id": "q1",
                "label": "How should I reply?",
                "kind": "single",
                "options": ["Brief", "Detailed"],
            },
            {
                "id": "q2",
                "label": "Pick a tone:",
                "kind": "single",
                "options": ["Warm", "Neutral"],
            },
            {
                "id": "q3",
                "label": "Ready to start!",
                "kind": "single",
                "options": ["Yes", "Later"],
            },
        ],
    }
    punct_rendered = terminal_inline_ui(_fence(punctuated), streaming=False)
    # Trailing punctuation stays inside the bold label, unescaped.
    assert "**How should I reply?** Brief, Detailed" in punct_rendered
    assert "**Pick a tone:** Warm, Neutral" in punct_rendered
    assert "**Ready to start!** Yes, Later" in punct_rendered
    assert "How should I reply?:**" not in punct_rendered
    assert "Ready to start!:**" not in punct_rendered


@pytest.mark.parametrize(
    "bad_card",
    [
        {"type": "preferences", "title": "Empty", "fields": []},
        {
            "type": "preferences",
            "title": "Duplicate id",
            "fields": [
                {"id": "x", "label": "A", "kind": "text"},
                {"id": "x", "label": "B", "kind": "text"},
            ],
        },
        {
            "type": "preferences",
            "title": "Text with options",
            "fields": [{"id": "a", "label": "A", "kind": "text", "options": ["1", "2"]}],
        },
        {
            "type": "preferences",
            "title": "Too few options",
            "fields": [{"id": "a", "label": "A", "kind": "single", "options": ["only-one"]}],
        },
        {
            "type": "preferences",
            "title": "Single bad default",
            "fields": [
                {
                    "id": "a",
                    "label": "A",
                    "kind": "single",
                    "options": ["One", "Two"],
                    "default": "Three",
                }
            ],
        },
        {
            "type": "preferences",
            "title": "Multi bad default",
            "fields": [
                {
                    "id": "a",
                    "label": "A",
                    "kind": "multi",
                    "options": ["One", "Two"],
                    "default": ["One", "Three"],
                }
            ],
        },
        {
            "type": "preferences",
            "title": "Duplicate id with whitespace",
            "fields": [
                {"id": "x", "label": "A", "kind": "text"},
                {"id": " x ", "label": "B", "kind": "text"},
            ],
        },
        {
            "type": "preferences",
            "title": "Duplicate single options",
            "fields": [
                {"id": "a", "label": "A", "kind": "single", "options": ["One", "One"]},
            ],
        },
        {
            "type": "preferences",
            "title": "Duplicate trimmed multi options",
            "fields": [
                {"id": "a", "label": "A", "kind": "multi", "options": ["One", " One "]},
            ],
        },
        {
            "type": "preferences",
            "title": "Duplicate multi defaults",
            "fields": [
                {
                    "id": "a",
                    "label": "A",
                    "kind": "multi",
                    "options": ["One", "Two"],
                    "default": ["One", "One"],
                }
            ],
        },
        {
            "type": "preferences",
            "title": "Oversized multi defaults",
            "fields": [
                {
                    "id": "a",
                    "label": "A",
                    "kind": "multi",
                    "options": ["One", "Two"],
                    "default": ["One", "Two", "One"],
                }
            ],
        },
        {
            "type": "preferences",
            "title": "Too many fields",
            "fields": [{"id": f"f{i}", "label": f"F{i}", "kind": "text"} for i in range(7)],
        },
    ],
)
def test_preferences_card_rejects_malformed_shapes(bad_card: dict[str, Any]) -> None:
    projected = _project(_fence(bad_card))
    assert "inline_ui" not in projected


@pytest.mark.parametrize(
    "reserved_id",
    [
        "__proto__",
        "constructor",
        "prototype",
        "toString",
        "toLocaleString",
        "valueOf",
        "hasOwnProperty",
        "isPrototypeOf",
        "propertyIsEnumerable",
        "__defineGetter__",
        "__defineSetter__",
        "__lookupGetter__",
        "__lookupSetter__",
        " __proto__ ",
        " constructor ",
    ],
)
def test_preferences_card_rejects_reserved_js_prototype_field_ids(reserved_id: str) -> None:
    card = {
        "type": "preferences",
        "title": "Prototype collision",
        "fields": [{"id": reserved_id, "label": "Injected", "kind": "text"}],
    }
    projected = _project(_fence(card))
    assert "inline_ui" not in projected


_ACTIONS = {
    "type": "actions",
    "title": "Next steps",
    "items": [
        {"label": "Imports", "target": "settings:imports"},
        {"label": "Start a fresh chat", "prompt": "/new"},
        {"label": "Check status", "prompt": "! status"},
    ],
}
_PREFS = {
    "type": "preferences",
    "title": "Weekly digest",
    "fields": [
        {"id": "mode", "kind": "single", "label": "Style", "options": ["Brief", "Long"]},
        {
            "id": "days",
            "kind": "multi",
            "label": "Days",
            "options": ["Mon", "Wed", "Fri"],
        },
        {"id": "memo", "kind": "text", "label": "Notes"},
    ],
}


def _marked(*cards: dict[str, Any]) -> Message:
    message = Message.assistant("\n".join(_fence(card) for card in cards))
    message._inline_ui_source_version = 1
    return message


def _emit(session: FakeSession, message: Message) -> None:
    session.emit(MessageStartEvent(message=message))
    session.emit(MessageEndEvent(message=message))


def test_reply_collection_rejects_partial_stale_and_malformed_overlays() -> None:
    cards: list[dict[str, Any]] = []
    source = _fence(_ACTIONS)
    terminal_inline_ui(source, streaming=True, replies=cards)
    assert not cards
    for unsafe in ("\x1b[31m", "\u202e", "\ud800"):
        card = {**_ACTIONS, "items": [{"label": "Unsafe", "prompt": "try" + unsafe}]}
        prose = terminal_inline_ui(_fence(card), streaming=False, replies=cards)
        assert "Unsafe" in prose and unsafe not in prose and not cards
    message = _marked(_ACTIONS)
    wire = InlineUiEvents(sidecars=True).dump(MessageEndEvent(message=message))
    envelope = wire["inline_ui"]
    row = envelope["messages"][message.id]
    basis = row["text"]
    for bad in [None, True, 2]:
        terminal_inline_ui_overlay(basis, message.id, {**envelope, "version": bad}, replies=cards)
        assert not cards
    terminal_inline_ui_overlay("changed", message.id, envelope, replies=cards)
    assert not cards
    row["widgets"].append({"offset": 1, "payload": _PREFS})  # non-monotone offset
    assert terminal_inline_ui_overlay(basis, message.id, envelope, replies=cards) == basis
    assert not cards


@pytest.mark.asyncio
async def test_suggestions_are_editable_plain_messages_and_preserve_the_primary_draft() -> None:
    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await await_session_boot(app)
        editor = app._editor()
        bar = app._inline_replies
        await pilot.press("a", "1")
        _emit(session, _marked(_ACTIONS, _PREFS))
        await wait_for(lambda: len(bar.sheets) == 2, timeout=10)
        assert app.focused is editor
        await pilot.press("2", "left", "shift+left")
        selection = editor.selection
        assert editor.text == "a12" and selection.start != selection.end
        await pilot.press("f3", "1", "1")
        assert app.focused is bar.buffer and bar.buffer.text == "/new"
        await pilot.press("1", "2", "f3")
        assert editor.text == "a12" and editor.selection == selection
        assert app.focused is editor and session.prompts == []
        await pilot.press("f3", "1", "1")
        assert bar.buffer.text == "/new12"
        await pilot.press("backspace", "backspace", "enter")
        await wait_for(lambda: bool(session.prompts), timeout=10)
        assert session.prompts == ["/new"] and not session.shell_records
        assert app.focused is editor and editor.text == "a12" and editor.selection == selection
        assert [sheet.card["title"] for sheet in bar.sheets] == ["Weekly digest"]
        assert app.screen.virtual_size == app.screen.size


@pytest.mark.asyncio
async def test_recalled_reply_stays_literal_across_busy_and_idle_resends() -> None:
    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    actions = {**_ACTIONS, "items": [*_ACTIONS["items"], {"label": "Usage", "prompt": "/usage"}]}
    async with app.run_test(size=(80, 24)) as pilot:
        await await_session_boot(app)
        bar, editor = app._inline_replies, app._editor()
        _emit(session, _marked(actions, _PREFS))
        await wait_for(lambda: len(bar.sheets) == 2, timeout=10)
        session.streaming = True
        await pilot.press("f3", "1", "3", "enter")
        assert [msg.text for msg in session.queued_steering()] == ["/usage"]
        assert not session.prompts and app.focused is editor
        await pilot.press("escape")
        assert not session.queued_steering() and not editor.picker.is_open() and not editor.text
        assert app.focused is bar.buffer and bar.mode == "prompt" and bar.buffer.text == "/usage"
        await pilot.press("7", "enter")
        assert [msg.text for msg in session.queued_steering()] == ["/usage7"]
        session.streaming = False
        await pilot.press("escape")
        assert bar.buffer.text == "/usage7" and app.focused is bar.buffer
        assert not editor.picker.is_open() and not editor.text and not session.queued_steering()
        await pilot.press("backspace", "enter")
        await wait_for(lambda: bool(session.prompts), timeout=10)
        assert session.prompts == ["/usage"] and not session.shell_records
        assert app.focused is editor and not editor.text
        # A subsequently typed steer still comes back through the usual Editor.
        session.streaming = True
        await pilot.press("h", "i", "enter", "escape")
        assert editor.text == "hi" and app.focused is editor and not session.queued_steering()


@pytest.mark.asyncio
async def test_undeliverable_reply_returns_to_its_sheet_without_retargeting_typing() -> None:
    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(80, 24)) as pilot:
        await await_session_boot(app)
        bar, editor = app._inline_replies, app._editor()
        _emit(session, _marked(_ACTIONS))
        await wait_for(lambda: bar.display, timeout=10)
        session.streaming = True
        await pilot.press("f3", "2", "7", "enter", "d", "1", "shift+left")
        draft = editor.text, editor.selection
        (queued,) = session.queued_steering()
        assert queued.text == "! status7" and session.recall_steering(queued)
        app._on_steer_undeliverable(session, queued.id)
        await pilot.pause()
        assert bar.display and app.focused is editor and not app._interaction.unsent
        assert (editor.text, editor.selection) == draft
        session.streaming = False
        await pilot.press("f3", "2")
        assert bar.buffer.text == "! status7" and not session.prompts
        await pilot.press("enter")
        await wait_for(lambda: bool(session.prompts), timeout=10)
        assert session.prompts == ["! status7"] and not session.shell_records
        assert (editor.text, editor.selection) == draft


@pytest.mark.asyncio
async def test_preference_recall_reopens_review_and_escape_edits_the_last_field() -> None:
    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(80, 24)) as pilot:
        await await_session_boot(app)
        bar = app._inline_replies
        _emit(session, _marked({**_PREFS, "title": "/usage"}))
        await wait_for(lambda: bar.display, timeout=10)
        session.streaming = True
        await pilot.press("f3", "1", "tab", "tab", "7", "tab", "enter", "escape")
        assert app.focused is bar.buffer and bar.mode == "review" and bar.buffer.read_only
        assert bar.buffer.text == "/usage:\n- Style: Brief\n- Notes: 7"
        assert not session.queued_steering() and not session.prompts and not app._editor().text
        session.streaming = False
        await pilot.press("escape", "8", "tab")
        assert not session.prompts
        await pilot.press("enter")
        await wait_for(lambda: bool(session.prompts), timeout=10)
        assert session.prompts == ["/usage:\n- Style: Brief\n- Notes: 78"]


@pytest.mark.asyncio
async def test_compaction_handoff_never_promotes_a_reply_to_a_command() -> None:
    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(80, 24)) as pilot:
        await await_session_boot(app)
        _emit(session, _marked(_ACTIONS))
        await wait_for(lambda: app._inline_replies.display, timeout=10)
        app._compacting = True
        await pilot.press("f3", "1", "enter")
        assert app._prompt_held_for_compaction == "/new"
        await app._reload_session()
        await pilot.pause()
        assert not app._editor().text and not app._editor().picker.is_open()
        assert not session.prompts and not app._prompt_held_for_compaction


@pytest.mark.asyncio
async def test_spooled_reply_withdrawal_keeps_the_literal_document() -> None:
    from tests.unit.tui.test_retiring_refusal import _queued_session, _spool_row

    session = _queued_session()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(80, 24)) as pilot:
        await await_session_boot(app)
        bar = app._inline_replies
        _emit(session, _marked(_ACTIONS))
        await wait_for(lambda: bar.display, timeout=10)
        await pilot.press("f3", "1", "enter")
        await wait_for(lambda: bool(app._interaction.turn.queued_prompts), timeout=10)
        _spool_row(app, session.queued_ids[-1], "/new")
        await pilot.press("escape")
        await wait_for(lambda: bar.buffer.has_focus, timeout=10)
        assert bar.buffer.text == "/new" and not app._editor().text
        assert not app._interaction.turn.queued_prompts and not app._editor().picker.is_open()
        await pilot.press("enter")
        await wait_for(lambda: len(session.prompts) == 2, timeout=10)
        assert session.prompts == ["/new", "/new"]


@pytest.mark.asyncio
async def test_edit_failed_reply_and_retry_while_busy_keep_the_same_document() -> None:
    from tests.unit.tui.test_send_failure_row import _dead_session

    session = _dead_session()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(80, 24)) as pilot:
        await await_session_boot(app)
        bar = app._inline_replies
        _emit(session, _marked(_ACTIONS))
        await wait_for(lambda: bar.display, timeout=10)
        await pilot.press("f3", "1", "enter")
        source = app._interaction
        await wait_for(lambda: bool(source.turn.failed_sends), timeout=10)
        app._edit_failed_send(source, source.turn.failed_sends[0])
        await pilot.pause()
        assert app.focused is bar.buffer and bar.buffer.text == "/new" and not app._editor().text
        await pilot.press("7", "enter")
        await wait_for(lambda: bool(source.turn.failed_sends), timeout=10)
        session.streaming = True
        app._resend_failed_send(source, source.turn.failed_sends[0])
        assert [msg.text for msg in session.queued_steering()] == ["/new7"]
        await pilot.press("escape")
        assert app.focused is bar.buffer and bar.buffer.text == "/new7" and not app._editor().text


@pytest.mark.asyncio
async def test_preferences_review_reopen_and_explicit_send_on_narrow_terminal() -> None:
    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(48, 22)) as pilot:
        await await_session_boot(app)
        bar = app._inline_replies
        _emit(session, _marked(_PREFS))
        await wait_for(lambda: bar.display, timeout=10)
        await pilot.press("f3", "1", "2", "tab", "1", "down", "space", "2", "3")
        assert bar.sheets[0].selected == {0: ["Long"], 1: ["Mon", "Fri"]}
        assert app.screen.virtual_size == app.screen.size
        assert not app.screen.show_vertical_scrollbar
        await pilot.press("f3", "f3", "tab", "tab", "1", "2", "tab")
        assert bar.buffer.text == "Weekly digest:\n- Style: Long\n- Days: Mon, Fri\n- Notes: 12"
        assert bar.buffer.read_only and not session.prompts
        await pilot.press("escape", "backspace", "backspace", "escape", "escape", "3")
        # Unauthored ordinals cannot open a free-text row on either picker.
        assert (
            bar.mode == "options" and bar.buffer.read_only and bar._choices() == ["Brief", "Long"]
        )
        await pilot.press("tab", "4")
        assert bar.mode == "options" and bar._choices() == ["Mon", "Wed", "Fri"]
        await pilot.press("tab")
        assert bar.mode == "text" and app.focused is bar.buffer and not bar.buffer.read_only
        await pilot.press("x", "9", "tab")
        assert not session.prompts
        expected = "Weekly digest:\n- Style: Long\n- Days: Mon, Fri\n- Notes: x9"
        assert bar.buffer.text == expected
        await pilot.press("enter")
        await wait_for(lambda: bool(session.prompts), timeout=10)
        assert session.prompts == [expected]
        assert app.focused is app._editor() and not bar.display


@pytest.mark.asyncio
async def test_choice_labels_are_not_localized_controls_even_when_selected_by_default() -> None:
    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    fields = [
        {**_PREFS["fields"][0], "options": ["Health", "Other"], "default": "Health"},
        {**_PREFS["fields"][1], "options": ["Mon", "Autre"], "default": ["Autre"]},
    ]
    async with app.run_test(size=(60, 20)) as pilot:
        await await_session_boot(app)
        bar = app._inline_replies
        _emit(session, _marked({**_PREFS, "fields": fields}))
        await wait_for(lambda: bar.display, timeout=10)
        locale, theme = active_locale(), current_theme()
        try:
            await pilot.press("f3", "2")
            assert bar.mode == "options" and "[✓] Other" in str(bar.content)
            set_active_locale("fr")
            assert active_locale() == "fr"
            await pilot.press("tab")
            assert bar._choices() == ["Mon", "Autre"] and "[✓] Autre" in str(bar.content)
            await pilot.press("2", "f3", "f3", "tab")
            assert bar.mode == "options" and "[✓]" not in str(bar.content)
            await pilot.press("1", "2")
            assert bar.buffer.read_only and bar.sheets[0].selected == {
                0: ["Other"],
                1: ["Mon", "Autre"],
            }
            # Measure the actual styled ordinals and checked text, not the
            # palette in isolation. The caret/check must survive both ramps.
            console = Console()
            for ramp in ("dark", "light"):
                app._apply_theme(ramp, preview=True)
                await pilot.press("up", "down")
                rows = bar.content
                assert isinstance(rows, Text) and "›  2  [✓] Autre" in rows.plain
                for token in ("1  [", "2  [", "Mon", "Autre"):
                    color = rows.get_style_at_offset(console, rows.plain.index(token)).color
                    assert (
                        color is not None and contrast(color.name, semantic_color("surface")) >= 4.5
                    )
            await pilot.press("tab")
            expected = "Weekly digest:\n- Style: Other\n- Days: Mon, Autre"
            assert bar.buffer.text == expected and not session.prompts
            await pilot.press("enter")
            await wait_for(lambda: bool(session.prompts), timeout=10)
            assert session.prompts == [expected]
        finally:
            set_active_locale(locale)
            app._apply_theme(theme, preview=True)


@pytest.mark.asyncio
async def test_defaults_are_visible_reviewed_and_stay_cleared_on_reopen() -> None:
    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(48, 22)) as pilot:
        await await_session_boot(app)
        bar = app._inline_replies
        fields = [
            {**item, "default": value}
            for item, value in zip(_PREFS["fields"], ["Long", ["Wed", "Fri"], "pm"], strict=True)
        ]
        _emit(session, _marked({**_PREFS, "fields": fields}))
        await wait_for(lambda: bar.display, timeout=10)
        await pilot.press("f3")
        assert "[✓] Long" in str(bar.content)
        await pilot.press("tab")
        assert "[✓] Wed" in str(bar.content) and "[✓] Fri" in str(bar.content)
        await pilot.press("tab")
        assert bar.buffer.text == "pm" and not bar.buffer.read_only
        await pilot.press("tab")
        assert bar.buffer.text == "Weekly digest:\n- Style: Long\n- Days: Wed, Fri\n- Notes: pm"
        assert bar.buffer.read_only and not session.prompts
        await pilot.press("f3", "f3", "2", "tab", "2", "3", "tab", "backspace", "backspace", "f3")
        assert bar.sheets[0].card["fields"] == fields
        await pilot.press("f3")
        assert "[✓]" not in str(bar.content)
        await pilot.press("tab")
        assert "[✓]" not in str(bar.content)
        await pilot.press("tab")
        assert bar.buffer.text == ""
        await pilot.press("a", "m", "tab")
        assert bar.buffer.text == "Weekly digest:\n- Notes: am" and not session.prompts
        await pilot.press("enter")
        await wait_for(lambda: bool(session.prompts), timeout=10)
        assert session.prompts == ["Weekly digest:\n- Notes: am"]


@pytest.mark.asyncio
async def test_only_settled_attested_assistant_cards_offer_replies_on_live_and_replay() -> None:
    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(80, 24)) as pilot:
        await await_session_boot(app)
        bar = app._inline_replies
        for message in [
            Message.assistant(_fence(_ACTIONS)),
            _marked({**_ACTIONS, "items": [{"label": "Desktop", "target": "agents"}]}),
            _marked({**_ACTIONS, "items": [{"label": "Bad", "prompt": "😄" * 129}]}),
            _marked({"type": "bar", "title": "Totals", "data": [["Early", 3]]}),
        ]:
            _emit(session, message)
        await pilot.pause()
        assert "Totals" in list(app.query(AssistantBlock))[-1].text()
        await pilot.press("f3", "2")
        assert not bar.display and app._editor().text == "2"
        message = _marked(_ACTIONS)
        owner = InlineUiEvents(sidecars=True)
        for event in (
            MessageStartEvent(message=message),
            MessageUpdateEvent(message=message, delta=message.text),
        ):
            session.emit(deserialize_event(owner.dump(event)))
        await wait_for(lambda: app._streaming_block is not None, timeout=10)
        assert not bar.display
        final = deserialize_event(owner.dump(MessageEndEvent(message=message)))
        assert isinstance(final, MessageEndEvent)
        session.emit(final)
        await wait_for(lambda: bar.display, timeout=10)
        await pilot.press("f3", "2", "enter")
        await wait_for(lambda: bool(session.prompts), timeout=10)
        assert session.prompts == ["! status"] and not session.shell_records
        app._project_settled_rows([_marked(_PREFS)])
        assert len(bar.sheets) == 1 and bar.sheets[0].card == _PREFS
        await pilot.press("f3", "1", "tab", "tab", "tab")
        assert bar.buffer.text == "Weekly digest:\n- Style: Brief"
        await pilot.press("f3")
        app._clear_transcript()
        app._project_settled_rows([final.message])
        assert len(bar.sheets) == 1 and bar.sheets[0].card == _ACTIONS
        assert app._editor().text == "2"
        _emit(session, _marked(_PREFS))
        await wait_for(lambda: len(bar.sheets) == 2, timeout=10)
        await pilot.press("f3")
        assert bar.mode == "list"
        app._clear_transcript()
        await pilot.pause()
        assert not bar.display and app.focused is app._editor()


@pytest.mark.asyncio
async def test_user_keymap_takes_precedence_and_card_is_still_reachable() -> None:
    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(80, 24)) as pilot:
        await await_session_boot(app)
        bar = app._inline_replies
        _emit(session, _marked(_PREFS))
        await wait_for(lambda: bar.display, timeout=10)
        app._apply_keymap({"keymap.toggle_sidebar": "f3"}, announce=False)
        assert bar.shortcut == "f2"
        await pilot.press("f2", "1", "f2")
        assert bar.sheets[0].selected == {0: ["Brief"]} and app.focused is app._editor()
        await pilot.click(bar)
        await pilot.pause()
        assert app.focused is bar.buffer and not session.prompts


@pytest.mark.asyncio
async def test_long_cards_keep_other_visible_and_empty_answers_unsent() -> None:
    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(40, 22)) as pilot:
        await await_session_boot(app)
        bar = app._inline_replies
        options = [f"Option {i} " + "x" * 190 for i in range(9)] + ["Other"]
        item = {"id": "id", "kind": "single", "label": "Question " * 24, "options": options}
        _emit(session, _marked({**_PREFS, "title": "Topic " * 40, "fields": [item]}))
        await wait_for(lambda: bar.display, timeout=10)
        await pilot.pause()
        assert bar.size.height == 1
        await pilot.press("f3", "up")
        assert bar.cursor == 9 and bar.size.height <= 1 + app.size.height // 4
        assert app.screen.virtual_size == app.screen.size
        await pilot.press("space")
        assert bar.mode == "options" and "[✓] Other" in str(bar.content)
        await pilot.press("enter", "tab")
        assert not session.prompts and bar.mode == "options"
        await pilot.press("0", "tab")
        assert bar.mode == "review" and bar.buffer.text.endswith(": Other")
        assert not session.prompts and app.screen.size == app.screen.virtual_size


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", ["ask", "approval"])
async def test_real_gate_preempts_open_reply_and_returns_to_draft(gate: str) -> None:
    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await await_session_boot(app)
        app._set_approve_all(False)
        app._approvals_default_auto = False
        bar = app._inline_replies
        _emit(session, _marked(_ACTIONS))
        await wait_for(lambda: bar.display, timeout=10)
        if gate == "ask":
            await pilot.press("x")
        await pilot.press("f3", "1", "3")
        assert bar.buffer.text == "/new3"
        if gate == "ask":
            question = AskQuestion(
                id="style",
                question="Which style?",
                options=[AskOption(label="Brief"), AskOption(label="Long")],
            )
            task = asyncio.create_task(app.request_user_choice([question]))
        else:
            task = asyncio.create_task(app.request_tool_approval("bash", "echo synthetic"))
        try:
            await wait_for(lambda: app._live_prompt() is not None, timeout=10)
            await pilot.pause()
            assert not bar.display and app.focused is bar.buffer
            await pilot.press("y", "enter")
            assert bar.buffer.text == "/new3y" and not task.done() and not session.prompts
            assert app._editor().text == ("x" if gate == "ask" else "")
            await pilot.press("tab", "f3")
            assert app.focused is app._live_prompt() and not task.done()
            await pilot.press("enter" if gate == "ask" else "n")
            async with asyncio.timeout(10):
                result = await task
            assert result == ({"style": ["Brief"]} if gate == "ask" else False)
            await wait_for(lambda: bar.display, timeout=10)
            await pilot.press("f3", "1")
            assert bar.buffer.text == "/new3y" and not session.prompts
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
