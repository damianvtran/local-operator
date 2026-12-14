"""Tests for ``inline-ui-v1`` interactive ``actions`` and ``preferences`` cards."""

from __future__ import annotations

import json
from typing import Any

import pytest

from local_operator.session.inline_ui_text import (
    _ACTION_TARGETS,
    INLINE_UI_V1,
    project_inline_ui,
    terminal_inline_ui,
)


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
    assert "**Role or main focus** (e&#46;g&#46; Staff engineer; default: Engineer)" in rendered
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
    assert "**How should I reply&#63;** Brief, Detailed" in punct_rendered
    assert "**Pick a tone&#58;** Warm, Neutral" in punct_rendered
    assert "**Ready to start&#33;** Yes, Later" in punct_rendered
    assert "&#63;:**" not in punct_rendered
    assert "&#58;:**" not in punct_rendered
    assert "&#33;:**" not in punct_rendered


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
