"""Contract and real Textual assistant-frame coverage for inline UI fallback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from markdown_it import MarkdownIt
from rich.console import Console

from local_operator.session.inline_ui_text import (
    INLINE_UI_PROVIDER_LOGIN_V1,
    INLINE_UI_V1,
    _decode,
    project_inline_ui,
    terminal_inline_ui,
)
from local_operator.tui.widgets.assistant import AssistantBlock, _markdown, flatten
from scripts.visual_capture import save_capture, svg_text_runs_by_row


def _widget(kind: str = "bar", **fields: object) -> str:
    data = {"type": kind, "title": "Requests by shift", **fields}
    return "```lop-ui\n" + json.dumps(data) + "\n```"


@pytest.mark.parametrize(
    ("kind", "data", "expected"),
    [
        ("bar", {"data": [["Early", 8]], "unit": "Requests"}, ("Early", "Requests", "8")),
        ("line", {"data": [["Monday", -2]]}, ("Monday", "-2")),
        ("pie", {"data": [["East", 3]]}, ("East", "3")),
        ("histogram", {"data": [["0–9", 4]]}, ("0–9", "4")),
        (
            "scatter",
            {"xLabel": "Hours", "yLabel": "Items", "data": [[1.5, 10]]},
            ("Hours", "Items", "1.5", "10"),
        ),
        (
            "heatmap",
            {"columns": ["Early", "Late"], "rowLabels": ["Mon"], "rows": [[18, None]]},
            ("Early", "Late", "Mon", "18"),
        ),
        ("table", {"columns": ["Car", "Count"], "rows": [["Blue", 3]]}, ("Car", "Blue")),
        (
            "spreadsheet",
            {"columns": ["Total", "Blank"], "rows": [["=SUM(A1:A2)", None]]},
            ("Total", "=SUM(A1:A2)", "Blank"),
        ),
    ],
)
def test_widget_is_visible_as_data(kind, data, expected) -> None:
    source = f"Before.\n\n{_widget(kind, **data)}\n\nAfter."
    visible = terminal_inline_ui(source, streaming=False)
    text = flatten(_markdown(visible), 80).plain
    assert all(label in text for label in ("Before.", "Requests by shift", "After.", *expected))
    assert "lop-ui" not in visible


@pytest.mark.parametrize("mode", ["grouped", "stacked", "percent", "dual"])
def test_series_preserves_categories_and_units(mode) -> None:
    fields = {
        "mode": mode,
        "labels": ["Early"],
        "unit": "Items",
        "rightUnit": "Dollars",
        "series": [
            {"label": "Red", "values": [1], "axis": "left"},
            {"label": "Blue", "values": [3], "axis": "right"},
        ],
    }
    visible = terminal_inline_ui(_widget("series", **fields), streaming=False)
    text = flatten(_markdown(visible), 80).plain
    assert all(label in text for label in ("Early", "Red", "Blue"))
    if mode == "percent":
        assert "1 (25.0%)" in text and "3 (75.0%)" in text and "Items" in text
    elif mode == "dual":
        assert "Red (Items)" in text and "Blue (Dollars)" in text
    else:
        assert "Red (Items)" in text and "Blue (Items)" in text


def test_wide_layout_and_percent_keep_exact_data_at_60_columns() -> None:
    wide = _widget(
        "spreadsheet",
        columns=[f"Revenue {i}" for i in range(8)],
        rows=[[1234567 + i for i in range(8)]],
    )
    percent = _widget(
        "series",
        mode="percent",
        labels=["Q1", "Q2"],
        unit="Requests",
        series=[{"label": "Red", "values": [4, 4000]}, {"label": "Blue", "values": [9, 9000]}],
    )
    for source, expected in (
        (wide, [f"Revenue {i}: {1234567 + i}" for i in range(8)]),
        (percent, ["4 (30.8%)", "9 (69.2%)", "4000 (30.8%)", "9000 (69.2%)", "Requests"]),
    ):
        projected = terminal_inline_ui(source, streaming=False)
        text = flatten(_markdown(projected), 52).plain
        assert all(token in text for token in expected), text
        assert "…" not in text


@pytest.mark.parametrize(
    "fence",
    [
        "```lop-ui\n{{\n```",
        "```lop-ui extra\n{}\n```",
        _widget("unknown"),
        _widget(data=[["not a number", True]]),
        _widget(data=[["not finite", float("inf")]]),
        _widget(data=[["A", 1]], unused=float("nan")),
        _widget(data=[["A", 1e308]]).replace("1e+308", "1e309"),
        _widget(data=[["A", 1]] * 33),
        _widget("pie", data=[["no share", 0]]),
        _widget("histogram", data=[["negative count", -1]]),
        _widget("table", columns=["A", "B"], rows=[[1]]),
        _widget("table", columns=["Plan", ""], rows=[["Hobby", 0]]),
        _widget("table", columns=["Plan", "  "], rows=[["Hobby", 0]]),
        _widget("heatmap", columns=[""], rowLabels=["B"], rows=[[1]]),
        _widget("heatmap", columns=["A"], rowLabels=["B"], rows=[["text"]]),
        _widget(
            "series", mode="percent", labels=["A"], series=[{"label": "No share", "values": [0]}]
        ),
        _widget("series", mode="dual", labels=["A"], series=[{"label": "One axis", "values": [1]}]),
        _widget("computer_setup", extra="nope"),
        _widget("computer_setup", suggestedShortcut="not a chord!"),
        _widget("computer_setup", ctaLabel="   "),
        _widget("computer_setup", ctaLabel="x" * 65),
    ],
)
def test_invalid_fences_are_hidden_with_prose_retained(fence) -> None:
    visible = terminal_inline_ui(f"Before.\n{fence}\nAfter.", streaming=False)
    assert visible == "Before.\n\nAfter."


@pytest.mark.parametrize("kind", ["table", "spreadsheet"])
@pytest.mark.parametrize("blank", ["", "   "])
def test_grid_table_normalizes_blank_corner_header(kind: str, blank: str) -> None:
    fence = _widget(kind, columns=[blank, "Price"], rows=[["Hobby", "$0"]])
    projected = project_inline_ui(
        fence, streaming=False, source_version=1, capabilities=frozenset({INLINE_UI_V1})
    )
    assert "inline_ui" in projected
    widgets = projected["inline_ui"]["widgets"]
    assert len(widgets) == 1
    assert widgets[0]["payload"]["columns"] == ["#", "Price"]
    visible = terminal_inline_ui(fence, streaming=False)
    assert "#" in visible and "Price" in visible and "Hobby" in visible


def _provider_payload(
    kind: object = "mcp_plugin", provider_id: object = "notion"
) -> dict[str, object]:
    return {"type": "provider-login", "target": {"kind": kind, "id": provider_id}}


def _payload_fence(payload: object) -> str:
    return "```lop-ui\n" + json.dumps(payload) + "\n```"


@pytest.mark.parametrize(
    ("kind", "guidance"),
    [
        ("model_provider", "Open Settings → Models to log in."),
        ("mcp_plugin", "Open Settings → Integrations to log in."),
    ],
)
def test_provider_login_decoder_has_a_closed_titleless_schema(kind, guidance) -> None:
    payload = _provider_payload(kind)
    assert _decode(json.dumps(payload)) == {"payload": payload, "terminal": guidance}


def test_provider_login_decoder_accepts_a_64_unit_id() -> None:
    payload = _provider_payload(provider_id="a" * 61 + "0_-")
    decoded = _decode(json.dumps(payload))
    assert decoded is not None
    assert decoded["payload"] == payload


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {"type": "provider-login"},
        {**_provider_payload(), "title": "Notion"},
        {**_provider_payload(), "credentials": {"token": "secret"}},
        {"type": "provider-login", "target": []},
        {"type": "provider-login", "target": {"kind": "mcp_plugin"}},
        {
            "type": "provider-login",
            "target": {"kind": "mcp_plugin", "id": "notion", "name": "Notion"},
        },
        {
            "type": "provider-login",
            "target": {"kind": "mcp_plugin", "id": "notion", "scopes": ["read"]},
        },
        _provider_payload("unknown"),
        _provider_payload(kind=["mcp_plugin"]),
        _provider_payload(provider_id=""),
        _provider_payload(provider_id=" notion"),
        _provider_payload(provider_id="notion "),
        _provider_payload(provider_id="a" * 65),
        _provider_payload(provider_id="Notion"),
        _provider_payload(provider_id="_notion"),
        _provider_payload(provider_id="https://example.test"),
        _provider_payload(provider_id=["notion"]),
    ],
)
def test_invalid_provider_login_payloads_are_hidden_without_fallback(payload) -> None:
    encoded = json.dumps(payload)
    assert _decode(encoded) is None
    projected = project_inline_ui(
        f"Before.\n{_payload_fence(payload)}\nAfter.",
        streaming=False,
        source_version=1,
        capabilities=frozenset({INLINE_UI_V1, INLINE_UI_PROVIDER_LOGIN_V1}),
    )
    assert projected == {"text": "Before.\n\nAfter."}


@pytest.mark.parametrize(
    ("kind", "guidance"),
    [
        ("model_provider", "Open Settings → Models to log in."),
        ("mcp_plugin", "Open Settings → Integrations to log in."),
    ],
)
def test_provider_login_projection_always_supplies_generated_guidance(kind, guidance) -> None:
    payload = _provider_payload(kind)
    source = _payload_fence(payload)
    capability_sets = (
        frozenset(),
        frozenset({INLINE_UI_V1}),
        frozenset({INLINE_UI_PROVIDER_LOGIN_V1}),
        frozenset({INLINE_UI_V1, INLINE_UI_PROVIDER_LOGIN_V1}),
    )
    projections = [
        project_inline_ui(source, streaming=False, source_version=1, capabilities=capabilities)
        for capabilities in capability_sets
    ]
    # No model-written Settings prose is needed, and the model-supplied ID never
    # becomes trusted fallback copy.
    assert [projection["text"] for projection in projections] == [guidance + "\n"] * 4
    assert all("notion" not in projection["text"] for projection in projections)
    base, old, provider_only, capable = projections
    assert "inline_ui" not in base
    assert "inline_ui" not in old
    # The provider opt-in is insufficient without the base inline-ui capability.
    assert "inline_ui" not in provider_only
    assert "inline_ui" in capable
    assert capable["inline_ui"] == {
        "version": 1,
        "widgets": [{"offset": 0, "payload": payload}],
    }


def test_provider_guidance_is_counted_before_a_following_sibling_offset() -> None:
    lead = "Before 📈\n\n"
    provider = _provider_payload()
    sibling = {"type": "bar", "title": "Sibling", "data": [["A", 1]]}
    source = (
        f"{lead}{_payload_fence(provider)}\n" f"Between 📈.\n\n{_payload_fence(sibling)}\nAfter."
    )

    def project(capabilities: frozenset[str]):
        return project_inline_ui(
            source, streaming=False, source_version=1, capabilities=capabilities
        )

    base = project(frozenset())
    old = project(frozenset({INLINE_UI_V1}))
    capable = project(frozenset({INLINE_UI_V1, INLINE_UI_PROVIDER_LOGIN_V1}))
    assert base["text"] == old["text"] == capable["text"]
    assert "inline_ui" not in base

    def offset(projection, kind: str) -> int:
        return next(
            placement["offset"]
            for placement in projection["inline_ui"]["widgets"]
            if placement["payload"]["type"] == kind
        )

    guidance = "Open Settings → Integrations to log in."
    expected_sibling_offset = len((lead + guidance + "\nBetween 📈.\n\n").encode("utf-16-le")) // 2
    assert offset(old, "bar") == offset(capable, "bar") == expected_sibling_offset
    assert offset(capable, "provider-login") == len(lead.encode("utf-16-le")) // 2


@pytest.mark.parametrize(
    "tail", ["`", "``", "```", "```l", "```lop-", "```lop-ui", "```lop-ui\n{", "```lop-ui\n{}\n``"]
)
def test_streaming_opener_and_incomplete_payload_are_hidden(tail) -> None:
    assert terminal_inline_ui(f"Before.\n\n{tail}", streaming=True).strip() == "Before."


@pytest.mark.parametrize(
    "source",
    [
        "````md\n```lop-ui\n{}\n```\n````",
        "> ```lop-ui\n> {}\n> ```",
        "- ```lop-ui\n  {}\n  ```",
        "    ```lop-ui\n    {}\n    ```",
        "```python\nprint('```lop-ui')\n```",
    ],
)
def test_nested_and_ordinary_fences_keep_their_source(source) -> None:
    assert terminal_inline_ui(source, streaming=True) == source
    assert terminal_inline_ui(source, streaming=False) == source


def test_crlf_and_multiple_widgets_without_following_blank_lines() -> None:
    widget = _widget(data=[["Early", 8]])
    source = f"Before.\n{widget}\nBetween.\n{widget}\nAfter.".replace("\n", "\r\n")
    visible = terminal_inline_ui(source, streaming=False)
    assert visible.count("Requests by shift") == 2
    assert "Between.\r\n" in visible
    assert visible.endswith("After.")


def test_widget_values_render_inline_markdown_without_markup_injection() -> None:
    attack = "[click](https://example.test) | *markup* <img> `code`\n\x1b[31m\u202e"
    source = _widget("table", title=attack, columns=["Column | name"], rows=[[attack]])
    visible = terminal_inline_ui(source, streaming=False)
    # Raw HTML stays text (encoded, never an HTML token) and controls are dropped.
    assert "<img>" not in visible and "&#60;img>" in visible
    segments = list(Console(width=120).render(_markdown(visible)))
    # Inline Markdown is interpreted as prose is: the safe https link is the
    # only link and the marks paint as spans instead of literal markers.
    assert {segment.style.link for segment in segments if segment.style and segment.style.link} == {
        "https://example.test"
    }
    rendered = "".join(segment.text for segment in segments)
    assert "click | markup <img> code [31m" in rendered
    assert "*markup*" not in rendered and "`code`" not in rendered
    assert "Column | name" in rendered
    assert "\x1b" not in rendered and "\u202e" not in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(60, 20), (80, 24), (150, 40)])
async def test_real_assistant_stream_and_settled_frame(size, tmp_path: Path) -> None:
    from local_operator.harness.types import (
        Message,
        MessageEndEvent,
        MessageStartEvent,
        MessageUpdateEvent,
    )
    from local_operator.tui.app import OperatorApp
    from local_operator.tui.events import AssistantDelta
    from tests.unit.session.test_session import wait_for
    from tests.unit.tui.conftest import await_session_boot
    from tests.unit.tui.test_app_pilot import FakeSession, _factory

    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    lead = "Early handled most requests.\n\nSee the breakdown.\n\n"
    source = lead + _widget(data=[["Early", 18], ["Late", 4]], unit="Requests") + "\n\nDone."
    partial = source[: source.index('"title"')]

    async def frame(target_app, pilot, name: str) -> str:
        await pilot.pause()
        target = tmp_path / f"{name}.svg"
        save_capture(target_app, target)
        return "\n".join("".join(row) for row in svg_text_runs_by_row(target.read_text()))

    # Same app and stylesheet, independent baseline. A retained unmarked code
    # sample must not hide a later streaming leak in the positive frame.
    legacy = OperatorApp(lambda: _factory(FakeSession()))
    async with legacy.run_test(size=size) as pilot:
        await await_session_boot(legacy)
        legacy.post_message(AssistantDelta(partial))
        assert '"type": "bar"' in await frame(legacy, pilot, "before")

    async with app.run_test(size=size) as pilot:
        await await_session_boot(app)
        # Use the actual session-event ingress rather than bypassing the bridge
        # with already display-shaped Textual messages.
        message = Message(role="assistant")
        message._inline_ui_source_version = 1
        session.emit(MessageStartEvent(message=message))
        session.emit(MessageUpdateEvent(message=message, delta=partial))
        await wait_for(lambda: app._streaming_block is not None, timeout=10)
        streaming = await frame(app, pilot, "streaming")
        assert "Early handled most requests." in streaming
        assert '"type"' not in streaming and "Requests by shift" not in streaming
        session.emit(MessageUpdateEvent(message=message, delta=source[len(partial) :]))
        await wait_for(
            lambda: app._streaming_block is not None
            and "Requests by shift" in app._streaming_block.text(),
            timeout=10,
        )
        complete = await frame(app, pilot, "closed")
        assert "Requests by shift" in complete and "Done." in complete

        final = Message.assistant(source).model_copy(update={"id": message.id})
        final._inline_ui_source_version = 1
        session.emit(MessageEndEvent(message=final))
        settled = await frame(app, pilot, "settled")
        expected = ("Requests by shift", "Early", "Late", "18", "Done.")
        assert all(label in settled for label in expected)
        blocks = list(app.query(AssistantBlock))
        assert '"type"' not in blocks[-1].text()
        assert settled == await frame(app, pilot, "settled-again")
        geometry = json.loads((tmp_path / "settled.geometry.json").read_text())
        assert geometry["grid"] == list(size) and geometry["css_path"]


@pytest.mark.asyncio
async def test_page_keys_read_a_narrow_grid_from_the_focused_composer(tmp_path: Path) -> None:
    from local_operator.harness.types import (
        Message,
        MessageEndEvent,
        MessageStartEvent,
        MessageUpdateEvent,
    )
    from local_operator.tui.app import OperatorApp
    from local_operator.tui.widgets.editor import Editor
    from local_operator.tui.widgets.transcript import TranscriptView
    from tests.unit.session.test_session import wait_for
    from tests.unit.tui.conftest import await_session_boot
    from tests.unit.tui.test_app_pilot import FakeSession, _factory

    labels = ("actual", "target", "prior", "net", "gross", "forecast", "high")
    columns = ["Region", *(f"Revenue {label}" for label in labels)]
    rows = [
        ["North", *range(1234567, 1234574)],
        ["South", *range(2234567, 2234574)],
    ]
    source = (
        "Collecting exact values.\n\n"
        + _widget("spreadsheet", title="Quarterly planning values", columns=columns, rows=rows)
        + "\n\n"
        + _widget(
            "series",
            title="Share of requests",
            mode="percent",
            labels=["Q1", "Q2"],
            unit="requests",
            series=[{"label": "Red", "values": [4, 4000]}, {"label": "Blue", "values": [9, 9000]}],
        )
        + "\n"
    )
    late = "\nEnd of report.\n\nAnd a late update."
    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(60, 20)) as pilot:
        await await_session_boot(app)
        editor = app.query_one(Editor)
        view = app.query_one(TranscriptView)
        assert app.focused is editor
        await pilot.press("x")
        caret = editor.selection

        async def frame(name: str) -> str:
            await pilot.pause()
            assert app.focused is editor and editor.text == "x" and editor.selection == caret
            path = tmp_path / f"{name}.svg"
            save_capture(app, path)
            return "\n".join("".join(row) for row in svg_text_runs_by_row(path.read_text()))

        message = Message(role="assistant")
        message._inline_ui_source_version = 1
        session.emit(MessageStartEvent(message=message))
        session.emit(MessageUpdateEvent(message=message, delta=source))
        await wait_for(
            lambda: app._streaming_block is not None
            and "Quarterly planning values" in app._streaming_block.text(),
            timeout=10,
        )
        await pilot.press("ctrl+home")
        await pilot.wait_for_scheduled_animations()
        top = await frame("narrow-top")
        assert view.scroll_offset.y == 0

        await pilot.press("pagedown")
        await pilot.wait_for_scheduled_animations()
        middle = await frame("narrow-middle")
        middle_y = view.scroll_offset.y
        assert 0 < middle_y < view.max_scroll_y
        assert "Revenue forecast: 1234572" not in top
        assert "Revenue forecast: 1234572" in middle

        session.emit(MessageUpdateEvent(message=message, delta=late))
        await wait_for(
            lambda: app._streaming_block is not None
            and "And a late update." in app._streaming_block.text(),
            timeout=10,
        )
        await frame("narrow-late-append")
        assert view.scroll_offset.y == middle_y
        final = Message.assistant(source + late).model_copy(update={"id": message.id})
        final._inline_ui_source_version = 1
        session.emit(MessageEndEvent(message=final))
        await wait_for(lambda: app._streaming_block is None, timeout=10)
        await frame("narrow-late-final")
        assert view.scroll_offset.y == middle_y

        pages = [top, middle]
        # Each press must advance until the measured tail, never jump back to
        # the start or lose the middle of the wrapped grid.
        while view.scroll_offset.y < view.max_scroll_y:
            before = view.scroll_offset.y
            await pilot.press("pagedown")
            await pilot.wait_for_scheduled_animations()
            pages.append(await frame(f"narrow-page-{len(pages)}"))
            assert view.scroll_offset.y > before
        assert "And a late update." in pages[-1]
        for row in rows:
            for column, value in zip(columns, row, strict=True):
                assert any(f"{column}: {value}" in page for page in pages)
        assert not view.show_horizontal_scrollbar
        assert app.screen.virtual_size == app.screen.size

        await pilot.press("pageup")
        await pilot.wait_for_scheduled_animations()
        await frame("narrow-page-up")
        before = view.scroll_offset.y
        assert 0 < before < view.max_scroll_y

        # The same key still navigates the draft if its caret can move.
        await pilot.press("shift+enter", "z", "up", "pagedown")
        assert editor.selection.end[0] == 1 and editor.text == "x\nz"
        assert view.scroll_offset.y == before and app.focused is editor


@pytest.mark.asyncio
async def test_busy_composer_queue_keeps_inline_ui_opt_in() -> None:
    from local_operator.session.session import INPUT_SURFACE_KEY
    from local_operator.tui.app import OperatorApp
    from tests.unit.tui.conftest import await_session_boot
    from tests.unit.tui.test_app_pilot import _factory
    from tests.unit.tui.test_busy_delivery import _DeliveryStreaming

    session = _DeliveryStreaming()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 24)) as pilot:
        await await_session_boot(app)
        app._apply_keymap({"keymap.send_queue": "ctrl+enter"}, announce=False)
        await pilot.press("t", "a", "b", "l", "e", "ctrl+enter")
        await pilot.pause()
        assert session.delivery_steers == [("table", "queue")]
        (queued,) = session.queued_steering()
        assert queued.provider_payload[INPUT_SURFACE_KEY] == "tui"
        assert queued._inline_ui_viewer_capable is True


def test_computer_setup_widget_projects_and_renders_terminal_fallback() -> None:
    from local_operator.session.inline_ui_text import INLINE_UI_V1, project_inline_ui

    source = (
        "Press Option+Space once enabled.\n\n"
        + _widget(
            "computer_setup",
            title="Enable Local Operator Computer",
            description="Turn on the global shortcut to summon or dismiss it.",
            suggestedShortcut="Alt+Space",
            ctaLabel="Enable",
        )
        + "\n"
    )
    projected = project_inline_ui(
        source,
        streaming=False,
        source_version=1,
        capabilities=frozenset({INLINE_UI_V1}),
    )
    assert projected["text"] == "Press Option+Space once enabled.\n\n\n"
    envelope = projected.get("inline_ui")
    assert envelope is not None
    widgets = envelope["widgets"]
    assert len(widgets) == 1
    assert widgets[0]["payload"] == {
        "type": "computer_setup",
        "title": "Enable Local Operator Computer",
        "description": "Turn on the global shortcut to summon or dismiss it.",
        "suggestedShortcut": "alt+space",
        "ctaLabel": "Enable",
    }

    for bad in (
        '{"type":"computer_setup","title":"Enable","extra":1}',
        '{"type":"computer_setup","title":"Enable","suggestedShortcut":"bad chord!"}',
        '{"type":"computer_setup","title":"Enable","ctaLabel":""}',
        '{"type":"computer_setup","title":true}',
        '{"type":"computer_setup","title":"Enable","description":null}',
        '{"type":"computer_setup","title":"Enable","ctaLabel":"' + ("🌐" * 33) + '"}',
        '{"type":"computer_setup","title":"' + ("🌐" * 129) + '"}',
        '{"type":"computer_setup","title":"Enable","suggestedShortcut":"alt+\\u202espace"}',
    ):
        bad_proj = project_inline_ui(
            f"```lop-ui\n{bad}\n```\n",
            streaming=False,
            source_version=1,
            capabilities=frozenset({INLINE_UI_V1}),
        )
        assert bad_proj.get("inline_ui") is None

    replies: list[dict[str, object]] = []
    visible = terminal_inline_ui(source, streaming=False, replies=replies)
    assert replies == []
    text = flatten(_markdown(visible), 80).plain
    assert "Enable Local Operator Computer" in text
    assert "alt+space" in text
    assert "Settings → Keyboard shortcuts → Local Operator Computer" in text
    assert "lop-ui" not in visible


@pytest.mark.asyncio
async def test_authoritative_empty_final_removes_a_widget_only_terminal_row():
    from local_operator.harness.types import (
        Message,
        MessageEndEvent,
        MessageStartEvent,
        MessageUpdateEvent,
    )
    from local_operator.tui.app import OperatorApp
    from tests.unit.session.test_session import wait_for
    from tests.unit.tui.conftest import await_session_boot
    from tests.unit.tui.test_app_pilot import FakeSession, _factory

    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(80, 24)):
        await await_session_boot(app)
        message = Message(role="assistant")
        message._inline_ui_source_version = 1
        session.emit(MessageStartEvent(message=message))
        session.emit(
            MessageUpdateEvent(message=message, delta=_widget(data=[["Early", 18]]) + "\n")
        )
        await wait_for(lambda: app._streaming_block is not None, timeout=10)
        assert "Requests by shift" in app.query_one(AssistantBlock).text()
        session.emit(MessageEndEvent(message=message))
        await wait_for(lambda: not list(app.query(AssistantBlock)), timeout=10)


def test_terminal_inline_ui_overlay_never_duplicates_provider_login_guidance() -> None:
    """Provider-login guidance is already in projected prose and must not render twice."""
    from local_operator.session.inline_ui_text import terminal_inline_ui_overlay

    guidance = "Open Settings \u2192 Integrations to log in."
    lead = "Before.\n\n"
    middle = f"{guidance}\nBetween.\n\n"
    basis = f"{lead}{middle}After."
    provider = {"offset": len(lead), "payload": _provider_payload("mcp_plugin")}
    bar = {
        "offset": len(lead + middle),
        "payload": {"type": "bar", "title": "Sibling", "data": [["A", 1]]},
    }

    provider_only = {
        "version": 1,
        "messages": {"m1": {"version": 1, "text": basis, "widgets": [provider]}},
    }
    rendered_only = terminal_inline_ui_overlay(basis, "m1", provider_only)
    assert rendered_only == basis
    assert rendered_only.count(guidance) == 1

    mixed = {
        "version": 1,
        "messages": {"m1": {"version": 1, "text": basis, "widgets": [provider, bar]}},
    }
    rendered_mixed = terminal_inline_ui_overlay(basis, "m1", mixed)
    assert rendered_mixed.count(guidance) == 1
    assert "Sibling" in rendered_mixed


def test_terminal_bolds_highlighted_bar_label_and_scatter_points() -> None:
    highlighted = terminal_inline_ui(
        _widget("bar", data=[["Early", 8], ["Late", 3]], highlight=["Late"]),
        streaming=False,
    )
    assert "| **Late** | 3 |" in highlighted
    assert "| Early | 8 |" in highlighted
    plain = terminal_inline_ui(_widget("bar", data=[["Early", 8], ["Late", 3]]), streaming=False)
    assert "**Late**" not in plain

    scatter = terminal_inline_ui(
        _widget(
            "scatter",
            xLabel="Hours",
            yLabel="Items",
            data=[[1, 2], [3, 4]],
            highlight=[[1, 2]],
        ),
        streaming=False,
    )
    assert scatter.rstrip("\n").endswith("Highlighted: (1, 2)")
    assert (
        terminal_inline_ui(
            _widget("scatter", xLabel="Hours", yLabel="Items", data=[[1, 2]]), streaming=False
        ).count("Highlighted:")
        == 0
    )


def test_terminal_bolds_highlighted_series_label_and_series_header() -> None:
    source = _widget(
        "series",
        mode="grouped",
        labels=["A", "B"],
        series=[{"label": "S1", "values": [1, 2]}, {"label": "S2", "values": [3, 4]}],
        highlight=["B"],
        highlightSeries=["S2"],
    )
    rendered = terminal_inline_ui(source, streaming=False)
    assert "| **B** | 2 | 4 |" in rendered
    assert "| x | S1 | **S2** |" in rendered
    plain = terminal_inline_ui(
        _widget(
            "series",
            mode="grouped",
            labels=["A", "B"],
            series=[{"label": "S1", "values": [1, 2]}, {"label": "S2", "values": [3, 4]}],
        ),
        streaming=False,
    )
    assert "**B**" not in plain and "**S2**" not in plain


def test_highlight_label_keeps_inline_markdown_safe() -> None:
    source = _widget("bar", data=[["a*b|c", 1]], highlight=["a*b|c"])
    rendered = terminal_inline_ui(source, streaming=False)
    # `|` is escaped for the table row; `*` stays because intraword emphasis
    # cannot open, so the painted label is unchanged: bold a*b|c.
    assert "**a*b\\|c**" in rendered
    flat = flatten(_markdown(rendered), 80).plain
    assert "a*b|c" in flat and "&#" not in flat


def test_highlight_validation_rejects_bad_shapes_and_keeps_near_misses() -> None:
    assert (
        _decode(json.dumps({"type": "bar", "title": "T", "data": [["A", 1]], "highlight": []}))
        is None
    )
    assert (
        _decode(json.dumps({"type": "bar", "title": "T", "data": [["A", 1]], "highlight": "A"}))
        is None
    )
    kept = _decode(
        json.dumps({"type": "bar", "title": "T", "data": [["A", 1]], "highlight": ["Z"]})
    )
    assert kept is not None and kept["payload"]["highlight"] == ["Z"]
    table = _decode(
        json.dumps(
            {
                "type": "table",
                "title": "T",
                "columns": ["A"],
                "rows": [["x"]],
                "highlight": ["x"],
            }
        )
    )
    assert table is not None and table["payload"]["highlight"] == ["x"]
    assert "**x**" in table["terminal"]


def _decode_widget(payload: dict[str, Any]) -> dict[str, Any] | None:
    projected = project_inline_ui(
        f"```lop-ui\n{json.dumps(payload)}\n```",
        streaming=False,
        source_version=1,
        capabilities=frozenset({INLINE_UI_V1}),
    )
    widgets = projected.get("inline_ui", {}).get("widgets", [])
    return widgets[0]["payload"] if widgets else None


def test_scatter_highlight_resolves_labels_to_pairs_for_all_viewers() -> None:
    base = {
        "type": "scatter",
        "title": "Cost vs intelligence",
        "xLabel": "$/M",
        "yLabel": "IQ",
        "data": [[5, 78.4], [1.5, 44], [1.5, 44]],
        "labels": ["Opus", "K3.2 Flash", "K3.2 Flash"],
    }
    payload = _decode_widget({**base, "highlight": ["K3.2 Flash", "Opus", "Typo name"]})
    assert payload is not None
    assert payload["labels"] == base["labels"]
    assert payload["highlight"] == [[1.5, 44], [5, 78.4]]
    # Padded names are trimmed before lookup, the way desktop matches them.
    padded = _decode_widget({**base, "highlight": [" K3.2 Flash "]})
    assert padded is not None and padded["highlight"] == [[1.5, 44]]
    # Pairs still work without labels, and labels never cross the wire unvalidated.
    pair_only = _decode_widget({**base, "highlight": [[5, 78.4]]})
    assert pair_only is not None and pair_only["highlight"] == [[5, 78.4]]
    # Only unmatched names -> omit highlight but keep the chart.
    unmatched = _decode_widget({**base, "highlight": ["Missing"]})
    assert unmatched is not None and "highlight" not in unmatched
    # Bad shapes, wrong-length labels or oversized names reject cleanly.
    assert _decode_widget({**base, "labels": ["Only one"]}) is None
    assert _decode_widget({**base, "labels": ["", "K3.2", "Dup"]}) is None
    assert _decode_widget({**base, "labels": ["x" * 65, "B", "C"]}) is None
    assert (
        _decode_widget(
            {
                "type": "scatter",
                "title": "T",
                "xLabel": "x",
                "yLabel": "y",
                "data": [[1, 2]],
                "highlight": ["A"],
            }
        )
        is None
    )
    assert _decode_widget({**base, "highlight": [[1, "bad"]]}) is None


def test_highlight_labels_align_with_viewer_64_char_limit() -> None:
    assert (
        _decode_widget({"type": "bar", "title": "T", "data": [["A", 1]], "highlight": ["x" * 65]})
        is None
    )
    # Desktop trims an entry before the 64-unit cap: " Kimi " names "Kimi", and
    # the payload carries the trimmed text every viewer matches against.
    padded = _decode_widget(
        {"type": "bar", "title": "T", "data": [["A", 1]], "highlight": [" Kimi "]}
    )
    assert padded is not None and padded["highlight"] == ["Kimi"]
    # Padding does not count toward the cap: 64 units trimmed pass, 65 do not.
    edge = _decode_widget(
        {"type": "bar", "title": "T", "data": [["A", 1]], "highlight": [" " + "x" * 64 + " "]}
    )
    assert edge is not None and edge["highlight"] == ["x" * 64]
    assert (
        _decode_widget(
            {
                "type": "bar",
                "title": "T",
                "data": [["A", 1]],
                "highlight": [" " + "x" * 65 + " "],
            }
        )
        is None
    )
    assert (
        _decode_widget({"type": "bar", "title": "T", "data": [["A", 1]], "highlight": ["   "]})
        is None
    )
    assert (
        _decode_widget({"type": "bar", "title": "T", "data": [["A", 1]], "highlight": ["x" * 64]})
        is not None
    )


def test_table_highlight_matches_a_numeric_first_column_like_desktop() -> None:
    widget = _decode(
        json.dumps(
            {
                "type": "table",
                "title": "Ranks",
                "columns": ["#", "Name"],
                "rows": [[1, "A"], [2, "B"]],
                "highlight": [" 1 "],
            }
        )
    )
    assert widget is not None
    assert widget["payload"]["highlight"] == ["1"]
    assert "| **1** | A |" in widget["terminal"]
    assert "**2**" not in widget["terminal"]


def test_series_line_mode_and_heatmap_and_table_highlights() -> None:
    line = _decode_widget(
        {
            "type": "series",
            "title": "Trend",
            "mode": "line",
            "labels": ["Q1", "Q2"],
            "series": [
                {"label": "Kimi", "values": [30, 44]},
                {"label": "GPT", "values": [60, 72]},
            ],
            "unit": "pts",
            "highlight": ["Q2"],
            "highlightSeries": ["Kimi"],
        }
    )
    assert line is not None and line["mode"] == "line"
    assert line["highlight"] == ["Q2"] and line["highlightSeries"] == ["Kimi"]

    heat = _decode_widget(
        {
            "type": "heatmap",
            "title": "Scores",
            "columns": ["Coding", "Math"],
            "rowLabels": ["Kimi", "GPT"],
            "rows": [[80, 60], [75, 90]],
            "highlight": ["Kimi"],
            "highlightColumns": ["Coding"],
        }
    )
    assert heat is not None
    assert heat["highlight"] == ["Kimi"] and heat["highlightColumns"] == ["Coding"]
    assert (
        _decode_widget(
            {
                "type": "heatmap",
                "title": "Scores",
                "columns": ["Coding"],
                "rowLabels": ["Kimi"],
                "rows": [[80]],
                "highlightColumns": [""],
            }
        )
        is None
    )


# --- Inline Markdown inside terminal widget text -----------------------------
# The terminal lowering keeps inline Markdown spans (code, strong, em, del,
# links) so Rich paints widget labels as it paints transcript prose, while
# every character that could leave its span or break the emitted table/list is
# still encoded. These tests render through the real TUI Markdown helper and
# read the painted text and styles back.

_BLOCK_TOKENS = {
    "fence",
    "code_block",
    "heading_open",
    "bullet_list_open",
    "ordered_list_open",
    "blockquote_open",
    "hr",
    "html_block",
}


def _segments(visible: str, width: int = 120) -> list[Any]:
    return list(Console(width=width).render(_markdown(visible)))


def test_table_headers_and_cells_render_inline_markdown() -> None:
    source = _widget(
        "table",
        title="Coverage",
        columns=["Feature", "`places` mounted"],
        rows=[["Nearby places", "**Yes** — `places` routes"]],
    )
    visible = terminal_inline_ui(source, streaming=False)
    assert "| Feature | `places` mounted |" in visible
    assert "| Nearby places | **Yes** — `places` routes |" in visible
    segments = _segments(visible, width=160)
    plain = "".join(segment.text for segment in segments)
    assert "places mounted" in plain and "Yes — places routes" in plain
    assert "`" not in plain and "*" not in plain and "&#" not in plain
    # Inline code and strong paint with the prose styles, not literal markers.
    assert any(
        segment.text == "places" and segment.style and segment.style.bold for segment in segments
    )
    assert any(
        segment.text == "Yes" and segment.style and segment.style.bold for segment in segments
    )


def test_cell_inline_spans_use_the_prose_styles() -> None:
    cell = "*em* **strong** ~~gone~~ `code` [docs](https://example.test/docs)"
    visible = terminal_inline_ui(
        _widget("table", columns=["Label", "Value"], rows=[[cell, 1]]), streaming=False
    )
    styles = {
        segment.text: segment.style
        for segment in _segments(visible, width=160)
        if segment.text.strip() and segment.style is not None
    }
    assert styles["em"].italic
    assert styles["strong"].bold
    assert styles["gone"].strike
    assert styles["code"].bold and styles["code"].color is not None
    assert styles["code"].color.name == "cyan"
    assert styles["docs"].link == "https://example.test/docs"
    assert styles["docs"].underline


def test_literal_edge_cases_stay_literal_in_cells() -> None:
    for text in ("2 * 3 * 4", "snake_case_name", "a`b"):
        visible = terminal_inline_ui(
            _widget("table", columns=["A", "B"], rows=[[text, 1]]), streaming=False
        )
        assert text in flatten(_markdown(visible), 120).plain, text
        assert "&#" not in visible


def test_pipe_in_a_cell_never_splits_the_row() -> None:
    visible = terminal_inline_ui(
        _widget("table", columns=["A", "B"], rows=[["a*b|c", 1]]), streaming=False
    )
    assert "| a*b\\|c | 1 |" in visible
    cells = [
        token
        for token in MarkdownIt().enable("table").parse(visible)
        if token.type in ("th_open", "td_open")
    ]
    assert len(cells) == 4
    assert "a*b|c" in flatten(_markdown(visible), 120).plain


def test_pipe_inside_a_cell_code_span_still_paints_a_pipe() -> None:
    visible = terminal_inline_ui(
        _widget("table", columns=["A", "B"], rows=[["`a|b`", 1]]), streaming=False
    )
    assert "| `a\\|b` | 1 |" in visible
    flat = flatten(_markdown(visible), 120).plain
    assert "a|b" in flat and "\\" not in flat


def test_newlines_in_a_cell_are_flattened() -> None:
    visible = terminal_inline_ui(
        _widget("table", columns=["A", "B"], rows=[["line one\nline two", 1]]), streaming=False
    )
    assert "| line one line two | 1 |" in visible
    tokens = MarkdownIt().enable("table").parse(visible)
    assert len([token for token in tokens if token.type == "tr_open"]) == 2


def test_html_in_a_cell_stays_text() -> None:
    cell = "<script>alert(1)</script>"
    visible = terminal_inline_ui(
        _widget("table", columns=["A", "B"], rows=[[cell, 1]]), streaming=False
    )
    assert "<script>" not in visible and "&#60;script>" in visible
    html = MarkdownIt().enable("table").render(visible)
    assert "<script" not in html and "alert(1)" in html
    assert cell in flatten(_markdown(visible), 120).plain


@pytest.mark.parametrize(
    ("text", "painted"),
    [
        ("# heading", "# heading"),
        ("- list item", "- list item"),
        ("1. first", "1. first"),
        ("> quote", "> quote"),
        ("---", "---"),
        ("```py\nprint(1)\n```", "py print(1)"),
        ("[ref]: https://example.test", "[ref]: https://example.test"),
    ],
)
def test_block_constructs_stay_literal(text: str, painted: str) -> None:
    # Inside a table cell the content is inline, never a block.
    in_cell = terminal_inline_ui(
        _widget("table", columns=["A", "B"], rows=[[text, 1]]), streaming=False
    )
    cell_tokens = MarkdownIt().enable("table").parse(in_cell)
    assert not _BLOCK_TOKENS & {token.type for token in cell_tokens}
    assert len([token for token in cell_tokens if token.type == "tr_open"]) == 2
    assert painted in flatten(_markdown(in_cell), 120).plain

    # A standalone description paragraph starts a line, so an opener there is
    # escaped instead of allowed to become a heading, list, fence or definition.
    described = terminal_inline_ui(
        _widget(
            "actions", title="Next", description=text, items=[{"label": "Go", "target": "agents"}]
        ),
        streaming=False,
    )
    tokens = MarkdownIt().enable("table").parse(described)
    assert not (_BLOCK_TOKENS - {"bullet_list_open"}) & {token.type for token in tokens}
    # Only the widget's own item list exists.
    assert len([token for token in tokens if token.type == "bullet_list_open"]) == 1
    assert painted in flatten(_markdown(described), 120).plain

    # A timeline event's date is the content start of its bullet, where
    # CommonMark block grammar applies again.
    timeline = terminal_inline_ui(
        _widget(
            "timeline",
            title="Timeline",
            events=[{"date": text, "label": "Label", "description": "Desc"}],
        ),
        streaming=False,
    )
    timeline_tokens = MarkdownIt().enable("table").parse(timeline)
    assert not (_BLOCK_TOKENS - {"bullet_list_open"}) & {token.type for token in timeline_tokens}
    assert len([token for token in timeline_tokens if token.type == "bullet_list_open"]) == 1
    assert len([token for token in timeline_tokens if token.type == "list_item_open"]) == 1
    assert painted in flatten(_markdown(timeline), 120).plain


@pytest.mark.parametrize("date", ["# heading", "1. one", "- nested", "+ plus", "> quote", "```"])
def test_timeline_date_cannot_open_a_block(date: str) -> None:
    visible = terminal_inline_ui(
        _widget(
            "timeline",
            title="Timeline",
            events=[{"date": date, "label": "Label", "description": "Desc"}],
        ),
        streaming=False,
    )
    tokens = MarkdownIt().enable("table").parse(visible)
    assert not (_BLOCK_TOKENS - {"bullet_list_open"}) & {token.type for token in tokens}
    # Only the timeline's own bullet list and its single event item exist; the
    # event's label and description stay on that item.
    assert len([token for token in tokens if token.type == "bullet_list_open"]) == 1
    assert len([token for token in tokens if token.type == "list_item_open"]) == 1
    flat = flatten(_markdown(visible), 120).plain
    assert f"{date} — Label — Desc" in flat


def test_highlight_wrapping_keeps_markdown_in_a_label() -> None:
    source = _widget("bar", data=[["**Late**", 3], ["Early", 2]], highlight=["**Late**"])
    visible = terminal_inline_ui(source, streaming=False)
    assert "| ****Late**** | 3 |" in visible
    segments = _segments(visible)
    plain = "".join(segment.text for segment in segments)
    assert "Late" in plain and "**" not in plain
    assert any(
        segment.text == "Late" and segment.style and segment.style.bold for segment in segments
    )


@pytest.mark.parametrize("label", ["a**b", "*x", "x*", "a**", "**a"])
def test_structural_bold_wrapper_survives_unbalanced_label_markdown(label: str) -> None:
    # The title and highlighted cells wear a structural `**…**` wrapper. A
    # label with unbalanced markers must paint literally, every run bold, with
    # no wrapper marker leaked outside the emphasis.
    source = _widget("bar", title=label, data=[[label, 1]], highlight=[label])
    visible = terminal_inline_ui(source, streaming=False)
    segments = _segments(visible, width=160)
    plain = "".join(segment.text for segment in segments)
    assert label in plain and "&#" not in plain
    assert any(
        segment.text == label and segment.style and segment.style.bold for segment in segments
    )


@pytest.mark.parametrize(
    ("label", "wrapped", "painted"),
    [
        ("~~Kimi~~", "**~~Kimi~~**", "Kimi"),
        ("`Kimi`", "**`Kimi`**", "Kimi"),
        ("*Italic*", "***Italic***", "Italic"),
        ("2 * 3 * 4", "**2 * 3 * 4**", "2 * 3 * 4"),
        ("**Late**", "****Late****", "Late"),
    ],
)
def test_balanced_markdown_labels_keep_their_wrapped_spans(
    label: str, wrapped: str, painted: str
) -> None:
    source = _widget("bar", data=[[label, 3]], highlight=[label])
    visible = terminal_inline_ui(source, streaming=False)
    assert f"| {wrapped} | 3 |" in visible
    segments = _segments(visible, width=160)
    assert painted in "".join(segment.text for segment in segments)
    assert any(
        segment.text == painted and segment.style and segment.style.bold for segment in segments
    )


def test_image_syntax_in_widget_text_stays_literal() -> None:
    cell = "![alt](/tmp/a.png) and ![x](https://example.test/x.png)"
    visible = terminal_inline_ui(
        _widget("table", columns=["Label", "Value"], rows=[[cell, 1]]), streaming=False
    )
    # Inline-only: an image token would paint outside the cell (Rich's
    # ImageItem) and empty it, so `![` stays literal text.
    assert "![" not in visible and "!&#91;alt]" in visible
    html = MarkdownIt().enable("table").render(visible)
    assert "<img" not in html
    flat = flatten(_markdown(visible), 160).plain
    assert cell in flat and "\U0001f306" not in flat


def test_links_follow_the_prose_safety_policy() -> None:
    cell = "[docs](https://example.test/docs) and [bad](javascript:alert(1))"
    visible = terminal_inline_ui(
        _widget("table", columns=["Label", "Value"], rows=[[cell, 1]]), streaming=False
    )
    segments = _segments(visible, width=160)
    links = {segment.style.link for segment in segments if segment.style and segment.style.link}
    assert links == {"https://example.test/docs"}
    plain = "".join(segment.text for segment in segments)
    assert "[bad](javascript:alert(1))" in plain and "docs" in plain


def test_rich_markup_in_widget_text_stays_literal() -> None:
    cell = "[red]not markup[/red] <b>bold</b>"
    visible = terminal_inline_ui(
        _widget("table", columns=["Label", "Value"], rows=[[cell, 1]]), streaming=False
    )
    assert "<b>" not in visible and "&#60;b>" in visible
    flat = flatten(_markdown(visible), 140)
    assert "[red]not markup[/red] <b>bold</b>" in flat.plain
    assert all("red" not in str(span.style).lower() for span in flat.spans)


def test_table_layout_measures_painted_text_not_markdown_markers() -> None:
    # Painted headers are 5, 5, 7 and 5 cells wide (total 35 with padding) so
    # the table fits; counting the ** markers would total 51 and wrongly fall
    # back to the field/value layout.
    visible = terminal_inline_ui(
        _widget(
            "table",
            title="Marks",
            columns=["**Alpha**", "**Bravo**", "**Charlie**", "**Delta**"],
            rows=[["**a**", "**b**", "**c**", "**d**"]],
        ),
        streaming=False,
    )
    assert "| **Alpha** | **Bravo** | **Charlie** | **Delta** |" in visible
    assert "**Alpha:**" not in visible


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (
            {"type": "bar", "data": [["`Early`", 8], ["**Late**", 3]], "unit": "*req*"},
            ("Early", "Late", "req"),
        ),
        (
            {
                "type": "series",
                "mode": "grouped",
                "labels": ["`Q1`", "*Q2*"],
                "unit": "`pts`",
                "series": [{"label": "**Red**", "values": [1, 2]}],
                "highlightSeries": ["**Red**"],
            },
            ("Q1", "Q2", "pts", "Red"),
        ),
        (
            {
                "type": "heatmap",
                "columns": ["`Coding`", "*Math*"],
                "rowLabels": ["~~Kimi~~", "GPT"],
                "rows": [[80, 60], [75, 90]],
            },
            ("Coding", "Math", "Kimi", "GPT"),
        ),
        (
            {
                "type": "scatter",
                "xLabel": "*Hours*",
                "yLabel": "`Items`",
                "data": [[1, 2], [3, 4]],
                "labels": ["`A`", "**B**"],
            },
            ("Hours", "Items", "A", "B"),
        ),
        (
            {
                "type": "computer_setup",
                "description": "Press the `shortcut` **once**.",
                "suggestedShortcut": "alt+space",
            },
            ("Press the shortcut once.",),
        ),
        (
            {
                "type": "actions",
                "title": "Next *steps*",
                "description": "Pick **one** below.",
                "items": [
                    {
                        "label": "Open `Agents`",
                        "description": "See *all* agents",
                        "target": "agents",
                    }
                ],
            },
            ("Next steps", "Pick one below.", "Open Agents — See all agents"),
        ),
        (
            {
                "type": "preferences",
                "description": "Tell me *how* you work.",
                "fields": [
                    {
                        "id": "style",
                        "label": "Which **style**?",
                        "kind": "single",
                        "options": ["*Fast*", "`Slow`"],
                        "default": "*Fast*",
                    }
                ],
            },
            ("Tell me how you work.", "Which style? Fast, Slow (default: Fast)"),
        ),
    ],
)
def test_chart_and_card_labels_render_inline_markdown(payload, expected) -> None:
    source = "```lop-ui\n" + json.dumps({"title": "T", **payload}) + "\n```"
    visible = terminal_inline_ui(source, streaming=False)
    plain = flatten(_markdown(visible), 120).plain
    for fragment in expected:
        assert fragment in plain, fragment
    assert "`" not in plain and "*" not in plain and "~~" not in plain and "&#" not in plain
