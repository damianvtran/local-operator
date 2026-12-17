"""Unit tests for inline session mentions (`[Name](session://<id>)`) in the TUI."""

from __future__ import annotations

import io
from types import SimpleNamespace
from typing import Iterator

import pytest
from rich.console import Console
from rich.style import Style
from rich.text import Span, Text
from textual.geometry import Offset
from textual.selection import Selection

from local_operator.tui import bindings, theme
from local_operator.tui.link_targets import extract_links
from local_operator.tui.markdown_theme import brand_markdown_theme
from local_operator.tui.session_ink import style_session_mentions
from local_operator.tui.widgets.assistant import AssistantBlock, _markdown, flatten


@pytest.fixture(autouse=True)
def _restore_theme() -> Iterator[None]:
    original = theme.current_theme()
    theme.set_theme("dark")
    yield
    theme.set_theme(original)


def _render_ansi(text: Text, width: int = 80) -> str:
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=width,
        force_terminal=True,
        color_system="truecolor",
        theme=brand_markdown_theme(),
    )
    console.print(text, end="")
    return buf.getvalue()


def _contrast(hex_a: str, hex_b: str) -> float:
    def _lin(ch: int) -> float:
        s = ch / 255
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    def _lum(hx: str) -> float:
        v = hx.lstrip("#")
        r, g, b = (int(v[i : i + 2], 16) for i in (0, 2, 4))
        return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)

    la, lb = sorted((_lum(hex_a), _lum(hex_b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _spans_covering(text: Text, needle: str) -> list[Span]:
    start = text.plain.index(needle)
    end = start + len(needle)
    return [sp for sp in text.spans if sp.start < end and sp.end > start]


def test_valid_session_mention_is_styled_and_stripped_of_osc8() -> None:
    rows = flatten(_markdown("Check [Build fix](session://a1b2c3d4e5f6) now."), 80)
    style_session_mentions(rows, action=lambda sid: f"app.open_session_mention({sid!r})")

    spans = _spans_covering(rows, "Build fix")
    assert spans
    for sp in spans:
        assert isinstance(sp.style, Style)
        assert sp.style.link is None
        assert sp.style.bold is True
        assert sp.style.underline is False
        assert sp.style.color == bindings.style("session.mention").color
        assert sp.style.bgcolor is not None
        assert sp.style.bgcolor.name == bindings.ground_hex("session.mention_ground")
        assert sp.style.meta.get("@click") == "app.open_session_mention('a1b2c3d4e5f6')"

    ansi = _render_ansi(rows)
    assert "\x1b]8;" not in ansi
    assert "session://" not in ansi


def test_uppercase_scheme_is_accepted_and_styled() -> None:
    rows = flatten(_markdown("See [Release](SESSION://Rel_01-abc)."), 80)
    style_session_mentions(rows, action=lambda sid: f"app.open_session_mention({sid!r})")

    spans = _spans_covering(rows, "Release")
    assert spans
    assert all(isinstance(sp.style, Style) and sp.style.link is None for sp in spans)
    assert all(
        isinstance(sp.style, Style)
        and sp.style.meta.get("@click") == "app.open_session_mention('Rel_01-abc')"
        for sp in spans
    )


def test_nested_formatting_inside_mention_label_strips_link_and_preserves_italic() -> None:
    rows = flatten(_markdown("See [**Bold** *fix*](session://abc123)."), 80)
    style_session_mentions(rows, action=lambda sid: f"app.open_session_mention({sid!r})")

    bold_spans = _spans_covering(rows, "Bold")
    italic_spans = _spans_covering(rows, "fix")
    assert bold_spans and italic_spans
    for sp in bold_spans + italic_spans:
        assert isinstance(sp.style, Style)
        assert sp.style.link is None
        assert sp.style.bold is True
        assert sp.style.meta.get("@click") == "app.open_session_mention('abc123')"
    assert any(isinstance(sp.style, Style) and sp.style.italic for sp in italic_spans)


def test_inline_code_and_code_fences_are_untouched() -> None:
    source = (
        "Literal `[Build fix](session://a1b2c3d4e5f6)` in prose.\n\n"
        "```markdown\n[Build fix](session://a1b2c3d4e5f6)\n```\n"
    )
    rows = flatten(_markdown(source), 80)
    style_session_mentions(rows, action=lambda sid: f"app.open_session_mention({sid!r})")

    assert "[Build fix](session://a1b2c3d4e5f6)" in rows.plain
    for sp in rows.spans:
        if isinstance(sp.style, Style):
            assert sp.style.link is None
            assert "@click" not in sp.style.meta
    assert "\x1b]8;" not in _render_ansi(rows)


@pytest.mark.parametrize(
    "bad_href",
    [
        "session://../escape",
        "session://a/b",
        "session://a.b",
        "session://abc?q=1",
        "session://abc#frag",
        "session://-leading",
        "session:bare",
    ],
)
def test_malformed_session_links_strip_osc8_and_degrade_to_plain_text(bad_href: str) -> None:
    rows = flatten(_markdown(f"See [Bad link]({bad_href}) here."), 80)
    style_session_mentions(rows, action=lambda sid: f"app.open_session_mention({sid!r})")

    spans = _spans_covering(rows, "Bad link")
    assert spans
    plain_color = bindings.style("markdown.paragraph").color
    for sp in spans:
        assert isinstance(sp.style, Style)
        assert sp.style.link is None
        assert sp.style.underline is False
        assert sp.style.color == plain_color
        assert sp.style.bgcolor is None
        assert "@click" not in sp.style.meta

    ansi = _render_ansi(rows)
    assert "\x1b]8;" not in ansi
    assert "session:" not in ansi


@pytest.mark.parametrize("highlight", [True, False], ids=["assistant", "external"])
def test_bridge_links_are_inert_labels_even_when_malformed(highlight: bool) -> None:
    source = (
        "[#ops](bridge://bcv_12345678) [*Alert*](bridge://bcv_12345678/bcmsg_a) "
        "[Reply](bridge://bcv_12345678/bcmsg_a/bcmsg_b) [Bad](BRIDGE://../bad) "
        "[Bare](bridge:invalid)"
    )
    rows = flatten(_markdown(source), 80)
    style_session_mentions(rows, action=lambda _: pytest.fail("not a session"), highlight=highlight)

    assert rows.plain.rstrip() == "#ops Alert Reply Bad Bare"
    assert not extract_links(source)
    assert "\x1b]8;" not in _render_ansi(rows)
    for span in rows.spans:
        assert isinstance(span.style, Style)
        assert span.style.link is None
        assert "@click" not in span.style.meta
        assert not span.style.underline
    assert any(s.style.italic for s in _spans_covering(rows, "Alert") if isinstance(s.style, Style))


def test_external_http_links_remain_untouched() -> None:
    rows = flatten(
        _markdown("See [Build fix](session://a1b2c3) and [Docs](https://example.com)."), 80
    )
    style_session_mentions(rows, action=lambda sid: f"app.open_session_mention({sid!r})")

    docs_spans = _spans_covering(rows, "Docs")
    assert any(
        isinstance(sp.style, Style) and sp.style.link == "https://example.com" for sp in docs_spans
    )
    mention_spans = _spans_covering(rows, "Build fix")
    assert all(isinstance(sp.style, Style) and sp.style.link is None for sp in mention_spans)


def test_highlight_false_strips_valid_mentions_to_plain_text() -> None:
    rows = flatten(_markdown("Untrusted [Build fix](session://a1b2c3d4e5f6) body."), 80)
    style_session_mentions(
        rows,
        action=lambda sid: f"app.open_session_mention({sid!r})",
        highlight=False,
    )

    spans = _spans_covering(rows, "Build fix")
    assert spans
    plain_color = bindings.style("markdown.paragraph").color
    for sp in spans:
        assert isinstance(sp.style, Style)
        assert sp.style.link is None
        assert sp.style.underline is False
        assert sp.style.color == plain_color
        assert sp.style.bgcolor is None
        assert "@click" not in sp.style.meta
    assert "\x1b]8;" not in _render_ansi(rows)


def test_assistant_block_streaming_and_finalized_style_mentions_and_copy_clean() -> None:
    block = AssistantBlock()
    # Two paragraphs so the first freezes into _frozen_flat and the second stays live tail.
    source = (
        "First [Prefix run](session://pref_111) settled.\n\n"
        "Second [Tail run](session://tail_222) and [Bad](session://../nope) live."
    )
    block.update_text(source)

    streaming = block.renderable
    assert isinstance(streaming, Text)
    for label, sid in (("Prefix run", "pref_111"), ("Tail run", "tail_222")):
        spans = _spans_covering(streaming, label)
        assert spans
        assert all(isinstance(sp.style, Style) and sp.style.link is None for sp in spans)
        assert all(
            isinstance(sp.style, Style)
            and sp.style.meta.get("@click") == f"app.open_session_mention({sid!r})"
            for sp in spans
        )
    bad_spans = _spans_covering(streaming, "Bad")
    assert bad_spans
    assert all(
        isinstance(sp.style, Style) and sp.style.link is None and "@click" not in sp.style.meta
        for sp in bad_spans
    )
    assert "\x1b]8;" not in _render_ansi(streaming)

    # Finalize and verify selection/copy is clean on both whole-message and sub-line drags.
    block.finalize_text()
    finalized = block.renderable
    assert isinstance(finalized, Text)
    assert "\x1b]8;" not in _render_ansi(finalized)

    # Whole-message selection copies original Markdown cleanly.
    last_row = finalized.plain.count("\n")
    whole = block.get_selection(Selection(Offset(0, 0), Offset(80, last_row)))
    assert whole is not None
    assert "[Prefix run](session://pref_111)" in whole[0]
    assert "[Tail run](session://tail_222)" in whole[0]

    # Sub-line drag over just the mention label copies the clean label text.
    first_line = finalized.plain.split("\n")[0]
    col_start = first_line.index("Prefix run")
    col_end = col_start + len("Prefix run")
    sub = block.get_selection(Selection(Offset(col_start, 0), Offset(col_end, 0)))
    assert sub is not None
    assert sub[0] == "Prefix run"

    # Theme switch re-inks the mention ground and foreground cleanly.
    theme.set_theme("light")
    block.retheme()
    rethemed = block.renderable
    assert isinstance(rethemed, Text)
    light_spans = _spans_covering(rethemed, "Prefix run")
    assert light_spans
    assert all(
        isinstance(sp.style, Style)
        and sp.style.bgcolor is not None
        and sp.style.bgcolor.name == theme.semantic_color("surface", "light")
        and sp.style.link is None
        for sp in light_spans
    )


def test_link_targets_excludes_session_scheme() -> None:
    text = "See [Build fix](session://a1b2c3d4e5f6) and [Docs](https://example.com/a)."
    assert extract_links(text) == ["https://example.com/a"]


@pytest.mark.parametrize("theme_name", theme.available_themes())
def test_session_mention_contrast_across_all_themes(theme_name: str) -> None:
    theme.set_theme(theme_name)
    fg_hex = bindings.style("session.mention").color
    assert fg_hex is not None
    bg_hex = bindings.ground_hex("session.mention_ground")
    assert _contrast(fg_hex.get_truecolor().hex, bg_hex) >= 4.0, theme_name
    # Also verify By-response muted narration foreground against the mention ground.
    muted_hex = theme.semantic_color("muted", theme_name)
    assert _contrast(muted_hex, bg_hex) >= 4.5, theme_name


def test_action_open_session_mention_validates_and_switches() -> None:
    from local_operator.tui.app import OperatorApp

    notices: list[tuple[str, str]] = []
    switched: list[str] = []
    sentinel_screen = object()

    app = SimpleNamespace(
        screen=sentinel_screen,
        screen_stack=[sentinel_screen],
        _session=SimpleNamespace(session_id="current_123"),
        _sidebar_navigation=object(),
        _system_notice=lambda body, kind="info": notices.append((body, kind)),
        _select_sidebar_session=lambda sid: switched.append(sid),
    )

    # Invalid ids are silently rejected.
    for bad in ("", "../escape", "a/b", "abc\n"):
        OperatorApp.action_open_session_mention(app, bad)  # type: ignore[arg-type]
    assert not notices and not switched

    # Active session posts a clean info notice without switching.
    OperatorApp.action_open_session_mention(app, "current_123")  # type: ignore[arg-type]
    assert notices == [("already viewing this session", "info")]
    assert not switched

    # Another valid session delegates to _select_sidebar_session.
    OperatorApp.action_open_session_mention(app, "target_456")  # type: ignore[arg-type]
    assert switched == ["target_456"]

    # When a modal screen is open, clicks are ignored.
    app.screen = object()
    OperatorApp.action_open_session_mention(app, "target_789")  # type: ignore[arg-type]
    assert switched == ["target_456"]


@pytest.mark.asyncio
async def test_assistant_block_pilot_click_opens_valid_mention_and_never_leaks_link_at() -> None:
    from textual.app import App, ComposeResult

    class _MentionTestApp(App[None]):
        def __init__(self) -> None:
            super().__init__()
            self.opened: list[str] = []
            self.external: list[str] = []

        def compose(self) -> ComposeResult:
            yield AssistantBlock()

        def action_open_session_mention(self, session_id: str) -> None:
            self.opened.append(session_id)

        def open_transcript_link(self, url: str) -> None:
            self.external.append(url)

    app = _MentionTestApp()
    async with app.run_test(size=(80, 12)) as pilot:
        block = app.query_one(AssistantBlock)
        block.commit_text(
            "See [Build fix](session://a1b2c3d4e5f6), [Bad](session://../bad) "
            "and [Ops](bridge://bcv_12345678) now."
        )
        await pilot.pause()

        rendered = block.renderable
        assert isinstance(rendered, Text)
        x_valid = rendered.plain.index("Build fix") + 2
        x_bad = rendered.plain.index("Bad") + 1
        x_bridge = rendered.plain.index("Ops") + 1

        assert block.link_at(x_valid, 0) is None
        assert block.link_at(x_bad, 0) is None
        assert block.link_at(x_bridge, 0) is None

        await pilot.click(AssistantBlock, offset=(x_valid, 0))
        await pilot.pause()
        await pilot.click(AssistantBlock, offset=(x_bad, 0))
        await pilot.pause()
        await pilot.click(AssistantBlock, offset=(x_bridge, 0))
        await pilot.pause()

        assert app.opened == ["a1b2c3d4e5f6"]
        assert app.external == []
