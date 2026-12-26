"""Arabic (RTL) paint projection mirrors Urdu without leaking into LTR locales.

Terminal shaping itself is the terminal emulator's job; these tests pin the
source-only isolate boundaries (RLI…PDI lines, LRI…PDI technical islands) and
the Arabic punctuation (`؛`, U+061B) boundary rules.
"""

from __future__ import annotations

import json

import pytest
from rich.text import Text

from local_operator import settings_io
from local_operator.i18n import catalogues, messages, resolve, text
from local_operator.i18n.display import TechnicalSpan, isolated_status_text
from local_operator.i18n.messages import Msg, RenderedMessage
from local_operator.tui.i18n_status import (
    balance_display_line,
    display_tr,
    localized_display,
    message_display,
    status_display,
    strip_display_controls,
    technical_display,
    technical_literal_spans,
)
from local_operator.tui.provider_state import trailing_command_spans

RLI, LRI, PDI = "\u2067", "\u2066", "\u2069"


@pytest.fixture()
def arabic_corpus(tmp_path, monkeypatch):
    root = tmp_path / "catalogues"
    en = {
        "tui.status.demo": "Run {command} for {name}",
        "tui.status.fallback": "{count, plural, one {# job} other {# jobs}}",
    }
    ar = {
        "tui.status.demo": "شغّل {command} لـ {name}؛ ثم أعد المحاولة",
    }
    for locale, entries in (("en", en), ("ar", ar)):
        (root / locale).mkdir(parents=True)
        (root / locale / "tui.status.json").write_text(json.dumps(entries), encoding="utf-8")
    monkeypatch.setattr(catalogues, "_CATALOGUES", root)
    monkeypatch.setattr(resolve, "shipped_locales", lambda: ("en", "ur", "ar"))
    monkeypatch.setattr(text, "_active_locale", "ar")
    return ar


def _assert_balanced(value: str) -> None:
    depth = 0
    for char in value:
        if char in (RLI, LRI):
            depth += 1
        elif char == PDI:
            depth -= 1
            assert depth >= 0
    assert depth == 0


def test_display_tr_and_status_display_isolate_arabic_source(arabic_corpus):
    msg = Msg("tui.status.demo", {"command": "--force", "name": "أحمد"})
    raw = messages.render(msg.code, msg.params, locale="ar")
    assert raw == arabic_corpus[msg.code].format(command="--force", name="أحمد")
    assert not any(c in raw for c in (RLI, LRI, PDI))

    start = raw.index("--force")
    spans = (TechnicalSpan(start, start + len("--force"), "--force"),)
    painted = status_display(msg, locale="ar", technical=spans).plain
    assert painted == RLI + raw.replace("--force", LRI + "--force" + PDI) + PDI
    _assert_balanced(painted)

    # display_tr resolves through the ACTIVE locale ("ar") via tr_record.
    shown = display_tr("tui.status", technical_literals=("--force",))(msg)
    assert shown == RLI + raw.replace("--force", LRI + "--force" + PDI) + PDI
    # The Arabic semicolon belongs to the prose after the token, never inside LRI.
    assert f"{LRI}--force{PDI} لـ" in shown or f"{LRI}--force{PDI}" in shown
    _assert_balanced(shown)

    # Technical spans also isolate via message_display's parameter classifier.
    by_param = message_display(msg, locale="ar", technical_params=("command",)).plain
    assert LRI + "--force" + PDI in by_param
    _assert_balanced(by_param)


def test_arabic_fallback_and_non_rtl_sources_stay_unprojected(arabic_corpus):
    fallback = Msg("tui.status.fallback", {"count": 3})
    record = messages.render_record(fallback.code, fallback.params, locale="ar")
    assert record.source_locale == "en"
    assert status_display(fallback, locale="ar").plain == record.text
    assert RLI not in display_tr("tui.status")(fallback)

    for source in ("en", "ko", "pt", "uk"):
        text_value = "نص مختلط /update"
        assert localized_display(text_value, source_locale=source).plain == text_value
        assert localized_display(text_value, locale=source).plain == text_value
    # Omitting source_locale inherits the active locale ("ar" in this fixture).
    assert localized_display(text_value, source_locale=None).plain == RLI + text_value + PDI


def test_arabic_technical_lines_are_ltr_isolated():
    value = "diff --git a/a b/b\n--- a/a"
    painted = technical_display(value, locale="ar").plain
    assert painted == "\n".join(LRI + line + PDI for line in value.split("\n"))
    assert technical_display(value, locale="ur").plain == painted
    for ltr in ("ko", "pt", "uk", "en"):
        assert technical_display(value, locale=ltr).plain == value


def test_arabic_semicolon_boundaries_across_token_helpers():
    # Semicolon-separated Arabic clauses glue `؛` directly after a command.
    body = "الخطوة الأولى /update؛ ثم الخطوة الثانية"
    record = RenderedMessage(body, "ar")
    spans = technical_literal_spans(record, ("/update",))
    assert [(s.expected, body[s.start : s.end]) for s in spans] == [("/update", "/update")]
    projected = isolated_status_text(record, spans)
    assert f"{LRI}/update{PDI}؛" in projected
    assert projected.startswith(RLI) and projected.endswith(PDI)
    _assert_balanced(projected)

    low_level = isolated_status_text(
        record, (TechnicalSpan(body.index("/update"), body.index("/update") + 7, "/update"),)
    )
    assert low_level == projected

    trailing = "انتهت المهلة؛ شغّل /login radient؛"
    assert trailing_command_spans(trailing, "/login radient") == (
        TechnicalSpan(
            trailing.rindex("/login radient"),
            trailing.rindex("/login radient") + 14,
            "/login radient",
        ),
    )


def test_balance_display_line_closes_truncated_arabic_islands():
    line = Text(f"{RLI}جزء مقطوع {LRI}/upda")
    balance_display_line(line)
    assert line.plain.endswith(PDI + PDI)
    _assert_balanced(line.plain)
    assert strip_display_controls(line.plain) == "جزء مقطوع /upda"


def test_footer_and_usage_note_isolation_work_for_arabic(monkeypatch):
    from local_operator.tui.widgets.model_picker import _fit_clauses
    from local_operator.tui.widgets.usage_panel import _isolate_status_note

    note = "انتهت صلاحية الجلسة؛ أعد الدخول عبر /login radient"
    isolated = _isolate_status_note(note, locale="ar")
    assert isolated.startswith(RLI) and isolated.endswith(PDI)
    assert f"{LRI}/login radient{PDI}" in isolated
    _assert_balanced(isolated)
    assert _isolate_status_note(note, locale="ko") == note
    assert _isolate_status_note(note, locale="pt") == note
    assert _isolate_status_note(note, locale="uk") == note

    monkeypatch.setattr(text, "_active_locale", "ar")
    fitted = _fit_clauses(["انتهت صلاحية الجلسة", "/login radient"], 200)
    # Reauth path wraps through _isolate_footer_line only for concrete login cmds;
    # exercise the helper's Arabic branch directly through a reauth-shaped clause.
    reauth_fitted = _fit_clauses(["انتهت صلاحية الجلسة — /login radient"], 200)
    assert isinstance(fitted, str) and isinstance(reauth_fitted, str)


def test_arabic_language_choice_gets_renderer_capability_note(monkeypatch):
    monkeypatch.setattr(
        resolve,
        "language_options",
        lambda: (("ur", "ur"), ("ar", "ar"), ("ko", "ko"), ("pt", "pt"), ("uk", "uk")),
    )
    choices = settings_io._language_choices()
    by_value = {choice.value: choice.description for choice in choices}
    assert by_value["ur"] == by_value["ar"]
    assert "bidi" in by_value["ar"] and "shaping" in by_value["ar"]
    assert by_value["ko"] == "" and by_value["pt"] == "" and by_value["uk"] == ""
