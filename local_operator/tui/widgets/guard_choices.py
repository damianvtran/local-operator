"""Localized, non-fallback Guard cards. All painted names stay local to this host."""

from __future__ import annotations

from dataclasses import dataclass

from local_operator.guard.optional_consent import AI, Choice, display_name
from local_operator.i18n.display import TechnicalSpan, isolated_status_text
from local_operator.i18n.keys import tui_guard as k
from local_operator.i18n.messages import Msg
from local_operator.i18n.resolve import RTL_LOCALES
from local_operator.i18n.text import active_locale, tr_record

_resolve = tr_record("tui.guard")


def _paint(msg: Msg) -> str:
    rendered = _resolve(msg)
    if rendered.source_locale != active_locale() or not rendered.text.strip():
        raise ValueError("unavailable Guard disclosure")
    spans = []
    if rendered.source_locale in RTL_LOCALES:
        for token in (
            "DeepSeek V4.1 Flash 1214 (FP8)",
            "OpenRouter",
            "InferenceNet",
            "/guard",
            "14",
        ):
            at = rendered.text.find(token)
            if at >= 0 and not msg.params and (at == 0 or rendered.text[at - 1].isspace()):
                spans.append(TechnicalSpan(at, at + len(token), token))
    return isolated_status_text(rendered, spans)


def names(org: str, device: str) -> dict[str, str]:
    def label(value: str) -> str:
        clean = display_name(value)
        return f"\u2068{clean}\u2069" if active_locale() in RTL_LOCALES else clean

    return {"org": label(org), "device": label(device)}


@dataclass(frozen=True)
class Card:
    title: str
    identity: str
    summary: str
    details: str
    how_to_stop: str
    skip: str
    allow: str
    more: str
    less: str
    locale: str


def disclosure(choice: Choice, device: str) -> Card | None:
    ai = choice.item == AI
    try:
        name = _resolve(k.optional_device(**names(choice.org_display_name, device)))
        if name.source_locale != active_locale() or not display_name(device):
            return None
        return Card(
            _paint(k.optional_ai_title() if ai else k.optional_safety_title()),
            name.text,
            _paint(k.optional_ai_summary() if ai else k.optional_safety_summary()),
            _paint(k.optional_ai_details() if ai else k.optional_safety_details()),
            _paint(k.optional_stop_help()),
            _paint(k.optional_ai_skip() if ai else k.optional_safety_skip()),
            _paint(k.optional_ai_allow() if ai else k.optional_safety_allow()),
            _paint(k.optional_details()),
            _paint(k.optional_less()),
            active_locale(),
        )
    except ValueError:
        # The normal English fallback is useful for passive UI, never a grant.
        return None
