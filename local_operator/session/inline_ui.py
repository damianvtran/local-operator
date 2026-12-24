"""Request-only discovery for negotiated inline widgets in an ordinary answer."""

from __future__ import annotations

from typing import TypedDict

# Request-only discovery pointer. Full schemas and examples stay in the
# packaged guide; the canonical one-line example here keeps a model that skips
# the guide from guessing a shape the closed validator would drop.
INSTRUCTIONS = (
    "Inline visuals are available in this viewer: a top-level lop-ui fenced JSON block "
    "renders charts (bar, line, pie, scatter, histogram, heatmap, series), tables, "
    "spreadsheets and interactive cards. Prefer a compact visual when the answer compares "
    "numbers, benchmarks or options, shows a trend, ranking, distribution or composition, "
    "or has multi-row data; use an inline table instead of a Markdown table, add a chart "
    "beside exact tables, and highlight the items the user asked about. Read "
    "guide://inline-ui for the strict schema (unknown types or fields are dropped) before "
    'your first block, e.g. {"type":"bar","title":"...","data":[["A",1],["B",2]],'
    '"highlight":["A"]}. Emit blocks between prose and keep the takeaway in normal prose.'
)


def instructions_for(surface: str | None, *, viewer_capable: bool = False) -> str | None:
    """The in-process terminal stamps its default at admission; others negotiate."""
    if surface in {"tui", "desktop", "mobile"} and viewer_capable:
        return INSTRUCTIONS
    return None


class InlineUiOptIn(TypedDict, total=False):
    inline_ui: bool


def inline_ui_opt_in(enabled: bool | int) -> InlineUiOptIn:
    """Omit the key on legacy-compatible internal calls, without an untyped splat."""
    return {"inline_ui": True} if enabled else {}


class InlineUiProviderLoginOptIn(TypedDict, total=False):
    inline_ui_provider_login: bool


def inline_ui_provider_login_opt_in(enabled: bool | int) -> InlineUiProviderLoginOptIn:
    """Omit the provider reader declaration unless every viewer gate enabled it."""
    return {"inline_ui_provider_login": True} if enabled else {}
