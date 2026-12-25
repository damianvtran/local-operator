"""Request-only discovery for negotiated inline widgets in an ordinary answer."""

from __future__ import annotations

from typing import TypedDict

# Request-only discovery pointer. Full schemas and examples stay in the
# packaged guide; the canonical one-line example here keeps a model that skips
# the guide from guessing a shape the closed validator would drop.
INSTRUCTIONS = (
    "Inline visuals are available: a top-level lop-ui fenced JSON block renders charts "
    "(bar, line, pie, scatter, histogram, heatmap, series), tables, spreadsheets and cards. "
    "Prefer a visual over a Markdown table or long numeric prose for comparisons, benchmarks, "
    "options, trends, rankings or multi-row data; highlight the items the user asked about "
    "and name scatter points. "
    "Read guide://inline-ui for the closed schema before your first block. Shapes: "
    'chart {"type":"bar","title":"...","data":[["A",1],["B",2]],"highlight":["A"]}; '
    'table {"type":"table","title":"...","columns":["Name","Score"],"rows":[["A",1]]}. '
    "Keep the takeaway in prose."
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
