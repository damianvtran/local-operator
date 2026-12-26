"""Request-only discovery for negotiated inline widgets in an ordinary answer."""

from __future__ import annotations

from typing import TypedDict

# Request-only discovery pointer. Full schemas stay in the packaged guide; the
# canonical one-line examples here keep a model from guessing a shape the closed
# validator would drop WITHOUT gating a basic chart on a guide-read round trip
# (models given "read the guide before your first block" rarely emitted charts at
# all). Non-chart component shapes stay on demand via guide://inline-ui.
INSTRUCTIONS = (
    "Inline visuals are available: a top-level lop-ui fenced JSON block renders charts "
    "(bar, line, pie, scatter, histogram, heatmap, series), tables, spreadsheets, "
    "labeled image grids and cards. "
    "Prefer a visual over a Markdown table or long numeric prose for progress metrics, "
    "comparisons, benchmarks, trends or rankings; highlight what the user asked about. "
    'Shapes: chart {"type":"bar","title":"...","data":[["A",1],["B",2]],"highlight":["A"]} '
    '(line for trends); table {"type":"table","title":"...","columns":["Name","Score"],'
    '"rows":[["A",1]]}; image grid {"type":"image_grid","title":"Before and after","columns":2,'
    '"images":[{"src":"/abs/b1.png","label":"Before"},{"src":"/abs/a1.png","label":"After"}]} '
    "(local absolute paths; row-major pairs). Other types: guide://inline-ui. "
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


class InlineUiImageGridOptIn(TypedDict, total=False):
    inline_ui_image_grid: bool


def inline_ui_image_grid_opt_in(enabled: bool | int) -> InlineUiImageGridOptIn:
    """Omit the image-grid reader declaration unless base and grid gates enabled it."""
    return {"inline_ui_image_grid": True} if enabled else {}
