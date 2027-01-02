"""Request-only discovery for negotiated inline widgets in an ordinary answer."""

from __future__ import annotations

from concurrent.futures import Future
from contextvars import ContextVar
from typing import TypedDict

# The runtime notes a picker's surface *before* answering it. The tool can
# resume on another loop before the handle returns, so a racing provider
# boundary needs the outcome, not the provisional surface or the answer value.
# Scope the decision only to the synchronous note, never to the tool itself.
direct_answer_decision: ContextVar[Future[bool] | None] = ContextVar(
    "inline_ui_direct_answer_decision", default=None
)

# Request-only discovery pointer. Full schemas stay in the packaged guide; the
# canonical one-line examples here keep a model from guessing a shape the closed
# validator would drop WITHOUT gating a basic chart on a guide-read round trip
# (models given "read the guide before your first block" rarely emitted charts at
# all). `timeline` gets a one-liner too so history never degenerates into a bar
# chart of years-since; other non-chart shapes stay on demand via guide://inline-ui.
# Kept <1000 chars (pinned by test_inline_image_grid) to bound prompt overhead.
INSTRUCTIONS = (
    "Inline visuals: a top-level lop-ui fence renders charts (bar, line, pie, scatter, "
    "histogram, heatmap, series), timelines, tables, spreadsheets, image grids, cards. Prefer "
    "visuals for comparisons, trends, rankings; highlight the subject. Use timeline (not bar of "
    "years-since) for history, chronology, or milestones; line for numeric trends over time. "
    "Shapes: "
    'bar {"type":"bar","title":"T","data":[["A",1],["B",2]],"highlight":["A"]}; '
    'table {"type":"table","title":"T","columns":["A","B"],"rows":[["x",1]]}; '
    'timeline {"type":"timeline","title":"T","events":[{"date":"1833",'
    '"label":"Factory Act","description":"Inspectors added"}],"highlight":["Factory Act"]} '
    "(1–32 events, date verbatim, highlight 1–8 labels); "
    'image_grid {"type":"image_grid","title":"Pair","columns":2,'
    '"images":[{"src":"/abs/b1.png","label":"Before"},{"src":"/abs/a1.png","label":"After"}]} '
    "(cols 1–4 default 2; 1–16 local raster /abs/... paths). "
    "Other types: guide://inline-ui. Keep takeaway in prose."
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
