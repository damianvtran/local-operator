"""Compact, model-visible renderings of the companion's passive pointer context.

Design §4.14: the companion attaches an additive ``user_pointer`` to ``/status``
and ``/observe`` responses, and an ``/observe`` with ``pointer_history_s`` also
returns the bounded passive ``pointer_trail``. The raw wire models live in
:mod:`local_operator.computer_use.protocol`; this module turns them into the
small deterministic summaries shared by the ``computer`` tool surface
(``status``/``observe`` text) and the reflex prompt, so both loops read the
pointer the same way. Pure helpers only — no I/O, no heuristics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from local_operator.computer_use.protocol import (
    PointerTrail,
    PointerTrailWaypoint,
    Rect,
    UserPointer,
)

#: Default window for the reflex trail: the companion ring buffer's default span.
POINTER_TRAIL_WINDOW_MS = 10_000
#: Down-sampled polyline bound for the ``observe`` text the model reads.
MAX_TRAIL_SUMMARY_POINTS = 40
#: Tighter polyline bound for the reflex prompt (kept compact on purpose).
REFLEX_TRAIL_SUMMARY_POINTS = 16
#: Longest element name rendered into pointer summaries.
_MAX_ELEMENT_NAME_CHARS = 80
#: Longest display id rendered into pointer summaries.
_MAX_ELEMENT_ID_CHARS = 128


def _number(value: float) -> int | float:
    """Round a display-point coordinate into the smallest JSON-safe number."""
    rounded = round(float(value), 1)
    return int(rounded) if rounded == int(rounded) else rounded


def format_user_pointer(pointer: UserPointer | None) -> str:
    """Render the current pointer: position, display id and element under it."""
    if pointer is None:
        return "unavailable"
    where = f"({_number(pointer.x)}, {_number(pointer.y)})"
    if pointer.display_id:
        where += f" display={pointer.display_id[:_MAX_ELEMENT_ID_CHARS]}"
    element = pointer.element
    if element is None:
        target = "element=none"
    else:
        parts = [element.app_id[:_MAX_ELEMENT_ID_CHARS]]
        if element.role:
            parts.append(element.role)
        if element.name:
            parts.append(f'"{element.name[:_MAX_ELEMENT_NAME_CHARS]}"')
        target = "element=" + " ".join(parts)
    return f"{where} {target}"


def coerce_user_pointer(value: Any) -> UserPointer | None:
    """Return a validated :class:`UserPointer` from a wire value, or ``None``.

    Tolerates stubs and older companions that omit the field entirely.
    """
    if isinstance(value, UserPointer):
        return value
    if isinstance(value, Mapping):
        try:
            return UserPointer.model_validate(dict(value))
        except ValidationError:
            return None
    return None


def coerce_pointer_trail(value: Any) -> PointerTrail | None:
    """Return a validated :class:`PointerTrail` from a wire value, or ``None``."""
    if isinstance(value, PointerTrail):
        return value
    if isinstance(value, Mapping):
        try:
            return PointerTrail.model_validate(dict(value))
        except ValidationError:
            return None
    return None


def _bbox(points: Sequence[PointerTrailWaypoint]) -> Rect | None:
    if not points:
        return None
    xs = [point.x for point in points]
    ys = [point.y for point in points]
    return Rect(
        x=min(xs),
        y=min(ys),
        width=max(xs) - min(xs),
        height=max(ys) - min(ys),
    )


def clip_pointer_trail(trail: PointerTrail, *, max_age_ms: int | None = None) -> PointerTrail:
    """Clip ``trail`` to samples no older than ``max_age_ms`` before snapshot time.

    ``t_ms`` is the age before the snapshot instant (0 = at snapshot, larger =
    older), so a bound keeps the most recent window. Dropping samples recomputes
    ``bbox`` from the kept points (``None`` when no point remains).
    """
    if max_age_ms is None:
        return trail
    points = tuple(point for point in trail.points if point.t_ms <= max_age_ms)
    clicks = tuple(click for click in trail.clicks if click.t_ms <= max_age_ms)
    dwells = tuple(dwell for dwell in trail.dwells if dwell.start_ms <= max_age_ms)
    if (
        len(points) == len(trail.points)
        and len(clicks) == len(trail.clicks)
        and len(dwells) == len(trail.dwells)
    ):
        return trail
    return trail.model_copy(
        update={
            "points": points,
            "clicks": clicks,
            "dwells": dwells,
            "bbox": _bbox(points),
            "span_s": min(trail.span_s, max_age_ms / 1000.0),
        }
    )


def shift_pointer_trail(trail: PointerTrail, delta_ms: int) -> PointerTrail:
    """Re-base every trail age from capture time to snapshot time.

    Ages are milliseconds *before* the snapshot instant; a trail captured
    ``delta_ms`` earlier has all of its ages grown by ``delta_ms``.
    """
    if delta_ms <= 0 or not (trail.points or trail.clicks or trail.dwells):
        return trail
    return trail.model_copy(
        update={
            "points": tuple(
                point.model_copy(update={"t_ms": point.t_ms + delta_ms}) for point in trail.points
            ),
            "clicks": tuple(
                click.model_copy(update={"t_ms": click.t_ms + delta_ms}) for click in trail.clicks
            ),
            "dwells": tuple(
                dwell.model_copy(
                    update={
                        "start_ms": dwell.start_ms + delta_ms,
                        "end_ms": dwell.end_ms + delta_ms,
                    }
                )
                for dwell in trail.dwells
            ),
        }
    )


def downsample_waypoints(
    points: Sequence[PointerTrailWaypoint], max_points: int
) -> list[PointerTrailWaypoint]:
    """Uniformly thin ``points`` (oldest -> newest) to at most ``max_points``.

    Keeps the first and last sample so the rendered polyline still starts and
    ends where the real trail did.
    """
    if max_points <= 0:
        return []
    if len(points) <= max_points:
        return list(points)
    if max_points == 1:
        return [points[-1]]
    step = (len(points) - 1) / (max_points - 1)
    return [points[round(index * step)] for index in range(max_points)]


def _waypoint_tuple(point: PointerTrailWaypoint) -> list[int | float]:
    return [_number(point.x), _number(point.y), int(point.t_ms)]


def summarize_pointer_trail(
    trail: PointerTrail,
    *,
    max_points: int = MAX_TRAIL_SUMMARY_POINTS,
    max_age_ms: int | None = None,
) -> dict[str, Any]:
    """Compact JSON-safe summary of a pointer trail.

    The raw trail stays in the structured tool details; this summary bounds the
    polyline and the click markers (both down-sampled oldest -> newest to at most
    ``max_points``; the totals stay in ``point_count``/``click_count``) and keeps
    the bounding box, counts, first/last sample, click markers and dwell anchors.
    """
    clipped = clip_pointer_trail(trail, max_age_ms=max_age_ms)
    points = clipped.points
    waypoints = downsample_waypoints(points, max_points)
    clicks = downsample_waypoints(clipped.clicks, max_points)
    bbox = clipped.bbox
    return {
        "span_s": _number(clipped.span_s),
        "point_count": len(points),
        "click_count": len(clipped.clicks),
        "dwell_count": len(clipped.dwells),
        "bbox": (
            None
            if bbox is None
            else {
                "x": _number(bbox.x),
                "y": _number(bbox.y),
                "width": _number(bbox.width),
                "height": _number(bbox.height),
            }
        ),
        "first": _waypoint_tuple(points[0]) if points else None,
        "last": _waypoint_tuple(points[-1]) if points else None,
        "waypoints": [_waypoint_tuple(point) for point in waypoints],
        "clicks": [_waypoint_tuple(click) for click in clicks],
        "dwells": [
            [
                _number(dwell.x),
                _number(dwell.y),
                int(dwell.start_ms),
                int(dwell.end_ms),
                int(dwell.duration_ms),
            ]
            for dwell in clipped.dwells
        ],
    }


def _format_bbox(summary: Mapping[str, Any]) -> str:
    bbox = summary["bbox"]
    if bbox is None:
        return "none"
    return f"x={bbox['x']} y={bbox['y']} {bbox['width']}x{bbox['height']}"


def format_pointer_trail_summary(
    trail: PointerTrail,
    *,
    max_points: int = MAX_TRAIL_SUMMARY_POINTS,
    max_age_ms: int | None = None,
) -> str:
    """Multi-line compact text for a pointer trail (ages in ms before snapshot).

    Waypoints are down-sampled to ``max_points``; the raw numbers stay in details.
    """
    summary = summarize_pointer_trail(trail, max_points=max_points, max_age_ms=max_age_ms)
    lines = [
        f"[pointer_trail span={summary['span_s']}s points={summary['point_count']} "
        f"clicks={summary['click_count']} dwells={summary['dwell_count']} "
        f"bbox={_format_bbox(summary)}]"
    ]
    waypoints = summary["waypoints"]
    if waypoints:
        rendered = " ".join(f"{x},{y},{t}" for x, y, t in waypoints)
        shown = len(waypoints)
        total = summary["point_count"]
        suffix = f"showing {shown} of {total}; " if shown != total else ""
        lines.append(
            f"pointer_waypoints (x,y,age_ms; oldest→newest; {suffix}ages ms ago): {rendered}"
        )
    if summary["clicks"]:
        rendered = " ".join(f"{x},{y},{t}" for x, y, t in summary["clicks"])
        lines.append(f"pointer_clicks (x,y,age_ms): {rendered}")
    if summary["dwells"]:
        rendered = " ".join(
            f"{x},{y},{start},{end},{duration}" for x, y, start, end, duration in summary["dwells"]
        )
        lines.append(f"pointer_dwells (x,y,start_ms,end_ms,duration_ms): {rendered}")
    return "\n".join(lines)


__all__ = [
    "MAX_TRAIL_SUMMARY_POINTS",
    "POINTER_TRAIL_WINDOW_MS",
    "REFLEX_TRAIL_SUMMARY_POINTS",
    "clip_pointer_trail",
    "coerce_pointer_trail",
    "coerce_user_pointer",
    "downsample_waypoints",
    "format_pointer_trail_summary",
    "format_user_pointer",
    "shift_pointer_trail",
    "summarize_pointer_trail",
]
