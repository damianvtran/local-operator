"""Structure-aware click targeting: let the target's AX tree refine a click point.

The vision planner decides *what* to click (an element ref, or a point it sees
on the screenshot); the target window's accessibility tree decides *where*
exactly: a proposed point is mapped from the frame's ``model_visible`` pixels
into logical desktop space, hit-tested against the tree's element bounds, and
replaced by the centre of the actionable element at/around it.  A ref-targeted
click resolves straight to its element's centre.

This is the general primitive behind precise clicks in any app: no role or
keyword allowlists, just the element bounds every AX tree already exposes.

The wire models in :mod:`local_operator.computer_use.protocol` are the single
source of coordinate spaces:

* ``Node.bounds`` is a top-left **logical desktop** rectangle (same space as
  ``Window.bounds`` and ``FrameGeometry.capture_bounds``).
* ``FrameGeometry.model_visible`` is the pixel grid of the image the model saw
  (``native`` is its pre-downscale companion capture).

``_logical_span`` mirrors ``system1._resolve_coordinate_span``'s precedence
(``capture_bounds`` -> ``origin`` + ``crop_rect`` -> ``origin`` + frame size)
so a point projected here lands on the same logical pixel as a normalized
grounding box.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Literal, Mapping

from local_operator.computer_use.policy import is_hard_denied_node
from local_operator.computer_use.protocol import FrameGeometry, Node, Rect, Tree

#: AX action names (after normalization) that *activate* a control — the
#: actions a pointer click on the element stands for.
ACTIVATION_AX_ACTIONS: frozenset[str] = frozenset({"press", "open", "confirm", "pick", "default"})

#: Additional AX action names that still make an element a meaningful click
#: target (text fields, steppers) even though they are not a plain activation.
INTERACTIVE_AX_ACTIONS: frozenset[str] = ACTIVATION_AX_ACTIONS | frozenset(
    {"setvalue", "focus", "increment", "decrement"}
)

#: Click-family action kinds whose single point expresses "click this element".
POINT_CLICK_KINDS: frozenset[str] = frozenset({"click", "double_click", "triple_click", "hover"})

#: Logical-point tolerance for snapping a point that lands just outside a
#: control (a few points of slop, never a region-scale jump).
AX_POINT_TOLERANCE_PX = 4.0

#: Bounds on the element directory handed to the command planner.
DIRECTORY_MAX_ENTRIES = 40
DIRECTORY_MAX_CHARS = 3200

SnapSource = Literal["element_ref", "ax_snap", "point"]


class TargetingError(ValueError):
    """A planned click cannot be projected onto the observation's structure."""


def normalize_ax_action(action: str) -> str:
    """Normalize an AX action spelling (``AXPress``/``AXShowMenu``/``press``)."""
    token = str(action).strip().lower()
    if token.startswith("ax"):
        token = token[2:]
    return token.replace("_", "").replace("-", "").replace(" ", "")


def _normalized_actions(node: Node) -> frozenset[str]:
    return frozenset(normalize_ax_action(item) for item in (node.actions or ()))


def is_interactive_node(node: Node) -> bool:
    """True when the AX element exposes an action a click can stand for."""
    return bool(_normalized_actions(node) & INTERACTIVE_AX_ACTIONS)


def press_ax_op(node: Node) -> str | None:
    """The protocol ``ax_op`` that activates ``node`` directly (``"press"``), if any."""
    return "press" if "press" in _normalized_actions(node) else None


def _usable_bounds(node: Node) -> Rect | None:
    bounds = node.bounds
    if bounds is None:
        return None
    if not (
        math.isfinite(bounds.x)
        and math.isfinite(bounds.y)
        and math.isfinite(bounds.width)
        and math.isfinite(bounds.height)
    ):
        return None
    if bounds.width <= 0 or bounds.height <= 0:
        return None
    return bounds


def _is_secure(node: Node) -> bool:
    return bool(node.redacted) or is_hard_denied_node(node)


@dataclass(frozen=True)
class AxTarget:
    """One resolved AX element a click should land on."""

    ref: str
    role: str
    name: str | None
    bounds: Rect
    press_op: str | None
    matched: Literal["ref", "contained", "near"]

    @property
    def center(self) -> tuple[float, float]:
        """Logical desktop centre of the element's bounds."""
        return (
            self.bounds.x + self.bounds.width / 2.0,
            self.bounds.y + self.bounds.height / 2.0,
        )

    def describe(self) -> dict[str, Any]:
        """Compact, JSON-safe description for step receipts and planner context."""
        return {
            "ref": self.ref,
            "role": self.role,
            "name": self.name,
            "bounds": {
                "x": self.bounds.x,
                "y": self.bounds.y,
                "width": self.bounds.width,
                "height": self.bounds.height,
            },
        }


def _logical_span(geometry: FrameGeometry | None) -> tuple[float, float, float, float] | None:
    """``(base_x, base_y, span_w, span_h)`` of a frame in logical desktop points."""
    if geometry is None:
        return None
    capture = geometry.capture_bounds
    if capture is not None and capture.width > 0 and capture.height > 0:
        return (float(capture.x), float(capture.y), float(capture.width), float(capture.height))
    base_x = float(geometry.origin_x)
    base_y = float(geometry.origin_y)
    crop = geometry.crop_rect
    if crop is not None and crop.width > 0 and crop.height > 0:
        return (
            base_x + float(crop.x),
            base_y + float(crop.y),
            float(crop.width),
            float(crop.height),
        )
    visible = geometry.model_visible
    return (base_x, base_y, float(visible.width), float(visible.height))


def frame_point_to_desktop(
    geometry: FrameGeometry | None, x: float, y: float
) -> tuple[float, float] | None:
    """Map one ``model_visible`` pixel of ``geometry`` to its logical desktop point.

    Pixel ``(x, y)`` covers ``[x, x + 1) x [y, y + 1)``, so the mapped point is
    the pixel centre.  Returns ``None`` when the frame has no usable span.
    """
    span = _logical_span(geometry)
    if span is None or geometry is None:
        return None
    visible = geometry.model_visible
    if visible.width < 1 or visible.height < 1:
        return None
    base_x, base_y, span_w, span_h = span
    if not all(math.isfinite(v) for v in (base_x, base_y, span_w, span_h)):
        return None
    if span_w <= 0 or span_h <= 0:
        return None
    desktop_x = base_x + (float(x) + 0.5) * span_w / float(visible.width)
    desktop_y = base_y + (float(y) + 0.5) * span_h / float(visible.height)
    if not (math.isfinite(desktop_x) and math.isfinite(desktop_y)):
        return None
    return desktop_x, desktop_y


def desktop_point_to_frame_point(
    geometry: FrameGeometry | None, desktop_x: float, desktop_y: float
) -> tuple[int, int] | None:
    """Map a logical desktop point onto the nearest ``model_visible`` pixel.

    Returns ``None`` when the point lies outside the frame's captured span (a
    clamped edge pixel would not be where the element is).
    """
    span = _logical_span(geometry)
    if span is None or geometry is None:
        return None
    visible = geometry.model_visible
    if visible.width < 1 or visible.height < 1:
        return None
    base_x, base_y, span_w, span_h = span
    if not all(math.isfinite(v) for v in (base_x, base_y, span_w, span_h)):
        return None
    if span_w <= 0 or span_h <= 0:
        return None
    if not (math.isfinite(desktop_x) and math.isfinite(desktop_y)):
        return None
    # ``frame_point_to_desktop`` places pixel x at (x + 0.5) * span_w / visible_w.
    pixel_x = (float(desktop_x) - base_x) / span_w * float(visible.width) - 0.5
    pixel_y = (float(desktop_y) - base_y) / span_h * float(visible.height) - 0.5
    if pixel_x < -0.5 or pixel_y < -0.5:
        return None
    if pixel_x > visible.width - 0.5 or pixel_y > visible.height - 0.5:
        return None
    return (
        max(0, min(visible.width - 1, int(round(pixel_x)))),
        max(0, min(visible.height - 1, int(round(pixel_y)))),
    )


def _rect_distance(bounds: Rect, x: float, y: float) -> float:
    """Euclidean distance from a point to a rect (0 when inside)."""
    dx = max(bounds.x - x, 0.0, x - (bounds.x + bounds.width))
    dy = max(bounds.y - y, 0.0, y - (bounds.y + bounds.height))
    return math.hypot(dx, dy)


def _contains(bounds: Rect, x: float, y: float) -> bool:
    return bounds.x <= x <= bounds.x + bounds.width and bounds.y <= y <= bounds.y + bounds.height


def _target_for_node(
    node: Node, *, matched: Literal["ref", "contained", "near"]
) -> AxTarget | None:
    bounds = _usable_bounds(node)
    if bounds is None:
        return None
    return AxTarget(
        ref=node.ref,
        role=node.role,
        name=node.name,
        bounds=bounds,
        press_op=press_ax_op(node),
        matched=matched,
    )


def ax_target_for_ref(tree: Tree | None, ref: str) -> AxTarget | None:
    """Resolve an element ref from the tree to a click target (None if unusable)."""
    if tree is None or not isinstance(ref, str) or not ref:
        return None
    for node in tree.nodes:
        if node.ref != ref:
            continue
        if _is_secure(node) or not node.enabled:
            return None
        return _target_for_node(node, matched="ref")
    return None


def ax_target_at_point(
    tree: Tree | None,
    point: tuple[float, float],
    *,
    tolerance_px: float = AX_POINT_TOLERANCE_PX,
) -> AxTarget | None:
    """Resolve the actionable AX element at (or, within slop, near) a logical point.

    Containment: the tightest (smallest-area) element whose bounds contain the
    point wins; equal-area overlaps (Chrome-style tabs share edge strips) pick
    the later tree-order node, which is the one painted on top.  A hit on a
    non-interactive descendant (a label or icon inside a button) climbs to the
    nearest enabled, interactive ancestor that still contains the point.
    Fallback: the nearest interactive element within ``tolerance_px``.
    """
    if tree is None or not (tree.nodes or ()):
        return None
    px, py = float(point[0]), float(point[1])
    if not (math.isfinite(px) and math.isfinite(py)):
        return None
    by_ref = {node.ref: node for node in tree.nodes}

    hit_node: Node | None = None
    hit_bounds: Rect | None = None
    hit_key: tuple[float, int] | None = None
    near_best: tuple[float, float, int, Node, Rect] | None = None

    for order, node in enumerate(tree.nodes):
        if _is_secure(node) or not node.enabled:
            continue
        bounds = _usable_bounds(node)
        if bounds is None:
            continue
        if _contains(bounds, px, py):
            key = (bounds.width * bounds.height, -order)
            if hit_key is None or key < hit_key:
                hit_key = key
                hit_node = node
                hit_bounds = bounds
        elif tolerance_px > 0.0 and is_interactive_node(node):
            distance = _rect_distance(bounds, px, py)
            if distance <= tolerance_px:
                candidate = (distance, bounds.width * bounds.height, -order, node, bounds)
                if near_best is None or candidate[:3] < near_best[:3]:
                    near_best = candidate

    if hit_node is not None and hit_bounds is not None:
        # Climb from the hit node to the nearest interactive ancestor (inclusive).
        current: Node | None = hit_node
        visited: set[str] = set()
        while current is not None and current.ref not in visited:
            visited.add(current.ref)
            if is_interactive_node(current) and current.enabled and not _is_secure(current):
                current_bounds = _usable_bounds(current)
                if current_bounds is not None:
                    return _target_for_node(current, matched="contained")
            parent_ref = current.parent
            parent = by_ref.get(parent_ref) if parent_ref else None
            if parent is not None:
                parent_bounds = _usable_bounds(parent)
                if parent_bounds is None or not _contains(parent_bounds, px, py):
                    parent = None
            current = parent

    if near_best is not None:
        node, bounds = near_best[3], near_best[4]
        target = _target_for_node(node, matched="near")
        if target is not None:
            return target
    return None


def format_ax_directory(
    tree: Tree | None,
    *,
    max_entries: int = DIRECTORY_MAX_ENTRIES,
    max_chars: int = DIRECTORY_MAX_CHARS,
) -> str | None:
    """Compact element directory for the command planner (``None`` when empty).

    Lists enabled, interactive, non-secure elements in tree order with their
    ref, role, label, bounds and AX actions so the planner can aim at
    ``{"kind": "click", "ref": "e75"}`` instead of guessing pixels.  Names are
    truncated and quoted as data; hard-denied (secure) nodes never appear.
    """
    if tree is None or not (tree.nodes or ()):
        return None
    lines: list[str] = []
    emitted = 0
    used = 0
    skipped = 0
    for node in tree.nodes:
        if emitted >= max_entries:
            skipped += 1
            continue
        if _is_secure(node) or not node.enabled or not is_interactive_node(node):
            continue
        bounds = _usable_bounds(node)
        if bounds is None:
            continue
        name = node.name
        if isinstance(name, str) and len(name) > 80:
            name = name[:77] + "..."
        parts = [node.ref, node.role]
        if name:
            parts.append(json.dumps(name, ensure_ascii=False))
        if node.value not in (None, ""):
            value = str(node.value)
            if len(value) > 40:
                value = value[:37] + "..."
            parts.append(f"value={json.dumps(value, ensure_ascii=False)}")
        parts.append(f"({bounds.x:g},{bounds.y:g} {bounds.width:g}x{bounds.height:g})")
        if node.actions:
            parts.append(f"actions=[{','.join(node.actions)}]")
        line = " ".join(parts)
        if used + len(line) + 1 > max_chars:
            skipped += 1
            continue
        lines.append(line)
        used += len(line) + 1
        emitted += 1
    if not lines:
        return None
    if skipped:
        lines.append(f"... ({skipped} more elements not listed)")
    return "\n".join(lines)


def resolve_click_target(
    action: Mapping[str, Any],
    *,
    tree: Tree | None,
    geometry: FrameGeometry | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Refine one projected command action's click point with the AX structure.

    ``action`` is a raw planned action whose ``x``/``y`` (when present) are
    already projected onto the frame's ``model_visible`` pixels.

    * ``{"kind": "click", "ref": "e75"}`` resolves to the element's centre.
    * A point landing on/next to an interactive AX element snaps to that
      element's centre.
    * Any other action (or a point with no AX element) passes through untouched.

    Returns ``(action, record)`` where ``record`` is the step-receipt entry for
    click-family actions (planned/final frame point, resolved logical point,
    and the AX element under it), or ``None`` for non-pointer actions.  Raises
    :class:`TargetingError` when an explicit ``ref`` cannot be resolved.
    """
    kind = str(action.get("kind") or "")
    if kind not in POINT_CLICK_KINDS:
        return dict(action), None

    refined = dict(action)
    ref = refined.pop("ref", None)
    planned: tuple[int, int] | None = None
    record: dict[str, Any] = {"kind": kind}

    if ref is not None:
        target = ax_target_for_ref(tree, ref)
        if target is None:
            raise TargetingError(
                f"element ref {ref!r} is not a usable click target in the observed AX tree"
            )
        frame_point = desktop_point_to_frame_point(geometry, *target.center)
        if frame_point is None:
            raise TargetingError(
                f"element ref {ref!r} lies outside the captured frame and cannot be clicked"
            )
        refined["x"], refined["y"] = frame_point
        landing = frame_point_to_desktop(geometry, float(frame_point[0]), float(frame_point[1]))
        record.update(
            {
                "source": "element_ref",
                "frame_point": [frame_point[0], frame_point[1]],
                "screen_point": (
                    [round(landing[0], 2), round(landing[1], 2)] if landing is not None else None
                ),
                "element": target.describe(),
                "press_op": target.press_op,
            }
        )
        return refined, record

    if "x" in refined and "y" in refined:
        planned = (int(refined["x"]), int(refined["y"]))
        final = planned
        target = None
        if tree is not None and geometry is not None:
            desktop_point = frame_point_to_desktop(geometry, float(planned[0]), float(planned[1]))
            if desktop_point is not None:
                target = ax_target_at_point(tree, desktop_point)
                if target is not None:
                    snapped = desktop_point_to_frame_point(geometry, *target.center)
                    if snapped is not None:
                        final = snapped
        if final != planned:
            refined["x"], refined["y"] = final
        desktop_final = (
            frame_point_to_desktop(geometry, float(final[0]), float(final[1]))
            if geometry is not None
            else None
        )
        record.update(
            {
                "source": "ax_snap" if final != planned else "point",
                "planned_frame_point": [planned[0], planned[1]],
                "frame_point": [final[0], final[1]],
                "screen_point": (
                    [round(desktop_final[0], 2), round(desktop_final[1], 2)]
                    if desktop_final is not None
                    else None
                ),
                "element": target.describe() if target is not None else None,
                "press_op": target.press_op if target is not None else None,
            }
        )
        return refined, record

    record.update(
        {
            "source": "point",
            "frame_point": None,
            "screen_point": None,
            "element": None,
            "press_op": None,
        }
    )
    return refined, record


__all__ = [
    "ACTIVATION_AX_ACTIONS",
    "AX_POINT_TOLERANCE_PX",
    "DIRECTORY_MAX_CHARS",
    "DIRECTORY_MAX_ENTRIES",
    "INTERACTIVE_AX_ACTIONS",
    "POINT_CLICK_KINDS",
    "AxTarget",
    "TargetingError",
    "ax_target_at_point",
    "ax_target_for_ref",
    "desktop_point_to_frame_point",
    "format_ax_directory",
    "frame_point_to_desktop",
    "is_interactive_node",
    "normalize_ax_action",
    "press_ax_op",
    "resolve_click_target",
]
