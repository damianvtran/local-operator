"""Structure-aware click targeting: let the target's AX tree refine a click point.

The vision planner decides *what* to click (an element ref, or a point it sees
on the screenshot); the target window's accessibility tree refines *where* in
exactly two cases: a click that names an element by ``ref`` resolves to that
element's centre, and a point that lands *just outside* an activating element
(within a few logical points of its bounds) snaps to that element's centre.  A
point already contained in an element is never relocated — where inside the
element it lands is the model's choice, and it already hits the element.  The
hit-tested element is always recorded in the click receipt, so text fields,
sliders and steppers keep their exact caret/thumb position.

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
import re
from dataclasses import dataclass
from typing import Any, Literal, Mapping

from local_operator.computer_use.policy import is_hard_denied_node
from local_operator.computer_use.protocol import FrameGeometry, Node, Rect, Tree

#: AX action names (after normalization) that *activate* a control — the
#: actions a pointer click on the element stands for, where the element centre
#: is the click's meaning.
ACTIVATION_AX_ACTIONS: frozenset[str] = frozenset({"press", "open", "confirm", "pick", "default"})

#: Additional AX action names that make an element a meaningful click target
#: without being an activation: value / position controls (text areas, sliders,
#: steppers, focusable fields). They are listed in the directory and named in
#: click receipts, but the near-slop snap never moves a click onto one.
INTERACTIVE_AX_ACTIONS: frozenset[str] = ACTIVATION_AX_ACTIONS | frozenset(
    {"setvalue", "focus", "increment", "decrement"}
)

#: Characters kept in an AX role/action token quoted into the directory. AX
#: labels and action names are companion-reported data: anything else (quotes,
#: brackets, newlines) is dropped so the planner's element list cannot be
#: broken out of.
_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_]+")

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


def is_activation_node(node: Node) -> bool:
    """True when a click *activates* the node (press/open/confirm/pick/default).

    Activation elements are the only ones the near-slop snap may pull an
    outside click onto (e.g. a point 2 pt above a button's edge).  Contained
    points are never relocated, so a text field that also exposes AXPress /
    AXConfirm (real AXTextField nodes do) still keeps the model's caret point.
    """
    return bool(_normalized_actions(node) & ACTIVATION_AX_ACTIONS)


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
    activates: bool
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


def frame_has_logical_span(geometry: FrameGeometry | None) -> bool:
    """True when ``geometry`` reports a logical-point span (capture_bounds or crop_rect).

    The legacy ``model_visible`` fallback inside :func:`frame_logical_span` is in
    screenshot pixels, which can be a downscaled image — window-relative logical
    crops (zoom) must not be derived from that pixel fallback.
    """
    if geometry is None:
        return False
    capture = geometry.capture_bounds
    if capture is not None and capture.width > 0 and capture.height > 0:
        return True
    crop = geometry.crop_rect
    return crop is not None and crop.width > 0 and crop.height > 0


def frame_logical_span(
    geometry: FrameGeometry | None,
) -> tuple[float, float, float, float] | None:
    """Public ``(base_x, base_y, span_w, span_h)`` of a frame's captured span in logical points."""
    return _logical_span(geometry)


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


#: First/last device-pixel centre fraction on one axis, matching the companion's
#: ``FrameGeometry.clampNormalizedFraction`` (``[0.5/native, 1 - 0.5/native]``).
def _clamp_normalized_fraction(fraction: float, native_length: int) -> float:
    n = float(max(int(native_length), 1))
    lo = 0.5 / n
    return min(max(float(fraction), lo), 1.0 - lo)


def frame_fraction_to_desktop(
    geometry: FrameGeometry | None, u: float, v: float
) -> tuple[float, float] | None:
    """Map a companion-normalized ``(u, v)`` target to its logical desktop point.

    Mirrors the Swift companion's ``FrameGeometry.modelToDesktopFraction``:
    ``capture_bounds.origin + (u * width, v * height)`` in double precision, with
    each fraction clamped to ``[0.5 / native, 1 - 0.5 / native]`` so ``u = 0``
    lands on the centre of the first device pixel, ``u = 1`` on the centre of the
    last, and every accepted value stays inside the captured span. No integer
    rounding, no ``model_visible`` pixel round trip. Returns ``None`` when the
    geometry has no usable span or the fraction is not a finite unit value.
    """
    span = _logical_span(geometry)
    if span is None or geometry is None:
        return None
    base_x, base_y, span_w, span_h = span
    if not all(math.isfinite(value) for value in (base_x, base_y, span_w, span_h)):
        return None
    if span_w <= 0 or span_h <= 0:
        return None
    for value in (u, v):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if not math.isfinite(float(value)) or float(value) < 0.0 or float(value) > 1.0:
            return None
    cu = _clamp_normalized_fraction(float(u), geometry.native.width)
    cv = _clamp_normalized_fraction(float(v), geometry.native.height)
    return base_x + cu * span_w, base_y + cv * span_h


def desktop_point_to_frame_fraction(
    geometry: FrameGeometry | None, desktop_x: float, desktop_y: float
) -> tuple[float, float] | None:
    """Map a logical desktop point to its ``(u, v)`` fraction of the captured span.

    Exact inverse of :func:`frame_fraction_to_desktop` for interior points and
    the fractional counterpart of :func:`desktop_point_to_frame_point`: the
    accepted region is the same captured span, and a point outside it returns
    ``None`` (a clamped edge fraction would not be where the element is).
    """
    span = _logical_span(geometry)
    if span is None or geometry is None:
        return None
    base_x, base_y, span_w, span_h = span
    if not all(math.isfinite(value) for value in (base_x, base_y, span_w, span_h)):
        return None
    if span_w <= 0 or span_h <= 0:
        return None
    if not (math.isfinite(desktop_x) and math.isfinite(desktop_y)):
        return None
    u = (float(desktop_x) - base_x) / span_w
    v = (float(desktop_y) - base_y) / span_h
    if u < -1e-9 or v < -1e-9 or u > 1.0 + 1e-9 or v > 1.0 + 1e-9:
        return None
    return min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0)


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
        activates=is_activation_node(node),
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

    Containment (``matched="contained"``): the tightest (smallest-area) element
    whose bounds contain the point wins; equal-area overlaps (Chrome-style tabs
    share edge strips) pick the later tree-order node, which is the one painted
    on top.  A hit on a non-interactive descendant (a label or icon inside a
    button) climbs to the nearest enabled, interactive ancestor that still
    contains the point.  Callers record the element but never move a contained
    point.
    Fallback (``matched="near"``): the nearest *activation* element within
    ``tolerance_px`` — a click just outside a button may snap onto it, never
    onto a slider or a text area (which would move a caret or change a value).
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
        elif tolerance_px > 0.0 and is_activation_node(node):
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


def _safe_token(value: Any, *, limit: int = 32) -> str:
    """Quote-free token for AX roles/actions interpolated into the directory."""
    return _SAFE_TOKEN_RE.sub("", str(value))[:limit]


def _rect_visibility(bounds: Rect, span: tuple[float, float, float, float]) -> int | None:
    """``2`` fully inside the captured span, ``1`` intersecting it, ``None`` outside."""
    base_x, base_y, span_w, span_h = span
    right = bounds.x + bounds.width
    bottom = bounds.y + bounds.height
    if right <= base_x or bounds.x >= base_x + span_w:
        return None
    if bottom <= base_y or bounds.y >= base_y + span_h:
        return None
    inside = (
        bounds.x >= base_x
        and bounds.y >= base_y
        and right <= base_x + span_w
        and bottom <= base_y + span_h
    )
    return 2 if inside else 1


def format_ax_directory(
    tree: Tree | None,
    *,
    geometry: FrameGeometry | None = None,
    max_entries: int = DIRECTORY_MAX_ENTRIES,
    max_chars: int = DIRECTORY_MAX_CHARS,
) -> str | None:
    """Compact element directory for the command planner (``None`` when empty).

    Lists enabled, interactive, non-secure elements with their ref, role,
    label, bounds and AX actions so the planner can aim at
    ``{"kind": "click", "ref": "e75"}`` instead of guessing pixels.  When
    ``geometry`` is given, elements are filtered to those intersecting the
    captured span and fully-visible elements come first (the planner only sees
    that screenshot, and an off-frame ref would fail closed).  Names are
    truncated and JSON-quoted as data; roles/actions are token-sanitized;
    hard-denied (secure) nodes never appear.
    """
    if tree is None or not (tree.nodes or ()):
        return None
    span = _logical_span(geometry) if geometry is not None else None
    entries: list[tuple[int, int, str]] = []
    skipped = 0
    for order, node in enumerate(tree.nodes):
        if _is_secure(node) or not node.enabled or not is_interactive_node(node):
            continue
        bounds = _usable_bounds(node)
        if bounds is None:
            continue
        visibility = 2
        if span is not None:
            visibility_or_none = _rect_visibility(bounds, span)
            if visibility_or_none is None:
                continue
            visibility = visibility_or_none
        name = node.name
        if isinstance(name, str) and len(name) > 80:
            name = name[:77] + "..."
        parts = [node.ref, _safe_token(node.role, limit=64) or "AXNode"]
        if name:
            parts.append(json.dumps(name, ensure_ascii=False))
        if node.value not in (None, ""):
            value = str(node.value)
            if len(value) > 40:
                value = value[:37] + "..."
            parts.append(f"value={json.dumps(value, ensure_ascii=False)}")
        parts.append(f"({bounds.x:g},{bounds.y:g} {bounds.width:g}x{bounds.height:g})")
        actions = [token for token in (_safe_token(a) for a in node.actions) if token]
        if actions:
            parts.append(f"actions=[{','.join(actions)}]")
        entries.append((visibility, order, " ".join(parts)))
    # On-screen elements first (stable within each bucket), then the budget.
    entries.sort(key=lambda entry: (-entry[0], entry[1]))
    lines: list[str] = []
    used = 0
    for _visibility, _order, line in entries:
        if len(lines) >= max_entries or used + len(line) + 1 > max_chars:
            skipped += 1
            continue
        lines.append(line)
        used += len(line) + 1
    if not lines:
        return None
    if skipped:
        lines.append(f"... ({skipped} more elements not listed)")
    return "\n".join(lines)


def _click_button_and_modifiers(action: Mapping[str, Any]) -> tuple[str, tuple[str, ...]]:
    """Normalized ``(button, modifiers)`` of a planned click action (defaults left/none)."""
    raw_button = action.get("button")
    button = raw_button if isinstance(raw_button, str) and raw_button else "left"
    raw_modifiers = action.get("modifiers")
    modifiers: tuple[str, ...] = ()
    if isinstance(raw_modifiers, (list, tuple)):
        modifiers = tuple(str(item) for item in raw_modifiers if isinstance(item, str))
    return button, modifiers


def resolve_click_target(
    action: Mapping[str, Any],
    *,
    tree: Tree | None,
    geometry: FrameGeometry | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Refine one projected command action's click point with the AX structure.

    ``action`` is a raw planned action whose ``x``/``y`` (when present) are
    already projected onto the frame's ``model_visible`` pixels.

    * ``{"kind": "click", "ref": "e75"}`` resolves to the element's centre: the
      planner named the element, so its centre is the click's meaning.
    * A point that lands *just outside* an activating AX element (press / open /
      confirm / pick / default, within the near-slop tolerance) snaps to that
      element's centre.
    * A point already contained in an element is kept exactly as the model
      placed it — a contained point already lands on the element, and moving
      it would relocate a caret (text fields, which also expose AXPress /
      AXConfirm) or a slider thumb.  The receipt still names the element.
    * Any other action (or a point with no AX element) passes through untouched.

    Returns ``(action, record)`` where ``record`` is the step-receipt entry for
    click-family actions (planned/final frame point, resolved logical point,
    button/modifiers, and the AX element under it), or ``None`` for non-pointer
    actions.  Raises :class:`TargetingError` when an explicit ``ref`` cannot be
    resolved.
    """
    kind = str(action.get("kind") or "")
    if kind not in POINT_CLICK_KINDS:
        return dict(action), None

    refined = dict(action)
    ref = refined.pop("ref", None)
    button, modifiers = _click_button_and_modifiers(refined)
    record: dict[str, Any] = {
        "kind": kind,
        "button": button,
        "modifiers": list(modifiers),
    }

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
        fraction = desktop_point_to_frame_fraction(geometry, *target.center)
        if fraction is None:
            raise TargetingError(
                f"element ref {ref!r} lies outside the captured frame and cannot be clicked"
            )
        refined["x"], refined["y"] = frame_point
        # The fractional target is the precise dispatch: the element centre as a
        # unit fraction of the captured span, never a quantised model pixel.
        refined["u"], refined["v"] = fraction
        landing = frame_point_to_desktop(geometry, float(frame_point[0]), float(frame_point[1]))
        record.update(
            {
                "source": "element_ref",
                "frame_point": [frame_point[0], frame_point[1]],
                "frame_fraction": [fraction[0], fraction[1]],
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
        snapped_fraction: tuple[float, float] | None = None
        if tree is not None and geometry is not None:
            desktop_point = frame_point_to_desktop(geometry, float(planned[0]), float(planned[1]))
            if desktop_point is not None:
                target = ax_target_at_point(tree, desktop_point)
                if target is not None and target.matched == "near" and target.activates:
                    snapped = desktop_point_to_frame_point(geometry, *target.center)
                    if snapped is not None:
                        final = snapped
                        snapped_fraction = desktop_point_to_frame_fraction(geometry, *target.center)
        if final != planned:
            refined["x"], refined["y"] = final
        if snapped_fraction is not None:
            # A snapped point dispatches the element centre as a unit fraction.
            refined["u"], refined["v"] = snapped_fraction
        elif final != planned:
            refined.pop("u", None)
            refined.pop("v", None)
        desktop_final = (
            frame_point_to_desktop(geometry, float(final[0]), float(final[1]))
            if geometry is not None
            else None
        )
        frame_fraction: list[float] | None = (
            [snapped_fraction[0], snapped_fraction[1]] if snapped_fraction is not None else None
        )
        if frame_fraction is None:
            raw_u = refined.get("u")
            raw_v = refined.get("v")
            if (
                isinstance(raw_u, (int, float))
                and not isinstance(raw_u, bool)
                and isinstance(raw_v, (int, float))
                and not isinstance(raw_v, bool)
                and math.isfinite(float(raw_u))
                and math.isfinite(float(raw_v))
                and 0.0 <= float(raw_u) <= 1.0
                and 0.0 <= float(raw_v) <= 1.0
            ):
                frame_fraction = [float(raw_u), float(raw_v)]
        record.update(
            {
                "source": "ax_snap" if final != planned else "point",
                "planned_frame_point": [planned[0], planned[1]],
                "frame_point": [final[0], final[1]],
                "frame_fraction": frame_fraction,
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
            "frame_fraction": None,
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
    "desktop_point_to_frame_fraction",
    "format_ax_directory",
    "frame_fraction_to_desktop",
    "frame_has_logical_span",
    "frame_logical_span",
    "frame_point_to_desktop",
    "is_activation_node",
    "is_interactive_node",
    "normalize_ax_action",
    "press_ax_op",
    "resolve_click_target",
]
