"""Ground the final selection of a named view independently of the vision point.

Only a literal from the command can name a destination. The current window can
supply evidence of its location or of success, never a new instruction. These
checks run after planning, without making a second model call.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from local_operator.computer_use.policy import is_hard_denied_node
from local_operator.computer_use.protocol import FrameGeometry, OcrBlock, Rect, Tree
from local_operator.computer_use.system1 import CommandStepDecision
from local_operator.computer_use.targeting import (
    AxTarget,
    TargetingError,
    ax_target_at_point,
    ax_target_for_ref,
    desktop_point_to_frame_point,
    frame_fraction_to_desktop,
    is_activation_node,
)


def _label(text: str) -> str:
    return " ".join(text.casefold().split()).removeprefix("#").strip()


def _title_parts(title: str | None) -> tuple[str, str, tuple[str, ...]]:
    # Only the first segment identifies the active item. Keep the rest as a
    # scope constraint, never as possible matches for a requested label.
    leading, *scope = re.split(r"\s+[-–—|·]\s+", (title or "").casefold())
    leading = re.sub(r"^\s*(?:\(\d+\+?\)|[•●])\s*", "", leading)
    name, _, category = leading.partition(" (")
    return _label(name), category.removesuffix(")"), tuple(scope)


@dataclass(frozen=True)
class Destination:
    name: str
    category: str
    scope: tuple[str, ...]
    # A label can also be text to search for or send. A legacy point needs
    # independent evidence that its source belongs to the same list.
    from_row: str | None = None

    def matches(self, title: str | None) -> bool:
        name, category, scope = _title_parts(title)
        return (
            name == self.name
            and (not self.category or self.category == category)
            and (not self.scope or self.scope == scope)
        )


@dataclass(frozen=True)
class DirectControl:
    """A non-navigation click with no AX hit. Verify it without moving it."""

    command: str


def _proposed_point(
    geometry: FrameGeometry, action: Mapping[str, Any]
) -> tuple[float, float] | None:
    if "u" not in action or "v" not in action:
        return None
    return frame_fraction_to_desktop(geometry, action["u"], action["v"])


def _mentions(text: str, name: str) -> bool:
    return bool(name and re.search(r"(?<![\w.-])" + re.escape(name) + r"(?![\w-]|\.\w)", text))


def command_destination(
    command: str,
    title: str | None,
    plan: CommandStepDecision,
    tree: Tree | None,
    geometry: FrameGeometry,
    *,
    previously_verified: bool,
    previously_completed: bool,
) -> Destination | DirectControl | None:
    """Bind a named selection to the command before interpreting its actions.

    Current planners distinguish a control or text operation (explicit null)
    from selecting a named view. For old responses we can recover a literal
    paired with a type shown by the current window. Never treat an incidental
    word in the instruction as permission to activate a different AX element.
    """
    actions = plan.actions
    text = " ".join(command.casefold().split())
    active, category, scope = _title_parts(title)
    marked = {s.rstrip(".") for s in re.findall(r"(?<![\w#])#([\w][\w.-]*)", text)}
    # A typed label must end its phrase ("name (view type)"), or have a
    # syntactically marked name. A type inside a longer control description
    # does not identify a named item.
    typed: set[str] = set()
    if category:
        typed.update(
            re.findall(
                r"""(?<![\w.-])["“'‘]?#?([\w][\w.-]*)["”'’]?\s+"""
                + re.escape(category)
                + r"(?=\s*[,.;!?]|$)",
                text,
            )
        )
        typed.update(name for name in marked if _mentions(text, name + " " + category))

    if plan.destination:
        name = _label(plan.destination)
        if (
            not _mentions(text, name)
            or (marked and name not in marked)
            or (typed and name not in typed)
        ):
            raise TargetingError("The selection conflicts with the requested name.")
        kind = _label(plan.destination_type or "")
        if kind and (not _mentions(text, kind) or (typed and kind != category)):
            raise TargetingError("The selection conflicts with the requested view type.")
        if not kind:
            # The starting view can be of another type. Preserve a type
            # immediately following the declared name at the end of the request.
            suffix = re.search(re.escape(name) + r"""["”'’]?\s+([\w-]+)[.!?]?$""", text)
            kind = category if typed else (suffix.group(1) if suffix else "")
        selection = Destination(name, kind, scope)
    else:
        first = actions[0] if actions else {}
        control = None
        if first.get("kind") == "click":
            if "ref" in first:
                control = ax_target_for_ref(tree, first["ref"])
            else:
                point = _proposed_point(geometry, first)
                control = ax_target_at_point(tree, point, tolerance_px=0) if point else None
        # A text payload alone does not establish navigation. An unverified
        # submission, however, must not be used as a substitute for a click.
        commits = any(
            a.get("kind") == "key"
            and any(str(k).casefold() in {"enter", "return"} for k in (a.get("keys") or []))
            for a in actions
        )
        clicks = any(a.get("kind") in {"click", "double_click", "triple_click"} for a in actions)
        if previously_verified and plan.destination_supplied and not commits:
            # A confirmed selection is not an instruction to keep selecting
            # it. The next step can edit a field or operate a separate control.
            if actions and not clicks:
                return None
            if control and _mentions(text, _label(control.name or "")):
                return None
        if (
            not commits
            and control
            and len(actions) == 1
            and (
                (
                    not typed
                    and control.role in {"AXTextField", "AXTextArea", "AXComboBox", "AXSlider"}
                )
                or (
                    previously_verified
                    and "ref" in first
                    and _mentions(text, _label(control.name or ""))
                )
            )
        ):
            return None
        if actions and not clicks and not commits and not typed:
            return None
        if (
            plan.destination_supplied
            and not typed
            and not commits
            and any(
                a.get("kind") == "type" and _mentions(text, _label(str(a.get("text", ""))))
                for a in actions
            )
        ):
            return None
        candidates = typed or marked
        if not candidates:
            # A window title alone does not imply navigation. Keep ordinary
            # controls and their completion on the normal batch path. If a
            # scoped view supplies no AX element, an exact OCR hit can still
            # prove a literal control without granting permission to redirect.
            if not actions and previously_completed:
                return None
            if plan.destination_supplied:
                if not (scope or category) or (
                    control and control.role not in {"AXRow", "AXCell", "AXLink"}
                ):
                    return None
                if not control and first.get("kind") == "click" and len(actions) == 1:
                    return DirectControl(text)
            # A legacy plan cannot distinguish a quoted payload or an
            # untyped workspace from a named selection. Demand a fresh plan
            # instead of accepting a blind click or empty success there.
            if (clicks or not actions) and (
                scope or category or tree is None or re.search(r'["“”]', text)
            ):
                raise TargetingError("Specify a destination or identify this step as a control.")
            return None
        if len(candidates) != 1 or (marked and typed and marked != typed):
            raise TargetingError("The requested destination is ambiguous.")
        name = next(iter(candidates))
        if not active or not category:
            raise TargetingError("The current view does not establish a selection context.")
        selection = Destination(name, category, scope, active)

    if not title:
        raise TargetingError("The destination requires a verifiable window title.")
    if active == selection.name and not selection.matches(title):
        raise TargetingError("The active item has a different view type.")
    if actions and (
        actions[0].get("kind") != "click"
        or actions[0].get("modifiers")
        or actions[0].get("button", "left") != "left"
        or any(a.get("kind") != "wait" for a in actions[1:])
    ):
        raise TargetingError("Select a named destination with one left click on a visible row.")
    return selection


def destination_ax_target(tree: Tree | None, destination: str) -> AxTarget | None:
    """Only a unique, usable activation target qualifies for a direct click."""
    if tree is None:
        return None
    matches = [
        node
        for node in tree.nodes
        if is_activation_node(node) and _label(node.name or "") == destination
    ]
    if not matches:
        return None
    if len(matches) != 1:
        raise TargetingError("Multiple controls match the requested destination.")
    target = ax_target_for_ref(tree, matches[0].ref)
    if target is None or target.role in ("AXTextField", "AXTextArea", "AXComboBox"):
        raise TargetingError("The matching control cannot be activated safely.")
    return target


def _near_row(x: float, y: float, bounds: Rect) -> bool:
    # Do not jump columns, scroll to arbitrary text or treat an identically
    # named header elsewhere as the intended list item. Scale by label height.
    h = bounds.height
    return (
        bounds.width > 0
        and h > 0
        and bounds.x - h <= x <= bounds.x + bounds.width + h
        and abs(y - (bounds.y + h / 2)) <= 4 * h
    )


def _same_ax_list(tree: Tree | None, active: str, source: AxTarget, target: AxTarget) -> bool:
    """Use a third row only if AX puts all three in the same list and column."""
    if not tree or target.role not in {"AXRow", "AXCell"} or target.role != source.role:
        return False
    parents = {node.ref: node.parent for node in tree.nodes}
    if parents.get(source.ref) != parents.get(target.ref):
        return False
    if abs(source.bounds.x - target.bounds.x) > target.bounds.height:
        return False
    return any(
        node.role == target.role
        and node.parent == parents.get(target.ref)
        and _label(node.name or "") == active
        and node.bounds is not None
        and abs(node.bounds.x - target.bounds.x) <= target.bounds.height
        for node in tree.nodes
    )


def destination_click(
    action: Mapping[str, Any],
    destination: Destination | DirectControl,
    geometry: FrameGeometry,
    tree: Tree | None,
    ax: AxTarget | None,
    blocks: Sequence[OcrBlock],
) -> dict[str, Any]:
    """Resolve a single nearby row. Never fall back to the predicted point."""
    result = dict(action)
    if ax is not None and action.get("ref") == ax.ref:
        point = ax.center
    else:
        point = _proposed_point(geometry, action)
    if point is None:
        raise TargetingError("Missing or invalid destination point.")
    if isinstance(destination, DirectControl):
        width, height = geometry.model_visible.width, geometry.model_visible.height
        x, y = action["u"] * width, action["v"] * height
        hits = [
            block
            for block in blocks
            if block.bounds.x <= x <= block.bounds.x + block.bounds.width
            and block.bounds.y <= y <= block.bounds.y + block.bounds.height
        ]
        if (
            len(hits) != 1
            or hits[0].confidence < 0.8
            or hits[0].text.lstrip().startswith("#")
            or not _mentions(destination.command, _label(hits[0].text))
        ):
            raise TargetingError("The point does not identify a requested control.")
        landing = point
    elif ax is not None:
        if not _near_row(*point, ax.bounds):
            raise TargetingError("The matching control is outside the proposed region.")
        if destination.from_row:
            source = ax_target_at_point(tree, point, tolerance_px=0)
            if source is None or (
                _label(source.name or "") not in {destination.name, destination.from_row}
                and not _same_ax_list(tree, destination.from_row, source, ax)
            ):
                raise TargetingError("The proposed point is not on a known list row.")
        result["ref"] = ax.ref
        landing = ax.center
    else:
        width, height = geometry.model_visible.width, geometry.model_visible.height
        x, y = action["u"] * width, action["v"] * height
        matches = [
            block
            for block in blocks
            if _label(block.text) == destination.name and _near_row(x, y, block.bounds)
        ]
        if len(matches) != 1 or matches[0].confidence < 0.8:
            raise TargetingError("No unique, high-confidence label near the proposed click.")
        b = matches[0].normalized_bounds
        u, v = b.x + b.width / 2, b.y + b.height / 2
        # Normalized and compatibility coordinates must describe the same row.
        rect = matches[0].bounds
        if not rect.y <= y <= rect.y + rect.height:
            # A lone word close to a guessed point might be a non-actionable
            # heading, status, or message. A move between rows needs evidence
            # that the proposed point is in the same stack of labels.
            # A miss can be on a third row, not the active one. In the
            # absence of AX roles, also require the same list marker on the
            # target, source and the independently identified active item.
            marked_list = matches[0].text.lstrip().startswith("#") and any(
                block.confidence >= 0.8
                and block.text.lstrip().startswith("#")
                and _label(block.text) == destination.from_row
                and abs(block.bounds.x - rect.x) <= rect.height
                for block in blocks
            )
            if not any(
                other is not matches[0]
                and (
                    not destination.from_row
                    or _label(other.text) == destination.from_row
                    or (marked_list and other.text.lstrip().startswith("#"))
                )
                and other.confidence >= 0.8
                and abs(other.bounds.x - rect.x) <= rect.height
                and other.bounds.y - rect.height / 2
                <= y
                <= other.bounds.y + other.bounds.height + rect.height / 2
                for other in blocks
            ):
                raise TargetingError("No aligned row supports moving the proposed point.")
        if not (
            b.width > 0
            and b.height > 0
            and abs(u * width - (rect.x + rect.width / 2)) <= 1
            and abs(v * height - (rect.y + rect.height / 2)) <= 1
        ):
            raise TargetingError("Inconsistent destination label coordinates.")
        center = frame_fraction_to_desktop(geometry, u, v)
        pixels = desktop_point_to_frame_point(geometry, *center) if center else None
        if center is None or pixels is None:
            raise TargetingError("The destination label lies outside the captured window.")
        landing = center
        result.update(u=u, v=v, x=pixels[0], y=pixels[1])

    hit = ax_target_at_point(tree, landing, tolerance_px=0)
    if hit is not None and (ax is None or ax.ref != hit.ref):
        raise TargetingError("Another control occupies the requested destination.")
    if tree is not None:
        for node in tree.nodes:
            bounds = node.bounds
            if (
                bounds
                and (not node.enabled or is_hard_denied_node(node))
                and (
                    bounds.x <= landing[0] <= bounds.x + bounds.width
                    and bounds.y <= landing[1] <= bounds.y + bounds.height
                )
            ):
                raise TargetingError("The destination is disabled or protected.")
    return result
