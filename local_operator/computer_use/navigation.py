"""Ground the final selection of a named view independently of the vision point.

Only a literal from the command can name a destination. The current window can
supply evidence of its location or of success, never a new instruction. These
checks run after planning, without making a second model call.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from local_operator.computer_use.policy import is_hard_denied_node
from local_operator.computer_use.protocol import FrameGeometry, OcrBlock, Rect, Tree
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


def _title_parts(title: str | None) -> tuple[str, str]:
    # A workspace/app name later in a title and a permanently visible list
    # item are not evidence that the requested view is open.
    leading = re.split(r"\s+[-–—|·]\s+", title or "", maxsplit=1)[0]
    leading = re.sub(r"^\s*(?:\(\d+\+?\)|[•●])\s*", "", leading)
    name, _, category = leading.partition(" (")
    return _label(name), category.removesuffix(")").casefold()


def title_matches(title: str | None, destination: str) -> bool:
    return _title_parts(title)[0] == destination


def _proposed_point(
    geometry: FrameGeometry, action: Mapping[str, Any]
) -> tuple[float, float] | None:
    if "u" not in action or "v" not in action:
        return None
    return frame_fraction_to_desktop(geometry, action["u"], action["v"])


def command_destination(
    command: str,
    title: str | None,
    declared: str | None,
    actions: Sequence[Mapping[str, Any]],
    tree: Tree | None,
    geometry: FrameGeometry,
) -> str | None:
    """Validate a final selection. Retain protection for older point-only plans.

    A bare point may omit the new field. In that case look only for a unique
    explicit #identifier or a name paired with the current title's own type
    (e.g. a title of “One (Room)” and a request for “two room”). Do not treat
    quoted payloads, typing or modifiers as a request to relocate a pointer.
    """
    click = len(actions) == 1 and actions[0].get("kind") == "click"
    if click:
        click = not actions[0].get("modifiers") and actions[0].get("button", "left") == "left"
    if not click and actions and declared is None:
        return None
    text = " ".join(command.casefold().split())
    # Quoted command text can contain arbitrary content to search for or type.
    unquoted = re.sub(r"""["“'][^"”']*["”']""", '""', text)
    marked = {s.rstrip(".") for s in re.findall(r"(?<![\w#])#([\w][\w.-]*)", unquoted)}
    active, category = _title_parts(title)
    typed_names = (
        set(re.findall(r"(?<![\w.-])([\w][\w.-]*)\s+" + re.escape(category) + r"\b", unquoted))
        if category
        else set()
    )
    if declared is not None:
        if not click and any(a.get("kind") not in {"key", "type", "wait"} for a in actions):
            raise TargetingError("Select a named destination in a separate step.")
        name = _label(declared)
        if not name or not re.search(r"(?<![\w.-])" + re.escape(name) + r"(?![\w-]|\.\w)", text):
            raise TargetingError("The requested destination is not a literal in the command.")
        if marked and name not in marked:
            raise TargetingError("The requested destination conflicts with the command.")
        for action in actions:
            if action.get("kind") == "type" and _label(str(action.get("text", ""))) != name:
                raise TargetingError("Typed text conflicts with the requested destination.")
        return name
    # A hashtag alone is not evidence of navigation. Constrain only a row
    # selection in a window that identifies its active named view.
    if not active or not (category or (title or "").startswith("#")):
        return None
    # An empty legacy plan must independently prove a named view is active,
    # but a bare hashtag in a draft/search is not such a request.
    if not actions and marked and not marked.intersection(typed_names):
        return None
    marked = marked or typed_names
    if not marked:
        return None
    if not actions:
        if len(marked) != 1:
            raise TargetingError("The requested destination is ambiguous.")
        return next(iter(marked))
    # Preserve intentional steps that focus a search field, edit text, or
    # activate a different control explicitly mentioned in the command.
    action = actions[0]
    if "ref" in action:
        control = ax_target_for_ref(tree, action["ref"])
    else:
        point = _proposed_point(geometry, action)
        control = ax_target_at_point(tree, point, tolerance_px=0) if point else None
    if control is not None:
        label = _label(control.name or "")
        if control.role in ("AXTextField", "AXTextArea", "AXComboBox", "AXSlider") or (
            label
            and label not in marked
            and re.search(r"(?<![\w.-])" + re.escape(label) + r"(?![\w.-])", unquoted)
        ):
            return None
    if len(marked) > 1:
        raise TargetingError("The requested destination is ambiguous.")
    return next(iter(marked))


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


def destination_click(
    action: Mapping[str, Any],
    destination: str,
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
    if ax is not None:
        if not _near_row(*point, ax.bounds):
            raise TargetingError("The matching control is outside the proposed region.")
        result["ref"] = ax.ref
        landing = ax.center
    else:
        width, height = geometry.model_visible.width, geometry.model_visible.height
        x, y = action["u"] * width, action["v"] * height
        matches = [
            block
            for block in blocks
            if _label(block.text) == destination and _near_row(x, y, block.bounds)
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
            if not any(
                other is not matches[0]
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
