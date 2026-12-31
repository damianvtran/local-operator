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
    """Proof of every control in a non-navigation batch, without moving points."""

    command: str

    def verify(
        self,
        actions: Sequence[Mapping[str, Any]],
        geometry: FrameGeometry,
        tree: Tree | None,
        blocks: Sequence[OcrBlock] | None = None,
    ) -> str | None:
        """Return None to request one shared OCR frame, or a verified input label.

        An empty string means the controls are proven, but no editable target
        was established for a following step. A submit requires a distinct
        requested control and a literal payload. An AX composer never counts.
        """
        selected = ""
        for action in actions:
            if action.get("kind") not in _CLICKS:
                continue
            hit = _ax_hit(action, geometry, tree)
            if hit is not None:
                label = hit.name or ""
                editable = hit.role in {"AXTextField", "AXSearchField", "AXComboBox"}
            else:
                point = _proposed_point(geometry, action)
                if "ref" in action or point is None:
                    raise TargetingError("The proposed control is unavailable.")
                if blocks is None:
                    return None
                x = action["u"] * geometry.model_visible.width
                y = action["v"] * geometry.model_visible.height
                hits = [
                    block
                    for block in blocks
                    if block.bounds.x <= x <= block.bounds.x + block.bounds.width
                    and block.bounds.y <= y <= block.bounds.y + block.bounds.height
                ]
                if len(hits) != 1 or hits[0].confidence < 0.8:
                    raise TargetingError("The point does not identify one readable control.")
                label = hits[0].text
                editable = True
                _check_landing(tree, point, None)
            if label.lstrip().startswith("#") or not _mentions(self.command, _label(label)):
                raise TargetingError("The proposed control is not named in the command.")
            selected = _label(label) if editable else ""
        _check_submission(self.command, actions, selected)
        return selected


_CLICKS = {"click", "double_click", "triple_click"}


def _ax_hit(
    action: Mapping[str, Any], geometry: FrameGeometry, tree: Tree | None
) -> AxTarget | None:
    if "ref" in action:
        return ax_target_for_ref(tree, action["ref"])
    point = _proposed_point(geometry, action)
    return ax_target_at_point(tree, point, tolerance_px=0) if point else None


def _submits(actions: Sequence[Mapping[str, Any]]) -> bool:
    return any(
        a.get("kind") == "key"
        and any(str(k).casefold() in {"enter", "return"} for k in (a.get("keys") or []))
        for a in actions
    )


def _check_submission(command: str, actions: Sequence[Mapping[str, Any]], selected: str) -> None:
    if not _submits(actions):
        return
    steps = [a for a in actions if a.get("kind") != "wait"]
    if steps and steps[0].get("kind") == "click":
        steps = steps[1:]
    if (
        selected
        and len(steps) == 2
        and steps[0].get("kind") == "type"
        and steps[1].get("kind") == "key"
        and len(steps[1].get("keys") or ()) == 1
    ):
        payload = _label(str(steps[0].get("text", "")))
        if payload != selected and _mentions(command, payload):
            return
    raise TargetingError("A submit requires a verified input control and requested text.")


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
    input_label: str,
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
    # The type must be a whole token, not the end of the instruction. Ignore
    # bare articles in control descriptions ("the channel header"), while
    # allowing a deliberately quoted or marked name such as #the.
    typed: set[str] = set()
    # A #identifier denotes a channel in a named-view selection, even when
    # the current view is a different type. Match the same type when spoken.
    # Neither a marker nor a label turns a search or edit into a selection.
    kind = ""
    for view_type in dict.fromkeys((category, "channel")):
        if not view_type:
            continue
        typed.update(
            re.findall(
                r"""(?<![\w.-])(?!(?:an?|the)\s)["“'‘]?#?([\w][\w.-]*)["”'’]?\s+"""
                + re.escape(view_type)
                + r"(?![\w-]|\.\w)",
                text,
            )
        )
        typed.update(name for name in marked if _mentions(text, name + " " + view_type))
        if typed:
            kind = view_type
            break
    if marked and not typed:
        kind = "channel"

    if plan.destination:
        name = _label(plan.destination)
        if (
            not _mentions(text, name)
            or (marked and name not in marked)
            or (typed and name not in typed)
        ):
            raise TargetingError("The selection conflicts with the requested name.")
        declared_type = _label(plan.destination_type or "")
        if declared_type and (
            (kind and declared_type != kind) or (not kind and not _mentions(text, declared_type))
        ):
            raise TargetingError("The selection conflicts with the requested view type.")
        if not kind:
            suffix = re.search(re.escape(name) + r"""["”'’]?\s+([\w-]+)(?=\s*[,.;!?]|$)""", text)
            kind = declared_type or (suffix.group(1) if suffix else "")
        selection = Destination(name, kind, scope)
    else:
        first = actions[0] if actions else {}
        clicks = [a for a in actions if a.get("kind") in _CLICKS]
        candidates = typed or marked
        if plan.destination_supplied and not candidates and not _submits(actions):
            return None
        # A prior verified input may be followed by its literal query in the
        # next step. A passive wait, key chord, or arbitrary earlier action is
        # not a selection or input proof.
        if not clicks and actions:
            if _submits(actions) and (candidates or input_label):
                if tree and any(
                    node.focused
                    and (
                        node.role == "AXTextArea"
                        or (
                            node.role in {"AXTextField", "AXSearchField", "AXComboBox"}
                            and _label(node.name or "") != input_label
                        )
                    )
                    for node in tree.nodes
                ):
                    raise TargetingError("The active input no longer matches the selected field.")
                _check_submission(text, actions, input_label)
            if not plan.done or any(a.get("kind") != "wait" for a in actions):
                return None
        if not clicks and previously_completed and not candidates:
            return None

        if clicks:
            control = _ax_hit(clicks[0], geometry, tree)
            if (
                previously_verified
                and control
                and "ref" in first
                and len(actions) == 1
                and _mentions(text, _label(control.name or ""))
            ):
                return None
            if plan.destination_supplied:
                # Disambiguate only possible payloads and submissions. Plain
                # control batches (including unlabeled icons) pass unchanged.
                editing = any(a.get("kind") == "type" for a in actions)
                if previously_verified or editing or (not typed and not plan.done):
                    return DirectControl(text)
            elif (
                control
                and len(actions) == 1
                and not typed
                and control.role in {"AXTextField", "AXTextArea", "AXComboBox", "AXSlider"}
            ):
                return None

        if not candidates:
            if title or tree is None or re.search(r'["“”]', text):
                raise TargetingError("Specify a destination or identify this step as a control.")
            return None
        if len(candidates) != 1 or (marked and typed and marked != typed):
            raise TargetingError("The requested destination is ambiguous.")
        name = next(iter(candidates))
        if not active or not category or category != kind:
            raise TargetingError("The current view does not establish a selection context.")
        selection = Destination(name, kind, scope, active)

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
    destination: Destination,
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

    _check_landing(tree, landing, ax)
    return result


def _check_landing(tree: Tree | None, landing: tuple[float, float], ax: AxTarget | None) -> None:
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
