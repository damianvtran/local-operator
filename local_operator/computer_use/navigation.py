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
from local_operator.computer_use.protocol import (
    FrameGeometry,
    Node,
    OcrBlock,
    Rect,
    Target,
    Tree,
)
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
    require_input: bool = False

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
                editable = hit.role in _INPUT_ROLES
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
                # OCR lacks AX roles. Only an independently named search
                # control can host a query, not an arbitrary matching word.
                editable = _label(label) == "search"
                _check_landing(tree, point, None)
            # Legacy plans can identify a text field by AX ref alone (e.g.
            # a localized search box). Remember that binding for the next
            # step, never treat an arbitrary point or composer as a field.
            field_only = self.require_input and len(actions) == 1 and hit and editable
            if label.lstrip().startswith("#") or not (
                field_only or _mentions(self.command, _label(label))
            ):
                raise TargetingError("The proposed control is not named in the command.")
            selected = _label(label) if editable else ""
        _check_input(self.command, actions, selected, require_input=self.require_input)
        return selected


_CLICKS = {"click", "double_click", "triple_click"}
_INPUT_ROLES = {"AXTextField", "AXSearchField", "AXComboBox"}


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


def _check_input(
    command: str, actions: Sequence[Mapping[str, Any]], selected: str, *, require_input: bool
) -> None:
    submit = _submits(actions)
    if not require_input and not submit:
        return
    steps = [a for a in actions if a.get("kind") != "wait"]
    if steps and steps[0].get("kind") == "click":
        steps = steps[1:]
        if not steps and selected:
            return
    if submit and steps[-1].get("kind") == "key" and len(steps[-1].get("keys") or ()) == 1:
        steps = steps[:-1]
    if selected and len(steps) == 1 and steps[0].get("kind") == "type":
        payload = " ".join(str(steps[0].get("text", "")).casefold().split())
        # A role or a previous focus click proves where input would go,
        # not that the user requested it. The field or query operation must
        # be independent of the payload (including a same-named #label).
        before = command.partition(payload)[0] if payload else ""
        if _mentions(command, payload) and (
            _mentions(before, selected) or _mentions(before, "search")
        ):
            return
    raise TargetingError("Input requires a verified field and requested text.")


def _proposed_point(
    geometry: FrameGeometry, action: Mapping[str, Any]
) -> tuple[float, float] | None:
    if "u" not in action or "v" not in action:
        return None
    return frame_fraction_to_desktop(geometry, action["u"], action["v"])


def _mentions(text: str, name: str) -> bool:
    return bool(name and re.search(r"(?<![\w.-])" + re.escape(name) + r"(?![\w-]|\.\w)", text))


def edit_payload(action: Mapping[str, Any]) -> str | None:
    """All planner actions capable of supplying text, including AX writes."""
    if action.get("kind") in {"type", "paste_text"}:
        return str(action.get("text") or "")
    if action.get("kind") == "ax_action" and action.get("ax_op") == "set_value":
        return str(action.get("value") or "")
    return None


@dataclass(frozen=True)
class _Edit:
    instruction: str
    location: str


def _edit_location(phrase: str) -> str:
    # A bare field or an explicit reference to the current draft does not
    # name a view. Keep a complete label + category for live resolution.
    phrase = phrase.removeprefix("the ")
    if "#" not in phrase:
        field = phrase.removeprefix("current ").removeprefix("this ")
        if " " not in field:
            return ""
    return phrase


def _authored_edit(command: str) -> _Edit | None:
    """Keep an explicitly addressed view separate from the authored text.

    Only split a location at the edge of the edit instruction. In particular,
    a marker in the payload never names a view, even if it matches a row.
    """
    instruction = command.removeprefix("please ")
    location = ""
    if instruction.startswith("in "):
        location, _, instruction = instruction[3:].partition(", ")
        instruction = instruction.removeprefix("please ")
    verb, _, rest = instruction.partition(" ")
    if verb not in {"type", "paste", "draft", "escribe"} and not (
        verb == "add" and " to " in rest and _mentions(rest, "draft")
    ):
        return None
    location = _edit_location(location)
    # Split once, after a quoted payload if present. A later "in" may
    # belong to the multi-word destination itself.
    closing = {'"': '"', "“": "”", "'": "'", "‘": "’"}.get(rest[:1])
    start = rest.find(closing, 1) + 1 if closing else 0
    boundary = rest.find(" in ", start)
    if boundary >= 0 and (trailing := _edit_location(rest[boundary + 4 :])):
        if location:
            raise TargetingError("The edit specifies conflicting locations.")
        location = trailing
        instruction = f"{verb} {rest[:boundary]}"
    return _Edit(instruction, location)


def _literal_edit(
    command: str, action: Mapping[str, Any], names: set[str], *, typed: set[str], verified: bool
) -> bool:
    """Distinguish an authored payload from a proposed destination query.

    The text is only the object of the request. Neither its contents nor a
    mention of an edit elsewhere in the command authorizes writing it.
    """
    if action.get("kind") not in {"type", "paste_text"}:
        return False
    edit = _authored_edit(command)
    if edit and edit.location:
        if not verified:
            return False
        command = edit.instruction
    payload = " ".join((edit_payload(action) or "").casefold().split())
    if not _mentions(command, payload):
        return False
    before, _, after = command.partition(payload)
    # Use the names already parsed with their view type. Reconstructing a
    # bare 'name type' string misses quoted names and reordered modifiers.
    if not verified and (
        any(_mentions(before, name) for name in typed)
        or any(_mentions(before, "#" + name) for name in names)
    ):
        return False
    operation = str(action.get("kind", "")).removesuffix("_text")
    # Require an imperative governing this literal, not a verb inside a
    # quotation, question or negation. Only discard an earlier action once
    # its destination was verified. A leading location is not an action.
    instruction = before.rstrip(" \"“'‘")
    if verified:
        instruction = re.split(r"(?:,|\b(?:and|then)) ", instruction)[-1]
    elif instruction.startswith("in "):
        instruction = instruction.partition(", ")[2]
    instruction = instruction.removeprefix("please ")
    if instruction == "escribe":
        instruction = "type"
    if instruction == operation or instruction == "draft":
        return True
    # Insertion into a draft requires both an action and a recipient. An
    # incidental mention of the draft after a navigation is not a request.
    return instruction == "add" and after.lstrip().startswith("to ") and _mentions(after, "draft")


def _focused_input(tree: Tree | None, selected: str, command: str) -> str:
    """Use the field's observed role or independent name, never a composer."""
    focused = (
        [n for n in tree.nodes if n.focused and n.role in _INPUT_ROLES | {"AXTextArea"}]
        if tree
        else []
    )
    if not focused:
        return selected
    node = focused[0]
    if len(focused) != 1 or not node.enabled or is_hard_denied_node(node):
        raise TargetingError("No unique usable input field is focused.")
    label = _label(node.name or "")
    if selected and (node.role not in _INPUT_ROLES or label != selected):
        raise TargetingError("The active input no longer matches the selected field.")
    if node.role in _INPUT_ROLES and (
        selected
        or _mentions(command, label)
        or (node.role == "AXSearchField" and _mentions(command, "search"))
    ):
        return label
    return ""


def _picker_shortcut(action: Mapping[str, Any]) -> bool:
    return (
        action.get("kind") == "key"
        and action.get("keys") == ["meta", "k"]
        and action.get("phase", "press") == "press"
        and action.get("simultaneous", True) is True
    )


def _picker_query(steps: Sequence[Mapping[str, Any]], name: str) -> bool:
    return (
        bool(steps)
        and steps[0].get("kind") == "type"
        and str(steps[0].get("text")).casefold() in {name, "#" + name}
        and (
            len(steps) == 1
            or (
                len(steps) == 2
                and steps[1].get("kind") == "key"
                and steps[1].get("keys") in (["enter"], ["return"])
            )
        )
    )


def _check_picker(actions: Sequence[Mapping[str, Any]], destination: Destination) -> None:
    """A proposed shortcut is a request to select, never a batch to replay.

    Accept a legacy query and submit only when they describe this exact
    selection. The executor reconstructs every action from fresh AX evidence.
    """
    steps = [a for a in actions if a.get("kind") != "wait"]
    if steps and _picker_shortcut(steps[0]) and destination.category:
        if len(steps) == 1 or _picker_query(steps[1:], destination.name):
            return
    raise TargetingError("A picker requires a named view and an exact selection.")


def selection_tail(plan: CommandStepDecision, selected: Destination, command: str = "") -> bool:
    """Identify an already executed query without consulting the newly focused editor.

    Split plans can propose the query and submit separately, with passive
    waits. Neither the active title nor the next model reply may rebind the
    original selection. Do not replay a tail mixed with unrelated actions.
    """
    steps = [a for a in plan.actions if a.get("kind") != "wait"]
    # An authored edit may intentionally contain the selected label. It
    # still goes through the live destination and literal checks below.
    if (
        len(steps) == 1
        and edit_payload(steps[0]) is not None
        and _authored_edit(command.casefold())
    ):
        return False
    if steps and not any(
        (payload := edit_payload(a)) is not None and _label(payload) == selected.name for a in steps
    ):
        if not _submits(steps):
            return False
        # A new control can take its own query and submit in one batch.
        # DirectControl.verify must still prove the click and literal payload.
        if (
            plan.destination_supplied
            and plan.destination is None
            and steps[0].get("kind") == "click"
        ):
            return False
    if (
        (plan.destination and _label(plan.destination) != selected.name)
        or (plan.destination_type and _label(plan.destination_type) != selected.category)
        or (
            steps
            and not _picker_query(steps, selected.name)
            and not (len(steps) == 1 and _submits(steps) and len(steps[0]["keys"]) == 1)
        )
    ):
        raise TargetingError("The remaining actions conflict with the completed selection.")
    return True


def _selection_operand(text: str) -> str:
    """Only a positive selection directive may drive a plan without the planner.

    Keep the entire object, including any continuation. A mention, field
    payload or quoted instruction is not evidence of a terminal selection.
    """
    instruction = text.removeprefix("please ")
    match = re.match(r"(?:(?:find and )?(?:open|select)|(?:go|navigate|switch) to) ", instruction)
    return instruction[match.end() :].removeprefix("the ") if match else ""


def _requested_names(text: str, category: str) -> tuple[set[str], set[str], str]:
    """Extract literal labels, never instructions, from the caller's own words."""
    marked = {s.rstrip(".") for s in re.findall(r"(?<![\w#])#([\w][\w.-]*)", text)}
    # Parse a whole noun phrase, not the word nearest the type. In particular,
    # a visible suffix of a missing multi-word name is never a substitute.
    operand = _selection_operand(text) or text
    typed: set[str] = set()
    # A #identifier denotes a channel in a named-view selection, even when
    # the current view is a different type. Match the same type when spoken.
    # Neither a marker nor a label turns a search or edit into a selection.
    kind = ""
    for view_type in dict.fromkeys((category, "channel")):
        if not view_type:
            continue
        for match in re.finditer(r"\s+" + re.escape(view_type) + r"(?![\w-]|\.\w)", operand):
            phrase = operand[: match.start()]
            # A bare article describes the control ("the channel header"),
            # whereas a quoted or marked article is an explicit name.
            if phrase.rpartition(" ")[2] not in {"a", "an", "the"}:
                name = _label(phrase.strip("\"“”'‘’"))
                if name:
                    typed.add(name)
        if typed:
            kind = view_type
            break
    if marked and not typed:
        kind = "channel"
    return marked, typed, kind


@dataclass
class NavigationTurn:
    """Intent shared by both Computer lanes and their workers, never tool arguments.

    The observation can establish the current view type and scope. It cannot
    supply a new goal or turn a failed selection into permission to edit.
    Keep only identity and progress; re-read controls before every mutation.
    """

    text: str
    destination: Destination | None = None
    target: Target | None = None
    picker_started: bool = False
    attempted: bool = False
    verified: bool = False
    view_type: str = ""
    # The native host retires AX refs on title changes. Only an independent
    # foreground (process, physical window) pair can bridge such a change.
    focused_window: tuple[int, str] | None = None

    def __post_init__(self) -> None:
        self.text = " ".join(self.text.casefold().split())

    def note_context(self, title: str | None) -> None:
        # The speech-onset title is a hint for classifying the request only.
        # Always bind the request to a live target before activation.
        self.view_type = _title_parts(title)[1]

    @property
    def editing(self) -> bool:
        return _authored_edit(self.text) is not None

    @property
    def needs_context(self) -> bool:
        # A transitive instruction may contain a label and a view type we
        # won't know until we see the window. This safety check must not
        # depend on recognizing a verb from the narrower planning fast path.
        edit = _authored_edit(self.text)
        return bool(edit.location) if edit else " " in self.text.partition(" ")[2]

    def requested(self, title: str | None) -> Destination | None:
        edit = _authored_edit(self.text)
        if edit and not edit.location:
            return None
        active, category, scope = _title_parts(title)
        marked, typed, kind = _requested_names(
            edit.location if edit else self.text, category or self.view_type
        )
        names = marked | typed
        if not names:
            if edit and title:
                raise TargetingError("The edit location cannot be verified in this window.")
            return self.destination
        if len(names) != 1:
            raise TargetingError("The requested destination is ambiguous.")
        return Destination(next(iter(names)), kind, scope, active)

    @property
    def completed_request(self) -> Destination | None:
        """Only coalesce a terminal name, never discard an explicit continuation."""
        if not self.verified or not self.destination:
            return None
        return self.destination if self._terminal(self.destination) else None

    def _terminal(self, destination: Destination) -> bool:
        operand = _selection_operand(self.text).rstrip(" .!?")
        literal = operand.removesuffix(" " + destination.category).strip("\"“”'‘’")
        return _label(literal) == destination.name

    def visible_plan(self, title: str | None, tree: Tree | None) -> CommandStepDecision | None:
        """Skip positioning only for a complete, unambiguous selection.

        This is a proposal, not dispatch evidence. The usual live row, policy
        and postcondition checks must still succeed before reporting success.
        """
        if not title or not tree or tree.kind != "full" or self.verified:
            return None
        try:
            requested = self.requested(title)
            if not requested or not self._terminal(requested):
                return None
            if requested.matches(title):
                return CommandStepDecision(done=True, destination=requested.name)
            ref = picker_row(tree, requested, title)
        except TargetingError:
            # Inconclusive evidence cannot originate a plan.
            return None
        if not ref:
            return None
        return CommandStepDecision(
            done=True, destination=requested.name, actions=[{"kind": "click", "ref": ref}]
        )

    def bind(self, destination: Destination, target: Target) -> None:
        if self.destination is not None and (
            self.target != target
            or self.destination.name != destination.name
            or self.destination.category != destination.category
            or self.destination.scope != destination.scope
            or (
                self.destination.from_row
                and destination.from_row
                and destination.from_row not in {self.destination.from_row, destination.name}
            )
        ):
            raise TargetingError("The requested destination changed during navigation.")
        self.destination = self.destination or destination
        self.target = target

    def guard_unbound_picker(self, actions: Sequence[Mapping[str, Any]]) -> None:
        """A bare shortcut is not evidence that focus moved into a picker."""
        steps = [a for a in actions if a.get("kind") not in {"wait", "hover", "scroll", "zoom"}]
        if not steps:
            return
        if self.picker_started:
            if len(steps) == 1 and _literal_edit(
                self.text, steps[0], set(), typed=set(), verified=False
            ):
                return
            raise TargetingError("The shortcut did not establish a verified query field.")
        if any(_picker_shortcut(a) for a in steps):
            if len(steps) != 1:
                raise TargetingError("Cannot replay input after an unverified shortcut.")
            self.picker_started = True

    def direct_selection(
        self, actions: Sequence[Mapping[str, Any]], destination: Destination
    ) -> bool:
        """Only a single activation or a picker request can be reconstructed.

        Validate the *whole* proposal before changing focus. A literal edit
        governed by the user, unlike an inferred query, stays an ordinary edit.
        """
        steps = [a for a in actions if a.get("kind") != "wait"]
        if not steps or all(a.get("kind") in {"hover", "scroll"} for a in steps):
            return False
        first = steps[0]
        if len(steps) == 1:
            if _literal_edit(
                self.text,
                first,
                {destination.name},
                typed={destination.name},
                verified=self.verified,
            ):
                return False
            if (
                first.get("kind") == "click"
                and first.get("button", "left") == "left"
                and not first.get("modifiers")
            ) or (first.get("kind") == "ax_action" and first.get("ax_op") == "press"):
                return True
        if not _picker_shortcut(first):
            raise TargetingError(
                "Navigation cannot edit or submit text. Reveal the exact row instead."
            )
        _check_picker(steps, destination)
        return True


def command_destination(
    command: str,
    title: str | None,
    plan: CommandStepDecision,
    tree: Tree | None,
    geometry: FrameGeometry,
    *,
    previously_verified: bool,
    previously_completed: bool,
    previously_entered: bool,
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
    edit = _authored_edit(text)
    editing = edit is not None and not edit.location
    marked, typed, kind = _requested_names(
        edit.location if edit and edit.location else text, category
    )
    if edit and edit.location and len(typed | marked) != 1:
        raise TargetingError("The edit requires one verifiable destination.")

    if plan.destination:
        if editing:
            raise TargetingError("An edit payload cannot select a destination.")
        name = _label(plan.destination)
        if (
            not _mentions(text, name)
            or (marked and name not in marked)
            or (typed and typed != {name})
        ):
            raise TargetingError("The selection conflicts with the requested name.")
        declared_type = _label(plan.destination_type or "")
        if declared_type and (
            (kind and declared_type != kind) or (not kind and not _mentions(text, declared_type))
        ):
            raise TargetingError("The selection conflicts with the requested view type.")
        if not kind:
            # Without a known view type the planner cannot silently split a
            # multi-word label into a name and an inferred type. A declared
            # cross-view type still has to delimit the complete literal.
            kind = declared_type
            if kind:
                _, typed, _ = _requested_names(text, kind)
            operand = _selection_operand(text).rstrip(" .!?")
            if not typed and operand:
                typed = {_label(operand.strip("\"“”'‘’"))}
            if typed and typed != {name}:
                raise TargetingError("The selection conflicts with the requested name.")
        selection = Destination(name, kind, scope)
    else:
        first = actions[0] if actions else {}
        clicks = [a for a in actions if a.get("kind") in _CLICKS]
        candidates = typed or marked
        if plan.destination_supplied and not candidates and not _submits(actions):
            return None
        # A split plan can propose just the opening chord first. A spoken
        # name/type can prove a *visible row* below, never keyboard permission.
        picker = any(_picker_shortcut(a) for a in actions)
        if candidates and picker and (clicks or not typed):
            raise TargetingError("A picker requires a single named selection.")
        # A picker proposal must reach _check_picker below in its entirety,
        # even after earlier actions. Positioning is never input evidence.
        steps = [a for a in actions if a.get("kind") != "wait"]
        if not actions and (previously_entered or (not candidates and previously_completed)):
            return None
        if candidates and not picker and actions:
            # Focusing for an authored edit does not select a view. Keep
            # literal validation for the write, including a combined batch.
            payload = steps
            if editing and plan.destination_supplied and first.get("kind") == "click":
                payload = steps[1:]
                if not payload and not plan.done:
                    return None
            if len(payload) == 1 and _literal_edit(
                text, payload[0], typed | marked, typed=typed, verified=previously_verified
            ):
                return None
            if edit and edit.location and any(edit_payload(a) is not None for a in steps):
                raise TargetingError("Verify the edit location before entering the requested text.")
            # Check the whole batch before dispatch: a click cannot authorize
            # a following paste, shortcut or unrelated AX mutation.
            if any(a.get("kind") not in _CLICKS | {"hover", "scroll", "zoom"} for a in steps):
                if clicks:
                    return DirectControl(text, require_input=True)
                selected = _focused_input(tree, input_label, text)
                _check_input(text, actions, selected, require_input=True)
                return None
            if not clicks:
                if not plan.done or previously_verified:
                    return None
                raise TargetingError("The action cannot prove the requested selection.")
        elif not candidates and actions and not clicks:
            if input_label and _submits(actions):
                selected = _focused_input(tree, input_label, text)
                _check_input(text, actions, selected, require_input=True)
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
            if plan.destination_supplied and (previously_verified or not candidates):
                return DirectControl(text)
            if len(steps) == 1 and not plan.done and not typed:
                if control and control.role in _INPUT_ROLES:
                    return DirectControl(text, require_input=True)
                if plan.destination_supplied and _mentions(text, "search"):
                    return DirectControl(text, require_input=True)
                if not candidates and control and control.role in {"AXTextArea", "AXSlider"}:
                    return None

        if editing:
            raise TargetingError("An edit payload cannot select a destination.")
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
        _check_picker(actions, selection)
    return selection


def _unique_ocr_label(blocks: Sequence[OcrBlock], name: str) -> OcrBlock | None:
    # As with AX, prove uniqueness before checking the point. The model's
    # distance to a row is a sanity check, not evidence against a second row.
    matches = [b for b in blocks if _label(b.text) == name]
    if len(matches) > 1:
        raise TargetingError("Multiple labels match the requested destination.")
    return matches[0] if matches else None


def picker_ocr_row(
    destination: Destination, title: str | None, blocks: Sequence[OcrBlock]
) -> dict[str, float] | None:
    """Find the exact marked row in an independently identified visible list.

    The active row anchors a column, not a radius around a predicted point.
    If scrolled out, require a regular run of distinct, marked rows instead.
    A lone mention in content or an ambiguous label is never a click target.
    """
    active, category, _ = _title_parts(title)
    if not active or not category or category != destination.category:
        return None
    row = _unique_ocr_label(blocks, destination.name)
    if row is None:
        return None
    marked = row.text.lstrip().startswith("#")
    rect = row.bounds
    aligned = [
        b
        for b in blocks
        if b.confidence >= 0.8
        and b.text.lstrip().startswith("#") == marked
        and b.bounds.width > 0
        and rect.height / 2 <= b.bounds.height <= 1.5 * rect.height
        and abs(b.bounds.x - rect.x) <= rect.height
        and abs(b.bounds.y - rect.y) >= rect.height
    ]
    names = {_label(b.text) for b in aligned} - {""}
    if active not in names:
        # Confirm a full four-row stack containing the exact target. Neither
        # the proposed point nor unrelated labels elsewhere qualify the row.
        stack = sorted([row, *aligned], key=lambda b: b.bounds.y)
        index = stack.index(row)
        for start in range(max(0, index - 3), min(index + 1, len(stack) - 3)):
            run = stack[start : start + 4]
            gaps = [b.bounds.y - a.bounds.y for a, b in zip(run, run[1:])]
            if (
                marked
                and len({_label(b.text) for b in run}) == 4
                and min(gaps) >= rect.height
                and max(gaps) <= min(4 * rect.height, min(gaps) + rect.height / 2)
            ):
                break
        else:
            raise TargetingError("No consistent visible list contains the requested row.")
    if (
        row.confidence < 0.8
        or len(names) < 2
        or not any(abs(b.bounds.y - rect.y) <= 4 * rect.height for b in aligned)
    ):
        raise TargetingError("The destination is not in a confirmed list.")
    b = row.normalized_bounds
    return {"u": b.x + b.width / 2, "v": b.y + b.height / 2}


def picker_field(tree: Tree, before: Tree) -> Node | None:
    """Require a newly presented search control, not a pre-existing editor.

    Native AX omits empty strings and subroles. A generic AXTextField with
    a suggestive label is not proof. Bind set_value to this exact control
    instead of typing into whichever element has focus at dispatch time.
    """
    focused = [n for n in tree.nodes if n.focused and n.role not in {"AXWindow", "AXApplication"}]
    if not focused:
        return None  # The new panel may not be mounted yet.
    if len(focused) != 1:
        raise TargetingError("No unique focused picker control.")
    field = focused[0]
    parent = next((n for n in tree.nodes if n.ref == field.parent), None)
    # Web controls can expose a plain text field *inside* an AXComboBox,
    # or a field and a list of suggestions inside a newly mounted group.
    # Do not infer a search control from a name, placeholder, or AXWebArea.
    search_roles = {"AXSearchField", "AXComboBox"}
    if (
        not parent
        or parent.role in {"AXWindow", "AXApplication", "AXWebArea"}
        or any(n.ref in {field.ref, parent.ref} for n in before.nodes)
        or ax_target_for_ref(tree, field.ref) is None
        or not parent.enabled
        or is_hard_denied_node(parent)
    ):
        raise TargetingError("The shortcut did not open a new searchable control.")
    if field.role == "AXTextField" and parent.role not in search_roles:
        # The host drops AXSearchField when it is only a subrole. A plain
        # text box alone (even one named Search) is insufficient evidence.
        lists = {n.ref for n in tree.nodes if n.role == "AXList" and n.parent == parent.ref}
        if not any(
            n.parent in lists and (n.name or "").startswith("#") and is_activation_node(n)
            for n in tree.nodes
        ):
            return None
    elif field.role not in search_roles | {"AXTextField"}:
        raise TargetingError("The shortcut did not focus a searchable control.")
    return field


def picker_may_open(tree: Tree, destination: Destination, title: str) -> bool:
    """Never toggle a picker twice, or invoke a shortcut in a draft editor.

    A default, empty composer in a confirmed list view may have focus. Only
    the shortcut runs here. The composer is never a candidate for set_value.
    """
    active, category, _ = _title_parts(title)
    for n in tree.nodes:
        if not n.focused:
            continue
        if n.role in {"AXTextField", "AXComboBox", "AXSearchField"} or is_hard_denied_node(n):
            return False
        if n.role == "AXTextArea" and (
            n.value
            or category != destination.category
            or not any(
                row.role in {"AXRow", "AXLink", "AXButton"}
                and row.parent
                and _label(row.name or "") == active
                and is_activation_node(row)
                for row in tree.nodes
            )
        ):
            return False
    return True


def picker_row(
    tree: Tree, destination: Destination, title: str, field: Node | None = None
) -> str | None:
    """A row must belong to the active list or the new picker's results.

    In particular, neither a same-named sidebar entry behind a picker nor
    a message containing the label is evidence of a selectable result.
    """
    active, category, _ = _title_parts(title)
    rows = [n for n in tree.nodes if n.role in {"AXRow", "AXLink", "AXButton", "AXMenuItem"}]
    matches = [n for n in rows if _label(n.name or "") == destination.name]
    if not matches:
        return None
    if len(matches) != 1:
        raise TargetingError("Multiple rows match the requested destination.")
    row = matches[0]
    nodes = {n.ref: n for n in tree.nodes}
    parent = nodes.get(row.parent or "")
    target = ax_target_for_ref(tree, row.ref)
    if (
        target is None
        or not target.press_op
        or _in_toolbar(tree, target.center)
        or not parent
        or not parent.enabled
        or is_hard_denied_node(parent)
        or parent.role not in {"AXList", "AXTable", "AXOutline", "AXMenu"}
    ):
        raise TargetingError("The requested row cannot be activated safely.")
    # A toolbar can contain lists and buttons resembling a view selector.
    # Require the complete parent chain, including its containing window.
    ancestor = parent
    seen: set[str] = set()
    while ancestor.role != "AXWindow":
        owner = nodes.get(ancestor.parent or "")
        if ancestor.role == "AXToolbar" or ancestor.ref in seen or owner is None:
            raise TargetingError("The proposed list has no safe window context.")
        seen.add(ancestor.ref)
        ancestor = owner
    if ancestor.parent or ancestor.ref != tree.nodes[0].ref:
        raise TargetingError("The proposed list belongs to a different window.")
    if field is None:
        if category != destination.category or not any(
            n.parent == row.parent
            and n.role == row.role
            and _label(n.name or "") == active
            and (n.name or "").startswith("#") == (row.name or "").startswith("#")
            for n in rows
        ):
            raise TargetingError("The requested row is not in the active list.")
    elif parent.parent not in {field.ref, field.parent} or (
        destination.category == "channel" and not (row.name or "").startswith("#")
    ):
        raise TargetingError("The requested row is not a scoped picker result.")
    return row.ref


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


def _in_toolbar(tree: Tree, point: tuple[float, float]) -> bool:
    return any(
        n.role == "AXToolbar"
        and n.bounds
        and n.bounds.x <= point[0] <= n.bounds.x + n.bounds.width
        and n.bounds.y <= point[1] <= n.bounds.y + n.bounds.height
        for n in tree.nodes
    )


def destination_click(
    action: Mapping[str, Any],
    destination: Destination,
    geometry: FrameGeometry,
    tree: Tree | None,
    ax: AxTarget | None,
    blocks: Sequence[OcrBlock],
    title: str | None = None,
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
        # A point in a sparse shell's toolbar is not a selection. The same
        # stronger list proof as a keyboard proposal may replace it.
        if tree and tree.truncated and _in_toolbar(tree, point):
            row = picker_ocr_row(destination, title, blocks)
            if row is None:
                raise TargetingError("The toolbar does not identify a destination.")
            result.update(row)
        x, y = result["u"] * width, result["v"] * height
        match = _unique_ocr_label(blocks, destination.name)
        if match is None or match.confidence < 0.8 or not _near_row(x, y, match.bounds):
            raise TargetingError("No unique, high-confidence label near the proposed click.")
        b = match.normalized_bounds
        u, v = b.x + b.width / 2, b.y + b.height / 2
        # Normalized and compatibility coordinates must describe the same row.
        rect = match.bounds
        if not rect.y <= y <= rect.y + rect.height:
            # A lone word close to a guessed point might be a non-actionable
            # heading, status, or message. A move between rows needs evidence
            # that the proposed point is in the same stack of labels.
            # A miss can be on a third row, not the active one. In the
            # absence of AX roles, also require the same list marker on the
            # target, source and the independently identified active item.
            marked_list = match.text.lstrip().startswith("#") and any(
                block.confidence >= 0.8
                and block.text.lstrip().startswith("#")
                and _label(block.text) == destination.from_row
                and abs(block.bounds.x - rect.x) <= rect.height
                for block in blocks
            )
            if not any(
                other is not match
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

    # Toolbar points can propose a search. A redirected selection must
    # actually leave the toolbar, including an OCR-only landing.
    if tree and _in_toolbar(tree, landing):
        raise TargetingError("The destination lies in the toolbar.")
    # An independently recognized row can coincide with an accessible
    # control for the same label. Keep the OCR hotspot (not the wider AX
    # bounds); any unrelated or duplicate control remains a veto.
    if ax is None and tree and ax_target_at_point(tree, landing, tolerance_px=0):
        matching = destination_ax_target(tree, destination.name)
        if matching and matching.ref == picker_row(tree, destination, title or ""):
            ax = matching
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
