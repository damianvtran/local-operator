"""Project runtime events into prose and an optional validated widget sidecar."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Iterable
from typing import Any, TypeGuard

from local_operator.harness.types import (
    AgentEndEvent,
    AgentEvent,
    HistoryDeltaEvent,
    Message,
    MessageUpdateEvent,
)
from local_operator.session.inline_ui_text import (
    INLINE_UI_PROVIDER_LOGIN_V1,
    INLINE_UI_V1,
    InlineUiProjection,
    InlineWidgetPlacement,
    _validate_widget,
    project_inline_ui,
)


def _project(
    text: str, *, streaming: bool, sidecars: bool, provider_login: bool = False
) -> InlineUiProjection:
    capabilities = {INLINE_UI_V1} if sidecars else set()
    if sidecars and provider_login:
        capabilities.add(INLINE_UI_PROVIDER_LOGIN_V1)
    return project_inline_ui(
        text,
        streaming=streaming,
        source_version=1,
        capabilities=frozenset(capabilities),
    )


_MAX_SIDECAR_BYTES = 48 * 1024


def _attach(
    data: dict[str, Any],
    message_id: str,
    projection: InlineUiProjection,
    *,
    include_text: bool = False,
    reconnect_seed: bool = False,
    provider_login: bool = False,
) -> bool:
    envelope = projection.get("inline_ui")
    if not envelope and not reconnect_seed:
        return False
    # Agent-end can repeat a whole run. Bound the optional augmentation, not
    # the prose frame. Preserve a prefix of complete widgets and their offsets.
    previous = data.get("inline_ui", {}).get("messages", {})
    widgets: list[InlineWidgetPlacement] = []
    # Live phone rows use a different text path. The history caller already
    # has the exact basis in the projected row and must not duplicate it.
    basis = {"text": projection["text"]} if include_text else {}

    def candidate_with(widgets: list[InlineWidgetPlacement]) -> dict[str, Any]:
        return {
            "version": 1,
            "messages": {
                **previous,
                message_id: {"version": 1, **basis, "widgets": widgets},
            },
        }

    attached = False
    if reconnect_seed:
        # Empty widgets are meaningful ONLY in a seed: the exact cumulative
        # text is authoritative even before any marked fence has closed.
        candidate = candidate_with([])
        if len(json.dumps(candidate, separators=(",", ":"))) <= _MAX_SIDECAR_BYTES:
            data["inline_ui"] = candidate
            attached = True
    marked = list(envelope["widgets"] if envelope else ())
    provider_widgets = [
        widget
        for widget in marked
        if isinstance(widget, dict)
        and isinstance(widget.get("payload"), dict)
        and widget["payload"].get("type") == "provider-login"
    ]
    base_widgets = [widget for widget in marked if widget not in provider_widgets]
    # Fit the complete base prefix first. An optional provider can never consume
    # the bytes that a base-only projection would have given a sibling widget.
    for widget in base_widgets:
        candidate = candidate_with([*widgets, widget])
        if len(json.dumps(candidate, separators=(",", ":"))) > _MAX_SIDECAR_BYTES:
            break
        widgets.append(widget)
        data["inline_ui"] = candidate
        attached = True
    if provider_login:
        for widget in provider_widgets:
            if not _valid_provider_placement(widget):
                continue
            offset = widget.get("offset")
            index = next(
                (
                    index
                    for index, existing in enumerate(widgets)
                    if type(existing.get("offset")) is int
                    and type(offset) is int
                    and existing["offset"] > offset
                ),
                len(widgets),
            )
            candidate_widgets = [*widgets[:index], widget, *widgets[index:]]
            candidate = candidate_with(candidate_widgets)
            if len(json.dumps(candidate, separators=(",", ":"))) > _MAX_SIDECAR_BYTES:
                continue
            # Only the optional placement changed; every base widget and its
            # offset remains in the same relative order.
            widgets = candidate_widgets
            data["inline_ui"] = candidate
            attached = True
    return attached


def inline_ui_retractions(envelope: dict[str, Any]) -> dict[str, Any]:
    """When exact overlays don't fit, evict them rather than keeping old text."""
    return {"version": 1, "messages": dict.fromkeys(envelope["messages"])}


def _retract(data: dict[str, Any], message_id: str) -> None:
    envelope = data.setdefault("inline_ui", {"version": 1, "messages": {}})
    envelope["messages"].setdefault(message_id, None)


def _marked(message: object) -> bool:
    return (
        isinstance(message, Message)
        and message.role == "assistant"
        and message._inline_ui_source_version == 1
    )


def is_text_block(block: dict[str, Any]) -> bool:
    # Journal encodings omit defaults, including TextContent's discriminator.
    return block.get("type", "text") == "text" and isinstance(block.get("text"), str)


def replace_text_content(data: dict[str, Any], text: str) -> None:
    # Strip from the dump, not from the stored or model-visible message. Join
    # text blocks first so a fence split across blocks cannot escape projection.
    content = data.get("content", [])
    if any(is_text_block(block) for block in content):
        out = []
        first_text = True
        for block in content:
            if not is_text_block(block):
                out.append(block)
            elif first_text:
                if text:
                    out.append({**block, "text": text})
                first_text = False
        data["content"] = out


class LiveEventPayload(dict[str, Any]):
    """Carry the owner's cut to the socket loop, never into encoded JSON."""

    def __init__(self, data: dict[str, Any], ordinal: int) -> None:
        super().__init__(data)
        self.ordinal = ordinal


class InlineUiEvents:
    """Project append-only live updates and authoritative final messages.

    The provider's message object doesn't hold accumulated text on every
    update. Track the active marked message locally rather than forwarding its
    raw provider delta. Turns have only one active assistant text stream.
    """

    def __init__(self, *, sidecars: bool = False, provider_login: bool = False) -> None:
        self._sidecars = sidecars
        self._provider_login = provider_login
        self._message_id = ""
        self._source = ""
        self._visible = ""
        self._published: set[str] = set()

    def dump(self, event: AgentEvent[Any], *, reconnect_seed: bool = False) -> dict[str, Any]:
        data = event.model_dump(mode="json")
        message = getattr(event, "message", None)
        if isinstance(message, Message) and _marked(message):
            if isinstance(event, MessageUpdateEvent):
                if self._message_id != message.id:
                    self._reset()
                    self._message_id = message.id
                self._source += event.delta
                projection = _project(
                    self._source,
                    streaming=True,
                    sidecars=self._sidecars,
                    provider_login=self._provider_login,
                )
                # The provider may send a bare message shell or a cumulative
                # copy. Reuse the streaming projection for the common latter
                # path rather than scanning the same buffer twice per update.
                message_text = message.text
                basis = (
                    projection["text"]
                    if message_text == self._source
                    else _project(message_text, streaming=True, sidecars=False)["text"]
                )
                replace_text_content(data["message"], basis)
                visible = projection["text"]
                delta = ""
                if visible.startswith(self._visible):
                    delta = visible[len(self._visible) :]
                    self._visible = visible
                # A reconnect seed retains only the latest update. It must be
                # self-contained; an ordinary subscriber still gets only deltas.
                data["delta"] = self._visible if reconnect_seed else delta
                if (
                    self._sidecars
                    and visible == self._visible
                    and _attach(
                        data,
                        message.id,
                        projection,
                        include_text=True,
                        reconnect_seed=reconnect_seed and bool(visible),
                        provider_login=self._provider_login,
                    )
                ):
                    self._published.add(message.id)
                elif message.id in self._published:
                    # The continuation may exceed the sidecar budget even
                    # though its prose is still safe to send as ordinary deltas.
                    _retract(data, message.id)
                    self._published.discard(message.id)
            else:
                projection = _project(
                    message.text,
                    streaming=False,
                    sidecars=self._sidecars,
                    provider_login=self._provider_login,
                )
                replace_text_content(data["message"], projection["text"])
                if event.type == "message_end":
                    self._finish(data, message.id, projection)
        elif isinstance(message, Message) and event.type == "message_end":
            # Recovery providers can finalize with a replacement Message that
            # has lost its source marker. Retire the prior provisional widget.
            self._finish(data, message.id, {"text": message.text})
        if isinstance(event, (AgentEndEvent, HistoryDeltaEvent)):
            for item, payload in zip(event.messages, data["messages"], strict=True):
                if isinstance(item, Message) and _marked(item):
                    projection = _project(
                        item.text,
                        streaming=False,
                        sidecars=self._sidecars,
                        provider_login=self._provider_login,
                    )
                    replace_text_content(payload, projection["text"])
                    self._finish(data, item.id, projection)
                elif self._sidecars and isinstance(item, Message) and item._inline_ui_overlay:
                    # A bridge-local reconnect delta may already hold the
                    # projected row. Forward its admitted overlay, never try
                    # to recover source fences from the prose.
                    row = item._inline_ui_overlay["messages"].get(item.id)
                    if (
                        row
                        and row.get("text") == item.text
                        and isinstance(row.get("widgets"), list)
                    ):
                        self._finish(
                            data,
                            item.id,
                            {
                                "text": item.text,
                                "inline_ui": {"version": 1, "widgets": row["widgets"]},
                            },
                        )
        if event.type == "agent_end" and self._published:
            for message_id in tuple(self._published):
                self._finish(data, message_id, {"text": ""})
        if event.type in {"message_start", "message_end", "agent_start", "agent_end"}:
            self._reset()
        if not reconnect_seed and event._live_ordinal:
            return LiveEventPayload(data, event._live_ordinal)
        return data

    def _finish(
        self, data: dict[str, Any], message_id: str, projection: InlineUiProjection
    ) -> None:
        attached = _attach(
            data,
            message_id,
            projection,
            include_text=True,
            provider_login=self._provider_login,
        )
        if message_id in self._published:
            # A prior complete widget is provisional until the provider's
            # authoritative message seals it. Null is an explicit deletion.
            if not attached:
                _retract(data, message_id)
            self._published.discard(message_id)

    def _reset(self) -> None:
        self._message_id = ""
        self._source = ""
        self._visible = ""


def journal_inline_ui(
    entries: Iterable[Any], row_ids: set[str], *, provider_login: bool = False
) -> dict[str, Any] | None:
    """Sidecar for served rows only; the durable payload already holds legacy prose.

    The marked text lives outside the public row payload. A retained ordinary
    Markdown example, an unknown version, or a clipped row is not a widget.
    """
    envelope: dict[str, Any] = {}
    for entry in entries:
        if entry.id not in row_ids or entry.inline_ui_source_version != 1:
            continue
        blocks = entry.inline_ui_source_blocks
        if blocks:
            projection = _project(
                "".join(text for _, text in blocks),
                streaming=False,
                sidecars=True,
                provider_login=provider_login,
            )
            _attach(
                envelope,
                entry.id,
                projection,
                include_text=True,
                provider_login=provider_login,
            )
    return envelope.get("inline_ui")


def attach_journal_inline_ui(
    answer: dict[str, Any], entries: Iterable[Any], *, provider_login: bool = False
) -> dict[str, Any]:
    """Augment one already bounded, negotiated journal page without changing its rows."""
    ids = {
        row["id"]
        for row in answer.get("entries", [])
        if isinstance(row.get("id"), str) and not row.get("truncated")
    }
    if sidecar := journal_inline_ui(entries, ids, provider_login=provider_login):
        answer["inline_ui"] = sidecar
    return answer


def without_inline_ui(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the legacy shape without mutating the negotiated stream."""
    if "inline_ui" not in payload:
        return payload
    return {key: value for key, value in payload.items() if key != "inline_ui"}


def _bound_event_base_with_inline_ui(
    payload: dict[str, Any], *, session_id: str | None = None
) -> dict[str, Any]:
    """A widget never spends the prose transcript's shared agent-end budget."""
    from local_operator.harness.wire import (
        AGENT_END_FRAME_BUDGET_BYTES,
        _frame_bytes,
        bound_agent_end_for_wire,
    )

    sidecar = payload.get("inline_ui")
    if payload.get("type") != "agent_end" or not isinstance(sidecar, dict):
        return bound_agent_end_for_wire(payload, session_id=session_id)
    base = without_inline_ui(payload)
    bounded = bound_agent_end_for_wire(base, session_id=session_id)
    if bounded is base and _frame_bytes(payload) <= AGENT_END_FRAME_BUDGET_BYTES:
        return payload
    # Stripping oversized inline image base64 blobs alone leaves every text row
    # and widget offset intact, so keep rendered widgets whenever no prose/row
    # elision ran and the combined lean frame still fits the wire budget.
    if (
        "elided_tool_rows" not in bounded
        and "clipped_tool_rows" not in bounded
        and not bounded.get("messages_omitted")
    ):
        candidate = {**bounded, "inline_ui": sidecar}
        if _frame_bytes(candidate) <= AGENT_END_FRAME_BUDGET_BYTES:
            return candidate
    # An elided transcript doesn't establish the exact basis for an overlay.
    # Keep only retractions, control metadata the socket fitter can drop last.
    return {**bounded, "inline_ui": inline_ui_retractions(sidecar)}


def bound_event_with_inline_ui(
    payload: dict[str, Any],
    *,
    session_id: str | None = None,
    provider_login: bool = False,
) -> dict[str, Any]:
    """Fit the base agent-end first, then admit optional provider placements."""
    from local_operator.harness.wire import AGENT_END_FRAME_BUDGET_BYTES, _frame_bytes

    base, original = partition_provider_carrier(payload)
    bounded = _bound_event_base_with_inline_ui(base, session_id=session_id)
    # An elided transcript no longer establishes exact overlay offsets. Provider
    # restoration stays off in that case, just like base sidecar reattachment.
    exact_basis = not (
        "elided_tool_rows" in bounded
        or "clipped_tool_rows" in bounded
        or bounded.get("messages_omitted")
    )
    return restore_provider_carrier(
        bounded,
        original,
        capable=provider_login and exact_basis,
        fits=lambda candidate: _frame_bytes(candidate) <= AGENT_END_FRAME_BUDGET_BYTES,
    )


def without_live_inline_ui(state: dict[str, Any]) -> dict[str, Any]:
    events = state.get("live_events")
    if not isinstance(events, list) or not any(
        isinstance(event, dict) and "inline_ui" in event for event in events
    ):
        return state
    return {
        **state,
        "live_events": [without_inline_ui(e) if isinstance(e, dict) else e for e in events],
    }


def without_desktop_inline_ui(frame: dict[str, Any]) -> dict[str, Any]:
    """Filter a shared desktop replay frame without mutating another viewer's cut."""
    payload = frame.get("payload")
    if not isinstance(payload, dict):
        return frame
    original = payload
    if frame.get("type") == "event":
        payload = without_inline_ui(payload)
    elif frame.get("type") == "frontend.update" and isinstance(
        changes := payload.get("changes"), dict
    ):
        clean = without_live_inline_ui(changes)
        if clean is not changes:
            payload = {**payload, "changes": clean}
    frontend = payload.get("frontend")
    if isinstance(frontend, dict) and isinstance(snapshot := frontend.get("snapshot"), dict):
        clean = without_live_inline_ui(snapshot)
        if clean is not snapshot:
            payload = {**payload, "frontend": {**frontend, "snapshot": clean}}
    history = payload.get("history")
    if isinstance(history, dict) and "inline_ui" in history:
        payload = {**payload, "history": without_inline_ui(history)}
    return frame if payload is original else {**frame, "payload": payload}


def _valid_provider_placement(item: Any) -> TypeGuard[InlineWidgetPlacement]:
    if not isinstance(item, dict) or set(item) != {"offset", "payload"}:
        return False
    offset = item["offset"]
    payload = item["payload"]
    if type(offset) is not int or offset < 0 or not isinstance(payload, dict):
        return False
    # Capable viewers retain only the same closed payload the projection
    # validated. Other widget types remain opaque to this provider-only filter.
    validated = _validate_widget(payload)
    return validated is not None and validated["payload"] == payload


def _filter_provider_widgets(widgets: Any, *, capable: bool) -> tuple[Any, bool]:
    if not isinstance(widgets, list):
        return widgets, False
    filtered: list[Any] = []
    changed = False
    for item in widgets:
        payload = item.get("payload") if isinstance(item, dict) else None
        if not isinstance(payload, dict) or payload.get("type") != "provider-login":
            filtered.append(item)
        elif capable and _valid_provider_placement(item):
            filtered.append(item)
        else:
            # Old viewers get no provider placement. A capable viewer also
            # fails closed on a malformed one without losing valid siblings.
            changed = True
    return (filtered if changed else widgets), changed


def _filter_provider_envelope(envelope: Any, *, capable: bool) -> tuple[Any, bool]:
    if not isinstance(envelope, dict) or not isinstance(envelope.get("messages"), dict):
        # No trustworthy row boundary exists in this optional shape. Drop the
        # sidecar, not any unrelated payload fields or other valid carriers.
        return None, True
    messages = envelope["messages"]
    filtered_messages: dict[str, Any] = {}
    changed = False
    for message_id, row in messages.items():
        if row is None:
            filtered_messages[message_id] = row
            continue
        if not isinstance(row, dict):
            filtered_messages[message_id] = None
            changed = True
            continue
        if "widgets" not in row:
            filtered_messages[message_id] = row
            continue
        widgets, widgets_changed = _filter_provider_widgets(row["widgets"], capable=capable)
        if not widgets_changed:
            if not isinstance(widgets, list):
                # A malformed supplied widget collection cannot be allowed to
                # smuggle a provider card past the viewer negotiation.
                filtered_messages[message_id] = None
                changed = True
            else:
                filtered_messages[message_id] = row
            continue
        changed = True
        filtered_messages[message_id] = {**row, "widgets": widgets} if widgets else None
    if not changed:
        return envelope, False
    return {**envelope, "messages": filtered_messages}, True


def filter_provider_login(payload: dict[str, Any], *, capable: bool = False) -> dict[str, Any]:
    """Filter only provider placements in one event/history payload, copy-on-write."""
    if "inline_ui" not in payload:
        return payload
    envelope, changed = _filter_provider_envelope(payload["inline_ui"], capable=capable)
    if not changed:
        return payload
    if envelope is None:
        return {key: value for key, value in payload.items() if key != "inline_ui"}
    return {**payload, "inline_ui": envelope}


def filter_live_provider_login(state: dict[str, Any], *, capable: bool = False) -> dict[str, Any]:
    """Filter provider placements from each ``live_events`` event payload."""
    events = state.get("live_events")
    if not isinstance(events, list):
        return state
    filtered = [
        filter_provider_login(event, capable=capable) if isinstance(event, dict) else event
        for event in events
    ]
    if all(new is old for new, old in zip(filtered, events, strict=True)):
        return state
    return {**state, "live_events": filtered}


def filter_sync_provider_login(payload: dict[str, Any], *, capable: bool = False) -> dict[str, Any]:
    """Cover direct-attach snapshot seeds and their display-history page."""
    clean = payload
    snapshot = clean.get("snapshot")
    if isinstance(snapshot, dict):
        filtered = filter_live_provider_login(snapshot, capable=capable)
        if filtered is not snapshot:
            clean = {**clean, "snapshot": filtered}
    history = clean.get("display_history")
    if isinstance(history, dict):
        filtered = filter_provider_login(history, capable=capable)
        if filtered is not history:
            clean = {**clean, "display_history": filtered}
    if isinstance(clean.get("live_events"), list):
        clean = filter_live_provider_login(clean, capable=capable)
    return clean


def filter_desktop_provider_login(
    frame: dict[str, Any], *, capable: bool = False
) -> dict[str, Any]:
    """Filter Desktop carriers without mutating another subscriber's frame.

    Authenticated owner negotiation gates production upstream; this pure helper
    only applies the reader's opt-in and validates any retained provider payload.
    """
    payload = frame.get("payload")
    if not isinstance(payload, dict):
        return frame
    clean = payload
    if frame.get("type") == "event":
        clean = filter_provider_login(clean, capable=capable)
    elif frame.get("type") == "frontend.update" and isinstance(
        changes := clean.get("changes"), dict
    ):
        filtered = filter_live_provider_login(changes, capable=capable)
        if filtered is not changes:
            clean = {**clean, "changes": filtered}
    frontend = clean.get("frontend")
    if isinstance(frontend, dict) and isinstance(snapshot := frontend.get("snapshot"), dict):
        filtered = filter_live_provider_login(snapshot, capable=capable)
        if filtered is not snapshot:
            clean = {**clean, "frontend": {**frontend, "snapshot": filtered}}
    history = clean.get("display_history")
    if isinstance(history, dict):
        filtered = filter_provider_login(history, capable=capable)
        if filtered is not history:
            clean = {**clean, "display_history": filtered}
    history = clean.get("history")
    if isinstance(history, dict):
        filtered = filter_provider_login(history, capable=capable)
        if filtered is not history:
            clean = {**clean, "history": filtered}
    return frame if clean is payload else {**frame, "payload": clean}


_CARRIER_DICT_KEYS = (
    "snapshot",
    "display_history",
    "changes",
    "frontend",
    "history",
    "payload",
    "data",
)


def filter_provider_carrier(value: Any, *, capable: bool = False) -> Any:
    """Recursively filter provider placements in every known wire carrier."""
    if not isinstance(value, dict):
        return value
    clean = filter_provider_login(value, capable=capable) if "inline_ui" in value else value
    for key in _CARRIER_DICT_KEYS:
        if key not in clean or not isinstance(clean[key], dict):
            continue
        child = clean[key]
        filtered = filter_provider_carrier(child, capable=capable)
        if filtered is not child:
            clean = {**clean, key: filtered}
    events = clean.get("live_events")
    if isinstance(events, list):
        filtered_events = [
            filter_provider_carrier(event, capable=capable) if isinstance(event, dict) else event
            for event in events
        ]
        if any(new is not old for new, old in zip(filtered_events, events, strict=True)):
            clean = {**clean, "live_events": filtered_events}
    return clean


def partition_provider_carrier(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return an independent base-fit payload and its preserved optional source."""
    base = filter_provider_carrier(payload, capable=False)
    if base is payload:
        return payload, payload
    # Base fitting often mutates its input. Keep the optional source and the
    # base completely independent so fitting can never erase placement metadata.
    original = copy.deepcopy(payload)
    base = filter_provider_carrier(copy.deepcopy(payload), capable=False)
    return base, original


def _node_at_path(root: Any, path: tuple[str | int, ...]) -> Any:
    node = root
    for part in path:
        if isinstance(part, int):
            if not isinstance(node, list) or not 0 <= part < len(node):
                return None
            node = node[part]
        else:
            if not isinstance(node, dict) or part not in node:
                return None
            node = node[part]
    return node


def _replace_path(root: Any, path: tuple[str | int, ...], value: Any) -> Any:
    if not path:
        return value
    part, *rest = path
    remaining = tuple(rest)
    if isinstance(part, int):
        nodes = list(root)
        nodes[part] = _replace_path(nodes[part], remaining, value)
        return nodes
    nodes = dict(root)
    nodes[part] = _replace_path(nodes[part], remaining, value)
    return nodes


def _placement_order(item: Any) -> tuple[int, int]:
    if isinstance(item, dict) and type(item.get("offset")) is int:
        return (0, item["offset"])
    return (1, 0)


def _restore_messages(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if "inline_ui" not in payload:
        return {"version": 1, "messages": {}}, {}
    envelope = payload["inline_ui"]
    if not isinstance(envelope, dict) or not isinstance(envelope.get("messages"), dict):
        return None
    return envelope, envelope["messages"]


def _add_provider_to_payload(
    clean_payload: dict[str, Any],
    expected_payload: dict[str, Any],
    original_row: dict[str, Any],
    original_base_row: Any,
    message_id: str,
    widget: InlineWidgetPlacement,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    clean_parts = _restore_messages(clean_payload)
    expected_parts = _restore_messages(expected_payload)
    if clean_parts is None or expected_parts is None:
        return None
    envelope, messages = clean_parts
    expected_envelope, expected_messages = expected_parts
    missing = object()
    expected_current = expected_messages.get(message_id, missing)
    if expected_current is missing:
        # A provider-only row may need a NEW null retraction before its card can
        # be restored. Mixed rows omitted by base fitting are never resurrected.
        if original_base_row is not None:
            return None
        expected_messages = {**expected_messages, message_id: None}
        expected_envelope = {**expected_envelope, "messages": expected_messages}
        expected_payload = {**expected_payload, "inline_ui": expected_envelope}
    current = messages.get(message_id, missing)
    if current is missing:
        if original_base_row is not None or expected_current not in (missing, None):
            return None
        row = original_row
        widgets = []
    elif isinstance(current, dict):
        row = current
        widgets = current.get("widgets")
    elif current is None and original_base_row is None:
        row = original_row
        widgets = []
    elif current is None and isinstance(original_base_row, dict):
        # Including the base siblings makes the invariant reject a mixed row
        # that base fitting deliberately retracted.
        row = original_base_row
        widgets = original_base_row.get("widgets")
    else:
        return None
    if not isinstance(widgets, list) or widget in widgets:
        return None
    candidate_widgets = sorted([*widgets, widget], key=_placement_order)
    candidate_messages = {**messages, message_id: {**row, "widgets": candidate_widgets}}
    candidate = {
        **clean_payload,
        "inline_ui": {**envelope, "messages": candidate_messages},
    }
    return candidate, expected_payload


def restore_provider_carrier(
    base: dict[str, Any],
    original: dict[str, Any],
    *,
    capable: bool,
    fits: Callable[[Any], bool],
) -> dict[str, Any]:
    """Add optional placements only when base content and the complete fit stay fixed."""
    if not capable:
        return base
    original_base = filter_provider_carrier(original, capable=False)
    root = base
    expected_base = base
    # One attempt per POSITION (carrier path, row, placement index), never per
    # object: ``copy.deepcopy`` and cached rows preserve aliasing, so two rows or
    # carriers that share one widget dict would otherwise count as a single
    # attempt and a capable viewer would lose every card after the first.
    attempted: set[tuple[tuple[str | int, ...], str, int]] = set()

    def restore_payload(
        clean_payload: dict[str, Any],
        original_payload: dict[str, Any],
        path: tuple[str | int, ...],
    ) -> dict[str, Any]:
        nonlocal root, expected_base
        original_base_payload = _node_at_path(original_base, path)
        original_envelope = original_payload.get("inline_ui")
        original_messages = (
            original_envelope.get("messages") if isinstance(original_envelope, dict) else None
        )
        original_base_messages = (
            original_base_payload.get("inline_ui", {}).get("messages", {})
            if isinstance(original_base_payload, dict)
            else {}
        )
        if not isinstance(original_messages, dict):
            return clean_payload
        if not isinstance(original_base_messages, dict):
            original_base_messages = {}
        for message_id, original_row in original_messages.items():
            if not isinstance(original_row, dict) or not isinstance(
                original_row.get("widgets"), list
            ):
                continue
            for index, widget in enumerate(original_row["widgets"]):
                payload = widget.get("payload") if isinstance(widget, dict) else None
                if not isinstance(payload, dict) or payload.get("type") != "provider-login":
                    continue
                marker = (path, message_id, index)
                if marker in attempted:
                    continue
                attempted.add(marker)
                if not _valid_provider_placement(widget):
                    continue
                expected_payload = _node_at_path(expected_base, path)
                if not isinstance(expected_payload, dict):
                    continue
                restored = _add_provider_to_payload(
                    clean_payload,
                    expected_payload,
                    original_row,
                    original_base_messages.get(message_id),
                    message_id,
                    widget,
                )
                if restored is None:
                    continue
                candidate, expected_candidate = restored
                candidate_root = _replace_path(root, path, candidate)
                expected_root = _replace_path(expected_base, path, expected_candidate)
                # Removing every provider must reproduce the fitted base plus
                # only the null retractions already accepted for provider rows.
                if filter_provider_carrier(candidate_root, capable=False) != expected_root:
                    continue
                if not fits(candidate_root):
                    continue
                root = candidate_root
                expected_base = expected_root
                clean_payload = candidate
        return clean_payload

    def visit(clean: Any, original_node: Any, path: tuple[str | int, ...]) -> Any:
        if not isinstance(clean, dict) or not isinstance(original_node, dict):
            return clean
        if "inline_ui" in clean and "inline_ui" in original_node:
            clean = restore_payload(clean, original_node, path)
        for key in _CARRIER_DICT_KEYS:
            child = clean.get(key)
            original_child = original_node.get(key)
            if not isinstance(child, dict) or not isinstance(original_child, dict):
                continue
            updated = visit(child, original_child, (*path, key))
            if updated is not child:
                clean = {**clean, key: updated}
        events = clean.get("live_events")
        original_events = original_node.get("live_events")
        if (
            isinstance(events, list)
            and isinstance(original_events, list)
            and len(events) == len(original_events)
        ):
            updated_events = list(events)
            changed = False
            for index, (event, original_event) in enumerate(
                zip(events, original_events, strict=True)
            ):
                if not isinstance(event, dict) or not isinstance(original_event, dict):
                    continue
                updated = visit(event, original_event, (*path, "live_events", index))
                if updated is not event:
                    updated_events[index] = updated
                    changed = True
            if changed:
                clean = {**clean, "live_events": updated_events}
        return clean

    visit(base, original, ())
    return root


def fit_provider_carrier(
    payload: dict[str, Any],
    *,
    capable: bool,
    fit_base: Callable[[dict[str, Any]], dict[str, Any]],
    fits: Callable[[Any], bool],
) -> dict[str, Any]:
    """Fit base content first, then spend only the remaining room on providers."""
    base, original = partition_provider_carrier(payload)
    fitted = fit_base(base)
    return restore_provider_carrier(fitted, original, capable=capable, fits=fits)
