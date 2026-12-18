"""Project runtime events into prose and an optional validated widget sidecar."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from local_operator.harness.types import (
    AgentEndEvent,
    AgentEvent,
    HistoryDeltaEvent,
    Message,
    MessageUpdateEvent,
)
from local_operator.session.inline_ui_text import (
    INLINE_UI_V1,
    InlineUiProjection,
    InlineWidgetPlacement,
    _validate_widget,
    project_inline_ui,
)


def _project(text: str, *, streaming: bool, sidecars: bool) -> InlineUiProjection:
    return project_inline_ui(
        text,
        streaming=streaming,
        source_version=1,
        capabilities=frozenset({INLINE_UI_V1}) if sidecars else frozenset(),
    )


_MAX_SIDECAR_BYTES = 48 * 1024


def _attach(
    data: dict[str, Any],
    message_id: str,
    projection: InlineUiProjection,
    *,
    include_text: bool = False,
    reconnect_seed: bool = False,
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
    for widget in envelope["widgets"] if envelope else ():
        candidate = candidate_with([*widgets, widget])
        if len(json.dumps(candidate, separators=(",", ":"))) > _MAX_SIDECAR_BYTES:
            break
        widgets.append(widget)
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

    def __init__(self, *, sidecars: bool = False) -> None:
        self._sidecars = sidecars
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
                projection = _project(self._source, streaming=True, sidecars=self._sidecars)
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
                    )
                ):
                    self._published.add(message.id)
                elif message.id in self._published:
                    # The continuation may exceed the sidecar budget even
                    # though its prose is still safe to send as ordinary deltas.
                    _retract(data, message.id)
                    self._published.discard(message.id)
            else:
                projection = _project(message.text, streaming=False, sidecars=self._sidecars)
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
                    projection = _project(item.text, streaming=False, sidecars=self._sidecars)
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
        attached = _attach(data, message_id, projection, include_text=True)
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


def journal_inline_ui(entries: Iterable[Any], row_ids: set[str]) -> dict[str, Any] | None:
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
                "".join(text for _, text in blocks), streaming=False, sidecars=True
            )
            _attach(envelope, entry.id, projection, include_text=True)
    return envelope.get("inline_ui")


def attach_journal_inline_ui(answer: dict[str, Any], entries: Iterable[Any]) -> dict[str, Any]:
    """Augment one already bounded, negotiated journal page without changing its rows."""
    ids = {
        row["id"]
        for row in answer.get("entries", [])
        if isinstance(row.get("id"), str) and not row.get("truncated")
    }
    if sidecar := journal_inline_ui(entries, ids):
        answer["inline_ui"] = sidecar
    return answer


def without_inline_ui(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the legacy shape without mutating the negotiated stream."""
    if "inline_ui" not in payload:
        return payload
    return {key: value for key, value in payload.items() if key != "inline_ui"}


def bound_event_with_inline_ui(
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


def _valid_provider_placement(item: Any) -> bool:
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
