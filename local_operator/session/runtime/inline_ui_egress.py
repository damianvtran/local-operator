"""Project runtime events into prose and an optional validated widget sidecar."""

from __future__ import annotations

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
    INLINE_UI_IMAGE_GRID_V1,
    INLINE_UI_PROVIDER_LOGIN_V1,
    INLINE_UI_V1,
    InlineUiProjection,
    InlineWidgetPlacement,
    _parts,
    _project_parts,
    _validate_widget,
    project_inline_ui,
)
from local_operator.stat_cache import clone_json


def _project(
    text: str,
    *,
    streaming: bool,
    sidecars: bool,
    provider_login: bool = False,
    image_grid: bool = False,
    stored_text: str | None = None,
) -> InlineUiProjection:
    capabilities = {INLINE_UI_V1} if sidecars else set()
    if sidecars and provider_login:
        capabilities.add(INLINE_UI_PROVIDER_LOGIN_V1)
    if sidecars and image_grid:
        capabilities.add(INLINE_UI_IMAGE_GRID_V1)
    projection = project_inline_ui(
        text,
        streaming=streaming,
        source_version=1,
        capabilities=frozenset(capabilities),
    )
    # Old writers kept items-only grids literal, but turned untitled images
    # or conflicting arrays into Markdown. Reconstruct that exact basis before
    # placing siblings; never guess offsets against an edited stored row.
    if (
        stored_text is not None
        and projection["text"] != stored_text
        and ("image_grid" in text or "lop-ui" in stored_text or "lop-ui" in projection["text"])
    ):
        # The intermediate writer already normalized `items`, but still
        # salvaged untitled `images`. Match one whole historical projection,
        # never mix spans from different generations or accept edited prose.
        for basis in ("alias", "literal"):
            old = _project_parts(
                _parts(text, streaming=False, grid_basis=basis), frozenset(capabilities)
            )
            if old["text"] == stored_text:
                return old
        return {"text": stored_text}
    return projection


_MAX_SIDECAR_BYTES = 48 * 1024


def _attach(
    data: dict[str, Any],
    message_id: str,
    projection: InlineUiProjection,
    *,
    include_text: bool = False,
    reconnect_seed: bool = False,
    provider_login: bool = False,
    image_grid: bool = False,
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

    empty_size = len(json.dumps(candidate_with([]), separators=(",", ":")))
    if empty_size > _MAX_SIDECAR_BYTES:
        return False
    attached = False
    if reconnect_seed:
        # Empty widgets are meaningful ONLY in a seed: the exact cumulative
        # text is authoritative even before any marked fence has closed.
        attached = True
    marked = list(envelope["widgets"] if envelope else ())
    base_widgets: list[InlineWidgetPlacement] = []
    provider_widgets: list[InlineWidgetPlacement] = []
    image_grid_widgets: list[InlineWidgetPlacement] = []
    for widget in marked:
        if (
            isinstance(widget, dict)
            and isinstance(widget.get("payload"), dict)
            and widget["payload"].get("type") == "provider-login"
        ):
            provider_widgets.append(widget)
        elif (
            isinstance(widget, dict)
            and isinstance(widget.get("payload"), dict)
            and widget["payload"].get("type") == "image_grid"
        ):
            image_grid_widgets.append(widget)
        else:
            base_widgets.append(widget)
    # Fit the complete base prefix first. An optional provider can never consume
    # the bytes that a base-only projection would have given a sibling widget.
    # Compact JSON array encoding adds exact ``len(dumps(widget)) + (1 if non-empty else 0)``
    # bytes per widget regardless of placement position, avoiding O(N * 48 KiB)
    # re-serialization across large fence counts.
    current_bytes = empty_size
    for widget in base_widgets:
        delta = len(json.dumps(widget, separators=(",", ":"))) + (1 if widgets else 0)
        if current_bytes + delta > _MAX_SIDECAR_BYTES:
            break
        current_bytes += delta
        widgets.append(widget)
        attached = True
    added_optional = False
    if provider_login:
        for widget in provider_widgets:
            if not _valid_provider_placement(widget):
                continue
            delta = len(json.dumps(widget, separators=(",", ":"))) + (1 if widgets else 0)
            if current_bytes + delta > _MAX_SIDECAR_BYTES:
                break
            current_bytes += delta
            widgets.append(widget)
            added_optional = True
            attached = True
    if image_grid:
        # Grids are optional too: base sidecars keep their budget, and grids
        # spend only what base and earlier optional placements left behind.
        for widget in image_grid_widgets:
            if not _valid_image_grid_placement(widget):
                continue
            delta = len(json.dumps(widget, separators=(",", ":"))) + (1 if widgets else 0)
            if current_bytes + delta > _MAX_SIDECAR_BYTES:
                break
            current_bytes += delta
            widgets.append(widget)
            added_optional = True
            attached = True
    if added_optional:
        # Stable sort keeps every base widget in its original relative order
        # while inserting accepted optional placements at their UTF-16 offsets.
        widgets.sort(key=_placement_order)
    if attached:
        data["inline_ui"] = candidate_with(widgets)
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


def passive_source(message: dict[str, Any]) -> str:
    """Exact, untruncated assistant text; never use a serialized payload as prose."""
    if message.get("role") != "assistant":
        return ""
    blocks = message.get("content")
    if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
        return ""
    return "".join(b["text"] for b in blocks if is_text_block(b))


def passive_projection(source: str) -> InlineUiProjection:
    return _project_parts(
        _parts(source, streaming=False, passive_only=True),
        frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1}),
    )


def passive_widget_cost(
    row: dict[str, Any], admitted: Callable[[str, str], bool]
) -> tuple[int, int]:
    """Price one eligible legacy message, never change the public row here.

    Return the size of a member (including its comma) and the change in basis
    text bytes. A rejected example must consume no room in the shared envelope.
    """
    from local_operator.session.row_clip import wire_size

    payload = row.get("payload")
    if row.get("truncated") or not isinstance(payload, dict):
        return 0, 0
    source = passive_source(payload)
    mid = row["id"]
    if len(source) > _MAX_SIDECAR_BYTES or "lop-ui" not in source or not admitted(mid, source):
        return 0, 0
    projection = passive_projection(source)
    sidecar: dict[str, Any] = {}
    if not _attach(sidecar, mid, projection, include_text=True, image_grid=True):
        return 0, 0
    overlay = sidecar["inline_ui"]["messages"][mid]
    if "inline_ui" not in projection or overlay["widgets"] != projection["inline_ui"]["widgets"]:
        return 0, 0
    patched = dict(payload)
    replace_text_content(patched, projection["text"])
    delta = wire_size(patched["content"]) - wire_size(payload["content"])
    member = wire_size(mid) + 2 + wire_size(overlay)
    # A late downgrade restores this literal row and removes its placement.
    # Its text savings can pay for its own member, never another row's bytes.
    return member, max(delta, -member)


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

    def __init__(
        self,
        *,
        sidecars: bool = False,
        provider_login: bool = False,
        image_grid: bool = False,
    ) -> None:
        self._sidecars = sidecars
        self._provider_login = sidecars and provider_login
        self._image_grid = sidecars and image_grid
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
                    image_grid=self._image_grid,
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
                        image_grid=self._image_grid,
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
                    image_grid=self._image_grid,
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
                        image_grid=self._image_grid,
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
            image_grid=self._image_grid,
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
    entries: Iterable[Any],
    row_ids: set[str],
    *,
    provider_login: bool = False,
    image_grid: bool = False,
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
            source = "".join(text for _, text in blocks)
            # Source-only callers have no persisted payload to compare.
            content = getattr(entry, "payload", {}).get("content")
            stored = None
            if isinstance(content, list):
                stored = "".join(
                    b["text"] for b in content if isinstance(b, dict) and is_text_block(b)
                )
            projection = _project(
                source,
                streaming=False,
                stored_text=stored,
                sidecars=True,
                provider_login=provider_login,
                image_grid=image_grid,
            )
            _attach(
                envelope,
                entry.id,
                projection,
                include_text=True,
                provider_login=provider_login,
                image_grid=image_grid,
            )
    return envelope.get("inline_ui")


def attach_journal_inline_ui(
    answer: dict[str, Any],
    entries: Iterable[Any],
    *,
    provider_login: bool = False,
    image_grid: bool = False,
) -> dict[str, Any]:
    """Augment one already bounded, negotiated journal page without changing its rows."""
    ids = {
        row["id"]
        for row in answer.get("entries", [])
        if isinstance(row.get("id"), str) and not row.get("truncated")
    }
    if sidecar := journal_inline_ui(
        entries, ids, provider_login=provider_login, image_grid=image_grid
    ):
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
    image_grid: bool = False,
) -> dict[str, Any]:
    """Fit the base agent-end first, then admit optional provider/grid placements."""
    from local_operator.harness.wire import AGENT_END_FRAME_BUDGET_BYTES, _frame_bytes

    base, original = partition_optional_carrier(payload)
    bounded = _bound_event_base_with_inline_ui(base, session_id=session_id)
    # An elided transcript no longer establishes exact overlay offsets. Optional
    # restoration stays off in that case, just like base sidecar reattachment.
    exact_basis = not (
        "elided_tool_rows" in bounded
        or "clipped_tool_rows" in bounded
        or bounded.get("messages_omitted")
    )
    return restore_optional_carrier(
        bounded,
        original,
        provider_login=provider_login and exact_basis,
        image_grid=image_grid and exact_basis,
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


def _valid_image_grid_placement(item: Any) -> TypeGuard[InlineWidgetPlacement]:
    if not isinstance(item, dict) or set(item) != {"offset", "payload", "span"}:
        return False
    offset, span, payload = item["offset"], item["span"], item["payload"]
    if (
        type(offset) is not int
        or offset < 0
        or type(span) is not int
        or span < 0
        or not isinstance(payload, dict)
    ):
        return False
    validated = _validate_widget(payload)
    return (
        validated is not None
        and validated["payload"].get("type") == "image_grid"
        and validated["payload"] == payload
    )


def _filter_typed_widgets(
    widgets: Any,
    *,
    capable: bool,
    widget_type: str,
    valid_placement: Callable[[Any], bool],
) -> tuple[Any, bool]:
    if not isinstance(widgets, list):
        return widgets, False
    filtered: list[Any] = []
    changed = False
    for item in widgets:
        payload = item.get("payload") if isinstance(item, dict) else None
        if not isinstance(payload, dict) or payload.get("type") != widget_type:
            filtered.append(item)
        elif capable and valid_placement(item):
            filtered.append(item)
        else:
            # Old viewers get no optional placement. A capable viewer also
            # fails closed on a malformed one without losing valid siblings.
            changed = True
    return (filtered if changed else widgets), changed


def _filter_typed_envelope(
    envelope: Any,
    *,
    capable: bool,
    widget_type: str,
    valid_placement: Callable[[Any], bool],
) -> tuple[Any, bool]:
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
        widgets, widgets_changed = _filter_typed_widgets(
            row["widgets"],
            capable=capable,
            widget_type=widget_type,
            valid_placement=valid_placement,
        )
        if not widgets_changed:
            if not isinstance(widgets, list):
                # A malformed supplied widget collection cannot be allowed to
                # smuggle an optional card past the viewer negotiation.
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


def _filter_provider_widgets(widgets: Any, *, capable: bool) -> tuple[Any, bool]:
    return _filter_typed_widgets(
        widgets,
        capable=capable,
        widget_type="provider-login",
        valid_placement=_valid_provider_placement,
    )


def _filter_provider_envelope(envelope: Any, *, capable: bool) -> tuple[Any, bool]:
    return _filter_typed_envelope(
        envelope,
        capable=capable,
        widget_type="provider-login",
        valid_placement=_valid_provider_placement,
    )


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


def _filter_typed_carrier(
    value: Any,
    *,
    capable: bool,
    payload_filter: Callable[..., dict[str, Any]],
) -> Any:
    if not isinstance(value, dict):
        return value
    clean = payload_filter(value, capable=capable) if "inline_ui" in value else value
    for key in _CARRIER_DICT_KEYS:
        if key not in clean or not isinstance(clean[key], dict):
            continue
        child = clean[key]
        filtered = _filter_typed_carrier(child, capable=capable, payload_filter=payload_filter)
        if filtered is not child:
            clean = {**clean, key: filtered}
    events = clean.get("live_events")
    if isinstance(events, list):
        filtered_events = [
            (
                _filter_typed_carrier(event, capable=capable, payload_filter=payload_filter)
                if isinstance(event, dict)
                else event
            )
            for event in events
        ]
        if any(new is not old for new, old in zip(filtered_events, events, strict=True)):
            clean = {**clean, "live_events": filtered_events}
    return clean


def filter_provider_carrier(value: Any, *, capable: bool = False) -> Any:
    """Recursively filter provider placements in every known wire carrier."""
    return _filter_typed_carrier(value, capable=capable, payload_filter=filter_provider_login)


class RecoveredGridRow(dict[str, Any]):
    """Retain the original row only in memory, until last-mile negotiation."""

    def __init__(self, overlay: dict[str, Any], literal: dict[str, Any]) -> None:
        super().__init__(overlay)
        self.literal = literal


def _restore_literal_grids(payload: dict[str, Any]) -> dict[str, Any]:
    # Unlike an advertised grid, a recovered grid was *code* for a viewer
    # without grid support. A downgrade must not enable Markdown file loads.
    overlay = payload.get("inline_ui")
    if not isinstance(overlay, dict) or not isinstance(rows := overlay.get("messages"), dict):
        return payload
    originals = {mid: row.literal for mid, row in rows.items() if isinstance(row, RecoveredGridRow)}
    if not originals:
        return payload
    key = "entries" if "entries" in payload else "messages"
    if "message" in payload:
        key = "message"
        body = originals.get(payload[key]["id"], payload[key])
    else:
        body = [originals.get(row.get("id"), row) for row in payload[key]]
    remaining = {mid: row for mid, row in rows.items() if mid not in originals}
    return {**payload, key: body, "inline_ui": {**overlay, "messages": remaining}}


def filter_image_grid(payload: dict[str, Any], *, capable: bool = False) -> dict[str, Any]:
    """Filter only image_grid placements in one event/history payload, copy-on-write."""
    if "inline_ui" not in payload:
        return payload
    if not capable:
        payload = _restore_literal_grids(payload)
    envelope, changed = _filter_typed_envelope(
        payload["inline_ui"],
        capable=capable,
        widget_type="image_grid",
        valid_placement=_valid_image_grid_placement,
    )
    if not changed:
        return payload
    if envelope is None:
        return {key: value for key, value in payload.items() if key != "inline_ui"}
    return {**payload, "inline_ui": envelope}


def filter_live_image_grid(state: dict[str, Any], *, capable: bool = False) -> dict[str, Any]:
    """Filter image_grid placements from live state carriers, copy-on-write.

    Recurses known carrier keys (``snapshot``, ``changes``, ``data``, ``payload``,
    ``history``) and ``live_events`` so nested ``event["data"]["inline_ui"]``
    envelopes never bypass a shallow top-level-only filter.
    """
    return _filter_typed_carrier(state, capable=capable, payload_filter=filter_image_grid)


def filter_sync_image_grid(payload: dict[str, Any], *, capable: bool = False) -> dict[str, Any]:
    """Cover direct-attach snapshot seeds and their display-history page."""
    return _filter_typed_carrier(payload, capable=capable, payload_filter=filter_image_grid)


def filter_desktop_image_grid(frame: dict[str, Any], *, capable: bool = False) -> dict[str, Any]:
    """Filter Desktop frame carriers of image_grid placements, copy-on-write.

    Filtering never touches ``text`` or any sibling placement's ``offset``: F
    fallback Markdown stays in ``text`` for every viewer. Delegates to the
    recursive typed-carrier walker so ``live_events[].data``/``payload``,
    ``frontend.replace``/``snapshot``/``frontend.update`` history pages, and
    ``type == "event"`` payloads are filtered identically without leaking.
    """
    return _filter_typed_carrier(frame, capable=capable, payload_filter=filter_image_grid)


def filter_image_grid_carrier(value: Any, *, capable: bool = False) -> Any:
    """Recursively filter image_grid placements in every known wire carrier."""
    return _filter_typed_carrier(value, capable=capable, payload_filter=filter_image_grid)


def partition_provider_carrier(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return an independent base-fit payload and its preserved optional source."""
    stripped = filter_provider_carrier(payload, capable=False)
    if stripped is payload:
        return payload, payload
    # Base fitting often mutates its input. Deep-copy the already-stripped base
    # once so fitting cannot mutate ``payload`` (kept read-only as ``original``),
    # avoiding a double deep-copy and a second filter traversal.
    return clone_json(stripped), payload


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


def strip_null_inline_ui_rows(envelope: Any) -> dict[str, Any] | None:
    """Drop null retraction rows from a durable history envelope, or drop it if empty."""
    if not isinstance(envelope, dict) or not isinstance(envelope.get("messages"), dict):
        return None
    messages = {
        message_id: row for message_id, row in envelope["messages"].items() if row is not None
    }
    if not messages:
        return None
    if len(messages) == len(envelope["messages"]):
        return envelope
    return {**envelope, "messages": messages}


def strip_durable_inline_ui_nulls(payload: dict[str, Any]) -> dict[str, Any]:
    """Remove synthetic null tombstones from a durable history carrier."""
    if "inline_ui" not in payload:
        return payload
    cleaned = strip_null_inline_ui_rows(payload["inline_ui"])
    if cleaned is payload["inline_ui"]:
        return payload
    if cleaned is None:
        return {key: value for key, value in payload.items() if key != "inline_ui"}
    return {**payload, "inline_ui": cleaned}


def _restore_messages(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if "inline_ui" not in payload or payload["inline_ui"] is None:
        return {"version": 1, "messages": {}}, {}
    envelope = payload["inline_ui"]
    if not isinstance(envelope, dict) or not isinstance(envelope.get("messages"), dict):
        return None
    return envelope, envelope["messages"]


def restore_provider_carrier(
    base: dict[str, Any],
    original: dict[str, Any],
    *,
    capable: bool,
    fits: Callable[[Any], bool],
) -> dict[str, Any]:
    """Add optional placements only when base content and the complete fit stay fixed."""
    return _restore_typed_carrier(
        base,
        original,
        widget_type="provider-login",
        capable=capable,
        valid_placement=_valid_provider_placement,
        filter_carrier=filter_provider_carrier,
        fits=fits,
    )


def _restore_typed_carrier(
    base: dict[str, Any],
    original: dict[str, Any],
    *,
    widget_type: str,
    capable: bool,
    valid_placement: Callable[[Any], TypeGuard[InlineWidgetPlacement]],
    filter_carrier: Callable[..., Any],
    fits: Callable[[Any], bool],
) -> dict[str, Any]:
    if not capable:
        return base
    original_base = filter_carrier(original, capable=False)
    # One attempt per POSITION (carrier path, row, placement index), never per
    # object: ``copy.deepcopy`` and cached rows preserve aliasing, so two rows or
    # carriers that share one widget dict would otherwise count as a single
    # attempt and a capable viewer would lose every card after the first.
    attempted: set[tuple[tuple[str | int, ...], str, int]] = set()
    # Collect all eligible placements in a single O(N) pass, then test the full
    # candidate set once and fall back to binary search over prefixes only when
    # tight budgets bind — avoiding O(cards * frame_size) re-serialization DoS.
    candidates: list[tuple[tuple[str | int, ...], str, dict[str, Any], InlineWidgetPlacement]] = []
    missing = object()

    def collect_payload(
        clean_payload: dict[str, Any],
        original_payload: dict[str, Any],
        path: tuple[str | int, ...],
    ) -> None:
        clean_parts = _restore_messages(clean_payload)
        if clean_parts is None:
            return
        _clean_envelope, clean_messages = clean_parts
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
            return
        if not isinstance(original_base_messages, dict):
            original_base_messages = {}
        for message_id, original_row in original_messages.items():
            if (
                not isinstance(message_id, str)
                or not isinstance(original_row, dict)
                or not isinstance(original_row.get("widgets"), list)
            ):
                continue
            original_base_row = original_base_messages.get(message_id)
            current = clean_messages.get(message_id, missing)
            if current is missing or current is None:
                # Provider-only rows may be restored into an absent, None, or
                # retracted slot. Mixed rows omitted or retracted by base
                # fitting are never resurrected.
                if original_base_row is not None:
                    continue
                existing_widgets: list[Any] = []
            elif isinstance(current, dict):
                raw_widgets = current.get("widgets")
                if not isinstance(raw_widgets, list):
                    continue
                existing_widgets = raw_widgets
            else:
                continue
            seen_widgets = {
                json.dumps(item, sort_keys=True, separators=(",", ":")) for item in existing_widgets
            }
            for index, widget in enumerate(original_row["widgets"]):
                payload = widget.get("payload") if isinstance(widget, dict) else None
                if not isinstance(payload, dict) or payload.get("type") != widget_type:
                    continue
                marker = (path, message_id, index)
                if marker in attempted:
                    continue
                attempted.add(marker)
                if not valid_placement(widget):
                    continue
                widget_key = json.dumps(widget, sort_keys=True, separators=(",", ":"))
                if widget_key in seen_widgets:
                    continue
                seen_widgets.add(widget_key)
                candidates.append((path, message_id, original_row, widget))

    def visit(clean: Any, original_node: Any, path: tuple[str | int, ...]) -> None:
        if not isinstance(clean, dict) or not isinstance(original_node, dict):
            return
        if "inline_ui" in original_node and (
            "inline_ui" not in clean
            or clean["inline_ui"] is None
            or isinstance(clean["inline_ui"], dict)
        ):
            collect_payload(clean, original_node, path)
        for key in _CARRIER_DICT_KEYS:
            child = clean.get(key)
            original_child = original_node.get(key)
            if not isinstance(child, dict) or not isinstance(original_child, dict):
                continue
            visit(child, original_child, (*path, key))
        events = clean.get("live_events")
        original_events = original_node.get("live_events")
        if (
            isinstance(events, list)
            and isinstance(original_events, list)
            and len(events) == len(original_events)
        ):
            for index, (event, original_event) in enumerate(
                zip(events, original_events, strict=True)
            ):
                if not isinstance(event, dict) or not isinstance(original_event, dict):
                    continue
                visit(event, original_event, (*path, "live_events", index))

    visit(base, original, ())
    if not candidates:
        return base

    def apply_prefix(count: int) -> tuple[dict[str, Any], dict[str, Any]]:
        grouped: dict[
            tuple[str | int, ...], dict[str, tuple[dict[str, Any], list[InlineWidgetPlacement]]]
        ] = {}
        for path, message_id, original_row, widget in candidates[:count]:
            by_msg = grouped.setdefault(path, {})
            entry = by_msg.get(message_id)
            if entry is None:
                by_msg[message_id] = (original_row, [widget])
            else:
                entry[1].append(widget)
        cand_root = base
        exp_root = base
        for path, by_msg in grouped.items():
            clean_payload = _node_at_path(cand_root, path)
            expected_payload = _node_at_path(exp_root, path)
            if not isinstance(clean_payload, dict) or not isinstance(expected_payload, dict):
                continue
            clean_parts = _restore_messages(clean_payload)
            expected_parts = _restore_messages(expected_payload)
            if clean_parts is None or expected_parts is None:
                continue
            clean_envelope, clean_messages = clean_parts
            expected_envelope, expected_messages = expected_parts
            next_messages = dict(clean_messages)
            next_expected_messages = dict(expected_messages)
            expected_changed = False
            for message_id, (original_row, added_widgets) in by_msg.items():
                if message_id not in next_expected_messages:
                    next_expected_messages[message_id] = None
                    expected_changed = True
                current = next_messages.get(message_id, missing)
                if isinstance(current, dict) and isinstance(current.get("widgets"), list):
                    row_template = current
                    base_widgets = current["widgets"]
                else:
                    row_template = original_row
                    base_widgets = []
                combined_widgets = sorted([*base_widgets, *added_widgets], key=_placement_order)
                next_messages[message_id] = {**row_template, "widgets": combined_widgets}
            next_payload = {
                **clean_payload,
                "inline_ui": {**clean_envelope, "messages": next_messages},
            }
            cand_root = _replace_path(cand_root, path, next_payload)
            if expected_changed:
                next_expected_payload = {
                    **expected_payload,
                    "inline_ui": {**expected_envelope, "messages": next_expected_messages},
                }
                exp_root = _replace_path(exp_root, path, next_expected_payload)
        return cand_root, exp_root

    # Fast path: the full candidate set fits in the overwhelming majority of
    # real frames, paying only one fit check and one base-invariant check.
    total = len(candidates)
    full_cand, full_exp = apply_prefix(total)
    if fits(full_cand) and filter_carrier(full_cand, capable=False) == full_exp:
        return full_cand

    # Tight-budget path: binary search the longest fitting prefix in O(log K)
    # calls to ``fits``, then verify the base-preservation invariant once.
    lo = 1
    hi = total - 1
    best_result: tuple[dict[str, Any], dict[str, Any]] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        cand, exp = apply_prefix(mid)
        if fits(cand):
            best_result = (cand, exp)
            lo = mid + 1
        else:
            hi = mid - 1
    if best_result is not None:
        best_cand, best_exp = best_result
        if filter_carrier(best_cand, capable=False) == best_exp:
            return best_cand
    return base


def restore_image_grid_carrier(
    base: dict[str, Any],
    original: dict[str, Any],
    *,
    capable: bool,
    fits: Callable[[Any], bool],
) -> dict[str, Any]:
    """Add image_grid placements only when base/provider content and fit stay fixed."""
    return _restore_typed_carrier(
        base,
        original,
        widget_type="image_grid",
        capable=capable,
        valid_placement=_valid_image_grid_placement,
        filter_carrier=filter_image_grid_carrier,
        fits=fits,
    )


def partition_image_grid_carrier(
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return an independent base-fit payload and its preserved image_grid source."""
    stripped = filter_image_grid_carrier(payload, capable=False)
    if stripped is payload:
        return payload, payload
    return clone_json(stripped), payload


def fit_image_grid_carrier(
    payload: dict[str, Any],
    *,
    capable: bool,
    fit_base: Callable[[dict[str, Any]], dict[str, Any]],
    fits: Callable[[Any], bool],
) -> dict[str, Any]:
    """Fit base content first, then spend only the remaining room on image_grid."""
    base, original = partition_image_grid_carrier(payload)
    fitted = fit_base(base)
    return restore_image_grid_carrier(fitted, original, capable=capable, fits=fits)


def partition_optional_carrier(
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Partition out BOTH provider-login and image_grid so neither spends base budget."""
    stripped = filter_image_grid_carrier(
        filter_provider_carrier(payload, capable=False), capable=False
    )
    if stripped is payload:
        return payload, payload
    return clone_json(stripped), payload


def restore_optional_carrier(
    base: dict[str, Any],
    original: dict[str, Any],
    *,
    provider_login: bool = False,
    image_grid: bool = False,
    fits: Callable[[Any], bool],
) -> dict[str, Any]:
    """Restore opted-in optional placements after base fit, provider-login first.

    Each stage verifies both its byte ``fits`` budget and its base-preservation
    invariant (stripping that optional type from the result reproduces the
    pre-restoration input byte-for-byte). Provider cards win ties for tight
    remaining budget; grids then spend only what provider restoration left.
    """
    out = base
    if provider_login:
        # Strip image_grid from provider restoration input so grid-only rows
        # look like absent rows to provider restoration, not base rows to skip.
        orig_prov = filter_image_grid_carrier(original, capable=False)
        out = restore_provider_carrier(out, orig_prov, capable=True, fits=fits)
    if image_grid:
        out = restore_image_grid_carrier(out, original, capable=True, fits=fits)
    return out


def fit_optional_carrier(
    payload: dict[str, Any],
    *,
    provider_login: bool = False,
    image_grid: bool = False,
    fit_base: Callable[[dict[str, Any]], dict[str, Any]],
    fits: Callable[[Any], bool],
) -> dict[str, Any]:
    """Fit base content first, then admit opted-in provider and image_grid placements."""
    base, original = partition_optional_carrier(payload)
    fitted = fit_base(base)
    return restore_optional_carrier(
        fitted,
        original,
        provider_login=provider_login,
        image_grid=image_grid,
        fits=fits,
    )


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
