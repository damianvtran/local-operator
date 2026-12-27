"""Egress sidecars, per-viewer image_grid filters, and control-socket negotiation."""

from __future__ import annotations

import asyncio
import copy
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, AsyncIterator, Callable

import pytest

from local_operator.session.inline_ui_text import (
    INLINE_UI_IMAGE_GRID_V1,
    INLINE_UI_V1,
    project_inline_ui,
)
from local_operator.session.runtime.inline_ui_egress import (
    attach_journal_inline_ui,
    filter_desktop_image_grid,
    filter_image_grid,
    filter_image_grid_carrier,
    filter_live_image_grid,
    filter_sync_image_grid,
    journal_inline_ui,
)
from local_operator.session.runtime.server import RuntimeServer
from tests.unit.session.runtime.test_server import FakeHandle

_GRID_PAYLOAD = {
    "type": "image_grid",
    "title": "Pair",
    "columns": 2,
    "images": [{"src": "/tmp/b.png", "label": "B"}, {"src": "/tmp/a.png", "label": "A"}],
}
_BAR_PAYLOAD = {"type": "bar", "title": "Counts", "data": [["A", 1]]}
_GRID_PLACEMENT = {"offset": 0, "payload": copy.deepcopy(_GRID_PAYLOAD), "span": 48}
_BAR_PLACEMENT = {"offset": 60, "payload": copy.deepcopy(_BAR_PAYLOAD)}


def _envelope(
    widgets: list[dict[str, Any]] | None = None, text: str = "**Pair**\n\n![B](</tmp/b.png>)\n\n"
) -> dict[str, Any]:
    return {
        "version": 1,
        "messages": {
            "grid-only": {
                "version": 1,
                "text": text,
                "widgets": (
                    [copy.deepcopy(_GRID_PLACEMENT)] if widgets is None else copy.deepcopy(widgets)
                ),
            },
            "mixed": {
                "version": 1,
                "text": text,
                "widgets": [copy.deepcopy(_GRID_PLACEMENT), copy.deepcopy(_BAR_PLACEMENT)],
            },
        },
    }


def test_filter_image_grid_strips_only_grid_and_preserves_text_and_siblings() -> None:
    payload = {"type": "message_update", "inline_ui": _envelope(), "other": 1}
    snapshot = copy.deepcopy(payload)
    out = filter_image_grid(payload, capable=False)
    assert payload == snapshot  # copy-on-write: never mutates caller
    rows = out["inline_ui"]["messages"]
    # Grid-only row becomes None, matching provider-login filtering.
    assert rows["grid-only"] is None
    assert rows["mixed"]["widgets"] == [_BAR_PLACEMENT]
    # Basis text (which contains F) and bar offset are untouched.
    assert rows["mixed"]["text"] == payload["inline_ui"]["messages"]["mixed"]["text"]
    assert rows["mixed"]["widgets"][0]["offset"] == 60

    # Capable viewer keeps valid grid placements (with span) unchanged.
    assert filter_image_grid(payload, capable=True) is payload


def test_filter_image_grid_fails_closed_on_malformed_even_for_capable() -> None:
    bad_no_span = {"offset": 4, "payload": _GRID_PAYLOAD}  # missing span
    bad_extra = {
        "offset": 4,
        "span": 10,
        "payload": {**_GRID_PAYLOAD, "images": [{"src": "/a.png", "caption": "bad"}]},
    }
    bad_span_type = {"offset": 4, "span": True, "payload": _GRID_PAYLOAD}
    env = _envelope()
    env["messages"]["bad1"] = {"version": 1, "text": "t", "widgets": [bad_no_span, _BAR_PLACEMENT]}
    env["messages"]["bad2"] = {"version": 1, "text": "t", "widgets": [bad_extra]}
    env["messages"]["bad3"] = {"version": 1, "text": "t", "widgets": [bad_span_type]}
    out = filter_image_grid({"inline_ui": env}, capable=True)
    rows = out["inline_ui"]["messages"]
    assert rows["bad1"]["widgets"] == [_BAR_PLACEMENT]
    assert rows["bad2"] is None
    assert rows["bad3"] is None

    # Broken envelope drops sidecar without touching unrelated keys.
    assert filter_image_grid({"inline_ui": {"messages": []}, "keep": True}) == {"keep": True}


def test_filter_desktop_and_carrier_variants() -> None:
    ev = {"type": "message_update", "delta": "d", "inline_ui": _envelope()}
    # 1. Desktop event frame -> payload is one message_update carrier.
    frame_event = {"type": "event", "payload": copy.deepcopy(ev)}
    f1 = filter_desktop_image_grid(frame_event, capable=False)
    assert f1["payload"]["inline_ui"]["messages"]["grid-only"] is None
    assert f1["payload"]["inline_ui"]["messages"]["mixed"]["widgets"] == [_BAR_PLACEMENT]
    assert filter_desktop_image_grid(frame_event, capable=True) is frame_event

    # 2. History / display_history top-level keys on payload.
    hist = {"entries": [], "inline_ui": _envelope()}
    frame_hist = {"type": "history", "payload": {"history": hist, "display_history": hist}}
    fh = filter_desktop_image_grid(frame_hist, capable=False)
    assert fh["payload"]["display_history"]["inline_ui"]["messages"]["grid-only"] is None
    assert fh["payload"]["display_history"]["inline_ui"]["messages"]["mixed"]["widgets"] == [
        _BAR_PLACEMENT
    ]
    assert fh["payload"]["history"]["inline_ui"]["messages"]["grid-only"] is None

    # 3. frontend.update changes + frontend.snapshot live_events + payload.history.
    frame_multi = {
        "type": "frontend.update",
        "payload": {
            "changes": {"live_events": [copy.deepcopy(ev)]},
            "frontend": {"snapshot": {"live_events": [copy.deepcopy(ev)]}},
            "history": {"inline_ui": _envelope()},
        },
    }
    fm = filter_desktop_image_grid(frame_multi, capable=False)
    assert fm["payload"]["changes"]["live_events"][0]["inline_ui"]["messages"]["grid-only"] is None
    assert (
        fm["payload"]["frontend"]["snapshot"]["live_events"][0]["inline_ui"]["messages"][
            "grid-only"
        ]
        is None
    )
    assert fm["payload"]["history"]["inline_ui"]["messages"]["grid-only"] is None
    assert fm["payload"]["history"]["inline_ui"]["messages"]["mixed"]["widgets"] == [_BAR_PLACEMENT]

    # 4. Direct live / sync helper shapes.
    live_out = filter_live_image_grid({"live_events": [ev]}, capable=False)
    assert live_out["live_events"][0]["inline_ui"]["messages"]["grid-only"] is None
    sy = filter_sync_image_grid(
        {"snapshot": {"live_events": [ev]}, "display_history": hist}, capable=False
    )
    assert sy["snapshot"]["live_events"][0]["inline_ui"]["messages"]["grid-only"] is None
    assert sy["display_history"]["inline_ui"]["messages"]["grid-only"] is None

    # 5. Recursive carrier filter catches inline_ui in known nested carriers
    # (`data` is a dict carrier key; `live_events` is the list carrier key).
    fc = filter_image_grid_carrier({"data": frame_event}, capable=False)
    assert fc["data"]["payload"]["inline_ui"]["messages"]["grid-only"] is None
    fc2 = filter_image_grid_carrier({"live_events": [frame_event]}, capable=False)
    assert fc2["live_events"][0]["payload"]["inline_ui"]["messages"]["grid-only"] is None


def test_nested_live_event_data_and_history_carriers_filter_cleanly() -> None:
    """live_events[i].data.inline_ui and payload.history.inline_ui never leak grids."""
    grid_pl = {"offset": 2, "payload": copy.deepcopy(_GRID_PAYLOAD), "span": 20}
    bar_pl = {"offset": 40, "payload": copy.deepcopy(_BAR_PAYLOAD)}
    row_text = "Intro F fallback text End"

    def sidecar() -> dict[str, Any]:
        return {
            "version": 1,
            "messages": {
                "mixed": {
                    "version": 1,
                    "text": row_text,
                    "widgets": [copy.deepcopy(grid_pl), copy.deepcopy(bar_pl)],
                },
                "grid-only": {"version": 1, "text": row_text, "widgets": [copy.deepcopy(grid_pl)]},
            },
        }

    original = {
        "type": "frontend.replace",
        "payload": {
            "frontend": {
                "snapshot": {
                    "live_events": [
                        {"type": "message_update", "data": {"inline_ui": sidecar()}},
                        {"type": "message_update", "payload": {"inline_ui": sidecar()}},
                    ]
                }
            },
            "history": {"entries": [], "inline_ui": sidecar()},
        },
    }
    upd = {
        "type": "frontend.update",
        "payload": {
            "changes": {
                "live_events": [{"type": "message_update", "data": {"inline_ui": sidecar()}}]
            }
        },
    }
    snapshot_copy = copy.deepcopy(original)
    plain = filter_desktop_image_grid(original, capable=False)
    assert original == snapshot_copy

    def find_inline_ui(node: Any) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        if isinstance(node, dict):
            if "inline_ui" in node and isinstance(node["inline_ui"], dict):
                found.append(node["inline_ui"])
            for v in node.values():
                found.extend(find_inline_ui(v))
        elif isinstance(node, list):
            for v in node:
                found.extend(find_inline_ui(v))
        return found

    before_envelopes = find_inline_ui(original)
    envelopes = find_inline_ui(plain)
    assert len(before_envelopes) == len(envelopes) >= 3
    for env in envelopes:
        assert env["messages"]["grid-only"] is None
        assert env["messages"]["mixed"]["widgets"] == [bar_pl]
        assert env["messages"]["mixed"]["text"] == row_text

    assert filter_desktop_image_grid(original, capable=True) is original

    upd_plain = filter_desktop_image_grid(upd, capable=False)
    upd_envs = find_inline_ui(upd_plain)
    assert upd_envs and all(
        env["messages"]["grid-only"] is None and env["messages"]["mixed"]["widgets"] == [bar_pl]
        for env in upd_envs
    )
    assert filter_desktop_image_grid(upd, capable=True) is upd


def test_journal_projection_threads_image_grid_and_keeps_basis_text() -> None:
    grid = _src_grid()
    source = f"Before\n\n```lop-ui\n{json.dumps(grid)}\n```\n\nAfter"
    entry = SimpleNamespace(
        id="m1",
        inline_ui_source_version=1,
        inline_ui_source_blocks=[("text", source)],
    )
    plain = journal_inline_ui([entry], {"m1"}, image_grid=False)
    assert plain is None or all(
        w["payload"]["type"] != "image_grid"
        for w in plain["messages"].get("m1", {}).get("widgets", [])
    )
    capable = journal_inline_ui([entry], {"m1"}, image_grid=True)
    assert capable is not None
    row = capable["messages"]["m1"]
    kinds = [w["payload"]["type"] for w in row["widgets"]]
    assert kinds == ["image_grid"]
    place = row["widgets"][0]
    assert "span" in place and type(place["span"]) is int
    # Basis text is identical to non-capable projection's basis and holds F once.
    basis_no_grid = project_inline_ui(
        source, streaming=False, source_version=1, capabilities=frozenset()
    )["text"]
    assert row["text"] == basis_no_grid
    assert row["text"].count("![") == 2  # two images in F

    answer = attach_journal_inline_ui({"entries": [{"id": "m1"}]}, [entry], image_grid=True)
    assert answer["inline_ui"]["messages"]["m1"]["widgets"][0]["payload"]["type"] == "image_grid"


def _src_grid() -> dict[str, Any]:
    return copy.deepcopy(_GRID_PAYLOAD)


class _InlineHandle(FakeHandle):
    def __init__(self) -> None:
        super().__init__()
        self.raw_event: Callable[[dict[str, Any]], None] | None = None
        self.sidecars_requested = False

    def subscribe_events(
        self, on_event: Callable[[dict[str, Any]], None], *, inline_ui_sidecars: bool = False
    ) -> Callable[[], None]:
        self.raw_event = on_event
        self.sidecars_requested = inline_ui_sidecars
        return lambda: None


async def _send(writer: asyncio.StreamWriter, frame: dict[str, Any]) -> None:
    writer.write(json.dumps(frame).encode() + b"\n")
    await writer.drain()


async def _read(reader: asyncio.StreamReader, op: str) -> dict[str, Any]:
    async with asyncio.timeout(10):
        while line := await reader.readline():
            frame = json.loads(line)
            assert frame.get("op") != "error", frame
            if frame.get("op") == op:
                return frame
    raise AssertionError(f"socket closed before {op}")


@asynccontextmanager
async def _attach(
    server: RuntimeServer, **hello: Any
) -> AsyncIterator[tuple[asyncio.StreamReader, asyncio.StreamWriter]]:
    record = server._record
    reader, writer = await asyncio.open_connection("127.0.0.1", record.control_port)
    try:
        await _send(
            writer,
            {
                "key": record.control_key,
                "client": "attach",
                "events": True,
                "frontend_state": True,
                **hello,
            },
        )
        yield reader, writer
    finally:
        writer.close()
        await writer.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hello", "owner_base", "owner_grid", "expected_base", "expected_grid"),
    [
        ({"inline_ui": True, "inline_ui_image_grid": True}, True, True, True, True),
        ({"inline_ui": True, "inline_ui_image_grid": True}, True, False, True, False),
        ({"inline_ui": True, "inline_ui_image_grid": True}, False, True, False, False),
        ({"inline_ui": True, "inline_ui_image_grid": 1}, True, True, True, False),
        ({"inline_ui_image_grid": True}, True, True, False, False),
        ({"inline_ui": True}, True, True, True, False),
    ],
)
async def test_image_grid_socket_hello_negotiation_strict(
    hello: dict[str, Any],
    owner_base: bool,
    owner_grid: bool,
    expected_base: bool,
    expected_grid: bool,
) -> None:
    server = RuntimeServer(_InlineHandle(), kind="daemon")
    await server.start_in_process()
    try:
        capabilities = set(server.record.capabilities)
        assert {INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1} <= capabilities
        if not owner_base:
            capabilities.discard(INLINE_UI_V1)
        if owner_grid:
            capabilities.add(INLINE_UI_IMAGE_GRID_V1)
        else:
            capabilities.discard(INLINE_UI_IMAGE_GRID_V1)
        server.record.capabilities = [*capabilities]
        async with _attach(server, events=False, frontend_state=False, **hello) as (
            reader,
            _writer,
        ):
            await _read(reader, "projection")
            conn = next(iter(server._clients.values()))
            assert conn.inline_ui is expected_base
            assert conn.inline_ui_image_grid is expected_grid
    finally:
        server.close()
