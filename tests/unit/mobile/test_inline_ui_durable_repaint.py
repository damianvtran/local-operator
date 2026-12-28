"""Durable (ended) session repaints keep the capability-filtered inline_ui sidecar.

Regression: the session-events SSE seed enriched durable sessions with
``durable_inline_ui``, but later repaint frames queued on
``table.session_subscribers`` (stopped-screen repaints, attention/pin/temporary
captures) carried no ``inline_ui``. In delta mode ``build_projection_delta``
then saw the key dropped and emitted ``remove_meta: ["inline_ui"]``, so the
phone deleted the rendered widget and fell back to literal Markdown.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import Message
from local_operator.mobile.daemon import MobileDaemon, _projection_frame, build_app
from local_operator.session.retention import DESKTOP_MARKER_NAME
from local_operator.session.transcript import Transcript
from tests.unit.mobile.test_inline_ui_relay import _sse_view

GRID = {
    "type": "image_grid",
    "title": "Before & after",
    "columns": 2,
    "images": [
        {"src": "/tmp/before.png", "label": "Before"},
        {"src": "/tmp/after.png", "label": "After"},
    ],
}
BAR = {"type": "bar", "title": "Counts", "data": [["A", 1]]}
SOURCE = (
    "Lead prose.\n\n```lop-ui\n"
    + json.dumps(GRID)
    + "\n```\n\nBetween.\n\n```lop-ui\n"
    + json.dumps(BAR)
    + "\n```\n\nTail prose."
)


async def _next_event(view: asyncio.Queue[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    frame = await asyncio.wait_for(view.get(), timeout=5)
    assert frame["type"] == "http.response.body"
    body = frame["body"].decode()
    assert body.startswith("event: ") and body.endswith("\n\n"), body[:120]
    head, rest = body.split("\n", 1)
    assert rest.startswith("data: ") and rest.endswith("\n\n"), rest[:120]
    return head[len("event: ") :], json.loads(rest[len("data: ") : -2])


async def _write_durable(cfg: Path, session_id: str) -> None:
    directory = cfg / "sessions" / session_id
    work = cfg.parent / "work"
    work.mkdir(exist_ok=True)
    journal = Transcript(directory)
    msg = Message.assistant(SOURCE, id="ans-grid")
    msg._inline_ui_source_version = 1
    await journal.append_messages([Message.user("Show"), msg])
    journal.flush()
    (directory / DESKTOP_MARKER_NAME).write_text(json.dumps({"cwd": str(work)}), encoding="utf-8")


def _widget_types(payload: dict[str, Any]) -> list[str]:
    return [
        widget["payload"]["type"]
        for widget in payload["inline_ui"]["messages"]["ans-grid"]["widgets"]
    ]


@pytest.mark.asyncio
async def test_durable_repaints_keep_filtered_inline_ui_for_every_subscriber(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "config"
    cfg.mkdir()
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    session_id = "inline-durable-repaint"
    await _write_durable(cfg, session_id)
    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    app = build_app(daemon)

    async with (
        asyncio.timeout(20),
        _sse_view(app, session_id) as legacy,
        _sse_view(app, session_id, b"inline_ui=1&delta=1") as v1_delta,
        _sse_view(app, session_id, b"inline_ui=1&inline_ui_image_grid=1&delta=1") as grid_delta,
        _sse_view(app, session_id, b"inline_ui=1&inline_ui_image_grid=1") as grid_full,
    ):
        seeds: dict[str, dict[str, Any]] = {}
        for name, view in (
            ("legacy", legacy),
            ("v1_delta", v1_delta),
            ("grid_delta", grid_delta),
            ("grid_full", grid_full),
        ):
            event, payload = await _next_event(view)
            assert event == "projection", (name, event)
            seeds[name] = payload

        assert "inline_ui" not in seeds["legacy"]
        assert "image_grid" not in json.dumps(seeds["legacy"])
        assert _widget_types(seeds["v1_delta"]) == ["bar"]
        assert "image_grid" not in json.dumps(seeds["v1_delta"])
        for name in ("grid_delta", "grid_full"):
            assert _widget_types(seeds[name]) == ["image_grid", "bar"]
            grid_widget = seeds[name]["inline_ui"]["messages"]["ans-grid"]["widgets"][0]
            assert grid_widget["span"] > 0

        async def assert_repaint_kept_overlay(label: str) -> dict[str, tuple[str, dict[str, Any]]]:
            events: dict[str, tuple[str, dict[str, Any]]] = {}
            # Legacy subscriber: full frames, never any inline_ui sidecar.
            event, payload = await _next_event(legacy)
            events["legacy"] = (event, payload)
            assert event == "projection", (label, event)
            assert "inline_ui" not in payload, label
            assert "image_grid" not in json.dumps(payload), label

            # inline_ui=1 without image_grid: keeps its base overlay, never the grid.
            event, payload = await _next_event(v1_delta)
            events["v1_delta"] = (event, payload)
            assert event in ("projection", "projection_delta"), (label, event)
            assert "image_grid" not in json.dumps(payload), (label, event)
            if event == "projection":
                assert _widget_types(payload) == ["bar"], label
            else:
                assert "inline_ui" not in (payload.get("remove_meta") or []), label
                assert "inline_ui" not in (payload.get("meta") or {}), label

            # Grid-capable delta subscriber: no remove_meta/meta retraction.
            event, payload = await _next_event(grid_delta)
            events["grid_delta"] = (event, payload)
            assert event in ("projection", "projection_delta"), (label, event)
            if event == "projection":
                assert _widget_types(payload) == ["image_grid", "bar"], label
            else:
                assert "inline_ui" not in (payload.get("remove_meta") or []), (
                    label,
                    payload.get("remove_meta"),
                )
                assert "inline_ui" not in (payload.get("meta") or {}), label

            # Full-frame grid subscriber: the frame carries the full overlay.
            event, payload = await _next_event(grid_full)
            events["grid_full"] = (event, payload)
            assert event == "projection", (label, event)
            assert _widget_types(payload) == ["image_grid", "bar"], label
            assert payload["inline_ui"]["messages"]["ans-grid"]["widgets"][0]["span"] > 0
            # `F` fallback Markdown stays in the row text for every viewer.
            assert "![Before](/tmp/before.png)" in payload["transcript"][-1]["text"]
            return events

        # Producer 1: the stopped-screen repaint path (cold ask dismiss / visibility).
        await daemon._repaint_stopped_screen(session_id)
        await assert_repaint_kept_overlay("stopped-screen")

        # Producer 2: an attention change repaint, as the scan's revision loop
        # queues to every subscriber of a stopped session.
        projection = await daemon._capture_durable_projection(session_id)
        assert projection is not None
        projection.attention = {**projection.attention, "unseen": True, "human_unread": True}
        frame = _projection_frame(projection)
        subscribers = daemon.table.session_subscribers.get(session_id, set())
        assert subscribers
        for queue in subscribers:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(frame)
        attention = await assert_repaint_kept_overlay("attention")
        event, payload = attention["grid_delta"]
        if event == "projection_delta":
            assert "attention" in (payload.get("meta") or {})
            assert "inline_ui" not in (payload.get("remove_meta") or [])
            assert "inline_ui" not in (payload.get("meta") or {})

        # Producer 3: a frame built from a durable fold that is NOT the retained
        # route projection (eviction / capture race). The frame itself must
        # carry its durable sources so the repaint still keeps the overlay.
        from local_operator.mobile.daemon import _durable_projection

        daemon.session_projections.clear()
        folded = _durable_projection(session_id)
        assert folded is not None and session_id not in daemon.session_projections
        folded.version = projection.version + 1
        folded.attention = {**folded.attention, "unseen": False}
        frame = _projection_frame(folded)
        for queue in daemon.table.session_subscribers.get(session_id, set()):
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(frame)
        await assert_repaint_kept_overlay("unretained-fold")


@pytest.mark.asyncio
async def test_durable_capped_frame_keeps_grid_overlay_for_prefix_truncated_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "config"
    cfg.mkdir()
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    session_id = "inline-durable-capped"
    directory = cfg / "sessions" / session_id
    work = cfg.parent / "work"
    work.mkdir(exist_ok=True)
    journal = Transcript(directory)
    source = (
        "Lead prose.\n\n```lop-ui\n" + json.dumps(GRID) + "\n```\n\n" + "Long tail prose. " * 400
    )
    answer = Message.assistant(source, id="ans-grid")
    answer._inline_ui_source_version = 1
    await journal.append_messages([Message.user("x" * 800_000), answer])
    journal.flush()
    (directory / DESKTOP_MARKER_NAME).write_text(json.dumps({"cwd": str(work)}), encoding="utf-8")
    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    app = build_app(daemon)

    async with (
        asyncio.timeout(20),
        _sse_view(app, session_id, b"inline_ui=1&inline_ui_image_grid=1&delta=1") as grid,
        _sse_view(app, session_id, b"inline_ui=1&delta=1") as v1,
    ):
        grid_event, grid_seed = await _next_event(grid)
        v1_event, v1_seed = await _next_event(v1)
        assert grid_event == v1_event == "projection"
        row = next(r for r in grid_seed["transcript"] if r["id"] == "ans-grid")
        assert row["text_complete"] is False and row["text"].endswith("…")
        assert len(row["text"]) <= 4000
        assert _widget_types(grid_seed) == ["image_grid"]
        assert grid_seed["inline_ui"]["messages"]["ans-grid"]["widgets"][0]["span"] > 0
        assert "image_grid" not in json.dumps(v1_seed)

        await daemon._repaint_stopped_screen(session_id)
        grid_repaint_event, grid_repaint = await _next_event(grid)
        v1_repaint_event, v1_repaint = await _next_event(v1)
        assert grid_repaint_event in ("projection", "projection_delta")
        assert "inline_ui" not in (grid_repaint.get("remove_meta") or [])
        assert "inline_ui" not in (grid_repaint.get("meta") or {})
        if grid_repaint_event == "projection":
            assert _widget_types(grid_repaint) == ["image_grid"]
            assert grid_repaint["inline_ui"]["messages"]["ans-grid"]["widgets"][0]["span"] > 0
        assert v1_repaint_event in ("projection", "projection_delta")
        assert "image_grid" not in json.dumps(v1_repaint)
        assert "inline_ui" not in (v1_repaint.get("remove_meta") or [])
