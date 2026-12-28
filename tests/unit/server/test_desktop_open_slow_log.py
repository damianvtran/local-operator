"""The always-on ``[open-slow]`` first-snapshot stage log on ``GET /events``.

Live slow opens happen in the desktop-spawned backend where ``LOP_OPEN_TRACE``
is never set, so the route keeps a per-open :class:`OpenFrameTiming` carrier
(a few monotonic reads already on the open path) and emits ONE warning line with
the stage breakdown in milliseconds when the first snapshot crosses
``OPEN_SLOW_THRESHOLD_S``. Numbers only: no conversation content. These tests
pin: one line for a slow open with every stage field (including the snapshot
pool queue wait), silence under the threshold, and the queue wait being
measured on the worker side.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from fastapi import FastAPI

from local_operator.server.routes import desktop_sessions as routes
from local_operator.server.utils import desktop_sessions as module
from local_operator.server.utils.desktop_sessions import (
    DesktopSessions,
    OpenFrameTiming,
)
from local_operator.session.attached import AttachedSession
from local_operator.session.frontend_state import FrontendSessionState

_NUMERIC_FIELD = re.compile(r"(\w+)=(-?\d+(?:\.\d+)?)")
_STAGE_FIELDS = {
    "chars",
    "open_ms",
    "preheader_ms",
    "pool_queue_ms",
    "attention_ms",
    "history_ms",
    "rest_ms",
    "snap_total_ms",
    "gen_snapshot_ms",
    "encode_ms",
}


def _app(tmp_path: Path) -> FastAPI:
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    app.state.desktop_sessions = DesktopSessions(tmp_path)
    return app


async def _first_snapshot(app: FastAPI, session_id: str) -> str:
    """One real ``GET /events`` response, consumed through its snapshot frame."""
    response: Any = await routes.events(
        session_id,
        cast(Any, SimpleNamespace(app=app)),
        epoch=None,
        after_seq=0,
    )
    iterator = response.body_iterator
    chunk: Any = ""
    try:
        for _ in range(2):
            chunk = await anext(iterator)
    finally:
        await iterator.aclose()
    return cast(str, chunk)


def _open_slow_lines(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if "[open-slow]" in record.getMessage()]


@pytest.mark.asyncio
async def test_a_slow_open_logs_one_line_with_every_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app = _app(tmp_path)
    pool = cast(DesktopSessions, app.state.desktop_sessions)
    real_wire_state = module._wire_state_of

    def slow_wire_state(capture: Any) -> dict[str, Any]:
        # Runs on the snapshot pool worker: a deterministic stage slow enough to
        # cross the default threshold regardless of host load.
        time.sleep(0.35)
        return real_wire_state(capture)

    try:
        session_id = await pool.create(str(tmp_path))
        monkeypatch.setattr(module, "_wire_state_of", slow_wire_state)
        with caplog.at_level(logging.WARNING, logger=routes.logger.name):
            chunk = await _first_snapshot(app, session_id)
        frame = json.loads(chunk.removeprefix("data: ").strip())
        assert frame["type"] == "snapshot"
    finally:
        await pool.close()

    lines = _open_slow_lines(caplog)
    assert len(lines) == 1, [record.getMessage() for record in lines]
    record = lines[0]
    assert record.levelno == logging.WARNING
    message = record.getMessage()
    assert f"session={session_id} " in message
    fields = {
        key: float(value) for key, value in _NUMERIC_FIELD.findall(message) if key != "session"
    }
    assert _STAGE_FIELDS <= set(fields), sorted(_STAGE_FIELDS - set(fields))
    assert fields["chars"] == len(chunk)
    assert fields["open_ms"] > routes.OPEN_SLOW_THRESHOLD_S * 1000.0
    assert fields["snap_total_ms"] > routes.OPEN_SLOW_THRESHOLD_S * 1000.0
    for name in _STAGE_FIELDS - {"chars", "open_ms", "snap_total_ms"}:
        assert fields[name] >= 0.0, (name, fields[name])
    assert fields["rest_ms"] <= fields["snap_total_ms"]


@pytest.mark.asyncio
async def test_a_fast_open_logs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app = _app(tmp_path)
    pool = cast(DesktopSessions, app.state.desktop_sessions)
    # Pin the threshold high so a loaded host cannot turn this fast-path row
    # into a slow one; the default-threshold silence is pinned by the helper
    # test below.
    monkeypatch.setattr(routes, "OPEN_SLOW_THRESHOLD_S", 60.0)
    try:
        session_id = await pool.create(str(tmp_path))
        with caplog.at_level(logging.WARNING, logger=routes.logger.name):
            chunk = await _first_snapshot(app, session_id)
        assert json.loads(chunk.removeprefix("data: ").strip())["type"] == "snapshot"
    finally:
        await pool.close()
    assert _open_slow_lines(caplog) == []


def test_the_helper_ignores_a_fast_open_and_formats_numbers_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    timing = OpenFrameTiming(route_at=100.0)
    timing.preheader_s = 0.010
    timing.pool_queue_s = 0.0
    timing.attention_s = 0.002
    timing.history_s = 0.004
    timing.snap_total_s = 0.020
    timing.gen_snapshot_s = 0.030
    timing.encode_s = 0.005
    timing.chars = 1234
    with caplog.at_level(logging.WARNING, logger=routes.logger.name):
        routes._log_slow_open("sess-1", timing, now=100.1)  # 100 ms: under threshold
        assert _open_slow_lines(caplog) == []
        routes._log_slow_open("sess-1", timing, now=100.5)  # 500 ms: one line
    [record] = _open_slow_lines(caplog)
    message = record.getMessage()
    assert "session=sess-1 chars=1234 open_ms=500.0 preheader_ms=10.0" in message
    assert "pool_queue_ms=0.0 attention_ms=2.0 history_ms=4.0 rest_ms=16.0" in message
    assert "snap_total_ms=20.0 gen_snapshot_ms=30.0 encode_ms=5.0" in message


@pytest.mark.asyncio
async def test_snapshot_pool_queue_wait_is_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``pool_queue_ms`` comes from the worker's own pickup time, not the loop."""
    bridge = module.DesktopSessionBridge(tmp_path, "s1", str(tmp_path))
    remote = AttachedSession(
        config_dir=tmp_path,
        session_id="s1",
        takeover_factory=module._no_takeover,
        surface="desktop",
    )
    remote._install_frontend(
        FrontendSessionState(session_id="s1", epoch="e-small", cwd=str(tmp_path))
    )
    bridge.remote = remote
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-snapshot-queue")
    monkeypatch.setattr(module, "_snapshot_pool", lambda: pool)
    release = threading.Event()
    pool.submit(release.wait)
    timing = OpenFrameTiming(time.monotonic())
    try:
        capture = bridge._capture_wire_state(arriving=True)
        waiting = asyncio.create_task(bridge._wire_state_off_loop(capture, timing=timing))
        await asyncio.sleep(0.05)
        assert timing.pool_queue_s is None, "the build ran with a worker still blocked"
        release.set()
        state = await asyncio.wait_for(waiting, timeout=10.0)
    finally:
        release.set()
        pool.shutdown(wait=True)
    assert "snapshot" in state
    assert timing.pool_queue_s is not None and timing.pool_queue_s >= 0.02


@pytest.mark.asyncio
async def test_a_delta_resume_open_does_not_log_a_later_resync_snapshot(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """M1: a snapshot-free delta resume resolves the open; a later resync is not it."""
    frame_open = {
        "session_id": "sess",
        "epoch": "e1",
        "seq": 1,
        "type": "open",
        "payload": {"delta_resumed": True},
    }
    frame_snapshot = {
        "session_id": "sess",
        "epoch": "e1",
        "seq": 2,
        "type": "snapshot",
        "payload": {},
    }

    class StubBridge:
        awaits_owner = False

        def subscribe(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                inline_ui=False, frontend_replace=bool(kwargs.get("frontend_replace"))
            )

        async def events(self, sub: Any, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
            yield frame_open
            # Slow enough that an open_ms since route entry would cross 300 ms.
            await asyncio.sleep(0.35)
            yield frame_snapshot

        def _sub_provider_login_capable(self, sub: Any) -> bool:
            return False

        def _sub_image_grid_capable(self, sub: Any) -> bool:
            return False

        def note_stream_ended(self, sub: Any) -> None:
            return None

    bridge = StubBridge()

    @asynccontextmanager
    async def session(_session_id: str, **_kwargs: Any) -> AsyncIterator[Any]:
        yield bridge

    pool = SimpleNamespace(
        root=tmp_path,
        session=session,
        hold_interactive_open=lambda: (lambda: None),
    )
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    app.state.desktop_sessions = pool
    with caplog.at_level(logging.WARNING, logger=routes.logger.name):
        response: Any = await routes.events(
            "sess",
            cast(Any, SimpleNamespace(app=app)),
            epoch="e1",
            after_seq=1,
            delta_resume=True,
        )
        chunks = [chunk async for chunk in response.body_iterator]
    kinds = [json.loads(chunk.removeprefix("data: ").strip())["type"] for chunk in chunks]
    assert kinds == ["open", "snapshot"]
    assert _open_slow_lines(caplog) == []
