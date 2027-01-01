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
import pytest_asyncio
from fastapi import FastAPI

from local_operator.server import interaction_timing
from local_operator.server.routes import desktop_sessions as routes
from local_operator.server.utils import desktop_sessions as module
from local_operator.server.utils.desktop_sessions import (
    DesktopSessions,
    OpenFrameTiming,
)
from local_operator.session import index_read_model
from local_operator.session import transcript_index as ti
from local_operator.session.attached import AttachedSession
from local_operator.session.frontend_state import FrontendSessionState
from local_operator.session.transcript import TRANSCRIPT_FILENAME, TranscriptEntry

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
    "locate_ms",
    "bridge_lock_ms",
    "facade_ms",
    "attach_ms",
    "subscribe_ms",
    "fork_ms",
    "header_ms",
    "offload_queue_ms",
    "history_worker_ms",
    "history_resume_ms",
    "history_read_ms",
    "history_size_ms",
    "history_select_ms",
    "history_assemble_ms",
    "history_stream_ms",
    "history_select_cpu_ms",
    "history_assemble_cpu_ms",
    "history_select_retry",
    "gate_delay_ms",
    "gate_wait_ms",
    "attach_landed",
    "lock_held_ms",
    "birth_await_ms",
    "cold_ms",
}
_GATE_FIELDS = {"gate_delay_ms", "gate_wait_ms", "attach_landed"}
#: The facade-build sub-phase split: -1.0 when the sub-phase did not run, and
#: ALWAYS present on a switch row whose open awaited a facade build.
_FACADE_BUILD_FIELDS = {
    "bridge_lock_ms",
    "lock_held_ms",
    "facade_ms",
    "birth_await_ms",
    "cold_ms",
}
_PREHEADER_SUBSTAGES = {
    "locate_ms",
    "bridge_lock_ms",
    "facade_ms",
    "attach_ms",
    "subscribe_ms",
}
_HISTORY_SUBSTAGES = {
    "fork_ms",
    "header_ms",
    "offload_queue_ms",
    "history_worker_ms",
    "history_resume_ms",
    "history_read_ms",
    "history_size_ms",
    "history_select_ms",
    "history_assemble_ms",
    "history_stream_ms",
    "history_select_cpu_ms",
    "history_assemble_cpu_ms",
    "history_select_retry",
}


def _app(tmp_path: Path) -> FastAPI:
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    app.state.desktop_sessions = DesktopSessions(tmp_path)
    return app


async def _first_snapshot(app: FastAPI, session_id: str, **kwargs: Any) -> str:
    """One real ``GET /events`` response, consumed through its snapshot frame."""
    response: Any = await routes.events(
        session_id,
        cast(Any, SimpleNamespace(app=app)),
        epoch=None,
        after_seq=0,
        **kwargs,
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
    for name in (
        _STAGE_FIELDS - {"chars", "open_ms", "snap_total_ms"} - _HISTORY_SUBSTAGES - _GATE_FIELDS
    ):
        assert fields[name] >= 0.0, (name, fields[name])
    # The read-attach gate either ran (delay/wait/landed recorded) or was
    # skipped (the -1 sentinel), never a negative timing.
    for name in _GATE_FIELDS:
        assert fields[name] == -1.0 or fields[name] >= 0.0, (name, fields[name])
    assert fields["attach_landed"] in (-1.0, 0.0, 1.0)
    # A non-condensed first open never runs the condensed-page history split:
    # unrun stages print the -1.0 sentinel.
    for name in _HISTORY_SUBSTAGES:
        assert fields[name] == -1.0, (name, fields[name])
    assert _PREHEADER_SUBSTAGES <= _STAGE_FIELDS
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
    timing.locate_s = 0.003
    timing.bridge_lock_s = 0.001
    timing.facade_s = 0.004
    timing.attach_s = 0.002
    timing.gate_delay_s = 0.0004
    timing.gate_wait_s = 0.0016
    timing.attach_landed = True
    timing.gate_join_s = 0.001
    timing.subscribe_s = 0.001
    timing.fork_s = 0.0005
    timing.header_s = 0.0015
    timing.offload_queue_s = 0.002
    timing.history_worker_s = 0.003
    timing.history_resume_s = 0.0005
    timing.history_read_s = 0.002
    timing.history_size_s = 0.001
    timing.history_select_s = 0.0012
    timing.history_select_cpu_s = 0.0009
    timing.history_assemble_s = 0.0006
    timing.history_assemble_cpu_s = 0.0004
    timing.history_select_retry = 1
    timing.history_stream_s = 0.0
    timing.lock_held_s = 0.0005
    timing.birth_await_s = 0.002
    timing.cold_s = 0.003
    timing.condensed_state = "indexed"
    with caplog.at_level(logging.WARNING, logger=routes.logger.name):
        routes._log_slow_open("sess-1", timing, now=100.1)  # 100 ms: under threshold
        assert _open_slow_lines(caplog) == []
        routes._log_slow_open("sess-1", timing, now=100.5)  # 500 ms: one line
    [record] = _open_slow_lines(caplog)
    message = record.getMessage()
    assert "session=sess-1 chars=1234 open_ms=500.0 preheader_ms=10.0" in message
    assert "pool_queue_ms=0.0 attention_ms=2.0 history_ms=4.0 rest_ms=16.0" in message
    assert "snap_total_ms=20.0 gen_snapshot_ms=30.0 encode_ms=5.0" in message
    assert "locate_ms=3.0 bridge_lock_ms=1.0 facade_ms=4.0 attach_ms=2.0" in message
    assert "subscribe_ms=1.0 fork_ms=0.5 header_ms=1.5 offload_queue_ms=2.0 " in message
    assert (
        "history_worker_ms=3.0 history_resume_ms=0.5 history_read_ms=2.0 history_size_ms=1.0"
        in message
    )
    assert (
        "history_select_ms=1.2 history_assemble_ms=0.6 history_stream_ms=0.0 "
        "history_select_cpu_ms=0.9 history_assemble_cpu_ms=0.4 history_select_retry=1 "
        "condensed_state=indexed"
    ) in message
    assert "gate_delay_ms=0.4 gate_wait_ms=1.6 attach_landed=1" in message
    assert "lock_held_ms=0.5 birth_await_ms=2.0 cold_ms=3.0" in message
    # Existing fields stay at the original front of the line: byte-compatible.
    fields = [key for key, _value in _NUMERIC_FIELD.findall(message)]
    assert fields[:9] == [
        "chars",
        "open_ms",
        "preheader_ms",
        "pool_queue_ms",
        "attention_ms",
        "history_ms",
        "rest_ms",
        "snap_total_ms",
        "gen_snapshot_ms",
    ]
    assert fields[9:] == [
        "encode_ms",
        "locate_ms",
        "bridge_lock_ms",
        "facade_ms",
        "attach_ms",
        "subscribe_ms",
        "fork_ms",
        "header_ms",
        "offload_queue_ms",
        "history_worker_ms",
        "history_resume_ms",
        "history_read_ms",
        "history_size_ms",
        "history_select_ms",
        "history_assemble_ms",
        "history_stream_ms",
        "history_select_cpu_ms",
        "history_assemble_cpu_ms",
        "history_select_retry",
        "gate_delay_ms",
        "gate_wait_ms",
        "attach_landed",
        "lock_held_ms",
        "birth_await_ms",
        "cold_ms",
    ]


def test_rest_ms_subtracts_the_gate_join_and_gate_fields_default_to_sentinels(
    caplog: pytest.LogCaptureFixture,
) -> None:
    timing = OpenFrameTiming(route_at=100.0)
    timing.snap_total_s = 0.200
    timing.attention_s = 0.053
    timing.history_s = 0.043
    timing.gate_join_s = 0.164
    timing.gate_delay_s = 0.5428
    timing.gate_wait_s = 0.150
    timing.attach_landed = False
    with caplog.at_level(logging.WARNING, logger=routes.logger.name):
        stages = routes._log_slow_open("sess-2", timing, now=100.4)
    assert stages is not None
    # 200 ms snapshot - 164 ms gate join = 36 ms uncovered build/capture time.
    assert stages["rest_ms"] == pytest.approx(36.0)
    assert stages["gate_delay_ms"] == pytest.approx(542.8)
    assert stages["gate_wait_ms"] == pytest.approx(150.0)
    assert stages["attach_landed"] == 0
    message = _open_slow_lines(caplog)[0].getMessage()
    assert "rest_ms=36.0 snap_total_ms=200.0" in message
    assert "gate_delay_ms=542.8 gate_wait_ms=150.0 attach_landed=0" in message

    # A skip/open without a gate wait prints the unrun sentinels, and rest is
    # the whole snapshot when nothing else ran in parallel.
    skipped = OpenFrameTiming(route_at=100.0)
    skipped.snap_total_s = 0.200
    stages = routes._slow_open_fields("sess-2", skipped, now=100.4)
    assert stages is not None
    assert stages["gate_delay_ms"] == -1.0
    assert stages["gate_wait_ms"] == -1.0
    assert stages["attach_landed"] == -1
    assert stages["lock_held_ms"] == -1.0
    assert stages["birth_await_ms"] == -1.0
    assert stages["cold_ms"] == -1.0
    assert stages["rest_ms"] == pytest.approx(200.0)


def test_facade_build_fields_are_present_only_when_a_build_was_awaited() -> None:
    """The always-on switch-row split: absent without a build, -1 for unrun stages."""
    resident = OpenFrameTiming(route_at=100.0)
    resident.bridge_lock_s = 0.001
    resident.facade_s = 0.0001
    assert routes._facade_build_fields("sess-3", resident) == {}

    unstubbed = OpenFrameTiming(route_at=100.0)
    unstubbed.bridge_lock_s = 0.001
    unstubbed.lock_held_s = 0.0005
    unstubbed.facade_s = 0.25
    unstubbed.facade_built = True
    staged = routes._facade_build_fields("sess-3", unstubbed)
    assert staged == {
        "session": "sess-3",
        "bridge_lock_ms": pytest.approx(1.0),
        "lock_held_ms": pytest.approx(0.5),
        "facade_ms": pytest.approx(250.0),
        "birth_await_ms": -1.0,
        "cold_ms": -1.0,
    }

    built = OpenFrameTiming(route_at=100.0)
    built.bridge_lock_s = 0.001
    built.lock_held_s = 0.0005
    built.facade_s = 0.25
    built.birth_await_s = 0.05
    built.cold_s = 0.2
    built.facade_built = True
    fields = routes._facade_build_fields("sess-3", built)
    assert fields["birth_await_ms"] == pytest.approx(50.0)
    assert fields["cold_ms"] == pytest.approx(200.0)
    assert fields["lock_held_ms"] == pytest.approx(0.5)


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
        hold_interactive_open=lambda *_args, **_kwargs: (lambda: None),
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


def _journal_line(entry_id: str, ts: float, etype: str, payload: dict[str, Any]) -> bytes:
    return (
        TranscriptEntry(id=entry_id, ts=ts, type=etype, payload=payload).to_json() + "\n"
    ).encode("utf-8")


def _indexed_marker_session(root: Path, sid: str) -> None:
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    lines: list[bytes] = []
    for i in range(3):
        t = 1_700_000_000.0 + i * 100.0
        lines.extend(
            [
                _journal_line(
                    f"u-{i}",
                    t,
                    "message",
                    {"role": "user", "content": [{"type": "text", "text": f"Task {i}"}]},
                ),
                _journal_line(
                    f"att-s-{i}",
                    t + 0.1,
                    "custom",
                    {
                        "custom_type": "attention_started",
                        "details": {"token": f"tok{i}"},
                    },
                ),
                _journal_line(
                    f"ans-{i}",
                    t + 60.0,
                    "message",
                    {"role": "assistant", "content": [{"type": "text", "text": f"Answer {i}"}]},
                ),
                _journal_line(
                    f"att-e-{i}",
                    t + 60.5,
                    "custom",
                    {
                        "custom_type": "completion_attention",
                        "details": {"anchor": f"ans-{i}", "kind": "closed", "token": f"tok{i}"},
                    },
                ),
            ]
        )
    (sdir / TRANSCRIPT_FILENAME).write_bytes(b"".join(lines))
    index = ti.refresh_index(root, sid)
    assert index is not None
    assert index_read_model.publish(root, sid, index)
    ti._reset_for_tests()
    index_read_model.reset_for_tests()


@pytest.mark.asyncio
async def test_a_condensed_open_records_every_history_sub_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A condensed first snapshot fills the history split (fork/header/offload/worker/resume)."""
    app = _app(tmp_path)
    pool = cast(DesktopSessions, app.state.desktop_sessions)
    monkeypatch.setattr(routes, "OPEN_SLOW_THRESHOLD_S", 0.0)
    try:
        sid = await pool.create(str(tmp_path))
        _indexed_marker_session(tmp_path, sid)
        with caplog.at_level(logging.WARNING, logger=routes.logger.name):
            chunk = await _first_snapshot(app, sid, open_frame=1, condensed=1, journal_order=1)
        assert json.loads(chunk.removeprefix("data: ").strip())["type"] == "snapshot"
    finally:
        await pool.close()
        ti._reset_for_tests()
        index_read_model.reset_for_tests()

    [record] = _open_slow_lines(caplog)
    fields = {
        key: float(value)
        for key, value in _NUMERIC_FIELD.findall(record.getMessage())
        if key != "session"
    }
    assert _STAGE_FIELDS <= set(fields), sorted(_STAGE_FIELDS - set(fields))
    for name in _PREHEADER_SUBSTAGES | _HISTORY_SUBSTAGES:
        assert fields[name] >= 0.0, (name, fields[name])
    assert fields["preheader_ms"] >= 0.0
    assert fields["history_ms"] >= 0.0


@pytest_asyncio.fixture(autouse=True)
async def _isolate_interaction_writer() -> AsyncIterator[None]:
    # The process-wide writer retains the first log directory until shutdown.
    # Release any previous app's sink before redirecting it, and always drain
    # our own, even when an assertion fails before the ASGI shutdown below.
    await interaction_timing.flush()
    try:
        yield
    finally:
        await interaction_timing.flush()


def _events_app(tmp_path: Path) -> FastAPI:
    """A real events route over the test pool, without the auth dependency."""
    app = _app(tmp_path)
    app.add_api_route("/v1/desktop/sessions/{session_id}/events", routes.events, methods=["GET"])
    return app


async def _open_over_asgi(
    app: FastAPI, session_id: str, log_path: Path
) -> tuple[list[bytes], list[dict[str, Any]]]:
    """Drive one real ``GET /events`` open through ``InteractionTiming``.

    Returns the SSE body chunks sent and the durable interaction rows written.
    The stream disconnects only once the open's row is on disk, so the row
    reflects the painted open on the same ASGI path a desktop client takes.
    """
    asgi = interaction_timing.InteractionTiming(app)
    path = f"/v1/desktop/sessions/{session_id}/events"
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"open_frame=1&after_seq=0",
        "headers": [(b"host", b"127.0.0.1:1111"), (b"accept", b"text/event-stream")],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 1111),
    }
    snapshot_sent = asyncio.Event()
    disconnected = asyncio.Event()
    first_request = True
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal first_request
        if first_request:
            first_request = False
            return {"type": "http.request", "body": b"", "more_body": False}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message: Any) -> None:
        if message["type"] == "http.response.body":
            body = message.get("body") or b""
            if body:
                chunks.append(body)
            if b'"snapshot"' in body:
                snapshot_sent.set()

    open_task = asyncio.create_task(asgi(scope, receive, send))
    snap_wait = asyncio.create_task(snapshot_sent.wait())
    open_result: Any = None
    try:
        done, _ = await asyncio.wait(
            {snap_wait, open_task}, timeout=10.0, return_when=asyncio.FIRST_COMPLETED
        )
        if open_task in done:
            open_task.result()
            raise AssertionError("the events stream ended before its first snapshot")
        assert snapshot_sent.is_set(), "no snapshot frame before timeout"
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if log_path.exists() and log_path.read_text().strip():
                break
            await asyncio.sleep(0.01)
    finally:
        snap_wait.cancel()
        disconnected.set()
        open_result = (await asyncio.gather(open_task, return_exceptions=True))[0]
    if isinstance(open_result, BaseException):
        raise open_result
    assert log_path.exists() and log_path.read_text().strip(), "no durable interaction row"

    # Flush and close the middleware's writer the way a daemon shutdown does.
    lifecycle = iter([{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}])

    async def receive_lifecycle() -> dict[str, Any]:
        return next(lifecycle, {"type": "lifespan.shutdown"})

    async def send_lifecycle(_message: Any) -> None:
        return None

    await asgi({"type": "lifespan", "asgi": {"version": "3.0"}}, receive_lifecycle, send_lifecycle)
    rows = [json.loads(line) for line in log_path.read_text().splitlines() if line]
    return chunks, rows


@pytest.mark.asyncio
async def test_a_slow_open_stages_land_in_the_durable_interaction_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The [open-slow] breakdown also lands in desktop-interactions.log."""
    app = _events_app(tmp_path)
    pool = cast(DesktopSessions, app.state.desktop_sessions)
    real_wire_state = module._wire_state_of

    def slow_wire_state(capture: Any) -> dict[str, Any]:
        time.sleep(0.35)
        return real_wire_state(capture)

    monkeypatch.setattr(module, "_wire_state_of", slow_wire_state)
    monkeypatch.setattr(interaction_timing, "log_dir", lambda: tmp_path)
    log_path = tmp_path / interaction_timing.LOG_NAME
    try:
        sid = await pool.create(str(tmp_path))
        with caplog.at_level(logging.WARNING, logger=routes.logger.name):
            chunks, rows = await _open_over_asgi(app, sid, log_path)
    finally:
        await pool.close()

    [line] = _open_slow_lines(caplog)
    fields = {
        key: float(value)
        for key, value in _NUMERIC_FIELD.findall(line.getMessage())
        if key != "session"
    }
    snapshot = next(chunk for chunk in chunks if b'"snapshot"' in chunk)
    [row] = rows
    assert row["op"] == "switch" and row["status"] == 200
    assert set(row) == {"op", "ms", "status", "at", "session", "condensed_state"} | _STAGE_FIELDS
    assert row["session"] == sid
    assert row["condensed_state"] == "none"
    assert row["chars"] == len(snapshot.decode())
    assert fields["chars"] == row["chars"]
    assert row["open_ms"] > routes.OPEN_SLOW_THRESHOLD_S * 1000.0
    for name in _STAGE_FIELDS:
        assert row[name] == pytest.approx(fields[name], abs=1e-9), name
    for name in _HISTORY_SUBSTAGES:
        assert row[name] == -1.0, name
    # The facade-build split is populated (this open built its facade cold).
    for name in ("bridge_lock_ms", "lock_held_ms", "facade_ms", "birth_await_ms", "cold_ms"):
        assert row[name] >= 0.0, (name, row[name])


@pytest.mark.asyncio
async def test_a_fast_cold_open_puts_the_facade_build_split_on_the_switch_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """No [open-slow] under the threshold, yet the build's split rides the row."""
    app = _events_app(tmp_path)
    pool = cast(DesktopSessions, app.state.desktop_sessions)
    monkeypatch.setattr(routes, "OPEN_SLOW_THRESHOLD_S", 60.0)
    monkeypatch.setattr(interaction_timing, "log_dir", lambda: tmp_path)
    log_path = tmp_path / interaction_timing.LOG_NAME
    try:
        sid = await pool.create(str(tmp_path))
        with caplog.at_level(logging.WARNING, logger=routes.logger.name):
            chunks, rows = await _open_over_asgi(app, sid, log_path)
    finally:
        await pool.close()
    assert _open_slow_lines(caplog) == []
    assert any(b'"snapshot"' in chunk for chunk in chunks)
    [row] = rows
    assert row["op"] == "switch" and row["status"] == 200
    assert set(row) == {"op", "ms", "status", "at", "session"} | _FACADE_BUILD_FIELDS
    assert row["session"] == sid
    for name in _FACADE_BUILD_FIELDS:
        assert row[name] >= 0.0, (name, row[name])


@pytest.mark.asyncio
async def test_a_resident_open_leaves_the_durable_interaction_row_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A warm resident open awaited no facade build: its row stays bare."""
    app = _events_app(tmp_path)
    pool = cast(DesktopSessions, app.state.desktop_sessions)
    monkeypatch.setattr(routes, "OPEN_SLOW_THRESHOLD_S", 60.0)
    monkeypatch.setattr(interaction_timing, "log_dir", lambda: tmp_path)
    log_path = tmp_path / interaction_timing.LOG_NAME
    try:
        sid = await pool.create(str(tmp_path))
        with caplog.at_level(logging.WARNING, logger=routes.logger.name):
            await _open_over_asgi(app, sid, log_path)
            chunks, rows = await _open_over_asgi(app, sid, log_path)
    finally:
        await pool.close()
    assert _open_slow_lines(caplog) == []
    assert any(b'"snapshot"' in chunk for chunk in chunks)
    assert len(rows) == 2
    row = rows[-1]
    assert set(row) == {"op", "ms", "status", "at"}
    assert row["op"] == "switch" and row["status"] == 200
    assert row["ms"] >= 0
