"""Only the first usable paint and classified interactions produce timing records."""

import asyncio
import json
import threading
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from local_operator.server import interaction_timing as timing
from local_operator.tunnels.request_log import RequestLog


def _reset_interaction_timing_state() -> None:
    """Clear process-global interaction_timing state so tests do not share a log handle."""
    timing._pending.clear()
    timing._writer = None
    old_log = timing._log
    timing._log = None
    if old_log is not None:
        try:
            old_log.close()
        except OSError:
            pass


@pytest_asyncio.fixture(autouse=True)
async def _isolate_interaction_timing_state() -> AsyncIterator[None]:
    """Isolate module-level interaction_timing state across tests and xdist workers.

    Earlier tests on the same worker (for example ASGI requests that never run
    lifespan teardown) can leave ``timing._log`` open on their own ``log_dir()``
    or leave a stale ``_writer``/``_pending`` behind. Resetting before each test
    ensures monkeypatching ``timing.log_dir`` always opens a fresh log in
    ``tmp_path``, and flushing/clearing afterward prevents leaks onward.
    """
    _reset_interaction_timing_state()
    try:
        yield
    finally:
        timing._pending.clear()
        if (
            timing._writer is not None
            and timing._writer.get_loop() is not asyncio.get_running_loop()
        ):
            timing._writer = None
        try:
            await timing.flush()
        finally:
            _reset_interaction_timing_state()


@pytest.mark.asyncio
async def test_timing_is_redacted_off_loop_and_once_per_interaction(tmp_path, monkeypatch):
    loop_thread = threading.get_ident()
    writes = []

    def location():
        writes.append(threading.get_ident())
        return tmp_path

    monkeypatch.setattr(timing, "log_dir", location)
    base = "/v1/desktop/sessions"

    async def app(scope, receive, send):
        if scope["type"] == "lifespan":
            return
        if scope.get("pick"):
            timing.note_pick(SimpleNamespace(scope=scope), scope["pick"])
        await send({"type": "http.response.start", "status": scope["status"]})
        if scope.get("paint"):
            timing.painted(scope)
            timing.painted(scope)  # subsequent resync does not produce a second open
        await send({"type": "http.response.body", "body": b"private"})

    middleware = timing.InteractionTiming(app)

    async def call(suffix, status=200, query=b"", **extra):
        route = base + ("/{session_id}/" + suffix if suffix else "")
        scope = {
            "type": "http",
            "path": route.replace("{session_id}", "private"),
            "route": SimpleNamespace(path=route),
            "query_string": query,
            "method": "GET" if suffix == "events" else "POST",
            "status": status,
            **extra,
        }
        response = []

        async def send(message):
            response.append(message)

        await middleware(scope, AsyncMock(), send)
        assert response == [
            {"type": "http.response.start", "status": status},
            {"type": "http.response.body", "body": b"private"},
        ]

    await call("")
    await call("answers", 409)
    await call("messages", 401)
    await call("messages", 503)
    await call("commands", pick="private")
    await call("commands", pick="model")
    await call("settings-intents", 202, pick="effort")
    await call("events", paint=True)
    await call("events", query=b"open_frame=1&private", paint=True)
    await call("events", query=b"condensed=1")  # disconnected before snapshot
    await middleware({"type": "lifespan"}, AsyncMock(), AsyncMock())
    assert writes and loop_thread not in writes
    rows = [json.loads(line) for line in (tmp_path / timing.LOG_NAME).read_text().splitlines()]
    assert all(set(row) == {"op", "status", "at", "ms"} and row["ms"] >= 0 for row in rows)
    assert [(row["op"], row["status"]) for row in rows] == [
        ("create", 200),
        ("answer", 409),
        ("send", 503),
        ("model", 200),
        ("effort", 202),
        ("switch", 200),
        ("switch", 499),
    ]


@pytest.mark.asyncio
async def test_annotate_merges_bounded_scalars_into_the_tracked_row(tmp_path, monkeypatch):
    monkeypatch.setattr(timing, "log_dir", lambda: tmp_path)
    base = "/v1/desktop/sessions"

    async def app(scope, receive, send):
        if scope["type"] == "lifespan":
            return
        timing.annotate(None, {"ignored": 1})
        timing.annotate(
            scope,
            {
                "session": "s-1",
                "open_ms": 512.34,
                "chars": 42,
                "nan": float("nan"),
                "inf": float("inf"),
                "flag": True,
                "too_long": "x" * 200,
            },
        )
        await send({"type": "http.response.start", "status": 200})
        timing.painted(scope)
        await send({"type": "http.response.body", "body": b"ok"})

    middleware = timing.InteractionTiming(app)
    route = base + "/{session_id}/events"
    scope = {
        "type": "http",
        "path": route.replace("{session_id}", "s-1"),
        "route": SimpleNamespace(path=route),
        "query_string": b"open_frame=1",
        "method": "GET",
    }
    await middleware(scope, AsyncMock(), AsyncMock())
    await middleware({"type": "lifespan"}, AsyncMock(), AsyncMock())
    [row] = [json.loads(line) for line in (tmp_path / timing.LOG_NAME).read_text().splitlines()]
    assert row["op"] == "switch" and row["status"] == 200
    assert set(row) == {"op", "ms", "status", "at", "session", "open_ms", "chars"}
    assert row["session"] == "s-1"
    assert row["open_ms"] == 512.3
    assert row["chars"] == 42


@pytest.mark.asyncio
async def test_switch_row_records_the_validated_client_stream_id(tmp_path, monkeypatch):
    monkeypatch.setattr(timing, "log_dir", lambda: tmp_path)
    base = "/v1/desktop/sessions"

    async def app(scope, receive, send):
        if scope["type"] == "lifespan":
            return
        await send({"type": "http.response.start", "status": 200})
        timing.painted(scope)
        await send({"type": "http.response.body", "body": b"ok"})

    middleware = timing.InteractionTiming(app)
    route = base + "/{session_id}/events"

    def scope_for(headers):
        return {
            "type": "http",
            "path": base + "/s-1/events",
            "route": SimpleNamespace(path=route),
            "query_string": b"open_frame=1",
            "method": "GET",
            "headers": headers,
        }

    good = b"a" * 32
    await middleware(scope_for([(b"x-lop-open-trace", good)]), AsyncMock(), AsyncMock())
    await middleware(scope_for([(b"x-lop-open-trace", b"A" * 32)]), AsyncMock(), AsyncMock())
    await middleware(
        scope_for([(b"x-lop-open-trace", good), (b"x-lop-open-trace", good)]),
        AsyncMock(),
        AsyncMock(),
    )
    await middleware({"type": "lifespan"}, AsyncMock(), AsyncMock())
    rows = [json.loads(line) for line in (tmp_path / timing.LOG_NAME).read_text().splitlines()]
    assert [row["op"] for row in rows] == ["switch", "switch", "switch"]
    assert rows[0]["stream_id"] == good.decode()
    assert "stream_id" not in rows[1] and "stream_id" not in rows[2]


STREAM = "a" * 32
SESSION = "123456abcdef"
RECEIPT_PATH = "/v1/desktop/interactions/receipt"


def _receipt_app():
    from fastapi import FastAPI

    from local_operator.server.routes import desktop_sessions as routes

    app = FastAPI()
    app.add_api_route(RECEIPT_PATH, routes.interaction_receipt, methods=["POST"])
    return app


def _valid_body(**overrides):
    body = {
        "stream_id": STREAM,
        "session_id": SESSION,
        "click_ms": 1700000000000.0,
        "routed_ms": 1700000000012.0,
        "parsed_ms": 1700000000080.0,
        "painted_ms": 1700000000090.0,
        "sendable_ms": 1700000000085.0,
        "settled_ms": 1700000000120.0,
        "renderer_entry_ms": 1700000000005.0,
        "main_fetch_start_ms": 1700000000001.0,
        "main_headers_ms": 1700000000002.0,
        "main_first_data_ms": 1700000000070.0,
        "main_record_ms": 1700000000040.0,
        "main_send_ms": 1700000000075.0,
        "preload_receipt_ms": 1700000000008.0,
        "main_fold_ms": 12.5,
        "main_observer_ms": 3.26,
        "main_emit_ms": 0.5,
        "preload_ready_ms": 2.0,
        "chars": 4096,
        "delivery": "live",
    }
    body.update(overrides)
    return body


@pytest.mark.asyncio
async def test_receipt_route_records_a_bounded_row_keyed_by_stream_id(tmp_path, monkeypatch):
    import time

    from httpx import ASGITransport, AsyncClient

    loop_thread = threading.get_ident()
    write_threads: list[int] = []
    release = threading.Event()
    real_write = timing._write

    def slow_write(batch):
        write_threads.append(threading.get_ident())
        release.wait(5)
        real_write(batch)

    monkeypatch.setattr(timing, "log_dir", lambda: tmp_path)
    monkeypatch.setattr(timing, "_write", slow_write)
    app = _receipt_app()
    started = time.monotonic()
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(RECEIPT_PATH, json=_valid_body())
            # The durable write is still blocked in its worker thread: the
            # request must have answered without waiting on any file I/O.
            assert response.status_code == 200, response.text
            assert response.json()["result"] == {"recorded": True}
            assert time.monotonic() - started < 1.0
            assert release.is_set() is False
            release.set()
            await timing.flush()
            # Second valid body with different stamps lands as its own row.
            response = await client.post(
                RECEIPT_PATH,
                json=_valid_body(stream_id="b" * 32, click_ms=10, painted_ms=12.5, settled_ms=15),
            )
            assert response.status_code == 200
            await timing.flush()
    finally:
        release.set()
    assert write_threads and loop_thread not in write_threads
    rows = [json.loads(line) for line in (tmp_path / timing.LOG_NAME).read_text().splitlines()]
    assert len(rows) == 2
    first, second = rows
    assert first["op"] == "receipt"
    assert first["stream_id"] == STREAM and first["session"] == SESSION
    assert first["chars"] == 4096 and first["delivery"] == "live"
    assert first["click_ms"] == 1700000000000.0
    assert first["routed_ms"] == 1700000000012.0
    assert first["parsed_ms"] == 1700000000080.0
    assert first["painted_ms"] == 1700000000090.0
    assert first["sendable_ms"] == 1700000000085.0
    assert first["settled_ms"] == 1700000000120.0
    assert first["renderer_entry_ms"] == 1700000000005.0
    assert first["main_fetch_start_ms"] == 1700000000001.0
    assert first["main_headers_ms"] == 1700000000002.0
    assert first["main_first_data_ms"] == 1700000000070.0
    assert first["main_record_ms"] == 1700000000040.0
    assert first["main_send_ms"] == 1700000000075.0
    assert first["preload_receipt_ms"] == 1700000000008.0
    assert first["main_fold_ms"] == 12.5
    assert first["main_observer_ms"] == 3.3  # rounded to 0.1 by record_receipt
    assert first["main_emit_ms"] == 0.5
    assert first["preload_ready_ms"] == 2.0
    assert first["e2e_ms"] == 120.0
    assert first["paint_e2e_ms"] == 90.0
    assert set(first) == {
        "op",
        "at",
        "stream_id",
        "session",
        "click_ms",
        "routed_ms",
        "parsed_ms",
        "painted_ms",
        "sendable_ms",
        "settled_ms",
        "renderer_entry_ms",
        "main_fetch_start_ms",
        "main_headers_ms",
        "main_first_data_ms",
        "main_record_ms",
        "main_send_ms",
        "preload_receipt_ms",
        "main_fold_ms",
        "main_observer_ms",
        "main_emit_ms",
        "preload_ready_ms",
        "chars",
        "delivery",
        "e2e_ms",
        "paint_e2e_ms",
    }
    assert second["stream_id"] == "b" * 32
    assert second["chars"] == 4096 and second["delivery"] == "live"
    assert second["e2e_ms"] == 5.0 and second["paint_e2e_ms"] == 2.5


@pytest.mark.asyncio
async def test_a_span_at_the_route_cap_is_accepted_and_recorded(tmp_path, monkeypatch):
    """The route model and the logger share ONE span cap: a value the route
    accepts must never be silently dropped on write."""
    from httpx import ASGITransport, AsyncClient

    monkeypatch.setattr(timing, "log_dir", lambda: tmp_path)
    app = _receipt_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(RECEIPT_PATH, json=_valid_body(main_observer_ms=3_600_000))
    assert response.status_code == 200
    await timing.flush()
    [row] = [json.loads(line) for line in (tmp_path / timing.LOG_NAME).read_text().splitlines()]
    assert row["main_observer_ms"] == 3_600_000.0


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["desktop", "relay-web", "native"])
async def test_receipt_surface_label_rides_the_recorded_row(tmp_path, monkeypatch, surface):
    """Each closed surface label is accepted by the model and lands on the row."""
    from httpx import ASGITransport, AsyncClient

    monkeypatch.setattr(timing, "log_dir", lambda: tmp_path)
    app = _receipt_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(RECEIPT_PATH, json=_valid_body(surface=surface))
    assert response.status_code == 200, response.text
    assert response.json()["result"] == {"recorded": True}
    await timing.flush()
    [row] = [json.loads(line) for line in (tmp_path / timing.LOG_NAME).read_text().splitlines()]
    assert row["op"] == "receipt" and row["surface"] == surface
    assert row["stream_id"] == STREAM and row["chars"] == 4096


@pytest.mark.asyncio
async def test_receipt_without_surface_records_no_surface_key(tmp_path, monkeypatch):
    """Absent stays absent: an unlabelled receipt must never be given a default."""
    from httpx import ASGITransport, AsyncClient

    monkeypatch.setattr(timing, "log_dir", lambda: tmp_path)
    app = _receipt_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # An explicit JSON null is the same statement as omitting the key.
        response = await client.post(RECEIPT_PATH, json=_valid_body(surface=None))
    assert response.status_code == 200, response.text
    await timing.flush()
    [row] = [json.loads(line) for line in (tmp_path / timing.LOG_NAME).read_text().splitlines()]
    assert "surface" not in row
    assert row["stream_id"] == STREAM and row["delivery"] == "live"


@pytest.mark.asyncio
async def test_record_receipt_keeps_only_a_known_surface(tmp_path, monkeypatch):
    """The logger is the second gate: free text and unknown labels are dropped."""
    monkeypatch.setattr(timing, "log_dir", lambda: tmp_path)
    assert timing.record_receipt(
        {"stream_id": STREAM, "session_id": SESSION, "surface": "relay-web"}
    )
    assert timing.record_receipt(
        {"stream_id": "b" * 32, "session_id": SESSION, "surface": "conversation text"}
    )
    assert timing.record_receipt(
        {"stream_id": "c" * 32, "session_id": SESSION, "surface": "Desktop"}
    )
    assert timing.record_receipt({"stream_id": "d" * 32, "session_id": SESSION})
    await timing.flush()
    rows = {
        row["stream_id"]: row
        for row in (
            json.loads(line) for line in (tmp_path / timing.LOG_NAME).read_text().splitlines()
        )
    }
    assert rows[STREAM]["surface"] == "relay-web"
    assert "surface" not in rows["b" * 32]
    assert "surface" not in rows["c" * 32]
    assert "surface" not in rows["d" * 32]


def test_open_receipt_surface_vocabulary_is_the_loggers_one():
    """Route model and logger share ONE authority for the closed vocabulary."""
    from typing import Literal, get_args, get_origin

    from pydantic import ValidationError

    from local_operator.server.routes import desktop_sessions as routes

    annotation = routes.OpenReceipt.model_fields["surface"].annotation
    literals = [arg for arg in get_args(annotation) if get_origin(arg) is Literal]
    assert len(literals) == 1 and get_args(literals[0]) == timing._RECEIPT_SURFACES
    for label in timing._RECEIPT_SURFACES:
        assert routes.OpenReceipt.model_validate(_valid_body(surface=label)).surface == label
    with pytest.raises(ValidationError):
        routes.OpenReceipt.model_validate(_valid_body(surface="web"))
    assert routes.OpenReceipt.model_validate(_valid_body()).surface is None


@pytest.mark.asyncio
async def test_receipt_route_rejects_junk_cheaply_and_writes_nothing(tmp_path, monkeypatch):
    from httpx import ASGITransport, AsyncClient

    monkeypatch.setattr(timing, "log_dir", lambda: tmp_path)
    app = _receipt_app()
    bad_bodies = [
        _valid_body(stream_id="A" * 32),
        _valid_body(stream_id="a" * 31),
        _valid_body(stream_id="g" * 32),
        _valid_body(session_id="not-a-session"),
        _valid_body(session_id="ABCDEF123456"),
        _valid_body(click_ms=-1),
        _valid_body(click_ms=1e20),
        _valid_body(click_ms="1700000000000"),
        _valid_body(click_ms=True),
        _valid_body(main_fold_ms=3_600_001),
        _valid_body(main_fold_ms=10**9),
        _valid_body(chars=-1),
        _valid_body(chars=3.5),
        _valid_body(delivery="free text"),
        _valid_body(surface="free text"),
        _valid_body(surface="Desktop"),
        _valid_body(surface="web"),
        _valid_body(surface="relay_web"),
        _valid_body(surface=["desktop"]),
        _valid_body(extra="conversation content"),
        {k: v for k, v in _valid_body().items() if k != "stream_id"},
        {k: v for k, v in _valid_body().items() if k != "session_id"},
        _valid_body(stream_id="a" * 5000),
    ]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        for body in bad_bodies:
            response = await client.post(RECEIPT_PATH, json=body)
            assert response.status_code == 422, (body, response.status_code)
        for raw in (b"not json", b"[]"):
            response = await client.post(
                RECEIPT_PATH, content=raw, headers={"content-type": "application/json"}
            )
            assert response.status_code == 422, (raw, response.status_code)
    from pydantic import ValidationError

    from local_operator.server.routes import desktop_sessions as routes

    for non_finite in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError):
            routes.OpenReceipt.model_validate(_valid_body(click_ms=non_finite))
        with pytest.raises(ValidationError):
            routes.OpenReceipt.model_validate(_valid_body(main_fold_ms=non_finite))
    assert timing.record_receipt({"stream_id": "bad", "session_id": SESSION}) is False
    assert timing.record_receipt({"stream_id": STREAM, "session_id": "bad"}) is False
    assert timing.record_receipt({"session_id": SESSION}) is False
    await timing.flush()
    assert not (tmp_path / timing.LOG_NAME).exists()


class TestPreOpenedLogIsolation:
    """Verify the autouse fixture isolates a test even when an earlier test leaked state."""

    @pytest.fixture(scope="class")
    @classmethod
    def leaked_prior_state(
        cls, tmp_path_factory: pytest.TempPathFactory
    ) -> Iterator[tuple[Path, RequestLog]]:
        """Simulate a prior test on the same xdist worker that opened ``timing._log``
        without calling ``timing.flush()``, leaving an open log, queued row, and a
        task bound to a closed event loop."""
        prior_dir = tmp_path_factory.mktemp("leaked_interaction_timing")
        leaked_log = RequestLog(prior_dir / timing.LOG_NAME)
        leaked_log.record({"op": "leaked", "status": 200, "at": 0.0, "ms": 0.0})
        stale_loop = asyncio.new_event_loop()
        try:

            async def _noop() -> None:
                return None

            stale_task = stale_loop.create_task(_noop())
            stale_loop.run_until_complete(stale_task)
        finally:
            stale_loop.close()
        timing._log = leaked_log
        timing._writer = stale_task
        timing._pending.append({"op": "stale_pending", "status": 200, "at": 0.0, "ms": 0.0})
        try:
            yield prior_dir, leaked_log
        finally:
            _reset_interaction_timing_state()

    @pytest.mark.asyncio
    async def test_pre_opened_log_does_not_hijack_monkeypatched_log_dir(
        self,
        leaked_prior_state: tuple[Path, RequestLog],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        prior_dir, leaked_log = leaked_prior_state
        # The function-scoped autouse fixture runs after the class-scoped leak
        # fixture and must close/clear all leaked globals before the test body.
        assert timing._log is None
        assert timing._writer is None
        assert not timing._pending
        assert leaked_log._handler is None

        calls: list[int] = []

        def location() -> Path:
            calls.append(threading.get_ident())
            return tmp_path

        monkeypatch.setattr(timing, "log_dir", location)
        assert timing.record_receipt(_valid_body()) is True
        await timing.flush()

        assert calls
        isolated_rows = [
            json.loads(line) for line in (tmp_path / timing.LOG_NAME).read_text().splitlines()
        ]
        assert len(isolated_rows) == 1
        assert isolated_rows[0]["op"] == "receipt"
        assert isolated_rows[0]["stream_id"] == STREAM

        prior_rows = [
            json.loads(line) for line in (prior_dir / timing.LOG_NAME).read_text().splitlines()
        ]
        assert [row["op"] for row in prior_rows] == ["leaked"]
