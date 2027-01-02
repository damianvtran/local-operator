"""Only the first usable paint and classified interactions produce timing records."""

import asyncio
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from local_operator import gc_policy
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
async def test_pick_and_answer_rows_carry_the_receipt_join_key(tmp_path, monkeypatch):
    """The op:"model"|"effort"|"answer" rows carry the same id the receipt joins on.

    The settings-intents route annotates its row with the client's request_id
    UUID and the answer route with the durable intent id -- the values the
    renderer's kind receipt carries as ``join_id`` -- so both rows join by value.
    """
    monkeypatch.setattr(timing, "log_dir", lambda: tmp_path)
    base = "/v1/desktop/sessions"
    join_uuid = "0f8fad5b-d9cb-469f-a165-70867728950e"
    intent_id = "c" * 32

    async def app(scope, receive, send):
        if scope["type"] == "lifespan":
            return
        if scope["path"].endswith("/settings-intents"):
            timing.note_pick(SimpleNamespace(scope=scope), "model")
            timing.annotate(scope, {"request_id": join_uuid})
        if scope["path"].endswith("/answers"):
            timing.annotate(scope, {"intent_id": intent_id})
        await send({"type": "http.response.start", "status": 202})
        await send({"type": "http.response.body", "body": b"{}"})

    middleware = timing.InteractionTiming(app)

    async def call(suffix):
        route = base + "/{session_id}/" + suffix
        await middleware(
            {
                "type": "http",
                "path": base + "/s-1/" + suffix,
                "route": SimpleNamespace(path=route),
                "query_string": b"",
                "method": "POST",
            },
            AsyncMock(),
            AsyncMock(),
        )

    await call("settings-intents")
    await call("answers")
    await middleware({"type": "lifespan"}, AsyncMock(), AsyncMock())
    rows = [json.loads(line) for line in (tmp_path / timing.LOG_NAME).read_text().splitlines()]
    assert [(row["op"], row["status"]) for row in rows] == [("model", 202), ("answer", 202)]
    assert rows[0]["request_id"] == join_uuid
    assert rows[1]["intent_id"] == intent_id
    assert all(isinstance(row["ms"], float) for row in rows)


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
    # Derived host diagnostics: pinned so the exact key set is platform-independent.
    monkeypatch.setattr(timing.os, "getloadavg", lambda: (2.5, 1.8, 1.2))
    monkeypatch.setattr(timing.os, "cpu_count", lambda: 8)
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
    assert first["host_load"] == 2.5
    assert first["ncpu"] == 8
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
        "host_load",
        "ncpu",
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


#: One valid join id per non-open receipt kind: the settings-intent request UUID
#: and the answer intent id (uuid4().hex) the answer route records.
JOIN_UUID = "0f8fad5b-d9cb-469f-a165-70867728950e"
ANSWER_INTENT_ID = "b" * 32


def _kind_body(_kind, _join, **overrides):
    body = {
        "kind": _kind,
        "join_id": _join,
        "session_id": SESSION,
        "click_ms": 1700000000000.0,
        "ack_ms": 1700000000020.0,
        "confirmed_ms": 1700000000145.5,
    }
    body.update(overrides)
    return body


def test_kind_vocabulary_is_the_loggers_one():
    """`kind` is the closed vocabulary `interaction_timing` owns; absent = open."""
    from typing import Literal, get_args, get_origin

    from pydantic import ValidationError

    from local_operator.server.routes import desktop_sessions as routes

    annotation = routes.OpenReceipt.model_fields["kind"].annotation
    literals = [arg for arg in get_args(annotation) if get_origin(arg) is Literal]
    assert len(literals) == 1 and get_args(literals[0]) == timing._RECEIPT_KINDS
    assert set(timing._RECEIPT_KINDS) == {"open", "model", "effort", "answer"}
    # Absent kind is open: the pre-kind body validates and stays an open receipt.
    assert routes.OpenReceipt.model_validate(_valid_body()).kind is None
    assert routes.OpenReceipt.model_validate(_valid_body(kind="open")).kind == "open"
    # Every non-open kind validates with its own join id shape alone.
    for kind, join_id in (
        ("model", JOIN_UUID),
        ("effort", JOIN_UUID),
        ("answer", ANSWER_INTENT_ID),
    ):
        parsed = routes.OpenReceipt.model_validate(_kind_body(kind, join_id))
        assert parsed.kind == kind and parsed.join_id == join_id and parsed.stream_id is None
    with pytest.raises(ValidationError):
        routes.OpenReceipt.model_validate(_valid_body(kind="fast"))
    with pytest.raises(ValidationError):
        routes.OpenReceipt.model_validate(_valid_body(kind="free text"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "join_id"),
    [("model", JOIN_UUID), ("effort", JOIN_UUID), ("answer", ANSWER_INTENT_ID)],
)
async def test_pick_answer_receipt_records_kind_join_id_and_click_to_confirmed(
    tmp_path, monkeypatch, kind, join_id
):
    """A pick/answer receipt lands its kind + join id and e2e = click -> confirmed."""
    from httpx import ASGITransport, AsyncClient

    monkeypatch.setattr(timing, "log_dir", lambda: tmp_path)
    monkeypatch.setattr(timing.os, "getloadavg", lambda: (1.0, 1.0, 1.0))
    monkeypatch.setattr(timing.os, "cpu_count", lambda: 4)
    app = _receipt_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(RECEIPT_PATH, json=_kind_body(kind, join_id))
    assert response.status_code == 200, response.text
    assert response.json()["result"] == {"recorded": True}
    await timing.flush()
    [row] = [json.loads(line) for line in (tmp_path / timing.LOG_NAME).read_text().splitlines()]
    assert row["op"] == "receipt" and row["kind"] == kind and row["join_id"] == join_id
    assert row["session"] == SESSION
    assert row["click_ms"] == 1700000000000.0
    assert row["ack_ms"] == 1700000000020.0
    assert row["confirmed_ms"] == 1700000000145.5
    # e2e is click -> CONFIRMED (never the ack, never a stream's settled stamp).
    assert row["e2e_ms"] == 145.5
    assert "stream_id" not in row
    assert "paint_e2e_ms" not in row
    assert set(row) == {
        "op",
        "at",
        "kind",
        "join_id",
        "session",
        "click_ms",
        "ack_ms",
        "confirmed_ms",
        "e2e_ms",
        "host_load",
        "ncpu",
    }


@pytest.mark.asyncio
async def test_open_receipt_without_kind_is_unchanged_by_the_confirmed_stamp(tmp_path, monkeypatch):
    """Absent kind keeps the open row (stream_id, e2e from settled) byte-for-byte."""
    monkeypatch.setattr(timing, "log_dir", lambda: tmp_path)
    assert (
        timing.record_receipt(
            {
                "stream_id": STREAM,
                "session_id": SESSION,
                "click_ms": 1000.0,
                "settled_ms": 1100.0,
                "confirmed_ms": 9999.0,
                "ack_ms": 1050.0,
            }
        )
        is True
    )
    await timing.flush()
    [row] = [json.loads(line) for line in (tmp_path / timing.LOG_NAME).read_text().splitlines()]
    assert row["stream_id"] == STREAM
    assert "kind" not in row and "join_id" not in row
    assert row["e2e_ms"] == 100.0  # click -> settled, not confirmed
    assert row["ack_ms"] == 1050.0 and row["confirmed_ms"] == 9999.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        _kind_body("model", JOIN_UUID, join_id=None),
        _kind_body("effort", ANSWER_INTENT_ID),  # 32-hex is not the settings shape
        _kind_body("answer", JOIN_UUID),  # a UUID is not the answer intent shape
        _kind_body("model", "FREE TEXT"),
        _kind_body("model", "A" * 36),
        _kind_body("answer", "b" * 31),
        _kind_body("answer", "g" * 32),
        _kind_body("model", JOIN_UUID, stream_id=STREAM),
        _kind_body("answer", ANSWER_INTENT_ID, stream_id=STREAM),
        _kind_body("model", JOIN_UUID, extra="conversation content"),
        _kind_body("model", JOIN_UUID, confirmed_ms=-1),
        _kind_body("model", JOIN_UUID, ack_ms="1700000000020"),
        _kind_body("model", JOIN_UUID, confirmed_ms=1e20),
        _kind_body("model", JOIN_UUID, kind="cwd"),
        _valid_body(join_id=JOIN_UUID),  # join_id on an open (absent kind) receipt
        _valid_body(kind="open", join_id=JOIN_UUID),
        _valid_body(kind="model"),  # open shape with a non-open kind
        {k: v for k, v in _kind_body("answer", ANSWER_INTENT_ID).items() if k != "join_id"},
    ],
)
async def test_pick_answer_receipt_refuses_bad_kind_and_join_shapes(tmp_path, monkeypatch, body):
    """A wrong/missing join id, wrong kind or stray id field is a 422 that writes nothing."""
    from httpx import ASGITransport, AsyncClient

    monkeypatch.setattr(timing, "log_dir", lambda: tmp_path)
    app = _receipt_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(RECEIPT_PATH, json=body)
    assert response.status_code == 422, (body, response.status_code, response.text)
    await timing.flush()
    assert not (tmp_path / timing.LOG_NAME).exists()


@pytest.mark.asyncio
async def test_record_receipt_rechecks_join_id_by_kind(tmp_path, monkeypatch):
    """The logger re-validates the join id after pydantic, like every other id."""
    monkeypatch.setattr(timing, "log_dir", lambda: tmp_path)
    assert (
        timing.record_receipt({"kind": "model", "join_id": "bad", "session_id": SESSION}) is False
    )
    assert (
        timing.record_receipt({"kind": "answer", "join_id": JOIN_UUID, "session_id": SESSION})
        is False
    )
    assert (
        timing.record_receipt({"kind": "model", "join_id": ANSWER_INTENT_ID, "session_id": SESSION})
        is False
    )
    assert (
        timing.record_receipt({"kind": "model", "join_id": JOIN_UUID, "session_id": "bad"}) is False
    )
    assert (
        timing.record_receipt({"kind": "fast", "join_id": JOIN_UUID, "session_id": SESSION})
        is False
    )
    assert timing.record_receipt({"kind": "model", "session_id": SESSION}) is False
    await timing.flush()
    assert not (tmp_path / timing.LOG_NAME).exists()
    # A valid non-open row never carries a stray stream_id, even from a direct caller.
    assert (
        timing.record_receipt(
            {
                "kind": "answer",
                "join_id": ANSWER_INTENT_ID,
                "stream_id": STREAM,
                "session_id": SESSION,
                "click_ms": 10.0,
                "confirmed_ms": 30.0,
            }
        )
        is True
    )
    await timing.flush()
    [row] = [json.loads(line) for line in (tmp_path / timing.LOG_NAME).read_text().splitlines()]
    assert row["kind"] == "answer" and row["join_id"] == ANSWER_INTENT_ID
    assert row["e2e_ms"] == 20.0
    assert "stream_id" not in row


@pytest.mark.asyncio
async def test_receipt_records_host_load_and_ncpu_when_available(tmp_path, monkeypatch):
    """Host contention is a derived, server-side diagnostic sampled on the row."""
    monkeypatch.setattr(timing, "log_dir", lambda: tmp_path)
    monkeypatch.setattr(timing.os, "getloadavg", lambda: (3.14159, 2.5, 1.0))
    monkeypatch.setattr(timing.os, "cpu_count", lambda: 12)
    assert timing.record_receipt(_valid_body()) is True
    await timing.flush()
    [row] = [json.loads(line) for line in (tmp_path / timing.LOG_NAME).read_text().splitlines()]
    assert row["host_load"] == 3.14 and row["ncpu"] == 12
    # Never client-supplied: the body schema keeps refusing both keys.
    from pydantic import ValidationError

    from local_operator.server.routes import desktop_sessions as routes

    for key in ("host_load", "ncpu"):
        with pytest.raises(ValidationError):
            routes.OpenReceipt.model_validate(_valid_body(**{key: 1}))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "host_load", "ncpu"),
    [
        ("load_oserror", None, 4),
        ("load_missing", None, 4),
        ("no_cpu_count", 2.0, None),
        ("nonfinite_load", None, 4),
        ("negative_load", None, 4),
    ],
)
async def test_receipt_omits_host_contention_when_unavailable(
    tmp_path, monkeypatch, failure, host_load, ncpu
):
    """An OS error, a missing getloadavg or an unavailable cpu count still records the row."""

    def load_error():
        raise OSError("no load average")

    monkeypatch.setattr(timing, "log_dir", lambda: tmp_path)
    if failure == "load_oserror":
        monkeypatch.setattr(timing.os, "getloadavg", load_error)
        monkeypatch.setattr(timing.os, "cpu_count", lambda: 4)
    elif failure == "load_missing":
        monkeypatch.delattr(timing.os, "getloadavg", raising=False)
        monkeypatch.setattr(timing.os, "cpu_count", lambda: 4)
    elif failure == "no_cpu_count":
        monkeypatch.setattr(timing.os, "getloadavg", lambda: (2.0, 1.5, 1.0))
        monkeypatch.setattr(timing.os, "cpu_count", lambda: None)
    elif failure == "nonfinite_load":
        monkeypatch.setattr(timing.os, "getloadavg", lambda: (float("nan"), 0.0, 0.0))
        monkeypatch.setattr(timing.os, "cpu_count", lambda: 4)
    else:
        monkeypatch.setattr(timing.os, "getloadavg", lambda: (-2.0, 0.0, 0.0))
        monkeypatch.setattr(timing.os, "cpu_count", lambda: 4)
    assert timing.record_receipt(_valid_body()) is True
    await timing.flush()
    [row] = [json.loads(line) for line in (tmp_path / timing.LOG_NAME).read_text().splitlines()]
    assert row["op"] == "receipt" and row["stream_id"] == STREAM
    assert row.get("host_load") == host_load and ("host_load" in row) is (host_load is not None)
    assert row.get("ncpu") == ncpu and ("ncpu" in row) is (ncpu is not None)


def test_host_contention_helper_tolerates_cpu_count_oserror(monkeypatch):
    """A raising cpu_count drops only ``ncpu``; the load sample still lands."""

    def cpu_error():
        raise OSError("no cpu count")

    monkeypatch.setattr(timing.os, "getloadavg", lambda: (1.0, 1.0, 1.0))
    monkeypatch.setattr(timing.os, "cpu_count", cpu_error)
    assert timing._host_contention() == (1.0, None)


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


class _FakeGC:
    """Minimal stand-in for ``gc`` so idle-GC scheduler tests stay deterministic and fast."""

    def __init__(self) -> None:
        self.enabled = True
        self.thresholds = (4000, 15, 75)
        self.counts = [0, 0, 0]
        self.calls: list[int] = []
        self.callbacks: list[object] = []

    def isenabled(self) -> bool:
        return self.enabled

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def get_threshold(self) -> tuple[int, int, int]:
        return self.thresholds

    def get_count(self) -> tuple[int, int, int]:
        return (self.counts[0], self.counts[1], self.counts[2])

    def collect(self, generation: int = 2) -> int:
        self.calls.append(generation)
        if generation >= 2:
            self.counts[:] = [0, 0, 0]
        elif generation == 1:
            self.counts[0] = 0
            self.counts[1] = 0
            self.counts[2] += 1
        else:
            self.counts[0] = 0
            self.counts[1] += 1
        return 0


def _http_scope(
    method: str,
    path: str,
    *,
    route_path: str | None = None,
    query_string: bytes = b"",
) -> dict[str, object]:
    scope: dict[str, object] = {
        "type": "http",
        "method": method,
        "path": path,
        "query_string": query_string,
        "headers": [],
    }
    if route_path is not None:
        scope["route"] = SimpleNamespace(path=route_path)
    return scope


@pytest.mark.asyncio
async def test_background_session_posts_do_not_touch_gc_gate_or_wrap_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lease renewals (/watch) and background POSTs must pass through without resetting idle GC."""
    gc_policy.reset_for_tests()
    monkeypatch.setattr(timing, "_record", lambda *args, **kwargs: None)
    try:
        observed_send_wrapped: list[bool] = []
        observed_activity_in_app: list[tuple[int, float | None]] = []

        async def downstream(scope, receive, send):
            observed_send_wrapped.append(send is not raw_send)
            observed_activity_in_app.append(gc_policy.interaction_activity())
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"{}"})

        async def raw_send(message):
            return None

        middleware = timing.InteractionTiming(downstream)
        base = "/v1/desktop/sessions"
        background_requests = [
            ("POST", f"{base}/abc123/watch", b""),
            ("POST", f"{base}/abc123/warm", b""),
            ("POST", f"{base}/abc123/checkpoints/warm", b""),
            ("POST", f"{base}/abc123/seen", b""),
            ("POST", f"{base}/abc123/notified", b""),
            ("POST", f"{base}/draft", b""),
            ("POST", f"{base}/preview", b""),
            ("POST", f"{base}/abc123/profile-action-status", b""),
            # Unrelated path prefix that previously matched ``startswith(_BASE)``.
            ("POST", "/v1/desktop/sessions-foo/abc123/messages", b""),
            ("GET", "/v1/desktop/sessions-foo/abc123/events", b"open_frame=1"),
            ("GET", f"{base}/abc123/events", b"live=1"),
            ("GET", f"{base}//events", b"open_frame=1"),
            ("POST", f"{base}//messages", b""),
        ]

        # 1. While idle from process start, none of these touch interaction_activity().
        assert gc_policy.interaction_activity() == (0, None)
        for method, path, query in background_requests:
            await middleware(_http_scope(method, path, query_string=query), AsyncMock(), raw_send)
        assert gc_policy.interaction_activity() == (0, None)
        assert all(not wrapped for wrapped in observed_send_wrapped)
        assert all(act == (0, None) for act in observed_activity_in_app)

        # 2. After a real interaction, background POSTs must NOT reset
        # ``seconds_since_last_interaction``.
        await middleware(
            _http_scope(
                "POST",
                f"{base}/abc123/messages",
                route_path=f"{base}/{{session_id}}/messages",
            ),
            AsyncMock(),
            raw_send,
        )
        in_flight, _ = gc_policy.interaction_activity()
        assert in_flight == 0
        recorded_last = gc_policy._last_interaction_at
        assert recorded_last is not None
        await asyncio.sleep(0.03)
        _, idle_before = gc_policy.interaction_activity()
        assert idle_before is not None and idle_before >= 0.025

        observed_send_wrapped.clear()
        for method, path, query in background_requests:
            await middleware(_http_scope(method, path, query_string=query), AsyncMock(), raw_send)

        in_flight_after, idle_after = gc_policy.interaction_activity()
        assert in_flight_after == 0
        assert gc_policy._last_interaction_at == recorded_last
        assert idle_after is not None and idle_after >= idle_before
        assert all(not wrapped for wrapped in observed_send_wrapped)
    finally:
        gc_policy.reset_for_tests()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "path", "route_path", "query", "expected_op"),
    [
        ("POST", "/v1/desktop/sessions", "/v1/desktop/sessions", b"", "create"),
        (
            "POST",
            "/v1/desktop/sessions/abc123/messages",
            "/v1/desktop/sessions/{session_id}/messages",
            b"",
            "send",
        ),
        (
            "POST",
            "/v1/desktop/sessions/abc123/answers",
            "/v1/desktop/sessions/{session_id}/answers",
            b"",
            "answer",
        ),
        (
            "POST",
            "/v1/desktop/sessions/abc123/answers/batch",
            "/v1/desktop/sessions/{session_id}/answers/batch",
            b"",
            None,
        ),
        (
            "POST",
            "/v1/desktop/sessions/abc123/commands",
            "/v1/desktop/sessions/{session_id}/commands",
            b"",
            None,
        ),
        (
            "POST",
            "/v1/desktop/sessions/abc123/settings-intents",
            "/v1/desktop/sessions/{session_id}/settings-intents",
            b"",
            None,
        ),
        (
            "GET",
            "/v1/desktop/sessions/abc123/events",
            "/v1/desktop/sessions/{session_id}/events",
            b"open_frame=1",
            "switch",
        ),
        (
            "GET",
            "/v1/desktop/sessions/abc123/events",
            "/v1/desktop/sessions/{session_id}/events",
            b"condensed=1",
            "switch",
        ),
    ],
)
async def test_every_interactive_route_gates_gc_across_success_error_and_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
    route_path: str,
    query: bytes,
    expected_op: str | None,
) -> None:
    """Every tracked interactive endpoint increments in_flight and resets on all exits."""
    gc_policy.reset_for_tests()
    monkeypatch.setattr(timing, "log_dir", lambda: tmp_path)
    try:
        for outcome in ("ok", "error", "cancel"):
            gc_policy.reset_for_tests()
            seen_in_flight: list[int] = []
            entered = asyncio.Event()
            release = asyncio.Event()

            async def downstream(scope, receive, send):
                seen_in_flight.append(gc_policy.interaction_activity()[0])
                entered.set()
                if outcome == "error":
                    raise RuntimeError("boom")
                if outcome == "cancel":
                    await release.wait()
                await send({"type": "http.response.start", "status": 200, "headers": []})
                if method == "GET":
                    timing.painted(scope)
                await send({"type": "http.response.body", "body": b"{}"})

            middleware = timing.InteractionTiming(downstream)
            scope = _http_scope(method, path, route_path=route_path, query_string=query)

            if outcome == "ok":
                await middleware(scope, AsyncMock(), AsyncMock())
            elif outcome == "error":
                with pytest.raises(RuntimeError, match="boom"):
                    await middleware(scope, AsyncMock(), AsyncMock())
            else:
                task = asyncio.create_task(middleware(scope, AsyncMock(), AsyncMock()))
                await entered.wait()
                assert gc_policy.interaction_activity()[0] == 1
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

            assert seen_in_flight == [1], (method, path, outcome)
            in_flight, idle_s = gc_policy.interaction_activity()
            assert in_flight == 0, (method, path, outcome)
            assert idle_s is not None and idle_s < 5.0

        await timing.flush()
        log_file = tmp_path / timing.LOG_NAME
        if expected_op is None:
            assert not log_file.exists(), "untracked interactive route must not log undocumented op"
        else:
            rows = [json.loads(line) for line in log_file.read_text().splitlines()]
            assert [(r["op"], r["status"]) for r in rows] == [
                (expected_op, 200),
                (expected_op, 500),
                (expected_op, 499),
            ]
    finally:
        gc_policy.reset_for_tests()


@pytest.mark.asyncio
async def test_periodic_watch_posts_do_not_block_idle_gc_while_interactive_requests_do(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """End-to-end gate: periodic /watch lets forced=no Gen-2 run; messages/opens defer it."""
    gc_policy.reset_for_tests()
    fake = _FakeGC()
    monkeypatch.setattr(gc_policy, "gc", fake)
    monkeypatch.setattr(timing, "_record", lambda *args, **kwargs: None)

    gate_entered = asyncio.Event()
    gate_release = asyncio.Event()

    async def app(scope, receive, send):
        if scope.get("hold"):
            gate_entered.set()
            await gate_release.wait()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        if scope["method"] == "GET":
            timing.painted(scope)
        await send({"type": "http.response.body", "body": b"{}"})

    middleware = timing.InteractionTiming(app)
    base = "/v1/desktop/sessions"
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-idle-gc-gate")
    try:
        # Quiet window = 120 ms, defer cap = 60 s (so forced=yes cannot fire during this test).
        assert gc_policy.install_serve_idle_gc(
            executor, poll_s=0.005, quiet_s=0.12, defer_cap_s=60.0
        )

        # Phase 1: An active interactive POST .../messages DOES defer an overdue Gen-2 sweep.
        with caplog.at_level(logging.WARNING, logger="local_operator.gc_policy"):
            msg_scope = _http_scope(
                "POST",
                f"{base}/sess-1/messages",
                route_path=f"{base}/{{session_id}}/messages",
            )
            msg_scope["hold"] = True
            in_flight_msg = asyncio.create_task(middleware(msg_scope, AsyncMock(), AsyncMock()))
            await gate_entered.wait()
            fake.counts[:] = [0, 0, 76]  # overdue Gen-2
            deadline = time.monotonic() + 2.0
            while not any("gen-2 sweep deferred" in r.getMessage() for r in caplog.records):
                assert time.monotonic() < deadline
                await asyncio.sleep(0.005)
            await asyncio.sleep(0.04)
            assert 2 not in fake.calls, "Gen-2 ran while interactive POST /messages was in flight"
            gate_release.set()
            await in_flight_msg

            # Phase 2: While waiting for quiet_s (120 ms), fire periodic POST .../watch
            # every 20 ms (6x faster than quiet_s) — mirroring Desktop's 15s watch vs 20s quiet_s.
            # Because /watch does NOT reset the idle-GC gate, Gen-2 must complete cleanly
            # with forced=no instead of stalling until defer_cap_s.
            watch_deadline = time.monotonic() + 2.0
            watch_count = 0
            while 2 not in fake.calls:
                assert (
                    time.monotonic() < watch_deadline
                ), f"periodic /watch blocked Gen-2 sweep after {watch_count} watch POSTs"
                await middleware(
                    _http_scope(
                        "POST",
                        f"{base}/sess-1/watch",
                        route_path=f"{base}/{{session_id}}/watch",
                    ),
                    AsyncMock(),
                    AsyncMock(),
                )
                watch_count += 1
                await asyncio.sleep(0.02)
            assert watch_count >= 2
            done_deadline = time.monotonic() + 2.0
            while not any(
                "gen-2 sweep completed" in r.getMessage() and "forced=no" in r.getMessage()
                for r in caplog.records
            ):
                assert time.monotonic() < done_deadline
                await asyncio.sleep(0.005)

            # Phase 3: An active first-paint GET .../events?open_frame=1 DOES defer Gen-2 too.
            caplog.clear()
            fake.calls.clear()
            gate_entered.clear()
            gate_release.clear()
            open_scope = _http_scope(
                "GET",
                f"{base}/sess-1/events",
                route_path=f"{base}/{{session_id}}/events",
                query_string=b"open_frame=1",
            )
            open_scope["hold"] = True
            in_flight_open = asyncio.create_task(middleware(open_scope, AsyncMock(), AsyncMock()))
            await gate_entered.wait()
            fake.counts[:] = [0, 0, 76]
            defer_deadline = time.monotonic() + 2.0
            while not any("gen-2 sweep deferred" in r.getMessage() for r in caplog.records):
                assert time.monotonic() < defer_deadline
                await asyncio.sleep(0.005)
            await asyncio.sleep(0.04)
            assert 2 not in fake.calls, "Gen-2 ran while GET /events?open_frame=1 was in flight"
            gate_release.set()
            await in_flight_open
            finish_deadline = time.monotonic() + 2.0
            while 2 not in fake.calls:
                assert time.monotonic() < finish_deadline
                await asyncio.sleep(0.005)
            assert any(
                "gen-2 sweep completed" in r.getMessage() and "forced=no" in r.getMessage()
                for r in caplog.records
            )
            assert not any("forced=yes" in r.getMessage() for r in caplog.records)
    finally:
        gate_release.set()
        gc_policy.stop_serve_idle_gc(timeout=2.0)
        executor.shutdown(wait=True)
        gc_policy.reset_for_tests()
