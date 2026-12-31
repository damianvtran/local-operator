"""Only the first usable paint and classified interactions produce timing records."""

import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from local_operator.server import interaction_timing as timing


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
