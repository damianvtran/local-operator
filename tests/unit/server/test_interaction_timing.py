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
