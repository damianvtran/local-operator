"""Cloud operations cannot migrate between login incarnations while suspended."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from local_operator.remote_compute.cloud_client import (
    CloudComputeClient,
    CloudSessionPage,
    CloudSessionSummary,
    CloudStreamEvent,
)
from local_operator.remote_compute.errors import RemoteComputeError
from local_operator.server.routes import desktop_cloud_sessions as bff
from local_operator.server.utils import cloud_facade as cf
from local_operator.tunnels.errors import LoginRequired


class Origin:
    def __init__(self) -> None:
        self.a = cf.CloudLogin(1, "a", "first", "https://api.radienthq.com")
        self.b = cf.CloudLogin(1, "b", "second", self.a.api_url)
        self.login: cf.CloudLogin | None = self.a
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = asyncio.Event()
        self.calls: list[str] = []
        self.row = CloudSessionSummary.from_dict(
            {"session_id": "old", "title": "A title", "status": "running", "pinned": True}
        )

    async def delay(self) -> None:
        self.entered.set()
        await self.release.wait()

    async def switch(self) -> None:
        await asyncio.wait_for(self.entered.wait(), timeout=5)
        self.login = None
        self.login = self.b
        self.release.set()

    async def get_session(self, sid: str) -> dict[str, Any]:
        self.calls.append("detail")
        return self.row.to_dict()

    async def history(self, sid: str, **kw: Any) -> dict[str, Any]:
        await self.delay()
        return {"messages": [{"id": "m", "role": "assistant", "text": "A text"}]}

    async def steer(self, sid: str, text: str, **kw: Any) -> dict[str, Any]:
        self.calls.append("steer")
        await self.delay()
        return {"command_id": "A command"}

    async def stream(self, sid: str, **kw: Any):
        await self.delay()
        yield CloudStreamEvent(event="message_delta", data={"text": "A text"})

    async def patch_session(self, sid: str, **kw: Any) -> None:
        await self.delay()

    async def list_sessions(self, **kw: Any) -> CloudSessionPage:
        return CloudSessionPage([self.row])

    async def __aenter__(self) -> Origin:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        self.closed.set()


@pytest.fixture
def origin(monkeypatch: pytest.MonkeyPatch) -> Origin:
    server = Origin()
    monkeypatch.setattr(bff, "cloud_login", lambda: server.login)
    monkeypatch.setattr(cf, "cloud_login", lambda: server.login)
    monkeypatch.setattr(cf.CloudLogin, "client", lambda self: server)
    return server


@pytest.mark.asyncio
async def test_pending_command_and_stale_renderer_never_rebind(origin: Origin) -> None:
    task = asyncio.create_task(bff.proxy_cloud_prompt("cloud:old", "A prompt"))
    await origin.switch()
    response = await task
    assert response.status_code == 401 and b"A command" not in bytes(response.body)
    assert origin.calls == ["detail", "steer"]
    # The next call is made after B has already signed in. It must not dispatch
    # a retained tab's intent with B, even though B reused A's numeric row id.
    response = await bff.proxy_cloud_prompt("cloud:old", "A prompt")
    assert response.status_code == 401 and origin.calls == ["detail", "steer"]
    mismatch = await bff.proxy_cloud_prompt("cloud:unknown", "private")
    assert mismatch.status_code == 401 and origin.calls == ["detail", "steer", "detail"]


@pytest.mark.asyncio
async def test_upload_pins_before_reading_any_body(origin: Origin) -> None:
    async def body():
        await origin.delay()
        return {"path": "draft.txt", "content_base64": "YQ=="}

    request: Any = SimpleNamespace(headers={}, json=body)
    task = asyncio.create_task(bff.cloud_session_upload_file("cloud:old", request))
    await origin.switch()
    assert (await task).status_code == 401 and not origin.calls


@pytest.mark.asyncio
async def test_bff_stream_drops_queued_frame_on_switch(origin: Origin) -> None:
    response = await bff.cloud_session_stream("old")
    events = response.body_iterator
    assert await anext(events) == ": connected\n\n"
    await origin.switch()
    data = "".join([event async for event in events])
    assert "login_required" in data and "A text" not in data and origin.closed.is_set()


@pytest.mark.asyncio
async def test_switch_while_acquiring_headers_never_dispatches(monkeypatch) -> None:
    origin = Origin()
    monkeypatch.setattr(cf, "cloud_login", lambda: origin.login)
    requests = []

    def handle(request):
        requests.append(request.method)
        return httpx.Response(200, json={})

    async def headers():
        await origin.delay()
        return {}

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        client = CloudComputeClient(http, login_guard=origin.a.require_current)
        monkeypatch.setattr(client, "_headers", headers)
        task = asyncio.create_task(client.steer("old", "private"))
        await origin.switch()
        with pytest.raises(LoginRequired):
            await task
    assert not requests


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["prompt", "mirror", "stream", "hydrate", "failure"])
async def test_viewer_expires_across_suspended_operations(origin: Origin, path: str, monkeypatch):
    emitted: list[Any] = []
    viewer = cf.CloudSessionFacade("old", summary=origin.row)
    holder = viewer.conversation_name_state
    if path == "stream":
        viewer.subscribe(emitted.append)
        task = viewer._pump_task
        assert task is not None
    else:
        viewer._handlers.append(emitted.append)
        if path == "failure":

            async def failure(*args, **kwargs):
                await origin.delay()
                raise RemoteComputeError("unavailable", status=503)

            monkeypatch.setattr(origin, "history", failure)
        if path == "prompt":
            task = asyncio.create_task(viewer.prompt("A text"))
        elif path == "mirror":
            task = asyncio.create_task(viewer._poll_mirror_once())
        else:
            task = asyncio.create_task(viewer.hydrate())
    await origin.switch()
    if path in ("mirror", "stream"):
        await asyncio.wait_for(task, timeout=5)
    else:
        with pytest.raises((LoginRequired, RemoteComputeError)):
            await task
    assert viewer._closed and not viewer._handlers and not emitted
    assert not holder.text and not viewer.conversation_name and not viewer.history()
    assert viewer.summary is None and not viewer.is_streaming
    await asyncio.wait_for(origin.closed.wait(), timeout=5)


@pytest.mark.asyncio
async def test_stale_pin_never_installs_a_rollback_over_b(origin: Origin) -> None:
    from local_operator.tui.app import OperatorApp

    cache = cf.cloud_listing_cache()
    assert (await cache.alist())[0] == [origin.row]
    paints = []
    sidebar = SimpleNamespace(set_pins=lambda pins, **kw: paints.append(pins))
    host: Any = SimpleNamespace(_system_notice=lambda *args: None)
    task = asyncio.create_task(OperatorApp._toggle_cloud_pin(host, "cloud:old", sidebar))
    await origin.switch()
    paints.append(["cloud:new"])
    await task
    assert paints == [[], ["cloud:new"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["switch", "logout", "relogin", "unavailable"])
async def test_warm_search_rechecks_login_after_filtering(origin, monkeypatch, change):
    from dataclasses import replace
    from unittest.mock import AsyncMock

    from fastapi import FastAPI

    from local_operator.server.desktop import require_desktop
    from local_operator.server.routes import desktop_sessions

    async def desktop_fixture() -> None:
        pass

    app = FastAPI()
    app.include_router(desktop_sessions.router)
    app.dependency_overrides[require_desktop] = desktop_fixture
    prefix = [
        dict(id=kind, locality=kind, name="title", mtime=1.0, pinned=False, archived=False, rank=0)
        for kind in ("local", "remote")
    ]
    app.state.desktop_sessions = SimpleNamespace(search=AsyncMock(return_value=prefix))
    origin.row = replace(origin.row, conversation_activity_at="2026-12-31T13:15:00Z")
    cache = cf.cloud_listing_cache()
    assert await cache.alist(force=True) == ([origin.row], False)
    list_again = AsyncMock(side_effect=AssertionError("expected warm cache"))
    monkeypatch.setattr(origin, "list_sessions", list_again)
    original_filter = cache._filter
    observed = []

    def unavailable():
        raise OSError("identity unavailable")

    def filter_then_switch(*args):
        matches = original_filter(*args)
        observed.extend(matches)
        if change == "unavailable":
            monkeypatch.setattr(cache, "selected_login", unavailable)
        elif change == "relogin":
            origin.login = replace(origin.a, incarnation="new")
        else:
            origin.login = origin.b if change == "switch" else None
        return matches

    monkeypatch.setattr(cache, "_filter", filter_then_switch)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        response = await client.get("/v1/desktop/sessions/search?q=title&include_peers=true")
    assert response.status_code == 200
    assert observed == [origin.row]
    list_again.assert_not_called()
    hits = response.json()["result"]["sessions"]
    assert [row["id"] for row in hits] == ["local", "remote"]
    assert all("conversation_activity_at" not in row for row in hits)


@pytest.mark.asyncio
async def test_expired_search_hit_survives_pending_refresh_and_cancelled_miss(origin, monkeypatch):
    cache = cf.cloud_listing_cache()
    assert await cache.alist() == ([origin.row], False)
    listing = cache._listing
    assert listing is not None
    listing.checked_at -= 60
    started = threading.Event()
    release = threading.Event()
    calls = 0

    async def held(**kw):
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(timeout=5)
        raise RemoteComputeError("unavailable", status=503)

    monkeypatch.setattr(origin, "list_sessions", held)
    miss = asyncio.create_task(cache.alist(query="unknown"))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        assert await cache.alist(query="cloud:old") == ([origin.row], True)
        miss.cancel()
        with pytest.raises(asyncio.CancelledError):
            await miss
        assert await cache.alist(query="title") == ([origin.row], True)
        assert listing.refresh is not None and not listing.refresh.done()
    finally:
        release.set()
    await asyncio.wrap_future(listing.refresh)
    assert calls == 1 and cache.snapshot() == ([origin.row], True)


@pytest.mark.asyncio
async def test_picker_reuses_pin_replacement_and_cold_exact_search(origin: Origin, monkeypatch):
    cache = cf.cloud_listing_cache()
    started = threading.Event()
    release = threading.Event()

    async def held(**kw):
        started.set()
        assert release.wait(timeout=5)
        return CloudSessionPage([origin.row])

    monkeypatch.setattr(origin, "list_sessions", held)
    search = asyncio.create_task(cache.alist(query="cloud:old"))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        assert cache.list_sync() == ([], True)
    finally:
        release.set()
    assert await search == ([origin.row], False)
    started.clear()
    release.clear()
    picker = asyncio.create_task(cache.alist(force=True))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        cache.set_pinned(origin.a, "old", False)
    finally:
        release.set()
    rows, _ = await picker
    assert len(rows) == 1 and rows[0].session_id == "old" and not rows[0].pinned
