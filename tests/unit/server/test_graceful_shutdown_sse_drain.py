"""Regression tests for bounded uvicorn graceful shutdown & SSE stream drain.

Covers the Python 3.12+ ``asyncio.Server.wait_closed()`` + ``ListenerOwner`` dup
FD + open SSE deadlock (Phase 17A):

1. ``DesktopFeed.begin_shutdown()`` / ``close()`` immediately wake active
   ``events()`` consumers cleanly without emitting a bogus overflow ``gap``
   frame (including full bounded queues and pending ``_baseline_ready``).
2. ``DesktopSessions.close_streams()`` immediately unblocks active
   ``DesktopSessionBridge.events()`` consumers without arming dwells, without
   stalling on ``refresh_watch()``, and strictly without harming detached
   session runtime daemons.
3. ``cloud_session_stream`` exits cleanly and closes its upstream client when
   ``app.state.server_shutting_down`` is set.
4. ``EventBroker.close()`` unblocks even a full-queue subscriber immediately.
5. ``MobileDaemon.begin_shutdown()`` finishes open ``SessionEventResponse`` SSE
   streams cleanly.
6. All server entry points (``cli.py`` direct + reload, ``mobile/service.py``,
   ``browser_bridge/daemon.py``) configure a bounded ``timeout_graceful_shutdown``.
7. ``build_graceful_uvicorn_server`` closes ``ListenerOwner.socket`` and drains
   SSE streams BEFORE ``super().shutdown()`` runs.
8. Real subprocess end-to-end proof: a real ``lop serve`` subprocess with an
   open ``GET /v1/desktop/events`` SSE connection (client keeping TCP open)
   exits 0 within < 2.0 s on a single ``SIGTERM``, closes the SSE stream cleanly
   within < 1.5 s, and immediately refuses new TCP connects (``ECONNREFUSED``).
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import time
from collections.abc import AsyncIterator, MutableMapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest

from local_operator import cli
from local_operator.browser_bridge import daemon as browser_bridge_daemon
from local_operator.mobile import daemon as mobile_daemon
from local_operator.mobile import service as mobile_service
from local_operator.server import shutdown as serve_shutdown
from local_operator.server.routes import desktop_cloud_sessions as cloud_routes
from local_operator.server.utils.desktop_feed import DesktopFeed
from local_operator.server.utils.desktop_sessions import (
    DesktopSessionBridge,
    DesktopSessions,
)
from local_operator.server.utils.event_broker import EventBroker
from local_operator.server.utils.sse import EventName
from local_operator.service_handoff import ListenerOwner


@pytest.mark.asyncio
async def test_desktop_feed_begin_shutdown_and_close_unblock_events_without_gap(
    tmp_path: Path,
) -> None:
    """``DesktopFeed.begin_shutdown()`` / ``close()`` wake ``events()`` with no ``gap``."""
    feed = DesktopFeed(tmp_path)
    sub = feed.subscribe()
    received: list[dict[str, Any]] = []
    open_seen = asyncio.Event()

    async def consume() -> None:
        async for frame in feed.events(sub):
            received.append(frame)
            if frame.get("type") == "open":
                open_seen.set()

    consumer = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(open_seen.wait(), timeout=2.0)
        feed.begin_shutdown()
        await asyncio.wait_for(consumer, timeout=1.0)
        assert [f["type"] for f in received] == ["open"]
        assert feed.subscribers == {}
    finally:
        if not consumer.done():
            consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)
        await feed.close()


@pytest.mark.asyncio
async def test_desktop_feed_begin_shutdown_evicts_full_queue_and_unblocks_baseline(
    tmp_path: Path,
) -> None:
    """Bounded full subscriber queues never raise ``QueueFull``; pending baselines unblock."""
    feed = DesktopFeed(tmp_path)
    sub = feed.subscribe()
    # Replace with a bounded queue already at capacity to prove eviction works.
    sub.queue = asyncio.Queue(maxsize=1)
    sub.queue.put_nowait({"type": "stale", "payload": {}})
    sub.queued_sizes.append(16)
    sub.queued_bytes = 16
    # Also simulate a pending first-connection baseline handshake.
    pending_baseline: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    feed._baseline_ready = pending_baseline

    try:
        feed.begin_shutdown()
        assert pending_baseline.done() and not pending_baseline.cancelled()
        # Consumer loop exits cleanly without emitting a bogus overflow gap frame.
        frames: list[dict[str, Any]] = []
        async for frame in feed.events(sub):
            frames.append(frame)
        assert frames == []
    finally:
        await feed.close()


@pytest.mark.asyncio
async def test_desktop_sessions_close_streams_unblocks_events_without_disturbing_runtime(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """``DesktopSessions.close_streams()`` ends SSE cleanly without harming session runtimes."""
    pool = DesktopSessions(tmp_path)
    session_id = "shutdown-test-sess"
    bridge = DesktopSessionBridge(tmp_path, session_id, str(tmp_path))

    runtime_stop_called = False
    watch_rpc_called = False

    class FakeRemote:
        is_cold = False
        verified_at = 1.0
        inline_ui_provider_login_capable = False
        inline_ui_image_grid_capable = False

        async def update_desktop_watch(self, *, visible: bool, can_notify: bool) -> None:
            nonlocal watch_rpc_called
            watch_rpc_called = True
            await asyncio.sleep(5.0)

        async def close(self) -> None:
            nonlocal runtime_stop_called
            runtime_stop_called = True

    bridge.remote = FakeRemote()  # type: ignore[assignment]

    async def fake_snapshot(*_args: Any, on_capture: Any = None, **_kwargs: Any) -> dict[str, Any]:
        if callable(on_capture):
            on_capture(bridge.sequence)
        return {
            "session_id": session_id,
            "epoch": bridge.epoch,
            "seq": bridge.sequence,
            "type": "snapshot",
            "payload": {"cold": False},
        }

    bridge.snapshot = fake_snapshot  # type: ignore[method-assign]
    bridge.users = 1
    pool.bridges[session_id] = bridge

    sub = bridge.subscribe()
    received: list[dict[str, Any]] = []
    snapshot_seen = asyncio.Event()

    async def consume() -> None:
        async for frame in bridge.events(sub, epoch=None, after_seq=0):
            received.append(frame)
            if frame.get("type") == "snapshot":
                snapshot_seen.set()

    with caplog.at_level(logging.WARNING, logger="local_operator.server.utils.desktop_sessions"):
        consumer = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(snapshot_seen.wait(), timeout=2.0)
            disconnected = pool.close_streams()
            assert disconnected == 1
            await asyncio.wait_for(consumer, timeout=1.0)
            # Release under server shutdown must return immediately without stalling
            # on owner-connection disposal.
            await asyncio.wait_for(bridge.release(), timeout=0.5)
        finally:
            if not consumer.done():
                consumer.cancel()
                await asyncio.gather(consumer, return_exceptions=True)

    assert [f["type"] for f in received] == ["open", "snapshot"]
    assert not any(f.get("type") == "gap" for f in received)
    assert not watch_rpc_called, "shutdown stream drain must skip the 5 s watch-ack RPC"
    assert not runtime_stop_called, "close_streams must never disturb detached session runtimes"
    assert not bridge.dwelling, "shutdown must never arm a reconnect dwell timer"
    assert any(
        "server shutdown" in rec.getMessage() for rec in caplog.records
    ), "stream end log must report 'server shutdown', not 'subscriber overflow'"
    assert not any("subscriber overflow" in rec.getMessage() for rec in caplog.records)

    # Clean up the pool in teardown (lifespan.shutdown path).
    pool.bridges.clear()
    await pool.close()


@pytest.mark.asyncio
async def test_desktop_sessions_subscribe_after_close_streams_skips_dwell_and_watch(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Subscribing after ``pool.close_streams()`` inherits shutdown state cleanly (M-2)."""
    pool = DesktopSessions(tmp_path)
    session_id = "shutdown-race-sess"
    bridge = DesktopSessionBridge(tmp_path, session_id, str(tmp_path))

    watch_rpc_called = False

    class FakeRemote:
        is_cold = False
        verified_at = 1.0
        inline_ui_provider_login_capable = False
        inline_ui_image_grid_capable = False

        async def update_desktop_watch(self, *, visible: bool, can_notify: bool) -> None:
            nonlocal watch_rpc_called
            watch_rpc_called = True

    bridge.remote = FakeRemote()  # type: ignore[assignment]
    pool.bridges[session_id] = bridge

    assert pool.close_streams() == 0
    sub = bridge.subscribe()
    assert sub.server_shutdown is True

    received: list[dict[str, Any]] = []
    with caplog.at_level(logging.WARNING, logger="local_operator.server.utils.desktop_sessions"):
        async for frame in bridge.events(sub, epoch=None, after_seq=0):
            received.append(frame)

    assert received == []
    assert not bridge.dwelling, "subscribe after close_streams must never arm reconnect dwell"
    assert bridge._dwell_tasks == {}
    assert not watch_rpc_called, "subscribe after close_streams must skip refresh_watch RPC"
    assert any("server shutdown" in rec.getMessage() for rec in caplog.records)
    assert not any("client disconnect" in rec.getMessage() for rec in caplog.records)
    assert not any("subscriber overflow" in rec.getMessage() for rec in caplog.records)

    pool.bridges.clear()
    await pool.close()


@pytest.mark.asyncio
async def test_cloud_session_stream_exits_cleanly_on_server_shutdown_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``cloud_session_stream`` exits immediately when ``server_shutting_down`` fires."""
    app = SimpleNamespace(state=SimpleNamespace())
    request = SimpleNamespace(app=app)
    shutdown_event = serve_shutdown.shutdown_event_for(app)

    producer_cancelled = asyncio.Event()
    client_closed = asyncio.Event()

    class FakeCloudClient:
        async def stream(self, _bare: str) -> AsyncIterator[Any]:
            try:
                await asyncio.Event().wait()
                yield None  # pragma: no cover — never reached
            except asyncio.CancelledError:
                producer_cancelled.set()
                raise

        async def aclose(self) -> None:
            client_closed.set()

    fake_login = SimpleNamespace(client=lambda: FakeCloudClient())

    async def fake_require_login(_expected: Any = None) -> Any:
        return fake_login

    monkeypatch.setattr(cloud_routes, "_require_login_offloop", fake_require_login)
    monkeypatch.setattr(
        cloud_routes,
        "cloud_listing_cache",
        lambda: SimpleNamespace(needs_owner_read=lambda *_a, **_kw: False),
    )

    response = await cloud_routes.cloud_session_stream("cloud:sess-abc", request=cast(Any, request))
    chunks: list[Any] = []
    connected = asyncio.Event()

    async def drain() -> None:
        async for chunk in response.body_iterator:
            chunks.append(chunk)
            if ": connected" in str(chunk):
                connected.set()

    task = asyncio.create_task(drain())
    try:
        await asyncio.wait_for(connected.wait(), timeout=2.0)
        shutdown_event.set()
        await asyncio.wait_for(task, timeout=1.0)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    assert producer_cancelled.is_set()
    assert client_closed.is_set()
    assert any(": connected" in str(c) for c in chunks)


@pytest.mark.asyncio
async def test_cloud_session_stream_pre_set_shutdown_skips_client_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-set shutdown makes ``cloud_session_stream`` skip client creation (m-2)."""
    app = SimpleNamespace(state=SimpleNamespace())
    request = SimpleNamespace(app=app)
    serve_shutdown.shutdown_event_for(app).set()

    client_factory = MagicMock()
    fake_login = SimpleNamespace(client=client_factory)

    async def fake_require_login(_expected: Any = None) -> Any:
        return fake_login

    monkeypatch.setattr(cloud_routes, "_require_login_offloop", fake_require_login)
    monkeypatch.setattr(
        cloud_routes,
        "cloud_listing_cache",
        lambda: SimpleNamespace(needs_owner_read=lambda *_a, **_kw: False),
    )

    response = await cloud_routes.cloud_session_stream(
        "cloud:sess-pre-closed", request=cast(Any, request)
    )
    chunks = [chunk async for chunk in response.body_iterator]
    assert chunks == []
    client_factory.assert_not_called()


@pytest.mark.asyncio
async def test_event_broker_close_unblocks_full_queue_subscriber() -> None:
    """``EventBroker.close()`` wakes a subscriber immediately even when its queue is full."""
    broker = EventBroker(subscriber_queue=2)
    sub = broker.subscribe("job:full")
    broker.publish("job:full", EventName.NOTICE, {"n": 1})
    broker.publish("job:full", EventName.NOTICE, {"n": 2})
    broker.close()
    assert await asyncio.wait_for(sub.get(timeout=5.0), timeout=0.5) is None
    assert sub.is_closed is True


@pytest.mark.asyncio
async def test_mobile_daemon_begin_shutdown_closes_sse_stream_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``MobileDaemon.begin_shutdown()`` cleanly terminates open ``SessionEventResponse`` SSE."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = mobile_daemon.MobileDaemon(port=0, password="test-password", dial_registrants=False)
    app = mobile_daemon.build_app(daemon)

    sent: list[MutableMapping[str, Any]] = []
    first_body_seen = asyncio.Event()

    async def send(message: MutableMapping[str, Any]) -> None:
        sent.append(message)
        if message["type"] == "http.response.body" and message.get("body"):
            first_body_seen.set()

    # Keep receive parked (simulating a client that keeps the HTTP socket open).
    never_disconnect = asyncio.Event()

    async def receive() -> dict[str, Any]:
        await never_disconnect.wait()
        return {"type": "http.disconnect"}

    # Mint a valid auth cookie matching MobileDaemon's password.
    from local_operator.mobile.auth import COOKIE_NAME, sign_cookie

    cookie = f"{COOKIE_NAME}={sign_cookie('test-password')}".encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/api/sessions/events",
        "raw_path": b"/api/sessions/events",
        "query_string": b"",
        "headers": [(b"cookie", cookie), (b"host", b"127.0.0.1:4098")],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 4098),
    }

    req_task = asyncio.create_task(app(scope, receive, send))
    try:
        await asyncio.wait_for(first_body_seen.wait(), timeout=2.0)
        assert len(daemon.table.list_subscribers) == 1
        daemon.begin_shutdown()
        await asyncio.wait_for(req_task, timeout=1.0)
    finally:
        if not req_task.done():
            req_task.cancel()
            await asyncio.gather(req_task, return_exceptions=True)

    assert any(m["type"] == "http.response.start" and m["status"] == 200 for m in sent)
    assert sent[-1]["type"] == "http.response.body"
    assert sent[-1].get("more_body") is False
    assert len(daemon.table.list_subscribers) == 0


@pytest.mark.asyncio
async def test_mobile_session_event_response_pre_set_shutdown_emits_valid_asgi_framing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-set ``shutdown_event`` emits start+empty body without starting the stream (M-3)."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = mobile_daemon.MobileDaemon(port=0, password="test-password", dial_registrants=False)
    app = mobile_daemon.build_app(daemon)
    daemon.begin_shutdown()

    completed: list[tuple[str, Any, Any]] = []

    async def checkpointing_send(message: MutableMapping[str, Any]) -> None:
        await asyncio.sleep(0)
        completed.append((str(message["type"]), message.get("status"), message.get("more_body")))

    never_disconnect = asyncio.Event()

    async def receive() -> dict[str, Any]:
        await never_disconnect.wait()
        return {"type": "http.disconnect"}

    from local_operator.mobile.auth import COOKIE_NAME, sign_cookie

    cookie = f"{COOKIE_NAME}={sign_cookie('test-password')}".encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/api/sessions/events",
        "raw_path": b"/api/sessions/events",
        "query_string": b"",
        "headers": [(b"cookie", cookie), (b"host", b"127.0.0.1:4098")],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 4098),
    }

    await asyncio.wait_for(app(scope, receive, checkpointing_send), timeout=1.0)
    assert completed == [
        ("http.response.start", 200, None),
        ("http.response.body", None, False),
    ]
    assert len(daemon.table.list_subscribers) == 0


@pytest.mark.asyncio
async def test_mobile_session_event_response_cancel_during_response_start_preserves_asgi_framing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling ``http.response.start`` during shutdown preserves valid ASGI framing (M-3)."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = mobile_daemon.MobileDaemon(port=0, password="test-password", dial_registrants=False)
    app = mobile_daemon.build_app(daemon)

    start_entered = asyncio.Event()
    completed: list[tuple[str, Any, Any]] = []
    first_start_blocked = True

    async def blocking_start_send(message: MutableMapping[str, Any]) -> None:
        nonlocal first_start_blocked
        if message["type"] == "http.response.start" and first_start_blocked:
            first_start_blocked = False
            start_entered.set()
            # Suspend BEFORE completing http.response.start so shutdown_scope cancels here.
            await asyncio.Event().wait()
        completed.append((str(message["type"]), message.get("status"), message.get("more_body")))

    never_disconnect = asyncio.Event()

    async def receive() -> dict[str, Any]:
        await never_disconnect.wait()
        return {"type": "http.disconnect"}

    from local_operator.mobile.auth import COOKIE_NAME, sign_cookie

    cookie = f"{COOKIE_NAME}={sign_cookie('test-password')}".encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/api/sessions/events",
        "raw_path": b"/api/sessions/events",
        "query_string": b"",
        "headers": [(b"cookie", cookie), (b"host", b"127.0.0.1:4098")],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 4098),
    }

    req_task = asyncio.create_task(app(scope, receive, blocking_start_send))
    try:
        await asyncio.wait_for(start_entered.wait(), timeout=2.0)
        daemon.begin_shutdown()
        await asyncio.wait_for(req_task, timeout=1.0)
    finally:
        if not req_task.done():
            req_task.cancel()
            await asyncio.gather(req_task, return_exceptions=True)

    assert completed == [
        ("http.response.start", 200, None),
        ("http.response.body", None, False),
    ]
    assert len(daemon.table.list_subscribers) == 0


def test_mobile_daemon_shutdown_event_is_safe_across_sequential_event_loops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One ``MobileDaemon`` serves SSE across sequential ``asyncio.run`` loops without error."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = mobile_daemon.MobileDaemon(port=0, password="test-password", dial_registrants=False)
    app = mobile_daemon.build_app(daemon)

    from local_operator.mobile.auth import COOKIE_NAME, sign_cookie

    cookie = f"{COOKIE_NAME}={sign_cookie('test-password')}".encode()

    def _make_scope() -> dict[str, Any]:
        return {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/api/sessions/events",
            "raw_path": b"/api/sessions/events",
            "query_string": b"",
            "headers": [(b"cookie", cookie), (b"host", b"127.0.0.1:4098")],
            "client": ("127.0.0.1", 50000),
            "server": ("127.0.0.1", 4098),
        }

    # Loop 1: open SSE, receive initial frame, then disconnect normally.
    async def _run_loop_one() -> None:
        disconnect = asyncio.Event()
        first_body = asyncio.Event()

        async def send(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.body" and message.get("body"):
                first_body.set()

        async def receive() -> dict[str, Any]:
            await disconnect.wait()
            return {"type": "http.disconnect"}

        task = asyncio.create_task(app(_make_scope(), receive, send))
        try:
            await asyncio.wait_for(first_body.wait(), timeout=2.0)
            disconnect.set()
            await asyncio.wait_for(task, timeout=1.0)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    # Loop 2: reuse the SAME daemon on a brand-new event loop, then trigger shutdown.
    async def _run_loop_two() -> list[MutableMapping[str, Any]]:
        sent: list[MutableMapping[str, Any]] = []
        first_body = asyncio.Event()
        never_disconnect = asyncio.Event()

        async def send(message: MutableMapping[str, Any]) -> None:
            sent.append(message)
            if message["type"] == "http.response.body" and message.get("body"):
                first_body.set()

        async def receive() -> dict[str, Any]:
            await never_disconnect.wait()
            return {"type": "http.disconnect"}

        task = asyncio.create_task(app(_make_scope(), receive, send))
        try:
            await asyncio.wait_for(first_body.wait(), timeout=2.0)
            daemon.begin_shutdown()
            await asyncio.wait_for(task, timeout=1.0)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        return sent

    asyncio.run(_run_loop_one())
    sent_two = asyncio.run(_run_loop_two())
    assert any(m["type"] == "http.response.start" and m["status"] == 200 for m in sent_two)
    assert sent_two[-1]["type"] == "http.response.body"
    assert sent_two[-1].get("more_body") is False
    assert len(daemon.table.list_subscribers) == 0


def test_app_shutdown_event_is_safe_across_sequential_event_loops_and_threads() -> None:
    """``shutdown_event_for(app)`` handles sequential loops and cross-thread ``set``."""
    import threading

    app = SimpleNamespace(state=SimpleNamespace())
    signal_ev = serve_shutdown.shutdown_event_for(app)

    async def _wait_timeout_loop_one() -> None:
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(signal_ev.wait(), timeout=0.02)

    async def _wait_cross_thread_wake_loop_two() -> bool:
        waiter = asyncio.create_task(signal_ev.wait())
        await asyncio.sleep(0.01)
        trigger = threading.Thread(target=signal_ev.set)
        trigger.start()
        try:
            return await asyncio.wait_for(waiter, timeout=1.0)
        finally:
            trigger.join(timeout=1.0)

    asyncio.run(_wait_timeout_loop_one())
    assert not signal_ev.is_set()
    assert asyncio.run(_wait_cross_thread_wake_loop_two()) is True
    assert signal_ev.is_set()
    # Calling wait() after set() on yet another loop returns immediately.
    assert asyncio.run(signal_ev.wait()) is True


def test_uvicorn_configs_set_bounded_timeout_graceful_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``cli.py``, ``mobile/service.py``, and ``browser_bridge/daemon.py`` bound shutdown."""
    import uvicorn

    from local_operator.server import registry as serve_registry
    from local_operator.server.app import app as asgi_app

    # Snapshot module-level singleton ``app.state`` and reload-announce env var
    # before calling ``cli.serve_command`` so no announcement or dup listener FD
    # leaks into later tests in the same pytest worker.
    state = asgi_app.state
    saved_state = {key: state[key] for key in state}
    saved_announce_env = os.environ.get(serve_registry.SERVE_ANNOUNCE_ENV)
    captured_direct: dict[str, Any] = {}
    try:
        # 1. cli.py direct listener path
        def fake_run(server: Any, sockets: list[socket.socket] | None = None) -> None:
            captured_direct["server"] = server
            captured_direct["config"] = server.config
            captured_direct["sockets"] = sockets

        monkeypatch.setattr(uvicorn.Server, "run", fake_run)
        assert cli.serve_command("127.0.0.1", 0, False) == 0
        assert (
            captured_direct["config"].timeout_graceful_shutdown
            == cli.SERVE_GRACEFUL_SHUTDOWN_TIMEOUT_S
        )
        assert 0 < cli.SERVE_GRACEFUL_SHUTDOWN_TIMEOUT_S <= 5

        # 2. cli.py --reload fallback path
        captured_reload: dict[str, Any] = {}
        monkeypatch.setattr(uvicorn, "run", lambda app, **kw: captured_reload.update(kw, app=app))
        assert cli.serve_command("127.0.0.1", 0, True) == 0
        assert captured_reload["timeout_graceful_shutdown"] == cli.SERVE_GRACEFUL_SHUTDOWN_TIMEOUT_S
    finally:
        for sock in captured_direct.get("sockets") or ():
            sock.close()
        owner = getattr(state, "listener_owner", None)
        if owner is not None and owner is not saved_state.get("listener_owner"):
            owner.close_master()
        for key in list(state):
            del state[key]
        for key, value in saved_state.items():
            state[key] = value
        if saved_announce_env is None:
            os.environ.pop(serve_registry.SERVE_ANNOUNCE_ENV, None)
        else:
            os.environ[serve_registry.SERVE_ANNOUNCE_ENV] = saved_announce_env

    # 3. mobile/service.py constant + shutdown hook wrapper
    assert 0 < mobile_service.MOBILE_GRACEFUL_SHUTDOWN_TIMEOUT_S <= 5
    fake_mobile_daemon = SimpleNamespace(begin_shutdown=MagicMock())
    mobile_cfg = uvicorn.Config(
        MagicMock(),
        host="127.0.0.1",
        port=0,
        timeout_graceful_shutdown=mobile_service.MOBILE_GRACEFUL_SHUTDOWN_TIMEOUT_S,
    )
    mobile_srv = mobile_service._build_mobile_uvicorn_server(mobile_cfg, fake_mobile_daemon)
    assert isinstance(mobile_srv, uvicorn.Server)
    assert (
        mobile_srv.config.timeout_graceful_shutdown
        == mobile_service.MOBILE_GRACEFUL_SHUTDOWN_TIMEOUT_S
    )

    # 4. browser_bridge/daemon.py main()
    captured_bridge: dict[str, Any] = {}

    def fake_bridge_run(server: Any, sockets: list[socket.socket] | None = None) -> None:
        captured_bridge["config"] = server.config

    monkeypatch.setattr(uvicorn.Server, "run", fake_bridge_run)
    fake_app = SimpleNamespace(state=SimpleNamespace(bridge=MagicMock()))
    with patch.object(browser_bridge_daemon, "create_app", return_value=fake_app):
        assert browser_bridge_daemon.main(["--port", "0"]) == 0
    assert (
        captured_bridge["config"].timeout_graceful_shutdown
        == browser_bridge_daemon.BRIDGE_GRACEFUL_SHUTDOWN_TIMEOUT_S
    )
    assert 0 < browser_bridge_daemon.BRIDGE_GRACEFUL_SHUTDOWN_TIMEOUT_S <= 5


@pytest.mark.asyncio
async def test_graceful_uvicorn_server_shutdown_releases_master_dup_and_drains_before_super() -> (
    None
):
    """``GracefulShutdownServer.shutdown`` releases master dup and drains SSE BEFORE ``super``."""
    import uvicorn

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    owner: ListenerOwner | None = None
    try:
        listener.bind(("127.0.0.1", 0))
        listener.listen(4)

        order: list[str] = []
        feed = SimpleNamespace(begin_shutdown=lambda: order.append("feed"))
        sessions = SimpleNamespace(close_streams=lambda: order.append("sessions"))
        broker = SimpleNamespace(close=lambda: order.append("broker"))
        scope_cancelled: list[bool] = []

        class _FakeScope:
            def cancel(self) -> None:
                scope_cancelled.append(True)

        app = SimpleNamespace(
            state=SimpleNamespace(
                desktop_feed=feed,
                desktop_sessions=sessions,
                event_broker=broker,
                serve_idle_update_streams={_FakeScope()},
            )
        )
        owner = ListenerOwner(app, servers=[], listener=listener)
        app.state.listener_owner = owner

        config = uvicorn.Config(
            cast(Any, app),
            host="127.0.0.1",
            port=listener.getsockname()[1],
            log_config=None,
            timeout_graceful_shutdown=cli.SERVE_GRACEFUL_SHUTDOWN_TIMEOUT_S,
        )
        server = serve_shutdown.build_graceful_uvicorn_server(config, app=app)

        observed_at_super: dict[str, Any] = {}

        async def fake_super_shutdown(_self: Any, sockets: Any = None) -> None:
            assert owner is not None
            observed_at_super["master_fd"] = owner.socket.fileno()
            observed_at_super["shutdown_set"] = serve_shutdown.shutdown_event_for(app).is_set()
            observed_at_super["order_so_far"] = list(order)
            observed_at_super["scope_cancelled"] = list(scope_cancelled)
            for sock in sockets or []:
                sock.close()

        with patch.object(uvicorn.Server, "shutdown", fake_super_shutdown):
            await server.shutdown(sockets=[listener])
    finally:
        if owner is not None:
            owner.close_master()
        listener.close()

    assert observed_at_super["master_fd"] == -1, "ListenerOwner dup FD must close BEFORE super"
    assert observed_at_super["shutdown_set"] is True
    assert observed_at_super["order_so_far"] == ["feed", "sessions", "broker"]
    assert observed_at_super["scope_cancelled"] == [True]


def _wait_for_port_and_health(proc: subprocess.Popen[str], *, deadline_s: float = 20.0) -> int:
    """Read ``Starting server at http://127.0.0.1:<port>`` and verify ``/health`` 200."""
    assert proc.stdout is not None
    deadline = time.monotonic() + deadline_s
    port: int | None = None
    lines: list[str] = []
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            remaining = proc.stdout.read()
            raise AssertionError(
                f"lop serve exited prematurely (rc={proc.returncode}): {''.join(lines)}{remaining}"
            )
        line = proc.stdout.readline()
        if not line:
            time.sleep(0.02)
            continue
        lines.append(line)
        match = re.search(r"Starting server at http://127\.0\.0\.1:(\d+)", line)
        if match:
            port = int(match.group(1))
            break
    if port is None:
        raise AssertionError(f"lop serve did not announce a port within {deadline_s}s: {lines}")

    # Wait for /health to answer 200 so uvicorn + lifespan are fully live.
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise AssertionError(f"lop serve exited before /health 200 (rc={proc.returncode})")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0) as sock:
                health_req = (
                    f"GET /health HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{port}\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode()
                sock.sendall(health_req)
                resp = sock.recv(4096)
                if b"200 OK" in resp:
                    return port
        except OSError:
            time.sleep(0.05)
    raise AssertionError(f"lop serve on port {port} never answered /health 200")


def test_real_lop_serve_sigterm_drains_open_sse_and_frees_port(tmp_path: Path) -> None:
    """Real subprocess proof: single SIGTERM with open SSE exits 0 fast and frees the port.

    Reproduces the exact Python 3.12 + uvicorn 0.58.0 incident:
    1. Boot a real ``lop serve --host 127.0.0.1 --port 0`` in an isolated HOME.
    2. Open a real TCP/HTTP SSE stream to ``GET /v1/desktop/events`` and read
       until the ``open`` frame arrives.
    3. Intentionally KEEP the client TCP socket open (never close from client).
    4. Send ONE ``SIGTERM`` to ``lop serve``.
    5. Assert:
       - SSE stream reaches clean EOF within < 1.5 s (no bogus overflow ``gap``),
       - ``lop serve`` exits cleanly with returncode 0 within < 2.0 s,
       - connecting to the bound port immediately afterwards raises
         ``ConnectionRefusedError`` (never hangs in ``SYN_SENT``).
    """
    home_dir = tmp_path / "home"
    cfg_dir = tmp_path / "config"
    home_dir.mkdir()
    cfg_dir.mkdir()
    (cfg_dir / "config.yml").write_text(
        "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n",
        encoding="utf-8",
    )

    token = secrets.token_hex(24)
    env = {
        **os.environ,
        "HOME": str(home_dir),
        "LOCAL_OPERATOR_CONFIG_DIR": str(cfg_dir),
        "LOCAL_OPERATOR_DESKTOP_TOKEN": token,
        "PYTHONUNBUFFERED": "1",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "/bin/false",
    }
    env.pop("LOCAL_OPERATOR_DESKTOP_ORIGINS", None)

    proc = subprocess.Popen(
        [sys.executable, "-m", "local_operator.cli", "serve", "--host", "127.0.0.1", "--port", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    sse_sock: socket.socket | None = None
    try:
        port = _wait_for_port_and_health(proc)

        # Confirm the server published its rendezvous record during boot so we
        # can prove ``lifespan.shutdown()`` ran to completion and removed it.
        serve_record = cfg_dir / "run" / "serve" / f"{proc.pid}.json"
        record_deadline = time.monotonic() + 3.0
        while not serve_record.exists() and time.monotonic() < record_deadline:
            time.sleep(0.02)
        assert serve_record.exists(), f"expected serve rendezvous record at {serve_record}"

        # Open a real HTTP/1.1 keep-alive SSE connection and keep it open.
        sse_sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        request_bytes = (
            f"GET /v1/desktop/events HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Authorization: Bearer {token}\r\n"
            f"Accept: text/event-stream\r\n"
            f"Connection: keep-alive\r\n"
            f"\r\n"
        ).encode()
        sse_sock.sendall(request_bytes)

        # Read until the SSE ``open`` frame has arrived.
        open_buf = b""
        open_deadline = time.monotonic() + 10.0
        sse_sock.settimeout(1.0)
        while time.monotonic() < open_deadline:
            chunk = sse_sock.recv(8192)
            assert chunk, f"SSE closed prematurely before open frame: {open_buf!r}"
            open_buf += chunk
            if b"200 OK" in open_buf and (
                b'"type": "open"' in open_buf or b'"type":"open"' in open_buf
            ):
                break
        assert b"200 OK" in open_buf, f"expected 200 OK for /v1/desktop/events, got: {open_buf!r}"
        assert (
            b'"type": "open"' in open_buf or b'"type":"open"' in open_buf
        ), f"did not receive open frame: {open_buf!r}"

        # Send a SINGLE SIGTERM while keeping ``sse_sock`` open!
        sigterm_at = time.monotonic()
        os.kill(proc.pid, signal.SIGTERM)

        # 1. Server must close the SSE stream cleanly within < 1.5 s.
        sse_sock.settimeout(1.5)
        tail = b""
        while True:
            try:
                chunk = sse_sock.recv(4096)
            except TimeoutError as exc:
                raise AssertionError(
                    f"SSE stream did not close within 1.5 s of SIGTERM (tail={tail!r})"
                ) from exc
            if not chunk:
                break
            tail += chunk
            if time.monotonic() - sigterm_at >= 1.5:
                raise AssertionError(f"SSE stream stayed open >= 1.5 s after SIGTERM: {tail!r}")
        sse_closed_s = time.monotonic() - sigterm_at
        assert sse_closed_s < 1.5, f"SSE stream took {sse_closed_s:.3f}s to close"
        assert (
            b'"reason": "overflow"' not in tail and b'"reason":"overflow"' not in tail
        ), f"graceful shutdown must not emit an overflow gap frame: {tail!r}"

        # 2. ``lop serve`` must exit cleanly within < 2.0 s.
        # Note: uvicorn's ``capture_signals()`` runs ``lifespan.shutdown()`` to
        # completion (verified by serve record removal below) and then re-raises
        # ``SIGTERM`` under POSIX WCE semantics (returncode ``-signal.SIGTERM``).
        remaining_budget = max(0.1, 2.0 - (time.monotonic() - sigterm_at))
        try:
            rc = proc.wait(timeout=remaining_budget)
        except subprocess.TimeoutExpired as exc:
            raise AssertionError("lop serve did not exit within 2.0 s of SIGTERM") from exc
        exit_s = time.monotonic() - sigterm_at
        assert rc in (0, -signal.SIGTERM), f"expected clean SIGTERM exit (0 or -15), got {rc}"
        assert exit_s < 2.0, f"lop serve took {exit_s:.3f}s to exit (expected < 2.0s)"
        assert not serve_record.exists(), (
            f"serve rendezvous record {serve_record} still exists — lifespan.shutdown() "
            "did not complete cleanly"
        )

        # 3. Port must immediately refuse connections (never hang in SYN_SENT).
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.settimeout(1.0)
        try:
            with pytest.raises(ConnectionRefusedError):
                probe.connect(("127.0.0.1", port))
        finally:
            probe.close()
    finally:
        if sse_sock is not None:
            try:
                sse_sock.close()
            except OSError:
                pass
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
        if proc.stdout is not None:
            proc.stdout.close()
