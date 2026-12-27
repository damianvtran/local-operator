"""Server search executor lane isolation, in-flight coalescing, and cancellation."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.requests import Request

from local_operator.server.routes.desktop_sessions import search_sessions
from local_operator.server.utils import desktop_sessions as ds_mod
from local_operator.server.utils.desktop_sessions import DesktopSessions
from local_operator.server.utils.executors import ServerExecutors, get_executors, run_search
from local_operator.session.session_search import RANK_BODY, SessionMatch, SessionRow


def _match(sid: str = "abc123def456") -> SessionMatch:
    row = SessionRow(sid, 1_700_000_000.0, "Synthetic title", False, False)
    return SessionMatch(row, RANK_BODY, True)


def test_run_search_uses_lop_io_search_pool_and_fallback() -> None:
    async def scenario() -> None:
        executors = ServerExecutors(search_workers=2)
        try:
            assert get_executors(executors) is executors

            async def name_on_pool() -> str:
                return await run_search(
                    executors, lambda: threading.current_thread().name
                )

            names = await asyncio.gather(*(name_on_pool() for _ in range(2)))
            assert all(n.startswith("lop-io-search") for n in names), names
            # Fallback when executors is None still completes.
            fallback_name = await run_search(None, lambda: threading.current_thread().name)
            assert isinstance(fallback_name, str) and fallback_name
        finally:
            executors.shutdown(wait=True)

    asyncio.run(scenario())


@pytest.mark.asyncio
async def test_identical_concurrent_searches_coalesce_into_one_worker_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = threading.Event()
    release = threading.Event()
    calls: list[dict[str, object]] = []

    def fake_search_store(root, query, **kwargs):
        calls.append(dict(kwargs))
        entered.set()
        # Event-driven wait with a failure guard timeout only.
        release.wait(timeout=10.0)
        return [_match()]

    monkeypatch.setattr(ds_mod, "search_store", fake_search_store)
    executors = ServerExecutors(search_workers=2)
    pool = DesktopSessions(tmp_path, executors=executors)
    try:
        t1 = asyncio.create_task(pool.search("mfa", 10))
        assert await asyncio.to_thread(entered.wait, 5.0)
        t2 = asyncio.create_task(pool.search("mfa", 10))
        # Yield once so t2 joins the in-flight task before release.
        await asyncio.sleep(0)
        release.set()
        r1, r2 = await asyncio.gather(t1, t2)
        assert r1 == r2 and len(r1) == 1
        assert len(calls) == 1, calls

        # After completion a fresh search runs again (no infinite coalescing).
        release.set()
        r3 = await pool.search("mfa", 10)
        assert len(r3) == 1 and len(calls) == 2
    finally:
        await pool.close()
        executors.shutdown(wait=True)


@pytest.mark.asyncio
async def test_caller_cancel_refcount_keeps_shared_flight_for_remaining_waiter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker_started = threading.Event()
    worker_cancel_observed = threading.Event()

    def fake_search_store(
        root, query, *, cancel: threading.Event | None = None, **kwargs
    ):
        assert isinstance(cancel, threading.Event)
        worker_started.set()
        # Worker finishes cooperatively only when shared cancel event fires.
        cancel.wait(timeout=10.0)
        worker_cancel_observed.set()
        return []

    monkeypatch.setattr(ds_mod, "search_store", fake_search_store)
    executors = ServerExecutors(search_workers=2)
    pool = DesktopSessions(tmp_path, executors=executors)
    c1 = threading.Event()
    c2 = threading.Event()
    loop_errors: list[object] = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda lp, ctx: loop_errors.append(ctx))

    try:
        t1 = asyncio.create_task(pool.search("mfa", 10, cancel=c1))
        assert await asyncio.to_thread(worker_started.wait, 5.0)
        t2 = asyncio.create_task(pool.search("mfa", 10, cancel=c2))
        await asyncio.sleep(0)

        # First caller disconnects: its wait ends promptly, shared work continues.
        c1.set()
        r1 = await asyncio.wait_for(t1, timeout=5.0)
        assert r1 == []
        assert not worker_cancel_observed.is_set()

        # Second caller disconnects: refcount hits zero -> shared token set.
        c2.set()
        r2 = await asyncio.wait_for(t2, timeout=5.0)
        assert r2 == []
        assert await asyncio.to_thread(worker_cancel_observed.wait, 5.0)
        # Let done callbacks drain exceptions cleanly.
        for _ in range(3):
            await asyncio.sleep(0)
        assert loop_errors == []
    finally:
        await pool.close()
        executors.shutdown(wait=True)


@pytest.mark.asyncio
async def test_desktop_search_runs_real_store_on_search_lane_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session.session_search import search_store as real_search_store

    d = tmp_path / "sessions" / "feedfacecafe"
    d.mkdir(parents=True)
    (d / "transcript.jsonl").write_text(
        '{"type":"message","payload":{"role":"user","content":[{"text":"zephyr lambda"}]}}\n'
    )
    seen_threads: list[str] = []

    def spy_store(root, query, **kwargs):
        seen_threads.append(threading.current_thread().name)
        return real_search_store(root, query, **kwargs)

    monkeypatch.setattr(ds_mod, "search_store", spy_store)
    executors = ServerExecutors(search_workers=2)
    pool = DesktopSessions(tmp_path, executors=executors)
    try:
        hits = await pool.search("zephyr", 10)
        assert [h["id"] for h in hits] == ["feedfacecafe"]
        assert seen_threads and all(t.startswith("lop-io-search") for t in seen_threads)
    finally:
        await pool.close()
        executors.shutdown(wait=True)


@pytest.mark.asyncio
async def test_route_disconnect_event_reaches_desktop_search() -> None:
    """When the HTTP client disconnects, the route's cancel Event reaches ``search``."""
    seen_cancel: list[threading.Event] = []
    worker_finished = threading.Event()

    class FakeHost:
        async def search(
            self, q, limit, *, include_archived=False, include_peers=False, cancel=None
        ):
            assert isinstance(cancel, threading.Event)
            seen_cancel.append(cancel)
            # Block on the cancel Event in a thread; never sleeps or spins.
            cancel.wait(timeout=5.0)
            worker_finished.set()
            return []

    host = FakeHost()
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/v1/desktop/sessions/search",
        "headers": [],
        "query_string": b"",
        "app": SimpleNamespace(state=SimpleNamespace(desktop_sessions=host)),
    }

    disconnected = False

    async def receive():
        nonlocal disconnected
        if not disconnected:
            disconnected = True
            # First read signals client disconnect immediately on is_disconnected().
            return {"type": "http.disconnect"}
        return {"type": "http.disconnect"}

    req = Request(scope, receive=receive)
    # Prevent errors() wrapper from trying to read non-JSON body context by letting
    # the handler return normally once its cancel Event is set.
    result = await asyncio.wait_for(
        search_sessions(
            req, q="mfa", limit=10, include_archived=False, include_peers=False
        ),
        timeout=5.0,
    )
    assert result is not None
    assert seen_cancel and seen_cancel[0].is_set()
    assert worker_finished.is_set()
