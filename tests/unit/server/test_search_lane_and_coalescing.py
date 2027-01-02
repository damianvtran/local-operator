"""Server search executor lane isolation, in-flight coalescing, and cancellation."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.requests import Request

from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.routes.desktop_sessions import search_sessions
from local_operator.server.utils import desktop_sessions as ds_mod
from local_operator.server.utils.desktop_sessions import DesktopSessions
from local_operator.server.utils.executors import (
    ServerExecutors,
    get_executors,
    run_search,
)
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
                return await run_search(executors, lambda: threading.current_thread().name)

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

    def fake_search_store(root, query, *, cancel: threading.Event | None = None, **kwargs):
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
async def test_route_disconnect_event_reaches_desktop_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the HTTP client disconnects, the route's cancel Event reaches ``search``."""
    from local_operator.server.routes import desktop_sessions as routes_mod

    def _no_cloud_after_disconnect():
        raise AssertionError("cloud work ran after client disconnect")

    monkeypatch.setattr(routes_mod, "_has_radient_login", _no_cloud_after_disconnect)
    monkeypatch.setattr(routes_mod, "_cloud_cache", _no_cloud_after_disconnect)
    seen_cancel: list[threading.Event] = []
    worker_finished = threading.Event()

    class FakeHost:
        async def search(
            self, q, limit, *, include_archived=False, include_peers=False, cancel=None
        ):
            assert isinstance(cancel, threading.Event)
            seen_cancel.append(cancel)
            # Block on the cancel Event in a worker thread, as the real search lane
            # does: blocking the loop thread here would starve _watch_disconnect
            # so it could never observe the disconnect and set this Event.
            await asyncio.to_thread(cancel.wait, 5.0)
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
        search_sessions(req, q="mfa", limit=10, include_archived=False, include_peers=False),
        timeout=5.0,
    )
    assert result is not None
    assert seen_cancel and seen_cancel[0].is_set()
    assert worker_finished.is_set()


def _route_request(host: object, monkeypatch: pytest.MonkeyPatch) -> Request:
    from unittest.mock import AsyncMock

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/v1/desktop/sessions/search",
        "headers": [],
        "query_string": b"",
        "app": SimpleNamespace(state=SimpleNamespace(desktop_sessions=host)),
    }

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    req = Request(scope, receive=receive)
    monkeypatch.setattr(req, "is_disconnected", AsyncMock(return_value=False))
    return req


@pytest.mark.asyncio
async def test_route_connected_search_merges_cloud_cache_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.remote_compute.cloud_client import CloudSessionSummary
    from local_operator.server.models.desktop_sessions import SessionSearch
    from local_operator.server.routes import desktop_sessions as routes_mod

    class FakeHost:
        async def search(
            self, q, limit, *, include_archived=False, include_peers=False, cancel=None
        ):
            return [
                {
                    "id": "local-1",
                    "name": "mfa local",
                    "mtime": 1_700_000_000.0,
                    "rank": 0,
                    "pinned": False,
                    "archived": False,
                }
            ]

    summary = CloudSessionSummary.from_dict(
        {
            "session_id": "cs-9",
            "title": "Cloud mfa",
            "compute_mode": "cheap",
            "status": "running",
            "pinned": True,
            "created_at": "2026-12-27T00:00:00Z",
            "conversation_activity_at": "2026-12-28T00:00:00Z",
            "last_activity_at": "2027-01-01T00:00:00Z",
        }
    )
    undated = CloudSessionSummary.from_dict(
        {
            "session_id": "cs-10",
            "title": "Cloud mfa",
            "status": "failed",
            "created_at": "not-a-timestamp",
            "conversation_activity_at": "2027-01-01T00:00:00",
        }
    )
    legacy = CloudSessionSummary.from_dict(
        {
            "session_id": "cs-11",
            "title": "Cloud mfa",
            "status": "failed",
            "created_at": 1_798_718_400_000,
        }
    )
    list_calls: list[dict[str, object]] = []

    class FakeCache:
        async def alist(self, *, query: str, limit: int):
            list_calls.append({"query": query, "limit": limit})
            return [summary, undated, legacy], False

    login_calls: list[int] = []

    def fake_has_login() -> bool:
        login_calls.append(1)
        return True

    monkeypatch.setattr(routes_mod, "_has_radient_login", fake_has_login)
    monkeypatch.setattr(routes_mod, "_cloud_cache", lambda: FakeCache())

    req = _route_request(FakeHost(), monkeypatch)
    resp = await asyncio.wait_for(
        search_sessions(req, q="mfa", limit=10, include_archived=False, include_peers=False),
        timeout=5.0,
    )
    # Capture the login before the list and verify again immediately before publication.
    assert len(login_calls) == 2, login_calls
    assert list_calls == [{"query": "mfa", "limit": 10}], list_calls
    assert isinstance(resp, CRUDResponse)
    payload = resp.model_dump(mode="json")["result"]
    assert isinstance(payload, dict)
    # Validate the real FastAPI response_model contract on the merged rows too.
    validated = SessionSearch.model_validate(payload)
    assert [row.id for row in validated.sessions] == [
        "local-1",
        "cloud:cs-9",
        "cloud:cs-10",
        "cloud:cs-11",
    ]
    assert [row.mtime for row in validated.sessions] == [
        1_700_000_000.0,
        1_798_416_000.0,
        0.0,
        1_798_718_400.0,
    ]
    cloud_row = validated.sessions[1]
    assert cloud_row.name == "Cloud mfa" and cloud_row.locality == "cloud"
    assert cloud_row.conversation_activity_at == "2026-12-28T00:00:00Z"
    assert cloud_row.created_at == "2026-12-27T00:00:00Z"
    local, _, invalid, created_only = validated.model_dump(mode="json")["sessions"]
    assert created_only["created_at"] == "1798718400000"
    assert "conversation_activity_at" not in created_only
    assert "conversation_activity_at" not in invalid and "created_at" not in invalid
    assert "conversation_activity_at" not in local and "created_at" not in local
    assert cloud_row.pinned is True and cloud_row.archived is False


@pytest.mark.asyncio
async def test_route_include_cloud_false_never_touches_cloud(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.server.routes import desktop_sessions as routes_mod

    def _forbid_cloud():
        raise AssertionError("cloud lookup ran with include_cloud=False")

    class FakeHost:
        async def search(
            self, q, limit, *, include_archived=False, include_peers=False, cancel=None
        ):
            return [
                {
                    "id": "local-1",
                    "name": "mfa local",
                    "mtime": 1_700_000_000.0,
                    "rank": 0,
                    "pinned": False,
                    "archived": False,
                }
            ]

    monkeypatch.setattr(routes_mod, "_has_radient_login", _forbid_cloud)
    monkeypatch.setattr(routes_mod, "_cloud_cache", _forbid_cloud)
    req = _route_request(FakeHost(), monkeypatch)
    resp = await asyncio.wait_for(
        search_sessions(
            req,
            q="mfa",
            limit=10,
            include_archived=False,
            include_peers=False,
            include_cloud=False,
        ),
        timeout=5.0,
    )
    assert isinstance(resp, CRUDResponse)
    assert isinstance(resp.result, dict)
    assert [row["id"] for row in resp.result["sessions"]] == ["local-1"]
