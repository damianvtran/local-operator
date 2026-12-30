"""Regression tests for CloudListingCache reusable sync-bridge event loop.

Guards against per-call ``asyncio.run(...)`` churn in ``CloudListingCache.list_sync``,
which previously allocated and discarded a fresh ``SelectorEventLoop`` (and its
cyclic ``BaseEventLoop.__del__`` finalizers) on every worker-thread refresh.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import threading
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, cast

import pytest

from local_operator.remote_compute.cloud_client import CloudSessionSummary
from local_operator.server.utils import cloud_facade as cf


def _count_open_fds() -> int | None:
    for fd_dir in ("/proc/self/fd", "/dev/fd"):
        if os.path.isdir(fd_dir):
            return len(os.listdir(fd_dir))
    return None


def _make_summary(sid: str, title: str = "Cloud chat") -> CloudSessionSummary:
    return CloudSessionSummary.from_dict(
        {
            "session_id": sid,
            "title": title,
            "status": "running",
            "compute_mode": "cheap",
        }
    )


@pytest.fixture(autouse=True)
def _reset_global_cloud_cache() -> Iterator[None]:
    cf.reset_cloud_listing_cache_for_tests()
    yield
    cf.reset_cloud_listing_cache_for_tests()


def test_list_sync_reuses_single_event_loop_across_repeated_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated list_sync calls reuse one daemon-thread loop (never asyncio.run)."""
    created_loops: list[asyncio.AbstractEventLoop] = []
    real_new_event_loop = asyncio.new_event_loop

    def spy_new_event_loop() -> asyncio.AbstractEventLoop:
        loop = real_new_event_loop()
        created_loops.append(loop)
        return loop

    def forbid_asyncio_run(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("list_sync must not call asyncio.run per call")

    monkeypatch.setattr(asyncio, "new_event_loop", spy_new_event_loop)
    monkeypatch.setattr(asyncio, "run", forbid_asyncio_run)

    seen_loops: list[asyncio.AbstractEventLoop] = []
    seen_threads: list[tuple[int | None, str, bool]] = []
    call_count = 0

    class _FakeClient:
        async def list_sessions(
            self, *, cursor: str | None = None, limit: int = 100, include_archived: bool = False
        ) -> Any:
            nonlocal call_count
            call_count += 1
            seen_loops.append(asyncio.get_running_loop())
            t = threading.current_thread()
            seen_threads.append((t.ident, t.name, t.daemon))
            if call_count == 3:
                raise RuntimeError("transient upstream blip")
            return SimpleNamespace(
                sessions=[_make_summary(f"cs-{call_count}")],
                next_cursor=None,
            )

        async def aclose(self) -> None:
            return None

    cache = cf.CloudListingCache(ttl_s=8.0)
    try:
        # Lazy: nothing created before first sync refresh.
        assert created_loops == []
        assert cache._sync_loop is None
        assert cache._sync_loop_thread is None

        for idx in range(1, 6):
            rows, degraded = cache.list_sync(
                force=True,
                client_factory=lambda: cast(Any, _FakeClient()),
            )
            if idx == 3:
                assert degraded is True
                assert [r.session_id for r in rows] == ["cs-2"]
            else:
                assert degraded is False
                assert [r.session_id for r in rows] == [f"cs-{idx}"]

        assert len(created_loops) == 1
        assert len(seen_loops) == 5
        assert all(loop is created_loops[0] for loop in seen_loops)
        assert len(set(seen_threads)) == 1
        _ident, name, is_daemon = seen_threads[0]
        assert name == "cloud-listing-loop"
        assert is_daemon is True
    finally:
        cache.close()


def test_list_sync_concurrent_callers_share_single_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent worker threads share the single sync-bridge loop without racing."""
    created_loops: list[asyncio.AbstractEventLoop] = []
    real_new_event_loop = asyncio.new_event_loop

    def spy_new_event_loop() -> asyncio.AbstractEventLoop:
        loop = real_new_event_loop()
        created_loops.append(loop)
        return loop

    monkeypatch.setattr(asyncio, "new_event_loop", spy_new_event_loop)

    observed_loops: list[asyncio.AbstractEventLoop] = []
    obs_lock = threading.Lock()

    class _FakeClient:
        async def list_sessions(
            self, *, cursor: str | None = None, limit: int = 100, include_archived: bool = False
        ) -> Any:
            await asyncio.sleep(0.01)
            with obs_lock:
                observed_loops.append(asyncio.get_running_loop())
            return SimpleNamespace(sessions=[_make_summary("cs-shared")], next_cursor=None)

        async def aclose(self) -> None:
            return None

    cache = cf.CloudListingCache(ttl_s=8.0)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(
                    cache.list_sync,
                    force=True,
                    client_factory=lambda: cast(Any, _FakeClient()),
                )
                for _ in range(4)
            ]
            results = [f.result(timeout=5.0) for f in futures]

        assert all(
            not deg and [r.session_id for r in rows] == ["cs-shared"] for rows, deg in results
        )
        assert len(created_loops) == 1
        assert len(observed_loops) == 4
        assert all(loop is created_loops[0] for loop in observed_loops)
    finally:
        cache.close()


def test_close_stops_joins_loop_with_zero_thread_and_fd_leaks_and_restarts_cleanly() -> None:
    """close() stops and joins the daemon thread, closes the loop FDs, and is idempotent."""

    class _FakeClient:
        async def list_sessions(
            self, *, cursor: str | None = None, limit: int = 100, include_archived: bool = False
        ) -> Any:
            return SimpleNamespace(sessions=[_make_summary("cs-1")], next_cursor=None)

        async def aclose(self) -> None:
            return None

    cache = cf.CloudListingCache(ttl_s=8.0)
    # Closing an unused cache is a safe no-op and spawns nothing.
    cache.close()
    assert cache._sync_loop is None
    assert cache._sync_loop_thread is None

    threads_before = threading.active_count()
    fds_before = _count_open_fds()

    rows, degraded = cache.list_sync(
        force=True,
        client_factory=lambda: cast(Any, _FakeClient()),
    )
    assert not degraded and [r.session_id for r in rows] == ["cs-1"]

    loop_1 = cache._sync_loop
    thread_1 = cache._sync_loop_thread
    assert loop_1 is not None and not loop_1.is_closed()
    assert thread_1 is not None and thread_1.is_alive()

    cache.close()
    assert loop_1.is_closed()
    assert not thread_1.is_alive()
    assert cache._sync_loop is None
    assert cache._sync_loop_thread is None
    # Idempotent second close.
    cache.close()

    assert threading.active_count() <= threads_before
    fds_after_first = _count_open_fds()
    if fds_before is not None and fds_after_first is not None:
        assert fds_after_first <= fds_before

    # Subsequent list_sync after close lazily builds a fresh loop and closes cleanly too.
    rows2, degraded2 = cache.list_sync(
        force=True,
        client_factory=lambda: cast(Any, _FakeClient()),
    )
    assert not degraded2 and [r.session_id for r in rows2] == ["cs-1"]
    loop_2 = cache._sync_loop
    thread_2 = cache._sync_loop_thread
    assert loop_2 is not None and loop_2 is not loop_1
    assert thread_2 is not None and thread_2 is not thread_1 and thread_2.is_alive()

    cache.close()
    assert loop_2.is_closed()
    assert not thread_2.is_alive()
    assert threading.active_count() <= threads_before
    fds_after_second = _count_open_fds()
    if fds_before is not None and fds_after_second is not None:
        assert fds_after_second <= fds_before


def test_close_unblocks_in_flight_list_sync_cleanly() -> None:
    """Calling close() while a list_sync fetch is suspended cancels it and joins promptly."""
    entered = threading.Event()
    result_box: list[tuple[list[CloudSessionSummary], bool]] = []

    class _HangingClient:
        async def list_sessions(
            self, *, cursor: str | None = None, limit: int = 100, include_archived: bool = False
        ) -> Any:
            entered.set()
            await asyncio.Event().wait()
            return SimpleNamespace(sessions=[], next_cursor=None)

        async def aclose(self) -> None:
            return None

    cache = cf.CloudListingCache(ttl_s=8.0)

    def _worker() -> None:
        result_box.append(
            cache.list_sync(
                force=True,
                client_factory=lambda: cast(Any, _HangingClient()),
            )
        )

    caller = threading.Thread(target=_worker, daemon=True)
    caller.start()
    try:
        assert entered.wait(timeout=5.0), "fake list_sessions never started"
        loop = cache._sync_loop
        loop_thread = cache._sync_loop_thread
        assert loop is not None and loop_thread is not None

        cache.close(timeout=5.0)
        assert not loop_thread.is_alive()
        assert loop.is_closed()

        caller.join(timeout=5.0)
        assert not caller.is_alive()
        assert result_box == [([], True)]
    finally:
        cache.close()


def test_reset_cloud_listing_cache_for_tests_closes_previous_loop() -> None:
    """reset_cloud_listing_cache_for_tests stops and joins the prior singleton loop."""

    class _FakeClient:
        async def list_sessions(
            self, *, cursor: str | None = None, limit: int = 100, include_archived: bool = False
        ) -> Any:
            return SimpleNamespace(sessions=[_make_summary("cs-singleton")], next_cursor=None)

        async def aclose(self) -> None:
            return None

    old_cache = cf.cloud_listing_cache()
    rows, degraded = old_cache.list_sync(
        force=True,
        client_factory=lambda: cast(Any, _FakeClient()),
    )
    assert not degraded and [r.session_id for r in rows] == ["cs-singleton"]
    old_loop = old_cache._sync_loop
    old_thread = old_cache._sync_loop_thread
    assert old_loop is not None and old_thread is not None and old_thread.is_alive()

    cf.reset_cloud_listing_cache_for_tests()
    assert old_loop.is_closed()
    assert not old_thread.is_alive()

    new_cache = cf.cloud_listing_cache()
    assert new_cache is not old_cache
    assert new_cache._sync_loop is None
    assert new_cache._sync_loop_thread is None


@pytest.mark.asyncio
async def test_list_sync_inside_running_event_loop_never_starts_bridge_thread() -> None:
    """Calling list_sync from an async context returns cached rows without spawning a loop."""
    cache = cf.CloudListingCache(ttl_s=8.0)
    try:
        rows, degraded = cache.list_sync(force=True)
        assert rows == []
        assert degraded is False
        assert cache._sync_loop is None
        assert cache._sync_loop_thread is None
    finally:
        cache.close()
