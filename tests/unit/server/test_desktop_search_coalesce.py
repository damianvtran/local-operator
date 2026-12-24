"""Concurrent identical chat searches share one store scan instead of racing."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.server.utils import desktop_sessions as module
from local_operator.server.utils.desktop_sessions import DesktopSessions

pytestmark = pytest.mark.asyncio


def _match(result_id: str = "s1", name: str = "needle") -> Any:
    return SimpleNamespace(
        row=SimpleNamespace(
            id=result_id,
            name=name,
            mtime=1.0,
            forked=False,
            archived=False,
        ),
        rank=0,
        body_match=False,
    )


async def test_identical_concurrent_searches_share_one_scan(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = DesktopSessions(tmp_path)
    started = threading.Event()
    release = threading.Event()
    calls = 0

    def fake_search_store(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(5), "the scan was never released"
        return [_match()]

    monkeypatch.setattr(module, "search_store", fake_search_store)
    monkeypatch.setattr(module, "read_pins", lambda root: set())
    first = asyncio.create_task(pool.search("needle", 10))
    second = asyncio.create_task(pool.search("needle", 10))
    try:
        while not started.is_set():
            await asyncio.sleep(0.005)
        # Let the second caller reach its in-flight lookup before the first
        # completes; an unshared implementation would start a second worker in
        # this window.
        await asyncio.sleep(0.02)
        release.set()
        first_result, second_result = await asyncio.wait_for(
            asyncio.gather(first, second), timeout=5
        )
        assert calls == 1, "concurrent identical searches each scanned the store"
        assert [hit["id"] for hit in first_result] == ["s1"]
        assert first_result == second_result
        assert first_result is not second_result
        assert first_result[0] is not second_result[0], "callers shared a mutable hit"
        first_result[0]["name"] = "changed by caller one"
        assert second_result[0]["name"] == "needle"
    finally:
        release.set()
        await pool.close()


async def test_searches_with_different_limits_do_not_share(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = DesktopSessions(tmp_path)
    calls: list[int] = []

    def fake_search_store(*args: Any, **kwargs: Any) -> list[Any]:
        calls.append(int(kwargs["limit"]))
        return []

    monkeypatch.setattr(module, "search_store", fake_search_store)
    try:
        await asyncio.gather(pool.search("needle", 10), pool.search("needle", 5))
        assert sorted(calls) == [5, 10], "the limit is part of the search identity"
    finally:
        await pool.close()


async def test_a_write_epoch_bump_starts_a_fresh_search_flight(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = DesktopSessions(tmp_path)
    started = threading.Event()
    release = threading.Event()
    calls = 0

    def fake_search_store(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            assert release.wait(5), "the first scan was never released"
        return []

    monkeypatch.setattr(module, "search_store", fake_search_store)
    first = asyncio.create_task(pool.search("needle", 10))
    try:
        while not started.is_set():
            await asyncio.sleep(0.005)
        pool._list_mutation_epoch += 1
        second = asyncio.create_task(pool.search("needle", 10))
        while calls < 2:
            await asyncio.sleep(0.005)
        release.set()
        await asyncio.wait_for(asyncio.gather(first, second), timeout=5)
        assert calls == 2, "a caller that arrived after a write joined the pre-write scan"
    finally:
        release.set()
        await pool.close()
