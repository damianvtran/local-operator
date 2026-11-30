"""Structural tests for the sidebar fast path, DesktopFeed seeding/filtering, and watch refresh.

Covers Workstreams 4a, 5c, 6b:
- ``DesktopSessions.list()`` reuses ``page.attention_by_id`` with 0 extra SQLite calls.
- Epoch-fenced single-flight coalesces concurrent ``DesktopSessions.list()`` scans, returns
  non-aliased pages/rows, and bypasses pre-write in-flight scans once ``bump_list_epoch()``
  (or any mutator) fires.
- ``DesktopFeed._catalogue_probe()`` seeds ``_user_cache`` from ``cache/origin-verdicts.json``
  without opening cached ``origin.json`` files, opening only absent or modified directories.
- ``DesktopFeed._prime_status()`` filters out hidden subagent IDs before calling
  ``AttentionStore.state_many()``.
- A quiet ``DesktopFeed._tick()`` dispatches 1 batched ``run_background(_poll_doorbells)`` call.
- Coalesced ``bridge.schedule_refresh_watch()`` coalesces bursty triggers, cancels cleanly on
  ``bridge.close()``, and never blocks ``POST /messages`` or ``POST /commands`` HTTP 200.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.server.routes import desktop_sessions as routes_mod
from local_operator.server.utils import desktop_feed as feed_mod
from local_operator.server.utils import desktop_sessions as sessions_mod
from local_operator.server.utils.desktop_feed import DesktopFeed
from local_operator.server.utils.desktop_sessions import DesktopSessionBridge, DesktopSessions
from local_operator.server.utils.executors import ServerExecutors
from local_operator.session.attention import AttentionStore
from local_operator.session.catalog import catalogue_page

TOKEN = "sidebar-fast-path-token"


def _make_session(
    root: Path,
    sid: str,
    *,
    origin: str | None = None,
    name: str = "User chat",
) -> Path:
    directory = root / "sessions" / sid
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "transcript.jsonl").write_text(
        json.dumps(
            {
                "type": "session",
                "timestamp": "2026-11-30T10:00:00Z",
                "payload": {"id": sid, "name": name, "cwd": str(root)},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    if origin is not None:
        (directory / "origin.json").write_text(
            json.dumps({"version": 1, "origin": origin}),
            encoding="utf-8",
        )
    return directory


@pytest.mark.asyncio
async def test_desktop_sessions_list_reuses_catalog_attention_with_zero_extra_sqlite_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DesktopSessions.list() calls AttentionStore.state_many once (reusing attention_by_id)."""
    sids = [f"{i + 1:012x}" for i in range(5)]
    for idx, sid in enumerate(sids):
        _make_session(tmp_path, sid, name=f"Session {idx}")
    store = AttentionStore(tmp_path / "attention.db")
    store.publish(f"session/{sids[0]}", str(uuid.uuid4()), "anc-0", "complete")
    store.publish(f"session/{sids[2]}", str(uuid.uuid4()), "anc-2", "complete")

    state_many_calls: list[list[str]] = []
    real_state_many = AttentionStore.state_many

    def spy_state_many(self: AttentionStore, conversations: Any) -> dict[str, dict[str, Any]]:
        identities = list(conversations)
        state_many_calls.append(identities)
        return real_state_many(self, identities)

    monkeypatch.setattr(AttentionStore, "state_many", spy_state_many)

    pool = DesktopSessions(tmp_path)
    try:
        page = await pool.list(50)
    finally:
        await pool.close()

    assert len(state_many_calls) == 1, "expected 1 catalogue_page state_many and 0 extra list calls"
    rows_by_id = {row["id"]: row for row in page.rows}
    assert set(rows_by_id) == set(sids)
    assert rows_by_id[sids[0]]["attention"]["kind"] == "complete"
    assert rows_by_id[sids[2]]["attention"]["kind"] == "complete"
    assert rows_by_id[sids[1]]["attention"]["kind"] is None


@pytest.mark.asyncio
async def test_desktop_sessions_list_cold_empty_attention_db_and_fallback_degraded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty/absent attention.db still pays 1 state_many; a failing fallback marks degraded."""
    import sqlite3
    from dataclasses import replace

    # Part 1: Cold root with NO attention.db pays exactly 1 state_many and creates nothing.
    cold_root = tmp_path / "cold"
    cold_sids = [f"f0{i:010x}" for i in range(3)]
    for sid in cold_sids:
        _make_session(cold_root, sid)

    cold_calls: list[list[str]] = []
    real_state_many = AttentionStore.state_many

    def spy_cold_state_many(
        self: AttentionStore, conversations: Any
    ) -> dict[str, dict[str, Any]]:
        identities = list(conversations)
        cold_calls.append(identities)
        return real_state_many(self, identities)

    monkeypatch.setattr(AttentionStore, "state_many", spy_cold_state_many)
    cold_pool = DesktopSessions(cold_root)
    try:
        cold_page = await cold_pool.list(50)
    finally:
        await cold_pool.close()

    assert len(cold_calls) == 1
    assert not (cold_root / "attention.db").exists()
    assert len(cold_page.rows) == 3
    assert all(row["attention"]["kind"] is None for row in cold_page.rows)

    # Part 2: When an entry is missing from page.attention_by_id and DesktopSessions.list()'s
    # fallback state_many fails, the row carries degraded=["attention"] and omits "attention".
    real_catalogue_page = sessions_mod.catalogue_page
    missing_sid = cold_sids[0]

    def page_missing_one(*args: Any, **kwargs: Any) -> Any:
        page = real_catalogue_page(*args, **kwargs)
        stripped = {k: v for k, v in page.attention_by_id.items() if k != missing_sid}
        return replace(page, attention_by_id=stripped)

    fallback_calls = 0

    def fail_on_fallback(
        self: AttentionStore, conversations: Any
    ) -> dict[str, dict[str, Any]]:
        nonlocal fallback_calls
        identities = list(conversations)
        if identities == [f"session/{missing_sid}"]:
            fallback_calls += 1
            raise sqlite3.OperationalError("database is locked")
        return real_state_many(self, identities)

    monkeypatch.setattr(sessions_mod, "catalogue_page", page_missing_one)
    monkeypatch.setattr(AttentionStore, "state_many", fail_on_fallback)

    fallback_pool = DesktopSessions(cold_root)
    try:
        degraded_page = await fallback_pool.list(50)
    finally:
        await fallback_pool.close()

    assert fallback_calls == 1
    rows_by_id = {row["id"]: row for row in degraded_page.rows}
    assert rows_by_id[missing_sid]["degraded"] == ["attention"]
    assert "attention" not in rows_by_id[missing_sid]
    assert "attention" in rows_by_id[cold_sids[1]]
    assert rows_by_id[cold_sids[1]]["degraded"] == ["attention"]


@pytest.mark.asyncio
async def test_epoch_fenced_single_flight_coalesces_concurrent_lists_and_bypasses_on_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent list() calls share 1 scan without aliasing; a write epoch forces a fresh scan."""
    sids = [f"{i + 1:012x}" for i in range(3)]
    for sid in sids:
        _make_session(tmp_path, sid)

    real_catalogue_page = sessions_mod.catalogue_page
    entered = threading.Event()
    release = threading.Event()
    scan_calls = 0
    scan_lock = threading.Lock()

    def gated_catalogue_page(*args: Any, **kwargs: Any) -> Any:
        nonlocal scan_calls
        with scan_lock:
            scan_calls += 1
            call_num = scan_calls
        if call_num == 1:
            entered.set()
            assert release.wait(timeout=5.0), "test gate was never released"
        return real_catalogue_page(*args, **kwargs)

    monkeypatch.setattr(sessions_mod, "catalogue_page", gated_catalogue_page)

    pool = DesktopSessions(tmp_path)
    try:
        # Launch 5 concurrent list() calls with identical normalized parameters.
        tasks = [asyncio.create_task(pool.list(50)) for _ in range(5)]
        await asyncio.to_thread(entered.wait, 5.0)
        assert entered.is_set()
        # Give all sibling tasks a chance to join the in-flight future before releasing.
        await asyncio.sleep(0.02)
        release.set()
        pages = await asyncio.gather(*tasks)

        assert scan_calls == 1
        assert len(pages) == 5
        # Verify returned SessionPage wrappers and row dicts are not aliased across callers.
        assert pages[0] is not pages[1]
        assert pages[0].rows is not pages[1].rows
        original_name = pages[1].rows[0]["name"]
        pages[0].rows[0]["name"] = "caller-0-mutation"
        assert pages[1].rows[0]["name"] == original_name

        # Now prove the epoch fence: a mutation bumping the list epoch during an in-flight scan
        # forces the next list() to start a fresh scan rather than joining stale pre-write data.
        entered2 = threading.Event()
        release2 = threading.Event()
        scan_calls = 0

        def fenced_catalogue_page(*args: Any, **kwargs: Any) -> Any:
            nonlocal scan_calls
            with scan_lock:
                scan_calls += 1
                call_num = scan_calls
            if call_num == 1:
                entered2.set()
                assert release2.wait(timeout=5.0), "epoch fence gate was never released"
            return real_catalogue_page(*args, **kwargs)

        monkeypatch.setattr(sessions_mod, "catalogue_page", fenced_catalogue_page)

        pre_write_task = asyncio.create_task(pool.list(50))
        await asyncio.to_thread(entered2.wait, 5.0)
        assert entered2.is_set()

        # Perform a real mutation (pin) while the pre-write scan is blocked in-flight.
        await pool.set_pin(sids[0], True)
        post_write_page = await pool.list(50)
        release2.set()
        pre_write_page = await pre_write_task

        assert scan_calls == 2
        post_rows = {row["id"]: row for row in post_write_page.rows}
        pre_rows = {row["id"]: row for row in pre_write_page.rows}
        assert post_rows[sids[0]]["pinned"] is True
        assert pre_rows[sids[0]]["id"] == sids[0]
    finally:
        await pool.close()


def test_desktop_feed_catalogue_probe_seeds_origin_cache_without_opening_cached_origin_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cold _catalogue_probe() seeds from origin-verdicts.json and opens 0 cached origin files."""
    # "fork" is a visible user origin with an origin.json marker; "subagent" is hidden.
    user_sids = [f"10{i:010x}" for i in range(10)]
    hidden_sids = [f"20{i:010x}" for i in range(10)]
    for sid in user_sids:
        _make_session(tmp_path, sid, origin="fork")
    for sid in hidden_sids:
        _make_session(tmp_path, sid, origin="subagent")

    # Populate the real cache/origin-verdicts.json via catalogue_page.
    catalogue_page(tmp_path, limit=50)

    # Add 1 brand-new uncached directory and mutate 1 cached origin.json (size + mtime change).
    uncached_sid = "30" + "0" * 10
    _make_session(tmp_path, uncached_sid, origin="subagent")

    mutated_sid = user_sids[0]
    mutated_origin = tmp_path / "sessions" / mutated_sid / "origin.json"
    mutated_origin.write_text(
        json.dumps({"version": 1, "origin": "subagent", "extra": "changed-size"}),
        encoding="utf-8",
    )
    future_ts = time.time() + 10.0
    os.utime(mutated_origin, (future_ts, future_ts))

    opened_origins: list[str] = []
    real_is_user_session = DesktopFeed._is_user_session

    def spy_is_user_session(self: DesktopFeed, session_id: str) -> bool:
        opened_origins.append(session_id)
        return real_is_user_session(self, session_id)

    monkeypatch.setattr(DesktopFeed, "_is_user_session", spy_is_user_session)

    feed = DesktopFeed(tmp_path)
    _token, names = feed._catalogue_probe()

    # Only the 2 uncached/stale dirs fell through to _is_user_session (0 opens for 19 cached).
    assert set(opened_origins) == {uncached_sid, mutated_sid}
    assert set(names) == set((*user_sids, *hidden_sids, uncached_sid))
    for sid in user_sids[1:]:
        assert feed._user_cache[sid] is True
    for sid in (*hidden_sids, uncached_sid, mutated_sid):
        assert feed._user_cache[sid] is False


def test_desktop_feed_prime_status_filters_hidden_subagents_before_state_many(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_prime_status() excludes hidden subagent directories before AttentionStore.state_many."""
    user_sids = [f"a0{i:010x}" for i in range(3)]
    subagent_sids = [f"b0{i:010x}" for i in range(40)]
    for sid in user_sids:
        _make_session(tmp_path, sid, origin="fork")
    for sid in subagent_sids:
        _make_session(tmp_path, sid, origin="subagent")

    # Populate origin cache so _catalogue_probe seeds _user_cache cleanly.
    catalogue_page(tmp_path, limit=50)

    seen_ids: list[list[str]] = []
    real_state_many = AttentionStore.state_many

    def spy_state_many(self: AttentionStore, conversations: Any) -> dict[str, dict[str, Any]]:
        identities = list(conversations)
        seen_ids.append(identities)
        return real_state_many(self, identities)

    monkeypatch.setattr(AttentionStore, "state_many", spy_state_many)

    feed = DesktopFeed(tmp_path)
    feed._take_baseline()

    assert seen_ids, "expected _prime_status to query AttentionStore.state_many for user sessions"
    queried = set(seen_ids[-1])
    assert queried == {f"session/{sid}" for sid in user_sids}
    assert not any(f"session/{sid}" in queried for sid in subagent_sids)


@pytest.mark.asyncio
async def test_desktop_feed_quiet_tick_batches_doorbells_into_one_background_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A quiet DesktopFeed._tick() dispatches 1 batched _poll_doorbells call via run_background."""
    _make_session(tmp_path, "c" * 12)
    executors = ServerExecutors()
    feed = DesktopFeed(tmp_path, executors=executors)
    try:
        feed._take_baseline()
        # Run one warm-up tick so all periodic probe timestamps and fingerprints are primed.
        await feed._tick()
        now = time.monotonic()
        feed._catalogue_probed_at = now
        feed._authoring_probed_at = now
        feed._avatar_probed_at = now
        feed._code_requests_probed_at = now
        feed._asks_probed_at = now
        feed._approvals_probed_at = now
        feed._voice_probed_at = now

        bg_calls: list[str] = []
        real_run_background = feed_mod.run_background

        async def spy_run_background(exec_arg: Any, func: Any, *args: Any, **kwargs: Any) -> Any:
            bg_calls.append(getattr(func, "__name__", repr(func)))
            return await real_run_background(exec_arg, func, *args, **kwargs)

        monkeypatch.setattr(feed_mod, "run_background", spy_run_background)

        await feed._tick()
        assert bg_calls == ["_poll_doorbells"]
    finally:
        await feed.close()
        executors.shutdown(wait=True)


@pytest.mark.asyncio
async def test_coalesced_schedule_refresh_watch_does_not_block_prompt_or_command_http_200(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """schedule_refresh_watch coalesces bursts, cancels on close, and never blocks POST 200."""
    # Part 1: Direct coalescing & cancellation proof on DesktopSessionBridge.
    class _DisposableRemote:
        async def dispose(self) -> None:
            return None

    bridge = DesktopSessionBridge(tmp_path, "d" * 12, str(tmp_path))
    bridge.remote = _DisposableRemote()  # type: ignore[assignment]
    first_entered = asyncio.Event()
    first_release = asyncio.Event()
    second_entered = asyncio.Event()
    second_release = asyncio.Event()
    watch_calls = 0

    async def fake_refresh_watch() -> None:
        nonlocal watch_calls
        watch_calls += 1
        if watch_calls == 1:
            first_entered.set()
            await first_release.wait()
        elif watch_calls == 2:
            second_entered.set()
            await second_release.wait()

    monkeypatch.setattr(bridge, "refresh_watch", fake_refresh_watch)

    bridge.schedule_refresh_watch()
    await asyncio.wait_for(first_entered.wait(), timeout=2.0)

    # Burst 4 more triggers while pass #1 is in-flight: must coalesce into exactly 1 follow-up.
    for _ in range(4):
        bridge.schedule_refresh_watch()
    first_release.set()
    await asyncio.wait_for(second_entered.wait(), timeout=2.0)
    assert watch_calls == 2

    # Closing the bridge cancels an in-flight scheduled refresh cleanly.
    await bridge.close()
    assert bridge._refresh_watch_task is None or bridge._refresh_watch_task.done()

    # Part 2: Real HTTP POST /messages and POST /commands return 200 while refresh_watch is parked.
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))

    session_id = "e" * 12
    route_watch_entered = asyncio.Event()
    route_watch_release = asyncio.Event()
    route_watch_calls = 0

    class _FakeRemote:
        is_cold = False
        supports_completion_ack = True

        async def dispose(self) -> None:
            return None

        async def bind_runtime(self, **_kwargs: Any) -> None:
            return None

        async def admit_prompt(self, *_args: Any, **_kwargs: Any) -> tuple[str, bool]:
            return ("queued", False)

        async def route_shared_slash(
            self,
            command: str,
            args: str,
            _images: Any = None,
            *,
            bridge_ack: bool = False,
            defer_ok: bool = False,
            request_id: str | None = None,
        ) -> dict[str, Any]:
            del command, args, bridge_ack, defer_ok, request_id
            return {"kind": "notice", "text": "ok", "style": "info"}

    route_bridge = DesktopSessionBridge(tmp_path, session_id, str(tmp_path))
    route_bridge.remote = _FakeRemote()  # type: ignore[assignment]

    async def parked_refresh_watch() -> None:
        nonlocal route_watch_calls
        route_watch_calls += 1
        route_watch_entered.set()
        await route_watch_release.wait()

    monkeypatch.setattr(route_bridge, "refresh_watch", parked_refresh_watch)

    class _StubPool:
        async def announce_admission(
            self, _sid: str, *, request_id: str, mode: str
        ) -> bool:
            del request_id, mode
            return False

        @contextlib.asynccontextmanager
        async def session(self, sid: str, *, read: bool = False):
            del read
            assert sid == session_id
            yield route_bridge

        def bump_list_epoch(self) -> None:
            return None

    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    app.state.desktop_sessions = _StubPool()
    app.include_router(routes_mod.router)

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {TOKEN}"},
        ) as client:
            msg_resp = await asyncio.wait_for(
                client.post(
                    f"/v1/desktop/sessions/{session_id}/messages",
                    json={
                        "request_id": "11111111-1111-4111-8111-111111111111",
                        "text": "hello",
                        "images": [],
                    },
                ),
                timeout=2.0,
            )
            assert msg_resp.status_code == 200, msg_resp.text
            assert not route_watch_release.is_set()

            cmd_resp = await asyncio.wait_for(
                client.post(
                    f"/v1/desktop/sessions/{session_id}/commands",
                    json={
                        "request_id": "22222222-2222-4222-8222-222222222222",
                        "command": "help",
                        "args": "",
                        "images": [],
                    },
                ),
                timeout=2.0,
            )
            assert cmd_resp.status_code == 200, cmd_resp.text
            assert not route_watch_release.is_set()

            await asyncio.wait_for(route_watch_entered.wait(), timeout=2.0)
            route_watch_release.set()
    finally:
        await route_bridge.close()
        receipts = getattr(app.state, "desktop_receipts", None)
        if receipts is not None:
            receipts.close()
