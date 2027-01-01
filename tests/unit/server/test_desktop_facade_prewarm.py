"""F3: a cold desktop facade built AHEAD of the click is served near-zero.

The ``[open-slow]`` breakdown names the cold facade build (``facade_ms``,
475-1,170 ms in the field) as the largest preheader stage of a cold open after
PR #6063 moved it off the bridge lock. These cases pin the bounded prewarm
built to take that work off the click:

* prewarm hit: the facade already built by ``prewarm_facade`` serves the open
  with a near-zero ``facade_s`` (what ``[open-slow]`` logs as ``facade_ms``)
  and NO second build;
* invalidation: a journal (or marker) that moved after the prewarm is detected
  at the first real acquire, the stale facade is discarded and rebuilt cold,
  and the open reports the real build time;
* a click racing a prewarm joins the same single-flight build (one build);
* the pool's warm registry is bounded (LRU eviction disposes the oldest idle
  facade) and the background queue warms a listed session and then yields a
  prewarm hit through the real ``session()`` door.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from fastapi import FastAPI

from local_operator.server.routes import desktop_sessions as routes
from local_operator.server.utils import desktop_sessions as module
from local_operator.tui.sidebar_pins import set_pin

pytestmark = pytest.mark.asyncio

SID = "feedfacecafe"


def _remote(*, disposed: list[str] | None = None) -> Any:
    async def dispose() -> None:
        if disposed is not None:
            disposed.append("disposed")

    async def attach_existing(*args: Any, **kwargs: Any) -> bool:
        return False

    return SimpleNamespace(
        is_cold=True,
        cold_reason="no-runtime",
        attaching=False,
        verified_at=None,
        dispose=dispose,
        attach_existing=attach_existing,
        set_refresh_callback=lambda callback: None,
        set_local_cwd_callback=lambda callback: None,
        subscribe=lambda callback: lambda: None,
        subscribe_frontend=lambda callback: SimpleNamespace(unsubscribe=lambda: None),
    )


async def _idle_attention(self: Any) -> None:
    """A poller that does nothing until the bridge cancels it."""
    await asyncio.Event().wait()


async def _drain_prewarm(pool: Any) -> None:
    """Wait until the pool's prewarm queue has drained (bounded wait)."""
    for _ in range(500):
        if (
            not pool._prewarm_candidates
            and pool._prewarm_timer is None
            and pool._prewarm_task is None
        ):
            break
        await asyncio.sleep(0.01)


def _first_open_paints(pool: Any) -> None:
    """Simulate the desktop's first ``/events`` open completing its snapshot paint.

    The boot-handoff tail waits for this (``_await_first_interactive_open``):
    only the handoff's first id warms before the first click. Tests that seed a
    multi-id handoff without opening the route call this so the carried tail
    proceeds, exactly as the real open's ``release_paint()`` would.
    """
    pool.hold_interactive_open()()


@pytest.fixture
def make_bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    def factory(*, transcript: bool = False, sleep_on_cold: float = 0.0) -> Any:
        directory = tmp_path / "sessions" / SID
        directory.mkdir(parents=True, exist_ok=True)
        if transcript:
            (directory / module.TRANSCRIPT_FILENAME).write_text("row\n")

        builds: list[Any] = []
        disposed: list[str] = []

        async def cold(*args: Any, **kwargs: Any) -> Any:
            if sleep_on_cold:
                await asyncio.sleep(sleep_on_cold)
            remote = _remote(disposed=disposed)
            builds.append(remote)
            return remote

        async def birth(*args: Any, **kwargs: Any) -> None:
            return None

        monkeypatch.setattr(module, "run_open_meta", birth)
        monkeypatch.setattr(module.AttachedSession, "cold", cold)
        monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
        bridge = module.DesktopSessionBridge(tmp_path, SID, str(tmp_path))
        return SimpleNamespace(bridge=bridge, builds=builds, tmp_path=tmp_path, disposed=disposed)

    return factory


async def test_a_prewarmed_facade_serves_the_open_with_near_zero_facade_ms(
    make_bridge: Any,
) -> None:
    rig = make_bridge()
    bridge = rig.bridge

    warmed = await bridge.prewarm_facade()
    assert warmed is not None
    assert len(rig.builds) == 1, "prewarm built the facade exactly once"
    assert bridge.remote is warmed

    timing = module.OpenFrameTiming(0.0)
    try:
        acquired = await bridge.acquire(control_only=True, open_timing=timing)

        assert acquired is warmed
        assert len(rig.builds) == 1, "a prewarmed facade must not be built a second time"
        assert timing.facade_s is not None, "a warm hit still reports its near-zero stage"
        assert timing.facade_s * 1000.0 < 50.0, f"facade_ms was {timing.facade_s * 1000.0:.1f}"
        assert bridge.users == 1
    finally:
        await bridge.close()


async def test_a_prewarmed_facade_is_discarded_and_rebuilt_when_the_journal_moves(
    make_bridge: Any,
) -> None:
    rig = make_bridge(transcript=True, sleep_on_cold=0.01)
    bridge = rig.bridge

    warmed = await bridge.prewarm_facade()
    assert warmed is not None and warmed is rig.builds[0]
    assert bridge.remote is warmed

    # The journal moves after the prewarm read it (an append changes the size
    # and mtime the signature fingerprints).
    transcript = rig.tmp_path / "sessions" / SID / module.TRANSCRIPT_FILENAME
    transcript.write_text("row\nanother row\n")

    timing = module.OpenFrameTiming(0.0)
    try:
        acquired = await bridge.acquire(control_only=True, open_timing=timing)

        assert acquired is rig.builds[1], "the stale warm facade must not be served"
        assert acquired is not warmed
        assert len(rig.builds) == 2, "a moved journal forces a fresh cold build"
        assert timing.facade_s is not None
        assert timing.facade_s >= 0.005, "the rebuild reports its real cold work, not zero"
        # The discarded facade is disposed through the ordinary teardown path.
        for _ in range(100):
            if rig.disposed:
                break
            await asyncio.sleep(0.005)
        assert rig.disposed == ["disposed"], "the stale warm facade was disposed"
    finally:
        await bridge.close()


async def test_a_click_racing_a_prewarm_joins_the_same_single_flight_build(
    make_bridge: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    rig = make_bridge()
    bridge = rig.bridge
    remote = _remote()
    gate = asyncio.Event()
    entered = asyncio.Event()
    builds: list[int] = []

    async def slow_facade(*args: Any, **kwargs: Any) -> Any:
        builds.append(1)
        entered.set()
        await gate.wait()
        bridge.remote = remote
        return remote

    monkeypatch.setattr(bridge, "_ensure_facade", slow_facade)
    # WARNING is the desktop serve default: the tracer must be visible there.
    caplog.set_level(logging.WARNING, logger=module.logger.name)
    timing = module.OpenFrameTiming(0.0)
    prewarm = asyncio.create_task(bridge.prewarm_facade())
    try:
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        click = asyncio.create_task(bridge.acquire(control_only=True, open_timing=timing))
        for _ in range(4):
            await asyncio.sleep(0)
        assert not click.done(), "the click must join the in-flight build"
        assert builds == [1], "the racing click started a second build"

        gate.set()
        warmed, acquired = await asyncio.wait_for(asyncio.gather(prewarm, click), timeout=2.0)

        assert warmed is remote and acquired is remote
        assert builds == [1], "one build served both the prewarm and the click"
        assert timing.facade_s is not None
        assert timing.facade_cold_open is False, "a prewarm join is not a cold open"
        assert any(
            "[facade-prewarm] decision=hit reason=prewarm-join" in record.getMessage()
            for record in caplog.records
        )
        assert not any(
            "decision=miss reason=cold" in record.getMessage() for record in caplog.records
        )
        assert bridge.users == 1
    finally:
        gate.set()
        await bridge.close()


async def test_the_warm_registry_is_bounded_and_evicts_the_oldest_idle_facade(
    tmp_path: Path,
) -> None:
    pool = module.DesktopSessions(tmp_path)
    disposed: list[str] = []
    bridges: list[module.DesktopSessionBridge] = []
    try:
        for index in range(module.WARM_FACADE_LIMIT + 1):
            session_id = f"{index:012x}"
            bridge = module.DesktopSessionBridge(tmp_path, session_id, str(tmp_path))

            async def dispose(sid: str = session_id) -> None:
                disposed.append(sid)

            setattr(bridge, "remote", SimpleNamespace(is_cold=True, dispose=dispose))
            bridge._facade_prewarmed = True
            bridge._facade_source_sig = module._facade_source_signature(tmp_path, session_id)
            pool.bridges[session_id] = bridge
            bridges.append(bridge)
            assert pool._register_warm_facade(session_id, bridge) is True

        assert len(pool._warm_facades) == module.WARM_FACADE_LIMIT
        oldest_sid = f"{0:012x}"
        assert oldest_sid not in pool._warm_facades, "the LRU entry was evicted at the cap"
        assert list(pool._warm_facades) == [
            f"{i:012x}" for i in range(1, module.WARM_FACADE_LIMIT + 1)
        ]

        disposals = list(pool._warm_disposals)
        if disposals:
            await asyncio.wait_for(asyncio.gather(*disposals, return_exceptions=True), timeout=2.0)
        for _ in range(50):
            if bridges[0].remote is None:
                break
            await asyncio.sleep(0.005)
        assert bridges[0].remote is None, "the evicted warm facade was disposed"
        assert disposed == [oldest_sid]
        assert pool.bridges.get(oldest_sid) is bridges[0], "the idle bridge shell stays"
    finally:
        await pool.close()


async def test_the_background_queue_warms_a_listed_session_for_a_prewarm_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = module.DesktopSessions(tmp_path)
    _first_open_paints(pool)
    session_id = await pool.create(str(tmp_path))
    remote = _remote()

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return remote

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    try:
        pool.schedule_facade_prewarm([session_id], delay_s=0.0)
        for _ in range(300):
            if session_id in pool._warm_facades:
                break
            await asyncio.sleep(0.01)

        bridge = pool.bridges[session_id]
        assert bridge.remote is remote, "the listed session's facade was built in the background"
        assert pool._warm_facades.get(session_id) is bridge

        timing = module.OpenFrameTiming(0.0)
        async with pool.session(session_id, control_only=True, timing=timing) as opened:
            assert opened is bridge
            assert opened.remote is remote
        assert timing.facade_s is not None and timing.facade_s * 1000.0 < 50.0
        pool._prune_warm_facades()
        assert session_id not in pool._warm_facades, "a viewed warm entry leaves the idle cache"
    finally:
        await pool.close()


async def test_a_recently_viewed_session_going_idle_queues_a_warm_rebuild(tmp_path: Path) -> None:
    """Last viewed: a viewed bridge that detaches is the likeliest switch-back."""
    pool = module.DesktopSessions(tmp_path)
    try:
        session_id = await pool.create(str(tmp_path))
        bridge = module.DesktopSessionBridge(tmp_path, session_id, str(tmp_path))
        pool.bridges[session_id] = bridge

        pool.note_viewed(session_id)
        pool._note_facade_detached(session_id)
        assert session_id in pool._prewarm_candidates
        assert pool._prewarm_timer is not None, "the bounded delayed queue was armed"

        # A session the pool no longer holds (evicted or forgotten) is never
        # resurrected by the last-viewed trigger.
        pool.bridges.pop(session_id)
        pool._prewarm_candidates.clear()
        pool._note_facade_detached(session_id)
        assert session_id not in pool._prewarm_candidates
    finally:
        await pool.close()


async def test_listed_ids_wait_for_an_attached_desktop_feed_before_scheduling(
    tmp_path: Path,
) -> None:
    """A bare listing remembers its head; a desktop feed attach arms it."""
    pool = module.DesktopSessions(tmp_path)
    try:
        session_id = await pool.create(str(tmp_path))
        pool.note_listed_sessions([session_id, "not-a-session-id", session_id])

        assert pool._listed_ids == (session_id,)
        assert pool._prewarm_candidates == []
        assert pool._prewarm_timer is None, "no background build for an unattached read"

        armed: list[list[str]] = []
        setattr(pool, "schedule_facade_prewarm", lambda ids, **kw: armed.append(list(ids)))
        pool.activate_listed_facade_prewarm()
        assert armed == [[session_id]]
        assert pool._listed_ids == (), "consumed ids are cleared (no replay on reconnect)"
        pool.activate_listed_facade_prewarm()
        assert armed == [[session_id]]
    finally:
        await pool.close()


async def test_a_changed_sidecar_invalidates_a_prewarmed_facade(make_bridge: Any) -> None:
    """MINOR-2: attachment/goal/roster sidecars folded into cold state count."""
    rig = make_bridge(transcript=True, sleep_on_cold=0.01)
    bridge = rig.bridge
    try:
        warmed = await bridge.prewarm_facade()
        assert warmed is rig.builds[0]
        # A sidecar changes without touching the transcript.
        (rig.tmp_path / "sessions" / SID / "goal.json").write_text('{"text": "new goal"}')
        acquired = await bridge.acquire(control_only=True)
        assert acquired is rig.builds[1], "a changed goal sidecar must invalidate the warm facade"
        assert len(rig.builds) == 2
    finally:
        await bridge.close()


async def test_a_warm_session_deleted_externally_fails_closed(make_bridge: Any) -> None:
    """MINOR-3: a warm facade whose directory vanished answers 404, never empty state."""
    rig = make_bridge(transcript=True)
    bridge = rig.bridge
    try:
        warmed = await bridge.prewarm_facade()
        assert warmed is rig.builds[0]
        shutil.rmtree(rig.tmp_path / "sessions" / SID)
        with pytest.raises(KeyError, match="Unknown session"):
            await bridge.acquire(control_only=True)
        assert len(rig.builds) == 1, "no empty facade was rebuilt over the missing directory"
        assert bridge.remote is None, "the stale warm facade was discarded"
        assert bridge.users == 0, "the failed acquire released its reference"
    finally:
        await bridge.close()


async def test_a_resident_deleted_session_fails_closed_through_the_pool_door(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR-3 at the pool door: no empty rebuild, and the shell is dropped."""
    pool = module.DesktopSessions(tmp_path)
    session_id = await pool.create(str(tmp_path))
    builds: list[object] = []

    async def cold(*args: Any, **kwargs: Any) -> Any:
        remote = _remote()
        builds.append(remote)
        return remote

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    try:
        assert await pool.prewarm_facade(session_id) is True
        assert len(builds) == 1
        shutil.rmtree(tmp_path / "sessions" / session_id)

        with pytest.raises(KeyError, match="Unknown session"):
            async with pool.session(session_id, control_only=True):
                pass
        assert len(builds) == 1, "the warm facade was discarded, not rebuilt empty"
        assert session_id not in pool._warm_facades

        # The resident shell left behind after the first refusal must itself
        # fail closed and be dropped on the next attempt.
        with pytest.raises(KeyError, match="Unknown session"):
            async with pool.session(session_id, control_only=True):
                pass
        assert session_id not in pool.bridges
        assert len(builds) == 1
    finally:
        await pool.close()


async def test_a_fifth_session_replaces_the_oldest_warm_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-1: the queue must still warm when the bounded LRU is full."""
    pool = module.DesktopSessions(tmp_path)
    _first_open_paints(pool)
    session_ids = [await pool.create(str(tmp_path)) for _ in range(module.WARM_FACADE_LIMIT + 1)]

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    try:
        for session_id in session_ids[: module.WARM_FACADE_LIMIT]:
            assert await pool.prewarm_facade(session_id) is True
        assert list(pool._warm_facades) == session_ids[: module.WARM_FACADE_LIMIT]

        pool.schedule_facade_prewarm([session_ids[-1]], delay_s=0.0)
        for _ in range(300):
            if session_ids[-1] in pool._warm_facades:
                break
            await asyncio.sleep(0.01)

        assert session_ids[-1] in pool._warm_facades, "the 5th session was never warmed"
        assert len(pool._warm_facades) == module.WARM_FACADE_LIMIT
        assert session_ids[0] not in pool._warm_facades, "the oldest entry was evicted"
        assert list(pool._warm_facades) == session_ids[1:], "LRU order: others shift, new last"
        assert pool.bridges[session_ids[-1]].remote is not None
    finally:
        await pool.close()


async def test_list_route_remembers_head_until_an_attached_feed_then_schedules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR-4/MINOR-1: the sidebar-head wiring and the attached-subscriber gate."""
    pool = module.DesktopSessions(tmp_path)
    session_id = await pool.create(str(tmp_path))
    scheduled: list[list[str]] = []
    remembered: list[list[str]] = []
    monkeypatch.setattr(
        pool, "schedule_facade_prewarm", lambda ids, **kw: scheduled.append(list(ids))
    )
    monkeypatch.setattr(
        pool, "note_listed_sessions", lambda ids, **kw: remembered.append(list(ids))
    )
    state = SimpleNamespace(
        config_manager=SimpleNamespace(config_dir=tmp_path),
        desktop_sessions=pool,
    )
    request = SimpleNamespace(app=SimpleNamespace(state=state))

    async def list_once() -> None:
        await routes.list_sessions(
            cast(Any, request),
            limit=100,
            include_archived=False,
            include_temporary=False,
            include_peers=False,
            scope_kind="",
            scope_name="",
            cursor="",
            sort="activity",
            with_counts=False,
            workspace_rest_id=[],
        )

    try:
        await list_once()
        assert scheduled == [], "no feed attached: no background prewarm"
        assert remembered and session_id in remembered[0]

        # The feed singleton persists after a connection ends; empty subscribers
        # means no surface is attached and the bare listing must still not warm.
        state.desktop_feed = SimpleNamespace(subscribers={}, status_stamps=lambda: None)
        await list_once()
        assert scheduled == []
        assert len(remembered) == 2

        state.desktop_feed = SimpleNamespace(
            subscribers={"sub-1": object()}, status_stamps=lambda: None
        )
        await list_once()
        assert scheduled and session_id in scheduled[-1]
    finally:
        await pool.close()


async def test_a_partial_limit_request_does_not_shrink_the_remembered_listed_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ?limit=1 attach probe must never replace a larger remembered head."""
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 60.0)
    pool = module.DesktopSessions(tmp_path)
    ids = [await pool.create(str(tmp_path)) for _ in range(5)]
    state = SimpleNamespace(
        config_manager=SimpleNamespace(config_dir=tmp_path),
        desktop_sessions=pool,
    )
    request = SimpleNamespace(app=SimpleNamespace(state=state))

    async def list_with(limit: int) -> None:
        await routes.list_sessions(
            cast(Any, request),
            limit=limit,
            include_archived=False,
            include_temporary=False,
            include_peers=False,
            scope_kind="",
            scope_name="",
            cursor="",
            sort="activity",
            with_counts=False,
            workspace_rest_id=[],
        )

    try:
        await list_with(100)
        remembered_head = pool._listed_ids
        assert len(remembered_head) == 5 and set(remembered_head) == set(ids)
        assert pool._listed_ids_complete is True

        await list_with(1)
        assert pool._listed_ids == remembered_head, "nor the remembered head"
        assert pool._listed_ids_complete is True
    finally:
        await pool.close()


async def test_a_partial_remembered_head_never_replaces_a_complete_one(
    tmp_path: Path,
) -> None:
    """A partial page fills only an empty/short partial remembered head."""
    pool = module.DesktopSessions(tmp_path)
    ids = [await pool.create(str(tmp_path)) for _ in range(5)]
    try:
        pool.note_listed_sessions(ids, complete=True)
        full = pool._listed_ids
        assert len(full) == 5
        pool.note_listed_sessions([ids[0]], complete=False)
        assert pool._listed_ids == full, "a partial page cannot replace a complete head"
        assert pool._listed_ids_complete is True

        # On an empty remembered head a partial page is remembered, flagged partial.
        pool._listed_ids = ()
        pool._listed_ids_complete = True
        pool.note_listed_sessions([ids[0]], complete=False)
        assert pool._listed_ids == (ids[0],)
        assert pool._listed_ids_complete is False
    finally:
        await pool.close()


async def test_desktop_events_route_activates_remembered_listed_prewarm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MINOR-4: a feed connect arms the remembered sidebar-head prewarm."""
    activated: list[int] = []
    pool = SimpleNamespace(activate_listed_facade_prewarm=lambda: activated.append(1))

    class _Feed:
        subscribers: dict[str, object] = {}

        async def subscribe_off_loop(self) -> str:
            return "sub-1"

        def unsubscribe(self, subscription: str) -> None:
            return None

        async def events(self, subscription: str) -> Any:
            if False:
                yield {}

    monkeypatch.setattr(routes, "feed", lambda request: _Feed())
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(desktop_sessions=pool)))
    await routes.desktop_events(cast(Any, request))
    assert activated == [1]


async def test_events_route_records_the_last_viewed_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR-4: opening an interactive stream records the session as viewed."""
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = module.DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    session_id = await pool.create(str(tmp_path))
    viewed: list[str] = []
    monkeypatch.setattr(pool, "note_viewed", lambda sid: viewed.append(sid))
    try:
        response = await routes.events(
            session_id,
            cast(Any, SimpleNamespace(app=app)),
            epoch=None,
            after_seq=0,
            frontend_replace=0,
        )
        assert viewed == [session_id]
        iterator = cast(Any, response.body_iterator)
        await anext(iterator)
        await iterator.aclose()
        await asyncio.sleep(0)
    finally:
        await pool.close()


async def test_the_list_route_prioritises_pinned_sessions_for_prewarm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pinned row the user keeps clicking leads the bounded prewarm head."""
    pool = module.DesktopSessions(tmp_path)
    unpinned = await pool.create(str(tmp_path))
    pinned = await pool.create(str(tmp_path))
    assert set_pin(tmp_path, pinned, True) is True
    scheduled: list[list[str]] = []
    monkeypatch.setattr(
        pool, "schedule_facade_prewarm", lambda ids, **kw: scheduled.append(list(ids))
    )
    state = SimpleNamespace(
        config_manager=SimpleNamespace(config_dir=tmp_path),
        desktop_sessions=pool,
        desktop_feed=SimpleNamespace(subscribers={"sub-1": object()}, status_stamps=lambda: None),
    )
    request = SimpleNamespace(app=SimpleNamespace(state=state))
    try:
        await routes.list_sessions(
            cast(Any, request),
            limit=100,
            include_archived=False,
            include_temporary=False,
            include_peers=False,
            scope_kind="",
            scope_name="",
            cursor="",
            sort="activity",
            with_counts=False,
            workspace_rest_id=[],
        )
        assert scheduled, "an attached feed schedules the sidebar prewarm"
        candidate_ids = scheduled[-1]
        assert candidate_ids[0] == pinned
        assert set(candidate_ids) == {pinned, unpinned}
    finally:
        await pool.close()


async def test_the_queue_warms_the_head_candidates_and_stops_at_the_lru_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A batch ordered most-likely-first keeps its HEAD, not its tail, in the LRU."""
    pool = module.DesktopSessions(tmp_path)
    _first_open_paints(pool)
    ids = [await pool.create(str(tmp_path)) for _ in range(module.WARM_FACADE_LIMIT + 2)]

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 0.0)
    builds: list[str] = []
    original = pool.prewarm_facade

    async def counting(session_id: str, **kwargs: Any) -> bool:
        builds.append(session_id)
        return await original(session_id, **kwargs)

    monkeypatch.setattr(pool, "prewarm_facade", counting)
    caplog.set_level(logging.WARNING, logger=module.logger.name)
    try:
        pool.schedule_facade_prewarm(ids, delay_s=0.0)
        for _ in range(500):
            if len(pool._warm_facades) >= module.WARM_FACADE_LIMIT and pool._prewarm_task is None:
                break
            await asyncio.sleep(0.01)

        assert list(pool._warm_facades) == ids[: module.WARM_FACADE_LIMIT]
        assert builds == ids[: module.WARM_FACADE_LIMIT]
        assert any(
            "[facade-prewarm] decision=warm reason=list" in record.getMessage()
            for record in caplog.records
        )
        # Re-listing the unchanged head builds nothing (no background storm)
        # and logs nothing at the default desktop WARNING level.
        caplog.clear()
        pool.schedule_facade_prewarm(ids, delay_s=0.0)
        await asyncio.sleep(0.05)
        assert builds == ids[: module.WARM_FACADE_LIMIT]
        assert list(pool._warm_facades) == ids[: module.WARM_FACADE_LIMIT]
        assert not [
            record for record in caplog.records if "[facade-prewarm]" in record.getMessage()
        ], "an idle list poll schedules no build and stays quiet at WARNING"
    finally:
        await pool.close()


async def test_a_scheduled_prewarm_with_nothing_to_build_stays_quiet_at_default_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A focus schedule whose queue pass builds nothing emits no WARNING line."""
    pool = module.DesktopSessions(tmp_path)
    session_id = await pool.create(str(tmp_path))
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 0.0)
    caplog.set_level(logging.WARNING, logger=module.logger.name)
    try:
        # A viewed session whose bridge went idle queues a focus prewarm...
        pool.bridges[session_id] = module.DesktopSessionBridge(tmp_path, session_id, str(tmp_path))
        pool.note_viewed(session_id)
        pool._note_facade_detached(session_id)
        assert pool._prewarm_candidates == [session_id]
        # ...but by the time the queue runs the session is a draft (nothing is
        # built, warmed stays 0), so the default desktop WARNING log stays quiet.
        pool.drafts[session_id] = cast(Any, object())
        for _ in range(500):
            if (
                not pool._prewarm_candidates
                and pool._prewarm_timer is None
                and pool._prewarm_task is None
            ):
                break
            await asyncio.sleep(0.01)
        assert pool._warm_facades == {}
        assert not [
            record for record in caplog.records if "[facade-prewarm]" in record.getMessage()
        ], "a prewarm that finds nothing to build must not reach the WARNING log"
    finally:
        await pool.close()


async def test_a_cold_clicked_session_outranks_the_list_head_and_survives_poll_churn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cold-click follow-up: a clicked session is warmed first and is not evicted by a list."""
    pool = module.DesktopSessions(tmp_path)
    _first_open_paints(pool)
    clicked = await pool.create(str(tmp_path))
    heads = [await pool.create(str(tmp_path)) for _ in range(module.WARM_FACADE_LIMIT + 1)]

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 0.0)
    builds: list[str] = []
    original = pool.prewarm_facade

    async def counting(session_id: str, **kwargs: Any) -> bool:
        builds.append(session_id)
        return await original(session_id, **kwargs)

    monkeypatch.setattr(pool, "prewarm_facade", counting)
    try:
        # The user's click was cold: remember it, then its bridge goes idle.
        pool.bridges[clicked] = module.DesktopSessionBridge(tmp_path, clicked, str(tmp_path))
        pool.note_viewed(clicked)
        pool.note_facade_cold_open(clicked)
        assert len(pool._cold_open_focus) <= module.WARM_FACADE_CANDIDATE_LIMIT
        pool._note_facade_detached(clicked)
        assert pool._prewarm_candidates[0] == clicked
        assert clicked not in pool._cold_open_focus, "the marker is consumed once"

        # A sidebar poll with a full fresh head lands before the queue runs.
        pool.schedule_facade_prewarm(heads, delay_s=0.0)
        assert pool._prewarm_candidates[0] == clicked, "focus survives list churn"
        assert len(pool._prewarm_candidates) <= module.WARM_FACADE_CANDIDATE_LIMIT

        for _ in range(500):
            if clicked in pool._warm_facades and pool._prewarm_task is None:
                break
            await asyncio.sleep(0.01)

        assert builds[0] == clicked, "the clicked session warmed ahead of the list head"
        assert pool._warm_priorities[clicked] == 0
        assert list(pool._warm_facades) == [clicked] + heads[: module.WARM_FACADE_LIMIT - 1]

        # A later list head cannot evict the focus-warmed entry at the cap.
        pool.schedule_facade_prewarm([heads[-1]], delay_s=0.0)
        await asyncio.sleep(0.05)
        assert clicked in pool._warm_facades
        assert heads[0] not in pool._warm_facades, "the list tail rotated instead"
    finally:
        await pool.close()


async def test_events_route_marks_a_cold_open_for_followup_prewarm_and_refreshes_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cold open leaves a follow-up marker; the stream end re-stamps last-viewed."""
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = module.DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    session_id = await pool.create(str(tmp_path))
    viewed: list[str] = []
    cold_opens: list[str] = []
    monkeypatch.setattr(pool, "note_viewed", lambda sid: viewed.append(sid))
    monkeypatch.setattr(pool, "note_facade_cold_open", lambda sid: cold_opens.append(sid))
    try:
        response = await routes.events(
            session_id,
            cast(Any, SimpleNamespace(app=app)),
            epoch=None,
            after_seq=0,
            frontend_replace=0,
        )
        assert cold_opens == [session_id], "a cold open queues the follow-up prewarm"
        assert viewed == [session_id]
        iterator = cast(Any, response.body_iterator)
        await anext(iterator)
        await iterator.aclose()
        await asyncio.sleep(0)
        assert (
            viewed[-1] == session_id and len(viewed) >= 2
        ), "stream end refreshes last-viewed for the after-detach warm"
    finally:
        await pool.close()


async def test_prewarm_hit_miss_and_stale_decisions_are_logged(
    make_bridge: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Cheap ``[facade-prewarm]`` lines make the hit rate trackable live."""
    caplog.set_level(logging.WARNING, logger=module.logger.name)
    rig = make_bridge(transcript=True, sleep_on_cold=0.01)
    bridge = rig.bridge
    try:
        timing = module.OpenFrameTiming(0.0)
        warmed = await bridge.prewarm_facade()
        assert warmed is rig.builds[0]
        await bridge.acquire(control_only=True, open_timing=timing)
        assert timing.facade_cold_open is False
        await bridge.release()
        assert any(
            "[facade-prewarm] decision=hit reason=prewarm" in record.getMessage()
            for record in caplog.records
        )

        # A facade that moved since the prewarm logs the fingerprint stale path.
        await bridge.prewarm_facade()
        (rig.tmp_path / "sessions" / SID / module.GOAL_SIDECAR_NAME).write_text('{"text": "moved"}')
        timing = module.OpenFrameTiming(0.0)
        await bridge.acquire(control_only=True, open_timing=timing)
        assert timing.facade_cold_open is True
        await bridge.release()
        assert any(
            "[facade-prewarm] decision=stale reason=fingerprint" in record.getMessage()
            for record in caplog.records
        )
    finally:
        await bridge.close()

    caplog.clear()
    rig = make_bridge(transcript=True)
    bridge = rig.bridge
    try:
        timing = module.OpenFrameTiming(0.0)
        await bridge.acquire(control_only=True, open_timing=timing)
        assert timing.facade_cold_open is True
        assert any(
            "[facade-prewarm] decision=miss reason=cold" in record.getMessage()
            for record in caplog.records
        )
    finally:
        await bridge.close()


async def test_focus_protection_is_capped_so_list_candidates_are_never_starved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR: viewing many sessions must not lock the whole warm LRU to focus."""
    pool = module.DesktopSessions(tmp_path)
    _first_open_paints(pool)
    viewed = [await pool.create(str(tmp_path)) for _ in range(module.WARM_FACADE_LIMIT)]
    listed = await pool.create(str(tmp_path))

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 0.0)
    try:
        for session_id in viewed:
            pool.bridges[session_id] = module.DesktopSessionBridge(
                tmp_path, session_id, str(tmp_path)
            )
            pool.note_viewed(session_id)
            pool._note_facade_detached(session_id)

        for _ in range(500):
            if len(pool._warm_facades) == module.WARM_FACADE_LIMIT and pool._prewarm_task is None:
                break
            await asyncio.sleep(0.01)

        assert set(pool._warm_facades) == set(viewed)
        protected = [sid for sid in pool._warm_facades if pool._effective_warm_priority(sid) == 0]
        assert len(protected) == module.WARM_FACADE_FOCUS_LIMIT

        pool.schedule_facade_prewarm([listed], delay_s=0.0)
        for _ in range(500):
            if listed in pool._warm_facades:
                break
            await asyncio.sleep(0.01)

        assert listed in pool._warm_facades, "a list candidate still warms at the cap"
        assert len(pool._warm_facades) == module.WARM_FACADE_LIMIT
    finally:
        await pool.close()


async def test_an_expired_focus_entry_is_demoted_and_evictable_by_a_list_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR delay half: a focus entry past its TTL demotes to list priority."""
    pool = module.DesktopSessions(tmp_path)
    _first_open_paints(pool)
    ids = [await pool.create(str(tmp_path)) for _ in range(module.WARM_FACADE_LIMIT + 1)]

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 0.0)
    try:
        for session_id in ids[: module.WARM_FACADE_LIMIT]:
            assert await pool.prewarm_facade(session_id) is True
        expired = ids[0]
        for session_id in ids[: module.WARM_FACADE_FOCUS_LIMIT]:
            pool._mark_warm_focus(session_id)
        assert pool._effective_warm_priority(expired) == 0
        pool._warm_focus_at[expired] -= module.WARM_FACADE_FOCUS_TTL_S + 1.0
        assert pool._effective_warm_priority(expired) == 1

        pool.schedule_facade_prewarm([ids[-1]], delay_s=0.0)
        for _ in range(500):
            if ids[-1] in pool._warm_facades:
                break
            await asyncio.sleep(0.01)

        assert ids[-1] in pool._warm_facades
        assert expired not in pool._warm_facades, "the TTL-demoted entry was the victim"
        assert len(pool._warm_facades) == module.WARM_FACADE_LIMIT
    finally:
        await pool.close()


async def test_a_failed_build_keeps_the_selected_warm_victim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR: the victim is dropped only after the replacement build succeeds."""
    pool = module.DesktopSessions(tmp_path)
    ids = [await pool.create(str(tmp_path)) for _ in range(module.WARM_FACADE_LIMIT + 1)]

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 0.0)
    try:
        for session_id in ids[: module.WARM_FACADE_LIMIT]:
            assert await pool.prewarm_facade(session_id) is True
        assert list(pool._warm_facades) == ids[: module.WARM_FACADE_LIMIT]

        async def failing(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("cold build failed")

        monkeypatch.setattr(module.AttachedSession, "cold", failing)
        pool.schedule_facade_prewarm([ids[-1]], delay_s=0.0)
        for _ in range(500):
            if (
                not pool._prewarm_candidates
                and pool._prewarm_timer is None
                and pool._prewarm_task is None
            ):
                break
            await asyncio.sleep(0.01)

        assert ids[-1] not in pool._warm_facades
        assert (
            list(pool._warm_facades) == ids[: module.WARM_FACADE_LIMIT]
        ), "the selected victim must survive a failed replacement build"
    finally:
        await pool.close()


async def test_the_last_viewed_window_covers_the_passive_live_dwell() -> None:
    assert module.WARM_FACADE_VIEW_WINDOW_S >= (
        module.PASSIVE_LIVE_DWELL_S + module.RECONNECT_DWELL_S
    )


async def test_boot_arms_prewarm_from_the_store_without_a_list_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session store's sidebar head arms the warm queue at boot, no list needed."""
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 0.0)
    seeder = module.DesktopSessions(tmp_path)
    ids = [await seeder.create(str(tmp_path)) for _ in range(2)]
    await seeder.close()
    expected = module.listed_facade_head_ids(tmp_path)
    assert len(expected) == 2 and set(expected) == set(ids)

    builds: list[str] = []

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)

    app = SimpleNamespace(
        state=SimpleNamespace(config_manager=SimpleNamespace(config_dir=tmp_path), executors=None)
    )
    try:
        armed = await routes.arm_boot_listed_facade_prewarm(app)
        assert armed == 2
        pool = app.state.desktop_sessions
        assert isinstance(pool, module.DesktopSessions)
        # The boot prewarm waits for the first interactive paint; paint it.
        _first_open_paints(pool)
        for _ in range(300):
            if (
                len(pool._warm_facades) == 2
                and not pool._prewarm_candidates
                and pool._prewarm_task is None
                and pool._prewarm_timer is None
            ):
                break
            await asyncio.sleep(0.01)
        assert set(pool._warm_facades) == set(expected), "boot built the listed facades"
        assert builds == list(expected), "no list request was needed to arm the queue"

        timing = module.OpenFrameTiming(0.0)
        async with pool.session(expected[0], control_only=True, timing=timing) as opened:
            assert opened.remote is not None
        assert timing.facade_s is not None and timing.facade_s * 1000.0 < 50.0
        assert builds == list(expected), "the open reused the warm facade (no second build)"
        assert timing.facade_cold_open is False
        assert not (tmp_path / "desktop-listed-facade-ids.json").exists(), "no store written"
    finally:
        pool = getattr(app.state, "desktop_sessions", None)
        if isinstance(pool, module.DesktopSessions):
            await pool.close()


async def test_a_cold_open_without_boot_prewarm_pays_the_facade_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before/after baseline: with no sessions the first open is cold."""
    builds: list[str] = []

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        await asyncio.sleep(0.02)
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    app = SimpleNamespace(
        state=SimpleNamespace(config_manager=SimpleNamespace(config_dir=tmp_path), executors=None)
    )
    assert await routes.arm_boot_listed_facade_prewarm(app) == 0
    assert getattr(app.state, "desktop_sessions", None) is None

    pool = module.DesktopSessions(tmp_path)
    session_id = await pool.create(str(tmp_path))
    try:
        timing = module.OpenFrameTiming(0.0)
        async with pool.session(session_id, control_only=True, timing=timing) as opened:
            assert opened.remote is not None
        assert timing.facade_s is not None and timing.facade_s * 1000.0 >= 15.0
        assert timing.facade_cold_open is True
        assert builds == [session_id]
    finally:
        await pool.close()


async def test_missing_or_unreadable_store_is_tolerated_at_boot(tmp_path: Path) -> None:
    assert module.listed_facade_head_ids(tmp_path) == ()
    app = SimpleNamespace(
        state=SimpleNamespace(config_manager=SimpleNamespace(config_dir=tmp_path), executors=None)
    )
    assert await routes.arm_boot_listed_facade_prewarm(app) == 0
    assert getattr(app.state, "desktop_sessions", None) is None, "no work for an empty store"

    (tmp_path / "sessions").write_text("not a directory", encoding="utf-8")
    assert module.listed_facade_head_ids(tmp_path) == ()
    assert await routes.arm_boot_listed_facade_prewarm(app) == 0
    assert getattr(app.state, "desktop_sessions", None) is None


async def test_an_empty_list_remembers_nothing_and_starts_nothing(tmp_path: Path) -> None:
    pool = module.DesktopSessions(tmp_path)
    try:
        session_id = await pool.create(str(tmp_path))
        pool.note_listed_sessions([session_id])
        assert pool._listed_ids == (session_id,)

        pool.note_listed_sessions([])
        assert pool._listed_ids == ()
        assert pool._prewarm_candidates == []
        assert pool._prewarm_timer is None
        assert pool._prewarm_task is None
    finally:
        await pool.close()


async def test_store_derived_candidates_skip_deleted_archived_temporary_and_lead_with_pins(
    tmp_path: Path,
) -> None:
    from local_operator.session.archived import set_archived
    from local_operator.session.temporary import write_mark

    pool = module.DesktopSessions(tmp_path)
    kept = await pool.create(str(tmp_path))
    pinned = await pool.create(str(tmp_path))
    archived = await pool.create(str(tmp_path))
    temporary = await pool.create(str(tmp_path))
    removed = await pool.create(str(tmp_path))
    await pool.close()
    set_archived(tmp_path, archived, True)
    assert write_mark(tmp_path, temporary, True, by="cli").ok
    shutil.rmtree(tmp_path / "sessions" / removed)
    assert set_pin(tmp_path, pinned, True) is True

    listed = module.listed_facade_head_ids(tmp_path)
    assert listed == (
        pinned,
        kept,
    ), "pinned first, then the rest; deleted/archived/temporary skipped"


async def test_store_derived_boot_head_follows_activity_order_not_birth_order(
    tmp_path: Path,
) -> None:
    """The desktop sidebar head is read in activity order; boot must match it."""
    from local_operator.session.creation import ensure_session_created_at

    recently_active = "aaaaaaaaaaaa"
    newer_but_idle = "bbbbbbbbbbbb"
    for session_id, created, activity in (
        (recently_active, 1_000.0, 5_000.0),
        (newer_but_idle, 2_000.0, 3_000.0),
    ):
        directory = tmp_path / "sessions" / session_id
        directory.mkdir(parents=True)
        ensure_session_created_at(directory, created)
        transcript = directory / "transcript.jsonl"
        transcript.write_text("{}\n", encoding="utf-8")
        os.utime(transcript, (activity, activity))

    listed = module.listed_facade_head_ids(tmp_path)
    assert listed == (
        recently_active,
        newer_but_idle,
    ), "an old-created recently-active session leads the boot head"


async def test_an_open_during_boot_prewarm_joins_the_single_flight_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 0.0)
    seeder = module.DesktopSessions(tmp_path)
    await seeder.create(str(tmp_path))
    await seeder.create(str(tmp_path))
    await seeder.close()
    expected = module.listed_facade_head_ids(tmp_path)
    assert len(expected) == 2
    top = expected[0]

    builds: list[str] = []
    entered = asyncio.Event()
    gate = asyncio.Event()

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        if session_id == top:
            entered.set()
            await gate.wait()
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    app = SimpleNamespace(
        state=SimpleNamespace(config_manager=SimpleNamespace(config_dir=tmp_path), executors=None)
    )
    assert await routes.arm_boot_listed_facade_prewarm(app) == 2
    pool = app.state.desktop_sessions
    assert isinstance(pool, module.DesktopSessions)
    try:
        # The boot listed prewarm is parked at the first-paint gate until the
        # desktop's first open paints.
        _first_open_paints(pool)
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        timing = module.OpenFrameTiming(0.0)

        async def open_once() -> None:
            async with pool.session(top, control_only=True, timing=timing) as opened:
                assert opened.remote is not None

        open_task = asyncio.create_task(open_once())
        for _ in range(5):
            await asyncio.sleep(0)
        assert not open_task.done(), "the open joined the in-flight prewarm build"
        assert builds == [top], "the open started a second facade build"

        gate.set()
        await asyncio.wait_for(open_task, timeout=2.0)
        assert builds.count(top) == 1, "one build served the prewarm and the open"
        assert timing.facade_s is not None
        assert timing.facade_cold_open is False, "a prewarm join is not a cold open"
    finally:
        gate.set()
        await pool.close()


async def test_an_open_does_not_wait_behind_the_bounded_prewarm_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 0.0)
    seeder = module.DesktopSessions(tmp_path)
    await seeder.create(str(tmp_path))
    await seeder.create(str(tmp_path))
    await seeder.close()
    expected = module.listed_facade_head_ids(tmp_path)
    assert len(expected) == 2
    top = expected[0]
    looked_at = expected[1]

    builds: list[str] = []
    entered = asyncio.Event()
    gate = asyncio.Event()

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        if session_id == top:
            entered.set()
            await gate.wait()
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    app = SimpleNamespace(
        state=SimpleNamespace(config_manager=SimpleNamespace(config_dir=tmp_path), executors=None)
    )
    assert await routes.arm_boot_listed_facade_prewarm(app) == 2
    pool = app.state.desktop_sessions
    assert isinstance(pool, module.DesktopSessions)
    try:
        # The boot listed prewarm is parked at the first-paint gate until the
        # desktop's first open paints.
        _first_open_paints(pool)
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        timing = module.OpenFrameTiming(0.0)
        async with pool.session(looked_at, control_only=True, timing=timing) as opened:
            assert opened.remote is not None
        assert builds.count(looked_at) == 1, "the viewed session built exactly once"
        assert timing.facade_s is not None
    finally:
        gate.set()
        await pool.close()


async def test_a_move_handoff_is_one_shot_pid_scoped_and_bounded(tmp_path: Path) -> None:
    """The pre-move marker is staged 0600, consumed once, and never trusted across pids."""
    import json
    import time

    write = module.write_prewarm_handoff
    assert write(tmp_path, ["not-an-id", "../escape"]) == 0
    assert write(tmp_path, ["c977b809dbfe", "1375449bf925", "c977b809dbfe"]) == 2
    path = module.prewarm_handoff_path(tmp_path)
    assert path.exists()
    assert (path.stat().st_mode & 0o777) == 0o600
    assert module.consume_prewarm_handoff(tmp_path) == ("c977b809dbfe", "1375449bf925")
    assert module.consume_prewarm_handoff(tmp_path) == ()
    assert not path.exists(), "the consumed handoff is removed"

    # A handoff from another process is ignored AND removed (normal restart).
    write(tmp_path, ["c977b809dbfe"])
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["pid"] = os.getpid() + 1
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert module.consume_prewarm_handoff(tmp_path) == ()
    assert not path.exists(), "a foreign-pid handoff is cleaned up"

    # An expired handoff is ignored and removed too.
    write(tmp_path, ["c977b809dbfe"])
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["written_at"] = time.time() - module.PREWARM_HANDOFF_MAX_AGE_S - 1.0
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert module.consume_prewarm_handoff(tmp_path) == ()
    assert not path.exists()


async def test_the_outcome_record_shows_the_written_then_consumed_handoff(tmp_path: Path) -> None:
    """A move leaves a durable record beside the marker of what was written and seeded."""
    import json

    record_path = module.prewarm_handoff_record_path(tmp_path)
    assert not record_path.exists()
    assert module.write_prewarm_handoff(tmp_path, ["c977b809dbfe", "1375449bf925"]) == 2
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["consumed"] is None and record["skipped"] is None
    assert record["written"]["pid"] == os.getpid()
    assert record["written"]["ids"] == ["c977b809dbfe", "1375449bf925"]
    assert record["written"]["count"] == 2
    assert isinstance(record["written"]["at"], float)
    assert (record_path.stat().st_mode & 0o777) == 0o600
    assert record_path.suffix != ".json", "invisible to the *.json serve-record scanners"

    assert module.consume_prewarm_handoff(tmp_path) == ("c977b809dbfe", "1375449bf925")
    assert not module.prewarm_handoff_path(tmp_path).exists(), "one-shot marker still removed"
    consumed = json.loads(record_path.read_text(encoding="utf-8"))
    assert consumed["consumed"]["pid"] == os.getpid()
    assert consumed["consumed"]["seeded"] == 2
    assert consumed["consumed"]["first"] == "c977b809dbfe"
    assert isinstance(consumed["consumed"]["at"], float)
    assert "reason" not in consumed["consumed"]
    assert consumed["written"]["ids"] == ["c977b809dbfe", "1375449bf925"], "write is kept"
    assert consumed["skipped"] is None

    # A fresh write starts a new cycle and clears the previous consume.
    assert module.write_prewarm_handoff(tmp_path, ["c977b809dbfe"]) == 1
    fresh = json.loads(record_path.read_text(encoding="utf-8"))
    assert fresh["written"]["ids"] == ["c977b809dbfe"]
    assert fresh["written"]["count"] == 1
    assert fresh["consumed"] is None


async def test_a_rejected_handoff_is_recorded_as_consumed_with_zero_seeded(
    tmp_path: Path,
) -> None:
    """A present-but-rejected marker still records why nothing was seeded."""
    import json
    import time

    path = module.prewarm_handoff_path(tmp_path)
    record_path = module.prewarm_handoff_record_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text("{not json", encoding="utf-8")
    assert module.consume_prewarm_handoff(tmp_path) == ()
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["consumed"]["seeded"] == 0
    assert record["consumed"]["first"] is None
    assert record["consumed"]["reason"] == "unreadable"
    assert not path.exists()

    assert module.write_prewarm_handoff(tmp_path, ["c977b809dbfe"]) == 1
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["pid"] = os.getpid() + 1
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert module.consume_prewarm_handoff(tmp_path) == ()
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["consumed"]["seeded"] == 0
    assert record["consumed"]["reason"] == "other-pid"
    assert record["written"]["ids"] == ["c977b809dbfe"], "rebuilt from the marker itself"

    assert module.write_prewarm_handoff(tmp_path, ["c977b809dbfe"]) == 1
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["written_at"] = time.time() - module.PREWARM_HANDOFF_MAX_AGE_S - 1.0
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert module.consume_prewarm_handoff(tmp_path) == ()
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["consumed"]["reason"] == "stale"
    assert not path.exists()


async def test_a_skipped_handoff_is_recorded_written_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No valid ids records the attempt so a reader can tell it was skipped."""
    import json

    assert module.write_prewarm_handoff(tmp_path, ["not-an-id"]) == 0
    record = json.loads(module.prewarm_handoff_record_path(tmp_path).read_text(encoding="utf-8"))
    assert record["written"] is None and record["consumed"] is None
    assert record["skipped"]["pid"] == os.getpid()
    assert record["skipped"]["reason"] == "no valid session ids"
    assert not module.prewarm_handoff_path(tmp_path).exists()


async def test_an_unwritable_record_path_never_breaks_write_or_consume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record is observe-only: a broken path leaves the handoff working."""
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(
        module, "prewarm_handoff_record_path", lambda config_dir: blocker / "record"
    )
    assert module.write_prewarm_handoff(tmp_path, ["c977b809dbfe"]) == 1
    assert module.prewarm_handoff_path(tmp_path).exists()
    assert module.consume_prewarm_handoff(tmp_path) == ("c977b809dbfe",)
    assert not module.prewarm_handoff_path(tmp_path).exists(), "one-shot removal still happens"
    module.record_prewarm_handoff_skipped(tmp_path, "test")
    assert module.write_prewarm_handoff(tmp_path, ["not-an-id"]) == 0


async def test_the_moved_images_boot_prewarm_warms_the_handoff_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a serve move, the carried hot session leads the boot queue."""
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 60.0)  # hold the store head settle
    seeder = module.DesktopSessions(tmp_path)
    await seeder.create(str(tmp_path))
    await seeder.create(str(tmp_path))
    await seeder.create(str(tmp_path))
    await seeder.close()
    listed = module.listed_facade_head_ids(tmp_path)
    assert len(listed) == 3
    hot = listed[-1]  # the store-derived head would warm it LAST
    builds: list[str] = []

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    assert module.write_prewarm_handoff(tmp_path, [hot]) == 1
    app = SimpleNamespace(
        state=SimpleNamespace(config_manager=SimpleNamespace(config_dir=tmp_path), executors=None)
    )
    assert await routes.arm_boot_listed_facade_prewarm(app) == 3
    pool = app.state.desktop_sessions
    assert isinstance(pool, module.DesktopSessions)
    try:
        for _ in range(300):
            if builds:
                break
            await asyncio.sleep(0.01)
        assert builds[0] == hot, "the carried hot session was built before any list head"
        timing = module.OpenFrameTiming(0.0)
        async with pool.session(hot, control_only=True, timing=timing) as opened:
            assert opened.remote is not None
        assert timing.facade_s is not None and timing.facade_s * 1000.0 < 50.0
        assert builds.count(hot) == 1, "the first post-move open reused the warm facade"
        assert timing.facade_cold_open is False
        assert not module.prewarm_handoff_path(tmp_path).exists()
    finally:
        await pool.close()


async def test_the_bounded_boot_warm_wait_swallows_failure_and_never_cancels() -> None:
    """``_wait_handoff_warm``: done-stays-true on failure, timeout leaves it running.

    The boot yield awaits the handoff warm task; a failed warm must be
    swallowed exactly as the background pass's own contract does, and an
    expired budget must return False WITHOUT cancelling the task (the first
    open after readiness still joins that build).
    """
    from local_operator.server import app as app_module

    async def boom() -> None:
        raise RuntimeError("warm failed")

    failed = asyncio.create_task(boom())
    for _ in range(5):
        await asyncio.sleep(0)
    assert await app_module._wait_handoff_warm(failed, 1.0) is True

    gate = asyncio.Event()

    async def slow() -> None:
        await gate.wait()

    slow_task = asyncio.create_task(slow())
    assert await app_module._wait_handoff_warm(slow_task, 0.02) is False
    assert not slow_task.done(), "a timed-out wait leaves the warm task running"
    gate.set()
    await slow_task
    assert await app_module._wait_handoff_warm(slow_task, 0.0) is True


async def test_prewarm_handoff_ids_orders_viewed_then_focus_warm_then_warm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    pool = module.DesktopSessions(tmp_path)
    try:
        ids = [await pool.create(str(tmp_path)) for _ in range(4)]
        for sid in ids[:3]:
            assert await pool.prewarm_facade(sid) is True
        pool._mark_warm_focus(ids[0])
        pool.note_viewed(ids[3])
        handoff = pool.prewarm_handoff_ids()
        assert handoff[0] == ids[3], "the just-viewed session leads the handoff"
        assert handoff[1] == ids[0], "the focus-protected warm entry follows"
        assert set(handoff) == set(ids), "all warm entries are still carried behind it"
        assert handoff.count(ids[0]) == 1
    finally:
        await pool.close()


async def test_a_corrupt_or_truncated_handoff_is_consumed_as_empty(tmp_path: Path) -> None:
    """A torn or non-object payload is ignored AND removed, never a boot failure."""
    path = module.prewarm_handoff_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for raw in ("{not json", '["c977b809dbfe"]', '{"pid": 1}', "null", ""):
        path.write_text(raw, encoding="utf-8")
        assert module.consume_prewarm_handoff(tmp_path) == ()
        assert not path.exists(), f"corrupt payload {raw!r} must be cleaned up"


async def test_the_handoff_is_invisible_to_the_serve_record_namespace(tmp_path: Path) -> None:
    """The serve-record scanners glob *.json; the handoff must not look like a record.

    `lop update` runs reaping `serve_registry.scan()` every 0.2 s while the moved
    daemon boots, and `update._serve_records_under` marks an unparseable *.json
    entry unreadable (keeping every generation). Both must leave the handoff
    alone and readable while it exists.
    """
    from local_operator import update
    from local_operator.server import registry as serve_registry

    record = serve_registry.ServeRecord(
        pid=os.getpid(),
        host="127.0.0.1",
        port=54321,
        instance_id="instance-under-test",
        version="0.135.31",
        source_ref="",
        prefix="/tmp/serve",
        install_kind="uv-tool",
        desktop=False,
    )
    serve_registry.publish(record, root=tmp_path)
    assert module.write_prewarm_handoff(tmp_path, ["c977b809dbfe"]) == 1
    path = module.prewarm_handoff_path(tmp_path)
    assert path.exists() and path.suffix != ".json"

    rows = serve_registry.scan(tmp_path)
    assert len(rows) == 1, "only the real serve record is seen"
    record_path = module.prewarm_handoff_record_path(tmp_path)
    assert record_path.exists(), "the outcome record was written beside the marker"
    assert path.exists(), "a reaping serve scan must not delete the handoff"
    assert record_path.exists(), "a reaping serve scan must not delete the outcome record"

    namespace = update._serve_records_under(tmp_path)
    assert namespace.unreadable is False, namespace.note
    assert path.exists()
    assert module.consume_prewarm_handoff(tmp_path) == ("c977b809dbfe",)
    assert record_path.exists(), "the outcome record outlives the one-shot marker"


async def test_a_handoff_larger_than_the_warm_lru_keeps_its_hot_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A >8-id handoff must warm its first 8, never cycle in the tail."""
    pool = module.DesktopSessions(tmp_path)
    ids = [await pool.create(str(tmp_path)) for _ in range(module.WARM_FACADE_LIMIT + 8)]

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    try:
        # Even a direct caller handing the pool 16 ids keeps the head.
        assert pool.seed_prewarm_handoff(ids) == module.WARM_FACADE_LIMIT
        for _ in range(50):
            if pool._warm_facades:
                break
            await asyncio.sleep(0.01)
        assert (
            list(pool._warm_facades) == ids[:1]
        ), "only the handoff's first id warms before the first interactive open paints"
        _first_open_paints(pool)
        for _ in range(500):
            if (
                pool._prewarm_task is None
                and pool._prewarm_timer is None
                and not (pool._prewarm_candidates)
            ):
                break
            await asyncio.sleep(0.01)
        assert list(pool._warm_facades) == ids[: module.WARM_FACADE_LIMIT]
    finally:
        await pool.close()


async def test_realistic_steady_state_handoff_is_bounded_and_keeps_its_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """8 warm + 2 viewed -> the handoff is <=8 and a fresh image keeps all of it.

    On a FULL warm LRU the just-viewed sessions still lead the handoff (the
    arriving image's first open is the conversation that was on screen, see
    ``prewarm_handoff_ids``); the warm tail fills the remaining slots.
    """
    pool = module.DesktopSessions(tmp_path)
    ids = [await pool.create(str(tmp_path)) for _ in range(module.WARM_FACADE_LIMIT + 2)]

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    try:
        for sid in ids[: module.WARM_FACADE_LIMIT]:
            assert await pool.prewarm_facade(sid) is True
        pool.note_viewed(ids[module.WARM_FACADE_LIMIT])
        pool.note_viewed(ids[-1])
        handoff = pool.prewarm_handoff_ids()
        assert len(handoff) == module.WARM_FACADE_LIMIT
        assert handoff[:2] == (
            ids[-1],
            ids[module.WARM_FACADE_LIMIT],
        ), "the two just-viewed sessions lead even on a full warm LRU"
        newest_warm = ids[module.WARM_FACADE_LIMIT - 1]
        assert handoff[2] == newest_warm, "most-recently-warmed leads the carried warm tail"
        assert len(set(handoff)) == module.WARM_FACADE_LIMIT
    finally:
        await pool.close()

    # The arriving image over the same store keeps exactly the carried set.
    fresh = module.DesktopSessions(tmp_path)
    try:
        fresh.seed_prewarm_handoff(handoff)
        _first_open_paints(fresh)
        for _ in range(500):
            if (
                fresh._prewarm_task is None
                and fresh._prewarm_timer is None
                and not (fresh._prewarm_candidates)
            ):
                break
            await asyncio.sleep(0.01)
        assert set(fresh._warm_facades) == set(handoff)
        assert list(fresh._warm_facades) == list(handoff)
    finally:
        await fresh.close()


async def test_a_viewed_session_on_a_full_warm_lru_leads_the_handoff_and_arrives_warm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a full idle warm LRU must never drop the on-screen session.

    The desktop re-attaches within ~1 s of the moved image's record and
    reopens the conversation that was on screen (~2 s after the record). A
    viewer holds that bridge (``users > 0``), so it is NOT in the idle warm
    LRU; before this fix the LRU filled all 8 handoff slots and the session
    was not carried at all, so the first open built cold.
    """
    builds: list[str] = []

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    seeder = module.DesktopSessions(tmp_path)
    ids = [await seeder.create(str(tmp_path)) for _ in range(module.WARM_FACADE_LIMIT + 1)]
    viewed = ids[-1]
    try:
        for sid in ids[: module.WARM_FACADE_LIMIT]:
            assert await seeder.prewarm_facade(sid) is True
        assert len(seeder._warm_facades) == module.WARM_FACADE_LIMIT
        # The /events stream holds the bridge for the whole view: users > 0.
        async with seeder.session(viewed, control_only=True):
            seeder.note_viewed(viewed)
            handoff = seeder.prewarm_handoff_ids()
            assert handoff[0] == viewed, "the on-screen session must lead the handoff"
            assert module.write_prewarm_handoff(tmp_path, handoff) == len(handoff)
    finally:
        await seeder.close()

    builds.clear()
    app = SimpleNamespace(
        state=SimpleNamespace(config_manager=SimpleNamespace(config_dir=tmp_path), executors=None)
    )
    assert await routes.arm_boot_listed_facade_prewarm(app) >= 1
    pool = app.state.desktop_sessions
    assert isinstance(pool, module.DesktopSessions)
    try:
        for _ in range(300):
            if builds:
                break
            await asyncio.sleep(0.01)
        assert builds[0] == viewed, "the on-screen session is the FIRST facade rebuilt"
        timing = module.OpenFrameTiming(0.0)
        async with pool.session(viewed, control_only=True, timing=timing) as opened:
            assert opened.remote is not None
        assert timing.facade_s is not None and timing.facade_s * 1000.0 < 50.0
        assert timing.facade_cold_open is False
    finally:
        await pool.close()


async def test_handoff_starts_now_without_a_timer_tick_and_records_settled_warm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The handoff pass starts synchronously, and its outcome lands on disk.

    Two defects the serve move exposed: the zero-delay timer left the carried
    conversation's build behind the rest of boot (the first open then joined
    that in-flight build for its whole duration), and the only trace of
    whether the carried id actually ended warm was a stderr WARNING line.
    """
    seeder = module.DesktopSessions(tmp_path)
    sid = await seeder.create(str(tmp_path))
    await seeder.close()
    entered = asyncio.Event()
    gate = asyncio.Event()
    remote = _remote()

    async def slow_cold(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        await gate.wait()
        return remote

    monkeypatch.setattr(module.AttachedSession, "cold", slow_cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    assert module.write_prewarm_handoff(tmp_path, [sid]) == 1
    caplog.set_level(logging.WARNING, logger=module.logger.name)

    pool = module.DesktopSessions(tmp_path)
    try:
        assert pool.seed_prewarm_handoff([sid]) == 1
        assert pool._prewarm_timer is None, "no timer tick left before the pass starts"
        assert pool._prewarm_task is not None, "the prewarm task was created synchronously"
        await asyncio.wait_for(entered.wait(), timeout=2.0)

        # The first open joins the in-flight warm build: it takes the facade
        # (``users > 0``), so the warm LRU registration is refused although
        # the click WAS served warm.
        timing = module.OpenFrameTiming(0.0)
        viewer_entered = asyncio.Event()
        release_viewer = asyncio.Event()
        seen_remote: list[Any] = []

        async def viewer() -> None:
            async with pool.session(sid, control_only=True, timing=timing) as opened:
                seen_remote.append(opened.remote)
                viewer_entered.set()
                await release_viewer.wait()

        opener = asyncio.create_task(viewer())
        for _ in range(4):
            await asyncio.sleep(0)
        gate.set()
        await asyncio.wait_for(viewer_entered.wait(), timeout=2.0)
        release_viewer.set()
        await asyncio.wait_for(opener, timeout=2.0)
        assert seen_remote == [remote]
        assert timing.facade_cold_open is False
        assert timing.facade_s is not None and timing.facade_s * 1000.0 < 50.0
        for _ in range(300):
            if pool._prewarm_task is None and not pool._prewarm_candidates:
                break
            await asyncio.sleep(0.01)
        assert "[facade-prewarm] handoff warmed: 1/1 ids, first=warm" in caplog.text
        record = module._read_prewarm_handoff_record(tmp_path)
        warmed = record.get("warmed")
        assert isinstance(warmed, dict), "the handoff outcome is durable, not log-only"
        assert warmed["first"] == sid
        assert warmed["first_settled"] is True
        assert isinstance(warmed["first_at"], float)
        assert warmed["first_ms"] is not None and warmed["first_ms"] > 0.0
        assert warmed["ids"] == [{"id": sid, "settled": True, "ms": warmed["ids"][0]["ms"]}]
        assert warmed["seen"] == 1 and warmed["warm"] == 1
        assert isinstance(record.get("written"), dict), "written half preserved"
    finally:
        gate.set()
        await pool.close()


async def test_arm_boot_handoff_prewarm_seeds_synchronously_and_keeps_the_carried_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The lifespan's eager arm consumes, seeds and starts before any await.

    And the follow-up store-head task with ``carried`` must not consume again
    or re-queue the carried id behind the fresh sidebar rows.
    """
    builds: list[str] = []

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    seeder = module.DesktopSessions(tmp_path)
    a = await seeder.create(str(tmp_path))
    b = await seeder.create(str(tmp_path))
    hot = await seeder.create(str(tmp_path))
    await seeder.close()
    assert module.write_prewarm_handoff(tmp_path, [hot]) == 1
    monkeypatch.setattr(routes, "listed_facade_head_ids", lambda root: (a, b, hot))
    app = SimpleNamespace(
        state=SimpleNamespace(config_manager=SimpleNamespace(config_dir=tmp_path), executors=None)
    )
    caplog.set_level(logging.WARNING, logger=module.logger.name)
    carried = routes.arm_boot_handoff_prewarm(app)
    assert carried == (hot,)
    pool = app.state.desktop_sessions
    assert isinstance(pool, module.DesktopSessions)
    try:
        assert not module.prewarm_handoff_path(tmp_path).exists(), "consumed synchronously"
        assert pool._prewarm_timer is None, "no zero-delay timer turn before the build"
        assert pool._prewarm_task is not None, "pass started synchronously"
        assert pool._prewarm_candidates == [hot]
        await routes.arm_boot_listed_facade_prewarm(app, carried=carried)
        # The first desktop open painted: the gated sidebar head is unblocked.
        _first_open_paints(pool)
        for _ in range(300):
            if (
                pool._prewarm_task is None
                and pool._prewarm_timer is None
                and not pool._prewarm_candidates
            ):
                break
            await asyncio.sleep(0.01)
        assert builds[0] == hot, "the carried id is built first"
        assert set(pool._warm_facades) == {hot, a, b}
        assert list(pool._warm_facades)[0] == hot
        assert pool._warm_priorities.get(hot) == 0
        assert caplog.text.count("[facade-prewarm] handoff consumed: 1 ids, seeded=1") == 1
        record = module._read_prewarm_handoff_record(tmp_path)
        assert isinstance(record.get("warmed"), dict)
    finally:
        await pool.close()


async def test_handoff_logs_written_consumed_and_first_warmed_at_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The next serve move's WARNING log proves which handoff branch ran."""

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    seeder = module.DesktopSessions(tmp_path)
    sid = await seeder.create(str(tmp_path))
    await seeder.close()

    with caplog.at_level(logging.WARNING):
        assert module.write_prewarm_handoff(tmp_path, [sid]) == 1
    assert f"[facade-prewarm] handoff written: 1 ids, first={sid}" in caplog.text

    caplog.clear()
    app = SimpleNamespace(
        state=SimpleNamespace(config_manager=SimpleNamespace(config_dir=tmp_path), executors=None)
    )
    with caplog.at_level(logging.WARNING):
        await routes.arm_boot_listed_facade_prewarm(app)
        pool = app.state.desktop_sessions
        assert isinstance(pool, module.DesktopSessions)
        try:
            for _ in range(300):
                if (
                    pool._prewarm_task is None
                    and pool._prewarm_timer is None
                    and not pool._prewarm_candidates
                ):
                    break
                await asyncio.sleep(0.01)
        finally:
            await pool.close()
    assert f"[facade-prewarm] handoff consumed: 1 ids, seeded=1, first={sid}" in caplog.text
    assert "[facade-prewarm] handoff warmed: 1/1 ids, first=warm" in caplog.text


async def test_a_store_head_overlapping_the_handoff_does_not_requeue_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store head arriving mid-handoff build must not move hot off the front."""
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 0.0)
    seeder = module.DesktopSessions(tmp_path)
    a = await seeder.create(str(tmp_path))
    b = await seeder.create(str(tmp_path))
    hot = await seeder.create(str(tmp_path))
    await seeder.close()

    builds: list[str] = []
    entered = asyncio.Event()
    gate = asyncio.Event()

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        if session_id == hot:
            entered.set()
            await gate.wait()
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    monkeypatch.setattr(routes, "listed_facade_head_ids", lambda root: (a, b, hot))
    assert module.write_prewarm_handoff(tmp_path, [hot]) == 1
    app = SimpleNamespace(
        state=SimpleNamespace(config_manager=SimpleNamespace(config_dir=tmp_path), executors=None)
    )
    try:
        arm = asyncio.create_task(routes.arm_boot_listed_facade_prewarm(app))
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        # The store-head scan/seed lands while the handoff build is in flight.
        await asyncio.sleep(0.05)
        gate.set()
        await asyncio.wait_for(arm, timeout=2.0)
        pool = app.state.desktop_sessions
        assert isinstance(pool, module.DesktopSessions)
        # The first desktop open painted: the gated sidebar head is unblocked.
        _first_open_paints(pool)
        for _ in range(500):
            if (
                pool._prewarm_task is None
                and pool._prewarm_timer is None
                and not (pool._prewarm_candidates)
            ):
                break
            await asyncio.sleep(0.01)
        assert builds == [hot, a, b], "each session built once; the handoff led"
        assert list(pool._warm_facades) == [hot, a, b]
        assert pool._warm_priorities.get(hot) == 0
        await pool.close()
    finally:
        gate.set()


async def test_prewarm_handoff_ids_is_safe_from_the_watchdog_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The emergency restart calls it off the loop; a thread call must not raise."""

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    pool = module.DesktopSessions(tmp_path)
    try:
        sid = await pool.create(str(tmp_path))
        assert await pool.prewarm_facade(sid) is True
        handoff = await asyncio.to_thread(pool.prewarm_handoff_ids)
        assert handoff and handoff[0] == sid
    finally:
        await pool.close()


async def test_a_list_pass_after_the_handoff_keeps_the_carried_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first list-priority pass after the move must not evict the carried head.

    Handoff order is most-hot first; the protected focus half must be the HEAD
    (including the just-viewed session), while only the least-hot tail is
    exposed to list-priority eviction.
    """
    pool = module.DesktopSessions(tmp_path)
    ids = [await pool.create(str(tmp_path)) for _ in range(module.WARM_FACADE_LIMIT + 4)]

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    try:
        handoff = list(reversed(ids[: module.WARM_FACADE_LIMIT]))
        assert pool.seed_prewarm_handoff(handoff) == module.WARM_FACADE_LIMIT
        _first_open_paints(pool)
        for _ in range(500):
            if (
                pool._prewarm_task is None
                and pool._prewarm_timer is None
                and not (pool._prewarm_candidates)
            ):
                break
            await asyncio.sleep(0.01)
        assert list(pool._warm_facades) == handoff
        head = handoff[: module.WARM_FACADE_FOCUS_LIMIT]
        assert all(
            pool._effective_warm_priority(sid) == 0 for sid in head
        ), "the most-hot carried half is focus-protected"
        assert all(pool._effective_warm_priority(sid) == 1 for sid in handoff[len(head) :])

        # One non-carried list row after the handoff pass drained: the head stays.
        pool.seed_listed_facade_prewarm([ids[module.WARM_FACADE_LIMIT]])
        for _ in range(500):
            if (
                pool._prewarm_task is None
                and pool._prewarm_timer is None
                and not (pool._prewarm_candidates)
            ):
                break
            await asyncio.sleep(0.01)
        assert set(head) <= set(pool._warm_facades), "the carried head survived the list pass"
        assert handoff[0] in pool._warm_facades, "the just-viewed session stayed warm"

        # The realistic first sidebar-list poll: non-carried pinned rows first,
        # then the carried rows. The protected head still stays warm.
        listed = ids[module.WARM_FACADE_LIMIT :] + handoff
        pool.schedule_facade_prewarm(listed, delay_s=0.0)
        for _ in range(500):
            if (
                pool._prewarm_task is None
                and pool._prewarm_timer is None
                and not (pool._prewarm_candidates)
            ):
                break
            await asyncio.sleep(0.01)
        assert set(head) <= set(pool._warm_facades), "the carried head survived the list poll"
        assert handoff[0] in pool._warm_facades
        assert len(pool._warm_facades) == module.WARM_FACADE_LIMIT
    finally:
        await pool.close()


async def test_a_warm_batch_larger_than_the_cap_warms_what_fits_and_never_re_warms_evicted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Acceptance (a): bounded warm set, and no ping-pong on the same ids.

    Live symptom: after the cap filled, a second list order kept warming rows
    by evicting the other order's warm rows (``decision=evict reason=cap`` every
    10-30 s on the same ids, each warm 2-12 s of shared-pool CPU under load).
    A batch larger than the cache capacity warms only what fits, and a facade
    evicted at the cap is not re-warmed straight away by another list pass.
    """
    pool = module.DesktopSessions(tmp_path)
    _first_open_paints(pool)
    old_ids = [await pool.create(str(tmp_path)) for _ in range(module.WARM_FACADE_LIMIT)]
    new_ids = [await pool.create(str(tmp_path)) for _ in range(module.WARM_FACADE_LIMIT + 4)]

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 0.0)
    builds: list[str] = []
    original = pool.prewarm_facade

    async def counting(session_id: str, **kwargs: Any) -> bool:
        builds.append(session_id)
        return await original(session_id, **kwargs)

    monkeypatch.setattr(pool, "prewarm_facade", counting)
    try:
        pool.schedule_facade_prewarm(old_ids, delay_s=0.0)
        await _drain_prewarm(pool)
        assert list(pool._warm_facades) == old_ids
        assert builds == old_ids

        builds.clear()
        # A warm set LARGER than the cache cap warms at most what fits.
        pool.schedule_facade_prewarm(new_ids, delay_s=0.0)
        await _drain_prewarm(pool)
        assert builds == new_ids[: module.WARM_FACADE_LIMIT]
        assert list(pool._warm_facades) == new_ids[: module.WARM_FACADE_LIMIT]
        assert set(old_ids).isdisjoint(pool._warm_facades)
        assert len(builds) == len(set(builds)), "no facade was warmed twice"
        assert set(pool._warm_evicted_at) == set(old_ids), "the cap-evicted ids are remembered"

        # Another order naming the just-evicted rows must NOT re-warm them by
        # evicting the facades that just replaced them.
        builds.clear()
        pool.schedule_facade_prewarm(old_ids, delay_s=0.0)
        await _drain_prewarm(pool)
        assert builds == [], "a just-evicted facade is not re-warmed by a list pass"
        assert list(pool._warm_facades) == new_ids[: module.WARM_FACADE_LIMIT]
    finally:
        await pool.close()


async def test_the_viewed_session_is_warmed_first_and_never_evicted_by_list_warms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Acceptance (b): the open conversation is sticky and warms ahead of the list."""
    pool = module.DesktopSessions(tmp_path)
    _first_open_paints(pool)
    viewed = await pool.create(str(tmp_path))
    heads = [await pool.create(str(tmp_path)) for _ in range(module.WARM_FACADE_LIMIT + 4)]

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 0.0)
    builds: list[str] = []
    original = pool.prewarm_facade

    async def counting(session_id: str, **kwargs: Any) -> bool:
        builds.append(session_id)
        return await original(session_id, **kwargs)

    monkeypatch.setattr(pool, "prewarm_facade", counting)
    try:
        # The UI opened `viewed` (its /events open recorded it) and the list
        # batch names it LAST: it still warms first, ahead of list order.
        pool.note_view_open(viewed)
        pool.schedule_facade_prewarm(heads + [viewed], delay_s=0.0)
        await _drain_prewarm(pool)
        assert builds[0] == viewed, "the viewed session warms ahead of list order"
        assert viewed in pool._warm_facades
        assert pool._effective_warm_priority(viewed) == 0

        # Later list passes name fresh rows only: the viewed session is never
        # evicted by a list-driven cap eviction.
        for _ in range(3):
            fresh = [await pool.create(str(tmp_path)) for _ in range(module.WARM_FACADE_LIMIT)]
            pool.schedule_facade_prewarm(fresh, delay_s=0.0)
            await _drain_prewarm(pool)
            assert viewed in pool._warm_facades, "a list pass never evicts the viewed session"
            assert len(pool._warm_facades) == module.WARM_FACADE_LIMIT
        assert pool._effective_warm_priority(viewed) == 0
    finally:
        await pool.close()


async def test_only_the_viewed_session_is_the_last_viewed_focus_after_a_stream_ends(
    tmp_path: Path,
) -> None:
    """A left session's stream-end stamp must not out-rank the one still open."""
    pool = module.DesktopSessions(tmp_path)
    try:
        viewed = await pool.create(str(tmp_path))
        left = await pool.create(str(tmp_path))
        for sid in (viewed, left):
            pool.bridges[sid] = module.DesktopSessionBridge(tmp_path, sid, str(tmp_path))
        # The UI opened `viewed`; later `left`'s stream ENDED (which stamps
        # recent views) but it is not what the UI has open.
        pool.note_view_open(viewed)
        pool.note_viewed(viewed)
        pool.note_viewed(left)
        pool._note_facade_detached(left)
        assert left not in pool._prewarm_candidates
        pool._note_facade_detached(viewed)
        assert pool._prewarm_candidates == [viewed]
        assert pool._prewarm_reasons.get(viewed) == "last-viewed"
    finally:
        await pool.close()


async def test_events_route_records_the_open_session_for_sticky_prewarm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The /events OPEN records the session in view; stream end does not.

    Only a FIRST-PAINT open counts (``open_frame`` / ``condensed``): a bare
    ``/events`` subscription is a headless lease/watch stream (the desktop main
    process's computer-use lease opens ``.../events`` with no query) and must
    not be recorded as the conversation on screen.
    """
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = module.DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    session_id = await pool.create(str(tmp_path))
    other = await pool.create(str(tmp_path))
    opened: list[str] = []
    monkeypatch.setattr(pool, "note_view_open", lambda sid: opened.append(sid))
    try:
        response = await routes.events(
            session_id,
            cast(Any, SimpleNamespace(app=app)),
            epoch=None,
            after_seq=0,
            frontend_replace=0,
            open_frame=1,
            condensed=1,
        )
        assert opened == [session_id], "the paint open records the session the UI has in view"
        iterator = cast(Any, response.body_iterator)
        await anext(iterator)
        await iterator.aclose()
        await asyncio.sleep(0)
        assert opened == [session_id], "stream end re-stamps recent views, not the open-view id"

        # A BARE subscription (no open_frame / condensed) for another session is
        # the desktop's computer-lease stream, not the conversation on screen.
        bare = await routes.events(
            other,
            cast(Any, SimpleNamespace(app=app)),
            epoch=None,
            after_seq=0,
            frontend_replace=0,
        )
        assert opened == [session_id], "a bare lease stream must not displace the on-screen view"
        bare_iterator = cast(Any, bare.body_iterator)
        await anext(bare_iterator)
        await bare_iterator.aclose()
        await asyncio.sleep(0)
        assert opened == [session_id]
    finally:
        await pool.close()


async def test_the_handoff_leads_with_the_painted_open_not_a_later_bare_lease_stream(
    tmp_path: Path,
) -> None:
    """0.136.8 receipt: a bare computer-lease /events open overwrote on-screen id.

    The desktop main process's computer-use lease stream opens
    ``GET .../sessions/{lease}/events`` with NO query string; the renderer's open
    carries ``open_frame=1&condensed=1``. The lease stream reconnected right
    after the renderer's open, became ``_viewed_session`` (last writer wins),
    and the serve-move handoff put the computer session first while the
    conversation on screen fell to the parked tail and paid a 1599.7 ms cold
    facade build.
    """
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = module.DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    on_screen = await pool.create(str(tmp_path))
    lease = await pool.create(str(tmp_path))
    request = cast(Any, SimpleNamespace(app=app))
    try:
        painted = await routes.events(
            on_screen,
            request,
            epoch=None,
            after_seq=0,
            frontend_replace=0,
            open_frame=1,
            condensed=1,
        )
        body = cast(Any, painted.body_iterator)
        await anext(body)
        await body.aclose()
        await asyncio.sleep(0)

        bare = await routes.events(
            lease,
            request,
            epoch=None,
            after_seq=0,
            frontend_replace=0,
        )
        bare_body = cast(Any, bare.body_iterator)
        await anext(bare_body)
        await bare_body.aclose()
        await asyncio.sleep(0)

        assert pool._viewed_session == on_screen, "the bare lease stream did not take the view"
        handoff = pool.prewarm_handoff_ids()
        assert handoff[0] == on_screen, "the painted on-screen session leads the handoff"
        assert lease in handoff, "the lease stream is still carried behind it"
    finally:
        await pool.close()


async def test_the_painted_open_leads_the_handoff_even_when_a_lease_view_is_newer(
    tmp_path: Path,
) -> None:
    """Ordering: the paint-recorded view outranks a newer bare-stream recency."""
    pool = module.DesktopSessions(tmp_path)
    try:
        on_screen = await pool.create(str(tmp_path))
        lease = await pool.create(str(tmp_path))
        pool.note_view_open(on_screen)
        pool.note_viewed(on_screen)
        pool.note_viewed(lease)  # the lease stream's /events open landed later
        handoff = pool.prewarm_handoff_ids()
        assert handoff[0] == on_screen
        assert lease in handoff
    finally:
        await pool.close()


async def test_a_rank_ordered_listing_does_not_reschedule_the_warm_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the sidebar's activity order drives the warm head.

    Measured live: the phone's rank-ordered ``limit=200&include_peers`` poll and
    the desktop sidebar's ``sort=activity`` poll alternated candidate orders,
    each warming one of its rows by evicting the other's (``decision=evict
    reason=cap`` every 10-30 s on the same two ids). A listing in another order
    is a different list, not the sidebar head.
    """
    pool = module.DesktopSessions(tmp_path)
    session_id = await pool.create(str(tmp_path))
    scheduled: list[list[str]] = []
    remembered: list[list[str]] = []

    def record_schedule(ids: Any, **kw: Any) -> None:
        scheduled.append(list(ids))

    def record_remember(ids: Any, **kw: Any) -> None:
        remembered.append(list(ids))

    monkeypatch.setattr(pool, "schedule_facade_prewarm", record_schedule)
    monkeypatch.setattr(pool, "note_listed_sessions", record_remember)
    state = SimpleNamespace(
        config_manager=SimpleNamespace(config_dir=tmp_path),
        desktop_sessions=pool,
        desktop_feed=SimpleNamespace(subscribers={"sub-1": object()}, status_stamps=lambda: None),
    )
    request = SimpleNamespace(app=SimpleNamespace(state=state))
    try:
        await routes.list_sessions(
            cast(Any, request),
            limit=200,
            include_archived=True,
            include_temporary=True,
            include_peers=True,
            scope_kind="",
            scope_name="",
            cursor="",
            sort="",
            with_counts=False,
            workspace_rest_id=[],
        )
        assert scheduled == [] and remembered == [], "a rank-ordered read is not the sidebar head"
        await routes.list_sessions(
            cast(Any, request),
            limit=50,
            include_archived=True,
            include_temporary=True,
            include_peers=False,
            scope_kind="",
            scope_name="",
            cursor="",
            sort="activity",
            with_counts=False,
            workspace_rest_id=[],
        )
        assert scheduled and session_id in scheduled[-1]
    finally:
        await pool.close()


async def test_handoff_record_writes_once_for_the_first_id_and_once_at_pass_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round 1 NIT 1: no record rewrite per carried id on the boot loop."""
    calls: list[dict[str, Any]] = []
    real = module._record_prewarm_handoff_warmed

    def spy(config_dir: Path, **kwargs: Any) -> None:
        calls.append(dict(kwargs))
        real(config_dir, **kwargs)

    monkeypatch.setattr(module, "_record_prewarm_handoff_warmed", spy)

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    pool = module.DesktopSessions(tmp_path)
    ids = [await pool.create(str(tmp_path)) for _ in range(3)]
    try:
        assert pool.seed_prewarm_handoff(ids) == 3
        _first_open_paints(pool)
        await _drain_prewarm(pool)
        assert all(sid in pool._warm_facades for sid in ids)
    finally:
        await pool.close()

    assert len(calls) == 2, f"expected first-id write + pass-end write, got {len(calls)}"
    assert calls[0]["first"] == ids[0] and calls[0]["seen"] == 1
    assert calls[1].get("first") is None and calls[1]["seen"] == 3
    assert calls[1]["warm"] == 3
    assert [row["id"] for row in calls[1]["entries"]] == ids
    assert all(row["settled"] is True for row in calls[1]["entries"])
    record = module._read_prewarm_handoff_record(tmp_path)
    warmed = record["warmed"]
    assert warmed["first"] == ids[0] and warmed["seen"] == 3 and warmed["warm"] == 3
    assert [row["id"] for row in warmed["ids"]] == ids
    assert all(row["settled"] is True for row in warmed["ids"])


async def test_a_click_during_a_multi_id_handoff_pass_is_not_starved_by_the_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix A (0.136.7 live receipt): the carried tail waits for the first paint.

    Only the handoff's FIRST id warms during boot. While an interactive open is
    in flight no tail facade build STARTS (the tail's GIL-holding cold builds
    stalled the click's event loop and stretched its history worker read 4-5x),
    the pass still completes after that open settles, and the pool keeps ONE
    warm pass and ONE warm read task at a time.
    """
    pool = module.DesktopSessions(tmp_path)
    ids = [await pool.create(str(tmp_path)) for _ in range(4)]
    builds: list[str] = []
    warm_live = 0
    warm_peak = 0

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        return _remote()

    async def slow_warm(self: Any, session_id: str, read_options: Any) -> None:
        nonlocal warm_live, warm_peak
        warm_live += 1
        warm_peak = max(warm_peak, warm_live)
        try:
            await asyncio.sleep(0.01)
        finally:
            warm_live -= 1

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    monkeypatch.setattr(module.DesktopSessions, "_warm_open_history_task", slow_warm)
    try:
        assert pool.seed_prewarm_handoff(ids) == len(ids)
        pass_task = pool._prewarm_task
        assert pass_task is not None, "the handoff pass starts synchronously"
        for _ in range(100):
            if builds:
                break
            await asyncio.sleep(0.01)
        for _ in range(10):
            await asyncio.sleep(0.01)
        assert builds == [ids[0]], "only the handoff's first id warms before the first open"
        assert pool._prewarm_task is pass_task, "the pass stays ONE task, never re-spawned"
        assert (
            pool._prewarm_candidates == ids[1:]
        ), "the tail is still queued (ids[1] is parked at the first-open gate, not dropped)"

        # The first click: route-entry hold taken, snapshot not yet painted.
        release = pool.hold_interactive_open()
        try:
            for _ in range(20):
                await asyncio.sleep(0.01)
            assert builds == [ids[0]], "no tail build starts while the first click is in flight"
            assert pool._prewarm_task is pass_task
        finally:
            release()  # the snapshot frame was written
        await _drain_prewarm(pool)
        assert builds == ids, "the tail warms in handoff order after the first click painted"
        assert pass_task.done(), "the pass completes once the click settled"
        assert warm_peak <= 1, "only one warm read task is ever live"
    finally:
        await pool.close()


async def test_the_handoff_warm_read_waits_for_an_in_flight_click(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ahead-of-time page read is gated on ``_idle_event`` like a cold build."""

    build_entered = asyncio.Event()
    build_gate = asyncio.Event()

    async def slow_cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        build_entered.set()
        await build_gate.wait()
        return _remote()

    warm_calls: list[str] = []

    async def record_warm(self: Any, session_id: str, read_options: Any) -> None:
        warm_calls.append(session_id)

    monkeypatch.setattr(module.AttachedSession, "cold", slow_cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    monkeypatch.setattr(module.DesktopSessions, "_warm_open_history_task", record_warm)
    pool = module.DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    try:
        assert pool.seed_prewarm_handoff([sid]) == 1
        await asyncio.wait_for(build_entered.wait(), 2.0)
        release = pool.hold_interactive_open()
        build_gate.set()
        for _ in range(20):
            await asyncio.sleep(0.01)
        assert warm_calls == [], "the page read must not run beside the click's first paint"
        release()
        await _drain_prewarm(pool)
        assert warm_calls == [sid], "the warm read ran once the click settled"
    finally:
        build_gate.set()
        await pool.close()


async def test_a_click_on_a_parked_handoff_tail_id_promotes_it_and_never_races_the_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """First carried id != clicked id: clicked parked id is promoted first, and
    the tail still waits for the in-flight open past the admission bound.

    The 0.136.8 receipt's click on a parked tail id took 2.25 s in flight (cold
    facade 1599.7 ms): the tail must not race it after
    ``INTERACTIVE_ADMISSION_WAIT_S`` (bounded wait would proceed at 2.0 s), and
    the clicked id becomes the next candidate the pass settles.
    """

    builds: list[str] = []

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    monkeypatch.setattr(module, "INTERACTIVE_ADMISSION_WAIT_S", 0.05)
    pool = module.DesktopSessions(tmp_path)
    ids = [await pool.create(str(tmp_path)) for _ in range(4)]
    try:
        assert pool.seed_prewarm_handoff(ids) == len(ids)
        pass_task = pool._prewarm_task
        assert pass_task is not None, "the handoff pass starts synchronously"
        for _ in range(100):
            if builds:
                break
            await asyncio.sleep(0.01)
        for _ in range(10):
            await asyncio.sleep(0.01)
        assert builds == [ids[0]], "only the first carried id warms before the first open"
        assert pool._prewarm_candidates == ids[1:]

        # The desktop's first open is the LAST carried id (clicked, parked in
        # the tail while ids[1] is parked at the first-paint gate).
        release_click = pool.hold_interactive_open()
        pool.note_interactive_open(ids[3])
        assert pool._prewarm_candidates[0] == ids[3], "the clicked parked id leads the queue"
        assert ids[3] in pool._prewarm_focus_ids, "the clicked id is focus-protected"

        # A different, instant interactive open paints first and opens the
        # tail gate while the clicked open is STILL in flight.
        pool.hold_interactive_open()()
        for _ in range(30):
            await asyncio.sleep(0.01)  # 0.3 s > patched admission bound (0.05 s)
        assert builds == [ids[0]], "no tail build races the in-flight clicked open"
        assert pool._prewarm_task is pass_task

        release_click()
        await _drain_prewarm(pool)
        assert builds == [
            ids[0],
            ids[3],
            ids[1],
            ids[2],
        ], "the clicked parked id is warmed first, then the rest in handoff order"
    finally:
        await pool.close()


async def test_the_handoff_tail_gate_waits_for_a_carried_ids_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tail stays parked while a carried id's reopen is still framing.

    0.136.34 serve-move receipt: the desktop main reopens its bare computer-use
    lease stream on a carried id while the renderer paints the on-screen
    conversation. That bare open holds admission until its snapshot frame is
    written (``hold_interactive_open(..., paint=False)``). Releasing the tail on
    the paint open alone would start a speculative cold build on the GIL the
    carried reopen's frame still needs, so the gate waits that reopen out --
    and only that frame: the reopen's long-lived watch stream holds nothing
    after its snapshot.
    """
    pool = module.DesktopSessions(tmp_path)
    ids = [await pool.create(str(tmp_path)) for _ in range(3)]
    builds: list[str] = []

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    try:
        assert pool.seed_prewarm_handoff(ids) == len(ids)
        for _ in range(100):
            if builds:
                break
            await asyncio.sleep(0.01)
        for _ in range(10):
            await asyncio.sleep(0.01)
        assert builds == [ids[0]], "only the handoff's first id warms before the first open"

        # The move's reopen burst: a carried tail id's bare lease reopen is in
        # flight while the on-screen conversation's paint open completes.
        release_reopen = pool.hold_interactive_open(ids[2], paint=False)
        pool.hold_interactive_open(ids[0])()  # paint open: snapshot written
        assert pool._interactive_served == 1
        gate = asyncio.create_task(pool._await_first_interactive_open())
        try:
            for _ in range(20):
                await asyncio.sleep(0.01)
            assert not gate.done(), "the gate released while a carried id's reopen was in flight"
            assert builds == [ids[0]], f"the tail built beside the carried reopen: {builds}"

            release_reopen()  # the reopen's snapshot frame was written
            await asyncio.wait_for(gate, 2.0)
        finally:
            if not gate.done():
                gate.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await gate
        await _drain_prewarm(pool)
        assert builds == ids, "the tail warms once the carried reopen's frame landed"
    finally:
        await pool.close()


async def test_the_carried_reopen_guard_is_bounded_for_a_stalled_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stalled carried reopen send must not park the tail gate forever.

    Review round 1 MINOR: the carried-reopen guard had no bound, so a carried
    id's /events stream whose snapshot send stalls kept the gate parked
    indefinitely after the paint credit. The guard gives up after
    ``HANDOFF_REOPEN_GUARD_S``; the pass's build-site wait still yields to the
    live hold, so releasing the tail never races the reopen.
    """
    monkeypatch.setattr(module, "HANDOFF_REOPEN_GUARD_S", 0.15)
    pool = module.DesktopSessions(tmp_path)
    ids = [await pool.create(str(tmp_path)) for _ in range(2)]
    builds: list[str] = []

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    try:
        assert pool.seed_prewarm_handoff(ids) == len(ids)
        for _ in range(100):
            if builds:
                break
            await asyncio.sleep(0.01)
        assert builds == [ids[0]]
        release_reopen = pool.hold_interactive_open(ids[1], paint=False)
        pool.hold_interactive_open(ids[0])()  # paint open: snapshot written
        started = time.monotonic()
        gate = asyncio.create_task(pool._await_first_interactive_open())
        await asyncio.wait_for(gate, 2.0)
        elapsed = time.monotonic() - started
        assert 0.1 <= elapsed < 1.5, f"the guard released after {elapsed:.2f}s of a 0.15 s cap"
        assert pool._interactive_opens == 1, "the stalled reopen's hold is still live"
        release_reopen()  # the stalled snapshot frame finally landed
        await _drain_prewarm(pool)
        assert builds == ids
    finally:
        await pool.close()


async def test_a_list_prewarm_does_not_start_a_cold_build_while_a_click_is_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every pass build is gated on ``_idle_event``, not only the handoff tail."""
    pool = module.DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    builds: list[str] = []

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    try:
        release = pool.hold_interactive_open()
        try:
            pool.schedule_facade_prewarm([sid], delay_s=0.0)
            for _ in range(20):
                await asyncio.sleep(0.01)
            assert builds == [], "no cold build starts while a click is in flight"
        finally:
            release()
        await _drain_prewarm(pool)
        assert builds == [sid], "the deferred build ran once the click settled"
    finally:
        await pool.close()


async def test_every_boot_prewarm_reason_waits_for_the_first_paint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first-paint gate covers every boot prewarm reason, not only handoff.

    A list-reason cold build holds the GIL for a journal parse; started during
    boot it starves the first click's history worker (the live 0.136.9/10 slow
    switch). It is parked at the gate until an interactive open paints.
    """
    pool = module.DesktopSessions(tmp_path)
    ids = [await pool.create(str(tmp_path)) for _ in range(2)]
    builds: list[str] = []

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    try:
        pool.schedule_facade_prewarm(ids, delay_s=0.0)
        for _ in range(20):
            await asyncio.sleep(0.01)
        assert builds == [], "a list prewarm must not cold-build before the first paint"
        assert pool._prewarm_candidates == ids, "the queue is parked at the first-paint gate"

        release = pool.hold_interactive_open()
        for _ in range(10):
            await asyncio.sleep(0.01)
        assert builds == [], "no prewarm build starts while the first open is in flight"
        release()
        await _drain_prewarm(pool)
        assert builds == ids, "the parked boot prewarm ran after the first paint"
    finally:
        await pool.close()


async def test_a_prewarm_cold_build_never_races_an_open_past_the_admission_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A speculative prewarm waits out a slow in-flight open, not the 2 s bound."""
    builds: list[str] = []

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    monkeypatch.setattr(module, "INTERACTIVE_ADMISSION_WAIT_S", 0.05)
    pool = module.DesktopSessions(tmp_path)
    ids = [await pool.create(str(tmp_path)) for _ in range(2)]
    try:
        _first_open_paints(pool)
        release = pool.hold_interactive_open()
        pool.schedule_facade_prewarm([ids[0]], delay_s=0.0)
        for _ in range(30):
            await asyncio.sleep(0.01)  # 0.3 s > the patched admission bound
        assert builds == [], "a prewarm build must wait for interactive idle outright"
        release()
        await _drain_prewarm(pool)
        assert builds == [ids[0]]
    finally:
        await pool.close()


async def test_the_door_gate_for_a_prewarm_acquire_is_patient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``session(prewarm=True)`` waits for a slow open past the bounded admission."""
    builds: list[str] = []

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    monkeypatch.setattr(module, "INTERACTIVE_ADMISSION_WAIT_S", 0.05)
    pool = module.DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    try:
        release = pool.hold_interactive_open()
        task = asyncio.create_task(pool.prewarm_facade(sid))
        for _ in range(30):
            await asyncio.sleep(0.01)  # 0.3 s > the patched admission bound
        assert not task.done() and builds == [], "the prewarm acquire waited the open out"
        release()
        assert await asyncio.wait_for(task, 2.0) is True
        assert builds == [sid]
    finally:
        await pool.close()
