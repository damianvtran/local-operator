"""The app lifespan arms the listed facade prewarm from the session store.

The sidebar head is derived read-only from the session store at boot through
the same catalogue listing the sidebar list route reads (pinned local rows
first, then the rest of the local non-archived, non-temporary rows), so a
booting/reconnecting daemon starts warming those cold facades BEFORE the first
open arrives without writing any file and without touching the read plane.
The ``/v1/desktop/events`` activation remains the fallback. This pins the real
lifespan path, not just the pool helper.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from local_operator import gc_policy
from local_operator.server import app as app_module
from local_operator.server.app import app
from local_operator.server.utils import desktop_sessions as module
from tests.unit.server.app_state import restored_app_state


async def _await_task(task: asyncio.Task[Any]) -> Any:
    return await task


def _fake_remote() -> Any:
    async def dispose() -> None:
        return None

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
    await asyncio.Event().wait()


def _seed_sessions(root: Path, count: int) -> list[str]:
    async def seed() -> list[str]:
        pool = module.DesktopSessions(root)
        ids = [await pool.create(str(root)) for _ in range(count)]
        await pool.close()
        return ids

    return asyncio.run(seed())


async def _aseed_sessions(root: Path, count: int) -> list[str]:
    pool = module.DesktopSessions(root)
    try:
        return [await pool.create(str(root)) for _ in range(count)]
    finally:
        await pool.close()


def test_lifespan_arms_the_store_derived_listed_facade_prewarm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / ".local-operator"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    # Hold the settle timer open so the assertion below observes the armed
    # queue rather than racing the background build.
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 60.0)
    root.mkdir(parents=True, exist_ok=True)
    session_ids = _seed_sessions(root, 2)
    expected = list(module.listed_facade_head_ids(root))
    assert len(expected) == 2 and set(expected) == set(session_ids)

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        task = getattr(app.state, "boot_listed_prewarm_task", None)
        assert isinstance(task, asyncio.Task), "the lifespan scheduled the boot prewarm"
        portal = client.portal
        assert portal is not None
        assert portal.call(_await_task, task) == 2

        pool = getattr(app.state, "desktop_sessions", None)
        assert isinstance(pool, module.DesktopSessions), "boot created the pool to prewarm into"
        assert pool._prewarm_candidates == expected
        assert pool._prewarm_timer is not None, "the listed prewarm queue was armed at boot"

    assert getattr(app.state, "desktop_sessions", None) is None, "shutdown closes the pool"


def test_lifespan_on_a_fresh_install_creates_no_pool_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / ".local-operator"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        task = getattr(app.state, "boot_listed_prewarm_task", None)
        assert isinstance(task, asyncio.Task)
        portal = client.portal
        assert portal is not None
        assert portal.call(_await_task, task) == 0
        assert getattr(app.state, "desktop_sessions", None) is None, "lazy pool unchanged"
        assert not (root / "desktop-listed-facade-ids.json").exists()


def test_lifespan_boot_prewarms_the_carried_hot_session_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A serve move's handoff leads the boot prewarm through the real lifespan."""
    root = tmp_path / ".local-operator"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    root.mkdir(parents=True, exist_ok=True)
    _seed_sessions(root, 3)
    expected = list(module.listed_facade_head_ids(root))
    assert len(expected) == 3
    hot = expected[-1]  # the store-derived head would warm it last
    assert module.write_prewarm_handoff(root, [hot]) == 1
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 0.0)

    async def _wait_settled(pool: Any, expected_ids: list[str]) -> bool:
        for _ in range(500):
            if (
                set(pool._warm_facades) == set(expected_ids)
                and pool._prewarm_task is None
                and pool._prewarm_timer is None
                and not pool._prewarm_candidates
            ):
                return True
            await asyncio.sleep(0.01)
        return False

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        task = getattr(app.state, "boot_listed_prewarm_task", None)
        assert isinstance(task, asyncio.Task)
        portal = client.portal
        assert portal is not None
        portal.call(_await_task, task)
        pool = getattr(app.state, "desktop_sessions", None)
        assert isinstance(pool, module.DesktopSessions)
        # Wait for BOTH schedules (handoff + store head) to drain: the store
        # head lands either before or during the handoff build, and must not
        # re-queue the carried session behind the listed rows.
        assert portal.call(_wait_settled, pool, expected), "handoff and store head both drained"
        assert list(pool._warm_facades)[0] == hot
        assert pool._warm_priorities.get(hot) == 0, "warmed as a handoff focus candidate"
        warmed = module._read_prewarm_handoff_record(root).get("warmed")
        assert isinstance(warmed, dict), "the boot pass records its outcome durably"
        assert warmed["first"] == hot
        assert warmed["first_settled"] is True
        assert isinstance(warmed["first_at"], float)
        assert warmed["ids"][0]["id"] == hot and warmed["ids"][0]["settled"] is True
    assert not module.prewarm_handoff_path(root).exists(), "the handoff was consumed"


@pytest.mark.asyncio
async def test_lifespan_freezes_the_heap_before_the_carried_handoff_warm_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The carried build must START before readiness, and AFTER the GC freeze.

    Review round 1 (MAJOR 1 + MINOR 1): the boot handoff warm used to start
    after ``freeze_startup_heap()``, so its session graph was pinned in the
    permanent generation for the daemon's lifetime; and the eager-yield
    mechanism that lets the warm build begin before readiness had no
    regression test (deleting every ``_let_handoff_warm_advance`` call kept
    the suite green). The lifespan is driven directly so ``async with`` entry
    is EXACTLY the readiness boundary (the first ``yield``): nothing below
    awaits before asserting, so the assertion observes the boot's last loop
    turn before readiness, not a later portal turn.
    """
    root = tmp_path / ".local-operator"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 60.0)
    root.mkdir(parents=True, exist_ok=True)
    await _aseed_sessions(root, 2)
    hot = list(module.listed_facade_head_ids(root))[0]
    assert module.write_prewarm_handoff(root, [hot]) == 1

    order: list[str] = []
    started: list[str] = []
    release = threading.Event()

    def spy_freeze(*, force: bool = False) -> bool:
        order.append("freeze")
        return False

    monkeypatch.setattr(gc_policy, "freeze_startup_heap", spy_freeze)

    async def slow_cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        if session_id == hot:
            order.append("cold")
            started.append(session_id)
            while not release.is_set():
                await asyncio.sleep(0.005)
        return _fake_remote()

    monkeypatch.setattr(module.AttachedSession, "cold", slow_cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)

    try:
        with restored_app_state(app_module.app):
            async with app_module.lifespan(app_module.app):
                # Readiness boundary: no await has run since the lifespan yield.
                assert started == [
                    hot
                ], "the first carried id's cold facade build must start before readiness"
                assert order[:2] == ["freeze", "cold"], (
                    "freeze_startup_heap must run before the handoff warm allocates "
                    f"a session graph (order={order})"
                )
                release.set()
                pool = getattr(app_module.app.state, "desktop_sessions", None)
                assert isinstance(pool, module.DesktopSessions)
                for _ in range(200):
                    if hot in pool._warm_facades:
                        break
                    await asyncio.sleep(0.01)
                assert hot in pool._warm_facades, "the carried build completed warm"
    finally:
        release.set()


@pytest.mark.asyncio
async def test_lifespan_boot_yield_waits_for_the_handoff_warm_to_settle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The handoff warm settles DURING the boot yield, so readiness opens warm.

    A serve move's first open lands ~0.58 s after consume; before this wait the
    carried facade chain crawled one offload hop per boot setup step and the
    open joined the in-flight build (live 0.136.6: warm settled 1,321.6 ms
    after consume, facade_ms 749.8). One boot-wide bounded await of the warm
    task lets it finish before readiness, starts exactly one warm task, and
    emits no per-call top-up.
    """
    root = tmp_path / ".local-operator"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 0.0)
    monkeypatch.setattr(gc_policy, "freeze_startup_heap", lambda *, force=False: False)
    root.mkdir(parents=True, exist_ok=True)
    ids = await _aseed_sessions(root, 1)
    hot = ids[0]
    assert module.write_prewarm_handoff(root, [hot]) == 1

    builds: list[str] = []

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        return _fake_remote()

    warm_tasks: list[str] = []
    original_run = module.DesktopSessions._run_facade_prewarm

    async def spy_run(self: Any) -> None:
        warm_tasks.append("pool")
        await original_run(self)

    monkeypatch.setattr(module.DesktopSessions, "_run_facade_prewarm", spy_run)
    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)

    waits: list[dict[str, Any]] = []
    original_wait = app_module._wait_handoff_warm

    async def spy_wait(task: asyncio.Task[Any], remaining_s: float) -> bool:
        started_at = asyncio.get_running_loop().time()
        settled = await original_wait(task, remaining_s)
        waits.append(
            {
                "remaining_s": remaining_s,
                "elapsed_s": asyncio.get_running_loop().time() - started_at,
                "settled": settled,
            }
        )
        return settled

    monkeypatch.setattr(app_module, "_wait_handoff_warm", spy_wait)
    budget = app_module.HANDOFF_WARM_BOOT_BUDGET_S
    assert 0.2 <= budget <= 0.3, (
        "budget is chosen between the measured quiet cold build (~109-230 ms) and "
        "the moved client's 0.58 s first open"
    )

    with restored_app_state(app_module.app):
        async with app_module.lifespan(app_module.app):
            pool = getattr(app_module.app.state, "desktop_sessions", None)
            assert isinstance(pool, module.DesktopSessions)
            assert hot in pool._warm_facades, "the carried facade settled before readiness"
            assert pool._prewarm_task is None, "the one warm task finished during the boot yield"
            assert len(waits) == 1, "one boot-wide bounded wait, not one per setup step"
            assert 0 < waits[0]["remaining_s"] <= budget
            assert waits[0]["settled"] is True
            assert waits[0]["elapsed_s"] <= budget + 0.25
            assert len(warm_tasks) == 1, "exactly one warm task was started"
            assert builds == [hot], "one facade build served the carried session"
            warmed = module._read_prewarm_handoff_record(root).get("warmed")
            assert isinstance(warmed, dict), "the durable outcome landed before readiness"
            assert warmed["first"] == hot
            assert warmed["first_settled"] is True
            assert isinstance(warmed["first_ms"], (int, float))
            timing = module.OpenFrameTiming(0.0)
            async with pool.session(hot, control_only=True, timing=timing) as opened:
                assert opened.remote is not None
            assert timing.facade_s is not None and timing.facade_s * 1000.0 < 50.0
            assert timing.facade_cold_open is False, "the first open after readiness was warm"
            assert builds == [hot], "the open reused the warm facade (no second build)"
        assert len(warm_tasks) == 1, "no warm task was started by a later boot step"


@pytest.mark.asyncio
async def test_lifespan_boot_yield_is_bounded_when_the_handoff_warm_never_settles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stuck handoff warm delays readiness by the budget, never more.

    The budget is ONE boot-wide deadline: when it expires the boot proceeds
    with the warm task still running (never cancelled, never an error), and
    later between-step calls are no-ops rather than fresh per-call waits.
    """
    root = tmp_path / ".local-operator"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 0.0)
    monkeypatch.setattr(gc_policy, "freeze_startup_heap", lambda *, force=False: False)
    budget = 0.12
    monkeypatch.setattr(app_module, "HANDOFF_WARM_BOOT_BUDGET_S", budget)
    root.mkdir(parents=True, exist_ok=True)
    ids = await _aseed_sessions(root, 1)
    hot = ids[0]
    assert module.write_prewarm_handoff(root, [hot]) == 1

    builds: list[str] = []
    release = threading.Event()

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        while not release.is_set():
            await asyncio.sleep(0.005)
        return _fake_remote()

    warm_tasks: list[str] = []
    original_run = module.DesktopSessions._run_facade_prewarm

    async def spy_run(self: Any) -> None:
        warm_tasks.append("pool")
        await original_run(self)

    monkeypatch.setattr(module.DesktopSessions, "_run_facade_prewarm", spy_run)
    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)

    waits: list[dict[str, Any]] = []
    original_wait = app_module._wait_handoff_warm

    async def spy_wait(task: asyncio.Task[Any], remaining_s: float) -> bool:
        started_at = asyncio.get_running_loop().time()
        settled = await original_wait(task, remaining_s)
        waits.append(
            {
                "remaining_s": remaining_s,
                "elapsed_s": asyncio.get_running_loop().time() - started_at,
                "settled": settled,
            }
        )
        return settled

    monkeypatch.setattr(app_module, "_wait_handoff_warm", spy_wait)

    lifespan_cm = app_module.lifespan(app_module.app)
    pool: Any = None
    try:
        with restored_app_state(app_module.app):
            # If the wait were unbounded this would never return; wait_for turns
            # that failure into a clear TimeoutError on the test.
            await asyncio.wait_for(lifespan_cm.__aenter__(), timeout=10.0)
            try:
                pool = getattr(app_module.app.state, "desktop_sessions", None)
                assert isinstance(pool, module.DesktopSessions)
                assert builds == [hot], "the carried build started before readiness"
                task = pool._prewarm_task
                assert task is not None and not task.done(), "the warm keeps running past the bound"
                assert len(waits) == 1, "budget is one boot-wide deadline, not per step"
                assert 0 < waits[0]["remaining_s"] <= budget
                assert waits[0]["settled"] is False
                assert waits[0]["elapsed_s"] >= budget * 0.9, "the boot waited its bounded share"
                assert waits[0]["elapsed_s"] <= budget + 1.5, "and no more than the bound"
                assert len(warm_tasks) == 1, "exactly one warm task was started"
                assert hot not in pool._warm_facades, "the build is still in flight"
                record = module._read_prewarm_handoff_record(root)
                assert (record.get("warmed") or {}).get("first_settled") is not True
            finally:
                release.set()
            for _ in range(500):
                if pool._prewarm_task is None and hot in pool._warm_facades:
                    break
                await asyncio.sleep(0.01)
            assert hot in pool._warm_facades, "the task the boot stopped waiting on still settles"
            assert len(warm_tasks) == 1, "the late settle started no second warm task"
            warmed = module._read_prewarm_handoff_record(root).get("warmed")
            assert isinstance(warmed, dict)
            assert warmed["first"] == hot and warmed["first_settled"] is True
            await lifespan_cm.__aexit__(None, None, None)
    finally:
        release.set()


@pytest.mark.asyncio
async def test_lifespan_without_a_handoff_starts_no_facade_build_before_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The eager pre-readiness warm is the handoff's, not a general head start."""
    root = tmp_path / ".local-operator"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 60.0)
    root.mkdir(parents=True, exist_ok=True)
    await _aseed_sessions(root, 2)

    builds: list[str] = []

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        return _fake_remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    monkeypatch.setattr(gc_policy, "freeze_startup_heap", lambda *, force=False: False)

    with restored_app_state(app_module.app):
        async with app_module.lifespan(app_module.app):
            assert builds == [], "no facade build may start before readiness without a handoff"
