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
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from local_operator.server.app import app
from local_operator.server.utils import desktop_sessions as module


async def _await_task(task: asyncio.Task[Any]) -> Any:
    return await task


def _seed_sessions(root: Path, count: int) -> list[str]:
    async def seed() -> list[str]:
        pool = module.DesktopSessions(root)
        ids = [await pool.create(str(root)) for _ in range(count)]
        await pool.close()
        return ids

    return asyncio.run(seed())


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
