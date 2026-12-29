"""The bridge lock must never be held across an awaited facade build or teardown.

F5 regression pins: a cold facade build is single-flight and awaited OUTSIDE
``DesktopSessionBridge.self.lock``, and a teardown marks its state synchronously
under the lock before the slow disposal continues in its own task outside it.
A same-session open arriving during either therefore does not queue on a lock
held for the whole build or the whole disposal: those were unbounded holds on
the latency path of every open (``bridge_lock_ms`` / ``facade_ms`` in
``[open-slow]``).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.server.utils import desktop_sessions as module

pytestmark = pytest.mark.asyncio


def _remote(*, dispose: Any = None) -> Any:
    return SimpleNamespace(
        is_cold=False,
        set_refresh_callback=lambda callback: None,
        set_local_cwd_callback=lambda callback: None,
        subscribe=lambda callback: lambda: None,
        subscribe_frontend=lambda callback: SimpleNamespace(unsubscribe=lambda: None),
        dispose=dispose if dispose is not None else (lambda: asyncio.sleep(0)),
    )


async def test_a_same_session_open_during_a_cold_facade_build_never_queues_on_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The facade build runs outside ``bridge.lock`` and is shared, not repeated."""
    bridge = module.DesktopSessionBridge(tmp_path, "s-lock-build", str(tmp_path))
    gate = asyncio.Event()
    entered = asyncio.Event()
    builds: list[int] = []
    remote = _remote()

    async def slow_facade(*args: Any, **kwargs: Any) -> Any:
        builds.append(1)
        entered.set()
        await gate.wait()
        bridge.remote = remote
        return remote

    monkeypatch.setattr(bridge, "_ensure_facade", slow_facade)
    bridge.attention_task = asyncio.current_task()  # no real attention poller
    try:
        first = asyncio.create_task(bridge.acquire(control_only=True))
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        # The build is paused mid-flight: the bridge lock must be FREE, so any
        # operation that needs it (release, dwell expiry, another open) proceeds.
        assert not bridge.lock.locked(), "the facade build is awaited while holding bridge.lock"
        held = await asyncio.wait_for(bridge.lock.acquire(), timeout=1.0)
        assert held is True
        bridge.lock.release()

        second = asyncio.create_task(bridge.acquire(control_only=True))
        for _ in range(3):
            await asyncio.sleep(0)
        assert bridge.users == 2
        assert not bridge.lock.locked()
        assert len(builds) == 1, "the second open started a second facade build"

        gate.set()
        one, two = await asyncio.wait_for(asyncio.gather(first, second), timeout=2.0)
        assert one is remote and two is remote
        assert len(builds) == 1
    finally:
        gate.set()
        monkeypatch.setattr(type(bridge), "dwelling", property(lambda self: True))
        while bridge.users > 0:
            await bridge.release()


async def test_a_same_session_open_during_a_slow_detach_does_not_wait_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Teardown marks state under the lock; its slow disposal cannot block a reopen."""
    bridge = module.DesktopSessionBridge(tmp_path, "s-lock-detach", str(tmp_path))
    dispose_started = asyncio.Event()
    dispose_gate = asyncio.Event()
    disposed: list[bool] = []

    async def slow_dispose() -> None:
        dispose_started.set()
        await dispose_gate.wait()
        disposed.append(True)

    old_remote = _remote(dispose=slow_dispose)
    bridge.remote = old_remote
    bridge.users = 1
    try:
        releasing = asyncio.create_task(bridge.release())
        await asyncio.wait_for(dispose_started.wait(), timeout=2.0)
        # The mark already detached the facade under the lock; the slow disposal
        # runs in its own task and holds nothing.
        assert bridge.remote is None
        assert not bridge.lock.locked(), "the teardown is awaited while holding bridge.lock"
        held = await asyncio.wait_for(bridge.lock.acquire(), timeout=1.0)
        assert held is True
        bridge.lock.release()

        new_remote = _remote()
        builds: list[int] = []

        async def build(*args: Any, **kwargs: Any) -> Any:
            builds.append(1)
            bridge.remote = new_remote
            return new_remote

        monkeypatch.setattr(bridge, "_ensure_facade", build)
        bridge.attention_task = asyncio.current_task()  # no real attention poller

        reopened = await asyncio.wait_for(bridge.acquire(control_only=True), timeout=1.0)
        assert reopened is new_remote
        assert builds == [1]
        assert not releasing.done(), "the reopen waited for the old facade's disposal"
        assert disposed == [], "the old disposal finished before the gate released"

        dispose_gate.set()
        await asyncio.wait_for(releasing, timeout=2.0)
        assert disposed == [True]
    finally:
        dispose_gate.set()
        monkeypatch.setattr(type(bridge), "dwelling", property(lambda self: True))
        while bridge.users > 0:
            await bridge.release()
