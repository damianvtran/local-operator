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
import gc
import weakref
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


async def test_a_detached_facade_is_collectable_after_its_build_marks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The build-mark record must not pin the completed task's facade.

    A done ``asyncio.Task`` keeps its result (``_ensure_facade`` returns the
    AttachedSession) alive in ``_result``, so storing the task in
    ``_facade_build_marks`` pinned every detached facade on a pooled bridge.
    The record holds only the task's id (an int) and is cleared on detach, so
    a detached facade is garbage-collectable while a live acquire still gets
    the id-keyed attribution.
    """
    bridge = module.DesktopSessionBridge(tmp_path, "s-marks-gc", str(tmp_path))
    bridge.attention_task = asyncio.current_task()  # no real attention poller

    class Facade:
        is_cold = True

        def set_refresh_callback(self, callback: Any) -> None:
            return None

        def set_local_cwd_callback(self, callback: Any) -> None:
            return None

        def subscribe(self, callback: Any) -> Any:
            return lambda: None

        def subscribe_frontend(self, callback: Any) -> Any:
            return SimpleNamespace(unsubscribe=lambda: None)

        async def dispose(self) -> None:
            return None

    created: list[Any] = [Facade()]
    ref = weakref.ref(created[0])

    async def birth(*args: Any) -> None:
        return None

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return created[0]

    monkeypatch.setattr(module, "run_open_meta", birth)
    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    timing = module.OpenFrameTiming(0.0)
    try:
        assert await bridge.acquire(control_only=True, open_timing=timing) is created[0]
        # The id-keyed marks still attribute the real acquire path.
        assert timing.facade_built is True
        assert timing.birth_await_s is not None and timing.cold_s is not None
        marks = bridge._facade_build_marks
        assert marks is not None and isinstance(marks[0], int)
        assert set(marks[1]) == {"birth_await_s", "cold_s"}

        await bridge._detach()
        assert bridge.remote is None
        assert bridge._facade_build_marks is None
        created.clear()
        # One loop tick drains the await machinery's own wakeup handles; after
        # it, nothing the bridge holds may still reference the facade.
        await asyncio.sleep(0)
        gc.collect()
        assert ref() is None, "the detached facade is still retained by build marks"
    finally:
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
