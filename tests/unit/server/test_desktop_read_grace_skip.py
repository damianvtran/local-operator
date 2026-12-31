"""The read-attach grace is skipped when a cold local facade has no owner.

``DesktopSessionBridge.acquire(read=True)`` waits up to
``READ_FIRST_FRAME_GRACE_S`` for a running owner's attach to land in the first
frame. A cold local facade with no ``.session.pid`` claim mirror has no owner
for the attempt to find: ``LocalOwner.locate`` answers ``(None, None)`` from the
absent mirror without scanning or dialling, so the wait can only spend the
grace (e.g. behind a busy blocking lane) on an answer that cannot change the
cold frame. That case skips the wait -- for ANY cold local facade, not only one
THIS acquire built (a retained/warmed cold facade has the same absent-mirror
witness); the single-flight attempt still runs and is tracked as ownerless so
the frame does not report an attaching dial. An existing local owner (claim
mirror present), the peer envelope and the warm path keep the existing
behaviour.
"""

from __future__ import annotations

import asyncio
import os
import time
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.server.utils import desktop_sessions as module

SID = "synthetic-grace"


class _AsyncioProxy:
    """Intercepts only ``module.asyncio.wait`` (the grace wait)."""

    def __init__(self, real_wait: Any, record: list[float]) -> None:
        self._real_wait = real_wait
        self.record = record

    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)

    async def wait(self, tasks: Any, *, timeout: float) -> Any:
        self.record.append(timeout)
        # Do not sleep the grace out in a unit test; record which policy was
        # selected and let real task completion decide.
        return await self._real_wait(tasks, timeout=0)


async def _cold_returns_false(**_: Any) -> bool:
    return False


@pytest.fixture
def make_bridge(tmp_path, monkeypatch):
    def factory(*, attach: Any = None, marker: bool = False) -> tuple[Any, Any]:
        if marker:
            mirror = tmp_path / "sessions" / SID / ".session.pid"
            mirror.parent.mkdir(parents=True, exist_ok=True)
            mirror.write_text(str(os.getpid()))
        remote = SimpleNamespace(
            is_cold=True,
            cold_reason="no-runtime",
            attaching=False,
            verified_at=None,
            attach_existing=attach or _cold_returns_false,
            set_refresh_callback=lambda callback: None,
            set_local_cwd_callback=lambda callback: None,
            subscribe=lambda callback: lambda: None,
            subscribe_frontend=lambda callback: SimpleNamespace(unsubscribe=lambda: None),
        )

        async def cold(*args: Any, **kwargs: Any) -> Any:
            return remote

        async def birth(*args: Any, **kwargs: Any) -> None:
            return None

        monkeypatch.setattr(module, "run_open_meta", birth)
        monkeypatch.setattr(module.AttachedSession, "cold", cold)
        bridge = module.DesktopSessionBridge(tmp_path, SID, str(tmp_path))
        bridge.attention_task = asyncio.current_task()
        monkeypatch.setattr(type(bridge), "dwelling", property(lambda self: True))
        return bridge, remote

    return factory


@pytest.mark.asyncio
async def test_a_cold_built_facade_with_no_owner_skips_the_grace(make_bridge, monkeypatch) -> None:
    gate = asyncio.Event()

    async def attach(**_: Any) -> bool:
        await gate.wait()
        return False

    bridge, remote = make_bridge(attach=attach)
    waits: list[float] = []
    monkeypatch.setattr(module, "asyncio", _AsyncioProxy(asyncio.wait, waits))
    published: list[int] = []
    monkeypatch.setattr(bridge, "publish_frontend_replace", lambda: published.append(1))

    acquired = await asyncio.wait_for(bridge.acquire(read=True), timeout=5.0)

    assert acquired is remote
    assert waits == [], "a cold-built facade with no owner claim mirror awaited the grace"
    task = bridge.read_attach_task
    assert task is not None and not task.done(), "acquire awaited the ownerless attach task"
    assert bridge._read_attach_ownerless_task is task
    assert task in bridge.read_attach_outran
    # An ownerless locate in flight is not an attaching dial.
    assert bridge._cold_fields()["attaching"] is False

    gate.set()
    await asyncio.wait_for(task, timeout=5.0)
    for _ in range(5):
        await asyncio.sleep(0)
    assert published == [], "an ownerless cold settle published a redundant replace"
    assert task not in bridge.read_attach_outran
    assert bridge._read_attach_ownerless_task is None
    assert bridge._cold_fields()["attaching"] is False
    await bridge.release()
    assert bridge.users == 0


@pytest.mark.asyncio
async def test_an_existing_owner_marker_keeps_the_grace(make_bridge, monkeypatch) -> None:
    gate = asyncio.Event()

    async def attach(**_: Any) -> bool:
        await gate.wait()
        return False

    bridge, remote = make_bridge(attach=attach, marker=True)
    waits: list[float] = []
    monkeypatch.setattr(module, "asyncio", _AsyncioProxy(asyncio.wait, waits))
    published: list[int] = []
    monkeypatch.setattr(bridge, "publish_frontend_replace", lambda: published.append(1))

    acquired = await asyncio.wait_for(bridge.acquire(read=True), timeout=5.0)

    assert acquired is remote
    assert waits == [module.READ_FIRST_FRAME_GRACE_S]
    task = bridge.read_attach_task
    assert task is not None and not task.done()
    assert bridge._read_attach_ownerless_task is None
    assert bridge._cold_fields()["attaching"] is True

    gate.set()
    await asyncio.wait_for(task, timeout=5.0)
    for _ in range(5):
        await asyncio.sleep(0)
    assert published == [1], "a cold attempt that outran the grace owed its replace"
    await bridge.release()
    assert bridge.users == 0


@pytest.mark.asyncio
async def test_a_peer_facade_keeps_the_remote_grace(make_bridge, monkeypatch) -> None:
    bridge, remote = make_bridge(attach=None, marker=False)
    bridge.remote = remote
    bridge.remote_row = SimpleNamespace()
    waits: list[float] = []
    monkeypatch.setattr(module, "asyncio", _AsyncioProxy(asyncio.wait, waits))

    acquired = await asyncio.wait_for(bridge.acquire(read=True), timeout=5.0)

    assert acquired is remote
    assert waits == [module.REMOTE_READ_FIRST_FRAME_GRACE_S]
    await bridge.release()


@pytest.mark.asyncio
async def test_a_warm_facade_starts_no_attempt_and_waits_not(make_bridge, monkeypatch) -> None:
    bridge, remote = make_bridge(attach=None, marker=False)
    remote.is_cold = False
    waits: list[float] = []
    monkeypatch.setattr(module, "asyncio", _AsyncioProxy(asyncio.wait, waits))

    acquired = await asyncio.wait_for(bridge.acquire(read=True), timeout=5.0)

    assert acquired is remote
    assert waits == []
    assert bridge.read_attach_task is None
    await bridge.release()


@pytest.mark.asyncio
async def test_a_retained_cold_facade_with_no_owner_skips_the_grace(
    make_bridge, monkeypatch
) -> None:
    """Any cold local facade with no claim mirror skips; "built here" is irrelevant."""
    gate = asyncio.Event()

    async def attach(**_: Any) -> bool:
        await gate.wait()
        return False

    bridge, remote = make_bridge(attach=attach, marker=False)
    bridge.remote = remote
    waits: list[float] = []
    monkeypatch.setattr(module, "asyncio", _AsyncioProxy(asyncio.wait, waits))

    acquired = await asyncio.wait_for(bridge.acquire(read=True), timeout=5.0)

    assert acquired is remote
    assert waits == [], "a retained cold facade with no owner claim mirror awaited the grace"
    task = bridge.read_attach_task
    assert task is not None and not task.done()
    assert bridge._read_attach_ownerless_task is task
    assert bridge._cold_fields()["attaching"] is False
    gate.set()
    await asyncio.wait_for(task, timeout=5.0)
    await bridge.release()


@pytest.mark.asyncio
async def test_a_retained_cold_facade_with_an_owner_marker_keeps_the_grace(
    make_bridge, monkeypatch
) -> None:
    """The `.session.pid` claim mirror present keeps the grace for a retained facade too."""
    gate = asyncio.Event()

    async def attach(**_: Any) -> bool:
        await gate.wait()
        return False

    bridge, remote = make_bridge(attach=attach, marker=True)
    bridge.remote = remote
    waits: list[float] = []
    monkeypatch.setattr(module, "asyncio", _AsyncioProxy(asyncio.wait, waits))

    acquired = await asyncio.wait_for(bridge.acquire(read=True), timeout=5.0)

    assert acquired is remote
    assert waits == [module.READ_FIRST_FRAME_GRACE_S]
    gate.set()
    task = bridge.read_attach_task
    assert task is not None
    await asyncio.wait_for(task, timeout=5.0)
    await bridge.release()


@pytest.mark.asyncio
async def test_ownerless_settle_after_live_rollover_publishes_nothing(
    make_bridge, monkeypatch
) -> None:
    """B2: a live facade at settle time is not "this ownerless attempt landed"."""
    gate = asyncio.Event()

    async def attach(**_: Any) -> bool:
        await gate.wait()
        return False

    bridge, remote = make_bridge(attach=attach)
    waits: list[float] = []
    monkeypatch.setattr(module, "asyncio", _AsyncioProxy(asyncio.wait, waits))
    scheduled: list[Any] = []
    monkeypatch.setattr(
        bridge, "_schedule_settle_publish", lambda *a, **k: scheduled.append((a, k))
    )
    bridge.subscribe(frontend_replace=True)

    await asyncio.wait_for(bridge.acquire(read=True), timeout=5.0)
    task = bridge.read_attach_task
    assert task is not None and not task.done()
    # The facade goes live through a rollover this attempt did not cause (the
    # attempt's locate answers False: no owner mirror).
    remote.is_cold = False
    gate.set()
    await asyncio.wait_for(task, timeout=5.0)
    for _ in range(5):
        await asyncio.sleep(0)

    assert scheduled == [], "ownerless settle treated another rollover as its own attach"
    assert task not in bridge.read_attach_outran
    assert bridge._read_attach_ownerless_task is None
    await bridge.release()
    assert bridge.users == 0


@pytest.mark.asyncio
async def test_ownerless_settle_with_a_classified_cold_reason_still_corrects(
    make_bridge, monkeypatch
) -> None:
    """M3: only the unchanged default cold verdict needs no correcting frame."""
    gate = asyncio.Event()

    async def attach(**_: Any) -> bool:
        await gate.wait()
        return False

    bridge, remote = make_bridge(attach=attach)
    waits: list[float] = []
    monkeypatch.setattr(module, "asyncio", _AsyncioProxy(asyncio.wait, waits))
    scheduled: list[Any] = []
    monkeypatch.setattr(
        bridge, "_schedule_settle_publish", lambda *a, **k: scheduled.append((a, k))
    )
    bridge.subscribe(frontend_replace=True)

    await asyncio.wait_for(bridge.acquire(read=True), timeout=5.0)
    task = bridge.read_attach_task
    assert task is not None and not task.done()
    remote.cold_reason = "owner-silent"
    gate.set()
    await asyncio.wait_for(task, timeout=5.0)
    for _ in range(5):
        await asyncio.sleep(0)

    assert scheduled, "a classified cold reason that arrived meanwhile owes a replace"
    _args, kwargs = scheduled[0]
    assert kwargs.get("emit_replace") is True
    await bridge.release()


@pytest.mark.asyncio
async def test_an_outrun_attach_suspends_the_next_grace_until_one_lands(
    make_bridge, monkeypatch
) -> None:
    """Adaptive local grace: outrun -> next open waits 0 -> landed clears -> restored.

    A busy owner runtime misses its on-loop bind grace, so the read attach
    outruns the first frame's grace every time. Remembering that lets the next
    open start the same single-flight attempt without paying the grace again;
    the late landing still publishes its ``frontend.replace`` and clears the
    memory, restoring the full grace for the following open.
    """
    gate = asyncio.Event()

    async def attach(**_: Any) -> bool:
        await gate.wait()
        return True

    bridge, remote = make_bridge(attach=attach, marker=True)
    waits: list[float] = []
    monkeypatch.setattr(module, "asyncio", _AsyncioProxy(asyncio.wait, waits))
    published: list[int] = []
    monkeypatch.setattr(bridge, "publish_frontend_replace", lambda: published.append(1))

    # 1. The first warm-local open pays the grace and its attempt outruns it.
    await asyncio.wait_for(bridge.acquire(read=True), timeout=5.0)
    assert waits == [module.READ_FIRST_FRAME_GRACE_S]
    task = bridge.read_attach_task
    assert task is not None and not task.done()
    assert bridge._read_attach_outran_until > time.monotonic()

    # 2. While remembered, the next open joins the same single-flight attempt
    #    but waits grace 0 for it.
    acquired = await asyncio.wait_for(bridge.acquire(read=True), timeout=5.0)
    assert acquired is remote
    assert waits == [module.READ_FIRST_FRAME_GRACE_S, 0.0]
    assert bridge.read_attach_task is task, "the attempt was not single-flight"
    assert not task.done()

    # 3. The late landing publishes the replace and clears the memory.
    gate.set()
    assert await asyncio.wait_for(task, timeout=5.0) is True
    for _ in range(5):
        await asyncio.sleep(0)
    assert published == [1], "the late landing did not publish its replace"
    assert bridge._read_attach_outran_until == 0.0

    # 4. With the memory cleared the next cold attempt gets the full grace again.
    new_gate = asyncio.Event()

    async def attach_again(**_: Any) -> bool:
        await new_gate.wait()
        return True

    monkeypatch.setattr(remote, "attach_existing", attach_again)
    await asyncio.wait_for(bridge.acquire(read=True), timeout=5.0)
    assert waits == [
        module.READ_FIRST_FRAME_GRACE_S,
        0.0,
        module.READ_FIRST_FRAME_GRACE_S,
    ]
    new_task = bridge.read_attach_task
    assert new_task is not None and new_task is not task and not new_task.done()
    new_gate.set()
    assert await asyncio.wait_for(new_task, timeout=5.0) is True
    for _ in range(5):
        await asyncio.sleep(0)
    for _ in range(3):
        await bridge.release()
    assert bridge.users == 0
