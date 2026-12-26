"""Turn teardown must release the direct desktop lease even when the turn task is cancelled.

Session b78fd6119b59 (2026-12-26): a user-stop abort cancelled the turn while
``cleanup_turn`` was awaiting ``lease_release``; the bare await dropped the
request, so the direct lease — and the desktop cursor overlay's
"Thinking..." label — stayed painted until the 15 s heartbeat TTL.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from local_operator.computer_use import worker as worker_module
from local_operator.computer_use.protocol import Target
from local_operator.computer_use.worker import (
    ComputerLease,
    ComputerUseWorkerController,
)

APP = "com.example.Notes"


class _FakeClient:
    """Records ``lease_release`` calls; the release blocks until the gate opens."""

    def __init__(self) -> None:
        self.release_calls: list[dict[str, Any]] = []
        self.release_started = asyncio.Event()
        self.release_gate = asyncio.Event()

    async def lease_release(self, **kwargs: Any) -> dict[str, Any]:
        self.release_calls.append(kwargs)
        self.release_started.set()
        await self.release_gate.wait()
        return {"released": True}

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_cleanup_turn_releases_direct_lease_when_cancelled_mid_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeClient()
    controller = ComputerUseWorkerController(
        session_id="sess-cancel",
        config_dir=tmp_path,
        session_dir=tmp_path,
        client=client,  # type: ignore[arg-type]
    )
    lease = ComputerLease(
        lease_id="lease-1",
        mode="input",
        target=Target(app_id=APP),
        cursor_scope="desktop",
        turn_id="turn-1",
    )
    controller.direct_lease = lease

    heartbeat_ticks = 0

    async def heartbeat_once(**kwargs: Any) -> bool:
        nonlocal heartbeat_ticks
        del kwargs
        heartbeat_ticks += 1
        return True

    monkeypatch.setattr(controller, "_send_cursor_heartbeat_once", heartbeat_once)
    controller.ensure_cursor_heartbeat(lease)
    heartbeat = controller._cursor_heartbeat_tasks.get(lease.lease_id)
    assert heartbeat is not None and not heartbeat.done()

    cleanup = asyncio.create_task(controller.cleanup_turn())
    await asyncio.wait_for(client.release_started.wait(), timeout=2.0)
    cleanup.cancel()
    for _ in range(5):
        await asyncio.sleep(0)
    # The caller is cancelled, but the shielded release is still in flight and
    # teardown waits for it rather than dropping the request.
    assert not cleanup.done()
    client.release_gate.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(cleanup, timeout=2.0)
    for _ in range(5):
        await asyncio.sleep(0)

    assert [call["lease_id"] for call in client.release_calls] == ["lease-1"]
    assert controller.direct_lease is None
    assert lease.lease_id not in controller._cursor_heartbeat_tasks
    assert heartbeat.done()
    assert heartbeat_ticks == 0


def _gated_controller(
    tmp_path: Path,
) -> tuple[_FakeClient, ComputerUseWorkerController, ComputerLease]:
    client = _FakeClient()
    controller = ComputerUseWorkerController(
        session_id="sess-cancel",
        config_dir=tmp_path,
        session_dir=tmp_path,
        client=client,  # type: ignore[arg-type]
    )
    lease = ComputerLease(
        lease_id="lease-1",
        mode="input",
        target=Target(app_id=APP),
        cursor_scope="desktop",
        turn_id="turn-1",
    )
    controller.direct_lease = lease
    return client, controller, lease


@pytest.mark.asyncio
async def test_dispose_overlapping_cleanup_turn_release_still_lands_the_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """dispose() must not cancel an in-flight turn lease release.

    dispose() bulk-cancels ``_bg_tasks``; the release task used to live there,
    so a session dispose overlapping ``cleanup_turn`` cancelled ``lease_release``,
    the CancelledError was misattributed to the caller, and the lease (with its
    "Thinking..." overlay) stayed alive until the 15 s heartbeat TTL.
    """
    client, controller, lease = _gated_controller(tmp_path)
    heartbeat_ticks = 0

    async def heartbeat_once(**kwargs: Any) -> bool:
        nonlocal heartbeat_ticks
        del kwargs
        heartbeat_ticks += 1
        return True

    monkeypatch.setattr(controller, "_send_cursor_heartbeat_once", heartbeat_once)
    controller.ensure_cursor_heartbeat(lease)
    heartbeat = controller._cursor_heartbeat_tasks.get(lease.lease_id)
    assert heartbeat is not None and not heartbeat.done()

    cleanup = asyncio.create_task(controller.cleanup_turn())
    await asyncio.wait_for(client.release_started.wait(), timeout=2.0)
    dispose = asyncio.create_task(controller.dispose())
    for _ in range(10):
        await asyncio.sleep(0)
    # dispose has run its bulk-cancel and parked on the release; neither the
    # release nor the cleanup that awaits it may be cancelled.
    assert not cleanup.done()
    assert not any(task.cancelled() for task in controller._lease_release_tasks)

    client.release_gate.set()
    await asyncio.wait_for(cleanup, timeout=2.0)
    await asyncio.wait_for(dispose, timeout=2.0)
    for _ in range(5):
        await asyncio.sleep(0)

    assert [call["lease_id"] for call in client.release_calls] == ["lease-1"]
    assert controller.direct_lease is None
    assert heartbeat.done()
    assert heartbeat_ticks == 0


@pytest.mark.asyncio
async def test_cleanup_turn_falls_back_to_best_effort_when_release_task_is_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A release task cancelled out from under cleanup_turn must not drop the lease."""
    client, controller, lease = _gated_controller(tmp_path)
    best_effort_calls: list[dict[str, Any]] = []

    async def fake_best_effort(
        session_id: str, *, root: Path | None = None, lease_id: str | None = None
    ) -> bool:
        best_effort_calls.append({"session_id": session_id, "lease_id": lease_id})
        return True

    monkeypatch.setattr(worker_module, "release_session_lease_best_effort", fake_best_effort)

    cleanup = asyncio.create_task(controller.cleanup_turn())
    await asyncio.wait_for(client.release_started.wait(), timeout=2.0)
    release_task = next(iter(controller._lease_release_tasks))
    release_task.cancel()
    await asyncio.wait_for(cleanup, timeout=2.0)

    assert best_effort_calls == [{"session_id": "sess-cancel", "lease_id": "lease-1"}]
    assert controller.direct_lease is None
    assert lease.lease_id not in controller._cursor_heartbeat_tasks
