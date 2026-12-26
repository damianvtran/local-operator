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

from local_operator.computer_use.protocol import Target
from local_operator.computer_use.worker import ComputerLease, ComputerUseWorkerController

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
