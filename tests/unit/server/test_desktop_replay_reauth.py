"""A remote desktop bridge replays its ring only while its upstream is live.

The ring holds frames this device received from the OWNER of a conversation that
lives on another device. When the owner takes ``view`` away it ends the stream and
the facade goes cold; a NEW desktop subscriber whose cursor still matches the
bridge's epoch used to be served the ring anyway, with no upstream authority left
to ask. These cells pin both directions: a cold remote bridge reports a gap (so the
renderer takes the authorized snapshot) and a live one still replays (so authorized
same-device fan-out and ordinary reconnects are unchanged).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from local_operator.server.utils.desktop_sessions import DesktopSessionBridge

OWNER_SESSION = "aaaabbbb0002"
SENTINEL = "SENTINEL-retained-before-revoke"


def _remote_bridge(tmp_path: Any, *, cold: bool) -> DesktopSessionBridge:
    bridge = DesktopSessionBridge(
        tmp_path.resolve(), OWNER_SESSION, "", remote_row=SimpleNamespace(device_id="peer-1")
    )
    # The facade's liveness is the one fact under test; every other attribute the
    # watch/lease plumbing touches is a no-op double.
    remote = MagicMock()
    remote.is_cold = cold
    remote.verified_at = None
    remote.attaching = False
    remote.update_desktop_watch = AsyncMock()
    remote.withdraw_desktop_watch = AsyncMock()
    bridge.remote = remote  # type: ignore[assignment]

    async def snapshot(**kwargs: Any) -> dict[str, Any]:
        kwargs["on_capture"](bridge.sequence)
        return {
            "session_id": OWNER_SESSION,
            "epoch": bridge.epoch,
            "seq": bridge.sequence,
            "type": "snapshot",
            "payload": {},
        }

    bridge.snapshot = snapshot  # type: ignore[method-assign]
    return bridge


async def _first_frames(bridge: DesktopSessionBridge, after_seq: int) -> list[dict[str, Any]]:
    stream = bridge.events(bridge.subscribe(), epoch=bridge.epoch, after_seq=after_seq)
    frames = [await anext(stream)]  # open
    # The snapshot closes the replay section: read through it.
    while frames[-1]["type"] != "snapshot":
        frames.append(await anext(stream))
    await stream.aclose()
    return frames


@pytest.mark.asyncio
async def test_a_cold_remote_bridge_does_not_replay_its_ring(tmp_path: Any) -> None:
    bridge = _remote_bridge(tmp_path, cold=False)
    bridge.publish("event", {"type": "notice", "text": SENTINEL})
    assert bridge.replay, "the frame must be retained for this to mean anything"
    bridge.remote.is_cold = True  # type: ignore[union-attr] — the owner ended the stream

    frames = await _first_frames(bridge, after_seq=0)

    assert frames[0]["payload"]["gap"] is True
    assert SENTINEL not in repr(frames)


@pytest.mark.asyncio
async def test_a_live_remote_bridge_still_replays_to_a_reconnecting_viewer(
    tmp_path: Any,
) -> None:
    bridge = _remote_bridge(tmp_path, cold=False)
    bridge.publish("event", {"type": "notice", "text": SENTINEL})

    frames = await _first_frames(bridge, after_seq=0)

    assert frames[0]["payload"]["gap"] is False
    assert SENTINEL in repr(frames)


@pytest.mark.asyncio
async def test_a_local_bridge_always_replays(tmp_path: Any) -> None:
    bridge = DesktopSessionBridge(tmp_path.resolve(), OWNER_SESSION, "")
    assert bridge.replay_authorized() is True
