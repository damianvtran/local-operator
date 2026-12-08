"""A remote desktop bridge serves retained data only after the OWNER confirms the grant.

The ring, the hydrated window and the snapshot of a conversation that lives on
another device are copies of what that device sent. Only the owner's relay holds the
current grant, so a warm bridge or a cursor that still matches the epoch proves
nothing about it. These cells pin the decision: an owner ``ack`` admits (and is
remembered briefly, so one pane's burst costs one round trip), a refusal discards
what the bridge staged and raises a data-free denial, an owner that cannot be asked is
never read as "yes", a local bridge is untouched, and every ``read`` open of a remote
bridge goes through the check.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from local_operator.server.utils.desktop_sessions import (
    DesktopSessionBridge,
    DesktopSessions,
    RemoteViewDenied,
    RemoteViewUnavailable,
)

SESSION = "aaaabbbb0002"
STAGED = "retained-frame"


def _bridge(tmp_path: Any, *, remote: bool = True) -> DesktopSessionBridge:
    row = cast(Any, SimpleNamespace(owner_device="peer-1")) if remote else None
    return DesktopSessionBridge(tmp_path.resolve(), SESSION, "", remote_row=row)


def _owner_says(monkeypatch: pytest.MonkeyPatch, reply: Any) -> AsyncMock:
    """Stand in for this device's relay: ``reply`` is what the owner's answer comes to."""
    from local_operator.network import relay, store

    ask = AsyncMock(side_effect=reply if isinstance(reply, BaseException) else None)
    if not isinstance(reply, BaseException):
        ask.return_value = reply
    monkeypatch.setattr(relay, "async_control_request", ask)
    monkeypatch.setattr(store, "find_own_relay", lambda _root: MagicMock())
    return ask


@pytest.mark.asyncio
async def test_an_owner_ack_admits_and_is_remembered_for_the_burst(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    ask = _owner_says(monkeypatch, {"op": "ack"})
    bridge = _bridge(tmp_path)

    await bridge.authorize_remote_view()
    await bridge.authorize_remote_view()

    assert ask.await_count == 1
    assert ask.await_args is not None
    assert ask.await_args.kwargs["peer"] == "peer-1"
    assert ask.await_args.kwargs["session_id"] == SESSION


@pytest.mark.asyncio
async def test_a_refusal_discards_staged_state_and_raises_a_data_free_denial(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _owner_says(monkeypatch, {"op": "error", "code": "not_authorised", "message": "no"})
    bridge = _bridge(tmp_path)
    bridge.publish("event", {"type": "notice", "text": STAGED})
    old_epoch = bridge.epoch
    assert bridge.replay

    with pytest.raises(RemoteViewDenied):
        await bridge.authorize_remote_view()

    assert not bridge.replay and bridge.sequence == 0
    assert bridge.epoch != old_epoch, "an old cursor must not match the new epoch"


@pytest.mark.asyncio
async def test_a_denial_is_not_remembered(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    ask = _owner_says(monkeypatch, {"op": "error", "code": "not_authorised"})
    bridge = _bridge(tmp_path)
    for _ in range(2):
        with pytest.raises(RemoteViewDenied):
            await bridge.authorize_remote_view()
    assert ask.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [None, {"op": "error", "code": "session_unreachable"}, TimeoutError("slow")],
    ids=["silence", "unreachable", "timeout"],
)
async def test_an_owner_that_cannot_be_asked_is_never_read_as_yes(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, reply: Any
) -> None:
    _owner_says(monkeypatch, reply)
    bridge = _bridge(tmp_path)
    with pytest.raises(RemoteViewUnavailable):
        await bridge.authorize_remote_view()


@pytest.mark.asyncio
async def test_a_local_bridge_never_asks(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    ask = _owner_says(monkeypatch, {"op": "ack"})
    await _bridge(tmp_path, remote=False).authorize_remote_view()
    assert ask.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("read", [True, False])
async def test_the_pool_door_checks_remote_reads_and_still_releases(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, read: bool
) -> None:
    pool = DesktopSessions(tmp_path.resolve())
    bridge = _bridge(tmp_path)
    bridge.acquire = AsyncMock()  # type: ignore[method-assign]
    bridge.release = AsyncMock()  # type: ignore[method-assign]
    bridge.authorize_remote_view = AsyncMock(  # type: ignore[method-assign]
        side_effect=RemoteViewDenied("no")
    )
    pool.bridges[SESSION] = bridge

    async def _enter() -> None:
        async with pool.session(SESSION, read=read):
            pass

    if read:
        with pytest.raises(RemoteViewDenied):
            await _enter()
        bridge.authorize_remote_view.assert_awaited_once()
    else:
        await _enter()
        bridge.authorize_remote_view.assert_not_awaited()
    bridge.release.assert_awaited_once()
