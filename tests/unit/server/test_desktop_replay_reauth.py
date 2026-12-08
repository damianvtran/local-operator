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


YES = {"op": "ack", "detail": {"view": True}}
NO = {"op": "ack", "detail": {"view": False}}


@pytest.mark.asyncio
async def test_every_read_asks_the_owner_for_itself_and_nothing_is_remembered(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    ask = _owner_says(monkeypatch, YES)
    bridge = _bridge(tmp_path)

    await bridge.authorize_remote_view()
    await bridge.authorize_remote_view()

    assert ask.await_count == 2
    assert ask.await_args is not None
    assert ask.await_args.args[1] == "peer_session_view"
    assert ask.await_args.kwargs["peer"] == "peer-1"
    assert ask.await_args.kwargs["session_id"] == SESSION


@pytest.mark.asyncio
async def test_an_explicit_no_discards_staged_state_and_raises_a_data_free_denial(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _owner_says(monkeypatch, NO)
    bridge = _bridge(tmp_path)
    bridge.publish("event", {"type": "notice", "text": STAGED})
    old_epoch = bridge.epoch
    assert bridge.replay

    with pytest.raises(RemoteViewDenied) as denied:
        await bridge.authorize_remote_view()

    assert STAGED not in str(denied.value)
    assert not bridge.replay and bridge.sequence == 0
    assert bridge.epoch != old_epoch, "an old cursor must not match the new epoch"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        None,
        {"op": "error", "code": "peer_refused", "message": "no"},
        {"op": "error", "code": "not_authorised"},
        {"op": "error", "code": "epoch_stale"},
        {"op": "ack"},
        {"op": "ack", "detail": {"view": "yes"}},
        {"op": "ack", "detail": {"view": 1}},
        TimeoutError("slow"),
    ],
    ids=[
        "silence",
        "codeless-refusal",
        "typed-refusal",
        "stale-epoch",
        "bare-ack",
        "string-yes",
        "int-yes",
        "timeout",
    ],
)
async def test_anything_but_an_explicit_yes_or_no_is_unavailable_and_data_free(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, reply: Any
) -> None:
    _owner_says(monkeypatch, reply)
    bridge = _bridge(tmp_path)
    bridge.publish("event", {"type": "notice", "text": STAGED})

    with pytest.raises(RemoteViewUnavailable):
        await bridge.authorize_remote_view()

    # Unavailable is retryable and says nothing about the grant: the ring is untouched.
    assert bridge.replay


@pytest.mark.asyncio
async def test_a_silent_owner_costs_each_concurrent_read_one_bound_not_a_multiple(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import time

    from local_operator.network import relay

    async def never(*_args: Any, **_kwargs: Any) -> Any:
        await asyncio.sleep(30)

    monkeypatch.setattr(relay, "session_history_client_bound_s", lambda: 0.3)
    _owner_says(monkeypatch, YES)
    monkeypatch.setattr(relay, "async_control_request", never)
    bridge = _bridge(tmp_path)

    started = time.monotonic()
    results = await asyncio.gather(
        *(bridge.authorize_remote_view() for _ in range(3)), return_exceptions=True
    )
    elapsed = time.monotonic() - started

    assert all(isinstance(r, RemoteViewUnavailable) for r in results)
    assert elapsed < 0.3 * 2, f"reads queued behind each other ({elapsed:.2f}s for three)"


@pytest.mark.asyncio
async def test_a_local_bridge_never_asks(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    ask = _owner_says(monkeypatch, {"op": "ack", "detail": {"view": True}})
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
