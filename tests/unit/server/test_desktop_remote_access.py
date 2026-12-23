"""What a bridge serves of a peer's conversation while its stream is, or is not, live.

The owner's side of this (a grant removed on a real relay) is
``tests/unit/network/test_remote_view_access.py``. These cells pin what needs a hand on
the clock: a stream that ends in the middle of a read, and which refusals count.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.harness.types import Message
from local_operator.network import projection
from local_operator.network.projection import (
    PeerViewDenied,
    RemoteStreamRefused,
    refuses_view,
)
from local_operator.server.utils.desktop_sessions import (
    DesktopSessionBridge,
    RemoteViewDenied,
)
from local_operator.session import attached
from local_operator.session.attached import AttachedSession
from tests.unit.server.test_desktop_remote_open import StubRemoteOwner, _peer_row

KEPT = "a row the stream delivered"
FRESH = "a row the owner just served"
NO_VIEW = "Mac may not do that on this device (it does not hold the 'view' capability)"


@pytest.fixture()
def owner_answer(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The owner's stored read: one fresh row, or a refusal when ``denied`` is set."""
    answer: dict[str, Any] = {"denied": False, "asked": 0}

    def page(_root: Any, **_ask: Any) -> dict[str, Any]:
        answer["asked"] += 1
        if answer["denied"]:
            raise PeerViewDenied(NO_VIEW)
        payload = {"role": "user", "content": [{"type": "text", "text": FRESH}]}
        row = {"id": "fresh", "ts": 1.0, "type": "message", "payload": payload}
        return {"entries": [row], "has_more": False, "cursor_missing": False}

    monkeypatch.setattr(projection, "peer_stored_history_page", page)
    return answer


async def _refuse_takeover() -> None:
    raise AssertionError("a remote viewer never takes over")


async def _attached_bridge(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[DesktopSessionBridge, Any]:
    """A bridge whose real facade was delivered ``KEPT`` over a stream that is live."""
    from local_operator.session import remote_open

    async def build(session_id: str, **kwargs: Any) -> AttachedSession:
        owner = StubRemoteOwner()
        return await AttachedSession.cold(
            session_id,
            config_dir=root,
            cwd="",
            takeover_factory=_refuse_takeover,
            surface="desktop",
            owner=owner,
            seed=owner.seed(),
        )

    monkeypatch.setattr(remote_open, "open_remote_viewer", build)
    row = _peer_row()
    bridge = DesktopSessionBridge(root, row.id, "", remote_row=row)
    async with bridge.lock:
        facade: Any = await bridge._ensure_facade()
    state = facade.frontend_state.model_copy(update={"conversation_title": KEPT})
    facade._install_frontend(state)
    facade.history = lambda: [Message.user(KEPT)]
    facade.attach_existing = _never_attaches
    facade._client = SimpleNamespace(connected=True, close=lambda: None)
    facade._note_wire_answer()
    facade._finish_sync()
    assert facade.owner_stream_live and not bridge.awaits_owner
    return bridge, facade


async def _never_attaches(**_budget: Any) -> bool:
    return False


async def _next_replace(stream: Any) -> dict[str, Any]:
    """The next ``frontend.replace``; the attention poll publishes on its own clock."""
    while (frame := await anext(stream))["type"] != "frontend.replace":
        assert frame["type"] == "attention", frame
    return frame


async def _close(bridge: DesktopSessionBridge) -> None:
    if bridge.remote is not None:
        bridge.remote._client = None
    await bridge.close()


@pytest.mark.asyncio
async def test_a_live_stream_answers_without_asking_the_owner_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owner_answer: dict[str, Any]
) -> None:
    bridge, _facade = await _attached_bridge(tmp_path, monkeypatch)
    try:
        assert KEPT in json.dumps(await bridge.snapshot())
        assert KEPT in json.dumps(await bridge.history())
        assert owner_answer["asked"] == 0
    finally:
        await _close(bridge)


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["while_reading", "while_building"])
@pytest.mark.parametrize("denied", [False, True])
async def test_a_stream_that_ends_during_a_read_takes_its_content_with_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner_answer: dict[str, Any],
    ends: str,
    denied: bool,
) -> None:
    """The page was read while live; the frame it lands in is finished after."""
    bridge, facade = await _attached_bridge(tmp_path, monkeypatch)
    held, reached = asyncio.Event(), asyncio.Event()
    name = "_stored_title_fallback" if ends == "while_reading" else "_wire_state_off_loop"
    real = getattr(bridge, name)

    async def stall(*args: Any) -> Any:
        built = await real(*args)
        if not reached.is_set():
            reached.set()
            await held.wait()
        return built

    monkeypatch.setattr(bridge, name, stall)
    try:
        read = asyncio.create_task(bridge.snapshot())
        await asyncio.wait_for(reached.wait(), 10)
        owner_answer["denied"] = denied
        facade._client.connected = False
        held.set()
        if denied:
            with pytest.raises(RemoteViewDenied):
                await asyncio.wait_for(read, 10)
            assert bridge.remote is None
            return
        frame = json.dumps(await asyncio.wait_for(read, 10))
        assert KEPT not in frame and FRESH in frame
        assert bridge.remote is facade, "a drop is not a refusal: the state is kept"
    finally:
        await _close(bridge)


@pytest.mark.asyncio
async def test_a_page_read_across_the_end_of_the_stream_is_the_owners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owner_answer: dict[str, Any]
) -> None:
    """``/history`` paging back: the rows were in hand before the older page's await."""
    bridge, facade = await _attached_bridge(tmp_path, monkeypatch)
    monkeypatch.setattr(AttachedSession, "history_before_token", property(lambda _self: "older"))

    async def older() -> None:
        facade._client.connected = False

    facade.load_older_display_page = older
    try:
        page = json.dumps(await bridge.history())
        assert KEPT not in page and FRESH in page
    finally:
        await _close(bridge)


@pytest.mark.asyncio
async def test_an_attach_that_fails_is_reported_to_each_window_on_its_own_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owner_answer: dict[str, Any]
) -> None:
    """One bridge, two viewers: who opened before the drop, and who opened during it."""
    bridge, facade = await _attached_bridge(tmp_path, monkeypatch)
    before, during = (bridge.subscribe(frontend_replace=True) for _ in range(2))
    streams = [bridge.events(before, epoch=None, after_seq=0)]
    try:
        assert (await anext(streams[0]))["type"] == "open"
        assert KEPT in json.dumps(await anext(streams[0]))
        facade._client.connected = False
        streams.append(bridge.events(during, epoch=bridge.epoch, after_seq=bridge.sequence))
        assert (await anext(streams[1]))["payload"]["gap"] is True
        assert KEPT not in json.dumps(await anext(streams[1]))

        bridge._schedule_settle_publish(facade, emit_replace=True)
        told = [await asyncio.wait_for(_next_replace(stream), 10) for stream in streams]
        assert [KEPT in json.dumps(frame) for frame in told] == [True, False]
        assert all(frame["payload"]["cold"] is True for frame in told)

        # Live again: the window that opened during the drop is given the whole
        # conversation, and the other one is not interrupted.
        facade._client.connected = True
        facade._note_owner_view(True)
        assert (await asyncio.wait_for(anext(streams[1]), 10))["type"] == "gap"
        assert KEPT in json.dumps(await anext(streams[1]))
        assert not before.awaiting_live and not before.resync_pending
    finally:
        for stream in streams:
            await stream.aclose()
        await _close(bridge)


@pytest.mark.asyncio
async def test_a_local_session_is_never_gated(tmp_path: Path) -> None:
    bridge = DesktopSessionBridge(tmp_path, "0a1b2c3d4e5f", str(tmp_path))
    bridge.remote = SimpleNamespace(  # type: ignore[assignment]
        verified_at=time.time(), is_cold=True, owner_stream_live=False
    )
    assert not bridge.awaits_owner and not bridge._view_is_retained()
    bridge._owner_view_changed(False)
    assert bridge.remote is not None


@pytest.mark.parametrize(
    ("code", "message", "denied"),
    [
        ("", NO_VIEW, True),
        ("not_authorised", NO_VIEW, True),
        ("not_a_member", "this device is not in that network", True),
        # Answers a stream open also labels ``not_authorised`` for want of a code.
        ("not_authorised", "session ab12 does not live on this device", False),
        ("not_authorised", "this link authenticated at the previous epoch", False),
        ("not_authorised", "it does not hold the 'drive' capability", False),
        ("peer_unreachable", "Mac stopped answering before it replied", False),
        ("session_unreachable", "the stream could not be opened", False),
        ("", "", False),
    ],
)
def test_only_the_owners_answer_about_view_is_a_denial(
    monkeypatch: pytest.MonkeyPatch, code: str, message: str, denied: bool
) -> None:
    assert refuses_view(code, message) is denied
    assert RemoteStreamRefused(code, message).view_denied is denied
    refusal = projection._RelayRefusal(refused=True, code=code, detail=message)
    monkeypatch.setattr(projection, "_relay_call", lambda *_a, **_k: refusal)

    def read() -> Any:
        return projection.peer_stored_history_page(None, device_id="d", session_id="s")

    if denied:
        with pytest.raises(PeerViewDenied):
            read()
    else:
        assert read() is None


def test_the_authoriser_still_says_it_in_the_words_this_reads() -> None:
    """The refusal crosses without a code, so its sentence is a contract."""
    from local_operator.network.authorizer import Authorizer
    from local_operator.network.types import Refusal

    link = SimpleNamespace(
        phase="member", network_id="n", device_id="d", epoch=1, capabilities=frozenset({"list"})
    )
    networks = SimpleNamespace(
        network=lambda _id: SimpleNamespace(epoch=1, name="home", member=lambda _d: None),
        local_session_ids=lambda: {"s"},
    )
    authorizer = Authorizer(networks, SimpleNamespace(record=lambda _event: None))  # type: ignore
    for op in ("net_stream", "net_session_history"):
        frame = {"op": op, "session_id": "s", "action": "open", "locality": "remote"}
        with pytest.raises(Refusal) as refused:
            authorizer.check(link, frame)  # type: ignore[arg-type]
        assert refuses_view("", refused.value.sentence), refused.value.sentence


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "dials"), [(NO_VIEW, 1), ("session ab12 does not live on this device", 2)]
)
async def test_recovery_stops_at_a_refused_view_and_at_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, message: str, dials: int
) -> None:
    from local_operator.session.frontend_state import FRONTEND_CAPABILITY

    bridge, facade = await _attached_bridge(tmp_path, monkeypatch)
    monkeypatch.setattr(attached, "COLD_FALLBACK_S", 1.0)
    record = SimpleNamespace(protocol=99, capabilities=[FRONTEND_CAPABILITY], pid=1)
    facade._owner.locate = lambda: (record, 1)
    dialled = []

    async def dial(_record: Any) -> Any:
        dialled.append(time.monotonic())
        raise RemoteStreamRefused("not_authorised", message)

    facade._dial = dial
    try:
        facade._client.connected = False
        facade._on_disconnected("owner exited")
        await asyncio.wait_for(facade._recovery_task, 10)
        assert len(dialled) == 1 if dials == 1 else len(dialled) >= dials
        assert facade.is_cold and not facade._recovering
        # Rebindable either way: a later read can pick up access that came back.
        assert facade._can_go_cold and facade._runtime_ready.is_set()
    finally:
        await _close(bridge)
