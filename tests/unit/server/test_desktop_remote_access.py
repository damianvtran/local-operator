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
from local_operator.server.utils import desktop_sessions as ds
from local_operator.server.utils.desktop_sessions import (
    DesktopSessionBridge,
    RemoteViewDenied,
)
from local_operator.session import attached
from local_operator.session.attached import AttachedSession
from tests.unit.server.test_desktop_remote_open import (  # noqa: F401 — remote_api is a fixture
    StubRemoteOwner,
    _answer_rows,
    _peer_row,
    _remote_facade,
    remote_api,
)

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
    ("message", "refused"), [(NO_VIEW, True), ("session ab12 does not live on this device", False)]
)
async def test_the_redial_ends_with_a_refused_view_and_with_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, message: str, refused: bool
) -> None:
    """The refusal drops the facade, and the loop goes with it: no stop of its own."""
    from local_operator.session.frontend_state import FRONTEND_CAPABILITY

    bridge, facade = await _attached_bridge(tmp_path, monkeypatch)
    monkeypatch.setattr(attached, "COLD_FALLBACK_S", 1.0)
    record = SimpleNamespace(protocol=99, capabilities=[FRONTEND_CAPABILITY], pid=1)
    facade._owner.locate = lambda: (record, 1)
    facade._owner.make_client = lambda *_a, **_k: SimpleNamespace(
        connected=False, close=lambda: None
    )
    dialled = []

    async def connect(*_args: Any, **_kwargs: Any) -> None:
        dialled.append(time.monotonic())
        raise RemoteStreamRefused("not_authorised", message)

    facade._connect_client = connect
    try:
        facade._client.connected = False
        facade._on_disconnected("owner exited")
        await asyncio.wait_for(asyncio.gather(facade._recovery_task, return_exceptions=True), 10)
        await asyncio.gather(*bridge._disposals)
        assert not facade._recovering
        if refused:
            assert len(dialled) == 1 and bridge.remote is None
        else:
            assert len(dialled) > 1 and bridge.remote is facade and facade.is_cold
    finally:
        await _close(bridge)


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["drop", "refusal"])
@pytest.mark.parametrize("route", ["snapshot", "history", "events"])
async def test_a_sync_that_lands_late_is_held_to_the_same_rule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner_answer: dict[str, Any],
    route: str,
    ends: str,
) -> None:
    """A sync adopted after its deadline delivers the same content as one inside it."""
    bridge, facade = await _attached_bridge(tmp_path, monkeypatch)
    facade._verified_at = None
    late = asyncio.get_running_loop().create_future()
    landing = asyncio.create_task(asyncio.sleep(0, None))
    landing.add_done_callback(lambda _task: late.set_result("sync"))

    async def read() -> Any:
        if route != "events":
            return await getattr(bridge, route)()
        stream = bridge.events(bridge.subscribe(), epoch=bridge.epoch, after_seq=bridge.sequence)
        try:
            return [await anext(stream), await anext(stream)]
        finally:
            await stream.aclose()

    try:
        assert await facade._await_frontend(late, timeout=0) == "sync"
        assert facade.verified_at is not None
        # ...and the rule does not rest on that mark: the content is its own evidence.
        facade._verified_at = None
        facade._client.connected = False
        if ends == "refusal":
            owner_answer["denied"] = True
            with pytest.raises(RemoteViewDenied):
                await read()
            assert bridge.remote is None
        else:
            answer = json.dumps(await read())
            assert KEPT not in answer and FRESH in answer
            assert bridge.remote is facade
    finally:
        await _close(bridge)


@pytest.mark.asyncio
async def test_content_no_one_vouched_for_is_still_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owner_answer: dict[str, Any]
) -> None:
    """Each thing a facade can hold is enough by itself, and so is not knowing."""
    bridge, facade = await _attached_bridge(tmp_path, monkeypatch)
    state = bridge._canonical_state()
    try:
        facade._client.connected, facade._verified_at = False, None
        bridge._unattached_state = state  # the state as built, and rows
        assert bridge._view_is_retained()
        facade.history = lambda: []
        assert not bridge._view_is_retained(), "nothing was delivered: an idle conversation"
        bridge._unattached_state = None  # another state, and no rows
        assert bridge._view_is_retained()
        bridge._unattached_state = state

        def unreadable() -> Any:
            raise RuntimeError("not hydrated")

        facade.history = unreadable
        assert bridge._view_is_retained()
        bridge._owner_view_changed(False)
        assert bridge.remote is None
    finally:
        await _close(bridge)


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["drop", "drop_and_return", "refusal"])
async def test_an_open_window_is_never_emptied_by_its_own_catch_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owner_answer: dict[str, Any], ends: str
) -> None:
    """The stream ends while the snapshot an open window is owed is being read."""
    bridge, facade = await _attached_bridge(tmp_path, monkeypatch)
    sub = bridge.subscribe(frontend_replace=True)
    stream = bridge.events(sub, epoch=None, after_seq=0)
    build = bridge._wire_state_off_loop
    told: asyncio.Task[dict[str, Any]] | None = None
    drops = 1

    async def ends_during(capture: Any) -> Any:
        nonlocal drops
        built = await build(capture)
        if drops:
            drops -= 1
            facade._client.connected = False
        elif ends == "drop_and_return" and not facade._client.connected:
            facade._client.connected = True
            facade._note_owner_view(True)
        return built

    async def next_break() -> dict[str, Any]:
        while (frame := await anext(stream))["type"] not in ("gap", "snapshot"):
            pass
        return frame

    try:
        assert (await anext(stream))["type"] == "open"
        assert KEPT in json.dumps(await anext(stream))
        # The owner cannot be asked either, or refuses: both would be an empty page.
        if ends == "refusal":
            owner_answer["denied"] = True
        else:
            monkeypatch.setattr(projection, "peer_stored_history_page", lambda *_a, **_k: None)
        monkeypatch.setattr(bridge, "_wire_state_off_loop", ends_during)
        bridge.sequence += 1
        bridge._request_resync(sub, bridge.sequence)
        told = asyncio.create_task(next_break())
        if ends != "drop_and_return":
            await asyncio.wait({told}, timeout=0.5)
            assert not told.done(), "an open window was sent a snapshot with nothing in it"
            assert sub.awaiting_live and sub.id in bridge.subscribers
            if ends == "refusal":
                assert bridge.remote is None
                return
            facade._client.connected = True
            facade._note_owner_view(True)
        assert (await asyncio.wait_for(told, 10))["type"] == "gap"
        assert KEPT in json.dumps(await next_break())
    finally:
        if told is not None and not told.done():
            told.cancel()
            await asyncio.gather(told, return_exceptions=True)
        await stream.aclose()
        await _close(bridge)


@pytest.mark.asyncio
async def test_a_stream_that_comes_and_goes_within_one_read_leaves_nothing_in_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owner_answer: dict[str, Any]
) -> None:
    bridge, facade = await _attached_bridge(tmp_path, monkeypatch)
    facade._client.connected = False
    page_read = asyncio.Event()
    history = bridge.history

    async def lands(**_budget: Any) -> bool:
        facade._client.connected = not page_read.is_set()
        return facade._client.connected

    async def read_page(**ask: Any) -> Any:
        page = await history(**ask)
        page_read.set()
        return page

    async def title() -> str:
        await page_read.wait()
        facade._client.connected = False
        return ""

    facade.attach_existing = lands
    monkeypatch.setattr(bridge, "history", read_page)
    monkeypatch.setattr(bridge, "_stored_title_fallback", title)
    try:
        frame = json.dumps(await bridge.snapshot())
        assert KEPT not in frame and FRESH in frame
    finally:
        await _close(bridge)


@pytest.mark.asyncio
async def test_a_cursor_from_an_empty_page_is_not_resumed_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owner_answer: dict[str, Any]
) -> None:
    """Opened while the owner was away, back once it returned: the rows are still owed."""
    bridge, facade = await _attached_bridge(tmp_path, monkeypatch)

    async def reopen() -> list[dict[str, Any]]:
        cursor = {"epoch": bridge.epoch, "after_seq": bridge.sequence, "delta_resume": True}
        stream = bridge.events(bridge.subscribe(), **cursor)
        try:
            return [await anext(stream), await asyncio.wait_for(anext(stream), 5)]
        finally:
            await stream.aclose()

    try:
        live = bridge.events(
            bridge.subscribe(), epoch=bridge.epoch, after_seq=bridge.sequence, delta_resume=True
        )
        assert (await anext(live))["payload"].get("delta_resumed") is True
        await live.aclose()

        monkeypatch.setattr(projection, "peer_stored_history_page", lambda *_a, **_k: None)
        facade._client.connected = False
        page = (await bridge.snapshot())["payload"]["history"]
        assert page["entries"] == [] and page["cursor_missing"] is True
        facade._client.connected = True
        opened, snapshot = await reopen()
        assert not opened["payload"].get("delta_resumed")
        assert KEPT in json.dumps(snapshot)
    finally:
        await _close(bridge)


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["failure", "cancelled", "client_left"])
async def test_an_events_read_that_ends_early_gives_everything_back(
    remote_api: Any, monkeypatch: pytest.MonkeyPatch, ends: str  # noqa: F811
) -> None:
    """``/events`` reads its first frame before responding; nothing may outlive that."""
    client, root = remote_api
    monkeypatch.setattr(ds, "RECONNECT_DWELL_S", 0)
    row = _peer_row()
    _answer_rows(monkeypatch, row)
    _remote_facade(monkeypatch, root)
    reading, answer = asyncio.Event(), asyncio.Event()
    held: list[Any] = []

    async def stored(bridge: Any, **_ask: Any) -> dict[str, Any]:
        held.append((bridge, *bridge.subscribers.values()))
        reading.set()
        await answer.wait()
        if ends == "failure":
            raise RuntimeError("the read broke")
        return {"entries": [], "has_more": False, "cursor_missing": True, "has_newer": None}

    monkeypatch.setattr(DesktopSessionBridge, "_peer_stored_history", stored)
    request = client.build_request("GET", f"/v1/desktop/sessions/{row.id}/events")
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": request.url.path,
        "raw_path": request.url.raw_path,
        "query_string": b"",
        "root_path": "",
        "headers": [(key.lower(), value) for key, value in request.headers.raw],
        "server": ("localhost", 80),
        "client": ("127.0.0.1", 1),
    }
    started: list[Any] = []

    async def receive() -> Any:
        return {"type": "http.disconnect"}

    async def send(message: Any) -> None:
        if message["type"] == "http.response.start":
            started.append(message["status"])

    call = asyncio.create_task(client._transport.app(scope, receive, send))
    await asyncio.wait_for(reading.wait(), 10)
    ((bridge, sub),) = held
    assert bridge.users == 1 and not started, "the read comes before the response"
    if ends == "cancelled":
        call.cancel()
    else:
        answer.set()
    await asyncio.wait_for(asyncio.gather(call, return_exceptions=True), 10)
    assert bridge.users == 0
    assert not bridge.subscribers and not bridge._dwell_tasks
    # What is published from here on reaches no queue nobody reads.
    queued = sub.queue.qsize()
    bridge.publish("event", {"type": "probe"})
    assert sub.queue.qsize() == queued
