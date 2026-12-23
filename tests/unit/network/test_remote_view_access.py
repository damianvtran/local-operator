"""A peer's conversation is read with the access its owner grants NOW.

Two real relays, a real owner runtime and the desktop's own routes: the property is
about what the OWNER answers, so a stubbed owner could only restate the assumption.
Device A views, device B owns.
"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import pytest

from local_operator.session.peer_rows import clear_cache
from tests.unit.network import test_remote_viewer as rig
from tests.unit.network.test_relay_e2e import devices  # noqa: F401 — fixture
from tests.unit.network.test_remote_viewer import (  # noqa: F401 — fixtures
    _no_cached_rows,
    _wait,
    peer_pair,
)
from tests.unit.network.test_session_plane import (
    _call,
    _create_named_session_on_a_real_peer,
    _dial_to,
    _listen,
    _NamedRemoteCreate,
    _pair,
    _seed_journal,
)

MARKER = "hello from the owner"


def _set_view(owner: Any, viewer: Any, *, granted: bool) -> None:
    """Change what the owner lets the viewer do, with its own CLI's operation."""
    from local_operator.network import store

    (network,) = store.list_networks(owner.root)
    with store.mutate(network.network_id, owner.root) as record:
        # The rig's owner joined with the drive role; only an admin edits a grant.
        mine = record.self_member()
        assert mine is not None
        if "admin" not in mine.capabilities:
            mine.capabilities.append("admin")
            store.save(record, owner.root)
    reply = _call(
        owner.root,
        "net_member_caps",
        network=network.network_id,
        device_id=viewer.identity.device_id,
        **{"grant" if granted else "revoke": ["view"]},
    )
    assert reply["op"] == "ack", reply


@asynccontextmanager
async def _live_conversation(
    pair: Any, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[tuple[_NamedRemoteCreate, Any, Any]]:
    """An owner conversation with one turn, and the viewer's own HTTP routes."""
    created = await asyncio.to_thread(
        _create_named_session_on_a_real_peer, pair, monkeypatch, name="shared", prompt=MARKER
    )
    app, client = await rig._desktop_route_client(created.server_a.root, monkeypatch)
    try:
        await asyncio.to_thread(created.owner.wait_for_turn)
        await asyncio.to_thread(clear_cache)
        yield created, app.state.desktop_sessions, client
    finally:
        await client.aclose()
        await app.state.desktop_sessions.close()
        await asyncio.to_thread(created.stop)


async def _reads(client: Any, session_id: str, *, epoch: str, after_seq: int) -> dict[str, Any]:
    """A new window's three reads, each as ``(status, whether it carried the marker)``.

    ``/events`` is given a cursor this bridge issued. An opened stream never ends, so
    it is read as raw ASGI up to its snapshot.
    """
    base = f"/v1/desktop/sessions/{session_id}"
    answers: dict[str, Any] = {}
    for name, path in (("snapshot", base), ("history", f"{base}/history")):
        reply = await client.get(path)
        answers[name] = (reply.status_code, MARKER in reply.text)
        if reply.status_code != 200:
            assert reply.json()["detail"]["code"] == "remote_view_denied", reply.text
    status, body = 0, b""
    settled, never = asyncio.Event(), asyncio.Event()

    async def send(message: Any) -> None:
        nonlocal status, body
        status = message.get("status", status)
        body += message.get("body", b"")
        if message["type"] == "http.response.body" and (
            not message.get("more_body") or b'"snapshot"' in body
        ):
            settled.set()

    async def receive() -> Any:
        await never.wait()

    request = client.build_request(
        "GET", f"{base}/events", params={"epoch": epoch, "after_seq": after_seq}
    )
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": request.url.path,
        "raw_path": request.url.raw_path,
        "query_string": request.url.query,
        "root_path": "",
        "headers": [(key.lower(), value) for key, value in request.headers.raw],
        "server": ("localhost", 80),
        "client": ("127.0.0.1", 1),
    }
    call = asyncio.create_task(client._transport.app(scope, receive, send))
    try:
        await asyncio.wait_for(settled.wait(), 20.0)
    finally:
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)
    answers["events"] = (status, MARKER.encode() in body)
    return answers


REFUSED = {"snapshot": (403, False), "history": (403, False), "events": (403, False)}


async def _take(frames: Any, kind: str, *, timeout: float = 20.0) -> list[dict[str, Any]]:
    """Frames up to and including the first of ``kind``."""
    seen: list[dict[str, Any]] = []

    async def pull() -> None:
        async for frame in frames:
            seen.append(frame)
            if frame["type"] == kind:
                return

    await asyncio.wait_for(pull(), timeout)
    return seen


def _drop_stream(created: _NamedRemoteCreate) -> None:
    """End the link under the open stream, as an idle timeout does."""
    server = created.server_a
    with server._streams_lock:
        links = [s.link for s in server._streams.values() if s.link is not None]
    assert links, "no stream was open"
    links[0].close("timeout")


@pytest.mark.asyncio
async def test_removed_view_refuses_new_windows_and_a_new_grant_restores_them(
    peer_pair: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    async with _live_conversation(peer_pair, monkeypatch) as (created, pool, client):
        sid = created.session_id
        async with pool.session(sid, read=True) as bridge:
            sub = bridge.subscribe(frontend_replace=True)
            window = bridge.events(sub, epoch=None, after_seq=0)
            opened = await _take(window, "snapshot")
            assert MARKER in json.dumps(opened), "the first window never saw the conversation"
            assert not bridge.remote.is_cold
            # A frame in the ring, so a matching cursor has something to be given.
            bridge.publish("event", {"type": "message_update", "delta": MARKER})
            epoch, cursor = bridge.epoch, bridge.sequence - 1

            await asyncio.to_thread(_set_view, created.server_b, created.server_a, granted=False)
            assert await _wait(lambda: bridge.remote is None or bridge.remote.is_cold)

            assert await _reads(client, sid, epoch=epoch, after_seq=cursor) == REFUSED
            assert MARKER not in json.dumps([frame for frame, _size in bridge.replay])
            assert bridge.epoch != epoch
            # The open window is not closed and is sent nothing more.
            assert sub.id in bridge.subscribers and sub.awaiting_live
            lease = {"subscription_id": sub.id, "visible": True, "can_notify": False}
            watched = await client.post(f"/v1/desktop/sessions/{sid}/watch", json=lease)
            assert watched.status_code == 200, watched.text

            again = await client.get(f"/v1/desktop/sessions/{sid}")
            assert again.status_code == 403

            await asyncio.to_thread(_set_view, created.server_b, created.server_a, granted=True)
            back = await client.get(f"/v1/desktop/sessions/{sid}")
            assert back.status_code == 200, back.text
            assert MARKER in back.text
            assert back.json()["result"]["epoch"] != epoch
            # ...and the window that stayed open is brought up to date by itself.
            caught_up = await _take(window, "snapshot")
            assert MARKER in json.dumps(caught_up[-1])
            await window.aclose()


@pytest.mark.asyncio
async def test_a_refusal_learned_with_no_window_open_ends_the_retry_at_once(
    peer_pair: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    async with _live_conversation(peer_pair, monkeypatch) as (created, pool, client):
        async with pool.session(created.session_id, read=True) as bridge:
            await bridge.snapshot()
            facade = bridge.remote
            epoch = bridge.epoch
            started = time.monotonic()
            await asyncio.to_thread(_set_view, created.server_b, created.server_a, granted=False)
            # No read asks: the facade's own re-dial is what hears the owner.
            assert await _wait(lambda: bridge.remote is None, timeout_s=6.0)
            assert time.monotonic() - started < 6.0
            assert bridge.epoch != epoch
            assert await _wait(lambda: not facade._recovering, timeout_s=2.0)


@pytest.mark.asyncio
async def test_a_drop_serves_nothing_kept_and_the_open_window_resumes(
    peer_pair: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    async with _live_conversation(peer_pair, monkeypatch) as (created, pool, client):
        sid = created.session_id
        server_a = created.server_a
        async with pool.session(sid, read=True) as bridge:
            window = bridge.events(bridge.subscribe(), epoch=None, after_seq=0)
            await _take(window, "snapshot")
            bridge.publish("event", {"type": "message_update", "delta": MARKER})
            epoch, cursor = bridge.epoch, bridge.sequence - 1
            facade = bridge.remote

            # THE OWNER CANNOT BE REACHED: no verdict, just silence.
            with monkeypatch.context() as cut:
                cut.setattr(server_a, "_ensure_link", lambda *_a, **_k: None)
                await asyncio.to_thread(_drop_stream, created)
                assert await _wait(lambda: facade.is_cold)

                assert await _reads(client, sid, epoch=epoch, after_seq=cursor) == {
                    "snapshot": (200, False),
                    "history": (200, False),
                    "events": (200, False),
                }
                base = f"/v1/desktop/sessions/{sid}"
                for path in (base, f"{base}/history"):
                    answer = await client.get(path)
                    assert answer.status_code == 200, answer.text
                    page = answer.json()["result"]
                    page = page["payload"]["history"] if "payload" in page else page
                    assert page["entries"] == [] and page["cursor_missing"] is True
                late = bridge.subscribe(frontend_replace=True)
                late_window = bridge.events(late, epoch=epoch, after_seq=cursor, delta_resume=True)
                first = await _take(late_window, "snapshot")
                assert first[0]["type"] == "open" and first[0]["payload"]["gap"] is True
                assert MARKER not in json.dumps(first)
                # Kept, not dropped: this is what the open window resumes on.
                assert bridge.remote is facade and bridge.epoch == epoch and bridge.replay
                assert facade.history()

            # The next read re-attaches it, as any later window or poll does.
            if not await _wait(lambda: not facade.is_cold, timeout_s=10.0):
                await facade.attach_existing(budget=5.0)
            # The window that arrived during the drop gets the conversation now...
            assert MARKER in json.dumps((await _take(late_window, "snapshot"))[-1])
            # ...and the one that was open all along carries on in place.
            bridge.publish("event", {"type": "probe"})
            resumed = await _take(window, "event")
            while resumed[-1].get("payload", {}).get("type") != "probe":
                resumed += await _take(window, "event")
            assert not [f for f in resumed if f["type"] in ("gap", "snapshot")]
            assert bridge.epoch == epoch
            await window.aclose()
            await late_window.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["refusal", "drop"])
async def test_a_sync_that_landed_late_changes_nothing(
    peer_pair: Any, monkeypatch: pytest.MonkeyPatch, ends: str  # noqa: F811
) -> None:
    """The viewer's loop was busy across the sync's deadline and adopted it just after."""
    from local_operator.session.attached import AttachedSession

    on_time = AttachedSession._await_frontend
    pending: list[bool] = []

    async def busy(self: Any, future: Any, *, timeout: float, **options: Any) -> Any:
        pending.append(not future.done())
        asyncio.get_running_loop().call_soon(lambda: time.sleep(timeout + 0.05))
        return await on_time(self, future, timeout=timeout, **options)

    monkeypatch.setattr(AttachedSession, "_await_frontend", busy)
    async with _live_conversation(peer_pair, monkeypatch) as (created, pool, client):
        sid = created.session_id
        async with pool.session(sid, read=True) as bridge:
            assert await _wait(lambda: not bridge.remote.is_cold)
            assert MARKER in json.dumps(await bridge.snapshot()) and any(pending)
            epoch, cursor = bridge.epoch, bridge.sequence
            if ends == "refusal":
                await asyncio.to_thread(
                    _set_view, created.server_b, created.server_a, granted=False
                )
                assert await _wait(lambda: bridge.remote is None or bridge.remote.is_cold)
                assert await _reads(client, sid, epoch=epoch, after_seq=cursor) == REFUSED
                return
            facade = bridge.remote
            with monkeypatch.context() as cut:
                cut.setattr(created.server_a, "_ensure_link", lambda *_a, **_k: None)
                await asyncio.to_thread(_drop_stream, created)
                assert await _wait(lambda: facade.is_cold)
                answers = await _reads(client, sid, epoch=epoch, after_seq=cursor)
                assert set(answers.values()) == {(200, False)}


@pytest.mark.asyncio
async def test_every_read_that_hears_the_refusal_first_says_so(
    peer_pair: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """The other routes that read the conversation's state, each on a bridge just built."""
    from local_operator.server.routes import desktop_catalogues, desktop_lifecycle

    async with _live_conversation(peer_pair, monkeypatch) as (created, _pool, client):
        for module in (desktop_catalogues, desktop_lifecycle):
            client._transport.app.include_router(module.router)
        base = f"/v1/desktop/sessions/{created.session_id}"
        assert (await client.get(base)).status_code == 200
        await asyncio.to_thread(_set_view, created.server_b, created.server_a, granted=False)
        action = {
            "action_id": "prv_" + "a" * 32,
            "receipt_id": "r",
            "tool_call_id": "t",
            "profile_kind": "agent",
            "profile_name": "n",
        }
        for path in ("children/a1b2c3d4e5f6/status", "mcp", "variables", "failovers"):
            answer = await client.get(f"{base}/{path}")
            assert answer.status_code == 403, (path, answer.text)
            assert answer.json()["detail"]["code"] == "remote_view_denied"
        answer = await client.post(f"{base}/profile-action-status", json=action)
        assert answer.status_code == 403, answer.text


@pytest.mark.asyncio
async def test_an_idle_conversation_opens_from_the_owners_journal_while_view_is_granted(
    peer_pair: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """No runtime, so no stream ever: the owner's stored read is the whole path."""
    server_a, server_b, _host, _port = peer_pair
    ids = _seed_journal(server_b.root, rig.SESSION, [MARKER, "second"])
    record, _host_a, _port_a = _pair(peer_pair, monkeypatch, role="drive")
    host, port = _listen(server_b)
    link = _dial_to(server_a, record, host, port)
    app, client = await rig._desktop_route_client(server_a.root, monkeypatch)
    base = f"/v1/desktop/sessions/{rig.SESSION}"
    try:
        clear_cache()
        opened = await client.get(base)
        assert opened.status_code == 200, opened.text
        entries = opened.json()["result"]["payload"]["history"]["entries"]
        assert [entry["id"] for entry in entries] == ids

        await asyncio.to_thread(_set_view, server_b, server_a, granted=False)
        assert await _reads(client, rig.SESSION, epoch="none", after_seq=0) == REFUSED

        await asyncio.to_thread(_set_view, server_b, server_a, granted=True)
        page = await client.get(f"{base}/history")
        assert page.status_code == 200
        assert [entry["id"] for entry in page.json()["result"]["entries"]] == ids
    finally:
        await client.aclose()
        await app.state.desktop_sessions.close()
        link.close("test")


@pytest.mark.asyncio
async def test_a_conversation_the_owner_no_longer_holds_is_not_an_access_answer(
    peer_pair: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """The owner refuses this one without a code too; it keeps today's empty page."""
    from local_operator.server.utils.desktop_sessions import DesktopSessionBridge

    server_a, server_b, _host, _port = peer_pair
    _seed_journal(server_b.root, rig.SESSION, [MARKER])
    record, _host_a, _port_a = _pair(peer_pair, monkeypatch, role="drive")
    host, port = _listen(server_b)
    link = _dial_to(server_a, record, host, port)
    from local_operator.session.remote_open import remote_row_for

    try:
        clear_cache()
        row = await asyncio.to_thread(remote_row_for, rig.SESSION, server_a.root)
        assert row is not None
        bridge = DesktopSessionBridge(server_a.root, "ffffffffffe1", "", remote_row=row)
        page = await bridge.history(limit=10)
        assert page["entries"] == [] and page["cursor_missing"] is True
        await bridge.close()
    finally:
        link.close("test")
