"""Two synthetic mesh peers: mobile schema/media travel through real auth/TCP."""

from __future__ import annotations

import asyncio
import base64
import threading
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import (
    AttachmentContent,
    Message,
    TextContent,
    ToolCall,
)
from local_operator.mobile.remote_sessions import (
    JOURNAL_HISTORY,
    RemoteSessionError,
    media_chunk,
    mesh_read,
)
from local_operator.network import relay, store
from local_operator.network.sync import SYNC_CHUNK_BYTES
from local_operator.network.types import PeerRecord
from local_operator.resume import SessionRow
from local_operator.session.attachments import AttachmentStore
from local_operator.session.transcript import Transcript
from tests.unit.network.test_relay_e2e import _dialable_devices, devices  # noqa: F401


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["lost-view", "no-answer", "no-link"])
async def test_codeless_lost_view_stream_refusal_stays_mobile_forbidden(
    peer_pair: Any, monkeypatch: Any, outcome: str
) -> None:
    """An actual owner authorizer refusal is not a missing transport answer.

    Use a fresh stream, not the already-shared viewer in the subscriber test:
    that test can refuse its prompt on an earlier coded admission path.
    """
    import json

    from local_operator.mobile.remote_sessions import public_error
    from local_operator.network.projection import (
        RemoteSessionClient,
        RemoteSessionFacts,
    )
    from tests.unit.network.test_relay_e2e import _pair_settled

    owner, borrower, _host, _port = peer_pair
    borrower.bind()
    borrower.bind_control()
    borrower.start()
    record, _host, _port = _pair_settled(
        peer_pair,
        monkeypatch,
        role="drive",
        settings=relay.NetworkSettings(port=borrower.settings.port, listen_address="127.0.0.1"),
    )
    with store.mutate(record.network_id, owner.root) as current:
        relay.set_member_capabilities(
            current, device_id=borrower.identity.device_id, revoke=("view",)
        )
        store.save(current, owner.root)
    answers: list[dict[str, Any]] = []
    original = relay.PeerLink.request

    def capture(link: Any, frame: dict[str, Any], **kwargs: Any) -> Any:
        reply = original(link, frame, **kwargs)
        if frame.get("op") == "net_stream" and frame.get("action") == "open":
            assert isinstance(reply, dict)
            answers.append(reply)
            if outcome == "no-answer":
                # Lose only this reply after the REAL owner refused it. The
                # borrower must distinguish no answer from that codeless answer.
                return None
        return reply

    monkeypatch.setattr(relay.PeerLink, "request", capture)
    if outcome == "no-link":
        monkeypatch.setattr(borrower, "_ensure_link", lambda _peer: None)
    local = store.find_own_relay(borrower.root)
    assert local is not None
    facts = RemoteSessionFacts(
        session_id="synthetic-codeless-view",
        device_id=owner.identity.device_id,
        device_name=owner.identity.name,
        protocol=2,
        control_port=local.control_port,
        control_key=local.control_key,
    )
    client = RemoteSessionClient(lambda _: None, lambda _: None, facts=facts)
    try:
        with pytest.raises(ConnectionError) as caught:
            await client.connect(facts.record(), facts.session_id)
        if outcome == "no-link":
            assert answers == []
        else:
            assert len(answers) == 1 and answers[0]["op"] == "error"
            assert "code" not in answers[0], "control must be the actual codeless authorizer reply"
        read = public_error(caught.value)
        command = public_error(caught.value, command=True)
        print(
            "CODELESS_MOBILE_RESULT",
            json.dumps(
                {
                    "outcome": outcome,
                    "read": [read.status, read.code],
                    "command": [command.status, command.code],
                    "peer_reply_has_code": False,
                }
            ),
        )
        if outcome == "lost-view":
            assert (read.status, read.code) == (403, "remote_forbidden")
            assert (command.status, command.code) == (403, "remote_forbidden")
        else:
            assert getattr(caught.value, "code", None) == "peer_unreachable"
            assert (read.status, read.code) == (503, "remote_unreachable")
            assert (command.status, command.code) == (503, "remote_unreachable")
    finally:
        client.close()


@pytest.fixture()
def peer_pair(request: pytest.FixtureRequest) -> Any:
    return request.getfixturevalue("devices")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "expired_entry", ["desktop-cold", "desktop-resident", "phone", "partial-refresh"]
)
async def test_http_open_refuses_a_session_id_held_by_two_paired_devices(
    peer_pair: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    expired_entry: str,
) -> None:
    import json
    from contextlib import AsyncExitStack, aclosing
    from types import SimpleNamespace

    from httpx import ASGITransport, AsyncClient
    from starlette.datastructures import State
    from starlette.types import Message as ASGIMessage

    from local_operator.config import ConfigManager
    from local_operator.mobile.auth import COOKIE_NAME, sign_cookie
    from local_operator.mobile.daemon import MobileDaemon, build_app
    from local_operator.network import identity
    from local_operator.server.utils.desktop_sessions import DesktopSessions
    from local_operator.session import peer_rows
    from tests.unit.network.test_relay_e2e import _pair_settled, serve_shaped_relay
    from tests.unit.network.test_session_plane import _seed_journal, _start_real_session

    owner_a, owner_b, host_a, port_a = peer_pair
    host_b, port_b = owner_b.bind()
    owner_b.bind_control()
    owner_b.start()
    # A third relay is a read-only member of both owners' networks. Neither
    # owner is a valid observer: its own durable journal would win locally.
    root = tmp_path / "observer"
    viewer = serve_shaped_relay(root, monkeypatch, identity=identity.mint(root, name="observer"))
    async with AsyncExitStack() as stack:
        stack.push_async_callback(asyncio.to_thread, viewer.stop)
        _, port = viewer.bind()
        viewer.bind_control()
        viewer.start()

        async def pair_owner(owner: relay.RelayServer, host: str, owner_port: int) -> str:
            record, _, _ = await asyncio.to_thread(
                _pair_settled,
                (owner, viewer, host, owner_port),
                monkeypatch,
                role="read",
                settings=relay.NetworkSettings(port=port, listen_address="127.0.0.1"),
            )
            capsys.readouterr()  # Drop ceremony output, not the HTTP evidence.
            return record.network_id

        await pair_owner(owner_a, host_a, port_a)
        sid, unique, moved = "aabbcc123456", "123456aabbcc", "c0ffee123456"
        other_title = "Other stored copy"
        _seed_journal(owner_a.root, sid, ["First owner's copy"])
        _seed_journal(owner_b.root, sid, ["Second owner's copy"])
        _seed_journal(owner_a.root, unique, ["Unique peer copy"])
        expected_ids = {sid, unique}
        if expired_entry == "desktop-resident":
            _seed_journal(owner_a.root, moved, ["Former placement"])
            expected_ids.add(moved)
        # Start the unique-owner control before the apps so their viewers
        # close before this runtime, and this runtime before the observer.
        with monkeypatch.context() as runtime_env:
            runtime_env.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(owner_a.root))
            live = await asyncio.to_thread(
                _start_real_session, owner_a.root, unique, str(owner_a.root)
            )
        stack.push_async_callback(asyncio.to_thread, live.stop)
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
        # Move only the catalogue clock. Pairing, transport and stream deadlines
        # use real time; the first request in each cell must do its own discovery.
        moment = 100.0
        monkeypatch.setattr(peer_rows, "time", SimpleNamespace(monotonic=lambda: moment))
        rows, silent = await asyncio.to_thread(peer_rows.read_listing, root, ttl_s=0)
        assert not silent and {(row.owner_device, row.id) for row in rows} == {
            (owner_a.identity.device_id, target) for target in expected_ids
        }
        actual = sorted(
            (owner.identity.device_id, owner.identity.name) for owner in (owner_a, owner_b)
        )

        # Observe real calls (including stream admission), not a fake listing.
        calls: list[tuple[str, str, str]] = []
        catalogue: list[str] = []
        catalogue_answers: dict[str, str | None] = {}
        request = relay.PeerLink.request

        def observe(link, frame, **kwargs):
            if link.server is viewer:
                if frame.get("session_id") in (sid, unique, moved):
                    calls.append((link.device_id, frame["op"], frame.get("action", "")))
                if frame.get("op") == "net_catalog" and not frame.get("session_id"):
                    catalogue.append(link.device_id)
                    answer = request(link, frame, **kwargs)
                    catalogue_answers[link.device_id] = None if answer is None else answer.get("op")
                    return answer
            return request(link, frame, **kwargs)

        monkeypatch.setattr(relay.PeerLink, "request", observe)
        from local_operator.server.app import app as desktop

        pool = DesktopSessions(root)
        state = State({"desktop_sessions": pool, "config_manager": ConfigManager(root)})
        monkeypatch.setattr(desktop, "state", state)
        desktop_bearer = "test-only"
        monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", desktop_bearer)
        stack.push_async_callback(pool.close)
        client = await stack.enter_async_context(
            AsyncClient(
                transport=ASGITransport(app=desktop),
                base_url="http://localhost",
                headers={"Authorization": f"Bearer {desktop_bearer}"},
            )
        )
        daemon = MobileDaemon(port=0, password="test-only", dial_registrants=False)
        phone = build_app(daemon)
        cookie = f"{COOKIE_NAME}={sign_cookie('test-only')}".encode()

        async def phone_open(session_id: str) -> tuple[int, bytes]:
            # Exercise the app's SSE route even on a broken build (200 and an
            # ongoing stream). Disconnect after the first event, not on a timer.
            path = f"/api/sessions/{session_id}/events"
            frames: list[ASGIMessage] = []
            request_pending = True
            disconnected = asyncio.Event()

            async def receive() -> ASGIMessage:
                nonlocal request_pending
                if request_pending:
                    request_pending = False
                    return {"type": "http.request", "body": b"", "more_body": False}
                await disconnected.wait()
                return {"type": "http.disconnect"}

            async def send(frame: ASGIMessage) -> None:
                frames.append(frame)
                if frame.get("body", b"").startswith(b"event:"):
                    disconnected.set()
                    raise asyncio.CancelledError

            scope = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.4"},
                "method": "GET",
                "scheme": "http",
                "path": path,
                "raw_path": path.encode(),
                "query_string": b"",
                "headers": [(b"cookie", cookie)],
                "server": ("localhost", 80),
                "client": ("synthetic", 1),
            }
            try:
                await asyncio.wait_for(phone(scope, receive, send), timeout=5)
            except asyncio.CancelledError:
                assert frames[-1].get("body", b"").startswith(b"event:")
            return frames[0]["status"], b"".join(frame.get("body", b"") for frame in frames)

        path = f"/v1/desktop/sessions/{sid}"
        async with AsyncClient(
            transport=ASGITransport(app=desktop), base_url="http://localhost"
        ) as anon:
            denied_desktop = await anon.get(path)
        async with AsyncClient(
            transport=ASGITransport(app=phone), base_url="http://localhost"
        ) as anon:
            denied_phone = await anon.get(f"/api/sessions/{sid}/events")
        for denied in (denied_desktop, denied_phone):
            assert denied.status_code == 401 and "candidates" not in denied.text
            assert all(name not in denied.text for _, name in actual)
        assert not calls and not catalogue

        def assert_candidates(payload: dict[str, Any], expected: list[tuple[str, str]]) -> None:
            assert payload["code"] == "session_ambiguous"
            assert payload["candidates"] == [
                {"device_id": device_id, "name": name} for device_id, name in expected
            ]
            text = payload.get("text") or payload["message"]
            assert all(name in text for _, name in expected)

        async def assert_refusal(
            target: str, *, source: str, visible: list[tuple[str, str]] | None = None
        ) -> None:
            expected = actual if visible is None else visible
            refused = await client.get(f"/v1/desktop/sessions/{target}")
            phone_status, phone_body = await phone_open(target)
            assert (refused.status_code, phone_status) == (409, 409)
            desktop_payload, phone_payload = refused.json()["detail"], json.loads(phone_body)
            print(
                "PAIRED_OPEN",
                source,
                refused.status_code,
                phone_status,
                [p["candidates"] for p in (desktop_payload, phone_payload)],
                "target_calls",
                calls,
            )
            for payload, body in ((desktop_payload, refused.content), (phone_payload, phone_body)):
                # Check the whole envelope, not just the structured candidate array.
                assert other_title.encode() not in body
                for device in actual:
                    if device not in expected:
                        assert all(value.encode() not in body for value in device), body
                assert_candidates(payload, expected)
            assert not calls, "no session-bound read, stream open or command reached either owner"
            assert target not in daemon.table.session_subscribers
            assert not (root / "sessions" / target).exists()
            assert not list((root / "running").glob("*"))

        # A alone answers while B is unpaired. Fresh cache and a unique live
        # owner are controls for cost and actual stream admission.
        unique_path = f"/v1/desktop/sessions/{unique}"
        unique_desktop = await client.get(unique_path)
        unique_status, unique_phone = await phone_open(unique)
        assert (unique_desktop.status_code, unique_status) == (200, 200)
        assert "Unique peer copy" in unique_desktop.text and b"Unique peer copy" in unique_phone
        assert {device for device, _, _ in calls} == {owner_a.identity.device_id}
        assert (owner_a.identity.device_id, "net_stream", "open") in calls
        assert not catalogue

        async with pool.session(unique, read=True) as resident, AsyncExitStack() as stream:
            sub = resident.subscribe()
            events = await stream.enter_async_context(
                aclosing(resident.events(sub, epoch=None, after_seq=0))
            )
            assert (await anext(events))["type"] == "open"
            assert "Unique peer copy" in json.dumps(await anext(events))
            _seed_journal(owner_b.root, unique, [other_title])
            network_b = await pair_owner(owner_b, host_b, port_b)
            moment += peer_rows.LISTING_TTL_S + 1
            assert not catalogue  # No list poll between pairing and the actual open.
            calls.clear()
            users = resident.users
            if expired_entry == "phone":
                status, body = await phone_open(unique)
                payload = json.loads(body) if status == 409 else {}
            else:
                if expired_entry == "desktop-cold":
                    cold_pool = DesktopSessions(root)
                    stack.push_async_callback(cold_pool.close)
                    with monkeypatch.context() as cold:
                        cold.setattr(desktop.state, "desktop_sessions", cold_pool)
                        response = await client.get(unique_path)
                    assert (unique in cold_pool.bridges) == (response.status_code == 200)
                else:
                    response = await client.get(unique_path)
                status = response.status_code
                payload = response.json().get("detail", {})
            print("EXPIRED_PAIRED_OPEN", expired_entry, status, actual, catalogue, calls)
            assert status == 409
            assert_candidates(payload, actual)
            assert sorted(catalogue) == [device_id for device_id, _ in actual]
            assert catalogue_answers == dict.fromkeys(catalogue, "ack")

            def assert_resident() -> None:
                assert pool.bridges[unique] is resident and resident.users == users
                assert resident.subscribers.get(sub.id) is sub and not sub.overflow

            assert_resident()
            catalogue.clear()
            await assert_refusal(unique, source="ready/live+stored")
            assert_resident()
            assert not catalogue

            if expired_entry == "partial-refresh":
                # Stop only the disposable relay. The other copy and its
                # membership still exist; a freshly partial list is not absence.
                await asyncio.to_thread(owner_b.stop)
                other_copy = owner_b.root / "sessions" / unique
                assert other_copy.is_dir()
                a_id, b_id = owner_a.identity.device_id, owner_b.identity.device_id
                only_a = [(a_id, owner_a.identity.name)]
                cold_pool = DesktopSessions(root)
                stack.push_async_callback(cold_pool.close)

                moment += peer_rows.LISTING_TTL_S + 1
                await assert_refusal(unique, source="known collision/B unanswered", visible=only_a)
                assert catalogue == [a_id]
                assert_resident()
                catalogue.clear()

                # An ordinary list poll replaces the same cache as Open does.
                # It must not show a stale B row, or erase B's routing veto.
                moment += peer_rows.LISTING_TTL_S + 1
                listed = await asyncio.to_thread(peer_rows.peer_session_rows, root)
                assert {row.owner_device for row in listed if row.id == unique} == {a_id}
                assert [peer.device_id for peer in peer_rows.unanswered_peers(root)] == [b_id]
                assert catalogue == [a_id]
                catalogue.clear()
                await assert_refusal(unique, source="known collision/list poll", visible=only_a)
                with monkeypatch.context() as cold:
                    cold.setattr(desktop.state, "desktop_sessions", cold_pool)
                    await assert_refusal(unique, source="known collision/cold pool", visible=only_a)
                assert unique not in cold_pool.bridges and not catalogue
                assert_resident()

                def set_b_listing(*, allowed: bool) -> None:
                    with store.mutate(network_b, owner_b.root) as membership:
                        change = relay.set_member_capabilities(
                            membership,
                            device_id=viewer.identity.device_id,
                            grant=("list",) if allowed else (),
                            revoke=() if allowed else ("list",),
                        )
                        assert change.changed and ("list" in change.capabilities) == allowed
                        store.save(membership, owner_b.root)

                # B is still a member and still has the copy, but its real
                # authorizer refuses the catalogue. Membership isn't disclosure.
                set_b_listing(allowed=False)
                with monkeypatch.context() as restart:
                    recovered = serve_shaped_relay(
                        owner_b.root,
                        restart,
                        identity=owner_b.identity,
                        settings=relay.NetworkSettings(port=port_b, listen_address=host_b),
                    )
                stack.push_async_callback(asyncio.to_thread, recovered.stop)
                recovered.bind()
                recovered.bind_control()
                recovered.start()
                moment += peer_rows.LISTING_TTL_S + 1
                catalogue_answers.clear()
                await assert_refusal(unique, source="known collision/B list denied", visible=only_a)
                assert sorted(catalogue) == sorted((a_id, b_id))
                assert catalogue_answers == {a_id: "ack", b_id: "error"}
                assert any(
                    row["actor"] == viewer.identity.device_id
                    and row.get("cause") == "capability_denied"
                    and row["detail"].get("op") == "net_catalog"
                    and row["detail"].get("capability") == "list"
                    for row in recovered.audit.tail(network_id=network_b)
                )
                assert other_copy.is_dir()
                assert_resident()

                # A permitted answer without the ID, not a refusal, settles B.
                other_copy.rename(owner_b.root / "former-collision-copy")
                set_b_listing(allowed=True)
                catalogue.clear()
                catalogue_answers.clear()
                moment += peer_rows.LISTING_TTL_S + 1
                reopened = await client.get(unique_path)
                phone_status, phone_body = await phone_open(unique)
                print("VISIBLE_UNIQUE_RETRY", reopened.status_code, phone_status, catalogue_answers)
                assert (reopened.status_code, phone_status) == (200, 200)
                assert "Unique peer copy" in reopened.text and b"Unique peer copy" in phone_body
                assert sorted(catalogue) == sorted((a_id, b_id))
                assert catalogue_answers == {a_id: "ack", b_id: "ack"}
                assert not peer_rows.unanswered_peers(root)
                assert {device for device, _, _ in calls} == {a_id}
                assert_resident()
                return  # Leave the other test cells' transport and timing untouched.

        if expired_entry == "desktop-resident":
            # An authoritative B-only answer is not a collision, but it cannot
            # admit a new request to an active A-bound bridge either.
            moved_path = f"/v1/desktop/sessions/{moved}"
            async with pool.session(moved, read=True) as old_bridge:
                prior = await client.get(moved_path)
                assert prior.status_code == 200 and "Former placement" in prior.text
                (owner_a.root / "sessions" / moved).rename(owner_a.root / "former-placement")
                _seed_journal(owner_b.root, moved, ["Current placement"])
                moment += peer_rows.LISTING_TTL_S + 1
                calls.clear()
                catalogue.clear()
                previous_users = old_bridge.users
                changed = await client.get(moved_path)
                assert changed.status_code == 409 and not calls
                assert changed.json()["detail"]["code"] == "session_owner_changed"
                assert pool.bridges[moved] is old_bridge and old_bridge.users == previous_users
                assert sorted(catalogue) == [device_id for device_id, _ in actual]
            # The now-idle binding can be retired, and a clean retry uses B.
            assert (await client.get(moved_path)).status_code == 409
            assert moved not in pool.bridges and not calls
            reopened = await client.get(moved_path)
            print("SOLE_NEW_OWNER", changed.status_code, reopened.status_code, calls)
            assert reopened.status_code == 200 and "Current placement" in reopened.text
            assert {device for device, _, _ in calls} == {owner_b.identity.device_id}
            calls.clear()
            catalogue.clear()

        # The snapshot starts cold; the phone then sees that real listing cached.
        peer_rows.clear_cache()
        await assert_refusal(sid, source="cold/stored")
        assert sorted(catalogue) == [device_id for device_id, _ in actual]
        assert sid not in pool.bridges

        # Siblings of Open must not turn the typed conflict into a 500 or
        # dispatch work through the old first-match result.
        attachment = await client.get(f"{path}/attachments/{'ab' * 16}")
        files = await client.get(f"{path}/files")
        intent = await client.post(
            f"{path}/settings-intents",
            json={"kind": "effort", "value": "high", "request_id": "collision"},
        )
        for response in (attachment, files, intent):
            assert response.status_code == 409
            assert response.json()["detail"]["code"] == "session_ambiguous"
        assert not calls and not (root / "sessions" / sid).exists()

        # Past-session resume is a local-only entry point, not a remote selector.
        async with AsyncClient(
            transport=ASGITransport(app=phone),
            base_url="http://localhost",
            headers={"Cookie": cookie.decode()},
        ) as phone_client:
            past = await phone_client.post("/api/sessions/resume", json={"session_id": sid})
            assert past.status_code == 404
            command = await phone_client.post(
                f"/api/sessions/{sid}/command", json={"op": "interrupt"}
            )
            assert command.status_code == 409 and command.json()["code"] == "session_ambiguous"
        assert not calls and not (root / "sessions" / sid).exists()

        # A proven local journal still wins even with an expired peer collision.
        catalogue.clear()
        moment += peer_rows.LISTING_TTL_S + 1
        _seed_journal(root, sid, ["Proven local copy"])
        local_desktop = await client.get(path)
        local_status, local_phone = await phone_open(sid)
        assert (local_desktop.status_code, local_status) == (200, 200)
        assert "Proven local copy" in local_desktop.text and b"Proven local copy" in local_phone
        assert not calls and not catalogue


def seed(server: relay.RelayServer) -> tuple[str, bytes]:
    session_id = "mobile-peer-history"
    raw = bytes(range(256)) * (SYNC_CHUNK_BYTES // 128 + 1)
    attachment_store = AttachmentStore(server.root / "attachments")
    ref = attachment_store.put(base64.b64encode(raw).decode(), "video/mp4")
    assert ref is not None
    directory = server.root / "sessions" / session_id
    directory.mkdir(parents=True)
    transcript = Transcript(directory)
    assistant = Message(
        role="assistant",
        content=[TextContent(text="")],
        tool_calls=[ToolCall(id="clip-call", name="generate_video", arguments={})],
    )
    message = Message(
        role="tool",
        tool_call_id="clip-call",
        content=[
            TextContent(text="retained video"),
            AttachmentContent(kind="video", attachment=ref.digest, content_type="video/mp4"),
        ],
    )

    async def append() -> None:
        await transcript.append_message(assistant)
        await transcript.append_message(message)

    asyncio.run(append())
    return f"{assistant.id}:clip-call", raw


def test_mobile_history_and_multichunk_media_over_real_mesh(
    peer_pair: Any, monkeypatch: Any
) -> None:
    server_a, server_b, _host, _port = peer_pair
    _dialable_devices(peer_pair, monkeypatch)
    entry_id, expected = seed(server_b)
    row = SessionRow(
        id="mobile-peer-history",
        mtime=0.0,
        name="synthetic",
        owner_device=server_b.identity.device_id,
    )
    record = store.find_own_relay(server_a.root)
    assert record is not None
    reply = relay.control_request(
        record,
        "peer_session_history",
        peer=row.owner_device,
        session_id=row.id,
        mobile_session_read="history",
        limit=3,
    )
    assert reply is not None and reply.get("op") == "ack", reply
    page = mesh_read(server_a.root, row, "history", limit=3)
    assert page["entries"][0]["id"] == entry_id
    assert page["entries"][0]["videos"][0]["index"] == 0
    assert "payload" not in page["entries"][0]
    result = bytearray()
    identity = None
    while len(result) < len(expected):
        metadata, data = media_chunk(
            server_a.root,
            row,
            entry_id=entry_id,
            index=0,
            kind="video",
            offset=len(result),
            length=SYNC_CHUNK_BYTES,
            expected_media_id=identity,
        )
        identity = metadata["media_id"]
        assert metadata["session_id"] == row.id
        assert len(data) <= SYNC_CHUNK_BYTES
        result.extend(data)
    assert bytes(result) == expected
    # Media did not tear down the shared encrypted link, and no read engaged a
    # session owner. An ordinary read still traverses that same mesh afterward.
    assert mesh_read(server_a.root, row, "history", limit=3)["entries"][0]["id"] == entry_id
    assert not list((server_b.root / "running").glob("*"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "query"),
    [
        ("answer", b""),
        ("answer", b"tail=20&delta=1&have="),
        ("live-answer", b""),
        ("live-answer", b"tail=20&delta=1&have="),
        ("live-revoked", b"tail=20&delta=1&have="),
        ("gap", b"tail=20&delta=1&have="),
        ("echo", b""),
        ("pinned-empty", b""),
        ("unpinned-empty", b"tail=20&delta=1&have="),
        ("missing", b""),
        ("revoked", b"tail=20&delta=1&have="),
    ],
)
async def test_capped_older_owner_sse_seed_recovers_visible_tail(
    peer_pair: Any, monkeypatch: Any, case: str, query: bytes
) -> None:
    import json
    from contextlib import AsyncExitStack, closing

    from httpx import ASGITransport, AsyncClient
    from starlette.types import Message as ASGIMessage

    from local_operator.harness.types import CustomMessage
    from local_operator.mobile import daemon as mobile_daemon
    from local_operator.mobile import projection as mobile_projection
    from local_operator.mobile import remote_sessions as remote
    from local_operator.mobile.auth import COOKIE_NAME, sign_cookie
    from local_operator.mobile.daemon import (
        _PROJECTION_CLOCK_FIELDS,
        MobileDaemon,
        _frame_digest,
        build_app,
    )
    from local_operator.mobile.types import (
        PROJECTION_TRANSCRIPT_LIMIT,
        SessionProjection,
        TranscriptEntry,
    )
    from local_operator.session.runtime import registry
    from tests.unit.network.test_relay_e2e import _live_link
    from tests.unit.network.test_session_plane import _start_real_session

    owner, viewer, *_ = peer_pair
    network, _link = await asyncio.to_thread(_live_link, peer_pair, monkeypatch)
    live = case.startswith("live-")
    idle = case in ("answer", "missing")
    sid = f"capped-peer-seed-{case}{'-delta' if query else ''}"
    warning_type = "session_mcp_unavailable"
    projection = SessionProjection(session_id=sid, pid=0)
    raw = []
    with closing(Transcript(owner.root / "sessions" / sid)) as journal:
        if case != "unpinned-empty":
            await journal.append_message(Message.user("Real opener", id="opener"))
            raw.append(TranscriptEntry(id="opener", kind="user", text="Real opener"))
        if case == "gap":
            for index in range(PROJECTION_TRANSCRIPT_LIMIT):
                await journal.append_message(
                    Message.user(f"Earlier prompt {index}", id=f"earlier-{index}")
                )
        if live or case in ("answer", "gap", "echo", "revoked"):
            await journal.append_message(Message.assistant("Real retained answer", id="answer"))
            raw.append(TranscriptEntry(id="answer", kind="assistant", text="Real retained answer"))
        warning_count = 80 + int(case == "unpinned-empty")
        for index in range(warning_count):
            row_id = f"warning-{index:02d}"
            await journal.append_message(
                CustomMessage(
                    id=row_id,
                    custom_type=warning_type,
                    attribution="system",
                    details={"text": "Owner-only MCP warning"},
                )
            )
            raw.append(
                TranscriptEntry(
                    id=f"missing-{index}" if case == "missing" else row_id,
                    kind="notice",
                    text="Owner-only MCP warning",
                    custom_type=warning_type,
                )
            )
        retained = journal.path.read_bytes()
    actual_warnings = sum(
        json.loads(line).get("payload", {}).get("custom_type") == warning_type
        for line in retained.splitlines()
    )
    assert actual_warnings == warning_count

    # Only the old owner's serialization differs. Its real row cap runs before
    # the hidden-row filter; all courier, projection, route and history auth
    # on the viewer and the owner's retained history reader are production code.
    if case == "gap":
        raw.append(TranscriptEntry(id="err-owner-control", kind="notice", text="Still visible"))
    projection.transcript = mobile_projection.ProjectionFold(projection)._cap_tail(raw)
    seed = projection.to_json()
    assert len(seed["transcript"]) == PROJECTION_TRANSCRIPT_LIMIT
    pinned = case != "unpinned-empty"
    assert bool(seed.get("transcript_head_pinned")) is pinned and seed["transcript_has_older"]
    edge = seed["transcript"][int(pinned)]["id"]
    if live or case == "answer":
        assert edge == "warning-01"
    shifted = [seed["transcript"][0], *seed["transcript"][2:]]
    real_read = remote.owner_read
    owner_reads = []
    dialed = []
    refusals = []
    request = relay.PeerLink.request

    def revoke_view():
        with store.mutate(network.network_id, owner.root) as current:
            relay.set_member_capabilities(
                current, device_id=viewer.identity.device_id, revoke=("view",)
            )
            store.save(current, owner.root)

    def observe(link, frame, **kwargs):
        matching = link.server is viewer and frame.get("session_id") == sid
        if matching:
            dialed.append((frame["op"], frame.get("mobile_session_read")))
            if case == "live-revoked" and frame.get("before_id") == "warning-02":
                # The changed welcome already arrived on an authenticated stream.
                # Its new raw edge still needs its own authorized history hop.
                revoke_view()
        reply = request(link, frame, **kwargs)
        if matching and isinstance(reply, dict) and reply.get("op") == "error":
            refusals.append((reply.get("code"), reply.get("message")))
        return reply

    def old_owner(root, session_id, frame):
        assert root == owner.root and session_id == sid
        purpose = frame["mobile_session_read"]
        owner_reads.append((purpose, frame.get("before_id")))
        if purpose == "projection":
            if case == "revoked":
                # Revoke after the authorized projection was dispatched, before
                # the next hop can disclose even one durable conversation row.
                revoke_view()
            return {"mobile_session_read": 1, "session_id": sid, "projection": seed}
        if case == "echo":
            return {
                "mobile_session_read": 1,
                "session_id": sid,
                "entries": [seed["transcript"][int(pinned)]],
                "has_more": True,
            }
        # Emulate the old owner's history fold too. The returned warning-only
        # page must prove exhaustion without putting a warning on the HTTP wire.
        with monkeypatch.context() as legacy:
            legacy.setattr(mobile_projection, "is_internal_transcript_notice", lambda _: False)
            return real_read(root, session_id, frame)

    pool = remote.RemoteViews()
    monkeypatch.setattr(relay.PeerLink, "request", observe)
    monkeypatch.setattr(remote, "owner_read", old_owner)
    monkeypatch.setattr(remote, "RemoteViews", lambda: pool)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(viewer.root))
    app = build_app(MobileDaemon(port=0, password="test-only", dial_registrants=False))
    path = f"/api/sessions/{sid}/events"
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": query,
        "headers": [(b"cookie", f"{COOKIE_NAME}={sign_cookie('test-only')}".encode())],
        "server": ("localhost", 80),
        "client": ("synthetic", 1),
    }
    frames = []
    updates = []
    welcome = {**seed, "version": 1, "conversation_name": "Live older owner"}
    live_payload = {**welcome, "transcript": shifted} if case == "live-revoked" else welcome
    served = None

    async def receive() -> ASGIMessage:
        await asyncio.Future()
        return {"type": "http.disconnect"}

    async def send(frame):
        nonlocal live_payload
        data = frame.get("body", b"")
        if data == b": keepalive\n\n":
            assert idle
            view = next(iter(pool.views.values()))
            assert view.queues and all(queue.empty() for queue in view.queues)
            raise asyncio.CancelledError
        if not data.startswith(b"event:"):
            frames.append(frame)
            return
        if not live:
            frames.append(frame)
            if not idle:
                raise asyncio.CancelledError
            return
        assert served is not None
        updates.append(data)
        view = next(iter(pool.views.values()))
        assert view.client.connected
        kind, payload = data.strip().split(b"\ndata: ", 1)
        painted = json.loads(payload)
        if len(updates) == 1:
            frames.append(frame)
            assert painted["conversation_name"] == "Live older owner" and painted["pid"] > 0
            assert [r["id"] for r in painted["transcript"]] == ["opener", "answer"]
            assert owner_reads == [("projection", None), ("history", edge)]

            async def send_joined(joined):
                if joined.get("body", b"").startswith(b"event:"):
                    assert joined["body"] == data  # This subscriber joined the existing live view.
                    raise asyncio.CancelledError
                assert joined["status"] == 200

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(app(scope, receive, send_joined), timeout=5)
            assert len(view.queues) == view.readers == 1 and view.client.connected
            assert owner_reads[-1] == ("projection", None)
            # Same raw window, new live status. No history read or transcript delta.
            live_payload = {**welcome, "version": 2, "streaming": True}
        elif len(updates) == 2:
            assert painted.get("meta", painted)["streaming"] is True
            assert kind == (b"event: projection_delta" if query else b"event: projection")
            assert "transcript_ops" not in painted
            assert owner_reads == [("projection", None), ("history", edge), ("projection", None)]
            # A shorter cap changes the raw edge without rewriting the journal.
            live_payload = {**live_payload, "version": 3, "transcript": shifted}
        elif len(updates) == 3:
            assert owner_reads[-1] == ("history", "warning-02")
            assert view.frame is not None
            assert [r["id"] for r in view.frame["transcript"]] == ["opener", "answer"]
            assert view.frame["transcript_has_older"] is False
            # A cursor-bearing repaint supersedes the recovered transcript.
            live_payload = {
                **live_payload,
                "version": 4,
                "transcript": [
                    seed["transcript"][0],
                    TranscriptEntry(
                        id="new-answer", kind="assistant", text="Live output"
                    ).to_json(),
                ],
            }
        else:
            assert kind == b"event: projection"
            assert [r["id"] for r in painted["transcript"]] == ["opener", "new-answer"]
            assert painted["transcript_has_older"] and painted["transcript_head_pinned"]
            raise asyncio.CancelledError
        await asyncio.to_thread(served.on_session_loop, served.runtime._push())

    async with AsyncExitStack() as stack:
        if live:
            # Real registry, socket welcome and subsequent paints. Emulate an
            # older build only at this synthetic owner's encode boundary.
            with monkeypatch.context() as runtime_env:
                runtime_env.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(owner.root))
                served = await asyncio.to_thread(
                    _start_real_session, owner.root, sid, str(owner.root)
                )
            stack.push_async_callback(asyncio.to_thread, served.stop)
            monkeypatch.setattr(
                served.runtime,
                "_projection_payload",
                lambda: {"op": "projection", "data": live_payload},
            )
        elif idle:
            monkeypatch.setattr(mobile_daemon, "SSE_KEEPALIVE_S", 0.05)
        http = await stack.enter_async_context(
            AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost")
        )
        assert (await http.get(path)).status_code == 401 and not owner_reads
        try:
            await asyncio.wait_for(app(scope, receive, send), timeout=10)
        except asyncio.CancelledError:
            pass
        body = b"".join(frame.get("body", b"") for frame in frames)
        wire = body + b"".join(updates)
        assert warning_type.encode() not in wire and b"Owner-only MCP warning" not in wire
        if case in ("revoked", "live-revoked", "echo"):
            status, code = (
                (503, "remote_unreachable") if case == "echo" else (403, "remote_forbidden")
            )
            assert frames[0]["status"] == status and json.loads(body)["code"] == code, (
                body,
                refusals,
            )
            assert owner_reads == [("projection", None)] + (
                [("history", edge)] if case != "revoked" else []
            ), (dialed, refusals)
            history_ops = [purpose for op, purpose in dialed if op == "net_session_history"]
            assert history_ops == ["projection", "history"] + (["history"] if live else [])
            if live:
                assert ("net_stream", None) in dialed and not updates
        else:
            assert frames[0]["status"] == 200 and body.startswith(b"event: projection\ndata: "), (
                body,
                owner_reads,
                dialed,
                refusals,
            )
            frame = json.loads(body.removeprefix(b"event: projection\ndata: "))
            expected = {
                "answer": ["opener", "answer"],
                "live-answer": ["opener", "answer"],
                "gap": [*[f"earlier-{i}" for i in range(62, 80)], "answer", "err-owner-control"],
                "pinned-empty": ["opener"],
                "unpinned-empty": [],
                "missing": ["opener"],
            }
            ids = [row["id"] for row in frame["transcript"]]
            assert ids == expected[case]
            assert bool(frame.get("transcript_has_older")) is (case in ("gap", "missing"))
            assert bool(frame.get("transcript_head_pinned")) is (case == "missing")
            assert ("digest" in frame) is bool(query)
            if query:
                assert frame["digest"] == _frame_digest(frame, _PROJECTION_CLOCK_FIELDS)
            calls = [("projection", None), ("history", edge)]
            if idle:
                # Even an unproven cursor keeps its honest non-EOF flags and
                # doesn't restart the exact same walk on idle ticks.
                calls.append(("projection", None))
            if live:
                assert len(updates) == 4
                calls.extend([("projection", None), ("history", "warning-02")])
            assert owner_reads == calls
            if case in ("answer", "live-answer"):
                http.cookies.set(COOKIE_NAME, sign_cookie("test-only"))
                page = await http.get(f"/api/sessions/{sid}/history", params={"before": ids[-1]})
                assert page.status_code == 200
                assert [row["id"] for row in page.json()["entries"]] == ["opener"]
                assert page.json()["has_more"] is False
            if case == "gap":
                http.cookies.set(COOKIE_NAME, sign_cookie("test-only"))
                page = await http.get(f"/api/sessions/{sid}/history", params={"before": ids[0]})
                assert page.status_code == 200 and page.json()["entries"][0]["id"] == "opener"
                assert page.json()["has_more"] is False
    assert not pool.views
    if not live:
        assert (owner.root / "sessions" / sid / "transcript.jsonl").read_bytes() == retained
    assert not any(rec.session_id == sid for rec, _ in registry.scan(owner.root, reap=False))


def test_old_peer_is_explicit_unsupported(peer_pair: Any, monkeypatch: Any) -> None:
    server_a, server_b, _host, _port = peer_pair
    _dialable_devices(peer_pair, monkeypatch)
    seed(server_b)
    link = server_a._ensure_link(server_b.identity.device_id)
    assert link is not None
    monkeypatch.setattr(
        link,
        "capabilities",
        tuple(cap for cap in link.capabilities if cap != "mobile-session-read-v1"),
    )
    row = SessionRow(
        id="mobile-peer-history",
        mtime=0.0,
        name="synthetic",
        owner_device=server_b.identity.device_id,
    )
    with pytest.raises(RemoteSessionError) as caught:
        mesh_read(server_a.root, row, "history", limit=3)
    assert caught.value.code == "remote_unsupported"
    assert caught.value.status == 409


@pytest.mark.asyncio
async def test_live_mobile_view_prompt_image_steer_uuid_and_release(
    peer_pair: Any, monkeypatch: Any
) -> None:
    import io
    import uuid

    from httpx import ASGITransport, AsyncClient
    from PIL import Image

    from local_operator.mobile.daemon import MobileDaemon, build_app
    from local_operator.mobile.remote_sessions import RemoteViews, resolve_owner
    from tests.unit.network.test_remote_viewer import _user_payload_with, _wait
    from tests.unit.network.test_session_plane import (
        _create_named_session_on_a_real_peer,
    )

    created = await asyncio.to_thread(
        _create_named_session_on_a_real_peer, peer_pair, monkeypatch, name="mobile view", prompt=""
    )
    initial_threads = set(threading.enumerate())
    pool = RemoteViews()
    view = queue = second = None
    try:
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(created.server_a.root))
        row = await asyncio.to_thread(resolve_owner, created.server_a.root, created.session_id)
        assert row is not None
        view, queue = await pool.acquire(created.server_a.root, row)
        assert view.frame is not None and view.frame["session_id"] == created.session_id
        assert view.client is not None and view.client.connected
        same, second = await pool.acquire(created.server_a.root, row)
        assert same is view
        app = build_app(MobileDaemon(port=0, password="test-only"))
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost"
        ) as client:
            await client.post("/login", data={"password": "test-only"})
            image = io.BytesIO()
            Image.new("RGB", (8, 8), color="red").save(image, format="PNG")
            command_id = str(uuid.uuid4())
            body = {
                "op": "prompt",
                "command_id": command_id,
                "text": "mobile remote image",
                "images": [
                    {"data": base64.b64encode(image.getvalue()).decode(), "mime_type": "image/png"}
                ],
            }
            response = await client.post(f"/api/sessions/{created.session_id}/command", json=body)
            assert response.status_code == 200, response.text
            assert response.json()["ok"] is True
            assert await _wait(
                lambda: _user_payload_with(created, "mobile remote image") is not None
            )
            payload = _user_payload_with(created, "mobile remote image")
            assert payload is not None
            retained = next(block for block in payload["content"] if "data" in block)
            assert Image.open(io.BytesIO(base64.b64decode(retained["data"]))).size == (8, 8)
            # The owner journals the command UUID, not one minted by either relay.
            assert any(
                entry["payload"].get("producer_command_id") == command_id
                for entry in created.owner.transcript_entries()
            )
            again = await client.post(f"/api/sessions/{created.session_id}/command", json=body)
            assert again.status_code == 200 and again.json()["duplicate"] is True, again.text
            await asyncio.to_thread(created.owner.wait_for_turn)
            user_entry = next(
                entry
                for entry in created.owner.transcript_entries()
                if entry["payload"].get("producer_command_id") == command_id
            )
            fetched = await client.get(
                f"/api/sessions/{created.session_id}/image",
                params={"entry": user_entry["id"], "i": "0"},
            )
            assert fetched.status_code == 200, fetched.text
            assert Image.open(io.BytesIO(fetched.content)).size == (8, 8)
            ranged = await client.get(
                f"/api/sessions/{created.session_id}/image",
                params={"entry": user_entry["id"]},
                headers={"Range": "bytes=-7"},
            )
            assert ranged.status_code == 206 and ranged.content == fetched.content[-7:]
            steer_id = str(uuid.uuid4())
            steered = await client.post(
                f"/api/sessions/{created.session_id}/command",
                json={
                    "op": "steer",
                    "command_id": steer_id,
                    "text": "mobile remote steering",
                    "images": body["images"],
                },
            )
            assert steered.status_code == 200, steered.text
            consumed = await client.post(
                f"/api/sessions/{created.session_id}/command",
                json={
                    "op": "prompt",
                    "command_id": str(uuid.uuid4()),
                    "text": "consume remote steer",
                    "images": [],
                },
            )
            assert consumed.status_code == 200, consumed.text
            assert await _wait(
                lambda: _user_payload_with(created, "mobile remote steering") is not None
            )
            steer_payload = _user_payload_with(created, "mobile remote steering")
            assert steer_payload is not None and any(
                "data" in block or "attachment" in block for block in steer_payload["content"]
            )
            assert await _wait(
                lambda: any(
                    "mobile remote image" in str(row)
                    for row in (view.frame or {}).get("transcript", [])
                )
            )
            history = await client.get(f"/api/sessions/{created.session_id}/history")
            assert history.status_code == 200, history.text
            assert any("mobile remote image" in row["text"] for row in history.json()["entries"])
        pool.release(view, queue)
        queue = None
        assert view.client is not None and view.client.connected
        pool.release(view, second)
        second = None
        assert view.client is None and not pool.views
        assert not (created.server_a.root / "sessions" / created.session_id).exists()
    finally:
        if view is not None:
            if queue is not None:
                pool.release(view, queue)
            if second is not None:
                pool.release(view, second)
        await asyncio.to_thread(created.stop)
        assert await _wait(
            lambda: not [
                thread
                for thread in threading.enumerate()
                if thread not in initial_threads and thread.name.startswith("mesh-stream-")
            ]
        )
        from local_operator.analytics import get_recorder

        await asyncio.to_thread(get_recorder().close)


def test_http_journal_history_requires_owner_proof(peer_pair: Any, monkeypatch: Any) -> None:
    from starlette.testclient import TestClient

    from local_operator.mobile import remote_sessions
    from local_operator.mobile.daemon import MobileDaemon, build_app
    from local_operator.network.types import MeshRefusal

    owner, viewer, _host, _port = peer_pair
    record = _dialable_devices(peer_pair, monkeypatch)
    entry_id, _ = seed(owner)
    session_id = "mobile-peer-history"
    transcript = Transcript(owner.root / "sessions" / session_id)
    try:
        marker = asyncio.run(transcript.append_compaction("summary", entry_id.split(":")[0], 500))
    finally:
        transcript.close()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(viewer.root))
    owner_row = remote_sessions.resolve_owner(viewer.root, session_id)
    assert owner_row is not None and owner_row.owner_device == owner.identity.device_id
    path = f"/api/sessions/{session_id}/history"
    params = {"journal": "1", "limit": "1"}
    with TestClient(
        build_app(MobileDaemon(port=0, password="test-only", dial_registrants=False)),
        follow_redirects=False,
    ) as client:
        assert client.get(path, params=params).status_code == 401
        assert client.post("/login", data={"password": "test-only"}).status_code == 303
        page = client.get(path, params=params)
        assert page.status_code == 200, page.text
        body = page.json()
        assert body["session_id"] == session_id and body["journal_v1"] is True
        assert [row["id"] for row in body["entries"]] == [marker.id]
        assert body["has_more"] is True
        older = client.get(path, params={**params, "before": marker.id}).json()
        assert older["journal_v1"] is True and older["has_more"] is False
        assert [row["id"] for row in older["entries"]] == [entry_id]
        reset = client.get(path, params={**params, "before": "not-a-row"})
        assert reset.status_code == 409 and reset.json()["reset"] is True

        owner_read = remote_sessions.owner_read
        for old_behavior in ("refuse", "render"):
            with monkeypatch.context() as old:

                def older_owner(root: Any, sid: str, frame: dict[str, Any]) -> dict[str, Any]:
                    if frame["mobile_session_read"] == JOURNAL_HISTORY:
                        if old_behavior == "refuse":
                            raise MeshRefusal("protocol_error", "invalid mobile_session_read")
                        frame = {**frame, "mobile_session_read": "history"}
                    return owner_read(root, sid, frame)

                old.setattr(remote_sessions, "owner_read", older_owner)
                unsupported = client.get(path, params=params)
                assert unsupported.status_code == 409, unsupported.text
                assert unsupported.json()["code"] == "remote_unsupported"
                assert {"entries", "journal_v1"}.isdisjoint(unsupported.json())
                legacy = client.get(path, params={"limit": 1})
                assert legacy.status_code == 200 and "journal_v1" not in legacy.json()

        # The owner rechecks the live grant on the actual encrypted socket.
        with store.mutate(record.network_id, owner.root) as current:
            relay.set_member_capabilities(
                current, device_id=viewer.identity.device_id, revoke=("view",)
            )
            store.save(current, owner.root)
        denied = client.get(path, params=params)
        assert denied.status_code == 403, denied.text
        assert denied.json()["code"] == "remote_forbidden"
        assert {"entries", "journal_v1"}.isdisjoint(denied.json())
    assert not (viewer.root / "sessions" / session_id).exists()
    assert not list((owner.root / "running").glob("*"))


def test_mesh_journal_budget_never_cuts_inside_a_certified_disclosure(tmp_path, monkeypatch):
    from local_operator.harness.peer_cycle_display import persist_record
    from local_operator.mobile import durable
    from local_operator.mobile.remote_sessions import owner_read
    from tests.unit.session.test_peer_cycle_display_archive import (
        _warm_index,
        make_cycle,
    )

    directory = tmp_path / "sessions" / "sess"
    directory.mkdir(parents=True)
    _, history, record = make_cycle(wrapped_send=True)

    async def seed_cycle():
        transcript = Transcript(directory)
        try:
            await transcript.append_message(Message.user("older", id="before-cycle"))
            await transcript.append_messages(history[:-1])
            assert await persist_record(transcript, record)
            await transcript.append_message(history[-1])
            await transcript.append_message(Message.assistant("newest", id="after-cycle"))
            await _warm_index(directory)
        finally:
            transcript.close()

    asyncio.run(seed_cycle())
    # Force the display record's source and its carrier into distinct reads.
    monkeypatch.setattr(durable, "_ARCHIVE_READ_LIMIT", 3)

    def page(limit: int, before_id: str | None = None):
        return owner_read(
            tmp_path,
            "sess",
            {
                "req": "proof",
                "mobile_session_read": JOURNAL_HISTORY,
                "limit": limit,
                "before_id": before_id,
            },
        )

    full = page(20)
    assert full["journal_v1"] is True
    source, newest = full["entries"][1], full["entries"][-1]
    members = source["details"]["peer_cycle"]["member_ids"]
    assert len(members) == 4 and any(mid.startswith("tc-") for mid in members)
    assert [row["id"] for row in page(2)["entries"]] == [*members, "after-cycle"]
    assert [row["id"] for row in page(2, members[0])["entries"]] == ["before-cycle"]
    group = page(2, "after-cycle")
    assert [row["id"] for row in group["entries"]] == members

    # The existing record sizer allows the newest row and a suffix of the
    # disclosure, but it cannot carry the entire certified group. Only the
    # newer backed row can be served; the next cut is explicitly unavailable.
    cap = relay.session_history_reply_bytes(
        "proof", {**full, "entries": [full["entries"][-2], newest], "has_more": True}
    )
    assert cap < relay.session_history_reply_bytes("proof", group)
    monkeypatch.setattr(relay, "SESSION_HISTORY_REPLY_BUDGET_BYTES", cap)
    fitted = page(20)
    assert fitted["journal_v1"] is True and fitted["has_more"] is True
    assert [row["id"] for row in fitted["entries"]] == ["after-cycle"]
    refused = page(2, "after-cycle")
    assert refused["unavailable"] == "journal_group_too_large"
    assert refused["entries"] == [] and "journal_v1" not in refused


def test_http_stopped_remote_range_matrix(peer_pair: Any, monkeypatch: Any) -> None:
    from starlette.testclient import TestClient

    from local_operator.mobile.daemon import MobileDaemon, build_app
    from local_operator.mobile.remote_sessions import resolve_owner

    server_a, server_b, _host, _port = peer_pair
    _dialable_devices(peer_pair, monkeypatch)
    entry_id, raw = seed(server_b)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_a.root))
    row = resolve_owner(server_a.root, "mobile-peer-history")
    assert row is not None and row.owner_device == server_b.identity.device_id
    client = TestClient(build_app(MobileDaemon(port=0, password="test-only")))
    client.post("/login", data={"password": "test-only"})
    route = "/api/sessions/mobile-peer-history/attachment"
    params = {"entry": entry_id, "kind": "video", "i": "0"}
    full = client.get(route, params=params)
    assert full.status_code == 200 and full.content == raw
    assert full.headers["content-length"] == str(len(raw))
    for header, expected, content_range in [
        ("bytes=2-9", raw[2:10], f"bytes 2-9/{len(raw)}"),
        ("bytes=-7", raw[-7:], f"bytes {len(raw)-7}-{len(raw)-1}/{len(raw)}"),
        ("bytes=500000-", raw[500000:], f"bytes 500000-{len(raw)-1}/{len(raw)}"),
    ]:
        response = client.get(route, params=params, headers={"Range": header})
        assert response.status_code == 206 and response.content == expected
        assert response.headers["content-range"] == content_range
    unsatisfiable = client.get(route, params=params, headers={"Range": f"bytes={len(raw)}-"})
    assert unsatisfiable.status_code == 416
    assert unsatisfiable.headers["content-range"] == f"bytes */{len(raw)}"
    malformed = client.get(route, params=params, headers={"Range": "bytes=1-2,5-6"})
    assert malformed.status_code == 200 and malformed.content == raw
    assert client.get(route, params={**params, "entry": "not-in-this-session"}).status_code == 404
    from local_operator.harness.types import DocumentContent

    document_bytes = b"%PDF-retained-owner-document\n" * 100
    document = Message(
        role="user",
        content=[
            DocumentContent(
                data=base64.b64encode(document_bytes).decode(),
                filename="owner.pdf",
                mime_type="application/pdf",
            )
        ],
    )
    # The fixture has both devices in one process; a writer runs under its own
    # owner's environment, just as the production owner process does.
    with monkeypatch.context() as owner_env:
        owner_env.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_b.root))
        asyncio.run(
            Transcript(server_b.root / "sessions" / "mobile-peer-history").append_message(document)
        )
    file_response = client.get(route, params={"entry": document.id, "kind": "file"})
    assert file_response.status_code == 200 and file_response.content == document_bytes
    assert file_response.headers["content-disposition"] == "attachment"
    page = client.get("/api/sessions/mobile-peer-history/history").json()
    assert any(
        row.get("files", [{}])[0].get("filename") == "owner.pdf"
        for row in page["entries"]
        if row.get("files")
    )
    assert not (server_a.root / "sessions" / "mobile-peer-history").exists()
    assert not list((server_b.root / "running").glob("*"))


def test_view_only_media_and_no_view_refusal(peer_pair: Any, monkeypatch: Any) -> None:
    from tests.unit.network.test_relay_e2e import _pair_settled

    server_a, server_b, _host, _port = peer_pair
    server_b.bind()
    server_b.bind_control()
    server_b.start()
    record, _host, _port = _pair_settled(
        peer_pair,
        monkeypatch,
        role="read",
        settings=relay.NetworkSettings(port=server_b.settings.port, listen_address="127.0.0.1"),
    )
    entry_id, raw = seed(server_a)
    row = SessionRow(
        id="mobile-peer-history",
        mtime=0.0,
        name="synthetic",
        owner_device=server_a.identity.device_id,
    )
    metadata, data = media_chunk(
        server_b.root, row, entry_id=entry_id, kind="video", index=0, offset=0, length=7
    )
    assert data == raw[:7] and metadata["total"] == len(raw)
    # Revoke through the real receiver-local grant API. Existing open links
    # reread membership on every frame, including the new media purpose.
    with store.mutate(record.network_id, server_a.root) as current:
        relay.set_member_capabilities(
            current, device_id=server_b.identity.device_id, revoke=("view",)
        )
        store.save(current, server_a.root)
    with pytest.raises(RemoteSessionError) as caught:
        media_chunk(
            server_b.root, row, entry_id=entry_id, kind="video", index=0, offset=0, length=7
        )
    assert caught.value.code == "remote_forbidden" and caught.value.status == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["http.response.start", "http.response.body"])
async def test_http_sse_cancellation_closes_owner_stream(
    peer_pair: Any, monkeypatch: Any, boundary: str
) -> None:
    from local_operator.analytics import get_recorder
    from local_operator.mobile.daemon import MobileDaemon, build_app
    from tests.unit.network.test_remote_viewer import _wait
    from tests.unit.network.test_session_plane import (
        _create_named_session_on_a_real_peer,
    )

    created = await asyncio.to_thread(
        _create_named_session_on_a_real_peer,
        peer_pair,
        monkeypatch,
        name="mobile stream",
        prompt="",
    )
    try:
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(created.server_a.root))
        from local_operator.mobile.auth import COOKIE_NAME, sign_cookie

        app = build_app(MobileDaemon(port=0, password="test-only"))
        frames: list[dict[str, Any]] = []
        path = f"/api/sessions/{created.session_id}/events"
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": [(b"cookie", f"{COOKIE_NAME}={sign_cookie('test-only')}".encode())],
            "server": ("localhost", 80),
            "client": ("test", 1),
        }

        async def receive() -> dict[str, Any]:
            await asyncio.Future()
            raise AssertionError("unreachable")

        async def send(frame: MutableMapping[str, Any]) -> None:
            frames.append(dict(frame))
            if frame["type"] == boundary:
                raise asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            await app(scope, receive, send)
        assert frames[0]["status"] == 200
        if boundary == "http.response.body":
            assert b"event: projection" in frames[-1]["body"]
            assert created.session_id.encode() in frames[-1]["body"]
        assert await _wait(lambda: not created.server_a._streams and not created.server_b._streams)
    finally:
        await asyncio.to_thread(created.stop)
        await asyncio.to_thread(get_recorder().close)


@pytest.mark.asyncio
async def test_new_http_subscriber_rechecks_revoked_shared_view(
    peer_pair: Any, monkeypatch: Any
) -> None:
    import uuid

    from httpx import ASGITransport, AsyncClient

    from local_operator.analytics import get_recorder
    from local_operator.mobile.auth import COOKIE_NAME, sign_cookie
    from local_operator.mobile.daemon import MobileDaemon, build_app
    from local_operator.mobile.remote_sessions import RemoteViews
    from tests.unit.network.test_relay_e2e import _pair_settled
    from tests.unit.network.test_remote_viewer import _wait
    from tests.unit.network.test_session_plane import (
        _serve_real_sessions,
        _start_real_session,
    )

    server_a, server_b, _host, _port = peer_pair
    server_b.bind()
    server_b.bind_control()
    server_b.start()
    record, _host, _port = _pair_settled(
        peer_pair,
        monkeypatch,
        role="read",
        settings=relay.NetworkSettings(port=server_b.settings.port, listen_address="127.0.0.1"),
    )
    await asyncio.to_thread(seed, server_a)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_a.root))
    served = _serve_real_sessions(monkeypatch, server_a.root)
    owner = await asyncio.to_thread(
        _start_real_session, server_a.root, "mobile-peer-history", str(server_a.root)
    )
    served["mobile-peer-history"] = owner
    pool = RemoteViews()
    monkeypatch.setattr("local_operator.mobile.remote_sessions.RemoteViews", lambda: pool)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_b.root))
    app = build_app(MobileDaemon(port=0, password="test-only"))
    path = "/api/sessions/mobile-peer-history/events"
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(b"cookie", f"{COOKIE_NAME}={sign_cookie('test-only')}".encode())],
        "server": ("localhost", 80),
        "client": ("synthetic", 1),
    }
    seeded = asyncio.Event()
    held = asyncio.Event()
    frames: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        await asyncio.Future()
        raise AssertionError("unreachable")

    async def send(frame: MutableMapping[str, Any]) -> None:
        frames.append(dict(frame))
        if frame["type"] == "http.response.body" and b"event: projection" in frame["body"]:
            seeded.set()
            await held.wait()

    subscriber = asyncio.create_task(app(scope, receive, send))
    view = None
    upstream: Any = None
    try:
        await asyncio.wait_for(seeded.wait(), 15)
        assert frames[0]["status"] == 200
        view = next(iter(pool.views.values()))
        upstream = view.client
        assert upstream is not None and upstream.connected and view.readers == 1
        # This is the receiver's actual local grant mutation, not a simulated
        # denied read. Keep A's HTTP subscription alive to expose cached reuse.
        with store.mutate(record.network_id, server_a.root) as current:
            relay.set_member_capabilities(
                current, device_id=server_b.identity.device_id, revoke=("view",)
            )
            store.save(current, server_a.root)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost"
        ) as client:
            assert (await client.get(path)).status_code == 401
            await client.post("/login", data={"password": "test-only"})
            history = await client.get("/api/sessions/mobile-peer-history/history")
            prompt = await client.post(
                "/api/sessions/mobile-peer-history/command",
                json={"op": "prompt", "command_id": str(uuid.uuid4()), "text": "denied"},
            )
            assert history.status_code == prompt.status_code == 403
            assert history.json()["code"] == prompt.json()["code"] == "remote_forbidden"
            # Stop at HTTP headers on the buggy path so a wrongly admitted SSE
            # cannot hang the regression waiting for its never-ending response.
            second: list[dict[str, Any]] = []

            async def second_send(frame: MutableMapping[str, Any]) -> None:
                second.append(dict(frame))
                if frame["type"] == "http.response.start" and frame["status"] == 200:
                    raise asyncio.CancelledError

            try:
                await app(scope, receive, second_send)
            except asyncio.CancelledError:
                pass
            assert second[0]["status"] == 403, second
            body = b"".join(frame.get("body", b"") for frame in second)
            assert b"remote_forbidden" in body and b"event: projection" not in body
        assert view.readers == 1 and len(view.queues) == 1
        assert view.client is upstream and upstream.connected
    finally:
        subscriber.cancel()
        await asyncio.gather(subscriber, return_exceptions=True)
        assert not pool.views
        if view is not None:
            assert view.readers == 0 and not view.queues and view.client is None
        # Capability-only revocation has a pre-existing owner-stream close gap;
        # the new HTTP reference must still unwind without retaining a client.
        await asyncio.to_thread(owner.stop)
        await asyncio.to_thread(get_recorder().close)
        assert await _wait(lambda: upstream is None or not upstream.connected)


@pytest.mark.asyncio
async def test_view_grant_does_not_admit_mobile_prompt(peer_pair: Any, monkeypatch: Any) -> None:
    import uuid

    from httpx import ASGITransport, AsyncClient

    from local_operator.analytics import get_recorder
    from local_operator.mobile.daemon import MobileDaemon, build_app
    from local_operator.mobile.remote_sessions import RemoteViews, resolve_owner
    from tests.unit.network.test_relay_e2e import _pair_settled
    from tests.unit.network.test_remote_viewer import _wait
    from tests.unit.network.test_session_plane import (
        _serve_real_sessions,
        _start_real_session,
    )

    server_a, server_b, _host, _port = peer_pair
    server_b.bind()
    server_b.bind_control()
    server_b.start()
    _pair_settled(
        peer_pair,
        monkeypatch,
        role="read",
        settings=relay.NetworkSettings(port=server_b.settings.port, listen_address="127.0.0.1"),
    )
    await asyncio.to_thread(seed, server_a)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_a.root))
    served = _serve_real_sessions(monkeypatch, server_a.root)
    owner = await asyncio.to_thread(
        _start_real_session, server_a.root, "mobile-peer-history", str(server_a.root)
    )
    served["mobile-peer-history"] = owner
    initial_threads = set(threading.enumerate())
    pool = RemoteViews()
    view = queue = None
    try:
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_b.root))
        row = await asyncio.to_thread(resolve_owner, server_b.root, "mobile-peer-history")
        assert row is not None
        view, queue = await pool.acquire(server_b.root, row)
        assert view.client is not None and view.client.connected
        app = build_app(MobileDaemon(port=0, password="test-only"))
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost"
        ) as client:
            await client.post("/login", data={"password": "test-only"})
            response = await client.post(
                "/api/sessions/mobile-peer-history/command",
                json={
                    "op": "prompt",
                    "command_id": str(uuid.uuid4()),
                    "text": "must not be admitted",
                    "images": [],
                },
            )
            assert response.status_code == 403, response.text
            assert response.json()["code"] == "remote_forbidden"
            assert view.client.connected
            assert not any(
                "must not be admitted" in str(entry) for entry in owner.transcript_entries()
            )
    finally:
        if view is not None and queue is not None:
            pool.release(view, queue)
        await asyncio.to_thread(owner.stop)
        assert await _wait(
            lambda: not [
                thread
                for thread in threading.enumerate()
                if thread not in initial_threads and thread.name.startswith("mesh-stream-")
            ]
        )
        await asyncio.to_thread(get_recorder().close)


@pytest.mark.asyncio
async def test_async_courier_cancellation_closes_its_socket() -> None:
    from local_operator.network import relay
    from tests.unit.network.conftest import NET_WAIT_BUDGET_S

    arrived = asyncio.Event()
    closed = asyncio.Event()
    tasks: set[asyncio.Task[Any]] = set()

    async def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        tasks.add(task)
        try:
            await reader.readline()  # synthetic local auth, never real secrets
            await reader.readline()
            arrived.set()
            assert await reader.read() == b""
        finally:
            writer.close()
            await writer.wait_closed()
            closed.set()
            tasks.remove(task)

    server = await asyncio.start_server(accept, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    pending = asyncio.create_task(
        relay.async_control_request(
            PeerRecord(pid=0, control_port=port, control_key="synthetic-test-key"),
            "peer_session_history",
            timeout=NET_WAIT_BUDGET_S,
        )
    )
    try:
        await asyncio.wait_for(arrived.wait(), NET_WAIT_BUDGET_S)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await asyncio.wait_for(closed.wait(), NET_WAIT_BUDGET_S)
        assert not tasks
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        server.close()
        await server.wait_closed()
        for task in list(tasks):
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
