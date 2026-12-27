"""Binary photos on the authenticated local mobile command path."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import random
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlencode

import httpx
import pytest
from PIL import Image
from starlette.testclient import TestClient

from local_operator.mobile.daemon import MobileDaemon, SessionEntry, build_app
from local_operator.mobile.types import SessionRecord, validate_control_frame
from local_operator.session.attachments import AttachmentRef, AttachmentStore
from local_operator.session.inline_ui_text import INLINE_UI_V1
from local_operator.session.runtime.server import image_blocks
from local_operator.session.runtime.types import (
    BUSY_DELIVERY_UNSUPPORTED,
    IMAGE_REFS_CAPABILITY,
)
from local_operator.tunnels.gateway import MAX_BODY_BYTES
from tests.discovery_record import record_settled

if TYPE_CHECKING:
    from local_operator.harness.types import ChatRequest, StreamEvent
    from local_operator.session.runtime.server import RuntimeServer, SessionHandle
    from local_operator.session.session import Session
    from local_operator.tui.app import OperatorApp

SESSION = "photo-test"
COMMAND = "12345678-1234-4678-9234-567812345678"
PASSWORD = "test-password"


def _chunk(
    client: TestClient | httpx.AsyncClient,
    raw: bytes,
    *,
    index: int = 0,
    offset: int = 0,
    session: str = SESSION,
    command: str = COMMAND,
    **overrides: Any,
) -> Any:
    return client.post(
        f"/api/sessions/{session}/image-chunk",
        params={
            "command_id": command,
            "index": index,
            "offset": offset,
            "total": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            **overrides,
        },
        headers={"Content-Type": "application/octet-stream"},
        content=raw[offset : offset + MAX_BODY_BYTES],
    )


def _photo(width: int = 8, height: int = 8, seed: int = 5) -> bytes:
    out = io.BytesIO()
    image = Image.frombytes(
        "RGB", (width, height), random.Random(seed).randbytes(width * height * 3)
    )
    image.save(out, "JPEG", quality=97)
    return out.getvalue()


def _live(daemon: MobileDaemon, tmp_path: Path, *, busy: bool = False) -> list[dict[str, Any]]:
    record = SessionRecord(
        4242,
        "daemon",
        SESSION,
        "Photos",
        str(tmp_path),
        "test",
        0,
        "synthetic",
        capabilities=[IMAGE_REFS_CAPABILITY, INLINE_UI_V1],
    )
    entry = SessionEntry(record)
    daemon.table.entries[record.pid] = entry
    frames: list[dict[str, Any]] = []
    admitted: set[str] = set()

    class Writer:
        def write(self, payload: bytes) -> None:
            frame = json.loads(payload)
            validate_control_frame(frame)
            frames.append(frame)
            future = daemon._pending_reqs[record.pid, frame["req"]]
            if frame["command_id"] in admitted:
                detail = "already admitted"
            elif busy and frame["op"] == "prompt":
                from local_operator.session.errors import TURN_IN_FLIGHT

                assert frame["wait_for_turn"] is False
                future.set_result({"op": "error", "message": TURN_IN_FLIGHT, "req": frame["req"]})
                return
            else:
                detail = "accepted"
                admitted.add(frame["command_id"])
            future.set_result({"op": "ack", "detail": detail, "req": frame["req"]})

        async def drain(self) -> None:
            pass

    entry.writer = Writer()  # type: ignore[assignment]
    return frames


def _send(
    client: TestClient | httpx.AsyncClient,
    raw: list[bytes],
    *,
    session: str = SESSION,
    **extra: Any,
) -> Any:
    return client.post(
        f"/api/sessions/{session}/image-command",
        json={
            "op": "prompt",
            "text": "",
            "inline_ui": True,
            "command_id": COMMAND,
            "image_uploads": [hashlib.sha256(photo).hexdigest() for photo in raw],
            **extra,
        },
    )


def test_binary_photo_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    daemon = MobileDaemon(port=0, password=PASSWORD)
    frames = _live(daemon, tmp_path)

    async def spawn(cwd: str, *, resume: str, **kwargs: Any) -> int:
        daemon.table.entries[4242].record.session_id = resume
        return 4242

    monkeypatch.setattr(daemon, "spawn_session", spawn)
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": PASSWORD})
        started = client.post("/api/sessions/start", json={"cwd": str(tmp_path)})
        assert started.status_code == 200, started.text
        sid = started.json()["session_id"]
        raw = _photo()
        response = _chunk(client, raw, session=sid)
        assert response.status_code == 200, response.text
        assert response.json() == {"ok": True}
        ack = _send(client, [raw], session=sid, operator_cap="forged")
        assert ack.status_code == 200, ack.text
        assert ack.json() == {"ok": True, "detail": "accepted", "delivered_as": "prompt"}
        (frame,) = frames
        assert frame["text"] == "" and frame["inline_ui"] is True
        assert frame["session_id"] == sid
        assert "operator_cap" not in frame and "image_uploads" not in frame
        (block,) = image_blocks(frame["images"])
        assert block.digest and AttachmentStore().get_bytes(block.digest) == (raw, "image/jpeg")


def test_advertised_only_behind_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Lazy imports (notably session.attention) retain the function across tests.
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with TestClient(build_app(MobileDaemon(port=0, password=PASSWORD))) as client:
        assert _chunk(client, b"not an image").status_code == 401
        assert client.post(f"/api/sessions/{SESSION}/image-command", json={}).status_code == 401
        client.post("/login", data={"password": PASSWORD})
        assert client.get("/api/sessions").json()["capabilities"]["image_uploads"] == {
            "version": 1,
            "available": True,
            "chunk_bytes": MAX_BODY_BYTES,
        }


@pytest.mark.asyncio
async def test_verified_tunnel_chunks_span_cookie_rotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real edge proof, 10 MiB gateway, relay and control frame; no push headers."""
    from local_operator.mobile.auth import IMAGE_SCOPE_HEADER, sign_cookie
    from local_operator.tunnels import gateway
    from tests.unit.test_tunnels import HOST, make_connection, make_signing_key, proof

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password=PASSWORD)
    frames = _live(daemon, tmp_path)
    raw = _photo(3024, 4032)
    assert len(raw) > MAX_BODY_BYTES
    sha = hashlib.sha256(raw).hexdigest()
    signing = make_signing_key()
    tick = int(time.time())
    monkeypatch.setattr(gateway, "sign_cookie", lambda pw: sign_cookie(pw, now=tick))
    transport = httpx.ASGITransport(app=build_app(daemon))
    async with httpx.AsyncClient(transport=transport) as relay:

        async def post(
            path: str,
            data: bytes,
            *,
            version: int = 2,
            owner: str = "owner-1",
            body_type: str = "application/octet-stream",
            bad_proof: bool = False,
        ) -> httpx.Response:
            connection = make_connection(signing)
            connection["tunnel"]["version"] = connection["origin_auth"]["version"] = version
            connection["origin_auth"]["owner_account_id"] = owner
            app = gateway.Gateway(connection, relay, mobile_password=PASSWORD).app()
            edge = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=edge, base_url=f"https://{HOST}") as phone:
                assertion = proof(
                    signing,
                    method="POST",
                    target=path,
                    body=data,
                    version=version,
                    sub="wrong" if bad_proof else owner,
                )
                return await phone.post(
                    path,
                    content=data,
                    headers={
                        "content-type": body_type,
                        "origin": f"https://{HOST}",
                        gateway.PROOF_HEADER: assertion,
                        IMAGE_SCOPE_HEADER: "forged",
                    },
                )

        base = f"/api/sessions/{SESSION}"
        for offset in range(0, len(raw), MAX_BODY_BYTES):
            params = urlencode(
                dict(command_id=COMMAND, index=0, offset=offset, total=len(raw), sha256=sha)
            )
            route = f"{base}/image-chunk?{params}"
            data = raw[offset : offset + MAX_BODY_BYTES]
            if not offset:
                assert (await post(route, raw)).status_code == 413
                assert (await post(route, data, bad_proof=True)).status_code == 401
            tick += 1
            response = await post(route, data)
            assert response.status_code == 200, response.text
        request = json.dumps(
            dict(op="prompt", text="", command_id=COMMAND, image_uploads=[sha])
        ).encode()
        tick += 1
        for owner, version in (("other", 2), ("owner-1", 3), ("owner-1", 2)):
            response = await post(
                f"{base}/image-command",
                request,
                body_type="application/json",
                owner=owner,
                version=version,
            )
            if owner != "owner-1" or version != 2:
                assert response.status_code == 422 and not frames
            else:
                assert response.status_code == 200, response.text
        assert len(frames) == 1 and image_blocks(frames[0]["images"])[0].digest


class _PhotoApp:
    """Only the Textual thread hop is simulated; use real sessions and transcripts."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.loop = asyncio.get_running_loop()
        self.requests: list[ChatRequest] = []
        self.before_callback: Callable[[], None] | None = None
        self._session = self.new_session(SESSION)

    def new_session(self, sid: str) -> Session:
        from tests.e2e.harness import build_session, text_turn

        async def stream(request: ChatRequest, _signal: Any = None) -> AsyncIterator[StreamEvent]:
            if request.purpose == "turn":
                self.requests.append(request)
            for event in text_turn("Seen"):
                yield event

        return build_session(self.root / "sessions" / sid, stream, cwd=self.root)

    def call_from_thread(self, callback: Any) -> None:
        async def run() -> None:
            if self.before_callback is not None:
                before, self.before_callback = self.before_callback, None
                before()
            callback()

        asyncio.run_coroutine_threadsafe(run(), self.loop).result(timeout=5)


@asynccontextmanager
async def _connected_owner(
    handle: SessionHandle, kind: Literal["daemon", "tui"]
) -> AsyncIterator[tuple[httpx.AsyncClient, MobileDaemon, RuntimeServer]]:
    from local_operator.mobile.daemon import _dial
    from local_operator.session.runtime.server import RuntimeServer

    server = RuntimeServer(handle, kind=kind)
    await server.start_in_process()
    daemon = MobileDaemon(port=0, password=PASSWORD, dial_registrants=False)
    # Discovery reads a snapshot, not the publisher's mutable record.
    entry = SessionEntry(replace(server.record))
    daemon.table.entries[entry.record.pid] = entry
    dial = asyncio.create_task(_dial(daemon, entry))
    try:
        async with (
            asyncio.timeout(15),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=build_app(daemon)), base_url="http://fixture"
            ) as client,
        ):
            await entry.ready.wait()
            await client.post("/login", data={"password": PASSWORD})
            yield client, daemon, server
    finally:
        dial.cancel()
        with suppress(asyncio.CancelledError):
            await dial
        await asyncio.gather(*daemon._scan_side_tasks)
        await server.aclose()


@pytest.fixture
def photo_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    from local_operator.analytics import recorder

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    analytics = recorder.AnalyticsRecorder()
    monkeypatch.setattr(recorder, "_recorder", analytics)
    try:
        yield tmp_path
    finally:
        analytics.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["daemon", "tui"])
async def test_photo_continuations_through_current_owners(
    photo_config: Path, kind: Literal["daemon", "tui"]
) -> None:
    from local_operator.harness.types import ImageContent
    from local_operator.mobile.tui_handle import TuiSessionHandle
    from local_operator.session.runtime.serving import ServingSessionHandle

    app = _PhotoApp(photo_config)
    session = app._session
    serving = (
        ServingSessionHandle(session, app.loop, cwd=str(photo_config)) if kind == "daemon" else None
    )
    handle = serving if serving is not None else TuiSessionHandle(cast("OperatorApp", app))
    try:
        async with _connected_owner(handle, kind) as (client, _, server):
            for index, op in enumerate(("prompt", "steer")):
                command = COMMAND[:-1] + str(index)
                # A full native library selection must survive both the chunk
                # and manifest gates, then arrive in selection order exactly once.
                photos = [_photo(seed=index * 10 + i) for i in range(10)]
                mark = session.turns_settled
                for i, photo in enumerate(photos):
                    chunk = await _chunk(client, photo, index=i, command=command)
                    assert chunk.status_code == 200, chunk.text
                response = await _send(client, photos, op=op, command_id=command)
                assert response.status_code == 200, response.text
                assert IMAGE_REFS_CAPABILITY in server.record.capabilities
                assert response.json()["delivered_as"] == op
                await session.wait_turn_settled(mark)
                assert session.has_admitted_command(command)
                replay = await _send(client, photos, op=op, command_id=command)
                assert replay.json()["detail"] == "already admitted"
                conflict = await _send(client, photos, op=op, command_id=command, text="changed")
                assert conflict.status_code == 422
                assert conflict.json()["error"] == "image_command_conflict"
                assert len(app.requests) == index + 1
                assert [
                    base64.b64decode(b.data)
                    for b in app.requests[-1].messages[-1].content
                    if isinstance(b, ImageContent)
                ] == photos
    finally:
        if serving is not None:
            await serving.dispose()
        else:
            await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["prompt", "steer"])
@pytest.mark.parametrize("phase", ["publish", "admit"])
async def test_photo_cannot_follow_a_tui_rebind(
    photo_config: Path, monkeypatch: pytest.MonkeyPatch, op: str, phase: str
) -> None:
    from local_operator.mobile import tui_handle

    app = _PhotoApp(photo_config)
    original = app._session
    other = app.new_session("photo-other")
    handle = tui_handle.TuiSessionHandle(cast("OperatorApp", app))
    try:
        async with _connected_owner(handle, "tui") as (client, daemon, server):
            entry = daemon.table.entries[server.record.pid]
            put = AttachmentStore.put_bytes
            resolve = tui_handle._image_blocks_async
            reached_owner = False

            def rebind() -> None:
                app._session = other
                handle.rebind()
                assert entry.record.session_id == original.session_id

            async def rebind_and_scan() -> None:
                rebind()
                server._republish_identity()
                await record_settled(server)
                await daemon._scan_once()
                assert entry.record.session_id == other.session_id

            def put_during_rebind(
                store: AttachmentStore, raw: bytes, mime_type: str
            ) -> AttachmentRef | None:
                # The publication worker is held until the relay observes B
                # under the same PID, entry and socket as A.
                asyncio.run_coroutine_threadsafe(rebind_and_scan(), app.loop).result(timeout=5)
                return put(store, raw, mime_type)

            async def resolve_before_hop(images: Any) -> Any:
                nonlocal reached_owner
                reached_owner = True
                blocks = await resolve(images)
                if phase == "admit":
                    # The relay still sees A; swap inside the Textual hop,
                    # too late for a check on the runtime's socket loop.
                    app.before_callback = rebind
                return blocks

            if phase == "publish":
                monkeypatch.setattr(AttachmentStore, "put_bytes", put_during_rebind)
            monkeypatch.setattr(tui_handle, "_image_blocks_async", resolve_before_hop)
            raw = _photo()
            assert (await _chunk(client, raw)).status_code == 200
            response = await _send(client, [raw], op=op)
            assert app._session is other
            assert response.status_code == (409 if phase == "publish" else 422), response.text
            if phase == "admit":
                assert "session_mismatch" in response.json()["error"]
            assert "code" not in response.json()
            assert reached_owner == (phase == "admit")
            assert not handle._command_reservations.holds(COMMAND)
            assert not original.has_admitted_command(COMMAND)
            assert not other.has_admitted_command(COMMAND)
            assert not app.requests
    finally:
        await original.dispose()
        await other.dispose()


@pytest.mark.parametrize("capable", [True, False])
def test_cold_prompt_through_real_runtime_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capable: bool
) -> None:
    from local_operator.harness.types import Message
    from local_operator.session.runtime import launch
    from local_operator.session.runtime.server import RuntimeServer
    from local_operator.session.transcript import Transcript
    from tests.unit.mobile.test_attach_client import FakeHandle, _marker, _wait_record

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    directory = tmp_path / "sessions" / SESSION
    directory.mkdir(parents=True)
    asyncio.run(Transcript(directory).append_message(Message.user("earlier", id="older")))
    calls = []

    class Owner(FakeHandle):
        supports_image_refs = capable

        async def prompt(
            self, text, images=None, command_id=None, inline_ui=False, target_session_id=None
        ):
            calls.append((text, image_blocks(images), command_id, inline_ui, target_session_id))
            return "prompt sent"

    def unexpected_spawn(*args: Any, **kwargs: Any) -> None:
        pytest.fail("the cold route must find only our synthetic runtime")

    monkeypatch.setattr(launch, "_spawn_runtime", unexpected_spawn)
    runtime = RuntimeServer(Owner(SESSION), kind="tui")
    runtime.start()
    try:
        asyncio.run(_wait_record())
        _marker(tmp_path, SESSION, os.getpid())
        daemon = MobileDaemon(port=0, password=PASSWORD)
        with TestClient(build_app(daemon)) as client:
            client.post("/login", data={"password": PASSWORD})
            raw = _photo()
            assert _chunk(client, raw).status_code == 200
            response = _send(client, [raw], text="" if capable else "do not send alone")
            if not capable:
                assert response.status_code == 422
                assert response.json() == {
                    "code": "image_refs_unsupported",
                    "error": "image_refs_unsupported",
                }
                assert calls == []
                return
            assert response.status_code == 200, response.text
            ((text, blocks, command_id, inline_ui, target),) = calls
            assert text == "" and command_id == COMMAND and inline_ui and target == SESSION
            assert AttachmentStore().get_bytes(blocks[0].digest) == (raw, "image/jpeg")
    finally:
        runtime.close()


@pytest.mark.parametrize("change", ["rebind", "replace"])
def test_busy_photo_fallback_requires_the_original_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password=PASSWORD)
    frames = _live(daemon, tmp_path, busy=True)
    entry = daemon.table.entries[4242]
    assert entry.writer is not None
    write = entry.writer.write

    def busy_then_swap(payload: bytes) -> None:
        write(payload)
        if change == "rebind":
            entry.record.session_id = "another-session"
            entry.record.capabilities.clear()
        else:
            # Even a replacement claiming the same PID and session is not
            # the generation that refused the prompt.
            replacement = SessionEntry(replace(entry.record))
            replacement.writer = entry.writer
            daemon.table.entries[4242] = replacement

    monkeypatch.setattr(entry.writer, "write", busy_then_swap)
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": PASSWORD})
        raw = _photo()
        assert _chunk(client, raw).status_code == 200
        response = _send(client, [raw])
        assert response.status_code == 409 and "code" not in response.json()
        assert [frame["op"] for frame in frames] == ["prompt"]


def test_busy_large_photos_single_ingest_ordered_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator import imaging

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password=PASSWORD)
    frames = _live(daemon, tmp_path, busy=True)
    one, two = _photo(2500, 2000), _photo(2500, 2000, seed=6)
    assert len(one) > 6 * 1024**2 and len(two) > 6 * 1024**2
    photos = [one, two, one]
    ingest = imaging.bound_image_for_model
    originals: list[bytes] = []
    outputs: list[tuple[bytes, str]] = []

    def capture(raw: bytes, info: Any) -> Any:
        # Both the full raw bytes and the unmodified ingest output matter.
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        originals.append(raw)
        result = ingest(raw, info)
        outputs.append(result[:2])
        return result

    monkeypatch.setattr(imaging, "bound_image_for_model", capture)
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": PASSWORD})
        for index, photo in enumerate(photos):
            assert _chunk(client, photo, index=index).status_code == 200
        assert _send(client, [two, one, one]).status_code == 422
        assert _send(client, [one, two]).status_code == 422
        assert not frames
        ack = _send(client, photos)
        assert ack.json()["delivered_as"] == "steer"
        assert _chunk(client, two, index=1).status_code == 200
        assert _send(client, photos).json()["detail"] == "already admitted"
        assert _send(client, photos, text="different").status_code == 422
        assert originals == [one, two]
        assert [frame["op"] for frame in frames] == ["prompt", "steer", "prompt"]
        assert all(
            frame["command_id"] == COMMAND
            and frame["session_id"] == SESSION
            and frame["images"] == frames[0]["images"]
            for frame in frames
        )
        assert all(set(image) == {"digest"} for image in frames[0]["images"])
        blocks = image_blocks(frames[0]["images"])
        assert [AttachmentStore().get_bytes(block.digest or "") for block in blocks] == [
            outputs[0],
            outputs[1],
            outputs[0],
        ]


def test_malformed_and_incomplete_uploads_never_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session.attachments import MAX_ATTACHMENT_UPLOAD_BYTES

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password=PASSWORD)
    frames = _live(daemon, tmp_path)
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": PASSWORD})
        raw = _photo()
        assert _chunk(client, b"text").status_code == 422
        assert _chunk(client, raw, sha256="f" * 64).status_code == 422
        assert _chunk(client, raw, sha256="F" * 64).status_code == 422
        assert _chunk(client, raw, index=-1).status_code == 422
        excess = _chunk(client, raw, index=10)
        assert excess.status_code == 422 and excess.json()["error"] == "invalid_image_chunk"
        manifest = _send(client, [raw] * 11)
        assert manifest.status_code == 422 and manifest.json()["error"] == "invalid_image_uploads"
        assert _chunk(client, raw, offset=1).status_code == 422
        assert _chunk(client, raw, total=len(raw) + 1).status_code == 422
        assert _chunk(client, raw, total=len(raw) - 1).status_code == 413
        assert _chunk(client, raw, total=MAX_ATTACHMENT_UPLOAD_BYTES + 1).status_code == 413
        assert _chunk(client, raw, command="not-uuid").status_code == 422
        assert _chunk(client, raw, session="unknown").status_code == 409
        assert _send(client, [raw], text="never alone").status_code == 422
        large = raw + bytes(MAX_BODY_BYTES)
        assert _chunk(client, large, offset=MAX_BODY_BYTES).status_code == 422
        assert _chunk(client, large).status_code == 200
        assert _chunk(client, large).status_code == 200
        altered = b"x" + large[1:]
        assert _chunk(client, altered, sha256=hashlib.sha256(large).hexdigest()).status_code == 422
        assert _send(client, [large], text="incomplete").status_code == 422
        assert not (tmp_path / "attachments").exists()
        assert not frames


def test_no_cross_scope_or_client_supplied_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.mobile.auth import COOKIE_NAME, IMAGE_SCOPE_HEADER, sign_cookie
    from local_operator.mobile.push_devices import DEVICE_HEADER, DEVICE_KEY_HEADER

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password=PASSWORD)
    frames = _live(daemon, tmp_path)
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": PASSWORD})
        raw = _photo()
        uri = f"/api/sessions/{SESSION}/command"
        client.headers["origin"] = "https://wrong.invalid"
        assert _chunk(client, raw).status_code == _send(client, [raw]).status_code == 403
        del client.headers["origin"]
        assert _chunk(client, raw).status_code == 200
        other = "12345678-1234-4678-9234-567812345679"
        assert _send(client, [raw], command_id=other).status_code == 422
        entry = daemon.table.entries[4242]
        entry.record.session_id = "someone-else"
        assert _send(client, [raw], session="someone-else").status_code == 422
        entry.record.session_id = SESSION
        original = client.cookies[COOKIE_NAME]
        client.cookies.clear()
        client.cookies.set(COOKIE_NAME, sign_cookie(PASSWORD, now=time.time() + 10))
        assert _send(client, [raw]).status_code == 422
        client.cookies.set(COOKIE_NAME, original)
        for name in (DEVICE_HEADER, DEVICE_KEY_HEADER, IMAGE_SCOPE_HEADER):
            client.headers[name] = "wrong"
            assert _send(client, [raw]).status_code == 422
            del client.headers[name]
        fake = [{"digest": hashlib.sha256(raw).hexdigest()[:32]}]
        assert _send(client, [raw], session_id="someone-else").status_code == 422
        assert _send(client, [raw], target_session_id="someone-else").status_code == 422
        assert _send(client, [raw], images=fake).status_code == 422
        assert _send(client, [raw], files=fake).status_code == 422
        assert _send(client, [raw], op="child_input").status_code == 422
        for injection in ({"images": fake}, {"image_uploads": ["0" * 64]}):
            attempt = client.post(
                uri, json={"op": "prompt", "command_id": COMMAND, "text": "alone", **injection}
            )
            assert attempt.status_code == 422
        assert not frames
        entry.record.capabilities.remove(IMAGE_REFS_CAPABILITY)
        response = _send(client, [raw], op="steer", text="caption")
        assert response.status_code == 422
        assert response.json() == {
            "code": "image_refs_unsupported",
            "error": "image_refs_unsupported",
        }
        assert not frames and not (tmp_path / "attachments").exists()
        entry.record.capabilities.append(IMAGE_REFS_CAPABILITY)
        assert _send(client, [raw], op="steer", text="corrected caption").status_code == 200
        assert len(frames) == 1 and frames[0]["op"] == "steer"
        assert client.get("/logout", follow_redirects=False).status_code == 303
        client.cookies.set(COOKIE_NAME, original)
        assert _send(client, [raw], op="steer", text="corrected caption").status_code == 422


def test_known_legacy_owner_allows_same_id_inline_retry_only_before_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password=PASSWORD)
    frames = _live(daemon, tmp_path)
    entry = daemon.table.entries[4242]
    entry.record.capabilities.remove(IMAGE_REFS_CAPABILITY)
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": PASSWORD})
        raw = _photo()
        assert _chunk(client, raw).status_code == 200
        writer, entry.writer = entry.writer, None
        disconnected = _send(client, [raw])
        assert disconnected.status_code == 409 and "code" not in disconnected.json()
        entry.writer = writer
        refused = _send(client, [raw])
        assert refused.status_code == 422
        assert refused.json() == {
            "error": "image_refs_unsupported",
            "code": "image_refs_unsupported",
        }
        assert not frames and not (tmp_path / "attachments").exists()
        inline = [{"data_b64": base64.b64encode(raw).decode(), "mime_type": "image/jpeg"}]
        retry = client.post(
            f"/api/sessions/{SESSION}/command",
            json={"op": "prompt", "command_id": COMMAND, "text": "", "images": inline},
        )
        assert retry.status_code == 200, retry.text
        (frame,) = frames
        assert frame["command_id"] == COMMAND and frame["images"] == inline
        assert "session_id" not in frame


@pytest.mark.parametrize(
    ("rejected", "error"),
    [
        ({"submitted_at": "yesterday"}, "submitted_at must be a number"),
        ({"input_mode": "unexpected"}, "input_mode"),
        ({"delivery": "queue"}, BUSY_DELIVERY_UNSUPPORTED),
        ({"expand_skills": True}, "skills_too_large"),
    ],
)
def test_refused_photo_command_can_be_corrected_without_reupload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rejected: dict[str, Any], error: str
) -> None:
    from local_operator.skills.invoke import SkillPayloadTooLarge

    def too_large(*args: Any) -> None:
        raise SkillPayloadTooLarge(2, 1)

    monkeypatch.setattr("local_operator.mobile.daemon._expand_session_skills", too_large)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password=PASSWORD)
    frames = _live(daemon, tmp_path)
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": PASSWORD})
        raw = _photo()
        assert _chunk(client, raw).status_code == 200
        refusal = _send(client, [raw], text="$large", **rejected)
        assert refusal.status_code == 422 and error in refusal.text, refusal.text
        assert refusal.json().get("code") != "image_refs_unsupported"
        assert not frames and not (tmp_path / "attachments").exists()
        ack = _send(client, [raw], text="$large", submitted_at=123)
        assert ack.status_code == 200, ack.text
        (frame,) = frames
        assert frame["command_id"] == COMMAND
        assert AttachmentStore().get_bytes(frame["images"][0]["digest"]) == (raw, "image/jpeg")


@pytest.mark.asyncio
async def test_logout_during_preflight_cannot_publish_a_replacement_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.mobile.auth import COOKIE_NAME
    from local_operator.mobile.image_uploads import ImageUploads

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password=PASSWORD)
    frames = _live(daemon, tmp_path)
    original = ImageUploads.resolve
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=build_app(daemon)), base_url="http://fixture"
    ) as client:
        await client.post("/login", data={"password": PASSWORD})
        cookie = client.cookies[COOKIE_NAME]
        raw = _photo()
        assert (await _chunk(client, raw)).status_code == 200

        async def interleave(self: ImageUploads, *args: Any) -> Any:
            resolved = await original(self, *args)
            assert (await client.get("/logout")).status_code == 303
            # A new login in the same second can have the same principal.
            client.cookies.set(COOKIE_NAME, cookie)
            assert (await _chunk(client, _photo(seed=6))).status_code == 200
            return resolved

        monkeypatch.setattr(ImageUploads, "resolve", interleave)
        response = await _send(client, [raw])
        assert response.status_code == 422 and response.json() == {"error": "image_upload_missing"}
        assert not frames and not (tmp_path / "attachments").exists()


def test_abandoned_image_expires_without_writing_an_attachment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr("local_operator.mobile.daemon.PROMPT_WAKE_DEADLINE_S", 0)
    daemon = MobileDaemon(port=0, password=PASSWORD)
    frames = _live(daemon, tmp_path)
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": PASSWORD})
        raw = _photo()
        assert _chunk(client, raw).status_code == 200
        assert _send(client, [raw]).status_code == 422
        assert not frames and not (tmp_path / "attachments").exists()


def test_waking_retries_retain_one_scoped_photo_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.mobile.test_prompt_wake import SESSION as cold
    from tests.unit.mobile.test_prompt_wake import (
        _durable_session,
        _SlowBoot,
        _wait_until,
    )

    cfg = _durable_session(tmp_path, monkeypatch)
    boot = _SlowBoot()
    monkeypatch.setattr("local_operator.mobile.attach_client.continue_command", boot)
    daemon = MobileDaemon(port=0, password=PASSWORD)
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": PASSWORD})
        raw = _photo()
        try:
            assert _chunk(client, raw, session=cold).status_code == 200
            assert _send(client, [raw], session=cold, submitted_at=False).status_code == 422
            assert _send(client, [raw], session=cold, op="steer").status_code == 409
            assert not boot.calls and not (cfg / "attachments").exists()
            for _ in range(2):
                assert _chunk(client, raw, session=cold).status_code == 200
                assert _send(client, [raw], session=cold, accept_waking=True).json()["waking"]
            assert not boot.finished.is_set()
        finally:
            boot.release.set()
        _wait_until(lambda: not daemon._prompt_wakes)
        assert [call["command_id"] for call in boot.calls] == [COMMAND]


def test_no_stored_attachment_on_invalid_sealed_or_revoked_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.operator import devices
    from tests.unit.mobile.test_relay_operator_authority import _paired_certificate

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password=PASSWORD)
    frames = _live(daemon, tmp_path)
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": PASSWORD})
        raw = _photo()
        assert _chunk(client, raw).status_code == 200
        assert _send(client, [raw], delivery="unexpected").status_code == 422
        # The HTTP request fits, but a digest cannot shrink to make room for
        # metadata larger than the control socket. Do not publish on refusal.
        from local_operator.mobile.attach_client import _READ_LIMIT_BYTES

        oversized = _send(client, [raw], text="x" * _READ_LIMIT_BYTES)
        assert oversized.status_code == 422 and "code" not in oversized.json()
        certificate, device_id, _ = _paired_certificate(tmp_path, monkeypatch)
        devices.record_revocation(tmp_path, device_id)
        response = _send(client, [raw], operator_cert=certificate)
        assert response.status_code == 403 and response.json()["code"] == "operator_device_revoked"
        monkeypatch.setattr("local_operator.guard.session_scope.is_session_sealed", lambda *_: True)
        denied = _send(client, [raw])
        assert denied.status_code == 409 and denied.json()["code"] == "session_guard_sealed"
        assert not frames and not (tmp_path / "attachments").exists()


def test_capacity_refuses_new_upload_without_evicting_live_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.mobile import image_uploads

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password=PASSWORD)
    _live(daemon, tmp_path)
    raw = _photo()
    other = "12345678-1234-4678-9234-567812345679"
    monkeypatch.setattr(image_uploads, "_MAX_BYTES", len(raw))
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": PASSWORD})
        assert _chunk(client, raw).status_code == 200
        assert _chunk(client, raw, command=other).status_code == 413
        assert _send(client, [raw]).status_code == 200
        assert _chunk(client, raw, command=other).status_code == 200
        assert _send(client, [raw]).json()["detail"] == "already admitted"
