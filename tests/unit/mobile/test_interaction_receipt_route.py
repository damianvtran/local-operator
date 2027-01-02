"""Relay open receipts: ``POST /api/interactions/receipt`` on the phone relay.

Pinned on the real authenticated relay app and the real ``interaction_timing``
writer:

- unauthenticated and cross-origin posts are refused (401/403);
- a valid bounded body answers at once (never waiting on disk), and lands as
  ONE ``op:"receipt"`` row in ``desktop-interactions.log`` with the
  route-fixed ``surface: "relay-web"`` and the derived ``paint_e2e_ms``, on a
  worker thread rather than the event loop;
- a request carrying the relay's verified device-custody credential (the
  ``X-Lop-Device`` + ``X-Lop-Device-Key`` pair minted at push registration) is
  stamped ``surface: "native"`` with the exact same row shape; a claim without a
  verifiable credential is a 403 that writes nothing;
- the client cannot supply ``surface`` (not even the truthful label) or any
  other key/free text; malformed ids, out-of-range/non-finite/wrong-typed
  stamps, junk JSON and oversized bodies are refused and write nothing;
- the relay advertises ``capabilities.interaction_receipt`` (with the closed
  ``surfaces`` allowlist) so each client can gate its fire-and-forget post on
  older relays.
"""

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio
from pydantic import ValidationError

from local_operator.mobile import push_devices
from local_operator.mobile.auth import COOKIE_NAME, sign_cookie
from local_operator.mobile.daemon import MobileDaemon, build_app
from local_operator.mobile.open_receipts import RelayOpenReceipt
from local_operator.server import interaction_timing as timing

URL = "/api/interactions/receipt"
PASSWORD = "synthetic-receipt-password"
STREAM = "0123456789abcdef0123456789abcdef"
SESSION = "abcdef123456"
BASE = 1_700_000_000_000.0
INSTALL = "9f5d1d6e-6b1a-4c6e-9b3a-7a1c2f3d4e5f"


def _reset_interaction_timing_state() -> None:
    timing._pending.clear()
    timing._writer = None
    old_log = timing._log
    timing._log = None
    if old_log is not None:
        try:
            old_log.close()
        except OSError:
            pass


@pytest_asyncio.fixture(autouse=True)
async def _isolated_receipt_log(tmp_path, monkeypatch) -> AsyncIterator[None]:
    """Point ``interaction_timing``'s log at ``tmp_path`` and isolate its globals."""
    _reset_interaction_timing_state()
    monkeypatch.setattr(timing, "log_dir", lambda: tmp_path)
    try:
        yield
    finally:
        timing._pending.clear()
        if (
            timing._writer is not None
            and timing._writer.get_loop() is not asyncio.get_running_loop()
        ):
            timing._writer = None
        try:
            await timing.flush()
        finally:
            _reset_interaction_timing_state()


def _app():
    return build_app(MobileDaemon(port=0, password=PASSWORD))


def _client(*, authed: bool = True) -> httpx.AsyncClient:
    cookies = {COOKIE_NAME: sign_cookie(PASSWORD)} if authed else None
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app()),
        base_url="http://fixture",
        cookies=cookies,
    )


def _body(**overrides):
    body = {
        "stream_id": STREAM,
        "session_id": SESSION,
        "click_ms": BASE,
        "routed_ms": BASE + 12.0,
        "parsed_ms": BASE + 80.0,
        "painted_ms": BASE + 90.0,
    }
    body.update(overrides)
    return body


def _rows(tmp_path):
    path = tmp_path / timing.LOG_NAME
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


async def _register_device(api: httpx.AsyncClient, install_id: str = INSTALL) -> dict[str, str]:
    response = await api.post(
        "/api/push/register",
        json={
            "platform": "ios",
            "token": f"synthetic-token-{install_id}",
            "environment": "production",
            "app_version": "1.0.0 (12)",
            "install_id": install_id,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def _device_headers(device_key: str, install_id: str = INSTALL) -> dict[str, str]:
    return {
        push_devices.DEVICE_HEADER: install_id,
        push_devices.DEVICE_KEY_HEADER: device_key,
    }


@pytest.mark.asyncio
async def test_unauthenticated_and_cross_origin_posts_are_refused(tmp_path) -> None:
    async with _client(authed=False) as anonymous:
        response = await anonymous.post(URL, json=_body())
    assert response.status_code == 401
    async with _client() as api:
        crossed = await api.post(URL, json=_body(), headers={"origin": "http://evil.example"})
    assert crossed.status_code == 403
    await timing.flush()
    assert _rows(tmp_path) == []


@pytest.mark.asyncio
async def test_receipt_records_one_relay_web_row_without_waiting_on_disk(
    tmp_path, monkeypatch
) -> None:
    loop_thread = threading.get_ident()
    write_threads: list[int] = []
    release = threading.Event()
    real_write = timing._write

    def slow_write(batch):
        write_threads.append(threading.get_ident())
        release.wait(5)
        real_write(batch)

    monkeypatch.setattr(timing, "_write", slow_write)
    started = time.monotonic()
    try:
        async with _client() as api:
            response = await api.post(URL, json=_body())
            assert response.status_code == 200, response.text
            assert response.json() == {"recorded": True}
            assert response.headers["cache-control"] == "no-store"
            # The durable write is still blocked in its worker thread: the
            # request answered without awaiting any disk I/O.
            assert time.monotonic() - started < 1.0
            assert release.is_set() is False
            release.set()
            await timing.flush()
            second = await api.post(
                URL,
                json=_body(stream_id="b" * 32, click_ms=BASE + 1000, painted_ms=BASE + 1050),
            )
            assert second.status_code == 200
            await timing.flush()
    finally:
        release.set()
    assert write_threads and loop_thread not in write_threads
    rows = _rows(tmp_path)
    assert len(rows) == 2
    first, second = rows
    assert first["op"] == "receipt"
    # surface is FIXED by the route: the body never carried it.
    assert first["surface"] == "relay-web"
    assert first["stream_id"] == STREAM and first["session"] == SESSION
    assert first["click_ms"] == BASE
    assert first["routed_ms"] == BASE + 12.0
    assert first["parsed_ms"] == BASE + 80.0
    assert first["painted_ms"] == BASE + 90.0
    assert first["paint_e2e_ms"] == 90.0
    assert "e2e_ms" not in first  # no settled stamp on this surface
    assert not any(isinstance(value, str) and " " in value for value in first.values())
    assert second["stream_id"] == "b" * 32
    assert second["surface"] == "relay-web"
    assert second["paint_e2e_ms"] == 50.0


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["relay-web", "desktop", "native", "free text"])
async def test_surface_is_not_client_supplied(tmp_path, surface) -> None:
    """Even the truthful label is refused from the body: the route fixes it."""
    async with _client() as api:
        response = await api.post(URL, json=_body(surface=surface))
    assert response.status_code == 422
    await timing.flush()
    assert _rows(tmp_path) == []


@pytest.mark.asyncio
async def test_junk_free_text_and_bad_ids_are_refused_and_write_nothing(tmp_path) -> None:
    bad_bodies = [
        _body(stream_id="A" * 32),
        _body(stream_id="a" * 31),
        _body(stream_id="g" * 32),
        _body(session_id="not-a-session"),
        _body(session_id="ABCDEF123456"),
        _body(click_ms=-1),
        _body(click_ms=1e15),
        _body(click_ms="1700000000000"),
        _body(click_ms=True),
        _body(painted_ms=-0.5),
        _body(parsed_ms=None),
        _body(title="conversation title"),
        _body(text="conversation content"),
        _body(extra="free text"),
        _body(surface="relay-web"),
        {k: v for k, v in _body().items() if k != "stream_id"},
        {k: v for k, v in _body().items() if k != "painted_ms"},
        {k: v for k, v in _body().items() if k != "session_id"},
    ]
    async with _client() as api:
        for body in bad_bodies:
            response = await api.post(URL, json=body)
            assert response.status_code == 422, (body, response.status_code, response.text)
        for raw in (b"not json", b"[]", b"null"):
            response = await api.post(
                URL, content=raw, headers={"content-type": "application/json"}
            )
            assert response.status_code == 422, (raw, response.status_code)
        oversized = await api.post(
            URL,
            content=b'{"stream_id":"' + b"a" * 5000 + b'"}',
            headers={"content-type": "application/json"},
        )
        assert oversized.status_code == 413
        # A body over the cap is refused BEFORE validation (an oversized id
        # is a 413, not a 422: the relay never parses it).
        huge_id = await api.post(URL, json=_body(stream_id="a" * 5000))
        assert huge_id.status_code == 413
    for non_finite in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError):
            RelayOpenReceipt.model_validate(_body(click_ms=non_finite))
        with pytest.raises(ValidationError):
            RelayOpenReceipt.model_validate(_body(painted_ms=non_finite))
    await timing.flush()
    assert _rows(tmp_path) == []


@pytest.mark.asyncio
async def test_a_verified_device_credential_stamps_native_with_the_same_row_shape(
    tmp_path,
) -> None:
    """The native app's custody pair earns ``native``; the cookie alone stays
    ``relay-web``; the two rows share every key but ``surface``."""
    async with _client() as api:
        registered = await _register_device(api)
        key = registered["device_key"]
        native = await api.post(URL, json=_body(), headers=_device_headers(key))
        assert native.status_code == 200, native.text
        assert native.json() == {"recorded": True}
        web = await api.post(
            URL, json=_body(stream_id="b" * 32, click_ms=BASE + 1000, painted_ms=BASE + 1050)
        )
        assert web.status_code == 200, web.text
    await timing.flush()
    native_row, web_row = _rows(tmp_path)
    assert native_row["op"] == "receipt"
    assert native_row["surface"] == "native"
    assert web_row["surface"] == "relay-web"
    assert set(native_row) == set(web_row)
    assert native_row["stream_id"] == STREAM
    assert native_row["session"] == SESSION
    assert native_row["click_ms"] == BASE
    assert native_row["routed_ms"] == BASE + 12.0
    assert native_row["parsed_ms"] == BASE + 80.0
    assert native_row["painted_ms"] == BASE + 90.0
    assert native_row["paint_e2e_ms"] == 90.0
    assert "e2e_ms" not in native_row
    assert not any(isinstance(value, str) and " " in value for value in native_row.values())
    # The derived host diagnostics are stamped identically on both surfaces.
    assert native_row.get("host_load") == web_row.get("host_load")
    assert native_row.get("ncpu") == web_row.get("ncpu")


@pytest.mark.asyncio
async def test_a_claim_without_a_verifiable_device_credential_is_refused(
    tmp_path,
) -> None:
    """Presenting either half, a wrong key or a revoked row writes nothing."""
    async with _client() as api:
        registered = await _register_device(api)
        key = registered["device_key"]
        revoked_install = "11111111-2222-4333-8444-555555555555"
        revoked = await _register_device(api, install_id=revoked_install)
        assert (await api.delete(f"/api/push/devices/{revoked['device_id']}")).status_code == 200
        claims = [
            {push_devices.DEVICE_HEADER: INSTALL},
            {push_devices.DEVICE_KEY_HEADER: key},
            _device_headers("not-the-key"),
            _device_headers(key, install_id="unknown-install"),
            _device_headers(revoked["device_key"], install_id=revoked_install),
        ]
        for headers in claims:
            refused = await api.post(URL, json=_body(), headers=headers)
            assert refused.status_code == 403, (headers, refused.status_code, refused.text)
            assert refused.json() == {"error": "device_identity_unverified"}
        # The same cookie without a credential claim is still the browser path.
        accepted = await api.post(URL, json=_body())
        assert accepted.status_code == 200, accepted.text
    await timing.flush()
    rows = _rows(tmp_path)
    assert len(rows) == 1
    assert rows[0]["surface"] == "relay-web"


@pytest.mark.asyncio
async def test_a_credentialed_request_cannot_smuggle_surface_or_bad_body(tmp_path) -> None:
    async with _client() as api:
        registered = await _register_device(api)
        headers = _device_headers(registered["device_key"])
        for bad in (_body(surface="native"), _body(title="free text"), _body(session_id="x")):
            response = await api.post(URL, json=bad, headers=headers)
            assert response.status_code == 422, (bad, response.status_code, response.text)
        oversized = await api.post(
            URL,
            content=b'{"stream_id":"' + b"a" * 5000 + b'"}',
            headers={**headers, "content-type": "application/json"},
        )
        assert oversized.status_code == 413
    await timing.flush()
    assert _rows(tmp_path) == []


@pytest.mark.asyncio
async def test_the_relay_advertises_the_receipt_capability() -> None:
    async with _client() as api:
        response = await api.get("/api/sessions")
    assert response.status_code == 200, response.text
    capabilities = response.json()["capabilities"]
    assert capabilities["interaction_receipt"] == {
        "available": True,
        "version": 2,
        "surfaces": ["relay-web", "native"],
    }
