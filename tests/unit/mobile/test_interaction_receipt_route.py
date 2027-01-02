"""Relay-web open receipts: ``POST /api/interactions/receipt`` on the phone relay.

Pinned on the real authenticated relay app and the real ``interaction_timing``
writer:

- unauthenticated and cross-origin posts are refused (401/403);
- a valid bounded body answers at once (never waiting on disk), and lands as
  ONE ``op:"receipt"`` row in ``desktop-interactions.log`` with the
  route-fixed ``surface: "relay-web"`` and the derived ``paint_e2e_ms``, on a
  worker thread rather than the event loop;
- the client cannot supply ``surface`` (not even the relay-web value) or any
  other key/free text; malformed ids, out-of-range/non-finite/wrong-typed
  stamps, junk JSON and oversized bodies are refused and write nothing;
- the relay advertises ``capabilities.interaction_receipt`` so the web client
  can gate the fire-and-forget post on older relays.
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

from local_operator.mobile.auth import COOKIE_NAME, sign_cookie
from local_operator.mobile.daemon import MobileDaemon, build_app
from local_operator.mobile.open_receipts import RelayOpenReceipt
from local_operator.server import interaction_timing as timing

URL = "/api/interactions/receipt"
PASSWORD = "synthetic-receipt-password"
STREAM = "0123456789abcdef0123456789abcdef"
SESSION = "abcdef123456"
BASE = 1_700_000_000_000.0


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
async def test_the_relay_advertises_the_receipt_capability() -> None:
    async with _client() as api:
        response = await api.get("/api/sessions")
    assert response.status_code == 200, response.text
    capabilities = response.json()["capabilities"]
    assert capabilities["interaction_receipt"] == {"available": True, "version": 1}
