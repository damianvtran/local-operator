"""The guardrail lane's per-leg cap on native Jev legs (``GUARDRAIL_LEG_CAP_S``).

Real legs (``RadientVendor`` / ``OpenRouterVendor``) over the real service, so the
cap, the meter's ledger row and the breaker are exercised on the shipped path.
Advance the real loop's clock only after a POST arrives: setup, credential
lookups and socket scheduling must not spend the deadline under test.

The last block uses a REAL localhost socket (httpx + httpcore + anyio, no mock
transport) to check that a cutoff closes the abandoned keep-alive connection.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest

from local_operator.classification import service as service_module
from local_operator.classification.service import ClassificationService
from local_operator.classification.types import (
    DecisionRequest,
    DecisionResponse,
    Question,
)
from local_operator.classification.vendors import (
    OPENROUTER_ENDPOINT,
    RADIENT_ENDPOINT,
    RadientVendor,
    TypeSafeVendor,
)
from local_operator.session.channel_spend import STATUS_CANCELLED, STATUS_OK

pytestmark = pytest.mark.asyncio

REQUEST = DecisionRequest(
    state="bash: rm -rf build/",
    questions=(
        Question(
            id="verdict",
            kind="choice",
            instructions="Allow or block this call?",
            criteria={"allow": "safe", "block": "unsafe"},
        ),
    ),
)


def _answer(model: str) -> dict[str, Any]:
    return {"model": model, "answers": {"verdict": {"choice": "allow", "confidence": 0.9}}}


@pytest.fixture
def keys(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Give exactly the named native legs a credential; Google legs have none."""
    for name in (
        "RADIENT_API_KEY",
        "TYPESAFE_API_KEY",
        "OPENROUTER_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
        # A custom OpenRouter base fails that leg closed (no credential).
        "OPENROUTER_API_BASE",
    ):
        monkeypatch.delenv(name, raising=False)

    def _set(*names: str) -> None:
        for name in names:
            monkeypatch.setenv(f"{name.upper()}_API_KEY", f"{name}-synthetic-key")

    return _set


class _Clock:
    """Observe actual loop timers, not just the budgets passed to the vendor."""

    def __init__(self, patch: pytest.MonkeyPatch) -> None:
        loop = asyncio.get_running_loop()
        # An integral epoch makes the .5 s and whole-second offsets exact.
        self.now = float(round(loop.time()))
        self.timers: dict[asyncio.TimerHandle, asyncio.Task[Any] | None] = {}
        call_at = loop.call_at

        def observe(when: float, *args: Any, **kwargs: Any) -> asyncio.TimerHandle:
            handle = call_at(when, *args, **kwargs)
            self.timers[handle] = asyncio.current_task()
            return handle

        patch.setattr(loop, "time", lambda: self.now)
        patch.setattr(loop, "call_at", observe)

    def next_timer(self, after: float) -> asyncio.TimerHandle:
        active = [h for h in self.timers if not h.cancelled() and h.when() > self.now]
        assert active, "no deadline armed for the in-flight POST"
        timer = min(active, key=lambda h: h.when())
        delay = timer.when() - self.now
        assert delay == after, "wrong next deadline for the in-flight POST"
        return timer


@contextmanager
def _deadlines() -> Iterator[_Clock]:
    # A frozen loop cannot time out a broken test. Use the same 30 s deadlock
    # backstop as tests/unit/harness/test_comms.py, independent of loop time.
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    assert task is not None
    guard = threading.Timer(30, loop.call_soon_threadsafe, (task.cancel, "deadline test wedged"))
    guard.start()
    try:
        with pytest.MonkeyPatch.context() as patch:
            yield _Clock(patch)
    finally:
        guard.cancel()
        guard.join()


@asynccontextmanager
async def _in_flight(
    svc: ClassificationService,
    started: asyncio.Event,
    *,
    timeout_s: float,
    lane: Literal["typed", "guardrail"] = "guardrail",
) -> AsyncIterator[asyncio.Task[DecisionResponse | None]]:
    """Synchronize on a real POST and also surface a premature return before it."""
    started.clear()
    call = asyncio.create_task(svc.decide_batch(REQUEST, timeout_s=timeout_s, lane=lane))
    posted = asyncio.create_task(started.wait())
    try:
        await asyncio.wait((call, posted), return_when=asyncio.FIRST_COMPLETED)
        assert started.is_set() and not call.done(), "decision ended before the blocked POST"
        assert not call.cancelling(), "decision cut before advancing to the first deadline"
        yield call
    finally:
        posted.cancel()
        call.cancel()
        await asyncio.gather(posted, call, return_exceptions=True)


def _service(
    config_dir: Path,
    handler: _Wire,
    *,
    settings: dict[str, Any] | None = None,
) -> tuple[ClassificationService, list[Any]]:
    svc = ClassificationService(config_dir=config_dir, settings=settings or {})
    svc._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    rows: list[Any] = []
    svc.bind_spend_sink(rows.append)
    return svc, rows


class _Wire:
    """Radient blocks until released or cancelled; other endpoints answer."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled_at: list[float] = []

    async def __call__(self, req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        self.calls.append(url)
        if url == RADIENT_ENDPOINT:
            self.started.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled_at.append(asyncio.get_running_loop().time())
                raise
        return httpx.Response(200, json=_answer(json.loads(req.content)["model"]))


async def test_a_hung_radient_leg_is_cut_at_the_cap_and_the_next_jev_leg_answers(
    tmp_path: Path, keys: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    keys("radient", "openrouter")
    monkeypatch.setattr(service_module, "GUARDRAIL_LEG_CAP_S", 2.0)
    wire = _Wire()
    svc, rows = _service(tmp_path, wire)
    try:
        with _deadlines() as clock:
            async with _in_flight(svc, wire.started, timeout_s=15.0) as call:
                clock.now = clock.next_timer(2.0).when()
                response = await call
                assert wire.cancelled_at == [clock.now]
        assert response is not None and response.vendor == "openrouter"
        assert wire.calls == [RADIENT_ENDPOINT, OPENROUTER_ENDPOINT]
        # Exactly one row per POST: the abandoned leg is cancelled with no amount.
        by_provider = {row.provider: row for row in rows}
        assert len(rows) == 2 and set(by_provider) == {"radient", "openrouter"}
        assert by_provider["radient"].status == STATUS_CANCELLED
        assert by_provider["radient"].amount_micro is None
        assert "response-lost" in by_provider["radient"].detail
        assert by_provider["openrouter"].status == STATUS_OK
        # A cap miss rescued by the next leg is not a System 1 failure ...
        assert svc._guardrail_consecutive_failures == 0
        assert svc._guardrail_circuit_until == 0.0
        assert not svc._guardrail_disabled_shapes
        # ... and keeps the resolved legs (no credential re-resolution next call).
        legs = svc._guardrail_legs
        assert legs is not None and legs[0].name == "radient"
        with _deadlines() as clock:
            async with _in_flight(svc, wire.started, timeout_s=15.0) as call:
                clock.now = clock.next_timer(2.0).when()
                again = await call
                assert len(wire.cancelled_at) == 2 and wire.cancelled_at[1] == clock.now
        assert again is not None and again.vendor == "openrouter"
        assert svc._guardrail_legs is legs
        assert svc._guardrail_consecutive_failures == 0
    finally:
        await svc.aclose()


@pytest.mark.parametrize("pinned", [True, False], ids=["pinned-radient", "no-later-credential"])
async def test_the_last_usable_leg_keeps_the_full_deadline(
    tmp_path: Path, keys: Callable[..., None], pinned: bool
) -> None:
    """No usable leg after it: cutting would trade a slow answer for none."""
    keys("radient")
    wire = _Wire()
    settings = {"classification": {"vendor": "radient"}} if pinned else {}
    svc, rows = _service(tmp_path, wire, settings=settings)
    try:
        with _deadlines() as clock:
            async with _in_flight(svc, wire.started, timeout_s=15.0) as call:
                if not pinned:
                    # Wait for the real lazy credential check to finish before
                    # crossing the overall deadline, or an early cut could hide.
                    cap = clock.next_timer(8.0)
                    watchdog = clock.timers[cap]
                    assert watchdog is not None and watchdog is not call
                    clock.now = cap.when()
                    await watchdog
                    assert not call.cancelling() and not call.done()
                clock.now = clock.next_timer(15.0 if pinned else 7.0).when()
                response = await call
                assert wire.cancelled_at == [clock.now]
        assert response is None
        assert wire.calls == [RADIENT_ENDPOINT], "one POST, never abandoned and re-sent"
        (row,) = rows
        assert (row.provider, row.status, row.amount_micro) == ("radient", STATUS_CANCELLED, None)
        assert "interrupted-in-flight" in row.detail
    finally:
        await svc.aclose()


async def test_a_leg_answering_under_the_cap_is_used_and_the_next_leg_is_never_called(
    tmp_path: Path, keys: Callable[..., None]
) -> None:
    keys("radient", "openrouter")
    wire = _Wire()
    svc, rows = _service(tmp_path, wire)
    try:
        with _deadlines() as clock:
            async with _in_flight(svc, wire.started, timeout_s=15.0) as call:
                cap = clock.next_timer(8.0)
                clock.now = cap.when() - 0.5
                wire.release.set()
                response = await call
                assert cap.cancelled(), "the successful leg left a watchdog running"
        assert response is not None and response.vendor == "radient"
        assert wire.calls == [RADIENT_ENDPOINT]
        assert [(row.provider, row.status) for row in rows] == [("radient", STATUS_OK)]
        assert not wire.cancelled_at
    finally:
        await svc.aclose()


async def test_the_typed_lane_is_never_capped(tmp_path: Path, keys: Callable[..., None]) -> None:
    keys("radient", "openrouter")
    wire = _Wire()
    svc, rows = _service(tmp_path, wire, settings={"classification": {"auto": True}})
    try:
        with _deadlines() as clock:
            async with _in_flight(svc, wire.started, timeout_s=15.0, lane="typed") as call:
                clock.next_timer(15.0)  # no guardrail watchdog before the outer deadline
                clock.now += 9.0  # after the guardrail cap, still within the typed budget
                wire.release.set()
                response = await call
        assert response is not None and response.vendor == "radient"
        assert wire.calls == [RADIENT_ENDPOINT]
        assert [(row.provider, row.status) for row in rows] == [("radient", STATUS_OK)]
    finally:
        await svc.aclose()


async def test_a_caller_cancel_during_a_capped_leg_propagates_and_is_not_converted(
    tmp_path: Path, keys: Callable[..., None]
) -> None:
    keys("radient", "openrouter")
    wire = _Wire()
    svc, rows = _service(tmp_path, wire)
    try:
        with _deadlines() as clock:
            async with _in_flight(svc, wire.started, timeout_s=15.0) as call:
                cap = clock.next_timer(8.0)
                call.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await call
                assert cap.cancelled() and wire.cancelled_at == [clock.now]

        assert wire.calls == [RADIENT_ENDPOINT], "a caller cancel is not a leg miss"
        (row,) = rows
        assert (row.provider, row.status) == ("radient", STATUS_CANCELLED)
        assert "interrupted-in-flight" in row.detail
        assert svc._guardrail_consecutive_failures == 0
    finally:
        await svc.aclose()


# -- real socket: cancellation at the nominated timer, no stale connection ------


class _LocalDecisionServer:
    """A plain-HTTP/1.1 server on 127.0.0.1 standing in for the Jev endpoints.

    ``/radient`` answers the first request on each connection and then blocks on
    later ones (``hang_after``), the shape of a stale pooled keep-alive connection.
    Every other path always answers. Nothing here cooperates with cancellation: a
    blocked handler simply never writes, so only the client can end the wait.
    """

    def __init__(self, *, hang_after: int) -> None:
        self.hang_after = hang_after
        self.connections = 0
        self.paths: list[str] = []
        self.request_connections: list[int] = []
        self.blocked = asyncio.Event()
        self.closed: asyncio.Queue[tuple[int, bytes]] = asyncio.Queue()
        self._server: asyncio.base_events.Server | None = None

    async def __aenter__(self) -> str:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        port = self._server.sockets[0].getsockname()[1]
        return f"http://127.0.0.1:{port}"

    async def __aexit__(self, *_: object) -> None:
        assert self._server is not None
        self._server.close()
        await self._server.wait_closed()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        connection = self.connections
        served = 0
        try:
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                path = head.split(b" ", 2)[1].decode()
                length = next(
                    int(line.split(b":", 1)[1])
                    for line in head.split(b"\r\n")
                    if line.lower().startswith(b"content-length:")
                )
                body = json.loads(await reader.readexactly(length))
                self.paths.append(path)
                self.request_connections.append(connection)
                served += 1
                if path == "/radient" and served > self.hang_after:
                    self.blocked.set()
                    # EOF proves the client actually closed this connection;
                    # another request on it would give us a byte instead.
                    self.closed.put_nowait((connection, await reader.read(1)))
                    return
                payload = json.dumps(_answer(body["model"])).encode()
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    b"Content-Length: %d\r\n\r\n" % len(payload) + payload
                )
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()


@pytest.fixture
def no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    for scheme in ("HTTP", "HTTPS", "ALL"):
        for name in (f"{scheme}_PROXY", f"{scheme.lower()}_proxy"):
            monkeypatch.delenv(name, raising=False)


async def test_a_real_socket_cap_closes_the_hung_leg_and_typesafe_wins(
    tmp_path: Path,
    keys: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
    no_proxy: None,
) -> None:
    """Cold and warm: fire only the leg timer, leaving the overall deadline untouched."""
    keys("radient", "typesafe")
    server = _LocalDecisionServer(hang_after=0)
    async with server as base:
        monkeypatch.setattr(RadientVendor, "endpoint", f"{base}/radient")
        monkeypatch.setattr(TypeSafeVendor, "endpoint", f"{base}/typesafe")
        # The service's own production client (no mock transport, real pool).
        svc = ClassificationService(config_dir=tmp_path, settings={})
        try:
            with _deadlines() as clock:
                for _ in range(2):
                    async with _in_flight(svc, server.blocked, timeout_s=15.0) as call:
                        abandoned = server.request_connections[-1]
                        clock.now = clock.next_timer(8.0).when()
                        response = await call
                        assert response is not None and response.vendor == "typesafe"
                        # Check before aclose(): teardown must not supply the EOF.
                        assert await server.closed.get() == (abandoned, b"")
        finally:
            await svc.aclose()

    assert server.paths == ["/radient", "/typesafe"] * 2
    first, fallback, warm, last = server.request_connections
    assert first != fallback and warm != last and first != warm


async def test_a_real_socket_overall_deadline_closes_the_reused_connection(
    tmp_path: Path,
    keys: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
    no_proxy: None,
) -> None:
    """The pool needs no reset after a cutoff: httpcore closes an abandoned connection.

    Call 1 answers and leaves its connection in the keep-alive pool; call 2 reuses
    that connection and the server never answers (a stale connection). Its deadline
    must close that socket, and call 3 must get a FRESH connection that answers.
    """
    keys("radient")
    server = _LocalDecisionServer(hang_after=1)
    async with server as base:
        monkeypatch.setattr(RadientVendor, "endpoint", f"{base}/radient")
        svc = ClassificationService(config_dir=tmp_path, settings={"vendor": "radient"})
        rows: list[Any] = []
        svc.bind_spend_sink(rows.append)
        try:
            with _deadlines() as clock:
                first = await svc.decide_batch(REQUEST, timeout_s=5.0, lane="guardrail")
                assert first is not None and first.vendor == "radient"

                async with _in_flight(svc, server.blocked, timeout_s=0.5) as call:
                    assert server.request_connections == [1, 1]
                    clock.now = clock.next_timer(0.5).when()
                    assert await call is None
                    # httpx also has a read timeout: a transport error is not
                    # proof the service's overall cancellation actually fired.
                    assert rows[-1].status == STATUS_CANCELLED
                    assert "interrupted-in-flight" in rows[-1].detail
                    assert await server.closed.get() == (1, b"")

                third = await svc.decide_batch(REQUEST, timeout_s=5.0, lane="guardrail")
                assert third is not None and third.vendor == "radient"
        finally:
            await svc.aclose()
    # Call 2 really did reuse call 1's connection (else it would have answered),
    # and call 3 opened a second one: the abandoned connection was discarded.
    assert server.request_connections == [1, 1, 2]
    assert server.paths == ["/radient"] * 3
