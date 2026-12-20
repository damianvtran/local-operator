"""The guardrail lane's per-leg cap on native Jev legs (``GUARDRAIL_LEG_CAP_S``).

Real legs (``RadientVendor`` / ``OpenRouterVendor``) over the real service, so the
cap, the meter's ledger row and the breaker are exercised on the shipped path.
``GUARDRAIL_LEG_CAP_S`` is patched down so the suite stays fast; the cap is read
at call time, so the patch reaches the walk exactly as the constant would.

The last block uses a REAL localhost socket (httpx + httpcore + anyio, no mock
transport) to pin that a cutoff returns control promptly, and that a request
abandoned mid-flight never leaves a hung keep-alive connection in the pool.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.classification import service as service_module
from local_operator.classification.service import ClassificationService
from local_operator.classification.types import DecisionRequest, Question
from local_operator.classification.vendors import (
    OPENROUTER_ENDPOINT,
    RADIENT_ENDPOINT,
    TYPESAFE_ENDPOINT,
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


@pytest.fixture
def cap(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    def _set(seconds: float) -> None:
        monkeypatch.setattr(service_module, "GUARDRAIL_LEG_CAP_S", seconds)

    return _set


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
    """Per-endpoint behaviour plus the ordered record of what reached the wire."""

    def __init__(self, **delays: float | None) -> None:
        # endpoint -> seconds before answering; ``None`` hangs until cancelled.
        self.delays = {
            RADIENT_ENDPOINT: delays.get("radient", 0.0),
            TYPESAFE_ENDPOINT: delays.get("typesafe", 0.0),
            OPENROUTER_ENDPOINT: delays.get("openrouter", 0.0),
        }
        self.calls: list[str] = []
        #: When each request reached the wire, so a cut is timed from the POST and
        #: not from the cold first-call setup (credential/store resolution).
        self.sent_at: list[float] = []
        self.started = asyncio.Event()

    async def __call__(self, req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        self.calls.append(url)
        self.sent_at.append(time.monotonic())
        self.started.set()
        delay = self.delays[url]
        if delay is None:
            await asyncio.Event().wait()
        elif delay:
            await asyncio.sleep(delay)
        return httpx.Response(200, json=_answer(json.loads(req.content)["model"]))


async def test_a_hung_radient_leg_is_cut_at_the_cap_and_the_next_jev_leg_answers(
    tmp_path: Path, keys: Callable[..., None], cap: Callable[[float], None]
) -> None:
    keys("radient", "openrouter")
    cap(0.2)
    wire = _Wire(radient=None)
    svc, rows = _service(tmp_path, wire)
    try:
        response = await svc.decide_batch(REQUEST, timeout_s=15.0, lane="guardrail")
        # From the hung POST, not the call: a cold first call also resolves
        # credentials, and the cut itself looks up the later legs' (thread hops
        # that are slow on a loaded shared host). The real-socket test below pins
        # the warm cut to cap + 300 ms.
        elapsed = time.monotonic() - wire.sent_at[0]

        assert response is not None and response.vendor == "openrouter"
        assert elapsed < 1.0, f"cut at the 0.2 s cap, not the 15 s deadline ({elapsed:.2f}s)"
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
        again = await svc.decide_batch(REQUEST, timeout_s=15.0, lane="guardrail")
        assert again is not None and again.vendor == "openrouter"
        assert svc._guardrail_legs is legs
        assert svc._guardrail_consecutive_failures == 0
    finally:
        await svc.aclose()


@pytest.mark.parametrize("pinned", [True, False], ids=["pinned-radient", "no-later-credential"])
async def test_the_last_usable_leg_keeps_the_full_deadline(
    tmp_path: Path, keys: Callable[..., None], cap: Callable[[float], None], pinned: bool
) -> None:
    """No usable leg after it: cutting would trade a slow answer for none."""
    keys("radient")
    cap(0.1)
    wire = _Wire(radient=None)
    settings = {"classification": {"vendor": "radient"}} if pinned else {}
    svc, rows = _service(tmp_path, wire, settings=settings)
    try:
        started = time.monotonic()
        response = await svc.decide_batch(REQUEST, timeout_s=0.8, lane="guardrail")
        elapsed = time.monotonic() - started

        assert response is None
        assert 0.75 <= elapsed < 1.3, f"waited for the 0.8 s deadline, not the cap ({elapsed:.2f}s)"
        assert wire.calls == [RADIENT_ENDPOINT], "one POST, never abandoned and re-sent"
        (row,) = rows
        assert (row.provider, row.status, row.amount_micro) == ("radient", STATUS_CANCELLED, None)
        assert "interrupted-in-flight" in row.detail
    finally:
        await svc.aclose()


async def test_a_leg_answering_under_the_cap_is_used_and_the_next_leg_is_never_called(
    tmp_path: Path, keys: Callable[..., None], cap: Callable[[float], None]
) -> None:
    keys("radient", "openrouter")
    cap(0.6)
    wire = _Wire(radient=0.3)
    svc, rows = _service(tmp_path, wire)
    try:
        response = await svc.decide_batch(REQUEST, timeout_s=15.0, lane="guardrail")
        assert response is not None and response.vendor == "radient"
        assert wire.calls == [RADIENT_ENDPOINT]
        assert [(row.provider, row.status) for row in rows] == [("radient", STATUS_OK)]
        # Let any stray watchdog run: it must have been cancelled with the leg.
        await asyncio.sleep(0.4)
        assert wire.calls == [RADIENT_ENDPOINT]
    finally:
        await svc.aclose()


async def test_the_typed_lane_is_never_capped(
    tmp_path: Path, keys: Callable[..., None], cap: Callable[[float], None]
) -> None:
    keys("radient", "openrouter")
    cap(0.1)
    wire = _Wire(radient=0.5)
    svc, rows = _service(tmp_path, wire, settings={"classification": {"auto": True}})
    try:
        response = await svc.decide_batch(REQUEST, timeout_s=3.0, lane="typed")
        assert response is not None and response.vendor == "radient"
        assert wire.calls == [RADIENT_ENDPOINT]
        assert [(row.provider, row.status) for row in rows] == [("radient", STATUS_OK)]
    finally:
        await svc.aclose()


async def test_a_caller_cancel_during_a_capped_leg_propagates_and_is_not_converted(
    tmp_path: Path, keys: Callable[..., None], cap: Callable[[float], None]
) -> None:
    keys("radient", "openrouter")
    cap(5.0)  # armed (5 s < 15 s deadline) but never reached
    wire = _Wire(radient=None)
    svc, rows = _service(tmp_path, wire)
    try:
        call = asyncio.create_task(svc.decide_batch(REQUEST, timeout_s=15.0, lane="guardrail"))
        await asyncio.wait_for(wire.started.wait(), timeout=5)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call

        assert wire.calls == [RADIENT_ENDPOINT], "a caller cancel is not a leg miss"
        (row,) = rows
        assert (row.provider, row.status) == ("radient", STATUS_CANCELLED)
        assert "interrupted-in-flight" in row.detail
        assert svc._guardrail_consecutive_failures == 0
    finally:
        await svc.aclose()


# -- real socket: prompt cutoff, and no stale connection left behind -----------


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
        self.received_at: list[float] = []
        self._server: asyncio.base_events.Server | None = None
        self._release = asyncio.Event()

    async def __aenter__(self) -> str:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        port = self._server.sockets[0].getsockname()[1]
        return f"http://127.0.0.1:{port}"

    async def __aexit__(self, *_: object) -> None:
        self._release.set()
        assert self._server is not None
        self._server.close()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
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
                self.received_at.append(time.monotonic())
                served += 1
                if path == "/radient" and served > self.hang_after:
                    await self._release.wait()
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


async def test_a_real_socket_cap_returns_control_within_the_cap_plus_300ms(
    tmp_path: Path,
    keys: Callable[..., None],
    cap: Callable[[float], None],
    monkeypatch: pytest.MonkeyPatch,
    no_proxy: None,
) -> None:
    """Every Radient POST hangs; TypeSafe (the next Jev leg) answers.

    The first call is cold, so it also pays the later legs' first credential
    lookups. The SECOND call is the measured one: with credentials memoized, what
    remains between the hung POST and the answer is the cap, the cut and the next
    leg's request, all of which must fit in cap + 300 ms.
    """
    keys("radient", "typesafe")
    cap(0.3)
    server = _LocalDecisionServer(hang_after=0)
    async with server as base:
        monkeypatch.setattr(RadientVendor, "endpoint", f"{base}/radient")
        monkeypatch.setattr(TypeSafeVendor, "endpoint", f"{base}/typesafe")
        # The service's own production client (no mock transport, real pool).
        svc = ClassificationService(config_dir=tmp_path, settings={})
        try:
            cold = await svc.decide_batch(REQUEST, timeout_s=15.0, lane="guardrail")
            assert cold is not None and cold.vendor == "typesafe"
            response = await svc.decide_batch(REQUEST, timeout_s=15.0, lane="guardrail")
            # Timed from the hung POST's arrival, so pre-POST setup is excluded.
            elapsed = time.monotonic() - server.received_at[2]
        finally:
            await svc.aclose()

    assert response is not None and response.vendor == "typesafe"
    assert server.paths == ["/radient", "/typesafe"] * 2
    # Each abandoned Radient POST was on its own connection (closed by the cut).
    assert server.connections >= 3
    assert elapsed < 0.3 + 0.3, f"control returned {elapsed:.3f}s after the hung POST"


async def test_a_real_socket_overall_deadline_returns_promptly_and_leaves_no_stale_connection(
    tmp_path: Path,
    keys: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
    no_proxy: None,
) -> None:
    """The pool needs no reset after a cutoff: httpcore closes an abandoned connection.

    Call 1 answers and leaves its connection in the keep-alive pool; call 2 reuses
    that connection and the server never answers (a stale connection). Its deadline
    must return control promptly, and call 3 must get a FRESH connection that
    answers, not the hung one.
    """
    keys("radient")
    server = _LocalDecisionServer(hang_after=1)
    async with server as base:
        monkeypatch.setattr(RadientVendor, "endpoint", f"{base}/radient")
        svc = ClassificationService(config_dir=tmp_path, settings={"vendor": "radient"})
        try:
            first = await svc.decide_batch(REQUEST, timeout_s=5.0, lane="guardrail")
            assert first is not None

            started = time.monotonic()
            hung = await svc.decide_batch(REQUEST, timeout_s=0.5, lane="guardrail")
            elapsed = time.monotonic() - started
            assert hung is None
            # Warm call, so this is the deadline itself plus the unwind.
            assert elapsed < 0.5 + 0.3, f"control returned {elapsed:.3f}s after start"

            started = time.monotonic()
            third = await svc.decide_batch(REQUEST, timeout_s=5.0, lane="guardrail")
            assert third is not None and third.vendor == "radient"
            assert time.monotonic() - started < 0.5
        finally:
            await svc.aclose()
    # Call 2 really did reuse call 1's connection (else it would have answered),
    # and call 3 opened a second one: the abandoned connection was discarded.
    assert server.connections == 2
    assert server.paths == ["/radient"] * 3
