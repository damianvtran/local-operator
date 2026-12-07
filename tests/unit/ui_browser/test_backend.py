"""The UI host's session-side client, availability answers, and failure copy.

Two kinds of test here, deliberately separated:

* the TRANSPORT ones route the client's own `httpx.AsyncClient` through a mock
  transport, mirroring `tests/unit/browser_bridge/test_backend.py` — same shape,
  because it is the same transport;
* the REACHABILITY ones stand up a REAL loopback HTTP listener, because the
  `/health` acquittal is the one place this host's rule differs from the
  bridge's (it must check the pid that answered, not just HTTP 200) and a mock
  would assert only that the mock was called.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.browser_bridge.backend import (
    HOST_COPY,
    HOST_UI,
    BridgeError,
    BridgeUnreachable,
    HostPreDeliveryFailure,
    format_error,
)
from local_operator.browser_bridge.protocol import PROTO_VERSION, ErrorCode
from local_operator.ui_browser import backend, state


def publish(tmp_path: Path, **updates: Any) -> state.UiHostState:
    values: dict[str, Any] = {
        "pid": os.getpid(),
        "port": 52133,
        "session_key": secrets.token_hex(24),
        "proto": PROTO_VERSION,
        "app_version": "0.21.0",
    }
    values.update(updates)
    current = state.UiHostState.model_validate(values)
    state.publish(current, tmp_path)
    return current


def _client_with_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handler: object
) -> backend.UiHostClient:
    real_async_client = httpx.AsyncClient

    def fake_async_client(**kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(handler)  # type: ignore[arg-type]
        return real_async_client(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "AsyncClient", fake_async_client)
    return backend.UiHostClient(tmp_path)


@pytest.mark.asyncio
async def test_round_trip_and_the_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        current = state.read(tmp_path)
        assert current is not None
        assert request.headers["X-Bridge-Key"] == current.session_key
        body = json.loads(request.content)
        if body["method"] == "status":
            return httpx.Response(200, json={"id": body["id"], "ok": True, "result": {"tabs": 2}})
        return httpx.Response(
            200,
            json={
                "id": body["id"],
                "ok": False,
                "error": {
                    "code": "proto_mismatch",
                    "message": "proto 2 vs 1",
                    "data": {"proto": 2},
                },
            },
        )

    client = _client_with_transport(tmp_path, monkeypatch, handler)
    assert await client.call("status", {}) == {"tabs": 2}
    with pytest.raises(BridgeError) as excinfo:
        await client.call("open", {"url": "https://example.com"})
    assert excinfo.value.code == ErrorCode.PROTO_MISMATCH


@pytest.mark.asyncio
async def test_unreachable_copy_names_the_app_and_never_installs_a_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The UI host's transport failures must not read as the daemon's.

    \"Run 'lop browser install'\" tells the user of a running desktop app to set up
    a daemon that is not what they are driving, and — if they obey — changes
    nothing about the app they quit.
    """
    publish(tmp_path)
    real_async_client = httpx.AsyncClient

    def fail(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    def fake_async_client(**kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(fail)  # type: ignore[arg-type]
        return real_async_client(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "AsyncClient", fake_async_client)
    client = backend.UiHostClient(tmp_path)
    with pytest.raises(BridgeUnreachable) as excinfo:
        await client.call("read", {})
    message = str(excinfo.value)
    assert "no longer answering at 127.0.0.1:52133" in message
    assert "re-open it and retry" in message
    assert "lop browser install" not in message
    assert "browser bridge" not in message


@pytest.mark.asyncio
async def test_missing_record_does_not_infer_the_app_is_closed(tmp_path: Path) -> None:
    with pytest.raises(BridgeUnreachable) as excinfo:
        await backend.UiHostClient(tmp_path).call("status", {})
    message = str(excinfo.value)
    assert "unavailable" in message and "incomplete browser startup" in message
    assert "does not prove the app is closed" in message
    assert "lop browser install" not in message


@pytest.mark.asyncio
async def test_rejected_key_names_the_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    publish(tmp_path)
    client = _client_with_transport(
        tmp_path, monkeypatch, lambda _request: httpx.Response(401, json={})
    )
    with pytest.raises(BridgeUnreachable, match="restart the app"):
        await client.call("status", {})


@pytest.mark.asyncio
async def test_a_malformed_envelope_is_not_silently_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish(tmp_path)
    client = _client_with_transport(
        tmp_path, monkeypatch, lambda _request: httpx.Response(200, json={"nonsense": True})
    )
    with pytest.raises(BridgeUnreachable, match="invalid response"):
        await client.call("status", {})


@pytest.mark.asyncio
async def test_a_timeout_after_connect_names_the_app_not_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish(tmp_path)

    def hang(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read deadline")

    client = _client_with_transport(tmp_path, monkeypatch, hang)
    with pytest.raises(BridgeUnreachable) as excinfo:
        await client.call("goto", {"url": "https://example.com"})
    message = str(excinfo.value)
    assert "accepted 'goto' but did not answer" in message
    assert "unreachable" not in message
    assert "check the app's browser tab" in message


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", ["401", "409", "connect", "health"])
async def test_modern_ui_retries_only_changed_record_predelivery_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    first = publish(tmp_path, instance_id="instance-a")
    counts = {"post": 0, "get": 0}
    generation = "instance-a"

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal generation
        if request.method == "GET":
            counts["get"] += 1
            if refusal == "health" and counts["get"] == 1:
                generation = "instance-b"
                publish(tmp_path, instance_id=generation)
            return httpx.Response(
                200, json={"host": "ui", "pid": first.pid, "instance_id": generation}
            )
        counts["post"] += 1
        assert request.headers["X-UI-Browser-Instance"] == generation
        if counts["post"] == 1 and refusal != "health":
            generation = "instance-b"
            publish(tmp_path, instance_id=generation)
            if refusal == "connect":
                raise httpx.ConnectError("connection refused")
            if refusal == "409":
                return httpx.Response(409, json={"detail": "host instance changed"})
            return httpx.Response(401, json={})
        body = json.loads(request.content)
        return httpx.Response(
            200, json={"id": body["id"], "ok": True, "result": {"generation": generation}}
        )

    client = _client_with_transport(tmp_path, monkeypatch, handler)
    assert await client.call("open", {"url": "https://example.test"}) == {
        "generation": "instance-b"
    }
    assert counts == {"get": 2, "post": 1 if refusal == "health" else 2}


@pytest.mark.asyncio
async def test_a_vanished_record_on_reread_reraises_without_a_second_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pre-delivery failure whose replacement record is GONE must re-raise.

    Regression (round 4, R4-1): the retry's guard was rewritten as
    ``changed = replacement is None or identity(replacement) != identity(current)``
    with ``if not changed: raise``, which INVERTED the ``None`` case — a record
    that vanished on the re-read was treated as ``changed`` and dispatched with
    ``None``, so the client raised ``AttributeError`` instead of the typed
    ``HostPreDeliveryFailure``. An absent record means "nothing new to try": it
    must re-raise the pre-delivery refusal and send NO second command.
    """
    publish(tmp_path, instance_id="instance-a")
    posts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal posts
        if request.method == "GET":
            return httpx.Response(
                200, json={"host": "ui", "pid": os.getpid(), "instance_id": "instance-a"}
            )
        posts += 1
        return httpx.Response(401, json={})

    client = _client_with_transport(tmp_path, monkeypatch, handler)
    # The record is present for the first attempt and GONE for the retry's
    # re-read — the exact shape of the app quitting mid-call.
    real_read = client._read
    reads = 0

    def read_once_then_none() -> Any:
        nonlocal reads
        reads += 1
        return real_read() if reads == 1 else None

    monkeypatch.setattr(client, "_read", read_once_then_none)
    with pytest.raises(HostPreDeliveryFailure):
        await client.call("open", {"url": "https://example.test"})
    assert posts == 1, "a vanished record must not dispatch a second command"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", [httpx.ReadTimeout, httpx.WriteTimeout, httpx.RemoteProtocolError, httpx.ReadError]
)
async def test_modern_ui_never_replays_ambiguous_action_even_after_record_rotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: type[httpx.RequestError]
) -> None:
    current = publish(tmp_path, instance_id="instance-a")
    posts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal posts
        if request.method == "GET":
            return httpx.Response(
                200, json={"host": "ui", "pid": current.pid, "instance_id": "instance-a"}
            )
        posts += 1
        publish(tmp_path, instance_id="instance-b")
        raise failure("after possible side effect")

    client = _client_with_transport(tmp_path, monkeypatch, handler)
    with pytest.raises(BridgeUnreachable):
        await client.call("open", {"url": "https://example.test"})
    assert posts == 1


@pytest.mark.asyncio
async def test_call_once_refuses_when_the_shared_deadline_is_already_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CR2: only the REMAINING allowance is passed into each stage.

    The one monotonic deadline is shared across health, the initial delivery and
    a pre-delivery rediscovery. `call_once` therefore refuses, without sending,
    when the deadline it is handed is already in the past — which is what stops
    a retry from receiving a fresh full budget (the defect CR2 names). Pinned
    deterministically on the injected deadline rather than on wall-clock sleeps.
    """
    publish(tmp_path, instance_id="instance-a")
    posts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal posts
        posts += 1
        pytest.fail("a spent deadline must refuse before dispatch")

    client = _client_with_transport(tmp_path, monkeypatch, handler)
    current = client._read()
    assert current is not None
    # A deadline in the past: remaining allowance is spent.
    past = asyncio.get_running_loop().time() - 1.0
    with pytest.raises((TimeoutError, BridgeUnreachable)):
        await client.call_once(current, "open", {"url": "https://x.test"}, deadline=past)
    assert posts == 0, "a spent shared deadline must refuse before any dispatch"


@pytest.mark.asyncio
async def test_modern_ui_changed_instance_never_sends_command_to_wrong_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    current = publish(tmp_path, instance_id="expected-instance")
    posts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal posts
        if request.method == "GET":
            return httpx.Response(
                200, json={"host": "ui", "pid": current.pid, "instance_id": "wrong-instance"}
            )
        posts += 1
        pytest.fail("command dispatched despite health identity mismatch")

    client = _client_with_transport(tmp_path, monkeypatch, handler)
    with pytest.raises(BridgeUnreachable, match="no command was sent"):
        await client.call("open", {"url": "https://example.test"})
    assert posts == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("beyond", [False, True])
async def test_public_retry_is_clamped_to_the_shared_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, beyond: bool
) -> None:
    """CR2 at the PUBLIC entry, deterministically.

    A pre-delivery refusal must re-enter the transport with the REMAINDER of one
    deadline, never a renewed full budget; and when the allowance is spent the
    rediscovery must dispatch NOTHING.

    HOW IT IS DETERMINISTIC: this test does not sleep and does not mutate the real
    event loop. It installs a proxy in place of `asyncio` in BOTH browser modules
    whose `get_running_loop().time()` is the REAL time plus a controlled offset,
    while `asyncio.timeout` delegates to the REAL `asyncio.timeout` (a generous
    real outer budget that never fires). The offset therefore moves only the
    module's own deadline ARITHMETIC — the thing under test — with no wall-clock
    race.

      * `beyond=False`: after the first 401 the record is rotated AND the offset
        is advanced to leave a small remainder; the replacement attempt is
        clamped to that remainder (its health and POST httpx timeouts are both
        captured, and both are strictly smaller than the first attempt's).
      * `beyond=True`: the offset is advanced PAST the deadline; the replacement
        preflight computes a non-positive allowance and refuses — ZERO second
        health/POST.
    """
    from local_operator.browser_bridge import backend as bridge_backend
    from local_operator.ui_browser import backend as ui_backend

    BUDGET = 10.0
    state_box = {"offset": 0.0}

    class _Clock:
        def time(self) -> float:
            return asyncio.get_running_loop().time() + state_box["offset"]

        def __getattr__(self, name: str) -> Any:  # any other loop API is real
            return getattr(asyncio.get_running_loop(), name)

    class _AsyncioProxy:
        def __getattr__(self, name: str) -> Any:
            return getattr(asyncio, name)

        def get_running_loop(self) -> Any:
            return _Clock()

    proxy = _AsyncioProxy()
    monkeypatch.setattr(ui_backend, "asyncio", proxy)
    monkeypatch.setattr(bridge_backend, "asyncio", proxy)

    publish(tmp_path, instance_id="instance-a")
    gets = 0
    posts = 0
    timeouts: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal gets, posts
        if request.method == "GET":
            gets += 1
            cur = state.read(tmp_path)
            assert cur is not None
            return httpx.Response(
                200, json={"host": "ui", "pid": cur.pid, "instance_id": cur.instance_id}
            )
        posts += 1
        # Rotate the record on the FIRST delivery so the pre-delivery rediscovery
        # is selected, and move the controlled clock:
        if posts == 1:
            publish(tmp_path, instance_id="instance-b")
            state_box["offset"] = BUDGET + 1.0 if beyond else BUDGET - 1.0
            return httpx.Response(401, json={})
        body = json.loads(request.content)
        return httpx.Response(
            200, json={"id": body["id"], "ok": True, "result": {"replaced": True}}
        )

    real_async_client = httpx.AsyncClient

    def fake_async_client(**kwargs: Any) -> httpx.AsyncClient:
        timeouts.append(kwargs.get("timeout"))
        kwargs["transport"] = httpx.MockTransport(handler)  # type: ignore[arg-type]
        return real_async_client(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "AsyncClient", fake_async_client)
    client = backend.UiHostClient(tmp_path)
    client.timeout_for = lambda method, params: BUDGET  # type: ignore[assignment]

    if beyond:
        with pytest.raises(BridgeUnreachable):
            await client.call("open", {"url": "https://example.test"})
        assert (gets, posts) == (1, 1), "a spent budget forbids a second health or POST"
        assert len(timeouts) == 2
        return
    assert await client.call("open", {"url": "https://example.test"}) == {"replaced": True}
    # Remainder case: attempt1 health + POST, then attempt2 health + POST.
    assert (gets, posts) == (2, 2), "a changed-record refusal redispatches exactly once"
    assert len(timeouts) == 4, "two attempts x (health, post)"
    assert timeouts[2] > 0 and timeouts[3] > 0
    assert (
        timeouts[2] < timeouts[0] and timeouts[3] < timeouts[1]
    ), "the retry is clamped to the REMAINDER, never a renewed full budget"


@pytest.mark.asyncio
async def test_modern_ui_delayed_timeout_after_delivery_never_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An action that may have been DELIVERED, then a record rotation, then a
    delay past the budget: exactly ONE dispatch, no replay.

    Distinct from the immediate-transport-failure test above: here the POST is
    accepted by the transport but its response is DELAYED past the outer budget,
    and the record rotates before the retry branch could run. The outer
    `asyncio.timeout` must fire first and land as `BridgeUnreachable` with the
    transport never sending a second request — the pre-delivery retry branch is
    reachability to only a `HostPreDeliveryFailure`, which a post-send stall can
    never produce.
    """
    publish(tmp_path, instance_id="instance-a")
    posts = 0
    operation_timeout: asyncio.Timeout | None = None
    real_timeout = asyncio.timeout

    def timeout_after_delivery(delay: float | None) -> asyncio.Timeout:
        nonlocal operation_timeout
        if operation_timeout is None:
            # Capture the operation's outer context, but arm it only after POST
            # arrives. A tiny wall-clock budget can expire during healthy preflight
            # on a busy runner, never reaching the delivered-action state we test.
            operation_timeout = real_timeout(None)
            return operation_timeout
        # Health probes retain their real contexts; only the operation's expiry
        # is driven by the delivery handshake rather than runner scheduling.
        return real_timeout(delay)

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal posts
        if request.method == "GET":
            return httpx.Response(
                200, json={"host": "ui", "pid": os.getpid(), "instance_id": "instance-a"}
            )
        posts += 1
        # A second incarnation is advertised while our request is in flight.
        publish(tmp_path, instance_id="instance-b")
        assert operation_timeout is not None
        operation_timeout.reschedule(asyncio.get_running_loop().time())
        # Withhold the response until the real outer timeout cancels this POST.
        # No sleep or enlarged budget can accidentally buy a pre-delivery pass.
        await asyncio.Event().wait()
        raise AssertionError("the delivered POST must be cancelled by the outer timeout")

    client = _client_with_transport(tmp_path, monkeypatch, handler)
    monkeypatch.setattr(asyncio, "timeout", timeout_after_delivery)
    with pytest.raises(BridgeUnreachable):
        await client.call("open", {"url": "https://example.test"})
    assert operation_timeout is not None and operation_timeout.expired()
    assert posts == 1, "a possibly-delivered action is never replayed after a record rotation"


# --- availability and the /health acquittal, against a real listener ----------


class _Health(BaseHTTPRequestHandler):
    #: Read through the CLASS on every request, so a test can change what the
    #: listener claims without restarting it (the pid/host assertions below
    #: depend on exactly that).
    body: dict[str, Any] = {}

    def do_GET(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler's API
        payload = json.dumps(_Health.body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Silence the stdlib access log so the suite stays readable."""


def _listener(body: dict[str, Any]) -> tuple[HTTPServer, int]:
    _Health.body = body
    server = HTTPServer(("127.0.0.1", 0), _Health)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "advertised_instance, reachable", [("instance-a", True), ("instance-b", False)]
)
async def test_fresh_modern_record_requires_real_health_generation_match(
    tmp_path: Path, advertised_instance: str, reachable: bool
) -> None:
    server, port = _listener({"host": "ui", "pid": os.getpid(), "instance_id": "instance-a"})
    try:
        publish(tmp_path, port=port, instance_id=advertised_instance)
        assert await backend.ui_browser_reachable(tmp_path) is reachable
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_real_ui_transport_rotates_once_before_delivery_without_duplicate_side_effect(
    tmp_path: Path,
) -> None:
    """Real HTTP/key/header path; only the page dispatcher is synthetic."""
    facts: dict[str, Any] = {"instance": "instance-a", "gets": 0, "posts": 0, "effects": 0}

    class RpcHandler(BaseHTTPRequestHandler):
        def reply(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802 - stdlib hook
            facts["gets"] += 1
            self.reply(200, {"host": "ui", "pid": os.getpid(), "instance_id": facts["instance"]})

        def do_POST(self) -> None:  # noqa: N802 - stdlib hook
            facts["posts"] += 1
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if facts["posts"] == 1:
                facts["instance"] = "instance-b"
                publish(tmp_path, port=server.server_address[1], instance_id="instance-b")
                self.reply(401, {})
                return
            assert self.headers["X-UI-Browser-Instance"] == "instance-b"
            record = state.read(tmp_path)
            assert record is not None
            assert self.headers["X-Bridge-Key"] == record.session_key
            facts["effects"] += 1
            body = json.loads(raw)
            self.reply(200, {"id": body["id"], "ok": True, "result": {"created": True}})

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), RpcHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        publish(tmp_path, port=server.server_address[1], instance_id="instance-a")
        result = await backend.UiHostClient(tmp_path).call("open", {"url": "https://example.test"})
        assert result == {"created": True}
        assert facts == {"instance": "instance-b", "gets": 2, "posts": 2, "effects": 1}
        print(
            "real UI transport: health=2, POST=2, first=401/pre-delivery, "
            "second=200/created, side_effects=1"
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        assert not thread.is_alive()


@pytest.mark.asyncio
async def test_reachability_matrix(tmp_path: Path) -> None:
    # ABSENT: nothing to acquit, and no probe is attempted (no listener exists).
    assert await backend.ui_browser_reachable(tmp_path) is False
    assert backend.ui_browser_available(tmp_path) is False
    assert backend.ui_browser_advertisable(tmp_path) is False

    server, port = _listener({"host": "ui", "proto": PROTO_VERSION, "pid": os.getpid()})
    try:
        # FRESH is a definite yes and costs no probe: point the record at a dead
        # socket and it must still answer True.
        publish(tmp_path, port=1)
        assert await backend.ui_browser_reachable(tmp_path) is True

        # STALE + a listener that reports our own pid: acquitted by the probe.
        stale = state.read(tmp_path)
        assert stale is not None
        stale.port = port
        stale.heartbeat_at = 0.0
        state.state_path(tmp_path).write_text(stale.model_dump_json())
        assert state.liveness(tmp_path)[0] is state.Liveness.STALE
        assert await backend.ui_browser_reachable(tmp_path) is True

        # STALE + a listener answering for a DIFFERENT process: a recycled port
        # must not be acquitted as this host.
        stale.pid = os.getpid()
        state.state_path(tmp_path).write_text(stale.model_dump_json())
        _Health.body = {"host": "ui", "proto": PROTO_VERSION, "pid": os.getpid() + 1}
        assert await backend.ui_browser_reachable(tmp_path) is False

        # STALE + a listener that is not this host at all (e.g. the bridge's
        # daemon on a recycled port): the `host` field is what separates them.
        _Health.body = {"host": "extension", "proto": PROTO_VERSION, "pid": os.getpid()}
        assert await backend.ui_browser_reachable(tmp_path) is False

        # STALE + a listener answering for us but at a skewed proto: still
        # reachable, because the typed proto_mismatch is the honest answer.
        _Health.body = {"host": "ui", "proto": PROTO_VERSION + 1, "pid": os.getpid()}
        assert await backend.ui_browser_reachable(tmp_path) is True
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_client_reads_the_ui_namespace_and_not_the_bridge_one(tmp_path: Path) -> None:
    """The two hosts' records are separate namespaces, and the client knows it.

    A valid bridge record in the SAME root must not be readable as the UI host:
    otherwise a session would treat a running daemon's port and key as the
    desktop app's and dial the wrong process with the wrong credential.
    """
    from local_operator.browser_bridge import state as bridge_state

    bridge_state.publish(
        bridge_state.BridgeState(
            pid=os.getpid(),
            port=4099,
            session_key=secrets.token_hex(24),
            proto=PROTO_VERSION,
            extension_connected=True,
        ),
        tmp_path,
    )
    assert backend.ui_browser_available(tmp_path) is False
    client = backend.UiHostClient(tmp_path)
    assert client.host == "ui"
    with pytest.raises(BridgeUnreachable, match="unavailable"):
        await client.call("status", {})


# --- the UI host's voice, and the extension's, side by side -------------------


def _error(code: ErrorCode, data: dict[str, Any] | None = None) -> BridgeError:
    return BridgeError(code, "detail", data or {})


@pytest.mark.parametrize(
    ("code", "data", "must", "forbidden"),
    [
        (
            ErrorCode.EXTENSION_DISCONNECTED,
            {},
            ("no browser tab attached", "open a browser tab in the app"),
            ("chrome://extensions", "lop browser install"),
        ),
        (
            ErrorCode.EXTENSION_UNRESPONSIVE,
            {},
            ("restart the desktop app",),
            ("chrome://extensions", "browser extension"),
        ),
        (
            ErrorCode.PROTO_MISMATCH,
            {},
            ("different bridge protocol", "desktop app or Local Operator"),
            ("browser extension",),
        ),
        (
            ErrorCode.PROTO_MISMATCH,
            {"proto": 2},
            ("speaks bridge protocol 2", "this Local Operator speaks 1"),
            ("browser extension",),
        ),
        (
            ErrorCode.ORIGIN_DENIED,
            {"origin": "https://example.com"},
            ("desktop app's browser tab", "Do not retry"),
            ("extension popup",),
        ),
        (
            ErrorCode.ORIGIN_PROMPT_PENDING,
            {},
            ("Local Operator desktop app is waiting",),
            ("extension popup",),
        ),
        (
            ErrorCode.ORIGIN_NOT_ALLOWED,
            {"origin": "https://example.com", "url": "https://example.com/page"},
            ("desktop app's browser tab", "action='request_access'"),
            ("extension popup",),
        ),
        (
            ErrorCode.INTERNAL,
            {"stalled": "read"},
            ("restart the Local Operator desktop app",),
            ("chrome://extensions",),
        ),
    ],
    ids=[
        "no-tab",
        "unresponsive",
        "proto-mismatch-static",
        "proto-mismatch-numbered",
        "origin-denied",
        "prompt-pending",
        "origin-not-allowed",
        "stalled",
    ],
)
def test_ui_host_copy_never_sends_the_user_to_the_extension(
    code: ErrorCode, data: dict[str, Any], must: tuple[str, ...], forbidden: tuple[str, ...]
) -> None:
    """Every code whose REMEDY is a process must name the app, not the extension.

    Naming chrome://extensions to the user of a desktop app (or telling them to
    run `lop browser install`) sends them somewhere that cannot fix anything —
    which is why this table is per host rather than one set of sentences.
    """
    rendered = format_error(_error(code, data), action="open", host="ui")
    for fragment in must:
        assert fragment in rendered, rendered
    for fragment in forbidden:
        assert fragment not in rendered, rendered


# The origin_not_allowed hint exactly as an app WITHOUT ``opens_on_approval``
# renders it. Pinned as a literal (not "flag off == default") so a change to the
# old text cannot hide behind both sides moving together.
_UI_NOT_ALLOWED_LEGACY = (
    "site https://example.com is not allowed yet. Call browser "
    "action='request_access' url=https://example.com/login?next=%2Fhome to raise the "
    "approval prompt, then NOTIFY THE USER (via the ask tool or a message) to approve "
    "it in the Local Operator desktop app's browser tab — the popup badge alone is not "
    "reliably seen — and only then action='await_access' "
    "url=https://example.com/login?next=%2Fhome to wait for the decision."
)


def test_origin_not_allowed_without_opens_on_approval_is_unchanged() -> None:
    data = {"origin": "https://example.com", "url": "https://example.com/login?next=%2Fhome"}
    rendered = format_error(_error(ErrorCode.ORIGIN_NOT_ALLOWED, data), action="open", host="ui")
    assert rendered == _UI_NOT_ALLOWED_LEGACY


def test_origin_not_allowed_with_opens_on_approval_asks_for_one_round_trip() -> None:
    """An app that opens the page on Allow lets the agent ask ONCE: approve,
    sign in in the tab that opens, reply (operator report, 2026-11-17)."""
    data = {
        "origin": "https://example.com",
        "url": "https://example.com/login?next=%2Fhome",
        "opens_on_approval": True,
    }
    rendered = format_error(_error(ErrorCode.ORIGIN_NOT_ALLOWED, data), action="open", host="ui")
    # The legacy steps survive verbatim, with the full url, ahead of the new clause.
    assert rendered.startswith(_UI_NOT_ALLOWED_LEGACY)
    assert rendered.endswith(
        " Approving opens this page in the app's Browser. If the site needs a "
        "sign-in, ask once: approve, sign in on the page that opens in the app's "
        "Browser, then reply here."
    )
    assert "sign in in" not in rendered  # U4: relayable to the operator as-is


def test_origin_not_allowed_with_opened_tab_says_approve_again_no_new_sign_in() -> None:
    """U1: the allow-once grant lapsed before the agent's open, but the page the
    operator signed in on is still open. The agent must ask for approval only,
    not a second sign-in; the url stays the agent's own (never the tab's)."""
    data = {
        "origin": "https://example.com",
        "url": "https://example.com/login?next=%2Fhome",
        "opens_on_approval": True,
        "opened_tab": True,
    }
    rendered = format_error(_error(ErrorCode.ORIGIN_NOT_ALLOWED, data), action="open", host="ui")
    assert rendered.startswith(_UI_NOT_ALLOWED_LEGACY)
    assert rendered.endswith(
        " The page from an earlier approval is still open in the app's Browser: ask the "
        "user to approve again; the page they already used comes back, so there is no "
        "need to sign in again."
    )
    assert "ask once" not in rendered


def test_opens_on_approval_is_ignored_on_the_extension_host() -> None:
    """The flag is the desktop app's; the extension opens nothing on Allow."""
    data = {"origin": "https://example.com", "url": "https://example.com/a"}
    flagged = {**data, "opens_on_approval": True, "opened_tab": True}
    assert format_error(
        _error(ErrorCode.ORIGIN_NOT_ALLOWED, flagged), action="open", host="extension"
    ) == format_error(_error(ErrorCode.ORIGIN_NOT_ALLOWED, data), action="open", host="extension")


def test_shared_codes_keep_one_spelling_for_every_host() -> None:
    """Codes with the same recovery on both hosts must not drift."""
    for code, data in (
        (ErrorCode.NAV_FAILED, {}),
        (ErrorCode.ELEMENT_NOT_FOUND, {}),
        (ErrorCode.TAB_LIMIT, {}),
        (ErrorCode.TAB_AMBIGUOUS, {}),
        (ErrorCode.BUSY, {}),
        (ErrorCode.DEBUGGER_CONFLICT, {}),
    ):
        assert format_error(_error(code, data), action="read", host="ui") == format_error(
            _error(code, data), action="read", host="extension"
        ), code


def test_tab_closed_reports_the_host_specific_stale_handle_contract() -> None:
    # The extension can invalidate a capability without closing the physical tab.
    opaque_handle = "opaque-extension-capability"
    extension_error = BridgeError(ErrorCode.TAB_CLOSED, f"stale tab {opaque_handle}", {})
    rendered = format_error(extension_error, action="read", surface=opaque_handle, host="extension")
    assert opaque_handle not in rendered
    assert rendered == (
        "This browser tab handle is no longer usable. The tab may still be open. "
        "Use 'open' with a URL to get a new tab."
    )
    desktop_error = _error(ErrorCode.TAB_CLOSED)
    for surface, label in (("ui-tab", "ui-tab"), ("", "(unknown)")):
        assert format_error(desktop_error, action="read", surface=surface, host="ui") == (
            f"browser tab {label} is gone; dropped the handle. "
            "Use 'open' with a URL to get a new tab."
        )


def test_the_extension_host_copy_is_unchanged_by_this_seam() -> None:
    """Spot checks on the sentences the extension's users already read.

    The UI variants were added as an OVERRIDE table, so the extension's table must
    render byte-identically to before — a UI feature that rewords the extension's
    errors would be a regression nobody asked for.
    """
    assert format_error(
        _error(ErrorCode.EXTENSION_DISCONNECTED), action="open", host="extension"
    ) == (
        "browser extension not connected: the bridge daemon is running but no browser is "
        "attached. Ask the user to open their browser (the extension reconnects "
        "automatically), or check the extension is enabled."
    )
    assert (
        format_error(
            _error(ErrorCode.PROTO_MISMATCH, {"proto": 2}), action="open", host="extension"
        )
        == "browser bridge protocol mismatch: update Local Operator and the browser "
        "extension, then restart the bridge daemon."
    )
    assert (
        format_error(_error(ErrorCode.ORIGIN_DENIED, {"origin": "https://x.test"}), action="open")
        == "navigation to https://x.test was denied by the user (or the permission prompt "
        "went unanswered). Do not retry the same origin; ask the user to allow it from the "
        "extension popup if it is needed."
    )


# --------------------------------------------------------------------------
# Health-probe outcome classes (the "bounded health check" false negatives).
#
# Real loopback listeners, because the claim is about wall-clock behaviour of
# the real httpx client against a real socket; a MockTransport cannot be late.
# The budget is shrunk with monkeypatch so the suite stays fast — the constant is
# read at call time, and the policy under test is relative to it.
# --------------------------------------------------------------------------

# 1.0 s, not smaller: these run on a fleet at load 50+, where the CHECKER's own
# loop is the thing that gets starved (that is the defect under test), so a tight
# budget would make the suite flake for the very reason the retry exists.
_BUDGET = 1.0


class _Host:
    """A loopback UI host whose /health behaviour is scripted per request.

    ``health_script`` is consumed one entry per GET: a float delays that response
    by that many seconds before answering with the healthy body, ``"hang"`` holds
    the connection open and never answers, and ``"until_retry"`` holds it until a
    SECOND GET arrives (so the first attempt is late by construction, whatever the
    machine load, rather than by a sleep the load can shorten or stretch). A
    ``("until_retry", s)`` step does the same and then waits ``s`` more seconds;
    scripting it for BOTH GETs makes the retry's reply late by ``s`` whichever
    handler happens to pop first (under load the first attempt's GET can reach
    the handler after the retry's). After the script runs out it answers
    instantly. ``/rpc`` always succeeds and is
    counted, so a test can prove the command was (or was not) dispatched.
    """

    #: The most recently built host, for fixtures that must observe its counters.
    current: "_Host"

    def __init__(self, *, pid: int, instance_id: str, health_script: list[Any] | None = None):
        _Host.current = self
        self.gets = 0
        self.posts = 0
        self.script = list(health_script or [])
        self.pid = pid
        self.instance_id = instance_id
        #: When set, /health answers 200 with exactly these bytes (hostile bodies).
        self.raw_health: bytes | None = None
        #: Set the moment a /health request has been RECEIVED, so a test can act
        #: only once the GET is provably in flight rather than guessing with a timer.
        self.received = threading.Event()
        #: When set, the reply to a /health request is withheld until it is set.
        self.hold_reply: threading.Event | None = None
        self._release = threading.Event()
        host = self

        class Handler(BaseHTTPRequestHandler):
            def _reply(self, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except OSError:  # the client already gave up on a slow first attempt
                    pass

            def do_GET(self) -> None:  # noqa: N802
                host.gets += 1
                host.received.set()
                if host.hold_reply is not None:
                    host.hold_reply.wait(timeout=10)
                if host.raw_health is not None:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(host.raw_health)))
                    self.end_headers()
                    try:
                        self.wfile.write(host.raw_health)
                    except OSError:
                        pass
                    return
                step = host.script.pop(0) if host.script else 0.0
                if step == "hang":
                    host._release.wait(timeout=10)
                    return
                if isinstance(step, tuple):
                    step, after = step
                else:
                    after = 0.0
                if step == "until_retry":
                    deadline = time.monotonic() + 10
                    while host.gets < 2 and time.monotonic() < deadline:
                        time.sleep(0.01)
                    step = after
                if step:
                    time.sleep(float(step))
                self._reply({"host": "ui", "pid": host.pid, "instance_id": host.instance_id})

            def do_POST(self) -> None:  # noqa: N802
                host.posts += 1
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self._reply({"id": body["id"], "ok": True, "result": {"dispatched": True}})

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._release.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def short_first_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Abandon ONLY the first /health attempt, once the host has provably received it.

    The retry tests must not depend on how loaded the machine is (this fleet runs
    at load 50+, which starves the checker — the very defect under test). A timer
    shorter than the first request's arrival raced the host and sometimes cut the
    first attempt BEFORE any GET landed, so the held "late" reply was then served
    to the retry. Instead the first attempt runs for real, and is abandoned as a
    TIMEOUT only after ``_Host.current.gets >= 1`` — i.e. the host is holding that
    reply — while the retry gets the real, generous budget. The listener and the
    httpx client stay real; only the first attempt's clock is replaced.
    """
    monkeypatch.setattr(backend, "HEALTH_PROBE_TIMEOUT_S", 5.0)
    real = backend._probe_once
    seen = {"n": 0}

    async def probe_once(current: Any, budget: float) -> Any:
        seen["n"] += 1
        if seen["n"] > 1:
            return await real(current, budget)
        task = asyncio.ensure_future(real(current, budget))
        deadline = time.monotonic() + 5.0
        while _Host.current.gets < 1 and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return backend.HealthVerdict.TIMEOUT, "TimeoutError", ""

    monkeypatch.setattr(backend, "_probe_once", probe_once)


@pytest.fixture
def small_budget(monkeypatch: pytest.MonkeyPatch) -> float:
    # Both budgets shrink together so a hung host still costs ~2 * _BUDGET here;
    # the longer production retry budget has its own tests below.
    monkeypatch.setattr(backend, "HEALTH_PROBE_TIMEOUT_S", _BUDGET)
    monkeypatch.setattr(backend, "HEALTH_RETRY_TIMEOUT_S", _BUDGET)
    return _BUDGET


def _dead_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.asyncio
async def test_a_late_first_attempt_is_acquitted_by_exactly_one_retry(
    tmp_path: Path, short_first_attempt: None
) -> None:
    """Healthy host, first probe late (a starved checker): the command still goes."""
    host = _Host(pid=os.getpid(), instance_id="instance-a", health_script=["until_retry"])
    try:
        publish(tmp_path, port=host.port, instance_id="instance-a")
        result = await backend.UiHostClient(tmp_path).call("open", {"url": "https://example.test"})
        assert result == {"dispatched": True}
        assert (host.gets, host.posts) == (2, 1)
    finally:
        host.close()


@pytest.mark.asyncio
async def test_a_blocked_checker_loop_does_not_condemn_a_healthy_host(
    tmp_path: Path, small_budget: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mechanism itself: the CHECKER's loop is blocked past the budget.

    Measured on main (3/3 runs each): a ``time.sleep(2 * budget)`` that begins 1 ms
    or 5 ms after the GET is issued condemns a healthy, instant host; a block that
    begins only once the request has reached the host does NOT (the reply is already
    queued and is read first when the loop wakes), and neither does one run via
    ``call_soon``. So the discriminating shape is "the block begins before the
    request lands". A fixed timer cannot guarantee that on a loaded box (the loop
    can run it late), so the test asserts the shape it needs — the host had not yet
    received the request when the block started — and retries a trial whose block
    landed late rather than letting it pass without exercising the retry. A trial
    that DID land early must succeed, with exactly one retry.
    """
    real_get = httpx.AsyncClient.get
    trial: dict[str, Any] = {"gets": 0, "pre_request": False, "host": None}

    def block() -> None:
        trial["pre_request"] = not trial["host"].received.is_set()
        time.sleep(_BUDGET * 2)

    async def get_then_block(self: httpx.AsyncClient, url: Any, **kwargs: Any) -> Any:
        if str(url).endswith("/health"):
            trial["gets"] += 1
            if trial["gets"] == 1:
                asyncio.get_running_loop().call_later(0.001, block)
        return await real_get(self, url, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "get", get_then_block)
    for attempt in range(6):
        host = _Host(pid=os.getpid(), instance_id="instance-a")
        trial.update(gets=0, pre_request=False, host=host)
        try:
            publish(tmp_path / str(attempt), port=host.port, instance_id="instance-a")
            result = await backend.UiHostClient(tmp_path / str(attempt)).call(
                "open", {"url": "https://example.test"}
            )
        finally:
            host.close()
        assert result == {"dispatched": True}, "a healthy host must never be condemned"
        if trial["pre_request"]:
            assert trial["gets"] == 2, "the block expired attempt 1; the retry acquitted"
            return
    pytest.fail("the block never landed before the request in 6 trials; cannot discriminate")


@pytest.mark.asyncio
async def test_an_unresponsive_live_host_gets_the_overloaded_copy_not_unavailable(
    tmp_path: Path, small_budget: float, caplog: pytest.LogCaptureFixture
) -> None:
    host = _Host(pid=os.getpid(), instance_id="instance-a", health_script=["hang", "hang"])
    try:
        record = publish(tmp_path, port=host.port, instance_id="instance-a")
        started = time.monotonic()
        with caplog.at_level(logging.WARNING, logger=backend.__name__):
            with pytest.raises(HostPreDeliveryFailure) as excinfo:
                await backend.UiHostClient(tmp_path).call("open", {"url": "https://example.test"})
        elapsed = time.monotonic() - started
        message = str(excinfo.value)
        assert "unavailable" not in message
        assert f"published (pid {os.getpid()}, port {host.port})" in message
        assert "did not answer the bounded health check" in message
        assert "over 2 attempts" in message
        assert "retry the same command; no command was sent" in message
        assert host.posts == 0 and host.gets == 2
        # 2 budgets + backoff, plus the rediscovery path (which re-reads the same
        # record and so does not probe again) and scheduling slack.
        assert elapsed < 2 * _BUDGET + backend.HEALTH_RETRY_BACKOFF_S + 0.6

        lines = [
            r.getMessage() for r in caplog.records if "ui_host_health_probe_failed" in r.message
        ]
        assert len(lines) == 1, lines
        line = lines[0]
        for field in (
            "site=preflight",
            "outcome=timeout",
            f"pid={os.getpid()}",
            f"port={host.port}",
            "instance_id=instance-a",
            f"generation={record.started_at}",
            f"budget_s={_BUDGET:.3f}",
            "elapsed_s=",
            "attempts=2",
            "loop_lag_ms=",
            "error=",
            "pid_alive=True",
        ):
            assert field in line, (field, line)
        assert record.session_key not in line
    finally:
        host.close()


@pytest.mark.asyncio
async def test_no_published_record_is_the_absence_message_and_issues_no_get(
    tmp_path: Path, small_budget: float
) -> None:
    host = _Host(pid=os.getpid(), instance_id="instance-a")
    try:
        with pytest.raises(BridgeUnreachable) as excinfo:
            await backend.UiHostClient(tmp_path).call("open", {})
        assert not isinstance(excinfo.value, HostPreDeliveryFailure)
        assert str(excinfo.value) == HOST_COPY[HOST_UI].no_state
        assert host.gets == 0
    finally:
        host.close()


@pytest.mark.asyncio
async def test_a_refused_port_with_a_live_pid_fails_fast_with_one_attempt(
    tmp_path: Path, small_budget: float, caplog: pytest.LogCaptureFixture
) -> None:
    port = _dead_port()
    publish(tmp_path, port=port, instance_id="instance-a")
    started = time.monotonic()
    with caplog.at_level(logging.WARNING, logger=backend.__name__):
        with pytest.raises(HostPreDeliveryFailure) as excinfo:
            await backend.UiHostClient(tmp_path).call("open", {})
    # Structural first (one attempt, no retry); the clock is only a coarse backstop.
    assert time.monotonic() - started < _BUDGET, "a dead socket must not wait out a budget"
    message = str(excinfo.value)
    assert f"no longer answering at 127.0.0.1:{port}" in message
    assert "re-open it" in message and "no command was sent" in message.lower()
    assert "did not answer the bounded" not in message
    line = next(
        r.getMessage() for r in caplog.records if "ui_host_health_probe_failed" in r.message
    )
    assert "outcome=refused" in line and "attempts=1" in line


@pytest.mark.asyncio
async def test_a_recycled_generation_is_named_and_never_retried(
    tmp_path: Path, small_budget: float
) -> None:
    host = _Host(pid=os.getpid(), instance_id="instance-other")
    try:
        publish(tmp_path, port=host.port, instance_id="instance-a")
        with pytest.raises(HostPreDeliveryFailure) as excinfo:
            await backend.UiHostClient(tmp_path).call("open", {})
        message = str(excinfo.value)
        assert "is not the published desktop browser host generation" in message
        assert "unavailable" not in message and "no command was sent" in message
        assert (host.gets, host.posts) == (1, 0)
    finally:
        host.close()


@pytest.mark.asyncio
async def test_the_retry_never_extends_past_the_callers_deadline(
    tmp_path: Path, small_budget: float
) -> None:
    host = _Host(pid=os.getpid(), instance_id="instance-a", health_script=["hang", "hang"])
    try:
        current = publish(tmp_path, port=host.port, instance_id="instance-a")
        client = backend.UiHostClient(tmp_path)
        loop = asyncio.get_running_loop()
        allowance = _BUDGET * 1.4  # room for one full attempt and a sliver of a second
        started = time.monotonic()
        with pytest.raises(HostPreDeliveryFailure):
            await client.preflight(current, deadline=loop.time() + allowance)
        assert time.monotonic() - started < allowance + 0.5
        assert host.gets <= 2
    finally:
        host.close()


@pytest.mark.asyncio
async def test_a_retry_with_no_allowance_left_sends_no_second_get(
    tmp_path: Path, small_budget: float
) -> None:
    host = _Host(pid=os.getpid(), instance_id="instance-a", health_script=["hang"])
    try:
        current = publish(tmp_path, port=host.port, instance_id="instance-a")
        loop = asyncio.get_running_loop()
        with pytest.raises(HostPreDeliveryFailure):
            # The whole allowance is smaller than one budget: the first attempt
            # consumes it, so the retry has nothing left and must not run.
            await backend.UiHostClient(tmp_path).preflight(
                current, deadline=loop.time() + _BUDGET * 0.5
            )
        # <= 1, not == 1: on a starved machine the allowance can be gone before the
        # first GET is even written. The invariant is that there is never a second.
        assert host.gets <= 1
    finally:
        host.close()


@pytest.mark.asyncio
async def test_reachability_acquits_a_healthy_fresh_record_and_a_dead_listener_stays_false_fast(
    tmp_path: Path, small_budget: float
) -> None:
    """Reachability is single-attempt (see test_reachability_makes_one_attempt_only);
    the starved-checker retry lives in preflight, so here only the two definite
    answers are pinned: healthy -> True in one GET, dead -> False without a wait."""
    host = _Host(pid=os.getpid(), instance_id="instance-a")
    try:
        publish(tmp_path, port=host.port, instance_id="instance-a")
        assert state.liveness(tmp_path)[0] is state.Liveness.FRESH
        assert await backend.ui_browser_reachable(tmp_path) is True
        assert host.gets == 1
    finally:
        host.close()

    publish(tmp_path, port=_dead_port(), instance_id="instance-a")
    started = time.monotonic()
    assert await backend.ui_browser_reachable(tmp_path) is False
    assert time.monotonic() - started < _BUDGET


@pytest.mark.asyncio
async def test_a_healthy_host_costs_exactly_one_get_and_logs_nothing(
    tmp_path: Path, small_budget: float, caplog: pytest.LogCaptureFixture
) -> None:
    host = _Host(pid=os.getpid(), instance_id="instance-a")
    try:
        publish(tmp_path, port=host.port, instance_id="instance-a")
        with caplog.at_level(logging.DEBUG, logger=backend.__name__):
            await backend.UiHostClient(tmp_path).call("open", {})
        assert (host.gets, host.posts) == (1, 1)
        assert not [r for r in caplog.records if r.name == backend.__name__]
    finally:
        host.close()


# --------------------------------------------------------------------------
# Remediation round 1: hostile bodies, bounded detail, single-attempt
# reachability, rotation abandon, deadline-accurate copy, no-retry coverage.
# --------------------------------------------------------------------------

#: Bodies a hostile or buggy listener on a recycled port can serve. Every one must
#: be a BAD_RESPONSE/MISMATCH verdict — the probe may never raise on host bytes.
_HOSTILE_BODIES = {
    "pid_infinity_literal": b'{"host":"ui","pid":1e999,"instance_id":"instance-a"}',
    "pid_negative_infinity": b'{"host":"ui","pid":-1e999,"instance_id":"instance-a"}',
    "pid_nan_literal": b'{"host":"ui","pid":NaN,"instance_id":"instance-a"}',
    "pid_list": b'{"host":"ui","pid":[1],"instance_id":"instance-a"}',
    "pid_dict": b'{"host":"ui","pid":{"a":1},"instance_id":"instance-a"}',
    "pid_string": b'{"host":"ui","pid":"abc","instance_id":"instance-a"}',
    "pid_null": b'{"host":"ui","pid":null,"instance_id":"instance-a"}',
    "pid_huge_int": b'{"host":"ui","pid":' + b"9" * 5000 + b',"instance_id":"instance-a"}',
    "pid_big_int": b'{"host":"ui","pid":' + b"9" * 400 + b',"instance_id":"instance-a"}',
    "body_list": b"[1, 2, 3]",
    "body_string": b'"ui"',
    "body_null": b"null",
    "body_number": b"42",
    "body_not_json": b"<html>not json</html>",
    "body_invalid_utf8": b"\xff\xfe\x00",
    "body_empty": b"",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("name", sorted(_HOSTILE_BODIES))
async def test_a_hostile_health_body_is_a_verdict_never_an_exception(
    tmp_path: Path, small_budget: float, name: str
) -> None:
    """R1/Q1: ``{"pid":1e999}`` made ``int(inf)`` raise OverflowError out of the probe.

    The old bool helper swallowed everything, so this was a regression: both the
    action-path reachability gate ("discovery must never raise") and preflight
    (which must raise the TYPED pre-delivery failure) surfaced a raw exception.
    """
    host = _Host(pid=os.getpid(), instance_id="instance-a")
    host.raw_health = _HOSTILE_BODIES[name]
    try:
        current = publish(tmp_path, port=host.port, instance_id="instance-a")
        client = backend.UiHostClient(tmp_path)
        with pytest.raises(HostPreDeliveryFailure) as excinfo:
            await client.preflight(current)
        assert "no command was sent" in str(excinfo.value)
        assert await backend.ui_browser_reachable(tmp_path) is False
        assert host.gets == 2, "one GET per site: a definite answer is never retried"
    finally:
        host.close()


@pytest.mark.asyncio
async def test_hostile_text_is_clipped_in_the_message_and_the_log(
    tmp_path: Path, small_budget: float, caplog: pytest.LogCaptureFixture
) -> None:
    """R3/Q2: a 50 KB ``host`` value must not reach the model or ``runtime.log`` whole."""
    host = _Host(pid=os.getpid(), instance_id="instance-a")
    host.raw_health = json.dumps({"host": "X" * 50_000, "pid": os.getpid()}).encode()
    try:
        current = publish(tmp_path, port=host.port, instance_id="instance-a")
        with caplog.at_level(logging.WARNING, logger=backend.__name__):
            with pytest.raises(HostPreDeliveryFailure) as excinfo:
                await backend.UiHostClient(tmp_path).preflight(current)
        message = str(excinfo.value)
        assert len(message) < 600 and "…" in message
        line = next(
            r.getMessage() for r in caplog.records if "ui_host_health_probe_failed" in r.message
        )
        assert len(line) < 800 and "…" in line
        assert "X" * 200 not in message + line
    finally:
        host.close()


@pytest.mark.asyncio
async def test_reachability_makes_one_attempt_only(tmp_path: Path, small_budget: float) -> None:
    """R4/Q3: the action-path gate has no deadline and runs before preflight.

    A silent host must cost it one budget, not two: the starved-checker retry lives
    in ``preflight``, which protects the command itself.
    """
    host = _Host(pid=os.getpid(), instance_id="instance-a", health_script=["hang", "hang"])
    try:
        publish(tmp_path, port=host.port, instance_id="instance-a")
        started = time.monotonic()
        assert await backend.ui_browser_reachable(tmp_path) is False
        elapsed = time.monotonic() - started
        assert host.gets == 1
        assert elapsed < 2 * _BUDGET, "a retry here would take ~2 budgets"
    finally:
        host.close()


@pytest.mark.asyncio
async def test_reachable_warnings_are_rate_limited_per_host_and_outcome(
    tmp_path: Path, small_budget: float, caplog: pytest.LogCaptureFixture
) -> None:
    """R6: a stale silent host must not log once per action; preflight is never limited."""
    backend._reachable_last_logged.clear()
    publish(tmp_path, port=_dead_port(), instance_id="instance-a")
    with caplog.at_level(logging.WARNING, logger=backend.__name__):
        for _ in range(3):
            assert await backend.ui_browser_reachable(tmp_path) is False
    lines = [r for r in caplog.records if "site=reachable" in r.getMessage()]
    assert len(lines) == 1


@pytest.mark.asyncio
async def test_a_retry_is_skipped_once_the_record_was_rotated(
    tmp_path: Path, small_budget: float
) -> None:
    """Q3 second case: a rotated record means `call` should probe the NEW generation.

    The old generation hangs; while its probe is stuck the app restarts and
    publishes a healthy instance-b. Burning a second full budget on instance-a only
    delays the rediscovery that `call` is about to do.
    """
    old = _Host(pid=os.getpid(), instance_id="instance-a", health_script=["hang"])
    new = _Host(pid=os.getpid(), instance_id="instance-b")
    try:
        publish(tmp_path, port=old.port, instance_id="instance-a")

        async def rotate() -> None:
            while not old.received.is_set():
                await asyncio.sleep(0.001)
            publish(tmp_path, port=new.port, instance_id="instance-b")

        rotator = asyncio.ensure_future(rotate())
        started = time.monotonic()
        result = await backend.UiHostClient(tmp_path).call("open", {"url": "https://example.test"})
        await rotator
        assert result == {"dispatched": True}
        assert old.gets == 1, "no second attempt against the replaced generation"
        assert (new.gets, new.posts) == (1, 1)
        assert time.monotonic() - started < 2 * _BUDGET
    finally:
        old.close()
        new.close()


@pytest.mark.asyncio
async def test_a_bad_response_is_never_retried(tmp_path: Path, small_budget: float) -> None:
    host = _Host(pid=os.getpid(), instance_id="instance-a")
    host.raw_health = (
        b'{"host":"ui","pid":%d,"instance_id":"instance-a","ready":false}' % os.getpid()
    )
    try:
        current = publish(tmp_path, port=host.port, instance_id="instance-a")
        with pytest.raises(HostPreDeliveryFailure) as excinfo:
            await backend.UiHostClient(tmp_path).preflight(current)
        assert "unhealthy response" in str(excinfo.value)
        assert host.gets == 1
    finally:
        host.close()


@pytest.mark.asyncio
async def test_a_timeout_whose_pid_is_gone_is_never_retried(
    tmp_path: Path, small_budget: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _Host(pid=os.getpid(), instance_id="instance-a", health_script=["hang", "hang"])
    try:
        current = publish(tmp_path, port=host.port, instance_id="instance-a")
        # The listener hangs, but the PUBLISHED pid is reported dead: nothing a
        # second GET could learn, and the copy must be the "no longer answering" one.
        monkeypatch.setattr(state, "pid_alive", lambda pid: False)
        with pytest.raises(HostPreDeliveryFailure) as excinfo:
            await backend.UiHostClient(tmp_path).preflight(current)
        assert "no longer answering" in str(excinfo.value)
        assert host.gets == 1
    finally:
        host.close()


@pytest.mark.asyncio
async def test_the_copy_is_exact_when_the_deadline_shortens_the_second_attempt(
    tmp_path: Path, small_budget: float
) -> None:
    """Q4: do not claim "within 1.0s over 2 attempts" when attempt 2 got a sliver."""
    host = _Host(pid=os.getpid(), instance_id="instance-a", health_script=["hang", "hang"])
    try:
        current = publish(tmp_path, port=host.port, instance_id="instance-a")
        loop = asyncio.get_running_loop()
        with pytest.raises(HostPreDeliveryFailure) as excinfo:
            await backend.UiHostClient(tmp_path).preflight(
                current, deadline=loop.time() + _BUDGET * 1.4
            )
        message = str(excinfo.value)
        assert "within the time allowed" in message
        assert f"within {_BUDGET:.1f}s over" not in message
    finally:
        host.close()


# --- The longer retry budget (2026-11-15 busy-machine failures) ------------------
#
# Measured: on a load-45 machine both 1.5 s attempts expired while the host
# answered in 0-1 ms, because the retry was no longer than the attempt that had
# just starved. These pin the policy: first attempt unchanged, retry longer and
# deadline-clamped, a real backoff between them, and a failure that survives the
# shared runtime.log's two-minute rotation in its own file.


@pytest.fixture
def health_log_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point log_dir() at a scratch directory so the durable failure file is ours."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    from local_operator.paths import log_dir

    return log_dir()


def _recording_timeouts(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Replace the GET with an instant TIMEOUT that records the budget it was given."""
    budgets: list[float] = []

    async def probe_once(current: Any, budget: float) -> Any:
        budgets.append(budget)
        return backend.HealthVerdict.TIMEOUT, "TimeoutError", ""

    monkeypatch.setattr(backend, "_probe_once", probe_once)
    return budgets


@pytest.mark.asyncio
async def test_a_retry_slower_than_the_first_budget_but_inside_the_retry_budget_is_healthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, health_log_dir: Path
) -> None:
    """The defect itself: an answer later than ONE first budget must still acquit.

    Under the old policy the retry also got the first budget, so a reply 1.0 s
    late to a 0.3 s retry window failed exactly as the field incidents did.
    """
    monkeypatch.setattr(backend, "HEALTH_PROBE_TIMEOUT_S", 0.3)
    # Generous on purpose: this fleet runs at load 70+, which stretches a 1.0 s
    # reply well past 4 s; the assertion is "longer than the first budget acquits".
    monkeypatch.setattr(backend, "HEALTH_RETRY_TIMEOUT_S", 20.0)
    # Order-independent (R1/Q2): a plain ["hang", 1.0] let the RETRY pop "hang"
    # whenever the 0.3 s first attempt expired before its GET reached the handler,
    # which failed 4/4 under load. Both steps wait for the second GET, then 1.0 s,
    # so the retry's reply is 1.0 s late however the two GETs are ordered.
    late = ("until_retry", 1.0)
    host = _Host(pid=os.getpid(), instance_id="instance-a", health_script=[late, late])
    try:
        current = publish(tmp_path, port=host.port, instance_id="instance-a")
        probe = await backend.probe_health(current, site="preflight")
        assert probe.ok, probe
        assert probe.attempts == 2 and host.gets == 2
        assert probe.retry_budget_s == pytest.approx(20.0)
        assert probe.elapsed_s > 1.0, "the acquitting reply came later than the first budget"
        # Healthy: nothing logged, nothing persisted.
        assert not (health_log_dir / backend.HEALTH_FAILURE_LOG_NAME).exists()
    finally:
        host.close()


@pytest.mark.asyncio
async def test_the_retry_gets_the_longer_budget_after_the_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, health_log_dir: Path
) -> None:
    budgets = _recording_timeouts(monkeypatch)
    current = publish(tmp_path, port=_dead_port(), instance_id="instance-a")
    started = time.monotonic()
    probe = await backend.probe_health(current, site="preflight")
    elapsed = time.monotonic() - started
    assert budgets == [backend.HEALTH_PROBE_TIMEOUT_S, backend.HEALTH_RETRY_TIMEOUT_S]
    assert budgets == [1.5, 5.0], "production constants changed without new measurements"
    assert probe.verdict is backend.HealthVerdict.TIMEOUT and probe.attempts == 2
    assert probe.budget_s == 1.5 and probe.retry_budget_s == 5.0 and not probe.clamped
    assert elapsed >= backend.HEALTH_RETRY_BACKOFF_S, "the backoff must actually be slept"


@pytest.mark.asyncio
async def test_the_longer_retry_budget_is_clamped_to_the_callers_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, health_log_dir: Path
) -> None:
    budgets = _recording_timeouts(monkeypatch)
    current = publish(tmp_path, port=_dead_port(), instance_id="instance-a")
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 2.0
    probe = await backend.probe_health(
        current, first_budget=1.5, deadline=deadline, site="preflight"
    )
    assert budgets[0] == 1.5
    # Whatever time is left after the (instant) first attempt and the backoff,
    # never the full 5 s: the deadline is a hard ceiling.
    assert len(budgets) == 2
    assert budgets[1] <= 2.0 - backend.HEALTH_RETRY_BACKOFF_S + 0.01
    assert budgets[1] < backend.HEALTH_RETRY_TIMEOUT_S
    assert probe.clamped and probe.retry_budget_s == budgets[1]


@pytest.mark.asyncio
async def test_a_failed_probe_is_persisted_outside_the_rotating_runtime_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, health_log_dir: Path
) -> None:
    """runtime.log rolls in ~2 minutes across the fleet; this file must keep the line."""
    _recording_timeouts(monkeypatch)
    current = publish(tmp_path, port=_dead_port(), instance_id="instance-a")
    await backend.probe_health(current, site="preflight")
    await backend.probe_health(current, site="preflight")
    path = health_log_dir / backend.HEALTH_FAILURE_LOG_NAME
    lines = path.read_text().splitlines()
    assert len(lines) == 2, lines
    for field in (
        f"pid={os.getpid()} ui_host_health_probe_failed",
        "site=preflight",
        "outcome=timeout",
        "budget_s=1.500",
        "retry_budget_s=5.000",
        "attempts=2",
        "loop_lag_ms=",
        "elapsed_s=",
    ):
        assert field in lines[0], (field, lines[0])
    assert current.session_key not in path.read_text()
    assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.asyncio
async def test_the_durable_failure_log_rolls_to_one_backup_and_never_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, health_log_dir: Path
) -> None:
    _recording_timeouts(monkeypatch)
    monkeypatch.setattr(backend, "HEALTH_FAILURE_LOG_MAX_BYTES", 10)
    current = publish(tmp_path, port=_dead_port(), instance_id="instance-a")
    await backend.probe_health(current, site="preflight")
    await backend.probe_health(current, site="preflight")
    path = health_log_dir / backend.HEALTH_FAILURE_LOG_NAME
    assert len(path.read_text().splitlines()) == 1
    assert len(path.with_name(path.name + ".1").read_text().splitlines()) == 1
    # An unwritable destination degrades to "not persisted", never to an error.
    monkeypatch.setattr("local_operator.paths.ensure_log_dir", lambda: tmp_path / "missing" / "x")
    probe = await backend.probe_health(current, site="preflight")
    assert probe.verdict is backend.HealthVerdict.TIMEOUT


def test_an_unclamped_retry_reports_the_measured_wait_not_the_first_budget(
    tmp_path: Path,
) -> None:
    """R2/Q3: with the 5 s retry, "within 1.5s over 2 attempts" understated ~7 s.

    Uses the PRODUCTION budgets (no ``HEALTH_RETRY_TIMEOUT_S = _BUDGET`` override),
    which is exactly the configuration where the first budget stopped describing
    the wait.
    """
    current = publish(tmp_path, port=_dead_port(), instance_id="instance-a")
    probe = backend.HealthProbe(
        verdict=backend.HealthVerdict.TIMEOUT,
        elapsed_s=7.02,
        attempts=2,
        budget_s=backend.HEALTH_PROBE_TIMEOUT_S,
        retry_budget_s=backend.HEALTH_RETRY_TIMEOUT_S,
        clamped=False,
    )
    message = backend._failure_copy(probe, current, None)
    assert "within 7.0s over 2 attempts" in message, message
    assert f"within {backend.HEALTH_PROBE_TIMEOUT_S:.1f}s" not in message
    # A single attempt still states its own budget (that sentence was always true).
    single = backend.HealthProbe(
        verdict=backend.HealthVerdict.TIMEOUT,
        elapsed_s=1.51,
        attempts=1,
        budget_s=backend.HEALTH_PROBE_TIMEOUT_S,
    )
    assert "within 1.5s over 1 attempt;" in backend._failure_copy(single, current, None)


def test_a_writer_that_waited_on_a_roll_appends_to_the_fresh_file_not_the_backup(
    monkeypatch: pytest.MonkeyPatch, health_log_dir: Path
) -> None:
    """R4: two writers rolling together must not rename a fresh file over the backup.

    Deterministic stand-in for the race: while this writer waits on the lock,
    "writer B" rolls the full log and starts a fresh one. This writer then holds
    a descriptor to what is now ``.1``; it must notice, reopen the path, and
    neither roll again (which would clobber B's full backup) nor append to it.
    """
    import fcntl

    monkeypatch.setattr(backend, "HEALTH_FAILURE_LOG_MAX_BYTES", 100)
    health_log_dir.mkdir(parents=True, exist_ok=True)
    path = health_log_dir / backend.HEALTH_FAILURE_LOG_NAME
    backup = path.with_name(path.name + ".1")
    full = b"x" * 200 + b"\n"
    path.write_bytes(full)
    real_flock = fcntl.flock
    rolled: list[bool] = []

    def flock(fd: int, op: int) -> None:
        if not rolled:
            rolled.append(True)
            os.replace(path, backup)  # writer B's roll ...
            path.write_bytes(b"B\n")  # ... and B's record in the fresh file
        real_flock(fd, op)

    monkeypatch.setattr(fcntl, "flock", flock)
    backend._persist_probe_failure("ui_host_health_probe_failed site=preflight")
    assert backup.read_bytes() == full, "the full backup was clobbered or appended to"
    lines = path.read_text().splitlines()
    assert lines[0] == "B" and len(lines) == 2 and "site=preflight" in lines[1], lines
