"""Cloud-only, live-only request relay. No route invokes the general command API.

The supervisor owns the run-token client and the in-process mobile daemon;
the separate session owner alone can compare and settle its pending requests.
An inherited, non-listening socket connects those two processes. In particular,
neither mobile HTTP nor the same-uid runtime discovery key can send a commit
acknowledgement. This channel carries no operator or signing capability.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
from collections.abc import Callable, Iterator
from typing import Any

from local_operator.remote_compute import runner_request_wire as wire
from local_operator.remote_compute.runner_request_wire import Refused


class _Channel:
    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.sock.setblocking(False)
        self.lock = asyncio.Lock()

    async def send(self, data: dict[str, Any]) -> None:
        raw = wire.encode(data)
        if len(raw) > wire.MAX_RESPONSE + 1024:
            raise Refused("request_too_large")
        await asyncio.get_running_loop().sock_sendall(self.sock, len(raw).to_bytes(4, "big") + raw)

    async def _read(self, size: int) -> bytes:
        result = bytearray()
        while len(result) < size:
            chunk = await asyncio.get_running_loop().sock_recv(self.sock, size - len(result))
            if not chunk:
                raise EOFError
            result.extend(chunk)
        return bytes(result)

    async def read(self) -> dict[str, Any]:
        size = int.from_bytes(await self._read(4), "big")
        if size > wire.MAX_RESPONSE + 1024:
            raise Refused("request_too_large")
        return wire.decode(await self._read(size), size)


async def serve_owner(sock: socket.socket, live: Any) -> None:
    """Run in the owning runtime. One outstanding reservation per connection.

    The runtime recomputes the comparison itself and does not apply anything
    until it receives the exact supervisor verdict on the same channel.
    """
    channel = _Channel(sock)

    async def commit(compare: dict[str, Any]) -> None:
        await channel.send({"commit": compare})
        ack = await channel.read()
        if ack != {"committed": compare["lease_id"]}:
            raise Refused("request_stale")

    try:
        while True:
            operation = await channel.read()
            try:
                ident = operation.get("id")
                if "challenge" in operation:
                    result = live.challenge(ident, operation["challenge"])
                elif "answer" in operation:
                    result = await live.answer(ident, operation["answer"], commit)
                else:
                    live.refresh(force=True)
                    if ident:
                        result = live.detail(ident, operation.get("attempt_id"))
                    else:
                        result = live.page(operation.get("cursor"))
                if len(wire.encode(result)) > wire.MAX_RESPONSE:
                    raise Refused("request_too_large")
                await channel.send({"result": result})
            except Refused as exc:
                await channel.send({"code": exc.code})
            except (EOFError, ConnectionError):
                break
            except Exception:  # Never forward handler exceptions or raw input.
                await channel.send({"code": "request_unconfirmed"})
    except (EOFError, OSError, Refused):
        pass
    finally:
        sock.close()
        live.disconnect()


class RunnerRequests:
    """Supervisor-owned routing and the single-use admission backchannel."""

    def __init__(
        self,
        *,
        session_id: str,
        generation: int,
        tunnel_version: int,
        segment_run_id: str,
        hosts: frozenset[str],
        target: Callable[[], str | None],
        control: Any,
    ) -> None:
        self.session_id = session_id
        self.generation = generation
        self.tunnel_version = tunnel_version
        self.segment_run_id = segment_run_id
        self.hosts = hosts
        self.target = target
        self.control = control
        self._channels: dict[str, _Channel] = {}

    @contextlib.contextmanager
    def child(
        self, env: dict[str, str], loop: asyncio.AbstractEventLoop, exited: asyncio.Future[int]
    ) -> Iterator[tuple[int, ...]]:
        """Pass only the child end, during direct Cloud runtime spawn (not standby)."""
        sid = env["LOP_MOBILE_CHILD_RESUME"]
        parent, child = socket.socketpair()
        with child:
            env[wire.REQUEST_FD] = str(child.fileno())
            env["LOP_CLOUD_SESSION_ID"] = self.session_id
            env["LOP_CLOUD_GENERATION"] = str(self.generation)
            try:
                yield (child.fileno(),)
                loop.call_soon_threadsafe(self.attach, sid, parent, exited)
            except BaseException:
                parent.close()
                raise
            finally:
                env.pop(wire.REQUEST_FD, None)

    def attach(self, sid: str, parent: socket.socket, exited: asyncio.Future[int]) -> None:
        old = self._channels.get(sid)
        if old:
            old.sock.close()
        channel = self._channels[sid] = _Channel(parent)

        def close(_: Any) -> None:
            if self._channels.get(sid) is channel:
                del self._channels[sid]
            parent.close()

        exited.add_done_callback(close)

    def close(self) -> None:
        for channel in self._channels.values():
            channel.sock.close()
        self._channels.clear()

    def _check_live(self, sid: str, channel: _Channel | None) -> None:
        if not channel or self.target() != sid or self._channels.get(sid) is not channel:
            raise Refused("session_not_running")
        if channel.sock.fileno() < 0 or self.control is None:
            raise Refused("relay_not_ready")

    def _scope(self, sid: str, body: dict[str, Any]) -> None:
        scope = body["admission"]["scope"]
        # Only routing facts known at bootstrap are compared here. The lease
        # owner independently checks *all* fields including login and interrupt.
        if (
            scope["daemon_session_id"] != sid
            or scope["session_id"] != self.session_id
            or scope["generation"] != self.generation
            or scope["tunnel_version"] != self.tunnel_version
            or (self.segment_run_id and scope["segment_run_id"] != self.segment_run_id)
        ):
            raise Refused("request_stale")

    async def _commit(self, sid: str, channel: _Channel, compare: dict[str, Any]) -> None:
        self._check_live(sid, channel)
        wire.check_expiry(compare)
        try:
            status, reply, _ = await self.control.post(
                "requests/commit", compare, timeout=wire.RPC_SECONDS
            )
        except Exception:
            raise Refused("request_unconfirmed") from None
        if status == 409:
            raise Refused("request_stale")
        if (
            status != 200
            or not isinstance(reply, dict)
            or reply.get("ok") is not True
            or reply
            != {
                "ok": True,
                "lease_id": compare["lease_id"],
                "attempt_id": compare["attempt_id"],
                "expires_at_ms": compare["expires_at_ms"],
            }
            or type(reply.get("expires_at_ms")) is not int
        ):
            raise Refused("request_unconfirmed")
        self._check_live(sid, channel)
        wire.check_expiry(compare)

    async def dispatch(self, sid: str, operation: dict[str, Any]) -> dict[str, Any]:
        channel = self._channels.get(sid)
        self._check_live(sid, channel)
        assert channel is not None
        compare = None
        if challenge := operation.get("challenge"):
            wire.validate(challenge, challenge=True)
            self._scope(sid, challenge)
        if body := operation.get("answer"):
            wire.validate(body)
            self._scope(sid, body)
            # Do not commit (or even hash input) before the live owner has
            # independently classified it as an ordinary, non-secret gesture.
        async with channel.lock:
            self._check_live(sid, channel)
            clean = False
            try:
                await channel.send(operation)
                frame = await channel.read()
                refusal = None
                if "commit" in frame:
                    try:
                        if not body:
                            raise Refused("request_stale")
                        compare = wire.callback(operation["id"], body)
                        if wire.encode(frame["commit"]) != wire.encode(compare):
                            raise Refused("request_stale")
                        await self._commit(sid, channel, compare)
                        await channel.send({"committed": compare["lease_id"]})
                    except Refused as exc:
                        refusal = exc
                        await channel.send({"refused": True})
                    frame = await channel.read()
                clean = True
                if refusal:
                    raise refusal
                if "code" in frame:
                    raise Refused(
                        frame["code"] if frame["code"] in wire.ERRORS else "request_unconfirmed"
                    )
                result = frame.get("result")
                if not isinstance(result, dict):
                    raise Refused("request_unconfirmed")
                self._check_live(sid, channel)
                return result
            finally:
                # A partial stream must never be interpreted as the next gesture.
                if not clean:
                    channel.sock.close()


def register_cloud_request_routes(routes: list[Any], daemon: Any, gate: Callable[..., Any]) -> None:
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    async def handle(request: Request) -> JSONResponse:
        headers = {"Cache-Control": "no-store"}
        denied = gate(request)
        if denied is not None:
            denied.headers.update(headers)
            return denied
        try:
            async with asyncio.timeout(wire.RPC_SECONDS):
                runner = daemon.cloud_requests
                if runner is None:
                    raise Refused("relay_not_ready")
                hosts, origins = request.headers.getlist("host"), request.headers.getlist("origin")
                if (
                    len(hosts) != 1
                    or hosts[0] not in runner.hosts
                    or origins != [f"https://{hosts[0]}"]
                ):
                    raise Refused("request_proof_invalid")
                sid = request.path_params["daemon_id"]
                ident = request.path_params.get("id")
                if (
                    not wire.DAEMON_ID.fullmatch(sid)
                    or (ident is not None and not wire.SEGMENT.fullmatch(ident))
                    or b"%" in request.scope.get("raw_path", b"")
                ):
                    raise Refused()
                op: dict[str, Any] = {}
                if ident:
                    op["id"] = ident
                if request.method == "POST":
                    if request.url.query or request.headers.getlist("content-type") != [
                        "application/json"
                    ]:
                        raise Refused()
                    raw = bytearray()
                    async for chunk in request.stream():
                        if len(raw) + len(chunk) > wire.MAX_WRAPPED:
                            raise Refused("request_too_large")
                        raw.extend(chunk)
                    body = wire.decode(bytes(raw), wire.MAX_WRAPPED)
                    challenge = request.url.path.endswith("/challenge")
                    wire.validate(body, challenge=challenge)
                    op["challenge" if challenge else "answer"] = body
                elif request.method == "GET":
                    if request.scope.get("query_string"):
                        param = "attempt_id" if ident else "cursor"
                        key, sep, value = request.url.query.partition("=")
                        if key != param or not sep or not wire.SEGMENT.fullmatch(value):
                            raise Refused()
                        op[key] = wire.attempt(value) if ident else value
                else:
                    raise Refused()
                result = await runner.dispatch(sid, op)
                if len(wire.encode(result)) > wire.MAX_RESPONSE:
                    raise Refused("request_too_large")
                return JSONResponse(result, headers=headers)
        except Refused as exc:
            code = exc.code
        except (TimeoutError, EOFError, OSError):
            code = "request_unconfirmed" if request.method == "POST" else "relay_not_ready"
        status, state = wire.ERRORS[code]
        return JSONResponse(
            {"code": code, "status": state, "error": code, "msg": code},
            status_code=status,
            headers=headers,
        )

    base = "/api/cloud/sessions/{daemon_id:str}/requests"
    for suffix in ("", "/{id:str}", "/{id:str}/challenge", "/{id:str}/answer"):
        routes.append(
            Route(base + suffix, handle, methods=["POST" if suffix.count("/") == 2 else "GET"])
        )
