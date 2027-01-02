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
import os
import re
import socket
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from local_operator.remote_compute import runner_request_wire as wire
from local_operator.remote_compute.runner_request_wire import Refused


def _utc_ns(value: Any) -> int:
    # Go's UTC time.Time JSON uses RFC3339Nano. Parse the fractional part
    # separately: rounding a boundary up could extend authorization.
    if not isinstance(value, str) or not (
        match := re.fullmatch(
            r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?(?:Z|\+00:00)", value, re.ASCII
        )
    ):
        raise ValueError
    seconds = int(datetime.fromisoformat(match[1] + "+00:00").timestamp())
    return seconds * 1_000_000_000 + int((match[2] or "").ljust(9, "0"))


@dataclass(frozen=True)
class RequestSegment:
    """Authenticated Step 2 evidence. The watchdog's legacy fallback is NOT authority."""

    run_id: str
    started_ns: int
    server_ns: int
    roll_ns: int
    roll_lead_ns: int = 0

    @classmethod
    def from_bootstrap(
        cls,
        bootstrap: Mapping[str, Any],
        *,
        started_ns: int | None,
        roll_lead: float,
        idle: bool = False,
    ) -> RequestSegment | None:
        segment = bootstrap.get("segment_run_id")
        if idle:
            # A read-only runner has no request segment. It still needs its
            # own bounded lease; never substitute one capability for the other.
            idle_id = bootstrap.get("idle_segment_run_id")
            if bootstrap.get("idle_protocol") != "quiet-v1" or started_ns is None:
                return None
            if segment is not None and segment != idle_id:
                return None
            segment = idle_id
        if not isinstance(segment, str) or not re.fullmatch("[0-9a-f]{32}", segment):
            return None
        try:
            server = _utc_ns(bootstrap.get("server_time"))
            lead_ns = int(roll_lead * 1_000_000_000)
            roll = _utc_ns(bootstrap.get("deadline_at")) - lead_ns
        except (ValueError, OverflowError, OSError):
            return None
        if server <= 0 or roll <= server:
            return None
        return cls(
            segment,
            started_ns if started_ns is not None else time.monotonic_ns(),
            server,
            roll,
            lead_ns if idle else 0,
        )

    def cutoff(self, expires_at_ms: int | None = None) -> int:
        # The earlier of the authenticated timeline and UTC. Neither wall
        # clock rollback nor a slow boot may add time to any reservation.
        end = (
            self.roll_ns if expires_at_ms is None else min(self.roll_ns, expires_at_ms * 1_000_000)
        )
        return min(
            self.started_ns + end - self.server_ns, time.monotonic_ns() + end - time.time_ns()
        )


class _Channel:
    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.sock.setblocking(False)
        self.lock = asyncio.Lock()
        self.idle_reader: asyncio.Task[dict[str, Any]] | None = None
        self.exited: asyncio.Future[int] | None = None
        self.start: asyncio.Task[int] | None = None
        self.pid: int | None = None

    def close(self) -> None:
        if self.idle_reader is not None:
            self.idle_reader.cancel()
        self.sock.close()

    @staticmethod
    def frame(data: dict[str, Any]) -> bytes:
        raw = wire.encode(data)
        if len(raw) > wire.MAX_RESPONSE + 1024:
            raise Refused("request_too_large")
        return len(raw).to_bytes(4, "big") + raw

    async def send(self, data: dict[str, Any]) -> None:
        await asyncio.get_running_loop().sock_sendall(self.sock, self.frame(data))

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


async def receive_cutoff(sock: socket.socket) -> int:
    """Read the supervisor's one-shot startup frame before advertising any offer."""
    async with asyncio.timeout(wire.RPC_SECONDS):
        frame = await _Channel(sock).read()
    value = frame.get("segment_cutoff_ns")
    if frame.keys() != {"segment_cutoff_ns"} or type(value) is not int:
        raise Refused("relay_not_ready")
    return value


async def serve_owner(sock: socket.socket, live: Any) -> None:
    """Run in the owning runtime. One outstanding reservation per connection.

    The runtime recomputes the comparison itself and does not apply anything
    until it receives the exact supervisor verdict on the same channel.
    """
    channel = _Channel(sock)

    async def commit(compare: dict[str, Any]) -> int:
        await channel.send({"commit": compare})
        ack = await channel.read()
        cutoff = ack.get("cutoff_ns")
        if type(cutoff) is not int or ack != {
            "committed": compare["lease_id"],
            "cutoff_ns": cutoff,
        }:
            raise Refused("request_stale")
        return cutoff

    try:
        session = live.handle._session
        if getattr(session, "_schedules_deferred", False):
            # Private point-to-point startup handshake, before ordinary RPCs.
            # A late owner that outlives a refused bootstrap sees EOF here;
            # it can never arm its restored timers just by acquiring the lease.
            sid = session.session_id
            await channel.send({"constructed": sid, "pid": os.getpid()})
            if await channel.read() != {"activate": sid, "pid": os.getpid()} or not live._live():
                return
            with session.activate_deferred_schedules():
                await session.async_init()
                if not live._live():
                    raise Refused("session_not_running")
                # Writing to the socket only proves that the kernel accepted
                # bytes. The supervisor may already be refusing this boot.
                await channel.send({"active": sid, "pid": os.getpid()})
                async with asyncio.timeout(wire.RPC_SECONDS):
                    confirmed = await channel.read()
                if confirmed != {"confirmed": sid, "pid": os.getpid()} or not live._live():
                    raise Refused("session_not_running")
        while True:
            operation = await channel.read()
            try:
                ident = operation.get("id")
                if "idle" in operation:
                    # Only this inherited socket carries the reservation; HTTP
                    # routes construct their own closed set of operations.
                    result = live.idle.exchange(live, operation)
                elif "challenge" in operation:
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
        segment: RequestSegment | None,
        gateway_cutoff: Callable[[], int],
        hosts: frozenset[str],
        target: Callable[[], str | None],
        control: Any,
        pending_restore: str | None = None,
        idle_segment: RequestSegment | None = None,
    ) -> None:
        self.session_id = session_id
        self.generation = generation
        self.tunnel_version = tunnel_version
        self.segment = segment
        self.idle_segment = idle_segment
        self.gateway_cutoff = gateway_cutoff
        self._stopping = False
        self._exchanges: set[asyncio.Task[dict[str, Any]]] = set()
        self.hosts = hosts
        self.target = target
        self.control = control
        self._channels: dict[str, _Channel] = {}
        self._pending_restore = pending_restore
        # A boot gets one owner. Its reaper outlives removal of the socket;
        # neither EOF nor a subsequent attachment is that child's exit.
        self._idle_child: tuple[str, int, asyncio.Future[int]] | None = None
        self._roll_observable = False

    def _preamble(self) -> dict[str, int]:
        return {"segment_cutoff_ns": self.segment.cutoff() if self.segment else 0}

    def bind_start(
        self, sid: str, pid: int, exited: asyncio.Future[int], start: asyncio.Task[int]
    ) -> None:
        """The spawn thread registers the inherited socket before returning its PID."""
        channel = self._channels.get(sid)
        if channel is None or channel.exited is not exited or exited.done():
            raise Refused("session_not_running")
        channel.pid = pid
        channel.start = start
        if self.idle_segment and self._idle_child is None and type(pid) is int and pid > 0:
            self._idle_child = (sid, pid, exited)

    def child_exited(self, sid: str, pid: int) -> bool:
        bound = self._idle_child
        if not bound or type(pid) is not int or bound[:2] != (sid, pid):
            return False
        exited = bound[2]
        return (
            exited.done()
            and not exited.cancelled()
            and exited.exception() is None
            and type(exited.result()) is int
        )

    def owns(self, sid: str, pid: int) -> bool:
        return not self._stopping and self._started(sid, pid)

    def _started(self, sid: str, pid: int) -> bool:
        channel = self._channels.get(sid)
        return bool(
            sid != self._pending_restore
            and channel
            and channel.pid == pid
            and channel.exited is not None
            and not channel.exited.done()
            and channel.start
            and channel.start.done()
            and not channel.start.cancelled()
            and channel.start.exception() is None
            and channel.start.result() == pid
        )

    async def idle(self, sid: str, pid: int, action: str, **proof: str) -> dict[str, Any]:
        """Only the exact ready owner, on the same unexpired private channel."""
        channel = self._channels.get(sid)
        segment = self.idle_segment
        # The matched private reader checks this same monotonic bound after
        # socket queuing. A lapsed proof must not prevent undo after abort.
        # During the drain grace only a read-only proof may use this socket.
        # Request/quiet authority still expires at the original roll cutoff.
        roll = action == "roll_probe"
        cutoff = 0
        if segment and action != "release":
            cutoff = (
                segment.cutoff() + segment.roll_lead_ns
                if roll
                else min(segment.cutoff(), self.gateway_cutoff())
            )

        def current() -> bool:
            if type(pid) is not int or pid <= 0 or not self._started(sid, pid):
                return False
            if channel is None or self._channels.get(sid) is not channel:
                return False
            if self._idle_child != (sid, pid, channel.exited):
                return False
            if roll:
                return (
                    self._roll_observable
                    and segment is not None
                    and self.idle_segment is segment
                    and time.monotonic_ns() < min(cutoff, segment.cutoff() + segment.roll_lead_ns)
                )
            if self._stopping:
                return False
            return action == "release" or (
                segment is not None
                and self.idle_segment is segment
                and not self._exchanges
                and time.monotonic_ns() < min(cutoff, segment.cutoff(), self.gateway_cutoff())
            )

        if channel is None or not current():
            return {}
        if channel.idle_reader is not None and not channel.idle_reader.done():
            return {}  # One outstanding frame; never queue observations.
        if not roll:
            self._check_live(sid, channel)
        request = {
            **proof,
            "idle": action,
            "sid": sid,
            "pid": pid,
            "cloud": self.session_id,
            "generation": self.generation,
            "idle_cutoff_ns": cutoff,
        }
        abandoned = asyncio.Event()

        async def exchange() -> dict[str, Any]:
            # An idle timeout is NOT a channel failure. Keep the one reader
            # through the whole frame, even a split length prefix. An answer
            # still has its own original deadline while waiting for this lock.
            async with channel.lock:
                if not roll:
                    self._check_live(sid, channel)
                if action != "release" and (abandoned.is_set() or not current()):
                    return {}
                try:
                    await channel.send(request)
                    frame = await channel.read()
                    if abandoned.is_set() and action in ("reserve", "publish"):
                        # Neither acknowledgement reached the supervisor, so
                        # it cannot have dispatched the pair. A late SEAL is
                        # different: consume its frame, never undo its fence.
                        await channel.send({**request, "idle": "release", "outcome": "unpublished"})
                        await channel.read()
                        return {}
                    result = frame.get("result")
                    return result if isinstance(result, dict) else {}
                except (OSError, EOFError, Refused):
                    # A broken transport or invalid frame cannot be reused.
                    # A slow reply alone never reaches this branch.
                    channel.sock.close()
                    raise

        reader = channel.idle_reader = asyncio.create_task(exchange())

        def finished(done: asyncio.Task[dict[str, Any]]) -> None:
            if channel.idle_reader is done:
                channel.idle_reader = None
            if not done.cancelled():
                done.exception()  # the heartbeat may already have returned

        reader.add_done_callback(finished)
        try:
            async with asyncio.timeout(wire.RPC_SECONDS):
                result = await asyncio.shield(reader)
            return result if current() else {}
        except TimeoutError:
            return {}
        except asyncio.CancelledError:
            # Losing the matched owner must not cancel the heartbeat loop.
            caller = asyncio.current_task()
            if reader.cancelled() and caller is not None and not caller.cancelling():
                return {}
            raise
        finally:
            abandoned.set()

    async def confirm_restore(self, sid: str, pid: int) -> None:
        """Early /resume only admits construction. Join that constructor, never respawn."""
        channel = self._channels.get(sid)
        if sid != self._pending_restore or channel is None:
            raise Refused("session_not_running")
        try:
            await self._prepare_restore(channel, sid, pid)
            # Commit in the same loop turn as validation. This socket is
            # nonblocking: backpressure or a partial frame fails closed, never
            # a cancellable wait after permission may already have arrived.
            channel.sock.sendall(channel.frame({"confirmed": sid, "pid": pid}))
            self._pending_restore = None
        except BaseException:
            # Revoke this candidate before /sync or cancellation cleanup yields.
            if self._channels.get(sid) is channel:
                del self._channels[sid]
            channel.sock.close()
            raise

    async def _prepare_restore(self, channel: _Channel, sid: str, pid: int) -> None:
        if self._stopping or channel.pid != pid or not channel.start or channel.start.done():
            raise Refused("session_not_running")
        await channel.send(self._preamble())
        # The daemon's startup task already bounds registration and the live
        # welcome. Its reaper races that wait, including a lost lease or crash.
        if await asyncio.shield(channel.start) != pid or self._channels.get(sid) is not channel:
            raise Refused("session_not_running")
        if channel.exited is None or channel.exited.done() or self._stopping:
            raise Refused("session_not_running")
        # Prove the exact inherited endpoint survived through publication.
        # This private frame is never built from a relay request.
        async with asyncio.timeout(wire.RPC_SECONDS):
            if await channel.read() != {"constructed": sid, "pid": pid}:
                raise Refused("session_not_running")
            if self._channels.get(sid) is not channel or channel.exited.done() or self._stopping:
                raise Refused("session_not_running")
            await channel.send({"activate": sid, "pid": pid})
            if await channel.read() != {"active": sid, "pid": pid}:
                raise Refused("session_not_running")
        if self._channels.get(sid) is not channel or channel.exited.done() or self._stopping:
            raise Refused("session_not_running")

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
                # /resume can spawn before its HTTP response is lost. Withhold
                # the existing private startup frame until the supervisor sees
                # the exact prior ID. On refusal the child sees EOF, not a grant.
                if self._pending_restore is None:
                    startup = wire.encode(self._preamble())
                    parent.sendall(len(startup).to_bytes(4, "big") + startup)
                elif sid != self._pending_restore:
                    raise Refused("session_not_running")
                else:
                    env["LOP_CLOUD_RESTORE"] = sid
                yield (child.fileno(),)
                loop.call_soon_threadsafe(self.attach, sid, parent, exited)
            except BaseException:
                parent.close()
                raise
            finally:
                env.pop(wire.REQUEST_FD, None)
                env.pop("LOP_CLOUD_RESTORE", None)

    def attach(self, sid: str, parent: socket.socket, exited: asyncio.Future[int]) -> None:
        if self._stopping or exited.done():
            parent.close()
            return
        old = self._channels.get(sid)
        if old:
            old.close()
        channel = self._channels[sid] = _Channel(parent)
        channel.exited = exited

        def close(_: Any) -> None:
            if self._channels.get(sid) is channel:
                del self._channels[sid]
            channel.close()

        exited.add_done_callback(close)

    def close(self) -> None:
        for channel in self._channels.values():
            channel.close()
        self._channels.clear()

    async def quiesce(self) -> None:
        # Refuse new reservations immediately. A last positive acknowledgement
        # already on the socket owns the fence through the owner's final reply.
        first = not self._stopping
        self._stopping = True
        # An idle observation is never an admission or a settlement. Stop
        # must not join a stalled owner to drain an obsolete observation.
        readers = [c.idle_reader for c in self._channels.values() if c.idle_reader is not None]
        # A cancelled reader can leave a partial frame. Never reuse such a
        # stream to certify a paid roll, or wait on it just to perform Stop.
        interrupted = any(not reader.done() for reader in readers)
        for reader in readers:
            reader.cancel()
        if readers:
            await asyncio.gather(*readers, return_exceptions=True)
        if self._exchanges:
            await asyncio.gather(
                *(asyncio.shield(t) for t in self._exchanges), return_exceptions=True
            )
        self._roll_observable = first and not interrupted

    def _check_live(self, sid: str, channel: _Channel | None) -> None:
        if (
            self._stopping
            or not channel
            or self.target() != sid
            or self._channels.get(sid) is not channel
        ):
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
            or not self.segment
            or scope["segment_run_id"] != self.segment.run_id
        ):
            raise Refused("request_stale")

    def _cutoff(self, admission: dict[str, Any]) -> int:
        if self.segment is None:
            raise Refused("request_stale")
        cutoff = min(self.segment.cutoff(admission["expires_at_ms"]), self.gateway_cutoff())
        if time.monotonic_ns() >= cutoff:
            raise Refused("request_stale")
        return cutoff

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

    async def dispatch(
        self, sid: str, operation: dict[str, Any], *, deadline: float | None = None
    ) -> dict[str, Any]:
        channel = self._channels.get(sid)
        self._check_live(sid, channel)
        assert channel is not None
        loop = asyncio.get_running_loop()
        if deadline is None:
            deadline = loop.time() + wire.RPC_SECONDS
        body = operation.get("answer") or operation.get("challenge")
        cutoff = 0
        if body is not None:
            wire.validate(body, challenge="challenge" in operation)
            self._scope(sid, body)
            cutoff = self._cutoff(body["admission"])
        # The HTTP waiter may disappear while the owner is awaiting our vote.
        # Keep ONE bounded socket reader alive to finish the refusal/receipt;
        # never queue a fresh gesture behind an unread frame or replay a POST.
        abandoned = asyncio.Event()
        task = asyncio.create_task(
            self._exchange(sid, channel, operation, cutoff, deadline, abandoned)
        )
        self._exchanges.add(task)

        def finished(done: asyncio.Task[dict[str, Any]]) -> None:
            self._exchanges.discard(done)
            if not done.cancelled():
                done.exception()  # the HTTP waiter may already have timed out

        task.add_done_callback(finished)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            abandoned.set()
            raise

    async def _exchange(
        self,
        sid: str,
        channel: _Channel,
        operation: dict[str, Any],
        cutoff: int,
        deadline: float,
        abandoned: asyncio.Event,
    ) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        body = operation.get("answer")
        # A bounded cleanup tail is for draining frames ONLY. It cannot extend
        # the HTTP budget, the callback or the time allowed for settlement.
        async with asyncio.timeout_at(deadline + 1), channel.lock:
            self._check_live(sid, channel)
            if abandoned.is_set() or loop.time() >= deadline:
                raise Refused("request_unconfirmed")
            if cutoff and time.monotonic_ns() >= cutoff:
                raise Refused("request_stale")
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
                        if abandoned.is_set() or loop.time() >= deadline:
                            raise Refused("request_unconfirmed")
                        cutoff = min(cutoff, self._cutoff(compare))
                        if time.monotonic_ns() >= cutoff:
                            raise Refused("request_stale")
                        async with asyncio.timeout_at(deadline):
                            await self._commit(sid, channel, compare)
                        if abandoned.is_set() or loop.time() >= deadline:
                            raise Refused("request_unconfirmed")
                        cutoff = min(
                            cutoff,
                            self._cutoff(compare),
                            time.monotonic_ns() + int((deadline - loop.time()) * 1e9),
                        )
                        if time.monotonic_ns() >= cutoff:
                            raise Refused("request_stale")
                    except (Refused, TimeoutError) as exc:
                        refusal = (
                            exc if isinstance(exc, Refused) else Refused("request_unconfirmed")
                        )
                        await channel.send({"refused": True})
                    else:
                        # Linearization point: from here the authorization is
                        # irrevocably on its way to the owner. Drain waits; a
                        # lost result is UNKNOWN, never a stale refusal.
                        await channel.send({"committed": compare["lease_id"], "cutoff_ns": cutoff})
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
                # A settled receipt is authoritative even when drain has
                # closed ingress during the trip back over the socket.
                if body is None:
                    self._check_live(sid, channel)
                return result
            finally:
                if not clean:
                    channel.sock.close()  # corrupt/partial protocol, not a slow callback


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
            deadline = asyncio.get_running_loop().time() + wire.RPC_SECONDS
            async with asyncio.timeout_at(deadline):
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
                result = await runner.dispatch(sid, op, deadline=deadline)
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
