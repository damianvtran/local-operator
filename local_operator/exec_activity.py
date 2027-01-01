"""Lossy, local activity for one foreground exec and its actual child sessions.

One JSON object per datagram. Only ordinals and closed vocabularies cross this
boundary, never serialized events. A missing sequence number, an explicit gap,
or a missing terminal root close means the observation is incomplete.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
from typing import Any, Awaitable


def claim_fd(raw: str, supervisor_fd: int | None) -> int | None:
    """Only claim a descriptor deliberately inherited by this invocation."""
    try:
        if not raw.isascii() or not raw.isdecimal() or os.name != "posix":
            return None
        fd = int(raw)
        if fd <= 2 or fd == supervisor_fd or not os.get_inheritable(fd):
            return None
        os.set_inheritable(fd, False)
        return fd
    except (ValueError, OverflowError, OSError):
        return None


def _sender(fd: int) -> socket.socket | None:
    # Wrapping the descriptor already takes ownership. Refuse before touching
    # it on builds without Unix sockets, even outside the CLI startup path.
    if not hasattr(socket, "AF_UNIX"):
        return None
    try:
        # Infer the *actual* family/type. Never close somebody else's file,
        # control stream or network socket when the descriptor is wrong.
        sock = socket.socket(fileno=fd)
        if sock.family != socket.AF_UNIX or sock.type != socket.SOCK_DGRAM:
            sock.detach()
            return None
        sock.setblocking(False)
        return sock
    except (ValueError, OverflowError, OSError):
        return None


async def observe_exec(fd: int, session: Any, run: Awaitable[int]) -> int:
    sock = _sender(fd)
    if sock is None:
        return await run
    try:
        root = _Branch(_Channel(sock), session, 0)
        status = "error"
        try:
            code = await run
            status = "ok" if code == 0 else "error"
            return code
        except (asyncio.CancelledError, KeyboardInterrupt):
            status = "cancelled"
            raise
        finally:
            root.close(status)
    finally:
        with contextlib.suppress(OSError):
            sock.close()


class _Channel:
    """Session subscribers run synchronously on the same exec event loop."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.seq = 0
        self.branches = 0
        self.active = 0
        self.finished = False

    def send(self, branch: int, parent: int, kind: str, **fields: Any) -> None:
        if self.finished:
            return
        # Allocate before send: backpressure drops an entire datagram, leaving
        # an observable hole. No retries, queue, background task or flush.
        self.seq += 1
        row = dict(v=1, seq=self.seq, branch=branch, parent=parent, type=kind, **fields)
        data = json.dumps(row, separators=(",", ":")).encode()
        if len(data) <= 2048:
            # O_NONBLOCK is shared with duplicates of the inherited endpoint.
            # Also request nonblocking behavior per send where supported.
            with contextlib.suppress(OSError):
                self.sock.send(data, getattr(socket, "MSG_DONTWAIT", 0))


class _Branch:
    def __init__(self, channel: _Channel, session: Any, parent: int) -> None:
        self.channel = channel
        self.session = session
        channel.branches += 1
        channel.active += 1
        self.branch = channel.branches
        self.parent = parent
        self.calls = 0
        self.pending: dict[str, tuple[int, str]] = {}
        self.aborted = False
        self._send("open")
        self.unsubscribe = session.subscribe(self._event)
        # Inherit only over the actual parent -> child construction edge. A
        # process-wide or task-local observer would also see unrelated work.
        session._exec_activity = self

    def _send(self, kind: str, **fields: Any) -> None:
        self.channel.send(self.branch, self.parent, kind, **fields)

    def child(self, session: Any) -> _Branch | None:
        if self.channel.branches >= 256:
            self._send("gap")
            return None
        return _Branch(self.channel, session, self.branch)

    def _event(self, event: Any) -> None:
        from local_operator.harness.types import (
            FAULT_KEY,
            INTERRUPTED_FAULTS,
            AgentEndEvent,
            AgentEvent,
            Message,
            MessageEndEvent,
            ToolExecutionEndEvent,
            ToolExecutionStartEvent,
        )

        if isinstance(event, ToolExecutionStartEvent):
            from local_operator.tools.registry import TOOL_BUILDERS

            if self.calls >= 4096 or event.tool_call_id in self.pending:
                # Neither completion of an ambiguous pair can be attributed.
                self.pending.pop(event.tool_call_id, None)
                self._send("gap")
                return
            self.calls += 1
            name = event.tool_name if event.tool_name in TOOL_BUILDERS else "other"
            self.pending[event.tool_call_id] = self.calls, name
            self._send("tool_start", tool=name, call=self.calls)
        elif isinstance(event, ToolExecutionEndEvent):
            pending = self.pending.pop(event.tool_call_id, None)
            if pending is None:
                self._send("gap")
                return
            call, name = pending
            status = "ok"
            if event.is_error:
                details = event.result.details
                fault = details.get(FAULT_KEY) if isinstance(details, dict) else None
                interrupted = isinstance(fault, str) and fault in INTERRUPTED_FAULTS
                status = "cancelled" if interrupted else "error"
            timing = {}
            if event.duration_s is not None and 0 <= event.duration_s <= 7200:
                timing["durationMs"] = int(event.duration_s * 1000)
            self._send("tool_end", tool=name, call=call, status=status, **timing)
        elif isinstance(event, MessageEndEvent):
            # Neither a prose boundary nor a rendered assistant message proves
            # that it is public narration, rather than a verdict or user data.
            if isinstance(event.message, Message) and event.message.role == "assistant":
                self._send("withheld")
        elif isinstance(event, AgentEndEvent):
            self.aborted = event.aborted
        elif type(event) is AgentEvent:
            # Unknown event tag. Other typed events (including private deltas,
            # notices and the parent's child relay) aren't activity sources.
            self._send("gap")

    def close(self, status: str) -> None:
        self.unsubscribe()
        del self.session._exec_activity
        self.channel.active -= 1
        if self.pending or (not self.parent and self.channel.active):
            self._send("gap")
        self._send("close", status="cancelled" if self.aborted else status)
        if not self.parent:
            self.channel.finished = True
