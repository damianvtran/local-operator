"""The exec side channel is not another transcript, control or output stream."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import socket

import pytest

from local_operator.exec_activity import claim_fd, observe_exec
from local_operator.harness.types import (
    FAULT_ABORTED,
    FAULT_KEY,
    AgentEndEvent,
    AgentEvent,
    Message,
    MessageEndEvent,
    MessageUpdateEvent,
    NoticeEvent,
    ReasoningDeltaEvent,
    SubagentStartEvent,
    TextContent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolResult,
)

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="inherited Unix datagram socket"),
]


class Session:
    def __init__(self):
        self.handlers = []

    def subscribe(self, handler):
        self.handlers.append(handler)
        return lambda: self.handlers.remove(handler)

    def emit(self, event):
        for handler in self.handlers:
            handler(event)


def _drain(receiver):
    receiver.setblocking(False)
    rows = []
    while True:
        try:
            data = receiver.recv(2049)
        except (BlockingIOError, ConnectionResetError):
            # Darwin reports ECONNRESET after draining a closed datagram peer.
            return rows
        assert len(data) <= 2048
        rows.append(json.loads(data))


def _channel():
    rx, tx = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    tx.set_inheritable(True)
    fd = claim_fd(str(tx.fileno()), None)
    assert fd == tx.fileno() and not tx.get_inheritable()
    return rx, tx.detach()


def _start(key, tool):
    return ToolExecutionStartEvent(
        tool_call_id=key, tool_name=tool, args={"input": "private"}, intent="private"
    )


def _end(key, tool, fault=None):
    return ToolExecutionEndEvent(
        tool_call_id=key,
        tool_name=tool,
        result=ToolResult(
            tool_call_id=key,
            content=[TextContent(text="private")],
            details={FAULT_KEY: fault, "result": "private"},
            is_error=fault is not None,
        ),
        duration_s=0.25,
    )


async def test_only_closed_vocabulary_and_ordinals_even_with_concurrent_calls():
    session = Session()
    receiver, fd = _channel()

    async def run():
        private = TextContent(text='{"decision":"private"}')
        assistant = Message(role="assistant", content=[private])
        session.emit(MessageEndEvent(message=Message(role="user", content=[private])))
        session.emit(MessageUpdateEvent(message=assistant, delta="private", prose_ended=True))
        session.emit(ReasoningDeltaEvent(delta="private"))
        session.emit(NoticeEvent(text="private"))
        session.emit(SubagentStartEvent(job_id="private", label="private"))
        session.emit(MessageEndEvent(message=assistant))
        session.emit(_start("secret-a", "read"))
        session.emit(_start("secret-b", "mcp__private"))
        session.emit(_end("secret-b", "mcp__private", "private"))
        session.emit(_end("secret-a", "read", FAULT_ABORTED))
        session.emit(AgentEndEvent(error="private"))
        return 1

    with receiver:
        assert await observe_exec(fd, session, run()) == 1
        rows = _drain(receiver)
    assert not session.handlers and not hasattr(session, "_exec_activity")
    expected = [
        dict(type="open"),
        dict(type="withheld"),
        dict(type="tool_start", tool="read", call=1),
        dict(type="tool_start", tool="other", call=2),
        dict(type="tool_end", tool="other", call=2, status="error", durationMs=250),
        dict(type="tool_end", tool="read", call=1, status="cancelled", durationMs=250),
        dict(type="close", status="error"),
    ]
    assert rows == [dict(v=1, seq=i, branch=1, parent=0, **r) for i, r in enumerate(expected, 1)]


async def test_unknown_events_and_unfinished_tools_report_gaps_on_cancellation():
    session = Session()
    receiver, fd = _channel()

    async def run():
        session.emit(AgentEvent(type="unknown_private_event"))
        session.emit(_end("no-start", "read"))
        session.emit(_start("unfinished", "bash"))
        raise asyncio.CancelledError

    with receiver:
        with pytest.raises(asyncio.CancelledError):
            await observe_exec(fd, session, run())
        rows = _drain(receiver)
    assert [r["type"] for r in rows] == ["open", "gap", "gap", "tool_start", "gap", "close"]
    assert rows[-1]["status"] == "cancelled"


async def test_slow_or_gone_receiver_drops_whole_rows_without_losing_sequence():
    session = Session()
    receiver, fd = _channel()
    # Start with a full queue, then resume reading. No clock-based assertion.
    with socket.socket(fileno=os.dup(fd)) as fill:
        fill.setblocking(False)
        with pytest.raises(OSError) as blocked:
            while True:
                fill.send(b"0")
        assert blocked.value.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.ENOBUFS)
        fill.setblocking(True)

    async def run():
        assert not os.get_blocking(fd)
        assert set(_drain(receiver)) == {0}
        session.emit(_start("private", "read"))
        assert [r["seq"] for r in _drain(receiver)] == [2]
        receiver.close()
        session.emit(_end("private", "read"))
        return 0

    with receiver:
        assert await observe_exec(fd, session, run()) == 0


async def test_branch_and_call_limits_cannot_wrap_or_reuse_ordinals():
    session, late = Session(), Session()
    receiver, fd = _channel()

    async def run():
        root = getattr(session, "_exec_activity")
        for _ in range(254):
            root.child(Session()).close("ok")
        # Drain previously queued packets before checking the exact boundary.
        _drain(receiver)
        root.child(late)
        assert root.child(Session()) is None
        opened, gap = _drain(receiver)
        assert opened["branch"] == 256 and gap["type"] == "gap"
        start = _start("reusable", "read")
        end = _end("reusable", "read")
        for _ in range(4095):
            session.emit(start)
            session.emit(end)
        _drain(receiver)
        session.emit(start)
        session.emit(end)
        session.emit(start)
        first, second, gap = _drain(receiver)
        assert first["call"] == second["call"] == 4096 and gap["type"] == "gap"
        return 0

    with receiver:
        assert await observe_exec(fd, session, run()) == 0
        getattr(late, "_exec_activity").close("cancelled")
        assert [r["type"] for r in _drain(receiver)] == ["gap", "close"]


async def test_no_unix_family_leaves_descriptor_and_run_untouched(monkeypatch):
    assert "LOP_PUBLIC_ACTIVITY_FD" not in os.environ
    session = Session()

    async def run():
        assert not session.handlers
        return 7

    receiver, sender = socket.socketpair()
    with receiver, sender:
        monkeypatch.delattr(socket, "AF_UNIX")
        assert await observe_exec(sender.fileno(), session, run()) == 7
        sender.sendall(b"intact")
        assert receiver.recv(6) == b"intact"


async def test_bad_descriptors_are_silent_and_do_not_own_another_channel():
    for raw in ("", "bad", "-1", "0", "1", "2", "9" * 5000, str(2**45)):
        assert claim_fd(raw, None) is None
    session = Session()

    async def run():
        assert not session.handlers
        return 7

    stream, peer = socket.socketpair()
    with stream, peer, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        for sock in (stream, udp):
            fd = sock.fileno()
            assert claim_fd(str(fd), None) is None
            sock.set_inheritable(True)
            assert claim_fd(str(fd), fd) is None
            assert claim_fd(str(fd), None) == fd
            assert await observe_exec(fd, session, run()) == 7
            assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) == sock.type
    assert await observe_exec(fd, session, run()) == 7  # closed
