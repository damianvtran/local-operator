"""The Cloud viewer must leave a status-only socket, not wait for its idle timeout."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import Any, cast

import pytest

from local_operator.harness.types import AgentMessage, Message, MessageEndEvent
from local_operator.remote_compute.cloud_client import (
    CloudComputeClient,
    CloudStreamEvent,
)
from local_operator.server.utils.cloud_facade import CloudSessionFacade
from tests.unit.harness.test_comms import DEADLOCK_GUARD_S


def _text(message: AgentMessage) -> str:
    assert isinstance(message, Message)
    return message.text


def _frame(kind: str, version: int, epoch: str = "first", **data: Any) -> CloudStreamEvent:
    return CloudStreamEvent(
        kind, dict(type=kind, version=version, epoch=epoch, **data), f"{epoch}-{version}"
    )


def _snapshot(status: str, epoch: str = "first") -> CloudStreamEvent:
    return _frame(
        "snapshot",
        1,
        epoch,
        session={"session_id": "c_test", "status": status},
        messages_tail=[
            {"id": "old", "role": "assistant", "text": "earlier"},
            {"id": "u", "role": "user", "text": "prompt"},
        ],
    )


def _projection(version: int, epoch: str, text: str) -> CloudStreamEvent:
    return _frame(
        "projection",
        version,
        epoch,
        session_id="c_test",
        projection={
            "session_id": "c_test",
            "messages": [{"id": "a", "role": "assistant", "text": text}],
        },
    )


class _Streams:
    """Record lifecycle in order. Each stream stays open after its last scripted frame."""

    def __init__(self, *streams: list[CloudStreamEvent]) -> None:
        self.streams = iter(streams)
        self.calls: list[str] = []
        self.waiting = asyncio.Event()

    async def stream(
        self, sid: str, *, cursor: str | None
    ) -> AsyncGenerator[CloudStreamEvent, None]:
        self.calls.append(f"open {sid} {cursor}")
        try:
            for event in next(self.streams, []):
                yield event
            self.waiting.set()
            await asyncio.Event().wait()
        finally:
            self.calls.append("close")

    async def history(self, sid: str, *, limit: int) -> dict[str, Any]:
        self.calls.append("poll")
        self.waiting.set()
        return {}


@pytest.mark.asyncio
async def test_ready_reattaches_before_another_read_and_preserves_cursor_and_epoch() -> None:
    streams = _Streams(
        [
            _snapshot("provisioning"),
            _frame("session_status", 2, status="provisioning"),
            CloudStreamEvent("heartbeat", {}),
            _frame("session_status", 3, "old", status="running"),
            _frame("session_status", 3, session={"status": "running"}),
        ],
        [
            _snapshot("running", "second"),
            _frame("session_status", 2, "second", status="running"),
            _projection(3, "first", "stale"),
            _frame(
                "projection",
                3,
                "second",
                session_id="c_other",
                messages=[{"id": "x", "role": "assistant", "text": "wrong session"}],
            ),
            _projection(3, "second", "fresh"),
            _projection(3, "second", "replay"),
        ],
    )
    facade = CloudSessionFacade(
        "cloud:c_test",
        client=cast(CloudComputeClient, streams),
        summary={"session_id": "c_test", "status": "running", "active_generation": 7},
    )
    events: list[Any] = []
    facade.subscribe(events.append)
    try:
        await asyncio.wait_for(streams.waiting.wait(), DEADLOCK_GUARD_S)
        assert streams.calls == ["open c_test None", "close", "open c_test first-3"]
        assert [_text(e.message) for e in events if isinstance(e, MessageEndEvent)] == [
            "earlier",
            "fresh",
        ]
        assert [_text(m) for m in facade.history()] == ["earlier", "prompt", "fresh"]
        assert facade.summary is not None and facade.summary.extra["active_generation"] == 7
        assert not facade.is_sleeping
    finally:
        await facade.dispose()
    assert streams.calls[-1] == "close"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frames",
    [
        [_snapshot("running"), _frame("session_status", 2, status="running")],
        [_snapshot("provisioning"), _frame("session_status", 2, status="provisioning")],
        [_snapshot("provisioning"), _frame("session_status", 2, "old", status="running")],
        [_snapshot("provisioning"), _frame("session_status", 1, status="running")],
        [
            _snapshot("provisioning"),
            _frame("session_status", 2, status="running", session={"session_id": "c_other"}),
        ],
        [
            _snapshot("provisioning"),
            _projection(2, "first", "live"),
            _frame("session_status", 3, status="running"),
        ],
        [
            _snapshot("provisioning"),
            _frame("turn_start", 2),
            _frame("session_status", 3, status="running"),
        ],
    ],
    ids=[
        "already-running",
        "still-waiting",
        "old-epoch",
        "replay",
        "wrong-session",
        "already-live",
        "turn-started",
    ],
)
async def test_no_reattach_without_a_status_only_transition(frames: list[CloudStreamEvent]) -> None:
    streams = _Streams(frames)
    facade = CloudSessionFacade(
        "c_test",
        client=cast(CloudComputeClient, streams),
        summary={"session_id": "c_test", "status": "provisioning"},
    )
    facade.subscribe(lambda _: None)
    try:
        await asyncio.wait_for(streams.waiting.wait(), DEADLOCK_GUARD_S)
        assert not facade.is_sleeping
    finally:
        await facade.dispose()
    assert streams.calls == ["open c_test None", "close"]


@pytest.mark.asyncio
async def test_replayed_transition_cannot_hot_loop() -> None:
    frames = [_snapshot("provisioning"), _frame("session_status", 2, status="running")]
    # Even a replacement with an empty mirror must read the stream directly,
    # rather than serializing another poll ahead of the first live token.
    empty = _frame("snapshot", 1, "second", session={"status": "provisioning"}, messages_tail=[])
    streams = _Streams(frames, [empty, _frame("session_status", 2, "second", status="running")])
    facade = CloudSessionFacade("c_test", client=cast(CloudComputeClient, streams))
    facade.subscribe(lambda _: None)
    try:
        await asyncio.wait_for(streams.waiting.wait(), DEADLOCK_GUARD_S)
    finally:
        await facade.dispose()
    assert streams.calls == ["open c_test None", "close", "open c_test first-2", "close"]


@pytest.mark.asyncio
async def test_dispose_while_closing_status_stream_does_not_open_replacement() -> None:
    closing = asyncio.Event()

    class _Closing(_Streams):
        async def stream(
            self, sid: str, *, cursor: str | None
        ) -> AsyncGenerator[CloudStreamEvent, None]:
            self.calls.append(sid)
            try:
                yield _snapshot("provisioning")
                yield _frame("session_status", 2, status="running")
                self.calls.append("unexpected read")
            finally:
                closing.set()
                await asyncio.Event().wait()

    streams = _Closing()
    facade = CloudSessionFacade("c_test", client=cast(CloudComputeClient, streams))
    facade.subscribe(lambda _: None)
    try:
        await asyncio.wait_for(closing.wait(), DEADLOCK_GUARD_S)
    finally:
        await facade.dispose()
    assert streams.calls == ["c_test"]
