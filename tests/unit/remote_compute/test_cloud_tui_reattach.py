"""The Cloud viewer must leave a status-only socket, not wait for its idle timeout."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import Any, cast

import pytest

from local_operator.harness.types import (
    AgentMessage,
    Message,
    MessageEndEvent,
    MessageUpdateEvent,
)
from local_operator.mobile.types import TranscriptEntry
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
        self.offers: list[bool] = []
        self.waiting = asyncio.Event()

    async def stream(
        self, sid: str, *, cursor: str | None = None, runner_handoff: bool = False
    ) -> AsyncGenerator[CloudStreamEvent, None]:
        self.offers.append(runner_handoff)
        self.calls.append(f"open {sid} {cursor}")
        try:
            for event in next(self.streams, []):
                yield event
            self.waiting.set()
            await asyncio.Event().wait()
        finally:
            self.calls.append("close")

    async def get_session(self, sid: str) -> dict[str, Any]:
        self.calls.append("detail")
        return {"session_id": sid, "status": "running"}

    async def history(self, sid: str, *, limit: int) -> dict[str, Any]:
        self.calls.append("poll")
        self.waiting.set()
        return {}


@pytest.mark.asyncio
@pytest.mark.parametrize("capability", [{}, {"runner_stream": "true"}, {"runner_stream": 1}])
async def test_ready_reattaches_before_another_read_and_preserves_cursor_and_epoch(
    capability: dict[str, Any],
) -> None:
    streams = _Streams(
        [
            _snapshot("provisioning"),
            _frame("session_status", 2, status="provisioning"),
            CloudStreamEvent("heartbeat", {}),
            _frame("session_status", 3, "old", status="running"),
            _frame("session_status", 3, session={"status": "running"}, **capability),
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
async def test_confirmed_binding_keeps_epoch_and_fences_provisioning_reads() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()
    refreshed = asyncio.Event()

    class Pending(_Streams):
        async def list_requests(self, sid: str) -> dict[str, Any]:
            if not started.is_set():
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            refreshed.set()
            return {}

    streams = Pending(
        [
            _snapshot("provisioning"),
            _frame("session_status", 2, status="running", runner_stream=True),
            _projection(3, "old", "stale"),
            _frame("projection", 3, session_id="c_other"),
            _projection(3, "first", "live"),
            _projection(3, "first", "replay"),
        ]
    )
    facade = CloudSessionFacade(
        "c_test",
        client=cast(CloudComputeClient, streams),
        summary={"session_id": "c_test", "status": "provisioning"},
    )
    events: list[Any] = []
    initial_version = facade.cloud_requests.version
    try:
        # Ensure the read is already in flight even when this in-memory
        # iterator can yield the entire stream in a single event-loop turn.
        facade._refresh_requests_soon()
        await asyncio.wait_for(started.wait(), DEADLOCK_GUARD_S)
        facade.subscribe(events.append)
        await asyncio.wait_for(streams.waiting.wait(), DEADLOCK_GUARD_S)
        await asyncio.wait_for(cancelled.wait(), DEADLOCK_GUARD_S)
        await asyncio.wait_for(refreshed.wait(), DEADLOCK_GUARD_S)
        assert streams.calls == ["open c_test None"]
        assert streams.offers == [True]
        assert facade.cloud_requests.version > initial_version
        assert [_text(e.message) for e in events if isinstance(e, MessageEndEvent)] == [
            "earlier",
            "live",
        ]
        assert [_text(m) for m in facade.history()] == ["earlier", "prompt", "live"]
    finally:
        await facade.dispose()
    assert streams.calls[-1] == "close"


@pytest.mark.asyncio
async def test_handoff_spends_the_reopen_even_before_the_first_projection() -> None:
    streams = _Streams(
        [
            _snapshot("provisioning"),
            _frame("session_status", 2, status="running", runner_stream=True),
            _frame("session_status", 3, status="provisioning"),
            _frame("session_status", 4, status="running"),
            _projection(5, "first", "live"),
        ]
    )
    facade = CloudSessionFacade(
        "c_test",
        client=cast(CloudComputeClient, streams),
        summary={"session_id": "c_test", "status": "provisioning"},
    )
    facade.subscribe(lambda _: None)
    try:
        await asyncio.wait_for(streams.waiting.wait(), DEADLOCK_GUARD_S)
        assert streams.calls == ["open c_test None"]
        assert [_text(m) for m in facade.history()] == ["earlier", "prompt", "live"]
    finally:
        await facade.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("initial", ["provisioning", "running"])
async def test_empty_snapshot_does_not_block_readiness_or_reclaim(initial: str) -> None:
    first = [_frame("snapshot", 1, session={"status": initial}, messages_tail=[])]
    if initial == "running":
        first.append(_frame("session_status", 2, status="reclaiming"))
    first.append(_frame("session_status", len(first) + 1, status="provisioning"))
    first.append(_frame("session_status", len(first) + 1, status="running"))
    reply = {"id": "a", "role": "assistant", "text": "reply"}
    streams = _Streams(
        first,
        [
            _frame("snapshot", 1, "second", session={"status": "running"}, messages_tail=[reply]),
            _projection(2, "second", "reply"),
        ],
    )
    facade = CloudSessionFacade("c_test", client=cast(CloudComputeClient, streams))
    events: list[Any] = []
    facade.subscribe(events.append)
    try:
        await asyncio.wait_for(streams.waiting.wait(), DEADLOCK_GUARD_S)
        assert streams.calls == ["open c_test None", "close", f"open c_test first-{len(first)}"]
        assert [_text(e.message) for e in events if isinstance(e, MessageEndEvent)] == ["reply"]
    finally:
        await facade.dispose()


@pytest.mark.asyncio
async def test_short_handoff_tail_does_not_forget_hydrated_prefix() -> None:
    earlier, prompt = _snapshot("provisioning").data["messages_tail"]
    reply = {"id": "a", "role": "assistant", "text": "reply"}
    streams = _Streams(
        [_snapshot("provisioning"), _frame("session_status", 2, status="running")],
        [
            _frame(
                "snapshot",
                1,
                "second",
                session={"status": "running"},
                messages_tail=[prompt, reply],
            ),
            _frame("projection", 2, "second", messages=[earlier, prompt, reply]),
        ],
    )
    facade = CloudSessionFacade("c_test", client=cast(CloudComputeClient, streams))
    # The TUI replays these rows synchronously before subscribing.
    facade._handle_stream_event(_snapshot("provisioning"))
    events: list[Any] = []
    facade.subscribe(events.append)
    try:
        await asyncio.wait_for(streams.waiting.wait(), DEADLOCK_GUARD_S)
        assert [_text(e.message) for e in events if isinstance(e, MessageEndEvent)] == ["reply"]
        assert [_text(m) for m in facade.history()] == ["earlier", "prompt", "reply"]
    finally:
        await facade.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff", [False, True])
@pytest.mark.parametrize("partial", [False, True])
async def test_gap_resync_delivers_new_reply_or_missing_suffix_once(
    handoff: bool, partial: bool
) -> None:
    reply = {"id": "a", "role": "assistant", "text": "fresh-reply"}

    class _Resync(_Streams):
        async def history(self, sid: str, *, limit: int) -> dict[str, Any]:
            self.calls.append("history")
            self.waiting.set()
            return {"messages": [reply]}

    prefix = (
        [[_snapshot("provisioning"), _frame("session_status", 2, status="running")]]
        if handoff
        else []
    )
    streams = _Resync(
        *prefix,
        [
            _snapshot("running", "active"),
            (
                _projection(2, "active", "fresh")
                if partial
                else _frame("session_status", 2, "active", status="running")
            ),
            _projection(4, "active", "gap"),
        ],
    )
    facade = CloudSessionFacade("c_test", client=cast(CloudComputeClient, streams))
    facade._handle_stream_event(_snapshot("running"))
    events: list[Any] = []
    facade.subscribe(events.append)
    try:
        await asyncio.wait_for(streams.waiting.wait(), DEADLOCK_GUARD_S)
        assert streams.calls[-2:] == ["detail", "history"]
        assert streams.calls.count("history") == 1
        assert [_text(e.message) for e in events if isinstance(e, MessageEndEvent)] == [
            "fresh" if partial else "fresh-reply"
        ]
        assert [e.delta for e in events if isinstance(e, MessageUpdateEvent)] == (
            ["-reply"] if partial else []
        )
        count = len(events)
        # A subsequent snapshot and projection repeat the mirror's answer.
        facade._handle_stream_event(_frame("snapshot", 1, "next", messages_tail=[reply]))
        facade._handle_stream_event(_projection(2, "next", "fresh-reply"))
        assert len(events) == count
        assert [_text(m) for m in facade.history()] == ["earlier", "prompt", "fresh-reply"]
    finally:
        await facade.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("normalized_role", ["assistant", "user"], ids=["legacy", "typed"])
@pytest.mark.parametrize("handoff", [False, True])
async def test_gap_reconciles_daemon_roles_before_notifying(
    normalized_role: str, handoff: bool
) -> None:
    # Equal text and a different event order: only stable IDs can join the two arrays.
    prompt = TranscriptEntry("q", "user", "echo").to_json()
    answer = TranscriptEntry("a", "assistant", "echo").to_json()
    steer = TranscriptEntry("s", "steer", "more").to_json()

    class _Mixed(_Streams):
        async def history(self, sid: str, *, limit: int) -> dict[str, Any]:
            self.waiting.set()
            return {
                "messages": [
                    {"id": "q", "role": normalized_role, "text": "echo"},
                    {"id": "a", "role": "assistant", "text": "echo"},
                    {"id": "s", "role": normalized_role, "text": "more"},
                ],
                "events": [
                    {
                        "type": "mirror_delta",
                        "session_id": sid,
                        "data": {"messages_tail": [answer, steer, prompt]},
                    },
                    {
                        "type": "mirror_delta",
                        "session_id": "other",
                        "data": {"messages_tail": [{**prompt, "id": "a"}]},
                    },
                ],
            }

    frames = [
        _frame("snapshot", 1, "live", session={"status": "running"}),
        _projection(3, "live", "gap"),
    ]
    streams = (
        _Mixed([_snapshot("provisioning"), _frame("session_status", 2, status="running")], frames)
        if handoff
        else _Mixed(frames)
    )
    facade = CloudSessionFacade("c_test", client=cast(CloudComputeClient, streams))
    if handoff:
        facade._handle_stream_event(_snapshot("provisioning"))
    events: list[Any] = []
    facade.subscribe(events.append)
    try:
        await asyncio.wait_for(streams.waiting.wait(), DEADLOCK_GUARD_S)
        assert [m.role for m in facade.history() if isinstance(m, Message)][-3:] == [
            "user",
            "assistant",
            "user",
        ]
        assert [_text(e.message) for e in events if isinstance(e, MessageEndEvent)] == ["echo"]
        count = len(events)
        facade._handle_stream_event(
            _frame("snapshot", 1, "next", messages_tail=[prompt, answer, steer])
        )
        assert len(events) == count
    finally:
        await facade.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["snapshot", "projection"])
async def test_equal_text_replay_repairs_role_without_assistant_echo(kind: str) -> None:
    prompt = TranscriptEntry("q", "user", "question").to_json()
    streams = _Streams([_frame(kind, 1, messages_tail=[prompt])])
    facade = CloudSessionFacade("c_test", client=cast(CloudComputeClient, streams))
    facade._handle_stream_event(
        _frame("snapshot", 1, messages=[{"id": "q", "role": "assistant", "text": "question"}])
    )
    events: list[Any] = []
    facade.subscribe(events.append)
    try:
        await asyncio.wait_for(streams.waiting.wait(), DEADLOCK_GUARD_S)
        assert [m.role for m in facade.history() if isinstance(m, Message)] == ["user"]
        assert not events
    finally:
        await facade.dispose()


@pytest.mark.asyncio
async def test_normalized_only_poll_cannot_turn_known_prompt_growth_into_an_answer() -> None:
    class _Poll(_Streams):
        async def history(self, sid: str, *, limit: int) -> dict[str, Any]:
            return {"messages": [{"id": "q", "role": "assistant", "text": "question grows"}]}

    prompt = TranscriptEntry("q", "user", "question").to_json()
    streams = _Poll([_frame("snapshot", 1, messages_tail=[prompt])])
    facade = CloudSessionFacade("c_test", client=cast(CloudComputeClient, streams))
    events: list[Any] = []
    facade.subscribe(events.append)
    try:
        await asyncio.wait_for(streams.waiting.wait(), DEADLOCK_GUARD_S)
        await facade._poll_mirror_once()
        assert [(m.role, m.text) for m in facade.history() if isinstance(m, Message)] == [
            ("user", "question grows")
        ]
        assert not events
    finally:
        await facade.dispose()


@pytest.mark.asyncio
async def test_replayed_transition_cannot_hot_loop() -> None:
    frames = [_snapshot("provisioning"), _frame("session_status", 2, status="running")]
    # Even a replacement with an empty mirror must read the stream directly,
    # rather than serializing another poll ahead of the first live token.
    empty = _frame("snapshot", 1, "second", session={"status": "provisioning"}, messages_tail=[])
    streams = _Streams(frames, [empty, _frame("session_status", 2, "second", status="running")])
    facade = CloudSessionFacade(
        "c_test",
        client=cast(CloudComputeClient, streams),
        summary={"session_id": "c_test", "status": "provisioning"},
    )
    facade.subscribe(lambda _: None)
    try:
        await asyncio.wait_for(streams.waiting.wait(), DEADLOCK_GUARD_S)
    finally:
        await facade.dispose()
    assert streams.calls == ["open c_test None", "close", "open c_test first-2", "close"]
    assert streams.offers == [True, False]


@pytest.mark.asyncio
async def test_dispose_while_closing_status_stream_does_not_open_replacement() -> None:
    closing = asyncio.Event()

    class _Closing(_Streams):
        async def stream(
            self, sid: str, *, cursor: str | None = None, runner_handoff: bool = False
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
