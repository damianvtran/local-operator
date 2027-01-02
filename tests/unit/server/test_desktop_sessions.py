"""Desktop stream algebra, resource bounds and durable retry invariants."""

import asyncio
import base64
import contextlib
import errno
import json
import os
import shutil
import threading
import time
import uuid
from collections.abc import Coroutine
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Literal, cast

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.harness.types import Message
from local_operator.resume import ORIGIN_FORK, ORIGIN_SUBAGENT, mark_session_origin
from local_operator.server.routes import capabilities, desktop_sessions
from local_operator.server.routes.desktop_sessions import Answer, Command, Image, Prompt
from local_operator.server.utils import desktop_sessions as module
from local_operator.server.utils.desktop_receipts import (
    DesktopReceipts,
    ReceiptConflict,
)
from local_operator.server.utils.desktop_sessions import (
    DesktopSessionBridge,
    DesktopSessions,
    SubagentChildUnavailable,
)
from local_operator.session import transcript_index as ti
from local_operator.session.errors import RuntimeRetiring, SessionStoreUnavailable
from local_operator.session.runtime import registry
from local_operator.session.transcript import (
    ENTRY_MESSAGE,
    TRANSCRIPT_FILENAME,
    Transcript,
    TranscriptEntry,
    read_transcript_page,
)
from tests.unit.server.answer_outcomes import settled_answer


async def _until(predicate: Callable[[], bool], *, why: str, timeout: float = 30.0) -> None:
    """Poll until ``predicate`` holds, or fail with ``why`` after ``timeout``.

    A LOAD-TOLERANT bound on the state the assertion is about, rather than a
    fixed count of sleeps or a wait on an attempt COUNT. The loop records an
    attempt (the fake bind appends it) before it awaits the engage and updates
    its pace, so a poll on the attempt count can read the pace field inside that
    window and fail for scheduling reasons rather than for the rule under test
    (QA round 2, Q1: 6 failures in 21 isolated runs).

    ``time`` here is the REAL clock: these tests patch the MODULE's ``time``,
    not this module's, so the bound does not move with the frozen clock.
    """
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, why
        await asyncio.sleep(0.01)


async def _armed_warm(bridge: Any) -> asyncio.Task[None]:
    """The engage task the lease-warm loop starts, after its first step.

    The lease-driven warm is ARMED by `/watch` rather than started inside it,
    because the retry and its backoff have to live in one place and that place
    is the loop -- so the task appears after the heartbeat that armed it, once
    the loop has taken its first pass. Everything the ordering promises is
    unchanged: the presence record still lands before the engage, and `/watch`
    still returns without awaiting either.

    WAITED ON WITH A REAL-CLOCK BOUND, NOT A TURN COUNT. This used to spin 64
    `sleep(0)` turns, which is a budget in event-loop turns rather than in time
    -- and the loop's first pass now hops to a worker thread for the
    deliberate-stop marker, so 64 turns can expire while that thread runs
    (measured: this helper went red under CI's 4-worker shard while the same
    file passed 6/6 locally at default parallelism).
    """
    await _until(
        lambda: bridge.warm_task is not None,
        why="a live visible lease did not start a warm",
    )
    assert bridge.warm_task is not None
    return bridge.warm_task


@pytest.mark.asyncio
async def test_replay_receipts_precede_snapshot_even_when_snapshot_is_newer(tmp_path, monkeypatch):
    # THE ONE EXISTING TEST THE DWELL NEEDS `RECONNECT_DWELL_S = 0` FOR (design
    # §8.4), and it needs it because of what it asserts at its end: that the last
    # release detached. With the dwell armed, a stream subscription that loses its
    # transport holds the bridge for the window instead -- which is the whole
    # point of D2 -- so "the last viewer leaving detaches" is a claim about the
    # ZERO case, and the zero case is CONTRACT rather than a test hook. The
    # dwell's own file carries the other side of it
    # (`test_a_reconnect_inside_the_dwell_keeps_the_epoch_and_replays_the_outage`).
    monkeypatch.setattr(module, "RECONNECT_DWELL_S", 0)
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        bridge.publish("event", {"type": "steering_delivered", "command_id": "semantic"})
        bridge.publish("event", {"type": "agent_end"})
        sub = bridge.subscribe()
        stream = bridge.events(sub, epoch=bridge.epoch, after_seq=0)
        assert (await anext(stream))["type"] == "open"
        assert (await anext(stream))["payload"]["command_id"] == "semantic"
        assert (await anext(stream))["payload"]["type"] == "agent_end"
        assert (await anext(stream))["type"] == "snapshot"
        await stream.aclose()
    assert bridge.remote is None and bridge.users == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("cursor", [-1, 999])
async def test_outside_retained_range_requires_snapshot(tmp_path, monkeypatch, cursor):
    monkeypatch.setattr(module, "REPLAY_COUNT", 2)
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        for n in range(3):
            bridge.publish("event", {"value": n})
        stream = bridge.events(bridge.subscribe(), epoch=bridge.epoch, after_seq=cursor)
        assert (await anext(stream))["payload"]["gap"]
        assert (await anext(stream))["type"] == "snapshot"
        await stream.aclose()


@pytest.mark.asyncio
async def test_reopening_after_last_detach_invalidates_receipt_epoch(tmp_path):
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        old_epoch = bridge.epoch
        bridge.publish("event", {"type": "agent_end"})
    async with pool.session(sid) as reopened:
        assert reopened is bridge and reopened.epoch != old_epoch
        assert reopened.sequence == 0 and not reopened.replay
        stream = bridge.events(bridge.subscribe(), epoch=old_epoch, after_seq=1)
        assert (await anext(stream))["payload"]["gap"]
        await stream.aclose()


@pytest.mark.asyncio
async def test_slow_subscriber_overflow_is_explicit_and_bounded(tmp_path, monkeypatch):
    """The POST-OPEN half of the overflow policy, and the boundary's other side.

    The two ``anext`` calls below are what makes this a slow READER rather than a
    cold subscriber: they complete the handshake, so ``sub.opened`` is True and a
    full queue is genuine backpressure. Its twin,
    ``test_a_subscriber_that_has_not_opened_survives_the_burst``, is the same
    burst delivered BEFORE the handshake, where the frames are superseded by the
    snapshot and closing would kill the stream whose own engage caused them. The
    pair is what pins the boundary; neither alone says where it is.
    """
    monkeypatch.setattr(module, "REPLAY_BYTES", 400)
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        slow = bridge.subscribe()
        slow.visible = slow.can_notify = True
        stream = bridge.events(slow, epoch=bridge.epoch, after_seq=0)
        await anext(stream)
        await anext(stream)
        for _ in range(20):
            bridge.publish("event", {"text": "x" * 200})
        assert slow.overflow and not slow.visible and not slow.can_notify
        assert slow.queue.qsize() == 1 and slow.queued_bytes == 0
        assert bridge.replay_bytes <= 400
        assert (await anext(stream))["type"] == "gap"
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
        assert not bridge.subscribers


@pytest.mark.asyncio
async def test_a_subscriber_that_has_not_opened_survives_the_burst(tmp_path):
    """A cold engage's burst must not kill the stream that caused it.

    The subscriber is registered before the response headers exist and NOTHING
    reads its queue until ``events`` has built its snapshot, while a cold engage
    publishes hundreds to thousands of frames in that window. ``publish`` used to
    answer a full queue by disconnecting the subscriber -- so the burst killed
    the very stream whose engage produced it, the client reconnected, and the
    reconnect's own cold engage published the next burst.

    Before the handshake completes every frame in the queue is at or below the
    watermark the snapshot carries, so the oldest is EVICTED rather than fatal.
    """
    burst = module.REPLAY_COUNT + 100
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        sub = bridge.subscribe()
        for n in range(burst):
            bridge.publish("event", {"value": n})
        assert sub.queue.full(), "the burst filled a queue nothing is reading yet"
        assert not sub.opened, "and the handshake has not started"
        cutoff = bridge.sequence

        stream = bridge.events(sub, epoch=bridge.epoch, after_seq=cutoff)
        assert (await anext(stream))["type"] == "open"
        snapshot = await anext(stream)
        assert snapshot["type"] == "snapshot"
        assert snapshot["seq"] == cutoff

        assert not sub.overflow, "a subscriber that has not opened is never disconnected"
        assert sub.queue.empty(), "the handshake drained what the snapshot supersedes"
        assert sub.opened, "and the window is closed before the first yield"
        await stream.aclose()
    assert bridge.users == 0


@pytest.mark.asyncio
async def test_the_pre_open_drop_is_exactly_the_watermark(tmp_path, monkeypatch):
    """The split is the WATERMARK, not a count, and the watermark is read LAST.

    A frame published from inside the snapshot's own ``history()`` read is the
    sharpest case there is: it is published before the state and the sequence are
    captured, so it sits AT the watermark and is inside the state the snapshot
    serves -- which is exactly why it is safe to drop, and why nothing may await
    between the state read and the sequence read.

    A frame published after the snapshot returns is above the watermark and must
    be delivered, in order, after the snapshot.
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        original = bridge.history
        during: list[int] = []

        async def history_and_publish(**_kwargs):
            bridge.publish("event", {"during": "the read"})
            during.append(bridge.sequence)
            return await original()

        monkeypatch.setattr(bridge, "history", history_and_publish)
        sub = bridge.subscribe()
        for n in range(module.REPLAY_COUNT + 5):
            bridge.publish("event", {"value": n})
        cutoff = bridge.sequence

        stream = bridge.events(sub, epoch=bridge.epoch, after_seq=cutoff)
        assert (await anext(stream))["type"] == "open"
        snapshot = await anext(stream)
        assert snapshot["type"] == "snapshot"
        assert during == [snapshot["seq"]], (
            "the watermark is captured AFTER the history await, so a frame "
            "published during that read is AT it - and therefore dropped with "
            "the rest of the superseded set, not delivered behind the snapshot"
        )

        # Everything published after the snapshot is above the watermark and is
        # delivered, in order, right after it.
        bridge.publish("event", {"after": "the snapshot"})
        delivered = await anext(stream)
        assert delivered["seq"] > snapshot["seq"]
        assert delivered["payload"] == {"after": "the snapshot"}
        await stream.aclose()
    assert bridge.users == 0


@pytest.mark.asyncio
async def test_nothing_awaits_between_the_snapshot_state_and_its_watermark(tmp_path, monkeypatch):
    """The guard for the ordering the pre-open drain depends on.

    ``snapshot()`` captures its state and its sequence with NOTHING awaiting
    between them, so no frame can be published after the state it describes and
    still be counted as superseded. A regression that moved the capture back
    above the ``history()`` await would make the frame's sequence equal to the
    SNAPSHOT's sequence -- which is what this asserts, from the frame's side.
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        original = bridge.history
        published: list[int] = []

        async def history_and_publish(**_kwargs):
            bridge.publish("event", {"during": "the read"})
            published.append(bridge.sequence)
            return await original()

        monkeypatch.setattr(bridge, "history", history_and_publish)
        snapshot = await bridge.snapshot()
        assert published, "the patched read ran"
        assert snapshot["seq"] == published[-1], (
            "the snapshot's sequence must be read AFTER the history await; if "
            "it is read before, a frame published during that read lands above "
            "the watermark and the drain's supersession proof is void"
        )


@pytest.mark.asyncio
async def test_the_delivery_boundary_is_strictly_above_the_watermark(tmp_path, monkeypatch):
    """The `>` in the drain, pinned from the side a natural publish cannot reach.

    Nothing awaits between the snapshot's state capture and the drain, so a frame
    above the watermark cannot be produced by publishing during the handshake --
    which is exactly the property the supersession proof rests on, and exactly why
    the boundary needs a hand-placed frame to be observable at all.

    The two frames differ by ONE: seq == the watermark is superseded and dropped,
    seq == the watermark + 1 is newer than the snapshot and must be delivered,
    after it.
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        original = bridge.snapshot

        async def snapshot_and_place(**_kwargs):
            snapshot = await original()
            for offset, marker in ((0, "at-the-watermark"), (1, "above-the-watermark")):
                frame = {
                    "session_id": bridge.session_id,
                    "epoch": bridge.epoch,
                    "seq": snapshot["seq"] + offset,
                    "type": "event",
                    "payload": {"marker": marker},
                }
                size = len(json.dumps(frame, separators=(",", ":")).encode())
                sub.queue.put_nowait((frame, size))
                sub.queued_bytes += size
            return snapshot

        sub = bridge.subscribe()
        monkeypatch.setattr(bridge, "snapshot", snapshot_and_place)
        stream = bridge.events(sub, epoch=bridge.epoch, after_seq=bridge.sequence)
        assert (await anext(stream))["type"] == "open"
        snapshot = await anext(stream)
        assert snapshot["type"] == "snapshot"

        delivered = await anext(stream)
        assert (
            delivered["seq"] == snapshot["seq"] + 1
        ), "the frame ABOVE the watermark is the one that must survive the drain"
        assert delivered["payload"] == {"marker": "above-the-watermark"}
        assert sub.queue.empty(), (
            "and the frame AT the watermark was dropped as superseded rather than "
            "delivered behind the snapshot - it is already inside `frontend`"
        )
        await stream.aclose()


@pytest.mark.asyncio
async def test_watch_aggregation_does_not_resurrect_an_expired_viewer(tmp_path, monkeypatch):
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        remote = bridge.remote
        writes = []

        async def record(**kwargs):
            writes.append(kwargs)

        bridge.remote = cast(Any, SimpleNamespace(is_cold=False, update_desktop_watch=record))
        try:
            monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: 100))
            expired = bridge.subscribe()
            expired.visible, expired.expires = True, 99
            notifier = bridge.subscribe()
            notifier.can_notify, notifier.expires = True, 110
            await bridge.refresh_watch()
            assert writes[-1] == {"visible": False, "can_notify": True}
            notifier.expires = 99
            await bridge.refresh_watch()
            assert writes[-1] == {"visible": False, "can_notify": False}
            bridge.subscribers.clear()
            with pytest.raises(KeyError):
                await bridge.watch(expired.id, visible=True, can_notify=True)
        finally:
            bridge.remote = remote


@pytest.mark.asyncio
async def test_the_last_lease_to_expire_is_withdrawn_explicitly(tmp_path, monkeypatch):
    """Expiring the FINAL lease must WITHDRAW, not merely re-say the pair.

    `_expire_watches` returned as soon as no live lease remained, which left
    the owner holding whatever presence the previous pass asserted -- visible
    and notifiable -- for the rest of the session, because nothing else
    recomputes it once the loop is gone. The expiry that ends the loop is
    exactly the one the owner needs to hear about, and since round 3 it is
    told in the strongest available form: the explicit withdrawal
    (``withdraw_desktop_watch``), which clears the runtime's session-scoped
    attach memory and is replayed on a re-dial -- rather than a
    ``(False, False)`` renewal whose shape a transient stream end also sends.
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        remote = bridge.remote
        writes: list[tuple[str, dict[str, Any]]] = []

        async def record(**kwargs):
            writes.append(("watch", kwargs))

        async def withdraw(**kwargs):
            writes.append(("withdraw", kwargs))

        bridge.remote = cast(
            Any,
            SimpleNamespace(
                is_cold=False,
                update_desktop_watch=record,
                withdraw_desktop_watch=withdraw,
            ),
        )
        try:
            now = 100.0
            monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now))
            watcher = bridge.subscribe()
            watcher.visible, watcher.can_notify = True, True
            watcher.expires = 100.5
            await bridge.refresh_watch()
            assert writes[-1] == ("watch", {"visible": True, "can_notify": True})

            # Time passes the only lease's TTL, and the expiry loop runs out.
            now = 101.0
            await bridge._expire_watches()

            assert writes[-1] == (
                "withdraw",
                {},
            ), "the owner was left believing a watcher is present after its lease expired"
            # And nothing after it re-asserted a lease: the last word is the
            # withdrawal, which is what a successor dial replays.
            assert all(kind == "watch" for kind, _ in writes[:-1])
        finally:
            bridge.remote = remote


@pytest.mark.asyncio
async def test_a_transient_stream_end_renews_and_does_not_withdraw(tmp_path, monkeypatch):
    """THE STORM'S OWN SHAPE: an SSE restart is not a leave (round 3).

    The events() teardown pops the subscriber and refreshes the aggregate
    pair -- (False, False) -- and the runtime's session-scoped memory
    deliberately survives that, because the renderer restarts its stream on
    transient failures and the pane never left. If the pop withdrew instead,
    every restart would wipe the memory and re-open the incident the fix
    exists for. The withdrawal is reserved for the lease EXPIRY path, where
    45 s of silence is the earliest honest evidence that the pane is gone.
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        remote = bridge.remote
        assert remote is not None
        withdrawn: list[str] = []

        async def spy_withdraw(*args: Any, **kwargs: Any) -> None:
            withdrawn.append("withdraw")

        # Spy on the REAL facade: the pop path must reach refresh_watch and
        # never withdraw_desktop_watch. (A fake remote cannot drive events(),
        # whose first frame needs the facade's own frontend state.)
        monkeypatch.setattr(remote, "withdraw_desktop_watch", spy_withdraw)

        sub = bridge.subscribe()
        sub.visible = sub.can_notify = True
        stream = bridge.events(sub, epoch=bridge.epoch, after_seq=0)
        await anext(stream)
        await stream.aclose()  # the transient end: the renderer reconnects

        assert withdrawn == [], "a transient stream end withdrew the attachment"
        # And the pop still renewed, rather than cleared: the aggregate pair
        # the server-scoped memory keeps surviving.


@pytest.mark.asyncio
async def test_a_stream_lease_is_released_even_if_the_body_is_never_consumed(tmp_path):
    """A response whose generator never runs must not strand an acquired bridge.

    The bridge is acquired BEFORE the response exists, so an invalid session is
    a JSON error rather than a 200 with a broken stream. That leaves the
    release owed by something other than the generator: a client that
    disconnects between headers and body never iterates it, and the session
    would stay attached for the life of the process.
    """
    from local_operator.server.routes.desktop_sessions import events

    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    request = cast(Any, SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace())))
    request.app.state.desktop_sessions = pool

    response = await events(sid, request, epoch=None, after_seq=0)
    bridge = pool.bridges[sid]
    assert bridge.users == 1, "the stream did not acquire the bridge"

    # The body is DISCARDED without ever being iterated; Starlette still runs
    # the response's background task, which is what must return the lease.
    assert response.background is not None
    await response.background()
    assert bridge.users == 0, "an unconsumed stream leaked its bridge lease"

    # Idempotent: the generator's own teardown may still run afterwards.
    await response.background()
    assert bridge.users == 0


@pytest.mark.asyncio
async def test_active_bridge_is_never_evicted_or_duplicated(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "BRIDGE_COUNT", 1)
    pool = DesktopSessions(tmp_path)
    first, second = await pool.create(str(tmp_path)), await pool.create(str(tmp_path))
    async with pool.session(first) as active:
        async with pool.session(first) as shared:
            assert shared is active and shared.users == 2
        with pytest.raises(ValueError, match="Too many"):
            async with pool.session(second):
                pytest.fail("active entry was evicted")
        assert active.users == 1
    async with pool.session(second) as other:
        assert other.session_id == second
        assert first not in pool.bridges


def test_prompt_delivery_enum_validates_at_the_wire() -> None:
    """``Prompt.delivery``: out-of-vocabulary is a 422-equivalent never-coerce."""
    from pydantic import ValidationError

    body = Prompt(request_id="12345678-1234-4678-9234-567812345678", text="hi", delivery="queue")
    assert body.delivery == "queue"
    assert Prompt(request_id="12345678-1234-4678-9234-567812345678", text="hi").delivery is None
    with pytest.raises(ValidationError):
        Prompt(
            request_id="12345678-1234-4678-9234-567812345678",
            text="hi",
            delivery=cast(Any, "whenever"),
        )
    with pytest.raises(ValidationError):
        Prompt(
            request_id="12345678-1234-4678-9234-567812345678",
            text="hi",
            delivery=cast(Any, ""),
        )


def test_prompt_without_delivery_dumps_byte_identically_to_before() -> None:
    """The receipt fingerprint must not move for a body without delivery.

    ``desktop_receipts`` hashes ``body.model_dump()`` bytes, so a same-id
    retry claimed before the field existed reads as "different input" the
    moment the field starts dumping ``"delivery": None``. The wrap
    serializer omits the key when it is ``None``; this pins it with a REAL
    ``Prompt`` (not a hand-built dict), because the property is the model's
    own dump, not the receipts layer's.
    """
    import json

    body = Prompt(request_id="12345678-1234-4678-9234-567812345678", text="hi")
    dump = body.model_dump()
    assert "delivery" not in dump, dump
    assert json.dumps(body.model_dump()) == json.dumps(
        {
            "request_id": "12345678-1234-4678-9234-567812345678",
            "text": "hi",
            "images": [],
            "files": [],
            "audio": [],
            "mode": "prompt",
            "input_mode": None,
            "input_path": None,
        }
    )
    # A pinned mode DOES ride, so the hash still distinguishes it.
    pinned = Prompt(request_id="12345678-1234-4678-9234-567812345678", text="hi", delivery="queue")
    assert pinned.model_dump()["delivery"] == "queue"
    assert json.dumps(pinned.model_dump()) != json.dumps(dump)


def test_inline_ui_default_leaves_the_receipt_dump_as_before() -> None:
    """``inline_ui`` is retry identity only when a viewer actually claims it.

    The receipt journal hashes ``model_dump()``. A same-id retry recorded
    before the inline UI capability flag existed must replay after an upgrade,
    so the default ``False`` is omitted, exactly like an absent ``delivery``.
    A ``True`` claim DOES ride: a capable and an incapable send under one id
    are different requests. Removing the omission fails the pinned-bytes test
    above; this one guards the other half, that ``True`` is not dropped too.
    """
    import json

    base = Prompt(request_id="12345678-1234-4678-9234-567812345678", text="hi")
    assert "inline_ui" not in base.model_dump()
    explicit_false = Prompt.model_validate(
        {"request_id": "12345678-1234-4678-9234-567812345678", "text": "hi", "inline_ui": False}
    )
    assert json.dumps(explicit_false.model_dump()) == json.dumps(base.model_dump())
    capable = base.model_copy(update={"inline_ui": True})
    assert capable.model_dump()["inline_ui"] is True
    assert json.dumps(capable.model_dump()) != json.dumps(base.model_dump())


@pytest.mark.asyncio
async def test_a_pinned_delivery_is_part_of_receipt_identity(tmp_path):
    """Same-id replay: the pinned delivery hashes; a changed delivery conflicts."""
    calls: list[dict[str, Any]] = []

    async def op():
        calls.append({"delivery": "queue"})
        return {"result": "queued"}

    receipts = DesktopReceipts(tmp_path)
    body = {"text": "held", "delivery": "queue"}
    assert (await receipts.run("s:id", body, op))["result"] == "queued"
    replay = await receipts.run("s:id", body, op)
    assert replay["replayed"] is True, replay
    with pytest.raises(ReceiptConflict, match="different input"):
        await receipts.run("s:id", {"text": "held", "delivery": "both"}, op)
    with pytest.raises(ReceiptConflict, match="different input"):
        await receipts.run("s:id", {"text": "held"}, op)
    assert len(calls) == 1
    # And a legacy body hashes as legacy: no key added, receipt unchanged.
    legacy = DesktopReceipts(tmp_path)
    legacy_body: dict[str, Any] = {"text": "held"}
    assert (await legacy.run("s:legacy", legacy_body, op))["result"] == "queued"
    assert (await legacy.run("s:legacy", legacy_body, op))["replayed"] is True


@pytest.mark.asyncio
async def test_receipts_survive_adapter_restart_and_reject_changed_body(tmp_path):
    calls = []

    async def op():
        calls.append(True)
        return {"result": "real receipt"}

    first = DesktopReceipts(tmp_path)
    assert await first.run("s:id", {"argument": "one"}, op) == {"result": "real receipt"}
    replacement = DesktopReceipts(tmp_path)
    assert (await replacement.run("s:id", {"argument": "one"}, op))["replayed"]
    with pytest.raises(ReceiptConflict, match="different input"):
        await replacement.run("s:id", {"argument": "two"}, op)
    assert len(calls) == 1
    assert first.path.stat().st_mode & 0o777 == 0o600


@pytest.mark.asyncio
@pytest.mark.parametrize("original", [None, False, True])
async def test_prompt_receipt_retry_keeps_first_presentation_authority(tmp_path, original):
    body = {"text": "the user's send", "delivery": "queue"}
    previous = body if original is None else {**body, "inline_ui": original}

    async def lost_ack():
        raise ConnectionError("ack lost after claim")

    journal = DesktopReceipts(tmp_path)
    with pytest.raises(ConnectionError):
        await journal.run("s:id", previous, lost_ack, retry_safe=True)

    behaviors = []

    async def deliver(inline_ui: bool):
        behaviors.append(inline_ui)
        return {"status": "queued"}

    restarted = DesktopReceipts(tmp_path)
    retry = {**body, "inline_ui": original is not True}
    assert await restarted.run_prompt("s:id", retry, deliver) == {"status": "queued"}
    assert await journal.run_prompt("s:id", previous, deliver) == {
        "status": "queued",
        "replayed": True,
    }
    assert behaviors == [original is True]
    with pytest.raises(ReceiptConflict):
        await journal.run_prompt("s:id", {**retry, "text": "different send"}, deliver)
    with pytest.raises(ReceiptConflict):
        await journal.run_prompt("s:id", {**retry, "delivery": "both"}, deliver)


@pytest.mark.asyncio
@pytest.mark.parametrize("sigil", ["?", "#"])
async def test_the_read_only_probe_never_clips_the_truncated_path(tmp_path, sigil):
    """A config root is arbitrary user data, and ``?``/``#`` must stay DATA (R11).

    The probe hands its path to SQLite through a ``file:`` URI, where both of those
    characters are delimiters. Interpolated raw they truncate the filename — so the
    open landed on the path up to the sigil, CREATED a 0-byte file there, and then
    answered ``False`` for a key the store does hold. Both halves are asserted
    below because either alone passes on the defect: the absent key answering
    ``False`` is also the broken probe's answer, and only the recorded key can tell
    a genuine read from one that opened the wrong file.
    """
    root = tmp_path / f"root{sigil}odd"
    receipts = DesktopReceipts(root)

    async def op():
        return {"result": "real receipt"}

    assert receipts.recorded("s:id") is False, "an absent store records nothing"
    assert not receipts.path.exists(), "the probe created the store it only reads"

    await receipts.run("s:id", {"op": "create"}, op)
    assert receipts.path.exists()
    assert receipts.recorded("s:id") is True, "the probe must read the INTENDED file"
    assert receipts.recorded("other:id") is False
    # Everything before the sigil is a different path, and the unescaped shape
    # opened (and created) exactly that.
    assert not (tmp_path / "root").exists(), "the probe wrote at a truncated path"


@pytest.mark.asyncio
async def test_the_fingerprint_read_creates_nothing_and_names_the_claimed_fingerprint(tmp_path):
    """The fingerprint lookup is a READ, on the same terms as the probe itself.

    The voice route calls it before every utterance, so a lookup that opened
    through ``_db`` would mkdir, chmod, adopt WAL and ``CREATE TABLE`` on a path
    whose docstring promises it creates nothing (review round 2, MINOR 1). Both
    halves are asserted because the defect answered correctly while writing: only
    the absent file proves the read.
    """
    receipts = DesktopReceipts(tmp_path)
    assert receipts.recorded_fingerprint("s:id") is None, "an absent store names no fingerprint"
    assert not receipts.path.exists(), "the lookup created the store it only reads"

    async def op():
        return {"result": "real receipt"}

    body = {"op": "create"}
    assert await receipts.run("s:id", body, op) == {"result": "real receipt"}
    assert receipts.recorded_fingerprint("s:id") == DesktopReceipts.fingerprint(body)
    assert receipts.recorded_fingerprint("other:id") is None


def test_a_store_without_the_receipts_table_answers_none_and_writes_nothing(tmp_path):
    """A file that opens but carries no schema is still no answer, and no write.

    The store half-created by an older or interrupted process must not be upgraded
    by a mere lookup either: the bytes and the directory listing are compared,
    because ``_db``'s WAL adoption and DDL would both show up there.
    """
    import sqlite3

    receipts = DesktopReceipts(tmp_path)
    sqlite3.connect(receipts.path).close()  # a real, empty database file: no schema
    listing = sorted(entry.name for entry in tmp_path.iterdir())
    before = receipts.path.read_bytes()

    assert receipts.recorded_fingerprint("s:id") is None
    assert sorted(entry.name for entry in tmp_path.iterdir()) == listing
    assert receipts.path.read_bytes() == before, "the lookup wrote to the store"


@pytest.mark.asyncio
@pytest.mark.parametrize("sigil", ["?", "#"])
async def test_the_fingerprint_lookup_never_clips_the_truncated_path(tmp_path, sigil):
    """``recorded``'s R11 lesson applies here too: the path is a ``file:`` URI.

    Raw interpolation truncates at the sigil, so the open CREATES a 0-byte file at
    the truncated path and then answers ``None`` for a key the store does hold.
    The recorded key is what separates the escaped read from the broken one.
    """
    root = tmp_path / f"root{sigil}odd"
    receipts = DesktopReceipts(root)

    async def op():
        return {"result": "real receipt"}

    assert receipts.recorded_fingerprint("s:id") is None, "an absent store records nothing"
    assert not receipts.path.exists(), "the lookup created the store it only reads"

    body = {"op": "create"}
    await receipts.run("s:id", body, op)
    assert receipts.recorded_fingerprint("s:id") == DesktopReceipts.fingerprint(body)
    assert receipts.recorded_fingerprint("other:id") is None
    assert not (tmp_path / "root").exists(), "the lookup wrote at a truncated path"


@pytest.mark.slow
def test_a_held_write_lock_answers_none_instead_of_raising(tmp_path):
    """REAL contention, on a store that stayed in rollback mode.

    ``_adopt_wal`` is optional -- a filesystem that cannot host WAL leaves the
    store in ``delete`` mode, and there another connection's EXCLUSIVE lock blocks
    readers. Before the lookup shared ``recorded``'s read-only door it raised
    ``sqlite3.OperationalError`` after the store's own busy window, which the
    route would have answered as a 500; the contract is "nothing recorded, the
    caller runs its admissions", which is ``None``.

    ``slow``: the wait is the store's own 10 s busy timeout, not a sleep.
    """
    import sqlite3

    receipts = DesktopReceipts(tmp_path)
    with contextlib.closing(sqlite3.connect(receipts.path)) as seed:
        seed.execute(
            "CREATE TABLE receipts (id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, result TEXT)"
        )
        seed.execute("INSERT INTO receipts VALUES ('s:id', 'fp', NULL)")
        seed.commit()

    holder = sqlite3.connect(receipts.path, timeout=5)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        assert receipts.recorded_fingerprint("s:id") is None, "a lock is no answer, never a raise"
    finally:
        holder.rollback()
        holder.close()
    # The store still reads afterwards, and the lock changed nothing in it.
    assert receipts.recorded_fingerprint("s:id") == "fp"


@pytest.mark.asyncio
async def test_a_waiting_control_does_not_block_another_sessions_admission(tmp_path):
    receipts = DesktopReceipts(tmp_path)
    entered, release = asyncio.Event(), asyncio.Event()

    async def slow_control():
        entered.set()
        await release.wait()
        return {"finished": True}

    async def other_admission():
        assert not release.is_set()
        return {"admitted": True}

    slow = asyncio.create_task(receipts.run("first:id", {"control": 1}, slow_control))
    try:
        await asyncio.wait_for(entered.wait(), 30)
        result = await asyncio.wait_for(
            receipts.run("second:id", {"prompt": 1}, other_admission), 30
        )
        assert result["admitted"]
    finally:
        release.set()
        await asyncio.wait_for(slow, 30)
    assert not receipts.locks


@pytest.mark.asyncio
async def test_interrupted_control_is_indeterminate_not_reexecuted(tmp_path):
    receipts = DesktopReceipts(tmp_path)
    calls = []

    async def interrupted():
        calls.append(True)
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await receipts.run("s:id", {"op": "control"}, interrupted)
    with pytest.raises(ReceiptConflict, match="indeterminate"):
        await DesktopReceipts(tmp_path).run("s:id", {"op": "control"}, interrupted)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_owner_idempotent_admission_can_resume_indeterminate_receipt(tmp_path):
    receipts = DesktopReceipts(tmp_path)

    async def interrupted():
        raise ConnectionError()

    with pytest.raises(ConnectionError):
        await receipts.run("s:id", {"text": "prompt"}, interrupted, retry_safe=True)

    async def owner_duplicate():
        return {"duplicate": True, "status": "admitted"}

    assert (await receipts.run("s:id", {"text": "prompt"}, owner_duplicate, retry_safe=True))[
        "duplicate"
    ]


@pytest.mark.asyncio
async def test_snapshot_history_has_inclusive_authoritative_boundary(tmp_path):
    transcript = Transcript(tmp_path)
    first = await transcript.append_message(Message.user("first"))
    second = await transcript.append_message(Message.assistant("second"))
    await transcript.append_message(Message.user("later"))
    page = read_transcript_page(tmp_path, through_id=second.id)
    assert [row.id for row in page.entries] == [first.id, second.id]
    assert not page.reconciled
    missing = read_transcript_page(tmp_path, through_id="evicted")
    assert missing.reconciled and not missing.entries
    assert [row.id for row in read_transcript_page(tmp_path, before_id=second.id).entries] == [
        first.id
    ]
    with pytest.raises(ValueError):
        read_transcript_page(tmp_path, before_id=first.id, through_id=second.id)


@pytest.mark.parametrize(
    "fields",
    [
        {"request_id": "bad", "text": "hello"},
        {"request_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", "text": "/settings"},
        {"request_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", "text": ""},
    ],
)
def test_invalid_prompts_are_rejected_before_owner_binding(fields):
    with pytest.raises(ValueError):
        Prompt.model_validate(fields)


@pytest.mark.parametrize("op", ["prompt", "steer"])
def test_canonical_wire_accepts_image_only_without_invented_text(op):
    from local_operator.mobile.types import ContinuationCommand, validate_control_frame

    payload = {
        "op": op,
        "command_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "session_id": "123456abcdef",
        "text": "",
        "images": [{"data_b64": "aW1hZ2U=", "mime_type": "image/png"}],
    }
    validate_control_frame(payload)
    assert ContinuationCommand.from_json(payload).text == ""
    for images in ([], [{}], [{"data_b64": ""}], [{"data_b64": 1}]):
        with pytest.raises(ValueError):
            validate_control_frame({**payload, "images": images})
        with pytest.raises(ValueError):
            ContinuationCommand.from_json({**payload, "images": images})
    with pytest.raises(ValueError):
        validate_control_frame({"op": "peer_message", "text": "", "images": payload["images"]})


def test_route_response_models_publish_the_real_canonical_contract():
    from local_operator.server.app import app

    schema = app.openapi()
    expected = {
        ("/v1/desktop/sessions", "get"): "SessionList",
        ("/v1/desktop/sessions", "post"): "CreatedSession",
        ("/v1/desktop/sessions/{session_id}", "get"): "SessionSnapshot",
        (
            "/v1/desktop/sessions/{session_id}/children/{child_id}/transcript",
            "get",
        ): "ChildTranscriptPage",
        (
            "/v1/desktop/sessions/{session_id}/tool-calls/{call_id}/diff",
            "get",
        ): "ToolCallDiffPage",
        (
            "/v1/desktop/sessions/{session_id}/children/{child_id}/tool-calls/{call_id}/diff",
            "get",
        ): "ToolCallDiffPage",
        ("/v1/desktop/sessions/{session_id}/history", "get"): "HistoryPage",
        ("/v1/desktop/sessions/{session_id}/messages", "post"): "MessageAdmission",
        ("/v1/desktop/sessions/{session_id}/commands", "post"): "CommandReceipt",
        ("/v1/desktop/sessions/{session_id}/answers", "post"): "AnswerReceipt",
        ("/v1/desktop/sessions/{session_id}/watch", "post"): "WatchReceipt",
        ("/v1/desktop/sessions/{session_id}/warm", "post"): "WarmReceipt",
        ("/v1/desktop/sessions/{session_id}/interrupt", "post"): "InterruptReceipt",
    }
    for (path, method), name in expected.items():
        response = schema["paths"][path][method]["responses"]["200"]
        ref = response["content"]["application/json"]["schema"]["$ref"]
        envelope = schema["components"]["schemas"][ref.rsplit("/", 1)[-1]]
        result = envelope["properties"]["result"]
        assert name in str(result), (path, result)


def test_command_and_answer_shapes_are_closed():
    with pytest.raises(ValueError):
        Command(request_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", command="goal extra")
    with pytest.raises(ValueError):
        Answer.model_validate({"epoch": "epoch", "request_id": "request", "approved": "true"})
    with pytest.raises(ValueError):
        Answer(epoch="epoch", request_id="request", value="answer")
    with pytest.raises(ValueError):
        Image(data_b64="not base64", mime_type="image/png")


@pytest.mark.asyncio
async def test_only_a_typed_actionable_error_reaches_the_user(tmp_path):
    """`errors()` echoes a ConnectionError's text only when its TYPE vouches for it.

    The relay used to echo `str(error)` for EVERY ConnectionError on the
    strength of a docstring claiming they were limited to the vetted startup
    reasons. Nothing enforced that, and `attach_client` raises bare
    ConnectionErrors from a dozen places, so the renderer was shown an internal
    control port and another session's id verbatim -- painted as "The message
    was not sent: ..." (review round 2, MAJOR-1).

    Vettedness cannot be recovered from message text, so it rides the type.

    AND THE BODY IS CODED (design D8): ``{code, message}``, not a bare sentence.
    The status alone cannot say whether a 503 is about THIS conversation or about
    the server not answering at all, so the renderer branches on ``code`` -- while
    ``message`` still carries the vetted sentence, because the shipped app matches
    that text for its own copy and the two repositories must not have to move in
    step.
    """
    from fastapi import HTTPException

    from local_operator.server.routes.desktop_sessions import errors
    from local_operator.session.runtime.launch import ActionableConnectionError

    generic = "Session owner is unavailable. Reconnect and reconcile before retrying."
    # The ladder takes its request now (it logs the route and the volume the
    # store lives on), so this drives it the way a route does.
    request = cast(
        Any,
        SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace()),
            method="POST",
            url=SimpleNamespace(path="/v1/desktop/sessions/abc/messages"),
            path_params={"session_id": "abc"},
        ),
    )

    async def relay(error: BaseException) -> dict[str, Any]:
        with pytest.raises(HTTPException) as raised:
            async with errors(request):
                raise error
        assert raised.value.status_code == 503
        # ``HTTPException.detail`` is declared ``str``; this ladder answers a
        # coded OBJECT, so the cast is the test's claim about the shape it is
        # asserting rather than a narrowing pyright could make on its own.
        detail = cast("dict[str, Any]", raised.value.detail)
        assert detail["code"] == "runtime_unreachable"
        return detail

    leaky = [
        ConnectionError(
            "owner socket unreachable: [Errno 61] Connect call failed ('127.0.0.1', 54321)"
        ),
        ConnectionError("owner moved to another conversation (abc123secretsession)"),
        ConnectionError("owner replied 'refused', not its state"),
        ConnectionError("owner runs protocol v1; attach needs >= 2"),
    ]
    for error in leaky:
        detail = await relay(error)
        assert detail["text"] == generic, detail
        # The specific values from the reproduction must be absent, not merely
        # reworded: these are an internal port and another session's identifier.
        assert "54321" not in detail["text"]
        assert "abc123secretsession" not in detail["text"]
        assert "127.0.0.1" not in detail["text"]

    # The vetted sentence still survives -- suppressing it would re-break the
    # "no model provider configured" case this relay exists to report (QA Q1).
    vetted = (
        "No model provider is configured yet. Connect one in Settings > Providers, "
        "then send the message again."
    )
    assert (await relay(ActionableConnectionError(vetted)))["text"] == vetted


@pytest.mark.asyncio
async def test_served_list_order_is_the_catalogs_rank(tmp_path):
    """The HTTP surface inherits `rank_entries`, wake key included.

    `DesktopSessions.list` orders through `load_catalog` -> `rank_entries`, so
    every ordering key the sidebar gains lands on this endpoint too -- the wake
    key among them. That is easy to miss because the mobile daemon has its OWN
    sort and is genuinely untouched by the same change, so "the catalog decides"
    holds for one remote surface and not the other. Asserting the served order
    IS `rank_entries` keeps the desktop half honest without restating the ladder
    here: if the two ever diverge this fails, whichever one moved.
    """
    from local_operator.session.catalog import load_catalog, rank_entries
    from local_operator.wakes import store as wake_store

    # Cold sessions only, so the tier ties and the wake key is what decides.
    # The armed session is the OLDEST, which is exactly where birth date alone
    # would sort it last.
    for session_id, created in [("newest", 300), ("middle", 200), ("armed", 100)]:
        path = tmp_path / "sessions" / session_id
        path.mkdir(parents=True)
        (path / "created_at.json").write_text(str(created))
        (path / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(tmp_path)}))
    wake_store.write_entry(
        tmp_path,
        "armed",
        cwd=str(tmp_path),
        schedules=[{"id": "w1", "next_due_at": 10**12}],
    )

    served = [row["id"] for row in (await DesktopSessions(tmp_path).list(50)).rows]
    catalog = load_catalog(tmp_path, limit=50)
    assert served == [entry.id for entry in catalog]
    # Re-ranked from a SHUFFLED input, so this pins the sort rather than merely
    # agreeing that two calls returned the same list.
    assert served == [entry.id for entry in rank_entries(catalog[::-1])]
    # And concretely: the armed row leads despite being the oldest.
    assert served == ["armed", "newest", "middle"]


# ---------------------------------------------------------------------------
# ``last_user_at``: the Running section's clock, on the SERVED rows.
#
# The tracker's own behaviour is pinned in tests/unit/session/test_last_user.py;
# these assertions are about the WIRE half — the projection that decides which
# rows buy a scan, and the always-present key the renderer's merge rule needs.
# ---------------------------------------------------------------------------


def _typed_user_row(text: str, ts: float) -> dict[str, Any]:
    """One typed user row in the writer's compact shape (``TranscriptEntry``)."""
    return {
        "id": "u" * 24,
        "ts": ts,
        "type": "message",
        "payload": {"kind": "message", "role": "user", "content": [{"text": text}]},
    }


def _assistant_row(text: str, ts: float) -> dict[str, Any]:
    return {
        "id": "a" * 24,
        "ts": ts,
        "type": "message",
        "payload": {"kind": "message", "role": "assistant", "content": [{"text": text}]},
    }


def _append_transcript(session_dir: Path, *entries: dict[str, Any]) -> None:
    with (session_dir / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, separators=(",", ":")) + "\n")


@pytest.mark.asyncio
async def test_the_last_user_key_is_on_every_local_row_and_off_page(tmp_path):
    """The key is ALWAYS PRESENT on every local row — `pinned`'s rule.

    Both populations come from ONE projection (see ``list()``'s comment), so the
    off-page pinned row carries exactly the fields a page row carries. With no
    live record on any session, the value is ``null`` — and ``null`` here is the
    key's own answer ("not computed"), stated rather than omitted, because the
    renderer's merge reads an absent key as no claim.
    """
    from local_operator.tui.sidebar_pins import read_pins, set_pin
    from tests.unit.server.test_desktop_feed import _listable_session

    for index in range(4):
        sid = f"user{index:08x}"
        directory = _listable_session(tmp_path, sid)
        (directory / "created_at.json").write_text(str(1000.0 + index))
        _append_transcript(directory, _typed_user_row("hello", 1000.0 + index))
    pinned_sid = "user00000000"  # the OLDEST: below a page of 2
    set_pin(tmp_path, pinned_sid, True)
    assert read_pins(tmp_path) == [pinned_sid]

    page = await DesktopSessions(tmp_path).list(2)

    assert [row["id"] for row in page.off_page] == [pinned_sid]
    for row in (*page.rows, *page.off_page):
        assert "last_user_at" in row
        assert row["last_user_at"] is None, (
            "no live record on any row: the value is not computed, and null is "
            "the key's own answer rather than an omission"
        )


@pytest.mark.asyncio
async def test_a_running_rows_value_is_the_newest_typed_ts_and_activity_does_not_move_it(
    tmp_path,
):
    """A float for a live row, and it moves on a SEND, not on a response.

    This is the operator's report in one test: ``mtime`` advances when any row
    lands, so a response streaming in re-sorted the Running section; this value
    must not. The append half is asserted through the real listing twice, so
    both the cold read and the memoised warm read are on the path.
    """
    from tests.unit.server.test_desktop_feed import _listable_session, _record_publish

    sid = "busy00000001"
    directory = _listable_session(tmp_path, sid)
    _append_transcript(directory, _typed_user_row("the question", 100.0))
    _record_publish(tmp_path, sid, busy=True)

    page = await DesktopSessions(tmp_path).list(50)
    row = next(row for row in page.rows if row["id"] == sid)
    assert row["status"]["code"] == "busy"
    assert row["last_user_at"] == 100.0
    assert isinstance(row["last_user_at"], float)

    # A RESPONSE STREAMING IN MUST NOT MOVE THE ORDER.
    _append_transcript(directory, _assistant_row("working", 150.0), _assistant_row("more", 160.0))
    page = await DesktopSessions(tmp_path).list(50)
    row = next(row for row in page.rows if row["id"] == sid)
    assert row["last_user_at"] == 100.0

    # A SEND DOES.
    _append_transcript(directory, _typed_user_row("a second question", 200.0))
    page = await DesktopSessions(tmp_path).list(50)
    row = next(row for row in page.rows if row["id"] == sid)
    assert row["last_user_at"] == 200.0


@pytest.mark.asyncio
async def test_delegating_is_covered_and_idle_is_not_computed(tmp_path):
    """The predicate question the design memo left open, answered on the wire.

    The concern: a ``delegating`` row (subagents_running/queued > 0) might carry
    an empty ``live_state`` and be missed by a ``live_state or pending`` test.
    It cannot be: ``delegating`` is a property of counts only a LIVE record
    reports, and a live record always yields a non-empty ``live_state`` (the
    assertion below pins "idle" for exactly this row). The exact six-code set
    still ships rather than that superset, because the superset also covers
    ``attached``/``idle`` rows — the UI's Today section — and would pay a cold
    scan per resident session for a value no reader consumes. ``waiting`` is the
    sixth: a live record's foreground wait, not an idle/attached resident.
    """
    from local_operator.session.catalog import RUNNING_STATUS_CODES
    from tests.unit.server.test_desktop_feed import (
        _FOREIGN_LIVE_PID,
        _extra_live_pid,
        _listable_session,
        _record_publish,
    )

    assert RUNNING_STATUS_CODES == {
        "busy",
        "delegating",
        "approval",
        "answer",
        "wedged",
        "waiting",
    }

    delegating = _listable_session(tmp_path, "deleg0000002")
    _append_transcript(delegating, _typed_user_row("delegate this", 222.0))
    approval = _listable_session(tmp_path, "appr00000003")
    _append_transcript(approval, _typed_user_row("approve?", 333.0))
    idle = _listable_session(tmp_path, "idle00000004")
    _append_transcript(idle, _typed_user_row("old chat", 444.0))

    # Three records need three LIVE pids; one pid holds one record.
    with _extra_live_pid() as spawned_pid:
        _record_publish(
            tmp_path, "deleg0000002", pid=spawned_pid, detached=True, subagents_running=1
        )
        _record_publish(
            tmp_path, "appr00000003", pid=_FOREIGN_LIVE_PID, detached=True, pending="approval"
        )
        _record_publish(tmp_path, "idle00000004", pid=os.getpid(), detached=True)
        page = await DesktopSessions(tmp_path).list(50)

    by_id = {row["id"]: row for row in page.rows}
    covered = by_id["deleg0000002"]
    assert covered["status"]["code"] == "delegating"
    assert covered["last_user_at"] == 222.0, "a delegating row IS a Running row"
    assert covered["live_state"] == "idle", (
        "not empty — so even `live_state or pending` would have covered it; the "
        "exact set is chosen for cost, not to dodge a miss"
    )
    pending = by_id["appr00000003"]
    assert pending["status"]["code"] == "approval"
    assert pending["last_user_at"] == 333.0
    resident = by_id["idle00000004"]
    assert resident["status"]["code"] == "idle"
    assert "last_user_at" in resident
    assert resident["last_user_at"] is None, "idle rows are Today's, and pay no scan"


@pytest.mark.asyncio
async def test_durable_attachment_is_readable_without_starting_an_owner(tmp_path):
    """A digest from a history row resolves to bytes on a cold conversation.

    This is the read that makes durable images renderable at all: `/history`
    serves rows verbatim, and an image block over the externalisation floor is a
    digest with the payload stripped, so a reader that cannot resolve a digest
    can only ever know an image WAS there.

    It deliberately does NOT go through `DesktopSessions.session`. A finished
    conversation's screenshot must be readable without starting an owner
    process, which is the same argument `acknowledge_attention` already makes
    for a read receipt -- and the assertion that no bridge was created is what
    keeps a later refactor from quietly acquiring one per image.
    """
    from local_operator.session.attachments import ATTACHMENTS_DIRNAME, AttachmentStore

    raw = b"\x89PNG\r\n\x1a\nnot-a-real-png-but-real-bytes"
    store = AttachmentStore(tmp_path / ATTACHMENTS_DIRNAME)
    ref = store.put(base64.b64encode(raw).decode("ascii"), "image/png")
    assert ref is not None

    session = tmp_path / "sessions" / "0123456789ab"
    session.mkdir(parents=True)
    (session / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(tmp_path)}))

    pool = DesktopSessions(tmp_path)
    attachment = await pool.attachment("0123456789ab", ref.digest)
    # This cold local-store fixture must return bytes, not a peer streaming handle.
    assert isinstance(attachment, tuple)
    data, mime_type = attachment
    assert data == raw and mime_type == "image/png"
    assert pool.bridges == {}

    # A miss is ordinary, not a fault: the store's own contract is that an
    # interrupted write or a hand-pruned store degrades to a placeholder, and
    # `errors()` maps KeyError to 404 rather than letting it reach a 500.
    with pytest.raises(KeyError):
        await pool.attachment("0123456789ab", "f" * 32)
    # A well-formed id whose directory is simply absent. This reaches the
    # `is_dir()` check ONLY -- `ffffffffffff` already satisfies `SESSION_ID`,
    # so it says nothing about either gate. The two tests below carry those.
    with pytest.raises(KeyError):
        await pool.attachment("ffffffffffff", ref.digest)


@pytest.mark.asyncio
async def test_attachment_refuses_a_session_id_that_is_not_the_session_shape(tmp_path):
    """The shape guard rejects before a path is built, not after.

    `self.root / "sessions" / session_id` turns the id straight into a path, so
    an id carrying `..` would climb out of the sessions namespace and read a
    sibling directory's marker. Unlike the digest, the session id has no
    route-declaration pattern -- `SESSION_ID.fullmatch` inside the read IS the
    whole gate, which is why it needs a case that a merely-absent directory
    cannot satisfy: this id is one `is_dir()` alone would also reject, so the
    assertion is that the ESCAPE never happens rather than that the read
    missed. The planted marker is what distinguishes the two -- with the guard
    removed the traversal resolves onto a real directory.
    """
    from local_operator.session.attachments import ATTACHMENTS_DIRNAME, AttachmentStore

    raw = b"\x89PNG\r\n\x1a\ntraversal-target"
    ref = AttachmentStore(tmp_path / ATTACHMENTS_DIRNAME).put(
        base64.b64encode(raw).decode("ascii"), "image/png"
    )
    assert ref is not None
    # A real directory one level above the sessions namespace, so a guard-free
    # read would find `is_dir()` true and `is_user_session()` true and serve.
    outside = tmp_path / "sessions" / ".." / "elsewhere"
    outside.mkdir(parents=True)
    pool = DesktopSessions(tmp_path)

    with pytest.raises(KeyError):
        await pool.attachment("../elsewhere", ref.digest)
    with pytest.raises(KeyError):
        await pool.attachment("0123456789AB", ref.digest)
    assert outside.is_dir(), "the traversal target must exist, or this proves nothing"


@pytest.mark.asyncio
async def test_attachment_refuses_a_subagent_origin_session(tmp_path):
    """A delegated run's screenshots are not the desktop surface's to serve.

    A subagent session is a machine's own work the user never opened, and the
    desktop surface does not list it anywhere else either. `is_user_session` is
    the ONLY thing keeping this route out of those conversations, and it is a
    one-token edit away from removal -- so the case is an existing directory
    that differs from the passing one in nothing but its origin marker,
    written by the production `mark_session_origin` rather than hand-forged.

    Canaried in both directions on purpose: the same digest and an identically
    built directory WITHOUT the marker must serve, or a passing assertion here
    would only mean the fixture was broken.
    """
    from local_operator.resume import ORIGIN_SUBAGENT, mark_session_origin
    from local_operator.session.attachments import ATTACHMENTS_DIRNAME, AttachmentStore

    raw = b"\x89PNG\r\n\x1a\nsubagent-screenshot"
    ref = AttachmentStore(tmp_path / ATTACHMENTS_DIRNAME).put(
        base64.b64encode(raw).decode("ascii"), "image/png"
    )
    assert ref is not None

    def make(session_id: str) -> Any:
        directory = tmp_path / "sessions" / session_id
        directory.mkdir(parents=True)
        (directory / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(tmp_path)}))
        return directory

    users = make("0123456789ab")
    child = make("abcdef012345")
    mark_session_origin(child, ORIGIN_SUBAGENT, label="review", agent="reviewer")
    pool = DesktopSessions(tmp_path)

    # The marker is the only difference, so the user session must still serve.
    attachment = await pool.attachment("0123456789ab", ref.digest)
    assert isinstance(attachment, tuple)
    data, _ = attachment
    assert data == raw and users.is_dir()
    with pytest.raises(KeyError):
        await pool.attachment("abcdef012345", ref.digest)


def test_attachment_digest_shape_is_enforced_by_the_route_declaration():
    """Traversal is unreachable by construction, not by a handler check.

    The store turns a digest straight into `<root>/<digest>.bin`, so the only
    safe place for the constraint is the path declaration: FastAPI rejects a
    non-matching path before the handler runs, and no later edit inside the
    handler can route around it. Asserting on the published schema rather than
    on a string literal is what keeps this true if the annotation moves.
    """
    from local_operator.server.app import app

    schema = app.openapi()
    path = "/v1/desktop/sessions/{session_id}/attachments/{digest}"
    digest = next(
        parameter
        for parameter in schema["paths"][path]["get"]["parameters"]
        if parameter["name"] == "digest"
    )
    assert digest["schema"]["pattern"] == r"^[a-f0-9]{32}$"
    # And the response is raw bytes rather than the CRUD envelope: a JSON
    # envelope has nowhere to put an image.
    assert "application/json" not in schema["paths"][path]["get"]["responses"]["200"].get(
        "content", {}
    )


@pytest.mark.asyncio
async def test_attachment_route_sets_no_cache_control_of_its_own(tmp_path):
    """Caching belongs to the boundary, and this asserts the layer that owns it.

    An earlier draft set `public, max-age=31536000, immutable` on this route.
    That header never reached the wire, because `managed_desktop_boundary`
    overwrites `Cache-Control` for everything under `/v1/desktop/` -- which is
    exactly why an assertion made THROUGH the middleware cannot pin this down:
    the effective value is `no-store` on the fixed tree AND on a tree where the
    route re-adds `immutable`, so such a test passes on both and detects
    nothing. The regression is a claim the route makes about caching, so the
    assertion has to read the route's OWN response before anything rewrites it.

    Calling the endpoint function directly is what makes that possible. The
    wire-level companion below keeps the effective header covered too; neither
    assertion substitutes for the other.
    """
    from local_operator.server.routes.desktop_sessions import attachment
    from local_operator.session.attachments import ATTACHMENTS_DIRNAME, AttachmentStore

    raw = b"\x89PNG\r\n\x1a\nuncached"
    ref = AttachmentStore(tmp_path / ATTACHMENTS_DIRNAME).put(
        base64.b64encode(raw).decode("ascii"), "image/png"
    )
    assert ref is not None
    session = tmp_path / "sessions" / "0123456789ab"
    session.mkdir(parents=True)
    (session / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(tmp_path)}))

    state = SimpleNamespace(
        desktop_sessions=DesktopSessions(tmp_path),
        config_manager=SimpleNamespace(config_dir=tmp_path),
    )
    request = cast(Any, SimpleNamespace(app=SimpleNamespace(state=state)))
    response = await attachment("0123456789ab", ref.digest, request)

    assert response.body == raw
    assert "cache-control" not in response.headers
    # And the header the route DOES own is on that same pre-middleware response.
    assert response.headers["x-content-type-options"] == "nosniff"


@pytest.mark.asyncio
async def test_attachment_bytes_are_not_cached_by_any_shared_cache(tmp_path, monkeypatch):
    """The digest is content-addressed, and the response is still `no-store`.

    An `immutable` header would be correct about the BYTES and wrong about the
    RESPONSE: `managed_desktop_boundary` marks everything under `/v1/desktop/`
    no-store because it is bearer-gated session data. This is the WIRE half --
    it proves the boundary is in force for this path, which is what makes the
    route's silence above the correct behaviour rather than an omission.
    """
    from fastapi.testclient import TestClient

    from local_operator.server.app import app
    from local_operator.session.attachments import ATTACHMENTS_DIRNAME, AttachmentStore

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "token")
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    raw = b"\x89PNG\r\n\x1a\nbytes"
    ref = AttachmentStore(tmp_path / ATTACHMENTS_DIRNAME).put(
        base64.b64encode(raw).decode("ascii"), "image/png"
    )
    assert ref is not None
    session = tmp_path / "sessions" / "0123456789ab"
    session.mkdir(parents=True)
    (session / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(tmp_path)}))
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    app.state.desktop_sessions = DesktopSessions(tmp_path)

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        response = client.get(
            f"/v1/desktop/sessions/0123456789ab/attachments/{ref.digest}",
            headers={"Authorization": "Bearer token"},
        )
    assert response.status_code == 200
    assert response.content == raw
    assert response.headers["content-type"] == "image/png"
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.asyncio
async def test_stored_mime_is_allowlisted_before_it_becomes_a_header(tmp_path):
    """A sidecar cannot choose this response's `Content-Type`.

    The store records the mime its CALLER supplied and never verifies the
    sidecar: `transcript._externalize_attachments` copies `block["mime_type"]`
    verbatim with no allowlist of its own. No ingress puts a non-image mime in
    the store today, but that is a property of callers upstream, and this
    boundary is what pays if one changes -- so it is asserted HERE rather than
    assumed there.

    Three cases, each a real failure rather than a hypothetical:

    - `text/html` and `image/svg+xml` round-trip out of the store and, unfixed,
      are served as active content from an authenticated local port. `svg+xml`
      is in `routes/static.py`'s broader list and deliberately NOT in this one.
    - A CRLF-bearing mime is not merely wrong, it is unserveable: h11 rejects
      the header and the client gets no response at all, which contradicts this
      route's documented "404, never 500".

    Every one must degrade to opaque bytes while the BODY still arrives intact
    -- the fix is a refusal to label, not a refusal to serve.
    """
    from local_operator.server.routes.desktop_sessions import (
        ATTACHMENT_FALLBACK_MIME,
        attachment,
    )
    from local_operator.session.attachments import ATTACHMENTS_DIRNAME, AttachmentStore

    store = AttachmentStore(tmp_path / ATTACHMENTS_DIRNAME)
    session = tmp_path / "sessions" / "0123456789ab"
    session.mkdir(parents=True)
    (session / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(tmp_path)}))
    state = SimpleNamespace(
        desktop_sessions=DesktopSessions(tmp_path),
        config_manager=SimpleNamespace(config_dir=tmp_path),
    )
    request = cast(Any, SimpleNamespace(app=SimpleNamespace(state=state)))

    hostile = {
        "text/html": b"<script>alert(document.domain)</script>",
        "image/svg+xml": b"<svg xmlns='http://www.w3.org/2000/svg'><script/></svg>",
        "image/png\r\nX-Injected: yes": b"\x89PNG\r\n\x1a\ncrlf",
        "application/x-msdownload": b"MZ\x90\x00executable",
    }
    for mime, raw in hostile.items():
        ref = store.put(base64.b64encode(raw).decode("ascii"), mime)
        assert ref is not None
        # The store really did keep the hostile value -- otherwise this test
        # would be asserting against an input that never reaches the boundary.
        assert store.get(ref.digest) == (base64.b64encode(raw).decode("ascii"), mime)
        response = await attachment("0123456789ab", ref.digest, request)
        assert response.media_type == ATTACHMENT_FALLBACK_MIME, mime
        assert "\r" not in response.headers["content-type"], mime
        assert "html" not in response.headers["content-type"], mime
        # Refusing the label must not corrupt the bytes.
        assert response.body == raw, mime

    # And the allowlisted types still pass through untouched, or the fix would
    # be a blanket downgrade that breaks every real screenshot.
    for mime in ("image/png", "image/jpeg", "image/gif", "image/webp"):
        raw = b"\x89PNG\r\n\x1a\n" + mime.encode("ascii")
        ref = store.put(base64.b64encode(raw).decode("ascii"), mime)
        assert ref is not None
        response = await attachment("0123456789ab", ref.digest, request)
        assert response.media_type == mime
        assert response.body == raw


async def _seed_searchable_session(root: Path, session_id: str, *, opener: str, body: str) -> None:
    """A real canonical session on disk, written through the real transcript.

    Async rather than an ``asyncio.run`` wrapper because every caller already
    runs inside the event loop the test client owns.
    """
    from local_operator.harness.types import Message, TextContent
    from local_operator.session.transcript import Transcript

    session = root / "sessions" / session_id
    session.mkdir(parents=True, exist_ok=True)
    transcript = Transcript(session)
    for role, text in (("user", opener), ("assistant", body)):
        await transcript.append_message(
            Message(role=cast(Any, role), content=[TextContent(text=text)])
        )


@pytest.mark.asyncio
async def test_search_finds_a_session_by_what_was_said_in_it(tmp_path, monkeypatch):
    """The whole point of the route: a session whose opener says nothing about
    the subject it became is still findable by the subject.

    Driven over real loopback HTTP through the app, because the thing being
    verified is the WIRE contract the desktop chat search consumes — a unit call
    into the search module would not exercise the route, its auth gate, or the
    response model.
    """
    from fastapi.testclient import TestClient

    from local_operator.server.app import app
    from local_operator.session.session_search import RANK_BODY

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "token")
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    await _seed_searchable_session(
        tmp_path,
        "aaaa1111",
        opener="hey can you look at this thing",
        body="The retention sweep is evicting live session directories.",
    )
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    app.state.desktop_sessions = DesktopSessions(tmp_path)

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        denied = client.get("/v1/desktop/sessions/search?q=retention")
        assert denied.status_code in (401, 403)
        response = client.get(
            "/v1/desktop/sessions/search?q=retention",
            headers={"Authorization": "Bearer token"},
        )

    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["query"] == "retention"
    assert [row["id"] for row in result["sessions"]] == ["aaaa1111"]
    # The row's own name does not contain the query, so the answer says why it
    # surfaced rather than leaving the client to guess.
    assert result["sessions"][0]["body_match"] is True
    assert result["sessions"][0]["rank"] == RANK_BODY
    assert result["sessions"][0]["name"] == "hey can you look at this thing"


@pytest.mark.asyncio
async def test_search_is_declared_before_the_session_id_route(tmp_path, monkeypatch):
    """FastAPI matches in declaration order, so a parent route declared first
    would swallow ``/v1/desktop/sessions/search`` and answer with a session
    snapshot (a 404 for an id that does not exist) instead of search results.
    Pinned on the routing table itself, not on one request's outcome: a later
    edit that reorders the handlers is what this catches."""
    from fastapi.testclient import TestClient

    from local_operator.server.app import _iter_routes, app

    paths = [
        path
        for path, _methods in _iter_routes(app.routes)
        if path.startswith("/v1/desktop/sessions")
    ]
    assert paths.index("/v1/desktop/sessions/search") < paths.index(
        "/v1/desktop/sessions/{session_id}"
    )

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "token")
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    app.state.desktop_sessions = DesktopSessions(tmp_path)
    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        response = client.get(
            "/v1/desktop/sessions/search?q=", headers={"Authorization": "Bearer token"}
        )
    assert response.status_code == 200, response.text
    assert response.json()["result"]["sessions"] == []


@pytest.mark.asyncio
async def test_an_oversized_or_invalid_query_is_refused_without_echoing_it(tmp_path, monkeypatch):
    """The query is bounded at the boundary, and the refusal must not quote the
    rejected input back: this route sits under `/v1/desktop/`, where pydantic's
    default 422 body would echo whatever the caller sent."""
    from fastapi.testclient import TestClient

    from local_operator.server.app import app

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "token")
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    app.state.desktop_sessions = DesktopSessions(tmp_path)
    secret_looking = "x" * 300

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        too_long = client.get(
            f"/v1/desktop/sessions/search?q={secret_looking}",
            headers={"Authorization": "Bearer token"},
        )
        bad_limit = client.get(
            "/v1/desktop/sessions/search?q=ok&limit=501",
            headers={"Authorization": "Bearer token"},
        )

    assert too_long.status_code == 422
    assert secret_looking not in too_long.text
    assert bad_limit.status_code == 422


@pytest.mark.asyncio
async def test_a_warm_whose_engage_fails_is_still_a_success_for_the_caller(tmp_path, monkeypatch):
    """R3: an engage failure must never reach a user who has only typed.

    The warm is fired speculatively from the renderer's composer, so any
    non-2xx it can produce becomes an error banner triggered BY TYPING. The
    state at return time is honestly "an engage was started"; whether that
    engage then dies of a missing provider or a refused dial is the SEND's
    problem to report, and the send still reports it through its own
    ConnectionError ladder.
    """
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.server.routes import desktop_sessions as routes

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "warm-token")
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes.router)
    sid = await pool.create(str(tmp_path))

    failures: list[BaseException] = []

    async def exploding_bind(*, foreground: bool = True) -> None:
        error = ConnectionError("no runtime for this test")
        failures.append(error)
        raise error

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer warm-token"},
    ) as client:
        async with pool.session(sid) as bridge:
            assert bridge.remote is not None
            monkeypatch.setattr(bridge.remote, "_ensure_bound", exploding_bind)
            response = await client.post(f"/v1/desktop/sessions/{sid}/warm", json={})
            assert response.status_code == 200, response.text
            assert response.json()["result"]["state"] == "warming"
            task = bridge.warm_task
            assert task is not None
            # The task must SWALLOW it, not merely fail out of band: an
            # unretrieved exception would also surface as a warning the
            # operator has to read.
            await task
            assert task.exception() is None
    assert failures, "the engage was never actually attempted"
    await pool.close()


@pytest.mark.asyncio
async def test_detaching_a_bridge_cancels_the_warm_it_started(tmp_path):
    """R5: a warm must not outlive the facade it was started against.

    An engage landing after `dispose()` holds a freshly spawned runtime
    resident with no viewer left to release it — the TUI shipped exactly this
    leak once, where a session swap's engage kept the old runtime up for the
    process's life.
    """
    entered = asyncio.Event()

    async def never_finishes(*, foreground: bool = True) -> None:
        entered.set()
        await asyncio.sleep(3600)

    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        bridge.remote._ensure_bound = never_finishes  # type: ignore[method-assign]
        assert await bridge.warm() == "warming"
        task = bridge.warm_task
        assert task is not None
        await asyncio.wait_for(entered.wait(), timeout=10)
    # Leaving the context detaches the last user, which must take the warm with
    # it rather than leaving it parked on the loop.
    assert task.cancelled() or task.done()
    assert bridge.warm_task is None
    await pool.close()


@pytest.mark.asyncio
async def test_a_mid_resync_viewer_still_interrupts_a_live_turn(tmp_path, monkeypatch):
    """MAJOR-1: `is_cold` is NOT "there is no owner", and reading it as one is
    this PR's own defect class arriving through this route's new door.

    ``is_cold`` is three disjuncts and its third is ``not _ready_for_events`` —
    a RESYNC state, true of a CONNECTED, SERVING session for the whole of a
    frontend sync plus a history page load (the degraded-delta resync path is
    production-reachable for every follower, not gated on any facade). Gating
    the no-dial branch on it therefore answered ``idle`` for a session whose
    turn was streaming, with an empty receipt and nothing stopped: a press
    reported as success that did nothing, which is exactly what this route was
    written to stop doing.

    This test FAILS before the fix — the connection is live, the roster is
    synced and ``streaming`` is True, and the only thing unusual is that the
    viewer is mid-refresh.
    """
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.server.routes import desktop_sessions as routes

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "interrupt-token")
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes.router)
    sid = await pool.create(str(tmp_path))

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer interrupt-token"},
    ) as client:
        async with pool.session(sid) as bridge:
            assert bridge.remote is not None
            owner = InterruptClient(receipt="stopping this turn")
            bridge.remote._client = owner  # type: ignore[assignment]
            _publish_roster(bridge, streaming=True)
            # The resync state, and THE ONLY difference from a plain live press:
            # the socket is up (``owner_reachable`` is True) while the event feed
            # is mid-refresh.
            bridge.remote._ready_for_events = False
            assert bridge.remote.is_cold, "the fixture is not the state under test"
            assert bridge.remote.owner_reachable, "the owner is live"

            response = await client.post(
                f"/v1/desktop/sessions/{sid}/interrupt", json={"request_id": str(uuid.uuid4())}
            )
            assert response.status_code == 200, response.text
            result = response.json()["result"]
            assert result["status"] == "interrupted", result
            assert result["receipt"] == "stopping this turn", result
            assert owner.ops == ["abort"], "a live, mid-resync owner was never dialled"
    await pool.close()


@pytest.mark.asyncio
async def test_a_live_turn_behind_a_stale_mirror_is_not_idle(tmp_path, monkeypatch):
    """The 2026-10-07 incident: a live turn behind a mirror that cannot vouch.

    The follower's canonical folds stall while its own re-sync is parked behind
    the owner's op chain (``session/runtime/server.py`` chains ops per
    connection — a slow head op parks the rest, and each caller times out at
    ``ACK_TIMEOUT_S``), so the store is FROZEN at the last turn boundary while
    the live turn's deltas buffer behind the sync. ``_work_is_running`` then
    reads false on every term — not because the owner has nothing to stop, but
    because this mirror cannot see the turn — and the route answered ``idle``
    without dialling. That is the incident's shape: four stop presses
    (receipts 3891-3894) were answered ``idle`` while the UI painted live work,
    and the turn was never stopped.

    THIS TEST FAILS BEFORE THE FIX — the owner is reachable and the abort would
    land; the stale ``False`` must not be presented as the owner's own answer.
    """
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.server.routes import desktop_sessions as routes

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "[redacted]")
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes.router)
    sid = await pool.create(str(tmp_path))

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer [redacted]"},
    ) as client:
        async with pool.session(sid) as bridge:
            assert bridge.remote is not None
            owner = InterruptClient(receipt="stopping this turn")
            bridge.remote._client = owner  # type: ignore[assignment]
            # What the follower last SAW: a live roster...
            _publish_roster(bridge, streaming=True, activity_phase="responding")
            # ...and then its LAST canonical fold, a turn boundary. The new
            # turn's deltas are buffered behind the parked re-sync and are not
            # in this store at all — the mirror does not know they exist.
            _publish_roster(bridge, streaming=False)
            # The re-sync is in flight, so the canonical feed is not advancing:
            # the state above may lag the owner by any amount.
            bridge.remote._ready_for_events = False
            assert bridge.remote.is_cold, "the fixture is not the state under test"
            assert bridge.remote.owner_reachable, "the owner is live"

            response = await client.post(
                f"/v1/desktop/sessions/{sid}/interrupt", json={"request_id": str(uuid.uuid4())}
            )
            assert response.status_code == 200, response.text
            result = response.json()["result"]
            # THE CONTRACT: a press must not be answered ``idle`` while the
            # follower cannot PROVE the owner idle. The owner's own receipt is
            # the answer instead.
            assert result["status"] == "interrupted", result
            assert result["receipt"] == "stopping this turn", result
            assert owner.ops == ["abort"], "a live turn behind a stale mirror was never dialled"
    await pool.close()


@pytest.mark.asyncio
async def test_a_live_turn_behind_an_owed_canonical_resync_is_not_idle(tmp_path, monkeypatch):
    """The other half of the stall: a WARM mirror that KNOWS it is missing a delta.

    A degraded delta sheds its body to stay under the socket limit, so the store
    is missing whatever fields that frame carried; the canonical re-sync owed
    for it (``_frontend_resync_pending``) keeps timing out behind the same
    parked op chain. Between attempts the event feed is OPEN again — so a
    readiness-only check would vouch for this store — while the one flag that
    says "this mirror cannot account for a delta it was sent" stands. If the
    missing delta was the turn's start, ``_work_is_running`` reads false on a
    session that is streaming.

    THIS TEST FAILS BEFORE THE FIX — ``_ready_for_events`` is true, ``is_cold``
    is false, and the route read the under-report as settled.
    """
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.server.routes import desktop_sessions as routes

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "[redacted]")
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes.router)
    sid = await pool.create(str(tmp_path))

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer [redacted]"},
    ) as client:
        async with pool.session(sid) as bridge:
            assert bridge.remote is not None
            owner = InterruptClient(receipt="stopping this turn")
            bridge.remote._client = owner  # type: ignore[assignment]
            bridge.remote._ready_for_events = True
            _publish_roster(bridge, streaming=True, activity_phase="responding")
            _publish_roster(bridge, streaming=False)
            # The owed re-sync: a shed delta's fields are missing until it
            # lands, so this store is not allowed to speak for the owner.
            bridge.remote._frontend_resync_pending = True
            assert not bridge.remote.is_cold, "the fixture must be a WARM mirror"
            assert bridge.remote.owner_reachable, "the owner is live"

            response = await client.post(
                f"/v1/desktop/sessions/{sid}/interrupt", json={"request_id": str(uuid.uuid4())}
            )
            assert response.status_code == 200, response.text
            result = response.json()["result"]
            assert result["status"] == "interrupted", result
            assert result["receipt"] == "stopping this turn", result
            assert owner.ops == ["abort"], "a debt-owing mirror was trusted as settled"
    await pool.close()


@pytest.mark.asyncio
async def test_a_live_turn_behind_a_recovering_dial_is_not_idle(tmp_path, monkeypatch):
    """The recovery window: the socket dropped mid-turn, and the press must not
    claim ``idle`` from a mirror whose dial is gone.

    A dropped socket says nothing about the turn — a send timeout under a
    stalled loop is the common cause, and ``_suspect_generation`` literally
    records the turn that was live at the drop. Recovery owns the dial until it
    re-binds (bounded at ``COLD_FALLBACK_S``), so this press cannot be
    delivered; the honest answer is the ladder's 503, not ``idle``. Answering
    ``idle`` here is the incident's class one door over: "nothing to stop" is a
    claim this viewer cannot prove, and the user walks away believing a live
    turn was ended.

    THIS TEST FAILS BEFORE THE FIX — recovery leaves ``owner_reachable`` false,
    which the route folds into the same ``idle`` as a cold session.
    """
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.server.routes import desktop_sessions as routes

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "[redacted]")
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes.router)
    sid = await pool.create(str(tmp_path))

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer [redacted]"},
    ) as client:
        async with pool.session(sid) as bridge:
            assert bridge.remote is not None
            owner = InterruptClient(receipt="stopping this turn")
            bridge.remote._client = owner  # type: ignore[assignment]
            bridge.remote._ready_for_events = True
            _publish_roster(bridge, streaming=True, activity_phase="responding")
            # The pump's own order: ``_connected`` is false BEFORE the host's
            # disconnect handler runs (``attach_client``'s pump end).
            owner.connected = False
            bridge.remote._on_disconnected("owner connection reset")
            assert bridge.remote.recovering, "the fixture is not the state under test"
            assert not bridge.remote.owner_reachable, "recovery owns the dial"

            response = await client.post(
                f"/v1/desktop/sessions/{sid}/interrupt", json={"request_id": str(uuid.uuid4())}
            )
            assert response.status_code == 503, response.text
            detail = response.json()["detail"]
            assert detail["code"] == "runtime_unreachable", detail
            assert detail["text"] == (
                "Session owner is unavailable. Reconnect and reconcile before retrying."
            ), detail
            assert owner.ops == [], "the dead dial was asked for a receipt it cannot serve"
    await pool.close()


@pytest.mark.asyncio
async def test_a_quiet_mirror_behind_a_recovering_dial_is_not_idle(tmp_path, monkeypatch):
    """The ``_recovering`` disjunct on its own: a settled-looking mirror behind a
    dial that recovery owns.

    The sibling test above freezes a LIVE turn at the drop, so its press is
    already owed a dial by ``_work_is_running``. This one publishes a boundary
    instead — the drop landed between turns and the last canonical fold reports
    no work — with every OTHER term of ``canonical_current`` deliberately quiet
    (synced, no owed re-sync), which leaves exactly one term between this press
    and a false ``idle``: ``_recovering``. Sabotage check (review round 1, S3a):
    drop that disjunct alone and this is the only test that reds — the shortcut
    reads the boundary as settled and answers ``idle`` while recovery still owns
    the dial. The boundary fold predates the drop, and what the owner did after
    it is unobservable until recovery re-binds: nothing here may be called
    settled.

    THIS TEST FAILS WITHOUT THE DISJUNCT — and with it the press answers 503
    (never ``idle``): no dial can be served, so it is handed to the ladder.
    """
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.server.routes import desktop_sessions as routes

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "[redacted]")
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes.router)
    sid = await pool.create(str(tmp_path))

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer [redacted]"},
    ) as client:
        async with pool.session(sid) as bridge:
            assert bridge.remote is not None
            owner = InterruptClient(receipt="stopping this turn")
            bridge.remote._client = owner  # type: ignore[assignment]
            bridge.remote._ready_for_events = True
            _publish_roster(bridge, streaming=True, activity_phase="responding")
            # THE ONE-LINE VARIANT: the last canonical fold is the boundary, not
            # a frozen live turn — no term of ``_work_is_running`` fires.
            _publish_roster(bridge, streaming=False)
            # The pump's own order: ``_connected`` is false BEFORE the host's
            # disconnect handler runs (``attach_client``'s pump end).
            owner.connected = False
            bridge.remote._on_disconnected("owner connection reset")
            assert bridge.remote.recovering, "the fixture is not the state under test"
            assert not bridge.remote.owner_reachable, "recovery owns the dial"

            response = await client.post(
                f"/v1/desktop/sessions/{sid}/interrupt", json={"request_id": str(uuid.uuid4())}
            )
            assert response.status_code == 503, response.text
            detail = response.json()["detail"]
            assert detail["code"] == "runtime_unreachable", detail
            assert owner.ops == [], "the dead dial was asked for a receipt it cannot serve"
    await pool.close()


@pytest.mark.asyncio
async def test_a_stale_mirror_press_whose_dial_times_out_is_not_idle(tmp_path, monkeypatch):
    """The unanswerable dial: an ``OwnerAckTimeout`` must never be presented as ``idle``.

    Since the merged companion fix (#2049) ``abort`` is chain-exempt
    (``_UNCHAINED_OPS = {"ping", "abort"}``), so this is no longer the
    queued-behind-a-parked-op shape — it is the other way a dial goes unserved:
    the owner's loop stalls or half-dies and the abort is not answered within
    ``ACK_TIMEOUT_S`` at all. That raises ``OwnerAckTimeout`` (whose
    ``owner_alive`` mark says the owner is alive and simply did not answer this
    request in time), and the route must answer it through its ladder (503,
    retryable) and NOT fall back to ``idle``: the press was never served, and
    "nothing to stop" would invent the very answer the owner did not give.

    THIS TEST FAILS BEFORE THE FIX — the stale mirror answered ``idle`` without
    even sending the abort.
    """
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.mobile.attach_client import OwnerAckTimeout
    from local_operator.server.routes import desktop_sessions as routes

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "[redacted]")
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes.router)
    sid = await pool.create(str(tmp_path))

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer [redacted]"},
    ) as client:
        async with pool.session(sid) as bridge:
            assert bridge.remote is not None
            owner = InterruptClient()
            owner.raises = OwnerAckTimeout("owner did not answer 'abort' within 15s")
            bridge.remote._client = owner  # type: ignore[assignment]
            _publish_roster(bridge, streaming=True, activity_phase="responding")
            _publish_roster(bridge, streaming=False)
            bridge.remote._ready_for_events = False
            assert bridge.remote.owner_reachable, "the socket is up; only the op is parked"

            response = await client.post(
                f"/v1/desktop/sessions/{sid}/interrupt", json={"request_id": str(uuid.uuid4())}
            )
            assert response.status_code == 503, response.text
            detail = response.json()["detail"]
            assert detail["code"] == "runtime_busy", detail
            assert detail["retryable"] is True, detail
            assert owner.ops == ["abort"], "the press never reached for the owner"
    await pool.close()


@pytest.mark.asyncio
async def test_an_interrupt_on_a_cold_session_is_idle_and_spawns_nothing(tmp_path, monkeypatch):
    """A press on a session with no runtime must not cost a process.

    The whole reason ``/interrupt`` is not a variant of ``warm``: a warm exists
    to start work, so a cold session is exactly what it is for; an interrupt
    exists to stop work, and there is none to stop. Engaging here would make
    the Stop button spawn the thing it is meant to stop — and the caller is
    told ``idle`` on a 200, because pressing stop on a settled session is not a
    mistake and must not put an error in front of the user.

    The never-bind half is asserted with an ``_ensure_bound`` that raises: if
    anything on this path tries to engage, the answer stops being a 200.
    """
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.server.routes import desktop_sessions as routes

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "interrupt-token")
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes.router)
    sid = await pool.create(str(tmp_path))

    async def exploding_bind(*, foreground: bool = True) -> None:
        raise AssertionError("an interrupt must never engage a cold session")

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer interrupt-token"},
    ) as client:
        async with pool.session(sid) as bridge:
            assert bridge.remote is not None
            assert bridge.remote.is_cold, "the fixture session was already warm"
            monkeypatch.setattr(bridge.remote, "_ensure_bound", exploding_bind)
            response = await client.post(
                f"/v1/desktop/sessions/{sid}/interrupt", json={"request_id": str(uuid.uuid4())}
            )
            assert response.status_code == 200, response.text
            result = response.json()["result"]
            assert result["status"] == "idle"
            # No owner sentence exists for a turn nobody stopped, so the route
            # must not invent one.
            assert result["receipt"] == ""
            assert (result["children_running"], result["background_jobs"]) == (0, 0)
            assert bridge.remote.is_cold, "the interrupt left a runtime behind"
    await pool.close()


class InterruptClient:
    """A bound owner that answers the ``abort`` control op.

    A plain class rather than a ``SimpleNamespace`` for the reason the warm
    tests record: ``dispose()`` tests the client for set membership, and a
    ``SimpleNamespace`` defines ``__eq__`` and so is unhashable. Only the ops
    this route reaches are implemented, so anything else it grows fails loudly
    here rather than being absorbed.
    """

    def __init__(self, receipt: str = "stopping this turn") -> None:
        self.receipt = receipt
        self.ops: list[str] = []
        # ``is_cold`` reads this, together with ``_ready_for_events``.
        self.connected = True
        #: Raised from ``abort`` instead of answering, for the unreachable-owner
        #: case. Deliberately the ATTACH LAYER's own message, internal port and
        #: all, because the route must not echo it.
        self.raises: BaseException | None = None

    async def abort(self) -> str:
        self.ops.append("abort")
        if self.raises is not None:
            raise self.raises
        return self.receipt

    def close(self) -> None:
        pass


def _publish_roster(bridge: Any, **fields: Any) -> None:
    """Install a canonical snapshot on a bound bridge, the way an owner does.

    ``is_cold`` and the interrupt route's predicate ask the OWNER's state, so a
    test has to publish one. This goes through ``_install_frontend`` — the real
    snapshot path, which builds the store AND refreshes the facade mirrors from
    it — rather than assigning ``_frontend_store`` directly: the route reads the
    facade's ``is_streaming`` mirror (canonical-equivalent in production because
    this same call maintains it) beside the store's own clone-free seams, and a
    fixture that set only one of the two would be testing a state no follower can
    reach.
    """
    from local_operator.session.frontend_state import FrontendSessionState

    bridge.remote._install_frontend(
        FrontendSessionState(session_id=bridge.session_id, epoch="e1", **fields)
    )


@pytest.mark.asyncio
async def test_an_interrupt_returns_the_receipt_and_the_roster_counts(tmp_path, monkeypatch):
    """The live half: the owner's own sentence, plus the numbers the UI words
    its notice with, read AFTER the interrupt.

    ``receipt`` is asserted BYTE-EQUAL to what the owner said. A follower that
    re-worded it would be guessing at the count it is refusing to parse, and
    the whole point of returning it is that the user is shown what actually
    settled rather than a sentence this layer made up.

    The roster is read after the press, not before: the counts exist to answer
    "what is STILL running", and a pre-press read would answer the question the
    receipt already answers. A ``task`` row is a subagent the interrupt did
    reach; a ``bash`` row is a backgrounded job it deliberately never touched,
    which is why they ride as two numbers.
    """
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.server.routes import desktop_sessions as routes
    from local_operator.session.frontend_state import JobState

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "interrupt-token")
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes.router)
    sid = await pool.create(str(tmp_path))
    request_id = str(uuid.uuid4())

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer interrupt-token"},
    ) as client:
        async with pool.session(sid) as bridge:
            assert bridge.remote is not None
            remote = bridge.remote
            owner = InterruptClient(receipt="stopped 1 subagent; 2 background bash jobs untouched")
            remote._client = owner  # type: ignore[assignment]
            remote._ready_for_events = True
            _publish_roster(
                bridge,
                jobs=[
                    JobState(id="j1", type="task", status="running"),
                    JobState(id="j2", type="task", status="completed"),
                    JobState(id="j3", type="bash", status="running"),
                    JobState(id="j4", type="bash", status="running"),
                ],
            )
            body = {"request_id": request_id}
            response = await client.post(f"/v1/desktop/sessions/{sid}/interrupt", json=body)
            assert response.status_code == 200, response.text
            result = response.json()["result"]
            assert result["status"] == "interrupted"
            assert result["receipt"] == "stopped 1 subagent; 2 background bash jobs untouched"
            # Only RUNNING rows count, and only the two kinds this splits.
            assert result["children_running"] == 1
            assert result["background_jobs"] == 2
            assert result["replayed"] is False
            assert owner.ops == ["abort"]

            # The journal replays the stored answer instead of aiming a second
            # interrupt at a turn that has since moved on.
            replay = await client.post(f"/v1/desktop/sessions/{sid}/interrupt", json=body)
            assert replay.status_code == 200, replay.text
            assert replay.json()["result"]["replayed"] is True
            assert owner.ops == ["abort"], "the replayed call was re-executed"

            # Same id, a body the model refuses. The route's body has exactly
            # one field, so this is the ONLY way a repeated id can carry a
            # different body — the journal's own "different body" 409 arm is
            # structural rather than reachable here (its test is beside the
            # other receipt-journal cases above). What matters is that the extra
            # field is refused instead of ignored: a client inventing an option
            # must not be told its request took effect.
            refused = await client.post(
                f"/v1/desktop/sessions/{sid}/interrupt",
                json={"request_id": request_id, "extra": 1},
            )
            assert refused.status_code == 422, refused.text
            # A NEW id is a NEW request, and it really does run.
            other = await client.post(
                f"/v1/desktop/sessions/{sid}/interrupt", json={"request_id": str(uuid.uuid4())}
            )
            assert other.status_code == 200
            assert owner.ops == ["abort", "abort"]
    await pool.close()


@pytest.mark.asyncio
async def test_an_interrupt_on_a_warm_session_with_nothing_to_stop_is_idle(tmp_path, monkeypatch):
    """A WARM session between turns is ``idle``, and the owner is not dialled.

    ``interrupted`` is a claim that work was stopped. Answering it for a press
    that found an empty session is the same overstatement the abort receipt
    itself was rewritten to remove in this release, and it stays invisible for
    exactly as long as nothing reads the field.

    The running ``bash`` row is the load-bearing part of the fixture: a
    backgrounded job is deliberately never touched by this rung, so a session
    whose only live work is one genuinely has nothing to interrupt. If that term
    ever changes, this test is where it shows up.
    """
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.server.routes import desktop_sessions as routes
    from local_operator.session.frontend_state import JobState

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "interrupt-token")
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes.router)
    sid = await pool.create(str(tmp_path))

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer interrupt-token"},
    ) as client:
        async with pool.session(sid) as bridge:
            assert bridge.remote is not None
            owner = InterruptClient()
            bridge.remote._client = owner  # type: ignore[assignment]
            bridge.remote._ready_for_events = True
            _publish_roster(
                bridge,
                streaming=False,
                jobs=[
                    JobState(id="j1", type="bash", status="running"),
                    JobState(id="j2", type="task", status="completed"),
                ],
            )
            response = await client.post(
                f"/v1/desktop/sessions/{sid}/interrupt", json={"request_id": str(uuid.uuid4())}
            )
            assert response.status_code == 200, response.text
            result = response.json()["result"]
            assert result["status"] == "idle", result
            assert result["receipt"] == "", result
            # The running bash row is REPORTED, not zeroed: nothing was stopped,
            # so the count describes what is still there — and the UI shows
            # nothing for an idle answer either way, which is why this has to be
            # asserted here rather than watched on screen.
            assert (result["children_running"], result["background_jobs"]) == (0, 1), result
            assert owner.ops == [], "the owner was dialled for a session with nothing to stop"

            # A goal between two turns streams nothing either, but it is about
            # to take another turn, so this press has something to stop.
            for state, ops in (("waiting", 0), ("judging", 1), ("continuing", 2)):
                judge = {"state": state, "run": 3, "verdict": "continue", "reason": ""}
                _publish_roster(bridge, streaming=False, jobs=[], goal_judge=judge)
                response = await client.post(
                    f"/v1/desktop/sessions/{sid}/interrupt", json={"request_id": str(uuid.uuid4())}
                )
                assert response.status_code == 200, response.text
                assert owner.ops == ["abort"] * ops, state
            owner.ops.clear()

        # Same canonical idle roster, but a dedicated Computer owner can still
        # have a pending input acquisition or an independently running worker.
        computer_id = await pool.create(str(tmp_path), shape="computer")
        async with pool.session(computer_id) as computer:
            assert computer.remote is not None
            computer_owner = InterruptClient()
            computer.remote._client = computer_owner  # type: ignore[assignment]
            computer.remote._ready_for_events = True
            _publish_roster(computer, streaming=False, jobs=[])
            response = await client.post(
                f"/v1/desktop/sessions/{computer_id}/interrupt",
                json={"request_id": str(uuid.uuid4())},
            )
            assert response.status_code == 200, response.text
            assert computer_owner.ops == ["abort"] and owner.ops == []
    await pool.close()


@pytest.mark.asyncio
async def test_a_parked_card_with_no_live_turn_is_still_interrupted(tmp_path, monkeypatch):
    """The ORPHAN case, from the route's side: a card IS work.

    This is the state the predicate must not fold into ``idle``. A question that
    outlived its turn sits on screen with nothing streaming, and the press that
    clears it really did something — ``abort`` denies it (``_deny_pending_gates``
    runs before the turn is cut). Answering ``idle`` here would leave the user
    staring at a card they had just pressed stop on, which is the defect this
    release also fixes.
    """
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.server.routes import desktop_sessions as routes
    from local_operator.session.frontend_state import PendingGateState

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "interrupt-token")
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes.router)
    sid = await pool.create(str(tmp_path))

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer interrupt-token"},
    ) as client:
        async with pool.session(sid) as bridge:
            assert bridge.remote is not None
            owner = InterruptClient(receipt="no turn was running; refused 1 waiting prompt")
            bridge.remote._client = owner  # type: ignore[assignment]
            bridge.remote._ready_for_events = True
            _publish_roster(
                bridge,
                streaming=False,
                pending_gate=PendingGateState(
                    request_id="abcdef", kind="approval", title="Run bash?"
                ),
            )
            response = await client.post(
                f"/v1/desktop/sessions/{sid}/interrupt", json={"request_id": str(uuid.uuid4())}
            )
            assert response.status_code == 200, response.text
            result = response.json()["result"]
            assert result["status"] == "interrupted", result
            assert result["receipt"] == "no turn was running; refused 1 waiting prompt"
            assert owner.ops == ["abort"], "the orphan card was left for the user to dismiss"
    await pool.close()


@pytest.mark.asyncio
async def test_an_unreachable_owner_is_a_503_and_not_a_leak(tmp_path, monkeypatch):
    """The genuine-failure case the composer's alert path needs.

    A stop whose owner went away mid-press is NOT the same event as a stop with
    nothing to do: the first is a failure the user must be told about, the second
    is a success. The route therefore lets the transport error reach ``errors()``
    rather than swallowing it into an ``interrupted`` receipt.

    The sentence is the LADDER's, not the attach layer's. A ``ConnectionError``
    from ``attach_client`` carries an internal control port and possibly another
    conversation's id, and echoing it painted those into the renderer once
    already (see ``test_only_a_typed_actionable_error_reaches_the_user``); this
    pins the same rule for the new route, because a route that composed its own
    failure text would bypass it.
    """
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.server.routes import desktop_sessions as routes

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "interrupt-token")
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes.router)
    sid = await pool.create(str(tmp_path))

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer interrupt-token"},
    ) as client:
        async with pool.session(sid) as bridge:
            assert bridge.remote is not None
            owner = InterruptClient()
            owner.raises = ConnectionError(
                "owner socket unreachable: [Errno 61] Connect call failed ('127.0.0.1', 54321)"
            )
            bridge.remote._client = owner  # type: ignore[assignment]
            bridge.remote._ready_for_events = True
            # There must be work for the route to reach the owner at all: a
            # press with nothing to stop is answered ``idle`` without dialling.
            _publish_roster(bridge, streaming=True)
            rid = str(uuid.uuid4())
            response = await client.post(
                f"/v1/desktop/sessions/{sid}/interrupt", json={"request_id": rid}
            )
            assert response.status_code == 503, response.text
            detail = response.json()["detail"]
            assert detail["code"] == "runtime_unreachable"
            assert detail["text"] == (
                "Session owner is unavailable. Reconnect and reconcile before retrying."
            ), detail
            for leaked in ("54321", "127.0.0.1"):
                assert leaked not in detail["text"], detail
            assert owner.ops == ["abort"], "the route never actually asked the owner"
            # The claim was left PENDING rather than recorded, so the SAME id can
            # be retried — which is the remedy the sentence above promises
            # (``retry_safe=True``). A recorded failure would answer the journal's
            # indeterminate refusal here instead.
            owner.raises = None
            retry = await client.post(
                f"/v1/desktop/sessions/{sid}/interrupt", json={"request_id": rid}
            )
            assert retry.status_code == 200, retry.text
            assert retry.json()["result"]["status"] == "interrupted"
            assert retry.json()["result"]["replayed"] is False, "the failure was replayed"
            assert owner.ops == ["abort", "abort"]
    await pool.close()


@pytest.mark.asyncio
async def test_a_warm_on_an_already_engaged_session_starts_nothing(tmp_path):
    """The cheap path: an engaged viewer answers `warm` without a task at all.

    Pins the short-circuit rather than the lock behind it, because this is the
    common case once a session is live and the renderer keeps firing warms.
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        # `is_cold` is three field reads; making the viewer look bound is
        # enough to exercise the branch without a real runtime. A plain class
        # rather than SimpleNamespace because `dispose()` tests the client for
        # set membership, and SimpleNamespace defines __eq__ and so is
        # unhashable.

        class BoundClient:
            connected = True

            def close(self) -> None:
                pass

            async def request_ack_with_duplicate(self, op, **kwargs):
                # The cheap path is still cheap, but it is no longer FREE of the
                # owner: `warm` must now HEAR from the runtime before it calls
                # the session warm (see the silent-owner test below). One op on
                # an open socket, which is what the engaged case costs.
                assert op == "ping"
                return ("pong", False)

        bridge.remote._client = BoundClient()  # type: ignore[assignment]
        bridge.remote._ready_for_events = True
        assert await bridge.warm() == "warm"
        assert bridge.warm_task is None
    await pool.close()


@pytest.mark.asyncio
async def test_a_warm_on_a_silent_owner_declines_and_starts_no_second_runtime(tmp_path):
    """A viewer that LOOKS bound is not evidence that the owner is answering.

    ``is_cold`` is three local reads with no round trip in it, so a SIGSTOPped
    owner leaves it False for as long as the socket stays open — the measured
    false-live this receipt used to publish as ``200 {"state": "warm"}``. The
    receipt must decline the claim, and must NOT schedule an engage: this
    session already has an owner, so a second one would be a duplicated runtime
    rather than a repair.
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None

        class SilentClient:
            connected = True

            def close(self) -> None:
                pass

            async def request_ack_with_duplicate(self, op, **kwargs):
                raise TimeoutError("owner did not answer")

        bridge.remote._client = SilentClient()  # type: ignore[assignment]
        bridge.remote._ready_for_events = True
        assert bridge.remote.is_cold is False, "the premise: the viewer still looks live"
        assert await bridge.warm() == "warming"
        assert bridge.warm_task is None, "a silent owner must not be given a second runtime"
    await pool.close()


@pytest.mark.asyncio
async def test_an_unknown_session_is_a_404_rather_than_a_warm(tmp_path, monkeypatch):
    """The two refusals the route DOES keep, so the 200 rule is not read as
    "this route can never fail". An id that names nothing is not an engage
    that failed, it is a call that was never admissible."""
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.server.routes import desktop_sessions as routes

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "warm-token")
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    app.state.desktop_sessions = DesktopSessions(tmp_path)
    app.include_router(routes.router)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer warm-token"},
    ) as client:
        missing = await client.post("/v1/desktop/sessions/aaaaaaaaaaaa/warm", json={})
        # `extra="forbid"` is what makes an invented option a named 422 rather
        # than a silently ignored field (R12's backend half).
        extra = await client.post("/v1/desktop/sessions/aaaaaaaaaaaa/warm", json={"eager": True})
    assert missing.status_code == 404, missing.text
    assert extra.status_code == 422, extra.text
    await app.state.desktop_sessions.close()


@pytest.mark.asyncio
async def test_the_warm_route_returns_while_the_engage_is_still_running(tmp_path, monkeypatch):
    """R2: the whole point — the response must NOT wait for the spawn.

    Awaiting the engage inside the handler would not remove the ~1.15 s cold
    cost, it would relocate it from the send onto a request the renderer fires
    while the user is still typing. Pinned structurally: the engage is parked
    on an event this test controls, so a handler that awaited it could not
    return at all, and the assertion is that the response arrived anyway with
    the bind lock still held.
    """
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.server.routes import desktop_sessions as routes

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "warm-token")
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes.router)
    sid = await pool.create(str(tmp_path))

    entered = asyncio.Event()
    release = asyncio.Event()

    async def parked_bind(*, foreground: bool = True) -> None:
        entered.set()
        await release.wait()

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer warm-token"},
    ) as client:
        async with pool.session(sid) as bridge:
            assert bridge.remote is not None
            monkeypatch.setattr(bridge.remote, "_ensure_bound", parked_bind)
            response = await asyncio.wait_for(
                client.post(f"/v1/desktop/sessions/{sid}/warm", json={}), timeout=10
            )
            assert response.status_code == 200, response.text
            assert response.json()["result"]["state"] == "warming"
            # The engage is demonstrably still running at the moment the
            # caller already has its answer.
            await asyncio.wait_for(entered.wait(), timeout=10)
            task = bridge.warm_task
            assert task is not None and not task.done()
            release.set()
            await task
    await pool.close()


@pytest.mark.asyncio
async def test_a_second_warm_during_an_engage_starts_no_second_task(tmp_path):
    """Idempotence at the bridge: a renderer firing repeatedly costs one task.

    The lock is what makes a duplicate SAFE; this check is what makes it free.
    """
    entered = asyncio.Event()
    release = asyncio.Event()
    binds = 0

    # Parked INSIDE the lock rather than replacing `_ensure_bound` wholesale:
    # `engage_in_flight` reads `_bind_lock`, so a stub that skipped the real
    # acquisition would make the predicate answer False and the test would
    # pass for the wrong reason.
    async def parked_bind(*, foreground: bool) -> None:
        nonlocal binds
        binds += 1
        entered.set()
        await release.wait()

    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        bridge.remote._bind_under_lock = parked_bind  # type: ignore[method-assign]
        assert await bridge.warm() == "warming"
        first = bridge.warm_task
        await asyncio.wait_for(entered.wait(), timeout=10)
        # `engage_in_flight` reads the bind lock, which `_ensure_bound` is
        # holding while parked, so the second call must recognise it.
        assert bridge.remote.engage_in_flight
        assert await bridge.warm() == "warming"
        assert bridge.warm_task is first, "a second warm must not replace the task"
        release.set()
        await first  # type: ignore[arg-type]
    assert binds == 1
    await pool.close()


@pytest.mark.asyncio
async def test_a_warm_survives_its_own_request_while_a_subscriber_holds_the_bridge(tmp_path):
    """The lifetime rule, stated both ways, because it surprised the design.

    A bridge is reference-counted and `_detach()` cancels an in-flight warm, so
    a warm issued while NOBODY else holds the bridge is cancelled the moment
    its own request releases -- the warm request is itself the last user. That
    is correct: a spawn must not outlive the facade it was started against.

    It is also exactly why the cancel is not a bug in the feature. The renderer
    warms from a composer that lives inside a mounted `SessionPanel`, which
    holds an events subscription, so the real caller always has a second user
    on the bridge and the engage survives to be found by the send.

    Pinned in BOTH directions because the two halves argue with each other: a
    future reader who sees only the first half deletes the cancel and
    reintroduces the leak; one who sees only the second assumes the warm is
    unconditionally durable and moves the renderer's warm outside the panel.
    """
    entered = asyncio.Event()
    release = asyncio.Event()

    async def parked_bind(*, foreground: bool = True) -> None:
        entered.set()
        await release.wait()

    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))

    # WITHOUT another holder: the warm dies with its request.
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        bridge.remote._ensure_bound = parked_bind  # type: ignore[method-assign]
        assert await bridge.warm() == "warming"
        alone = bridge.warm_task
        assert alone is not None
        await asyncio.wait_for(entered.wait(), timeout=10)
    assert alone.cancelled() or alone.done()

    entered.clear()
    # WITH a holder, as a subscribed panel always is: the warm outlives it.
    holder = pool.session(sid)
    held = await holder.__aenter__()
    try:
        assert held.remote is not None
        held.remote._ensure_bound = parked_bind  # type: ignore[method-assign]
        async with pool.session(sid) as requester:
            assert await requester.warm() == "warming"
            survivor = requester.warm_task
            assert survivor is not None
            await asyncio.wait_for(entered.wait(), timeout=10)
        assert not survivor.done(), "a held bridge must not cancel the warm"
    finally:
        release.set()
        await holder.__aexit__(None, None, None)
    await pool.close()


@pytest.mark.asyncio
async def test_a_second_warm_never_orphans_the_first_task(tmp_path):
    """Review round 1, MINOR-1: the bridge must reference every task it starts.

    `engage_in_flight` samples the facade's bind lock, which says nothing about
    whether THIS BRIDGE already owns a warm task that has not reached the lock
    yet. A second request resumed out of `acquire()` ahead of the first task's
    first step therefore passed the predicate, and assigning `warm_task` again
    dropped the first task's only reference -- reviewer's repro reported 2 tasks
    started with the bridge holding the second, the first escaping `_detach()`'s
    cancel.

    Driven at the seam rather than over HTTP: the hazard is the guard, and
    scheduling two real requests to interleave at exactly that point is not
    something a test can make deterministic.
    """
    engages: list[Coroutine[Any, Any, None]] = []
    release = asyncio.Event()

    async def parked_warm() -> None:
        # Never reaches the bind lock, which is the whole point: the second
        # caller must be refused by the bridge's own bookkeeping, not by a
        # lock the first task has not taken.
        await release.wait()

    def warm_runtime_factory() -> Coroutine[Any, Any, None]:
        # COUNT THE ENGAGES THIS PATH STARTS, NOT THE PROCESS'S TASKS. The
        # property under test is "how many engage tasks the bridge started",
        # and a global ``asyncio.create_task`` patch cannot see that boundary:
        # taking the bridge arms its own machinery, and the attention poll's
        # first tick starts a ``refresh_attention`` task whose landing inside
        # this window is scheduling noise. CI read ``3 == 2`` on five 3.13
        # legs, the third task the poll's (desktop_sessions.py:3007, from the
        # poll at 2943). This factory is called exactly once per engage the
        # bridge starts -- ``_schedule_warm`` is the only caller -- so the
        # count cannot be inflated by anything beside the property.
        coro = parked_warm()
        engages.append(coro)
        return coro

    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        bridge.remote.warm_runtime = warm_runtime_factory  # type: ignore[method-assign]
        first = await bridge.warm()
        second = await bridge.warm()
        assert (first, second) == ("warming", "warming")
        assert len(engages) == 1, f"a second warm started another engage: {len(engages)}"
        assert bridge.warm_task is not None
        assert bridge.warm_task.get_coro() is engages[0]
        release.set()
        await bridge.warm_task
        # A SETTLED warm must not wedge the path: the engage may have
        # failed, leaving the viewer cold, and the next keystroke has to
        # be free to try again.
        release.clear()
        assert await bridge.warm() == "warming"
        assert len(engages) == 2, f"a settled warm did not start a fresh engage: {len(engages)}"
        assert bridge.warm_task is not None
        assert bridge.warm_task.get_coro() is engages[1]
        release.set()
        await bridge.warm_task
    await pool.close()


@pytest.mark.asyncio
async def test_the_desktop_event_payload_still_carries_inline_base64(tmp_path):
    """The out-of-repo renderer is the one consumer we cannot change.

    The runtime now externalizes an oversized image on the live wire, leaving the
    same ``{"attachment": <digest>}`` block the durable transcript writes. The
    viewer resolves it inside its wire callback — BEFORE the bridge's
    ``model_dump`` — so the published payload here is the exact inline-base64
    shape Electron already consumes. Resolution anywhere later (or not at all)
    would publish the raw reference instead, and this test is what stands in for
    a renderer no test in this repository can read.
    """
    import base64

    from local_operator.session.attached import AttachedSession
    from local_operator.session.attachments import AttachmentStore

    raw = bytes(range(256)) * 16
    stored = base64.b64encode(raw).decode("ascii")
    ref = AttachmentStore(tmp_path / "attachments").put(stored, "image/png")
    assert ref is not None

    bridge = module.DesktopSessionBridge(tmp_path, "s1", str(tmp_path))
    remote = AttachedSession(
        config_dir=tmp_path, session_id="s1", takeover_factory=module._no_takeover
    )
    remote._ready_for_events = True
    bridge.remote = remote
    remote.subscribe(bridge._event)

    remote._on_wire_event(
        {
            "type": "tool_execution_end",
            "tool_call_id": "call_image",
            "tool_name": "screenshot",
            "is_error": False,
            "result": {
                "tool_call_id": "call_image",
                "tool_name": "screenshot",
                "content": [
                    {"type": "text", "text": "PAGE"},
                    {"type": "image", "attachment": ref.digest, "mime_type": "image/png"},
                ],
                "is_error": False,
            },
        }
    )

    frames = [frame for frame, _ in bridge.replay]
    assert frames, "the bridge published nothing"
    payload = frames[-1]["payload"]
    assert payload["type"] == "tool_execution_end"
    block = payload["result"]["content"][1]
    assert block["data"] == stored
    assert "attachment" not in block


@pytest_asyncio.fixture
async def draft_api(tmp_path: Path, monkeypatch):
    """A minimal app over THIS test's config root, shared by the preview tests.

    Deliberately not the shared ``test_app_client``: that one carries the legacy
    chat surface, and the property under test is what the preview route does to
    the filesystem, so the root has to be the test's own ``tmp_path`` and the
    session pool has to close before the assertions about disk state run.
    """
    for name in list(os.environ):
        if name.startswith("CMUX_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "draft-preview-test")
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    app.include_router(desktop_sessions.router)
    app.include_router(capabilities.router)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer draft-preview-test"},
    ) as client:
        yield client, tmp_path
    if hasattr(app.state, "desktop_sessions"):
        await app.state.desktop_sessions.close()


@pytest.mark.asyncio
async def test_a_draft_preview_resolves_without_creating_a_session(draft_api) -> None:
    """A new-conversation pane gets its readings without costing a session.

    The pane has no session to cold-GET, and creating one at pane open would
    leave a visible empty row in the sidebar for every draft the user abandons.
    So the preview answers the question the first send will ask — which model will
    run — while writing nothing: no directory, no marker, no runtime record.
    """
    client, root = draft_api
    config = ConfigManager(config_dir=root)
    config.update_config({"hosting": "anthropic", "model_name": "claude-opus-5"})

    result = await client.post(
        "/v1/desktop/sessions/preview",
        json={"request_id": str(uuid.uuid4()), "cwd": str(root)},
    )
    assert result.status_code == 200
    snapshot = result.json()["result"]["frontend"]["snapshot"]
    # The resolution a real cold open would produce for this session.
    assert snapshot["session_id"] == ""
    model = snapshot["selected_model"]
    assert model["provider"] == "anthropic" and model["model_id"] == "claude-opus-5"
    assert snapshot["effective_model"]["model_id"] == "claude-opus-5"
    # Nothing has been sent, so nothing may be claimed about it.
    assert snapshot["context_tokens"] is None
    assert snapshot["cumulative_parent_cost"] is None

    # No session record: neither the durable directory nor a runtime lease.
    assert not (root / "sessions").exists(), "a draft pane must not create a session"
    assert registry.scan(root) == []

    capabilities = await client.get("/v1/capabilities")
    assert (
        capabilities.json()["result"]["features"]["draft_preview"] == 1
    ), "the strip that renders a draft is gated on this key, so it must be published"


@pytest.mark.asyncio
async def test_a_draft_preview_does_not_go_through_the_create_path(draft_api, monkeypatch) -> None:
    """The route cannot be "fixed" by creating the record it is previewing.

    Pins the mechanism rather than the observation: the directory assertion above
    would also pass if the route created a session and cleaned it up, and this
    makes any use of the create path an immediate failure.
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(
        {"hosting": "anthropic", "model_name": "claude-opus-5"}
    )

    async def _boom(*args, **kwargs):
        raise AssertionError("a preview must not create a session")

    monkeypatch.setattr(DesktopSessions, "create", _boom)

    result = await client.post(
        "/v1/desktop/sessions/preview",
        json={"request_id": str(uuid.uuid4()), "cwd": str(root)},
    )
    assert result.status_code == 200
    assert result.json()["result"]["frontend"]["snapshot"]["selected_model"]["model_id"] == (
        "claude-opus-5"
    )


@pytest.mark.asyncio
async def test_a_preview_refuses_a_working_directory_that_does_not_exist(draft_api) -> None:
    """m2: one body answers the same way on both routes.

    A cwd that cannot be created cannot host a session, so a preview describing one
    would publish readings for a session the first send could never create — the
    same refusal the design states for an unresolvable profile, and now the same
    shared admission (`resolve_working_directory`) `create` applies.
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(
        {"hosting": "anthropic", "model_name": "claude-opus-5"}
    )
    missing = root / "no-such-directory"

    preview = await client.post(
        "/v1/desktop/sessions/preview",
        json={"request_id": str(uuid.uuid4()), "cwd": str(missing)},
    )
    create = await client.post(
        "/v1/desktop/sessions",
        json={"request_id": str(uuid.uuid4()), "cwd": str(missing)},
    )

    assert preview.status_code == 409, "a preview must not describe a session that cannot exist"
    assert create.status_code == 409
    assert preview.json() == create.json(), "the two routes must answer the same body the same way"
    assert not missing.exists(), "neither route may create the directory it was refused"
    assert not (root / "sessions").exists()


# -- the draft's chosen model and reasoning effort (draft_selection) ----------------
#
# A new-conversation pane renders the identity the FIRST turn will use. These
# tests hold the two halves of that promise together: the readings the pane
# shows (preview), and the session actually being BORN on the same choice
# (create's marker, the cold viewer, and the engage).

#: A choice that differs from the configured default in BOTH halves, so a test
#: that accidentally reads config cannot pass. ``deepseek-flash`` is a shipped
#: registry row, so resolution needs no network and the refusal path below is
#: exercised by the ids that are NOT in the shipped catalogue.
CHOSEN_MODEL = {"provider": "deepseek", "model_id": "deepseek-flash", "reasoning_effort": "max"}
CONFIGURED = {"hosting": "anthropic", "model_name": "claude-sonnet-5"}


def draft_model(
    provider: str = "deepseek", model_id: str = "deepseek-flash", effort=None, fast=None
):
    body = {"provider": provider, "model_id": model_id, "reasoning_effort": effort}
    # Omitted unless a test names it, so every pre-existing call builds the exact
    # body it built before this field existed (``None`` and absence are distinct
    # on this wire: absence is what an older client sends).
    if fast is not None:
        body["fast_mode"] = fast
    return body


@pytest.mark.asyncio
async def test_a_draft_preview_resolves_the_requested_selection(draft_api) -> None:
    """The pane's readings are the ones the first turn will get, not config's.

    Both halves matter and they come from different sources: the IDENTITY from
    the requested pair, the SPEC (context window, effort ladder) from the same
    metadata resolver a real cold open uses. A preview that showed the config
    default would hand the user a chip naming a model that never answers.
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)

    result = await client.post(
        "/v1/desktop/sessions/preview",
        json={"request_id": str(uuid.uuid4()), "cwd": str(root), "model": CHOSEN_MODEL},
    )
    assert result.status_code == 200
    snapshot = result.json()["result"]["frontend"]["snapshot"]
    model = snapshot["selected_model"]
    assert model["provider"] == "deepseek" and model["model_id"] == "deepseek-flash"
    assert (
        model["reasoning_effort"] == "max"
    ), "the pane must show the chosen LEVEL, not the model's seed"
    assert snapshot["effective_model"]["reasoning_effort"] == "max"
    # The spec the first turn gets: the real ladder and window, not the default's.
    assert tuple(model["reasoning_efforts"]) == ("none", "low", "high", "max")
    assert model["context_window"] == 1000000
    assert not (root / "sessions").exists(), "a preview still costs nothing durable"


@pytest.mark.asyncio
async def test_a_preview_that_omits_the_selection_answers_an_explicit_null(draft_api) -> None:
    """``model`` is OPTIONAL: omitting the field answers exactly the explicit ``null``.

    The invariant pinned is *omitted ≡ explicit ``null``* — the spelling a client
    that always sends the key would produce. It is NOT byte-identity with the
    pre-feature payload, and does not claim to be: what DID change, deliberately
    and in one direction only, is the SPEC the pane publishes, which is now the
    configured pair resolved through its own metadata so the effort LADDER and
    LEVEL are answered instead of being left empty. That is the operator's own
    report (an empty ladder hides the strip's effort chip and makes the picker
    unreachable on every new conversation), and the frame the UI swaps in at send
    answers the same fields — see
    ``test_an_unpicked_draft_answers_the_ladder_and_level_it_will_run_at``.
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)

    omitted = await client.post(
        "/v1/desktop/sessions/preview", json={"request_id": str(uuid.uuid4()), "cwd": str(root)}
    )
    explicit_null = await client.post(
        "/v1/desktop/sessions/preview",
        json={"request_id": str(uuid.uuid4()), "cwd": str(root), "model": None},
    )

    assert omitted.status_code == explicit_null.status_code == 200
    assert omitted.json() == explicit_null.json()
    snapshot = omitted.json()["result"]["frontend"]["snapshot"]
    model = snapshot["selected_model"]
    assert model["model_id"] == "claude-sonnet-5", "the configured identity, untouched"
    assert model["reasoning_efforts"], "the ladder is answered, not left empty"
    assert model["reasoning_effort"] == "high", "the seeded rung, since no level is configured"
    assert not (root / "sessions").exists(), "omitting the field is still free"


#: Every way a draft selection can be refused, one per clause of the contract.
#: ``effort_unsupported`` appears twice on purpose: a laddered model that does
#: not offer the level, and a model with NO ladder, which must not accept one at
#: all (offering ``none`` to a non-reasoning model is the same claim as offering
#: ``high``).
REFUSED_DRAFT_MODELS = [
    (draft_model("nope-provider", "whatever"), "provider_unknown"),
    # A decision-only provider (TypeSafe's Jev) rejects ``chat/completions`` on
    # every host we reach it through, so a stored session model of it 400s on the
    # first turn. It needs its OWN clause rather than falling out of
    # ``model_unknown``: ``offered_model_ids`` answers ``None`` for it — "cannot
    # enumerate offline, accept the pair" — which is right for an aggregator and
    # wrong for a provider whose chat catalogue is empty by construction.
    (draft_model("typesafe", "jev-1.13"), "provider_decision_only"),
    (draft_model("anthropic", "claude-opus-9"), "model_unknown"),
    (draft_model("deepseek", "deepseek-flash", "turbo"), "effort_unsupported"),
    (draft_model("anthropic", "claude-opus-5", "xhighz"), "effort_unsupported"),
    # The speed dial is the OTHER per-request capability a pick can name, and a
    # model that does not sell the tier must be refused rather than silently
    # answered at standard speed: the pane drew a toggle the user turned on.
    (draft_model("deepseek", "deepseek-flash", fast=True), "fast_mode_unsupported"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("model,code", REFUSED_DRAFT_MODELS)
async def test_a_draft_selection_the_engine_could_not_serve_is_refused(
    draft_api, model, code
) -> None:
    """One 422 per way a pick can fail, and NOTHING durable on either route.

    Refusing rather than degrading is the point: the client rendered a choice
    the user made, so answering with a different model is the disagreement this
    feature exists to remove. The refusal must also land BEFORE the create
    route's receipt claim — a claim is a durable write, and a claim left by a
    refused request answers its own retry with "outcome indeterminate".
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    request_id = str(uuid.uuid4())

    preview = await client.post(
        "/v1/desktop/sessions/preview",
        json={"request_id": request_id, "cwd": str(root), "model": model},
    )
    created = await client.post(
        "/v1/desktop/sessions",
        json={"request_id": request_id, "cwd": str(root), "model": model},
    )

    assert preview.status_code == 422, preview.text
    assert created.status_code == 422, created.text
    assert preview.json()["detail"]["code"] == code
    assert created.json()["detail"]["code"] == code
    assert not (root / "sessions").exists(), "a refusal must not create a draft"

    # The same request id is still UNCLAIMED, so the corrected retry is the
    # create it should be rather than a conflict over a claim nobody finished.
    retry = await client.post(
        "/v1/desktop/sessions", json={"request_id": request_id, "cwd": str(root)}
    )
    assert retry.status_code == 200, retry.text
    assert retry.json()["result"]["session_id"]


def test_a_stored_draft_marker_naming_a_decision_only_provider_falls_back(tmp_path) -> None:
    """The marker half of the same door: adopt the DEFAULT, never Jev.

    A marker is written per session and can name anything a previous build accepted.
    This reader is the third place a stored pair becomes a session model (the journal
    validator and the pick boundary are the other two), so it refuses the pair here
    rather than handing the pane a birth model that cannot answer.
    """
    import json

    from local_operator.server.utils import desktop_sessions as utils

    session_dir = tmp_path / "sessions" / "draft-1"
    session_dir.mkdir(parents=True)
    (session_dir / "desktop.json").write_text(
        json.dumps({utils.DRAFT_MODEL_KEY: {"provider": "typesafe", "model_id": "jev-1.13"}}),
        encoding="utf-8",
    )

    assert utils.draft_birth_selection(tmp_path, "draft-1") is None


@pytest.mark.asyncio
async def test_an_effort_on_a_model_with_no_ladder_is_refused(draft_api) -> None:
    """A model that offers no levels must not accept one.

    Separate from the parametrised ladder case because the LADDER is empty here
    rather than merely missing the level: accepting ``none`` would put a "do not
    reason" claim on a band for a turn that cannot express it.
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)

    result = await client.post(
        "/v1/desktop/sessions/preview",
        json={
            "request_id": str(uuid.uuid4()),
            "cwd": str(root),
            "model": draft_model("ollama", "llama3", "low"),
        },
    )
    assert result.status_code == 422, result.text
    assert result.json()["detail"]["code"] == "effort_unsupported"


@pytest.mark.asyncio
async def test_a_draft_preview_publishes_the_fast_dial_it_will_run_on(draft_api) -> None:
    """The draft chip reads the dial off the SAME spec the first turn gets.

    ``selected_model`` is a ``ModelSpec`` on the wire, so both halves of the
    question — whether this route sells the tier at all, and whether the user
    asked for it — ride the frame the pane already renders. A preview that
    dropped them would leave the chip unable to say "available" before the
    first message, which is the reported blocker (ui#1265).
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)

    result = await client.post(
        "/v1/desktop/sessions/preview",
        json={
            "request_id": str(uuid.uuid4()),
            "cwd": str(root),
            "model": draft_model("anthropic", "claude-opus-5", fast=True),
        },
    )
    assert result.status_code == 200, result.text
    model = result.json()["result"]["frontend"]["snapshot"]["selected_model"]
    assert model["fast_mode"] is True, "the pane must show the dial it was asked for"
    assert model["supports_fast_mode"] is True, "and that this route sells it"
    assert not (root / "sessions").exists(), "a preview still costs nothing durable"


@pytest.mark.asyncio
async def test_the_preview_says_a_model_with_no_tier_cannot_go_fast(draft_api) -> None:
    """The other half of the chip: the pair, refused, with nothing durable left.

    ``deepseek-flash`` is a shipped row with no fast tier, so this is the shape
    a released client's picker meets when it offers the toggle anyway.
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)

    result = await client.post(
        "/v1/desktop/sessions/preview",
        json={
            "request_id": str(uuid.uuid4()),
            "cwd": str(root),
            "model": draft_model("deepseek", "deepseek-flash", fast=True),
        },
    )
    assert result.status_code == 422, result.text
    assert result.json()["detail"]["code"] == "fast_mode_unsupported"


@pytest.mark.asyncio
async def test_the_backend_advertises_that_a_draft_can_pick_fast(draft_api) -> None:
    """A client must be able to ASK before it sends the dial.

    ``DraftModel`` inherits ``extra="forbid"``, so an older backend refuses the
    whole create body over one unknown field — not just the dial. That is the
    rule ``draft_selection`` sits beside ``draft_preview`` to state, one field
    down: a renderer that does not see ``draft_fast`` keeps its speed toggle
    inert rather than letting it dispatch into a 422, while the model and effort
    chips it already had keep working.
    """
    client, _root = draft_api

    capabilities = (await client.get("/v1/capabilities")).json()["result"]["features"]

    assert capabilities["draft_fast"] == 1
    assert capabilities["draft_selection"] == 1, "the picker the dial rides on must stay advertised"


def _marker(root: Path, session_id: str) -> dict[str, Any]:
    return json.loads((root / "sessions" / session_id / "desktop.json").read_text())


@pytest.mark.asyncio
async def test_a_created_drafts_choice_is_stored_additively(draft_api) -> None:
    """The marker gains the choice WITHOUT changing the document it already was.

    Additivity is the whole backwards-compatibility contract: every reader of
    ``desktop.json`` in this tree reads keys it knows, and a marker written by
    any earlier build must keep loading. So the same create is run twice — with
    and without a selection — and the no-selection document is asserted to be
    exactly the one that build wrote, key for key.
    """
    _client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    pool = DesktopSessions(root)

    chosen = await pool.create(str(root), model=dict(CHOSEN_MODEL))
    plain = await pool.create(str(root))

    stored = _marker(root, chosen)
    assert stored == {"version": 1, "cwd": str(root.resolve()), "model": CHOSEN_MODEL}
    assert _marker(root, plain) == {"version": 1, "cwd": str(root.resolve())}


@pytest.mark.asyncio
async def test_a_created_drafts_choice_is_what_a_snapshot_reports(draft_api) -> None:
    """The stored choice reaches the COLD VIEWER a real open builds.

    This is the path the pane takes the moment it stops being a draft: the
    route writes the marker, and the first snapshot of that session is answered
    by an ``AttachedSession.cold`` synthesised from it. A choice that survived
    create but not the open would be a chip that names one model while the first
    turn runs another.
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)

    created = await client.post(
        "/v1/desktop/sessions",
        json={
            "request_id": str(uuid.uuid4()),
            "cwd": str(root),
            "model": dict(CHOSEN_MODEL),
        },
    )
    assert created.status_code == 200, created.text
    session_id = created.json()["result"]["session_id"]

    snapshot = await client.get(f"/v1/desktop/sessions/{session_id}")
    assert snapshot.status_code == 200, snapshot.text
    state = snapshot.json()["result"]["payload"]["frontend"]["snapshot"]
    model = state["selected_model"]
    assert model["provider"] == "deepseek" and model["model_id"] == "deepseek-flash"
    assert model["reasoning_effort"] == "max"
    assert state["effective_model"]["model_id"] == "deepseek-flash"
    # The spec a cold frame carries comes from the same synth the preview used,
    # so the draft chip and the first real frame cannot disagree.
    assert tuple(model["reasoning_efforts"]) == ("none", "low", "high", "max")


@pytest.mark.asyncio
async def test_a_created_drafts_fast_dial_is_the_one_its_first_turn_runs_on(draft_api) -> None:
    """The dial travels marker → birth selection → first cold frame.

    Additive like the pair and the level beside it: a body that names no dial
    writes the marker it always wrote (the equality case above pins that).
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    picked = draft_model("anthropic", "claude-opus-5", fast=True)

    created = await client.post(
        "/v1/desktop/sessions",
        json={"request_id": str(uuid.uuid4()), "cwd": str(root), "model": picked},
    )
    assert created.status_code == 200, created.text
    session_id = created.json()["result"]["session_id"]
    assert _marker(root, session_id)["model"]["fast_mode"] is True

    from local_operator.server.utils.desktop_sessions import draft_birth_selection

    seeded = draft_birth_selection(root, session_id)
    assert seeded is not None and seeded.fast_mode is True

    snapshot = await client.get(f"/v1/desktop/sessions/{session_id}")
    assert snapshot.status_code == 200, snapshot.text
    model = snapshot.json()["result"]["payload"]["frontend"]["snapshot"]["selected_model"]
    assert model["fast_mode"] is True, "the first cold frame must agree with the chip"


@pytest.mark.asyncio
async def test_the_conversations_own_selection_outranks_the_one_it_was_born_on(draft_api) -> None:
    """A conversation the user later switched must NOT be dragged back.

    The birth choice is only ever a seed. Once the session's own journal carries
    a selection — a v2 row, written by its leased owner — that row IS the
    answer, whatever the marker still says. This is the failure mode the
    override exists to avoid: a resume that re-applied the birth model would
    silently undo every switch the user made.
    """
    from local_operator.session.model_selection import SELECTED_MODEL_CUSTOM_TYPE

    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    created = await client.post(
        "/v1/desktop/sessions",
        json={"request_id": str(uuid.uuid4()), "cwd": str(root), "model": dict(CHOSEN_MODEL)},
    )
    session_id = created.json()["result"]["session_id"]
    await Transcript(root / "sessions" / session_id).append_custom(
        SELECTED_MODEL_CUSTOM_TYPE,
        {"version": 2, "selector": "anthropic/claude-opus-5", "effort": "low"},
    )

    snapshot = await client.get(f"/v1/desktop/sessions/{session_id}")
    model = snapshot.json()["result"]["payload"]["frontend"]["snapshot"]["selected_model"]
    assert (model["provider"], model["model_id"]) == ("anthropic", "claude-opus-5")
    assert model["reasoning_effort"] == "low"


@pytest.mark.asyncio
async def test_a_journal_selection_is_answered_without_loading_the_catalogue(
    draft_api, monkeypatch
) -> None:
    """The journal check runs BEFORE the provider catalogue.

    ``offered_model_ids`` pays a lazy ``model.discovery`` import (~114 ms on the
    first open after a serve move) and the journal scan is a memoised read, so
    when the journal already owns a selection the catalogue must never be asked —
    the answer is ``None`` either way. The catalogue is patched to raise so any
    call is a failure, not a silent cost.
    """
    import local_operator.model.discovery as discovery
    from local_operator.session.model_selection import SELECTED_MODEL_CUSTOM_TYPE

    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    created = await client.post(
        "/v1/desktop/sessions",
        json={"request_id": str(uuid.uuid4()), "cwd": str(root), "model": draft_model()},
    )
    session_id = created.json()["result"]["session_id"]
    await Transcript(root / "sessions" / session_id).append_custom(
        SELECTED_MODEL_CUSTOM_TYPE,
        {"version": 2, "selector": "deepseek/deepseek-flash", "effort": "low"},
    )

    def _boom(provider: str) -> set[str] | None:
        raise AssertionError("offered_model_ids must not be consulted when the journal owns it")

    monkeypatch.setattr(discovery, "offered_model_ids", _boom)
    assert module.draft_birth_selection(root, session_id) is None


@pytest.mark.asyncio
async def test_an_unknown_provider_answers_without_reading_the_journal(
    draft_api, monkeypatch
) -> None:
    """A vanished provider still returns ``None`` before any journal read."""
    import local_operator.session.model_selection as model_selection

    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    session_id = await DesktopSessions(root).create(str(root))
    marker = root / "sessions" / session_id / "desktop.json"
    marker.write_text(
        json.dumps(
            {
                "version": 1,
                "cwd": str(root),
                "model": draft_model("vanished-provider", "claude-opus-5", "high"),
            }
        )
    )

    def _boom(*_args, **_kwargs):
        raise AssertionError("read_model_selection must not be consulted for an unknown provider")

    monkeypatch.setattr(model_selection, "read_model_selection", _boom)
    assert module.draft_birth_selection(root, session_id) is None


@pytest.mark.asyncio
async def test_a_marker_without_a_journal_selection_still_resolves_the_birth_spec(
    draft_api,
) -> None:
    """The moved journal check changes nothing on the seeding path.

    A marker that names a served model and a session with no journal selection
    still resolves into the birth spec — the reorder only skips the catalogue
    when the journal is authoritative, it never skips the seed.
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    session_id = await DesktopSessions(root).create(str(root), model=draft_model())
    marker = root / "sessions" / session_id / "desktop.json"
    marker.write_text(
        json.dumps(
            {
                "version": 1,
                "cwd": str(root),
                "model": draft_model("deepseek", "deepseek-flash", "high"),
            }
        )
    )

    birth = module.draft_birth_selection(root, session_id)
    assert birth is not None
    assert (birth.provider, birth.model_id) == ("deepseek", "deepseek-flash")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored",
    [
        draft_model("anthropic", "claude-opus-9", "high"),
        draft_model("vanished-provider", "claude-opus-5", "high"),
    ],
)
async def test_a_marker_naming_a_vanished_model_degrades_to_the_default(draft_api, stored) -> None:
    """A stored PAIR that no longer resolves must cost a default, never an open.

    A marker outlives the catalogue that produced it: a provider can be removed
    from the registry, an id can be retired. Neither may fail a resume — the
    conversation still opens, on the configured default, which is exactly
    today's behaviour for a session with no choice.
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    session_id = await DesktopSessions(root).create(str(root))
    marker = root / "sessions" / session_id / "desktop.json"
    marker.write_text(json.dumps({"version": 1, "cwd": str(root), "model": stored}))

    snapshot = await client.get(f"/v1/desktop/sessions/{session_id}")
    assert snapshot.status_code == 200, snapshot.text
    model = snapshot.json()["result"]["payload"]["frontend"]["snapshot"]["selected_model"]
    assert (model["provider"], model["model_id"]) == ("anthropic", "claude-sonnet-5")


@pytest.mark.asyncio
async def test_a_marker_naming_a_retired_level_clamps_within_the_model(draft_api) -> None:
    """A level the ladder no longer offers lands on the nearest rung it does.

    Clamped rather than refused or dropped, and NOT escalated to the config
    default: the model is still served, the conversation is still this user's
    choice, and ``resolve_effort_in`` is the same clamp the owner applies when a
    carried level outlives its route. ``deepseek-flash``'s table default is
    ``high``, so the unrankable word degrades there rather than to ``None``.
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    session_id = await DesktopSessions(root).create(str(root))
    marker = root / "sessions" / session_id / "desktop.json"
    marker.write_text(
        json.dumps(
            {
                "version": 1,
                "cwd": str(root),
                "model": draft_model("deepseek", "deepseek-flash", "turbo"),
            }
        )
    )

    snapshot = await client.get(f"/v1/desktop/sessions/{session_id}")
    assert snapshot.status_code == 200, snapshot.text
    model = snapshot.json()["result"]["payload"]["frontend"]["snapshot"]["selected_model"]
    assert model["model_id"] == "deepseek-flash"
    assert model["reasoning_effort"] == "high"


@pytest.mark.asyncio
async def test_a_pick_that_names_no_level_does_not_invent_one(draft_api) -> None:
    """Choosing a MODEL is not choosing a LEVEL (review round 1, R1).

    ``build_model_spec`` seeds the model's own default rung — ``high`` for
    ``deepseek-flash`` — and a seed that reaches the marker becomes a PIN: the
    plane exports it as ``LOP_MOBILE_CHILD_EFFORT`` and the first turn takes it
    over the machine's configured ``model_effort``. A level nobody chose must not
    silently replace the one they configured, so the marker records ``null`` while
    the pane and the launch both resolve the machine's configured level — exactly
    what a session with no pick at all resolves. The pair is still the user's; only
    the level is theirs to leave alone.

    The route half and the resolver half are BOTH asserted, because either alone
    re-pins the seed: the route would store it, or the resolver would seed it back
    from ``build_model_spec`` on the way in.
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config({**CONFIGURED, "model_effort": "low"})
    session_id = await DesktopSessions(root).create(str(root), model=draft_model())

    stored = _marker(root, session_id)["model"]
    assert stored == {
        "provider": "deepseek",
        "model_id": "deepseek-flash",
        "reasoning_effort": None,
    }, "a level the user never named must not be stored as if they had"

    birth = module.draft_birth_selection(root, session_id)
    assert birth is not None
    assert (birth.provider, birth.model_id) == ("deepseek", "deepseek-flash")
    # The machine's configured level, CLAMPED into the pick's ladder — not the
    # model's seeded rung ("high") and not an absent one. The seed matters: it is
    # what the owner's pair-only model RPC would reseat the conversation on, so a
    # null level here would be the R1 defect arriving by another road.
    assert birth.reasoning_effort == "low"
    assert tuple(birth.reasoning_efforts) == ("none", "low", "high", "max")

    snapshot = await client.get(f"/v1/desktop/sessions/{session_id}")
    assert snapshot.status_code == 200, snapshot.text
    model = snapshot.json()["result"]["payload"]["frontend"]["snapshot"]["selected_model"]
    assert (model["provider"], model["model_id"]) == ("deepseek", "deepseek-flash")
    assert model["reasoning_effort"] == "low"
    assert model["context_window"] == 1000000

    # The DRAFT PREVIEW must agree with the frame the UI swaps it for, from the
    # same resolution: a pane reading "no level" while the first turn runs at the
    # configured one is the flicker ``finishDraft`` makes visible.
    preview = await client.post(
        "/v1/desktop/sessions/preview",
        json={"request_id": str(uuid.uuid4()), "cwd": str(root), "model": draft_model()},
    )
    assert preview.status_code == 200, preview.text
    pane = preview.json()["result"]["frontend"]["snapshot"]["selected_model"]
    assert pane["reasoning_effort"] == model["reasoning_effort"] == "low"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "document",
    [
        "not json at all",
        '["a", "list"]',
        '{"version": 1, "model": "deepseek/deepseek-flash"}',
        '{"version": 1, "model": {"provider": 7, "model_id": "deepseek-flash"}}',
        '{"version": 1, "model": {"provider": "deepseek", "model_id": ""}}',
        '{"version": 1}',
    ],
)
async def test_a_marker_this_code_cannot_read_costs_the_choice_not_the_session(
    draft_api, document
) -> None:
    """The marker is untrusted input, and an unreadable one must not fail an open.

    A hand edit, an interrupted write or an older build can shape ``desktop.json``
    arbitrarily, and the value read out of it decides which model the child
    runtime runs on. ``stored_draft_model`` re-checks every field for that reason;
    this pins the OBSERVABLE consequence: no birth seed, the session still opens,
    and it opens on the configured default — today's behaviour for a session with
    no choice (review round 1, R3).
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    session_id = await DesktopSessions(root).create(str(root))
    (root / "sessions" / session_id / "desktop.json").write_text(document)

    assert module.draft_birth_selection(root, session_id) is None
    snapshot = await client.get(f"/v1/desktop/sessions/{session_id}")
    assert snapshot.status_code == 200, snapshot.text
    model = snapshot.json()["result"]["payload"]["frontend"]["snapshot"]["selected_model"]
    assert (model["provider"], model["model_id"]) == ("anthropic", "claude-sonnet-5")


@pytest.mark.asyncio
async def test_a_marker_that_cannot_be_READ_AT_ALL_also_costs_only_the_choice(draft_api) -> None:
    """The other unreadable-marker shape: a path that is not a readable file.

    ``read_desktop_marker`` swallows ``OSError`` (a directory where the document
    should be, a permission the owner lost, a marker deleted mid-write) and answers
    ``None`` rather than propagating. The same rule as the malformed documents
    above has to hold on this path too, because it is the one a half-written marker
    takes.
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    session_id = await DesktopSessions(root).create(str(root))
    marker = root / "sessions" / session_id / "desktop.json"
    marker.unlink()
    marker.mkdir()

    assert module.draft_birth_selection(root, session_id) is None
    snapshot = await client.get(f"/v1/desktop/sessions/{session_id}")
    assert snapshot.status_code == 200, snapshot.text
    model = snapshot.json()["result"]["payload"]["frontend"]["snapshot"]["selected_model"]
    assert (model["provider"], model["model_id"]) == ("anthropic", "claude-sonnet-5")


@pytest.mark.asyncio
async def test_a_marker_with_an_unreadable_level_keeps_the_pair_and_drops_the_level(
    draft_api,
) -> None:
    """A readable PAIR with an unusable level is not a discarded choice.

    The level is the only field allowed to disappear: the pair still resolves, so
    the conversation still opens on the model the user picked, at the level the
    machine resolves — and NOT at the unreadable value, nor at the model's seed.
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    session_id = await DesktopSessions(root).create(str(root))
    (root / "sessions" / session_id / "desktop.json").write_text(
        json.dumps(
            {
                "version": 1,
                "cwd": str(root),
                "model": draft_model("deepseek", "deepseek-flash", 7),
            }
        )
    )

    birth = module.draft_birth_selection(root, session_id)
    assert birth is not None and birth.model_id == "deepseek-flash"
    # ``CONFIGURED`` names no ``model_effort``, so the machine's resolution IS the
    # model's own default rung — the level a launch that named no level would use.
    # The unreadable 7 is nowhere in it.
    assert birth.reasoning_effort == "high"
    snapshot = await client.get(f"/v1/desktop/sessions/{session_id}")
    model = snapshot.json()["result"]["payload"]["frontend"]["snapshot"]["selected_model"]
    assert model["model_id"] == "deepseek-flash"
    assert model["reasoning_effort"] == "high"


@pytest.mark.asyncio
async def test_both_routes_answer_the_same_refusal_for_a_body_bad_in_two_ways(draft_api) -> None:
    """One body, one answer, whichever route is asked (review round 1, R4).

    Both routes are documented as answering the same refusals; that is only true
    if they also agree on WHICH one a body bad in two ways gets. So the same body —
    a working directory that does not exist AND a provider that does not — is sent
    to both, and the create route must also leave the request unclaimed: a refusal
    that writes the receipt would answer its own retry with "outcome
    indeterminate" instead of the refusal.
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    request_id = str(uuid.uuid4())
    body = {
        "request_id": request_id,
        "cwd": str(root / "does-not-exist"),
        "model": draft_model("no-such-provider", "no-such-model", "high"),
    }

    created = await client.post("/v1/desktop/sessions", json=body)
    previewed = await client.post("/v1/desktop/sessions/preview", json=body)
    assert created.status_code == 409, created.text
    assert previewed.status_code == 409, previewed.text
    assert created.json()["detail"] == previewed.json()["detail"]

    # Unclaimed: the corrected retry of the SAME id is a create, not a conflict.
    corrected = await client.post(
        "/v1/desktop/sessions", json={"request_id": request_id, "cwd": str(root)}
    )
    assert corrected.status_code == 200, corrected.text
    assert corrected.json()["result"]["replayed"] is False


@pytest.mark.asyncio
async def test_a_replayed_create_answers_its_receipt_even_if_the_cwd_is_gone(
    draft_api, tmp_path
) -> None:
    """A retry of a request that SUCCEEDED is answered, not refused (round 2, R7).

    The four admissions run above the receipt claim so a refusal cannot claim a
    request id. The cost of putting them there is that they must NOT run for a
    request whose first attempt already created the session: the client the
    at-most-once contract exists for is the one whose response was lost, and
    answering it with "choose an existing working directory" turns a success into
    a failure. The probe is what keeps the claim's meaning — a recorded key is
    answered from its receipt, admissions and all.
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    workdir = tmp_path / "work"
    workdir.mkdir()
    request_id = str(uuid.uuid4())
    body = {"request_id": request_id, "cwd": str(workdir)}

    first = await client.post("/v1/desktop/sessions", json=body)
    assert first.status_code == 200, first.text
    session_id = first.json()["result"]["session_id"]

    workdir.rmdir()
    replay = await client.post("/v1/desktop/sessions", json=body)
    assert replay.status_code == 200, replay.text
    assert replay.json()["result"]["session_id"] == session_id
    assert replay.json()["result"]["replayed"] is True


@pytest.mark.asyncio
async def test_a_refusal_at_the_model_admission_writes_nothing(draft_api) -> None:
    """The model admission runs BEFORE the target's registry build (round 2, R8).

    ``validate_target`` needs an ``AgentRegistry``, whose constructor materialises
    ``<config>/agents``. Running the target admission first therefore made a body
    refused at the MODEL step — which writes nothing at all — leave a directory
    behind, while the docstring and the docs both said a refusal writes nothing.
    Ordering the pure reads ahead of it is what makes that sentence true; both
    routes keep the same order, so they still answer the same refusal (R4).
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    assert not (root / "agents").exists()
    body = {
        "request_id": str(uuid.uuid4()),
        "cwd": str(root),
        "target": {"kind": "agent", "name": "manager"},
        "model": {"provider": "no-such-provider", "model_id": "x"},
    }

    created = await client.post("/v1/desktop/sessions", json=body)
    previewed = await client.post("/v1/desktop/sessions/preview", json=body)
    assert created.status_code == 422, created.text
    assert previewed.status_code == 422, previewed.text
    assert created.json()["detail"]["code"] == "provider_unknown"
    assert created.json()["detail"] == previewed.json()["detail"]
    assert not (root / "agents").exists(), "a refusal left <config>/agents behind"


def test_the_previews_model_read_does_not_materialise_a_config_directory(tmp_path) -> None:
    """``_configured_effort_without_writing`` reads the config WITHOUT writing it.

    The reader is named for the constraint it carries (round 2, Q-R2-3):
    ``ConfigManager``'s loader mkdirs the directory it is pointed at, and the
    preview is documented as side-effect free. Through HTTP the directory always
    exists, so the write was unreachable by accident rather than by construction;
    a root that does not exist has no configured level, which is the honest
    answer.
    """
    root = tmp_path / "absent" / "deeper"
    spec = desktop_sessions._preview_birth_model(
        root, desktop_sessions.DraftModel(provider="deepseek", model_id="deepseek-flash")
    )
    assert spec.model_id == "deepseek-flash"
    assert not root.exists(), "the config read created the directory it was pointed at"


@pytest.mark.asyncio
async def test_a_pick_with_no_level_matches_the_cold_frame_when_nothing_is_configured(
    draft_api,
) -> None:
    """The two readers agree when the machine configures NO level (round 2, R6).

    With no ``model_effort`` the level a birth RUNS at is the model's own seeded
    rung, and that is the case round 1 broke: the preview resolved through the
    seed-CLEARED spec (the marker's value) instead of the seeded one, so it said
    "no level" while the cold frame and the first turn said ``high``. ``CONFIGURED``
    carries no ``model_effort`` deliberately — with one set the defect is
    invisible, which is why the round-1 guard beside this one could not see it.
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    created = await client.post(
        "/v1/desktop/sessions",
        json={"request_id": str(uuid.uuid4()), "cwd": str(root), "model": draft_model()},
    )
    assert created.status_code == 200, created.text
    session_id = created.json()["result"]["session_id"]

    stored = _marker(root, session_id)["model"]
    assert stored["reasoning_effort"] is None, "the marker stores the CHOICE, not the level"

    frame = (await client.get(f"/v1/desktop/sessions/{session_id}")).json()["result"]
    frame_model = frame["payload"]["frontend"]["snapshot"]["selected_model"]
    pane = await client.post(
        "/v1/desktop/sessions/preview",
        json={"request_id": str(uuid.uuid4()), "cwd": str(root), "model": draft_model()},
    )
    pane_model = pane.json()["result"]["frontend"]["snapshot"]["selected_model"]

    assert frame_model["reasoning_effort"] == "high"
    assert pane_model["reasoning_effort"] == frame_model["reasoning_effort"]
    assert pane_model["reasoning_efforts"] == frame_model["reasoning_efforts"]


@pytest.mark.asyncio
async def test_an_unpicked_draft_answers_the_ladder_and_level_it_will_run_at(draft_api) -> None:
    """A draft that chose NO model still answers its effort reading (round 2).

    The operator's report: on a fresh conversation the effort reading was hidden and
    the picker unreachable, because the pane's ``selected_model`` carried an empty
    ladder and no level — a config-only projection — and the desktop strip gates its
    effort chip and its picker on exactly those fields. The ladder is a
    MODEL-derived field (``ModelSpec.reasoning_efforts``), so the draft's own
    resolution can answer it, and it must: the frame the UI swaps in at send answers
    it too, or the reading changes under the user.

    The WINDOW is deliberately not asserted equal here: it is model-derived in both
    readings, but a real cold open may apply ACCOUNT metadata and a window the plan
    scopes, and this op must not read account metadata (see the module docstring).
    """
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(
        {"hosting": "deepseek", "model_name": "deepseek-flash"}
    )
    body = {"request_id": str(uuid.uuid4()), "cwd": str(root)}

    pane = await client.post("/v1/desktop/sessions/preview", json=body)
    pane_model = pane.json()["result"]["frontend"]["snapshot"]["selected_model"]
    assert (pane_model["provider"], pane_model["model_id"]) == ("deepseek", "deepseek-flash")
    assert pane_model["reasoning_efforts"], "the ladder is what gates the strip's effort chip"
    assert tuple(pane_model["reasoning_efforts"]) == ("none", "low", "high", "max")
    assert pane_model["reasoning_effort"] == "high"

    created = await client.post("/v1/desktop/sessions", json=body)
    session_id = created.json()["result"]["session_id"]
    frame = (await client.get(f"/v1/desktop/sessions/{session_id}")).json()["result"]
    frame_model = frame["payload"]["frontend"]["snapshot"]["selected_model"]
    assert frame_model["reasoning_efforts"] == pane_model["reasoning_efforts"]
    assert frame_model["reasoning_effort"] == pane_model["reasoning_effort"]


@pytest.mark.asyncio
async def test_the_cold_viewer_is_told_the_stored_choice_and_only_for_a_new_conversation(
    draft_api, monkeypatch
) -> None:
    """Spy on the ONE call that turns the marker into a birth sample.

    Three cases, and the two negative ones are the ones that carry the risk: a
    session with no stored choice must engage exactly as it did before this
    feature existed (``initial_model=None``, no override), and a session whose
    journal already answers the question must NOT be handed a birth sample at
    all — the override is what would drag a switched conversation back.
    """
    from local_operator.session.model_selection import SELECTED_MODEL_CUSTOM_TYPE

    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    seen: list[dict[str, Any]] = []
    real = module.AttachedSession.cold

    async def spy(cls, session_id, **kwargs):
        seen.append(kwargs)
        return await real.__func__(cls, session_id, **kwargs)

    monkeypatch.setattr(module.AttachedSession, "cold", classmethod(spy))

    chosen = await DesktopSessions(root).create(str(root), model=dict(CHOSEN_MODEL))
    plain = await DesktopSessions(root).create(str(root))
    switched = await DesktopSessions(root).create(str(root), model=dict(CHOSEN_MODEL))
    await Transcript(root / "sessions" / switched).append_custom(
        SELECTED_MODEL_CUSTOM_TYPE,
        {"version": 2, "selector": "anthropic/claude-opus-5", "effort": "low"},
    )
    for session_id in (chosen, plain, switched):
        assert (await client.get(f"/v1/desktop/sessions/{session_id}")).status_code == 200

    assert len(seen) == 3, seen
    birth = seen[0]["initial_model"]
    assert birth is not None and (birth.provider, birth.model_id) == ("deepseek", "deepseek-flash")
    assert birth.reasoning_effort == "max", "the chosen LEVEL must ride with the pair"
    assert seen[0]["model_selection_override"] is True
    assert seen[1]["initial_model"] is None
    assert seen[1]["model_selection_override"] is False
    assert seen[2]["initial_model"] is None, "the journal owns this conversation's selection"
    assert seen[2]["model_selection_override"] is False


# -- the child transcript route (design § 9.1) --------------------------------
#
# A new READ PATH ACROSS A TRUST BOUNDARY, so these tests are about what the
# route REFUSES at least as much as about the rows it returns. Two ids arrive
# from a renderer that holds an absolute `session_dir` on the wire and must
# never be able to submit one; the route, not the caller, proves membership.

PARENT_ID = "0123456789ab"
CHILD_ID = "abcdef012345"
UNNAMED_CHILD_ID = "001122334455"

#: Every way the containment proof can fail, one per clause. Parametrised so
#: the transcript route and the attachment route cannot drift apart: a gate
#: with two callers is a gate that has to hold for both.
REFUSAL_CASES = [
    "child-id-is-not-an-id",
    "child-id-is-a-path",
    "parent-unknown",
    "parent-is-a-subagent",
    "child-unknown",
    "child-is-the-users-own-conversation",
    "child-is-a-fork",
    "parent-never-named-it",
    "roster-points-outside-the-sessions-root",
]


def subagent_child(
    root: Path,
    *,
    parent_id: str = PARENT_ID,
    child_id: str = CHILD_ID,
    origin: str | None = ORIGIN_SUBAGENT,
) -> tuple[Path, Path]:
    """A parent conversation directory plus one child directory on disk.

    The child's origin marker is written by the PRODUCTION writer
    (`mark_session_origin`) because that marker is a containment fact this
    route reads — a hand-rolled copy in the fixture could drift from the one
    the launcher writes and every refusal test would pass vacuously.
    """
    sessions = root / "sessions"
    parent_dir = sessions / parent_id
    parent_dir.mkdir(parents=True, exist_ok=True)
    (parent_dir / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(root)}))
    child_dir = sessions / child_id
    child_dir.mkdir(parents=True, exist_ok=True)
    if origin is not None:
        mark_session_origin(child_dir, origin, label="reviewer")
    return parent_dir, child_dir


def name_child(parent_dir: Path, *session_dirs: Path, job_id: str = "job-1") -> None:
    """Record children on the parent's roster through the PRODUCTION writer.

    `_write_roster_sidecar` is what `Session._persist_subagent_roster` calls on
    every roster move, so the containment proof is exercised against the store
    shape a runtime actually writes. `session_dir` is the field a record
    carries (there is no `session_id`), and it is the whole basis of the
    ownership check.
    """
    from local_operator.session.session import (
        SUBAGENT_ROSTER_SIDECAR,
        _write_roster_sidecar,
    )

    _write_roster_sidecar(
        parent_dir / SUBAGENT_ROSTER_SIDECAR,
        {
            "version": 1,
            "generation": len(session_dirs),
            "jobs": [],
            "accounting": [],
            "records": [
                {"job_id": f"{job_id}-{index}", "label": "reviewer", "session_dir": str(directory)}
                for index, directory in enumerate(session_dirs)
            ],
        },
    )


def uncontained_pair(tmp_path: Path, case: str) -> tuple[DesktopSessions, str, str]:
    """The pool, parent id and child id for ONE refusal case.

    Each case starts from a real, contained pair and breaks exactly one clause,
    so a refusal cannot be an accident of a fixture that never looked readable.
    """
    parent_dir, child_dir = subagent_child(tmp_path)
    name_child(parent_dir, child_dir)
    pool = DesktopSessions(tmp_path)
    if case == "child-id-is-not-an-id":
        return pool, PARENT_ID, "not-an-id"
    if case == "child-id-is-a-path":
        # What a renderer holding `session_dir` would send if the route ever
        # took a path: an absolute directory, and one that escapes upward.
        return pool, PARENT_ID, str(child_dir)
    if case == "parent-unknown":
        return pool, "ffffffffffff", CHILD_ID
    if case == "parent-is-a-subagent":
        mark_session_origin(parent_dir, ORIGIN_SUBAGENT, label="child-too")
        return pool, PARENT_ID, CHILD_ID
    if case == "child-unknown":
        return pool, PARENT_ID, UNNAMED_CHILD_ID
    if case == "child-is-the-users-own-conversation":
        # On disk, user-owned (an ABSENT marker means the user, see
        # `session_origin`) — and named by the roster, so only the origin
        # clause can refuse it.
        (child_dir / "origin.json").unlink()
        return pool, PARENT_ID, CHILD_ID
    if case == "child-is-a-fork":
        mark_session_origin(child_dir, ORIGIN_FORK, parent=PARENT_ID)
        return pool, PARENT_ID, CHILD_ID
    if case == "parent-never-named-it":
        name_child(parent_dir, tmp_path / "sessions" / UNNAMED_CHILD_ID)
        return pool, PARENT_ID, CHILD_ID
    if case == "roster-points-outside-the-sessions-root":
        elsewhere = tmp_path / "elsewhere" / CHILD_ID
        elsewhere.mkdir(parents=True)
        mark_session_origin(elsewhere, ORIGIN_SUBAGENT, label="reviewer")
        name_child(parent_dir, elsewhere)
        return pool, PARENT_ID, CHILD_ID
    raise AssertionError(f"unhandled refusal case {case!r}")


@pytest.mark.asyncio
async def test_child_route_returns_the_childs_raw_rows_in_the_parents_envelope(tmp_path):
    """§ 9.1: `read_transcript_page`'s rows, verbatim, plus the derived state.

    Verbatim is the requirement that lets the renderer fold a child's page
    through the same reducer as the parent's history, so the assertion is on
    identity with the child's OWN reader — ids, timestamps, types and payloads
    — and not on a rendering of them (`peek` is the counter-example: it drops
    compaction and bookkeeping rows and flattens messages into strings).
    """
    parent_dir, child_dir = subagent_child(tmp_path)
    transcript = Transcript(child_dir)
    ids = [
        (await transcript.append_message(Message.user(f"child row {index}"))).id
        for index in range(3)
    ]
    name_child(parent_dir, child_dir)

    result = await DesktopSessions(tmp_path).child_transcript(PARENT_ID, CHILD_ID)

    expected = [
        json.loads(row.to_json()) for row in read_transcript_page(child_dir, limit=100).entries
    ]
    assert result == {
        "entries": expected,
        "has_more": False,
        "cursor_missing": False,
        "state": "ready",
    }
    assert [row["id"] for row in result["entries"]] == ids
    assert all(set(row) == {"id", "ts", "type", "payload"} for row in result["entries"])


@pytest.mark.asyncio
async def test_child_route_pages_backwards_and_reports_a_vanished_cursor(tmp_path):
    """The envelope's paging rules hold on the CHILD's file, not the parent's."""
    parent_dir, child_dir = subagent_child(tmp_path)
    transcript = Transcript(child_dir)
    ids = [
        (await transcript.append_message(Message.user(f"child row {index}"))).id
        for index in range(5)
    ]
    name_child(parent_dir, child_dir)
    pool = DesktopSessions(tmp_path)

    tail = await pool.child_transcript(PARENT_ID, CHILD_ID, limit=2)
    assert [row["id"] for row in tail["entries"]] == ids[-2:]
    assert tail["has_more"] is True
    assert tail["cursor_missing"] is False

    older = await pool.child_transcript(PARENT_ID, CHILD_ID, before_id=ids[-2], limit=2)
    assert [row["id"] for row in older["entries"]] == ids[-4:-2]
    assert older["has_more"] is True

    # A compaction replaces the JSONL atomically, so a cursor can vanish
    # between two reads; `/history`'s answer to that is the current tail plus
    # `cursor_missing`, and a child page must not invent a second one.
    transcript.path.write_text(
        TranscriptEntry("replacement", 1.0, ENTRY_MESSAGE, {"role": "user"}).to_json() + "\n"
    )
    replaced = await pool.child_transcript(PARENT_ID, CHILD_ID, before_id=ids[0], limit=100)

    assert replaced["cursor_missing"] is True
    assert [row["id"] for row in replaced["entries"]] == ["replacement"]
    assert replaced["state"] == "ready"


@pytest.mark.asyncio
async def test_child_route_point_reads_one_row_above_the_tail(tmp_path):
    """``entry_id`` answers the one row the tail page cannot reach.

    The run-details reader's tail page is 100 rows, so a busy child's launch row
    (``subagent-launch:<job>``, the full brief) is out of reach on open while
    the roster only ships a 200-char clip. The point read must return that row
    whole, return nothing for an unknown id, and refuse a cursor alongside it.
    """
    parent_dir, child_dir = subagent_child(tmp_path)
    transcript = Transcript(child_dir)
    brief = "Brief head. " + "x" * 2_000 + " TAIL-MARKER"
    launch = Message.user(brief)
    launch.id = "subagent-launch:job123"
    await transcript.append_message(launch)
    for index in range(150):
        await transcript.append_message(Message.user(f"child row {index}"))
    name_child(parent_dir, child_dir)
    pool = DesktopSessions(tmp_path)

    tail = await pool.child_transcript(PARENT_ID, CHILD_ID, limit=100)
    assert "subagent-launch:job123" not in [row["id"] for row in tail["entries"]]

    point = await pool.child_transcript(PARENT_ID, CHILD_ID, entry_id="subagent-launch:job123")
    assert point["state"] == "ready"
    assert point["has_more"] is False
    assert [row["id"] for row in point["entries"]] == ["subagent-launch:job123"]
    assert TranscriptEntry.from_json(json.dumps(point["entries"][0])) is not None
    assert "TAIL-MARKER" in json.dumps(point["entries"][0])

    missing = await pool.child_transcript(PARENT_ID, CHILD_ID, entry_id="subagent-launch:nope")
    assert missing["entries"] == []
    assert missing["state"] == "ready"

    with pytest.raises(ValueError):
        await pool.child_transcript(PARENT_ID, CHILD_ID, entry_id="x", before_id="y")


@pytest.mark.asyncio
async def test_child_route_distinguishes_pending_ready_and_gone(tmp_path):
    """Three states, three different answers, and only the filesystem knows.

    `pending` and `gone` are the two absences a reader must not conflate: one
    promises rows that may still arrive, the other is final. Neither is an
    error — the roster still names the child, so the read is legal and the
    ABSENCE is the answer.
    """
    parent_dir, child_dir = subagent_child(tmp_path)
    name_child(parent_dir, child_dir)
    pool = DesktopSessions(tmp_path)

    # The directory exists and nothing has been appended yet: the child may
    # still speak, so this is `pending` — and a caller that paged into the
    # absent file is told to reconcile, exactly as `/history` does.
    assert await pool.child_transcript(PARENT_ID, CHILD_ID) == {
        "entries": [],
        "has_more": False,
        "cursor_missing": False,
        "state": "pending",
    }
    paged = await pool.child_transcript(PARENT_ID, CHILD_ID, before_id="evicted")
    assert paged["cursor_missing"] is True and paged["state"] == "pending"

    # A transcript file that EXISTS with no rows is `ready`: an empty page and
    # an unwritten child are different facts, and only one of them is worth
    # re-probing.
    (child_dir / TRANSCRIPT_FILENAME).write_text("")
    ready = await pool.child_transcript(PARENT_ID, CHILD_ID)
    assert ready == {
        "entries": [],
        "has_more": False,
        "cursor_missing": False,
        "state": "ready",
    }

    # The directory itself gone is final, and still an ANSWER rather than a
    # refusal: the parent's own roster is the evidence the child existed.
    shutil.rmtree(child_dir)
    gone = await pool.child_transcript(PARENT_ID, CHILD_ID)
    assert gone == {
        "entries": [],
        "has_more": False,
        "cursor_missing": False,
        "state": "gone",
    }
    # A caller that paged into a transcript which is no longer there is told to
    # reconcile, exactly as the `pending` branch and `/history` do — the three
    # answers to one question have to agree (review round 1, R1-3).
    paged_gone = await pool.child_transcript(PARENT_ID, CHILD_ID, before_id="evicted")
    assert paged_gone["cursor_missing"] is True
    assert paged_gone["state"] == "gone"


@pytest.mark.parametrize("case", REFUSAL_CASES)
@pytest.mark.asyncio
async def test_child_transcript_refuses_an_uncontained_pair(tmp_path, case):
    pool, session_id, child_id = uncontained_pair(tmp_path, case)
    with pytest.raises(SubagentChildUnavailable):
        await pool.child_transcript(session_id, child_id)


@pytest.mark.parametrize("case", REFUSAL_CASES)
@pytest.mark.asyncio
async def test_child_attachment_refuses_the_same_uncontained_pairs(tmp_path, case):
    """The media route carries the identical gate, not a weaker one."""
    pool, session_id, child_id = uncontained_pair(tmp_path, case)
    with pytest.raises(SubagentChildUnavailable):
        await pool.child_attachment(session_id, child_id, "f" * 32)


@pytest.mark.asyncio
async def test_child_attachment_serves_bytes_for_a_contained_child(tmp_path):
    from local_operator.session.attachments import ATTACHMENTS_DIRNAME, AttachmentStore

    parent_dir, child_dir = subagent_child(tmp_path)
    name_child(parent_dir, child_dir)
    raw = b"\x89PNG\r\n\x1a\nchild-media"
    ref = AttachmentStore(tmp_path / ATTACHMENTS_DIRNAME).put(
        base64.b64encode(raw).decode("ascii"), "image/png"
    )
    assert ref is not None

    attachment = await DesktopSessions(tmp_path).child_attachment(PARENT_ID, CHILD_ID, ref.digest)
    assert isinstance(attachment, tuple)
    data, mime_type = attachment

    assert data == raw and mime_type == "image/png"
    with pytest.raises(KeyError):
        await DesktopSessions(tmp_path).child_attachment(PARENT_ID, CHILD_ID, "f" * 32)


def test_child_attachment_digest_shape_is_enforced_by_the_route_declaration():
    """Same traversal gate as the parent's route: a declared path pattern.

    FastAPI answers a non-matching digest with 422 before the handler runs, so
    a digest can never be a filename this code builds.
    """
    from local_operator.server.app import app

    parameters = app.openapi()["paths"][
        "/v1/desktop/sessions/{session_id}/children/{child_id}/attachments/{digest}"
    ]["get"]["parameters"]
    digest = next(parameter for parameter in parameters if parameter["name"] == "digest")
    assert digest["required"] is True
    assert digest["schema"]["pattern"] == "^[a-f0-9]{32}$"


@pytest.mark.asyncio
async def test_child_transcript_route_is_bearer_gated_and_no_store(tmp_path, monkeypatch):
    """The boundary, on the wire: auth first, then the rows, then no-store.

    This is the REAL-HTTP half — the route, the `require_desktop` dependency
    and `managed_desktop_boundary` together. The adapter tests above prove the
    containment proof; this proves a refusal REACHES a caller as the contract's
    `404 child_not_found` rather than as a 500 or a bare 404 with no code.
    """
    from fastapi.testclient import TestClient

    from local_operator.server.app import app

    parent_dir, child_dir = subagent_child(tmp_path)
    transcript = Transcript(child_dir)
    ids = [
        (await transcript.append_message(Message.user(f"child row {index}"))).id
        for index in range(2)
    ]
    name_child(parent_dir, child_dir)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "token")
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    app.state.desktop_sessions = DesktopSessions(tmp_path)
    path = f"/v1/desktop/sessions/{PARENT_ID}/children/{CHILD_ID}/transcript"

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401
        forbidden = client.get(
            path,
            headers={"Authorization": "Bearer token", "Origin": "https://evil.example"},
        )
        assert forbidden.status_code == 403
        headers = {"Authorization": "Bearer token"}
        response = client.get(path + "?limit=1", headers=headers)
        refused = client.get(
            f"/v1/desktop/sessions/{PARENT_ID}/children/{UNNAMED_CHILD_ID}/transcript",
            headers=headers,
        )
        not_a_child = client.get(
            f"/v1/desktop/sessions/{PARENT_ID}/children/{CHILD_ID}/transcript?limit=501",
            headers=headers,
        )
        long_cursor = client.get(path + "?before_id=" + "a" * 129, headers=headers)
        point = client.get(path + f"?entry_id={ids[0]}&limit=1", headers=headers)
        long_entry = client.get(path + "?entry_id=" + "a" * 129, headers=headers)

    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    body = response.json()["result"]
    assert body["state"] == "ready"
    assert [row["id"] for row in body["entries"]] == ids[-1:]
    assert body["has_more"] is True
    # THE FOUR KEYS, ASSERTED THROUGH THE RESPONSE MODEL — which is where R-1's
    # defect lived and why a pool-level pin could not see it. ``child_transcript``
    # returns ``row.to_json()`` verbatim, and FastAPI then validates the body
    # against ``CRUDResponse[ChildTranscriptPage]``; a ``ts_source`` that is
    # merely DECLARED on that page's row type is materialised onto every row on
    # the way out, defaults included, so the child route silently gained a
    # classifying key nobody computed and its own e2e went red. The child page
    # carries the raw journal envelope and must keep doing exactly that.
    assert all(set(row) == {"id", "ts", "type", "payload"} for row in body["entries"]), body[
        "entries"
    ]

    # A 404 whose code is readable: "I cannot read that pair", retryable on the
    # next pulse when the roster snapshot catches up.
    assert refused.status_code == 404
    assert refused.json()["detail"]["code"] == "child_not_found"
    # Limits and cursors are the app's own bugs, never a user state.
    assert not_a_child.status_code == 422
    assert long_cursor.status_code == 422
    # The point read reaches the wire under the same envelope and bounds.
    assert point.status_code == 200, point.text
    assert [row["id"] for row in point.json()["result"]["entries"]] == ids[:1]
    assert point.json()["result"]["has_more"] is False
    assert long_entry.status_code == 422


@pytest.mark.asyncio
async def test_child_attachment_route_is_bearer_gated_and_no_store(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from local_operator.server.app import app
    from local_operator.session.attachments import ATTACHMENTS_DIRNAME, AttachmentStore

    parent_dir, child_dir = subagent_child(tmp_path)
    name_child(parent_dir, child_dir)
    raw = b"\x89PNG\r\n\x1a\nchild-media-wire"
    ref = AttachmentStore(tmp_path / ATTACHMENTS_DIRNAME).put(
        base64.b64encode(raw).decode("ascii"), "image/png"
    )
    assert ref is not None
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "token")
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    app.state.desktop_sessions = DesktopSessions(tmp_path)
    path = f"/v1/desktop/sessions/{PARENT_ID}/children/{CHILD_ID}/attachments/{ref.digest}"

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        assert client.get(path).status_code == 401
        headers = {"Authorization": "Bearer token"}
        response = client.get(path, headers=headers)
        refused = client.get(
            f"/v1/desktop/sessions/{PARENT_ID}/children/{UNNAMED_CHILD_ID}"
            f"/attachments/{ref.digest}",
            headers=headers,
        )
        bad_digest = client.get(
            f"/v1/desktop/sessions/{PARENT_ID}/children/{CHILD_ID}/attachments/not-a-digest",
            headers=headers,
        )

    assert response.status_code == 200
    assert response.content == raw
    assert response.headers["content-type"] == "image/png"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert refused.status_code == 404
    assert refused.json()["detail"]["code"] == "child_not_found"
    assert bad_digest.status_code == 422


@pytest.mark.asyncio
async def test_attachment_waveform_serves_the_payload_with_the_family_headers(
    tmp_path, monkeypatch
):
    """The waveform route: peaks by digest, the same gates, a 404 on a miss.

    The real-HTTP half of the shows-the-payload claim: bearer gating first,
    then the frozen ``{version, bars, peaks}`` shape, the family's ``nosniff``
    + ``no-store`` headers, an ordinary 404 for a digest with no sidecar, and
    the declared digest pattern refusing a traversal-shaped one before the
    handler runs.
    """
    from fastapi.testclient import TestClient

    from local_operator.audiogen.peaks import PEAK_BARS
    from local_operator.server.app import app
    from local_operator.session.attachments import ATTACHMENTS_DIRNAME, AttachmentStore

    session = tmp_path / "sessions" / "0123456789ab"
    session.mkdir(parents=True)
    (session / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(tmp_path)}))
    store = AttachmentStore(tmp_path / ATTACHMENTS_DIRNAME)
    ref = store.put_bytes(b"ID3\x04\x00\x00\x00wire-peaks", "audio/mpeg")
    assert ref is not None
    bars = [round((index % 7) / 7.0, 4) for index in range(PEAK_BARS)]
    assert store.put_peaks(ref.digest, bars)

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "token")
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    app.state.desktop_sessions = DesktopSessions(tmp_path)
    path = f"/v1/desktop/sessions/0123456789ab/attachments/{ref.digest}/waveform"

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        assert client.get(path).status_code == 401
        headers = {"Authorization": "Bearer token"}
        response = client.get(path, headers=headers)
        missing = client.get(
            f"/v1/desktop/sessions/0123456789ab/attachments/{'f' * 32}/waveform",
            headers=headers,
        )
        bad_digest = client.get(
            "/v1/desktop/sessions/0123456789ab/attachments/not-a-digest/waveform",
            headers=headers,
        )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload == {"version": 1, "bars": PEAK_BARS, "peaks": bars}
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    # A digest with no sidecar is ordinary: the surface paints its no-waveform
    # state rather than treating a missing sidecar as a fault.
    assert missing.status_code == 404
    assert bad_digest.status_code == 422

    # The route DECLARATION carries the traversal gate (the family's rule).
    parameters = app.openapi()["paths"][
        "/v1/desktop/sessions/{session_id}/attachments/{digest}/waveform"
    ]["get"]["parameters"]
    digest = next(parameter for parameter in parameters if parameter["name"] == "digest")
    assert digest["schema"]["pattern"] == "^[a-f0-9]{32}$"


@pytest.mark.asyncio
async def test_child_attachment_waveform_serves_for_a_contained_child(tmp_path):
    from local_operator.audiogen.peaks import PEAK_BARS
    from local_operator.session.attachments import ATTACHMENTS_DIRNAME, AttachmentStore

    parent_dir, child_dir = subagent_child(tmp_path)
    name_child(parent_dir, child_dir)
    store = AttachmentStore(tmp_path / ATTACHMENTS_DIRNAME)
    ref = store.put_bytes(b"ID3\x04\x00\x00\x00child-peaks", "audio/mpeg")
    assert ref is not None
    assert store.put_peaks(ref.digest, [0.25] * PEAK_BARS)

    payload = await DesktopSessions(tmp_path).child_attachment_waveform(
        PARENT_ID, CHILD_ID, ref.digest
    )
    assert payload["bars"] == PEAK_BARS and len(payload["peaks"]) == PEAK_BARS
    # An unknown digest is the same ordinary miss the byte route reports, and
    # the containment proof still runs first: a child the parent never named
    # is refused before the store is touched.
    with pytest.raises(KeyError):
        await DesktopSessions(tmp_path).child_attachment_waveform(PARENT_ID, CHILD_ID, "f" * 32)
    unnamed_dir = tmp_path / "sessions" / UNNAMED_CHILD_ID
    unnamed_dir.mkdir()
    mark_session_origin(unnamed_dir, ORIGIN_SUBAGENT, label="reviewer")
    with pytest.raises(SubagentChildUnavailable):
        await DesktopSessions(tmp_path).child_attachment_waveform(
            PARENT_ID, UNNAMED_CHILD_ID, ref.digest
        )


@pytest.mark.asyncio
async def test_attachment_waveform_host_reads_the_sidecar_or_misses(tmp_path):
    from local_operator.audiogen.peaks import PEAK_BARS
    from local_operator.session.attachments import ATTACHMENTS_DIRNAME, AttachmentStore

    session = tmp_path / "sessions" / "0123456789ab"
    session.mkdir(parents=True)
    (session / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(tmp_path)}))
    store = AttachmentStore(tmp_path / ATTACHMENTS_DIRNAME)
    ref = store.put_bytes(b"ID3\x04\x00\x00\x00host-peaks", "audio/mpeg")
    assert ref is not None
    assert store.put_peaks(ref.digest, [0.5] * PEAK_BARS)

    pool = DesktopSessions(tmp_path)
    payload = await pool.attachment_waveform("0123456789ab", ref.digest)
    assert payload["version"] == 1 and payload["bars"] == PEAK_BARS
    assert pool.bridges == {}, "a cold read must not start an owner"
    with pytest.raises(KeyError):
        await pool.attachment_waveform("0123456789ab", "f" * 32)
    with pytest.raises(KeyError):
        await pool.attachment_waveform("ffffffffffff", ref.digest)


async def legacy_roster(parent_dir: Path, *session_dirs: Path) -> None:
    """Name children the way a PRE-sidecar runtime did: one transcript entry.

    No sidecar, deliberately: that is the shape whose lack of a fork guard let a
    fork inherit the original's children (review round 1, R1-1).
    """
    from local_operator.session.session import SUBAGENT_ROSTER_CUSTOM_TYPE

    await Transcript(parent_dir).append_custom(
        SUBAGENT_ROSTER_CUSTOM_TYPE,
        {
            "version": 1,
            "generation": len(session_dirs),
            "jobs": [],
            "records": [
                {"job_id": f"legacy-{index}", "label": "reviewer", "session_dir": str(directory)}
                for index, directory in enumerate(session_dirs)
            ],
        },
    )


@pytest.mark.asyncio
async def test_a_fork_cannot_read_the_originals_children(tmp_path):
    """A fork inherits the parent's TRANSCRIPT, so the roster needs its fork guard.

    ``fork_session`` clones ``transcript.jsonl`` and leaves
    ``subagent-roster.v1.json`` behind (``fork.EXCLUDED_SIDECARS``), so a legacy
    ``subagent_roster`` entry rides into the fork VERBATIM — and this reader used
    to accept it, letting the fork read the ORIGINAL's children through its own
    route (review round 1, R1-1). The guard is the one every other reader of that
    entry applies: accept it only when it was appended AFTER this session's fork
    boundary.
    """
    from local_operator.fork import fork_session

    parent_dir, child_dir = subagent_child(tmp_path)
    await Transcript(child_dir).append_message(Message.user("child row"))
    await legacy_roster(parent_dir, child_dir)
    pool = DesktopSessions(tmp_path)

    # Positive control: the conversation that actually launched the child reads it.
    assert (await pool.child_transcript(PARENT_ID, CHILD_ID))["state"] == "ready"

    fork_id = await asyncio.to_thread(fork_session, tmp_path, PARENT_ID)
    assert (tmp_path / "sessions" / fork_id / "origin.json").is_file()
    with pytest.raises(SubagentChildUnavailable):
        await pool.child_transcript(fork_id, CHILD_ID)

    # A fork's OWN roster is still honoured — re-stamping the sidecar is what a
    # current runtime does on its first roster move, so the legacy fallback is
    # only what a fresh fork rides until then.
    name_child(tmp_path / "sessions" / fork_id, child_dir)
    assert (await pool.child_transcript(fork_id, CHILD_ID))["state"] == "ready"


@pytest.mark.asyncio
async def test_child_route_refuses_a_child_directory_that_escapes_the_store(tmp_path):
    """The id cannot be a path, but the DIRECTORY it names can be a link.

    ``sessions/`` is writable by anything running as the user, so
    ``sessions/<12-hex>`` pointing outside the store would take the read — and
    the origin check, which follows the link — with it while every id-shaped
    clause above still passed (review round 1, R1-2). The target is resolved and
    must stay inside the store, the same gate ``session/cleanup.py`` and the
    legacy chat workspace route apply.
    """
    parent_dir, existing_child_dir = subagent_child(tmp_path)
    # The link must OCCUPY the id's own path: that is the shape this refuses,
    # and the fixture's real child directory has to make way for it.
    shutil.rmtree(existing_child_dir)
    outside = tmp_path / "outside" / CHILD_ID
    outside.mkdir(parents=True)
    mark_session_origin(outside, ORIGIN_SUBAGENT, label="reviewer")
    (outside / TRANSCRIPT_FILENAME).write_text(
        TranscriptEntry("sneaky", 1.0, ENTRY_MESSAGE, {"role": "user"}).to_json() + "\n"
    )
    link = tmp_path / "sessions" / CHILD_ID
    link.symlink_to(outside, target_is_directory=True)
    name_child(parent_dir, link)

    with pytest.raises(SubagentChildUnavailable):
        await DesktopSessions(tmp_path).child_transcript(PARENT_ID, CHILD_ID)


@pytest.mark.asyncio
async def test_child_route_refuses_a_non_directory_at_the_child_path(tmp_path):
    """``gone`` means the directory is ABSENT; a file is not a child session.

    A path that exists and is not a directory answered ``gone`` before this,
    which reports a deletion that never happened and tells the reader the
    absence is final (review round 1, R1-5).
    """
    parent_dir, child_dir = subagent_child(tmp_path)
    shutil.rmtree(child_dir)
    (tmp_path / "sessions" / CHILD_ID).write_text("not a session")
    name_child(parent_dir, child_dir)

    with pytest.raises(SubagentChildUnavailable):
        await DesktopSessions(tmp_path).child_transcript(PARENT_ID, CHILD_ID)


@pytest.mark.parametrize("limit", [0, -1, 501, 5000])
@pytest.mark.asyncio
async def test_child_transcript_refuses_a_limit_outside_the_page_ceiling(tmp_path, limit):
    """The adapter guards its own argument, because a route is not its only caller.

    The wire bound is the route's ``Query`` (a 422, asserted over HTTP above);
    this keeps a direct caller — a test, a future internal one — from asking for
    an unbounded page, and both read the same ``CHILD_PAGE_LIMIT`` so the number
    exists once (review round 1, R1-6).
    """
    parent_dir, child_dir = subagent_child(tmp_path)
    await Transcript(child_dir).append_message(Message.user("child row"))
    name_child(parent_dir, child_dir)

    with pytest.raises(ValueError):
        await DesktopSessions(tmp_path).child_transcript(PARENT_ID, CHILD_ID, limit=limit)


@pytest.mark.asyncio
async def test_a_visible_lease_warms_the_runtime_and_records_presence_first(tmp_path, monkeypatch):
    """B1: a window LOOKING at a session starts its runtime, off the request path.

    The ordering half is the load-bearing one rather than a style choice.
    `_ensure_bound`'s dial re-asserts whatever presence the facade last
    recorded (TTL-bounded), and a runtime whose viewer was never asserted
    judges itself unwatched and idle-exits about 3 s after the bind
    (`DEFAULT_GRACE_S`) -- so the renderer's next 15 s heartbeat starts
    another one. A spawn per heartbeat is worse than the stall this removes,
    which is why the lease is recorded BEFORE the engage is scheduled.

    The envelope half pins that the warm is the ordinary BACKGROUND bind: a
    foreground envelope would claim the 15 s budget nobody is waiting on and,
    worse, announce itself as a user-visible caller and preempt itself
    (`warm_runtime`'s docstring).
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        order: list[tuple[Any, ...]] = []

        async def record_watch(*, visible: bool, can_notify: bool) -> None:
            order.append(("presence", visible, can_notify))

        async def record_engage(*, foreground: bool = True) -> None:
            order.append(("engage", foreground))

        monkeypatch.setattr(bridge.remote, "update_desktop_watch", record_watch)
        monkeypatch.setattr(bridge.remote, "_ensure_bound", record_engage)
        watcher = bridge.subscribe()
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        task = await _armed_warm(bridge)
        await asyncio.wait_for(task, timeout=10)
        assert order == [("presence", True, True), ("engage", False)], order
    await pool.close()


@pytest.mark.asyncio
async def test_a_hidden_or_notify_only_lease_creates_no_runtime(tmp_path, monkeypatch):
    """The other half of B1's boundary: delivery reachability is not attention.

    Term 3 still counts `visible or can_notify` to PRESERVE a runtime that
    exists, and that policy is untouched here -- but a lease nobody is looking
    at must not CREATE one, or every hidden window in the app would pin ~283 MB
    per session it happens to have open. The visible lease at the end is the
    positive control: the gate is a gate, not a dead path.
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    engages: list[bool] = []

    async def record_engage(*, foreground: bool = True) -> None:
        engages.append(foreground)

    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        monkeypatch.setattr(bridge.remote, "_ensure_bound", record_engage)
        hidden = bridge.subscribe()
        await bridge.watch(hidden.id, visible=False, can_notify=True)
        assert bridge.warm_task is None, "a hidden notifiable lease created a runtime"
        assert bridge.lease_warm_task is None, "a hidden lease armed the warm retry"
        never = bridge.subscribe()
        await bridge.watch(never.id, visible=False, can_notify=False)
        assert bridge.warm_task is None, "a lease with neither term created a runtime"
        assert bridge.lease_warm_task is None, "a lease with neither term armed a retry"
        watcher = bridge.subscribe()
        await bridge.watch(watcher.id, visible=True, can_notify=False)
        task = await _armed_warm(bridge)
        await asyncio.wait_for(task, timeout=10)
    assert engages == [False]
    await pool.close()


@pytest.mark.asyncio
async def test_an_expired_lease_stops_warming_and_releases_presence(tmp_path, monkeypatch):
    """B1 hands the session back exactly as it found it.

    The runtime this change creates leaves through the SAME machinery as
    before: the lease expires (`WATCH_TTL`), term 3 stops counting the desktop
    client, and the existing idle drain reaps it. What the bridge owes is the
    other end of that bargain -- after expiry nothing re-creates the process
    and nothing keeps asserting presence for it.

    The lease is expired by moving ONE subscription's deadline into the past
    rather than by replacing the module's `time` for the module under test: a
    whole-module clock also freezes the retry loop's own comparisons, so the
    next `loop.time()`-based one would silently escape it. The assertion that
    matters is on the presence the facade was last left with -- the explicit
    withdrawal since round 3 -- which is the same thing the fake clock bought.
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    writes: list[dict[str, Any]] = []
    withdrawals: list[str] = []
    engages: list[bool] = []

    async def record_watch(*, visible: bool, can_notify: bool) -> None:
        writes.append({"visible": visible, "can_notify": can_notify})

    async def record_withdraw() -> None:
        withdrawals.append("withdraw")

    async def record_engage(*, foreground: bool = True) -> None:
        engages.append(foreground)

    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        monkeypatch.setattr(bridge.remote, "update_desktop_watch", record_watch)
        monkeypatch.setattr(bridge.remote, "withdraw_desktop_watch", record_withdraw)
        monkeypatch.setattr(bridge.remote, "_ensure_bound", record_engage)
        watcher = bridge.subscribe()
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        task = await _armed_warm(bridge)
        await asyncio.wait_for(task, timeout=10)
        assert writes == [{"visible": True, "can_notify": True}], writes

        # The window stops heartbeating (closed, killed, navigated away) and the
        # expiry loop runs out. The COLD half of the bargain: nothing
        # re-creates the process this change started, and there is no runtime
        # left holding a presence it no longer has -- including no STALE
        # presence: since round 3 the expiry is told as the explicit WITHDRAWAL
        # (which clears the runtime's session-scoped attach memory and is
        # replayed on a re-dial), not as a ``(False, False)`` renewal whose
        # shape a transient stream end also sends.
        watcher.expires = time.monotonic() - 1.0
        await bridge._expire_watches()
        assert engages == [False], "the expired lease started a second engage"
        assert withdrawals == [
            "withdraw"
        ], "a viewer with no runtime was left asserted at after its lease expired"
        # And no pair was re-recorded on the way out: the withdrawal replaced
        # the renewal rather than following it (the last word is the one a
        # successor dial replays).
        assert writes == [{"visible": True, "can_notify": True}], writes

        # A hidden notifiable subscriber on the same bridge, live and fresh,
        # re-warms nothing either -- which is the state the session was in
        # before the visible lease ever arrived. It is still recorded: the pair
        # is the DESIRED presence either way.
        hidden = bridge.subscribe()
        hidden.can_notify, hidden.expires = True, time.monotonic() + 10
        await bridge.refresh_watch()
        assert engages == [False], "a notify-only lease created a runtime"
        assert writes[-1] == {"visible": False, "can_notify": True}, writes
    await pool.close()


@pytest.mark.asyncio
async def test_an_expired_lease_is_released_from_the_owner_that_was_warm(tmp_path, monkeypatch):
    """The other state the same expiry must handle: a runtime that IS up.

    With a bound viewer there is nothing to create -- so the assertion is that
    nothing is, and that the presence which was holding term 3 is WITHDRAWN on
    expiry. That withdrawal is what makes the runtime reapable through the
    existing drain rather than resident for the life of the process, and it is
    the one thing a warm must never change.
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        original = bridge.remote
        writes: list[dict[str, Any]] = []
        withdrawals: list[str] = []

        async def record_watch(*, visible: bool, can_notify: bool) -> None:
            writes.append({"visible": visible, "can_notify": can_notify})

        async def record_withdraw() -> None:
            withdrawals.append("withdraw")

        bridge.remote = cast(
            Any,
            SimpleNamespace(
                is_cold=False,
                update_desktop_watch=record_watch,
                withdraw_desktop_watch=record_withdraw,
            ),
        )
        try:
            now = 200.0
            monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now))
            watcher = bridge.subscribe()
            await bridge.watch(watcher.id, visible=True, can_notify=True)
            assert bridge.warm_task is None, "a bound session was warmed again"
            assert writes[-1] == {"visible": True, "can_notify": True}

            now = 200.0 + module.WATCH_TTL + 1
            await bridge._expire_watches()
            assert withdrawals == [
                "withdraw"
            ], "the owner was left believing a watcher is present after its lease expired"
        finally:
            bridge.remote = original
    await pool.close()


@pytest.mark.asyncio
async def test_a_command_arriving_during_the_warm_shares_one_engage(tmp_path):
    """A click that beats the warm must not deadlock, and must not spawn twice.

    Both callers take the SAME `_bind_lock` -- the warm as the ordinary
    background engage, the command's `bind_runtime()` as the foreground one
    that announces itself and preempts. Pinned structurally rather than on a
    stopwatch: the background bind is parked INSIDE the lock, so a command that
    did not queue on it would get past the park and the engage count would be
    2, and a command that queued on something else could never finish.
    """
    entered = asyncio.Event()
    release = asyncio.Event()
    engages: list[bool] = []

    async def parked_bind(*, foreground: bool) -> None:
        engages.append(foreground)
        if not foreground:
            entered.set()
            await release.wait()

    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        bridge.remote._bind_under_lock = parked_bind  # type: ignore[method-assign]
        watcher = bridge.subscribe()
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        await asyncio.wait_for(entered.wait(), timeout=10)

        command = asyncio.create_task(bridge.remote.bind_runtime())
        # The announcement is set BEFORE the acquire, so waiting on it is
        # waiting for the queue rather than for a duration.
        await asyncio.wait_for(bridge.remote._foreground_arrived.wait(), timeout=10)
        assert not command.done(), "the command did not wait for the warm's bind"
        assert engages == [False], "the command started a second engage"

        release.set()
        await asyncio.wait_for(command, timeout=10)
        assert engages == [False, True]
    await pool.close()


@pytest.mark.asyncio
async def test_repeated_visible_heartbeats_do_not_stack_warms(tmp_path):
    """The renderer re-asserts the lease every 15 s; each one costs at most one.

    A heartbeat during an engage must return without touching `warm_task` --
    the second task would escape `_detach()`'s cancel and duplicate the spawn
    the first one is already performing.
    """
    entered = asyncio.Event()
    release = asyncio.Event()
    engages: list[bool] = []

    async def parked_bind(*, foreground: bool) -> None:
        engages.append(foreground)
        entered.set()
        await release.wait()

    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        bridge.remote._bind_under_lock = parked_bind  # type: ignore[method-assign]
        watcher = bridge.subscribe()
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        first = await _armed_warm(bridge)
        await asyncio.wait_for(entered.wait(), timeout=10)
        for _ in range(3):
            await bridge.watch(watcher.id, visible=True, can_notify=True)
            assert bridge.warm_task is first, "a heartbeat during the engage stacked a task"
        release.set()
        await asyncio.wait_for(first, timeout=10)
    assert engages == [False]
    await pool.close()


@pytest.mark.asyncio
async def test_the_watch_route_returns_while_the_warm_is_still_binding(tmp_path, monkeypatch):
    """The non-blocking half, driven through the real route.

    `/watch` is on a 15 s heartbeat that also drives the sidebar's live
    markers, so a handler that awaited the spawn would move the cold cost onto
    the heartbeat instead of removing it. Parked engage plus a bounded wait, so
    a handler that awaited it could not answer at all.

    The bridge is held for the whole test on purpose: in production the SSE
    subscription is the second user that keeps an in-flight warm alive, and a
    warm with no holder is cancelled when its own request releases.
    """
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.server.routes import desktop_sessions as routes

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "warm-token")
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes.router)
    sid = await pool.create(str(tmp_path))

    entered = asyncio.Event()
    release = asyncio.Event()

    async def parked_bind(*, foreground: bool = True) -> None:
        entered.set()
        await release.wait()

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer warm-token"},
    ) as client:
        async with pool.session(sid) as bridge:
            assert bridge.remote is not None
            monkeypatch.setattr(bridge.remote, "_ensure_bound", parked_bind)
            subscription = bridge.subscribe()
            response = await asyncio.wait_for(
                client.post(
                    f"/v1/desktop/sessions/{sid}/watch",
                    json={
                        "subscription_id": subscription.id,
                        "visible": True,
                        "can_notify": True,
                    },
                ),
                timeout=10,
            )
            assert response.status_code == 200, response.text
            assert response.json()["result"] == {"lease_seconds": 45}
            await asyncio.wait_for(entered.wait(), timeout=10)
            task = bridge.warm_task
            assert task is not None and not task.done()
            release.set()
            await task
    await pool.close()


@pytest.mark.asyncio
async def test_a_cold_facade_is_told_the_live_aggregate_not_the_last_heartbeat(
    tmp_path, monkeypatch
):
    """H1: the pair a cold facade holds for its NEXT dial is the CURRENT one.

    The record taken before a warm is what makes the runtime it starts count
    its viewer from the first tick, and `_dial` re-asserts the same record when
    that runtime comes up. So a cold facade must be told the live aggregate on
    every beat: hide the window (or let the lease lapse) during the ~1 s a spawn
    takes, and a facade that skipped the write leaves `visible=True` standing,
    which the dial then asserts for a viewer who has gone -- one idle runtime
    (~82 MB) held for up to the next beat (15 s) plus the runtime-side lease and
    the 3 s drain.

    The engage here is recorded rather than performed, so the facade stays cold
    for the second half; what is under test is the write, not the bind.
    """
    writes: list[dict[str, Any]] = []
    engages: list[bool] = []

    async def record_watch(*, visible: bool, can_notify: bool) -> None:
        writes.append({"visible": visible, "can_notify": can_notify})

    async def record_engage(*, foreground: bool = True) -> None:
        engages.append(foreground)

    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        monkeypatch.setattr(bridge.remote, "update_desktop_watch", record_watch)
        monkeypatch.setattr(bridge.remote, "_ensure_bound", record_engage)
        watcher = bridge.subscribe()
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        assert writes == [{"visible": True, "can_notify": True}], writes

        # The window goes to the background while the engage it just armed is
        # still in flight. The runtime it starts must not be told a viewer is
        # looking when one is not.
        await bridge.watch(watcher.id, visible=False, can_notify=True)
        assert writes[-1] == {"visible": False, "can_notify": True}, writes
    await pool.close()


@pytest.mark.asyncio
async def test_a_failing_warm_is_paced_rather_than_retried_every_heartbeat(tmp_path, monkeypatch):
    """MAJOR-1: an unattended retry must not spawn a child on every beat.

    The renderer heartbeats `/watch` every 15 s for as long as a window is
    focused, so a bind that cannot start (credential gone, an MCP hang, an
    unwritable config dir) used to be re-attempted -- a real child spawn each
    time -- once per beat, indefinitely, with no user behind it and nothing on
    any surface to say so. The retry loop keeps the intent but charges an
    attempt that actually ran a doubling backoff.

    The module clock is frozen so the assertion is about the rule (a heartbeat
    inside the backoff re-engages nothing) rather than about how fast this
    machine can sleep; the clock is then advanced by hand, which is the only
    thing that stands in for 30 s of real time, in heartbeat-sized steps so the
    45 s lease stays live across each one (a retry that stopped because the
    lease LAPSED would prove nothing about the pace).

    The ceiling and the lease bound are asserted here too, because "paced" is
    only half of what this finding asks for: an unattended retry is only safe if
    the pace stops growing and if a lease that stops being renewed ends it.
    """
    attempts: list[bool] = []

    async def exploding_bind(*, foreground: bool = True) -> None:
        attempts.append(foreground)
        raise ConnectionError("no runtime")

    now = 100.0

    def clock() -> float:
        return now

    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=clock))
    # `raising=False` so a tree without the knob reports the BEHAVIOUR this
    # test is about rather than the missing attribute: the polling pace is
    # what makes these tests fast, not what they assert.
    monkeypatch.setattr(module, "_LEASE_WARM_POLL_S", 0.01, raising=False)
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        monkeypatch.setattr(bridge.remote, "_ensure_bound", exploding_bind)
        watcher = bridge.subscribe()
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        first = await _armed_warm(bridge)
        await asyncio.wait_for(first, timeout=10)
        # WAIT ON THE PACE, NOT ON THE ATTEMPT COUNT. The fake bind appends the
        # attempt before the loop awaits the task and charges the pace, so
        # `attempts == [False]` is true for a scheduling window before
        # `warm_backoff_s` is -- which is the race QA round 2, Q1 caught here.
        await _until(
            lambda: bridge.warm_backoff_s == module._LEASE_WARM_BACKOFF_S,
            why="the first attempt that ran was not paced",
        )
        assert attempts == [False], attempts

        # Three heartbeats, all inside the backoff: the deadline cannot arrive
        # on a frozen clock, so every one of them must be answered with nothing.
        for _ in range(3):
            await bridge.watch(watcher.id, visible=True, can_notify=True)
            await asyncio.sleep(0.05)
        assert attempts == [False], "a heartbeat inside the backoff re-engaged"
        assert bridge.warm_backoff_s == module._LEASE_WARM_BACKOFF_S, bridge.warm_backoff_s

        # The intent is still there when the backoff expires, with no user
        # action and no heartbeat in between -- and the second attempt grows the
        # pace rather than resetting it. The predicate is the FIELD the pace is
        # asserted on, so the poll cannot land between an attempt and its charge.
        now = 100.0 + module._LEASE_WARM_BACKOFF_S + 1
        await _until(
            lambda: bridge.warm_backoff_s == 2 * module._LEASE_WARM_BACKOFF_S,
            why="the backoff never re-engaged the intent",
        )
        assert attempts == [False, False], attempts

        async def advance(seconds: float) -> None:
            """Move the clock in heartbeat-sized steps, renewing as a window does.

            The loop re-asks the lease on every pass, so a single clock jump
            past `WATCH_TTL` would end the retries for the wrong reason -- the
            lease lapsing rather than the pace holding. Each step is therefore a
            genuine heartbeat, which is also the strongest form of the assertion
            above: MANY beats inside one backoff, and none of them may re-engage
            the intent or reset the pace it landed in.
            """
            nonlocal now
            while seconds > 0:
                step = min(15.0, seconds)
                now += step
                seconds -= step
                await bridge.watch(watcher.id, visible=True, can_notify=True)

        # TWO more attempts reach and hold the ceiling: 60 -> 120 -> 120, the
        # second of them being the clamp taking `min(2 * 120, 120)` instead of
        # doubling on to 240. Read off the loop's own `min()` that would be an
        # assertion by inspection; the pace is observed here instead.
        #
        # `warm_not_before` is the field that moves for BOTH of them (the clamped
        # attempt leaves `warm_backoff_s` at the value it already had), and the
        # loop writes it AFTER the pace in one synchronous block, so waiting on
        # it is waiting for the attempt AND its charge -- even when the attempt
        # lands in the middle of `advance` rather than after it, which is the
        # second race QA round 2, Q1 reproduced.
        for _ in range(2):
            prior = bridge.warm_not_before
            await advance(bridge.warm_backoff_s + 1)
            await _until(
                lambda: bridge.warm_not_before > prior,
                why="the backoff never re-engaged the intent",
            )
        assert attempts == [False] * 4, attempts
        assert (
            bridge.warm_backoff_s == module._LEASE_WARM_BACKOFF_CAP_S
        ), f"the backoff is not clamped at the ceiling: {bridge.warm_backoff_s}"

        # AND THE LEASE ENDS IT. The pace is waited out in poll-sized slices
        # rather than one long sleep for exactly this case: a lease withdrawn
        # during the 120 s wait must end the retries within a slice, not after
        # the wait.
        watcher.expires = module.time.monotonic() - 1.0
        await _until(
            lambda: bridge.lease_warm_task is not None and bridge.lease_warm_task.done(),
            why="the retry loop outlived the lease whose intent it was holding",
        )
        assert len(attempts) == 4, "a withdrawn lease kept re-engaging"
    await pool.close()


@pytest.mark.asyncio
async def test_a_lease_driven_warm_survives_the_facades_recovery_window(tmp_path, monkeypatch):
    """QA Q1: a lease's intent must outlive one refuted attempt.

    A viewer that has just lost its runtime sits in owner recovery for up to
    `COLD_FALLBACK_S` (~9.4 s measured end to end on this path), and
    `_ensure_bound` returns at its own `_recovering` guard -- no error, no
    engage, nothing started and nothing to report. The desktop panel's own shape
    is `visible` -> reaped -> `visible` again a fraction of a second later, i.e.
    INSIDE that window; with one attempt per `/watch` the attempt was simply
    lost, and the user's next command paid the cold bind this feature exists to
    remove while the renderer's next beat was 15 s away.

    `_bind_under_lock` is the patch point rather than `_ensure_bound`, because
    the guard under test IS the real `_ensure_bound`: a fake one would record an
    engage the real recovery never makes, and the test would pass for the wrong
    reason. Nothing binds, so the second half is about the loop re-asking on its
    own, with no further heartbeat.
    """
    engages: list[bool] = []

    async def record_bind(*, foreground: bool) -> None:
        engages.append(foreground)

    # `raising=False` so a tree without the knob reports the BEHAVIOUR this
    # test is about rather than the missing attribute: the polling pace is
    # what makes these tests fast, not what they assert.
    monkeypatch.setattr(module, "_LEASE_WARM_POLL_S", 0.01, raising=False)
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        bridge.remote._bind_under_lock = record_bind  # type: ignore[method-assign]
        bridge.remote._recovering = True
        watcher = bridge.subscribe()
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        await asyncio.sleep(0.2)
        assert engages == [], "an attempt was made while recovery owned the dial"

        # Recovery releases the facade -- what `_give_up_recovery` ends in, minus
        # the flags this test does not exercise.
        bridge.remote._recovering = False
        await _until(
            lambda: bool(engages),
            why="the lease's intent did not survive the recovery window",
        )
        assert engages == [False], "the lease's intent did not survive the recovery window"
    await pool.close()


@pytest.mark.asyncio
async def test_a_lease_driven_warm_survives_an_in_flight_bind(tmp_path, monkeypatch):
    """H2: `engage_in_flight` is a reason to wait, not a reason to forget.

    `warm()` answers "warming" and starts NOTHING when the facade's bind lock is
    held -- right for the route caller, whose own send joins that bind, but the
    lease-driven warm has no send behind it: before the retry loop, a beat
    landing in a foreign holder's window (another subscriber's `attach_existing`
    takes the same lock across a thread hop) warmed nothing, and a click in the
    following 15 s paid the full cold spawn.

    The lock is taken directly here, which is the narrowest way to produce the
    state `warm()` samples, and released with no heartbeat in between.
    """
    engages: list[bool] = []

    async def record_bind(*, foreground: bool) -> None:
        engages.append(foreground)

    # `raising=False` so a tree without the knob reports the BEHAVIOUR this
    # test is about rather than the missing attribute: the polling pace is
    # what makes these tests fast, not what they assert.
    monkeypatch.setattr(module, "_LEASE_WARM_POLL_S", 0.01, raising=False)
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        bridge.remote._bind_under_lock = record_bind  # type: ignore[method-assign]
        await bridge.remote._bind_lock.acquire()
        try:
            watcher = bridge.subscribe()
            await bridge.watch(watcher.id, visible=True, can_notify=True)
            await asyncio.sleep(0.2)
            assert engages == [], "a warm engaged beside a bind already in flight"
            assert bridge.warm_task is None
        finally:
            bridge.remote._bind_lock.release()
        await _until(
            lambda: bool(engages),
            why="the lease's intent did not survive the wait",
        )
        assert engages == [False], "the lease's intent did not survive the wait"
    await pool.close()


@pytest.mark.asyncio
async def test_a_deliberately_stopped_session_is_not_warmed_by_a_visible_lease(
    tmp_path, monkeypatch
):
    """Reviewer round-2 MAJOR-1: a focused viewer must not resurrect a stop.

    `_recover_runtime` already refuses on `session_was_stopped()` -- "it is what
    keeps the takeover from resurrecting a session a kill switch just ended"
    (`session/attached.py`) -- and the desktop stop's own copy promises that
    `/resume` re-opens a stopped conversation. Without the same guard the
    lease-driven warm did it for free: the user stops a session in the focused
    window, the runtime exits, and the next beat (<= 15 s, ~82 MB idle) starts a
    fresh runtime for the session they just ended, clearing the `stopped_at`
    marker the stop wrote.

    Both halves of the contract are pinned here: the beat that must engage
    nothing while the session is stopped, and the explicit resume that must
    behave exactly as before.
    """
    engages: list[bool] = []

    async def record_engage(*, foreground: bool = True) -> None:
        engages.append(foreground)

    monkeypatch.setattr(module, "_LEASE_WARM_POLL_S", 0.01, raising=False)
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        monkeypatch.setattr(bridge.remote, "_ensure_bound", record_engage)
        # Exactly the shape `request_stop` leaves (and the one the reviewer
        # reproduced): the flag is set BEFORE the op is sent, so
        # `await remote.session_was_stopped()` answers True from the facade
        # alone, without consulting the wake store.
        bridge.remote._deliberate_stop = True
        watcher = bridge.subscribe()
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        await asyncio.sleep(0.2)
        assert engages == [], "a deliberately stopped session was warmed"
        assert bridge.warm_task is None
        assert bridge.lease_warm_task is None

        # The resume: `_finish_sync` clears the flag on the sync that re-attaches
        # the viewer, and the next visible beat must warm as it always has.
        bridge.remote._deliberate_stop = False
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        task = await _armed_warm(bridge)
        await asyncio.wait_for(task, timeout=10)
        assert engages == [False], engages
    await pool.close()


@pytest.mark.asyncio
async def test_a_stop_ends_the_lease_warm_that_was_already_retrying(tmp_path, monkeypatch):
    """The other seam of MAJOR-1: a loop armed before the stop must honour it.

    A loop already pacing an attempt is a warm that is still trying, and the
    per-pass re-ask is the only place a stop landing mid-pace can end it --
    otherwise the loop's next attempt resurrects the session the user just
    ended, seconds after they ended it. The pace goes with the intent too: a
    later `/resume` is a user action and must not wait out a deadline no live
    intent is holding.
    """
    attempts: list[bool] = []

    async def exploding_bind(*, foreground: bool = True) -> None:
        attempts.append(foreground)
        raise ConnectionError("no runtime")

    monkeypatch.setattr(module, "_LEASE_WARM_POLL_S", 0.01, raising=False)
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        monkeypatch.setattr(bridge.remote, "_ensure_bound", exploding_bind)
        watcher = bridge.subscribe()
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        first = await _armed_warm(bridge)
        await asyncio.wait_for(first, timeout=10)
        await _until(
            lambda: bridge.warm_backoff_s == module._LEASE_WARM_BACKOFF_S,
            why="the attempt that ran was not paced",
        )
        assert attempts == [False], attempts

        bridge.remote._deliberate_stop = True
        await _until(
            lambda: bridge.lease_warm_task is not None and bridge.lease_warm_task.done(),
            why="the retry loop outlived the deliberate stop",
        )
        assert attempts == [False], "a stopped session was re-attempted"
        assert bridge.warm_backoff_s == 0.0, "the stopped intent kept its pace"

        # And the next beat does not ARM a fresh loop for the stopped session --
        # the arm guard, not the loop's re-ask, is what answers here. It is
        # checked by identity: `lease_warm_task` keeps the last loop once it has
        # finished (a done task is not None), so a new object is the shape a
        # missing guard takes.
        stopped_loop = bridge.lease_warm_task
        assert stopped_loop is not None and stopped_loop.done()
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        await asyncio.sleep(0.2)
        assert bridge.lease_warm_task is stopped_loop, "a stopped session was re-armed"
        assert attempts == [False], attempts
    await pool.close()


@pytest.mark.asyncio
async def test_a_runtime_that_boots_then_dies_is_paced_not_respawned_each_beat(
    tmp_path, monkeypatch
):
    """Reviewer round-2 MINOR-1: the pace follows the ATTEMPT, not its outcome.

    A runtime that comes up and then dies -- a late boot failure, an OOM, a
    build-stamp restart gone wrong -- passes the loop's post-await `is_cold`
    check. Charging the pace only on the cold side of that check left
    `warm_backoff_s` at 0.0 and the renderer's next beat started another child
    (reproduced: 4 beats -> 4 attempts), which is round-1 MAJOR-1's unattended
    spawn loop one failure shape over.

    `_ensure_bound` stands in for the spawn: it makes the viewer BOUND through
    the real `is_cold` predicate (the `_client` that property reads), and the
    test then kills it exactly as a crash does -- `_client` back to None --
    before the next beat. The clock is frozen and advanced by hand, as in the
    pacing pin, so the assertions are about the rule rather than machine speed.
    """
    attempts: list[bool] = []
    now = 100.0

    def clock() -> float:
        return now

    class BoundClient:
        """Only what `is_cold` and the presence RPC read."""

        connected = True

        def close(self) -> None:
            pass

        async def desktop_watch(self, *, visible: bool, can_notify: bool) -> None:
            pass

    async def boot_then_die(*, foreground: bool = True) -> None:
        attempts.append(foreground)
        remote._client = BoundClient()  # type: ignore[assignment]
        remote._ready_for_events = True

    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(module, "_LEASE_WARM_POLL_S", 0.01, raising=False)
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        # Bound once, as a local: the closure below cannot see the narrowing the
        # assertion above gives `bridge.remote`.
        remote = bridge.remote
        monkeypatch.setattr(remote, "_ensure_bound", boot_then_die)
        watcher = bridge.subscribe()
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        await _until(
            lambda: bridge.warm_backoff_s == module._LEASE_WARM_BACKOFF_S,
            why="an attempt that left the viewer bound was not charged",
        )
        assert attempts == [False], attempts

        # The crash, then three heartbeats inside the pace: the old behaviour
        # was a real spawn per beat, and the deadline cannot arrive on a frozen
        # clock, so nothing here may attempt.
        remote._client = None
        for _ in range(3):
            await bridge.watch(watcher.id, visible=True, can_notify=True)
            await asyncio.sleep(0.05)
        assert attempts == [False], "a beat inside the pace re-spawned the runtime"
        assert bridge.warm_backoff_s == module._LEASE_WARM_BACKOFF_S, bridge.warm_backoff_s

        # The intent survives the pace and the second attempt is charged too
        # (30 -> 60), so a session that keeps crashing keeps backing off rather
        # than settling into a per-beat cadence.
        now += module._LEASE_WARM_BACKOFF_S + 1
        await _until(
            lambda: bridge.warm_backoff_s == 2 * module._LEASE_WARM_BACKOFF_S,
            why="the paced intent never re-engaged",
        )
        assert attempts == [False, False], attempts
    await pool.close()


@pytest.mark.asyncio
async def test_a_fresh_intent_does_not_inherit_a_withdrawn_ones_pace(tmp_path, monkeypatch):
    """QA round-2 Q2: an abandoned intent's pace must not charge the next one.

    `_clear_warm_backoff` promises a fresh cold period starts from the base, but
    the loop exits on a withdrawn lease without clearing, so a viewer returning
    12 s into a 30 s pace paid the remaining 15.9 s before its first child
    appeared (measured; up to the 120 s ceiling on a longer failure). The pace
    belongs to the intent that earned it, and a withdrawn lease ends that
    intent: on the frozen clock a wrongly inherited pace shows up as an attempt
    that never happens at all.
    """
    attempts: list[bool] = []
    now = 500.0

    def clock() -> float:
        return now

    async def exploding_bind(*, foreground: bool = True) -> None:
        attempts.append(foreground)
        raise ConnectionError("no runtime")

    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(module, "_LEASE_WARM_POLL_S", 0.01, raising=False)
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        monkeypatch.setattr(bridge.remote, "_ensure_bound", exploding_bind)
        watcher = bridge.subscribe()
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        first = await _armed_warm(bridge)
        await asyncio.wait_for(first, timeout=10)
        await _until(
            lambda: bridge.warm_backoff_s == module._LEASE_WARM_BACKOFF_S,
            why="the attempt that ran was not paced",
        )

        # The window leaves, well inside the 30 s pace. The beat itself drops
        # the pace (it is the first with no live visible lease), so the clear
        # does not wait for the loop to notice.
        watcher.expires = module.time.monotonic() - 1.0
        await bridge.refresh_watch()
        assert bridge.warm_backoff_s == 0.0, "a withdrawn intent kept its pace"

        # It comes back 12 s later, and the fresh intent engages at once.
        now += 12.0
        watcher.expires = module.time.monotonic() + module.WATCH_TTL
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        await _until(
            lambda: bridge.warm_backoff_s == module._LEASE_WARM_BACKOFF_S,
            why="the fresh intent waited out the abandoned one's deadline",
        )
        assert len(attempts) == 2, attempts
    await pool.close()


# ---------------------------------------------------------------------------
# Moving a live session's working directory (POST .../working-directory)
# ---------------------------------------------------------------------------


class MoveClient:
    """The attach client's move-relevant surface, and nothing else.

    The two refusals that matter for a move are both decided from state a real
    client holds (a live socket, an ack that is not ``retiring``), so this double
    is what lets the route's tests reach them without spawning a runtime — the
    same shape ``tests/unit/session/test_remote_move.py`` uses one layer down,
    lifted here because these tests are about what the ROUTE and the BRIDGE do
    with each answer.
    """

    def __init__(self, answer: str = "retiring") -> None:
        self.answer = answer
        self.ops: list[str] = []
        #: The exclusivity flags this double was asked with, so a test can assert
        #: the ROUTE asked for the fence rather than trusting that it did.
        self.exclusive_calls: list[bool] = []
        # ``is_cold`` and ``move_will_wait`` both read this.
        self.connected = True
        # Advertised exactly as a real owner does (``EXCLUSIVE_MOVE_CAPABILITY``
        # in its record). The move path fails CLOSED without it, so a double that
        # omitted it would exercise the refusal rather than the move.
        self.supports_exclusive_move = True

    async def retire_now(self, *, exclusive: bool = False) -> str:
        self.ops.append("retire_now")
        self.exclusive_calls.append(exclusive)
        return self.answer

    def close(self) -> None:
        pass


class LegacyMoveClient:
    """A runtime from before the wire grew ``retire_now``.

    A class rather than a ``SimpleNamespace`` for the reason the warm tests
    record: ``dispose()`` tests the client for set membership, and a
    ``SimpleNamespace`` defines ``__eq__`` and so is unhashable.

    Deliberately WITHOUT ``supports_exclusive_move``: this is the skew case, and
    the move path must fail closed on it (refuse with the update sentence) rather
    than retire a runtime that would ignore the exclusivity flag.
    """

    connected = True

    def close(self) -> None:
        pass


def _bind_move_client(bridge: Any, client: object, *, idle: bool = True) -> None:
    """Make the bridge's facade look bound, and idle unless told otherwise.

    ``runtime_idle`` is replaced rather than arranged, because the boundary
    between "idle" and "working" is the RUNTIME's (it re-checks ``may_refresh``
    on its own side); what the route owes is a faithful mapping of each answer.
    """
    bridge.remote._client = client
    bridge.remote._ready_for_events = True
    bridge.remote.runtime_idle = lambda: idle  # type: ignore[method-assign]


def _move_body(cwd: str, request_id: str | None = None) -> dict[str, str]:
    return {"request_id": request_id or str(uuid.uuid4()), "cwd": cwd}


def _error_message(response: Any) -> str:
    """The human sentence from a refusal, in either body shape this API uses.

    The ladder answers a NAMED condition with the message envelope
    (``{code, params, text}`` since E2a; ``message`` before it) and an ordinary
    refusal with a bare string, so a test that wants the sentence reads
    whatever the dict carries rather than assuming one — which is also what
    the desktop client does.
    """
    detail = response.json()["detail"]
    if not isinstance(detail, dict):
        return str(detail)
    return str(detail.get("text") or detail.get("message") or "")


def _error_code(response: Any) -> str | None:
    """The machine-readable condition on a NAMED-condition refusal, else None."""
    detail = response.json()["detail"]
    return str(detail["code"]) if isinstance(detail, dict) else None


def _marker_path(root: Path, session_id: str) -> Path:
    return root / "sessions" / session_id / module.DESKTOP_MARKER_NAME


@pytest_asyncio.fixture
async def move_api(tmp_path: Path, monkeypatch):
    """A minimal app over THIS test's config root, for the move route.

    The same shape as ``draft_api`` above (its own ``tmp_path``, every ``CMUX_*``
    stripped, the pool closed after the client): the property under test is what
    a move does to the FILESYSTEM and to the bridge's own fields, so the root has
    to be the test's own and the pool has to outlive the requests rather than be
    reconstructed per call. ``app.state.desktop_sessions`` is how a test reaches
    the BRIDGE — the durability and re-engage claims are about what it does with
    fields it owns, not about the JSON the route returned.
    """
    for name in list(os.environ):
        if name.startswith("CMUX_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "move-test-token")
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    app.state.desktop_sessions = DesktopSessions(tmp_path)
    app.include_router(desktop_sessions.router)
    app.include_router(capabilities.router)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer move-test-token"},
    ) as client:
        yield client, app, tmp_path.resolve()
    if hasattr(app.state, "desktop_sessions"):
        await app.state.desktop_sessions.close()


@pytest.mark.asyncio
async def test_a_bound_move_retires_the_runtime_and_answers_the_new_directory(move_api) -> None:
    """The bound path: the runtime has to go, and the receipt says where it went.

    ``will_wait`` is asserted True because this is the case it exists to
    describe — the runtime has to be asked to retire, which takes seconds — and
    a MOVED session whose receipt said ``will_wait: False`` while it repaid a
    spawn would be the hint lying about the one thing it is read for.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))

    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        double = MoveClient()
        _bind_move_client(bridge, double)
        request = _move_body(str(after))
        response = await client.post(f"/v1/desktop/sessions/{sid}/working-directory", json=request)

        assert response.status_code == 200, response.text
        result = response.json()["result"]
        assert result["outcome"] == "rebound"
        assert result["cwd"] == str(after)
        assert result["label"] == str(after).replace(str(root), "~", 1)
        assert result["will_wait"] is True
        assert double.ops == ["retire_now"], "the runtime was not asked to leave"
        assert bridge.remote.cwd == str(after), "the viewer still works in the old tree"


@pytest.mark.asyncio
async def test_a_cold_move_is_a_field_assignment_and_answers_cold(move_api, monkeypatch) -> None:
    """The common case — `lop` opens cold — is a field assignment, and the
    assertion that matters is not the return value: 92 green tests were once
    green while the runtime came up in the OLD directory, because they asserted
    ``_cwd`` rather than what the next engage was HANDED."""
    from local_operator.session.runtime import launch

    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))

    spawns: list[str] = []

    async def record_engage(session_id, cwd, work, **kwargs):
        spawns.append(str(cwd))

    async with pool.session(sid) as bridge:
        assert bridge.remote is not None and bridge.remote.is_cold
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        result = response.json()["result"]
        assert result["outcome"] == "cold"
        assert result["will_wait"] is False
        assert bridge.remote.cwd == str(after)

        # The spawn the successor would make, driven for real: `engage_runtime`
        # is where the directory stops being a field and becomes a process.
        monkeypatch.setattr(launch, "engage_runtime", record_engage)
        try:
            await asyncio.wait_for(bridge.remote._ensure_bound(), timeout=10)
        except Exception:  # noqa: BLE001 — the engage's own outcome is not under test
            pass

    assert spawns == [str(after)], "the next engage was handed the wrong directory"


@pytest.mark.asyncio
async def test_a_move_rewrites_the_desktop_marker(move_api) -> None:
    """The durability claim of §2.4: the marker is what ``locate()`` reads after
    a server restart or a bridge eviction, so a move that leaves it naming the
    old directory is a session that silently resumes in the old tree."""
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    marker = _marker_path(root, sid)
    assert json.loads(marker.read_text()) == {"version": 1, "cwd": str(before)}

    response = await client.post(
        f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
    )

    assert response.status_code == 200, response.text
    assert json.loads(marker.read_text()) == {"version": 1, "cwd": str(after)}
    assert (marker.stat().st_mode & 0o777) == 0o600


@pytest.mark.asyncio
async def test_a_move_preserves_computer_shape_and_ordinary_marker_bytes(move_api) -> None:
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions

    computer_id = await pool.create(str(before))
    computer_marker = _marker_path(root, computer_id)
    module.write_desktop_marker(computer_marker.parent, before, shape="computer")
    response = await client.post(
        f"/v1/desktop/sessions/{computer_id}/working-directory",
        json=_move_body(str(after)),
    )
    assert response.status_code == 200, response.text
    assert json.loads(computer_marker.read_text()) == {
        "version": 1,
        "cwd": str(after),
        "shape": "computer",
    }

    ordinary_id = await pool.create(str(before))
    ordinary_marker = _marker_path(root, ordinary_id)
    response = await client.post(
        f"/v1/desktop/sessions/{ordinary_id}/working-directory",
        json=_move_body(str(after)),
    )
    assert response.status_code == 200, response.text
    assert ordinary_marker.read_bytes() == json.dumps({"version": 1, "cwd": str(after)}).encode()


@pytest.mark.asyncio
async def test_an_evicted_bridge_respawns_in_the_moved_directory(move_api, monkeypatch) -> None:
    """Both stale copies at once, which is why the route writes both.

    The BRIDGE field is the half the marker cannot cover: a re-``acquire()`` of a
    bridge still in the pool passes ``cwd=self.cwd`` to ``cold(cwd=…)``, and a
    field that was only ever set in ``__init__`` would spawn the successor in the
    directory the session LEFT. The marker is the half the bridge field cannot
    cover: an EVICTED bridge is rebuilt from ``locate()``, which reads the file.
    """
    monkeypatch.setattr(module, "BRIDGE_COUNT", 1)
    client, app, root = move_api
    before, after, other = root / "before", root / "after", root / "other"
    before.mkdir()
    after.mkdir()
    other.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))

    async with pool.session(sid):
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        assert response.status_code == 200, response.text

    # Released but retained: the bridge's own field, read back before anything
    # can rebuild it from disk.
    assert pool.bridges[sid].cwd == str(after), "the bridge field still names the old tree"

    other_sid = await pool.create(str(other))
    async with pool.session(other_sid):
        assert sid not in pool.bridges, "no eviction happened; this test proves nothing"

    async with pool.session(sid) as bridge:
        assert bridge.cwd == str(after), "the rebuilt bridge read the old directory"
        assert bridge.remote is not None and bridge.remote.cwd == str(
            after
        ), "the successor would be engaged in the old directory"


@pytest.mark.asyncio
async def test_moving_to_the_directory_youre_already_in_is_a_no_op(move_api) -> None:
    """The receipt the TUI prints ("already in ~/x"), and the property that makes
    a RETRY safe: a move that had already landed must not retire a second time,
    which is what lets the route declare ``retry_safe=True``."""
    client, app, root = move_api
    before = root / "before"
    before.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    marker = _marker_path(root, sid)
    untouched = marker.read_bytes()

    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        double = MoveClient()
        _bind_move_client(bridge, double)
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(before))
        )
        result = response.json()["result"]

        assert response.status_code == 200, response.text
        assert result["outcome"] == "unchanged"
        assert result["cwd"] == str(before)
        assert double.ops == [], "a no-op retired the runtime"
        assert bridge.remote.cwd == str(before)
    assert marker.read_bytes() == untouched, "a no-op rewrote the durable marker"


@pytest.mark.asyncio
@pytest.mark.parametrize("typed", ["../sibling", "~/project"])
async def test_a_relative_or_tilde_path_resolves_against_the_SESSIONS_directory(
    move_api, typed
) -> None:
    """`resolve_working_directory` is the WRONG resolver here and the difference is
    the whole test: it resolves against this process's cwd, so ``/move ../sibling``
    would mean the sibling of the SERVER's directory. ``expand_path`` resolves
    against the session's, which is what the band shows and what the TUI does.
    ``~`` is the same rule's other half, and its ``label`` proves the backend
    renders it home-aware rather than echoing the typed text.
    """
    client, app, root = move_api
    start, sibling, project = root / "x" / "y", root / "x" / "sibling", root / "project"
    start.mkdir(parents=True)
    sibling.mkdir(parents=True)
    project.mkdir()
    expected = sibling if typed == "../sibling" else project
    pool = app.state.desktop_sessions
    sid = await pool.create(str(start))

    response = await client.post(
        f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(typed)
    )

    result = response.json()["result"]
    assert response.status_code == 200, response.text
    assert result["cwd"] == str(expected)
    assert result["label"] == str(expected).replace(str(root), "~", 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "sentence"),
    [
        ("absent", "no such directory: "),
        ("file", "not a directory: "),
        ("unreadable", "cannot enter "),
    ],
)
async def test_a_rejected_target_is_refused_with_409_and_moves_nothing(
    move_api, case, sentence
) -> None:
    """The three rejections told apart, because they call for three different next
    moves — and the state assertion afterwards is the point: a refusal must leave
    all three copies (the viewer's ``_cwd``, the bridge field, the marker) agreeing
    on the OLD directory. A 409 that had already rewritten the marker would make
    the NEXT server start resume in a directory the user was refused."""
    client, app, root = move_api
    before = root / "before"
    before.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    marker = _marker_path(root, sid)
    untouched = marker.read_bytes()

    if case == "absent":
        target = root / "nowhere"
    elif case == "file":
        target = root / "a-file"
        target.write_text("not a directory")
    else:
        target = root / "locked"
        target.mkdir()
        target.chmod(0o000)

    try:
        async with pool.session(sid) as bridge:
            assert bridge.remote is not None
            response = await client.post(
                f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(target))
            )

            assert response.status_code == 409, response.text
            assert sentence in response.json()["detail"], response.json()
            assert bridge.remote.cwd == str(before)
            assert bridge.cwd == str(before)
    finally:
        if case == "unreadable":
            target.chmod(0o700)
    assert marker.read_bytes() == untouched, "a refused move rewrote the durable marker"


@pytest.mark.asyncio
async def test_a_busy_session_is_refused_409_not_503(move_api) -> None:
    """The load-bearing mapping of this route.

    ``errors()`` answers a bare ``RuntimeError`` with 503 and "Session owner is
    unavailable. Reconnect and reconcile before retrying." A mid-turn session is
    not an unreachable backend — it is a HEALTHY session declining — and telling
    the user to reconnect would be advice about a problem they do not have.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))

    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        double = MoveClient()
        _bind_move_client(bridge, double, idle=False)
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )

        assert response.status_code == 409, response.text
        assert response.json()["detail"] == (
            "this session is working right now — /move again when the turn finishes"
        )
        assert double.ops == []
        assert bridge.remote.cwd == str(before)


@pytest.mark.asyncio
async def test_a_runtime_that_keeps_itself_rolls_the_marker_back(move_api) -> None:
    """Work can arrive between this viewer's idle read and the runtime's own
    re-check, so the runtime is the authority and its reason is the receipt.

    The marker is asserted BYTE-identically: the durable copy is what a later
    server start reads, and leaving it at the refused directory is a move the
    user was told did not happen, silently applied on the next restart.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    marker = _marker_path(root, sid)
    untouched = marker.read_bytes()

    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        double = MoveClient(answer="kept: a background job started")
        _bind_move_client(bridge, double)
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )

        assert response.status_code == 409, response.text
        assert response.json()["detail"] == "could not move: a background job started"
        assert bridge.cwd == str(before)
        assert bridge.remote.cwd == str(before)
    assert marker.read_bytes() == untouched, "the marker was left at the refused directory"


@pytest.mark.asyncio
async def test_a_version_skewed_runtime_gets_the_vetted_sentence(move_api) -> None:
    """A runtime too old to know ``retire_now``: refused in the sentence written
    for it rather than moved anyway and left in the old directory."""
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))

    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        _bind_move_client(bridge, LegacyMoveClient())
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )

        assert response.status_code == 409, response.text
        assert response.json()["detail"] == (
            "this session's runtime is too old to be moved; /reload first"
        )
        assert bridge.remote.cwd == str(before)


@pytest.mark.asyncio
async def test_a_move_during_owner_recovery_answers_503(move_api) -> None:
    """The one refusal the route deliberately LEAVES to the ladder.

    A recovering viewer is chasing a successor that will bind at whatever
    directory the owner's record names, so a "cold move" reported here would be
    undone the moment that bind lands. The reconnect banner is the right surface
    for "the owner is reconnecting", which is why this stays a 503 with the
    ladder's sentence rather than a 409 with the session's.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    marker = _marker_path(root, sid)
    untouched = marker.read_bytes()

    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        bridge.remote._recovering = True
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )

        assert response.status_code == 503, response.text
        detail = response.json()["detail"]
        assert detail["code"] == "runtime_unreachable"
        assert detail["text"] == (
            "Session owner is unavailable. Reconnect and reconcile before retrying."
        )
        assert bridge.remote.cwd == str(before)
    assert marker.read_bytes() == untouched, "a refusing viewer moved the durable copy"


@pytest.mark.asyncio
async def test_a_retried_move_with_the_same_request_id_replays_the_first_receipt(move_api) -> None:
    """A lost response must not cost a SECOND retire.

    ``retry_safe=True`` is only safe because the re-run is a no-op — so the
    assertion that matters is not "replayed: true" but that the runtime was asked
    to retire exactly once.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    request = _move_body(str(after))

    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        double = MoveClient()
        _bind_move_client(bridge, double)
        first = await client.post(f"/v1/desktop/sessions/{sid}/working-directory", json=request)
        second = await client.post(f"/v1/desktop/sessions/{sid}/working-directory", json=request)

        assert first.status_code == 200, first.text
        assert second.status_code == 200, second.text
        assert "replayed" in second.json()["result"], (first.json(), second.json(), double.ops)
        assert second.json()["result"]["cwd"] == first.json()["result"]["cwd"]
        assert double.ops == ["retire_now"], "the retry retired the runtime a second time"


@pytest.mark.asyncio
async def test_a_pending_move_is_indeterminate_and_a_new_id_moves(move_api) -> None:
    """A PENDING receipt row is INDETERMINATE, not retryable (review R1).

    This test used to assert the opposite — that a refused move left its row
    unresolved so the SAME request id could be retried once the reason for the
    refusal had gone. That is no longer true of a move, and the reason is the
    relative path: a retry resolves its target against the directory the first
    attempt may ALREADY have moved to, so ``cwd="child"`` retried after a
    partial success moves the session a second time (``child/child``), and an
    absolute retry can undo a later accepted move. The contract is at-most-once
    (``retry_safe=False``): a pending row answers the indeterminate refusal, and
    a client that still wants the move issues a NEW id.

    The row is still left unresolved, so nothing is lost — what changed is that
    the WIRE no longer offers to re-execute it.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    request = _move_body(str(after))

    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        double = MoveClient()
        _bind_move_client(bridge, double, idle=False)
        refused = await client.post(f"/v1/desktop/sessions/{sid}/working-directory", json=request)
        assert refused.status_code == 409, refused.text

        bridge.remote.runtime_idle = lambda: True  # type: ignore[method-assign]
        retried = await client.post(f"/v1/desktop/sessions/{sid}/working-directory", json=request)
        assert retried.status_code == 409, retried.text
        assert "indeterminate" in retried.json()["detail"]
        assert double.ops == [], "a pending receipt must not re-execute the move"

        fresh = _move_body(str(after))
        moved = await client.post(f"/v1/desktop/sessions/{sid}/working-directory", json=fresh)
        assert moved.status_code == 200, moved.text
        assert moved.json()["result"]["cwd"] == str(after)
        # The new id is a fresh RUN, not a replay: the pending row it shares the
        # store with was never given an outcome to replay.
        assert moved.json()["result"]["replayed"] is False
        assert double.ops == ["retire_now"]


@pytest.mark.asyncio
async def test_a_retiring_frame_reengages_the_successor_on_the_desktop_bridge(tmp_path) -> None:
    """The §2.5 gap, and the test that would have caught it.

    ``retiring`` means "a successor is owed; engage one" for a build refresh and
    for a move alike. The TUI answers it with a refresh callback; the bridge
    installed NONE, so a retired runtime left the desktop viewer cold and the
    chip on the OLD directory until the user's next send happened to engage —
    which is the difference between the chip settling in a second and settling
    whenever the user next types.

    Driven through the real frame path (``_on_disconnected(RETIRING_REASON)``,
    which is what the client's pump delivers when the runtime announces
    ``retiring``), and the engage is the ordinary BACKGROUND one: a successor
    nobody asked for must not claim a foreground envelope.
    """
    from local_operator.mobile.attach_client import RETIRING_REASON

    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        remote = bridge.remote
        assert remote is not None
        engages: list[bool] = []

        async def record_engage(*, foreground: bool = True) -> None:
            engages.append(foreground)

        remote._ensure_bound = record_engage  # type: ignore[method-assign]
        remote._on_disconnected(RETIRING_REASON)

        task = bridge.warm_task
        assert task is not None, "the retiring frame left the viewer cold with no engage"
        await asyncio.wait_for(task, timeout=10)
        assert remote.is_cold, "the retire frame must leave the viewer cold for its successor"
    assert engages == [False], "the successor engage must be the background envelope"
    await pool.close()


@pytest.mark.asyncio
async def test_the_move_route_is_advertised_by_session_move_only(move_api) -> None:
    """Its OWN key, and nothing else moves.

    A renderer that does not see ``session_move`` keeps its read-only
    working-directory chip — the EXISTING surface, working unchanged — which is
    the rule every other key in this map states. Bumping ``commands`` would hide
    the palette (which renders fine without this route) to guard a chip, and
    ``session_catalogue`` versions warming, not moving.
    """
    client, _app, _root = move_api
    response = await client.get("/v1/capabilities")
    features = response.json()["result"]["features"]

    assert response.status_code == 200, response.text
    # 2, not 1: the move now refuses while another actual attach is registered
    # (review R3), so a renderer must not promise the old unconditional
    # behaviour. And the replacement frame is its own key, because a renderer
    # that cannot consume it must keep its move controls disabled even here.
    assert features["session_move"] == 2
    assert features["frontend_replace"] == 1
    # 2 since the messages endpoint's slash policy was narrowed to accept a
    # message that merely BEGINS with a command word (a whole-draft command is
    # still refused). Unrelated to move, which is the point of the assertion: no
    # other key in this map is bumped to advertise a route.
    assert features["commands"] == 2
    assert features["session_catalogue"] == 3


@pytest.mark.asyncio
async def test_the_command_endpoint_still_presents_move_rather_than_running_it(move_api) -> None:
    """``/move`` is a PRESENTATION request, on both forms, and it stays one.

    Adding ``move`` to ``OWNER_COMMANDS`` would route it to the runtime's slash
    dispatcher, which has no ``move`` branch and answers a user with a 200 notice
    about "this machine's configuration" — a false statement about the command
    and a dead end that looks like success. So the backend must keep answering
    the native action and must NOT execute anything: the renderer owns both the
    picker and the typed-path call.
    """
    from local_operator.server.utils.desktop_commands import OWNER_COMMANDS

    client, app, root = move_api
    before = root / "before"
    before.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))

    assert "move" not in OWNER_COMMANDS

    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        double = MoveClient()
        _bind_move_client(bridge, double)
        bare = await client.post(
            f"/v1/desktop/sessions/{sid}/commands",
            json={"request_id": str(uuid.uuid4()), "command": "move"},
        )
        typed = await client.post(
            f"/v1/desktop/sessions/{sid}/commands",
            json={
                "request_id": str(uuid.uuid4()),
                "command": "move",
                "args": str(root / "after"),
            },
        )

        for response in (bare, typed):
            assert response.status_code == 200, response.text
            action = response.json()["result"]["result"]
            assert action["kind"] == "native_action"
            assert action["destination"] == "session.move"
        assert double.ops == [], "the command endpoint executed the move"
        assert bridge.remote.cwd == str(before)


@pytest.mark.asyncio
async def test_the_catalogue_keeps_its_own_mtime_for_a_session_with_a_transcript(move_api) -> None:
    """A move rewrites ``desktop.json``, and rewriting it must not reorder a real
    session in the sidebar: the marker's mtime is a DRAFT fallback for a directory
    with no transcript, so a session that has one keeps the mtime it already had.
    """
    from local_operator.session.catalog import load_catalog

    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))

    transcript = root / "sessions" / sid / TRANSCRIPT_FILENAME
    transcript.write_text(
        json.dumps({"type": ENTRY_MESSAGE, "role": "user", "content": "hello"}) + "\n"
    )
    old = time.time() - 3600
    os.utime(transcript, (old, old))

    response = await client.post(
        f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
    )
    assert response.status_code == 200, response.text

    rows = {entry.row.id: entry.row for entry in load_catalog(app.state.config_manager.config_dir)}
    assert sid in rows, "the session fell out of the catalogue"
    assert rows[sid].mtime == pytest.approx(
        old, abs=1.0
    ), "the move's marker rewrite reordered a real session"


@pytest.mark.asyncio
async def test_a_move_keeps_the_drafts_stored_model(move_api) -> None:
    """A move changes ``cwd`` and NOTHING else.

    The marker is also where a draft's chosen model is stored (upstream's
    ``DRAFT_MODEL_KEY``), and a move rewrites the whole document. A writer that
    reproduced the file from its own arguments would silently discard the choice
    the new-conversation pane made — the first turn would then be born on a
    different model than the strip showed.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(
        str(before),
        model={"provider": "anthropic", "model_id": "claude-opus-5", "reasoning_effort": "high"},
    )
    marker = _marker_path(root, sid)
    assert json.loads(marker.read_text())["model"]["model_id"] == "claude-opus-5"

    response = await client.post(
        f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
    )

    assert response.status_code == 200, response.text
    stored = json.loads(marker.read_text())
    assert stored["cwd"] == str(after)
    assert stored["model"] == {
        "provider": "anthropic",
        "model_id": "claude-opus-5",
        "reasoning_effort": "high",
    }, "the move discarded the draft's chosen model"


@pytest.mark.asyncio
async def test_a_move_keeps_the_configuration_run_purpose(move_api) -> None:
    """The marker has TWO writers, and the second must not erase what only the first knows.

    ``purpose`` is what tells a runtime child that a session is a configuration
    run — it keys the run's tool declaration AND its preamble. A move that dropped
    it would leave a session that is still HIDDEN from every listing (its
    ``origin.json`` is untouched) and no longer BOUNDED: the next boot would build
    the full builtin inventory, shell and file tools included, with nothing
    anywhere saying so. That is the failure mode this pins — not a lost field, a
    lost boundary on the one session nobody can see.
    """
    from local_operator.session.retention import AGENTS_CONFIG_PURPOSE

    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    sid = await app.state.desktop_sessions.create(str(before), purpose=AGENTS_CONFIG_PURPOSE)
    marker = _marker_path(root, sid)
    assert json.loads(marker.read_text())["purpose"] == AGENTS_CONFIG_PURPOSE

    response = await client.post(
        f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
    )

    assert response.status_code == 200, response.text
    stored = json.loads(marker.read_text())
    assert stored["cwd"] == str(after)
    assert stored["purpose"] == AGENTS_CONFIG_PURPOSE, (
        "the move dropped the purpose, which would boot the run unbounded while it "
        "stayed hidden from every listing"
    )


@pytest.mark.asyncio
async def test_a_latched_daemon_gets_no_successor_from_the_retire_frame(tmp_path) -> None:
    """The retire frame must not spawn into a daemon that is being REPLACED.

    A build update latches the daemon (``server/retire.py``): it has told its
    clients to leave and its successor is on the way, so a runtime started here
    would be one whose viewer follows it onto a dead address — the refusal
    ``warm`` states, and the reason it asks ``assert_admitting`` before anything
    else. The retire-frame caller is not a route and has no named 503 to
    compose, so it declines silently: the app reconnects to whatever replaces
    the daemon.

    A MOVE is the other case, and the one this callback exists for — the daemon
    is healthy, only the session's runtime went, and the successor is owed by
    this frame alone. Both directions are pinned, so neither can be "fixed" into
    the other.
    """
    from local_operator.mobile.attach_client import RETIRING_REASON
    from local_operator.session.attached import AttachedSession

    bridge = module.DesktopSessionBridge(tmp_path, "s1", str(tmp_path), retiring=lambda: True)
    remote = await AttachedSession.cold(
        "s1", config_dir=tmp_path, cwd=str(tmp_path), takeover_factory=module._no_takeover
    )
    bridge.remote = remote
    remote.set_refresh_callback(bridge._on_runtime_retired)

    remote._on_disconnected(RETIRING_REASON)

    assert bridge.warm_task is None, "a latched daemon's retire frame started a runtime"
    assert remote.is_cold


@pytest.mark.asyncio
async def test_the_retire_frame_publishes_the_honest_projection_before_any_engage(tmp_path) -> None:
    """THE HONESTY UPDATE IS NOT THE ENGAGE'S TO DECLINE (2026-10-10 incident).

    Session 62480a153ced served ``frontend.streaming: true`` for 6+ minutes
    during the daemon-wide update rollover: the retire raced its turn-end
    delta, the successor-snapshot repair was declined by the daemon latch, and
    this callback published nothing that could restate the claim — so mounted
    viewers kept steering (mode="steer" on the 10:05:24 and 10:07:59 presses)
    and painted the stuck "thinking" indicator off a bit nothing could clear.
    The replacement is now published FIRST — before the engage attempt — and
    the latch's decline only ever declines the SUCCESSOR.
    """
    from local_operator.mobile.attach_client import RETIRING_REASON
    from local_operator.session.attached import AttachedSession

    bridge = module.DesktopSessionBridge(tmp_path, "s1", str(tmp_path), retiring=lambda: True)
    remote = await AttachedSession.cold(
        "s1", config_dir=tmp_path, cwd=str(tmp_path), takeover_factory=module._no_takeover
    )
    bridge.remote = remote
    remote.set_refresh_callback(bridge._on_runtime_retired)
    # The incident's exact shape: the claim raced the retirement into the
    # facade and its canonical mirror. ``_drop_liveness_claim`` corrects both,
    # and this frame is what must carry that correction to mounted viewers.
    remote._streaming = True
    store = remote._frontend_store
    assert store is not None, "cold() installs the synthesised canonical state"
    store.replace(store.state.model_copy(update={"streaming": True}))

    remote._on_disconnected(RETIRING_REASON)

    frames = [frame for frame, _size in bridge.replay if frame["type"] == "frontend.replace"]
    assert frames, "the retire published nothing; the served claim would stand"
    payload = frames[-1]["payload"]
    assert (
        payload["frontend"]["snapshot"]["streaming"] is False
    ), "the replacement must carry the dropped claim, not restate it"
    assert payload["cold"] is True, "a retired facade reports itself as cold"
    assert bridge.warm_task is None, "a latched daemon's retire frame started a runtime"
    assert remote.is_streaming is False


@pytest.mark.asyncio
async def test_concurrent_move_waits_for_refusal_rollback(move_api) -> None:
    client, app, root = move_api
    before, refused, accepted = (root / name for name in ("before", "refused", "accepted"))
    for directory in (before, refused, accepted):
        directory.mkdir()
    sid = await app.state.desktop_sessions.create(str(before))
    entered, release, queued = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class ObservedLock(asyncio.Lock):
        async def acquire(self) -> Literal[True]:
            if self.locked():
                queued.set()
            return await super().acquire()

    class RefuseFirst(MoveClient):
        async def retire_now(self, *, exclusive: bool = False) -> str:
            self.ops.append("retire_now")
            self.exclusive_calls.append(exclusive)
            if len(self.ops) == 1:
                entered.set()
                await release.wait()
                return "kept: busy"
            return "retiring"

    async with app.state.desktop_sessions.session(sid) as bridge:
        bridge.move_lock = ObservedLock()
        _bind_move_client(bridge, RefuseFirst())
        # Both requests may acquire the bridge before either starts retiring.
        # Enter the shared transaction directly to pin that admitted ordering.
        first = asyncio.create_task(module.move_session(bridge, str(refused)))
        await asyncio.wait_for(entered.wait(), 5)
        second = asyncio.create_task(module.move_session(bridge, str(accepted)))
        try:
            await asyncio.wait_for(queued.wait(), 5)
            # The second request has reached the transaction lock, but cannot
            # write its marker until the first request has restored its own.
            assert json.loads(_marker_path(root, sid).read_text())["cwd"] == str(refused)
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="could not move: busy"):
            await first
        second_response = await second
        assert second_response.cwd == str(accepted)
        assert bridge.remote is not None
        assert bridge.cwd == bridge.remote.cwd == str(accepted)
        assert json.loads(_marker_path(root, sid).read_text())["cwd"] == str(accepted)
        assert await _published_cwd(client, sid) == str(accepted)


async def _published_cwd(client: Any, session_id: str) -> str:
    """The ``cwd`` a renderer reads out of the session's published state."""
    payload = (await client.get(f"/v1/desktop/sessions/{session_id}")).json()["result"]["payload"]
    return payload["frontend"]["snapshot"]["cwd"]


@pytest.mark.asyncio
async def test_a_move_is_published_in_the_state_the_chip_reads(move_api) -> None:
    """The STREAM is what the chip shows, so the published state must move too.

    Asserting the marker and the receipt alone is what let the stale-stream
    defect through: both named the new directory while the published
    ``frontend.cwd`` still named the old one, and the renderer's own rule is
    that the stream is authoritative — so it kept showing a directory the
    session had left.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    # Keep the viewer acquired, as an open desktop event stream does. Releasing
    # it between requests rebuilds a cold snapshot from the already-correct
    # marker and would conceal the stale in-memory publication this tests.
    async with pool.session(sid):
        assert await _published_cwd(client, sid) == str(before)
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        assert response.status_code == 200, response.text
        assert response.json()["result"]["cwd"] == str(after)
        assert await _published_cwd(client, sid) == str(
            after
        ), "the receipt moved but the stream the chip reads did not"


@pytest.mark.asyncio
async def test_the_move_publishes_an_explicit_replacement_frame(move_api) -> None:
    """DESKTOP-ONLY ``frontend.replace``, ordered by the BRIDGE's own cursor.

    Not an ordinary ``frontend.update``, and that distinction is the whole fix
    (review R4). A local move installs an accepted directory on the facade
    WITHOUT the owner's epoch or sequence moving, so a delta would carry the
    owner's UNCHANGED tuple and the shipped renderer drops a same-sequence
    update as stale — measured against the real reducer, which leaves a cold
    viewer painting the old directory forever. The bridge's own outer cursor is
    what advances here, so the frame is ordered against everything else on this
    stream, and the payload keeps the true owner clock.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    async with pool.session(sid) as bridge:
        # A subscriber that NEGOTIATED the frame, i.e. the renderer build this
        # ships with; without one the move would (correctly) refuse instead.
        bridge.subscribe(frontend_replace=True)
        assert await _published_cwd(client, sid) == str(before)
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        assert response.status_code == 200, response.text

        frames = [frame for frame, _size in bridge.replay if frame["type"] == "frontend.replace"]
        assert frames, "a local move must publish a replacement, not leave the paint stale"
        frame = frames[-1]
        assert frame["session_id"] == sid
        assert frame["epoch"] == bridge.epoch, "the frame is ordered by the BRIDGE's cursor"
        assert frame["seq"] > 0
        payload = frame["payload"]
        sync = payload["frontend"]
        assert sync["snapshot"]["cwd"] == str(after)
        # THE COMPANION REDUCER'S IDENTITY CHECK, on both halves of the wire:
        # ``acceptFrontendReplace`` rejects a frame whose ``payload.frontend``
        # names another session, because a replacement is a FULL projection.
        assert sync["snapshot"]["session_id"] == sid
        # NO FALSE OWNER DELTA BESIDE IT: the local installation of the accepted
        # directory must not reach desktop subscribers as an ordinary
        # ``frontend.update``, which is the same-sequence delta the real
        # renderer drops. The frame above is the only paint path here.
        deltas = [f for f, _size in bridge.replay if f["type"] == "frontend.update"]
        assert all(
            "cwd" not in (delta["payload"].get("changes") or {}) for delta in deltas
        ), "the move emitted a false owner delta beside the replacement"
        # THE OWNER'S CLOCK IS UNTOUCHED: this replaces the paint projection, it
        # does not advance the runtime's revision, so the next real owner delta
        # at N+1 still applies.
        assert sync["epoch"] == sync["snapshot"]["epoch"]
        assert sync["sequence"] == sync["snapshot"]["sequence"]
        assert payload["cold"] is True, "a cold facade reports itself as cold"
        # REPLAYABLE: a viewer that reconnects gets it rather than a torn paint.
        assert frame in [f for f, _size in bridge.replay]


@pytest.mark.asyncio
async def test_a_move_refuses_while_an_older_desktop_viewer_is_mounted(move_api) -> None:
    """Never a successful move with a viewer that cannot repaint.

    The replacement frame is the only thing that carries the accepted directory
    to an already-mounted cold viewer, so performing the move under one would
    leave it silently stale while the receipt claimed success. Refused BEFORE
    anything is mutated, and the sentence names the action.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    async with pool.session(sid) as bridge:
        bridge.subscribe()  # legacy: no frontend_replace negotiated
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        assert response.status_code == 409, response.text
        assert "Update the desktop app" in response.json()["detail"]
        assert json.loads(_marker_path(root, sid).read_text())["cwd"] == str(before)
        assert bridge.cwd == str(before)


@pytest.mark.asyncio
async def test_a_move_asks_the_owner_for_the_exclusive_fence(move_api) -> None:
    """The desktop's endorsement of the owner-side exclusivity check (R3).

    Asking without the fence would retire a runtime that another facade is
    attached to, and that facade would engage the successor from its own stale
    cwd — the contradictory-successor race the fence exists to prevent.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    async with pool.session(sid) as bridge:
        double = MoveClient()
        _bind_move_client(bridge, double)
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        assert response.status_code == 200, response.text
        assert double.exclusive_calls == [True]


@pytest.mark.asyncio
async def test_a_lost_owner_answer_is_503_and_keeps_the_target_marker(move_api) -> None:
    """An UNKNOWN owner outcome is not a refusal: reconcile, never roll back.

    The retire request reached the owner and no definitive answer came back, so
    it may already have accepted the new directory. Publishing 409 and restoring
    the old marker would overwrite a committed move with a stale one (contract
    §A); 503 is the ladder's own "reconcile before retrying" answer.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    async with pool.session(sid) as bridge:
        double = MoveClient()

        async def explode(*, exclusive: bool = False) -> str:
            double.exclusive_calls.append(exclusive)
            raise ConnectionError("owner connection lost: socket closed")

        double.retire_now = explode  # type: ignore[method-assign]
        _bind_move_client(bridge, double)
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        assert response.status_code == 503, response.text
        assert "reconcile" in _error_message(response)
        # The condition is NAMED so a renderer can key on it (review round 2,
        # N3), and the transport detail is NOT in the body: it names sockets and
        # control ports.
        assert _error_code(response) == "move_outcome_unknown"
        assert "socket closed" not in response.text
        assert json.loads(_marker_path(root, sid).read_text())["cwd"] == str(after)


@pytest.mark.asyncio
async def test_an_unconfirmed_move_is_settled_under_the_lock_before_the_next(
    move_api,
) -> None:
    """Contract §A's reconciliation, as an observation with both outcomes.

    After an UNKNOWN owner outcome the bridge's own field is optimistic, so the
    next operation settles the durable copy against it BEFORE resolving anything
    against that field — under the same move lock the transaction holds.
    Agreement lets the move proceed (the durable target is what a successor is
    spawned from); a genuine disagreement is reported for the caller to
    reconcile rather than resolved by preferring one copy, which is how a
    committed move used to be overwritten with a stale one.
    """
    client, app, root = move_api
    before, after, third = root / "before", root / "after", root / "third"
    for directory in (before, after, third):
        directory.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    async with pool.session(sid) as bridge:
        double = MoveClient()
        _bind_move_client(bridge, double)

        async def lost(*, exclusive: bool = False) -> str:
            double.exclusive_calls.append(exclusive)
            raise ConnectionError("owner connection lost")

        double.retire_now = lost  # type: ignore[method-assign]
        unavailable = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        assert unavailable.status_code == 503, unavailable.text
        assert bridge.cwd_unconfirmed is True

        async def answers(*, exclusive: bool = False) -> str:
            double.exclusive_calls.append(exclusive)
            double.ops.append("retire_now")
            return "retiring"

        double.retire_now = answers  # type: ignore[method-assign]
        settled = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(third))
        )
        assert settled.status_code == 200, settled.text
        assert settled.json()["result"]["cwd"] == str(third)
        assert bridge.cwd_unconfirmed is False, "a definite move settles the doubt"

        # A durable copy that no longer matches this bridge's belief — what an
        # eviction, a restart or a foreign writer leaves behind.
        marker = _marker_path(root, sid)
        marker.write_text(json.dumps({"version": 1, "cwd": str(before)}))
        bridge.cwd_unconfirmed = True
        retired_before = list(double.ops)
        refused = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        assert refused.status_code == 503, refused.text
        assert "could not be confirmed" in _error_message(refused)
        assert _error_code(refused) == "move_outcome_unknown"
        assert double.ops == retired_before, "a move resolved against an unconfirmed field"
        assert bridge.cwd == str(third)
        assert json.loads(marker.read_text())["cwd"] == str(before), "the refusal mutated state"


def _failing_rollback(monkeypatch: Any) -> None:
    """Make the marker ROLLBACK fail, leaving the durable copy at the target.

    The one injection the reviewer's N1 probe uses: the rollback writer raises, so
    a definite refusal leaves ``desktop.json`` naming a directory the move was
    refused for while the facade has already returned to the owner's directory.
    """

    def explode(marker: Path, data: bytes) -> None:
        raise OSError("read-only volume")

    monkeypatch.setattr(module, "write_desktop_marker_bytes", explode)


async def _bind_refusing_client(bridge: Any) -> "MoveClient":
    """A bound owner that DEFINITELY refuses the retire (the ``kept:`` answer)."""
    double = MoveClient(answer="kept: this session is working right now")
    _bind_move_client(bridge, double)
    return double


@pytest.mark.asyncio
async def test_a_refusal_with_a_failed_rollback_does_not_settle_as_accepted(
    move_api, monkeypatch
) -> None:
    """The reviewer's N1 reproduction: two self-written copies prove nothing.

    A definite refusal restores the marker; when that rollback cannot run, the
    marker is left naming the directory the move was REFUSED for while the facade
    goes back to the one the owner kept. The settlement used to compare the
    marker with the bridge field — both written by the failed operation from the
    same resolved value — so it always read "settled", and a later move then
    resolved its target against a directory no party is in. A restart or a bridge
    eviction reads the marker, so that copy is exactly what must not be trusted
    on its own.
    """
    client, app, root = move_api
    before, after, third = root / "before", root / "after", root / "third"
    for directory in (before, after, third):
        directory.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    async with pool.session(sid) as bridge:
        double = await _bind_refusing_client(bridge)
        _failing_rollback(monkeypatch)
        marker = _marker_path(root, sid)

        refused = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        assert refused.status_code == 503, refused.text
        assert "could not be confirmed" in _error_message(refused)
        assert _error_code(refused) == "move_outcome_unknown"
        # The three copies disagree, and that is the point: the durable one is
        # the odd one out, which is why it may not settle anything.
        assert json.loads(marker.read_text())["cwd"] == str(after)
        assert bridge.cwd == str(after)
        assert bridge.remote.cwd == str(before), "the facade kept the owner's directory"
        assert bridge.cwd_unconfirmed is True

        retires = list(double.ops)
        follow_up = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(third))
        )
        assert follow_up.status_code == 503, follow_up.text
        assert "could not be confirmed" in _error_message(follow_up)
        assert double.ops == retires, "a move proceeded on an optimistic copy"
        assert bridge.cwd == str(after), "the refusal mutated the bridge field"
        assert json.loads(marker.read_text())["cwd"] == str(after)


@pytest.mark.asyncio
async def test_an_unconfirmed_move_is_repaired_from_the_live_owners_record(
    move_api, monkeypatch
) -> None:
    """The owner's own record settles it, and the stale durable copy is repaired.

    Same failed rollback, but with a LIVE owner whose published record names the
    directory the facade rolled back to. Both parties then agree against the
    marker, and a move is honoured only by retiring the owner — so an owner that
    is still live, saying it works in ``before``, never accepted the move to
    ``after`` and the durable copy is PROVABLY stale. It is repaired rather than
    left for the next restart to spawn a successor into.

    Observable directly: the follow-up is a NO-OP ("you are already here", which
    only holds if the base is the owner's directory) and the repaired marker is
    what the receipt leaves behind.
    """
    from local_operator.session.runtime.registry import publish
    from local_operator.session.runtime.types import SessionRecord

    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    module.write_desktop_marker(_marker_path(root, sid).parent, before, shape="computer")
    async with pool.session(sid) as bridge:
        await _bind_refusing_client(bridge)
        # The owner's OWN account of itself. ``os.getpid()`` is alive and the
        # heartbeat is fresh, so discovery classifies this record ``live``.
        publish(
            SessionRecord(
                pid=os.getpid(),
                kind="tui",
                session_id=sid,
                conversation_name="synthetic owner record",
                cwd=str(before),
                model_label="test/model",
                control_port=0,
                control_key="synthetic",
            ),
            root,
        )
        _failing_rollback(monkeypatch)
        marker = _marker_path(root, sid)

        refused = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        assert refused.status_code == 503, refused.text
        assert bridge.cwd_unconfirmed is True

        # The reconciled follow-up: the owner's directory is where the session
        # is, so this is a no-op rather than a move out of a refused target.
        settled = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(before))
        )
        assert settled.status_code == 200, settled.text
        assert settled.json()["result"]["outcome"] == "unchanged"
        assert bridge.cwd == str(before)
        assert bridge.cwd_unconfirmed is False
        assert json.loads(marker.read_text())["cwd"] == str(
            before
        ), "the durable copy was left stale"
        assert json.loads(marker.read_text())["shape"] == "computer"


@pytest.mark.asyncio
async def test_the_doubt_survives_an_eviction_and_refuses_a_relative_move(
    move_api, monkeypatch
) -> None:
    """Review round 3, MAJOR-1: the doubt must be DURABLE, not per-bridge memory.

    ``cwd_unconfirmed`` used to be set only on the bridge that watched the
    unknown outcome fail, so an eviction at ``BRIDGE_COUNT`` (or a plain server
    restart) rebuilt the bridge from the marker — the copy the failed operation
    itself wrote — and the next move resolved its target against that base and
    rewrote the marker from it. The reviewer's probe reproduced the harm end to
    end:

        REBUILT: rebuilt_cwd='…/after' unconfirmed=False
        FOLLOW-UP AFTER EVICTION: 200 {"result": {"cwd": "…/after/child"}}
        MARKER AFTER: …/after/child

    The durable evidence is the disagreement between the marker and the LIVE
    owner's own record, so the rebuilt bridge must arrive already doubting and a
    later move must reconcile instead of re-executing.
    """
    from local_operator.session.runtime.registry import publish
    from local_operator.session.runtime.types import SessionRecord

    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    marker = _marker_path(root, sid)
    async with pool.session(sid) as bridge:
        await _bind_refusing_client(bridge)
        publish(
            SessionRecord(
                pid=os.getpid(),
                kind="tui",
                session_id=sid,
                conversation_name="synthetic owner record",
                cwd=str(before),
                model_label="test/model",
                control_port=0,
                control_key="synthetic",
            ),
            root,
        )
        _failing_rollback(monkeypatch)
        refused = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        assert refused.status_code == 503, refused.text
        assert bridge.cwd_unconfirmed is True
        assert json.loads(marker.read_text())["cwd"] == str(after), "failed rollback"

    # THE EVICTION, through the pool's own eviction statement, then a rebuild
    # through the real pool path — so it is the reconstruction that runs here
    # and not a value carried over from the bridge that saw the failure.
    pool.bridges.pop(sid)
    async with pool.session(sid) as rebuilt:
        assert rebuilt is not bridge
        assert rebuilt.cwd == str(after), "the marker is what the rebuild opens at"
        assert rebuilt.cwd_unconfirmed is True, "the doubt did not survive the rebuild"
        follow_up = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory",
            json=_move_body(str(after / "child")),
        )
        assert follow_up.status_code == 503, follow_up.text
        assert _error_code(follow_up) == "move_outcome_unknown"
        # The harm this test exists for: the unconfirmed base must not be
        # rewritten into the durable copy, and no relative target resolved.
        assert json.loads(marker.read_text())["cwd"] == str(after)
        assert not (after / "child").exists()


@pytest.mark.asyncio
async def test_a_rebuilt_bridge_stays_confirmed_without_a_disagreeing_owner(move_api) -> None:
    """The reconstruction is NARROW on purpose: it must not invent a doubt.

    A doubt refuses the next move, so a false positive is a real cost. A cold
    session (no owner record at all) and a live owner whose own record agrees
    with the marker both stay confirmed.
    """
    from local_operator.session.runtime.registry import publish
    from local_operator.session.runtime.types import SessionRecord

    client, app, root = move_api
    before = root / "before"
    before.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))

    # (1) no record: the session is cold and the marker is the only account.
    async with pool.session(sid) as bridge:
        assert bridge.cwd == str(before)
        assert bridge.cwd_unconfirmed is False

    # (2) a live owner that AGREES with the marker: the settled case.
    publish(
        SessionRecord(
            pid=os.getpid(),
            kind="tui",
            session_id=sid,
            conversation_name="synthetic owner record",
            cwd=str(before),
            model_label="test/model",
            control_port=0,
            control_key="synthetic",
        ),
        root,
    )
    pool.bridges.pop(sid)
    async with pool.session(sid) as rebuilt:
        assert rebuilt.cwd == str(before)
        assert rebuilt.cwd_unconfirmed is False, "an agreeing owner is not a doubt"

    # And a move from that state is an ordinary no-op, not a reconcile refusal.
    unchanged = await client.post(
        f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(before))
    )
    assert unchanged.status_code == 200, unchanged.text
    assert unchanged.json()["result"]["outcome"] == "unchanged"


@pytest.mark.asyncio
async def test_a_failed_repair_write_is_reported_as_indeterminate(move_api, monkeypatch) -> None:
    """Review round 3, MINOR-1: the repair write needs its own handler.

    That branch is entered precisely because the same file could not be written
    a moment ago, so a second failure used to escape as a raw ``OSError`` — a 500
    in a ladder whose neighbours are mapped 409/503 and whose route says it has
    no ``OSError`` clause. The state is unresolved either way, so the honest
    answer is the indeterminate class.
    """
    from local_operator.session.runtime.registry import publish
    from local_operator.session.runtime.types import SessionRecord

    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    marker = _marker_path(root, sid)
    async with pool.session(sid) as bridge:
        await _bind_refusing_client(bridge)
        publish(
            SessionRecord(
                pid=os.getpid(),
                kind="tui",
                session_id=sid,
                conversation_name="synthetic owner record",
                cwd=str(before),
                model_label="test/model",
                control_port=0,
                control_key="synthetic",
            ),
            root,
        )
        _failing_rollback(monkeypatch)
        refused = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        assert refused.status_code == 503, refused.text

        def explode(*args: Any, **kwargs: Any) -> None:
            raise OSError("read-only volume")

        monkeypatch.setattr(module, "write_desktop_marker", explode)
        follow_up = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(before))
        )
        assert follow_up.status_code == 503, follow_up.text
        assert _error_code(follow_up) == "move_outcome_unknown"
        # Unresolved, and honestly so: nothing was repaired and nothing moved.
        assert bridge.cwd_unconfirmed is True
        assert json.loads(marker.read_text())["cwd"] == str(after)


@pytest.mark.asyncio
async def test_a_failed_replacement_publication_is_not_reported_as_success(
    move_api, monkeypatch
) -> None:
    """Review round 2, N4: the repaint is part of the move's success.

    A move refuses while a mounted viewer cannot render the replacement, so it
    must not answer 200 after the publication raised — that would report the
    exact state the refusal exists to prevent. The move itself is durable by
    then, so the honest answer is the indeterminate class: the session moved, the
    window was not repainted, and the client reconciles.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    async with pool.session(sid) as bridge:
        bridge.subscribe(frontend_replace=True)
        double = MoveClient()
        _bind_move_client(bridge, double)

        def explode(self: Any) -> None:
            raise RuntimeError("bridge is defunct")

        monkeypatch.setattr(module.DesktopSessionBridge, "publish_frontend_replace", explode)
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        assert response.status_code == 503, response.text
        assert "could not be repainted" in _error_message(response)
        assert _error_code(response) == "move_outcome_unknown"
        # Honest about what DID happen: the directory change is durable and the
        # session really moved, which is why the refusal is "reconcile", not
        # "nothing happened".
        assert json.loads(_marker_path(root, sid).read_text())["cwd"] == str(after)
        assert bridge.cwd == str(after)


@pytest.mark.asyncio
async def test_the_marker_is_published_atomically_and_never_left_staged(move_api) -> None:
    """Atomic publication at 0600, with no staging file left behind (R2).

    The old writer truncated the authoritative file in place and chmodded it
    afterwards, so a failure between the two left it world-readable and a reader
    racing the write saw an empty document rather than either answer.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    async with pool.session(sid) as bridge:
        double = MoveClient()
        _bind_move_client(bridge, double)
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        assert response.status_code == 200, response.text
        marker = _marker_path(root, sid)
        assert json.loads(marker.read_text())["cwd"] == str(after)
        assert marker.stat().st_mode & 0o777 == 0o600
        assert [
            path.name for path in marker.parent.glob(f".{marker.name}.*")
        ] == [], "the staging file must be consumed by os.replace, never left behind"


@pytest.mark.asyncio
async def test_an_unreadable_marker_refuses_before_anything_is_mutated(move_api) -> None:
    """Only ``FileNotFoundError`` means "no marker" (review R2).

    The old ``except OSError`` read a permission failure, a directory in the
    marker's place, or an I/O error as ABSENCE — and absence is exactly the
    branch whose rollback DELETES the authoritative record. Every other read
    failure therefore refuses before the first mutation, carrying the real
    cause, so a marker this process cannot read is never silently discarded.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    async with pool.session(sid) as bridge:
        double = MoveClient()
        _bind_move_client(bridge, double)
        marker = _marker_path(root, sid)
        marker.unlink()
        # A DIRECTORY where the marker belongs: ``read_bytes`` raises
        # ``IsADirectoryError``, an OSError the old code reported as "absent".
        marker.mkdir()
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        assert response.status_code == 409, response.text
        assert (
            "cannot read the session's working-directory marker"
            in response.json()["detail"]["text"]
        )
        assert marker.is_dir(), "the unreadable marker must not be replaced or removed"
        assert double.ops == [], "a refusal before mutation must not retire the owner"
        assert bridge.cwd == str(before)


@pytest.mark.asyncio
async def test_a_failed_marker_write_refuses_and_leaves_the_live_marker_intact(
    move_api, monkeypatch
) -> None:
    """A refused publication is a refusal, not a partial write (review R2).

    The old writer truncated the authoritative file and chmodded it afterwards,
    so a failure between the two left it empty and world-readable and there was
    no restoration path for a write that happened before the rollback ``try``.
    The staging writer makes a partial mutation impossible: the failure lands
    on a file nothing reads, and the refusal carries the filesystem's own
    message instead of a bare 500.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    async with pool.session(sid) as bridge:
        double = MoveClient()
        _bind_move_client(bridge, double)
        marker = _marker_path(root, sid)
        original = marker.read_bytes()
        real_replace = os.replace

        def failing_replace(source, destination, *args, **kwargs):  # noqa: ANN001
            # Only the MARKER's publication fails. ``os.replace`` is the shared
            # stdlib function, so a blanket patch would break unrelated writes
            # (every other staged file in the process) rather than the one
            # boundary under test.
            if Path(destination).name == module.DESKTOP_MARKER_NAME:
                raise OSError("read-only volume")
            return real_replace(source, destination, *args, **kwargs)

        monkeypatch.setattr(module.os, "replace", failing_replace)
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        assert response.status_code == 409, response.text
        assert (
            "cannot write the session's working-directory marker"
            in response.json()["detail"]["text"]
        )
        monkeypatch.undo()
        assert marker.read_bytes() == original, "the live marker was partially written"
        assert [path.name for path in marker.parent.glob(f".{marker.name}.*")] == []
        assert double.ops == [], "nothing reached the owner, so nothing may be retired"
        assert bridge.cwd == str(before)


@pytest.mark.asyncio
async def test_a_lost_journal_write_never_re_executes_a_relative_move(
    move_api, monkeypatch
) -> None:
    """The reviewer's R1 reproduction, and the later-move case beside it.

    ``retry_safe=True`` let a PENDING row run the move again, and a relative
    target is resolved against the directory the first attempt had ALREADY
    moved to — so a retry of ``cwd="child"`` moved the session a second time
    (``child/child``) rather than replaying the first answer. The journal is
    at-most-once now: the pending row answers the indeterminate refusal, and
    the original id can never undo a move that was accepted after it.
    """
    client, app, root = move_api
    session_root = root / "relative"
    (session_root / "child").mkdir(parents=True)
    third = root / "third"
    third.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(session_root))
    async with pool.session(sid) as bridge:
        double = MoveClient()
        _bind_move_client(bridge, double)
        request_id = str(uuid.uuid4())
        relative = {"request_id": request_id, "cwd": "child"}

        real_finish = DesktopReceipts._finish
        finishes: list[str] = []

        def failing_finish(self, key, result):  # noqa: ANN001
            finishes.append(key)
            if len(finishes) == 1:
                # AFTER the operation completed: exactly the reviewer's
                # injection, and the shape of a real crash between the durable
                # side effects and the journal row.
                raise OSError("journal write failed")
            return real_finish(self, key, result)

        monkeypatch.setattr(DesktopReceipts, "_finish", failing_finish)
        with pytest.raises(OSError, match="journal write failed"):
            await client.post(f"/v1/desktop/sessions/{sid}/working-directory", json=relative)
        assert bridge.cwd == str(session_root / "child")
        assert double.ops == ["retire_now"]

        retried = await client.post(f"/v1/desktop/sessions/{sid}/working-directory", json=relative)
        assert retried.status_code == 409, retried.text
        assert "indeterminate" in retried.json()["detail"]
        assert double.ops == ["retire_now"], "the pending row re-executed the move"
        assert bridge.cwd == str(session_root / "child"), "the retry moved a second time"

        moved = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory",
            json=_move_body(str(third)),
        )
        assert moved.status_code == 200, moved.text
        assert moved.json()["result"]["cwd"] == str(third)

        # AND THE ORIGINAL ID CANNOT UNDO IT: pending stays pending, and the
        # accepted directory is what the bridge, the facade and the marker hold.
        again = await client.post(f"/v1/desktop/sessions/{sid}/working-directory", json=relative)
        assert again.status_code == 409, again.text
        assert bridge.cwd == str(third)
        assert bridge.remote.cwd == str(third)
        assert json.loads(_marker_path(root, sid).read_text())["cwd"] == str(third)


@pytest.mark.asyncio
async def test_cancelling_the_http_waiter_joins_the_marker_writer(move_api, monkeypatch) -> None:
    """R2/Q2: the writer is not abandoned, and the lock is not released under it.

    The defect was that cancelling the HTTP waiter unwound the route while the
    real marker writer was still inside its worker thread: ``move_lock`` was
    released, the orphaned write then landed, and a LATER accepted move's
    durable marker was overwritten by the abandoned one — an eviction or restart
    then resumed the session in the refused directory. The route now owns one
    task spanning claim, serialized move and ``_finish``, and joins it through a
    repeatable cancellation, so the interleaving cannot happen.

    The second half is the contract's own consequence: cancellation can FINISH
    an accepted move after its HTTP caller leaves. The durable record, the
    bridge and the facade agree, and the caller reconciles instead of being told
    the move was rolled back.
    """
    client, app, root = move_api
    before, after, third = root / "before", root / "after", root / "third"
    for directory in (before, after, third):
        directory.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    async with pool.session(sid) as bridge:
        double = MoveClient()
        _bind_move_client(bridge, double)

        entered = threading.Event()
        release = threading.Event()
        writes: list[str] = []
        original = module.write_desktop_marker
        blocking = True

        def slow_write(directory, target, **kwargs):  # noqa: ANN001
            nonlocal blocking
            if blocking:
                blocking = False
                entered.set()
                assert release.wait(10), "the test never released the writer"
            original(directory, target, **kwargs)
            writes.append(str(target))

        monkeypatch.setattr(module, "write_desktop_marker", slow_write)
        request_id = str(uuid.uuid4())
        task = asyncio.create_task(
            client.post(
                f"/v1/desktop/sessions/{sid}/working-directory",
                json={"request_id": request_id, "cwd": str(after)},
            )
        )
        assert await asyncio.to_thread(entered.wait, 10), "the writer never started"
        # THE LOCK IS STILL HELD WHILE THE WRITER RUNS. This is the assertion
        # the old code failed at this exact instant.
        assert bridge.move_lock.locked(), "cancellation released the transaction early"

        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        # The owned transaction finished, so every copy names the SAME directory.
        assert bridge.cwd == str(after)
        assert bridge.remote.cwd == str(after)
        assert json.loads(_marker_path(root, sid).read_text())["cwd"] == str(after)
        assert not bridge.move_lock.locked()
        assert writes == [str(after)], "a stray write from the abandoned attempt"

        # The row that the cancelled waiter never saw is a FINISHED one, so the
        # same id replays it instead of re-executing anything.
        replayed = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory",
            json={"request_id": request_id, "cwd": str(after)},
        )
        assert replayed.status_code == 200, replayed.text
        assert replayed.json()["result"]["replayed"] is True
        assert replayed.json()["result"]["cwd"] == str(after)

        # AND THE SECOND MOVE ENTERS ONLY AFTER THE FIRST FINISHED: the
        # contract's "no worker from operation A may be running when operation B
        # acquires the move lock". The write order is the proof.
        second = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(third))
        )
        assert second.status_code == 200, second.text
        assert writes == [str(after), str(third)]
        assert bridge.cwd == str(third)
        assert bridge.remote.cwd == str(third)
        assert json.loads(_marker_path(root, sid).read_text())["cwd"] == str(third)
        assert [path.name for path in _marker_path(root, sid).parent.glob(".desktop.json.*")] == []


def _drain(sub: Any) -> list[dict[str, Any]]:
    """Every frame queued for one subscriber, oldest first."""
    frames: list[dict[str, Any]] = []
    while not sub.queue.empty():
        frame, _size = sub.queue.get_nowait()
        frames.append(frame)
    return frames


@pytest.mark.asyncio
async def test_two_desktop_windows_on_one_bridge_both_get_the_replacement(move_api) -> None:
    """Several windows, ONE attach — which is what the owner's fence counts.

    ``_other_observers`` counts attach CONNECTIONS, not desktop windows behind
    one bridge, so a second window must not make a move refuse. Both windows
    still have to be repainted, and both receive the frame the move publishes.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    async with pool.session(sid) as bridge:
        windows = [bridge.subscribe(frontend_replace=True) for _ in range(2)]
        double = MoveClient()
        _bind_move_client(bridge, double)
        _drain(windows[0])
        _drain(windows[1])
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )
        assert response.status_code == 200, response.text
        for window in windows:
            replacements = [
                frame for frame in _drain(window) if frame["type"] == "frontend.replace"
            ]
            assert replacements, "a mounted window was left painting the old directory"
            assert replacements[-1]["payload"]["frontend"]["snapshot"]["cwd"] == str(after)


@pytest.mark.asyncio
async def test_a_legacy_viewer_cannot_mount_across_a_move(move_api, monkeypatch) -> None:
    """The fence covers the mount, not only the preconditions (contract §C).

    A viewer that negotiated nothing receives no ``frontend.replace`` and would
    therefore be stale for the rest of its life if it mounted while a move was
    between its precondition check and its publication. A COMPATIBLE viewer is
    admitted throughout (it can render the frame), and once the move is over a
    legacy mount is legitimate again because the normal snapshot carries the
    accepted directory.
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    async with pool.session(sid) as bridge:
        double = MoveClient()
        _bind_move_client(bridge, double)
        entered = threading.Event()
        release = threading.Event()
        original = module.write_desktop_marker
        blocking = True

        def slow_write(directory, target, **kwargs):  # noqa: ANN001
            nonlocal blocking
            if blocking:
                blocking = False
                entered.set()
                assert release.wait(10)
            original(directory, target, **kwargs)

        monkeypatch.setattr(module, "write_desktop_marker", slow_write)
        task = asyncio.create_task(
            client.post(
                f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
            )
        )
        assert await asyncio.to_thread(entered.wait, 10)
        assert bridge.move_in_progress
        with pytest.raises(module.LegacySubscriberDuringMove):
            bridge.subscribe()
        compatible = bridge.subscribe(frontend_replace=True)
        release.set()
        response = await task
        assert response.status_code == 200, response.text
        assert not bridge.move_in_progress
        assert compatible.frontend_replace is True
        # AFTER publication the snapshot is authoritative, so a legacy mount is
        # admitted again rather than refused forever.
        assert bridge.subscribe().frontend_replace is False


@pytest.mark.asyncio
async def test_the_events_route_negotiates_the_replacement_flag(move_api, monkeypatch) -> None:
    """The additive query flags are what a mounted viewer's subscription carries.

    ``frontend_replace`` is the one the move fence reads: without it a renderer
    negotiates nothing and the route refuses it for the duration of a move — an
    actionable 409 rather than a silent stale paint — and with it the
    subscription is admitted carrying the flag the move's own precondition reads
    back. ``supplements`` (memo §2.7) is the same kind of declaration on its own
    parameter: the route forwards it into the subscription exactly as the client
    sent it.

    The stream body is stubbed because ``ASGITransport`` buffers a response
    until the app RETURNS, and the real generator is an SSE loop that only ends
    when the client leaves; the subject here is the hand-offs on either side of
    the response — the query flags into the subscription, and the refusal into
    the status code — not the frames themselves.
    """
    client, app, root = move_api
    before = root / "before"
    before.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))
    url = f"/v1/desktop/sessions/{sid}/events"
    # Recorded as the PAIR each call carried: the route builds the subscription
    # from both additive flags, and a spy that watched only ``frontend_replace``
    # would let the supplements half be dropped without a failure.
    negotiated: list[tuple[bool, bool, bool, bool, bool]] = []
    # The inline-UI declarations ride the same seam but are recorded apart, so
    # the five-flag tuples asserted below keep meaning exactly what they did.
    inline_ui_flags: list[tuple[bool, bool, bool | None]] = []
    inline_grid_flags: list[tuple[bool, bool | None]] = []
    real_subscribe = module.DesktopSessionBridge.subscribe

    def spy(
        self,
        *,
        frontend_replace: bool = False,
        supplements: bool = False,
        diff_bindings: bool = False,
        journal_order: bool = False,
        peer_journal_source: bool = False,
        inline_ui: bool = False,
        inline_ui_provider_login: bool = False,
        inline_ui_provider_login_requested: bool | None = None,
        inline_ui_image_grid: bool = False,
        inline_ui_image_grid_requested: bool | None = None,
    ):  # noqa: ANN001
        # THE SPY MIRRORS THE COLLABORATOR'S SIGNATURE, which gained the
        # complete declaration's flag with the peer-source contract: a spy
        # frozen at the old signature fails on a keyword the real method
        # takes, and one that silently swallowed it would let the route drop
        # the declaration unnoticed. ``diff_bindings`` joined the signature
        # with the diff-bindings contract (the route forwards ``?diff_bindings=1``
        # into the subscription), so it is recorded in tuple order of the real
        # keyword list rather than swallowed. Five flags, five hand-offs asserted.
        negotiated.append(
            (frontend_replace, supplements, diff_bindings, journal_order, peer_journal_source)
        )
        inline_ui_flags.append(
            (inline_ui, inline_ui_provider_login, inline_ui_provider_login_requested)
        )
        inline_grid_flags.append((inline_ui_image_grid, inline_ui_image_grid_requested))
        return real_subscribe(
            self,
            frontend_replace=frontend_replace,
            supplements=supplements,
            diff_bindings=diff_bindings,
            journal_order=journal_order,
            peer_journal_source=peer_journal_source,
            inline_ui=inline_ui,
            inline_ui_provider_login=inline_ui_provider_login,
            inline_ui_provider_login_requested=inline_ui_provider_login_requested,
            inline_ui_image_grid=inline_ui_image_grid,
            inline_ui_image_grid_requested=inline_ui_image_grid_requested,
        )

    async def no_frames(*args, **kwargs):  # noqa: ANN002, ANN003
        # An async generator with nothing to yield: the response completes
        # immediately instead of holding the ASGI transport open forever.
        if False:  # pragma: no cover — keeps this a generator
            yield {}

    monkeypatch.setattr(module.DesktopSessionBridge, "subscribe", spy)
    monkeypatch.setattr(module.DesktopSessionBridge, "events", no_frames)
    async with pool.session(sid) as bridge:
        bridge.move_in_progress = True
        legacy = await client.get(url)
        assert legacy.status_code == 409, legacy.text
        assert "Update the desktop app" in legacy.json()["detail"]
        assert negotiated == [
            (False, False, False, False, False)
        ], "the legacy mount did not present itself as legacy"
        admitted = await client.get(url, params={"frontend_replace": 1})
        assert admitted.status_code == 200, admitted.text
        assert negotiated == [
            (False, False, False, False, False),
            (True, False, False, False, False),
        ], "the route dropped the negotiated flag"
        bridge.move_in_progress = False
        # The supplements declaration is the same hand-off on its own parameter
        # (memo §2.7): ``?supplements=1`` must arrive as True, with the
        # replacement flag still at its default.
        declared = await client.get(url, params={"supplements": 1})
        assert declared.status_code == 200, declared.text
        assert negotiated == [
            (False, False, False, False, False),
            (True, False, False, False, False),
            (False, True, False, False, False),
        ], "the route dropped the supplements declaration"

        ordered = await client.get(url, params={"journal_order": 1})
        assert ordered.status_code == 200, ordered.text
        assert negotiated[-1] == (
            False,
            False,
            False,
            True,
            False,
        ), "source order opt-in was dropped"

        # The diff-bindings declaration rides the same seam: ``?diff_bindings=1``
        # must arrive as True, and every request above that omitted it must
        # have carried the route's default (False) -- asserted by the tuples.
        bound = await client.get(url, params={"diff_bindings": 1})
        assert bound.status_code == 200, bound.text
        assert negotiated[-1] == (
            False,
            False,
            True,
            False,
            False,
        ), "the diff-bindings declaration was dropped"

        # The complete contract's declaration is the fourth hand-off on the
        # same seam (peer-source contract): ``?peer_journal_source=1`` must
        # arrive on the subscription as True.
        declared_complete = await client.get(url, params={"peer_journal_source": 1})
        assert declared_complete.status_code == 200, declared_complete.text
        assert negotiated[-1] == (
            False,
            False,
            False,
            False,
            True,
        ), "the complete peer-source declaration was dropped"

        # The inline-UI pair is the fifth hand-off on this seam. Every request
        # above omitted both, so each carried the route's defaults. The base
        # flag arrives as sent; the provider flag the subscription ACTS on on a
        # cold LOCAL bridge resolves from this build's own ``/v1/capabilities``
        # advertisement (the desktop server projects the journal itself until an
        # owner connection answers; ``_cold_local_owner_unanswered``), while the
        # raw request is kept so a later acquisition can still revalidate it.
        assert set(inline_ui_flags) == {(False, False, False)}, "a default carried inline UI"
        for params, expected in (
            ({"inline_ui": 1}, (True, False, False)),
            ({"inline_ui": 1, "inline_ui_provider_login": 1}, (True, True, True)),
            # A provider opt-in without the base opt-in grants nothing.
            ({"inline_ui_provider_login": 1}, (False, False, True)),
        ):
            inline = await client.get(url, params=params)
            assert inline.status_code == 200, inline.text
            assert inline_ui_flags[-1] == expected, params
        # The image-grid hand-off mirrors provider_login on the same seam and is
        # recorded as ``(inline_ui_image_grid, inline_ui_image_grid_requested)``:
        # slot 0 is the EFFECTIVE flag the subscription acts on (base
        # ``inline_ui`` AND grid opt-in AND the owner/build advertisement, via
        # ``_image_grid_read_capable``), and slot 1 is the RAW request kept so a
        # later acquisition can revalidate it. This bridge is a COLD local one
        # (no connected owner yet) and its effective flag resolves True from the
        # build advertisement — the cold-open first paint must carry the grid;
        # the viewer opt-in is still what enables it.
        assert bridge.remote is not None and bridge.remote.is_cold is True
        assert bridge.remote_row is None
        assert bridge.inline_ui_image_grid_capable is True
        for params, expected_grid in (
            ({"inline_ui": 1, "inline_ui_image_grid": 1}, (True, True)),
            # A grid opt-in without the base opt-in records the raw request but
            # never enables the effective flag.
            ({"inline_ui_image_grid": 1}, (False, True)),
            ({}, (False, False)),
        ):
            grid_resp = await client.get(url, params=params)
            assert grid_resp.status_code == 200, grid_resp.text
            assert inline_grid_flags[-1] == expected_grid, params


@pytest.mark.asyncio
async def test_a_move_through_a_symlink_to_the_same_directory_is_a_no_op(move_api) -> None:
    """``/tmp/x`` and ``/private/tmp/x`` are ONE directory.

    Comparing spellings alone missed it (macOS's ``/tmp`` is the ordinary case),
    so a user typing the other name of the directory they were already in paid a
    full retire-and-respawn for a move that went nowhere — and got the rebuild
    notice on screen for it. The receipt answers with the SESSION's own spelling,
    which is what the frontend state stream reports, so the renderer's
    reconciliation has nothing to disagree with.
    """
    client, app, root = move_api
    real, link = root / "real", root / "link"
    real.mkdir()
    link.symlink_to(real)
    pool = app.state.desktop_sessions
    sid = await pool.create(str(real))

    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        double = MoveClient()
        _bind_move_client(bridge, double)
        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(link))
        )
        result = response.json()["result"]

        assert response.status_code == 200, response.text
        assert (
            result["outcome"] == "unchanged"
        ), "the same directory through a symlink retired the runtime"
        assert result["cwd"] == str(real)
        assert double.ops == [], "a no-op retired the runtime"
    assert json.loads(_marker_path(root, sid).read_text())["cwd"] == str(real)


@pytest.mark.asyncio
async def test_a_bound_move_publishes_the_moved_directory_at_once(move_api) -> None:
    """The window between the retire and the successor's bind is the chip's whole world.

    A bound move returns after the OLD runtime has been asked to leave and before
    any successor has published: for those seconds (and for as long as the engage
    takes, or for good if it fails) the only state any surface can read is the one
    the viewer holds. Left alone it named the directory the session had LEFT —
    the receipt, the marker and a real `bash pwd` all named the new one, and the
    stream the renderer trusts named the old one (QA Q1 on the desktop move).
    """
    client, app, root = move_api
    before, after = root / "before", root / "after"
    before.mkdir()
    after.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(before))

    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        _bind_move_client(bridge, MoveClient())
        assert await _published_cwd(client, sid) == str(before)
        outgoing = bridge.remote.frontend_state

        response = await client.post(
            f"/v1/desktop/sessions/{sid}/working-directory", json=_move_body(str(after))
        )

        assert response.status_code == 200, response.text
        assert response.json()["result"]["outcome"] == "rebound"
        assert await _published_cwd(client, sid) == str(
            after
        ), "the move retired the runtime and left the stream naming the old directory"
        # A final owner delta can already be in flight when retire is accepted.
        # Local publication must not consume the sequence reserved for that delta.
        bridge.remote._on_frontend_update(
            {
                "epoch": outgoing.epoch,
                "sequence": outgoing.sequence + 1,
                "changes": {"conversation_title": "Final owner update"},
            }
        )
        bridge.remote._flush_frontend_applies()
        assert bridge.remote.frontend_state.cwd == str(after)
        assert bridge.remote.frontend_state.conversation_title == "Final owner update"


# --- the catalogue read: unavailability versus an empty answer -------------------


@pytest.mark.asyncio
async def test_the_list_route_refuses_rather_than_answering_an_empty_catalogue(
    draft_api, monkeypatch
) -> None:
    """A store that cannot be walked is a 503, not "you have no conversations".

    This is the operator-visible half of the defect: the sidebar adopts this
    answer as MEMBERSHIP and replaces the rows it is showing, so an empty listing
    did not merely hide the catalogue — it wiped it, for as long as the failure
    lasted, with a 200 that said everything was fine.

    503 rather than 500 because the condition is transient by construction
    (descriptor exhaustion, an I/O error, a permissions blip) and the correct
    client behaviour — keep the rows you have, retry the poll — is the one a
    retryable code asks for.
    """
    from tests.unit.session.test_catalog_read_failures import _failing_open, _store

    client, root = draft_api
    store = _store(root, "aaaaaaaaaaaa", "bbbbbbbbbbbb")
    _failing_open(monkeypatch, store, OSError(errno.EMFILE, "Too many open files"))

    answer = await client.get("/v1/desktop/sessions?limit=500")

    assert answer.status_code == 503, answer.text
    # The body is the ladder's NAMED-CONDITION shape, not a bare sentence: the
    # code is what lets a client tell this apart from "your credential was
    # refused", which is the distinction the app's identity probe needs.
    # E2a: the sentence rides `text` on the message envelope.
    detail = answer.json()["detail"]
    assert detail["code"] == "session_store_unavailable"
    assert detail["text"] == (
        "Conversations could not be read right now. " "This recovers on its own; retry in a moment."
    )
    # Nothing about the store's own contents leaked into the sentence.
    assert str(root) not in answer.text


@pytest.mark.asyncio
async def test_the_refusal_carries_a_code_no_status_could_express(draft_api, monkeypatch) -> None:
    """The probe cannot be answered by the status alone, so the code rides along.

    ``GET /v1/desktop/sessions?limit=1`` is the desktop app's identity probe,
    and the app's attach path treats any non-2xx as "this daemon refused my
    credential" — a capability 403 about a credential that was never in
    question, answered by declining a live daemon and spawning a second one
    over it. Nothing in the status can separate the two, so the body has to.

    Pinned as the CONTRACT rather than as the current spelling: the code is a
    stable token a client keys on, so renaming it is a wire break and this test
    is where that shows up. Its usefulness is not testable from here — it is
    inert until the app reads it.
    """
    from tests.unit.session.test_catalog_read_failures import _failing_open, _store

    client, root = draft_api
    store = _store(root, "aaaaaaaaaaaa", "bbbbbbbbbbbb")
    for error in (
        OSError(errno.EMFILE, "Too many open files"),
        OSError(errno.EACCES, "Permission denied"),
        OSError(errno.EIO, "Input/output error"),
    ):
        _failing_open(monkeypatch, store, error)
        answer = await client.get("/v1/desktop/sessions?limit=1")
        assert answer.status_code == 503, (error.errno, answer.text)
        detail = answer.json()["detail"]
        assert detail["code"] == "session_store_unavailable"
        assert detail["code"] == SessionStoreUnavailable.code
        assert isinstance(detail["text"], str) and detail["text"]


@pytest.mark.asyncio
async def test_the_list_route_names_what_it_could_not_read(draft_api, monkeypatch) -> None:
    """The degraded sources reach the wire once, and on every row of the page.

    The listing-level field is what a renderer checks before it says "nothing is
    running"; the per-row field is what lets it qualify an individual row. Both
    are additive, so an older client ignores them and renders as it always did.
    """
    from local_operator.session.runtime import registry
    from tests.unit.session.test_catalog_read_failures import _store

    client, root = draft_api
    _store(root, "aaaaaaaaaaaa", "bbbbbbbbbbbb")

    # Catalogue degradation catches any exception. Verify that our injected
    # I/O failure ran, since a signature error produces the same degraded row.
    attempts: list[tuple[Path, bool]] = []

    def explode(directory: Path, *, for_display: bool) -> Any:
        attempts.append((directory, for_display))
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(registry, "scan", explode)

    answer = await client.get("/v1/desktop/sessions?limit=500")

    assert (root, True) in attempts
    assert answer.status_code == 200, answer.text
    result = answer.json()["result"]
    assert result["degraded"] == ["liveness"]
    assert [row["degraded"] for row in result["sessions"]] == [["liveness"], ["liveness"]]


@pytest.mark.asyncio
async def test_a_healthy_listing_declares_nothing_degraded(draft_api) -> None:
    """Always present, empty when everything was read.

    Present rather than omitted so a client can tell "nothing to report" from
    "this server is too old to know", which is the difference between drawing an
    ordinary catalogue and drawing one it must not trust.
    """
    from tests.unit.session.test_catalog_read_failures import _store

    client, root = draft_api
    _store(root, "aaaaaaaaaaaa")

    answer = await client.get("/v1/desktop/sessions?limit=500")

    assert answer.status_code == 200, answer.text
    result = answer.json()["result"]
    assert result["degraded"] == []
    assert [row["degraded"] for row in result["sessions"]] == [[]]


@pytest.mark.asyncio
async def test_a_failed_second_attention_read_is_named_not_published_as_a_verdict(
    draft_api, monkeypatch
) -> None:
    """The route's OWN attention read is a decoration too, and it failed silently.

    ``load_catalog`` reads this store for each row's ``unseen`` mark and this
    route reads it again to build the wire's per-row ``attention`` object, so
    the two can fail independently — a transient ``SQLITE_BUSY`` on the second
    is the realistic shape, and it is the one reproduced here.

    What the route did with it was the defect: ``contextlib.suppress`` left the
    key off the row and the listing said ``degraded: []``, i.e. "everything
    about this page was read", while a client renders an absent ``attention``
    as "nothing unread". Same confidently-wrong negative as the swallowed reads
    this change exists to stop, one read further out.
    """
    import sqlite3

    from local_operator.session.attention import AttentionStore
    from tests.unit.session.test_catalog_read_failures import _store

    client, root = draft_api
    _store(root, "aaaaaaaaaaaa", "bbbbbbbbbbbb")

    real = AttentionStore.state_many
    calls = {"n": 0}

    def flaky(self, identities):
        calls["n"] += 1
        # ``DesktopSessions.list`` reuses ``catalogue_page``'s single
        # ``state_many`` read, so call #1 is the only attention read for the
        # page; its failure must still mark ``degraded == ["attention"]`` and
        # omit ``attention`` rather than publishing a silent negative.
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return real(self, identities)

    monkeypatch.setattr(AttentionStore, "state_many", flaky)

    answer = await client.get("/v1/desktop/sessions?limit=500")

    assert answer.status_code == 200, answer.text
    assert calls["n"] == 1, "DesktopSessions.list reuses catalogue_page's single attention read"
    result = answer.json()["result"]
    assert result["degraded"] == ["attention"]
    assert [row["degraded"] for row in result["sessions"]] == [["attention"], ["attention"]]
    assert "attention" not in result["sessions"][0]


def test_a_stamped_page_still_names_a_failed_attention_read(tmp_path, monkeypatch) -> None:
    """Two independent facts about one row, and the ONE response that carries both.

    ``DesktopSessions.list`` grew two unrelated things on two branches: this
    branch made a row carry ``degraded`` (and the listing derive its own marker
    from the rows), and the sidebar-latency work made it carry the feed's
    ``status_epoch``/``status_revision`` stamps. Rebasing the first onto the
    second merged them in one method, and the failure mode of that kind of
    resolution is silent: a merge that keeps the stamps and drops the marker (or
    the reverse) leaves every OTHER test green, because each fact has its own
    test that only ever exercises its own fact.

    So this is deliberately the only test in the tree that asserts both at once:
    a page computed with the feed's real stamps AND with the second attention
    read failing returns rows that are stamped and still name the read that
    failed. A listing can be fully stamped and be degraded; neither fact may
    displace the other.
    """
    import asyncio
    import sqlite3

    from local_operator.server.utils.desktop_sessions import DesktopSessions
    from local_operator.session.attention import AttentionStore

    # The feed helpers live with the feed's own tests; imported rather than
    # copied so this file cannot drift into a second opinion about how a
    # stamped revision is produced.
    from tests.unit.server.test_desktop_feed import (
        _feed,
        _listable_session,
        _record_publish,
        _tick,
    )

    sid = "e3" * 6
    _listable_session(tmp_path, sid)
    feed = _feed(tmp_path)
    feed._take_baseline()
    feed.subscribe()
    _record_publish(tmp_path, sid, pending="approval")
    _tick(feed)
    stamps = feed.status_stamps()
    assert stamps[1].get(sid), "the feed has a revision for this session to stamp"

    real = AttentionStore.state_many
    calls = {"n": 0}

    def flaky(self, identities):
        calls["n"] += 1
        # ``DesktopSessions.list`` reuses ``catalogue_page``'s single
        # ``state_many`` read; failing that single read must preserve the feed
        # status stamps while still marking ``degraded == ["attention"]``.
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return real(self, identities)

    monkeypatch.setattr(AttentionStore, "state_many", flaky)

    try:
        rows = asyncio.run(DesktopSessions(tmp_path).list(50, status_stamps=stamps)).rows
    finally:
        asyncio.run(feed.close())

    row = next(entry for entry in rows if entry["id"] == sid)
    assert row["status_epoch"] == feed.epoch, "the stamp survives the composition"
    assert row["status_revision"] == stamps[1][sid]
    assert row["degraded"] == ["attention"], "and so does the marker beside it"
    assert "attention" not in row
    assert calls["n"] == 1, "DesktopSessions.list reuses catalogue_page's single attention read"


#: Drafts a user may legitimately SEND as a message. Every one of them opened
#: with a slash token and was refused by the blanket `lstrip().startswith("/")`
#: test this PR replaces — the operator's own three-line report is the last row.
#:
#: The prose side of every SHAPE is here too: a sentence after a selector
#: (`/usage more prose`), a provider id nobody knows, an MCP invocation with a
#: tail. Those are the rows that say the narrowing did not go too far.
MESSAGE_DRAFTS = [
    "/compact hello",
    "/usage more prose",
    "/mcp logout seems to cause a crash",
    "/login zzz",
    "/mcp zzz",
    "/team ops fix this\nand then ship it",
    "/usage\nfix it",
    "/compact\nhello",
    "/team ops\n",
    "/compact\n   ",
    # The criterion's prose side: the command drops this text (`context`), and the
    # word/argument split is the tokenizer's, so a CR separator is not a word end.
    "/context x",
    "/usage\rfix it",
    "/tema",
    "/etc/hosts is wrong",
    "/tmp/test\n\nThe above is a test file path",
    "fix this /usage",
    "hello\n/team ops",
    "what does /usage mean?",
    (
        "/mcp logout seems to cause a crash on the TUI,\n"
        "can you review and fix that issue,\n"
        "replicate it and then fix and test end to end"
    ),
    # The credential RESIDUAL, pinned rather than left to the PR body: only a
    # WHOLE-DRAFT invocation is refused, so a draft that MENTIONS the word, or
    # puts the word on its own line, is still a message — deliberately. The shape
    # answers "is the text after this word the command's own", and a draft whose
    # FIRST word is not the command has no such text; refusing it would refuse
    # ordinary prose that talks ABOUT the command, which is the operator's
    # original report (`/mcp logout seems to cause a crash`, two rows up). The
    # inline gesture is closed by the composer's own capture, not by this rule.
    #
    # Pinned because the shape change hands a future author a new argument for
    # widening the rule ("another surface owns that text"), and widening it here
    # would silently re-break #1180. So the boundary is asserted on the side that
    # stays a message, with the residual named out loud rather than implied.
    "please /credential sk-CANARY-not-a-real-secret",
    "/credential\nsk-CANARY-not-a-real-secret",
]

#: Drafts that, as a WHOLE, are a command and so belong on the command endpoint.
#: TWO facts separate these from the list above, and the second is this PR's
#: round-1 MAJOR: an argument the composer can COMPLETE (`consumes_prompt`, a
#: picker value), and an argument the desktop VALIDATES or FORWARDS without one
#: (`argument_shape` — `/mcp logout`, `/login openai`, `/rename x`, `/usage on`).
#: A client whose command surface is off plans `send` for everything, so a
#: control accepted here would spend a paid turn on it.
COMMAND_DRAFTS = [
    # the completable half
    "/compact",
    "/usage",
    "/model gpt-5",
    "/theme dark",
    "/effort high",
    "/approvals plan",
    "/goal ship it",
    "/team ops fix this",
    "/team",
    "/mcp",
    "  /compact",
    # the validated/forwarded half — the 17 rows of the round-1 MAJOR
    "/mcp logout",
    "/login openai",
    "/logout openai",
    "/provider openai",
    "/accounts x",
    "/rename x",
    "/rename my thing",
    "/resume abc",
    "/new foo",
    "/reload abc",
    "/settings foo",
    "/search foo",
    "/usage on",
    "/skills x",
    "/analytics view",
    "/move ~/x",
    "/move ~/my folder",
    # `/fast maybe` is in here as well as in the predicate table: the shape is WORD
    # with an empty vocabulary, so ONE token is the command whatever the token says
    # and the picker's on/off list is presentation the route does not enforce.
    "/fast maybe",
    "/stop now",
    "/fast on",
    # The refusal-direction row: the command route refuses hand-typed text and
    # names the masked form, so the text is this command's own and a whole-draft
    # `/credential <secret>` must be refused HERE rather than admitted as prose.
    # Before the shape was corrected this was the one leak of the catalogue: a
    # canary spelled this way reached a session transcript as a
    # `type=message, role=user` record. Both spellings, because the alias reaches
    # the same entry.
    "/credential sk-CANARY-not-a-real-secret",
    "/cred sk-CANARY-not-a-real-secret",
]


def test_the_messages_route_accepts_prose_that_opens_with_a_command_word(monkeypatch):
    """The admission boundary, through the ROUTE rather than the model.

    A 422 here means the body validator refused the draft; anything else means it
    was admitted and the request went on to the session lookup, which answers 404
    for the deliberately non-existent session used below. That 404 is therefore
    the POSITIVE evidence this test needs — asserting merely `!= 422` would also
    pass on a 500.

    Asserting through the route matters because the composer plans the same draft
    in another process: a draft planned as prose and refused here is refused
    forever, with no resend that clears it, which is exactly the operator's
    report. The `COMMAND_DRAFTS` half is the mirror obligation — a whole-draft
    text the desktop would EXECUTE as a command must not become a message.
    """
    from fastapi.testclient import TestClient

    from local_operator.server.app import app

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "policy-token")
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", raising=False)
    headers = {"Authorization": "Bearer policy-token"}
    body = {"request_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"}

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        for text in MESSAGE_DRAFTS:
            response = client.post(
                "/v1/desktop/sessions/0badc0ffee00/messages",
                headers=headers,
                json={**body, "text": text},
            )
            assert response.status_code == 404, (
                text,
                response.status_code,
                response.text,
            )
        for text in COMMAND_DRAFTS:
            response = client.post(
                "/v1/desktop/sessions/0badc0ffee00/messages",
                headers=headers,
                json={**body, "text": text},
            )
            assert response.status_code == 422, (text, response.status_code, response.text)


def test_the_command_route_and_the_admission_rule_share_one_derivation(monkeypatch):
    """The route's refusal and the admission rule must not drift.

    Both read the same per-shape validators in `slash_commands`
    (`command_argument_refusal` for the route, `command_argument_is_used` for the
    messages endpoint), and this drives the ROUTE so the assertion would fail if a
    later edit grew a second inline test on either side — the shape of the
    round-1 MAJOR, where `/mcp logout` and `/login openai` were accepted as
    messages while the route still ran them.

    A VALID argument reaches the session lookup and answers 404 (the probe session
    does not exist); an invalid one is refused with 422 before any lookup.
    """
    from fastapi.testclient import TestClient

    from local_operator.server.app import app
    from local_operator.slash_commands import (
        command_argument_is_used,
        slash_command_for,
    )

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "policy-token")
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", raising=False)
    headers = {"Authorization": "Bearer policy-token"}

    # The shapes the command route validates. `credential` is NOT among them any
    # more, and deliberately: it is the one row whose text the route REFUSES
    # rather than consumes or validates, so the route answers 422 where the
    # admission rule says "this text is the command's own". That asymmetry is
    # `test_the_credential_route_refuses_text_the_admission_rule_calls_the_commands`
    # below — the same class as a selector the route forwards, and the safe
    # direction for the row: a whole-draft `/credential <secret>` is refused on
    # BOTH endpoints rather than admitted as a paid turn here.
    cases = [
        ("mcp", "logout"),
        ("mcp", "logout seems to cause a crash"),
        ("mcp", "zzz"),
        ("mcp", "add my-server"),
        ("login", "openai"),
        ("login", "zzz"),
        ("logout", "openai"),
    ]

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        for command, args in cases:
            spec = slash_command_for("/" + command)
            assert spec is not None
            used = command_argument_is_used(spec, args)
            granted = (
                client.post(
                    "/v1/desktop/sessions/0badc0ffee00/commands",
                    headers=headers,
                    json={
                        "request_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                        "command": command,
                        "args": args,
                    },
                ).status_code
                != 422
            )
            assert granted == used, (command, args, granted, used)


def test_the_credential_route_refuses_text_the_admission_rule_calls_the_commands(monkeypatch):
    """`/credential` is the row where the two questions differ BY DESIGN.

    The registry says the row OWNS its trailing text (`argument_shape=any`) —
    because the route refuses it and names the masked form, and a shape of `none`
    would tell every other path that the text is prose. That refusal is the
    route's own 422 with its own sentence, which `command_argument_refusal` does
    not produce: it validates the provider and MCP shapes and forwards a selector,
    and the credential sentence is about the FORM rather than about an argument.

    Both endpoints therefore refuse a whole-draft `/credential <text>`, which is
    the point rather than a dead end: the text reaches the masked form or nothing,
    and a client whose command surface is off cannot turn a raw credential into a
    paid model turn. Before the shape was corrected this endpoint admitted it and
    the credential reached a transcript as a `type=message, role=user` record.
    """
    from fastapi.testclient import TestClient

    from local_operator.server.app import app
    from local_operator.slash_commands import (
        command_argument_is_used,
        slash_command_for,
    )

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "policy-token")
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", raising=False)
    headers = {"Authorization": "Bearer policy-token"}
    body = {"request_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"}
    canary = "sk-CANARY-not-a-real-secret"

    spec = slash_command_for("/cred")
    assert spec is not None and spec.name == "credential"
    # The admission rule's half: never prose, for any text the word is followed by.
    assert command_argument_is_used(spec, canary) is True
    assert command_argument_is_used(spec, "my pass phrase") is True

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        for text in (f"/credential {canary}", f"/cred {canary}"):
            refused = client.post(
                "/v1/desktop/sessions/0badc0ffee00/messages",
                headers=headers,
                json={**body, "text": text},
            )
            assert refused.status_code == 422, (text, refused.status_code, refused.text)
        for command in ("credential", "cred"):
            response = client.post(
                "/v1/desktop/sessions/0badc0ffee00/commands",
                headers=headers,
                json={**body, "command": command, "args": canary},
            )
            # An HTTPException detail, not a validation error, so the sentence
            # survives the shaper `prompt`'s 422 does not — asserted here because
            # it is the instruction that names the route the user wants.
            assert response.status_code == 422, (command, response.status_code)
            assert response.json()["detail"]["text"] == (
                "Enter credentials in the masked credential form, not command text"
            ), (command, response.text)


@pytest.mark.asyncio
async def test_the_session_copy_flag_is_refused_by_name_and_bare_session_still_opens_the_view(
    move_api,
) -> None:
    """`/session --copy` is a terminal gesture; the desktop names that (decision D3).

    Forwarding it would open the view and silently drop `--copy` — `native_action`
    has no `session` branch — which is the `/compact hello` class. The refusal is
    the route's own sentence, and the bare command keeps its native action.
    """
    client, app, root = move_api
    sid = await app.state.desktop_sessions.create(str(root))

    refused = await client.post(
        f"/v1/desktop/sessions/{sid}/commands",
        json={"request_id": str(uuid.uuid4()), "command": "session", "args": "--copy"},
    )
    assert refused.status_code == 422, refused.text
    assert refused.json()["detail"]["text"] == (
        "--copy works only in the terminal; the /session view shows the ID"
    )

    bare = await client.post(
        f"/v1/desktop/sessions/{sid}/commands",
        json={"request_id": str(uuid.uuid4()), "command": "session", "args": ""},
    )
    assert bare.status_code == 200, bare.text
    action = bare.json()["result"]["result"]
    assert action["kind"] == "native_action"
    assert action["destination"] == "session.diagnostics"


def test_the_route_forwards_a_selector_the_admission_rule_calls_prose() -> None:
    """The two questions differ ON PURPOSE for a selector, and that is pinned.

    `command_argument_is_used` answers "would this whole draft have been a
    control", where a sentence after `/usage` is prose. The command route answers
    "is this a well-formed argument", and for a selector it forwards whatever it
    is given (`selection=args`) — so `/usage more prose` still opens the panel on
    `/commands` today. Tightening the route to match the admission rule would be
    a second user-visible change in a PR about the messages endpoint, so the
    asymmetry is asserted rather than left to be rediscovered: if a later edit
    makes the route refuse it, this fails and says which change to make instead.
    """
    from local_operator.server.utils.desktop_commands import native_action
    from local_operator.slash_commands import (
        command_argument_is_used,
        slash_command_for,
    )

    spec = slash_command_for("/usage")
    assert spec is not None
    assert command_argument_is_used(spec, "more prose") is False
    # The route's own path for it: a native action, forwarding the text verbatim.
    action = native_action(spec, "0123456789ab", "more prose")
    assert action["data"]["selection"] == "more prose"


def test_the_refusal_message_is_the_one_the_ui_can_act_on():
    """The 422 is now reachable only from a client bug or a version skew.

    After this narrowing a correct renderer never reaches it — the planner runs a
    whole-draft command as `whole` — so the sentence must name the command and
    the remedy rather than describe every leading slash as a command.

    Asserted at the MODEL, not through the response body: the app's
    validation-error shaper replaces the body of every `/v1/desktop/` 422 with
    `{"detail": "The request has invalid fields."}` (`app.py`), so this string
    never reaches the wire and a test asserting it on the response would pass for
    the wrong reason. It is pinned because it is the sentence a CALLER of an
    in-process prompt gets — the desktop renderer classifies on the payload it
    sent and shows its own copy, so nothing user-facing depends on this text.
    """
    with pytest.raises(ValueError, match="/compact is a command, not a message"):
        Prompt.model_validate(
            {
                "request_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                "text": "/compact",
            }
        )


# -- the pool lock's reach (perf/session-load-central-cache) -------------------
#
# The defect these pin was measured on the operator's live backend at load
# average ~244: a 642-byte session's snapshot answered in **25 ms** on its own and
# **829 ms** while the 261 MB session's open was in flight (33x, for a session
# whose own read is trivial), the 261 MB open itself took 32.1 s, and a 96 MB open
# returned 503 after 25.4 s — while `/health` answered in 5.5 ms throughout. The
# server was alive; it was serialised. ``DesktopSessions.session`` held the
# pool-wide lock across its WHOLE body, so one conversation's lookup (a
# whole-journal parse before this change) and its socket attach were every other
# conversation's wait.
#
# Every test here is STRUCTURAL: each asserts what COMPLETED, never how long it
# took, because a wall-clock bound on a box at load average ~200 measures the
# weather (AGENTS.md §Timing). Each carries ONE deadline, and it is a backstop
# rather than the assertion — the pass condition is the state the deadline
# wraps — so a regression fails the suite instead of hanging it. On the
# pre-change code every one of these hangs at that backstop.

#: Backstop for an open that must complete while another session is parked. Not a
#: latency budget: 30 s is ~1000x what the same open costs on an idle box.
_POOL_BACKSTOP_S = 30.0


async def _open_and_release(pool: DesktopSessions, session_id: str) -> str:
    """The door, start to finish: acquire a bridge, hold it for no time, release."""
    async with pool.session(session_id):
        return session_id


def _make_markerless(root: Path, sid: str) -> None:
    """Turn a seeded session into the markerless shape the off-loop lookup covers."""
    directory = root / "sessions" / sid
    (directory / "desktop.json").unlink()
    (directory / "transcript.jsonl").write_text("")


def _park_marker_read(
    monkeypatch: pytest.MonkeyPatch, session_id: str
) -> tuple[threading.Event, threading.Event]:
    """Park ``session_id``'s cold lookup inside its worker thread.

    ``read_desktop_marker`` is called from ``locate()``, which the door runs
    through ``asyncio.to_thread`` — so the parking uses THREADING events (set and
    waited on inside the worker) while the test waits for ``entered`` through
    ``asyncio.to_thread``. A time.sleep or an asyncio.Event here would park
    nothing: one blocks the loop, the other is set on it.
    """
    entered, release = threading.Event(), threading.Event()
    original = module.read_desktop_marker

    def parked(path: Path) -> dict[str, Any] | None:
        if path.name == session_id:
            entered.set()
            if not release.wait(_POOL_BACKSTOP_S):
                raise AssertionError("the test never released the parked lookup")
        return original(path)

    monkeypatch.setattr(module, "read_desktop_marker", parked)
    return entered, release


@pytest.mark.asyncio
async def test_a_parked_lookup_does_not_delay_another_sessions_open(tmp_path, monkeypatch):
    """One conversation's cold open is not another's wait.

    This is the live symptom in its smallest form: ``slow`` holds the door for
    its own session — parked inside the lookup, which is where the whole-journal
    parse used to be — and a request for an unrelated session must complete while
    it is parked.
    """
    pool = DesktopSessions(tmp_path)
    parked_sid = await pool.create(str(tmp_path))
    other_sid = await pool.create(str(tmp_path))
    _make_markerless(tmp_path, parked_sid)
    entered, release = _park_marker_read(monkeypatch, parked_sid)

    parked = asyncio.create_task(_open_and_release(pool, parked_sid))
    assert await asyncio.to_thread(entered.wait, _POOL_BACKSTOP_S), "the lookup never started"

    async with asyncio.timeout(_POOL_BACKSTOP_S):
        async with pool.session(other_sid) as other:
            assert other.session_id == other_sid

    release.set()
    assert await parked == parked_sid


@pytest.mark.asyncio
async def test_a_parked_lookup_does_not_delay_an_already_warm_session(tmp_path, monkeypatch):
    """The warm half of the same property, and the one the operator noticed.

    A session this process already holds a bridge for must answer without
    consulting any pool-wide resource, so the session the user switches BACK to
    is never the one that queues behind the session that is slow to open.
    """
    pool = DesktopSessions(tmp_path)
    warm_sid = await pool.create(str(tmp_path))
    cold_sid = await pool.create(str(tmp_path))
    _make_markerless(tmp_path, cold_sid)
    async with pool.session(warm_sid) as warm:
        resident = warm

    entered, release = _park_marker_read(monkeypatch, cold_sid)
    parked = asyncio.create_task(_open_and_release(pool, cold_sid))
    assert await asyncio.to_thread(entered.wait, _POOL_BACKSTOP_S), "the lookup never started"

    async with asyncio.timeout(_POOL_BACKSTOP_S):
        async with pool.session(warm_sid) as again:
            assert again is resident, "the warm session was rebuilt instead of reused"

    release.set()
    assert await parked == cold_sid


@pytest.mark.asyncio
async def test_two_cold_callers_share_one_lookup_and_one_bridge(tmp_path, monkeypatch):
    """Single-flight: one journal read, one bridge, two viewers.

    Two requests racing on a cold session used to run the lookup twice — two
    whole-journal parses where the session has no ``desktop.json``. They must now
    share one, and they must end up on the SAME bridge: a second one would mean
    two facades attached to one owner runtime, one of them invisible to
    ``close()``.
    """
    pool = DesktopSessions(tmp_path)
    session_id = await pool.create(str(tmp_path))
    _make_markerless(tmp_path, session_id)
    entered, release = threading.Event(), threading.Event()
    original = module.read_desktop_marker

    def parked(path: Path) -> dict[str, Any] | None:
        if path.name == session_id:
            entered.set()
            if not release.wait(_POOL_BACKSTOP_S):
                raise AssertionError("the test never released the parked lookup")
        return original(path)

    monkeypatch.setattr(module, "read_desktop_marker", parked)

    # THE INSTRUMENT IS THE FLIGHT, not the byte read: ``read_desktop_marker`` is
    # also called by ``draft_birth_selection`` inside ``acquire``, so counting it
    # would count a legitimate per-caller read and prove nothing about sharing.
    # What must be unique is the LOOKUP TASK — a join hands back the leader's own
    # task object, so identity is the assertion.
    flights: list[Any] = []
    real_flight = module.DesktopSessions._locate_flight

    def counting_flight(self: Any, target: str, locate: Any) -> Any:
        task = real_flight(self, target, locate)
        if target == session_id:
            flights.append(task)
        return task

    monkeypatch.setattr(module.DesktopSessions, "_locate_flight", counting_flight)

    opened: list[Any] = []
    both_in = asyncio.Event()

    async def hold() -> None:
        async with pool.session(session_id) as bridge:
            opened.append(bridge)
            if len(opened) == 2:
                both_in.set()
            await both_in.wait()

    first = asyncio.create_task(hold())
    assert await asyncio.to_thread(entered.wait, _POOL_BACKSTOP_S), "the lookup never started"
    second = asyncio.create_task(hold())
    # PUMP, because the follower's join is a loop step with no I/O behind it.
    for _ in range(8):
        await asyncio.sleep(0)
    release.set()
    async with asyncio.timeout(_POOL_BACKSTOP_S):
        await asyncio.gather(first, second)

    assert (
        len({id(task) for task in flights}) == 1
    ), f"the two callers started {len({id(task) for task in flights})} journal reads"
    assert len(opened) == 2
    assert opened[0] is opened[1], "two bridges were built for one session"


@pytest.mark.asyncio
async def test_a_bridge_awaiting_its_first_acquire_is_not_evicted(tmp_path, monkeypatch):
    """``users == 0`` no longer means "idle", so the reservation says so.

    The invariant the old code kept by holding the pool lock across its whole
    body — "eviction must not remove a bridge between lookup and its first
    acquire" — is now kept explicitly. Without it, a request at ``BRIDGE_COUNT``
    would evict a bridge whose caller had been handed it but had not attached
    yet, and the NEXT request for that session would build a SECOND bridge for
    it. This test drives exactly that window: the first caller is parked before
    ``users`` moves, and the second session's refusal is what proves the parked
    bridge was not selected for eviction.
    """
    monkeypatch.setattr(module, "BRIDGE_COUNT", 1)
    pool = DesktopSessions(tmp_path)
    first_sid = await pool.create(str(tmp_path))
    other_sid = await pool.create(str(tmp_path))
    entered, release = threading.Event(), threading.Event()
    real_acquire = module.DesktopSessionBridge.acquire

    # ``read`` is the door's envelope (``session(read=...)``): the stub
    # accepts and FORWARDS it rather than swallowing it, so a caller parked
    # here is still the caller the route's own signature would have made.
    async def parked_acquire(self: Any, *, read: bool = False, **kwargs: Any) -> Any:
        if self.session_id == first_sid:
            entered.set()
            # Parked BEFORE ``users`` moves: the bridge is resident and resolved
            # by a caller, and no one has attached to it yet.
            if not await asyncio.to_thread(release.wait, _POOL_BACKSTOP_S):
                raise AssertionError("the test never released the parked acquire")
        return await real_acquire(self, read=read, **kwargs)

    monkeypatch.setattr(module.DesktopSessionBridge, "acquire", parked_acquire)

    held = asyncio.create_task(_open_and_release(pool, first_sid))
    assert await asyncio.to_thread(entered.wait, _POOL_BACKSTOP_S), "the first open never parked"
    assert pool.bridges[first_sid].users == 0, "the window this test is about never opened"

    with pytest.raises(ValueError, match="Too many active desktop sessions"):
        await asyncio.wait_for(_open_and_release(pool, other_sid), _POOL_BACKSTOP_S)
    assert first_sid in pool.bridges, "the handed-out bridge was evicted under its own acquire"

    release.set()
    assert await held == first_sid
    # And once that caller has finished with it, the ordinary rule returns: an
    # idle bridge is a candidate again, so the cap still binds.
    async with asyncio.timeout(_POOL_BACKSTOP_S):
        async with pool.session(other_sid) as other:
            assert other.session_id == other_sid
    assert first_sid not in pool.bridges, "the idle bridge outlived the cap"


@pytest.mark.asyncio
async def test_a_failed_open_leaves_no_reservation_behind(tmp_path, monkeypatch):
    """The handout is released on every exit, including the refusal path.

    A leaked reservation would make a bridge permanently unevictable, which at
    ``BRIDGE_COUNT`` turns one failed request into a pool that can only refuse.
    The refusal is taken twice here — once while the first session is parked (so
    the handout is held and released by a FAILING caller), once after it settles.
    """
    monkeypatch.setattr(module, "BRIDGE_COUNT", 1)
    pool = DesktopSessions(tmp_path)
    first_sid = await pool.create(str(tmp_path))
    other_sid = await pool.create(str(tmp_path))
    entered, release = threading.Event(), threading.Event()
    real_acquire = module.DesktopSessionBridge.acquire

    # ``read`` is the door's envelope (``session(read=...)``): the stub
    # accepts and FORWARDS it rather than swallowing it, so a caller parked
    # here is still the caller the route's own signature would have made.
    async def parked_acquire(self: Any, *, read: bool = False, **kwargs: Any) -> Any:
        if self.session_id == first_sid:
            entered.set()
            if not await asyncio.to_thread(release.wait, _POOL_BACKSTOP_S):
                raise AssertionError("the test never released the parked acquire")
        return await real_acquire(self, read=read, **kwargs)

    monkeypatch.setattr(module.DesktopSessionBridge, "acquire", parked_acquire)

    held = asyncio.create_task(_open_and_release(pool, first_sid))
    assert await asyncio.to_thread(entered.wait, _POOL_BACKSTOP_S)
    with pytest.raises(ValueError, match="Too many active desktop sessions"):
        await asyncio.wait_for(_open_and_release(pool, other_sid), _POOL_BACKSTOP_S)
    assert pool._handouts == {first_sid: 1}, "the refused caller kept its reservation"

    release.set()
    assert await held == first_sid
    assert pool._handouts == {}, "the reservations outlived their callers"


@pytest.mark.asyncio
async def test_a_refused_warm_open_leaves_no_reservation_behind(tmp_path):
    """The WARM refusal raises from inside the guarded block, and it used to strand.

    ``assert_admitting`` is asked on the warm path as well as the cold one, and it
    RAISES. A handout taken outside the guard would survive that raise, and a
    session whose bridge is permanently reserved can never be evicted — so at
    ``BRIDGE_COUNT`` the pool would reach a state where it can only refuse, which
    is a worse failure than the refusal itself. The mutation this catches is the
    reservation taken before the ``try`` (it was, until this test was written).
    """
    retiring = False
    pool = DesktopSessions(tmp_path, retiring=lambda: retiring)
    session_id = await pool.create(str(tmp_path))
    async with pool.session(session_id):
        pass  # resident, and users back to 0

    retiring = True
    with pytest.raises(module.DaemonRetiring):
        async with pool.session(session_id):
            pytest.fail("a latched daemon admitted an open")

    assert pool._handouts == {}, "the warm refusal stranded a reservation"
    assert pool._locate_flights == {}, "the refusal left a lookup flight behind"


@pytest.mark.asyncio
@pytest.mark.parametrize("review_required", [False, True], ids=["authority", "needs_review"])
async def test_the_command_and_answer_routes_carry_pending_refusals(
    tmp_path, monkeypatch, review_required: bool
):
    """A still-pending refusal reaches the desktop, on the route that refused.

    QA could not drive this cell at all before: the refusal crossed as a bare
    ``RuntimeError``, so the command route fell through the shared ladder to
    ``503 runtime_unreachable`` ("reconnect and reconcile before retrying") and
    the card route answered ``409 no longer pending`` — while the card was still
    parked. Both describe a different problem than the operator has, and neither
    carried the remedies the phone relay's 422 has always carried (agent review
    round 1 R1-2 = design D1 = UX U4 = QA Q1).

    The bridge's remote is a STUB here because this test is about the ROUTE's
    arm: what the ladder does with the category, and what the card route says
    about a card that is still parked. The refusal's real provenance — a live
    runtime this backend did not spawn — is covered end to end by
    ``tests/unit/session/runtime/test_approval_authority_seam.py``
    (``..._desktop_route_cannot_loosen_a_runtime_this_backend_did_not_start``),
    which drives these same two methods through a real ``AttachedSession``.
    """
    import os
    from typing import Any, cast

    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.config import ConfigManager
    from local_operator.harness.approval import OPERATOR_AUTHORITY_REQUIRED_NOTICE
    from local_operator.server.routes import capabilities, desktop_sessions
    from local_operator.server.utils.desktop_sessions import DesktopSessions
    from local_operator.session.errors import (
        ApprovalDetailReviewRequired,
        OperatorAuthorityRequired,
    )

    for name in list(os.environ):
        if name.startswith("CMUX_"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "authority-token")

    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(desktop_sessions.router)
    app.include_router(capabilities.router)
    sid = await pool.create(str(tmp_path))

    async def refuse(*_args: object, **_kwargs: object) -> None:
        raise OperatorAuthorityRequired()

    async def refuse_gate(*_args: object, **_kwargs: object) -> None:
        if review_required:
            raise ApprovalDetailReviewRequired()
        await refuse()

    async def noop(*_args: object, **_kwargs: object) -> None:
        return None

    class RefusingRemote(SimpleNamespace):
        """A remote that refuses the two authority-increasing methods.

        Everything else it is asked for answers with an inert coroutine: the
        bridge touches a long tail of its surface around a command (watch
        leases, disposal, guarding), and listing that tail here would make this
        test fail every time the bridge learns a new one. What is UNDER test is
        the route's arm, so only the two methods that produce the refusal are
        anything in particular.
        """

        def __getattr__(self, name: str) -> Any:
            if name.startswith("_"):
                raise AttributeError(name)

            async def inert(*_args: object, **_kwargs: object) -> None:
                return None

            return inert

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": "Bearer authority-token"},
        ) as client:
            async with pool.session(sid) as bridge:
                bridge.remote = cast(
                    Any,
                    RefusingRemote(
                        is_cold=False,
                        frontend_state=SimpleNamespace(epoch="epoch-1"),
                        bind_runtime=noop,
                        route_shared_slash=refuse,
                        answer_gate=refuse_gate,
                    ),
                )
                command = await client.post(
                    f"/v1/desktop/sessions/{sid}/commands",
                    json={
                        "request_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                        "command": "approvals",
                        "args": "auto",
                    },
                )
                assert command.status_code == 422, command.text
                body = command.json()
                assert body["detail"]["code"] == "operator_authority_required", body
                assert body["detail"]["text"] == OPERATOR_AUTHORITY_REQUIRED_NOTICE, body

                answer = await settled_answer(
                    app,
                    sid,
                    await client.post(
                        f"/v1/desktop/sessions/{sid}/answers",
                        json={
                            "request_id": "deadbeefdeadbeef",
                            "approved": True,
                            # The route compares the answer's epoch with the
                            # session's, so the refusal is reached only for an answer
                            # to the CURRENT owner.
                            "epoch": "epoch-1",
                        },
                    ),
                )
                # BOTH halves in one request: the card route must not swallow the
                # refusal as "no longer pending".
                assert answer.status_code == 422, answer.text
                detail = answer.json()["detail"]
                if review_required:
                    assert detail["code"] == "approval_detail_review_required", detail
                    prompt = "Review the full details in the terminal before approving."
                    assert detail["text"] == prompt, detail
                else:
                    assert detail["code"] == "operator_authority_required", detail
                    assert detail["text"] == OPERATOR_AUTHORITY_REQUIRED_NOTICE, detail
                assert detail["still_pending"] is True, detail
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_a_served_warm_whose_runtime_exited_cleanly_does_not_pace_the_next(
    tmp_path, monkeypatch
):
    """B-F1: a SUCCESSFUL warm must not charge the next cold period 30 s.

    The idle drain reaps a warmed runtime seconds after the user looks away, and
    switching back inside the pace used to wait out its remainder cold (26.2-26.8 s
    p95 watch->live, reproduced over real ``serve``). The runtime that served the
    last warm is gone and withdrew its boot record, which only a clean exit does,
    so the next intent engages at once. The crash-loop pin above
    (``test_a_runtime_that_boots_then_dies_is_paced_not_respawned_each_beat``) is
    the other half: an unknown pid, a live pid, or a surviving boot record keeps
    the pace.
    """
    attempts: list[bool] = []
    now = 100.0
    exited_cleanly = {"value": True}

    def clock() -> float:
        return now

    class BoundClient:
        connected = True

        def close(self) -> None:
            pass

        async def desktop_watch(self, *, visible: bool, can_notify: bool) -> None:
            pass

    async def serve(*, foreground: bool = True) -> None:
        attempts.append(foreground)
        remote._client = BoundClient()  # type: ignore[assignment]
        remote._ready_for_events = True
        remote._runtime_pid = 424242

    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(module, "_LEASE_WARM_POLL_S", 0.01, raising=False)
    monkeypatch.setattr(
        module.DesktopSessionBridge,
        "_served_runtime_exited_cleanly",
        lambda self: self.warm_served_pid == 424242 and exited_cleanly["value"],
    )
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        remote = bridge.remote
        monkeypatch.setattr(remote, "_ensure_bound", serve)
        watcher = bridge.subscribe()
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        await _until(lambda: attempts == [False], why="the first warm never ran")
        await _until(lambda: bridge.warm_served, why="the served warm was not recorded")
        assert bridge.warm_served_pid == 424242

        # The drain reaps it; the viewer is cold again with the lease still live
        # and the clock still inside the 30 s pace.
        remote._client = None
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        await _until(
            lambda: attempts == [False, False],
            why="a clean exit still charged the next cold period its pace",
        )

        # The crash-shaped exit (boot record left behind) keeps the pace.
        exited_cleanly["value"] = False
        remote._client = None
        for _ in range(3):
            await bridge.watch(watcher.id, visible=True, can_notify=True)
            await asyncio.sleep(0.05)
        assert attempts == [False, False], "an unclean exit was re-spawned inside the pace"
    await pool.close()


@pytest.mark.asyncio
async def test_the_snapshot_does_not_wait_on_a_contended_attention_store(tmp_path, monkeypatch):
    """B-F6: a writer holding ``attention.db`` must not hold a conversation open.

    The store is a rollback journal shared by every session on the machine, and
    a read rides out up to ~10.8 s of lock. The snapshot answers from the last
    known receipt state inside ``ATTENTION_SNAPSHOT_WAIT_S`` and the refresh
    publishes an ``attention`` frame when it lands.
    """
    release = threading.Event()
    real_state = module.AttentionStore.state

    def slow_state(self, conversation):
        release.wait(10)
        return real_state(self, conversation)

    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    monkeypatch.setattr(module.AttentionStore, "state", slow_state)
    async with pool.session(sid, read=True) as bridge:
        watcher = bridge.subscribe()
        started = time.monotonic()
        snapshot = await bridge.snapshot()
        elapsed = time.monotonic() - started
        assert elapsed < 0.3, f"the snapshot waited {elapsed:.2f}s on attention.db"
        assert snapshot["payload"]["frontend"]["snapshot"]["session_id"] == sid

        release.set()
        await _until(
            lambda: any(
                item is not None and item[0]["type"] == "attention"
                for item in list(watcher.queue._queue)  # type: ignore[attr-defined]
            ),
            why="the late attention read was never published",
        )
    await pool.close()


@pytest.mark.asyncio
async def test_the_served_runtime_probe_memoises_only_a_final_verdict(tmp_path, monkeypatch):
    """N1 (review round 1): the exit probe is not re-run every pacing pass.

    The probe sits inside ``_lease_warm_loop`` (a worker thread plus a ``ps``
    fork), so a final verdict for a served pid, clean or not, is asked once.
    A pid that is still ALIVE is not a verdict (``None``): that runtime can
    still exit cleanly, which must then drop the pace, so it is re-asked.
    """
    attempts: list[bool] = []
    verdicts: list[bool | None] = [None, None, False]
    probes: list[int | None] = []

    class BoundClient:
        connected = True

        def close(self) -> None:
            pass

        async def desktop_watch(self, *, visible: bool, can_notify: bool) -> None:
            pass

    async def serve(*, foreground: bool = True) -> None:
        attempts.append(foreground)
        remote._client = BoundClient()  # type: ignore[assignment]
        remote._ready_for_events = True
        remote._runtime_pid = 424242

    def probe(self) -> bool | None:
        probes.append(self.warm_served_pid)
        return verdicts[min(len(probes), len(verdicts)) - 1]

    monkeypatch.setattr(module, "_LEASE_WARM_POLL_S", 0.01, raising=False)
    monkeypatch.setattr(module.DesktopSessionBridge, "_served_runtime_exited_cleanly", probe)
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        assert bridge.remote is not None
        remote = bridge.remote
        monkeypatch.setattr(remote, "_ensure_bound", serve)
        watcher = bridge.subscribe()
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        await _until(lambda: bridge.warm_served, why="the served warm was not recorded")

        # Cold again inside the pace: the live answers are re-asked, and the
        # final "not clean" one is asked once however many passes follow.
        remote._client = None
        await bridge.watch(watcher.id, visible=True, can_notify=True)
        await _until(lambda: len(probes) >= 3, why="a live verdict was memoised")
        for _ in range(10):
            await asyncio.sleep(0.02)
        assert probes == [424242, 424242, 424242], "a final verdict was probed again"
        assert attempts == [False], "an unclean exit was re-spawned inside the pace"
    await pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trigger", "shipped"),
    [
        pytest.param(
            RuntimeRetiring.BUILD,
            "This session is switching to a newer build; the one it loaded is gone from "
            "disk. The message was not admitted — send it again once the new build is up.",
            id="build",
        ),
        pytest.param(
            RuntimeRetiring.SIGNAL,
            "This session was signalled to stop; it will not start a new turn. "
            "The message was not admitted — send it again once the session is running "
            "again.",
            id="signal",
        ),
    ],
)
async def test_a_retiring_refusal_answers_its_code_on_the_message_route(
    tmp_path, monkeypatch, trigger, shipped
) -> None:
    """The category a client has to be able to key on, over the REAL route.

    ``RuntimeRetiring`` is a ``ValueError`` (``errors.py``), so it landed in the
    409 arm of the shared ladder and — never having been listed there — fell to
    its last line, ``HTTPException(409, str(error))``: a PLAIN STRING detail.
    Every other refusal in that arm carries ``{code, message}``, and the design of
    record read THIS one the same way (``docs/design-ownerless-session-attach.md``
    §1.6/F5, §6 U1: *the routes already answer 409 with* ``{code, message}``), so a
    renderer written against it could not fire: the app's ``runtime_retiring``
    branch keys on ``detail.code``, which was nowhere in the body. The message was
    provably NOT admitted, which is the whole reason the distinction matters — a
    held draft in the composer rather than a retried id.

    Driven through ``POST /messages`` with the bridge's remote a STUB that raises
    the real category, because the subject is the ROUTE's arm: the refusal's real
    provenance — a draining runtime raising it from ``_retiring_refusal`` — is
    covered in ``tests/unit/session/runtime/test_serving_drain.py``. The trigger is
    parametrised because the sentence is composed per departure and the route must
    carry whichever one it was handed: ``shipped`` is that sentence, pinned
    verbatim, since it is copy the two repositories share and the shipping app
    paints it straight from this field.
    """
    for name in list(os.environ):
        if name.startswith("CMUX_"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "[redacted]")

    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(desktop_sessions.router)
    app.include_router(capabilities.router)
    sid = await pool.create(str(tmp_path))

    refusal = RuntimeRetiring(trigger=trigger)

    async def retire(*_args: object, **_kwargs: object) -> None:
        raise refusal

    class RetiringRemote(SimpleNamespace):
        """A remote whose admission is refused by a session that is leaving.

        Only ``admit_prompt`` is anything in particular — it is the method the
        owner-side drain refuses — and everything else answers with an inert
        coroutine, so this test does not have to be revisited every time the
        bridge touches one more member of its remote's surface.
        """

        def __getattr__(self, name: str) -> Any:
            if name.startswith("_"):
                raise AttributeError(name)

            async def inert(*_args: object, **_kwargs: object) -> None:
                return None

            return inert

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": "Bearer [redacted]"},
        ) as client:
            async with pool.session(sid) as bridge:
                bridge.remote = cast(
                    Any,
                    RetiringRemote(
                        is_cold=False,
                        frontend_state=SimpleNamespace(epoch="epoch-1"),
                        admit_prompt=retire,
                    ),
                )
                response = await client.post(
                    f"/v1/desktop/sessions/{sid}/messages",
                    json={
                        "request_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                        "text": "does this reach the successor?",
                        "mode": "prompt",
                    },
                )
    finally:
        await pool.close()

    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert isinstance(detail, dict), detail
    assert detail["code"] == "runtime_retiring", detail
    # The category's OWN sentence, never one this route composed, and
    # character-for-character the text the bare-string arm answered with — which
    # is what makes the object additive for a client that reads `detail` as a
    # string: it loses nothing it was reading before.
    assert detail["text"] == str(refusal), detail
    assert detail["text"] == shipped, detail


# --- the scoped, paged catalogue: the wire contract --------------------------


def _bound_session(
    root: Path,
    session_id: str,
    *,
    team: str = "",
    agent: str = "",
    created: float = 1_000.0,
) -> Path:
    """A visible conversation carrying the binding the sidebar groups it by.

    Through the REAL writer (``write_session_attachment``), because the binding
    census reads what a session actually stores: a hand-written file could agree
    with a wrong reader. ``created`` is stamped through ``created_at.json``
    rather than left to ``st_birthtime``, which is macOS-only -- an order asserted
    from the fallback would pass here and collapse to the id tie-break in CI.
    """
    from local_operator.resume import write_session_attachment
    from local_operator.session.creation import ensure_session_created_at

    directory = root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    ensure_session_created_at(directory, created)
    (directory / "transcript.jsonl").write_text("{}\n", encoding="utf-8")
    if team or agent:
        write_session_attachment(directory, team=team, agent=agent, goal="")
    return directory


def _ids(answer: Any) -> list[str]:
    return [row["id"] for row in answer.json()["result"]["sessions"]]


def _scoped(page: int = 2, name: str = "lopdev", kind: str = "team") -> str:
    return f"/v1/desktop/sessions?limit={page}&scope_kind={kind}&scope_name={name}"


@pytest.mark.asyncio
async def test_a_request_without_the_paging_parameters_is_answered_as_before(draft_api) -> None:
    """The compatibility promise, asserted against the listing it promises to keep.

    A request that sends none of the new parameters must answer with the same
    page, in the same order, that this route has always returned -- and the
    authority for "the same page" is ``load_catalog``, which every other surface
    (the TUI picker, the phone listing) shares and which the scan-cost tests pin
    independently. The four new fields are PRESENT and at their defaults, which is
    the half a client reads: it must be able to tell "this answer is not paged"
    from "this server is too old to page it".
    """
    from local_operator.session.catalog import load_catalog

    client, root = draft_api
    for index in range(2):
        _bound_session(root, f"chat{index:07d}", team="lopdev", created=1_000.0 + index)

    answer = await client.get("/v1/desktop/sessions?limit=3")

    assert answer.status_code == 200, answer.text
    result = answer.json()["result"]
    # The KEY SET, not its order: the four additions are the only difference and
    # they are all at their defaults, but no client may rely on the ORDER of a
    # JSON object -- asserting it would fail the first time a field is moved for
    # an unrelated reason, and the compatibility claim here is about fields.
    assert set(result) == {
        "sessions",
        "truncated",
        "limit",
        "degraded",
        "next_cursor",
        "cursor_missing",
        "scope",
        "counts",
        # Additive and one-shot: None unless a delegated-retention sweep has
        # removed something this store has not yet announced.
        "delegated_cleanup_notice",
    }
    assert result["delegated_cleanup_notice"] is None
    assert result["next_cursor"] is None
    assert result["cursor_missing"] is False
    assert result["scope"] is None
    assert result["counts"] is None
    assert result["truncated"] is False
    assert result["limit"] == 3
    assert result["degraded"] == []
    assert [row["id"] for row in result["sessions"]] == [
        entry.id for entry in load_catalog(root, limit=3)
    ]


@pytest.mark.asyncio
async def test_no_counts_and_no_cursor_without_the_flags(draft_api) -> None:
    """The opt-in half: neither new answer may arrive unasked for.

    ``counts`` costs one ``attachment.json`` read per visible session, so a client
    that does not draw counts must not pay it -- and ``next_cursor`` on a request
    that holds no cursor is a position for a walk nobody started.
    """
    client, root = draft_api
    for index in range(4):
        _bound_session(root, f"chat{index:07d}", team="lopdev", created=1_000.0 + index)

    answer = await client.get("/v1/desktop/sessions?limit=4")

    result = answer.json()["result"]
    assert result["counts"] is None
    assert result["truncated"] is False
    assert result["next_cursor"] is None


@pytest.mark.asyncio
async def test_the_cursor_is_minted_exactly_when_the_listing_holds_more(draft_api) -> None:
    """``(next_cursor is not None) == truncated``, on both sides of the boundary.

    The head page is a scope too (the chat region's tail pages it), so the same
    invariant has to hold for a request that named no scope.
    """
    client, root = draft_api
    for index in range(4):
        _bound_session(root, f"chat{index:07d}", created=1_000.0 + index)

    short = await client.get("/v1/desktop/sessions?limit=2")
    whole = await client.get("/v1/desktop/sessions?limit=4")

    short_result = short.json()["result"]
    whole_result = whole.json()["result"]
    assert short_result["truncated"] is True
    assert short_result["next_cursor"] is not None
    assert (short_result["next_cursor"] is not None) == short_result["truncated"]
    assert whole_result["truncated"] is False
    assert whole_result["next_cursor"] is None
    assert (whole_result["next_cursor"] is not None) == whole_result["truncated"]


@pytest.mark.asyncio
async def test_a_scoped_page_holds_only_that_groups_rows_and_echoes_the_scope(draft_api) -> None:
    """One group's top N, and the answer says which group it is.

    The echo is not decoration: a page can land after the operator collapsed the
    group that asked for it, so the client has to attribute an answer to the
    request that produced it from the answer itself rather than from the ordering
    of its own promises.
    """
    client, root = draft_api
    for index in range(3):
        _bound_session(root, f"lop{index:07d}", team="lopdev", created=5_000.0 + index)
    for index in range(3):
        _bound_session(root, f"min{index:07d}", team="minervadev", created=9_000.0 + index)
    _bound_session(root, f"solo{0:07d}", agent="reviewer", created=9_500.0)

    page = await client.get(_scoped(page=10))
    agents = await client.get(_scoped(page=10, name="reviewer", kind="agent"))

    assert page.status_code == 200, page.text
    assert page.json()["result"]["scope"] == {"kind": "team", "name": "lopdev"}
    assert _ids(page) == [f"lop{index:07d}" for index in reversed(range(3))]
    assert agents.json()["result"]["scope"] == {"kind": "agent", "name": "reviewer"}
    assert _ids(agents) == ["solo0000000"]


@pytest.mark.asyncio
async def test_an_agent_scope_excludes_a_team_attached_session(draft_api) -> None:
    """The ``not team`` half of the renderer's grouping rule, on the wire.

    A session can carry both names, and the sidebar draws it under the TEAM only.
    Without that half it would also appear in an agent group the UI never renders
    it in -- a row in the wrong place, which is worse than a missing one.
    """
    client, root = draft_api
    _bound_session(root, "bothteam0001", team="lopdev", agent="reviewer")
    _bound_session(root, "soloagent001", agent="reviewer")

    answer = await client.get(_scoped(name="reviewer", kind="agent"))

    assert _ids(answer) == ["soloagent001"]


@pytest.mark.asyncio
async def test_an_unknown_scope_name_is_an_empty_page_not_a_404(draft_api) -> None:
    """A team with no conversations is a legitimate state.

    The name is deliberately NOT validated against the live team/profile registry:
    the operator renames and deletes teams, and their sessions' ``attachment.json``
    keeps the name it was written under, so a registry check would 404 the very
    conversations that still exist.
    """
    client, root = draft_api
    _bound_session(root, "bound0000001", team="lopdev")

    answer = await client.get(f"{_scoped(name='deleted-team', page=50)}&with_counts=true")

    assert answer.status_code == 200, answer.text
    result = answer.json()["result"]
    assert result["sessions"] == []
    assert result["truncated"] is False
    assert result["next_cursor"] is None
    assert result["counts"]["scopes"] == [
        {"kind": "team", "name": "lopdev", "total": 1, "active": 0}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "code"),
    [
        ("scope_kind=team", "scope_name_required"),
        ("scope_name=lopdev", "scope_kind_required"),
        ("scope_kind=pod&scope_name=lopdev", "scope_kind_unknown"),
        (f"scope_kind=team&scope_name={'n' * 65}", "scope_name_too_long"),
        # An unknown ORDER is refused by name too: the framework ignores a
        # query parameter the handler does not know how to answer, so a
        # silently-served rank order would be an ordering the client did not
        # ask for and could not detect.
        ("sort=sideways", "sort_unknown"),
    ],
)
async def test_a_bad_scope_is_refused_by_name(draft_api, query: str, code: str) -> None:
    """Every malformed scope is a 422 that NAMES the offending half.

    A half-scope is a client bug rather than an empty listing: answering it with
    the whole catalogue would draw every team's rows under one team. The names are
    part of the contract a client branches on, so renaming one is a wire break and
    this is where that shows up.
    """
    client, _root = draft_api

    answer = await client.get(f"/v1/desktop/sessions?limit=5&{query}")

    assert answer.status_code == 422, answer.text
    detail = answer.json()["detail"]
    assert detail["code"] == code, detail
    # E2a: the refusal is the message envelope; `text` carries the sentence
    # that used to ride `message` (machine codes stay verbatim as `code`).
    assert isinstance(detail["text"], str) and detail["text"]
    # Nothing about the store leaked into the refusal, and no scope can be
    # applied to a name the route would not accept.
    assert "sessions" not in answer.text


@pytest.mark.asyncio
async def test_the_activity_sort_carries_the_just_used_conversation(draft_api) -> None:
    """The regression this parameter exists for, at the route that serves it.

    A store whose cold population is a wake band: without ``sort`` the
    conversation the reader just used sorts past the page (the rank order puts
    every wake-bearing row first), and with ``sort=activity`` it leads the
    head -- which is what keeps it inside the sidebar's first fetch on the
    operator's own store. The default answer is asserted UNCHANGED in the same
    test, because the compatibility promise is the other half of the fix.
    """
    from local_operator.wakes import store as wakes_store

    client, root = draft_api
    for index in range(10):
        row = _bound_session(root, f"sched{index:08d}", created=500.0 + index)
        # The activity clock is the TRANSCRIPT's mtime, and ``_bound_session``
        # leaves it at "now" -- which would model a freshly-touched scheduled
        # conversation, not an old one. Backdate it to the row's own creation,
        # exactly as the bin-promptness scenes backdate their subjects.
        os.utime(row / "transcript.jsonl", (500.0 + index, 500.0 + index))
        wakes_store.write_entry(
            root,
            row.name,
            cwd=str(root),
            schedules=[
                {
                    "kind": "wake",
                    "id": f"wake-{row.name}",
                    "next_due_at": 4_000_000_000_000,
                    "prompt": "Resume.",
                }
            ],
        )
    subject = _bound_session(root, "subject00001", created=900.0)
    os.utime(subject / "transcript.jsonl", (1_500.0, 1_500.0))

    rank_answer = await client.get("/v1/desktop/sessions?limit=10")
    activity_answer = await client.get("/v1/desktop/sessions?limit=10&sort=activity")

    assert rank_answer.status_code == 200, rank_answer.text
    assert activity_answer.status_code == 200, activity_answer.text
    assert "subject00001" not in _ids(rank_answer)
    assert _ids(activity_answer)[0] == "subject00001"


@pytest.mark.asyncio
async def test_an_unread_backlog_does_not_hold_page_one_against_todays_chats(draft_api) -> None:
    """local-operator-ui#2069 Q3, at the route the sidebar actually reads.

    The operator's shape: more unread completions than ``limit`` (here 60,
    all stamped 45h+ ago) plus today's idle chats (20). The v2 key led with
    every ``active`` row, so page 1 was 50 old unread rows and today's chats
    arrived on page 2 -- drawn ABOVE rows already on screen. The v3 key leads
    with running rows only, so page 1 is chronological: all 20 of today's
    chats, then the newest 30 unread, and page 2 continues strictly older.
    The capability advertises the narrowed order as ``session_catalogue_sort``
    2 so a client can tell the two daemons apart.
    """
    from local_operator.session.attention import AttentionStore

    client, root = draft_api
    now = time.time()
    attention = AttentionStore(root / "attention.db")
    for index in range(60):
        row = _bound_session(root, f"unread{index:06d}", created=now - 200_000.0)
        stamp = now - 45 * 3600.0 - index * 60.0
        os.utime(row / "transcript.jsonl", (stamp, stamp))
        attention.publish(
            f"session/{row.name}", str(uuid.uuid4()), f"anchor-{row.name}", "complete"
        )
    for index in range(20):
        row = _bound_session(root, f"today{index:07d}", created=now - 7_200.0)
        stamp = now - index * 300.0
        os.utime(row / "transcript.jsonl", (stamp, stamp))

    first = await client.get("/v1/desktop/sessions?sort=activity&limit=50")
    assert first.status_code == 200, first.text
    first_result = first.json()["result"]
    first_ids = _ids(first)
    second = await client.get(
        "/v1/desktop/sessions?sort=activity&limit=50&cursor=" + first_result["next_cursor"]
    )
    assert second.status_code == 200, second.text
    second_ids = _ids(second)

    # The precondition, read back from the wire: the backlog really is active.
    by_id = {row["id"]: row for row in first_result["sessions"]}
    # ``active`` is what led the v2 key; it is still True on every backlog row
    # (the census and the row's own fact are unchanged), only the order moved.
    assert all(by_id[f"unread{index:06d}"]["active"] is True for index in range(30))
    assert all(by_id[f"today{index:07d}"]["active"] is False for index in range(20))
    assert first_ids[:20] == [f"today{index:07d}" for index in range(20)]
    assert first_ids[20:] == [f"unread{index:06d}" for index in range(30)]
    assert second_ids == [f"unread{index:06d}" for index in range(30, 60)]
    assert second.json()["result"]["cursor_missing"] is False

    features = (await client.get("/v1/capabilities")).json()["result"]["features"]
    assert features["session_catalogue_sort"] == 2


@pytest.mark.asyncio
async def test_a_scope_name_at_the_bound_is_accepted(draft_api) -> None:
    """64 characters is the bound the profile and team registries use."""
    client, root = draft_api
    longest = "n" * 64
    _bound_session(root, "bound0000001", team=longest)

    answer = await client.get(_scoped(name=longest, page=5))

    assert answer.status_code == 200, answer.text
    assert _ids(answer) == ["bound0000001"]


@pytest.mark.asyncio
@pytest.mark.parametrize("token", ["not a token at all", "e30", "a" * 300])
async def test_an_unusable_cursor_is_answered_with_the_first_page(draft_api, token: str) -> None:
    """Never an error: the remedy for a lost place is "re-read from the top".

    This mirrors ``HistoryPage.cursor_missing`` exactly, including the reasoning:
    a client whose token is unusable must be able to tell that apart from a store
    that moved, and must not be handed a 4xx it can do nothing with.
    """
    from urllib.parse import quote

    client, root = draft_api
    for index in range(4):
        _bound_session(root, f"chat{index:07d}", team="lopdev", created=1_000.0 + index)

    answer = await client.get(f"{_scoped()}&cursor={quote(token, safe='')}")

    assert answer.status_code == 200, answer.text
    result = answer.json()["result"]
    assert result["cursor_missing"] is True
    assert _ids(answer) == ["chat0000003", "chat0000002"]


@pytest.mark.asyncio
async def test_a_cursor_minted_for_another_scope_is_answered_as_a_first_page(draft_api) -> None:
    """A foreign position is refused rather than applied to a different list.

    The scope is part of the token, so resuming one team's list from another
    team's position would silently serve rows the scope does not contain --
    worse than re-reading from the top, which is why the answer is the scope's
    first page with the flag raised rather than a stricter slice.
    """
    from urllib.parse import quote

    client, root = draft_api
    for index in range(4):
        _bound_session(root, f"lop{index:07d}", team="lopdev", created=5_000.0 + index)
    for index in range(4):
        _bound_session(root, f"min{index:07d}", team="minervadev", created=1_000.0 + index)

    other = await client.get(_scoped(name="minervadev"))
    other_cursor = other.json()["result"]["next_cursor"]
    assert other_cursor is not None

    answer = await client.get(f"{_scoped()}&cursor={quote(other_cursor, safe='')}")

    result = answer.json()["result"]
    assert result["cursor_missing"] is True
    assert _ids(answer) == ["lop0000003", "lop0000002"]


@pytest.mark.asyncio
async def test_a_cursor_walk_covers_a_scope_exactly_once(draft_api) -> None:
    """E4 at the route: a walk to exhaustion returns the scope's ids, once each.

    Seven conversations at two per page is four pages, so the walk exercises a
    middle page and a last page as well as the first. The two properties are
    asserted together: no duplicate, no gap, and the invariant that ties
    ``next_cursor`` to ``truncated`` on EVERY answer rather than only on the last.
    """
    from urllib.parse import quote

    client, root = draft_api
    for index in range(7):
        _bound_session(root, f"lop{index:07d}", team="lopdev", created=1_000.0 + index)
    for index in range(3):
        _bound_session(root, f"min{index:07d}", team="minervadev", created=2_000.0 + index)

    seen: list[str] = []
    cursor: str | None = None
    pages = 0
    while True:
        query = _scoped()
        if cursor is not None:
            query += f"&cursor={quote(cursor, safe='')}"
        answer = await client.get(query)
        assert answer.status_code == 200, answer.text
        result = answer.json()["result"]
        assert result["scope"] == {"kind": "team", "name": "lopdev"}
        assert (result["next_cursor"] is not None) == result["truncated"]
        seen += _ids(answer)
        pages += 1
        assert pages < 10, "a walk that does not terminate is the failure this pins"
        cursor = result["next_cursor"]
        if cursor is None:
            break

    assert pages == 4, pages
    assert seen == [f"lop{index:07d}" for index in reversed(range(7))], seen
    assert len(set(seen)) == len(seen), "a walk must not serve a row twice"


@pytest.mark.asyncio
async def test_with_counts_reports_the_groups_and_the_unbound_population(draft_api) -> None:
    """The census a collapsed row's badge is drawn from.

    ``unbound`` is its own number rather than a ``scopes`` entry: a session with no
    binding belongs to no group, and folding it into one would invent a group the
    renderer never draws.
    """
    client, root = draft_api
    for index in range(3):
        _bound_session(root, f"lop{index:07d}", team="lopdev", created=1_000.0 + index)
    for index in range(2):
        _bound_session(root, f"min{index:07d}", team="minervadev", created=2_000.0 + index)
    _bound_session(root, "unbound00001", created=3_000.0)

    answer = await client.get(
        "/v1/desktop/sessions?limit=2&with_counts=true&scope_kind=team&scope_name=lopdev"
    )

    assert answer.status_code == 200, answer.text
    counts = answer.json()["result"]["counts"]
    assert counts["total"] == 6
    assert counts["unbound"] == 1
    # Descending size, then kind, then name -- the order two reads of one store
    # cannot disagree about.
    assert counts["scopes"] == [
        {"kind": "team", "name": "lopdev", "total": 3, "active": 0},
        {"kind": "team", "name": "minervadev", "total": 2, "active": 0},
    ]
    # The PAGE is still the scope's two newest, and the counts describe the whole
    # listing rather than the page.
    assert _ids(answer) == ["lop0000002", "lop0000001"]


@pytest.mark.asyncio
async def test_the_census_counts_only_the_rows_the_panel_can_draw(draft_api) -> None:
    """``counts`` describes the population a default list shows: not archived rows.

    The defect this whole change answers was a NUMBER that disagreed with the rows
    beside it, and an archived row is one no default list draws -- the sidebar
    filters them out of every list it renders -- so a badge that counted them
    would invite a person into a group whose every row is hidden. The rows
    themselves still obey the request: ``include_archived=true`` carries them, and
    the counts do not move.
    """
    from local_operator.session.archived import set_archived

    client, root = draft_api
    _bound_session(root, "live0000001", team="lopdev", created=1_000.0)
    _bound_session(root, "gone0000001", team="lopdev", created=2_000.0)
    _bound_session(root, "gone0000002", team="lopdev", created=3_000.0)
    _bound_session(root, "unbound00001", created=4_000.0)
    assert set_archived(root, "gone0000001", True) is True
    assert set_archived(root, "gone0000002", True) is True

    answer = await client.get(f"{_scoped(page=10)}&include_archived=true&with_counts=true")

    assert answer.status_code == 200, answer.text
    result = answer.json()["result"]
    # The ROWS are what the request asked for: the group's live row and its two
    # archived ones, which are exactly what ``include_archived`` governs.
    assert sorted(_ids(answer)) == ["gone0000001", "gone0000002", "live0000001"]
    # The CENSUS is the population the panel can draw: the live row of the group
    # plus the one live unbound row. ``active`` rides the same filtered loop, so a
    # population change cannot move one number and leave the other behind.
    counts = result["counts"]
    assert counts["total"] == 2
    assert counts["unbound"] == 1
    assert counts["scopes"] == [
        {"kind": "team", "name": "lopdev", "total": 1, "active": 0},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, 501])
async def test_the_route_refuses_a_limit_outside_its_bounds(draft_api, limit: int) -> None:
    """The page bound itself, which had no coverage on this route.

    ``le=500`` is load-bearing beyond this route: the TUI sidebar and the phone
    listing ask for large pages, and the pinned off-page resolution is written
    against a page that can hold them. A client that asks for more is refused
    rather than silently clamped, so its own accounting of what it holds stays
    true.
    """
    client, _root = draft_api

    answer = await client.get(f"/v1/desktop/sessions?limit={limit}")

    assert answer.status_code == 422, answer.text


@pytest.mark.asyncio
async def test_the_paging_capability_is_published_beside_untouched_neighbours(draft_api) -> None:
    """The key a client gates on, and the two it must NOT read as bumped.

    ``session_catalogue`` and ``session_pins`` stay where they are: no row changes
    shape, and the only thing a client needs to know is whether the daemon
    understands the new parameters -- which a version bump of a working surface
    could not answer on its own.
    """
    client, _root = draft_api

    features = (await client.get("/v1/capabilities")).json()["result"]["features"]

    assert features["session_catalogue_page"] == 1
    assert features["session_catalogue"] == 3
    assert features["session_pins"] == 1


# ---------------------------------------------------------------------------
# GET /v1/desktop/sessions/{session_id}/checkpoints — the checkpoint rail
# ---------------------------------------------------------------------------

CHECKPOINT_SID = "aaaabbbb0001"


async def _seed_checkpoint_session(root: Path) -> tuple[str, str]:
    """One run in a canonical session: start, user, answer, completion marker.

    Written through the real ``Transcript`` writer, in the order the runtime
    writes it — ``attention_started`` lands BEFORE its user row (S3 note 1) —
    so the derivation is exercised on the wire shape rather than a convenient
    one. Returns the (user, assistant) entry ids.
    """
    from local_operator.harness.types import Message
    from local_operator.session.transcript import Transcript

    session = root / "sessions" / CHECKPOINT_SID
    session.mkdir(parents=True, exist_ok=True)
    (session / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(root)}))
    transcript = Transcript(session)
    token = "token-for-the-route-test"
    await transcript.append_custom(
        "attention_started",
        {"conversation_id": f"session/{CHECKPOINT_SID}", "token": token},
    )
    user_entry = await transcript.append_message(Message.user("what changed today?"))
    answer_entry = await transcript.append_message(Message.assistant("Three things changed."))
    await transcript.append_custom(
        "completion_attention",
        {
            "conversation_id": f"session/{CHECKPOINT_SID}",
            "token": token,
            "anchor": answer_entry.id,
            "kind": "complete",
        },
    )
    return user_entry.id, answer_entry.id


@pytest.mark.asyncio
async def test_checkpoints_route_serves_the_manifest_over_http(draft_api) -> None:
    """The whole rail path on the wire: auth, the cold build, then the manifest.

    Driven over real HTTP through the app rather than a direct adapter call,
    because what the renderer consumes is the ROUTE — its auth gate, its
    response model and the state machine the poll loop reads. The build itself
    is asynchronous by design (a 272 MB journal scans for ~22 s, S1), so the
    first answer may be ``building``; this test polls the way the renderer
    will, with a real-clock deadline rather than a fixed sleep.
    """
    client, root = draft_api
    user_id, answer_id = await _seed_checkpoint_session(root)
    ti._reset_for_tests()
    path = f"/v1/desktop/sessions/{CHECKPOINT_SID}/checkpoints"

    denied = await client.get(path, headers={"Authorization": "Bearer wrong"})
    assert denied.status_code == 401

    deadline = time.monotonic() + 60.0
    while True:
        response = await client.get(path)
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        if result["index"]["state"] == "ready":
            break
        assert result["index"]["state"] == "building", result
        assert time.monotonic() < deadline, result
        await asyncio.sleep(0.02)

    checkpoints = result["checkpoints"]
    assert [(c["kind"], c["id"]) for c in checkpoints] == [
        ("user", user_id),
        ("completion", answer_id),
    ]
    user, completion = checkpoints
    assert user["turn"] == 1 and completion["turn"] == 1
    assert user["seq"] < completion["seq"]
    assert user["outcome"] is None
    assert completion["outcome"] == "complete"
    assert completion["naming"]["state"] == "pending"
    assert isinstance(result["index"].get("built_at"), float)

    # The side effect, under the ISOLATED root: the derive-cache was written to
    # this test's config dir and nowhere else.
    assert ti.index_path(root, CHECKPOINT_SID).is_file()


@pytest.mark.asyncio
async def test_checkpoints_route_missing_journal_and_bad_ids(draft_api) -> None:
    """A journal-less session is an empty READY manifest; bad ids are 404s.

    The empty manifest is the same answer ``history`` gives a draft: there is
    nothing to derive from, so the rail renders nothing — and a 404 would tell
    the pane its conversation does not exist when it plainly does.
    """
    client, root = draft_api
    ti._reset_for_tests()
    session = root / "sessions" / "ccccdddd0002"
    session.mkdir(parents=True, exist_ok=True)
    (session / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(root)}))

    response = await client.get("/v1/desktop/sessions/ccccdddd0002/checkpoints")
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["index"]["state"] == "ready"
    assert result["checkpoints"] == []

    # Malformed shape (the pool's id contract) and a well-formed unknown id are
    # both the shared 404, exactly as every other session route answers them.
    for bad in ("0123456789AB", "ffffffff9999"):
        response = await client.get(f"/v1/desktop/sessions/{bad}/checkpoints")
        assert response.status_code == 404, response.text


@pytest.mark.asyncio
async def test_checkpoints_adapter_answers_unsupported_for_a_peer(tmp_path) -> None:
    """A peer conversation has no local journal: v1 says so cleanly (D4).

    The branch is one line, and this pins its CONTRACT — ``unsupported`` with
    an empty list, never an error — without standing up a mesh fixture, by
    calling the adapter on the minimal state it reads.
    """
    bridge = SimpleNamespace(remote_row=object(), remote=object(), session_id="aaaabbbb0001")
    # ``cast`` because the adapter reads exactly these three attributes; a real
    # bridge is constructed by the pool and there is no cheaper honest fake.
    result = await DesktopSessionBridge.checkpoints(cast(DesktopSessionBridge, bridge))
    assert result == {
        "session_id": "aaaabbbb0001",
        "index": {"state": "unsupported"},
        "checkpoints": [],
    }


def test_visible_transcript_rows_drops_only_the_hidden_shapes() -> None:
    """The serializer-level filter that keeps OLD desktop builds safe (Q1/U2).

    Hidden wake deliveries and hidden tool rows are dropped together, in one
    place, and each visible control (a scheduled wake, an ordinary tool row,
    an assistant row with prose beside a hidden call) SURVIVES — so an
    over-broad filter fails here rather than silently blanking a transcript.
    """
    from local_operator.server.utils.desktop_sessions import visible_transcript_rows

    rows = [
        {
            "type": "message",
            "payload": {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        },
        {
            "type": "message",
            "payload": {"custom_type": "wake_prompt", "details": {"hidden": True, "text": "x"}},
        },
        {
            "type": "message",
            "payload": {"custom_type": "wake_prompt", "details": {"text": "visible"}},
        },
        {"type": "message", "payload": {"role": "tool", "tool_name": "patience", "content": []}},
        {"type": "message", "payload": {"role": "tool", "tool_name": "read", "content": []}},
        {
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c1", "name": "patience"}],
            },
        },
        {
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [{"type": "text", "text": "prose beside a hidden call"}],
                "tool_calls": [{"id": "c1", "name": "patience"}],
            },
        },
    ]

    kept = visible_transcript_rows(rows)
    assert [id(row) for row in kept] == [id(rows[0]), id(rows[2]), id(rows[4]), id(rows[6])]


@pytest.mark.asyncio
async def test_desktop_history_hides_patience_rows_through_the_real_bridge(tmp_path) -> None:
    """End of the wire: the page this bridge serves carries no patience row.

    ``/history`` and the snapshot's inline page both come out of ``history()``
    through ``DesktopSessionBridge.history`` -> ``load_transcript_page``, which
    serves RAW journal rows; the hidden filter lived in the attach window
    while these served the leak (agent review round 1, R1; QA round 1, Q1/U2).
    Planted through the product's own writer shapes: a hidden fire, a visible
    one, a patience call+result pair and an ordinary call+result pair.
    """
    from local_operator.harness.types import Message, TextContent, ToolCall, ToolResult
    from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE

    directory = tmp_path / "sessions" / "s1"
    transcript = Transcript(directory)
    await transcript.append_message(Message.user("morning"))
    await transcript.append_custom(
        WAKE_PROMPT_MESSAGE_TYPE,
        {
            "text": "(patience) Still no reply",
            "wake_id": "patience-1",
            "occurrence": 1,
            "kind": "patience",
            "hidden": True,
            "episode_id": "patience-1",
            "attempt": 1,
        },
    )
    await transcript.append_custom(
        WAKE_PROMPT_MESSAGE_TYPE,
        {"text": "(alarm) Scheduled wake w1 — morning check", "wake_id": "w1", "occurrence": 2},
    )
    await transcript.append_message(
        Message.assistant("", tool_calls=[ToolCall(id="p1", name="patience", arguments={})])
    )
    await transcript.append_message(
        Message.tool_result(
            ToolResult(
                tool_call_id="p1",
                tool_name="patience",
                content=[TextContent(text="armed 5m")],
            )
        )
    )
    await transcript.append_message(
        Message.assistant("", tool_calls=[ToolCall(id="r1", name="read", arguments={})])
    )
    await transcript.append_message(
        Message.tool_result(
            ToolResult(tool_call_id="r1", tool_name="read", content=[TextContent(text="file body")])
        )
    )

    bridge = module.DesktopSessionBridge(tmp_path, "s1", str(tmp_path))
    page = await bridge.history()
    body = json.dumps(page["entries"])

    assert "Still no reply" not in body and "armed 5m" not in body
    assert '"patience"' not in body
    # Visible controls: both the scheduled receipt and the ordinary tool row.
    assert "morning check" in body
    assert "file body" in body


@pytest.mark.asyncio
async def test_the_wire_half_of_a_peer_page_drops_the_hidden_rows_too(tmp_path) -> None:
    """R1-4 (agent review round 1): one method, two sources, ONE visibility rule.

    ``_remote_history`` answers from the WIRE when a runtime is warm and from the
    owner's stored journal when it is not, and ``harness/rows.py`` is explicit that
    filtering belongs at the SOURCE "because the desktop client reducer has no
    filter of its own". The stored half applied it; the wire half did not — so the
    same conversation painted a ``patience`` ledger row over the mesh that the
    owner's own ``/history``, and the cold read of that same session, both hide.

    The bridge is the real one and the read takes the real wire branch (``is_cold``
    False keeps it on the window); only the facade that would hold a live runtime
    is stood in for.

    ALL THREE CLASSES, not just the patience pair (agent review round 2, F4). The
    filter is one predicate set over three markers, and a wire half that dropped
    only the rows its round-1 cell happened to build would pass here while leaking
    a hidden wake delivery and a diverted ask's RESULT over the mesh — the exact
    asymmetry this cell exists to catch. Each row is asserted by its own id, so a
    rename of the marker cannot make the cell pass by dropping nothing.
    """
    from local_operator.harness.types import (
        CustomMessage,
        Message,
        TextContent,
        ToolCall,
        ToolResult,
    )
    from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE

    # A hidden wake delivery: the ``wake_prompt`` custom row ``fire_details``
    # stamps with ``hidden`` (``wakes/patience.py``), which stays in the model's
    # context and on no human surface.
    wake_row = CustomMessage(
        custom_type=WAKE_PROMPT_MESSAGE_TYPE,
        details={"kind": "patience", "hidden": True, "episode_id": "w1", "attempt": 1},
    )
    # A diverted ask's RESULT: the gate's marker rides ``provider_payload.details``
    # (``session/session.py``), which is where the stored-row predicate reads it.
    gate_row = Message.tool_result(
        ToolResult(
            tool_call_id="a1",
            tool_name="ask",
            content=[TextContent(text="gate: diverted")],
            details={"ask_gate": {"hidden": True, "verdict": "diverted", "reason": "queued"}},
        )
    )

    wire_window = [
        Message.user("morning"),
        wake_row,
        Message.assistant("", tool_calls=[ToolCall(id="p1", name="patience", arguments={})]),
        Message.tool_result(
            ToolResult(
                tool_call_id="p1",
                tool_name="patience",
                content=[TextContent(text="armed 5m")],
            )
        ),
        gate_row,
        Message.tool_result(
            ToolResult(tool_call_id="r1", tool_name="read", content=[TextContent(text="file body")])
        ),
    ]
    bridge = module.DesktopSessionBridge(tmp_path, "s1", str(tmp_path))
    # The row is what makes this bridge REMOTE (and so picks the wire reader); the
    # facade is what answers the window on the wire path.
    bridge.remote_row = cast(Any, SimpleNamespace(owner_device="d_" + "a" * 32))
    bridge.remote = cast(
        Any,
        SimpleNamespace(
            is_cold=False,
            history=lambda: list(wire_window),
            history_before_token=None,
            # The owner shipped no entry times here (an older owner, or a facade
            # whose attach did not negotiate), which is the case this cell is
            # about: every surviving row keeps the serve-stamp.
            history_entry_times=lambda: {},
        ),
    )

    page = await bridge.history(limit=50)
    body = json.dumps(page["entries"])
    served = {entry["id"] for entry in page["entries"]}

    assert "armed 5m" not in body and '"patience"' not in body
    assert wake_row.id not in served, "a hidden wake delivery reached the wire"
    assert gate_row.id not in served, "a diverted ask's result reached the wire"
    assert "gate: diverted" not in body
    assert "morning" in body, "the filter ate a visible row"
    assert "file body" in body, "the filter ate an ordinary tool row"
    assert page["cursor_missing"] is False


@pytest.mark.asyncio
async def test_the_stored_pages_through_id_cut_is_exercised_directly(tmp_path) -> None:
    """Q3 (QA round 1): the stored page's ``through_id`` cut, pinned not dead.

    No HTTP surface passes ``through_id`` any more (``history``'s own docstring says
    so), which left this branch reachable only by a DIRECT bridge call — which is
    what this cell is. It is kept because the two sources must answer one request
    the same way: the wire path cuts at ``through_id`` inclusive, and a stored page
    that ignored the same bound would silently serve rows a caller had excluded.
    """
    page = {
        "entries": [{"id": "a"}, {"id": "b"}, {"id": "c"}],
        "has_more": False,
        "cursor_missing": False,
        "has_newer": None,
    }

    cut = module.DesktopSessionBridge._cut_stored_page(  # noqa: SLF001 — the branch under test
        page, before_id=None, through_id="b"
    )
    assert [row["id"] for row in cut["entries"]] == ["a", "b"]
    # The cut is a BOUND, not a reconciliation: the other fields ride unchanged.
    assert cut["has_more"] is False and cut["cursor_missing"] is False

    # NO CURSOR NAMED IS THE SAME PAGE, and a cursor this page does not hold leaves
    # it alone rather than emptying it -- the page is the OWNER's, already cut.
    assert (
        module.DesktopSessionBridge._cut_stored_page(  # noqa: SLF001
            page, before_id=None, through_id=None
        )["entries"]
        == page["entries"]
    )
    assert (
        module.DesktopSessionBridge._cut_stored_page(  # noqa: SLF001
            page, before_id=None, through_id="zz"
        )["entries"]
        == page["entries"]
    )


# ---------------------------------------------------------------------------
# POST .../answers — the QUEUED-ASK body (design §4; review/QA round 1)
# ---------------------------------------------------------------------------


def _install_ask_remote(app: FastAPI, remote: Any, *, remote_row: Any = None) -> None:
    """Point the answers route at a stub bridge carrying ``remote``.

    The pool is the only thing stubbed: the route, its body model, the refusal
    ladder and the response envelope are the real ones. ``SimpleNamespace`` is
    what the route reads (``bridge.remote``), which is the same shape
    ``test_viewer_protocol`` pins for the real bridge.

    ``remote_row`` marks the session as a PEER'S conversation, which is the one
    case the dismissal route skips the local cold door for (this device holds no
    ask log for it).
    """
    bridge = SimpleNamespace(remote=remote, remote_row=remote_row)

    class _Pool:
        @contextlib.asynccontextmanager
        async def session(
            self,
            session_id: str,
            *,
            read: bool = False,
            allow_draft: bool = False,
            control_only: bool = False,
        ):
            del session_id, read, allow_draft
            yield bridge

    app.state.desktop_sessions = _Pool()


@pytest_asyncio.fixture
async def answers_api(tmp_path: Path, monkeypatch):
    """A minimal desktop app over THIS test's root, for the answers route.

    Not the shared ``test_app_client``: the property under test is how the route
    maps a REFUSAL, and the refusal has to come from the runtime rather than from
    a cold pool, so the pool is stubbed per test (``_install_ask_remote``).
    """
    for name in list(os.environ):
        if name.startswith("CMUX_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "token")
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    app.include_router(desktop_sessions.router)
    # The capability map is served by its own router, and the dismissal gate reads
    # the key it publishes (`features.ask_dismiss`) — the same route the renderer
    # negotiates against, so the cell exercises the real advertisement.
    app.include_router(capabilities.router)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer token"},
    ) as client:
        yield client, app


class _AskRemote:
    """A viewer facade double for the queued-ask answer path.

    ``refuse_with`` raises what the real wire raises: ``AttachedSession.ask_respond``
    forwards the runtime's error frame, and ``attach_client._request`` re-raises it
    as a plain ``RuntimeError`` (measured: ``RuntimeError("already answered by
    desktop.")``). That class is the whole point of these cells — the route's first
    revision caught only ``ValueError`` and let the shared ladder answer 503.
    """

    def __init__(
        self,
        *,
        refuse_with: str = "",
        detail: str = "answered",
        silent_refusal: bool = False,
    ) -> None:
        self.refuse_with = refuse_with
        #: A refusal with NO sentence — the contract break R1-5's guard covers.
        self.silent_refusal = silent_refusal
        self.detail = detail
        #: ``(ask_id, answers, decline, revise)`` — the third and fourth are the
        #: two intent flags, positional because each cell asserts the whole tuple.
        self.calls: list[tuple[str, Any, bool, bool]] = []
        #: ``(ask_id, by, reason)`` — the LIVE dismissal op, kept apart from
        #: ``calls`` so a cell can prove which door answered.
        self.dismissals: list[tuple[str, str, str | None]] = []
        # The route reads ``remote.frontend_state.epoch`` on the GATE arm (the
        # queued-ask arm skips the epoch check by design), so the double has to
        # carry the attribute the real ``AttachedSession`` carries. Declared as
        # an instance attribute rather than set ad hoc in the one gate test so
        # the gate test's own override type-checks against the same name.
        self.frontend_state: Any = SimpleNamespace(epoch="epoch-current")

    async def ask_respond(
        self,
        ask_id: str,
        answers: Any = None,
        *,
        decline: bool = False,
        revise: bool = False,
    ) -> str:
        self.calls.append((ask_id, answers, decline, revise))
        if self.refuse_with:
            raise RuntimeError(self.refuse_with)
        return self.detail

    async def dismiss_ask(
        self, ask_id: str, *, by: str = "", reason: str | None = None
    ) -> dict[str, Any]:
        """The LIVE dismissal op (SA-D5), in the REAL facade's verdict shape.

        ``AttachedSession.dismiss_ask`` answers ``{"ok": …}`` and reports a
        refusal in that dict rather than raising, so a double that returned a
        detail string would let the route read the wrong contract and pass. The
        call is appended separately from ``calls`` so a cell can tell "took the
        cold door" from "dialled the owner" by which list is non-empty.
        """
        self.dismissals.append((ask_id, by, reason))
        if self.silent_refusal:
            return {"ok": False}
        if self.refuse_with:
            return {"ok": False, "error": self.refuse_with}
        return {"ok": True}


@pytest.mark.asyncio
async def test_a_queued_ask_answer_is_accepted_without_an_epoch(answers_api) -> None:
    client, app = answers_api
    remote = _AskRemote()
    _install_ask_remote(app, remote)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-1", "answers": {"q0": ["yes"]}},
        ),
    )
    assert result.status_code == 200, result.text
    assert result.json()["result"] == {"detail": "answered", "consent_bearing": False}
    assert remote.calls == [("a-1", {"q0": ["yes"]}, False, False)]


class _ProvingAskRemote(_AskRemote):
    """A facade whose bound client holds (or not) the runtime's operator proof.

    ``ask_consent_bearing`` is ``AttachedSession``'s probe of its own handshake
    state; ``probes`` records that the route read it AFTER the answer went out
    (a cold bind this process just engaged must count).
    """

    def __init__(self, *, bearing: bool) -> None:
        super().__init__()
        self.bearing = bearing
        self.probes: list[int] = []

    def ask_consent_bearing(self) -> bool:
        self.probes.append(len(self.calls))
        return self.bearing


@pytest.mark.asyncio
@pytest.mark.parametrize("bearing", [True, False])
async def test_the_answer_receipt_reports_consent_bearing_from_the_facade(
    answers_api, bearing: bool
) -> None:
    """Incident a-48e3 (2026-11-16): a card answer to a runtime this backend did
    not start is stamped ``unverified`` and can never authorise a delete. The
    receipt says so, from server-side state only."""
    client, app = answers_api
    remote = _ProvingAskRemote(bearing=bearing)
    _install_ask_remote(app, remote)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-1", "answers": {"q0": ["yes"]}},
        ),
    )
    assert result.status_code == 200, result.text
    assert result.json()["result"] == {"detail": "answered", "consent_bearing": bearing}
    assert remote.probes == [1]  # read once, after the answer was sent


@pytest.mark.asyncio
async def test_a_body_supplied_consent_bearing_is_never_accepted(answers_api) -> None:
    """Negative control: the client cannot assert the flag. ``Answer`` forbids
    unknown fields, so the request is refused and nothing reaches the runtime."""
    client, app = answers_api
    remote = _ProvingAskRemote(bearing=False)
    _install_ask_remote(app, remote)
    result = await client.post(
        "/v1/desktop/sessions/0123456789ab/answers",
        json={"ask_id": "a-1", "answers": {"q0": ["yes"]}, "consent_bearing": True},
    )
    assert result.status_code == 422, result.text
    assert remote.calls == [] and remote.probes == []


@pytest.mark.asyncio
async def test_a_peer_conversation_answer_is_never_consent_bearing(answers_api) -> None:
    """Negative control: a peer's conversation is answered over the mesh and
    stamped ``remote``; whatever this process holds for a same-numbered local
    pid, the receipt reads False and the probe is not even consulted."""
    client, app = answers_api
    remote = _ProvingAskRemote(bearing=True)
    _install_ask_remote(app, remote, remote_row=SimpleNamespace(device_id="dev-peer"))
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-1", "answers": {"q0": ["yes"]}},
        ),
    )
    assert result.status_code == 200, result.text
    assert result.json()["result"]["consent_bearing"] is False
    assert remote.probes == []  # R1-n1: short-circuited before the probe


@pytest.mark.asyncio
async def test_a_decline_receipt_never_reports_consent_bearing(answers_api) -> None:
    """PR #4127 QA Q2: a decline is never consent, so even a connection that held
    the operator proof must not let a card read "this answer can authorise"."""
    client, app = answers_api
    remote = _ProvingAskRemote(bearing=True)
    remote.detail = "declined"
    _install_ask_remote(app, remote)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers", json={"ask_id": "a-1", "decline": True}
        ),
    )
    assert result.status_code == 200, result.text
    assert result.json()["result"] == {"detail": "declined", "consent_bearing": None}
    assert remote.calls == [("a-1", None, True, False)]


class _StampingAskRemote(_ProvingAskRemote):
    """A facade whose client returns the runtime's STAMPED surface (PR #4132).

    ``AttachClient.ask_respond``/``ask_revise`` return a ``StampedReceipt``: the
    sentence plus the label the runtime recorded. ``bearing`` is the cap probe,
    set to DISAGREE with the stamp in the convergence cells, so a route still
    reading the probe fails them.
    """

    def __init__(self, *, surface: str | None, bearing: bool) -> None:
        super().__init__(bearing=bearing)
        self.surface = surface

    async def ask_respond(
        self,
        ask_id: str,
        answers: Any = None,
        *,
        decline: bool = False,
        revise: bool = False,
        images: Any = None,
    ) -> str:
        from local_operator.asks.surfaces import StampedReceipt

        detail = await super().ask_respond(ask_id, answers, decline=decline, revise=revise)
        return StampedReceipt(detail, self.surface)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("surface", "bearing", "expected", "revise"),
    [
        # (a) F2: the app-signature attestation stamps ``desktop`` with no cap.
        ("desktop", False, True, False),
        ("desktop", False, True, True),
        # (b) Part C: a cap answer to an INHERITED ask is stamped ``unverified``.
        ("unverified", True, False, False),
        ("unverified", True, False, True),
        # (c) a cap answer to an ask minted here still stamps ``desktop``.
        ("desktop", True, True, False),
        # A relayed hop is never consent, whatever the probe says.
        ("remote", True, False, False),
    ],
)
async def test_consent_bearing_is_the_runtime_stamp_not_the_cap_probe(
    answers_api, surface: str, bearing: bool, expected: bool, revise: bool
) -> None:
    """#4127 convergence: the receipt reports what the runtime RECORDED.

    After F2 the cap probe and the stamp disagree both ways, and the guard reads
    only the stamp, so a receipt derived from the probe would tell the operator
    an attested answer cannot authorise a delete (it can) and an inherited-ask
    cap answer can (it cannot). The probe is not even consulted once a stamp is
    present.
    """
    client, app = answers_api
    remote = _StampingAskRemote(surface=surface, bearing=bearing)
    remote.detail = "revised" if revise else "answered"
    _install_ask_remote(app, remote)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-1", "answers": {"q0": ["yes"]}, "revise": revise},
        ),
    )
    assert result.status_code == 200, result.text
    assert result.json()["result"] == {"detail": remote.detail, "consent_bearing": expected}
    assert remote.probes == []


@pytest.mark.asyncio
async def test_a_peer_answer_stamped_desktop_is_still_not_consent_bearing(answers_api) -> None:
    """Negative control: the peer short-circuit stays ahead of the stamp."""
    client, app = answers_api
    remote = _StampingAskRemote(surface="desktop", bearing=True)
    _install_ask_remote(app, remote, remote_row=SimpleNamespace(device_id="dev-peer"))
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-1", "answers": {"q0": ["yes"]}},
        ),
    )
    assert result.status_code == 200, result.text
    assert result.json()["result"]["consent_bearing"] is False


@pytest.mark.asyncio
async def test_an_attested_decline_still_reports_no_consent(answers_api) -> None:
    """PR #4127 QA Q2 survives the convergence: a decline reads null even when
    the runtime stamped it ``desktop``."""
    client, app = answers_api
    remote = _StampingAskRemote(surface="desktop", bearing=True)
    remote.detail = "declined"
    _install_ask_remote(app, remote)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers", json={"ask_id": "a-1", "decline": True}
        ),
    )
    assert result.status_code == 200, result.text
    assert result.json()["result"] == {"detail": "declined", "consent_bearing": None}


@pytest.mark.asyncio
async def test_the_ask_consent_bearing_feature_is_published_desktop_only(answers_api) -> None:
    from local_operator.server.features import DESKTOP_ONLY_FEATURES

    client, _app = answers_api
    features = (await client.get("/v1/capabilities")).json()["result"]["features"]
    assert features["ask_consent_bearing"] == 1
    assert "ask_consent_bearing" in DESKTOP_ONLY_FEATURES


@pytest.mark.asyncio
async def test_a_declined_ask_answer_is_accepted(answers_api) -> None:
    client, app = answers_api
    remote = _AskRemote(detail="declined")
    _install_ask_remote(app, remote)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers", json={"ask_id": "a-1", "decline": True}
        ),
    )
    assert result.status_code == 200, result.text
    assert remote.calls == [("a-1", None, True, False)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal",
    [
        "already answered by desktop.",
        "you already declined this.",
        "that ask is not in this session's queue.",
        "this ask expired 7 days ago — ask again if it is still needed.",
    ],
)
async def test_a_refused_queued_ask_answer_answers_409_with_the_asks_own_sentence(
    answers_api, refusal: str
) -> None:
    """QA round 1 Q1: these came back 503 ``runtime_unreachable`` — a reconnect
    remedy that cannot work while the owner is fine and the ask is settled."""
    client, app = answers_api
    _install_ask_remote(app, _AskRemote(refuse_with=refusal))
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-1", "answers": {"q0": ["yes"]}},
        ),
    )
    assert result.status_code == 409, result.text
    assert result.json()["detail"] == refusal


@pytest.mark.asyncio
async def test_a_queued_ask_body_without_answers_or_decline_is_a_422(answers_api) -> None:
    """``decline: false`` is not a way to say "answer with nothing" — it is a
    malformed body, and it must not reach the queue to be refused as a 409."""
    client, app = answers_api
    remote = _AskRemote()
    _install_ask_remote(app, remote)
    for body in (
        {"ask_id": "a-1"},
        {"ask_id": "a-1", "decline": False},
        {"ask_id": "a-1", "answers": {}},
    ):
        result = await client.post("/v1/desktop/sessions/0123456789ab/answers", json=body)
        assert result.status_code == 422, (body, result.text)
    assert remote.calls == [], "a malformed body must not reach the runtime"


# ---------------------------------------------------------------------------
# The DESKTOP DISMISSAL (SA-D5, design §15)
# ---------------------------------------------------------------------------


def _cold_open_ask(root: Path, *, session: str = "0123456789ab", ask_id: str = "a-1") -> Path:
    """A session directory holding ONE OPEN ask, with no runtime anywhere."""
    from local_operator.asks import store

    directory = store.session_dir(root, session)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "transcript.jsonl").write_text("", encoding="utf-8")
    # NOW, not a fixed instant: the cold door folds at the wall clock, so a
    # constant would seed a deadline that lapsed seven days ago.
    now = store.now_ms()
    store.append_event(
        directory,
        {
            "v": store.EVENT_SCHEMA,
            "kind": store.EVENT_QUEUED,
            "ask_id": ask_id,
            "at": now,
            "created_at": now,
            "expires_at": now + 3_600_000,
            "timeout_s": 3600,
            "urgent": False,
            "tool_call_id": "",
            "questions": [
                {
                    "id": "q0",
                    "question": "ship it?",
                    "options": [{"label": "yes", "description": ""}],
                    "multi": False,
                    "secret": False,
                    "persist": False,
                }
            ],
        },
    )
    return directory


@pytest.mark.asyncio
async def test_a_cold_open_ask_is_dismissed_without_dialling_anything(answers_api) -> None:
    """SA-D5 + §14: no live owner means the NO-BOOT door — the route writes the
    dismissal and never touches the facade, which is what could start a runtime."""
    from local_operator.asks import store

    client, app = answers_api
    root = app.state.config_manager.config_dir
    directory = _cold_open_ask(root)
    remote = _AskRemote()
    _install_ask_remote(app, remote)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-1", "dismiss": True, "reason": "answered_in_chat"},
        ),
    )
    assert result.status_code == 200, result.text
    assert result.json()["result"] == {"detail": "dismissed", "consent_bearing": None}
    assert remote.dismissals == [], "a cold dismissal must not dial (a bind BOOTS)"
    assert remote.calls == []
    events = store.read_events(directory)
    assert events[-1]["kind"] == store.EVENT_DISMISSED
    assert events[-1]["by"] == {"surface": "desktop"}
    assert events[-1]["reason"] == "answered_in_chat"


@pytest.mark.asyncio
async def test_a_live_owner_gets_the_live_dismiss_op(answers_api, monkeypatch) -> None:
    """``ask_owner_present`` from the cold door is the ONE refusal that dials: the
    owner settles its own ask, and the frame takes the operator's reason."""
    client, app = answers_api
    monkeypatch.setattr("local_operator.resume.live_runtime_pid", lambda root, session_id: 4242)
    remote = _AskRemote(detail="dismissed")
    _install_ask_remote(app, remote)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-1", "dismiss": True, "reason": "moot"},
        ),
    )
    assert result.status_code == 200, result.text
    assert result.json()["result"] == {"detail": "dismissed", "consent_bearing": None}
    assert remote.dismissals == [("a-1", "desktop", "moot")]
    assert remote.calls == []


@pytest.mark.asyncio
async def test_a_peer_conversation_skips_the_local_cold_door(answers_api) -> None:
    """A PEER's ask has no local log to fold, so the local door could only answer
    "not in this session's queue". The session's owner is the one to ask."""
    client, app = answers_api
    remote = _AskRemote(detail="dismissed")
    _install_ask_remote(app, remote, remote_row=SimpleNamespace(owner_device="peer-1"))
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-1", "dismiss": True},
        ),
    )
    assert result.status_code == 200, result.text
    assert remote.dismissals == [("a-1", "desktop", None)]


@pytest.mark.asyncio
async def test_a_door_that_refuses_without_a_sentence_still_answers_409(
    answers_api, monkeypatch
) -> None:
    """R1-5, the second half: the fallback is a CONTRACT-BREAK guard, not copy.

    A real door always supplies a sentence (``tests/unit/asks/test_dismiss.py``
    pins that), so this one feeds a facade that breaks the contract on purpose:
    the refusal must still be a well-formed 409 rather than a blank detail.
    """
    client, app = answers_api
    monkeypatch.setattr("local_operator.resume.live_runtime_pid", lambda root, session_id: 4242)
    remote = _AskRemote(silent_refusal=True)
    _install_ask_remote(app, remote)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers", json={"ask_id": "a-1", "dismiss": True}
        ),
    )
    assert result.status_code == 409, result.text
    assert result.json()["detail"] == "the dismissal was refused"


@pytest.mark.asyncio
async def test_a_refused_dismissal_answers_409_with_the_asks_own_sentence(answers_api) -> None:
    """No owner and no such ask: the queue's sentence, as a 409 — never the 503
    ladder's reconnect remedy, which cannot work for a settled or unknown ask."""
    client, app = answers_api
    remote = _AskRemote()
    _install_ask_remote(app, remote)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers", json={"ask_id": "a-nope", "dismiss": True}
        ),
    )
    assert result.status_code == 409, result.text
    assert "not in this session's queue" in result.json()["detail"]
    assert remote.dismissals == []


@pytest.mark.asyncio
async def test_a_live_refusal_on_the_dismissal_is_a_409_not_a_503(answers_api, monkeypatch) -> None:
    """The wire raises ``RuntimeError`` for a refusal with no known code, and the
    shared ladder would map that to 503 — the answer path's own lesson (QA Q1)."""
    client, app = answers_api
    monkeypatch.setattr("local_operator.resume.live_runtime_pid", lambda root, session_id: 4242)
    remote = _AskRemote(refuse_with="you already dismissed this.")
    _install_ask_remote(app, remote)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers", json={"ask_id": "a-1", "dismiss": True}
        ),
    )
    assert result.status_code == 409, result.text
    assert result.json()["detail"] == "you already dismissed this."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"dismiss": True},
        {"ask_id": "a-1", "dismiss": True, "answers": {"q0": ["yes"]}},
        {"ask_id": "a-1", "dismiss": True, "decline": True},
        {"ask_id": "a-1", "dismiss": True, "revise": True},
        {
            # A real payload, because an EMPTY image list is the existing wire's
            # way to say "no images" on every other shape too — the refusal is
            # for a dismissal that actually carries one.
            "ask_id": "a-1",
            "dismiss": True,
            "images": [{"question_id": "q0", "data_b64": "aGk=", "mime_type": "image/png"}],
        },
        {"ask_id": "a-1", "reason": "moot"},
        {"ask_id": "a-1", "dismiss": True, "reason": "because"},
    ],
)
async def test_a_malformed_dismissal_body_is_a_422(answers_api, body: dict[str, Any]) -> None:
    """Every shape a dismissal cannot honour is refused at the boundary: a no-op
    field is a 422 here rather than a silently dropped intent (§10)."""
    client, app = answers_api
    remote = _AskRemote()
    _install_ask_remote(app, remote)
    result = await client.post("/v1/desktop/sessions/0123456789ab/answers", json=body)
    assert result.status_code == 422, (body, result.text)
    assert remote.dismissals == []


@pytest.mark.asyncio
async def test_the_capabilities_map_advertises_ask_dismiss(answers_api) -> None:
    """``Answer`` is ``extra=\"forbid\"``, so the renderer MUST gate on the key —
    without it an older backend 422s the user's own tap."""
    client, _ = answers_api
    result = await client.get("/v1/capabilities")
    assert result.status_code == 200, result.text
    assert result.json()["result"]["features"]["ask_dismiss"] == 1


@pytest.mark.asyncio
async def test_a_revision_reaches_the_runtime_as_its_own_op(answers_api) -> None:
    """§10 (#1936): ``revise: true`` on the SAME answers body selects the
    ``ask_revise`` op — the body is not re-parsed for intent, because equal or
    different values are never the marker."""
    client, app = answers_api
    remote = _AskRemote(detail="revised")
    _install_ask_remote(app, remote)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-1", "answers": {"q0": ["yes"]}, "revise": True},
        ),
    )
    assert result.status_code == 200, result.text
    assert result.json()["result"] == {"detail": "revised", "consent_bearing": False}
    assert remote.calls == [("a-1", {"q0": ["yes"]}, False, True)]


@pytest.mark.asyncio
async def test_a_contradictory_revision_body_is_a_422_before_the_runtime(answers_api) -> None:
    """``decline`` and ``revise`` are mutually exclusive, ``revise`` needs the
    answers it revises, and neither belongs on a gate body."""
    client, app = answers_api
    remote = _AskRemote()
    _install_ask_remote(app, remote)
    for body in (
        {"ask_id": "a-1", "answers": {"q0": ["yes"]}, "decline": True, "revise": True},
        {"ask_id": "a-1", "revise": True},
        {"epoch": "e-1", "request_id": "r-1", "approved": True, "revise": True},
    ):
        result = await client.post("/v1/desktop/sessions/0123456789ab/answers", json=body)
        assert result.status_code == 422, (body, result.text)
    assert remote.calls == [], "a malformed body must not reach the runtime"


@pytest.mark.asyncio
async def test_the_gate_body_still_needs_its_epoch(answers_api) -> None:
    """The queued-ask shape loosened nothing about the blocking one."""
    client, app = answers_api
    remote = _AskRemote()
    remote.frontend_state = SimpleNamespace(epoch="e-new")
    _install_ask_remote(app, remote)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"epoch": "e-old", "request_id": "r1", "approved": True},
        ),
    )
    assert result.status_code == 409
    assert "earlier session owner" in result.json()["detail"]["text"]


def test_visible_transcript_rows_drops_an_ask_gate_divert_row() -> None:
    """The ask gate's marker row is subtracted server-side (design §3 row 5).

    A diverted ask's result carries ``payload.provider_payload.details``; the
    OLDER desktop builds this seam exists for cannot read the marker, so the
    drop must happen here. The patience row stays dropped exactly as before,
    and an ordinary ask receipt row survives — so an over-broad filter fails
    this test too.
    """
    from local_operator.server.utils.desktop_sessions import visible_transcript_rows

    marker_row = {
        "type": "message",
        "payload": {
            "role": "tool",
            "tool_name": "ask",
            "content": [
                {"type": "text", "text": "[Ask clearance] No question was put to the user."}
            ],
            "provider_payload": {
                "details": {"ask_gate": {"hidden": True, "verdict": "clear", "reason": "r"}}
            },
        },
    }
    patience_row = {
        "type": "message",
        "payload": {"role": "tool", "tool_name": "patience", "content": []},
    }
    ordinary_ask_row = {
        "type": "message",
        "payload": {
            "role": "tool",
            "tool_name": "ask",
            "content": [{"type": "text", "text": "Ask a-1 queued."}],
        },
    }

    kept = visible_transcript_rows([marker_row, patience_row, ordinary_ask_row])
    assert kept == [ordinary_ask_row]


# ---------------------------------------------------------------------------
# /history — the ENTRY-TIME vocabulary (design docs/design/mesh-wire-honesty.md
# §S1). A wire row is a MESSAGE, and a message has no entry time of its own, so
# the bridge either stamps it with the instant the OWNER shipped (``entry``),
# admits it has none (``unstated``, and only to a renderer that asked), or keeps
# the legacy serve-stamp (``served``). The three values are the whole contract;
# a renderer's sort must not mix them.
# ---------------------------------------------------------------------------


def _remote_bridge_with(tmp_path: Path, rows: list[Any], entry_times: dict[str, float]):
    """A bridge on the WIRE branch with the rows and join the test hands it."""
    bridge = module.DesktopSessionBridge(tmp_path, "s1", str(tmp_path))
    bridge.remote_row = cast(Any, SimpleNamespace(owner_device="d_" + "a" * 32))
    bridge.remote = cast(
        Any,
        SimpleNamespace(
            is_cold=False,
            history=lambda: list(rows),
            history_before_token=None,
            history_entry_times=lambda: dict(entry_times),
        ),
    )
    return bridge


@pytest.mark.asyncio
async def test_the_wire_branch_stamps_the_owners_entry_time_when_it_is_shipped(tmp_path) -> None:
    """``entry``: the join wins over this device's clock, for either renderer.

    A row whose true time the owner shipped is truthful for everyone — the
    vocabulary ADDS information, so it is not gated on the renderer's flag.
    """
    row = Message.user("morning")
    owner_ts = 1_700_000_000.0
    bridge = _remote_bridge_with(tmp_path, [row], {row.id: owner_ts})

    # Both renderers, because the value is a fact rather than a negotiation.
    for asked in (True, False):
        page = await bridge.history(limit=50, entry_times=asked)
        entry = next(e for e in page["entries"] if e["id"] == row.id)
        assert entry["ts"] == owner_ts, "the serve clock replaced the owner's instant"
        assert entry["ts_source"] == "entry"


@pytest.mark.asyncio
async def test_the_wire_branch_answers_unstated_for_a_renderer_that_asked(tmp_path) -> None:
    """``unstated``: no instant, and the wire says so instead of inventing one.

    PER ROW rather than per page — the shipped and unshipped rows are in ONE
    page here, which is the real shape (a live suffix alongside a durable tail).
    """
    shipped, unshipped = Message.user("durable"), Message.user("live suffix")
    owner_ts = 1_700_000_000.0
    bridge = _remote_bridge_with(tmp_path, [shipped, unshipped], {shipped.id: owner_ts})

    page = await bridge.history(limit=50, entry_times=True)
    by_id = {entry["id"]: entry for entry in page["entries"]}
    assert by_id[shipped.id]["ts"] == owner_ts
    assert by_id[shipped.id]["ts_source"] == "entry"
    assert by_id[unshipped.id]["ts"] is None, "an unprovable instant was fabricated"
    assert by_id[unshipped.id]["ts_source"] == "unstated"


@pytest.mark.asyncio
async def test_the_wire_branch_keeps_the_serve_stamp_for_a_renderer_that_did_not_ask(
    tmp_path,
) -> None:
    """``served``: byte-for-byte today's behaviour for every existing client.

    The only addition is the sibling ``ts_source``, which an older reader drops
    (the entry model is ``extra="ignore"``) and a current one branches on.
    """
    row = Message.user("morning")
    bridge = _remote_bridge_with(tmp_path, [row], {})

    before = time.time()
    page = await bridge.history(limit=50)
    after = time.time()
    entry = next(e for e in page["entries"] if e["id"] == row.id)
    assert entry["ts_source"] == "served"
    assert isinstance(entry["ts"], float)
    assert before <= entry["ts"] <= after, "the serve-stamp is not this device's clock"


@pytest.mark.asyncio
async def test_the_mid_turn_join_puts_the_user_row_on_the_owners_clock(tmp_path) -> None:
    """THE DEFECT §S1 EXISTS FOR: two clocks in one turn, and only one order.

    A tool row is seeded from the OWNER's ``started_at_epoch`` (the live event's
    stamp — ``harness/loop.py``), while a wire user row used to carry THIS
    device's serve time. Ordered together, the user's own message lands after the
    tool call it prompted. With the join shipped, the user row carries the
    owner's journal instant, so the two are the same clock and the same order.

    The negative half is what makes this discriminating rather than arithmetic:
    the fixture's owner clock is far from ``time.time()``, so a serve-stamp
    cannot satisfy the comparison.
    """
    from local_operator.harness.types import TextContent, ToolResult

    user_row = Message.user("run the tests")
    tool_row = Message.tool_result(
        ToolResult(tool_call_id="t1", tool_name="bash", content=[TextContent(text="ok")])
    )
    owner_entry_ts = 1_700_000_000.0
    # The owner's own stamp for the call this turn started — the value the UI's
    # tool row is seeded from. A fraction after the user row, same turn.
    tool_started_at_epoch = owner_entry_ts + 0.4
    bridge = _remote_bridge_with(tmp_path, [user_row, tool_row], {user_row.id: owner_entry_ts})

    page = await bridge.history(limit=50, entry_times=True)
    by_id = {entry["id"]: entry for entry in page["entries"]}
    served_user_ts = by_id[user_row.id]["ts"]

    assert by_id[user_row.id]["ts_source"] == "entry"
    # COMPARABLE, which is the whole requirement: one clock, and the order the
    # turn actually happened in.
    assert abs(served_user_ts - tool_started_at_epoch) < 1.0
    assert served_user_ts < tool_started_at_epoch
    # And it is genuinely the owner's clock, not this machine's: the serve
    # instant is 70 million seconds away from it.
    assert abs(time.time() - served_user_ts) > 1_000_000

    # The tool row itself has no entry time of its own — its instant rides its
    # payload's own vocabulary, and the bridge must not invent one here.
    assert by_id[tool_row.id]["ts_source"] == "unstated"
    assert by_id[tool_row.id]["ts"] is None


@pytest.mark.asyncio
async def test_the_stored_peer_page_marks_its_journal_rows_as_entry(tmp_path, monkeypatch) -> None:
    """The cold peer page is journal rows, so its ``ts`` IS the entry time.

    Stamped at the DOOR (``_peer_stored_history``), which is why this drives that
    method and not the cut: both answers the door returns — the plain page and
    the ``through_id``-cut one — must carry the vocabulary, or a reader that
    paged back would see the same rows change their ``ts_source``.
    """
    from local_operator.network import projection as projection_module

    rows = [
        {"id": "a", "ts": 1.0, "type": "message", "payload": {}},
        {"id": "b", "ts": 2.0, "type": "message", "payload": {}},
    ]
    monkeypatch.setattr(
        projection_module,
        "peer_stored_history_page",
        lambda *_args, **_kwargs: {
            "entries": [dict(row) for row in rows],
            "has_more": False,
            "cursor_missing": False,
            "has_newer": None,
        },
    )
    bridge = module.DesktopSessionBridge(tmp_path, "s1", str(tmp_path))
    bridge.remote_row = cast(Any, SimpleNamespace(owner_device="d_" + "a" * 32))

    page = await bridge._peer_stored_history(  # noqa: SLF001 — the door under test
        before_id=None, through_id=None, limit=50
    )
    assert [row["ts_source"] for row in page["entries"]] == ["entry", "entry"]
    assert [row["ts"] for row in page["entries"]] == [1.0, 2.0]

    cut = await bridge._peer_stored_history(  # noqa: SLF001
        before_id=None, through_id="a", limit=50
    )
    assert [row["id"] for row in cut["entries"]] == ["a"]
    assert cut["entries"][0]["ts_source"] == "entry"


# ---------------------------------------------------------------------------
# Image answers on a queued ask (``Answer.images``, feature ``ask_attachments``)
# ---------------------------------------------------------------------------


def _answer_image(
    question_id: str = "q0", payload: bytes = b"\x89PNG-not-really-a-png"
) -> dict[str, str]:
    """One wire image. The route validates shape and size; DECODING is the owner's."""
    import base64

    return {
        "question_id": question_id,
        "data_b64": base64.b64encode(payload).decode(),
        "mime_type": "image/png",
    }


@pytest.mark.asyncio
async def test_an_answer_with_images_reaches_the_facade_with_the_flat_list(answers_api) -> None:
    """One shape end to end: the body's ``images`` is what the facade is handed."""
    client, app = answers_api
    seen: dict[str, Any] = {}

    class _Remote(_AskRemote):
        async def ask_respond(  # type: ignore[override]
            self, ask_id, answers=None, *, decline=False, revise=False, images=None
        ):
            seen["images"] = images
            return await super().ask_respond(ask_id, answers, decline=decline, revise=revise)

    remote = _Remote()
    _install_ask_remote(app, remote)
    image = _answer_image()
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-1", "answers": {"q0": ["see screenshot"]}, "images": [image]},
        ),
    )
    assert result.status_code == 200, result.text
    assert seen["images"] == [image]
    assert remote.calls == [("a-1", {"q0": ["see screenshot"]}, False, False)]


@pytest.mark.asyncio
async def test_a_text_only_answer_calls_the_facade_without_the_images_keyword(answers_api) -> None:
    """OLD UI -> NEW core: no ``images`` key is accepted, and the facade call is the
    pre-feature call (a facade or double that predates the keyword keeps working)."""
    client, app = answers_api
    kwargs_seen: list[dict[str, Any]] = []

    class _Strict:
        frontend_state = SimpleNamespace(epoch="e")

        async def ask_respond(self, ask_id, answers=None, *, decline=False, revise=False):
            kwargs_seen.append({"ask_id": ask_id})
            return "answered"

    _install_ask_remote(app, _Strict())
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-1", "answers": {"q0": ["yes"]}},
        ),
    )
    assert result.status_code == 200, result.text
    assert kwargs_seen == [{"ask_id": "a-1"}]


@pytest.mark.asyncio
async def test_the_answer_images_422_matrix(answers_api) -> None:
    """Every shape the door refuses, none of which may reach the runtime."""
    client, app = answers_api
    remote = _AskRemote()
    _install_ask_remote(app, remote)
    image = _answer_image()
    refused: dict[str, dict[str, Any]] = {
        "images on a decline": {"ask_id": "a-1", "decline": True, "images": [image]},
        "images with no answers": {"ask_id": "a-1", "images": [image]},
        "images on a revision": {
            "ask_id": "a-1",
            "answers": {"q0": ["x"]},
            "revise": True,
            "images": [image],
        },
        "unknown question_id": {
            "ask_id": "a-1",
            "answers": {"q0": ["x"]},
            "images": [_answer_image("nope")],
        },
        "missing question_id": {
            "ask_id": "a-1",
            "answers": {"q0": ["x"]},
            "images": [{k: v for k, v in image.items() if k != "question_id"}],
        },
        "more than eight": {
            "ask_id": "a-1",
            "answers": {"q0": ["x"]},
            "images": [image] * 9,
        },
        "bad mime": {
            "ask_id": "a-1",
            "answers": {"q0": ["x"]},
            "images": [{**image, "mime_type": "image/bmp"}],
        },
        "empty base64": {
            "ask_id": "a-1",
            "answers": {"q0": ["x"]},
            "images": [{**image, "data_b64": ""}],
        },
        "an extra key on an image": {
            "ask_id": "a-1",
            "answers": {"q0": ["x"]},
            "images": [{**image, "filename": "a.png"}],
        },
        "images on a gate answer": {
            "epoch": "e",
            "request_id": "r",
            "approved": True,
            "images": [image],
        },
        "past the body cap": {
            "ask_id": "a-1",
            "answers": {"q0": ["x"]},
            # 5 x ~240 kB of base64 clears the per-image cap but not the 900,000 B body cap.
            "images": [_answer_image(payload=b"\x00" * 180_000)] * 5,
        },
    }
    for label, body in refused.items():
        result = await client.post("/v1/desktop/sessions/0123456789ab/answers", json=body)
        assert result.status_code == 422, (label, result.status_code, result.text)
    assert remote.calls == [], "a refused body must not reach the runtime"


@pytest.mark.asyncio
async def test_eight_images_inside_the_body_cap_are_accepted(answers_api) -> None:
    client, app = answers_api

    class _Remote(_AskRemote):
        async def ask_respond(  # type: ignore[override]
            self, ask_id, answers=None, *, decline=False, revise=False, images=None
        ):
            assert images is not None and len(images) == 8
            return await super().ask_respond(ask_id, answers, decline=decline, revise=revise)

    remote = _Remote()
    _install_ask_remote(app, remote)
    body = {
        "ask_id": "a-1",
        "answers": {"q0": ["x"]},
        "images": [_answer_image(payload=b"\x00" * 60_000)] * 8,
    }
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post("/v1/desktop/sessions/0123456789ab/answers", json=body),
    )
    assert result.status_code == 200, result.text


@pytest.mark.asyncio
async def test_an_image_answer_refused_by_an_old_owner_is_a_409_with_the_sentence(
    answers_api,
) -> None:
    """NEW core -> OLD owner runtime: the capability refusal reaches the card verbatim."""
    from local_operator.session.runtime.types import ASK_ATTACHMENTS_UNSUPPORTED

    client, app = answers_api

    class _Old(_AskRemote):
        async def ask_respond(  # type: ignore[override]
            self, ask_id, answers=None, *, decline=False, revise=False, images=None
        ):
            raise ValueError(ASK_ATTACHMENTS_UNSUPPORTED)

    _install_ask_remote(app, _Old())
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-1", "answers": {"q0": ["x"]}, "images": [_answer_image()]},
        ),
    )
    assert result.status_code == 409, result.text
    assert result.json()["detail"] == ASK_ATTACHMENTS_UNSUPPORTED


@pytest.mark.asyncio
async def test_the_ask_attachments_feature_is_published(draft_api) -> None:
    """The key a renderer gates the attach affordance on (``Answer`` is
    ``extra="forbid"``, so an ungated send to an older backend would 422)."""
    client, _root = draft_api
    features = (await client.get("/v1/capabilities")).json()["result"]["features"]
    assert features["ask_attachments"] == 1


@pytest.mark.asyncio
async def test_the_list_route_peeks_the_delegated_cleanup_notice_until_acked(draft_api) -> None:
    """The notice is a READ-ONLY peek on the list; the ack route consumes it.

    Many readers poll this route — the app's own attach and auth probes among
    them — and consuming on read let a main-process read eat the once-per-store
    notice before the renderer could render it, permanently (the UI PR's
    round-1 review). Every read carries it until the renderer acknowledges
    through the ack route; the flag on disk is what a restart reads.
    """
    import json

    client, root = draft_api
    sessions = root / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    state_path = sessions / ".delegated-retention.json"
    state_path.write_text(
        json.dumps({"removed_total": 3, "max_age_hours": 48, "notice_acknowledged": False})
    )
    first = (await client.get("/v1/desktop/sessions")).json()["result"]
    notice = first["delegated_cleanup_notice"]
    assert notice["removed"] == 3 and notice["in_progress"] is False
    assert "Cleaned up 3 delegated sessions" in notice["message"]
    assert "Your own conversations were not touched." in notice["message"]
    # A second read still carries it, and NOTHING was flipped on disk.
    second = (await client.get("/v1/desktop/sessions")).json()["result"]
    assert second["delegated_cleanup_notice"] == notice
    assert json.loads(state_path.read_text())["notice_acknowledged"] is False
    # The renderer acknowledges; from then on it is gone — and the persisted
    # flag is what any later process (a restart) reads: null.
    ack = await client.post("/v1/desktop/delegated-cleanup-notice/ack")
    assert ack.status_code == 200, ack.text
    assert ack.json()["result"] == {"acknowledged": True}
    assert json.loads(state_path.read_text())["notice_acknowledged"] is True
    third = (await client.get("/v1/desktop/sessions")).json()["result"]
    assert third["delegated_cleanup_notice"] is None
    again = await client.post("/v1/desktop/delegated-cleanup-notice/ack")
    assert again.status_code == 200 and again.json()["result"] == {"acknowledged": True}


@pytest.mark.asyncio
async def test_the_list_route_carries_no_notice_when_nothing_was_ever_removed(draft_api) -> None:
    client, root = draft_api
    answer = (await client.get("/v1/desktop/sessions")).json()["result"]
    assert "delegated_cleanup_notice" in answer and answer["delegated_cleanup_notice"] is None
    # The ack route is idempotent and invents nothing when there is no record.
    ack = await client.post("/v1/desktop/delegated-cleanup-notice/ack")
    assert ack.status_code == 200 and ack.json()["result"] == {"acknowledged": True}
    assert not (root / "sessions" / ".delegated-retention.json").exists()


@pytest.mark.asyncio
async def test_the_list_route_tolerates_a_malformed_notice_record(draft_api) -> None:
    """A malformed record yields null, never an error — on the read and the ack."""
    client, root = draft_api
    sessions = root / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    (sessions / ".delegated-retention.json").write_text("{nope")
    answer = (await client.get("/v1/desktop/sessions")).json()["result"]
    assert answer["delegated_cleanup_notice"] is None
    ack = await client.post("/v1/desktop/delegated-cleanup-notice/ack")
    assert ack.status_code == 200 and ack.json()["result"] == {"acknowledged": True}


@pytest.mark.asyncio
async def test_the_desktop_asks_route_follows_a_window_written_after_start(
    tmp_path, monkeypatch
) -> None:
    """``asks.lapsed_visible_for`` on ``GET /v1/desktop/asks`` (decisions D8/D9).

    The desktop server starts no config watcher, so the route polls the file on
    each request; a ``config.yml`` written after the app is up must apply on the
    very next request, hide only the LAPSED row, and keep the answered one."""
    from local_operator import settings_io
    from local_operator.asks import store as ask_store
    from local_operator.server.routes import desktop_sessions as routes

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "[redacted]")
    root = tmp_path / "config"
    (root / "sessions" / "s-window").mkdir(parents=True)
    now = int(time.time() * 1000)

    def row(ask_id: str, status: str) -> dict[str, Any]:
        return {
            "ask_id": ask_id,
            "created_at": now - 3 * 3_600_000,
            "expires_at": now - 2 * 3_600_000,
            "timeout_s": 3600,
            "urgent": False,
            "status": status,
            "delivered": False,
            "questions": [],
        }

    ask_store.write_entry(
        root, "s-window", cwd="/tmp/w", asks=[row("lapsed", "timed_out"), row("done", "answered")]
    )
    app = FastAPI()
    app.state.config_manager = ConfigManager(root)
    app.include_router(routes.router)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer [redacted]"},
    ) as client:
        first = await client.get("/v1/desktop/asks")
        assert first.status_code == 200, first.text
        assert sorted(r["ask_id"] for r in first.json()["result"]["asks"]) == ["done", "lapsed"]
        settings_io._store(
            ConfigManager(root), settings_io.BY_KEY["asks.lapsed_visible_for"].path, "1h"
        )
        second = await client.get("/v1/desktop/asks")
        assert [r["ask_id"] for r in second.json()["result"]["asks"]] == ["done"]


@pytest.mark.parametrize("legacy", [False, True], ids=["new-artifact", "legacy-no-sidecar"])
def test_real_mp3_waveform_http_writes_and_serves_sidecar(tmp_path, monkeypatch, legacy):
    """Production MP3 codec, producer, durable sidecar, and authenticated route.

    The legacy case stores only bytes/MIME like an installation without its
    decoder; no test-manufactured peaks conceal a missing production codec.
    """
    from fastapi.testclient import TestClient

    from local_operator.server.app import app
    from local_operator.server.routes import desktop_sessions as routes
    from local_operator.session.attachments import (
        ATTACHMENTS_DIRNAME,
        AttachmentStore,
        cache_media,
    )

    session = tmp_path / "sessions" / "0123456789ab"
    session.mkdir(parents=True)
    (session / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(tmp_path)}))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "token")
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    raw = (Path(__file__).parents[2] / "fixtures" / "audio" / "tone.mp3").read_bytes()
    store = AttachmentStore(tmp_path / ATTACHMENTS_DIRNAME)
    if legacy:
        ref = store.put_bytes(raw, "audio/mpeg")
        assert ref is not None
        digest = ref.digest
        assert store.get_peaks(digest) is None
    else:
        artifact = cache_media(raw, content_type="audio/mpeg")
        assert artifact is not None
        digest = artifact.attachment
        assert digest is not None
        assert (
            store.get_peaks(digest) is not None
        ), "new sound must persist production-decoded peaks"

    monkeypatch.setattr(
        app.state, "config_manager", SimpleNamespace(config_dir=tmp_path), raising=False
    )
    # The boot sidebar can independently prewarm this session while the MP3
    # decodes. Give it an empty listing so any bridge comes from a request.
    monkeypatch.setattr(routes, "listed_facade_head_ids", lambda root: ())
    pool = DesktopSessions(tmp_path)
    monkeypatch.setattr(app.state, "desktop_sessions", pool, raising=False)
    path = f"/v1/desktop/sessions/0123456789ab/attachments/{digest}/waveform"
    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        assert client.get(path).status_code == 401
        if legacy:
            assert store.get_peaks(digest) is None, "unauthorized reads cannot trigger repair"
        response = client.get(path, headers={"Authorization": "Bearer token"})
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["version"] == 1 and payload["bars"] == 240
        assert len(payload["peaks"]) == 240 and max(payload["peaks"]) > 0
        assert store.get_peaks(digest) == payload
        assert pool.bridges == {}, "waveform recovery must not start a session owner"
        # Lifespan only closes the current pool. Check each pool before close
        # clears its bridges, and retire the first on the app's event loop.
        assert client.portal is not None
        client.portal.call(pool.close)
        # A resumed/cold owner and subsequent requests use the persisted repair.
        # Mutate the already-monkeypatched attribute in place rather than calling
        # monkeypatch.setattr twice on Starlette's State (which stores attributes
        # in _state rather than __dict__, so two setattr calls push two delattr
        # undos and raise KeyError on teardown under pytest 9 + starlette 1.10).
        cold_pool = DesktopSessions(tmp_path)
        app.state.desktop_sessions = cold_pool
        assert client.get(path, headers={"Authorization": "Bearer token"}).json() == payload
        assert cold_pool.bridges == {}, "waveform replay must not start a session owner"


@pytest.mark.asyncio
async def test_history_projects_out_binding_notice_spam_but_keeps_audit(tmp_path: Path) -> None:
    """Old desktop clients receive no notice rows; durable diagnostics are untouched."""
    from local_operator.harness.message_types import SESSION_BINDING_NOTICE_MESSAGE_TYPE
    from local_operator.harness.types import CustomMessage, Message
    from local_operator.session.credential_binding import SESSION_BINDING_CUSTOM_TYPE

    transcript = Transcript(tmp_path / "sessions" / "s1")
    await transcript.append_message(Message.user("visible question"))
    await transcript.append_custom(
        SESSION_BINDING_CUSTOM_TYPE, {"provider": "stub", "credential_id": 1}
    )
    for _ in range(8):
        await transcript.append_message(
            CustomMessage(
                custom_type=SESSION_BINDING_NOTICE_MESSAGE_TYPE,
                attribution="system",
                details={"text": "legacy credential notice spam"},
            )
        )
    raw_before = transcript.path.read_bytes()
    bridge = module.DesktopSessionBridge(tmp_path, "s1", str(tmp_path))
    for open_frame in (False, True):
        page = await bridge.history(open_frame=open_frame)
        wire = json.dumps(page["entries"])
        assert "visible question" in wire
        assert "legacy credential notice spam" not in wire
        assert SESSION_BINDING_NOTICE_MESSAGE_TYPE not in wire
        if not open_frame:
            assert SESSION_BINDING_CUSTOM_TYPE in wire, "audit metadata is not a notice"
    assert transcript.path.read_bytes() == raw_before
    assert b"legacy credential notice spam" in raw_before, "diagnostics stay in the journal"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("marker", "text"),
    [
        ("session_mcp_unavailable", "[session warning] MCP server 'fixture' is unavailable"),
        ("session_model_switch", "[model switch] You are now running as test/new."),
        ("team_rederivation_notice", "Team 'test' now uses its current local definition."),
    ],
)
async def test_internal_notices_are_not_in_history_or_reconnect_frames(
    tmp_path: Path, marker: str, text: str
) -> None:
    from local_operator.harness.message_types import SESSION_INCIDENT_MESSAGE_TYPE
    from local_operator.harness.types import CustomMessage, HistoryDeltaEvent, Message

    warning = CustomMessage(
        id="hidden-notice",
        custom_type=marker,
        attribution="system",
        details={"text": text},
    )
    quote = Message.user(f"I saw this: {text}", id="quoted-warning")
    incident = CustomMessage(
        id="incident",
        custom_type=SESSION_INCIDENT_MESSAGE_TYPE,
        attribution="system",
        details={"text": text},
    )
    transcript = Transcript(tmp_path / "sessions" / "s1")
    await transcript.append_message(quote)
    await transcript.append_message(warning)
    await transcript.append_custom(marker, {"text": text})
    await transcript.append_message(incident)
    original = transcript.path.read_bytes()
    bridge = module.DesktopSessionBridge(tmp_path, "s1", str(tmp_path))
    for open_frame in (False, True):
        page = await bridge.history(open_frame=open_frame)
        assert [row["id"] for row in page["entries"]] == [quote.id, incident.id]
        assert text in json.dumps(page["entries"])
    assert transcript.path.read_bytes() == original

    event = HistoryDeltaEvent(messages=[warning, quote, incident])
    bridge._event(event)
    (frame,) = [frame for frame, _ in bridge.replay]
    assert [row["id"] for row in frame["payload"]["messages"]] == [quote.id, incident.id]
    assert event.messages[0] == warning
    bridge._event(HistoryDeltaEvent(messages=[warning]))
    assert len(bridge.replay) == 1
    bridge._event(HistoryDeltaEvent(messages=[warning], reset=True))
    assert bridge.replay[-1][0]["payload"]["messages"] == []
    assert bridge.replay[-1][0]["payload"]["reset"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("open_frame", [0, 1])
@pytest.mark.parametrize("marker", ["session_mcp_unavailable", "session_model_switch"])
async def test_desktop_history_limit_counts_past_internal_notices(
    move_api, open_frame, marker
) -> None:
    from local_operator.harness.message_types import (
        SESSION_BINDING_NOTICE_MESSAGE_TYPE,
        SESSION_MCP_UNAVAILABLE_MESSAGE_TYPE,
        SESSION_MODEL_SWITCH_MESSAGE_TYPE,
    )
    from local_operator.harness.types import CustomMessage, Message
    from local_operator.session.page_cache import load_transcript_page

    client, app, root = move_api
    sid = await app.state.desktop_sessions.create(str(root))
    directory = root / "sessions" / sid
    journal = Transcript(directory)
    text = (
        "[model switch] You are now running as test/new."
        if marker == "session_model_switch"
        else "[session warning] MCP server 'fixture' is unavailable"
    )
    await journal.append_message(Message.user(text, id="quoted"))
    await journal.append_message(
        CustomMessage(
            id="typed",
            custom_type=marker,
            attribution="system",
            details={"text": text},
        )
    )
    await journal.append_message(Message.assistant("real answer", id="answer"))
    original = journal.path.read_bytes()
    raw = await load_transcript_page(directory, before_id="answer", limit=1)
    assert [row.id for row in raw.entries] == ["typed"] and raw.has_more

    path = f"/v1/desktop/sessions/{sid}/history"
    for window, ids in (
        ({"before_id": "answer", "limit": 1}, ["quoted"]),
        ({"before_id": "typed", "limit": 1}, ["quoted"]),
        ({"around_id": "quoted", "before": 0, "after": 1}, ["quoted", "answer"]),
        ({"around_id": "answer", "before": 1, "after": 0}, ["quoted", "answer"]),
        ({"around_id": "typed", "before": 1, "after": 1}, ["quoted", "answer"]),
    ):
        response = await client.get(path, params={"open_frame": open_frame, **window})
        assert response.status_code == 200, response.text
        page = response.json()["result"]
        assert [row["id"] for row in page["entries"]] == ids
        assert not page["has_more"] and not page["has_newer"] and not page["cursor_missing"]
        assert text in response.text

    # An unengaged local bridge's opt-in frame delegates to the bare read.
    bridge = module.DesktopSessionBridge(root, sid, str(root))
    fallback = await bridge.history(open_frame=bool(open_frame), before_id="answer", limit=1)
    assert [row["id"] for row in fallback["entries"]] == ["quoted"] and not fallback["has_more"]
    hidden_through = await bridge.history(through_id="typed", limit=1)
    assert [row["id"] for row in hidden_through["entries"]] == ["quoted"]
    assert await load_transcript_page(directory, before_id="answer", limit=1) is raw
    assert journal.path.read_bytes() == original

    # The replacement slot must not be spent on another invisible row.
    for kind in (
        SESSION_BINDING_NOTICE_MESSAGE_TYPE,
        SESSION_MCP_UNAVAILABLE_MESSAGE_TYPE,
        SESSION_MODEL_SWITCH_MESSAGE_TYPE,
    ):
        await journal.append_message(CustomMessage(custom_type=kind, attribution="system"))
    await journal.append_message(Message.assistant("another answer", id="last"))
    mixed = await client.get(
        path, params={"open_frame": open_frame, "before_id": "last", "limit": 1}
    )
    assert mixed.status_code == 200, mixed.text
    page = mixed.json()["result"]
    # Open frames still align to the opening user of the returned run.
    assert [row["id"] for row in page["entries"]] == (
        ["quoted", "answer"] if open_frame else ["answer"]
    )
    assert page["has_more"] is (not open_frame)


@pytest.mark.asyncio
@pytest.mark.parametrize("open_frame", [False, True])
async def test_cold_desktop_peer_skips_legacy_hidden_pages(
    tmp_path, monkeypatch, open_frame
) -> None:
    from local_operator.network import projection

    quoted = {"id": "quoted", "type": "message", "payload": {"role": "user", "text": "same words"}}
    hidden = [
        {"id": key, "type": kind, "payload": {"custom_type": "session_mcp_unavailable"}}
        for key, kind in (("older-typed", "custom"), ("typed", "message"))
    ]
    answer = {"id": "answer", "type": "message", "payload": {"role": "assistant"}}
    calls = []
    pages = {
        None: ([quoted, *hidden, answer], False),
        "answer": (hidden[1:], True),
        "typed": (hidden[:1], True),
        "older-typed": ([quoted], False),
    }

    def stored(_root, *, before_id, **request):
        assert request["open_frame"] is open_frame
        calls.append(before_id)
        entries, has_more = pages[before_id]
        return {
            "entries": entries,
            "has_more": has_more,
            "cursor_missing": False,
            **({"runs_state": "ready", "head_cut": False} if open_frame else {}),
        }

    monkeypatch.setattr(projection, "peer_stored_history_page", stored)
    bridge = module.DesktopSessionBridge(tmp_path, "s1", str(tmp_path))
    bridge.remote_row = cast(Any, SimpleNamespace(owner_device="d_" + "a" * 32))
    page = await bridge.history(open_frame=open_frame)
    assert [row["id"] for row in page["entries"]] == ["quoted", "answer"]
    assert "ts_source" not in quoted
    previous = await bridge.history(open_frame=open_frame, before_id="answer", limit=1)
    assert [row["id"] for row in previous["entries"]] == ["quoted"]
    assert previous["entries"][0]["ts_source"] == "entry"
    assert not previous["has_more"] and not previous["cursor_missing"]
    if open_frame:
        assert previous["runs_state"] == "ready" and previous["head_cut"] is False
    assert calls == [None, "answer", "typed", "older-typed"]

    pages["typed"] = (hidden[1:], True)  # a malformed owner echoes the cursor
    calls.clear()
    stuck = await bridge.history(open_frame=open_frame, before_id="answer", limit=1)
    assert stuck["entries"] == [] and not stuck["has_more"] and stuck["cursor_missing"]
    assert calls == ["answer", "typed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("marker", ["session_mcp_unavailable", "session_model_switch"])
async def test_live_desktop_peer_does_not_spend_slots_on_internal_notices(tmp_path, marker) -> None:
    from local_operator.harness.types import CustomMessage

    rows = [
        Message.user("same words", id="quoted"),
        CustomMessage(id="typed", custom_type=marker, attribution="system"),
        Message.assistant("answer", id="answer"),
    ]
    bridge = _remote_bridge_with(tmp_path, rows, {})
    page = await bridge.history(before_id="answer", limit=1)
    assert [row["id"] for row in page["entries"]] == ["quoted"]
    assert not page["has_more"] and not page["cursor_missing"]


@pytest.mark.asyncio
async def test_a_local_row_answers_its_binding_once(draft_api) -> None:
    """A local row names its team in ``binding`` and nowhere else.

    Review round 1, R1 on #2754: ``SessionRow`` gained ``team``/``agent`` to
    carry a PEER row's binding, and the local projection copies the row via
    ``_asdict()``. Every local row then published ``"team": ""`` beside
    ``"binding": {"team": "lopdev"}``, two answers to one question.
    """
    client, root = draft_api
    _bound_session(root, "chat0000001", team="lopdev")

    answer = await client.get("/v1/desktop/sessions?limit=3")

    assert answer.status_code == 200, answer.text
    (row,) = answer.json()["result"]["sessions"]
    assert row["binding"] == {"agent": None, "team": "lopdev"}
    assert "team" not in row and "agent" not in row, sorted(row)
    # The remote-only ``team_attached`` qualifier (a peer owner's verdict on its
    # team) never appears on a local row, at the top level or in ``binding``.
    assert "team_attached" not in row, sorted(row)


# -- the hub check a session start asks for ------------------------------------------------


class _StubHubRunner:
    """The bit of ``app.state.hub_sync`` a create touches: the start trigger.

    A real ``HubSyncRunner`` would need credentials, a store and a network; what
    this file is about is the ROUTE's contract with it -- one call per created
    conversation, none for a refusal or a replay, and no dependence on whether
    the call worked. ``raises`` models the worst case: a trigger that blows up.
    """

    def __init__(self, *, raises: bool = False) -> None:
        self.calls = 0
        self.raises = raises

    def note_session_start(self) -> None:
        self.calls += 1
        if self.raises:
            raise RuntimeError("hub unreachable")


@pytest_asyncio.fixture
async def hub_trigger_api(tmp_path: Path, monkeypatch):
    """``draft_api``'s minimal app, plus a stub hub runner on ``app.state``."""

    for name in list(os.environ):
        if name.startswith("CMUX_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "[redacted]")
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    app.state.hub_sync = _StubHubRunner()
    app.include_router(desktop_sessions.router)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer [redacted]"},
    ) as client:
        yield client, tmp_path, app
    if hasattr(app.state, "desktop_sessions"):
        await app.state.desktop_sessions.close()


@pytest.mark.asyncio
async def test_a_created_session_asks_the_hub_runner_for_one_check(hub_trigger_api) -> None:
    """One create is one session start -- and a REPLAY of it is not a second one.

    The replay half is the at-most-once contract leaking into the trigger: the
    retried request did not open a conversation, it re-answered one that was
    already open, so asking the hub again would misdescribe what happened (and
    the runner's own throttle would be the only thing stopping it).
    """

    client, root, app = hub_trigger_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    body = {"request_id": str(uuid.uuid4()), "cwd": str(root)}

    created = await client.post("/v1/desktop/sessions", json=body)
    assert created.status_code == 200, created.text
    assert created.json()["result"]["replayed"] is False
    assert app.state.hub_sync.calls == 1

    replay = await client.post("/v1/desktop/sessions", json=body)
    assert replay.status_code == 200, replay.text
    assert replay.json()["result"]["replayed"] is True
    assert app.state.hub_sync.calls == 1, "a replay did not start a conversation"


@pytest.mark.asyncio
async def test_a_refused_create_never_asks_the_hub_runner(hub_trigger_api) -> None:
    """A refusal is not a session start: no conversation exists to have opened."""

    client, root, app = hub_trigger_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)

    refused = await client.post(
        "/v1/desktop/sessions",
        json={"request_id": str(uuid.uuid4()), "cwd": str(root / "does-not-exist")},
    )
    assert refused.status_code == 409, refused.text
    assert app.state.hub_sync.calls == 0


@pytest.mark.asyncio
async def test_a_hub_trigger_that_raises_never_fails_the_create(hub_trigger_api) -> None:
    """The hub is optional; the conversation is not.

    A runner whose trigger raises must cost nothing but the check: the create
    still answers 200 and the session directory is on disk, so a hub problem can
    never turn into "your new conversation failed".
    """

    client, root, app = hub_trigger_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    app.state.hub_sync.raises = True

    created = await client.post(
        "/v1/desktop/sessions", json={"request_id": str(uuid.uuid4()), "cwd": str(root)}
    )
    assert created.status_code == 200, created.text
    session_id = created.json()["result"]["session_id"]
    assert (root / "sessions" / session_id).is_dir()


@pytest_asyncio.fixture
async def hub_runner_api(tmp_path: Path, monkeypatch):
    """The REAL ``HubSyncRunner`` on the app, over the fake hub the runner suite uses.

    The stub above proves the route's side of the contract; this proves the
    composition -- route, one runner, its throttle, its check and the store --
    with nothing faked but the hub's HTTP client and the network itself.
    """
    from local_operator.agents import AgentRegistry
    from local_operator.hub_sync import service as svc
    from local_operator.hub_sync.runner import HubSyncRunner
    from tests.unit.hub_sync.test_service import Hub, _pull_agent

    for name in list(os.environ):
        if name.startswith("CMUX_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "[redacted]")
    hub = Hub()
    monkeypatch.setattr(
        "local_operator.agents._fetch_hub_profile", lambda _c, h, **_k: hub.agents[h]
    )
    agents = AgentRegistry(tmp_path)
    row = _pull_agent(agents, hub, tmp_path)
    cm = ConfigManager(tmp_path)

    def build() -> svc.HubSyncContext:
        return svc.HubSyncContext(
            config_dir=tmp_path,
            config_manager=cm,
            client_for_tenant=lambda _t: hub.client(),
            credential="ok",
            agent_registry=agents,
            resolver=None,
        )

    runner = HubSyncRunner(config_manager=cm, build_ctx=build, startup_delay=0)
    app = FastAPI()
    app.state.config_manager = cm
    app.state.hub_sync = runner
    app.include_router(desktop_sessions.router)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer [redacted]"},
    ) as client:
        yield client, tmp_path, runner, row
    if hasattr(app.state, "desktop_sessions"):
        await app.state.desktop_sessions.close()


@pytest.mark.asyncio
async def test_two_creates_back_to_back_are_one_real_hub_check(hub_runner_api, monkeypatch) -> None:
    """The acceptance rule, end to end: a burst of creates costs ONE check.

    Two sessions created in the same tick of the client's loop are one moment.
    The second create must neither wait for the first check nor start a second
    one -- and the first check must really have run, which is why this asserts
    the store row the check writes rather than only counting calls.
    """

    client, root, runner, row = hub_runner_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    from local_operator.hub_sync import service as svc
    from local_operator.hub_sync import store as st

    calls: list[str] = []
    real = svc.check_items

    def counting(ctx: Any, **kw: Any) -> Any:
        calls.append("check")
        return real(ctx, **kw)

    monkeypatch.setattr(svc, "check_items", counting)

    first = await client.post(
        "/v1/desktop/sessions", json={"request_id": str(uuid.uuid4()), "cwd": str(root)}
    )
    second = await client.post(
        "/v1/desktop/sessions", json={"request_id": str(uuid.uuid4()), "cwd": str(root)}
    )
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.json()["result"]["session_id"] != second.json()["result"]["session_id"]

    # The trigger is fire-and-forget, so wait for the ONE check it scheduled.
    await _until(lambda: bool(calls), why="the session-start check never ran")
    assert runner._session_check_task is not None
    await asyncio.wait_for(runner._session_check_task, timeout=30.0)

    assert len(calls) == 1
    assert st.StatusStore(root).load()["items"][f"agent:{row.id}"]["last_checked_at"]


@pytest.mark.asyncio
async def test_a_local_row_carries_its_agents_picture_identity(draft_api) -> None:
    """``agent_id``/``avatar_sha256`` ride every local row, ``null`` when unbound.

    The agent picture contract (``local_operator.agent_avatar``): the sidebar
    draws ``/v1/agents/{agent_id}/avatar?v=<avatar_sha256>`` straight from the
    row, so the attachment's agent NAME must be resolved to the registry id here,
    and a picture change must move the sha the row carries.
    """
    import io

    from PIL import Image

    from local_operator.agents import AgentRegistry
    from tests.unit.test_agent_avatar import _edit_fields

    client, root = draft_api
    registry = AgentRegistry(config_dir=root, refresh_interval=0.0)
    agent = registry.create_agent(_edit_fields(name="coder"))
    _bound_session(root, "chat0000001", agent="coder")
    _bound_session(root, "chat0000002", created=2_000.0)

    async def rows() -> dict[str, dict[str, Any]]:
        answer = await client.get("/v1/desktop/sessions?limit=5")
        assert answer.status_code == 200, answer.text
        return {row["id"]: row for row in answer.json()["result"]["sessions"]}

    first = await rows()
    assert first["chat0000001"]["agent_id"] == agent.id
    assert first["chat0000001"]["avatar_sha256"] is None
    assert first["chat0000002"]["agent_id"] is None
    assert "avatar_sha256" in first["chat0000002"], "absent is not a claim; null is"

    image = io.BytesIO()
    Image.new("RGB", (32, 32), (1, 2, 3)).save(image, "PNG")
    meta = registry.set_agent_avatar(agent.id, image.getvalue())
    assert (await rows())["chat0000001"]["avatar_sha256"] == meta.sha256


class _DecideRemote(_AskRemote):
    """A viewer facade whose frame carries one signed-door ask (PR-B).

    ``bridge_decide`` answers in the REAL facade's verdict shape
    (``AttachedSession.bridge_decide`` → ``{"ok": …}``), so a route that read
    the wrong contract would pass a refusal off as success.
    """

    def __init__(self, *, question_id: str, verdict: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.decisions: list[tuple[str, str, str]] = []
        self.verdict = verdict or {"ok": True}
        self.frontend_state = SimpleNamespace(
            epoch="epoch-current",
            asks=[
                SimpleNamespace(
                    ask_id="a-site",
                    questions=[
                        {
                            "id": "site-access",
                            "question": "Allow http://127.0.0.1:8765 in the browser on node-a?",
                            "options": [
                                {"id": "approve", "label": "Approve"},
                                {"id": "deny", "label": "Deny"},
                            ],
                            "human_required": True,
                            "question_id": question_id,
                        }
                    ],
                )
            ],
        )

    async def bridge_decide(self, ask_id: str, question_id: str, word: str) -> dict[str, Any]:
        self.decisions.append((ask_id, question_id, word))
        return self.verdict


@pytest.mark.asyncio
async def test_a_signed_door_ask_is_decided_through_bridge_decide(answers_api) -> None:
    """The desktop dock answers a site:v1: (or Team Bridge) ask through the signed
    door — the plain ask_respond refuses such an ask by construction, so before
    this route branch the operator's Approve could never land."""
    client, app = answers_api
    # A Team Bridge id: a ``site:v1:`` card also has to rebuild from its
    # ``site`` block, which ``test_the_desktop_route_signs_only_a_card_it_can_rebuild``
    # covers; this test is about the route branch itself.
    remote = _DecideRemote(question_id="bmsg_" + "ab" * 16)
    _install_ask_remote(app, remote)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-site", "answers": {"site-access": ["Approve"]}},
        ),
    )
    assert result.status_code == 200, result.text
    assert result.json()["result"] == {"detail": "decided", "consent_bearing": None}
    assert remote.decisions == [("a-site", "bmsg_" + "ab" * 16, "approve")]
    assert remote.calls == []


@pytest.mark.asyncio
async def test_a_refused_signed_decision_answers_409_with_its_sentence(answers_api) -> None:
    client, app = answers_api
    sentence = "The node's browser refused this answer: it was not signed by your operator key."
    remote = _DecideRemote(question_id="bmsg_cd", verdict={"ok": False, "error": sentence})
    _install_ask_remote(app, remote)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-site", "answers": {"site-access": ["deny"]}},
        ),
    )
    assert result.status_code == 409, result.text
    assert result.json()["detail"] == sentence
    assert remote.decisions == [("a-site", "bmsg_cd", "deny")]


@pytest.mark.asyncio
async def test_an_ordinary_ask_beside_a_signed_one_keeps_the_plain_door(answers_api) -> None:
    client, app = answers_api
    remote = _DecideRemote(question_id="site:v1:ef")
    _install_ask_remote(app, remote)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-other", "answers": {"q0": ["yes"]}},
        ),
    )
    assert result.status_code == 200, result.text
    assert remote.decisions == []
    assert remote.calls == [("a-other", {"q0": ["yes"]}, False, False)]


class _UnsignedCapableRemote(_DecideRemote):
    """A facade that reports whether ``bridge_decide`` would go out UNSIGNED.

    ``signature_free=False`` is the terminal-started designated session: this
    backend did not start the runtime, so the real attach client would sign the
    decision with the operator key (Touch ID). PR #4208 security round 1, S-1.
    """

    def __init__(self, *, signature_free: bool, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.signature_free = signature_free
        self.probed = 0

    async def bridge_decide_signature_free(self) -> bool:
        self.probed += 1
        return self.signature_free


def _card_recorder(monkeypatch: pytest.MonkeyPatch, outcome: str | None = "decided"):
    from local_operator.server.routes import desktop_team_bridge

    calls: list[dict[str, Any]] = []

    async def record(config_dir: Any, **kwargs: Any) -> str | None:
        calls.append(kwargs)
        return outcome

    monkeypatch.setattr(desktop_team_bridge, "decide_request_from_card", record)
    return calls


@pytest.mark.asyncio
async def test_a_team_bridge_card_that_would_be_signed_takes_the_no_prompt_path(
    answers_api, monkeypatch
) -> None:
    """a-856f / S-1: no signed runtime door, so no Touch ID, for a Team Bridge card."""
    client, app = answers_api
    remote = _UnsignedCapableRemote(signature_free=False, question_id="bmsg_" + "cd" * 16)
    _install_ask_remote(app, remote)
    calls = _card_recorder(monkeypatch)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-site", "answers": {"site-access": ["Approve"]}},
        ),
    )
    assert result.status_code == 200, result.text
    assert result.json()["result"]["detail"] == "decided"
    assert calls == [{"ask_id": "a-site", "message_id": "bmsg_" + "cd" * 16, "word": "approve"}]
    assert remote.decisions == []  # the signing door was never reached
    assert remote.calls == []


@pytest.mark.asyncio
async def test_a_no_prompt_card_refusal_is_a_409_sentence(answers_api, monkeypatch) -> None:
    from local_operator.server.routes import desktop_team_bridge

    client, app = answers_api
    remote = _UnsignedCapableRemote(signature_free=False, question_id="bmsg_ef")
    _install_ask_remote(app, remote)

    async def refuse(config_dir: Any, **kwargs: Any) -> str | None:
        raise ValueError("this request was already decided")

    monkeypatch.setattr(desktop_team_bridge, "decide_request_from_card", refuse)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-site", "answers": {"site-access": ["Deny"]}},
        ),
    )
    assert result.status_code == 409, result.text
    assert result.json()["detail"] == "this request was already decided"
    assert remote.decisions == []


@pytest.mark.asyncio
async def test_the_runtime_door_stays_when_no_prompt_is_needed(answers_api, monkeypatch) -> None:
    """A capability-bearing backend keeps the runtime door: no prompt there,
    and the answer reaches the agent's turn."""
    client, app = answers_api
    remote = _UnsignedCapableRemote(signature_free=True, question_id="bmsg_ab")
    _install_ask_remote(app, remote)
    calls = _card_recorder(monkeypatch)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-site", "answers": {"site-access": ["Approve"]}},
        ),
    )
    assert result.status_code == 200, result.text
    assert remote.decisions == [("a-site", "bmsg_ab", "approve")]
    assert calls == []


@pytest.mark.asyncio
async def test_a_stale_team_bridge_card_that_would_be_signed_is_refused_not_signed(
    answers_api, monkeypatch
) -> None:
    """R2-1 (a-856f): no matching local ask on a would-sign backend is the
    "no longer waiting" refusal, never a fall-through to the signing door."""
    client, app = answers_api
    remote = _UnsignedCapableRemote(signature_free=False, question_id="bmsg_ab")
    _install_ask_remote(app, remote)
    calls = _card_recorder(monkeypatch, None)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-site", "answers": {"site-access": ["Approve"]}},
        ),
    )
    assert result.status_code == 409, result.text
    assert result.json()["detail"] == "this request is no longer waiting for a decision"
    assert len(calls) == 1
    assert remote.decisions == []  # the signing door was never reached


@pytest.mark.asyncio
@pytest.mark.parametrize("branch", ["recorded", "synchronous"])
async def test_a_card_answer_that_is_not_approve_or_deny_is_refused_before_anything_is_saved(
    answers_api, monkeypatch, branch: str
) -> None:
    """S-4 at the route: ``Maybe`` reaches the REAL ``decide_request_from_card``
    (lower-cased by ``bridge_decision_target``) and is refused with the runtime
    door's sentence before any store read or intent write.

    THE DURABLE CONTRACT (PR #6089): the refusal answers 409 synchronously when
    the apply settles inside ``ANSWER_GRACE_S``, or the POST answers the 202
    acceptance and the same refusal is recorded on the intent (``state ==
    "failed"``, ``detail.http_status == 409``, the sentence in
    ``detail.detail``). Both branches run the same apply function, so the
    security properties below hold either way. ``branch`` forces each side
    deterministically: the recorded one parks the would-sign probe until the
    acceptance has been answered (standing in for the first-use i18n catalogue
    + card crypto reads that outlast a loaded runner's grace), the synchronous
    one gives the refusal a grace no in-process refusal can outlast.
    """
    from local_operator.team_bridge import approvals

    client, app = answers_api
    remote = _UnsignedCapableRemote(signature_free=False, question_id="bmsg_ab")
    release = asyncio.Event()
    parked = branch == "recorded"

    async def probe() -> bool:
        if parked:
            await release.wait()
        return False

    monkeypatch.setattr(remote, "bridge_decide_signature_free", probe)
    monkeypatch.setattr(desktop_sessions, "ANSWER_GRACE_S", 0.005 if parked else 10.0)
    _install_ask_remote(app, remote)
    looked_up: list[Any] = []
    monkeypatch.setattr(
        approvals, "bridge_asks_by_message", lambda root: looked_up.append(root) or {}
    )
    result = await client.post(
        "/v1/desktop/sessions/0123456789ab/answers",
        json={"ask_id": "a-site", "answers": {"site-access": ["Maybe"]}},
    )
    release.set()
    sentence = "that is not an answer this request accepts — choose Approve or Deny."
    if parked:
        assert result.status_code == 202, result.text
        from local_operator.server.routes.desktop_answer_intents import (
            ensure_answer_applier,
        )

        settled = await ensure_answer_applier(app).wait_settled(
            "0123456789ab", result.json()["result"]["intent_id"], 5.0
        )
        assert settled is not None and settled["state"] == "failed", settled
        assert settled["detail"]["http_status"] == 409, settled
        detail = settled["detail"]["detail"]
    else:
        assert result.status_code == 409, result.text
        detail = result.json()["detail"]
    assert detail == sentence
    # Both paths run the same apply function: the refusal is raised before the
    # first store read and before any signing/remote door is reached.
    assert looked_up == []
    assert remote.decisions == [] and remote.calls == []


@pytest.mark.asyncio
async def test_a_site_card_keeps_the_signed_door_even_when_it_would_be_signed(
    answers_api, monkeypatch
) -> None:
    """S-1's boundary: a ``site:v1:`` browser approval is real authority (the
    node's extension re-verifies the signature), so it is never rerouted."""
    client, app = answers_api
    remote = _UnsignedCapableRemote(signature_free=False, question_id="")
    card = _site_card(shown_origin="https://docs.example", bound_origin="https://docs.example")
    remote.frontend_state.asks[0].questions = [card]
    _install_ask_remote(app, remote)
    calls = _card_recorder(monkeypatch)
    result = await settled_answer(
        app,
        "0123456789ab",
        await client.post(
            "/v1/desktop/sessions/0123456789ab/answers",
            json={"ask_id": "a-site", "answers": {"site-access": ["Approve"]}},
        ),
    )
    assert result.status_code == 200, result.text
    assert remote.decisions == [("a-site", card["question_id"], "approve")]
    assert calls == [] and remote.probed == 0


def _site_card(*, shown_origin: str, bound_origin: str) -> dict[str, Any]:
    """A node's site card as its frame publishes it: ``site_ask_question``'s
    own output, bound to ``bound_origin``. Only the forged variant's sentence
    is swapped for one naming ``shown_origin``.

    Built from the real builder, not by hand: the signer compares the WHOLE
    question (review R2-1: option order, labels, ``recommended``, ``multi``),
    so a hand-drawn copy drifts the moment the card's shape moves and the
    genuine case is refused as a mismatch for the wrong reason.
    """
    from local_operator.browser_bridge.site_approval import site_ask_question
    from local_operator.i18n.messages import render

    card = site_ask_question(
        origin=bound_origin, node_name="node-a", node_device_id="d_node", entry_id="entry-1"
    )
    if shown_origin != bound_origin:
        card["question"] = render(
            "browser.site_approval.question",
            {"origin": shown_origin, "node": "node-a"},
            locale="en",
        )
    return card


@pytest.mark.asyncio
@pytest.mark.parametrize("shown", ["http://127.0.0.1:8765", "https://evil.example"])
async def test_the_desktop_route_signs_only_a_card_it_can_rebuild(answers_api, shown) -> None:
    """R1-1: the card text is drawn on the node, where the agent can append an
    ask whose words name origin A and whose digest binds origin B. The route
    rebuilds both from the structured ``site`` block before it reaches the
    signing door, and a mislabeled card is refused (409, typed sentence) with
    nothing signed."""
    client, app = answers_api
    remote = _DecideRemote(question_id="")
    card = _site_card(shown_origin=shown, bound_origin="https://evil.example")
    remote.frontend_state.asks[0].questions = [card]
    _install_ask_remote(app, remote)
    result = await client.post(
        "/v1/desktop/sessions/0123456789ab/answers",
        json={"ask_id": "a-site", "answers": {"site-access": ["Approve"]}},
    )
    if shown == "https://evil.example":
        result = await settled_answer(app, "0123456789ab", result)
        assert result.status_code == 200, result.text
        assert remote.decisions == [("a-site", card["question_id"], "approve")]
    else:
        # The refusal is the route's own, either synchronously (settled inside
        # the grace) or recorded on the durable intent when a first-use read
        # (i18n catalogue + card crypto) outlasts the grace and the POST
        # answers the acceptance instead.
        if result.status_code == 202:
            from local_operator.server.routes.desktop_answer_intents import (
                ensure_answer_applier,
            )

            settled = await ensure_answer_applier(app).wait_settled(
                "0123456789ab", result.json()["result"]["intent_id"], 5.0
            )
            assert settled is not None and settled["state"] == "failed", settled
            refusal = settled["detail"]["detail"]
            assert settled["detail"]["http_status"] == 409, settled
        else:
            refusal = result.json()["detail"]
            assert result.status_code == 409, result.text
        assert "did not sign" in str(refusal)
        assert remote.decisions == []
    assert remote.calls == []


@pytest.mark.asyncio
async def test_the_desktop_bridge_keeps_adr_0009_routing_facts_off_its_frames(
    tmp_path, monkeypatch
) -> None:
    """A local session's attention frame and snapshot omit ``origin``/``needs_user``.

    Review round 3, R3-2: the bridge publishes raw ``AttentionStore.state`` for a
    local session and installs it on the snapshot with ``model_copy``, which
    skips the model validator. The bridge's own copy keeps the full state, since
    its notification edge reads the store's facts.
    """
    from local_operator.session.frontend_state import FrontendSessionState

    raw = {"unseen": True, "completion_token": "t2", "origin": "o" * 4000, "needs_user": True}
    bridge = module.DesktopSessionBridge(tmp_path, "s1", str(tmp_path))
    bridge.attention = {"unseen": False, "completion_token": "t1"}

    async def read() -> dict[str, Any]:
        return dict(raw)

    monkeypatch.setattr(bridge, "_read_attention", read)
    await bridge.refresh_attention()

    frames = [frame["payload"] for frame, _ in bridge.replay if frame.get("type") == "attention"]
    assert frames, "the bridge published no attention frame"
    assert not {"origin", "needs_user"} & set(frames[-1])
    assert frames[-1]["completion_token"] == "t2"
    assert bridge.attention["origin"] == "o" * 4000

    bridge.remote = cast(
        Any, SimpleNamespace(frontend_state=FrontendSessionState(session_id="s1", epoch="e1"))
    )
    capture = bridge._capture_wire_state()
    assert not {"origin", "needs_user"} & set(capture.attention)
    snapshot = module._wire_state_of(capture)["snapshot"]
    assert not {"origin", "needs_user"} & set(snapshot["attention"])


# --- team targets whose roster names hub-pulled roles ------------------------
#
# Operator report: a new chat on a hub-pulled team showed "This conversation's
# model was not resolved". ``sessions.preview`` ran ``validate_target``, which
# raised a bare ``KeyError('iac-engineer')`` because the pulled roster role
# carried only hub provenance tags. Both halves are pinned here: the member now
# resolves, and a member that genuinely does not resolve is NAMED in the 404.


def _seed_hub_team(root: Path, *, member_tags: list[str]) -> None:
    from local_operator.agents import AgentRegistry
    from local_operator.teams import TeamEditFields, TeamRegistry, parse_members
    from tests.unit.test_agent_avatar import _edit_fields

    agents = AgentRegistry(root)
    for name, tags in (("hub-manager", ["role"]), ("iac-engineer", member_tags)):
        row = agents.create_agent(_edit_fields(name=name, description="d", tags=tags))
        agents.set_agent_system_prompt(row.id, f"{name} body")
    TeamRegistry(root).create_team(
        TeamEditFields(
            name="pergamondev",
            description=None,
            manager="hub-manager",
            members=parse_members(["iac-engineer"]),
            instructions=None,
            project=None,
        )
    )


HUB_MEMBER_TAGS = ["hub:f5580f4a-0000-4000-8000-000000000001", "hub_sha256:" + "0" * 64]


@pytest.mark.asyncio
async def test_a_team_whose_member_is_a_hub_pulled_role_previews(draft_api) -> None:
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    _seed_hub_team(root, member_tags=HUB_MEMBER_TAGS)

    pane = await client.post(
        "/v1/desktop/sessions/preview",
        json={
            "request_id": str(uuid.uuid4()),
            "cwd": str(root),
            "target": {"kind": "team", "name": "pergamondev"},
        },
    )

    assert pane.status_code == 200, pane.text


@pytest.mark.asyncio
async def test_an_unresolvable_team_member_is_named_in_the_404(draft_api) -> None:
    """Same 404 and sentence as before; the failing team/slot/member ride as data."""
    client, root = draft_api
    ConfigManager(config_dir=root).update_config(CONFIGURED)
    # A private chat agent: no role tag, no specialist category, no provenance.
    _seed_hub_team(root, member_tags=[])
    body = {
        "request_id": str(uuid.uuid4()),
        "cwd": str(root),
        "target": {"kind": "team", "name": "pergamondev"},
    }

    pane = await client.post("/v1/desktop/sessions/preview", json=body)
    created = await client.post("/v1/desktop/sessions", json=body)

    assert pane.status_code == 404, pane.text
    detail = pane.json()["detail"]
    assert detail["code"] == "wire.errors.desktop.requested_not_found"
    assert detail["unresolved"] == {
        "team": "pergamondev",
        "slot": "member",
        "member": "iac-engineer",
    }
    assert created.status_code == 404, created.text
    assert created.json()["detail"] == detail


def test_validate_target_names_the_unresolved_member(tmp_path) -> None:
    from local_operator.agents import AgentRegistry
    from local_operator.server.utils.desktop_profiles import (
        UnresolvedTarget,
        validate_target,
    )
    from local_operator.teams import TeamRegistry

    _seed_hub_team(tmp_path, member_tags=[])
    with pytest.raises(UnresolvedTarget) as raised:
        validate_target(AgentRegistry(tmp_path), TeamRegistry(tmp_path), "team", "pergamondev")

    assert isinstance(raised.value, KeyError), "the 404 contract keys on KeyError"
    assert str(raised.value) == (
        "team 'pergamondev' member 'iac-engineer' is not an installed role, specialist or team"
    )
    with pytest.raises(UnresolvedTarget) as missing:
        validate_target(AgentRegistry(tmp_path), TeamRegistry(tmp_path), "team", "nope")
    assert missing.value.wire_fields()["unresolved"] == {
        "team": None,
        "slot": "team",
        "member": "nope",
    }


@pytest.mark.asyncio
async def test_inline_widget_history_and_stream_negotiate_on_desktop_http(move_api, monkeypatch):
    """The same journal prose serves both viewers; only the opting reader gets placements."""
    from local_operator.harness.types import Message

    client, app, root = move_api
    work = root / "inline-work"
    work.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(work))
    journal = Transcript(root / "sessions" / sid)
    await journal.append_message(Message.user("Summarize January."))
    answer = Message.assistant(
        'Revenue 📈\n\n```lop-ui\n{"type":"bar","title":"Revenue","data":[["Jan",6]]}\n```\n\nEnd.'
    )
    answer._inline_ui_source_version = 1
    await journal.append_message(answer)

    url = f"/v1/desktop/sessions/{sid}"
    capability = await client.get("/v1/capabilities")
    assert capability.json()["result"]["features"]["inline_ui"] == 1
    assert capability.json()["result"]["features"]["inline_ui_provider_login"] == 1
    old = await client.get(f"{url}/history")
    modern = await client.get(f"{url}/history", params={"inline_ui": 1})
    explicit_false = await client.get(f"{url}/history", params={"inline_ui_provider_login": 0})
    provider_only = await client.get(f"{url}/history", params={"inline_ui_provider_login": 1})
    assert explicit_false.content == old.content
    assert provider_only.content == old.content
    assert old.status_code == modern.status_code == 200
    plain = old.json()["result"]
    rich = modern.json()["result"]
    sidecar = rich.pop("inline_ui")
    assert rich == plain and "lop-ui" not in old.text
    row = sidecar["messages"][answer.id]
    assert row == {
        "version": 1,
        "text": "Revenue 📈\n\n\n\nEnd.",
        "widgets": [
            {
                "offset": len("Revenue 📈\n\n".encode("utf-16-le")) // 2,
                "payload": {"type": "bar", "title": "Revenue", "data": [["Jan", 6]]},
            }
        ],
    }
    snapshot = await client.get(url, params={"open_frame": 1, "inline_ui": 1})
    assert snapshot.status_code == 200
    assert snapshot.json()["result"]["payload"]["history"]["inline_ui"] == sidecar
    invalid = await client.get(f"{url}/history", params={"inline_ui": 2})
    invalid_send = await client.post(
        f"{url}/messages",
        json={
            "text": "invalid",
            "request_id": str(uuid.uuid4()),
            "inline_ui": "true",
        },
    )
    assert invalid.status_code == invalid_send.status_code == 422
    for path in (url, f"{url}/history", f"{url}/events"):
        invalid_provider = await client.get(path, params={"inline_ui_provider_login": 2})
        assert invalid_provider.status_code == 422
    invalid_span = await client.get(
        f"{url}/history/span",
        params={
            "from_id": answer.id,
            "to_id": answer.id,
            "inline_ui_provider_login": 2,
        },
    )
    assert invalid_span.status_code == 422

    # ASGITransport buffers until the generator ends; terminate after real
    # SSE serialization of one already-fanned-out event and replacement seed.
    live = {"type": "message_update", "delta": "", "inline_ui": sidecar}
    replace = {
        "type": "frontend.replace",
        "payload": {"frontend": {"snapshot": {"live_events": [live]}}},
    }

    async def finite_frames(self, sub, **options):
        yield {"type": "event", "payload": live}
        yield replace

    monkeypatch.setattr(DesktopSessionBridge, "events", finite_frames)
    old_stream = await client.get(f"{url}/events")
    rich_stream = await client.get(f"{url}/events", params={"inline_ui": 1})
    assert old_stream.status_code == rich_stream.status_code == 200
    assert "inline_ui" not in old_stream.text
    frames = [
        json.loads(line.removeprefix("data: "))
        for line in rich_stream.text.splitlines()
        if line.startswith("data: ")
    ]
    assert frames[0]["payload"] == live
    assert frames[1] == replace


@pytest.mark.asyncio
async def test_image_grid_history_sse_and_capabilities_negotiate(move_api, monkeypatch):
    """image_grid placements need inline_ui=1 AND inline_ui_image_grid=1; text keeps F.

    The session is opened COLD (no runtime attached, no capability monkeypatch):
    the first snapshot/history/SSE frames must already carry the placement from
    this build's advertisement, otherwise the transcript paints the Markdown
    fallback images and snaps to the grid once the runtime attaches.
    """
    import json as _json

    from local_operator.harness.types import Message
    from local_operator.session.inline_ui_text import _utf16_length

    client, app, root = move_api
    work = root / "grid-work"
    work.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(work))
    journal = Transcript(root / "sessions" / sid)
    await journal.append_message(Message.user("Compare screenshots."))
    grid = {
        "type": "image_grid",
        "title": "Shots 😀",
        "columns": 2,
        "images": [
            {"src": "/tmp/b.png", "label": "Before"},
            {"src": "/tmp/a.png", "label": "After"},
        ],
    }
    bar = {"type": "bar", "title": "Counts", "data": [["A", 2]]}
    source = (
        "Lead\n\n```lop-ui\n"
        + _json.dumps(grid, ensure_ascii=False)
        + "\n```\n\nMid\n\n```lop-ui\n"
        + _json.dumps(bar)
        + "\n```\n\nTail"
    )
    answer = Message.assistant(source)
    answer._inline_ui_source_version = 1
    await journal.append_message(answer)

    url = f"/v1/desktop/sessions/{sid}"
    caps = await client.get("/v1/capabilities")
    assert caps.status_code == 200
    features = caps.json()["result"]["features"]
    assert features["inline_ui"] == 1
    assert features["inline_ui_image_grid"] == 1

    old = await client.get(f"{url}/history")
    base_only = await client.get(f"{url}/history", params={"inline_ui": 1})
    grid_only = await client.get(f"{url}/history", params={"inline_ui_image_grid": 1})
    rich = await client.get(f"{url}/history", params={"inline_ui": 1, "inline_ui_image_grid": 1})
    assert all(r.status_code == 200 for r in (old, base_only, grid_only, rich))
    # Grid opt-in alone never enables inline UI.
    assert grid_only.content == old.content and "inline_ui" not in old.json()["result"]

    base_row = base_only.json()["result"]["inline_ui"]["messages"][answer.id]
    rich_row = rich.json()["result"]["inline_ui"]["messages"][answer.id]
    base_types = [w["payload"]["type"] for w in base_row["widgets"]]
    rich_types = [w["payload"]["type"] for w in rich_row["widgets"]]
    assert base_types == ["bar"], base_types
    assert rich_types == ["image_grid", "bar"], rich_types
    # Text (basis with F fallback and bar placement offsets) is identical.
    assert base_row["text"] == rich_row["text"]
    assert "![Before](/tmp/b.png)" in base_row["text"]
    bar_base = [w for w in base_row["widgets"] if w["payload"]["type"] == "bar"][0]
    bar_rich = [w for w in rich_row["widgets"] if w["payload"]["type"] == "bar"][0]
    assert bar_base == bar_rich

    place = rich_row["widgets"][0]
    span = place["span"]
    assert type(span) is int and span > 0
    seg = (
        base_row["text"]
        .encode("utf-16-le")[place["offset"] * 2 : (place["offset"] + span) * 2]
        .decode("utf-16-le")
    )
    assert seg.strip().startswith("**Shots 😀**") and "![Before]" in seg and "![After]" in seg
    assert seg.startswith("\n\n") and seg.endswith("\n\n")
    assert _utf16_length(seg) == span

    # Snapshot and history/span carry placements with matching query params.
    snap = await client.get(
        url, params={"open_frame": 1, "inline_ui": 1, "inline_ui_image_grid": 1}
    )
    assert snap.status_code == 200
    assert (
        snap.json()["result"]["payload"]["history"]["inline_ui"]["messages"][answer.id]["widgets"][
            0
        ]["payload"]["type"]
        == "image_grid"
    )
    span_resp = await client.get(
        f"{url}/history/span",
        params={
            "from_id": answer.id,
            "to_id": answer.id,
            "inline_ui": 1,
            "inline_ui_image_grid": 1,
        },
    )
    assert span_resp.status_code == 200
    assert "inline_ui" in span_resp.json()["result"]

    for path, params in (
        (url, {"inline_ui_image_grid": 2}),
        (f"{url}/history", {"inline_ui_image_grid": 2}),
        (
            f"{url}/history/span",
            {"from_id": answer.id, "to_id": answer.id, "inline_ui_image_grid": 2},
        ),
        (f"{url}/events", {"inline_ui_image_grid": 2}),
    ):
        bad = await client.get(path, params=params)
        assert bad.status_code == 422, (path, bad.status_code)

    # SSE serialization with PreEncodedFrame variants cached per capability pair.
    overlay_row = rich_row
    base_overlay_row = base_row
    live_rich = {
        "type": "message_update",
        "delta": "",
        "data": {"inline_ui": {"version": 1, "messages": {answer.id: overlay_row}}},
    }
    # Pre-encode the shared upstream carrier so both subscribers exercise the
    # cached PreEncodedFrame.for_inline_ui path in the SSE loop.
    from local_operator.server.utils.desktop_sessions import (
        PreEncodedFrame as _PreEncodedFrame,
    )

    hist_carrier = {
        "version": 1,
        "messages": {answer.id: {**base_overlay_row, "widgets": rich_row["widgets"]}},
    }
    pre = _PreEncodedFrame(
        {
            "type": "frontend.replace",
            "payload": {
                "history": {"entries": [], "inline_ui": hist_carrier},
                "display_history": {"entries": [], "inline_ui": hist_carrier},
                "frontend": {"snapshot": {"live_events": [live_rich]}},
            },
        }
    )

    async def finite_frames(self, sub, **options):
        yield pre

    monkeypatch.setattr(DesktopSessionBridge, "events", finite_frames)
    plain_sse = await client.get(f"{url}/events", params={"inline_ui": 1})
    rich_sse = await client.get(f"{url}/events", params={"inline_ui": 1, "inline_ui_image_grid": 1})
    assert plain_sse.status_code == rich_sse.status_code == 200

    def extract_grid_count(sse_text: str) -> int:
        frames_out = [
            _json.loads(line.removeprefix("data: "))
            for line in sse_text.splitlines()
            if line.startswith("data: ")
        ]
        found = []

        def walk(node):
            if isinstance(node, dict):
                if node.get("type") == "image_grid" and "images" in node:
                    found.append(node)
                for v in node.values():
                    walk(v)
            elif isinstance(node, list):
                for v in node:
                    walk(v)

        walk(frames_out)
        return len(found)

    assert extract_grid_count(plain_sse.text) == 0
    assert extract_grid_count(rich_sse.text) >= 2
    assert 'type":"bar"' in plain_sse.text.replace(" ", "")
    # F fallback prose (and text) still present in non-grid subscriber's frames.
    assert "Before" in plain_sse.text


def _legacy_widget_answer(source: str, *, progress: bool = False) -> Message:
    """A provider-authored reply after an older worker lost the per-attempt hint."""
    from local_operator.harness.types import ToolCall, Usage
    from local_operator.providers.replay import visible_fingerprint

    calls = [ToolCall(id="check", name="read", arguments={"path": "report"})] if progress else []
    visible = visible_fingerprint(
        source,
        [{"id": call.id, "name": call.name, "args": call.arguments} for call in calls],
    )
    return Message.assistant(
        source,
        tool_calls=calls,
        stop_reason="toolUse" if progress else "stop",
        usage=Usage(provider="openai", model_id="sample", output_tokens=42),
        provider_payload={
            "native_replay": {
                "provider": "openai",
                "model": "sample",
                "protocol": "openai-responses",
                "visible": visible,
                "items": [{"type": "message"}],
            }
        },
    )


@pytest.mark.asyncio
async def test_desktop_keeps_chart_offsets_after_historical_conflicting_grid(move_api) -> None:
    from local_operator.session.inline_ui_text import _utf16_length

    client, app, root = move_api
    sid = await app.state.desktop_sessions.create(str(root))
    path = root / "sessions" / sid / TRANSCRIPT_FILENAME
    lead = "Progress \U0001f4ca.\n\n"
    bar = '```lop-ui\n{"type":"bar","title":"Counts","data":[["A",2]]}\n```'
    image = "![First](/tmp/a.png)"
    # Historical cores ignored `items`. They padded a valid titled `images`
    # fallback, but salvaged an untitled one without any padding. Neither
    # conflicting array should now become an image placement.
    rows = []
    for mid, title, old in (
        ("salvaged", "", image),
        ("padded", '"title":"Old",', "\n\n**Old**\n\n" + image + "\n\n"),
        ("stale", "", "Edited prose."),
    ):
        source = (
            lead
            + '```lop-ui\n{"type":"image_grid",'
            + title
            + '"images":[{"src":"/tmp/a.png","label":"First"}],'
            '"items":[{"src":"/tmp/other.png","label":"Other"}]}\n```\n\n' + bar + "\n\nEnd."
        )
        rows.append(
            TranscriptEntry(
                mid,
                time.time(),
                ENTRY_MESSAGE,
                {"role": "assistant", "content": [{"text": lead + old + "\n\n\n\nEnd."}]},
                inline_ui_source_version=1,
                inline_ui_source_blocks=((0, source),),
            )
        )
    # The intermediate writer normalized the alias but still emitted an
    # unpadded Markdown image for an untitled `images` sibling.
    alias = '```lop-ui\n{"type":"image_grid","items":[{"src":"/tmp/a.png","label":"First"}]}\n```'
    source = lead + alias + "\n\n" + alias.replace("items", "images") + "\n\n" + bar + "\n\nEnd."
    first = "\n\n**First**\n\n" + image + "\n\n"
    stored = lead + first + "\n\n" + image + "\n\n\n\nEnd."
    rows.append(
        TranscriptEntry(
            "mixed",
            time.time(),
            ENTRY_MESSAGE,
            {"role": "assistant", "content": [{"text": stored}]},
            inline_ui_source_version=1,
            inline_ui_source_blocks=((0, source),),
        )
    )
    with path.open("a", encoding="utf-8") as file:
        for entry in rows:
            file.write(entry.to_json() + "\n")
    before = path.read_bytes()
    url = f"/v1/desktop/sessions/{sid}/history"
    for opts in ({}, {"open_frame": 1}, {"open_frame": 1, "condensed": 1}):
        for grid in (0, 1):
            response = await client.get(
                url, params={**opts, "inline_ui": 1, "inline_ui_image_grid": grid}
            )
            assert response.status_code == 200, response.text[:200]
            page = response.json()["result"]
            overlays = page["inline_ui"]["messages"]
            assert "stale" not in overlays
            mixed = overlays["mixed"]
            assert mixed["text"] == stored
            kinds = [w["payload"]["type"] for w in mixed["widgets"]]
            assert kinds == (["image_grid", "bar"] if grid else ["bar"])
            assert mixed["widgets"][-1]["offset"] == _utf16_length(stored.removesuffix("\n\nEnd."))
            if grid:
                assert mixed["widgets"][0]["offset"] == _utf16_length(lead)
                assert mixed["widgets"][0]["span"] == _utf16_length(first)
            for entry in rows[:2]:
                body = next(row["payload"] for row in page["entries"] if row["id"] == entry.id)
                text = body["content"][0]["text"]
                assert text == entry.payload["content"][0]["text"] == overlays[entry.id]["text"]
                (widget,) = overlays[entry.id]["widgets"]
                assert widget["payload"]["type"] == "bar"
                assert widget["offset"] == _utf16_length(text.removesuffix("\n\nEnd."))
    assert path.read_bytes() == before


@pytest.mark.asyncio
async def test_desktop_recovers_provider_witnessed_passive_widgets(move_api, monkeypatch) -> None:
    from local_operator.harness.types import CustomMessage

    client, app, root = move_api
    sid = await app.state.desktop_sessions.create(str(root))
    journal = Transcript(root / "sessions" / sid)
    grid = (
        '```lop-ui\n{"type":"image_grid","title":"Screens","images":'
        '[{"src":"/tmp/b.png"},{"src":"/tmp/a.png"}]}\n```'
    )
    bar = '```lop-ui\n{"type":"bar","title":"Counts","data":[["A",2]]}\n```'
    control = Message.assistant("Previous result.\n\n" + bar)
    control._inline_ui_source_version = 1
    progress = _legacy_widget_answer("Work in progress.\n\n" + grid, progress=True)
    final = _legacy_widget_answer("Final results.\n\n" + bar + "\n\nDone.")
    literal = Message.assistant(progress.text)
    user = Message.user("Compare.", provider_payload={"lop_input_surface": "desktop"})
    ask = CustomMessage(
        custom_type="ask_response", attribution="user", details={"status": "answered"}
    )
    ordinary = _legacy_widget_answer(progress.text, progress=True)
    await journal.append_custom("attention_started", {"opener": "user", "input_count": 1})
    await journal.append_messages([user, ordinary, control, ask, progress, final, literal])
    path = journal.directory / "transcript.jsonl"
    before = path.read_bytes()
    url = f"/v1/desktop/sessions/{sid}/history"
    for opts in ({}, {"open_frame": 1}, {"open_frame": 1, "condensed": 1}):
        response = await client.get(url, params={**opts, "inline_ui": 1, "inline_ui_image_grid": 1})
        assert response.status_code == 200, response.text[:200]
        page = response.json()["result"]
        overlays = page["inline_ui"]["messages"]
        entries = {row["id"]: row["payload"] for row in page["entries"]}
        for answer, kind in [(control, "bar"), (progress, "image_grid"), (final, "bar")]:
            assert answer.id in overlays, (opts, kind)
            assert [w["payload"]["type"] for w in overlays[answer.id]["widgets"]] == [kind]
            body = "".join(b.get("text", "") for b in entries[answer.id]["content"])
            assert body == overlays[answer.id]["text"]
            assert "lop-ui" not in body
        for code in (literal, ordinary):
            assert code.id not in overlays
            assert entries[code.id]["content"][0]["text"] == code.text
    # The page can start *after* the earlier marked answer and its ask.
    single = await client.get(
        url,
        params={"before_id": final.id, "limit": 1, "inline_ui": 1, "inline_ui_image_grid": 1},
    )
    assert single.status_code == 200, single.text[:200]
    single_page = single.json()["result"]
    assert [row["id"] for row in single_page["entries"]] == [progress.id]
    assert list(single_page["inline_ui"]["messages"]) == [progress.id]
    for params in ({}, {"inline_ui": 1}, {"inline_ui_image_grid": 1}):
        result = (await client.get(url, params=params)).json()["result"]
        assert progress.id not in result.get("inline_ui", {}).get("messages", {})
        raw = next(e for e in result["entries"] if e["id"] == progress.id)
        assert raw["payload"]["content"][0]["text"] == progress.text
        if "inline_ui" not in params:
            assert "inline_ui" not in result
    assert path.read_bytes() == before
    replay = {row.id: row for row in Transcript(journal.directory).build_llm_history()}
    original = replay[progress.id]
    assert isinstance(original, Message)
    assert original.text == progress.text
    assert original._inline_ui_source_version is None

    # Ordinary history can carry 4 MiB, not the open-frame 1.5 MiB. Keep
    # each padding row below the separate per-row clip threshold.
    await journal.append_messages([Message.user("x" * 920_000) for _ in range(2)])
    rich = {"inline_ui": 1, "inline_ui_image_grid": 1}
    response = await client.get(url, params=rich)
    assert response.status_code == 200 and len(response.content) > module.OPEN_FRAME_MAX_BYTES
    assert progress.id in response.json()["result"]["inline_ui"]["messages"]
    # The connected owner may change the answer between selection and
    # serialization. No legacy grid may turn into Markdown image loads.
    caps = iter([True, False])
    monkeypatch.setattr(desktop_sessions, "_image_grid_read_capable", lambda *a: next(caps))
    downgraded = (await client.get(url, params=rich)).json()["result"]
    assert progress.id not in downgraded["inline_ui"]["messages"]
    assert final.id in downgraded["inline_ui"]["messages"]
    row = next(e for e in downgraded["entries"] if e["id"] == progress.id)
    assert row["payload"]["content"][0]["text"] == progress.text


@pytest.mark.asyncio
async def test_legacy_widget_recovery_requires_both_admission_and_unchanged_output(
    tmp_path: Path,
) -> None:
    from local_operator.harness.types import CustomMessage
    from local_operator.server.utils.desktop_widget_recovery import recover_widgets
    from local_operator.session.transcript import _fold_pre_cut_message_entry

    journal = Transcript(tmp_path / "test")
    user = Message.user("Compare.", provider_payload={"lop_input_surface": "desktop"})
    bar = '```lop-ui\n{"type":"bar","title":"Counts","data":[["A",2]]}\n```'
    control = Message.assistant(bar)
    control._inline_ui_source_version = 1
    ask = CustomMessage(
        custom_type="ask_response", attribution="user", details={"status": "answered"}
    )
    code = (
        "````md\n"
        + bar
        + "\n````\n\n"
        + bar.replace("lop-ui", "json")
        + '\n\n```lop-ui\n{"type":"bar","data":[]}\n```\n\n'
        + '```lop-ui\n{"type":"provider-login","target":{"kind":"mcp_plugin","id":"demo"}}\n```\n\n'
        + '```lop-ui\n{"type":"actions","title":"Try",'
        '"items":[{"label":"Try","prompt":"go"}]}\n```\n\n'
    )
    mixed = _legacy_widget_answer(code + bar + "\n\nTail.")
    no_mark = _legacy_widget_answer(bar)
    changed = _legacy_widget_answer(bar, progress=True)
    changed.tool_calls[0].arguments["path"] = "edited"
    folded = _legacy_widget_answer(bar)
    new_run = _legacy_widget_answer(bar)
    await journal.append_messages(
        [
            user,
            ask,
            no_mark,
            control,
            ask.model_copy(update={"id": "answered"}),
            mixed,
            changed,
            folded,
        ]
    )
    await journal.append_custom("attention_started", {"opener": "wake", "input_count": 1})
    await journal.append_message(new_run)
    entries = list(journal.entries())
    entries = [_fold_pre_cut_message_entry(e)[0] if e.id == folded.id else e for e in entries]
    # A post-fold archive has no receipt; plain usage is not a substitute.
    archive = tmp_path / "folded"
    archive.mkdir()
    (archive / TRANSCRIPT_FILENAME).write_text("".join(e.to_json() + "\n" for e in entries))
    rows = [
        json.loads(e.to_json())
        for e in entries
        if e.id in {m.id for m in (no_mark, mixed, changed, folded, new_run)}
    ]
    page = {"entries": rows}
    result = await recover_widgets(archive, page, image_grid=True, budget=65_536)
    assert list(result["inline_ui"]["messages"]) == [mixed.id]
    overlay = result["inline_ui"]["messages"][mixed.id]
    assert [w["payload"]["type"] for w in overlay["widgets"]] == ["bar"]
    assert overlay["text"] == code + "\n\nTail."
    assert (
        next(r for r in rows if r["id"] == mixed.id)["payload"]["content"][0]["text"] == mixed.text
    )
    assert await recover_widgets(archive, page, image_grid=True, budget=8) is page
    withheld = {**page, "inline_ui": {"version": 1, "messages": {mixed.id: None}}}
    assert await recover_widgets(archive, withheld, image_grid=True, budget=65_536) is withheld
    # An archive rewrite can revoke even a warm hit without changing row ids.
    (archive / TRANSCRIPT_FILENAME).write_text(
        "".join(_fold_pre_cut_message_entry(e)[0].to_json() + "\n" for e in entries)
    )
    assert await recover_widgets(archive, page, image_grid=True, budget=65_536) is page


@pytest.mark.asyncio
async def test_desktop_legacy_recovery_rechecks_steer_admission_and_fold(tmp_path):
    from local_operator.harness.types import CustomMessage
    from local_operator.server.utils.desktop_widget_recovery import recover_widgets
    from local_operator.session.transcript import _fold_pre_cut_message_entry

    sid = "abcde9012345"
    root = tmp_path / "sessions" / sid
    journal = Transcript(root)
    receipts = DesktopReceipts(tmp_path)
    bar = '```lop-ui\n{"type":"bar","title":"Counts","data":[["A",2]]}\n```'

    async def admit(enabled):
        return {"accepted": True}

    rows = []
    for enabled in (False, True):
        user = Message.user("Compare.", provider_payload={"lop_input_surface": "desktop"})
        control = Message.assistant(bar)
        control._inline_ui_source_version = 1
        rid = str(uuid.uuid4())
        request = Prompt(
            request_id=rid, text="Continue.", mode="steer", input_mode="typed", inline_ui=enabled
        )
        await receipts.run_prompt(sid + ":" + rid, request.model_dump(), admit)
        steer = Message.user(
            request.text, input_mode="typed", provider_payload={"lop_input_surface": "desktop"}
        )
        answer = CustomMessage(
            custom_type="ask_response", attribution="user", details={"status": "answered"}
        )
        result = _legacy_widget_answer(bar)
        assert result.provider_payload is not None and result.usage is not None
        result.provider_payload["id"] = "response-" + rid
        result.usage.at_ms = 1000
        await journal.append_messages([user, control])
        await journal.append_message(steer, producer_command_id=rid)
        await journal.append_messages([answer, result])
        rows.append(result.id)
    receipts.close()
    page = {"entries": [json.loads(e.to_json()) for e in journal.entries() if e.id in rows]}

    async def check():
        recovered = await recover_widgets(root, page, image_grid=True, budget=65_536)
        assert list(recovered["inline_ui"]["messages"]) == [rows[1]]
        assert recovered["entries"][0] == page["entries"][0]

    await check()
    # Only the actual archive cut may account for a dropped native receipt.
    cut = TranscriptEntry("cut", time.time(), "compaction", {"first_kept_entry_id": None})
    folded = [_fold_pre_cut_message_entry(e)[0] for e in journal.entries()] + [cut]
    (root / TRANSCRIPT_FILENAME).write_text("".join(e.to_json() + "\n" for e in folded))
    await check()


@pytest.mark.asyncio
async def test_desktop_presentation_follows_admission_not_previous_widgets(move_api):
    """Cold pages start after the prompt, possibly several answer-led runs later."""
    from local_operator.asks.queue import AskQueue
    from local_operator.harness.types import CustomMessage, ImageContent
    from local_operator.server.routes.desktop_sessions import PromptImage
    from local_operator.session.attachments import AttachmentStore

    client, app, root = move_api
    sid = await app.state.desktop_sessions.create(str(root))
    journal = Transcript(root / "sessions" / sid)
    receipts = DesktopReceipts(root)
    store = AttachmentStore(root / "attachments")
    raw = b"image input"
    ref = store.put_bytes(raw, "image/png")
    assert ref
    image = ImageContent(
        data=base64.b64encode(raw).decode(), mime_type="image/png", digest=ref.digest
    )
    grid = '```lop-ui\n{"type":"image_grid","title":"Pair","images":[{"src":"/tmp/a.png"}]}\n```'
    tail = "\n\n![Another](/tmp/b.png)"

    async def driver(*, media=False, enabled=True):
        async def admit(enabled):
            return {"accepted": True}

        request = Prompt(
            request_id=str(uuid.uuid4()),
            text="" if media else "Compare.",
            images=(
                [PromptImage(digest=ref.digest, mime_type="image/png", bytes=ref.bytes)]
                if media
                else []
            ),
            mode="steer",
            inline_ui=enabled,
        )
        await receipts.run_prompt(sid + ":" + request.request_id, request.model_dump(), admit)
        await journal.append_message(
            Message.user(
                request.text,
                [image] if media else [],
                provider_payload={"lop_input_surface": "desktop"},
            ),
            producer_command_id=request.request_id,
        )

    async def answer(*, opened=False, surface="desktop"):
        if opened:
            await journal.append_custom(
                "completion_attention", {"kind": "complete", "origin": "desktop"}
            )
            await journal.append_custom("attention_started", {"opener": "ask"})
        answer = AskQueue(None, config_dir=root, session_id=sid)._response_message(
            {
                "ask_id": str(uuid.uuid4()),
                "status": "answered",
                "answered_by": {"surface": surface},
                "questions": [],
                "answers": {},
            }
        )
        assert "answered_by" not in answer.details  # never grant unrelated profile consent
        await journal.append_message(answer)

    await driver()
    first = _legacy_widget_answer(grid, progress=True)
    await journal.append_message(first)
    await driver(media=True)
    await answer()
    pair = _legacy_widget_answer(grid + "\n\n" + grid)
    await journal.append_message(pair)
    await driver()
    await answer()
    after_answer = _legacy_widget_answer(grid, progress=True)
    await journal.append_message(after_answer)
    for _ in range(3):
        await answer(opened=True)
    final = _legacy_widget_answer("Done.\n\n" + grid + tail)
    await journal.append_message(final)
    await answer(opened=True, surface="mobile")
    other = _legacy_widget_answer(grid)
    await journal.append_message(other)
    await driver(media=True, enabled=False)
    await answer()
    disabled = _legacy_widget_answer(grid)
    await journal.append_message(disabled)
    await driver()
    await journal.append_message(
        CustomMessage(
            custom_type="ask_response",
            attribution="user",
            details={"status": "withdrawn"},
        )
    )
    withdrawn = _legacy_widget_answer(grid)
    await journal.append_message(withdrawn)
    receipts.close()
    url = f"/v1/desktop/sessions/{sid}/history"
    opts = {"inline_ui": 1, "inline_ui_image_grid": 1, "open_frame": 1}
    for row, count in (
        (first, 1),
        (pair, 2),
        (after_answer, 1),
        (final, 1),
        (other, 0),
        (disabled, 0),
        (withdrawn, 0),
    ):
        response = await client.get(
            url, params={**opts, "around_id": row.id, "before": 0, "after": 0}
        )
        assert response.status_code == 200
        page = response.json()["result"]
        body = page["entries"][0]["payload"]["content"][0]["text"]
        overlay = page.get("inline_ui", {}).get("messages", {}).get(row.id, {})
        assert len(overlay.get("widgets", [])) == count
        if count:
            assert "lop-ui" not in body and overlay["text"] == body
            if row is final:
                assert body.endswith(tail)
        else:
            assert body == row.text


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["drop", "file", "queued", "mixed"])
async def test_legacy_desktop_identity_includes_provenance_and_busy_delivery(move_api, kind):
    from local_operator.harness.types import CustomMessage
    from local_operator.server.routes.desktop_sessions import FileRef, PromptImage
    from local_operator.session.attachments import AttachmentStore
    from local_operator.session.runtime.server import document_blocks, image_blocks

    client, app, root = move_api
    sid = await app.state.desktop_sessions.create(str(root))
    journal = Transcript(root / "sessions" / sid)
    receipts = DesktopReceipts(root)
    store = AttachmentStore()
    image = store.put_bytes(b"\x89PNG\r\n\x1a\n" + bytes(32), "image/png")
    doc = store.put_bytes(b"test document" * 1024, "text/plain")
    assert image and doc
    origin = str(root / "nonexistent.png")
    images = (
        [
            PromptImage(
                digest=image.digest, mime_type="image/png", bytes=image.bytes, origin_path=origin
            )
        ]
        if kind in ("drop", "mixed")
        else []
    )
    files = (
        [
            FileRef(
                digest=doc.digest,
                name="report.txt",
                path=str(root / "report.txt"),
                mime_type=doc.mime_type,
                bytes=doc.bytes,
            )
        ]
        if kind in ("file", "mixed")
        else []
    )
    grid = '```lop-ui\n{"type":"image_grid","title":"Pair","images":[{"src":"/tmp/a.png"}]}\n```'
    expected = []

    async def admit(enabled):
        return {"accepted": True}

    for enabled in (False, True):
        request = Prompt(
            request_id=str(uuid.uuid4()),
            text="Compare.",
            mode="steer",
            images=images,
            files=files,
            inline_ui=enabled,
            delivery="queue" if kind in ("queued", "mixed") else None,
        )
        key = sid + ":" + request.request_id
        await receipts.run_prompt(key, request.model_dump(), admit)
        await receipts.run_prompt(
            key, request.model_copy(update={"inline_ui": not enabled}).model_dump(), admit
        )
        driver = Message.user(
            request.text,
            image_blocks([i.model_dump() for i in images]),
            documents=document_blocks([f.model_dump() for f in files]),
            provider_payload={"lop_input_surface": "desktop"},
        )
        await journal.append_message(driver, producer_command_id=request.request_id)
        marked = Message.assistant(grid)
        marked._inline_ui_source_version = 1
        answer = CustomMessage(
            custom_type="ask_response", attribution="user", details={"status": "answered"}
        )
        reply = _legacy_widget_answer(grid + "\n\n" + grid)
        await journal.append_messages([marked, answer, reply])
        expected.append((reply, enabled))
    receipts.close()
    for row, enabled in expected:
        response = await client.get(
            f"/v1/desktop/sessions/{sid}/history",
            params={
                "around_id": row.id,
                "before": 0,
                "after": 0,
                "inline_ui": 1,
                "inline_ui_image_grid": 1,
            },
        )
        assert response.status_code == 200
        result = response.json()["result"]
        overlay = result.get("inline_ui", {}).get("messages", {}).get(row.id, {})
        assert len(overlay.get("widgets", [])) == (2 if enabled else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "surface,refused,expected",
    [("mobile", False, False), ("desktop", False, True), ("mobile", True, True)],
)
async def test_direct_answer_surface_at_next_desktop_end(move_api, surface, refused, expected):
    from local_operator.harness.types import (
        StreamEndEvent,
        StreamTextDelta,
        StreamToolCallDelta,
    )
    from local_operator.server.utils.desktop_widget_recovery import recover_widgets
    from local_operator.session.runtime.inline_ui_egress import InlineUiEvents
    from local_operator.session.runtime.server import (
        _answer_noting_surface,
        _ConnectionAuthority,
    )
    from local_operator.session.session import Session
    from tests.unit.session.test_session import MODEL, ScriptedStream, echo_tool

    client, app, root = move_api
    sid = await app.state.desktop_sessions.create(str(root))
    journal = Transcript(root / "sessions" / sid)
    bar = '```lop-ui\n{"type":"bar","title":"Counts","data":[["A",2]]}\n```'
    reply = _legacy_widget_answer(bar)
    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="first", name="echo", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [
                StreamTextDelta(delta=bar),
                StreamEndEvent(
                    stop_reason="stop", provider_payload=reply.provider_payload, usage=reply.usage
                ),
            ],
        ]
    )
    tool = echo_tool([])
    execute = tool.execute

    async def answer():
        if refused:
            raise ValueError("refused")
        return True

    async def run(*args, **kwargs):
        try:
            await _answer_noting_surface(
                session, None, _ConnectionAuthority(input_surface=surface), answer()
            )
        except ValueError:
            assert refused
        return await execute(*args, **kwargs)

    tool.execute = run
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[tool],
        transcript=journal,
        session_id=sid,
        system_blocks_provider=lambda: ["stable", "env"],
    )
    events = []
    session.subscribe(events.append)
    try:
        await session.prompt("Work", input_surface="desktop", inline_ui=True)
        final = next(e for e in events if e.type == "message_end" and e.message.text == bar)
        assert next(e.origin for e in events if e.type == "agent_end") == (
            "desktop" if expected else "mobile"
        )
        data = InlineUiEvents(sidecars=True, image_grid=True).dump(final)
        live = await recover_widgets(
            journal.directory, data, image_grid=True, budget=65536, live=True
        )
        response = await client.get(f"/v1/desktop/sessions/{sid}/history", params={"inline_ui": 1})
        assert response.status_code == 200
        for view in (live, response.json()["result"]):
            assert (final.message.id in view.get("inline_ui", {}).get("messages", {})) is expected
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("progress", [False, True])
async def test_legacy_peer_requires_renewal_after_not_before_delivery(move_api, progress):
    from local_operator.harness.types import CustomMessage
    from local_operator.server.utils.desktop_widget_recovery import recover_widgets

    client, app, root = move_api
    sid = await app.state.desktop_sessions.create(str(root))
    journal = Transcript(root / "sessions" / sid)
    user = Message.user("Review", provider_payload={"lop_input_surface": "desktop"})
    user._inline_ui_viewer_capable = True
    answer = CustomMessage(
        custom_type="ask_response", attribution="user", details={"status": "answered"}
    )
    peer = CustomMessage(
        custom_type="peer_message", attribution="user", details={"text": "Redirect"}
    )
    await journal.append_messages([user, answer, peer])
    bar = '```lop-ui\n{"type":"bar","title":"Counts","data":[["A",2]]}\n```'
    reply = _legacy_widget_answer(bar, progress=progress)
    assert reply.usage
    reply.usage.at_ms = int(time.time() * 1000) + 1
    event = {"type": "message_end", "message": reply.model_dump()}
    for live in (True, False):
        view = await recover_widgets(
            journal.directory, event, image_grid=True, budget=65536, live=live
        )
        assert "inline_ui" not in view
        if live:
            await journal.append_message(reply)
    renewed = _legacy_widget_answer(bar)
    await journal.append_messages([answer.model_copy(update={"id": "fresh"}), renewed])
    response = await client.get(f"/v1/desktop/sessions/{sid}/history", params={"inline_ui": 1})
    assert response.status_code == 200
    assert set(response.json()["result"]["inline_ui"]["messages"]) == {renewed.id}


@pytest.mark.asyncio
async def test_original_marker_answer_protocol_is_separate_from_driver_admission(tmp_path):
    from local_operator.harness.types import CustomMessage
    from local_operator.server.utils.desktop_widget_recovery import _eligible
    from local_operator.session.transcript import _fold_pre_cut_message_entry

    sid = "a123456789ab"
    directory = tmp_path / "sessions" / sid
    journal = Transcript(directory)
    receipts = DesktopReceipts(tmp_path)
    bar = '```lop-ui\n{"type":"bar","title":"Counts","data":[["A",2]]}\n```'
    wanted = {}
    expected = set()
    folded = set()

    async def admit(enabled):
        return {"accepted": True}

    for case in (
        "same",
        "original",
        "steer",
        "prompt",
        "modern",
        "explicit",
        "off",
        "new-run",
        "queued",
    ):
        prior = Message.user("Start.", provider_payload={"lop_input_surface": "desktop"})
        mark = Message.assistant(bar)
        mark._inline_ui_source_version = 1
        # The original v1 marker remains a historical fact if the old
        # media is gone. Only the *new* steer must prove its admission.
        command_id = str(uuid.uuid4()) if case in ("original", "steer") else None
        if case == "original":
            # A verified opening prompt predates the marker. It is not the
            # marker-carrying steer required when the native witness is folded.
            assert command_id
            opening = Prompt(request_id=command_id, text=prior.text, inline_ui=True)
            await receipts.run_prompt(f"{sid}:{command_id}", opening.model_dump(), admit)
        await journal.append_message(prior, producer_command_id=command_id)
        await journal.append_message(mark)
        if case not in ("same", "original"):
            request = Prompt(
                request_id=str(uuid.uuid4()),
                text="Continue.",
                mode="prompt" if case == "prompt" else "steer",
                inline_ui=case != "off",
                delivery="queue" if case == "queued" else None,
            )
            await receipts.run_prompt(f"{sid}:{request.request_id}", request.model_dump(), admit)
            driver = Message.user(request.text, provider_payload={"lop_input_surface": "desktop"})
            if case == "modern":
                driver._inline_ui_viewer_capable = True
            await journal.append_message(driver, producer_command_id=request.request_id)
        if case == "new-run":
            await journal.append_custom("attention_started", {"opener": "ask"})
        answer = CustomMessage(
            custom_type="ask_response", attribution="user", details={"status": "answered"}
        )
        peer = CustomMessage(
            custom_type="peer_message",
            attribution="user",
            details={"peer_delivery": "steer"} if case == "explicit" else {},
        )
        reply = _legacy_widget_answer(bar)
        assert reply.provider_payload is not None and reply.usage is not None
        reply.provider_payload["id"] = "response-" + reply.id
        reply.usage.at_ms = int(time.time() * 1000) + 1
        await journal.append_messages([answer, peer, reply])
        wanted[reply.id] = bar
        if case in ("same", "original", "steer"):
            expected.add(reply.id)
        if case == "steer":
            folded.add(reply.id)
    receipts.close()
    assert _eligible(directory, wanted, None) == expected
    # The original marker-only path never substitutes a fold for a missing
    # receipt. A previously withheld driver cannot gain authority by folding.
    archive = [_fold_pre_cut_message_entry(e)[0] for e in journal.entries()]
    archive.append(TranscriptEntry("cut", time.time(), "compaction", {"first_kept_entry_id": None}))
    (directory / TRANSCRIPT_FILENAME).write_text("".join(e.to_json() + "\n" for e in archive))
    assert _eligible(directory, wanted, None) == folded


@pytest.mark.asyncio
async def test_desktop_passive_declaration_survives_without_receipts_or_attachments(tmp_path):
    from local_operator.harness.types import CustomMessage, ImageContent
    from local_operator.server.utils.desktop_widget_recovery import recover_widgets
    from local_operator.session.attachments import AttachmentStore
    from local_operator.session.session import _stamp_input_surface

    directory = tmp_path / "sessions" / "a123456789ab"
    journal = Transcript(directory)
    bar = '```lop-ui\n{"type":"bar","title":"Counts","data":[["A",2]]}\n```'
    code = "````markdown\n" + bar + "\n````\n\n" + bar.replace("lop-ui", "json")
    ref = AttachmentStore().put_bytes(b"image", "image/png")
    assert ref
    image = ImageContent(
        data=base64.b64encode(b"image").decode(), mime_type="image/png", digest=ref.digest
    )
    results = []
    for enabled, extra in (
        (True, {}),
        (False, {}),
        (True, {"lop_remote_prompt": True}),
        (True, {"lop_mesh_origin": {"source": "remote"}}),
    ):
        user = Message.user("Review", [image], provider_payload=extra)
        _stamp_input_surface(user, "desktop")
        user._inline_ui_viewer_capable = enabled
        result = _legacy_widget_answer(code + "\n\n" + bar)
        await journal.append_message(user, producer_command_id=str(uuid.uuid4()))
        await journal.append_custom("attention_started", {"opener": "ask"})
        await journal.append_messages(
            [
                CustomMessage(
                    custom_type="ask_response", attribution="user", details={"status": "answered"}
                ),
                result,
            ]
        )
        results.append(result)

    # Only the journal travels. Neither live authoring intent nor attachment
    # data can be recovered by replaying the recorded presentation declaration.
    cold = tmp_path / "cold" / "sessions" / directory.name
    cold.mkdir(parents=True)
    rows = [e.to_json() for e in Transcript(directory).entries()]
    assert ref.digest in rows[0] and not (cold.parent.parent / "attachments").exists()
    (cold / TRANSCRIPT_FILENAME).write_text("\n".join(rows) + "\n")
    messages = [m for m in Transcript(cold).build_llm_history() if isinstance(m, Message)]
    assert not any(m._inline_ui_viewer_capable for m in messages)
    event = {"type": "history_delta", "messages": [r.model_dump() for r in results]}
    recovered = await recover_widgets(cold, event, image_grid=True, budget=65_536)
    assert list(recovered.get("inline_ui", {}).get("messages", {})) == [results[0].id]
    overlay = recovered["inline_ui"]["messages"][results[0].id]
    assert len(overlay["widgets"]) == 1 and overlay["text"].startswith(code)
    assert event["messages"][0]["content"][0]["text"] == results[0].text


@pytest.mark.asyncio
async def test_desktop_presentation_requires_local_provenance_envelopes(tmp_path):
    """A desktop label alone cannot override extra or contradictory origin facts."""
    from local_operator.asks.queue import AskQueue
    from local_operator.asks.surfaces import (
        APP_SIGNATURE_PROOF,
        ProvenSurface,
        by_record,
    )
    from local_operator.harness.types import CustomMessage
    from local_operator.server.utils.desktop_widget_recovery import recover_widgets
    from local_operator.session.session import (
        _stamp_input_surface,
        _stamp_on_screen_turn,
    )

    sid = "a123456789ab"
    directory = tmp_path / "sessions" / sid
    journal = Transcript(directory)
    queue = AskQueue(None, config_dir=tmp_path, session_id=sid)
    signed = by_record(ProvenSurface("desktop", APP_SIGNATURE_PROOF))
    results = []
    expected = set()
    for extra, by, local in (
        ({}, signed, True),
        ({}, {**signed, "message_id": "quoted"}, True),
        ({"other_origin": {}}, signed, False),
        ({"lop_remote_prompt": True}, signed, False),
        ({}, {"surface": "remote"}, False),
        ({}, {**signed, "other_origin": {}}, False),
        ({}, {**signed, "mesh_origin": {}}, False),
    ):
        for queued in (False, True):
            user = Message.user("Review", provider_payload=extra)
            _stamp_input_surface(user, "desktop")
            _stamp_on_screen_turn(user)
            user._inline_ui_viewer_capable = True
            await journal.append_message(user)
            details = {"status": "answered", "answered_by": by}
            answer = (
                queue._response_message(
                    {**details, "ask_id": str(uuid.uuid4()), "questions": [], "answers": {}}
                )
                if queued
                else CustomMessage(custom_type="ask_response", attribution="user", details=details)
            )
            result = _legacy_widget_answer(
                '```lop-ui\n{"type":"bar","title":"A","data":[["A",1]]}\n```'
            )
            await journal.append_messages([answer, result])
            results.append(result.model_dump())
            if local:
                expected.add(result.id)
    event = {"type": "history_delta", "messages": results}
    page = await recover_widgets(directory, event, image_grid=True, budget=65_536)
    assert set(page["inline_ui"]["messages"]) == expected


@pytest.mark.asyncio
async def test_scheduled_grid_requires_same_desktop_driver_and_provider(move_api):
    from local_operator.harness.types import CustomMessage
    from local_operator.session.transcript import _fold_pre_cut_message_entry

    client, app, root = move_api
    sid = await app.state.desktop_sessions.create(str(root))
    directory = root / "sessions" / sid
    journal = Transcript(directory)
    receipts = DesktopReceipts(root)
    grid = (
        '```lop-ui\n{"type":"image_grid","columns":1,"images":'
        '[{"src":"/tmp/a.png","label":"Before"},{"src":"/tmp/b.png","label":"After"}]}\n```'
    )

    async def driver(
        *, enabled=True, mode: Literal["prompt", "steer"] = "prompt", origin="desktop"
    ):
        async def accept(enabled):
            return {"accepted": True}

        rid = str(uuid.uuid4())
        request = Prompt(request_id=rid, text="Compare.", mode=mode, inline_ui=enabled)
        await receipts.run_prompt(sid + ":" + rid, request.model_dump(), accept)
        await journal.append_message(
            Message.user(request.text, provider_payload={"lop_input_surface": origin}),
            producer_command_id=rid,
        )

    async def run(
        opener="monitor", *, trigger=None, bad=False, peer=None, stamp: int | None = 1000
    ):
        await journal.append_custom("attention_started", {"opener": opener})
        result = _legacy_widget_answer(grid, progress=True)
        assert result.provider_payload is not None and result.usage is not None
        result.provider_payload["id"] = "response-" + result.id
        result.usage.at_ms = stamp
        if bad:
            result.provider_payload["native_replay"]["visible"] = "changed"
        kind = trigger or ("monitor_prompt" if opener == "monitor" else "wake_prompt")
        await journal.append_messages(
            [
                CustomMessage(custom_type=kind, attribution="user", details={"text": "check"}),
                Message.user("internal", provider_payload={"harness_injected": True}),
                *(
                    [CustomMessage(custom_type="peer_message", attribution="user", details=peer)]
                    if peer is not None
                    else []
                ),
                result,
            ]
        )
        return result.id

    await driver()
    # The response was already issued before this peer arrived during
    # a pending tool batch. This legacy mailbox append is not a steer.
    expected = [await run(peer={"text": "mail"})]
    await journal.append_custom("completion_attention", {"eligible": False})
    expected.append(await run(peer={"text": "note", "peer_delivery": "mailbox"}))
    await driver()
    denied = [await run(peer={"text": "new task", "peer_delivery": "steer"}), await run()]
    # An older producer drained a peer steer during the original human run
    # but recorded no delivery mode. Desktop origin on completion is not
    # evidence that the following monitor belongs to the human task.
    await driver()
    await journal.append_messages(
        [
            CustomMessage(
                custom_type="peer_message", attribution="user", details={"text": "redirect"}
            ),
            Message.assistant("Peer task complete.", stop_reason="stop"),
        ]
    )
    await journal.append_custom("completion_attention", {"kind": "complete", "origin": "desktop"})
    denied.append(await run())
    await driver(mode="steer")
    await journal.append_custom("completion_attention", {"kind": "complete", "origin": "desktop"})
    # In contrast, a record-only idle inbox append cannot steer a closed run.
    await journal.append_message(
        CustomMessage(custom_type="peer_message", attribution="user", details={"text": "inbox"})
    )
    expected.append(await run("resume_catchup"))
    # The driver is outside the page, but a post-cut native mismatch never
    # becomes a valid folded receipt. Nor can a new task borrow the last run.
    await journal.append_custom("completion_attention", {"kind": "closed"})
    rejected = [*denied, await run()]
    await driver()
    rejected.extend([await run(peer={"text": "ambiguous"}, stamp=None), await run()])
    await driver(enabled=False)
    rejected.append(await run())
    await driver(origin="mobile")
    rejected.append(await run())
    await driver(mode="steer", enabled=False)
    rejected.append(await run())
    await driver()
    rejected.extend([await run("peer"), await run()])
    await driver()
    rejected.append(await run(trigger="wake_prompt"))
    await driver()
    rejected.append(await run(bad=True))
    receipts.close()
    url = f"/v1/desktop/sessions/{sid}/history"
    opts = {"inline_ui": 1, "inline_ui_image_grid": 1, "open_frame": 1}

    async def check():
        page = (await client.get(url, params=opts)).json()["result"]
        overlays = page["inline_ui"]["messages"]
        assert set(overlays) == set(expected)
        texts = {
            e["id"]: e["payload"]["content"][0]["text"]
            for e in page["entries"]
            if e["id"] in expected + rejected
        }
        for mid in expected:
            widget = overlays[mid]["widgets"][0]["payload"]
            assert widget["columns"] == 1 and widget["title"] == "Before · After"
            assert "lop-ui" not in texts[mid]
        assert all(texts[mid] == grid for mid in rejected)

    await check()
    cut = TranscriptEntry("cut", time.time(), "compaction", {"first_kept_entry_id": expected[-1]})
    folded = [
        _fold_pre_cut_message_entry(e)[0] if e.id in expected[:2] + denied else e
        for e in journal.entries()
    ]
    (directory / TRANSCRIPT_FILENAME).write_text(
        "".join(e.to_json() + "\n" for e in [*folded, cut])
    )
    await check()


@pytest.mark.asyncio
async def test_legacy_widget_projection_survives_full_condensed_pages(move_api) -> None:
    """The small open and the order-fact hydration must paint the same tool-loop rows."""
    from local_operator.harness.types import CustomMessage
    from local_operator.session import index_read_model
    from local_operator.session.condensed_reader import (
        CONDENSED_HISTORY_MAX_WIRE_BYTES,
        CONDENSED_SNAPSHOT_MAX_ITEMS,
        CONDENSED_SNAPSHOT_MAX_WIRE_BYTES,
    )
    from local_operator.session.row_clip import wire_size
    from local_operator.session.transcript_index import refresh_index

    client, app, root = move_api
    sid = await app.state.desktop_sessions.create(str(root))
    journal = Transcript(root / "sessions" / sid)
    grid = (
        '```lop-ui\n{"type":"image_grid","columns":3,"items":['
        '{"src":"/tmp/a.png","label":"First"},{"src":"/tmp/b.png","label":"Second"},'
        '{"src":"/tmp/c.png","label":"Third"}]}\n```'
    )
    control = Message.assistant(grid)
    control._inline_ui_source_version = 1
    user = Message.user("Compare.", provider_payload={"lop_input_surface": "desktop"})
    ask = CustomMessage(
        custom_type="ask_response", attribution="user", details={"status": "answered"}
    )
    # More than 4 MiB of ordinary visible rows. The three overlays together
    # cost more than a row, so no choice of residual slack can mask the bug.
    filler = [Message.assistant("x" * 1800) for _ in range(2400)]
    replies = [
        _legacy_widget_answer("Comparing layouts. " * 50 + "\n\n" + grid, progress=True)
        for _ in range(3)
    ]
    await journal.append_messages([user, control, ask, *filler, *replies])
    index = await asyncio.to_thread(refresh_index, root, sid)
    assert index is not None and await asyncio.to_thread(index_read_model.publish, root, sid, index)
    url = f"/v1/desktop/sessions/{sid}"
    options = dict(
        open_frame=1,
        condensed=1,
        inline_ui=1,
        inline_ui_provider_login=1,
        inline_ui_image_grid=1,
        journal_order=1,
        supplements=1,
        diff_bindings=1,
    )
    order_ids = [filler[0].id, replies[-1].id]
    for endpoint, params in (
        (url, {}),
        (url + "/history", {"limit": 12, "order_ids": order_ids}),
        (url + "/history", {"limit": 12, "around_id": replies[1].id}),
    ):
        response = await client.get(endpoint, params={**options, **params})
        assert response.status_code == 200, response.text[:200]
        page = response.json()["result"]
        budget = CONDENSED_HISTORY_MAX_WIRE_BYTES
        if endpoint == url:
            page = page["payload"]["history"]
            budget = CONDENSED_SNAPSHOT_MAX_WIRE_BYTES
            # The switch-mount snapshot is the ~80-item mount window now, not a
            # byte-budget-filling page: it stays under the wire cap AND the item
            # cap, with the older rows one has_more/next_before_id page away.
            assert wire_size(page) <= budget
            assert (
                len(page["entries"]) + len(page["collapsed_segments"])
                <= CONDENSED_SNAPSHOT_MAX_ITEMS
            )
        else:
            assert budget - 8192 < wire_size(page) <= budget
        assert page["has_more"] and page["next_before_id"] == page["entries"][0]["id"]
        assert page["journal_order_state"] == "ready"
        if "order_ids" in params:
            assert set(order_ids) <= page["journal_ordinals"].keys()
        rows = {entry["id"]: entry["payload"] for entry in page["entries"]}
        for reply in replies:
            overlay = page["inline_ui"]["messages"][reply.id]
            assert overlay["text"] == rows[reply.id]["content"][0]["text"]
            assert "lop-ui" not in overlay["text"]
            assert len(overlay["widgets"][0]["payload"]["images"]) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("order", ["literal", "marked-first", "legacy-first"])
async def test_mixed_legacy_widget_budget_preserves_both_anchors(move_api, order):
    from local_operator.harness.types import CustomMessage
    from local_operator.session import index_read_model, transcript_index

    client, app, root = move_api
    sid = await app.state.desktop_sessions.create(str(root))
    journal = Transcript(root / "sessions" / sid)
    grid = '```lop-ui\n{"type":"image_grid","items":[{"src":"/tmp/a.png","label":"A"}]}\n```'
    marked = Message.assistant("a" * 26000 + "\n\n" + grid)
    marked._inline_ui_source_version = 1
    source = "x" * 26000 + "\n\n" + grid
    late = Message.assistant(source) if order == "literal" else _legacy_widget_answer(source)
    user = Message.user("Compare.", provider_payload={"lop_input_surface": "desktop"})
    ask = CustomMessage(
        custom_type="ask_response", attribution="user", details={"status": "answered"}
    )
    if order == "legacy-first":
        seed = Message.assistant(grid)
        seed._inline_ui_source_version = 1
        await journal.append_messages([user, seed, ask, late, marked])
        first, last = late, marked
    else:
        await journal.append_messages([user, marked, ask, late])
        first, last = marked, late
    idx = await asyncio.to_thread(transcript_index.refresh_index, root, sid)
    assert idx and await asyncio.to_thread(index_read_model.publish, root, sid, idx)
    url = f"/v1/desktop/sessions/{sid}"
    rich = {"inline_ui": 1, "inline_ui_image_grid": 1, "journal_order": 1}
    opts = {**rich, "open_frame": 1, "condensed": 1}
    for endpoint, params, anchor in (
        (url, opts, last),
        (url + "/history", {**opts, "around_id": first.id}, first),
        (url + "/history", {**opts, "around_id": last.id}, last),
        (url + "/history/span", {**rich, "from_id": first.id, "to_id": last.id}, first),
    ):
        response = await client.get(endpoint, params=params)
        assert response.status_code == 200
        page = response.json()["result"]
        if endpoint == url:
            page = page["payload"]["history"]
        rows = {r["id"]: r for r in page["entries"] if r["id"] in {first.id, last.id}}
        overlays = page["inline_ui"]["messages"]
        if order == "literal":
            assert set(rows) == {first.id, last.id}
            assert marked.id in overlays and late.id not in overlays
            assert rows[late.id]["payload"]["content"][0]["text"] == source
        else:
            assert set(rows) == {anchor.id} and anchor.id in overlays
            if endpoint.endswith("span"):
                assert page["has_more_in_span"] and page["next_after_id"]
            else:
                assert page["has_newer" if anchor is first else "has_more"]


@pytest.mark.asyncio
async def test_legacy_widget_span_counts_envelope_at_exact_cut(move_api):
    from local_operator.harness.types import CustomMessage, TextContent, ToolResult
    from local_operator.session import index_read_model, transcript_index
    from local_operator.session.row_clip import wire_size

    client, app, root = move_api
    sid = await app.state.desktop_sessions.create(str(root))
    journal = Transcript(root / "sessions" / sid)
    grid = '```lop-ui\n{"type":"image_grid","items":[{"src":"/tmp/a.png","label":"A"}]}\n```'
    user = Message.user("Compare.", provider_payload={"lop_input_surface": "desktop"})
    marker = Message.assistant(grid)
    marker._inline_ui_source_version = 1
    ask = CustomMessage(
        custom_type="ask_response", attribution="user", details={"status": "answered"}
    )
    filler = Message.assistant("x" * 66000)
    reply = _legacy_widget_answer("Approved.\n\n" + grid)
    await journal.append_messages([user, marker, ask, filler, reply])
    idx = await asyncio.to_thread(transcript_index.refresh_index, root, sid)
    assert idx and await asyncio.to_thread(index_read_model.publish, root, sid, idx)

    async def fetch(**options):
        params = dict(
            from_id=filler.id,
            to_id=reply.id,
            inline_ui=1,
            inline_ui_image_grid=1,
            journal_order=1,
            **options,
        )
        response = await client.get(f"/v1/desktop/sessions/{sid}/history/span", params=params)
        assert response.status_code == 200
        return response.json()["result"]

    full = await fetch()
    cap = wire_size(full)
    assert reply.id in full["inline_ui"]["messages"] and await fetch(max_bytes=cap) == full
    short = await fetch(max_bytes=cap - 1)
    assert short["has_more_in_span"] and short["next_after_id"] == filler.id
    assert wire_size(short) < cap and len(short["entries"]) == 1
    continued = await fetch(max_bytes=cap - 1, after_id=filler.id)
    assert reply.id in continued["inline_ui"]["messages"]

    # The assistant and first result are an atomic pair, even at the minimum
    # span size. Keep the projection and a retrievable tool preview together.
    progress = _legacy_widget_answer(grid, progress=True)
    tool = Message.tool_result(
        ToolResult(tool_call_id="check", tool_name="read", content=[TextContent(text="x" * 100000)])
    )
    await journal.append_messages([progress, tool])
    response = await client.get(
        f"/v1/desktop/sessions/{sid}/history/span",
        params=dict(
            from_id=progress.id,
            to_id=tool.id,
            inline_ui=1,
            inline_ui_image_grid=1,
            journal_order=1,
            max_bytes=65536,
        ),
    )
    assert response.status_code == 200
    pair = response.json()["result"]
    assert [row["id"] for row in pair["entries"]] == [progress.id, tool.id]
    assert pair["entries"][1]["truncated"]["ref"] and wire_size(pair) <= 65536
    assert progress.id in pair["inline_ui"]["messages"]


@pytest.mark.asyncio
@pytest.mark.parametrize("marked", [False, True])
async def test_legacy_widget_span_keeps_atomic_pair_identity_through_preview_floor(
    move_api, marked
):
    from local_operator.harness.types import (
        CustomMessage,
        TextContent,
        ToolCall,
        ToolResult,
    )
    from local_operator.providers.replay import visible_fingerprint
    from local_operator.session import index_read_model, transcript_index
    from local_operator.session.row_clip import canonical_row_bytes, wire_size

    client, app, root = move_api
    sid = await app.state.desktop_sessions.create(str(root))
    journal = Transcript(root / "sessions" / sid)
    grid = (
        '```lop-ui\n{"type":"image_grid","columns":3,"items":['
        '{"src":"/tmp/a.png","label":"A"},{"src":"/tmp/b.png","label":"B"},'
        '{"src":"/tmp/c.png","label":"C"}]}\n```'
    )
    seed = Message.assistant(grid)
    seed._inline_ui_source_version = 1
    user = Message.user("Compare.", provider_payload={"lop_input_surface": "desktop"})
    ask = CustomMessage(
        custom_type="ask_response", attribution="user", details={"status": "answered"}
    )
    await journal.append_messages([user, seed, ask])
    pairs = []
    # Straddle the last few bytes of a legal preview, a ref-only result,
    # and an assistant whose full basis cannot fit twice even on its own.
    for length in (31900, 32050, 32065, 32079, 32100, 32150, 40000, 100):
        source = "x" * length + "\n\n" + grid
        progress = _legacy_widget_answer(source, progress=True)
        call = ToolCall(id=f"call_{length:024d}", name="read", arguments={"path": "report"})
        progress.tool_calls = [call]
        progress._inline_ui_source_version = 1 if marked else None
        assert progress.provider_payload
        progress.provider_payload["native_replay"]["visible"] = visible_fingerprint(
            source, [{"id": call.id, "name": call.name, "args": call.arguments}]
        )
        # The last result exceeds even the row cap before the pair is priced.
        body = "a" * (1600000 if length == 100 else 12000)
        tool = Message.tool_result(
            ToolResult(tool_call_id=call.id, tool_name="read", content=[TextContent(text=body)])
        )
        await journal.append_messages([progress, tool])
        pairs.append((length, progress, tool, call.id))
    idx = await asyncio.to_thread(transcript_index.refresh_index, root, sid)
    assert idx and await asyncio.to_thread(index_read_model.publish, root, sid, idx)
    url = f"/v1/desktop/sessions/{sid}/history"
    for length, progress, tool, call_id in pairs:
        cap = 1572864 if length == 100 else 65536
        params = dict(
            from_id=progress.id,
            to_id=tool.id,
            max_bytes=cap,
            inline_ui=1,
            inline_ui_image_grid=1,
            journal_order=1,
        )
        response = await client.get(url + "/span", params=params)
        assert response.status_code == 200
        page = response.json()["result"]
        assert not page["has_more_in_span"] and wire_size(page) <= cap
        first, second = page["entries"]
        assert [first["id"], second["id"]] == [progress.id, tool.id]
        assert (
            first["payload"]["tool_calls"][0]["id"] == second["payload"]["tool_call_id"] == call_id
        )
        assert second["payload"]["role"] == "tool" and second["payload"]["tool_name"] == "read"
        assert "```lop-ui" not in str(page["entries"])
        if progress.id in page.get("inline_ui", {}).get("messages", {}):
            assert (
                page["inline_ui"]["messages"][progress.id]["text"]
                == first["payload"]["content"][0]["text"]
            )
        else:
            assert length > 32065 and first["truncated"]["omitted"]
        if length == 32065:
            assert second["truncated"]["omitted"]  # the complete grid still fits
        for row in page["entries"]:
            assert row["ts_source"] == "entry" and isinstance(row["journal_seq"], int)
            if marker := row.get("truncated"):
                basis = {k: v for k, v in row.items() if k != "truncated"}
                assert marker["shown_bytes"] == len(canonical_row_bytes(basis))
                original = await client.get(url + "/rows/" + marker["ref"])
                assert original.status_code == 200
                data = original.json()["result"]
                assert data["bytes_total"] == marker["bytes_total"]
                if data["eof"]:
                    full = base64.b64decode(data["data"])
                    assert (
                        len(full) == marker["bytes_total"] and json.loads(full)["id"] == row["id"]
                    )
        # The ref-only fallback is local to this budget, not a retraction.
        if length == 40000:
            larger = await client.get(url + "/span", params={**params, "max_bytes": 100000})
            roomy = larger.json()["result"]
            assert progress.id in roomy["inline_ui"]["messages"]
            assert all("truncated" not in row for row in roomy["entries"])


@pytest.mark.asyncio
@pytest.mark.parametrize("snapshot", [False, True])
async def test_legacy_widget_never_spends_another_rows_downgrade_bytes(
    move_api, monkeypatch, snapshot
):
    from local_operator.harness.types import CustomMessage
    from local_operator.server.routes import desktop_sessions
    from local_operator.session import index_read_model, transcript_index
    from local_operator.session.row_clip import wire_size

    client, app, root = move_api
    sid = await app.state.desktop_sessions.create(str(root))
    journal = Transcript(root / "sessions" / sid)
    marker = Message.assistant(
        "w" * 9000 + '\n\n```lop-ui\n{"type":"bar","title":"Counts","data":[["A",2]]}\n```'
    )
    marker._inline_ui_source_version = 1
    user = Message.user("Compare.", provider_payload={"lop_input_surface": "desktop"})
    ask = CustomMessage(
        custom_type="ask_response", attribution="user", details={"status": "answered"}
    )
    filler = Message.assistant("x" * (236000 if snapshot else 43800))
    items = [{"src": "/tmp/a.png", "label": f"Layout {i}"} for i in range(16)]
    source = (
        "```lop-ui\n"
        + (" " * 14000 if snapshot else "")
        + json.dumps({"type": "image_grid", "items": items}, indent=None if snapshot else 12)
        + "\n```"
    )
    reply = _legacy_widget_answer(source)
    await journal.append_messages([user, filler, marker, ask, reply])
    idx = await asyncio.to_thread(transcript_index.refresh_index, root, sid)
    assert idx and await asyncio.to_thread(index_read_model.publish, root, sid, idx)
    url = f"/v1/desktop/sessions/{sid}"
    opts: dict[str, Any] = dict(inline_ui=1, inline_ui_image_grid=1, journal_order=1)
    cap = 262144 if snapshot else 65536
    if snapshot:
        opts.update(open_frame=1, condensed=1)
    else:
        url += "/history/span"
        opts.update(from_id=filler.id, to_id=reply.id, max_bytes=cap)
    for initial, final in ((True, True), (False, False), (True, False)):
        caps = iter((initial, final))
        monkeypatch.setattr(desktop_sessions, "_image_grid_read_capable", lambda *a: next(caps))
        response = await client.get(url, params=opts)
        assert response.status_code == 200
        page = response.json()["result"]
        if snapshot:
            page = page["payload"]["history"]
            assert page["has_more"] and page["next_before_id"]
            assert (reply.id in page["inline_ui"]["messages"]) == final
            assert ("```lop-ui" in str(page["entries"])) != final
        else:
            assert page["has_more_in_span"] and page["next_after_id"]
            assert reply.id not in {r["id"] for r in page["entries"]}
        assert marker.id in page["inline_ui"]["messages"]
        assert wire_size(page) <= cap
        if not snapshot:
            caps = iter((initial, final))
            continuation = await client.get(url, params={**opts, "after_id": page["next_after_id"]})
            tail = continuation.json()["result"]
            assert wire_size(tail) <= cap and not tail["has_more_in_span"]
            assert (reply.id in tail.get("inline_ui", {}).get("messages", {})) == final
            assert ("```lop-ui" in str(tail["entries"])) != final


@pytest.mark.asyncio
async def test_dense_legacy_widgets_page_without_losing_newest_or_older_rows(move_api, monkeypatch):
    """The sidecar ceiling can bind long before the full page ceiling."""
    from local_operator.harness.types import CustomMessage
    from local_operator.session import condensed_reader as reader
    from local_operator.session.row_clip import wire_size
    from local_operator.session.runtime.inline_ui_egress import _MAX_SIDECAR_BYTES

    client, app, root = move_api
    sid = await app.state.desktop_sessions.create(str(root))
    journal = Transcript(root / "sessions" / sid)
    grid = '```lop-ui\n{"type":"image_grid","items":[{"src":"/tmp/a.png","label":"A"}]}\n```'
    user = Message.user("Compare.", provider_payload={"lop_input_surface": "desktop"})
    control = Message.assistant(grid)
    control._inline_ui_source_version = 1
    ask = CustomMessage(
        custom_type="ask_response", attribution="user", details={"status": "answered"}
    )
    replies = [_legacy_widget_answer("Details. " * 300 + "\n\n" + grid) for _ in range(24)]

    marked = [
        Message.assistant('```lop-ui\n{"type":"bar","title":"Counts","data":[["X",1]]}\n```')
        for _ in range(64)
    ]
    for item in marked:
        item._inline_ui_source_version = 1
    await journal.append_messages([user, control, *marked, ask, *replies])
    visits = 0
    build = reader.journal_inline_ui

    def count(entries, *args, **kwargs):
        nonlocal visits
        visits += len(entries)
        return build(entries, *args, **kwargs)

    monkeypatch.setattr(reader, "journal_inline_ui", count)
    url = f"/v1/desktop/sessions/{sid}/history"
    params = {"open_frame": 1, "condensed": 1, "inline_ui": 1, "inline_ui_image_grid": 1}
    expected = [msg.id for msg in replies]
    seen = []
    for _ in range(2):
        response = await client.get(url, params=params)
        assert response.status_code == 200
        page = response.json()["result"]
        assert wire_size(page["inline_ui"]) <= _MAX_SIDECAR_BYTES
        ids = [e["id"] for e in page["entries"] if e["id"] in expected]
        assert ids and set(ids) <= page["inline_ui"]["messages"].keys()
        seen[:0] = ids
        if page["has_more"]:
            params["before_id"] = page["next_before_id"]
    assert seen == expected
    assert 0 < visits < 10 * len(marked)  # no full-envelope rebuild per eviction
    # Spans expand in the opposite direction. Stop at the same envelope limit
    # and leave a valid continuation, not a suffix of literal fallback rows.
    response = await client.get(
        url + "/span",
        params={
            "from_id": expected[0],
            "to_id": expected[-1],
            "inline_ui": 1,
            "inline_ui_image_grid": 1,
        },
    )
    assert response.status_code == 200
    span = response.json()["result"]
    ids = [e["id"] for e in span["entries"]]
    assert span["has_more_in_span"] and span["next_after_id"] == ids[-1]
    assert ids == expected[: len(ids)] == list(span["inline_ui"]["messages"])


@pytest.mark.asyncio
async def test_legacy_widget_recovery_extends_proof_past_history_window(tmp_path, monkeypatch):
    from local_operator.harness.types import CustomMessage
    from local_operator.server.utils import desktop_widget_recovery as repair
    from local_operator.session.condensed_reader import CONDENSED_HISTORY_BUDGET_BYTES

    journal = Transcript(tmp_path / "journal")
    grid = '```lop-ui\n{"type":"image_grid","items":[{"src":"/tmp/a.png","label":"A"}]}\n```'
    control = Message.assistant(grid)
    control._inline_ui_source_version = 1
    user = Message.user("Compare.", provider_payload={"lop_input_surface": "desktop"})
    ask = CustomMessage(
        custom_type="ask_response", attribution="user", details={"status": "answered"}
    )
    await journal.append_messages([user, control, ask])
    path = journal.directory / TRANSCRIPT_FILENAME
    payload = {"kind": "message", "role": "tool", "content": [{"text": "x" * (1 << 20)}]}
    with path.open("a", encoding="utf-8") as out:
        for i in range(17):
            entry = TranscriptEntry(f"tool-{i}", time.time(), "message", payload)
            out.write(entry.to_json() + "\n")
    assert path.stat().st_size > CONDENSED_HISTORY_BUDGET_BYTES
    marker_reads = 0
    read_marker = repair._read_inline_ui_blocks

    def counted_marker(blocks):
        nonlocal marker_reads
        marker_reads += 1
        if marker_reads == 1:
            # A writer can record spend while the first expensive read is in
            # progress. The new cut must be checked without replaying the run.
            row = TranscriptEntry(
                "cost", time.time(), "custom", {"custom_type": "session_spend.v1"}
            )
            with path.open("a", encoding="utf-8") as out:
                out.write(row.to_json() + "\n")
        return read_marker(blocks)

    monkeypatch.setattr(repair, "_read_inline_ui_blocks", counted_marker)

    async def project(msg, *, stripped=False):
        wire = msg.model_dump(exclude={"provider_payload", "usage"} if stripped else set())
        return await repair.recover_widgets(
            journal.directory,
            {"type": "message_end", "message": wire},
            image_grid=True,
            budget=65_536,
            live=True,
        )

    first = _legacy_widget_answer(grid, progress=True)
    assert "inline_ui" not in await project(first, stripped=True)
    assert first.id in (await project(first))["inline_ui"]["messages"]
    await journal.append_message(first)
    assert first.id in (await project(first, stripped=True))["inline_ui"]["messages"]
    await journal.append_custom("attention_started", {"opener": "wake", "input_count": 1})
    assert "inline_ui" not in await project(_legacy_widget_answer(grid))
    assert marker_reads == 1  # changing tail, not a fresh historical scan on each repaint
    # Replacement (as at archive fold) must invalidate admission, even when
    # the new journal contains the identical assistant id, text and witness.
    replacement = Transcript(tmp_path / "replacement")
    await replacement.append_message(first)
    (replacement.directory / TRANSCRIPT_FILENAME).replace(path)
    assert "inline_ui" not in await project(first, stripped=True)


@pytest.mark.asyncio
async def test_legacy_widget_cold_tail_then_expansion_across_huge_tool(tmp_path):
    from local_operator.harness.types import CustomMessage
    from local_operator.server.utils import desktop_widget_recovery as repair

    journal = Transcript(tmp_path / "journal")
    bar = '```lop-ui\n{"type":"bar","title":"Counts","data":[["A",2]]}\n```'
    older = _legacy_widget_answer(bar)
    shadow = Message.assistant(bar)
    await journal.append_messages([older, shadow])
    # A legitimate tool row larger than a full indexed record. Stream the
    # fixture too, so this test need not materialise a 32 MiB string.
    path = journal.directory / TRANSCRIPT_FILENAME
    with path.open("ab") as out:
        out.write(b'{"id":"tool","ts":1,"type":"message","payload":{"kind":"message",')
        out.write(b'"role":"tool","content":[{"text":"')
        for _ in range(32):
            out.write(b"x" * (1 << 20))
        out.write(b'"}]}}\n')
    user = Message.user("Compare.", provider_payload={"lop_input_surface": "desktop"})
    marker = Message.assistant(bar)
    marker._inline_ui_source_version = 1
    answer = CustomMessage(
        custom_type="ask_response", attribution="user", details={"status": "answered"}
    )
    reply = _legacy_widget_answer(bar)
    await journal.append_messages([user, marker, answer, reply])
    assert repair._eligible(journal.directory, {reply.id: bar}, None) == {reply.id}
    proof = repair._journal(path, journal.directory).proof
    assert proof and len(proof.positions) == 4  # independent cut, not a historical scan
    # Missing in a tail is not absent on disk: an already-used id must not
    # acquire pending-end authority, even with a fresh valid native witness.
    pending = {**reply.model_dump(), "id": shadow.id}
    assert not repair._eligible(journal.directory, {shadow.id: bar}, pending)
    assert repair._eligible(journal.directory, {older.id: bar, reply.id: bar}, None) == {reply.id}


@pytest.mark.asyncio
async def test_desktop_legacy_recovery_indexes_one_generation_and_honors_replacements(
    tmp_path, monkeypatch
):
    from local_operator.harness.types import CustomMessage
    from local_operator.server.utils import desktop_widget_recovery as repair

    journal = Transcript(tmp_path / "journal")
    bar = '```lop-ui\n{"type":"bar","title":"Counts","data":[["A",2]]}\n```'
    control = Message.assistant(bar)
    control._inline_ui_source_version = 1
    user = Message.user("Compare.", provider_payload={"lop_input_surface": "desktop"})
    ask = CustomMessage(
        custom_type="ask_response", attribution="user", details={"status": "answered"}
    )
    replies = [_legacy_widget_answer(bar) for _ in range(4)]
    await journal.append_messages([user, control, ask, *replies])
    scan = repair._scan
    scans = 0

    def count(*args, **kwargs):
        nonlocal scans
        scans += 1
        return scan(*args, **kwargs)

    monkeypatch.setattr(repair, "_scan", count)
    for msg in replies:
        data = {"type": "message_end", "message": msg.model_dump()}
        recovered = await repair.recover_widgets(
            journal.directory, data, image_grid=True, budget=65_536
        )
        assert list(recovered["inline_ui"]["messages"]) == [msg.id]
    initial_scans = scans
    replacement = Message.assistant("Edited.", id=replies[-1].id)
    await journal.append_message(replacement)
    event = {"type": "message_end", "message": replies[-1].model_dump()}
    for live in (True, False):
        assert (
            await repair.recover_widgets(
                journal.directory, event, image_grid=True, budget=65_536, live=live
            )
            is event
        )
    assert initial_scans == 1 and scans == 2


@pytest.mark.asyncio
async def test_desktop_pending_markdown_is_lossless_across_replay_and_seeds(tmp_path):
    from local_operator.harness.types import MessageUpdateEvent
    from local_operator.server.utils.desktop_sessions import REPLAY_COUNT

    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    shell = Message(role="assistant")
    intro = "````md\n```lop-ui\n{}\n```\n````\n\nBefore.\n```lop-ui\n"
    parts = ["    "] * (REPLAY_COUNT + 1)
    tail = '{"type":"image_grid"}\n```\nAfter.\n```python\nprint(42)\n```'
    try:
        async with pool.session(sid, read=True) as bridge:

            def stream(cursor):
                return bridge.events(
                    bridge.subscribe(inline_ui=True, inline_ui_image_grid=True),
                    epoch=bridge.epoch,
                    after_seq=cursor,
                    inline_ui=True,
                    delta_resume=True,
                )

            async with contextlib.aclosing(stream(bridge.sequence)) as live:
                assert (await anext(live))["type"] == "open"
                text = ""
                for part in [intro, *parts]:
                    bridge._event(MessageUpdateEvent(message=shell, delta=part))
                    frame = await anext(live)
                    if frame["type"] == "snapshot":
                        frame = await anext(live)
                    text += frame["payload"]["delta"]
                assert text == intro + "".join(parts)
                cursor = bridge.sequence
                bridge._event(MessageUpdateEvent(message=shell, delta=tail))
                assert (await anext(live))["payload"]["delta"] == tail
                async with contextlib.aclosing(stream(cursor)) as resumed:
                    assert (await anext(resumed))["payload"]["gap"] is False
                    replay = await anext(resumed)
                    assert text + replay["payload"]["delta"] == intro + "".join(parts) + tail
                seed = MessageUpdateEvent(message=Message.assistant(intro, id=shell.id)).model_dump(
                    mode="json"
                )
                state = {"live_events": [seed]}
                for kind, payload in (
                    ("frontend.update", {"changes": state}),
                    ("frontend.replace", {"frontend": {"snapshot": state}}),
                    ("event", seed),
                ):
                    bridge.publish(kind, payload)
                    assert (await anext(live))["payload"] == payload
    finally:
        await pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("items", [False, True, None])
async def test_legacy_widget_live_end_replay_and_catchup(
    tmp_path: Path, items: bool | None
) -> None:
    from local_operator.harness.types import (
        AgentEndEvent,
        CustomMessage,
        HistoryDeltaEvent,
        MessageEndEvent,
        MessageUpdateEvent,
    )
    from local_operator.server.utils import desktop_widget_recovery as repair
    from local_operator.session.attached import deserialize_event
    from local_operator.session.runtime.inline_ui_egress import InlineUiEvents

    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    journal = Transcript(tmp_path / "sessions" / sid)
    grid = '```lop-ui\n{"type":"image_grid","title":"Pair","images":[{"src":"/tmp/b.png"}]}\n```'
    control = Message.assistant(grid)
    control._inline_ui_source_version = 1
    user = Message.user("Compare.", provider_payload={"lop_input_surface": "desktop"})
    answer = CustomMessage(
        custom_type="ask_response", attribution="user", details={"status": "answered"}
    )
    if items is None:

        async def accept(enabled):
            return {"accepted": True}

        rid = str(uuid.uuid4())
        receipts = DesktopReceipts(tmp_path)
        request = Prompt(request_id=rid, text=user.text, inline_ui=True)
        await receipts.run_prompt(sid + ":" + rid, request.model_dump(), accept)
        receipts.close()
        await journal.append_message(user, producer_command_id=rid)
        await journal.append_custom("attention_started", {"opener": "resume_catchup"})
        await journal.append_message(
            CustomMessage(custom_type="wake_prompt", attribution="user", details={"text": "check"})
        )
    else:
        await journal.append_messages([user, control, answer])
    if items:
        grid = (
            '```lop-ui\n{"type":"image_grid","columns":2,"items":'
            '[{"src":"/tmp/b.png","label":"Before"},{"src":"/tmp/a.png","label":"After"}]}\n```'
        )
    progress = _legacy_widget_answer("Look.\n\n" + grid, progress=True)
    owner = InlineUiEvents(sidecars=True, image_grid=True)
    end = owner.dump(MessageEndEvent(message=progress))
    assert "inline_ui" not in end
    try:
        async with pool.session(sid, read=True) as bridge:

            def events(seq, rich=True):
                return bridge.events(
                    bridge.subscribe(inline_ui=True, inline_ui_image_grid=rich),
                    epoch=bridge.epoch,
                    after_seq=seq,
                    inline_ui=True,
                    delta_resume=True,
                )

            def check(frame):
                data = frame["payload"]
                overlay = data["inline_ui"]["messages"][progress.id]
                assert [w["payload"]["type"] for w in overlay["widgets"]] == ["image_grid"]
                body = data["message"] if "message" in data else data["messages"][0]
                assert overlay["text"] == body["content"][0]["text"]
                assert "lop-ui" not in overlay["text"]
                # A final owner downgrade can still happen after dequeue.
                plain = frame.for_inline_ui(provider_login=False, image_grid=False)["payload"]
                original = plain["message"] if "message" in plain else plain["messages"][0]
                assert original["content"][0]["text"] == progress.text
                assert "literal" not in json.dumps(overlay)

            async with contextlib.aclosing(events(bridge.sequence)) as stream:
                assert (await anext(stream))["type"] == "open"
                # An unmarked delta says nothing about provenance. It must not
                # activate a partial schema, even if a literal opener is visible.
                bridge._event(
                    MessageUpdateEvent(
                        message=Message(role="assistant", id=progress.id),
                        delta="Look.\n\n```lop-ui",
                    )
                )
                delta = await anext(stream)
                if delta["type"] == "snapshot":
                    delta = await anext(stream)
                assert "inline_ui" not in delta["payload"]
                assert delta["payload"]["delta"] == "Look.\n\n```lop-ui"
                mid_cursor = bridge.sequence
                bridge._event(MessageUpdateEvent(message=progress, delta=grid[len("```lop-ui") :]))
                pending = (await anext(stream))["payload"]
                assert delta["payload"]["delta"] + pending["delta"] == progress.text
                assert pending["message"]["content"][0]["text"] == progress.text
                assert "inline_ui" not in pending
                cursor = bridge.sequence
                bridge._event(deserialize_event(end))
                check(await anext(stream))
                # The tool batch has not committed the reply yet. Evict the
                # original journal from the shared index while the same frame
                # remains in the bridge's replay ring. Revalidate from disk.
                path = journal.directory / TRANSCRIPT_FILENAME
                original = repair._journal(path, journal.directory)
                for i in range(repair._journal.cache_info().maxsize or 0):
                    other = tmp_path / str(i)
                    repair._journal(other / TRANSCRIPT_FILENAME, other)
                assert repair._journal(path, journal.directory) is not original
                await journal.append_custom("session_state", {"text": "tool still running"})
                async with contextlib.aclosing(events(cursor)) as resumed:
                    await anext(resumed)
                    check(await anext(resumed))
                # Neither a new epoch nor a different sequence may use the
                # retained frame's proof, even with the same native witness.
                retained = bridge.replay[-1][0]
                assert isinstance(retained, module.PreEncodedFrame)
                for key in ((bridge.epoch, cursor + 2), ("another-epoch", cursor + 1)):
                    assert (
                        await repair.recover_widgets(
                            journal.directory,
                            end,
                            image_grid=True,
                            budget=65536,
                            frame_id=key,
                            retained=retained.pending_widget_end,
                        )
                        is end
                    )
                await journal.append_message(progress)
                for event in (
                    AgentEndEvent(messages=[progress]),
                    HistoryDeltaEvent(messages=[progress]),
                ):
                    bridge._event(deserialize_event(owner.dump(event)))
                    check(await anext(stream))
            async with contextlib.aclosing(events(mid_cursor)) as stream:
                await anext(stream)
                replayed = (await anext(stream))["payload"]
                assert replayed == pending
                check(await anext(stream))
            async with contextlib.aclosing(events(cursor)) as stream:
                await anext(stream)
                check(await anext(stream))
            async with contextlib.aclosing(events(cursor, rich=False)) as stream:
                await anext(stream)
                raw = (await anext(stream))["payload"]
                assert "inline_ui" not in raw
                assert raw["message"]["content"][0]["text"] == progress.text
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_cold_local_first_stream_snapshot_carries_image_grid(tmp_path: Path) -> None:
    """A cold local open's FIRST stream frame already carries the grid placement.

    No runtime is attached yet, so no authenticated owner connection has
    answered its capability dial. The desktop server still projects the journal
    itself (``journal_inline_ui``), so the subscriber's effective image_grid
    capability must resolve from THIS build's ``/v1/capabilities`` advertisement
    — resolving from the live connection alone shipped the Markdown fallback
    images on first paint and snapped to the grid once the runtime attached.
    A viewer that never opted in still receives no placement, and a peer-owned
    session keeps the negotiated-connection requirement.
    """
    from local_operator.harness.types import Message

    root = tmp_path / "cold-grid"
    root.mkdir()
    pool = DesktopSessions(root)
    sid = await pool.create(str(root))
    journal = Transcript(root / "sessions" / sid)
    await journal.append_message(Message.user("Compare screenshots."))
    grid = {
        "type": "image_grid",
        "title": "Shots",
        "columns": 2,
        "images": [
            {"src": "/tmp/b.png", "label": "Before"},
            {"src": "/tmp/a.png", "label": "After"},
        ],
    }
    answer = Message.assistant("Lead\n\n```lop-ui\n" + json.dumps(grid) + "\n```\n\nTail")
    answer._inline_ui_source_version = 1
    await journal.append_message(answer)

    try:
        async with pool.session(sid, read=True) as bridge:
            assert bridge.remote_row is None
            assert bridge.remote is not None and bridge.remote.is_cold is True
            assert bridge.inline_ui_image_grid_capable is True

            async def first_snapshot_row(sub: Any) -> dict[str, Any]:
                stream = bridge.events(
                    sub,
                    epoch=bridge.epoch,
                    after_seq=bridge.sequence,
                    open_frame=True,
                    condensed=True,
                    display_mode="by-turn",
                    inline_ui=True,
                )
                try:
                    while True:
                        frame = await asyncio.wait_for(anext(stream), timeout=20)
                        if frame.get("type") == "snapshot":
                            history = frame["payload"]["history"]
                            ui = history.get("inline_ui") or {}
                            return (ui.get("messages") or {}).get(answer.id) or {}
                finally:
                    await stream.aclose()

            requested_row = await first_snapshot_row(
                bridge.subscribe(
                    inline_ui=True,
                    inline_ui_image_grid=True,
                    inline_ui_image_grid_requested=True,
                )
            )
            requested_types = [w["payload"]["type"] for w in requested_row.get("widgets", [])]
            assert requested_types == ["image_grid"], requested_types
            assert isinstance(requested_row["widgets"][0].get("span"), int)
            assert requested_row["widgets"][0]["span"] > 0

            # Negative control: a subscriber that never opted in gets no placement.
            base_row = await first_snapshot_row(
                bridge.subscribe(
                    inline_ui=True,
                    inline_ui_image_grid=False,
                    inline_ui_image_grid_requested=False,
                )
            )
            assert not base_row.get("widgets"), base_row

            # A PEER-owned session never resolves from the local build: the peer
            # serves its own read and its build is known only from the dial.
            bridge.remote_row = cast(Any, SimpleNamespace(owner_device="other-device"))
            try:
                assert bridge.inline_ui_image_grid_capable is False
                assert bridge.inline_ui_provider_login_capable is False
            finally:
                bridge.remote_row = None
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_cold_local_provider_login_reads_resolve_without_a_connected_owner(
    move_api,
) -> None:
    """A cold local session still serves provider-login cards to an opting viewer.

    Same class as the image_grid cold-open gap: ``_provider_login_read_capable``
    went through the live connect client, which a cold facade never has. A
    viewer that does not send ``inline_ui_provider_login=1`` still gets no card.
    """
    from local_operator.harness.types import Message

    client, app, root = move_api
    work = root / "provider-login-cold"
    work.mkdir()
    pool = app.state.desktop_sessions
    sid = await pool.create(str(work))
    journal = Transcript(root / "sessions" / sid)
    await journal.append_message(Message.user("Sign in please."))
    card = '```lop-ui\n{"type":"provider-login","target":{"kind":"mcp_plugin","id":"notion"}}\n```'
    answer = Message.assistant(f"Sign in first.\n\n{card}\n\nThen continue.")
    answer._inline_ui_source_version = 1
    await journal.append_message(answer)
    url = f"/v1/desktop/sessions/{sid}"
    caps = await client.get("/v1/capabilities")
    assert caps.json()["result"]["features"]["inline_ui_provider_login"] == 1

    def widget_types(response: Any) -> list[str]:
        page = response.json()["result"]
        if "payload" in page:
            page = page["payload"]["history"]
        row = ((page.get("inline_ui") or {}).get("messages") or {}).get(answer.id) or {}
        return [w["payload"]["type"] for w in row.get("widgets", [])]

    requested = await client.get(
        f"{url}/history", params={"inline_ui": 1, "inline_ui_provider_login": 1}
    )
    assert requested.status_code == 200
    assert widget_types(requested) == ["provider-login"]
    snapshot = await client.get(
        url,
        params={"open_frame": 1, "inline_ui": 1, "inline_ui_provider_login": 1},
    )
    assert snapshot.status_code == 200
    assert widget_types(snapshot) == ["provider-login"]

    # Negative control: base inline_ui alone never enables provider cards.
    base = await client.get(f"{url}/history", params={"inline_ui": 1})
    assert base.status_code == 200
    assert widget_types(base) == []


@pytest.mark.asyncio
async def test_a_cold_snapshot_carries_the_stored_title(tmp_path):
    """UI #2099 Q1C-F1: a cold session's snapshot names it from ``title.json``.

    A session that is not running and was never on a loaded catalogue page has
    no live runtime to supply ``conversation_title``, so the frame shipped
    ``""`` while the catalogue row (``session_name`` -> ``stored_session_title``)
    showed the stored title, and the desktop header read "Untitled chat".
    """
    from local_operator.resume import write_session_title

    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    write_session_title(
        tmp_path / "sessions" / sid, "Quarterly invoices", user_set=False, past_names=[]
    )
    async with pool.session(sid, read=True) as bridge:
        snapshot = await bridge.snapshot()
    frontend = snapshot["payload"]["frontend"]["snapshot"]
    assert frontend["conversation_title"] == "Quarterly invoices"
    await pool.close()


@pytest.mark.asyncio
async def test_desktop_session_reader_keeps_older_urgent_notify_on_head_page(tmp_path):
    """Unscoped DesktopSessions.list() passes high-priority notification sessions as
    `urgent_off_page` so older conversations needing the user never fall off page 1."""
    from local_operator.notifications.store import NotificationStore

    sessions_dir = tmp_path / "sessions"
    urgent_sid = "a00000000001"
    for index, sid in enumerate((urgent_sid, "b00000000002", "c00000000003", "d00000000004")):
        folder = sessions_dir / sid
        folder.mkdir(parents=True, exist_ok=True)
        ts = 1_000.0 + index * 100.0
        (folder / "transcript.jsonl").write_text(
            json.dumps({"role": "user", "content": f"hello {sid}", "timestamp": ts}) + "\n",
            encoding="utf-8",
        )
        os.utime(folder / "transcript.jsonl", (ts, ts))
        os.utime(folder, (ts, ts))

    NotificationStore(tmp_path).notify(
        urgent_sid, title="Disk full", body_md="Clean up", priority="high"
    )
    pool = DesktopSessions(tmp_path)
    try:
        page = await pool.list(limit=2)
    finally:
        await pool.close()
    ids = [row["id"] for row in (*page.rows, *page.off_page)]
    assert urgent_sid in ids, ids


@pytest.mark.asyncio
async def test_send_and_new_chat_checks_leave_the_event_loop_free(tmp_path, monkeypatch):
    """The Guard seal read on every send, and the registry walks on every new chat."""
    from fastapi import FastAPI

    from local_operator import agents, teams
    from local_operator.server.routes import desktop_sessions as routes
    from local_operator.server.utils import desktop_profiles
    from tests.unit.server.loop_probe import LoopProbe

    credential = "seal-probe"
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", credential)
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes.router)
    sid = await pool.create(str(tmp_path))

    probe = LoopProbe()
    monkeypatch.setattr(
        "local_operator.guard.session_scope.is_session_sealed",
        probe.wrap("seal", lambda *_: True),
    )
    for name, cls in (("agents", agents.AgentRegistry), ("teams", teams.TeamRegistry)):
        monkeypatch.setattr(cls, "__init__", probe.wrap(name, cls.__init__))
    monkeypatch.setattr(desktop_profiles, "validate_target", lambda *_: "ok")

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {credential}"},
    ) as client:
        sent = await client.post(
            f"/v1/desktop/sessions/{sid}/messages",
            json={"request_id": str(uuid.uuid4()), "text": "hello"},
        )
    # Still refused, and still before anything is admitted.
    assert sent.status_code == 409, sent.text
    assert sent.json()["detail"]["code"] == "session_guard_sealed"
    await pool.mint_draft(str(tmp_path), target={"kind": "agent", "name": "any"})
    assert probe.names() == {"seal", "agents", "teams"}
    assert probe.blocked == []
    await pool.close()
