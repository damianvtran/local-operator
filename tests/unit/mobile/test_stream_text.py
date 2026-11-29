"""The display-rate text lane: runtime -> relay daemon -> phone (``stream_text``).

Each test pins one half of the contract in ``local_operator/mobile/stream_text.py``:
the cursor/mailbox arithmetic (UTF-16 offsets, idempotent pieces, rewrites), the
runtime's negotiated, rate-bounded send over a REAL socket, and the relay's
stream delivering a piece without waiting behind the 100 ms snapshot cap. The
phone's merge half (snapshot supersedes pieces) is ``stream-text.test.ts``.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest
from starlette.requests import Request

from local_operator.mobile.auth import COOKIE_NAME, sign_cookie
from local_operator.mobile.daemon import (
    MobileDaemon,
    SessionEntry,
    _LatestProjectionQueue,
    build_app,
)
from local_operator.mobile.stream_text import (
    MAX_FRAME_CHARS,
    STREAM_TEXT_MIN_INTERVAL_S,
    STREAM_TEXT_V1,
    StreamTextCursor,
    StreamTextMailbox,
    streaming_row,
    utf16_len,
)
from local_operator.mobile.types import (
    SessionProjection,
    SessionRecord,
    TranscriptEntry,
)
from local_operator.session.runtime.server import RuntimeServer
from tests.unit.session.runtime.test_server import FakeHandle

# -- pure arithmetic ---------------------------------------------------------


def test_utf16_len_counts_astral_characters_twice() -> None:
    assert utf16_len("abc") == 3
    assert utf16_len("a😀b") == 4  # JS "a😀b".length
    assert utf16_len("") == 0


def test_cursor_sends_the_extension_at_the_utf16_offset() -> None:
    cursor = StreamTextCursor()
    assert cursor.advance("a", "Hi 😀", False) == {"id": "a", "offset": 0, "text": "Hi 😀"}
    assert cursor.advance("a", "Hi 😀 there", False) == {"id": "a", "offset": 5, "text": " there"}
    assert cursor.advance("a", "Hi 😀 there", False) is None  # nothing new


def test_cursor_resets_when_the_row_was_rewritten_not_extended() -> None:
    cursor = StreamTextCursor()
    cursor.advance("a", "hello world", False)
    assert cursor.advance("a", "hello there", True) == {
        "id": "a",
        "offset": 0,
        "text": "hello there",
        "reset": True,
    }


def test_cursor_never_resends_a_settled_row_it_never_streamed() -> None:
    cursor = StreamTextCursor()
    assert cursor.advance("old", "an answer from long ago", True) is None


def test_cursor_still_sends_the_closing_text_of_a_streamed_row() -> None:
    cursor = StreamTextCursor()
    cursor.advance("a", "almost", False)
    assert cursor.advance("a", "almost done", True) == {"id": "a", "offset": 6, "text": " done"}


def test_cursor_bounds_a_burst_to_its_tail() -> None:
    cursor = StreamTextCursor()
    frame = cursor.advance("a", "x" * (MAX_FRAME_CHARS + 500), False)
    assert frame is not None
    assert len(frame["text"]) < MAX_FRAME_CHARS
    assert frame["offset"] + len(frame["text"]) == MAX_FRAME_CHARS + 500  # ends at the live edge


def test_streaming_row_is_the_newest_assistant_row_behind_tool_rows() -> None:
    projection = SessionProjection(session_id="s", pid=1, version=1)
    projection.transcript = [
        TranscriptEntry(id="u", kind="user", text="hi"),
        TranscriptEntry(id="a", kind="assistant", text="partial", final=False),
        TranscriptEntry(id="t", kind="tool", text=""),
    ]
    assert streaming_row(projection) == ("a", "partial", False)
    assert streaming_row(SessionProjection(session_id="s", pid=1, version=1)) is None


def test_mailbox_merges_contiguous_pieces_and_trims_overlap() -> None:
    async def run() -> list[dict[str, Any]]:
        box = StreamTextMailbox()
        box.add({"id": "a", "offset": 0, "text": "Hel"})
        box.add({"id": "a", "offset": 3, "text": "lo "})
        box.add({"id": "a", "offset": 4, "text": "o wor"})  # re-sent overlap
        assert box.wake.is_set()
        return box.drain()

    assert asyncio.run(run()) == [{"id": "a", "offset": 0, "text": "Hello wor"}]


def test_mailbox_keeps_the_newest_piece_across_a_gap_and_a_reset_replaces() -> None:
    async def run() -> list[dict[str, Any]]:
        box = StreamTextMailbox()
        box.add({"id": "a", "offset": 0, "text": "abc"})
        box.add({"id": "a", "offset": 10, "text": "xyz"})  # a gap: the snapshot fills it
        box.add({"id": "b", "offset": 0, "text": "new", "reset": True})
        return box.drain()

    assert asyncio.run(run()) == [
        {"id": "a", "offset": 10, "text": "xyz"},
        {"id": "b", "offset": 0, "text": "new", "reset": True},
    ]


# -- the runtime half, over a real socket ------------------------------------


class _Handle(FakeHandle):
    """A FakeHandle whose projection callback the test can ring like the fold does."""

    def __init__(self) -> None:
        super().__init__()
        self.ring = lambda: None
        self._projection.transcript = [TranscriptEntry(id="row", kind="assistant", text="")]

    def subscribe(self, on_projection):  # noqa: ANN001, ANN202
        self.ring = on_projection
        return lambda: None

    def grow(self, piece: str, *, final: bool = False) -> None:
        row = self._projection.transcript[0]
        row.text += piece
        row.final = final
        self.ring()


async def _dial(server: RuntimeServer, **auth: Any) -> tuple[Any, Any]:
    record = server._record
    reader, writer = await asyncio.open_connection("127.0.0.1", record.control_port)
    writer.write(json.dumps({"key": record.control_key, **auth}).encode() + b"\n")
    await writer.drain()
    return reader, writer


async def _frames(reader: Any, op: str, quiet_s: float) -> list[tuple[float, dict[str, Any]]]:
    seen: list[tuple[float, dict[str, Any]]] = []
    while True:
        try:
            line = await asyncio.wait_for(reader.readline(), quiet_s)
        except TimeoutError:
            return seen
        if not line:
            return seen
        frame = json.loads(line)
        if frame.get("op") == op:
            seen.append((time.monotonic(), frame["data"]))


async def _grow_a_row(**auth: Any) -> tuple[list[tuple[float, dict[str, Any]]], str]:
    """Dial a runtime with ``auth``, grow a row by 200 pieces, return what arrived."""
    handle = _Handle()
    server = RuntimeServer(handle, kind="daemon")
    await server.start_in_process()
    try:
        assert STREAM_TEXT_V1 in server._record.capabilities
        reader, writer = await _dial(server, **auth)
        await asyncio.sleep(0.05)  # the welcome lands
        typed = ""
        collected: list[tuple[float, dict[str, Any]]] = []

        async def collect() -> None:
            collected.extend(await _frames(reader, "stream_text", 0.3))

        task = asyncio.create_task(collect())
        for i in range(200):  # 200 growth events inside ~100 ms: a fast provider
            piece = f"w{i} "
            typed += piece
            handle.grow(piece)
            await asyncio.sleep(0.0005)
        await task
        writer.close()
        return collected, typed
    finally:
        await server.aclose()


@pytest.mark.asyncio
async def test_runtime_sends_row_growth_ahead_of_the_snapshot_and_bounds_the_rate() -> None:
    frames, typed = await _grow_a_row(stream_text=True)
    assert frames, "no stream_text frame reached the declared daemon"
    # NOTHING DROPPED OR DUPLICATED: the pieces rebuild the row exactly.
    rebuilt = ""
    for _, piece in frames:
        assert piece["id"] == "row" and piece["offset"] == len(rebuilt)
        rebuilt += piece["text"]
    assert rebuilt == typed
    # RATE: <= one frame per display interval, not one per growth event. 200
    # events over ~0.1-0.4 s must collapse to far fewer frames than events.
    assert len(frames) < 200 / 2, len(frames)


@pytest.mark.asyncio
async def test_runtime_sends_nothing_to_a_daemon_that_did_not_declare() -> None:
    # CAPABILITY GATE, runtime half: an older daemon never declares, so its
    # wire is the byte-identical legacy one.
    frames, _ = await _grow_a_row()
    assert frames == []


# -- the relay stream, past the snapshot cap ---------------------------------


def _daemon() -> tuple[MobileDaemon, SessionEntry]:
    daemon = MobileDaemon(password="pw", dial_registrants=False)
    record = SessionRecord(
        pid=900311,
        session_id="stream-text-fixture",
        control_port=1,
        control_key="synthetic",
        kind="tui",
        conversation_name="fixture",
        cwd="/synthetic",
        model_label="fixture",
    )
    entry = SessionEntry(record)
    entry.projection = SessionProjection(session_id=record.session_id, pid=record.pid, version=1)
    daemon.table.entries[record.pid] = entry
    return daemon, entry


async def _open(daemon: MobileDaemon, query: bytes) -> Any:
    app = build_app(daemon)
    route = next(r for r in app.routes if r.path == "/api/sessions/{session_id:str}/events")
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": route.path,
            "headers": [(b"cookie", f"{COOKIE_NAME}={sign_cookie('pw')}".encode())],
            "query_string": query,
            "path_params": {"session_id": "stream-text-fixture"},
        }
    )
    return (await route.endpoint(request)).body_iterator


@pytest.mark.asyncio
async def test_a_piece_does_not_wait_behind_the_snapshot_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.mobile import daemon as module

    monkeypatch.setattr(module, "PROJECTION_FRAME_INTERVAL_S", 0.6)
    daemon, entry = _daemon()
    stream = await _open(daemon, b"stream_text=1")
    assert (await anext(stream)).startswith("event: projection")
    queue = next(iter(daemon.table.session_subscribers[entry.record.session_id]))
    # A second snapshot now sits behind the cap's 0.6 s window ...
    queue.put_nowait({"version": 2, "session_id": entry.record.session_id})
    await asyncio.sleep(0.05)
    # ... and a text piece arriving meanwhile must not queue behind it.
    t0 = time.monotonic()
    queue.stream_text.add({"id": "row", "offset": 0, "text": "hello"})
    event = await asyncio.wait_for(anext(stream), 0.3)
    assert event.startswith("event: stream_text\n"), event
    assert json.loads(event.split("data: ", 1)[1]) == {"id": "row", "offset": 0, "text": "hello"}
    assert time.monotonic() - t0 < 0.1
    # The snapshot is still delivered, after the cap, with its own version.
    snapshot = await asyncio.wait_for(anext(stream), 1.0)
    assert snapshot.startswith("event: projection") and '"version": 2' in snapshot
    await stream.aclose()
    await daemon.close_phone_views()


@pytest.mark.asyncio
async def test_a_stream_that_did_not_opt_in_gets_no_mailbox() -> None:
    daemon, entry = _daemon()
    stream = await _open(daemon, b"")
    await anext(stream)
    queue = next(iter(daemon.table.session_subscribers[entry.record.session_id]))
    assert isinstance(queue, _LatestProjectionQueue) and queue.stream_text is None
    await stream.aclose()
    await daemon.close_phone_views()


# -- the whole path: runtime socket -> daemon dial -> a viewer's mailbox ------


@pytest.mark.asyncio
async def test_dial_forwards_runtime_pieces_to_opted_in_viewers_only() -> None:
    """The relay's dial loop is the hop between the two halves above: a piece the
    runtime sends must land in the mailbox of a viewer that opted in, and a
    legacy viewer's queue must stay untouched."""
    from local_operator.mobile.daemon import _dial

    handle = _Handle()
    server = RuntimeServer(handle, kind="daemon")
    await server.start_in_process()
    daemon = MobileDaemon(password="pw", dial_registrants=False)
    task: asyncio.Task[None] | None = None
    try:
        record = server._record
        entry = SessionEntry(record)
        daemon.table.entries[record.pid] = entry
        opted_in, legacy = _LatestProjectionQueue(), _LatestProjectionQueue()
        opted_in.stream_text = StreamTextMailbox()
        daemon.table.session_subscribers[record.session_id] = {opted_in, legacy}
        task = asyncio.create_task(_dial(daemon, entry))
        await asyncio.wait_for(entry.ready.wait(), 5)  # the welcome landed: the dial is live
        handle.grow("Hello ")
        handle.grow("world")
        mailbox = opted_in.stream_text
        await asyncio.wait_for(mailbox.wake.wait(), 5)
        await asyncio.sleep(STREAM_TEXT_MIN_INTERVAL_S * 3)  # the trailing pass
        pieces = mailbox.drain()
        assert pieces and pieces[0]["id"] == "row" and pieces[0]["offset"] == 0
        assert "".join(piece["text"] for piece in pieces) == "Hello world"
        assert legacy.stream_text is None  # a viewer that did not opt in holds no mailbox
    finally:
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await server.aclose()
