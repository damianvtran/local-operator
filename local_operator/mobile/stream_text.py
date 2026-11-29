"""Streaming-text deltas between a runtime, the phone relay and the phone (v1).

WHY THIS EXISTS. The phone used to see a streamed answer only through full
projection snapshots: the runtime coalesces its repaints behind a 50 ms delay
and a worker-thread build (``RuntimeServer._push_later``), and the relay then
forwards only the newest snapshot per ``PROJECTION_FRAME_INTERVAL_S`` (100 ms,
a tunnel-bandwidth bound: every snapshot carries the whole capped transcript).
Measured on a real runtime with a fake provider, the phone therefore received
~10 snapshots/s and each one was a lump of ~28 characters, however fast the
model generated: the cadence was a property of the transport, not of the model,
and no client-side pacing can turn a lump into the per-token flow the desktop
shows. This module is the missing narrow channel: the GROWTH OF THE ONE
STREAMING ASSISTANT ROW, sent as it happens (<= one frame per
``STREAM_TEXT_MIN_INTERVAL_S``) and as a few dozen bytes, while the snapshot
cadence and cap stay exactly as they were for everything else.

THE SNAPSHOT STAYS THE SOURCE OF TRUTH. A delta carries no authority of its
own; the phone treats it as an optimistic extension of the row text its latest
snapshot gave it (``stream-text.ts``) and any snapshot supersedes it. That is
why the wire needs no sequence numbers, acks or retransmission:

* a frame is ``{id, offset, text}``: ``text`` extends the row ``id`` at UTF-16
  ``offset`` (JavaScript string length, so the client indexes without
  conversion). Applying it is IDEMPOTENT (an overlap with text already held is
  trimmed) and ORDER-TOLERANT (a gap buffers until a snapshot or a later delta
  fills it);
* ``reset: true`` replaces the row text (the projected row was rewritten, not
  extended: an inline-UI projection or the closing ``MessageEnd``);
* losing any number of frames, or all of them, degrades to the old behaviour
  (snapshot cadence), never to wrong text: the final text is always the final
  snapshot's.

THREE HOPS, ONE NEGOTIATION PER HOP (no ``PROTOCOL_VERSION`` moves; absence is
the legacy reading everywhere):

1. runtime -> relay daemon: the runtime advertises ``STREAM_TEXT_V1`` in its
   record capabilities; the daemon declares ``stream_text`` on its auth frame
   only for a record that carries it, and the runtime sends ``op: stream_text``
   only to a daemon connection that declared it. An older runtime never sees the
   declaration; an older daemon never declares, so it never receives the op.
2. relay daemon -> phone: ``/api/sessions/<id>/events?stream_text=1`` opts a
   stream in to ``event: stream_text`` SSE events. An older web bundle never
   sends the parameter and gets the byte-identical legacy stream; a newer
   bundle on an older daemon sends a parameter the daemon ignores.
3. ``capabilities.stream_text`` on the relay's capabilities payload says a
   daemon build serves the parameter (observability and tests; the web declares
   the parameter unconditionally, like ``steer_journal_order``).

BOUNDED COST. One streaming row only, never the transcript; at most one frame
per ~16 ms per daemon connection (the display rate, NOT the 100 ms snapshot
cap); a frame is a piece of the row text plus ~60 bytes of envelope; a burst
larger than ``MAX_FRAME_CHARS`` sends its tail only (the snapshot carries the
rest); and the relay's per-viewer mailbox merges pending pieces so a stalled
phone never queues more than ``MAILBOX_MAX_CHARS`` per row.
"""

from __future__ import annotations

import asyncio
from typing import Any

#: Record capability: this runtime sends ``op: stream_text`` to a daemon
#: connection that declared ``stream_text`` on its auth frame.
STREAM_TEXT_V1 = "stream-text-v1"

#: The wire op (runtime -> daemon) and the SSE event name (daemon -> phone).
STREAM_TEXT_OP = "stream_text"

#: The auth-frame key (daemon -> runtime) and the SSE query parameter
#: (phone -> daemon) that opt in. One spelling for both hops.
STREAM_TEXT_PARAM = "stream_text"

#: Minimum spacing between ``stream_text`` frames from ONE runtime to ONE
#: daemon connection. 16 ms is one frame of a 60 Hz display: nothing finer is
#: visible, and it bounds the frame rate (hence the tunnel's per-session
#: request-free byte rate) at ~62/s however fast the provider streams.
STREAM_TEXT_MIN_INTERVAL_S = 0.016

#: Largest piece one frame carries. A first frame for a row already long when a
#: daemon connects, or a stalled provider releasing a burst, would otherwise be
#: an arbitrarily large line; the snapshot carries what a truncated frame omits.
MAX_FRAME_CHARS = 8192
#: What a truncated frame keeps: the newest text, which is what the reader is at.
TRUNCATED_KEEP_CHARS = 4096

#: Per-viewer pending text bound in the relay's mailbox (see ``StreamTextMailbox``).
MAILBOX_MAX_CHARS = 65536
#: Rows a mailbox tracks at once (a turn streams one row at a time; this is slack).
MAILBOX_MAX_ROWS = 4

#: How far back from the end of the transcript the streaming row is looked for.
#: The open assistant row is the newest assistant row, and only tool rows of the
#: same turn can follow it.
_SCAN_ROWS = 64


def utf16_len(text: str) -> int:
    """Length of ``text`` in UTF-16 code units (JavaScript's ``String.length``).

    Python counts code points; an astral character (most emoji) is one of
    those and two UTF-16 units, so offsets are converted at the wire instead of
    asking every client to.
    """
    return len(text) + sum(1 for char in text if ord(char) > 0xFFFF)


def streaming_row(projection: Any) -> tuple[str, str, bool] | None:
    """``(id, text, final)`` of the newest assistant row, or ``None``.

    Read straight off the projection rather than rebuilt: the cost is a short
    backwards scan, which is what lets the caller run at display rate without
    the worker-thread snapshot build. The fold mutates ``row.text`` from the
    session's thread; reading an attribute is atomic and a stale read is
    harmless (the next flush sees the later text).
    """
    transcript = getattr(projection, "transcript", None)
    if not transcript:
        return None
    try:
        size = len(transcript)
        for index in range(size - 1, max(size - 1 - _SCAN_ROWS, -1), -1):
            row = transcript[index]
            if getattr(row, "kind", "") == "assistant":
                return str(row.id), str(row.text or ""), bool(row.final)
    except (IndexError, AttributeError):  # the fold is mid-update; the next flush reads it
        return None
    return None


class StreamTextCursor:
    """What one daemon connection has been sent of the streaming row.

    The runtime keeps one per connection: connections come and go (a relay
    restart, a redial) and each must be started from its own baseline.
    """

    def __init__(self) -> None:
        self._row_id: str | None = None
        self._text = ""
        self._end = 0  # UTF-16 length of ``_text``

    def advance(self, row_id: str, text: str, final: bool) -> dict[str, Any] | None:
        """The frame that brings the peer from what it was sent to ``text``.

        ``None`` when nothing changed, and when a row that was never streamed to
        this connection is already final (an idle session whose last answer is
        long settled must not be re-sent on every unrelated repaint).
        """
        if row_id != self._row_id:
            if final:
                return None
            self._row_id, self._text, self._end = row_id, "", 0
        if text == self._text:
            return None
        if text.startswith(self._text):
            piece = text[len(self._text) :]
            offset = self._end
            self._end += utf16_len(piece)
            frame: dict[str, Any] = {"id": row_id, "offset": offset, "text": piece}
            if len(piece) > MAX_FRAME_CHARS:
                skipped = len(piece) - TRUNCATED_KEEP_CHARS
                frame["offset"] = offset + utf16_len(piece[:skipped])
                frame["text"] = piece[skipped:]
        else:
            # Rewritten, not extended: the peer must replace, not append.
            frame = {"id": row_id, "offset": 0, "text": text, "reset": True}
            self._end = utf16_len(text)
        self._text = text
        return frame


class StreamTextMailbox:
    """Pending ``stream_text`` pieces for ONE phone stream, coalesced.

    The daemon's SSE generator is the only consumer; producers are the dial
    loop's frames. Coalescing here (contiguous pieces of one row are one piece)
    means a phone that reads slowly costs bounded memory and, when it catches
    up, one frame rather than a replay. ``wake`` is set whenever something is
    pending so the generator can wait on it beside the snapshot queue.
    """

    def __init__(self) -> None:
        self._pending: dict[str, dict[str, Any]] = {}
        self.wake = asyncio.Event()

    def add(self, frame: dict[str, Any]) -> None:
        row_id = frame.get("id")
        text = frame.get("text")
        offset = frame.get("offset")
        if not isinstance(row_id, str) or not isinstance(text, str) or not isinstance(offset, int):
            return
        reset = frame.get("reset") is True
        held = self._pending.get(row_id)
        if held is None or reset:
            self._pending.pop(row_id, None)
            self._pending[row_id] = {"id": row_id, "offset": offset, "text": text}
            if reset:
                self._pending[row_id]["reset"] = True
        elif offset == held["offset"] + utf16_len(held["text"]):
            held["text"] += text
        elif held["offset"] <= offset < held["offset"] + utf16_len(held["text"]):
            # Overlap (a re-sent piece): keep the part that extends the held one.
            held_end = held["offset"] + utf16_len(held["text"])
            extra = _tail_after(text, offset, held_end)
            if extra:
                held["text"] += extra
        else:
            # A gap or an older piece: the newest piece is the useful one; the
            # snapshot fills what lies between.
            self._pending[row_id] = {"id": row_id, "offset": offset, "text": text}
        entry = self._pending[row_id]
        if len(entry["text"]) > MAILBOX_MAX_CHARS:
            keep = entry["text"][-TRUNCATED_KEEP_CHARS:]
            entry["offset"] += utf16_len(entry["text"][: len(entry["text"]) - len(keep)])
            entry["text"] = keep
            entry.pop("reset", None)
        while len(self._pending) > MAILBOX_MAX_ROWS:
            self._pending.pop(next(iter(self._pending)))
        self.wake.set()

    def drain(self) -> list[dict[str, Any]]:
        """Every pending piece, oldest row first, and clear the wake."""
        frames = list(self._pending.values())
        self._pending.clear()
        self.wake.clear()
        return frames


def _tail_after(text: str, offset: int, end: int) -> str:
    """The part of ``text`` (which starts at UTF-16 ``offset``) past ``end``."""
    skip = end - offset
    units = 0
    for index, char in enumerate(text):
        if units >= skip:
            return text[index:]
        units += 2 if ord(char) > 0xFFFF else 1
    return ""
