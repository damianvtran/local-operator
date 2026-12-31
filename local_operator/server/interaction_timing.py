"""Local, bounded desktop interaction timings. Never inspect bodies or headers.

Time through server acknowledgement (not model work), and through the first
usable SSE frame (not headers or stream lifetime). A host under load may drop
diagnostics but must never wait behind its log writes. The only ID a row can
carry is the slow open's own session id, beside its stage breakdown.
"""

from __future__ import annotations

import asyncio
import contextvars
import math
import time
from collections import deque
from collections.abc import Mapping
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from local_operator.paths import log_dir
from local_operator.server.early_paint_hold import client_stream_id
from local_operator.tunnels.request_log import RequestLog

LOG_NAME = "desktop-interactions.log"
_BASE = "/v1/desktop/sessions"
_ROUTES = {
    ("POST", _BASE): "create",
    ("POST", _BASE + "/{session_id}/messages"): "send",
    ("POST", _BASE + "/{session_id}/answers"): "answer",
    ("GET", _BASE + "/{session_id}/events"): "switch",
}
_PICK = "local_operator.interaction_pick"
_PAINT = "local_operator.interaction_paint"
_FIELDS = "local_operator.interaction_fields"


def note_pick(request: Any, kind: str) -> None:
    # Only a classified pick, never the raw command, model, effort or arguments.
    scope = getattr(request, "scope", None)
    if scope is not None and kind in ("model", "effort"):
        scope[_PICK] = kind


def annotate(scope: Scope | None, fields: Mapping[str, Any]) -> None:
    """Attach bounded scalar fields to this interaction's durable row.

    The slow-open stage breakdown (``[open-slow]``) rides here so a diagnosis
    survives when a logging sink loses its reader, without changing the row of
    any interaction that does not call this. Only finite numbers (rounded to
    0.1) and short strings are kept: the row is one bounded JSON line written
    with ``allow_nan=False``, so diagnostics must never break or bloat it.
    """
    if scope is None:
        return
    clean: dict[str, Any] = {}
    for key, value in fields.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            clean[key] = value
        elif isinstance(value, float):
            if math.isfinite(value):
                clean[key] = round(value, 1)
        elif isinstance(value, str) and len(value) <= 128:
            clean[key] = value
    if clean:
        scope.setdefault(_FIELDS, {}).update(clean)


def painted(scope: Scope | None) -> None:
    if scope is not None and (finish := scope.pop(_PAINT, None)) is not None:
        finish(200)


class InteractionTiming:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self._pending: deque[dict[str, Any]] = deque(maxlen=128)
        self._writer: asyncio.Task[None] | None = None
        self._log: RequestLog | None = None

    def _write(self, batch: list[dict[str, Any]]) -> None:
        if self._log is None:
            self._log = RequestLog(log_dir() / LOG_NAME)
        for row in batch:
            self._log.record(row)

    async def _drain(self) -> None:
        while self._pending:
            batch = list(self._pending)
            self._pending.clear()
            try:
                await asyncio.to_thread(self._write, batch)
            except OSError:
                pass  # unavailable diagnostics must not affect the request

    def _record(
        self, op: str, status: int, start: float, fields: Mapping[str, Any] | None = None
    ) -> None:
        row: dict[str, Any] = {
            "op": op,
            "ms": round((time.monotonic() - start) * 1000, 1),
            "status": status,
            "at": round(time.time(), 3),
        }
        if fields:
            row.update(fields)
        self._pending.append(row)
        if self._writer is None or self._writer.done():
            self._writer = asyncio.create_task(self._drain(), context=contextvars.Context())

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            try:
                await self.app(scope, receive, send)
            finally:
                if self._writer is not None:
                    await self._writer
                if self._log is not None:
                    await asyncio.to_thread(self._log.close)
                    self._log = None
            return
        if scope["type"] != "http" or not scope["path"].startswith(_BASE):
            await self.app(scope, receive, send)
            return
        events = scope["method"] == "GET" and scope["path"].endswith("/events")
        if events:
            # Ignore background reconnects that did not request a first paint.
            if not {b"open_frame=1", b"condensed=1"}.intersection(
                scope["query_string"].split(b"&")
            ):
                await self.app(scope, receive, send)
                return
            # The renderer receipt's streamId, already sent as the first-paint
            # header: the join key between this durable row and the
            # [snapshot-receipt] line (absent when the client sent none/invalid).
            stream_id = client_stream_id(scope)
        elif scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        else:
            stream_id = None
        start = time.monotonic()
        done = False

        def finish(status: int) -> None:
            nonlocal done
            if done:
                return
            done = True
            route = getattr(scope.get("route"), "path", "")
            op = _ROUTES.get((scope["method"], route)) or scope.get(_PICK)
            fields = scope.pop(_FIELDS, None)
            if op and status not in (401, 403):
                if op == "switch" and stream_id is not None:
                    fields = {**(fields or {}), "stream_id": stream_id}
                self._record(op, status, start, fields)

        if events:
            scope[_PAINT] = finish

        async def timed_send(message: Message) -> None:
            await send(message)
            if message["type"] == "http.response.start" and (
                not events or message["status"] >= 400
            ):
                finish(message["status"])

        try:
            await self.app(scope, receive, timed_send)
        except Exception:
            finish(500)
            raise
        finally:
            scope.pop(_PAINT, None)
            finish(499)  # cancelled, e.g. navigation before first paint
