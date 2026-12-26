"""Local, bounded desktop interaction timings. Never inspect bodies, headers or IDs.

Time through server acknowledgement (not model work), and through the first
usable SSE frame (not headers or stream lifetime). A host under load may drop
diagnostics but must never wait behind its log writes.
"""

from __future__ import annotations

import asyncio
import contextvars
import time
from collections import deque
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from local_operator.paths import log_dir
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


def note_pick(request: Any, kind: str) -> None:
    # Only a classified pick, never the raw command, model, effort or arguments.
    scope = getattr(request, "scope", None)
    if scope is not None and kind in ("model", "effort"):
        scope[_PICK] = kind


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

    def _record(self, op: str, status: int, start: float) -> None:
        self._pending.append(
            {
                "op": op,
                "ms": round((time.monotonic() - start) * 1000, 1),
                "status": status,
                "at": round(time.time(), 3),
            }
        )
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
        elif scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        start = time.monotonic()
        done = False

        def finish(status: int) -> None:
            nonlocal done
            if done:
                return
            done = True
            route = getattr(scope.get("route"), "path", "")
            op = _ROUTES.get((scope["method"], route)) or scope.get(_PICK)
            if op and status not in (401, 403):
                self._record(op, status, start)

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
