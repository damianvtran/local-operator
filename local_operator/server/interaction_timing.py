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
import os
import re
import time
from collections import deque
from collections.abc import Mapping
from typing import Any, Literal, get_args

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from local_operator import gc_policy
from local_operator.paths import log_dir
from local_operator.server.early_paint_hold import client_stream_id
from local_operator.tunnels.request_log import RequestLog

LOG_NAME = "desktop-interactions.log"
_BASE = "/v1/desktop/sessions"
_BASE_PREFIX = _BASE + "/"
# Only user-driven POST endpoints under ``/v1/desktop/sessions`` count as
# interactive for idle-GC gating and timing. Background lease renewals
# (``/watch`` every ~15s) and prefetch/bookkeeping POSTs (``/warm``,
# ``/checkpoints/warm``, ``/seen``, ``/notified``, ``/draft``, ``/preview``,
# ``/profile-action-status``) must pass straight through; gating on them kept
# ``gc_policy``'s quiet window perpetually reset below ``quiet_s=20s`` and
# forced 3-4s Gen-2 sweeps at the 600s defer cap.
_INTERACTIVE_POST_TAILS = frozenset(
    {
        "messages",
        "answers",
        "answers/batch",
        "commands",
        "settings-intents",
    }
)
_ROUTES = {
    ("POST", _BASE): "create",
    ("POST", _BASE + "/{session_id}/messages"): "send",
    ("POST", _BASE + "/{session_id}/answers"): "answer",
    ("GET", _BASE + "/{session_id}/events"): "switch",
}
_PICK = "local_operator.interaction_pick"
_PAINT = "local_operator.interaction_paint"
_FIELDS = "local_operator.interaction_fields"


def _is_interactive_post(path: str) -> bool:
    """Return True only for user-driven session POST routes, never background leases/warms."""
    if path == _BASE:
        return True
    if not path.startswith(_BASE_PREFIX):
        return False
    sid, sep, tail = path[len(_BASE_PREFIX) :].partition("/")
    return bool(sid) and sep == "/" and tail in _INTERACTIVE_POST_TAILS


def _is_session_events_path(path: str) -> bool:
    """Return True only for ``/v1/desktop/sessions/{session_id}/events``."""
    if not path.startswith(_BASE_PREFIX):
        return False
    sid, sep, tail = path[len(_BASE_PREFIX) :].partition("/")
    return bool(sid) and sep == "/" and tail == "events"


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


#: One bounded queue and writer for the whole process: the middleware's own
#: interaction rows and the renderer receipts posted to the routes share it.
#: A full queue or a slow disk drops diagnostics, never the request.
_pending: deque[dict[str, Any]] = deque(maxlen=128)
_writer: asyncio.Task[None] | None = None
_log: RequestLog | None = None

#: Renderer receipt bounds, the ONE authority shared with the route model so a
#: value the route accepts is never silently dropped by the logger: epoch-ms
#: stamps up to ~year 5138 and spans up to one hour.
MAX_RECEIPT_EPOCH_MS = 1e14
MAX_RECEIPT_SPAN_MS = 3_600_000

_STREAM_ID = re.compile(r"[0-9a-f]{32}")
_SESSION_ID = re.compile(r"(?:[0-9a-f]{12}|[0-9a-f]{32})")
_UUID_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_RECEIPT_EPOCH_FIELDS = (
    "click_ms",
    "ack_ms",
    "confirmed_ms",
    "routed_ms",
    "parsed_ms",
    "painted_ms",
    "sendable_ms",
    "settled_ms",
    "renderer_entry_ms",
    "main_fetch_start_ms",
    "main_headers_ms",
    "main_first_data_ms",
    "main_record_ms",
    "main_send_ms",
    "preload_receipt_ms",
)
_RECEIPT_SPAN_FIELDS = ("main_fold_ms", "main_observer_ms", "main_emit_ms", "preload_ready_ms")
_RECEIPT_DELIVERY = ("direct", "live", "replay")
#: Which surface produced a renderer receipt. A closed vocabulary and the ONE
#: authority: the route's ``OpenReceipt.surface`` is this exact Literal, so a
#: label the route accepts is never dropped here. Absent stays absent -- a row
#: recorded without the label (an older client, or a surface that does not send
#: one yet) carries no field rather than a guessed default, so a reader can tell
#: "not labelled" from "known surface".
ReceiptSurface = Literal["desktop", "relay-web", "native"]
_RECEIPT_SURFACES: tuple[str, ...] = get_args(ReceiptSurface)
#: Which interaction a renderer receipt describes. The ONE authority shared with
#: ``OpenReceipt.kind``: ``open`` is the conversation-open receipt every client
#: sends (an absent ``kind`` means this, and its row carries no ``kind`` so an
#: older client's row is byte-identical), while ``model`` / ``effort`` /
#: ``answer`` are the pick and answer receipts whose end stamp is the honestly
#: observed *confirmed* state, joined to the interaction row by ``join_id``.
ReceiptKind = Literal["open", "model", "effort", "answer"]
_RECEIPT_KINDS: tuple[str, ...] = get_args(ReceiptKind)
#: The bounded join id each non-open kind may carry: the settings-intent
#: ``request_id`` UUID the renderer generated for a model/effort pick, or the
#: answer intent's id (``uuid4().hex``) the answer route recorded. Both are ids
#: only -- never free text -- and each kind accepts its own shape alone.
_RECEIPT_JOIN_ID = {
    "model": _UUID_ID,
    "effort": _UUID_ID,
    "answer": _STREAM_ID,
}


def valid_receipt_join(kind: str, value: Any) -> bool:
    """Whether ``value`` is a well-formed join id for this non-open receipt kind."""
    pattern = _RECEIPT_JOIN_ID.get(kind)
    return pattern is not None and isinstance(value, str) and pattern.fullmatch(value) is not None


def _write(batch: list[dict[str, Any]]) -> None:
    global _log
    if _log is None:
        _log = RequestLog(log_dir() / LOG_NAME)
    for row in batch:
        _log.record(row)


async def _drain() -> None:
    global _writer
    try:
        while _pending:
            batch = list(_pending)
            _pending.clear()
            try:
                await asyncio.to_thread(_write, batch)
            except OSError:
                pass  # unavailable diagnostics must not affect the request
    finally:
        if _writer is asyncio.current_task():
            _writer = None
            if _pending:
                try:
                    _writer = asyncio.create_task(_drain(), context=contextvars.Context())
                except RuntimeError:
                    pass  # loop closing: the bounded queue keeps rows for flush


def _enqueue(row: dict[str, Any]) -> None:
    global _writer
    _pending.append(row)
    if _writer is None or _writer.done():
        try:
            _writer = asyncio.create_task(_drain(), context=contextvars.Context())
        except RuntimeError:
            pass  # no running loop: the bounded queue keeps the row for flush()


async def flush() -> None:
    """Drain queued rows and close the log (lifespan shutdown and tests)."""
    global _log
    while _writer is not None:
        await _writer
    if _log is not None:
        log = _log
        _log = None
        try:
            await asyncio.to_thread(log.close)
        except OSError:
            pass


def _record(op: str, status: int, start: float, fields: Mapping[str, Any] | None = None) -> None:
    row: dict[str, Any] = {
        "op": op,
        "ms": round((time.monotonic() - start) * 1000, 1),
        "status": status,
        "at": round(time.time(), 3),
    }
    if fields:
        row.update(fields)
    _enqueue(row)


def _bounded_number(value: Any, cap: float) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0 or number > cap:
        return None
    return round(number, 1)


def _host_contention() -> tuple[float | None, int | None]:
    """Sample host load and CPU count once, for the receipt's derived diagnostics.

    Both are DERIVED, never client-supplied: the 1-minute load average is the
    only signal that separates stolen CPU (every leg slower with an unrelated
    payload, processes stalling in the same second) from our own work when
    judging the end-to-end budget. ``os.getloadavg`` is a cheap syscall, but a
    platform without it (Windows) or any OS error must never fail the receipt,
    so each value is optional and omitted when unavailable or out of bounds.
    """
    try:
        load = float(os.getloadavg()[0])
    except (OSError, AttributeError):
        load = None
    if load is not None and (not math.isfinite(load) or load < 0):
        load = None
    try:
        cpus = os.cpu_count()
    except OSError:
        cpus = None
    if not isinstance(cpus, int) or cpus <= 0:
        cpus = None
    return (round(load, 2) if load is not None else None, cpus)


def record_receipt(fields: Mapping[str, Any]) -> bool:
    """Queue ONE renderer receipt row for the durable interaction log.

    ``fields`` is the route's validated receipt body (snake_case): the
    ``stream_id`` join key (open receipts) or the closed ``kind`` plus its
    bounded ``join_id`` (model/effort/answer receipts), the ``session_id`` and
    bounded numeric stamps. Only the known scalar keys survive here -- never
    text -- and the row rides the same off-loop, bounded writer as the server's
    own interaction rows, so a full queue or slow disk can drop a receipt but
    never stall the request that delivered it. ``delivery`` and ``surface`` are
    closed labels kept only when they name a known value; an absent label stays
    absent, so an unlabelled row is never mistaken for a measured surface.
    Returns False (and writes nothing) when an id is not valid for its kind.

    An absent ``kind`` is ``open`` and records exactly as it always did (row
    keyed by ``stream_id``, ``e2e_ms`` = click -> settled, ``paint_e2e_ms`` =
    click -> painted). A non-open row carries ``kind`` and the ``join_id`` the
    client observed (the settings-intent ``request_id`` or the answer intent
    id), and its ``e2e_ms`` is click -> *confirmed*: the renderer's
    ``confirmed_ms`` stamp -- the moment the applied state was actually
    observed -- minus the gesture's ``click_ms``. ``ack_ms`` (when the route's
    reply arrived) rides along as a bounded diagnostic stamp, never an end.
    ``host_load`` (1-minute load average) and ``ncpu`` are derived
    host-contention diagnostics sampled once here, likewise never from the
    body.
    """
    kind = fields.get("kind")
    if kind is None:
        kind = "open"
    if kind not in _RECEIPT_KINDS:
        return False
    session_id = fields.get("session_id")
    if not isinstance(session_id, str) or _SESSION_ID.fullmatch(session_id) is None:
        return False
    if kind == "open":
        stream_id = fields.get("stream_id")
        if not isinstance(stream_id, str) or _STREAM_ID.fullmatch(stream_id) is None:
            return False
        row: dict[str, Any] = {
            "op": "receipt",
            "at": round(time.time(), 3),
            "stream_id": stream_id,
            "session": session_id,
        }
    else:
        join_id = fields.get("join_id")
        if not valid_receipt_join(kind, join_id):
            return False
        row = {
            "op": "receipt",
            "at": round(time.time(), 3),
            "kind": kind,
            "join_id": join_id,
            "session": session_id,
        }
    for key in _RECEIPT_EPOCH_FIELDS:
        number = _bounded_number(fields.get(key), MAX_RECEIPT_EPOCH_MS)
        if number is not None:
            row[key] = number
    for key in _RECEIPT_SPAN_FIELDS:
        number = _bounded_number(fields.get(key), MAX_RECEIPT_SPAN_MS)
        if number is not None:
            row[key] = number
    chars = fields.get("chars")
    if isinstance(chars, int) and not isinstance(chars, bool) and 0 <= chars <= 100_000_000:
        row["chars"] = chars
    delivery = fields.get("delivery")
    if delivery in _RECEIPT_DELIVERY:
        row["delivery"] = delivery
    surface = fields.get("surface")
    if surface in _RECEIPT_SURFACES:
        row["surface"] = surface
    click = row.get("click_ms")
    if kind == "open":
        settled = row.get("settled_ms")
        if click is not None and settled is not None and settled >= click:
            row["e2e_ms"] = round(settled - click, 1)
        painted = row.get("painted_ms")
        if click is not None and painted is not None and painted >= click:
            row["paint_e2e_ms"] = round(painted - click, 1)
    else:
        confirmed = row.get("confirmed_ms")
        if click is not None and confirmed is not None and confirmed >= click:
            row["e2e_ms"] = round(confirmed - click, 1)
    host_load, ncpu = _host_contention()
    if host_load is not None:
        row["host_load"] = host_load
    if ncpu is not None:
        row["ncpu"] = ncpu
    _enqueue(row)
    return True


class InteractionTiming:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            try:
                await self.app(scope, receive, send)
            finally:
                await flush()
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        method = scope["method"]
        events = method == "GET" and _is_session_events_path(path)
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
        elif method == "POST" and _is_interactive_post(path):
            stream_id = None
        else:
            await self.app(scope, receive, send)
            return
        start = time.monotonic()
        done = False
        # The serve's idle-gated GC scheduler defers its full (Gen-2) sweep while
        # an interaction is in flight and for a quiet window after it finishes.
        gc_policy.note_interaction_started()

        def finish(status: int) -> None:
            nonlocal done
            if done:
                return
            done = True
            gc_policy.note_interaction_finished()
            route = getattr(scope.get("route"), "path", "")
            op = _ROUTES.get((scope["method"], route)) or scope.get(_PICK)
            fields = scope.pop(_FIELDS, None)
            if op and status not in (401, 403):
                if op == "switch" and stream_id is not None:
                    fields = {**(fields or {}), "stream_id": stream_id}
                _record(op, status, start, fields)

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
