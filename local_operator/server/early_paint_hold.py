"""Protect desktop opens and condensed backscroll before the middleware stack runs.

WHY THIS EXISTS (conversation-first-paint, residual tail R1, 2026-10-27). The
``/events`` route takes ``transcript_index.hold_paint`` as its first statement,
and #3026 made every OTHER conversation's background index scan pause while
such a hold is live. But the route runs only after the whole Starlette
``BaseHTTPMiddleware`` stack (``host_admission``, ``desktop_origin_cors``,
``managed_desktop_boundary``, ``static_response_policy``,
``desktop_supplement_response_policy``, CORS, reload admission). Each
``call_next`` hop is an await, and each await is one GIL re-acquire against
whatever CPU-bound threads are running. Measured on a real ``lop serve`` at load
33-70: the third open of a real -> legacy -> eligible switch spent 216-246 ms
in that stack while the two previous opens' deferred index scans held the GIL
in 5 ms slices, and ``events()`` itself was reached at ~+240 ms. Taking the
same hold here, before the stack, made those scans yield for that span too:
eligible 211 -> 108 ms median (spike ``early``, n=6, frames byte-identical).

THE HANDOFF. This layer's hold is not a second, longer hold. The route takes its
own hold (refcount 2) and immediately hands this one off (refcount 1) via
:func:`hand_off`, so from the route onward the accounting is exactly what it was
before: one hold, released at the snapshot frame. Releasing at response end
instead would make THIS session's own deferred cold scan wait for the whole SSE
stream (up to ``_PAINT_HOLD_CEILING_S``). The release here is idempotent, so the
``finally`` below is a no-op after a handoff and the real release on every path
that never reaches the route: a client gone mid-stack, an exception in a layer,
a 404 that refuses before ``hold_paint``... every exit of this coroutine.

BACKSCROLL. The first ``before_id`` page races the index scan just released
by the snapshot. On a cold 6.66 MB journal this page took a median 234 ms
through ``serve`` vs 14 ms for its streaming reader without competing scans.
That reader never waits for the index, so let the same background work yield
until the finite HTTP response exits. No SSE handoff, no new pause budget, and
no priority over another interactive open.

SETTINGS PICKS. The first model switch after a server start waited a median
~0.4 s for its 202, against ~10 ms for the next: opening the conversation had just
released its index scan, and the pick's few worker-thread hops then competed with
that scan for the GIL. So the POST holds too, until its response exits, and the
applier (``SettingsApplier._run``) holds for the attempt. Both use
``transcript_index.hold_pick``, which pauses scans but never defers one's start.

WHO MAY TAKE IT. Only a request that already passes ``require_desktop`` -- the
very dependency the desktop sessions router enforces (posture, Origin rule,
constant-time bearer compare) -- so an unauthenticated local process cannot
stall another conversation's indexing by flooding opens. An authenticated open
of an unknown id holds for one request lifetime (the route's 404), which is
also all a known id's open can hold: a key nobody opens is never yielded to
past #3026's staleness cap either way.

HELD DOES NOT MEAN ADMITTED. As the outermost layer this runs BEFORE
``host_admission`` and reload admission, so a request carrying a valid bearer
but a bad ``Host`` (or arriving while reload admission would refuse it) still
takes the hold for that one request's lifetime, and is refused afterwards by
the layer that owns that rule. Only a bearer holder can do it, the request's
own lifetime and the per-batch pause budget bound it, and it is released on
that request's exit like any other (#3033 review m1).

KEYING. The hold must use the same key the route will (``pool.root``, built by
``routes.desktop_sessions.host`` from ``app.state.config_manager.config_dir``),
or the handoff would leave this one under a key nobody releases until the
``finally``. A reduced app with neither attribute takes no early hold.

Pure ASGI on purpose: a ``BaseHTTPMiddleware`` here would itself be one more
``call_next`` hop before the hold exists.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from local_operator.server.desktop import require_desktop
from local_operator.session import open_trace, transcript_index

#: The scope key carrying this request's early release to the route.
SCOPE_KEY = "local_operator.early_paint_hold"
TRACE_SCOPE_KEY = "local_operator.desktop_events_ingress_trace"

#: Only desktop transcript paints. Any id shape: an id the route rejects is
#: held for one request only.
#: The captured id is used only as a key into the hold tables, never as a path
#: component; the route resolves it (``pool.session``, whose lookup answers an
#: unknown id with 404) only after this layer has run.
_PAINT_PATH = re.compile(r"^/v1/desktop/sessions/([^/]{1,128})/(events|history)$")
#: A model, effort, speed or folder pick (``routes.desktop_settings_intents``).
_PICK_PATH = re.compile(r"^/v1/desktop/sessions/([^/]{1,128})/(settings-intents)$")
_OPEN_TRACE_HEADER = b"x-lop-open-trace"
_CLIENT_STREAM = re.compile(rb"[0-9a-f]{32}")


def _client_stream_id(scope: Scope) -> str | None:
    """Accept only the desktop's 16 random bytes rendered as lowercase hex.

    Read the raw ASGI pairs to reject duplicates (even identical ones) without
    picking a winner. Never log rejected bytes; this value is a trace join key,
    not part of admission or the wire contract.
    """
    value: bytes | None = None
    for name, raw in scope.get("headers", ()):
        if name.lower() == _OPEN_TRACE_HEADER:
            if value is not None:
                return None
            value = raw
    return value.decode("ascii") if value is not None and _CLIENT_STREAM.fullmatch(value) else None


def client_stream_id(scope: Scope) -> str | None:
    """The validated client stream id for the interaction row's join key.

    On a first-paint open the desktop main process sends ``X-LOP-Open-Trace``
    with its 32-hex ``streamId`` (the same id its ``[snapshot-receipt]`` line
    carries). The ingress trace uses it only when tracing is on; the
    interaction-timing row records it always-on, through the same single-header
    validation, so the durable switch row and the renderer receipt line join by
    one key without a renderer change.
    """
    return _client_stream_id(scope)


def _needs_paint_hold(route: str, query: bytes) -> bool:
    parts = query.split(b"&")
    if route == "history":
        # Don't promote background tail reconciliation or legacy raw reads.
        return b"condensed=1" in parts and any(
            part.startswith(b"before_id=") and part != b"before_id=" for part in parts
        )
    # Only a paint open (``open_frame=1`` / ``condensed=1``) takes the route's
    # own hold; a bare lease/watch subscription is not a paint.
    return b"open_frame=1" in parts or b"condensed=1" in parts


def _root(app: Any) -> Any:
    state = getattr(app, "state", None)
    pool = getattr(state, "desktop_sessions", None)
    if pool is not None:
        return pool.root
    manager = getattr(state, "config_manager", None)
    return getattr(manager, "config_dir", None) if manager is not None else None


def hand_off(scope: Scope | None) -> None:
    """Release this request's early hold. The route calls it right AFTER taking
    its own, so the refcount goes 1 -> 2 -> 1 and never touches zero (which
    would wake this session's deferred scan between the two holds)."""
    if scope is None:  # a reduced caller built without an ASGI scope
        return
    release: Callable[[], None] | None = scope.pop(SCOPE_KEY, None)
    if release is not None:
        release()


class EarlyPaintHoldMiddleware:
    """Let background scans yield to authenticated desktop paints and settings picks."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        method = scope.get("method") if scope["type"] == "http" else None
        if method not in ("GET", "POST"):
            await self.app(scope, receive, send)
            return
        # Dispatch into the outer user ASGI middleware, not socket arrival or
        # HTTP parsing. Sample before matching/auth, but retain nothing on the
        # request until the same auth check that guards the hold succeeds.
        entry = (time.monotonic(), time.time() * 1000) if open_trace.enabled() else None
        pick = method == "POST"
        match = (_PICK_PATH if pick else _PAINT_PATH).match(scope.get("path", ""))
        if match is None or not (
            pick or _needs_paint_hold(match.group(2), scope.get("query_string") or b"")
        ):
            await self.app(scope, receive, send)
            return
        root = _root(scope.get("app"))
        if root is None:
            await self.app(scope, receive, send)
            return
        try:
            await require_desktop(Request(scope))
        except HTTPException:
            # Refused here and again (with the real response) by the route's
            # own dependency; this layer only declines to hold.
            await self.app(scope, receive, send)
            return
        hold = transcript_index.hold_pick if pick else transcript_index.hold_paint
        release = hold(root, match.group(1))
        scope[SCOPE_KEY] = release
        try:
            if entry is None or match.group(2) != "events":
                await self.app(scope, receive, send)
                return

            trace = open_trace.DesktopEventsIngressTrace(
                *entry, client_stream=_client_stream_id(scope)
            )
            scope[TRACE_SCOPE_KEY] = trace

            async def traced_send(message: Message) -> None:
                if trace.started and message["type"] == "http.response.start":
                    trace.mark("desktop.events.response_start", status=message["status"])
                await send(message)

            await self.app(scope, receive, traced_send)
        finally:
            if entry is not None:
                scope.pop(TRACE_SCOPE_KEY, None)
            scope.pop(SCOPE_KEY, None)
            release()
