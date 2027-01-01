"""Bounded graceful shutdown and immediate SSE stream drain for ``lop serve``.

Why this module exists
----------------------
In Python 3.12.1+, ``asyncio.Server.wait_closed()`` waits until EVERY active
client connection drops (unlike Python 3.11) and does NOT check
``uvicorn.Server.force_exit``. At the same time, ``uvicorn.Server.shutdown()``
runs::

    async with asyncio.timeout(self.config.timeout_graceful_shutdown):
        await self._wait_tasks_to_complete()   # waits on connections + wait_closed()
    await self.lifespan.shutdown()

That ordering creates two failure modes whenever ``SIGTERM`` arrives while SSE
streams (``/v1/desktop/events``, ``/v1/desktop/sessions/{id}/events``,
``/v1/desktop/sessions/cloud:{id}/events``, ``/v1/sse/*``) are open:

1. With ``timeout_graceful_shutdown=None`` (uvicorn's default), open SSE
   streams stay parked waiting for events, ``lifespan.shutdown()`` never runs,
   and ``await server.wait_closed()`` deadlocks permanently — immune even to a
   second ``SIGTERM`` or ``SIGINT``.
2. ``ListenerOwner`` holds a ``dup()`` of the bound master listening socket
   that is normally closed only after handoff or during ``lifespan.shutdown()``.
   While uvicorn has stopped accepting connections on its own acceptors, that
   dup FD keeps ``127.0.0.1:<port>`` in kernel ``LISTEN`` with no acceptor,
   hanging subsequent TCP connects in ``SYN_SENT`` until client timeout.

Both are eliminated by:
* Setting a bounded ``timeout_graceful_shutdown`` on all uvicorn servers.
* Running :func:`begin_server_shutdown` at the start of
  ``uvicorn.Server.shutdown()`` BEFORE ``super().shutdown()`` — synchronously
  releasing ``ListenerOwner.close_master()`` and waking every active SSE stream
  so connections finish cleanly during uvicorn's initial 100 ms shutdown turn
  (long before the 3 s safety timeout), strictly without disturbing detached
  session runtime daemon processes.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

logger = logging.getLogger("local_operator.server.shutdown")

#: Hard upper bound (seconds) passed to ``uvicorn.Config(timeout_graceful_shutdown=...)``
#: for ``lop serve``. Active SSE streams are drained synchronously at shutdown
#: start and normally finish in < 200 ms; this bound guarantees Python 3.12's
#: ``asyncio.Server.wait_closed()`` can never deadlock even if an unrelated HTTP
#: handler or peer socket stalls.
SERVE_GRACEFUL_SHUTDOWN_TIMEOUT_S = 3

#: ``app.state`` attribute holding the process's ``asyncio.Event`` set as soon
#: as ``uvicorn.Server.shutdown()`` begins (before ``lifespan.shutdown()``).
SERVER_SHUTTING_DOWN_ATTR = "server_shutting_down"

#: Mirrors ``local_operator.server.reload.UPDATE_STREAMS_ATTR`` without
#: importing the heavier reload module on shutdown's hot path.
_UPDATE_STREAMS_ATTR = "serve_idle_update_streams"

_SERVER_SUBCLASS_CACHE: dict[type[Any], type[Any]] = {}


def shutdown_event_for(app: Any) -> asyncio.Event:
    """Return (creating lazily if absent) the app's server-shutdown ``asyncio.Event``."""
    state = getattr(app, "state", None)
    if state is None:
        return asyncio.Event()
    existing = getattr(state, SERVER_SHUTTING_DOWN_ATTR, None)
    if isinstance(existing, asyncio.Event):
        return existing
    event = asyncio.Event()
    setattr(state, SERVER_SHUTTING_DOWN_ATTR, event)
    return event


def reset_shutdown_event(app: Any) -> asyncio.Event:
    """Install a fresh, unset ``server_shutting_down`` event at lifespan startup.

    ``local_operator.server.app:app`` is a module-level singleton reused across
    multiple lifespans in tests, so every boot resets the event cleanly.
    """
    event = asyncio.Event()
    state = getattr(app, "state", None)
    if state is not None:
        setattr(state, SERVER_SHUTTING_DOWN_ATTR, event)
    return event


def drain_active_streams(app: Any) -> None:
    """Wake every active SSE stream synchronously so HTTP connections close cleanly.

    Idempotent and strictly best-effort: never raises, never awaits (so
    ``uvicorn.Server.shutdown()`` immediately closes acceptors and marks active
    HTTP connections non-keep-alive on the same loop turn), and NEVER kills,
    stops, or disturbs detached session runtime daemon processes.
    """
    state = getattr(app, "state", None)
    if state is None:
        return

    # 1. Signal the shared shutdown event (wakes cloud SSE streams and any
    #    other streaming route watching ``app.state.server_shutting_down``).
    try:
        shutdown_event_for(app).set()
    except Exception:  # noqa: BLE001 — shutdown must never fail
        logger.debug("server_shutting_down.set failed", exc_info=True)

    # 2. Cancel any tracked desktop idle-update replayable feed cancel scopes.
    streams = getattr(state, _UPDATE_STREAMS_ATTR, None)
    if streams is not None:
        for scope in tuple(streams):
            try:
                scope.cancel()
            except Exception:  # noqa: BLE001
                pass

    # 3. Wake /v1/desktop/events subscribers via the dedicated close sentinel
    #    (exits cleanly without emitting a bogus overflow "gap" frame).
    desktop_feed = getattr(state, "desktop_feed", None)
    if desktop_feed is not None:
        begin_feed = getattr(desktop_feed, "begin_shutdown", None)
        if callable(begin_feed):
            try:
                begin_feed()
            except Exception:  # noqa: BLE001
                logger.debug("desktop_feed.begin_shutdown failed", exc_info=True)

    # 4. Disconnect active /v1/desktop/sessions/{id}/events SSE subscribers
    #    strictly without harming any detached session runtime daemon processes.
    desktop_sessions = getattr(state, "desktop_sessions", None)
    if desktop_sessions is not None:
        close_streams = getattr(desktop_sessions, "close_streams", None)
        if callable(close_streams):
            try:
                close_streams()
            except Exception:  # noqa: BLE001
                logger.debug("desktop_sessions.close_streams failed", exc_info=True)

    # 5. Wake /v1/sse/messages/{id} and /v1/sse/jobs/{id} subscribers.
    event_broker = getattr(state, "event_broker", None)
    if event_broker is not None:
        close_broker = getattr(event_broker, "close", None)
        if callable(close_broker):
            try:
                close_broker()
            except Exception:  # noqa: BLE001
                logger.debug("event_broker.close failed", exc_info=True)


def begin_server_shutdown(app: Any) -> None:
    """Release the dup master listening socket and wake active SSE streams.

    Called synchronously at the very start of ``uvicorn.Server.shutdown()``,
    BEFORE ``super().shutdown()`` closes acceptors and waits for connections.

    Safe with ``SCM_RIGHTS`` zero-downtime handoff: during a handoff, the
    incumbent has already transferred the descriptor to the successor and closed
    its own master dup before retiring, so ``close_master()`` is an idempotent
    no-op and can never affect the successor's separate FD. On a normal
    ``SIGTERM`` (including on a former handoff successor), closing the dup here
    guarantees zero FDs keep ``127.0.0.1:<port>`` in kernel ``LISTEN``.
    """
    state = getattr(app, "state", None)
    if state is None:
        return

    owner = getattr(state, "listener_owner", None)
    if owner is not None:
        close_master = getattr(owner, "close_master", None)
        if callable(close_master):
            try:
                close_master()
            except Exception:  # noqa: BLE001 — shutdown must never fail
                logger.debug("listener_owner.close_master failed at shutdown", exc_info=True)

    drain_active_streams(app)


def _graceful_server_class(base: type[Any]) -> type[Any]:
    cls = _SERVER_SUBCLASS_CACHE.get(base)
    if cls is not None:
        return cls

    class GracefulShutdownServer(base):  # type: ignore[misc,valid-type]
        """``uvicorn.Server`` that releases the master dup and drains SSE first.

        Inherits ``run`` untouched from ``uvicorn.Server`` so unit tests that
        monkeypatch ``uvicorn.Server.run`` keep intercepting ``serve_command``.
        """

        def __init__(self, config: Any, *, lop_app: Any) -> None:
            super().__init__(config)
            self._lop_app = lop_app

        async def shutdown(self, sockets: Any = None) -> None:
            begin_server_shutdown(self._lop_app)
            await super().shutdown(sockets=sockets)

    _SERVER_SUBCLASS_CACHE[base] = GracefulShutdownServer
    return GracefulShutdownServer


def build_graceful_uvicorn_server(config: Any, *, app: Any) -> Any:
    """Construct a ``uvicorn.Server`` subclass wired to :func:`begin_server_shutdown`."""
    import uvicorn

    base = uvicorn.Server
    if not isinstance(base, type):
        # Preserve compatibility if a test patches ``uvicorn.Server`` with a callable mock.
        return base(config)
    return _graceful_server_class(base)(config, lop_app=app)
