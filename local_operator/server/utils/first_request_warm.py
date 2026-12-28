"""Warm the HTTP dispatch state the first post-boot request would otherwise build.

WHY THIS EXISTS. A fresh ``lop serve`` answers its first desktop-shape open with
a one-off route stage (ASGI entry -> ``events()``) of 104-108 ms at host load
30-37, against 0.8-8 ms for every later request (``LOP_OPEN_TRACE`` rows
``desktop.events.route``; import-timing + stack probe on the same serve).
The whole cost decomposed into exactly two cold firsts, both on the event loop:

* ``fastapi`` builds an included router's dispatch cache lazily. The first
  request that walks past ``desktop_sessions.router`` makes
  ``fastapi.routing._IncludedRouter.effective_candidates`` construct an
  ``_EffectiveRouteContext`` for every one of that router's 61 routes
  (``_populate_api_route_state`` -> ``get_dependant`` -> ``analyze_param`` ->
  one pydantic ``TypeAdapter`` per parameter), plus every included router the
  matcher visits before it (routers 0..10, ~99 routes): ~78 ms measured.
* the first sync FastAPI dependency (every desktop router's ``require_desktop``)
  runs through ``run_in_threadpool`` -> ``anyio.to_thread.run_sync`` ->
  ``anyio._core._eventloop.get_async_backend()``, whose lazy
  ``anyio._backends._asyncio`` import (plus its socket/stream closure) cost
  31-45 ms on the loop.

Both are pure ahead-of-time work with no request input. Warming them on the
boot coordinator's background lane (never on the loop, never from a request)
leaves the first request with cache hits only.

GENERAL, NOT ROUTE-SPECIFIC. The route walk covers whatever routers the app
has, in the order the matcher visits them, and duck-types fastapi's lazy cache
method; a router object without it is skipped, so the warm is a no-op on a
FastAPI that builds eagerly. The anyio warm asks for the same backend name the
loop sniffs (``asyncio``, which uvloop also reports).
"""

from __future__ import annotations

import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)

#: The anyio async-library name the server event loop resolves to: asyncio and
#: uvloop both report ``"asyncio"`` to sniffio.
_ASYNC_LIBRARY = "asyncio"


def warm_threadpool_backend() -> None:
    """Make anyio's asyncio worker-thread backend resident off the event loop.

    Populates anyio's backend cache with the same module the first
    ``anyio.to_thread.run_sync`` call (a FastAPI sync dependency's
    ``run_in_threadpool``) would otherwise import on the loop.
    """
    from anyio._core._eventloop import get_async_backend

    get_async_backend(_ASYNC_LIBRARY)


def _app_routes(app: Any) -> tuple[Any, ...]:
    router = getattr(app, "router", None)
    routes = getattr(router, "routes", None)
    return tuple(routes or ())


def warm_route_contexts(app: Any, *, cancelled: threading.Event | None = None) -> int:
    """Build fastapi's lazily built per-router dispatch cache for ``app``'s routers.

    For each included router (anything exposing ``effective_candidates()``) this
    calls the same builder the matcher calls on its first visit, so every route's
    ``_EffectiveRouteContext`` — its dependant and parameter ``TypeAdapter``s —
    is constructed here instead of inside the first request. Nested included
    routers found in the built candidates are built too.

    Cooperative: ``cancelled`` is checked between routers so daemon shutdown is
    not held up by the walk. A router whose build raises is left unbuilt — the
    request path then builds it exactly as it did before.

    Returns the number of router caches built.
    """
    built = 0
    seen: set[int] = set()
    pending: list[Any] = list(_app_routes(app))
    while pending:
        if cancelled is not None and cancelled.is_set():
            break
        node = pending.pop(0)
        if id(node) in seen:
            continue
        seen.add(id(node))
        build_candidates = getattr(node, "effective_candidates", None)
        if not callable(build_candidates):
            continue
        try:
            candidates: Any = build_candidates()
        except Exception:  # noqa: BLE001 — a warm-up must never be the failure
            logger.debug("route-context warm skipped one router", exc_info=True)
            continue
        built += 1
        # Same lazy cache family for the unmatched-path (404) lookup; empty on
        # this app today, so the call is a list read.
        build_low_priority = getattr(node, "effective_low_priority_routes", None)
        if callable(build_low_priority):
            try:
                build_low_priority()
            except Exception:  # noqa: BLE001 — a warm-up must never be the failure
                logger.debug("route-context warm skipped low-priority routes", exc_info=True)
        for candidate in candidates or ():
            if callable(getattr(candidate, "effective_candidates", None)):
                pending.append(candidate)
    return built


def warm_first_request_dispatch(app: Any, *, cancelled: threading.Event | None = None) -> None:
    """Warm both first-request dispatch costs; called on a boot thread.

    Each half is isolated: a failure in one never skips the other and never
    raises, because a request that finds the warm incomplete simply builds the
    same state itself.
    """
    try:
        warm_threadpool_backend()
    except Exception:  # noqa: BLE001 — a warm-up must never be the failure
        logger.debug("threadpool backend warm unavailable at startup", exc_info=True)
    if cancelled is not None and cancelled.is_set():
        return
    try:
        warm_route_contexts(app, cancelled=cancelled)
    except Exception:  # noqa: BLE001 — a warm-up must never be the failure
        logger.debug("route-context warm unavailable at startup", exc_info=True)
