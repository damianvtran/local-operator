"""Warm the HTTP dispatch state the first post-boot request would otherwise build.

WHY THIS EXISTS. A fresh ``lop serve`` answers its first desktop-shape open with
a one-off route stage (ASGI entry -> ``events()``) of 104-108 ms at host load
30-37, against 0.8-8 ms for every later request (``LOP_OPEN_TRACE`` rows
``desktop.events.route``; import-timing + stack probe on the same serve).
The whole cost decomposed into exactly two cold firsts, both on the event loop:

* ``fastapi`` builds an included router's dispatch cache lazily. On fastapi
  0.143 (measured) the first request that walks past
  ``desktop_sessions.router`` makes
  ``fastapi.routing._IncludedRouter.effective_candidates`` construct an
  ``_EffectiveRouteContext`` for every one of that router's 61 routes
  (``_populate_api_route_state`` -> ``get_dependant`` -> ``analyze_param`` ->
  one pydantic ``TypeAdapter`` per parameter), plus every included router the
  matcher visits before it (routers 0..10, ~99 routes): ~78 ms measured.
  fastapi 0.169 (what an unpinned ``pip``/``uv`` install resolves, and what the
  installed ``lop`` tool runs) keeps the cheap candidate list in
  ``effective_candidates()`` but defers each context to the first path match;
  ``effective_route_contexts()`` is the generator that builds those contexts,
  so the warm drains that (see ``warm_route_contexts``).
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
methods (``effective_route_contexts()``, else ``effective_candidates()``); a
router object without either is skipped, so the warm is a no-op on a FastAPI
that builds eagerly. The anyio warm asks for the same backend name the loop
sniffs (``asyncio``, which uvloop also reports).
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from local_operator.server.utils.lazy_routes import hydrate_lazy_routers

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

    fastapi builds a route's ``_EffectiveRouteContext`` — its dependant and
    parameter ``TypeAdapter``s — lazily, and which builder call performs that
    work moved between releases: through 0.143 ``effective_candidates()`` itself
    returns the built contexts; from 0.169 it returns cheap ``_RouteCandidate``
    objects and defers each context to the first path match, while
    ``effective_route_contexts()`` yields the built contexts on demand (both
    generations expose it). Draining ``effective_route_contexts()``, and falling
    back to ``effective_candidates()`` when that generator is absent, therefore
    builds every route's context here instead of inside the first request on
    either generation. Nested included routers found in the walk are built too.

    Cooperative: ``cancelled`` is checked between routers so daemon shutdown is
    not held up by the walk. A router whose build raises is left unbuilt — the
    request path then builds it exactly as it did before.

    Resolves the lazily included route modules first
    (``utils.lazy_routes.hydrate_lazy_routers``), so the routing table is
    complete before the per-route context work starts.

    Returns the number of router caches built.
    """
    # Resolve the lazily included route modules FIRST (``utils.lazy_routes``):
    # the context build below reads every router's route table, and a table
    # read hydrates — interleaved with the pydantic context work router by
    # router. Draining hydration here means the routing table is complete after
    # just the import cost, and the boot hydration thread the lifespan started
    # shares this pass (it holds the lock of the module it is importing).
    hydrate_lazy_routers(_app_routes(app), cancelled)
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
        # 0.169+: force the per-candidate context build; 0.143: same cache as
        # effective_candidates(), plus the nested routers it recurses into.
        build_contexts = getattr(node, "effective_route_contexts", None)
        build_candidates = getattr(node, "effective_candidates", None)
        builder: Any = build_contexts if callable(build_contexts) else build_candidates
        if not callable(builder):
            continue
        try:
            built_state: Any = builder()
            # effective_route_contexts() is a generator: draining it performs the
            # per-route context build on fastapi 0.169+.
            candidates: Any = list(built_state) if builder is build_contexts else built_state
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


#: Entry points of the import graph a FIRST cold desktop open pulls in lazily.
#: Measured on a fresh ``lop serve`` (`sys.modules` delta of one open-frame
#: snapshot, v0.135.4, 51 MB session): 277 modules, ~0.5 s CPU, and the first
#: snapshot after a daemon (re)start paid it as ~1 s of extra time-to-headers
#: even for a 268 KB conversation (receipt ``mainHeadersEpochMs -
#: mainFetchStartEpochMs`` 1040 ms cold vs 25 ms warm). The modules below are
#: the public entry points of that graph — the rest is transitive — and are
#: the same ones the cold attach (``AttachedSession.cold``, model selection,
#: the deferred-history proof) and the open-frame page reader import inside
#: their hot functions, on whichever thread happens to reach them first.
_COLD_OPEN_IMPORTS: tuple[str, ...] = (
    "local_operator.session.attached",
    "local_operator.session.frontend_state",
    "local_operator.session.condensed_reader",
    "local_operator.session.model_selection",
    "local_operator.session.replay_cache",
    "local_operator.session.cold_metadata",
    "local_operator.session.index_read_model",
    "local_operator.session.transcript_index",
    "local_operator.session.goal",
    "local_operator.session.mcp_status",
    "local_operator.session.roster_sidecar",
    "local_operator.session.tail_anchor",
    "local_operator.settings_io",
    "local_operator.secrets.access",
    # ``access.retrieve_secret`` imports these two inside the call (the broker
    # client and the session-lineage probe) whenever a provider key is read,
    # which the cold build's catalogue credential lookup does — the subprocess
    # guard in ``test_first_request_warm`` keeps this list honest.
    "local_operator.secrets.client",
    "local_operator.secrets.session",
    "local_operator.providers.auth_store",
    "local_operator.providers.failover",
    "local_operator.providers.shared_catalogue",
    "local_operator.providers.registry",
    "local_operator.model.discovery",
    # ``discovery.available_models`` imports these inside the call (the shared
    # deadline and its HTTP transport); a cold build whose provider listing is
    # not cached reaches them on the first resolution.
    "local_operator.model.deadline",
    "local_operator.model.deadline_http",
    "local_operator.model.effort",
    "local_operator.model.prices",
    "local_operator.model.costs",
    "local_operator.model.configure",
    "local_operator.skills",
    "local_operator.teams",
    "local_operator.stt",
    "local_operator.wakes.store",
    "local_operator.monitors.store",
)


def cold_open_import_roots() -> tuple[str, ...]:
    """The module roots of the cold-open import graph, in warm order."""
    return _COLD_OPEN_IMPORTS


def warm_cold_open_import(name: str, *, cancelled: threading.Event | None = None) -> int:
    """Import ONE cold-open module root on a boot thread; returns 1 when it landed.

    The per-module step of :func:`warm_cold_open_imports`, exposed so the async
    boot coordinator can run the graph one module root per executor chunk with
    a first-paint-hold wait in between: the graph used to run as one ~0.5 s CPU
    call whose imports never yielded, so a desktop open landing mid-warm queued
    behind every remaining module import (0.136.25 live receipt, 21:49:20 serve
    move). Same best-effort contract as the whole-graph pass: an import failure
    is logged and skipped (the open path imports it itself exactly as before),
    and an already-resident module is a plain no-op.
    """
    import importlib

    if cancelled is not None and cancelled.is_set():
        return 0
    try:
        importlib.import_module(name)
        return 1
    except Exception:  # noqa: BLE001 — a warm-up must never be the failure
        logger.debug("cold-open import warm skipped %s", name, exc_info=True)
        return 0


def warm_cold_open_imports(*, cancelled: threading.Event | None = None) -> int:
    """Import the cold-open import graph on a boot thread; returns how many landed.

    Idempotent and best-effort: every module is a plain import with no startup
    side effects, a failure is skipped (the open path imports it itself exactly
    as before), and ``cancelled`` is honoured between modules so shutdown is
    never held up. Call it BEFORE a first open arrives, on a background worker
    — never on the event loop, where the import lock and bytecode compilation
    would delay the very frame they exist to make cheap.
    """
    loaded = 0
    for name in _COLD_OPEN_IMPORTS:
        if cancelled is not None and cancelled.is_set():
            break
        loaded += warm_cold_open_import(name, cancelled=cancelled)
    return loaded


def warm_cold_open_model_catalogue(
    config_dir: Path,
    *,
    cancelled: threading.Event | None = None,
    allow_network: bool = True,
) -> int:
    """Price the configured model once on a boot thread; returns 1 when it landed.

    WHY (0.136.25 live receipt, 21:49:20 serve move: ``cold_ms`` 474.8 on the
    first open after a daemon start). ``AttachedSession.cold`` ->
    ``synthesise_cold_state`` resolves the model through ``configure``'s
    catalogue chain, whose FIRST call in a fresh process pays two one-off costs
    that have nothing to do with the request: the lazy imports behind it (~83
    modules) and the first parse of the models.dev cache document (two
    ``json.loads`` of the projected catalogue plus the row scan, ~50 ms).
    Measured 223 ms first cold build vs 5-10 ms warm; with the import roots in
    ``_COLD_OPEN_IMPORTS`` resident and this one row priced ahead of time it
    is ~19 ms.

    Both are pure ahead-of-time work on the CONFIGURED pair — the open reads
    the same row a moment later — so the boot coordinator pays them on its
    background lane, behind the same paint hold and per-chunk granularity as
    the cold-open imports. The cold path is unchanged: it still reads the
    catalogue and now finds the parse warm.

    The pair comes from ``cold_model.configured_model_pair``, the same
    authority the cold open resolves through, so the warmed row cannot
    disagree with the one the frame resolves. Idempotent and best-effort:
    ``cancelled`` is honoured before each step (an already-resident catalogue
    is a plain cache hit) and any failure is logged and skipped — the open
    resolves its row itself exactly as before.

    When ``allow_network=False`` (used by the ready-successor pre-READY warm
    gate), operates strictly read-only from disk: inspects the models.dev
    cache via :func:`~local_operator.model.catalogue.peek_listing` (zero HTTP,
    zero disk writes, zero background revalidation threads) and returns ``1``
    only when the disk cache is present, usable, fresh (``age_s < SOFT_TTL_S``),
    and prices the configured model (or the provider does not use models.dev).
    Otherwise returns ``0`` so post-cutover warmup handles any SWR/network
    refresh after ``ACK``.
    """
    if cancelled is not None and cancelled.is_set():
        return 0
    from local_operator.model import catalogue, prices
    from local_operator.session.cold_model import configured_model_pair

    try:
        provider, model_id = configured_model_pair(config_dir)
    except Exception:  # noqa: BLE001 — a warm-up must never be the failure
        logger.debug("cold-open model catalogue warm could not read the pair", exc_info=True)
        return 0
    if cancelled is not None and cancelled.is_set():
        return 0
    try:
        if allow_network:
            prices.price_catalogue_row(provider, model_id)
        else:
            if provider in prices._PRICE_CATALOGUE_KEYS:
                listing = catalogue.peek_listing(prices.PRICE_CATALOGUE_KEY, copy_payload=False)
                if listing.payload is None or not (listing.age_s < catalogue.SOFT_TTL_S):
                    return 0
                providers = prices._usable(listing.payload)
                if providers is None:
                    return 0
                primary = prices._lookup(providers, provider, model_id)
                if not prices._priced(primary):
                    return 0
                prices.price_row(provider, model_id, models_dev=providers, openrouter=None)
    except Exception:  # noqa: BLE001 — a warm-up must never be the failure
        logger.debug(
            "cold-open model catalogue warm skipped %s/%s", provider, model_id, exc_info=True
        )
        return 0
    if cancelled is not None and cancelled.is_set():
        return 1 if allow_network else 0
    # For account-scoped providers, also populate the non-secret credential-scope
    # cache on this boot thread (strictly local, zero HTTP) when credential state
    # already exists on disk — avoiding the cold broker/store lookup on the first
    # post-restart open without creating new files in an empty config directory.
    normalized_provider = provider.strip().lower()
    if normalized_provider in ("openai", "meta-muse") and (
        (config_dir / "auth.db").exists() or (config_dir / "secrets" / "store.db").exists()
    ):
        try:
            from local_operator.model.configure import warm_credential_scope

            warm_credential_scope(normalized_provider, base=config_dir)
        except Exception:  # noqa: BLE001 — a warm-up must never be the failure
            logger.debug(
                "cold-open credential scope warm skipped %s", normalized_provider, exc_info=True
            )
    return 1
