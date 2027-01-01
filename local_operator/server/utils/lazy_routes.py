"""Route modules ``server.app`` includes without importing them.

WHY THIS EXISTS. ``import local_operator.server.app`` used to execute all 63
``server.routes.*`` modules up front: 1.41-1.50 s CPU of the ~1.9 s import
(measured, loaded host), 75-80 % of the whole module graph, while the app
object itself — ``FastAPI()``, the ~64 ``include_router`` calls and the
middleware — is ~3 ms. ``routes.desktop_sessions`` alone carries ~0.4-0.55 s
because nearly every desktop router imports its helpers. That import sat on the
successor's serve-move boot before the first request could be answered.

``include_lazy_router`` includes an :class:`~fastapi.APIRouter` subclass whose
route table is EMPTY until something resolves it, and hydrates then by
importing the module and adopting its routes in the module's own order. What
fastapi records at include time (the include context: prefix, tags,
dependencies, lifespan) is exactly what ``app.include_router(<module>.router)``
would have recorded, so the routing table, the OpenAPI schema and
``legacy_gate_routes()`` are byte-identical once resolved.

WHERE THE IMPORTS GO. :func:`hydrate_lazy_routers` imports every lazy route
module on a boot thread: the app lifespan starts it at the top of its setup (so
the graph imports while the rest of the pre-yield boot work runs) and
``utils.first_request_warm.warm_route_contexts`` drains it first when the boot
warm runs on the background lane. The lifespan's own route-module calls go
through :meth:`LazyRouteModule.resolved_off_loop`, so those never import on the
event-loop thread either.

WHAT A REQUEST CAN STILL PAY. Routing is synchronous: a request that arrives
BEFORE a router's module has been hydrated resolves it — and every lazy router
the matcher walks before the matching one — synchronously on the calling thread
(the event loop), and a 404/405 walks (and hydrates) every router. That is the
same import cost the eager import paid at boot, paid later; the boot hydration
exists to keep it off the steady-state path. The legacy managed-mode gate does
NOT walk while the table is incomplete: it fails closed (see
``server.app._legacy_desktop_gated``).

WHAT IT DOES NOT DO. A route module whose router carries ``on_startup`` /
``on_shutdown`` handlers, a custom ``lifespan`` or any other attribute fastapi
read off the INCLUDED router while ``include_router`` ran (``max_body_size`` /
``form_limits`` on fastapi 0.169+) cannot be adopted after include time, so
:meth:`LazyRouter.hydrate` refuses loudly rather than dropping them; no route
module does today and a test pins that. ``app.include_router`` also reads the
included router's ``routes`` during the (empty-prefix) validation — the router
is only armed AFTER ``include_router`` returns, so that read sees the empty
table and no module is imported by the include itself.
"""

from __future__ import annotations

import importlib
import logging
import threading
from collections.abc import Iterable, Iterator
from types import ModuleType
from typing import Any

from fastapi import APIRouter, FastAPI

from local_operator.server.utils.lazy_import import import_off_loop

logger = logging.getLogger(__name__)

#: The package the lazy names are resolved against.
_ROUTES_PACKAGE = "local_operator.server.routes"

#: The lifespan a router gets when it declares none. It is the ONLY lifespan a
#: lazily included router can still be carrying when it hydrates: anything else
#: had to be merged into the app by ``include_router`` at include time.
_DEFAULT_LIFESPAN: type = type(APIRouter().lifespan_context)

#: Per-router settings fastapi reads off the INCLUDED router when it builds an
#: effective route context. The loaded router's values replace the proxy's
#: defaults so a module that configures them is honoured.
_ADOPTED_SETTINGS = (
    "default_response_class",
    "generate_unique_id_function",
    "strict_content_type",
)

#: Attributes fastapi reads off the INCLUDED router while ``include_router``
#: runs (``max_body_size`` / ``form_limits`` arrive in fastapi 0.169), so the
#: include context captured the PROXY's value. A module router that changes one
#: cannot be adopted afterwards — :meth:`LazyRouter.hydrate` compares against
#: the snapshot taken at construction and refuses.
_INCLUDE_TIME_ATTRIBUTES = ("max_body_size", "form_limits")


def route_module_name(name: str) -> str:
    """Fully-qualified module name for a route module given short or dotted."""
    if "." in name:
        return name
    return f"{_ROUTES_PACKAGE}.{name}"


class LazyRouter(APIRouter):
    """An ``APIRouter`` that adopts a route module's routes on first resolution.

    Include it through :func:`include_lazy_router` — never plain
    ``app.include_router``, which would leave it un-armed and empty. It IS the
    ``original_router`` fastapi stores on the ``_IncludedRouter`` for the
    include, which is what lets the inherited ``APIRouter.matches`` /
    ``APIRouter.handle`` resolve routes to this same object once the table is
    adopted.
    """

    def __init__(self, module_name: str, attribute: str = "router") -> None:
        self._lazy_module_name = route_module_name(module_name)
        self._lazy_attribute = attribute
        self._lazy_armed = False
        self._lazy_loaded = False
        # The thread currently inside the module import for this router, if
        # any. Re-entrant only for THAT thread: the lock is held across the
        # import, and a module body that (directly or through a hook) reads this
        # router's table again on the same thread must not self-deadlock — its
        # re-entry returns and the outer ``hydrate`` finishes the adoption.
        # Every other thread blocks on the lock and then sees ``_lazy_loaded``.
        self._lazy_loading_thread: int | None = None
        self._lazy_lock = threading.RLock()
        super().__init__()
        # What fastapi read off THIS object during include_router, and so what
        # the app's include context holds. Version-dependent: only the ones this
        # fastapi's APIRouter has.
        self._include_time_snapshot: dict[str, Any] = {
            name: getattr(self, name) for name in _INCLUDE_TIME_ATTRIBUTES if hasattr(self, name)
        }

    # ``routes`` / ``_low_priority_routes`` are the two route-table attributes
    # fastapi reads off the included router; both hydrate once armed. Before
    # arming (during ``include_router``) they are plain empty lists.
    @property
    def routes(self) -> list[Any]:
        if self._lazy_armed:
            self.hydrate()
        return self._routes_store

    @routes.setter
    def routes(self, value: list[Any]) -> None:
        self._routes_store = value

    @property
    def _low_priority_routes(  # pyright: ignore[reportIncompatibleVariableOverride]
        self,
    ) -> list[Any]:
        if self._lazy_armed:
            self.hydrate()
        return self._low_priority_routes_store

    @_low_priority_routes.setter
    def _low_priority_routes(  # pyright: ignore[reportIncompatibleVariableOverride]
        self, value: list[Any]
    ) -> None:
        self._low_priority_routes_store = value

    @property
    def lazy_module_name(self) -> str:
        """The module this router imports on resolution."""
        return self._lazy_module_name

    @property
    def lazy_attribute(self) -> str:
        """The module attribute naming the router (``router``, ``live_router``)."""
        return self._lazy_attribute

    @property
    def hydrated(self) -> bool:
        """Whether the source module has been imported and its routes adopted."""
        return self._lazy_loaded

    def arm(self) -> None:
        """Resolve on first route-table read; called once ``include_router`` returns."""
        self._lazy_armed = True

    def hydrate(self) -> None:
        """Import the route module and adopt its routes, once, under a lock."""
        if self._lazy_loaded:
            return
        thread = threading.get_ident()
        if self._lazy_loading_thread == thread:
            # Same-thread re-entry while this router's import is running: the
            # outer call adopts the routes when the import returns.
            return
        with self._lazy_lock:
            if self._lazy_loaded:
                return
            if self._lazy_loading_thread == thread:
                return
            self._lazy_loading_thread = thread
            try:
                module = importlib.import_module(self._lazy_module_name)
                router = getattr(module, self._lazy_attribute)
                self._refuse_unadoptable(router)
                for setting in _ADOPTED_SETTINGS:
                    setattr(self, setting, getattr(router, setting))
                self._routes_store.extend(router.routes)
                self._low_priority_routes_store.extend(getattr(router, "_low_priority_routes", ()))
                # fastapi caches one effective-context list per included router
                # keyed by this version: bump it so the adopted routes rebuild.
                self._mark_routes_changed()
                self._lazy_loaded = True
            finally:
                self._lazy_loading_thread = None
        logger.debug("lazy route module %s resolved", self._lazy_module_name)

    def _refuse_unadoptable(self, router: APIRouter) -> None:
        """Raise when ``router`` carries include-time state the proxy could not.

        ``app.include_router`` already ran against the proxy: it merged the
        proxy's lifespan and startup/shutdown handlers and captured whatever else
        it reads off an included router (see ``_INCLUDE_TIME_ATTRIBUTES``).
        Adopting a router that differs would silently drop that configuration
        and diverge from the eager include this replaces, so refuse loudly.
        """
        unadoptable: list[str] = []
        if not isinstance(router.lifespan_context, _DEFAULT_LIFESPAN):
            unadoptable.append("a custom lifespan")
        if router.on_startup:
            unadoptable.append("on_startup")
        if router.on_shutdown:
            unadoptable.append("on_shutdown")
        for name, captured in self._include_time_snapshot.items():
            if getattr(router, name, captured) != captured:
                unadoptable.append(name)
        if unadoptable:
            raise RuntimeError(
                f"{self._lazy_module_name}.{self._lazy_attribute} sets "
                f"{', '.join(unadoptable)}, which fastapi reads off an included router "
                "when include_router runs — a lazily included router cannot adopt that "
                "afterwards; configure it on the app instead."
            )

    def _get_routes_version(self, seen: set[int] | None = None) -> int:
        # The hook fastapi's included-router cache calls before it reads the
        # route table: resolve there so matching, url_path_for and the boot
        # warm all hydrate on first touch.
        if self._lazy_armed:
            self.hydrate()
        return super()._get_routes_version(seen)


def include_lazy_router(
    app: FastAPI,
    module_name: str,
    attribute: str = "router",
) -> LazyRouter:
    """``app.include_router`` a route module's router without importing the module.

    The include context recorded in the app's routing table is the one a plain
    ``app.include_router(<module>.<attribute>)`` records; only the route table
    it applies to arrives on first resolution. Returns the router for tests and
    callers that want to resolve it eagerly.
    """
    router = LazyRouter(module_name, attribute)
    app.include_router(router)
    router.arm()
    return router


class LazyRouteModule:
    """Stand-in for a route module ``server.app`` references outside its include.

    The lifespan arms ``desktop_sessions``' boot handoff prewarm, resumes the
    intent appliers and drains the tunnel/approval services through the module
    attribute. The handle keeps those call sites (and tests that monkeypatch
    ``server.app.<module>``) unchanged while ``import local_operator.server.app``
    stays free of the module. Async call sites resolve the module OFF the event
    loop with :meth:`resolved_off_loop`; a plain attribute access still imports
    on first touch (fine from a worker thread, and what ``monkeypatch`` reads).
    """

    __slots__ = ("_lazy_module_name",)

    def __init__(self, module_name: str) -> None:
        object.__setattr__(self, "_lazy_module_name", route_module_name(module_name))

    @property
    def __name__(self) -> str:
        return object.__getattribute__(self, "_lazy_module_name")

    def resolve(self) -> ModuleType:
        """Import and return the real module (on the calling thread)."""
        return importlib.import_module(object.__getattribute__(self, "_lazy_module_name"))

    async def resolved_off_loop(self, target: Any = None) -> ModuleType:
        """The module, imported on a worker thread when cold — never on the loop.

        A resident module (the boot hydration already imported it) returns at
        once with no thread hop; a cold one rides the worker lane and waits out
        an import another thread is in the middle of.
        """
        return await import_off_loop(self.__name__, target)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.resolve(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self.resolve(), name, value)

    def __delattr__(self, name: str) -> None:
        delattr(self.resolve(), name)

    def __repr__(self) -> str:
        return f"<lazy route module {object.__getattribute__(self, '_lazy_module_name')}>"


def lazy_route_module(module_name: str) -> LazyRouteModule:
    """Return a :class:`LazyRouteModule` for ``module_name`` (short or dotted)."""
    return LazyRouteModule(module_name)


def iter_lazy_routers(routes: Iterable[Any]) -> Iterator[LazyRouter]:
    """Every :class:`LazyRouter` in a routing table, WITHOUT resolving any.

    Reads only the ``original_router`` link fastapi stores on each included
    entry and descends into plain nested route lists; it never touches a lazy
    router's route table, so iterating it cannot import a module. That is what
    lets the managed-mode gate ask whether the table is complete on the request
    path (``server.app._legacy_desktop_gated``) without a walk that would
    import on the event loop.
    """
    for route in routes:
        original = getattr(route, "original_router", None)
        if isinstance(original, LazyRouter):
            yield original
            continue
        nested = getattr(route, "routes", None)
        if nested:
            yield from iter_lazy_routers(nested)


def hydrate_lazy_router(router: LazyRouter, cancelled: threading.Event | None = None) -> int:
    """Hydrate ONE lazy router on a boot thread; returns 1 when this call resolved it.

    The per-router step of :func:`hydrate_lazy_routers`, exposed so the async
    boot coordinator can hydrate the table one router per executor chunk with a
    first-paint-hold wait in between: the whole graph ran as one ~1.3-1.5 s
    call, so a desktop open landing mid-warm queued behind every remaining
    route-module import (0.136.25 live receipt, 21:49:20 serve move). Same
    best-effort contract as the whole-table pass: an already-hydrated router is
    skipped (0), a module whose import raises is left unresolved (0 — its first
    request raises exactly as a broken module always did, and the managed gate
    keeps failing closed for it).
    """
    if cancelled is not None and cancelled.is_set():
        return 0
    if router.hydrated:
        return 0
    try:
        router.hydrate()
    except Exception:  # noqa: BLE001 — a warm-up must never be the failure
        logger.debug(
            "lazy route module %s could not be resolved",
            router.lazy_module_name,
            exc_info=True,
        )
        return 0
    return 1


def hydrate_lazy_routers(routes: Iterable[Any], cancelled: threading.Event | None = None) -> int:
    """Import every lazily included route module; returns how many resolved.

    Runs on a boot thread — the lifespan starts it at the top of setup and
    ``utils.first_request_warm.warm_route_contexts`` drains it first on the
    background lane. Idempotent and best-effort: a router already hydrated is
    skipped, a module whose import raises is left unresolved (its first request
    raises exactly as a broken module always did, and the managed gate keeps
    failing closed for it), ``cancelled`` stops between routers. Never raises.
    """
    hydrated = 0
    try:
        for router in list(iter_lazy_routers(routes)):
            if cancelled is not None and cancelled.is_set():
                break
            hydrated += hydrate_lazy_router(router, cancelled)
    except Exception:  # noqa: BLE001 — a warm-up must never be the failure
        logger.debug("lazy route hydration aborted", exc_info=True)
    if hydrated:
        logger.debug("hydrated %d lazy route modules", hydrated)
    return hydrated
