"""Route modules ``server.app`` includes without importing them.

WHY THIS EXISTS. ``import local_operator.server.app`` used to execute all 63
``server.routes.*`` modules up front: 1.41-1.50 s CPU of the ~1.9 s import
(measured, loaded host), 75-80 % of the whole module graph, while the app
object itself — ``FastAPI()``, the ~64 ``include_router`` calls and the
middleware — is ~3 ms. ``routes.desktop_sessions`` alone carries ~0.55 s
because nearly every desktop router imports its helpers, so one eager import
pays that chain once before the first request can be answered.

``include_lazy_router`` includes an :class:`~fastapi.APIRouter` subclass whose
route table is EMPTY until something resolves it, and hydrates then by
importing the module and adopting its routes in the module's own order. What
fastapi records at include time (the include context: prefix, tags,
dependencies, lifespan) is exactly what ``app.include_router(<module>.router)``
would have recorded, so the routing table, the OpenAPI schema and
``legacy_gate_routes()`` are byte-identical once resolved.

WHEN IT RESOLVES. Every read of the route table hydrates: a request walking
the matching table, fastapi's lazy route-context cache,
``url_path_for``, the OpenAPI walk, and the legacy gate's owner walk
(``server.app._iter_routes``). The announced daemon's boot warm
(``utils.first_request_warm``) walks every included router on its background
lane, so in the steady state the imports happen there — off the event loop,
before the first request. A request that beats the warm resolves the one
module it needs, synchronously, exactly as a cold request did before.

WHAT IT DOES NOT DO. A route module that carries its own ``on_startup`` /
``on_shutdown`` handlers or a custom ``lifespan`` cannot be adopted after
include time (fastapi merges those when ``include_router`` runs), so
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
from types import ModuleType
from typing import Any

from fastapi import APIRouter, FastAPI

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
        self._lazy_lock = threading.Lock()
        super().__init__()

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
        with self._lazy_lock:
            if self._lazy_loaded:
                return
            module = importlib.import_module(self._lazy_module_name)
            router = getattr(module, self._lazy_attribute)
            if (
                not isinstance(router.lifespan_context, _DEFAULT_LIFESPAN)
                or router.on_startup
                or router.on_shutdown
            ):
                # include_router merged the proxy's default lifespan/empty
                # handlers at include time; adopting these now would silently
                # drop them. Fail loudly instead of diverging from the eager
                # include this replaces.
                raise RuntimeError(
                    f"{self._lazy_module_name}.{self._lazy_attribute} declares startup/"
                    "shutdown handlers or a custom lifespan, which a lazily included "
                    "router cannot adopt after include_router; register them on the "
                    "app instead of the route module."
                )
            for setting in _ADOPTED_SETTINGS:
                setattr(self, setting, getattr(router, setting))
            self._routes_store.extend(router.routes)
            self._low_priority_routes_store.extend(
                getattr(router, "_low_priority_routes", ())
            )
            # fastapi caches one effective-context list per included router keyed
            # by this version: bump it so the adopted routes are rebuilt.
            self._mark_routes_changed()
            self._lazy_loaded = True
        logger.debug("lazy route module %s resolved", self._lazy_module_name)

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
    attribute. This keeps those call sites (and tests that monkeypatch
    ``server.app.<module>``) unchanged while ``import local_operator.server.app``
    stays free of the module: the first attribute access imports it.
    """

    __slots__ = ("_lazy_module_name",)

    def __init__(self, module_name: str) -> None:
        object.__setattr__(self, "_lazy_module_name", route_module_name(module_name))

    @property
    def __name__(self) -> str:
        return object.__getattribute__(self, "_lazy_module_name")

    def resolve(self) -> ModuleType:
        """Import and return the real module."""
        return importlib.import_module(object.__getattribute__(self, "_lazy_module_name"))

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
