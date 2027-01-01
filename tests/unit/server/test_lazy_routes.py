"""The route modules ``server.app`` includes without importing them.

WHY THESE EXIST. ``import local_operator.server.app`` used to execute all 63
``server.routes.*`` modules (1.41-1.50 s CPU of the ~1.9 s import, 75-80 % of
the module graph). ``utils.lazy_routes`` replaces that with an ``APIRouter``
that adopts its module's routes on first resolution. These tests pin what the
change must NOT alter — the routing table (paths, methods, order, who answers),
the legacy managed-mode gate, 404/405 behaviour, the startup hooks — and that
the gate still covers a route whose module nobody has imported yet: it fails
CLOSED while any lazy router is unresolved (and imports nothing to decide), and
is the exact router-derived view once hydration completes.
"""

from __future__ import annotations

import asyncio
import importlib
import os
import re
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import APIRouter, FastAPI

from local_operator.server.app import _iter_routes, _legacy_desktop_gated
from local_operator.server.app import app as server_app
from local_operator.server.utils.lazy_routes import (
    LazyRouteModule,
    LazyRouter,
    hydrate_lazy_routers,
    include_lazy_router,
    iter_lazy_routers,
    lazy_route_module,
)

REPO = Path(__file__).resolve().parent.parent.parent.parent


# --------------------------------------------------------------------------- #
# Synthetic route modules: the primitive itself, without the 525-route app.
# --------------------------------------------------------------------------- #


def _write_route_module(tmp_path: Path, name: str, body: str) -> str:
    """Write a route module into a fresh package in ``tmp_path``; return its name."""
    package = f"lazy_route_probe_{abs(hash(str(tmp_path))) % 100_000}"
    package_dir = tmp_path / package
    package_dir.mkdir(exist_ok=True)
    (package_dir / "__init__.py").write_text("")
    module_name = f"{package}.{name}"
    (package_dir / f"{name}.py").write_text(textwrap.dedent(body))
    return module_name


@pytest.fixture
def probe_modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import synthetic route modules from ``tmp_path``; drop them afterwards."""
    monkeypatch.syspath_prepend(str(tmp_path))
    created: list[str] = []

    def make(name: str, body: str) -> str:
        module_name = _write_route_module(tmp_path, name, body)
        created.append(module_name)
        return module_name

    yield make
    for module_name in created:
        sys.modules.pop(module_name, None)
        sys.modules.pop(module_name.split(".")[0], None)


def _scope(method: str, path: str) -> dict[str, Any]:
    """The ASGI HTTP scope fastapi's included-router match reads."""
    return {
        "type": "http",
        "method": method,
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "scheme": "http",
        "query_string": b"",
        "headers": [],
        "server": ("127.0.0.1", 1111),
        "client": ("127.0.0.1", 50000),
        "http_version": "1.1",
        "path_params": {},
    }


_PROBE_ROUTER = """
    from fastapi import APIRouter

    router = APIRouter(tags=["Probe"])

    @router.get("/v1/probe/{item_id}")
    def get_item(item_id: str) -> dict:
        return {"item_id": item_id, "who": "%(who)s"}

    @router.post("/v1/probe")
    def create_item() -> dict:
        return {"created": "%(who)s"}
"""


@pytest.mark.asyncio
async def test_a_lazy_router_serves_requests_and_imports_only_on_first_resolution(
    probe_modules: Any,
) -> None:
    """Included, not imported; the first request resolves it and it answers."""
    module_name = probe_modules("probe", _PROBE_ROUTER % {"who": "probe"})
    app = FastAPI()
    lazy = include_lazy_router(app, module_name)

    assert isinstance(lazy, LazyRouter)
    assert not lazy.hydrated, "include_lazy_router imported the module at include time"
    assert module_name not in sys.modules

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://probe.test") as client:
        response = await client.get("/v1/probe/abc")
        assert response.status_code == 200
        assert response.json() == {"item_id": "abc", "who": "probe"}
        assert lazy.hydrated, "the first request did not hydrate the router"
        assert module_name in sys.modules

        assert (await client.post("/v1/probe")).json() == {"created": "probe"}
        assert (await client.delete("/v1/probe/abc")).status_code == 405
        assert (await client.get("/v1/not-a-route")).status_code == 404


@pytest.mark.asyncio
async def test_a_path_answered_by_an_earlier_router_never_imports_later_ones(
    probe_modules: Any,
) -> None:
    """Order is declaration order: an earlier match answers, and stays lazy."""
    first = probe_modules("first", _PROBE_ROUTER % {"who": "first"})
    second = probe_modules("second", _PROBE_ROUTER % {"who": "second"})
    app = FastAPI()
    first_lazy = include_lazy_router(app, first)
    second_lazy = include_lazy_router(app, second)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://probe.test") as client:
        response = await client.get("/v1/probe/abc")
    assert response.status_code == 200
    assert response.json()["who"] == "first"
    assert first_lazy.hydrated and not second_lazy.hydrated
    assert second not in sys.modules


def test_a_lazy_router_refuses_startup_hooks_it_could_not_adopt(probe_modules: Any) -> None:
    """``include_router`` merged the proxy's empty hooks: refuse loudly, never drop them."""
    module_name = probe_modules(
        "hooks",
        """
        from fastapi import APIRouter

        router = APIRouter(on_startup=[lambda: None])

        @router.get("/v1/hooks-probe")
        def probe() -> dict:
            return {}
        """,
    )
    app = FastAPI()
    lazy = include_lazy_router(app, module_name)
    with pytest.raises(RuntimeError, match="startup"):
        lazy.hydrate()


def test_hydration_adopts_the_source_routers_routes_and_settings(probe_modules: Any) -> None:
    """Routes (identity, order, methods) and the per-router settings fastapi reads."""
    module_name = probe_modules("adopt", _PROBE_ROUTER % {"who": "adopt"})
    app = FastAPI()
    lazy = include_lazy_router(app, module_name)
    lazy.hydrate()
    source = sys.modules[module_name].router
    assert list(lazy.routes) == list(source.routes)
    assert [route.endpoint for route in lazy.routes] == [route.endpoint for route in source.routes]
    assert lazy.default_response_class == source.default_response_class
    assert lazy.generate_unique_id_function == source.generate_unique_id_function
    assert lazy.strict_content_type == source.strict_content_type


def test_hydration_adopts_a_non_default_router_setting_and_router_metadata(
    probe_modules: Any,
) -> None:
    """Router-level settings, prefix, tags and dependencies survive the lazy include."""
    from starlette.routing import Match

    module_name = probe_modules(
        "router_meta",
        """
        from fastapi import APIRouter, Depends

        def gate() -> None:
            return None

        router = APIRouter(
            prefix="/v1/meta-probe",
            tags=["MetaProbe"],
            dependencies=[Depends(gate)],
            strict_content_type=False,
        )

        @router.get("/thing")
        def thing() -> dict:
            return {"ok": True}
        """,
    )
    app = FastAPI()
    lazy = include_lazy_router(app, module_name)
    entry = next(route for route in app.routes if getattr(route, "original_router", None) is lazy)
    lazy.hydrate()

    source = sys.modules[module_name].router
    assert source.strict_content_type is False
    assert lazy.strict_content_type is False
    [route] = list(lazy.routes)
    # fastapi bakes a module router's own prefix, tags and dependencies into its
    # routes when they are declared — they survive adoption unchanged.
    assert route.path == "/v1/meta-probe/thing"
    assert route.tags == ["MetaProbe"]
    assert [dependency.dependency for dependency in route.dependencies] == [
        dependency.dependency for dependency in source.routes[0].dependencies
    ]
    assert route.dependencies and route.dependencies[0].dependency.__name__ == "gate"
    # ...and the app's include entry resolves that path with the adopted table.
    match, _child = entry.matches(_scope("GET", "/v1/meta-probe/thing"))
    assert match is Match.FULL
    assert "/v1/meta-probe/thing" in app.openapi()["paths"]


def test_lazy_route_module_resolves_on_attribute_access(probe_modules: Any) -> None:
    """The stand-in ``server.app`` uses outside include sites: get/set/del forward."""
    module_name = probe_modules(
        "handle",
        """
        VALUE = "first"

        def arm() -> str:
            return "armed"
        """,
    )
    handle = lazy_route_module(module_name)
    assert isinstance(handle, LazyRouteModule)
    assert module_name not in sys.modules, "constructing the handle imported the module"
    assert handle.VALUE == "first"
    assert module_name in sys.modules
    handle.VALUE = "second"
    assert sys.modules[module_name].VALUE == "second"
    monkeypatch_del = getattr(handle, "arm")
    assert monkeypatch_del() == "armed"
    # A setattr from a test's monkeypatch lands on the real module.
    handle.arm = lambda: "patched"  # type: ignore[method-assign]
    assert sys.modules[module_name].arm() == "patched"
    assert "lazy route module" in repr(handle)


def test_iter_lazy_routers_lists_the_entries_without_hydrating(probe_modules: Any) -> None:
    """The completeness probe reads links, never a route table: it imports nothing."""
    first = probe_modules("iter_one", _PROBE_ROUTER % {"who": "one"})
    second = probe_modules("iter_two", _PROBE_ROUTER % {"who": "two"})
    app = FastAPI()
    lazy_one = include_lazy_router(app, first)
    lazy_two = include_lazy_router(app, second)

    found = list(iter_lazy_routers(app.routes))
    assert found == [lazy_one, lazy_two]
    assert not lazy_one.hydrated and not lazy_two.hydrated
    assert first not in sys.modules and second not in sys.modules


def test_hydrate_lazy_routers_resolves_every_module_and_skips_a_broken_one(
    probe_modules: Any,
) -> None:
    """Best-effort hydration: every readable module resolves, a broken one is left cold."""
    good = probe_modules("hydrate_good", _PROBE_ROUTER % {"who": "good"})
    app = FastAPI()
    lazy = include_lazy_router(app, good)
    broken = include_lazy_router(app, "lazy_route_probe_does_not_exist_xyz")

    assert hydrate_lazy_routers(app.routes) == 1
    assert lazy.hydrated and good in sys.modules
    assert not broken.hydrated, "a module that cannot import must stay unresolved"
    # Idempotent: nothing is left to resolve, and the broken router never raises.
    assert hydrate_lazy_routers(app.routes) == 0


def test_hydrate_lazy_routers_honours_cancellation(probe_modules: Any) -> None:
    """A cancelled warm resolves nothing and leaves the router cold."""
    module_name = probe_modules("hydrate_cancel", _PROBE_ROUTER % {"who": "cancel"})
    app = FastAPI()
    lazy = include_lazy_router(app, module_name)
    cancelled = threading.Event()
    cancelled.set()

    assert hydrate_lazy_routers(app.routes, cancelled) == 0
    assert not lazy.hydrated and module_name not in sys.modules


@pytest.mark.asyncio
async def test_lazy_route_module_resolved_off_loop_returns_the_module(
    probe_modules: Any,
) -> None:
    """The async call sites' handle: import on a worker thread, then a plain module."""
    module_name = probe_modules(
        "off_loop_handle",
        'import threading\nVALUE = "resolved"\nTHREAD = threading.get_ident()\n',
    )
    handle = lazy_route_module(module_name)
    assert module_name not in sys.modules

    module = await handle.resolved_off_loop()
    assert module.VALUE == "resolved"
    assert module_name in sys.modules
    assert module.THREAD != threading.get_ident(), "the module body ran on the event-loop thread"
    # Resident: the second call is the same module with no thread hop.
    assert await handle.resolved_off_loop() is module


def test_a_router_setting_an_include_time_attribute_is_refused_not_dropped(
    probe_modules: Any,
) -> None:
    """fastapi reads some router settings at include time: adopting later cannot."""
    if not hasattr(APIRouter(), "max_body_size"):
        pytest.skip("this fastapi reads no extra include-time router attributes")
    module_name = probe_modules(
        "max_body",
        """
        from fastapi import APIRouter

        router = APIRouter(max_body_size=1024)

        @router.get("/v1/max-body-probe")
        def probe() -> dict:
            return {}
        """,
    )
    app = FastAPI()
    lazy = include_lazy_router(app, module_name)
    with pytest.raises(RuntimeError, match="max_body_size"):
        lazy.hydrate()


def test_warm_route_contexts_hydrates_the_routers_before_building_contexts(
    probe_modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The warm resolves lazy modules first, so the table is complete before the build."""
    from local_operator.server.utils.first_request_warm import warm_route_contexts

    module_name = probe_modules("warm_order", _PROBE_ROUTER % {"who": "warm"})
    app = FastAPI()
    lazy = include_lazy_router(app, module_name)
    order: list[str] = []
    real_hydrate = LazyRouter.hydrate

    def recording_hydrate(self: LazyRouter) -> None:
        order.append("hydrate")
        real_hydrate(self)

    monkeypatch.setattr(LazyRouter, "hydrate", recording_hydrate)
    included: Any = next(route for route in app.routes if hasattr(route, "effective_candidates"))
    real_candidates = included.effective_candidates

    def recording_candidates() -> Any:
        order.append("contexts")
        return real_candidates()

    monkeypatch.setattr(included, "effective_candidates", recording_candidates)
    assert warm_route_contexts(app) >= 1
    assert lazy.hydrated
    assert order and order[0] == "hydrate", order
    assert "contexts" in order


def test_a_reentrant_route_table_read_during_the_import_does_not_deadlock(
    probe_modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lock is held across the import: same-thread re-entry returns, then adopts."""
    from local_operator.server.utils import lazy_routes as lazy_routes_module

    module_name = probe_modules("reentrant", _PROBE_ROUTER % {"who": "reentrant"})
    app = FastAPI()
    lazy = include_lazy_router(app, module_name)
    real_import = lazy_routes_module.importlib.import_module
    reentered: list[bool] = []

    def reentering_import(name: str, *args: Any, **kwargs: Any) -> Any:
        # What a module body (or a hook it calls) reading the same router's table
        # during its own import would do: must return, not self-deadlock.
        reentered.append(True)
        lazy.hydrate()
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(lazy_routes_module.importlib, "import_module", reentering_import)
    lazy.hydrate()
    assert reentered, "the re-entrant probe did not run"
    assert lazy.hydrated, "the outer hydrate did not finish after the re-entry returned"
    assert len(list(lazy.routes)) == len(sys.modules[module_name].router.routes)


def test_a_second_thread_waits_for_the_import_and_then_sees_the_routes(
    probe_modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the importing thread short-circuits; every other thread waits it out."""
    from local_operator.server.utils import lazy_routes as lazy_routes_module

    module_name = probe_modules("blocking", _PROBE_ROUTER % {"who": "blocking"})
    app = FastAPI()
    lazy = include_lazy_router(app, module_name)
    real_import = lazy_routes_module.importlib.import_module
    started = threading.Event()
    release = threading.Event()

    def slow_import(name: str, *args: Any, **kwargs: Any) -> Any:
        started.set()
        release.wait(10)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(lazy_routes_module.importlib, "import_module", slow_import)
    first = threading.Thread(target=lazy.hydrate, name="hydrate-first")
    first.start()
    assert started.wait(10), "the first thread never reached the import"
    seen: dict[str, Any] = {}

    def second_thread() -> None:
        lazy.hydrate()  # must block until the first thread adopted the routes
        seen["hydrated"] = lazy.hydrated
        seen["routes"] = len(lazy.routes)

    second = threading.Thread(target=second_thread, name="hydrate-second")
    second.start()
    second.join(timeout=0.2)
    assert second.is_alive(), "a second thread returned from hydrate mid-import"
    release.set()
    first.join(10)
    second.join(10)
    assert not first.is_alive() and not second.is_alive()
    assert seen["hydrated"] is True
    assert seen["routes"] == len(sys.modules[module_name].router.routes)


def test_four_threads_hydrate_once_and_list_the_routes_once(probe_modules: Any) -> None:
    """Concurrent hydration: one import, one adoption, every thread sees it done."""
    module_name = probe_modules(
        "threads",
        """
        from fastapi import APIRouter

        RUNS = 0
        RUNS += 1
        router = APIRouter(tags=["Probe"])

        @router.get("/v1/probe/{item_id}")
        def get_item(item_id: str) -> dict:
            return {"item_id": item_id, "who": "threads"}
        """,
    )
    app = FastAPI()
    lazy = include_lazy_router(app, module_name)
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            barrier.wait()
            lazy.hydrate()
        except BaseException as exc:  # noqa: BLE001 — surfaced by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=worker, name=f"hydrate-{i}") for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors, errors
    assert not any(thread.is_alive() for thread in threads), "a hydrating thread hung"
    module = sys.modules[module_name]
    assert module.RUNS == 1, f"the module body ran {module.RUNS} times"
    assert [id(route) for route in lazy.routes] == [id(route) for route in module.router.routes]
    assert len(lazy.routes) == len(module.router.routes)


# --------------------------------------------------------------------------- #
# The real app: 64 lazy includes, the table the eager imports produced.
# --------------------------------------------------------------------------- #


def _included_routers() -> list[tuple[Any, LazyRouter]]:
    """Every ``(included entry, lazy router)`` the app publishes, in order."""
    entries = []
    for route in server_app.router.routes:
        original = getattr(route, "original_router", None)
        if isinstance(original, LazyRouter):
            entries.append((route, original))
    return entries


def test_every_app_route_module_is_included_lazily() -> None:
    """No route module came back to an eager ``include_router``."""
    entries = _included_routers()
    assert len(entries) == 64, (
        f"{len(entries)} lazy includes; the app included 63 modules (+desktop_voice.live_router) "
        "through include_lazy_router"
    )
    names = {router.lazy_module_name for _entry, router in entries}
    assert "local_operator.server.routes.desktop_sessions" in names
    assert "local_operator.server.routes.health" in names


def _include_key(router: LazyRouter) -> tuple[str, str]:
    return (router.lazy_module_name, router.lazy_attribute)


def _route_signature(route: Any) -> tuple[str, Any]:
    return (route.path, getattr(route, "methods", None))


def _entries_by_key() -> dict[tuple[str, str], tuple[Any, LazyRouter]]:
    return {_include_key(router): (entry, router) for entry, router in _included_routers()}


def _lazy_include_params() -> list[Any]:
    return [
        pytest.param(
            router.lazy_module_name,
            router.lazy_attribute,
            id=f"{router.lazy_module_name.rsplit('.', 1)[-1]}:{router.lazy_attribute}",
        )
        for _entry, router in _included_routers()
    ]


@pytest.mark.parametrize("module_name,attribute", _lazy_include_params())
def test_hydrated_table_is_the_source_routers_table(module_name: str, attribute: str) -> None:
    """Hydration adopts exactly what the eager ``include_router(module.router)`` had."""
    _entry, lazy = _entries_by_key()[(module_name, attribute)]
    lazy.hydrate()
    source = getattr(importlib.import_module(module_name), attribute)
    assert [_route_signature(route) for route in lazy.routes] == [
        _route_signature(route) for route in source.routes
    ]
    # The same route objects, in the module's own declaration order.
    assert [id(route) for route in lazy.routes] == [id(route) for route in source.routes]
    # Router-level metadata fastapi baked into the routes (prefix, tags,
    # dependencies) is carried by those very objects, so it survives too.
    assert [
        (tuple(getattr(route, "tags", ()) or ()), len(getattr(route, "dependencies", ()) or ()))
        for route in lazy.routes
    ] == [
        (tuple(getattr(route, "tags", ()) or ()), len(getattr(route, "dependencies", ()) or ()))
        for route in source.routes
    ]


@pytest.mark.parametrize("module_name,attribute", _lazy_include_params())
def test_every_lazily_included_router_resolves_its_first_route(
    module_name: str, attribute: str
) -> None:
    """The app's routing entry matches the first route of every lazy module."""
    from starlette.routing import Match

    entry, lazy = _entries_by_key()[(module_name, attribute)]
    lazy.hydrate()
    first = lazy.routes[0]
    path = re.sub(r"\{[^}]+\}", "x", first.path)  # concrete value for any parameter
    if getattr(first, "methods", None):
        scope = _scope(sorted(first.methods)[0], path)
    else:  # a websocket route (desktop_voice.live_router)
        scope = {
            "type": "websocket",
            "path": path,
            "raw_path": path.encode(),
            "root_path": "",
            "scheme": "ws",
            "query_string": b"",
            "headers": [],
            "server": ("127.0.0.1", 1111),
            "client": ("127.0.0.1", 50000),
            "subprotocols": [],
        }
    match, _child = entry.matches(scope)
    assert match is Match.FULL, f"{first.path} did not resolve through {module_name}"


def test_the_published_route_table_descends_into_every_lazy_router() -> None:
    """The gate / OpenAPI walk still sees every route a lazy module publishes."""
    walked = {(path, methods) for path, methods in _iter_routes(server_app.routes)}
    assert len(walked) >= 500, f"router walk found only {len(walked)} routes; it is not descending"
    published = 0
    for _entry, lazy in _included_routers():
        lazy.hydrate()
        for route in lazy.routes:
            methods = getattr(route, "methods", None)
            if not methods:
                continue
            assert (route.path, frozenset(methods)) in walked, f"{route.path} left the table"
            published += 1
    assert published >= 500


def test_unknown_paths_are_neither_routed_nor_gated() -> None:
    """A lazy table must not gate a path no route publishes (unknown stays 404).

    Exactness requires a complete table: while any lazy router is unresolved the
    gate fails closed instead (see the cold-app probe below).
    """
    hydrate_lazy_routers(server_app.routes)
    assert all(router.hydrated for router in iter_lazy_routers(server_app.routes))
    unknown_agent_child = "/v1/agents/11111111-2222-3333-4444-555555555555/not-a-child"
    assert _legacy_desktop_gated(unknown_agent_child, "GET") is False
    assert _legacy_desktop_gated("/v1/jobs/no-such-job/not-a-child", "DELETE") is False
    assert _legacy_desktop_gated("/v1/not-a-prefix/anything", "GET") is False
    # ...while the real routes under the same prefixes are still gated.
    assert _legacy_desktop_gated("/v1/agents", "GET") is True
    assert _legacy_desktop_gated("/v1/schedules", "GET") is True
    assert _legacy_desktop_gated("/v1/chat", "POST") is True


def test_the_gate_table_is_the_router_derived_set() -> None:
    """The gate's table is the complete router-derived set: 56 entries, 55 matchers."""
    from local_operator.server.app import (
        _LEGACY_GATE_EXCEPTIONS,
        _legacy_gate_matchers,
        legacy_gate_routes,
    )

    hydrate_lazy_routers(server_app.routes)
    entries = legacy_gate_routes()
    assert len(entries) == 56, f"gate entries changed: {len(entries)}"
    matchers = _legacy_gate_matchers()
    assert len(matchers) == 55, f"gate matchers changed: {len(matchers)}"
    # Every gated entry answers True for its methods, and each matcher is the
    # compiled form of one entry's path.
    for path, methods in entries:
        concrete = re.sub(r"\{[^}]+\}", "x", path)
        for method in methods:
            if f"{method} {path}" in _LEGACY_GATE_EXCEPTIONS:
                continue
            assert _legacy_desktop_gated(concrete, method) is True, f"{method} {path}"
    entry_paths = {path for path, _methods in entries}
    for regex, _methods in matchers:
        assert any(regex.match(re.sub(r"\{[^}]+\}", "x", path)) for path in entry_paths)


def test_no_route_module_declares_startup_shutdown_or_lifespan() -> None:
    """The invariant ``LazyRouter.hydrate`` refuses on: no module carries hooks."""
    from local_operator.server.utils.lazy_routes import _INCLUDE_TIME_ATTRIBUTES

    defaults = APIRouter()
    default_lifespan: type = type(defaults.lifespan_context)
    offenders = []
    for _entry, lazy in _included_routers():
        lazy.hydrate()
        module = importlib.import_module(lazy.lazy_module_name)
        source = getattr(module, lazy.lazy_attribute)
        include_time_changed = [
            name
            for name in _INCLUDE_TIME_ATTRIBUTES
            if hasattr(defaults, name) and getattr(source, name, None) != getattr(defaults, name)
        ]
        if (
            source.on_startup
            or source.on_shutdown
            or not isinstance(source.lifespan_context, default_lifespan)
            or include_time_changed
        ):
            offenders.append(lazy.lazy_module_name)
    assert not offenders, (
        "route modules declare startup/shutdown handlers, a custom lifespan or an "
        "include-time router setting, which include_lazy_router cannot adopt after "
        f"include time: {offenders}"
    )


def test_first_request_warm_hydrates_every_lazy_router() -> None:
    """The boot warm's route walk is what resolves the lazy modules off the loop."""
    from local_operator.server.utils.first_request_warm import warm_route_contexts

    cold_before = [
        router.lazy_module_name for _e, router in _included_routers() if not router.hydrated
    ]
    built = warm_route_contexts(server_app)
    assert built >= 64
    unhydrated = [
        router.lazy_module_name for _e, router in _included_routers() if not router.hydrated
    ]
    assert not unhydrated, f"routers the warm left unhydrated: {unhydrated}"
    # Every module that was cold in this process was opened by the warm walk.
    assert all(name in sys.modules for name in cold_before)


# --------------------------------------------------------------------------- #
# Fresh interpreters: import graph, and the gate on a cold routing table.
# --------------------------------------------------------------------------- #


def _run_fresh(probe: str) -> None:
    """Run ``probe`` in a virgin interpreter from the repo root, fail on error."""
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(probe)],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        timeout=300,
    )
    assert proc.returncode == 0, (
        f"fresh-interpreter probe failed:\nSTDOUT:\n{proc.stdout[-2000:]}"
        f"\nSTDERR:\n{proc.stderr[-3000:]}"
    )


def test_the_gate_fails_closed_while_the_table_is_incomplete_and_is_exact_once_complete() -> None:
    """The legacy gate covers lazily imported routes without walking — or importing."""
    _run_fresh("""
        import sys

        import local_operator.server.app as app_module
        from local_operator.server.utils.lazy_routes import iter_lazy_routers

        route_modules = sorted(
            name for name in sys.modules if name.startswith("local_operator.server.routes.")
        )
        assert route_modules == [], (
            f"server.app imported route modules eagerly: {route_modules[:5]}"
        )
        cold = list(iter_lazy_routers(app_module.app.routes))
        assert cold and not any(router.hydrated for router in cold)

        # COLD: every gated-prefix path is treated as gated (fail closed) and the
        # gate does NOT walk the table: nothing is imported, no router resolved.
        assert app_module._legacy_desktop_gated("/v1/schedules", "GET") is True
        assert app_module._legacy_desktop_gated("/v1/schedules/not/a/route", "GET") is True
        assert not any(router.hydrated for router in iter_lazy_routers(app_module.app.routes)), (
            "the gate hydrated (walked) the route table on the caller's thread"
        )
        assert "local_operator.server.routes.schedules" not in sys.modules

        # COMPLETE: the owner walk resolves every module; the gate is then the
        # exact router-derived view, a lazily imported route included.
        gated = {(path, methods) for path, methods in app_module.legacy_gate_routes()}
        assert all(router.hydrated for router in iter_lazy_routers(app_module.app.routes))
        assert ("/v1/schedules", frozenset({"GET"})) in gated
        assert ("/v1/schedules/{schedule_id}", frozenset({"PATCH"})) in gated
        assert "local_operator.server.routes.schedules" in sys.modules

        assert app_module._legacy_desktop_gated("/v1/schedules", "GET") is True
        assert app_module._legacy_desktop_gated("/v1/schedules/sched-1", "PATCH") is True
        # ...and a path under a gated prefix that no route publishes is not
        # gated once the table is complete: unknown paths stay open-404.
        assert app_module._legacy_desktop_gated("/v1/schedules/not/a/route", "GET") is False
        """)


def test_the_gate_fails_closed_when_a_route_module_cannot_be_read() -> None:
    """A route module that cannot resolve must never widen the gate."""
    _run_fresh("""
        import local_operator.server.app as app_module
        from local_operator.server.utils.lazy_routes import LazyRouter

        entry = next(
            route
            for route in app_module.app.router.routes
            if isinstance(getattr(route, "original_router", None), LazyRouter)
        )
        # The module behind the first lazy include becomes unreadable: the table
        # can never become complete.
        entry.original_router._lazy_module_name = "local_operator.server.routes.does_not_exist_xyz"

        # Gated prefixes refuse (gated = True) instead of answering ungated, and
        # the gate neither raises nor walks (imports) on the caller's thread.
        assert app_module._legacy_desktop_gated("/v1/agents", "GET") is True
        assert app_module._legacy_desktop_gated("/v1/schedules/sched-1", "PATCH") is True
        assert not entry.original_router.hydrated
        # A prefix the gate never covers is unaffected.
        assert app_module._legacy_desktop_gated("/v1/desktop/sessions", "GET") is False
        """)


def test_all_64_routers_hydrate_off_the_loop_without_any_request() -> None:
    """No request needed: one hydration pass on a worker resolves the whole table."""
    _run_fresh("""
        import threading

        import local_operator.server.app as app_module
        from local_operator.server.utils import lazy_routes

        threads: list[str] = []
        real_hydrate = lazy_routes.LazyRouter.hydrate

        def recording_hydrate(self) -> None:
            threads.append(threading.current_thread().name)
            real_hydrate(self)

        lazy_routes.LazyRouter.hydrate = recording_hydrate
        routers = list(lazy_routes.iter_lazy_routers(app_module.app.routes))
        assert len(routers) == 64
        assert not any(router.hydrated for router in routers)

        worker = threading.Thread(
            target=lazy_routes.hydrate_lazy_routers,
            args=(app_module.app.routes,),
            name="probe-hydrate",
        )
        worker.start()
        worker.join(timeout=120)
        assert not worker.is_alive()
        assert all(router.hydrated for router in routers), "not every lazy router resolved"
        assert len(threads) == 64, f"hydrated {len(threads)} routers"
        assert set(threads) == {"probe-hydrate"}, f"hydration ran on {sorted(set(threads))}"
        """)


_LIFESPAN_PROBE = """
import asyncio
import builtins
import importlib
import sys
import threading

main_thread = threading.current_thread().name
# Every way a route module can be resolved: ``importlib.import_module`` (the
# hydration pass, ``import_off_loop``) and a statement-level ``from ... import``
# inside another module body.
import_threads = {}
real_import_module = importlib.import_module


def recording_import_module(name, *args, **kwargs):
    if name.startswith("local_operator.server.routes") and name not in sys.modules:
        import_threads.setdefault(name, threading.current_thread().name)
    return real_import_module(name, *args, **kwargs)


importlib.import_module = recording_import_module
builtins_import_threads = {}
real_import = builtins.__import__


def recording_import(name, *args, **kwargs):
    if name.startswith("local_operator.server.routes") and name not in sys.modules:
        builtins_import_threads.setdefault(name, threading.current_thread().name)
    return real_import(name, *args, **kwargs)


builtins.__import__ = recording_import

import local_operator.server.app as app_module
from local_operator.server.utils import lazy_routes

hydration_calls = []
hydrated_on = {}
real_hydrate = lazy_routes.LazyRouter.hydrate


def recording_hydrate(self):
    hydrated_on[self._lazy_module_name] = threading.current_thread().name
    return real_hydrate(self)


lazy_routes.LazyRouter.hydrate = recording_hydrate
real_hydrate_pass = app_module.hydrate_lazy_routers


def recording_hydrate_pass(routes, cancelled=None):
    hydration_calls.append(threading.current_thread().name)
    return real_hydrate_pass(routes, cancelled)


app_module.hydrate_lazy_routers = recording_hydrate_pass


async def main():
    lifespan = app_module._lifespan(app_module.app)
    await lifespan.__aenter__()
    try:
        assert hydration_calls, "the lifespan never scheduled the route hydration"
        assert hydration_calls[0] != main_thread, (
            f"hydration was scheduled on the event loop thread: {hydration_calls}"
        )
        resolved_on = {**import_threads, **builtins_import_threads, **hydrated_on}
        on_loop = sorted(name for name, thread in resolved_on.items() if thread == main_thread)
        assert not on_loop, f"route modules resolved on the event loop: {on_loop}"
        sessions = "local_operator.server.routes.desktop_sessions"
        assert sessions in sys.modules, "desktop_sessions was not imported by readiness"
        sessions_thread = import_threads.get(sessions) or builtins_import_threads.get(sessions)
        assert sessions_thread not in (None, main_thread), (
            f"desktop_sessions was imported on {sessions_thread!r}"
        )
        assert resolved_on, "nothing was resolved by the time startup completed"
    finally:
        await lifespan.__aexit__(None, None, None)


asyncio.run(main())
print("OK", len(hydrated_on), "routers hydrated, all off the event loop")
"""


def test_the_real_lifespan_hydrates_route_modules_off_the_event_loop(tmp_path: Path) -> None:
    """The lifespan starts hydration on a worker; no route module imports on the loop.

    The acceptance check MAJOR-1/2 missed: run the real lifespan in a virgin
    interpreter and record the thread that resolved every lazy router (and that
    ran ``desktop_sessions``' module body). None may be the event-loop thread.
    """
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "LOCAL_OPERATOR_HOME": str(tmp_path / "home"),
        "LOCAL_OPERATOR_CONFIG_DIR": str(tmp_path / "config"),
    }
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_LIFESPAN_PROBE)],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, (
        f"lifespan probe failed:\nSTDOUT:\n{proc.stdout[-2000:]}"
        f"\nSTDERR:\n{proc.stderr[-3000:]}"
    )


@pytest.mark.asyncio
async def test_lazy_route_hydration_waits_for_the_handoff_warm_then_runs_off_loop(
    probe_modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#6171's hydration is ordered behind the serve-move handoff warm (0.136.14).

    The ~1.3-1.5 s route-module import graph used to start at the top of the
    lifespan and run beside the handoff facade warm (enough under the one GIL to
    stretch a 354 ms prewarm pass to 11 977 ms in the spike). It now waits for
    the pool's handoff-warm settle signal (bounded), then hydrates ONE router
    per executor chunk on the background lane.
    """
    import local_operator.server.app as app_module
    from local_operator.server.utils import lazy_routes
    from local_operator.server.utils.executors import ServerExecutors

    settle = asyncio.Event()
    waits: list[float | None] = []

    async def await_settled(timeout: float | None = None) -> bool:
        waits.append(timeout)
        try:
            await asyncio.wait_for(settle.wait(), timeout)
        except asyncio.TimeoutError:
            return False
        return True

    probe_app = FastAPI()
    routers = [
        include_lazy_router(probe_app, probe_modules(f"waits{i}", _PROBE_ROUTER % {"who": f"w{i}"}))
        for i in range(2)
    ]
    probe_app.state.desktop_sessions = SimpleNamespace(await_handoff_warm_settled=await_settled)
    calls: list[tuple[Any, Any, str]] = []
    real_hydrate = lazy_routes.hydrate_lazy_router

    def recording_hydrate(router: Any, cancelled: threading.Event | None = None) -> int:
        calls.append((router, cancelled, threading.current_thread().name))
        return real_hydrate(router, cancelled)

    monkeypatch.setattr(app_module, "hydrate_lazy_router", recording_hydrate)
    cancelled = threading.Event()
    executors = ServerExecutors()
    task = asyncio.create_task(
        app_module._hydrate_lazy_routes_after_handoff_warm(probe_app, executors, cancelled)
    )
    try:
        await asyncio.sleep(0.05)
        assert waits == [app_module.BOOT_HANDOFF_WARM_WAIT_S]
        assert calls == [], "hydration ran beside an unsettled handoff warm"
        settle.set()
        await asyncio.wait_for(task, 5.0)
        assert [router for router, _, _ in calls] == routers
        assert all(seen_cancelled is cancelled for _, seen_cancelled, _ in calls)
        assert all(thread.startswith("lop-io-bg") for _, _, thread in calls), calls
        assert all(router.hydrated for router in routers)
    finally:
        settle.set()
        cancelled.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_lazy_route_hydration_proceeds_once_the_handoff_wait_bound_expires(
    probe_modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A handoff warm that never settles must not starve the hydration."""
    import local_operator.server.app as app_module
    from local_operator.server.utils import lazy_routes
    from local_operator.server.utils.executors import ServerExecutors

    monkeypatch.setattr(app_module, "BOOT_HANDOFF_WARM_WAIT_S", 0.05)
    timeouts: list[float | None] = []

    async def stuck(timeout: float | None = None) -> bool:
        timeouts.append(timeout)
        await asyncio.sleep(0.05 if timeout is None else timeout)
        return False

    probe_app = FastAPI()
    routers = [
        include_lazy_router(probe_app, probe_modules(f"bound{i}", _PROBE_ROUTER % {"who": f"b{i}"}))
        for i in range(2)
    ]
    probe_app.state.desktop_sessions = SimpleNamespace(await_handoff_warm_settled=stuck)
    calls: list[str] = []
    real_hydrate = lazy_routes.hydrate_lazy_router

    def recording_hydrate(router: Any, cancelled: threading.Event | None = None) -> int:
        calls.append(router.lazy_module_name)
        return real_hydrate(router, cancelled)

    monkeypatch.setattr(app_module, "hydrate_lazy_router", recording_hydrate)
    cancelled = threading.Event()
    executors = ServerExecutors()
    loop = asyncio.get_running_loop()
    at = loop.time()
    task = asyncio.create_task(
        app_module._hydrate_lazy_routes_after_handoff_warm(probe_app, executors, cancelled)
    )
    try:
        await asyncio.wait_for(task, 5.0)
        assert calls == [
            router.lazy_module_name for router in routers
        ], "hydration starved behind an unsettled handoff warm"
        assert timeouts == [0.05]
        assert loop.time() - at >= 0.04
        assert all(router.hydrated for router in routers)
    finally:
        cancelled.set()
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_lazy_route_hydration_completes_in_router_order_without_a_click(
    probe_modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No click: every router still hydrates, one chunk each, in routing-table order."""
    import local_operator.server.app as app_module
    from local_operator.server.utils import lazy_routes
    from local_operator.server.utils.executors import ServerExecutors

    probe_app = FastAPI()
    routers = [
        include_lazy_router(probe_app, probe_modules(f"order{i}", _PROBE_ROUTER % {"who": f"o{i}"}))
        for i in range(3)
    ]
    calls: list[tuple[str, str]] = []
    real_hydrate = lazy_routes.hydrate_lazy_router

    def recording_hydrate(router: Any, cancelled: threading.Event | None = None) -> int:
        calls.append((router.lazy_module_name, threading.current_thread().name))
        return real_hydrate(router, cancelled)

    monkeypatch.setattr(app_module, "hydrate_lazy_router", recording_hydrate)
    cancelled = threading.Event()
    executors = ServerExecutors()
    task = asyncio.create_task(
        app_module._hydrate_lazy_routes_after_handoff_warm(probe_app, executors, cancelled)
    )
    try:
        await asyncio.wait_for(task, 5.0)
        assert [name for name, _ in calls] == [router.lazy_module_name for router in routers]
        assert all(thread.startswith("lop-io-bg") for _, thread in calls), calls
        assert all(router.hydrated for router in routers)
    finally:
        cancelled.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_a_paint_hold_pauses_lazy_route_hydration_between_chunks(
    tmp_path: Path, probe_modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A desktop open's paint hold pauses the warm at the next router boundary.

    0.136.25 live receipt (21:49:20 serve move): the ~1.3-1.5 s hydration graph
    ran as ONE executor call, so a click landing mid-warm queued behind every
    remaining route-module import. Chunked per router behind the existing
    paint-hold wait, the warm pauses while the open holds paint and resumes
    after the release, bounded.
    """
    import local_operator.server.app as app_module
    from local_operator.server.utils import lazy_routes
    from local_operator.server.utils.executors import ServerExecutors
    from local_operator.session import transcript_index

    loop = asyncio.get_running_loop()
    probe_app = FastAPI()
    routers = [
        include_lazy_router(probe_app, probe_modules(f"hold{i}", _PROBE_ROUTER % {"who": f"h{i}"}))
        for i in range(3)
    ]
    hold_state = {"taken": False}
    release_box: list[Any] = []
    hold_taken = asyncio.Event()
    real_hydrate = lazy_routes.hydrate_lazy_router

    def taking_hydrate(router: Any, cancelled: threading.Event | None = None) -> int:
        hydrated = real_hydrate(router, cancelled)
        if hydrated and not hold_state["taken"]:
            hold_state["taken"] = True

            def take_hold() -> None:
                # The same primitive an open's /events ingress takes on the loop;
                # armed for the boundary right after the first chunk.
                release_box.append(transcript_index.hold_paint(tmp_path, "sess-hydrate-hold"))
                hold_taken.set()

            loop.call_soon_threadsafe(take_hold)
        return hydrated

    monkeypatch.setattr(app_module, "hydrate_lazy_router", taking_hydrate)
    cancelled = threading.Event()
    executors = ServerExecutors()
    task = asyncio.create_task(
        app_module._hydrate_lazy_routes_after_handoff_warm(probe_app, executors, cancelled)
    )
    try:
        await asyncio.wait_for(hold_taken.wait(), 5.0)
        await asyncio.sleep(0.1)
        assert routers[0].hydrated, "the first chunk never ran"
        assert not routers[1].hydrated and not routers[2].hydrated, (
            "hydration kept importing behind a live paint hold"
        )
        assert not task.done()
        release_box[0]()
        await asyncio.wait_for(task, 5.0)
        assert all(router.hydrated for router in routers)
    finally:
        for release in release_box:
            release()
        cancelled.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_the_lifespan_defers_route_hydration_while_a_handoff_warm_is_carried(
    tmp_path: Path, probe_modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real lifespan creates the deferred hydration task on a handoff boot."""
    import local_operator.server.app as app_module
    from local_operator.server.routes import desktop_sessions as routes_module
    from local_operator.session.runtime import registry as runtime_registry
    from local_operator.session.runtime.types import (
        PREWARM_HANDOFF_FILENAME,
        SERVE_RUN_DIRNAME,
    )
    from tests.unit.server.app_state import restored_app_state

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / ".local-operator"))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    root = tmp_path / ".local-operator"
    marker = runtime_registry.run_dir(root, SERVE_RUN_DIRNAME) / PREWARM_HANDOFF_FILENAME
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{}", encoding="utf-8")

    settle = asyncio.Event()

    async def await_settled(timeout: float | None = None) -> bool:
        try:
            await asyncio.wait_for(settle.wait(), timeout)
        except asyncio.TimeoutError:
            return False
        return True

    async def fake_close() -> None:
        return None

    def fake_arm(probe_app: Any) -> tuple[str, ...]:
        probe_app.state.desktop_sessions = SimpleNamespace(
            await_handoff_warm_settled=await_settled,
            close=fake_close,
        )
        return ("abcabc000001",)

    probes = [
        LazyRouter(probe_modules(f"life{i}", _PROBE_ROUTER % {"who": f"l{i}"}))
        for i in range(2)
    ]
    calls: list[tuple[Any, str]] = []

    def recording_hydrate(router: Any, cancelled: threading.Event | None = None) -> int:
        calls.append((router, threading.current_thread().name))
        return 1

    monkeypatch.setattr(routes_module, "arm_boot_handoff_prewarm", fake_arm)
    monkeypatch.setattr(app_module, "iter_lazy_routers", lambda routes: iter(probes))
    monkeypatch.setattr(app_module, "hydrate_lazy_router", recording_hydrate)
    with restored_app_state(app_module.app):
        async with app_module.lifespan(app_module.app):
            assert calls == [], "route hydration started beside the handoff warm"
            settle.set()
            for _ in range(500):
                if len(calls) == len(probes):
                    break
                await asyncio.sleep(0.01)
            assert [router for router, _ in calls] == probes, (
                "deferred hydration never ran after the handoff settled"
            )
            assert all(thread.startswith("lop-io-bg") for _, thread in calls), calls
    settle.set()
