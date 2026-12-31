"""The route modules ``server.app`` includes without importing them.

WHY THESE EXIST. ``import local_operator.server.app`` used to execute all 63
``server.routes.*`` modules (1.41-1.50 s CPU of the ~1.9 s import, 75-80 % of
the module graph). ``utils.lazy_routes`` replaces that with an ``APIRouter``
that adopts its module's routes on first resolution. These tests pin what the
change must NOT alter — the routing table (paths, methods, order, who answers),
the legacy managed-mode gate, 404/405 behaviour, the startup hooks — and that
the gate still covers a route whose module nobody has imported yet.
"""

from __future__ import annotations

import importlib
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import APIRouter, FastAPI

from local_operator.server.app import _legacy_desktop_gated, _iter_routes
from local_operator.server.app import app as server_app
from local_operator.server.utils.lazy_routes import (
    LazyRouteModule,
    LazyRouter,
    include_lazy_router,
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
    """A lazy table must not gate a path no route publishes (unknown stays 404)."""
    unknown_agent_child = "/v1/agents/11111111-2222-3333-4444-555555555555/not-a-child"
    assert _legacy_desktop_gated(unknown_agent_child, "GET") is False
    assert _legacy_desktop_gated("/v1/jobs/no-such-job/not-a-child", "DELETE") is False
    assert _legacy_desktop_gated("/v1/not-a-prefix/anything", "GET") is False
    # ...while the real routes under the same prefixes are still gated.
    assert _legacy_desktop_gated("/v1/agents", "GET") is True
    assert _legacy_desktop_gated("/v1/schedules", "GET") is True
    assert _legacy_desktop_gated("/v1/chat", "POST") is True


def test_no_route_module_declares_startup_shutdown_or_lifespan() -> None:
    """The invariant ``LazyRouter.hydrate`` refuses on: no module carries hooks."""
    default_lifespan: type = type(APIRouter().lifespan_context)
    offenders = []
    for _entry, lazy in _included_routers():
        lazy.hydrate()
        module = importlib.import_module(lazy.lazy_module_name)
        source = getattr(module, lazy.lazy_attribute)
        if (
            source.on_startup
            or source.on_shutdown
            or not isinstance(source.lifespan_context, default_lifespan)
        ):
            offenders.append(lazy.lazy_module_name)
    assert not offenders, (
        "route modules declare startup/shutdown handlers or a custom lifespan, which "
        f"include_lazy_router cannot adopt after include time: {offenders}"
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


def test_the_gate_covers_a_lazily_imported_route_on_a_cold_app() -> None:
    """The legacy gate must see a route whose module nobody imported yet."""
    _run_fresh(
        """
        import sys

        import local_operator.server.app as app_module

        route_modules = sorted(
            name for name in sys.modules if name.startswith("local_operator.server.routes.")
        )
        assert route_modules == [], (
            f"server.app imported route modules eagerly: {route_modules[:5]}"
        )
        assert "local_operator.server.routes.schedules" not in sys.modules

        # The gate's walk resolves the route modules it needs; the route is gated.
        assert app_module._legacy_desktop_gated("/v1/schedules", "GET") is True
        assert app_module._legacy_desktop_gated("/v1/schedules/sched-1", "PATCH") is True
        assert "local_operator.server.routes.schedules" in sys.modules

        gated = {(path, methods) for path, methods in app_module.legacy_gate_routes()}
        assert ("/v1/schedules", frozenset({"GET"})) in gated
        assert ("/v1/schedules/{schedule_id}", frozenset({"PATCH"})) in gated

        # ...and a path under a gated prefix that no route publishes stays open-404.
        assert app_module._legacy_desktop_gated("/v1/schedules/not/a/route", "GET") is False
        """
    )


def test_the_gate_fails_closed_when_a_route_module_cannot_be_read() -> None:
    """A route module that cannot resolve must never widen the gate."""
    _run_fresh(
        """
        import local_operator.server.app as app_module
        from local_operator.server.utils.lazy_routes import LazyRouter

        entry = next(
            route
            for route in app_module.app.router.routes
            if isinstance(getattr(route, "original_router", None), LazyRouter)
        )
        # The module behind the first lazy include becomes unreadable.
        entry.original_router._lazy_module_name = "local_operator.server.routes.does_not_exist_xyz"
        app_module._legacy_gate_matchers.cache_clear()

        # Gated prefixes refuse (gated = True) instead of answering ungated.
        assert app_module._legacy_desktop_gated("/v1/agents", "GET") is True
        assert app_module._legacy_desktop_gated("/v1/schedules/sched-1", "PATCH") is True
        # A prefix the gate never covers is unaffected.
        assert app_module._legacy_desktop_gated("/v1/desktop/sessions", "GET") is False
        """
    )
