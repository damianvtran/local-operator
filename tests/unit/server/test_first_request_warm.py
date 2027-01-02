"""First-request dispatch warm: off the loop, ahead of the request, never on it.

The warm exists because a fresh ``lop serve`` builds fastapi's per-router
``_EffectiveRouteContext`` cache (dependant + pydantic ``TypeAdapter``s) and
imports anyio's worker-thread backend lazily inside the first request that
needs them, on the event loop. These tests pin the three properties the fix
relies on: the warm runs on a boot thread while the loop keeps ticking, a
request that arrives after it finds the cache and does NOT rebuild it, and the
boot coordinator starts it immediately without waiting for any warm wave.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import APIRouter, FastAPI, Query

from local_operator.server import app as app_module
from local_operator.server.utils import first_request_warm
from local_operator.server.utils.executors import ServerExecutors
from local_operator.server.utils.first_request_warm import (
    warm_first_request_dispatch,
    warm_route_contexts,
    warm_threadpool_backend,
)


def _query_app() -> FastAPI:
    """A real fastapi app whose router is included the way the server's are."""
    app = FastAPI()
    router = APIRouter(prefix="/probe", tags=["Probe"])

    @router.get("/{item_id}")
    async def item(item_id: str, limit: int = Query(default=10, ge=0)) -> dict[str, Any]:
        return {"item_id": item_id, "limit": limit}

    app.include_router(router)
    return app


def _included_router(app: FastAPI) -> Any:
    """The app's included-router object — the one carrying fastapi's lazy cache."""
    included = [
        route
        for route in app.router.routes
        if callable(getattr(route, "effective_candidates", None))
    ]
    assert len(included) == 1, included
    return included[0]


def _cached_contexts(included: Any) -> list[Any]:
    """Effective contexts the router's cached candidates already hold; builds nothing.

    Reads the router's own cache instead of asking fastapi to resolve contexts, so a
    cold candidate counts as ``None`` rather than being built by the read. Covers both
    fastapi layouts: the cached list holds the contexts directly (<= 0.143) or holds a
    candidate wrapper whose ``.context`` is built on first use (0.169+).
    """
    held_contexts: list[Any] = []
    for candidate in list(getattr(included, "_effective_candidates", None) or []):
        held = getattr(candidate, "context", candidate)
        held_contexts.append(held if getattr(held, "dependant", None) is not None else None)
    return held_contexts


@pytest.mark.asyncio
async def test_route_context_warm_runs_on_a_worker_thread_while_the_loop_ticks() -> None:
    """The build happens off the event-loop thread and never blocks the loop."""
    loop_thread = threading.get_ident()
    build_threads: list[int] = []
    loop = asyncio.get_running_loop()

    class _SlowRouter:
        def effective_candidates(self) -> list[Any]:
            build_threads.append(threading.get_ident())
            # A real router build is ~1-180 ms of pydantic work; a slow one
            # makes "the loop kept ticking" observable without wall-clock flake.
            threading.Event().wait(0.15)
            return []

    app = SimpleNamespace(router=SimpleNamespace(routes=[_SlowRouter()]))
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.01)

    task = asyncio.create_task(ticker())
    try:
        warm_threadpool_backend()
        built = await loop.run_in_executor(None, lambda: warm_route_contexts(app))
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert built == 1
    assert build_threads and build_threads[0] != loop_thread
    assert ticks >= 1, f"event loop starved during the warm: {ticks} ticks"


@pytest.mark.asyncio
async def test_route_context_warm_builds_the_real_lazy_cache_once() -> None:
    """The warm fills fastapi's included-router cache; the cache version matches."""
    app = _query_app()
    builder = _included_router(app)
    assert _cached_contexts(builder) == [], "a fresh included router must start cold"
    assert builder._effective_candidates_version != builder.original_router._get_routes_version()

    built = warm_route_contexts(app)

    assert built == 1
    assert builder._effective_candidates_version == builder.original_router._get_routes_version()
    warmed = _cached_contexts(builder)
    assert len(warmed) == 1 and warmed[0] is not None, "warm did not build the route context"
    assert warmed[0].dependant is not None
    # A second pass is a plain cache read: same build count, nothing rebuilt.
    assert warm_route_contexts(app) == 1
    assert _cached_contexts(builder)[0] is warmed[0]


@pytest.mark.asyncio
async def test_a_request_after_the_warm_does_not_rebuild_route_contexts() -> None:
    """The warm fills fastapi's lazy cache; the request after finds it and builds nothing."""
    app = _query_app()
    included = _included_router(app)
    assert warm_route_contexts(app) >= 1
    warmed = _cached_contexts(included)
    assert len(warmed) == 1 and warmed[0] is not None, "warm did not build the lazy route context"
    candidates = included._effective_candidates

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://probe.test"
    ) as client:
        response = await client.get("/probe/abc?limit=3")

    assert response.status_code == 200
    assert response.json() == {"item_id": "abc", "limit": 3}
    after = _cached_contexts(included)
    assert (
        len(after) == 1 and after[0] is warmed[0]
    ), "the request rebuilt the route context the warm had built"
    assert included._effective_candidates is candidates


@pytest.mark.asyncio
async def test_without_the_warm_the_first_request_builds_the_route_context() -> None:
    """Negative control: cold, the same request is what builds the router's context."""
    app = _query_app()
    included = _included_router(app)
    assert _cached_contexts(included) == [], "a fresh included router must start cold"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://probe.test"
    ) as client:
        response = await client.get("/probe/abc?limit=3")

    assert response.status_code == 200
    built = _cached_contexts(included)
    assert len(built) == 1 and built[0] is not None, "cold request did not build the route context"


def test_threadpool_backend_warm_makes_anyio_asyncio_backend_resident() -> None:
    """The warm loads the same backend anyio's loop sniff resolves to."""
    from anyio._core import _eventloop

    warm_threadpool_backend()

    assert _eventloop.get_async_backend(first_request_warm._ASYNC_LIBRARY) is not None
    assert "anyio._backends._asyncio" in sys.modules
    assert importlib.import_module("anyio._backends._asyncio").backend_class is not None


def test_first_request_dispatch_warm_is_inert_without_a_lazy_route_cache() -> None:
    """An app (or framework) with no lazy route cache warms nothing and never raises."""
    plain = SimpleNamespace(router=SimpleNamespace(routes=[object(), SimpleNamespace()]))
    assert warm_route_contexts(plain) == 0
    warm_first_request_dispatch(plain)


def test_cold_open_import_warm_loads_the_first_open_graph() -> None:
    """The first cold desktop open must find its lazy modules already imported."""
    assert first_request_warm.warm_cold_open_imports() == len(first_request_warm._COLD_OPEN_IMPORTS)
    for name in first_request_warm._COLD_OPEN_IMPORTS:
        assert name in sys.modules


def test_cold_open_import_roots_cover_the_cold_model_resolution_chain() -> None:
    """The cold build's lazy imports are boot-warmed, not paid by the first open.

    0.136.25 live receipt (21:49:20 serve move, ``cold_ms`` 474.8): the first
    ``AttachedSession.cold`` -> ``synthesise_cold_state`` in a fresh serve
    process imported 83 modules the app graph had not loaded and parsed the
    models.dev cache document for the first time — 223 ms cold vs 5-10 ms
    warm. These roots are the lazy imports measured on that path (through the
    config store, the secret access seam and the model catalogue chain), so a
    trim that drops one re-introduces the cost.
    """
    roots = first_request_warm.cold_open_import_roots()
    for name in (
        "local_operator.settings_io",
        "local_operator.secrets.access",
        "local_operator.secrets.client",
        "local_operator.secrets.session",
        "local_operator.providers.shared_catalogue",
        "local_operator.providers.auth_store",
        "local_operator.providers.failover",
        "local_operator.model.effort",
        "local_operator.model.prices",
        "local_operator.model.costs",
        "local_operator.model.deadline",
        "local_operator.model.deadline_http",
    ):
        assert name in roots, f"{name} is a lazy import of the cold build, not a warm root"


def test_cold_open_model_catalogue_warm_prices_the_configured_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The catalogue chunk prices the row the cold open resolves: the configured pair."""
    from local_operator.model import prices
    from local_operator.session import cold_model

    priced: list[tuple[str, str]] = []

    def pair(root: Path) -> tuple[str, str]:
        assert root == tmp_path
        return ("openai", "gpt-5")

    def price_row(provider: str, model_id: str, **kwargs: Any) -> Any:
        priced.append((provider, model_id))
        return None

    monkeypatch.setattr(cold_model, "configured_model_pair", pair)
    monkeypatch.setattr(prices, "price_catalogue_row", price_row)

    assert first_request_warm.warm_cold_open_model_catalogue(tmp_path) == 1
    assert priced == [("openai", "gpt-5")]
    # A second pass is an ordinary catalogue cache hit, not a second download.
    assert first_request_warm.warm_cold_open_model_catalogue(tmp_path) == 1
    assert priced == [("openai", "gpt-5"), ("openai", "gpt-5")]


def test_cold_open_model_catalogue_warm_is_best_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing pair read or price call is skipped (0) and never raises."""
    from local_operator.model import prices
    from local_operator.session import cold_model

    def broken_pair(root: Path) -> tuple[str, str]:
        raise RuntimeError("config unreadable")

    monkeypatch.setattr(cold_model, "configured_model_pair", broken_pair)
    assert first_request_warm.warm_cold_open_model_catalogue(tmp_path) == 0

    priced: list[tuple[str, str]] = []

    def broken_price(provider: str, model_id: str, **kwargs: Any) -> Any:
        priced.append((provider, model_id))
        raise RuntimeError("catalogue boom")

    monkeypatch.setattr(cold_model, "configured_model_pair", lambda root: ("openai", "gpt-5"))
    monkeypatch.setattr(prices, "price_catalogue_row", broken_price)
    assert first_request_warm.warm_cold_open_model_catalogue(tmp_path) == 0
    assert priced == [("openai", "gpt-5")], "the price call was reached, and its failure swallowed"


def test_cold_open_model_catalogue_warm_honours_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelled before the pair read or between the pair read and the price call: no work."""
    from local_operator.model import prices
    from local_operator.session import cold_model

    seen: list[str] = []

    def pair(root: Path) -> tuple[str, str]:
        seen.append("pair")
        return ("openai", "gpt-5")

    def price_row(provider: str, model_id: str, **kwargs: Any) -> Any:
        seen.append("price")
        return None

    monkeypatch.setattr(cold_model, "configured_model_pair", pair)
    monkeypatch.setattr(prices, "price_catalogue_row", price_row)

    cancelled = threading.Event()
    cancelled.set()
    assert first_request_warm.warm_cold_open_model_catalogue(tmp_path, cancelled=cancelled) == 0
    assert seen == []

    cancelled_mid = threading.Event()

    def pair_then_cancel(root: Path) -> tuple[str, str]:
        seen.append("pair")
        cancelled_mid.set()
        return ("openai", "gpt-5")

    monkeypatch.setattr(cold_model, "configured_model_pair", pair_then_cancel)
    assert first_request_warm.warm_cold_open_model_catalogue(tmp_path, cancelled=cancelled_mid) == 0
    assert seen == ["pair"], "the price call ran after the cancel was set"


_COLD_BUILD_GUARD_PROBE = """
import asyncio
import json
import os
import sys
import time
from pathlib import Path

root = Path(sys.argv[1])
config_dir = root / "config"
home = root / "home"
config_dir.mkdir(parents=True, exist_ok=True)
home.mkdir(parents=True, exist_ok=True)
os.environ["HOME"] = str(home)
# Keep the probe off the network: a refused proxy fails fast, so neither the
# catalogue warm nor the cold build can stall this test on a live download.
for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ[name] = "http://127.0.0.1:9"
for name in ("NO_PROXY", "no_proxy"):
    os.environ.pop(name, None)
(config_dir / "config.yml").write_text(
    "values:\\n  hosting: openai\\n  model_name: gpt-5\\n", encoding="utf-8"
)

import local_operator
import local_operator.server.app  # noqa: F401 — the serve app graph is already loaded
from local_operator.model import prices
from local_operator.model.catalogue import default_cache_dir

# A planted, fresh projection of the models.dev document: what the warm pays
# is the cache parse, not a download.
cache_dir = default_cache_dir()
cache_dir.mkdir(parents=True, exist_ok=True)
(cache_dir / f"{prices.PRICE_CATALOGUE_KEY}.json").write_text(
    json.dumps(
        {
            "fetched_at": time.time(),
            "payload": {
                "capture": 5,
                "etag": None,
                "providers": {
                    "openai": {
                        "gpt-5": {
                            "name": "GPT-5",
                            "cost": {"input": 1.25, "output": 10, "cache_read": 0.125},
                            "limit": {"context": 400000, "output": 128000},
                            "attachment": True,
                            "release_date": "2025-08-07",
                            "output_modalities": ["text"],
                            "input_modalities": ["text", "image"],
                            "effort_levels": [],
                        }
                    }
                },
            },
        }
    ),
    encoding="utf-8",
)

from local_operator.server.utils import first_request_warm

imported = first_request_warm.warm_cold_open_imports()
landed = first_request_warm.warm_cold_open_model_catalogue(config_dir)

from local_operator.session.cold_model import synthesise_cold_state

before = {name for name in sys.modules if name.startswith("local_operator")}
state = asyncio.run(synthesise_cold_state(config_dir=config_dir, session_id="", cwd=str(root)))
added = sorted(
    name for name in sys.modules if name.startswith("local_operator") and name not in before
)
print(
    json.dumps(
        {
            "package": local_operator.__file__,
            "imported": imported,
            "landed": landed,
            "selected": f"{state.selected_model.provider}/{state.selected_model.model_id}",
            "added": added,
        }
    )
)
"""


def test_a_cold_build_after_the_boot_warm_imports_no_unwarmed_module(
    tmp_path: Path,
) -> None:
    """The warm list + catalogue chunk cover the cold build's lazy imports.

    Runs in a FRESH interpreter on purpose: the cost is each module's FIRST
    import in a process. With the serve app graph loaded it runs the boot warm
    (``warm_cold_open_imports`` + ``warm_cold_open_model_catalogue``) and then
    a cold ``synthesise_cold_state`` against an isolated config, and asserts
    the cold build added no ``local_operator`` module to ``sys.modules``. A
    lazy import on the cold path with no matching root fails here instead of
    as the 223 ms first-open cost this warm exists to remove.
    """
    repo = Path(__file__).resolve().parents[3]
    probe_root = tmp_path / "probe"
    probe_root.mkdir()
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    # No live network from a unit test: a dead proxy makes the discovery fetch
    # inside the cold build fail fast and deterministically (the fallback path
    # imports the same modules either way).
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env[key] = "http://127.0.0.1:9"
    env["NO_PROXY"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", _COLD_BUILD_GUARD_PROBE, str(probe_root)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, f"cold-build guard probe failed:\n{proc.stderr[-3000:]}"
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert Path(result["package"]).resolve().is_relative_to(repo.resolve()), result["package"]
    assert result["imported"] == len(first_request_warm._COLD_OPEN_IMPORTS), result
    assert result["landed"] == 1, result
    assert result["selected"] == "openai/gpt-5", result
    assert result["added"] == [], (
        "the cold build imported local_operator modules the boot warm never loaded "
        f"(add their roots to _COLD_OPEN_IMPORTS): {result['added']}"
    )


def test_cold_open_import_warm_is_best_effort_and_cancellable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing module is skipped, other modules still load, and cancel stops it."""
    calls: list[str] = []
    real_import = importlib.import_module

    def failing_import(name: str, *args: Any, **kwargs: Any) -> Any:
        calls.append(name)
        if name == first_request_warm._COLD_OPEN_IMPORTS[0]:
            raise ImportError("boom")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", failing_import)
    loaded = first_request_warm.warm_cold_open_imports()
    assert loaded == len(first_request_warm._COLD_OPEN_IMPORTS) - 1
    assert calls[0] == first_request_warm._COLD_OPEN_IMPORTS[0]
    cancelled = threading.Event()
    cancelled.set()
    calls.clear()
    assert first_request_warm.warm_cold_open_imports(cancelled=cancelled) == 0
    assert calls == []


def test_route_context_warm_stops_between_routers_when_cancelled() -> None:
    """Cancellation (daemon shutdown) is honoured between routers, not after all."""
    builds: list[str] = []

    def make(name: str) -> Any:
        class _Router:
            def effective_candidates(self) -> list[Any]:
                builds.append(name)
                return []

        return _Router()

    cancelled = threading.Event()
    app = SimpleNamespace(router=SimpleNamespace(routes=[make("a"), make("b"), make("c")]))
    original = app.router.routes[0].effective_candidates

    def cancel_then_build() -> list[Any]:
        cancelled.set()
        return original()

    app.router.routes[0].effective_candidates = cancel_then_build  # type: ignore[method-assign]

    assert warm_route_contexts(app, cancelled=cancelled) == 1
    assert builds == ["a"]


@pytest.mark.asyncio
async def test_coordinator_starts_the_dispatch_warm_at_t0_off_the_loop(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Started immediately on the background lane, ahead of any wave delay, not awaited."""
    ran = threading.Event()
    seen: list[str] = []

    def recording_warm(app: Any, *, cancelled: threading.Event | None = None) -> None:
        seen.append(threading.current_thread().name)
        ran.set()

    monkeypatch.setattr(first_request_warm, "warm_first_request_dispatch", recording_warm)
    executors = ServerExecutors()
    cancelled = threading.Event()
    task: asyncio.Task[None] | None = None
    try:
        task = asyncio.create_task(
            app_module._boot_warmup_coordinator(
                FastAPI(),
                tmp_path,
                executors,
                stagger_all=True,
                cancelled=cancelled,
                owned_library_indexer=[None],
                wave1_delay_s=30.0,
                wave2_delay_s=30.0,
                paint_wait_cap_s=0.0,
            )
        )
        # Far sooner than the 30 s wave delay: the warm already ran, on lop-io-bg.
        assert await asyncio.to_thread(ran.wait, 5.0), "coordinator did not start the warm at t=0"
        assert seen and seen[0].startswith("lop-io-bg"), seen
        assert not task.done()
    finally:
        cancelled.set()
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_unannounced_boot_does_not_start_the_dispatch_warm(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only an announced daemon warms: in-process TestClient boots stay untouched."""
    started = threading.Event()
    monkeypatch.setattr(
        first_request_warm,
        "warm_first_request_dispatch",
        lambda app, **kwargs: started.set(),
    )
    executors = ServerExecutors()
    cancelled = threading.Event()
    task: asyncio.Task[None] | None = None
    try:
        task = asyncio.create_task(
            app_module._boot_warmup_coordinator(
                FastAPI(),
                tmp_path,
                executors,
                stagger_all=False,
                cancelled=cancelled,
                owned_library_indexer=[None],
                wave1_delay_s=0.0,
                wave2_delay_s=0.0,
                paint_wait_cap_s=0.0,
            )
        )
        await asyncio.wait_for(task, timeout=10.0)
        assert not started.is_set()
    finally:
        cancelled.set()
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_coordinator_waits_for_the_in_flight_handoff_warm_before_dispatch(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Boot warmups yield to the serve-move handoff warm (0.136.14 live receipt).

    The dispatch warm (~0.5 s CPU) and the aida/librarian/connector boot tasks
    used to start on the coordinator's first loop turn beside the handoff
    facade warm, stretching the on-screen conversation's ~228 ms build to
    2 283.7 ms while the click joined mid-warm. The coordinator now waits
    (bounded) for the pool's handoff-warm settle signal before it dispatches
    the warm and opens the boot-side tasks gate.
    """
    started = threading.Event()

    def recording_warm(app: Any, *, cancelled: threading.Event | None = None) -> None:
        started.set()

    monkeypatch.setattr(first_request_warm, "warm_first_request_dispatch", recording_warm)
    monkeypatch.setattr(first_request_warm, "warm_cold_open_import", lambda name, **kwargs: 0)
    settle = asyncio.Event()
    waits: list[float | None] = []

    async def await_settled(timeout: float | None = None) -> bool:
        waits.append(timeout)
        try:
            await asyncio.wait_for(settle.wait(), timeout)
        except asyncio.TimeoutError:
            return False
        return True

    app = FastAPI()
    app.state.desktop_sessions = SimpleNamespace(await_handoff_warm_settled=await_settled)
    side_gate = asyncio.Event()
    side_ran = asyncio.Event()

    async def side_task() -> None:
        await side_gate.wait()
        side_ran.set()

    side = asyncio.create_task(side_task())
    executors = ServerExecutors()
    cancelled = threading.Event()
    task: asyncio.Task[None] | None = None
    try:
        task = asyncio.create_task(
            app_module._boot_warmup_coordinator(
                app,
                tmp_path,
                executors,
                stagger_all=True,
                cancelled=cancelled,
                owned_library_indexer=[None],
                boot_side_tasks_gate=side_gate,
                wave1_delay_s=30.0,
                wave2_delay_s=30.0,
                paint_wait_cap_s=0.0,
                handoff_warm_wait_s=5.0,
            )
        )
        await asyncio.sleep(0.1)
        assert waits == [5.0], "the coordinator did not wait on the handoff settle signal"
        assert not started.is_set(), "dispatch warm ran beside the in-flight handoff warm"
        assert not side_gate.is_set(), "boot side tasks released before the handoff warm settled"
        assert not side_ran.is_set()
        settle.set()
        assert await asyncio.to_thread(started.wait, 5.0), "dispatch warm never ran after settle"
        await asyncio.wait_for(side_ran.wait(), 1.0)
        assert not task.done()
    finally:
        settle.set()
        cancelled.set()
        side.cancel()
        await asyncio.gather(side, return_exceptions=True)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_coordinator_handoff_warm_wait_is_bounded(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A handoff warm that never settles delays the boot warmups only by the bound."""
    started = threading.Event()
    monkeypatch.setattr(
        first_request_warm,
        "warm_first_request_dispatch",
        lambda app, **kwargs: started.set(),
    )
    monkeypatch.setattr(first_request_warm, "warm_cold_open_import", lambda name, **kwargs: 0)

    async def never_settles(timeout: float | None = None) -> bool:
        await asyncio.sleep(0.05 if timeout is None else min(timeout, 0.05))
        return False

    app = FastAPI()
    app.state.desktop_sessions = SimpleNamespace(await_handoff_warm_settled=never_settles)
    side_gate = asyncio.Event()
    executors = ServerExecutors()
    cancelled = threading.Event()
    task: asyncio.Task[None] | None = None
    try:
        loop = asyncio.get_running_loop()
        at = loop.time()
        task = asyncio.create_task(
            app_module._boot_warmup_coordinator(
                app,
                tmp_path,
                executors,
                stagger_all=True,
                cancelled=cancelled,
                owned_library_indexer=[None],
                boot_side_tasks_gate=side_gate,
                wave1_delay_s=30.0,
                wave2_delay_s=30.0,
                paint_wait_cap_s=0.0,
                handoff_warm_wait_s=0.05,
            )
        )
        assert await asyncio.to_thread(started.wait, 5.0), "dispatch warm starved by the wait"
        assert loop.time() - at < 2.5, "the handoff wait was not bounded"
        assert side_gate.is_set(), "boot side tasks stayed gated past the bound"
        assert not task.done()
    finally:
        cancelled.set()
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        executors.shutdown(wait=True, cancel_futures=True)


def _stub_dispatch_side_effects(monkeypatch: pytest.MonkeyPatch) -> None:
    """Silence the non-import halves of ``_first_request_dispatch_warm``."""
    from local_operator.session import catalog as session_catalog

    monkeypatch.setattr(session_catalog, "hydrate_binding_cache", lambda root: None)
    monkeypatch.setattr(first_request_warm, "warm_threadpool_backend", lambda: None)
    # The dispatch chunk also compiles the legacy managed-mode gate matchers
    # (app.py ``_legacy_gate_matchers``), which resolves every lazily-included
    # route module in a fresh process: measured 1.55 s median, 3.42 s max
    # sequential and up to 6.5 s under 4-way concurrency. None of these tests
    # exercise the matchers, and that cold import used to sit under their
    # warm-start wait budget (round-1 F1: 12/60 TimeoutError at 4-way).
    monkeypatch.setattr(app_module, "_legacy_gate_matchers", lambda: ())
    # The catalogue chunk reads the configured pair's price row through the
    # catalogue cache; the coordinator tests below exercise its placement and
    # paint gating, never a real catalogue read.
    monkeypatch.setattr(
        first_request_warm, "warm_cold_open_model_catalogue", lambda root, **kwargs: 0
    )


#: Deadlock-guard backstop for the paint-hold tests' loop-side waits. Never the
#: discriminator (the success path waits on an ``asyncio.Event`` the code under
#: test sets); it only fails a run where the awaited thing will never happen.
_WARM_START_BACKSTOP_S = 60.0


@pytest.mark.asyncio
async def test_dispatch_warm_waits_for_deferred_hydration_then_runs_in_order_without_a_click(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No click: dispatch waits the deferred hydration task, then warms in order.

    0.136.25 live receipt (21:49:20 serve move): the dispatch warm used to call
    ``warm_route_contexts`` (whose hydration pass imported the whole route
    graph in one unyielding executor call) and ``warm_cold_open_imports`` (one
    ~0.5 s call). Now it hands the route-module imports to the per-router
    hydration task and runs the cold-open graph one module root per chunk, in
    the same order and after the same work as before.
    """
    _stub_dispatch_side_effects(monkeypatch)
    hydration_release = asyncio.Event()

    async def deferred_hydration() -> None:
        await hydration_release.wait()

    hydration_task = asyncio.create_task(deferred_hydration())
    calls: list[tuple[str, str]] = []

    def recording_dispatch(app: Any, *, cancelled: threading.Event | None = None) -> None:
        calls.append(("dispatch", threading.current_thread().name))

    def recording_import(name: str, *, cancelled: threading.Event | None = None) -> int:
        calls.append((f"import:{name}", threading.current_thread().name))
        return 1

    def recording_catalogue(root: Path, *, cancelled: threading.Event | None = None) -> int:
        calls.append(("catalogue", threading.current_thread().name))
        return 1

    monkeypatch.setattr(first_request_warm, "warm_first_request_dispatch", recording_dispatch)
    monkeypatch.setattr(
        first_request_warm, "cold_open_import_roots", lambda: ("one", "two", "three")
    )
    monkeypatch.setattr(first_request_warm, "warm_cold_open_import", recording_import)
    monkeypatch.setattr(first_request_warm, "warm_cold_open_model_catalogue", recording_catalogue)

    cancelled = threading.Event()
    executors = ServerExecutors()
    task: asyncio.Task[None] | None = None
    try:
        task = asyncio.create_task(
            app_module._first_request_dispatch_warm(
                FastAPI(),
                tmp_path,
                executors,
                cancelled,
                paint_cap=1.0,
                hydration_task=hydration_task,
            )
        )
        await asyncio.sleep(0.05)
        assert calls == [], f"route-context warm ran before hydration finished: {calls}"
        hydration_release.set()
        await asyncio.wait_for(task, 5.0)
        assert [name for name, _ in calls] == [
            "dispatch",
            "import:one",
            "import:two",
            "import:three",
            "catalogue",
        ]
        assert all(thread.startswith("lop-io-bg") for _, thread in calls), calls
    finally:
        hydration_release.set()
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        cancelled.set()
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_a_paint_hold_pauses_the_model_catalogue_chunk(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The catalogue chunk waits the same paint hold as the import roots.

    The catalogue row is the other first-open first: the cold build's first
    parse of the models.dev cache document (~50 ms of the 223 ms cold build).
    A click landing after the roots holds the warm at the catalogue chunk
    boundary instead of queueing behind it; the chunk runs after release.

    THE PRECONDITION IS PINNED, NOT RACED — see the sibling chunk-boundary
    test below for the v0.136.28 gw3 flake this fixture shape caused: the
    chunk stays in flight until the hold is registered on the loop, the hold
    cannot age out (``_YIELD_HOLD_STALE_S`` pinned, as in
    ``test_desktop_open_frame.py``), and the assertion waits on the warm's own
    boundary instead of on a 0.1 s sleep.
    """
    from local_operator.session import transcript_index

    _stub_dispatch_side_effects(monkeypatch)
    monkeypatch.setattr(transcript_index, "_YIELD_HOLD_STALE_S", 600.0)
    loop = asyncio.get_running_loop()
    calls: list[str] = []
    release_box: list[Any] = []
    hold_taken = asyncio.Event()
    alpha_may_finish = threading.Event()
    boundary_held = asyncio.Event()
    real_wait = app_module._wait_for_paint_clear

    async def boundary_spy(max_wait_s: float) -> None:
        # ``calls`` non-empty puts this at the boundary behind a finished chunk;
        # a live hold there is where the warm pauses instead of starting the
        # next chunk. Signal before delegating so the test resumes with the
        # warm parked inside the real wait.
        if calls and transcript_index._young_hold_besides(None):
            boundary_held.set()
        await real_wait(max_wait_s)

    def taking_import(name: str, *, cancelled: threading.Event | None = None) -> int:
        calls.append(name)

        def take_hold() -> None:
            release_box.append(transcript_index.hold_paint(tmp_path, "sess-cold-catalogue-hold"))
            hold_taken.set()

        loop.call_soon_threadsafe(take_hold)
        # Stay in flight until the hold is ON the loop: the chunk's completion
        # is then ordered behind the take_hold callback, so the warm's next
        # boundary check can never race it.
        assert alpha_may_finish.wait(5.0), "test never released the alpha chunk"
        return 1

    def recording_catalogue(root: Path, *, cancelled: threading.Event | None = None) -> int:
        calls.append("catalogue")
        return 1

    monkeypatch.setattr(first_request_warm, "warm_first_request_dispatch", lambda *a, **kw: None)
    monkeypatch.setattr(first_request_warm, "cold_open_import_roots", lambda: ("alpha",))
    monkeypatch.setattr(first_request_warm, "warm_cold_open_import", taking_import)
    monkeypatch.setattr(first_request_warm, "warm_cold_open_model_catalogue", recording_catalogue)
    monkeypatch.setattr(app_module, "_wait_for_paint_clear", boundary_spy)
    cancelled = threading.Event()
    executors = ServerExecutors()
    task: asyncio.Task[None] | None = None
    try:
        task = asyncio.create_task(
            app_module._first_request_dispatch_warm(
                FastAPI(), tmp_path, executors, cancelled, paint_cap=60.0
            )
        )
        await asyncio.wait_for(hold_taken.wait(), _WARM_START_BACKSTOP_S)
        alpha_may_finish.set()
        await asyncio.wait_for(boundary_held.wait(), _WARM_START_BACKSTOP_S)
        assert calls == ["alpha"], f"catalogue chunk ran behind a live paint hold: {calls}"
        assert not task.done()
        release_box[0]()
        await asyncio.wait_for(task, _WARM_START_BACKSTOP_S)
        assert calls == ["alpha", "catalogue"]
    finally:
        alpha_may_finish.set()
        for release in release_box:
            release()
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        cancelled.set()
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_a_paint_hold_pauses_cold_open_chunks_between_module_roots(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pending paint hold pauses the cold-open warm between chunks; bounded.

    0.136.25 live receipt (21:49:20 serve move): ``warm_cold_open_imports`` ran
    the whole ~0.5 s import graph as ONE executor call with no yield, so a click
    landing mid-warm queued behind every remaining module import. Chunked per
    module root behind the existing paint-hold wait, the warm pauses at the
    next chunk boundary while the open holds paint and resumes after release.

    THE PRECONDITION IS PINNED, NOT RACED (v0.136.28 release-push CI flake,
    gw3 shard 9: ``calls == ['alpha', 'beta']``). That fixture registered the
    hold from the chunk's worker thread via ``loop.call_soon_threadsafe`` and
    sampled ``calls`` after a fixed 0.1 s sleep, while the warm's boundary wait
    is bounded by wall-clock constants (``paint_cap`` 2 s; a hold older than
    ``_YIELD_HOLD_STALE_S`` 5 s is not a first frame). On a starved worker
    (CI stop-the-world GC pauses measured at 1 049 ms in that same gw3
    process, xdist GIL contention) the cap can elapse before the sample, the
    warm legitimately starts exactly ONE more chunk (beta), and the next
    boundary then sees the still-live hold and parks - the observed
    signature. Now the chunk does not finish until the hold is registered on
    the loop (happens-before, not queue order), the hold cannot age out, and
    the assertion waits on the warm's own boundary signal rather than a clock.
    """
    from local_operator.session import transcript_index

    _stub_dispatch_side_effects(monkeypatch)
    # Pin the staleness rule so the hold cannot age out under a starved host
    # (the same pin test_desktop_open_frame.py uses for its paint hold).
    monkeypatch.setattr(transcript_index, "_YIELD_HOLD_STALE_S", 600.0)
    loop = asyncio.get_running_loop()
    calls: list[str] = []
    release_box: list[Any] = []
    hold_taken = asyncio.Event()
    alpha_may_finish = threading.Event()
    boundary_held = asyncio.Event()
    real_wait = app_module._wait_for_paint_clear

    async def boundary_spy(max_wait_s: float) -> None:
        # ``calls`` non-empty puts this at the boundary behind a finished chunk;
        # a live hold there is where the warm pauses instead of starting the
        # next chunk. Signal before delegating so the test resumes with the
        # warm parked inside the real wait.
        if calls and transcript_index._young_hold_besides(None):
            boundary_held.set()
        await real_wait(max_wait_s)

    def taking_import(name: str, *, cancelled: threading.Event | None = None) -> int:
        calls.append(name)
        if name == "alpha":

            def take_hold() -> None:
                release_box.append(transcript_index.hold_paint(tmp_path, "sess-cold-warm-hold"))
                hold_taken.set()

            loop.call_soon_threadsafe(take_hold)
            # Stay in flight until the hold is ON the loop: the chunk's
            # completion is then ordered behind the take_hold callback, so the
            # warm's next boundary check can never race it.
            assert alpha_may_finish.wait(5.0), "test never released the alpha chunk"
        return 1

    monkeypatch.setattr(first_request_warm, "warm_first_request_dispatch", lambda *a, **kw: None)
    monkeypatch.setattr(
        first_request_warm, "cold_open_import_roots", lambda: ("alpha", "beta", "gamma")
    )
    monkeypatch.setattr(first_request_warm, "warm_cold_open_import", taking_import)
    monkeypatch.setattr(app_module, "_wait_for_paint_clear", boundary_spy)
    cancelled = threading.Event()
    executors = ServerExecutors()
    task: asyncio.Task[None] | None = None
    try:
        task = asyncio.create_task(
            app_module._first_request_dispatch_warm(
                FastAPI(), tmp_path, executors, cancelled, paint_cap=60.0
            )
        )
        await asyncio.wait_for(hold_taken.wait(), _WARM_START_BACKSTOP_S)
        alpha_may_finish.set()
        await asyncio.wait_for(boundary_held.wait(), _WARM_START_BACKSTOP_S)
        assert calls == ["alpha"], f"cold-open warm ran behind a live paint hold: {calls}"
        assert not task.done()
        release_box[0]()
        await asyncio.wait_for(task, _WARM_START_BACKSTOP_S)
        assert calls == ["alpha", "beta", "gamma"]
    finally:
        alpha_may_finish.set()
        for release in release_box:
            release()
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        cancelled.set()
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_a_click_during_cold_open_warm_is_not_delayed_by_remaining_chunks(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A click landing mid-warm runs on the loop; the warm yields at the boundary.

    0.136.25 live receipt (21:49:20 serve move): the click arrived while the
    cold-open import graph was in flight; the old single executor call held the
    GIL across the whole graph. Chunked, the in-flight chunk finishes, the
    open's paint hold pauses the remaining chunks and the loop serves the
    click meanwhile; the warm resumes when the hold releases.
    """
    from local_operator.session import transcript_index

    _stub_dispatch_side_effects(monkeypatch)
    # The hold is taken synchronously on the loop before the chunk is released,
    # so only the wall-clock bounds are pinned here (v0.136.28 gw3 flake): a
    # starved worker must not age the hold out or run out ``paint_cap`` while
    # the open still holds paint.
    monkeypatch.setattr(transcript_index, "_YIELD_HOLD_STALE_S", 600.0)
    calls: list[str] = []
    chunk_one_entered = threading.Event()
    release_chunk_one = threading.Event()
    loop = asyncio.get_running_loop()

    def blocking_import(name: str, *, cancelled: threading.Event | None = None) -> int:
        calls.append(name)
        if name == "one":
            chunk_one_entered.set()
            assert release_chunk_one.wait(5.0), "test never released the in-flight chunk"
        return 1

    monkeypatch.setattr(first_request_warm, "warm_first_request_dispatch", lambda *a, **kw: None)
    monkeypatch.setattr(
        first_request_warm, "cold_open_import_roots", lambda: ("one", "two", "three")
    )
    monkeypatch.setattr(first_request_warm, "warm_cold_open_import", blocking_import)
    cancelled = threading.Event()
    executors = ServerExecutors()
    task: asyncio.Task[None] | None = None
    release_hold: Any = None
    click_done = asyncio.Event()
    click_task: asyncio.Task[None] | None = None
    try:
        task = asyncio.create_task(
            app_module._first_request_dispatch_warm(
                FastAPI(), tmp_path, executors, cancelled, paint_cap=60.0
            )
        )
        assert await asyncio.to_thread(chunk_one_entered.wait, _WARM_START_BACKSTOP_S)
        # The click arrives mid-chunk: its /events ingress takes the paint hold.
        release_hold = transcript_index.hold_paint(tmp_path, "sess-cold-warm-click")

        async def click() -> None:
            await asyncio.sleep(0.01)
            click_done.set()

        click_task = asyncio.create_task(click())
        loop_at = loop.time()
        release_chunk_one.set()
        # The loop is free while the warm is stalled on the open's hold.
        await asyncio.wait_for(click_done.wait(), timeout=1.0)
        assert loop.time() - loop_at < 1.0
        await asyncio.sleep(0.1)
        assert calls == ["one"], f"remaining chunks ran while the open held paint: {calls}"
        assert not task.done()
        release_hold()
        release_hold = None
        await asyncio.wait_for(task, _WARM_START_BACKSTOP_S)
        assert calls == ["one", "two", "three"]
    finally:
        if release_hold is not None:
            release_hold()
        release_chunk_one.set()
        for pending in (task, click_task):
            if pending is not None and not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
        cancelled.set()
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_a_failing_cold_open_chunk_does_not_abort_the_warm(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chunk that raises is logged and the remaining chunks still run; no hang."""
    _stub_dispatch_side_effects(monkeypatch)
    calls: list[str] = []

    def failing_import(name: str, *, cancelled: threading.Event | None = None) -> int:
        calls.append(name)
        if name == "bad":
            raise RuntimeError("boom")
        return 1

    monkeypatch.setattr(first_request_warm, "warm_first_request_dispatch", lambda *a, **kw: None)
    monkeypatch.setattr(
        first_request_warm, "cold_open_import_roots", lambda: ("one", "bad", "three")
    )
    monkeypatch.setattr(first_request_warm, "warm_cold_open_import", failing_import)
    cancelled = threading.Event()
    executors = ServerExecutors()
    try:
        await asyncio.wait_for(
            app_module._first_request_dispatch_warm(
                FastAPI(), tmp_path, executors, cancelled, paint_cap=1.0
            ),
            timeout=5.0,
        )
        assert calls == ["one", "bad", "three"]
    finally:
        cancelled.set()
        executors.shutdown(wait=True, cancel_futures=True)


# ---------------------------------------------------------------------------
# Phase 23: Pre-READY ready-successor warm-boot gate & post-cutover skip
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prewarm_ready_successor_warms_off_loop_and_coordinator_skips_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_prewarm_ready_successor`` runs read-only warmups off-loop and skips duplicates later."""
    from local_operator import agent_avatar, async_http
    from local_operator.compaction import tokens
    from local_operator.session import catalog as session_catalog

    loop_thread = threading.get_ident()
    seen: list[tuple[str, int]] = []

    async def _noop_resolve(_app: Any) -> Any:
        return SimpleNamespace()

    monkeypatch.setattr(
        app_module, "desktop_settings_intents", SimpleNamespace(resolved_off_loop=_noop_resolve)
    )
    monkeypatch.setattr(
        app_module, "desktop_answer_intents", SimpleNamespace(resolved_off_loop=_noop_resolve)
    )
    monkeypatch.setattr(
        session_catalog,
        "hydrate_binding_cache",
        lambda root: seen.append(("binding_cache", threading.get_ident())),
    )
    monkeypatch.setattr(
        first_request_warm,
        "warm_first_request_dispatch",
        lambda app, cancelled=None: seen.append(("dispatch", threading.get_ident())),
    )
    monkeypatch.setattr(
        app_module,
        "_legacy_gate_matchers",
        lambda: seen.append(("legacy_gate", threading.get_ident())) or (),
    )
    monkeypatch.setattr(first_request_warm, "cold_open_import_roots", lambda: ("root_a", "root_b"))
    monkeypatch.setattr(
        first_request_warm,
        "warm_cold_open_import",
        lambda name, cancelled=None: seen.append((f"cold:{name}", threading.get_ident())) or 1,
    )
    catalogue_allow_network: list[bool] = []
    monkeypatch.setattr(
        first_request_warm,
        "warm_cold_open_model_catalogue",
        lambda root, cancelled=None, allow_network=True: (
            catalogue_allow_network.append(allow_network)
            or seen.append(("model_catalogue", threading.get_ident()))
            or 1
        ),
    )
    monkeypatch.setattr(
        async_http,
        "bundled_ssl_context",
        lambda: seen.append(("ssl", threading.get_ident())),
    )
    monkeypatch.setattr(tokens, "_ENCODING", None)
    monkeypatch.setattr(tokens, "_ENCODING_FAILED", False)
    monkeypatch.setattr(tokens, "has_local_tokenizer_cache", lambda: True)
    monkeypatch.setattr(
        tokens,
        "warm_tokenizer",
        lambda: seen.append(("tokenizer", threading.get_ident())),
    )
    monkeypatch.setattr(
        agent_avatar,
        "agent_index",
        lambda root: seen.append(("agent_avatar", threading.get_ident())) or {},
    )

    executors = ServerExecutors()
    cancelled = threading.Event()
    try:
        done = await app_module._prewarm_ready_successor(
            FastAPI(),
            tmp_path,
            executors,
            boot_hydration_future=None,
            cancelled=cancelled,
            budget_s=5.0,
        )
        assert done == frozenset(
            {
                "binding_cache",
                "dispatch",
                "cold_open_imports",
                "model_catalogue",
                "ssl",
                "tokenizer",
                "agent_avatar",
            }
        )
        assert [step for step, _ in seen] == [
            "binding_cache",
            "dispatch",
            "legacy_gate",
            "cold:root_a",
            "cold:root_b",
            "model_catalogue",
            "ssl",
            "tokenizer",
            "agent_avatar",
        ]
        assert catalogue_allow_network == [False]
        assert all(tid != loop_thread for _, tid in seen), "all pre-READY warmups must run off-loop"

        # Now run _boot_warmup_coordinator with pre_ready_done=done: NONE of the
        # completed warmups (dispatch, tokenizer, agent_avatar) may execute again.
        seen.clear()
        dispatch_invoked: list[bool] = []
        monkeypatch.setattr(
            app_module,
            "_first_request_dispatch_warm",
            lambda *a, **kw: dispatch_invoked.append(True),
        )
        monkeypatch.setattr(app_module, "_invoke_start_index_prewarm", lambda *a, **kw: None)
        from local_operator.bytecode import warm_bytecode_cache_in_background
        from local_operator.library import indexer as lib_indexer
        from local_operator.notifications import items as notif_items

        _ = warm_bytecode_cache_in_background
        monkeypatch.setattr(
            "local_operator.bytecode.warm_bytecode_cache_in_background", lambda: None
        )
        monkeypatch.setattr(notif_items, "warm_shared_project_registry", lambda root: None)
        monkeypatch.setattr(lib_indexer, "is_running", lambda root: True)
        monkeypatch.setattr(lib_indexer, "ensure_started", lambda root: None)

        await asyncio.wait_for(
            app_module._boot_warmup_coordinator(
                FastAPI(),
                tmp_path,
                executors,
                stagger_all=True,
                cancelled=cancelled,
                owned_library_indexer=[None],
                wave1_delay_s=0.0,
                wave2_delay_s=0.0,
                paint_wait_cap_s=0.0,
                handoff_warm_wait_s=0.0,
                pre_ready_done=done,
            ),
            timeout=5.0,
        )
        assert dispatch_invoked == [], "dispatch_warm task must be skipped when all 4 keys are done"
        assert seen == [], f"completed pre-READY warmups ran again post-cutover: {seen}"
    finally:
        cancelled.set()
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_prewarm_ready_successor_respects_budget_and_cancellation_and_leaves_remainder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Budget expiry or cancellation returns promptly and post-cutover finishes unfinished keys."""
    from local_operator import agent_avatar, async_http
    from local_operator.compaction import tokens
    from local_operator.session import catalog as session_catalog

    async def _noop_resolve(_app: Any) -> Any:
        return SimpleNamespace()

    monkeypatch.setattr(
        app_module, "desktop_settings_intents", SimpleNamespace(resolved_off_loop=_noop_resolve)
    )
    monkeypatch.setattr(
        app_module, "desktop_answer_intents", SimpleNamespace(resolved_off_loop=_noop_resolve)
    )

    seen: list[str] = []
    release_slow = threading.Event()

    monkeypatch.setattr(
        session_catalog, "hydrate_binding_cache", lambda root: seen.append("binding_cache")
    )
    monkeypatch.setattr(
        first_request_warm, "warm_threadpool_backend", lambda: seen.append("threadpool")
    )
    monkeypatch.setattr(
        first_request_warm,
        "warm_first_request_dispatch",
        lambda app, cancelled=None: seen.append("dispatch"),
    )
    monkeypatch.setattr(app_module, "_legacy_gate_matchers", lambda: seen.append("gate") or ())
    monkeypatch.setattr(first_request_warm, "cold_open_import_roots", lambda: ("r1", "r2"))

    def _slow_cold_import(name: str, cancelled: threading.Event | None = None) -> int:
        seen.append(f"cold:{name}")
        if name == "r1":
            release_slow.wait(timeout=2.0)
        return 1

    monkeypatch.setattr(first_request_warm, "warm_cold_open_import", _slow_cold_import)
    monkeypatch.setattr(
        first_request_warm,
        "warm_cold_open_model_catalogue",
        lambda root, cancelled=None, allow_network=True: seen.append("model_catalogue") or 1,
    )
    monkeypatch.setattr(async_http, "bundled_ssl_context", lambda: seen.append("ssl"))
    monkeypatch.setattr(tokens, "_ENCODING", None)
    monkeypatch.setattr(tokens, "_ENCODING_FAILED", False)
    monkeypatch.setattr(tokens, "has_local_tokenizer_cache", lambda: True)
    monkeypatch.setattr(tokens, "warm_tokenizer", lambda: seen.append("tokenizer"))
    monkeypatch.setattr(agent_avatar, "agent_index", lambda root: seen.append("agent_avatar") or {})

    executors = ServerExecutors()
    cancelled = threading.Event()
    try:
        # Case A: Tight budget expires inside cold_open_imports -> returns promptly
        # with binding_cache + dispatch done, leaving cold_open_imports and later steps.
        t0 = asyncio.get_running_loop().time()
        partial = await app_module._prewarm_ready_successor(
            FastAPI(),
            tmp_path,
            executors,
            boot_hydration_future=None,
            cancelled=cancelled,
            budget_s=0.08,
        )
        elapsed = asyncio.get_running_loop().time() - t0
        release_slow.set()
        assert elapsed < 1.0, f"prewarm did not stop promptly on budget expiry: {elapsed:.2f}s"
        assert "binding_cache" in partial
        assert "dispatch" in partial
        assert "cold_open_imports" not in partial
        assert "model_catalogue" not in partial
        assert "ssl" not in partial

        # Post-cutover _first_request_dispatch_warm with partial pre_ready_done skips
        # binding_cache + dispatch and finishes only cold_open_imports + model_catalogue.
        seen.clear()
        await asyncio.wait_for(
            app_module._first_request_dispatch_warm(
                FastAPI(),
                tmp_path,
                executors,
                cancelled,
                paint_cap=0.0,
                pre_ready_done=partial,
            ),
            timeout=5.0,
        )
        assert "binding_cache" not in seen
        assert "threadpool" not in seen
        assert "dispatch" not in seen
        assert "gate" not in seen
        assert seen == ["cold:r1", "cold:r2", "model_catalogue"]

        # Case B: Already-cancelled event returns immediately with empty frozenset.
        seen.clear()
        cancelled.set()
        empty = await app_module._prewarm_ready_successor(
            FastAPI(),
            tmp_path,
            executors,
            boot_hydration_future=None,
            cancelled=cancelled,
            budget_s=5.0,
        )
        assert empty == frozenset()
        assert seen == []
    finally:
        release_slow.set()
        cancelled.set()
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_prewarm_ready_successor_model_catalogue_is_strictly_read_only_and_zero_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-2a regression: pre-READY catalogue warm never fetches, writes, or spawns SWR threads.

    On a missing or stale models.dev cache, ``_prewarm_ready_successor`` must
    skip network/writes/threads without consuming ``budget_s`` and omit
    ``"model_catalogue"`` from ``pre_ready_done`` so post-cutover handles it.
    On a fresh local cache, it warms in-memory and marks ``"model_catalogue"`` done.
    """
    import time as time_mod

    from local_operator import agent_avatar, async_http
    from local_operator.compaction import tokens
    from local_operator.model import catalogue, prices
    from local_operator.session import catalog as session_catalog

    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "config.yml").write_text(
        "values:\n  hosting: openai\n  model_name: gpt-5\n", encoding="utf-8"
    )
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    async def _noop_resolve(_app: Any) -> Any:
        return SimpleNamespace()

    monkeypatch.setattr(
        app_module, "desktop_settings_intents", SimpleNamespace(resolved_off_loop=_noop_resolve)
    )
    monkeypatch.setattr(
        app_module, "desktop_answer_intents", SimpleNamespace(resolved_off_loop=_noop_resolve)
    )
    monkeypatch.setattr(session_catalog, "hydrate_binding_cache", lambda root: 0)
    monkeypatch.setattr(first_request_warm, "warm_first_request_dispatch", lambda *a, **kw: None)
    monkeypatch.setattr(app_module, "_legacy_gate_matchers", lambda: ())
    monkeypatch.setattr(first_request_warm, "cold_open_import_roots", lambda: ())
    monkeypatch.setattr(async_http, "bundled_ssl_context", lambda: None)
    monkeypatch.setattr(tokens, "_ENCODING", object())
    monkeypatch.setattr(agent_avatar, "agent_index", lambda root: {})

    # Pin catalogue cache dir and fail loudly on ANY network/write/revalidation attempt.
    monkeypatch.setattr(catalogue, "default_cache_dir", lambda: cache_dir)
    monkeypatch.setattr(
        prices, "_fetch", lambda *a, **kw: pytest.fail("pre-READY called prices._fetch")
    )
    monkeypatch.setattr(
        catalogue,
        "_schedule_revalidate",
        lambda *a, **kw: pytest.fail("pre-READY spawned revalidation thread"),
    )
    monkeypatch.setattr(
        catalogue,
        "_write_cache",
        lambda *a, **kw: pytest.fail("pre-READY wrote catalogue cache file"),
    )
    monkeypatch.setattr(
        httpx, "get", lambda *a, **kw: pytest.fail("pre-READY made outbound httpx.get")
    )

    cfg_before = sorted(p.relative_to(cfg_dir).as_posix() for p in cfg_dir.rglob("*"))
    executors = ServerExecutors()
    cancelled = threading.Event()
    try:
        # 1. Missing/cold cache: zero network, zero writes, leaves model_catalogue undone,
        #    while subsequent ssl/tokenizer/agent_avatar still complete rapidly.
        done_missing = await app_module._prewarm_ready_successor(
            FastAPI(),
            cfg_dir,
            executors,
            boot_hydration_future=None,
            cancelled=cancelled,
            budget_s=5.0,
        )
        assert "model_catalogue" not in done_missing
        assert {"ssl", "tokenizer", "agent_avatar"} <= done_missing
        assert list(cache_dir.iterdir()) == []
        assert sorted(p.relative_to(cfg_dir).as_posix() for p in cfg_dir.rglob("*")) == cfg_before

        # 2. Stale cache (past SOFT_TTL_S): still read-only & omitted from pre_ready_done.
        cache_file = cache_dir / f"{prices.PRICE_CATALOGUE_KEY}.json"
        doc_payload = {
            "capture": 5,
            "etag": None,
            "providers": {
                "openai": {
                    "gpt-5": {
                        "name": "GPT-5",
                        "cost": {"input": 1.25, "output": 10.0, "cache_read": 0.125},
                        "limit": {"context": 400000, "output": 128000},
                    }
                }
            },
        }
        cache_file.write_text(
            json.dumps(
                {
                    "fetched_at": time_mod.time() - catalogue.SOFT_TTL_S - 60.0,
                    "payload": doc_payload,
                }
            ),
            encoding="utf-8",
        )
        done_stale = await app_module._prewarm_ready_successor(
            FastAPI(),
            cfg_dir,
            executors,
            boot_hydration_future=None,
            cancelled=cancelled,
            budget_s=5.0,
        )
        assert "model_catalogue" not in done_stale
        assert {"ssl", "tokenizer", "agent_avatar"} <= done_stale

        # 3. Fresh cache (< SOFT_TTL_S) with priced configured model: warms in-memory
        #    with zero network/writes and marks "model_catalogue" done.
        cache_file.write_text(
            json.dumps({"fetched_at": time_mod.time(), "payload": doc_payload}),
            encoding="utf-8",
        )
        done_fresh = await app_module._prewarm_ready_successor(
            FastAPI(),
            cfg_dir,
            executors,
            boot_hydration_future=None,
            cancelled=cancelled,
            budget_s=5.0,
        )
        assert "model_catalogue" in done_fresh
        assert sorted(p.relative_to(cfg_dir).as_posix() for p in cfg_dir.rglob("*")) == cfg_before
    finally:
        cancelled.set()
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_prewarm_ready_successor_tokenizer_is_strictly_zero_network_when_uncached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-2b regression: pre-READY tokenizer warm skips uncached/corrupt tiktoken assets."""
    import hashlib

    from local_operator import agent_avatar, async_http
    from local_operator.compaction import tokens
    from local_operator.session import catalog as session_catalog

    async def _noop_resolve(_app: Any) -> Any:
        return SimpleNamespace()

    monkeypatch.setattr(
        app_module, "desktop_settings_intents", SimpleNamespace(resolved_off_loop=_noop_resolve)
    )
    monkeypatch.setattr(
        app_module, "desktop_answer_intents", SimpleNamespace(resolved_off_loop=_noop_resolve)
    )
    monkeypatch.setattr(session_catalog, "hydrate_binding_cache", lambda root: 0)
    monkeypatch.setattr(first_request_warm, "warm_first_request_dispatch", lambda *a, **kw: None)
    monkeypatch.setattr(app_module, "_legacy_gate_matchers", lambda: ())
    monkeypatch.setattr(first_request_warm, "cold_open_import_roots", lambda: ())
    monkeypatch.setattr(first_request_warm, "warm_cold_open_model_catalogue", lambda *a, **kw: 0)
    monkeypatch.setattr(async_http, "bundled_ssl_context", lambda: None)
    monkeypatch.setattr(agent_avatar, "agent_index", lambda root: {})
    monkeypatch.setattr(tokens, "_ENCODING", None)
    monkeypatch.setattr(tokens, "_ENCODING_FAILED", False)
    monkeypatch.delenv("DATA_GYM_CACHE_DIR", raising=False)

    empty_cache = tmp_path / "empty-tiktoken"
    empty_cache.mkdir()
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(empty_cache))
    monkeypatch.setattr(
        tokens,
        "warm_tokenizer",
        lambda: pytest.fail("pre-READY called warm_tokenizer without a verified local cache"),
    )

    executors = ServerExecutors()
    cancelled = threading.Event()
    try:
        # 1. Missing cache file -> zero network, zero writes, omitted from pre_ready_done.
        assert tokens.has_local_tokenizer_cache() is False
        done_missing = await app_module._prewarm_ready_successor(
            FastAPI(),
            tmp_path,
            executors,
            boot_hydration_future=None,
            cancelled=cancelled,
            budget_s=5.0,
        )
        assert "tokenizer" not in done_missing
        assert list(empty_cache.iterdir()) == []

        # 2. Corrupt cache file (wrong SHA256) -> still skipped, never deletes or fetches.
        cache_key = hashlib.sha1(tokens._CL100K_BLOBPATH.encode("utf-8")).hexdigest()
        bad_file = empty_cache / cache_key
        bad_file.write_bytes(b"corrupted-bpe-ranks")
        assert tokens.has_local_tokenizer_cache() is False
        done_corrupt = await app_module._prewarm_ready_successor(
            FastAPI(),
            tmp_path,
            executors,
            boot_hydration_future=None,
            cancelled=cancelled,
            budget_s=5.0,
        )
        assert "tokenizer" not in done_corrupt
        assert bad_file.read_bytes() == b"corrupted-bpe-ranks"

        # 3. Caching disabled (TIKTOKEN_CACHE_DIR="") -> returns False (would hit network).
        monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "")
        assert tokens.has_local_tokenizer_cache() is False

        # 4. Verified local cache present -> calls warm_tokenizer and marks "tokenizer" done.
        warmed: list[bool] = []
        monkeypatch.setattr(tokens, "has_local_tokenizer_cache", lambda: True)
        monkeypatch.setattr(tokens, "warm_tokenizer", lambda: warmed.append(True))
        done_cached = await app_module._prewarm_ready_successor(
            FastAPI(),
            tmp_path,
            executors,
            boot_hydration_future=None,
            cancelled=cancelled,
            budget_s=5.0,
        )
        assert warmed == [True]
        assert "tokenizer" in done_cached
    finally:
        cancelled.set()
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_prewarm_cold_open_imports_does_not_mark_done_when_deadline_expires_on_final_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR-4 regression: deadline expiry on final root must not mark cold_open_imports done."""
    from local_operator.session import catalog as session_catalog

    async def _noop_resolve(_app: Any) -> Any:
        return SimpleNamespace()

    monkeypatch.setattr(
        app_module, "desktop_settings_intents", SimpleNamespace(resolved_off_loop=_noop_resolve)
    )
    monkeypatch.setattr(
        app_module, "desktop_answer_intents", SimpleNamespace(resolved_off_loop=_noop_resolve)
    )
    monkeypatch.setattr(session_catalog, "hydrate_binding_cache", lambda root: 0)
    monkeypatch.setattr(first_request_warm, "warm_first_request_dispatch", lambda *a, **kw: None)
    monkeypatch.setattr(app_module, "_legacy_gate_matchers", lambda: ())
    monkeypatch.setattr(
        first_request_warm, "cold_open_import_roots", lambda: ("root_1", "root_final")
    )

    clock = [100.0]
    monkeypatch.setattr(app_module.time, "monotonic", lambda: clock[0])

    def _expiring_import(name: str, *, cancelled: threading.Event | None = None) -> int:
        if name == "root_final":
            # Expire deadline right as the final root runs so stop_event fires.
            clock[0] = 200.0
            if cancelled is not None and cancelled.is_set():
                return 0
        return 1

    monkeypatch.setattr(first_request_warm, "warm_cold_open_import", _expiring_import)

    executors = ServerExecutors()
    cancelled = threading.Event()
    try:
        done = await app_module._prewarm_ready_successor(
            FastAPI(),
            tmp_path,
            executors,
            boot_hydration_future=None,
            cancelled=cancelled,
            budget_s=5.0,
        )
        assert "binding_cache" in done
        assert "dispatch" in done
        assert "cold_open_imports" not in done
    finally:
        cancelled.set()
        executors.shutdown(wait=True, cancel_futures=True)
