"""
FastAPI server implementation for Local Operator API.

Provides REST endpoints for interacting with the Local Operator agent
through HTTP requests instead of CLI.
"""

import asyncio
import inspect
import logging
import os
import secrets
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache, partial
from importlib.metadata import version
from pathlib import Path
from re import Pattern
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders
from starlette.requests import Request
from starlette.routing import compile_path
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from local_operator import buildwatch
from local_operator.agents import AgentRegistry
from local_operator.config import ConfigManager
from local_operator.console import VerbosityLevel
from local_operator.env import get_env_config
from local_operator.helpers import setup_cross_platform_environment
from local_operator.jobs import JobManager
from local_operator.logger import get_logger, quiet_wire_clients
from local_operator.scheduler_service import SchedulerService
from local_operator.serve_logging import ServeLogHandler, configure_serve_logging
from local_operator.server import early_paint_hold, interaction_timing
from local_operator.server import loop_watchdog as serve_loop_watchdog
from local_operator.server import registry as serve_registry
from local_operator.server import reload as serve_reload
from local_operator.server import retire as serve_retire
from local_operator.server.desktop import (
    desktop_posture,
    request_own_origins,
    require_desktop,
    standalone_write_admitted,
)

# ROUTE MODULES ARE IMPORTED ON FIRST RESOLUTION, NOT HERE.
#
# These 63 ``server.routes.*`` modules were 1.41-1.50 s CPU of this module's
# ~1.9 s import (75-80 %; ``routes.desktop_sessions`` alone ~0.55 s, because
# nearly every desktop router imports its helpers) while ``import
# local_operator.server.app`` needs none of them: the app object, the include
# calls and the middleware are ~3 ms. Each router is included through
# ``include_lazy_router`` (``utils.lazy_routes``): the app records the same
# include context, and the module is imported by the boot hydration thread the
# lifespan starts (``hydrate_lazy_routers``, first thing in setup), by the
# first-request warm on the background lane, or — if a request beats both — by
# the matcher that walks its router, synchronously on the event loop (the
# import cost the eager import used to pay at boot). The six names below are
# the modules ``app.py`` itself calls into outside their include site (the
# lifespan arms ``desktop_sessions``' handoff prewarm, resumes the intent
# appliers, drains the tunnel/approval services); ``lazy_route_module`` keeps
# those call sites unchanged, and every awaited one resolves the module with
# ``resolved_off_loop`` so the import never runs on the event-loop thread.
from local_operator.server.utils import local_tokens
from local_operator.server.utils.event_broker import EventBroker
from local_operator.server.utils.executors import (
    ServerExecutors,
    run_background,
    run_mesh,
)
from local_operator.server.utils.lazy_routes import (
    hydrate_lazy_router,
    hydrate_lazy_routers,
    include_lazy_router,
    iter_lazy_routers,
    lazy_route_module,
)
from local_operator.server.utils.static_roots import (
    host_is_acceptable,
    is_static_path,
    response_policy,
)

# Annotating the lifespan's record publisher (`None` on a boot that was not
# announced) needs the shared publisher's type. Zero runtime cost where it
# matters: `server/registry.py` imports this module anyway, so it is already in
# `sys.modules` by the time anything here runs.
from local_operator.session.runtime import registry as session_registry
from local_operator.session.runtime.types import PREWARM_HANDOFF_FILENAME
from local_operator.types import OperatorType

# NO logging configuration at import. Logging configuration REPLACES the
# root logger's handlers, so calling it here made merely importing this module
# — which `generate_openapi`, the test suite's collection phase and any
# tooling that wants `app.openapi()` all do — reconfigure logging for the whole
# process. That is the same import side effect `helpers.py` was stripped of,
# and it leaked a stderr handler across the test session. The server's entry
# point is `lifespan`, which uvicorn runs on startup and nothing else runs at
# all, so the call lives there.

logger = get_logger("local_operator.server")

# The route modules ``app.py`` calls into outside their include site, resolved
# on first attribute access (see the block above).
desktop_approvals = lazy_route_module("desktop_approvals")
desktop_answer_intents = lazy_route_module("desktop_answer_intents")
desktop_imports = lazy_route_module("desktop_imports")
desktop_sessions = lazy_route_module("desktop_sessions")
desktop_settings_intents = lazy_route_module("desktop_settings_intents")
desktop_tunnel_setup = lazy_route_module("desktop_tunnel_setup")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # A serving process is a control plane: the event loop must get GIL turns
    # between worker rows so /health, message admission and answer touches stay
    # responsive under a burst. This wrapper is reached by BOTH the normal
    # serve process and a --reload child (which imports the app directly), so
    # it owns the tuning rather than _serve_command doing it once. Idempotent.
    from local_operator.gil_tuning import tune_interactive_switch_interval

    tune_interactive_switch_interval()

    # CLI serve already owns the sink; embedded/reloader starts own one here.
    # Repeat routing after uvicorn config has installed its named handlers.
    existing = any(
        isinstance(h, ServeLogHandler) and not h.stopped for h in logging.getLogger().handlers
    )
    handler = configure_serve_logging()
    try:
        async with _lifespan(app):
            yield
    finally:
        # Defense-in-depth: if ``_lifespan`` raised before reaching its own
        # ``finally:`` block, still restore the loop's default executor and
        # reap ``lop-io-default`` threads.
        dangling = getattr(app.state, "default_executor", None)
        if isinstance(dangling, ThreadPoolExecutor):
            prior = getattr(app.state, "_prior_default_executor", None)
            try:
                cur_loop = asyncio.get_running_loop()
                if getattr(cur_loop, "_default_executor", None) is dangling:
                    if isinstance(prior, ThreadPoolExecutor):
                        cur_loop.set_default_executor(prior)
                    else:
                        cur_loop._default_executor = None  # type: ignore[attr-defined]
            except RuntimeError:
                pass
            try:
                dangling.shutdown(wait=True, cancel_futures=True)
            except Exception:  # noqa: BLE001 — teardown of executors never raises
                logger.debug("default fallback executor shutdown failed", exc_info=True)
            app.state.default_executor = None
            app.state._prior_default_executor = None
        if not existing:
            handler.close()


#: Initial yield before Wave 1 boot warmups run on an announced daemon so
#: first sidebar and ``/events`` requests get an uncontested GIL.
_BOOT_WAVE1_DELAY_S = 0.25

#: Delay between Wave 1 (project registry, tokenizer) and Wave 2 (bytecode
#: cache, transcript/model index prewarm, library indexer) boot warmups.
_BOOT_WAVE2_DELAY_S = 1.5

#: Upper bound on waiting for an active first-paint hold before proceeding with
#: deferred boot warmups so a leaked or long-lived hold never stalls them forever.
_BOOT_PAINT_WAIT_CAP_S = 2.0


async def _wait_for_paint_clear(max_wait_s: float) -> None:
    """Wait until active first-paint holds clear or ``max_wait_s`` elapses.

    Event-driven via ``transcript_index._PAINT_RELEASED`` for holds owned by
    the running loop, bounded by ``max_wait_s`` and ``_YIELD_HOLD_STALE_S``.
    """
    if max_wait_s <= 0:
        return
    try:
        from local_operator.session import transcript_index
    except Exception:  # noqa: BLE001 — warmup coordination never fails the daemon
        return

    deadline = time.monotonic() + max_wait_s
    loop = asyncio.get_running_loop()
    while transcript_index._young_hold_besides(None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        waiters = [
            event
            for event_loop, event in list(transcript_index._PAINT_RELEASED.values())
            if event_loop is loop and not event.is_set()
        ]
        if waiters:
            tasks = [asyncio.create_task(ev.wait()) for ev in waiters]
            try:
                await asyncio.wait(tasks, timeout=min(remaining, 0.25))
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        else:
            await asyncio.sleep(min(remaining, 0.05))


def _invoke_start_index_prewarm(config_dir: Path, executors: ServerExecutors) -> None:
    """Invoke ``start_index_prewarm``, passing ``executors`` when supported."""
    import inspect

    from local_operator.session.index_prewarm import start_index_prewarm

    params = inspect.signature(start_index_prewarm).parameters
    if "executors" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        start_index_prewarm(config_dir, executors=executors)  # type: ignore[call-arg]
    else:
        start_index_prewarm(config_dir)


def _release_armed_standby_warm() -> None:
    """Start the daemon standby warm ``lop serve`` armed, once; never raises.

    Called after the boot coordinator's first-paint gate, and again from its
    failure handler: an exception before that gate must not leave the daemon
    without a spare for its whole lifetime (``_boot_warmup_coordinator``
    swallows such failures as best-effort). Idempotent — ``standby`` clears
    its armed flag on the first call and starting it twice is a no-op.
    """
    try:
        from local_operator.session.runtime import standby

        standby.start_armed_warming()
    except Exception:  # noqa: BLE001 — a warm-up must never be the failure
        logger.debug("standby warm could not start", exc_info=True)


async def _warm_chunk(executors: ServerExecutors, step: Callable[[], Any], label: str) -> None:
    """Run one boot-warm chunk on the background lane; never raises.

    WHY CHUNKS (0.136.25 live receipt, 21:49:20 serve move). The cold-open
    import graph (~0.5 s CPU) and the lazy-route hydration graph (~1.3-1.5 s)
    each ran as ONE executor call, so a desktop open landing mid-warm queued
    behind every remaining module/router import for the one GIL: the 121.9 ms
    by which ``facade_ms`` (740.6) exceeded ``birth_await + cold`` (618.7) was
    event-loop turn latency racing that boot burst. Driving the same imports
    one module root / one router per chunk lets the async caller place
    ``_wait_for_paint_clear`` between them. A chunk failure is logged and the
    caller's loop continues, as the single-call passes treated one bad module.
    """
    try:
        await asyncio.get_running_loop().run_in_executor(executors.background, step)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 — a warm-up must never be the failure
        logger.debug("%s boot-warm chunk failed", label, exc_info=True)


#: Wall-clock budget for pure read-only in-memory warmups executed by a ready
#: successor BEFORE signalling ``READY`` (while the incumbent stays 100% open
#: inside ``HANDOFF_READY_TIMEOUT_S = 45.0s``). Keeps cold-open imports, route
#: dispatch caches, SSL context, tokenizer, model catalogue, binding cache, and
#: agent avatars off the post-cutover reconnect window without stalling ``READY``
#: under heavy host load.
READY_SUCCESSOR_PREWARM_BUDGET_S: float = 8.0

#: Warmup keys covered by ``_first_request_dispatch_warm``. When all four ran
#: cleanly before ``READY``, ``_boot_warmup_coordinator`` skips creating the
#: post-cutover ``dispatch_warm`` task altogether.
_DISPATCH_WARM_KEYS: frozenset[str] = frozenset(
    {"binding_cache", "dispatch", "cold_open_imports", "model_catalogue"}
)


class _PrewarmStopEvent(threading.Event):
    """Co-operative stop signal combining shutdown cancellation, timeout, and deadline."""

    def __init__(self, parent: threading.Event, deadline: float) -> None:
        super().__init__()
        self._parent = parent
        self._deadline = deadline

    def is_set(self) -> bool:
        return super().is_set() or self._parent.is_set() or time.monotonic() >= self._deadline


def _consume_late_future_exception(done_fut: asyncio.Future[Any]) -> None:
    """Silence unretrieved-exception warnings if a shielded timed-out step fails later."""
    if not done_fut.cancelled():
        try:
            done_fut.exception()
        except Exception:  # noqa: BLE001 — late best-effort warm failure
            pass


async def _prewarm_ready_successor(
    app: FastAPI,
    config_dir: Path,
    executors: ServerExecutors,
    *,
    boot_hydration_future: asyncio.Future[Any] | None,
    cancelled: threading.Event,
    budget_s: float = READY_SUCCESSOR_PREWARM_BUDGET_S,
) -> frozenset[str]:
    """Run pure read-only in-memory warmups BEFORE signalling ``READY``.

    While a ready successor warms up, the incumbent remains 100% open and
    serving (zero 503s). Running these read-only, zero-write warmups here moves
    ~1.2 s of cold imports and in-memory cache hydration out of the post-cutover
    window where Desktop reconnects and opens the active conversation.

    Returns the set of warmup keys completed cleanly so post-cutover
    ``_start_post_commit_side_services`` / ``_boot_warmup_coordinator`` skip
    duplicate work while finishing any steps skipped on cancellation or budget
    expiry. Never writes to disk, never touches scheduler/hub/serve-record
    state, and never fails startup.
    """
    budget = max(0.0, float(budget_s))
    if budget <= 0.0 or cancelled.is_set():
        return frozenset()

    loop = asyncio.get_running_loop()
    deadline = time.monotonic() + budget
    stop_event = _PrewarmStopEvent(cancelled, deadline)
    done: set[str] = set()

    async def _run_bounded(step: Callable[[], bool], label: str) -> bool:
        if cancelled.is_set():
            return False
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            stop_event.set()
            return False
        fut = loop.run_in_executor(executors.background, step)
        try:
            completed = await asyncio.wait_for(asyncio.shield(fut), timeout=remaining)
        except asyncio.TimeoutError:
            stop_event.set()
            fut.add_done_callback(_consume_late_future_exception)
            logger.debug("ready-successor pre-READY warm timed out during %s", label)
            return False
        except asyncio.CancelledError:
            stop_event.set()
            fut.add_done_callback(_consume_late_future_exception)
            raise
        except Exception:  # noqa: BLE001 — pre-READY warmups are strictly best-effort
            logger.debug("ready-successor pre-READY warm failed during %s", label, exc_info=True)
            return False
        return bool(completed) and not cancelled.is_set()

    # 1. Wait for lazy route hydration already running on ``executors.background``.
    if boot_hydration_future is not None and not boot_hydration_future.done():
        remaining = deadline - time.monotonic()
        if remaining > 0.0 and not cancelled.is_set():
            try:
                await asyncio.wait_for(
                    asyncio.shield(boot_hydration_future),
                    timeout=min(5.0, remaining),
                )
            except asyncio.TimeoutError:
                logger.debug("ready-successor pre-READY hydration wait timed out")
            except asyncio.CancelledError:
                stop_event.set()
                raise
            except Exception:  # noqa: BLE001 — best-effort prewarm
                logger.debug("ready-successor pre-READY hydration failed", exc_info=True)

    # 2. Resolve intent route modules and pre-import post-commit side-service
    #    modules off the event loop so cutover pays zero module imports.
    for lazy_mod, label in (
        (desktop_settings_intents, "desktop-settings-intents"),
        (desktop_answer_intents, "desktop-answer-intents"),
    ):
        if cancelled.is_set():
            return frozenset(done)
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            stop_event.set()
            return frozenset(done)
        resolve_task = asyncio.create_task(lazy_mod.resolved_off_loop(app))
        try:
            await asyncio.wait_for(asyncio.shield(resolve_task), timeout=remaining)
        except asyncio.TimeoutError:
            stop_event.set()
            resolve_task.add_done_callback(_consume_late_future_exception)
            logger.debug("ready-successor pre-READY resolve timed out during %s", label)
            return frozenset(done)
        except asyncio.CancelledError:
            stop_event.set()
            if not resolve_task.done():
                resolve_task.cancel()
                await asyncio.gather(resolve_task, return_exceptions=True)
            raise
        except Exception:  # noqa: BLE001 — pre-import is strictly best-effort
            logger.debug("ready-successor pre-READY resolve failed during %s", label, exc_info=True)

    def _import_post_commit_modules() -> bool:
        if stop_event.is_set():
            return False
        from local_operator import async_http as _pre_async_http  # noqa: F401
        from local_operator import procstate as _pre_procstate  # noqa: F401
        from local_operator import update as _pre_update  # noqa: F401
        from local_operator.asks import orphans as _pre_orphans  # noqa: F401
        from local_operator.guard import producers as _pre_guard  # noqa: F401
        from local_operator.hub_org import enrol as _pre_hub_org  # noqa: F401
        from local_operator.network import pairing_attest as _pre_pairing  # noqa: F401
        from local_operator.notifications import (  # noqa: F401
            remote_attention as _pre_remote_att,
        )
        from local_operator.session import cleanup as _pre_cleanup  # noqa: F401
        from local_operator.team_bridge import http_pool as _pre_http_pool  # noqa: F401

        return not cancelled.is_set()

    await _run_bounded(_import_post_commit_modules, "post-commit-imports")
    if stop_event.is_set():
        return frozenset(done)

    # 3. Binding cache hydration (read-only).
    def _warm_binding_cache() -> bool:
        if stop_event.is_set():
            return False
        from local_operator.session import catalog as session_catalog

        hydrate = getattr(session_catalog, "hydrate_binding_cache", None)
        if callable(hydrate):
            hydrate(config_dir)
        return not cancelled.is_set()

    if await _run_bounded(_warm_binding_cache, "binding-cache"):
        done.add("binding_cache")
    if stop_event.is_set():
        return frozenset(done)

    # 4. First-request dispatch caches + legacy managed-mode gate matchers.
    def _warm_dispatch() -> bool:
        if stop_event.is_set():
            return False
        from local_operator.server.utils.first_request_warm import (
            warm_first_request_dispatch,
        )

        warm_first_request_dispatch(app, cancelled=stop_event)
        if stop_event.is_set():
            return False
        _legacy_gate_matchers()
        return not cancelled.is_set()

    if await _run_bounded(_warm_dispatch, "dispatch"):
        done.add("dispatch")
    if stop_event.is_set():
        return frozenset(done)

    # 5. Cold-open import graph (checked between roots so tight budgets stop promptly).
    def _warm_cold_open_imports() -> bool:
        from local_operator.server.utils import first_request_warm as warm_module

        roots = warm_module.cold_open_import_roots()
        completed = 0
        for name in roots:
            if stop_event.is_set():
                return False
            landed = warm_module.warm_cold_open_import(name, cancelled=stop_event)
            if stop_event.is_set() and not landed:
                return False
            completed += 1
        return completed == len(roots) and not stop_event.is_set()

    if await _run_bounded(_warm_cold_open_imports, "cold-open-imports"):
        done.add("cold_open_imports")
    if stop_event.is_set():
        return frozenset(done)

    # 6. Configured model catalogue row (strictly read-only / zero-network pre-READY).
    def _warm_model_catalogue() -> bool:
        if stop_event.is_set():
            return False
        from local_operator.server.utils import first_request_warm as warm_module

        landed = warm_module.warm_cold_open_model_catalogue(
            config_dir, cancelled=stop_event, allow_network=False
        )
        return bool(landed) and not stop_event.is_set()

    if await _run_bounded(_warm_model_catalogue, "model-catalogue"):
        done.add("model_catalogue")
    if stop_event.is_set():
        return frozenset(done)

    # 7. Bundled SSL context.
    def _warm_ssl() -> bool:
        if stop_event.is_set():
            return False
        from local_operator.async_http import bundled_ssl_context

        bundled_ssl_context()
        return not cancelled.is_set()

    if await _run_bounded(_warm_ssl, "ssl"):
        done.add("ssl")
    if stop_event.is_set():
        return frozenset(done)

    # 8. Tokenizer encoding (strictly local verified cache only; zero network pre-READY).
    def _warm_tokenizer() -> bool:
        if stop_event.is_set():
            return False
        from local_operator.compaction import tokens

        if getattr(tokens, "_ENCODING", None) is not None:
            return not stop_event.is_set()
        if getattr(tokens, "_ENCODING_FAILED", False):
            return False
        if not tokens.has_local_tokenizer_cache():
            return False
        tokens.warm_tokenizer()
        return not stop_event.is_set()

    if await _run_bounded(_warm_tokenizer, "tokenizer"):
        done.add("tokenizer")
    if stop_event.is_set():
        return frozenset(done)

    # 9. Agent avatar index.
    def _warm_agent_avatar() -> bool:
        if stop_event.is_set():
            return False
        from local_operator import agent_avatar

        agent_avatar.agent_index(config_dir)
        return not cancelled.is_set()

    if await _run_bounded(_warm_agent_avatar, "agent-avatar"):
        done.add("agent_avatar")

    return frozenset(done)


async def _first_request_dispatch_warm(
    app: FastAPI,
    config_dir: Path,
    executors: ServerExecutors,
    cancelled: threading.Event,
    *,
    paint_cap: float,
    hydration_task: asyncio.Task[Any] | None = None,
    pre_ready_done: frozenset[str] = frozenset(),
) -> None:
    """Warm the first post-boot request's dispatch state, chunked and paint-aware.

    Previously one synchronous executor job (``hydrate_binding_cache`` ->
    ``warm_first_request_dispatch`` -> ``_legacy_gate_matchers`` ->
    ``warm_cold_open_imports``), started after the serve-move handoff warm
    settled. The import graphs in it (lazy-route hydration inside
    ``warm_route_contexts`` ~1.3-1.5 s, cold-open imports ~0.5 s) never
    yielded, so a click landing mid-warm sat behind them for the one GIL
    (0.136.25 live receipt, 21:49:20: the 121.9 ms by which ``facade_ms``
    740.6 exceeded ``birth_await + cold`` 618.7 was event-loop turn latency
    racing that burst). Now:

    * binding-cache hydrate + anyio threadpool backend run first, on the
      background lane (unchanged — they are what an early click needs);
    * the deferred hydration task (``_hydrate_lazy_routes_after_handoff_warm``)
      owns the route-module imports, one router per chunk — awaited here so
      the route-context pass finds every route table without re-importing the
      graph in one unyielding call;
    * route contexts + legacy gate matchers on the background lane;
    * the cold-open graph one module root per chunk, each behind the
      first-paint-hold wait, so a click pauses the remaining imports and they
      resume after release.

    Same order, same gates, same modules as before; a failing chunk is logged
    and the rest still run.
    """

    need_binding = "binding_cache" not in pre_ready_done
    need_dispatch = "dispatch" not in pre_ready_done

    def _warm_binding_cache_and_threadpool() -> None:
        if cancelled.is_set():
            return
        if need_binding:
            try:
                from local_operator.session import catalog as session_catalog

                hydrate = getattr(session_catalog, "hydrate_binding_cache", None)
                if callable(hydrate):
                    hydrate(config_dir)
            except Exception:  # noqa: BLE001 — a warm-up must never be the failure
                logger.debug("binding cache hydrate unavailable at startup", exc_info=True)
        if need_dispatch:
            try:
                from local_operator.server.utils.first_request_warm import (
                    warm_threadpool_backend,
                )

                warm_threadpool_backend()
            except Exception:  # noqa: BLE001 — a warm-up must never be the failure
                logger.debug("threadpool backend warm unavailable at startup", exc_info=True)

    try:
        if need_binding or need_dispatch:
            await _warm_chunk(executors, _warm_binding_cache_and_threadpool, "binding-cache")
        if cancelled.is_set():
            return
        if need_dispatch:
            if hydration_task is not None and not hydration_task.done():
                try:
                    await asyncio.shield(hydration_task)
                except asyncio.CancelledError:
                    if not hydration_task.cancelled():
                        # THIS task was cancelled (shutdown), not the hydration task.
                        raise
                    # The hydration task was cancelled on its own: the route-context
                    # pass below still runs (it hydrates any router left unresolved
                    # exactly as before).
                except Exception:  # noqa: BLE001 — a warm-up must never be the failure
                    logger.debug("lazy route hydration task failed at boot", exc_info=True)
            if cancelled.is_set():
                return

            def _warm_route_contexts_and_gate() -> None:
                if cancelled.is_set():
                    return
                try:
                    from local_operator.server.utils.first_request_warm import (
                        warm_first_request_dispatch,
                    )

                    warm_first_request_dispatch(app, cancelled=cancelled)
                    # The legacy managed-mode gate compiles its matchers FROM THE
                    # ROUTER, and the route modules resolve lazily
                    # (``utils.lazy_routes``): the dispatch warm above drains the
                    # hydration of every one of them first (the boot hydration task
                    # already has). Build the matchers HERE, on the boot thread, so
                    # the first gated request reads a cached table instead of
                    # compiling (and, if anything was missed, importing) on the
                    # event loop.
                    if not cancelled.is_set():
                        try:
                            _legacy_gate_matchers()
                        except Exception:  # noqa: BLE001 — a warm-up must never be the failure
                            logger.debug(
                                "legacy gate matchers warm unavailable at startup", exc_info=True
                            )
                except Exception:  # noqa: BLE001 — a warm-up must never be the failure
                    logger.debug(
                        "first-request dispatch warm unavailable at startup", exc_info=True
                    )

            await _warm_chunk(executors, _warm_route_contexts_and_gate, "dispatch")

        # The cold-open import graph too: one module root per chunk, each behind
        # the first-paint-hold wait, so a click pauses the remaining imports at
        # the next module boundary instead of waiting behind all of them. Same
        # job after the dispatch warm so a request that lands early still finds
        # the route cache and worker backend already built.
        from local_operator.server.utils import first_request_warm as warm_module

        if "cold_open_imports" not in pre_ready_done:
            for name in warm_module.cold_open_import_roots():
                if cancelled.is_set():
                    return
                await _wait_for_paint_clear(paint_cap)
                if cancelled.is_set():
                    return
                await _warm_chunk(
                    executors,
                    partial(warm_module.warm_cold_open_import, name, cancelled=cancelled),
                    f"cold-open import {name}",
                )

        # The configured pair's catalogue row too: the first cold build
        # (``AttachedSession.cold`` -> ``synthesise_cold_state`` ->
        # ``configure``'s price chain) lazily imports its resolver graph and
        # parses the models.dev cache document on the calling thread — 223 ms
        # first cold build in a fresh process vs 5-10 ms warm, measured on the
        # 0.136.25 live receipt (21:49:20 serve move, ``cold_ms`` 474.8). One
        # chunk behind the same paint hold as the import roots, after them so
        # the click's yield points are unchanged.
        if "model_catalogue" not in pre_ready_done:
            if cancelled.is_set():
                return
            await _wait_for_paint_clear(paint_cap)
            if cancelled.is_set():
                return
            await _warm_chunk(
                executors,
                partial(
                    warm_module.warm_cold_open_model_catalogue, config_dir, cancelled=cancelled
                ),
                "cold-open model catalogue",
            )
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 — a warm-up must never be the failure
        logger.debug("first-request dispatch warm unavailable at startup", exc_info=True)


async def _boot_warmup_coordinator(
    app: FastAPI,
    config_dir: Path,
    executors: ServerExecutors,
    *,
    stagger_all: bool,
    cancelled: threading.Event,
    owned_library_indexer: list[Any],
    boot_side_tasks_gate: asyncio.Event | None = None,
    wave1_delay_s: float | None = None,
    wave2_delay_s: float | None = None,
    paint_wait_cap_s: float | None = None,
    handoff_warm_wait_s: float | None = None,
    hydration_task: asyncio.Task[Any] | None = None,
    pre_ready_done: frozenset[str] = frozenset(),
) -> None:
    """Two-wave paint-aware boot warmup coordinator.

    WHY THIS EXISTS. Previously five background warmers (tokenizer, bytecode
    cache, index/model prewarm, library indexer, shared project registry)
    launched simultaneously at ``t=0``, fighting over the single CPython GIL
    right as Electron opened its first paint and sidebar requests. Running them
    in two serialized waves on ``executors.background`` while yielding to active
    ``EarlyPaintHold`` / ``transcript_index`` paint holds keeps foreground
    requests uncontested without changing any warmer's semantics.

    On unannounced in-process boots (``stagger_all=False``, e.g. ``TestClient``
    without an announced listener), ``library_indexer`` and
    ``warm_shared_project_registry`` are started eagerly before ``yield`` so
    existing lifespan/read-isolation tests observe them immediately, while the
    remaining warmers still execute through this coordinator.
    """
    w1_delay = _BOOT_WAVE1_DELAY_S if wave1_delay_s is None else wave1_delay_s
    w2_delay = _BOOT_WAVE2_DELAY_S if wave2_delay_s is None else wave2_delay_s
    paint_cap = _BOOT_PAINT_WAIT_CAP_S if paint_wait_cap_s is None else paint_wait_cap_s
    handoff_wait = BOOT_HANDOFF_WARM_WAIT_S if handoff_warm_wait_s is None else handoff_warm_wait_s

    def _run_project_registry_warm() -> None:
        if cancelled.is_set():
            return
        try:
            from local_operator.notifications.items import warm_shared_project_registry

            thread = warm_shared_project_registry(config_dir)
            if isinstance(thread, threading.Thread):
                deadline = time.monotonic() + 30.0
                while thread.is_alive() and not cancelled.is_set() and time.monotonic() < deadline:
                    thread.join(0.1)
        except Exception:  # noqa: BLE001 — a warm-up must never be the failure
            logger.debug("inbox project warm unavailable at startup", exc_info=True)

    def _run_tokenizer_warm() -> None:
        if cancelled.is_set():
            return
        try:
            from local_operator.compaction import tokens

            if getattr(tokens, "_ENCODING", None) is None and not getattr(
                tokens, "_ENCODING_FAILED", False
            ):
                tokens.warm_tokenizer()
        except Exception:  # noqa: BLE001 — a warm-up must never be the failure
            logger.debug("tokenizer prewarm unavailable at startup", exc_info=True)

    def _run_bytecode_warm() -> None:
        if cancelled.is_set():
            return
        try:
            from local_operator.bytecode import warm_bytecode_cache_in_background

            warm_bytecode_cache_in_background()
        except Exception:  # noqa: BLE001 — a warm-up must never be the failure
            logger.debug("bytecode prewarm unavailable at startup", exc_info=True)

    def _start_library_indexer() -> None:
        if cancelled.is_set():
            return
        try:
            from local_operator.library.indexer import ensure_started, is_running

            already_running = is_running(config_dir)
            started = ensure_started(config_dir)
            app.state.library_indexer = started
            if not already_running:
                owned_library_indexer[0] = started
        except Exception:  # noqa: BLE001 — indexing must never be the failure
            logger.debug("library indexer unavailable at startup", exc_info=True)

    def _run_tunnel_setup_warm() -> None:
        if cancelled.is_set():
            return
        try:
            desktop_tunnel_setup.warm_import()
        except Exception:  # noqa: BLE001 — a warm-up must never be the failure
            logger.debug("tunnel setup prewarm unavailable at startup", exc_info=True)

    def _run_agent_avatar_warm() -> None:
        if cancelled.is_set():
            return
        try:
            from local_operator import agent_avatar

            agent_avatar.agent_index(config_dir)
        except Exception:  # noqa: BLE001 — a warm-up must never be the failure
            logger.debug("agent avatar prewarm unavailable at startup", exc_info=True)

    peer_warm_task: asyncio.Task[Any] | None = None
    dispatch_warm: asyncio.Task[None] | None = None
    try:
        # THE HANDOFF WARM GOES FIRST (0.136.14 live receipt, 05:16 serve move).
        # This job's first executor work -- ``hydrate_binding_cache`` +
        # ``warm_first_request_dispatch`` + the chunked cold-open imports
        # (~0.5 s CPU) -- and the aida/librarian/connector boot tasks that start on the
        # same first loop turn used to run BESIDE the serve-move handoff facade
        # warm, competing for the one GIL and stretching the on-screen
        # conversation's ~228 ms build to 2 283.7 ms while the click joined it.
        # Wait (bounded, ``BOOT_HANDOFF_WARM_WAIT_S``) for the pool's handoff
        # warm to settle -- reaching its first-paint gate or finishing -- then
        # release the boot side tasks and only then dispatch the warm.
        await _wait_handoff_warm_settled(app, handoff_wait)
        if boot_side_tasks_gate is not None:
            boot_side_tasks_gate.set()
        # FIRST-REQUEST DISPATCH WARM, started NOW on its own background lane
        # and not awaited ahead of any wave. The first desktop open after a
        # daemon start pays fastapi's lazily built route contexts (~78 ms for
        # routers 0..Desktop sessions) plus anyio's lazy worker-thread backend
        # import (~31-45 ms) on the event loop; an immediate open beats the 0.25 s
        # initial yield and the sidebar wait below, so only a job started here
        # can land before it. One job on the 4-worker background lane alongside
        # — never in front of — the serialized waves, so index prewarm, the
        # library indexer and the desktop attach path are not delayed by it.
        # It is an async task now (not one executor call): its two import
        # graphs run as per-router / per-module chunks behind the first-paint
        # hold wait, and it awaits the deferred hydration task before the
        # route-context pass so the graph is never imported twice at once.
        if stagger_all and not (_DISPATCH_WARM_KEYS <= pre_ready_done):
            try:
                dispatch_warm = asyncio.create_task(
                    _first_request_dispatch_warm(
                        app,
                        config_dir,
                        executors,
                        cancelled,
                        paint_cap=paint_cap,
                        hydration_task=hydration_task,
                        pre_ready_done=pre_ready_done,
                    ),
                    name="boot-first-request-dispatch-warm",
                )
            except Exception:  # noqa: BLE001 — a warm-up must never be the failure
                dispatch_warm = None
        # Initial yield + wait for any active first-paint hold to clear so
        # startup sidebar and `/events` opens get an uncontested GIL.
        if w1_delay > 0:
            await asyncio.sleep(w1_delay)
        # A managed desktop must first probe health and authenticate before
        # requesting its sidebar. That handshake can outlast the initial yield.
        # Defer only speculative work, for at most the existing paint budget
        # when no window attaches or a request fails.
        sidebar = getattr(app.state, "boot_sidebar_ready", None)
        if sidebar is not None and not sidebar.is_set():
            try:
                await asyncio.wait_for(sidebar.wait(), timeout=paint_cap)
            except asyncio.TimeoutError:
                pass
        await _wait_for_paint_clear(paint_cap)
        if cancelled.is_set():
            return

        # THE DAEMON'S STANDBY SPARE, warmed HERE rather than at CLI dispatch:
        # the supervisor forks an interpreter whose ~1.1 s import used to run
        # alongside the app import, the lifespan and the first click's open
        # (spawning 4.72 s into the measured 0.136.11 serve move). It waits
        # behind the same first-paint gate as every other speculative boot
        # warm; ``lop serve`` only ARMS it at dispatch
        # (``standby.arm_daemon_warming``), so this is a no-op in a process
        # that never armed one. Never raises.
        _release_armed_standby_warm()

        # Wave 1 (serialized on executors.background): project registry, then tokenizer.
        if stagger_all:
            await run_background(executors, _run_project_registry_warm)
            if cancelled.is_set():
                return
        if "tokenizer" not in pre_ready_done:
            await run_background(executors, _run_tokenizer_warm)
            if cancelled.is_set():
                return

        # Wave 2 delay + paint-hold yield before heavier warmers begin.
        if w2_delay > 0:
            await asyncio.sleep(w2_delay)
        await _wait_for_paint_clear(paint_cap)
        if cancelled.is_set():
            return

        # Wave 2 (serialized & paint-yielding): bytecode cache, and (when
        # staggered on an announced daemon) index/model prewarm + library indexer.
        await run_background(executors, _run_bytecode_warm)
        if stagger_all:
            if cancelled.is_set():
                return
            await _wait_for_paint_clear(paint_cap)
            if cancelled.is_set():
                return
            try:
                _invoke_start_index_prewarm(config_dir, executors)
            except Exception:  # noqa: BLE001 — a warm-up must never be the failure
                logger.debug("index prewarm unavailable at startup", exc_info=True)

            if cancelled.is_set():
                return
            await _wait_for_paint_clear(paint_cap)
            if cancelled.is_set():
                return
            await run_background(executors, _start_library_indexer)
            # Only a managed desktop will open the import picker. Keep this
            # one-shot, read-only metadata warm off standalone/TUI daemons and
            # behind first paint. The lifetime event stops it during shutdown.
            if not cancelled.is_set() and desktop_posture().enabled:
                await _wait_for_paint_clear(paint_cap)
                if not cancelled.is_set():
                    desktop_imports_routes = await desktop_imports.resolved_off_loop(app)
                    service = desktop_imports_routes.service_for_app(app, config_dir)
                    await run_background(executors, service.warm_browse, cancelled)
            # The tunnel setup routes import `tunnels.setup` lazily to keep the
            # tunnel gateway off the boot import graph. Warm it here — LAST, so
            # its multi-second closure never delays the index prewarm or the
            # library indexer that conversation switches wait on — and only for
            # a managed desktop, the one caller of those routes. A request that
            # still beats this warm resolves the module off the loop
            # (`import_off_loop`), never on it.
            if not cancelled.is_set() and desktop_posture().enabled:
                await _wait_for_paint_clear(paint_cap)
                if not cancelled.is_set():
                    await run_background(executors, _run_tunnel_setup_warm)
            # Lightweight non-blocking Wave 2 warmups: warm agent avatar index
            # on ``background`` (~527 ms saved on first cold list) and kick the
            # peer listing refresher on ``mesh`` when this device belongs to a
            # mesh so desktop/PeersCatalogueSync find peer rows already warm.
            if not cancelled.is_set() and "agent_avatar" not in pre_ready_done:
                await _wait_for_paint_clear(paint_cap)
                if not cancelled.is_set():
                    await run_background(executors, _run_agent_avatar_warm)
            if not cancelled.is_set():
                try:
                    from local_operator.server.utils.desktop_mesh import has_any_network

                    if has_any_network(config_dir):
                        pool = getattr(app.state, "desktop_sessions", None)
                        refresher = getattr(pool, "_peer_refresher", None)
                        if refresher is not None:
                            refresher.kick()
                        else:
                            from local_operator.session import peer_rows

                            age = peer_rows.listing_age_s(config_dir)
                            if not (age is not None and age < peer_rows.LISTING_TTL_S):
                                peer_warm_task = asyncio.create_task(
                                    run_mesh(
                                        executors,
                                        peer_rows.read_listing,
                                        config_dir,
                                        ttl_s=0,
                                    ),
                                    name="boot-peer-rows-warm",
                                )
                                app.state.boot_peer_warm_task = peer_warm_task

                                def _clear_peer_warm(done: asyncio.Task[Any]) -> None:
                                    if getattr(app.state, "boot_peer_warm_task", None) is done:
                                        app.state.boot_peer_warm_task = None
                                    if not done.cancelled():
                                        done.exception()

                                peer_warm_task.add_done_callback(_clear_peer_warm)
                except Exception:  # noqa: BLE001 — a warm-up must never be the failure
                    logger.debug("peer listing prewarm unavailable at startup", exc_info=True)
        if dispatch_warm is not None:
            await dispatch_warm
    except asyncio.CancelledError:
        if peer_warm_task is not None and not peer_warm_task.done():
            peer_warm_task.cancel()
        if dispatch_warm is not None and not dispatch_warm.done():
            dispatch_warm.cancel()
        raise
    except Exception:  # noqa: BLE001 — boot warmups are strictly best-effort
        if dispatch_warm is not None and not dispatch_warm.done():
            dispatch_warm.cancel()
        logger.debug("boot warmup coordinator failed", exc_info=True)
        # A failure BEFORE the first-paint gate must not leave an armed daemon
        # without its spare for the life of the process: release it here, as
        # the gate would have (idempotent when the gate already ran).
        _release_armed_standby_warm()
    finally:
        if boot_side_tasks_gate is not None:
            boot_side_tasks_gate.set()


#: Boot-wide wall-clock budget for letting the serve-move handoff warm settle
#: before readiness (``_let_handoff_warm_advance``). A quiet-process cold facade
#: build of a 725K-char conversation measures ~109-230 ms (real path: 108.6 ms
#: via ``scripts/bench_cold_open.py --scenario handoff-open``; profiled 9
#: offload hops: deferred proof 27-56, state synthesis 86-127 incl. the one-time
#: lazy model-resolution init, restore 42-58, install 3-6, locate + draft
#: selection 5-10), and the moved client's first open lands ~0.58 s after
#: consume: 300 ms admits the slowest quiet build with ~70 ms headroom and
#: still leaves ~280 ms before that open. ONE budget for the whole boot, never
#: per setup step: once spent, the warm keeps running in the background and
#: startup stops waiting on it (readiness delay is hard-bounded by this value).
HANDOFF_WARM_BOOT_BUDGET_S = 0.3


async def _wait_handoff_warm(task: asyncio.Task[Any], remaining_s: float) -> bool:
    """Wait at most ``remaining_s`` for the boot handoff warm ``task`` to settle.

    True once the task is done -- its own failure is swallowed to a debug log,
    exactly as the background pass's contract -- and False when the budget ran
    out first. The task is never cancelled: it keeps building for the first
    open that arrives after readiness.
    """
    if not task.done():
        if remaining_s <= 0:
            return False
        done, _ = await asyncio.wait({task}, timeout=remaining_s)
        if task not in done:
            return False
    if not task.cancelled():
        exc = task.exception()
        if exc is not None:
            logger.debug("boot handoff warm failed", exc_info=exc)
    return True


#: Upper bound on the boot warmups' wait for the serve-move handoff facade warm
#: to settle (``DesktopSessions.await_handoff_warm_settled``) before they start.
#: WHY (0.136.14 live receipt, 05:16 serve move): the on-screen conversation's
#: handoff facade build is ~228 ms on a quiet host, and the boot's other
#: speculative warmups -- the first-request dispatch warm (~0.5 s CPU), the
#: lazy-route hydration (~1.3-1.5 s CPU), the aida/librarian/connector boot
#: tasks -- running beside it stretched that pass to 2 283.7 ms while the click
#: joined mid-warm (a spike adding ONE GIL-bound thread stretched a 354 ms
#: prewarm pass to 11 977 ms). They now wait on that settle signal instead; the
#: bound means a warm that has not settled inside this window is left running
#: in the background (never cancelled) and the boot warmups proceed best-effort
#: — it caps their delay, it does not gate readiness.
BOOT_HANDOFF_WARM_WAIT_S = 1.0


async def _wait_handoff_warm_settled(app: FastAPI, budget_s: float) -> bool:
    """Wait (bounded) for the boot handoff facade warm to settle; never raises.

    True once the handoff warm has reached its first-paint gate (the carried
    on-screen conversation's facade build is done, the pass is idle) or there
    was no handoff warm to begin with; False when ``budget_s`` ran out first or
    the pool offers no settle signal (unannounced/test apps). The warm itself
    is never cancelled or touched here.
    """
    if budget_s <= 0:
        return False
    pool: Any = getattr(getattr(app, "state", None), "desktop_sessions", None)
    settle: Any = getattr(pool, "await_handoff_warm_settled", None)
    if settle is None:
        return False
    try:
        result: Any = settle(timeout=budget_s)
        if inspect.isawaitable(result):
            return bool(await result)
        return bool(result)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 — a warm-up must never be the failure
        logger.debug("handoff warm settle wait unavailable at boot", exc_info=True)
        return False


async def _hydrate_lazy_routes_after_handoff_warm(
    app: FastAPI, executors: ServerExecutors, cancelled: threading.Event
) -> None:
    """Hydrate the lazily included route modules once the handoff warm settles.

    #6171's off-loop hydration, ordered behind the serve-move handoff facade
    warm instead of running beside it (see ``BOOT_HANDOFF_WARM_WAIT_S``): the
    1.3-1.5 s route-module import graph on ``executors.background`` was enough
    to stretch the handoff warm that the arriving client's first click waits
    on. Waits bounded (``BOOT_HANDOFF_WARM_WAIT_S``) for the pool's settle
    signal, then hydrates ONE router per executor chunk
    (``hydrate_lazy_router``) -- never the event loop, idempotent against the
    first-request warm (which drains the same pass), and honouring
    ``cancelled`` between routers. Every chunk is preceded by the
    first-paint-hold wait (``_wait_for_paint_clear``), so a desktop open
    landing mid-hydration pauses the remaining imports at the next router
    boundary and they resume after its hold releases (0.136.25 live receipt,
    21:49:20 serve move: the single-call pass was the boot burst the click
    raced).
    """
    try:
        await _wait_handoff_warm_settled(app, BOOT_HANDOFF_WARM_WAIT_S)
        if cancelled.is_set():
            return
        for router in list(iter_lazy_routers(app.routes)):
            if cancelled.is_set():
                return
            if router.hydrated:
                continue
            await _wait_for_paint_clear(_BOOT_PAINT_WAIT_CAP_S)
            if cancelled.is_set():
                return
            await _warm_chunk(
                executors,
                partial(hydrate_lazy_router, router, cancelled),
                "lazy-route-hydration",
            )
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 — a warm-up must never be the failure
        logger.debug("lazy route hydration unavailable at startup", exc_info=True)


def _prewarm_handoff_pending(config_dir: Path) -> bool:
    """Whether a serve-move prewarm handoff marker exists for this config dir.

    Cheap, read-only and import-free (the marker's name lives in
    ``session.runtime.types``): the lifespan uses it at the top to decide
    whether the lazy-route hydration must be deferred behind the handoff warm
    or can start at once, exactly as before. Never consumes the marker -- the
    arm does that (``consume_prewarm_handoff``) once the app is ready to seed.
    Never raises.
    """
    try:
        path = (
            session_registry.run_dir(config_dir, serve_registry.SERVE_RUN_DIRNAME)
            / PREWARM_HANDOFF_FILENAME
        )
        return path.is_file()
    except Exception:  # noqa: BLE001 — a hint must never fail startup
        return False


#: Pre-yield lifespan wall time at or beyond which the boot logs one WARNING
#: line naming its slowest phases. The daemon's console logging runs at WARNING
#: by default (``logger._get_log_level``), so an INFO timing line never reaches
#: the desktop log an operator reads when a serve move took ten seconds to come
#: back. Measured 0.136.11 move: 7.54 s of interpreter + import, then 1.363 s of
#: this lifespan BEFORE readiness — the phases reported here are where that
#: second went.
_BOOT_WARN_S = 0.5


class _BootPhases:
    """Wall-clock phases of the pre-yield lifespan, for one WARNING when slow.

    ``mark`` charges the stretch since the previous mark to a name; ``report``
    writes nothing on a quiet boot. ``_lifespan`` awaits in dozens of places —
    these marks sit on the boundaries an operator would otherwise have to
    reconstruct from a profiler (0.136.11: scheduler start, record + reload
    watch, watchdog, hub runner, hooks, intents, warmup arm).
    """

    def __init__(self) -> None:
        self._started = time.monotonic()
        self._last = self._started
        self.phases: list[tuple[str, float]] = []

    def mark(self, name: str) -> None:
        now = time.monotonic()
        self.phases.append((name, now - self._last))
        self._last = now

    def report(self) -> None:
        total = time.monotonic() - self._started
        if total < _BOOT_WARN_S:
            return
        slow = [(name, seconds) for name, seconds in self.phases if seconds >= _BOOT_WARN_S]
        named = slow or sorted(self.phases, key=lambda item: item[1], reverse=True)[:3]
        logger.warning(
            "serve boot: lifespan ready in %.2fs (slowest: %s)",
            total,
            ", ".join(f"{name} {seconds:.2f}s" for name, seconds in named),
        )


def _stop_serve_idle_gc() -> None:
    """Stop the idle-gated GC scheduler, re-enabling cyclic GC. Never raises."""
    try:
        from local_operator.gc_policy import stop_serve_idle_gc

        stop_serve_idle_gc()
    except Exception:  # noqa: BLE001 — teardown of the GC scheduler never raises
        logger.debug("serve idle GC stop failed", exc_info=True)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize and clean up application state.

    This function is called when the application starts up and shuts down.
    It initializes the credential manager, config manager, and agent registry.

    Args:
        app: The FastAPI application instance
    """
    # Preserve the wire-client policy independently of the asynchronous sink.
    # At LOG_LEVEL=INFO httpx otherwise logs one ``HTTP Request: <full url>``
    # line per outbound call, and this process builds TeamBridgeClient and the
    # provider clients (security round 2 on #3587, S-r2-1). Every other entry
    # point (CLI, session host, file logging, relay, mobile) already pins them.
    quiet_wire_clients()
    phases = _BootPhases()
    from local_operator.server.shutdown import reset_shutdown_event

    reset_shutdown_event(app)

    # Initialize on startup by setting up the credential and config managers
    from local_operator.paths import config_dir as resolve_config_dir

    config_dir = resolve_config_dir()

    # Priority-isolated thread pools (interactive / background / snapshot),
    # owned by this lifespan and shut down in ``finally:`` so worker threads
    # never outlive the server or a ``TestClient`` block.
    executors = ServerExecutors()
    app.state.executors = executors
    # Cap asyncio's default thread pool (used by fallback ``asyncio.to_thread``
    # calls — e.g. blocking peer-network ``sock_recv`` RPCs that release the GIL
    # while in ``poll()``) to 8 workers instead of CPython's ``min(32, cpu+4)``
    # (18 on a 14-core Mac). Hot interactive routes, buildwatch, and heavy
    # disk/SHA256 reads run on priority-isolated ``ServerExecutors`` lanes so
    # fallback blocking socket calls cannot starve them or exhaust all default
    # slots. Promote fallback workers to ``QOS_CLASS_USER_INITIATED`` too so no
    # GIL-holding thread inside ``lop serve`` can invert priority behind batch
    # workloads on macOS (strict no-op outside dedicated ``lop serve``).
    from local_operator.server import serve_qos

    running_loop = asyncio.get_running_loop()
    prior_default_executor = getattr(running_loop, "_default_executor", None)
    default_fallback = ThreadPoolExecutor(
        max_workers=8,
        thread_name_prefix="lop-io-default",
        initializer=serve_qos.prioritize_worker_thread,
    )
    running_loop.set_default_executor(default_fallback)
    app.state.default_executor = default_fallback
    app.state._prior_default_executor = prior_default_executor
    warmup_cancelled = threading.Event()
    # LAZY-ROUTE HYDRATION, ORDERED BEHIND THE SERVE-MOVE HANDOFF WARM (#6171).
    # ``import local_operator.server.app`` does not import the 63 route modules
    # (``utils.lazy_routes``): that graph is ~1.3-1.5 s CPU and must be back
    # before readiness without sitting on the event-loop thread. On a boot WITH
    # a serve-move handoff it must NOT run while the handoff facade warm does --
    # the one build the arriving client's first click waits on, which a single
    # GIL-bound boot job beside it stretched from ~228 ms to 2 283.7 ms (0.136.14
    # live receipt, 05:16; the spike showed one added thread stretched a 354 ms
    # prewarm pass to 11 977 ms). The marker is checked here with a plain
    # ``is_file()``; a boot without one keeps the exact pre-existing schedule
    # (hydration starts now, on the background lane), while a handoff boot
    # defers it until the handoff warm settles -- see the arm below. Readiness
    # waits for neither; the first-request warm drains the same pass
    # (idempotent), a request that beats both resolves the routers its matcher
    # walks itself, and the managed gate fails closed while the table is
    # incomplete. Nothing in the lifespan resolves a lazy route module
    # synchronously: the calls it makes pre-yield await
    # ``LazyRouteModule.resolved_off_loop`` (a worker thread, instant once this
    # pass holds the module).
    # Consume any ready-successor handoff env vars at startup so no child ever
    # inherits them. Present only when an incumbent ``lop serve`` spawned this
    # process to take over its live listener over POSIX ``SCM_RIGHTS``.
    successor_handoff = serve_reload.consume_successor_handoff_env()
    successor_handoff_commit: serve_reload.HandoffCommitHandle | None = None
    pre_ready_done: frozenset[str] = frozenset()
    boot_hydration_future: asyncio.Future[Any] | None = None
    # Ready successors receive hot session IDs over the COMMIT frame (not the
    # PID-scoped disk marker) and run hydration BEFORE READY while the
    # incumbent is still 100% open.
    handoff_warm_expected = (
        False if successor_handoff is not None else _prewarm_handoff_pending(config_dir)
    )
    if not handoff_warm_expected:
        boot_hydration_future = running_loop.run_in_executor(
            executors.background, hydrate_lazy_routers, app.routes, warmup_cancelled
        )
    # One-element list so Wave 2 inside ``_boot_warmup_coordinator`` can record
    # ownership of a library indexer started by THIS boot, which ``finally:``
    # stops cleanly (preventing SIGBUS on deleted ``tmp_path`` roots).
    owned_library_indexer: list[Any] = [None]
    # Set where the org-hub gate starts; declared here so the ``finally`` below
    # can read it even when startup raised before that point.
    org_hub_thread: threading.Thread | None = None
    boot_warmup_task: asyncio.Task[None] | None = None
    boot_ssl_prewarm_task: asyncio.Task[None] | None = None
    boot_listed_prewarm_task: asyncio.Task[int] | None = None
    boot_hydration_task: asyncio.Task[Any] | None = None

    # Honour LOCAL_OPERATOR_HOME and create it at the point of use, matching the
    # CLI session path. The literal ``~/local-operator-home`` here ignored the
    # override, so a relocated home still had a stray workspace created in the
    # real home directory.
    from local_operator.paths import ensure_agent_home_dir

    ensure_agent_home_dir()

    # Set up the subprocess environment for accessing shell commands
    setup_cross_platform_environment()

    app.state.config_manager = ConfigManager(config_dir=config_dir)
    # Whether this daemon was started by a person (Guard's person-only gate). Taken from the
    # capture ``lop serve`` made BEFORE it dropped the agent-shell markers; a per-request
    # read of ``os.environ`` would always see the cleaned environment.
    from local_operator.guard.surface import served_host_can_answer

    app.state.guard_host_can_answer = served_host_can_answer()
    # The receipt ids ``GET /guard/notices`` has listed (``notices/{id}/shown``'s allow-list).
    # Created here, once, on the loop: the routes run on worker threads, and a lazy
    # create-on-first-use there could hand two concurrent first requests two different sets.
    app.state.guard_notices_listed = set()
    # Initialize AgentRegistry with a refresh interval of 3 seconds to ensure
    # changes made by child processes are quickly reflected in the parent process
    app.state.agent_registry = AgentRegistry(config_dir=config_dir, refresh_interval=3.0)
    # RETIRE THE BOOT HEAP TO CPYTHON'S PERMANENT GENERATION BEFORE ANY WARM
    # BUILD ALLOCATES. The imported module/route/model graph and the long-lived
    # application state built above are process-lifetime objects; on CPython
    # 3.14.0-3.14.4 the incremental collector's mark pass is not incremental and
    # otherwise walks the whole reachable heap under the GIL on every automatic
    # collection (see `local_operator.gc_policy` for the measured serve pause).
    # One collect first frees dead boot cycles so the freeze cannot pin them.
    # THIS MUST RUN BEFORE THE HANDOFF PREWARM BELOW: the warm build allocates
    # session graphs (bridge, facade, parsed journal metadata) that later become
    # unreachable and are collected normally -- freezing them into the
    # permanent generation would leak them for the daemon's lifetime, once per
    # serve move (review round 1, MAJOR 1). Everything allocated after this line
    # (warm facades included) stays collectable.
    try:
        from local_operator.gc_policy import freeze_startup_heap

        freeze_startup_heap()
    except Exception:  # noqa: BLE001 — collector policy must never fail startup
        logger.debug("startup GC freeze unavailable", exc_info=True)

    # AHEAD-OF-TIME FACADE PREWARM AT BOOT, armed as EARLY as app state allows:
    # a serve move execs a new image that shares this pid and nothing else in
    # memory, and a client can open a conversation within the first second of
    # readiness (measured: open 1.2 s after the moved image published its
    # record). The one-shot hot-set handoff the leaving image wrote
    # (prewarm-handoff, pid-scoped) is consumed and queued with NO settle
    # delay SYNCHRONOUSLY here, so its build overlaps the rest of boot; the
    # sidebar head is still derived read-only from the session store (the same
    # catalogue listing the list route reads) by a background task as the
    # unchanged fallback. A fresh install (no sessions, no handoff) creates no
    # pool and writes nothing. The /v1/desktop/events activation stays as the
    # fallback. Best-effort: a prewarm hint must never fail startup.
    boot_handoff_carried: tuple[str, ...] = ()
    app.state.boot_listed_prewarm_task = None
    try:
        # CONSUME AND SEED THE MOVE HANDOFF HERE, SYNCHRONOUSLY: the arriving
        # image's first open lands ~1 s after a serve move is reachable, so the
        # carried conversation's facade build has to be UNDER WAY while the
        # rest of this lifespan runs -- not parked behind it in a background
        # task or a zero-delay timer turn (measured 0.136.3 move: the task got
        # its first loop turn only at readiness; the open then joined the
        # in-flight build for its whole ~1,153 ms duration).
        # ``desktop_sessions`` is lazily included (``utils.lazy_routes``) and
        # its import is ~0.4-0.9 s of module work: resolve it OFF the event loop
        # (the hydration thread above may already hold it; the await returns at
        # once then). The arm itself stays synchronous here, as designed.
        desktop_sessions_routes = await desktop_sessions.resolved_off_loop(app)
        if successor_handoff is None:
            boot_handoff_carried = desktop_sessions_routes.arm_boot_handoff_prewarm(app)
            boot_listed_prewarm_task = asyncio.create_task(
                desktop_sessions_routes.arm_boot_listed_facade_prewarm(
                    app, carried=boot_handoff_carried
                ),
                name="boot-listed-facade-prewarm",
            )
            app.state.boot_listed_prewarm_task = boot_listed_prewarm_task
    except Exception:  # noqa: BLE001 — a warm-up must never be the failure
        logger.debug("boot listed facade prewarm unavailable", exc_info=True)

    # LAZY-ROUTE HYDRATION, ORDERED BEHIND THE SERVE-MOVE HANDOFF WARM (#6171).
    # A handoff warm seeded by the arm above: defer the hydration until it
    # settles (bounded, off the event loop). A marker that was present but
    # seeded no warm (rejected/stale handoff) has nothing to defer to: hydrate
    # now, as a boot without one does.
    if boot_handoff_carried:
        boot_hydration_task = asyncio.create_task(
            _hydrate_lazy_routes_after_handoff_warm(app, executors, warmup_cancelled),
            name="boot-lazy-route-hydration",
        )
    elif handoff_warm_expected:
        running_loop.run_in_executor(
            executors.background, hydrate_lazy_routers, app.routes, warmup_cancelled
        )

    phases.mark("setup + handoff arm")
    handoff_warm_budget_until: float | None = None
    handoff_warm_task: asyncio.Task[Any] | None = None
    handoff_warm_settled = False

    async def _let_handoff_warm_advance() -> None:
        """Let the handoff warm run while boot setup is between steps.

        The handoff prewarm's facade build is a chain of off-loop stages
        (journal proof, state synthesis, restore, install); each completed
        worker stage needs a loop turn to hand its result to the prewarm task
        and let it submit the next one. This lifespan body is otherwise one
        synchronous stretch from the arm to ``yield``, so those turns barely
        came until the boot was over -- exactly when the moving client's first
        open arrived (0.136.6 live: the warm settled 1,321.6 ms after consume
        while the open came at 0.58 s, joining the in-flight build for
        ``facade_ms`` 749.8). Waiting the warm TASK itself -- not a fixed
        number of sleeps -- lets the chain settle before readiness, bounded by
        ONE boot-wide deadline (``HANDOFF_WARM_BOOT_BUDGET_S``): when the
        budget runs out the task keeps running in the background and later
        calls are no-ops, so readiness never waits more than the budget on it.
        """
        nonlocal handoff_warm_budget_until, handoff_warm_task, handoff_warm_settled
        if not boot_handoff_carried or handoff_warm_settled:
            return
        if handoff_warm_task is None:
            pool = getattr(app.state, "desktop_sessions", None)
            task = getattr(pool, "_prewarm_task", None)
            if not isinstance(task, asyncio.Task):
                # The seed started no warm (e.g. a retiring pool): nothing to wait for.
                handoff_warm_settled = True
                return
            handoff_warm_task = task
        loop = asyncio.get_running_loop()
        if handoff_warm_budget_until is None:
            handoff_warm_budget_until = loop.time() + HANDOFF_WARM_BOOT_BUDGET_S
        remaining = handoff_warm_budget_until - loop.time()
        if remaining <= 0:
            return
        if await _wait_handoff_warm(handoff_warm_task, remaining):
            handoff_warm_settled = True

    # ORDER THE BOOT SIDE TASKS BEHIND THE SERVED-MOVE HANDOFF WARM (0.136.14
    # live receipt, 05:16). These three tasks start on the first loop turn
    # after readiness; beside the handoff facade warm they import their module
    # graphs and do first-run file work on the same GIL the arriving client's
    # click is waiting on. They are created HERE (their ``app.state`` slots
    # exist at readiness, as tests and ``desktop_idle_update`` read them) but
    # each awaits this gate first: ``_boot_warmup_coordinator`` sets it once
    # the handoff warm has settled (``BOOT_HANDOFF_WARM_WAIT_S``, bounded) /
    # before its own first executor job, or on its own failure/cancellation.
    boot_side_tasks_gate = asyncio.Event()
    if not boot_handoff_carried and successor_handoff is None:
        # No serve-move handoff warm or ready-successor fence to yield to: a
        # fresh install (and every test boot) keeps the exact pre-existing
        # schedule, the side tasks run on the boot's own awaits as they always did.
        boot_side_tasks_gate.set()

    # AIDA'S BOOT ENSURE — SCHEDULED, NEVER AWAITED HERE. A headless install
    # (no TUI ever opened) must still have her session, pinned and with the
    # cadence armed, so the wake supervisor can start her at 08:30 and the
    # desktop finds her already there. What that takes on a first run is real
    # work — a session is built and files are written, and the wake supervisor
    # is installed through a subprocess — and awaiting it parked the whole
    # server's READINESS behind all of it. Measured in CI as boot-bound e2e
    # tests failing on the ubuntu legs only, whose readiness window is turns
    # of the loop rather than seconds (`assert server.started`), while every
    # behaviour was correct, just later. The daemon's readiness is worth more
    # than her session existing a beat sooner, so the ensure runs as a task:
    # kept on `app.state` so it cannot be garbage-collected mid-flight, and
    # BEST-EFFORT exactly as before — a failure is a log line, never the
    # daemon's (a raise here would fail startup).

    async def _aida_boot_ensure() -> None:
        try:
            await boot_side_tasks_gate.wait()
            from local_operator.aida import activation, ensure_session

            # R17/R21: an install with no human surface is NOT auto-activated.
            # The task above is scheduled on every boot; this predicate is what
            # keeps a cloud/automation daemon (no terminal, not desktop-spawned)
            # from paying for a session, a cadence and a wake supervisor it
            # never asked for — explicit opens still work, and the documented
            # switches disable her entirely. See `aida/activation.py`.
            if not activation.human_surface_present():
                logger.info("aida: no human surface at boot; not auto-activating")
                return
            # R17's third signal (2026-10-09), SCOPED TO THE TERMINAL ARM
            # (design §3 / T9): a pty carries a RUN, not a person, when HOME
            # is not the user's — a rig, a container or an orchestrator under
            # `lop serve` must not create her session, arm a cadence and
            # install a wake supervisor for a store nobody owns. The
            # desktop-token arm is deliberately NOT gated here: the desktop
            # app spawns its daemon as the user, and gating it would recast
            # the shipped desktop contract (see
            # ``activation.terminal_under_a_foreign_home`` for the full
            # reasoning and the quiet paths that still bound such a boot).
            if activation.terminal_under_a_foreign_home():
                logger.info("aida: boot terminal is under a foreign HOME; not auto-activating")
                return
            await ensure_session(config_dir)
            # Same attended moment, same reason as the TUI's boot hook: make her
            # first banner clickable. Off the loop on a daemon thread (the macOS build
            # blocks, and a default-executor thread would delay shutdown); the
            # remembered-terminal half finds no emulator markers in a daemon the
            # desktop spawned and is a no-op there, which is fine.
            from local_operator.tui.resume_click import prepare_for_clicks_detached

            await prepare_for_clicks_detached()
        except Exception:  # noqa: BLE001 — a bootstrap must never fail the daemon
            logger.warning("aida: boot ensure failed", exc_info=True)

    app.state.aida_boot_task = asyncio.create_task(_aida_boot_ensure())

    # THE LIBRARIAN'S BOOT ENSURE, on the same schedule-never-await rule and
    # behind the same activation gate: a cloud/automation daemon with no human
    # surface must not pay for a session, a cadence and a wake supervisor it
    # never asked for. An explicit POST /v1/desktop/librarian {"op":"open"}
    # still creates her on such an install.
    async def _librarian_boot_ensure() -> None:
        try:
            await boot_side_tasks_gate.wait()
            from local_operator.aida import activation
            from local_operator.librarian import ensure_session

            if not activation.human_surface_present():
                logger.info("librarian: no human surface at boot; not auto-activating")
                return
            if activation.terminal_under_a_foreign_home():
                logger.info("librarian: boot terminal is under a foreign HOME; not auto-activating")
                return
            await ensure_session(config_dir)
        except Exception:  # noqa: BLE001 — a bootstrap must never fail the daemon
            logger.warning("librarian: boot ensure failed", exc_info=True)

    app.state.librarian_boot_task = asyncio.create_task(_librarian_boot_ensure())

    # CONNECTOR CATCH-UP (D2a): a machine enrolled before the auto-install
    # shipped has a committed owner but no receiver unit. One scheduled, best-
    # effort sync at serve start is the repair; no poller is introduced. It is
    # a task rather than an await because the supervisor calls are synchronous
    # and must never hold the server's readiness, and best-effort because the
    # boot is the real work. This is the BACKEND-ONLY entry: a plain `lop
    # serve` with no desktop and no TUI reaches it, and it is the same helper
    # the TUI and the mobile daemon call at their own start
    # (``catch_up_at_surface_start``), so every surface runs one function with
    # one guard set. The task name is ``bridge_connector_boot_task`` so a
    # caller/test can settle it without inspecting this closure.
    async def _bridge_connector_boot_sync() -> None:
        try:
            await boot_side_tasks_gate.wait()
            from local_operator.team_bridge.connector.install import (
                catch_up_at_surface_start,
            )

            await catch_up_at_surface_start(config_dir, surface="serve")
        except Exception:  # noqa: BLE001 — service catch-up must never fail boot
            logger.debug("bridge connector boot catch-up failed", exc_info=True)

    app.state.bridge_connector_boot_task = asyncio.create_task(_bridge_connector_boot_sync())
    app.state.job_manager = JobManager()
    # The SSE fan-out. One instance per process: it is the ONLY streaming
    # transport the server offers (the deprecated /v1/ws socket surface was
    # removed, so a subscriber count here is the whole live-stream picture -
    # see `server/retire.py::in_flight`).
    app.state.event_broker = EventBroker()
    app.state.env_config = get_env_config()

    app.state.scheduler_service = SchedulerService(
        agent_registry=app.state.agent_registry,
        config_manager=app.state.config_manager,
        env_config=app.state.env_config,
        operator_type=OperatorType.SERVER,
        verbosity_level=VerbosityLevel.QUIET,
        job_manager=app.state.job_manager,
        event_broker=app.state.event_broker,
    )

    await _let_handoff_warm_advance()
    if successor_handoff is not None:
        # Start APScheduler paused WITHOUT loading schedules before READY:
        # loading schedules pre-COMMIT would double-fire recurring runs the
        # incumbent finishes during boot/drain, miss schedules edited on the
        # open incumbent, or write state to disk before ownership transfers.
        # Schedules are refreshed, loaded, and resumed strictly AFTER ``ACK``.
        app.state.scheduler_service._reload_admission.clear()
        app.state.scheduler_service.scheduler.start(paused=True)
    else:
        await app.state.scheduler_service.start()
    phases.mark("scheduler start")
    await _let_handoff_warm_advance()

    # Publish this daemon's rendezvous record: the file that makes a running
    # `lop serve` findable from another process, and makes THIS install
    # identifiable (`/health` alone answered with a 200 from three different
    # builds at once on this host, which is the failure this record exists to
    # end).
    #
    # AFTER the scheduler starts, not before: a record says "a daemon you can
    # talk to", and publishing one while the scheduler is still coming up
    # would hand a reader exactly the same premature 200 this is meant to
    # remove.
    #
    # A failure here FAILS STARTUP rather than degrading, deliberately: the
    # record is this process's answer to "which install is serving", and a
    # daemon nobody can find is indistinguishable from no daemon at all — the
    # confusion this change exists to end. Nothing is being traded away for
    # that, because an unwritable config root is already fatal a few lines up:
    # the credential store, the config manager and the agent registry all write
    # into the same root.
    #
    # `instance_id` is minted here and held on app state because two readers
    # must agree on it: `/health` reports it, and a discoverer compares what
    # `/health` said against the record it dialled from. Process-scoped and
    # random, never persisted — it identifies THIS process, not the install.
    app.state.instance_id = secrets.token_urlsafe(32)
    # THE MESH PAIRING ATTESTATION LISTENER (`network.pairing_attest`): ONE per serve,
    # at `<config>/run/attest/mesh-pairing.sock`, macOS only. Without it every pairing
    # card answer is refused (`pairing_needs_app`) — fail closed, never a boot gate.
    # REQUEST-INDEPENDENT, so NOT awaited in this pre-yield body: it is
    # ``_start_mesh_pairing_attest`` below, a task started after readiness (see
    # "work that waits for readiness" before ``yield``). Until it binds, every
    # pairing card answer fails closed exactly as it did before the socket
    # existed (``no_app_attestation``).
    app.state.mesh_pairing_attest = None

    async def _start_mesh_pairing_attest() -> None:
        try:
            from local_operator.network import pairing_attest

            if hasattr(app.state, "desktop_idle_update_control"):
                from local_operator.server.desktop_idle_update import stopping

                # Ordinary rolling reload can hold its HTTP fence across awaits and
                # then roll back. Only a committed private stop closes pairing.
                service = await pairing_attest.start_service(
                    config_dir, admitting=lambda: not stopping(app)
                )
            else:
                service = await pairing_attest.start_service(config_dir)
        except Exception:  # noqa: BLE001 — additive, never a boot gate
            logger.warning("mesh pairing attest listener not started", exc_info=True)
            return
        app.state.mesh_pairing_attest = service

    await _let_handoff_warm_advance()
    # An announcer is what makes this process a DAEMON rather than merely an app
    # that happens to answer HTTP: `serve_command` announces the address it
    # bound, in-process for the daemon it serves and through the environment
    # only for a `--reload` child (see `server/registry.py`).
    #
    # No announcement means this app was booted by something else — a bare
    # `uvicorn local_operator.server.app:app`, a wrapper, a nested shell that
    # inherited a parent's announcement. Then NO record is published, and the
    # reason is the same one the record exists for: a record claims a daemon is
    # listening at an address, and this process has no truthful address to put
    # in one. Publishing a placeholder (an empty host, port 0) would recreate
    # exactly the artefact this module removes — a reader dials nothing, and
    # cannot tell that record from a live daemon's until the heartbeat ages out.
    # Ready-successor boots replace the throwaway ``--port 0`` announcement with
    # the transferred listener's real ``(host, port)`` inside
    # ``await_successor_handoff_commit``; defer reading ``advertised_address``
    # until ``_publish_announced_daemon`` runs post-ACK while normal and
    # ``--reload`` child boots consume ``SERVE_ANNOUNCE_ENV`` at most once.
    announced = None if successor_handoff is not None else serve_registry.advertised_address(app)
    serve_publisher: session_registry.RecordPublisher | None = None
    serve_heartbeat: asyncio.Task[None] | None = None
    # The retirement poll and the Event that ends it: both None on a boot that
    # published no record, because a daemon with no record has no announcement
    # channel and therefore nothing to retire into (see the branch below).
    retire_task: asyncio.Task[None] | None = None
    retire_stop: asyncio.Event | None = None
    # The reload task: None when the reload could not be armed (a --reload child,
    # a boot with no listener of its own, a platform without asyncio signal
    # handlers), which is a refusal rather than a fault — the daemon then serves
    # the build it loaded for as long as it runs, exactly as it did before this
    # existed. It shares ``retire_stop`` because there is one event that means
    # "this daemon is going away" and two tasks that must observe it.
    reload_task: asyncio.Task[None] | None = None
    reload_stop: asyncio.Event | None = None
    # The reload watch itself: ``install`` answers None on every boot that cannot
    # be armed, and it is read BELOW this block (the heartbeat that publishes the
    # rolling contract) as well as inside it. Declaring it here keeps the
    # outside-block read bound on a boot that published no record at all.
    reload_watch: serve_reload.ReloadWatch | None = None
    loop_beat: asyncio.Task[None] | None = None
    loop_guard: serve_loop_watchdog.LoopWatchdog | None = None

    def _publish_announced_daemon(*, skip_prune: bool = False) -> None:
        nonlocal announced, serve_publisher, serve_heartbeat
        nonlocal retire_task, retire_stop, reload_task, reload_stop, reload_watch
        nonlocal loop_beat, loop_guard
        if announced is None:
            announced = serve_registry.advertised_address(app)
        if announced is None:
            return
        if not skip_prune:
            # THE NAMESPACE'S OWN REAPER, ON THE ONE MOMENT A NEW WRITER JOINS IT.
            # ``run/serve`` had no production reaper at all until this call, and
            # ``update.referenced_install_roots`` reads an unreadable entry in it as an
            # INCOMPLETE answer — which keeps every generation a prune would otherwise
            # reclaim, for as long as the entry exists (review round 2, MAJOR 1). This
            # is the same moment ``journal.prune_boot_records`` takes on the runtime's
            # boot path, and for the same reason: the process joining the namespace is
            # the only one that can safely decide which of its records are over. The
            # failure is swallowed because a boot must not be lost to housekeeping —
            # the prune reports the condition rather than depending on it being gone.
            try:
                serve_registry.prune_serve_records(root=config_dir)
            except Exception:  # noqa: BLE001 — best-effort, exactly like the shared reaper
                logger.warning("could not reap stale serve records", exc_info=True)
        # THE BUILD WATCH'S BASELINE IS SAMPLED HERE, BEFORE THE RECORD EXISTS —
        # and the ordering is load-bearing rather than incidental. The baseline
        # is "the build this process loaded", and the only reader that acts on
        # the announcement finds the daemon by waiting for the record to appear:
        # a baseline read AFTER the publish would adopt a marker that landed in
        # between as the build we loaded, so that update would be invisible to
        # this process for the rest of its life, with no log line at all. QA
        # round 1 reproduced exactly that (Q2: 3 of 7 flips issued immediately
        # after the record appeared were swallowed) using this repo's own
        # evidence driver. `LOP_BUILD_PREFIX` is the e2e-only override the
        # reader honours; production reads `sys.prefix`.
        boot_build = buildwatch.boot_build()
        # ARMED BEFORE THE RECORD EXISTS, and the order is load-bearing rather
        # than tidy. The record PUBLISHES the capability, so a record written
        # before the handler was installed would invite a caller to send SIGUSR1
        # to a process whose default answer to that signal is death. "Armed"
        # means the handler is in place; the task that acts on a request is
        # started further down, once the scheduler is up and the record exists.
        reload_stop = asyncio.Event()
        reload_watch = serve_reload.install(app, stop=reload_stop)
        # THE LOCAL SURFACE KEYS (file-serving RFC §4.1): minted before the
        # record exists, for the same reason claim_key is -- a reader that finds
        # the record a millisecond later must find the credential it needs. The
        # generation counter lives beside the records and bumps once per
        # announced boot, so a surface holding a pre-restart token is
        # classifiable as stale (Phase A: treated as absent, logged once). The
        # seed and the URL signing key never leave this process; see
        # ``server/utils/local_tokens.py``.
        serve_dir = session_registry.ensure_run_dir(config_dir, serve_registry.SERVE_RUN_DIRNAME)
        surface_keys = local_tokens.mint_process_keys(
            generation=local_tokens.bump_generation(serve_dir / local_tokens.GENERATION_FILENAME)
        )
        serve_record = serve_registry.build_record(
            instance_id=app.state.instance_id,
            announced=announced,
            # The capability the record publishes and the handler just installed
            # are ONE decision, so the record is told what `install` actually
            # did rather than what the process looks like: a --reload child, a
            # boot with no listener of its own and a platform without asyncio
            # signal handlers all answer None, and all three would be lying if
            # this read `listener_fd is not None` instead.
            reloadable=reload_watch is not None,
            rolling_reload_contract=serve_reload.rolling_contract(app),
            access_token=surface_keys.access_token,
            boot_generation=surface_keys.generation,
            # Provenance for a supervisor that re-anchors onto the successor
            # (Desktop identity re-anchor, #6219/#6220): the predecessor this
            # listener was handed off from; 0 for a normally started daemon.
            handoff_from_pid=(
                successor_handoff_commit.predecessor_pid
                if successor_handoff_commit is not None
                else 0
            ),
        )
        # The config root resolved above, passed explicitly: the publisher pins
        # the directory it publishes into for its whole life, so a heartbeat can
        # never land in a different root than the one this process was started
        # with.
        serve_publisher = serve_registry.publisher(serve_record, root=config_dir)
        app.state.serve_record = serve_record
        # The publisher goes on state TOO, not just its heartbeat Task: the
        # claim route has to refresh the record's ``desktop`` field when it
        # accepts a claim, and re-deriving a publisher there would mean
        # rebuilding the record — which re-mints ``claim_key`` and silently
        # invalidates the app's proof of ownership. Publishing through the
        # object that owns this record is the only cheap, non-destructive way
        # to rewrite it (see ``accept_claim`` and its caller).
        app.state.serve_publisher = serve_publisher
        # One task on the loop, cancelled below. The record is rewritten whole
        # by the shared `publish`, so its atomicity and 0600/0700 permissions
        # are the session registry's, not re-implemented here.
        serve_heartbeat = asyncio.create_task(serve_registry.heartbeat_loop(serve_publisher))
        app.state.serve_heartbeat = serve_heartbeat

        # Announce changed builds, but deliberately pass NO exit callback.
        # This process owns legacy scheduled/async work; shutdown below cancels
        # SchedulerService._run_tasks. A marker proves neither a safe drain nor
        # a ready successor, so production must keep serving, never latch/exit.
        # Clients must not release SSE/watch leases merely on these fields.
        # The poll lives beside its publisher because the record is its channel.
        #
        # NOT ON A `--reload` CHILD (`serve_registry.is_reload_child`): that
        # child's port belongs to uvicorn's supervisor, so a child that retired
        # would remove its record and leave the parent accepting on a socket
        # with nothing behind it — a daemon a reader cannot see and cannot
        # explain (QA round 1, Q3). A dev-mode supervisor is not a production
        # daemon and has no successor to hand the socket to.
        if not serve_registry.is_reload_child(app):
            retire_stop = asyncio.Event()
            retire_task = asyncio.create_task(
                serve_retire.retirement_poll(
                    app, serve_publisher, stop=retire_stop, boot=boot_build
                )
            )
            # Observed, not merely held: the task is cancelled at teardown and
            # nothing else ever awaits it, so a task that DIED would be silent —
            # a daemon still serving with stale build announcements and no
            # explanation of why its record stopped tracking the install.
            retire_task.add_done_callback(serve_retire.observe_poll)
            app.state.serve_retire = retire_task
            app.state.serve_retire_stop = retire_stop

            # A REQUESTED reload, which is a different question from the
            # announcement above and deliberately not part of its poll. The poll
            # answers "is another build on disk" and must never act on it alone
            # (a marker proves neither a ready successor nor that
            # scheduler-owned work can stop). A reload answers "an operator asked
            # this daemon to move onto the build the pointer names", and it CAN
            # act, because it keeps this pid, this socket, this cwd and this
            # environment: there is no successor to be ready, and nothing outside
            # this process has to bring it back. `serve_reload`'s module docstring
            # carries the whole argument and the fail-closed rules.
            #
            # `reload_watch` is None on every boot that could not be armed, and
            # that is exactly the set of daemons whose record published
            # `reloadable: false` — so the capability a reader sees and the task
            # it can wake are the same decision, made once.
            if reload_watch is not None:
                reload_task = asyncio.create_task(reload_watch.run())
                reload_task.add_done_callback(serve_reload.observe_reload)
                app.state.serve_reload = reload_task

        # THE EVENT-LOOP WATCHDOG (serve wedges of pids 11196 and 9633, 2026-11-11):
        # a thread that dumps every thread's traceback when the loop stops beating
        # and, past a hard bound, re-execs this daemon in place (``loop_watchdog``
        # carries the thresholds' measurement and the drain invariants). Only on an
        # ANNOUNCED daemon: an unannounced boot (tests, ad-hoc apps) has no record a
        # client relies on and no address a re-exec could re-serve.
        try:
            loop_guard, loop_beat = serve_loop_watchdog.install(app, config_dir)
        except Exception:  # noqa: BLE001 — a diagnostic must never fail startup
            logger.warning("serve loop watchdog could not start", exc_info=True)

        # IDLE-GATED CYCLIC GC (serve stalls of 2026-12/2027-01): every
        # multi-second serve loop stall landed inside a Gen-2 cyclic-GC pause
        # (gc-pauses-<pid>.log), and CPython's automatic Gen-2 trigger (both the
        # allocation threshold and the long_lived_pending growth rule) cannot be
        # scheduled around a user request. Gate it on the same ANNOUNCED daemon
        # as the watchdog above: `install_serve_idle_gc` then disables automatic
        # collection, keeps the Gen-0/Gen-1 cadence on `executors.background`,
        # and runs Gen-2 only when no desktop interaction is in flight or was
        # finished within the quiet window, bounded by a hard defer cap.
        # Unannounced in-process boots (tests) keep stock GC so disabling the
        # collector never leaks into a test worker's own heap. Stopped (with GC
        # re-enabled) at teardown BEFORE the executor shuts down.
        try:
            from local_operator.gc_policy import install_serve_idle_gc

            install_serve_idle_gc(executors.background)
        except Exception:  # noqa: BLE001 — collector policy must never fail startup
            logger.warning("serve idle GC scheduler could not start", exc_info=True)

    if successor_handoff is None:
        _publish_announced_daemon()

    await _let_handoff_warm_advance()
    phases.mark("serve record + reload watch")
    await _let_handoff_warm_advance()
    phases.mark("loop watchdog")
    # THE HUB UPDATE RUNNER: one asyncio task per daemon, started AFTER the serve
    # record and the reload task so readiness is never delayed by it (its first
    # tick waits ~45 s; see ``hub_sync.runner``). It runs for a bare-uvicorn daemon
    # too — it is deliberately not tied to the serve record — and it is the SAME
    # object the ``/v1/desktop/hub/...`` routes call, so the timer and the buttons
    # share one lock. Imported here, inside the lifespan, not at module scope: the
    # server-shape import guard fails the build if a boot pulls the hub/model stack.
    #
    # ``never raises`` is the runner's contract, but the START is wrapped anyway:
    # a broken hub module must cost the user auto-update, never the daemon.
    hub_sync_task: asyncio.Task[None] | None = None
    org_team_check_task: asyncio.Task[None] | None = None
    try:
        from local_operator.hub_sync.runner import HubSyncRunner

        def _auth_store() -> Any:
            # The store the desktop login owns, once a request has created it (a
            # token refresh then persists in the one place the login lives). None
            # before that: the resolver then opens a short-lived store itself.
            host = getattr(app.state, "desktop_auth", None)
            return getattr(host, "store", None)

        app.state.hub_sync = HubSyncRunner(
            config_manager=app.state.config_manager,
            auth_store_provider=_auth_store,
            env_config=app.state.env_config,
        )
        if successor_handoff is not None:
            app.state.hub_sync.begin_reload()
        else:
            hub_sync_task = asyncio.create_task(app.state.hub_sync.run_forever())
            org_team_check_task = asyncio.create_task(app.state.hub_sync.run_org_team_checks())
    except Exception:  # noqa: BLE001 - auto-update is optional; the daemon is not
        logger.warning("hub update runner could not start", exc_info=True)
        app.state.hub_sync = None

    await _let_handoff_warm_advance()
    phases.mark("hub runner")

    # Declare post-commit service handles upfront so both normal boot and
    # ready-successor post-ACK activation populate the exact same teardown slots.
    temporary_sweeper_started = False
    orphan_sweep_task: asyncio.Task[None] | None = None
    guard_producers_task: asyncio.Task[None] | None = None
    app.state.org_hub_boot_thread = None
    settings_intents_resume: asyncio.Task[int] | None = None
    answer_intents_resume: asyncio.Task[int] | None = None
    remote_attention_task: asyncio.Task[None] | None = None
    app.state.boot_ssl_prewarm_task = None
    app.state.boot_sidebar_ready = None
    app.state.library_indexer = None
    app.state.boot_warmup_task = None
    idle_update_task: asyncio.Task[None] | None = None
    post_ready: list[asyncio.Task[None]] = []
    post_handoff_activation_task: asyncio.Task[None] | None = None

    from local_operator.async_http import bundled_ssl_context, remember_missing_sniffio
    from local_operator.team_bridge.http_pool import bind_hub_pool, unbind_hub_pool

    async def _publish_rolling_reload_contract(
        publisher: session_registry.RecordPublisher,
    ) -> None:
        try:
            contract = serve_reload.rolling_contract(app)
            await asyncio.to_thread(publisher.heartbeat, rolling_reload_contract=contract)
        except Exception:  # noqa: BLE001 — failed publication never authorizes reload
            logger.warning("rolling reload capability could not be published", exc_info=True)

    async def _prewarm_ssl_context() -> None:
        if warmup_cancelled.is_set():
            return
        try:
            await run_background(executors, bundled_ssl_context)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — SSL prewarm is strictly best-effort
            logger.debug("bundled SSL context prewarm unavailable", exc_info=True)

    async def _start_post_commit_side_services(
        *, pre_ready_done: frozenset[str] = frozenset()
    ) -> None:
        nonlocal temporary_sweeper_started, orphan_sweep_task, guard_producers_task
        nonlocal org_hub_thread, settings_intents_resume, answer_intents_resume
        nonlocal remote_attention_task, boot_ssl_prewarm_task, boot_warmup_task
        nonlocal idle_update_task
        # THE TEMPORARY-CHAT SWEEPER. Hosted here too (not only by session
        # processes) so a temporary chat still expires when the desktop is open and
        # every runtime has gone: the delegated sweep runs only inside a session.
        # One daemon thread; the first pass waits a full cadence.
        try:
            from local_operator.session.cleanup import start_temporary_sweeper

            temporary_sweeper_started = start_temporary_sweeper(
                app.state.config_manager, config_dir, actor="desktop-server"
            )
        except Exception:  # noqa: BLE001 - housekeeping never fails the daemon
            logger.warning("temporary-chat sweeper could not start", exc_info=True)

        await _let_handoff_warm_advance()
        # THE ORPHAN SWEEP (``asks/orphans.py``): settles inbox rows and ask-index
        # entries whose conversation left this device by a path that did not
        # cascade (a manual rm, a crash mid-move), so a "Waiting on you" row can
        # never outlive its conversation for more than one interval. One pass shortly
        # after boot, then every ``SWEEP_INTERVAL_S``; index-driven and bounded, so
        # a pass costs O(sessions with asks or inbox rows), never a store scan.
        try:
            from local_operator.asks.orphans import run_forever as run_orphan_sweep

            orphan_sweep_task = asyncio.create_task(
                run_orphan_sweep(config_dir, executors=executors),
                name="orphan-sweep",
            )
        except Exception:  # noqa: BLE001 - housekeeping never fails the daemon
            logger.warning("orphan sweep could not start", exc_info=True)

        await _let_handoff_warm_advance()
        # RADIENT GUARD BACKGROUND PRODUCERS (slice L3). The loop's every tick
        # first stats ``guard/consent.sqlite3`` and returns when it is absent, so a
        # non-Team install (or a member who never consented) makes zero network
        # calls and writes no file; see ``guard/producers.py``.
        try:
            from local_operator.guard.producers import (
                run_forever as run_guard_producers,
            )

            guard_producers_task = asyncio.create_task(
                run_guard_producers(app.state.config_manager.config_dir),
                name="guard-producers",
            )
        except Exception:  # noqa: BLE001 - Guard telemetry never fails the daemon
            logger.debug("guard producers could not start", exc_info=True)

        await _let_handoff_warm_advance()
        # THE ORG AGENT HUB GATE at daemon start: refresh the cached Radient Team
        # eligibility and enrol new org items, on a daemon thread so readiness
        # never waits on a memberships read. Never raises; ineligible = no-op.
        # The thread handle is kept so the teardown can join it: it atomically
        # rewrites ``hub/org_catalogue.json`` under the config root, and a daemon
        # still mid-write when the lifespan returns races whoever removes or reuses
        # that root next (CI: a test's ``rmtree`` hit its ``.tmp`` file vanishing).
        try:
            from local_operator.hub_org import enrol as hub_org_enrol

            org_hub_thread = hub_org_enrol.on_boundary(
                app.state.config_manager.config_dir, "daemon-start"
            )
        except Exception:  # noqa: BLE001 - the org hub is optional; the daemon is not
            logger.debug("org hub gate refresh could not start", exc_info=True)
        app.state.org_hub_boot_thread = org_hub_thread

        await _let_handoff_warm_advance()
        phases.mark("daemon hooks")
        # DURABLE SETTINGS INTENTS RESUME AT BOOT. A model/effort/fast/cwd pick is
        # written to ``sessions/<id>/settings-intent.json`` and applied in the
        # background; the desktop's self-spawned backend does not outlive an app
        # quit, so a pick still applying when the app closed is re-armed here. In
        # the background: startup must not wait on a glob, and the apply itself
        # needs nothing that is not already up.
        try:
            desktop_settings_intents_routes = await desktop_settings_intents.resolved_off_loop(app)
            settings_intents_resume = asyncio.create_task(
                desktop_settings_intents_routes.ensure_applier(app).resume(),
                name="settings-intents-resume",
            )
        except Exception:  # noqa: BLE001 — a resume failure must never fail startup
            logger.warning("settings intents could not be resumed", exc_info=True)

        await _let_handoff_warm_advance()
        # DURABLE ANSWER INTENTS RESUME AT BOOT, for the same reason: an answer
        # accepted with 202 is fsynced to ``<config_dir>/answer-intents/<id>.json`` and
        # applied in the background, so one still pending when the app closed (or
        # when a retiring daemon handed over) is re-armed here.
        try:
            desktop_answer_intents_routes = await desktop_answer_intents.resolved_off_loop(app)
            answer_intents_resume = asyncio.create_task(
                desktop_answer_intents_routes.resume_answer_intents(app),
                name="answer-intents-resume",
            )
        except Exception:  # noqa: BLE001 — a resume failure must never fail startup
            logger.warning("answer intents could not be resumed", exc_info=True)

        await _let_handoff_warm_advance()
        # REMOTE ATTENTION, hosted where no TUI is needed (remote-session parity): a
        # turn that finishes, or a ``notify``, on a mesh node reaches THIS device's
        # inbox when this device started that session. The TUI hosts the same
        # watcher; the store's episode digest keeps the two to one row. A device in
        # no mesh pays one directory check per poll (``peer_rows`` short-circuits).
        try:
            from local_operator.notifications import remote_attention

            remote_attention_task = asyncio.create_task(
                remote_attention.run_forever(
                    app.state.config_manager.config_dir,
                    executors=executors,
                ),
                name="remote-attention-watch",
            )
        except Exception:  # noqa: BLE001 — a forwarder must never fail startup
            logger.warning("remote attention watch could not start", exc_info=True)

        await _let_handoff_warm_advance()
        if "ssl" in pre_ready_done:
            boot_ssl_prewarm_task = None
            app.state.boot_ssl_prewarm_task = None
        else:
            boot_ssl_prewarm_task = asyncio.create_task(
                _prewarm_ssl_context(),
                name="boot-ssl-context-prewarm",
            )
            app.state.boot_ssl_prewarm_task = boot_ssl_prewarm_task
        await _let_handoff_warm_advance()
        phases.mark("intents + hub pool")

        await _let_handoff_warm_advance()
        # TWO-WAVE PAINT-AWARE BOOT WARMUP COORDINATOR.
        # On an announced daemon (real ``lop serve`` / desktop backend / reload
        # child), all five warmers stagger behind initial yield + active paint holds
        # in two waves on ``executors.background`` so first paint gets an
        # uncontested GIL. On an unannounced in-process boot (e.g. ``TestClient``),
        # the library indexer and project-registry warm start eagerly before
        # ``yield`` to keep lifespan/read-isolation test contracts green while the
        # remaining warmers still run through the coordinator.
        stagger_all = announced is not None
        app.state.boot_sidebar_ready = (
            asyncio.Event() if stagger_all and desktop_posture().enabled else None
        )
        if not stagger_all:
            try:
                _invoke_start_index_prewarm(config_dir, executors)
            except Exception:  # noqa: BLE001 — a warm-up must never be the failure
                logger.debug("index prewarm unavailable at startup", exc_info=True)
            try:
                from local_operator.library.indexer import ensure_started, is_running

                already_running = is_running(config_dir)
                started = ensure_started(config_dir)
                app.state.library_indexer = started
                if not already_running:
                    owned_library_indexer[0] = started
            except Exception:  # noqa: BLE001 — indexing must never be the failure
                logger.debug("library indexer unavailable at startup", exc_info=True)
            try:
                from local_operator.notifications.items import (
                    warm_shared_project_registry,
                )

                warm_shared_project_registry(config_dir)
            except Exception:  # noqa: BLE001 — a warm-up must never be the failure
                logger.debug("inbox project warm unavailable at startup", exc_info=True)

        boot_warmup_task = asyncio.create_task(
            _boot_warmup_coordinator(
                app,
                config_dir,
                executors,
                stagger_all=stagger_all,
                cancelled=warmup_cancelled,
                owned_library_indexer=owned_library_indexer,
                boot_side_tasks_gate=boot_side_tasks_gate,
                hydration_task=boot_hydration_task,
                pre_ready_done=pre_ready_done,
            ),
            name="boot-warmup-coordinator",
        )
        app.state.boot_warmup_task = boot_warmup_task

        if hasattr(app.state, "desktop_idle_update_control"):
            from local_operator.server import desktop_idle_update

            idle_update_task = asyncio.create_task(
                desktop_idle_update.run(app, settings_intents_resume), name="desktop-idle-update"
            )
        await _let_handoff_warm_advance()
        phases.mark("warmup arm")
        # WORK THAT WAITS FOR READINESS. Request-independent boot work used to be
        # awaited in the body above, inside the measured 1.363 s pre-yield stretch
        # the moving client's first fetch->headers waited behind (0.136.11 serve
        # move). Neither task is needed to answer a request: the pairing-attest
        # socket fails closed until it exists, and the record's rolling contract
        # reads "unknown" (refuse the reload) until published. Created here so
        # their first step runs on the loop turn after ``yield`` hands readiness to
        # uvicorn, and settled in the shutdown half below.
        post_ready.append(
            asyncio.create_task(_start_mesh_pairing_attest(), name="mesh-pairing-attest")
        )
        if serve_publisher is not None and reload_watch is not None:
            post_ready.append(
                asyncio.create_task(
                    _publish_rolling_reload_contract(serve_publisher),
                    name="rolling-reload-contract",
                )
            )

    # ONE HUB CONNECTION POOL FOR THE SERVER LOOP. Bound before ``yield`` so
    # requests served immediately upon cutover share the pool; closed on both
    # abort and normal shutdown.
    bind_hub_pool()
    remember_missing_sniffio()

    if successor_handoff is not None:
        # Ready-successor warm-boot gate: complete lazy route hydration and all
        # pure read-only in-memory warmups BEFORE signalling READY (while the
        # incumbent is still 100% open) so the cutover and immediate Desktop
        # reconnect find imports, route dispatch caches, SSL, tokenizer, model
        # catalogue, binding cache, and agent avatars already warm.
        # Kept inside the same cleanup ``try:`` as ``await_successor_handoff_commit``
        # so cancellation or failure during pre-READY warmup tears down boot
        # tasks, scheduler, hub_sync, event_broker, hub pool, and executors
        # cleanly without leaking resources.
        try:
            pre_ready_done = await _prewarm_ready_successor(
                app,
                config_dir,
                executors,
                boot_hydration_future=boot_hydration_future,
                cancelled=warmup_cancelled,
            )
            phases.mark("pre-ready warm")
            successor_handoff_commit = await serve_reload.await_successor_handoff_commit(
                app, successor_handoff
            )
        except BaseException as exc:
            warmup_cancelled.set()
            if isinstance(exc, serve_reload.HandoffAborted):
                logger.info("serve handoff: ready successor exiting before serving (%s)", exc)
            elif isinstance(exc, asyncio.CancelledError):
                logger.info("serve handoff: ready successor cancelled before serving")
            else:
                serve_reload.report_successor_boot_error(
                    successor_handoff, f"{type(exc).__name__}: {exc}"
                )
            pre_tasks: list[asyncio.Task[Any]] = [
                t
                for t in (
                    app.state.aida_boot_task,
                    app.state.librarian_boot_task,
                    app.state.bridge_connector_boot_task,
                    boot_listed_prewarm_task,
                    boot_hydration_task,
                    hub_sync_task,
                    org_team_check_task,
                )
                if t is not None
            ]
            for pre_task in pre_tasks:
                if not pre_task.done():
                    pre_task.cancel()
            if pre_tasks:
                await asyncio.gather(*pre_tasks, return_exceptions=True)
            desktop_sessions_host = getattr(app.state, "desktop_sessions", None)
            if desktop_sessions_host is not None:
                try:
                    await desktop_sessions_host.close()
                except Exception:  # noqa: BLE001 — teardown never masks abort
                    pass
                app.state.desktop_sessions = None
            if app.state.hub_sync is not None:
                app.state.hub_sync.stop()
                app.state.hub_sync = None
            await app.state.scheduler_service.shutdown()
            app.state.event_broker.close()
            try:
                await unbind_hub_pool()
            except Exception:  # noqa: BLE001 — teardown never masks abort
                pass
            await asyncio.to_thread(_stop_serve_idle_gc)
            try:
                await asyncio.to_thread(executors.shutdown, True, True)
            except Exception:  # noqa: BLE001 — teardown never masks abort
                pass
            if getattr(app.state, "executors", None) is executors:
                app.state.executors = None
            raise
        # COMMIT received and live listener adopted: keep serve record
        # unpublished, scheduler/hub fenced, and background tasks deferred
        # until AFTER ``create_server`` starts accepting and ``send_ack()``
        # succeeds (zero split-brain and zero leaked record if ACK fails,
        # and minimal pause_accept -> ACK cutover latency).
        phases.mark("handoff commit")
    else:
        await _start_post_commit_side_services()

    async def _activate_post_handoff_services(commit: serve_reload.HandoffCommitHandle) -> None:
        nonlocal boot_handoff_carried, boot_listed_prewarm_task
        nonlocal hub_sync_task, org_team_check_task
        try:
            # 1. Seed carried hot sessions FIRST (0 ms after ACK!) ahead of any
            #    registry/schedule disk scan so the active conversation's facade
            #    prewarm starts immediately and ``_let_handoff_warm_advance`` /
            #    ``_boot_warmup_coordinator`` yield to it cleanly.
            carried_ids = commit.hot_session_ids
            try:
                ds_routes = await desktop_sessions.resolved_off_loop(app)
                if carried_ids:
                    seeded = ds_routes.pool_for(app).seed_prewarm_handoff(carried_ids)
                    boot_handoff_carried = carried_ids
                    logger.warning(
                        "[facade-prewarm] ready-successor handoff consumed: "
                        "%d ids, seeded=%d, first=%s",
                        len(carried_ids),
                        seeded,
                        carried_ids[0],
                    )
                boot_listed_prewarm_task = asyncio.create_task(
                    ds_routes.arm_boot_listed_facade_prewarm(app, carried=carried_ids),
                    name="boot-listed-facade-prewarm",
                )
                app.state.boot_listed_prewarm_task = boot_listed_prewarm_task
            except Exception:  # noqa: BLE001 — warm hint never fails activation
                logger.debug("ready-successor facade prewarm unavailable", exc_info=True)

            # 2. Refresh agent metadata and load schedules off MainThread (now
            #    that the incumbent has drained and stopped accepting), then
            #    unfence scheduler.
            try:
                registry_svc = getattr(app.state, "agent_registry", None)
                if registry_svc is not None and hasattr(registry_svc, "refresh_now"):
                    await run_background(executors, registry_svc.refresh_now)
                await app.state.scheduler_service.load_all_agent_schedules()
            except Exception:  # noqa: BLE001 — never leave scheduler permanently fenced
                logger.warning(
                    "serve handoff: failed to load agent schedules after cutover",
                    exc_info=True,
                )
            finally:
                app.state.scheduler_service.end_reload()

            # 3. Unfence hub sync and start its background loops.
            if app.state.hub_sync is not None:
                app.state.hub_sync.end_reload()
                hub_sync_task = asyncio.create_task(app.state.hub_sync.run_forever())
                org_team_check_task = asyncio.create_task(app.state.hub_sync.run_org_team_checks())

            # 4. Start post-commit side services WITHOUT prematurely opening
            #    ``boot_side_tasks_gate``: ``_boot_warmup_coordinator`` opens it
            #    right after ``_wait_handoff_warm_settled`` so Aida/Librarian/
            #    Bridge boot tasks never race the seeded facade prewarm.
            await _start_post_commit_side_services(pre_ready_done=pre_ready_done)
        finally:
            if boot_warmup_task is None:
                boot_side_tasks_gate.set()

    def _on_handoff_serving() -> None:
        nonlocal post_handoff_activation_task
        assert successor_handoff_commit is not None
        # Send ACK FIRST. Raising here triggers ``ListenerOwner.attach_to_loop``
        # rollback + ``_on_handoff_error`` BEFORE any record is published or any
        # scheduler/hub/side task is unfenced.
        successor_handoff_commit.send_ack()
        # ACK succeeded: we are now the sole live owner of the bound listener.
        # Publish ``<successor_pid>.json`` synchronously so discovery sees the
        # successor immediately, then schedule post-ACK service activation.
        # Never raise back into ``attach_to_loop`` after ACK succeeded.
        try:
            _publish_announced_daemon(skip_prune=True)
        except Exception:  # noqa: BLE001 — listener is live; never tear it down
            logger.error(
                "serve handoff: failed to publish successor serve record after ACK",
                exc_info=True,
            )
        try:
            post_handoff_activation_task = running_loop.create_task(
                _activate_post_handoff_services(successor_handoff_commit),
                name="post-handoff-activation",
            )
        except Exception:  # noqa: BLE001 — listener is live; never tear it down
            logger.error(
                "serve handoff: failed to schedule post-handoff activation after ACK",
                exc_info=True,
            )

    def _on_handoff_error(exc: BaseException) -> None:
        # ``uvicorn.Server._serve`` propagates startup errors from
        # ``create_server`` / ``on_serving`` WITHOUT calling
        # ``lifespan.shutdown()``. Clean up every pre-yield resource
        # synchronously here so zero serve record or fenced task leaks.
        assert successor_handoff_commit is not None
        successor_handoff_commit.send_nack(exc)
        warmup_cancelled.set()
        for task in (
            getattr(app.state, "aida_boot_task", None),
            getattr(app.state, "librarian_boot_task", None),
            getattr(app.state, "bridge_connector_boot_task", None),
            boot_listed_prewarm_task,
            boot_hydration_task,
            hub_sync_task,
            org_team_check_task,
            serve_heartbeat,
            retire_task,
            reload_task,
            loop_beat,
            post_handoff_activation_task,
        ):
            if task is not None and not task.done():
                task.cancel()
        if loop_guard is not None:
            try:
                loop_guard.stop()
            except Exception:  # noqa: BLE001
                pass
        if serve_publisher is not None:
            try:
                serve_publisher.close()
            except Exception:  # noqa: BLE001
                pass
            app.state.serve_publisher = None
        if app.state.hub_sync is not None:
            try:
                app.state.hub_sync.stop()
            except Exception:  # noqa: BLE001
                pass
        scheduler_svc = getattr(app.state, "scheduler_service", None)
        if scheduler_svc is not None:
            try:
                scheduler_svc.scheduler.shutdown(wait=False)
            except Exception:  # noqa: BLE001
                pass
        broker = getattr(app.state, "event_broker", None)
        if broker is not None:
            try:
                broker.close()
            except Exception:  # noqa: BLE001
                pass
        _stop_serve_idle_gc()
        try:
            executors.shutdown(wait=False, cancel_futures=True)
        except Exception:  # noqa: BLE001
            pass
        if getattr(app.state, "executors", None) is executors:
            app.state.executors = None
        if getattr(running_loop, "_default_executor", None) is default_fallback:
            if isinstance(prior_default_executor, ThreadPoolExecutor):
                running_loop.set_default_executor(prior_default_executor)
            else:
                running_loop._default_executor = None  # type: ignore[attr-defined]
        try:
            default_fallback.shutdown(wait=False, cancel_futures=True)
        except Exception:  # noqa: BLE001
            pass
        if getattr(app.state, "default_executor", None) is default_fallback:
            app.state.default_executor = None
        app.state._prior_default_executor = None

    async def _settle_post_ready() -> None:
        """Await the post-ready tasks and close the listener one of them binds.

        Idempotent: a settled task gathers immediately and the listener slot
        is cleared once closed. Called in the teardown's ``try`` (so the
        pairing-attest listener stops accepting before the scheduler drains)
        and again from ``finally`` (so a teardown step that raised earlier
        cannot leave a task running or its socket open).
        """
        for task in post_ready:
            await asyncio.gather(task, return_exceptions=True)
        mesh_attest = getattr(app.state, "mesh_pairing_attest", None)
        if mesh_attest is not None:
            try:
                await mesh_attest.close()
            except Exception:  # noqa: BLE001 — teardown never raises
                logger.debug("mesh pairing attest close failed", exc_info=True)
            app.state.mesh_pairing_attest = None

    listener_owner = getattr(app.state, "listener_owner", None)
    if listener_owner is not None and hasattr(listener_owner, "attach_to_loop"):
        if successor_handoff is not None and successor_handoff_commit is not None:
            listener_owner.attach_to_loop(
                running_loop,
                substitute_master=True,
                target_port=successor_handoff.port,
                on_serving=_on_handoff_serving,
                on_error=_on_handoff_error,
            )
        else:
            listener_owner.attach_to_loop(running_loop)

    phases.report()
    yield
    app.state.boot_sidebar_ready = None
    warmup_cancelled.set()
    if post_handoff_activation_task is not None and not post_handoff_activation_task.done():
        post_handoff_activation_task.cancel()
        await asyncio.gather(post_handoff_activation_task, return_exceptions=True)
    if idle_update_task is not None:
        idle_update_task.cancel()
        await asyncio.gather(idle_update_task, return_exceptions=True)
    if remote_attention_task is not None:
        remote_attention_task.cancel()
        await asyncio.gather(remote_attention_task, return_exceptions=True)
    try:
        # Cancel and await the boot warmup coordinator BEFORE ``cancel_prewarm``
        # so Wave 2 cannot schedule a fresh index prewarm after cancellation.
        if boot_warmup_task is not None:
            boot_warmup_task.cancel()
            await asyncio.gather(boot_warmup_task, return_exceptions=True)
            app.state.boot_warmup_task = None
        if boot_ssl_prewarm_task is not None:
            if not boot_ssl_prewarm_task.done():
                boot_ssl_prewarm_task.cancel()
            await asyncio.gather(boot_ssl_prewarm_task, return_exceptions=True)
            app.state.boot_ssl_prewarm_task = None
        boot_peer_warm_task = getattr(app.state, "boot_peer_warm_task", None)
        if boot_peer_warm_task is not None:
            boot_peer_warm_task.cancel()
            await asyncio.gather(boot_peer_warm_task, return_exceptions=True)
            app.state.boot_peer_warm_task = None
        if boot_listed_prewarm_task is not None:
            if not boot_listed_prewarm_task.done():
                boot_listed_prewarm_task.cancel()
            await asyncio.gather(boot_listed_prewarm_task, return_exceptions=True)
            app.state.boot_listed_prewarm_task = None
        if boot_hydration_task is not None:
            if not boot_hydration_task.done():
                boot_hydration_task.cancel()
            await asyncio.gather(boot_hydration_task, return_exceptions=True)
            boot_hydration_task = None
        # Stop the settings-intent workers before the session pool closes under
        # them; an in-flight move is shielded and finishes on its own.
        if settings_intents_resume is not None:
            settings_intents_resume.cancel()
            await asyncio.gather(settings_intents_resume, return_exceptions=True)
        applier = getattr(app.state, "settings_applier", None)
        if applier is not None:
            await applier.close()
            app.state.settings_applier = None
        if answer_intents_resume is not None:
            answer_intents_resume.cancel()
            await asyncio.gather(answer_intents_resume, return_exceptions=True)
        answer_applier = getattr(app.state, "answer_applier", None)
        if answer_applier is not None:
            await answer_applier.close()
            app.state.answer_applier = None
        # The boot warms are optional work nobody waits on: stop them first, so a
        # model warm parked in a provider read cannot keep issuing requests while
        # the server drains (PR #2992 review MINOR-1). Never raises.
        try:
            from local_operator.session.index_prewarm import cancel_prewarm

            await cancel_prewarm()
        except Exception:  # noqa: BLE001 — teardown of a warm-up must never be the failure
            logger.debug("prewarm cancellation failed at shutdown", exc_info=True)
        if orphan_sweep_task is not None:
            orphan_sweep_task.cancel()
            await asyncio.gather(orphan_sweep_task, return_exceptions=True)
        if guard_producers_task is not None:
            guard_producers_task.cancel()
            await asyncio.gather(guard_producers_task, return_exceptions=True)
        if temporary_sweeper_started:
            try:
                from local_operator.session.cleanup import stop_temporary_sweeper

                stop_temporary_sweeper()
            except Exception:  # noqa: BLE001 — teardown never raises
                logger.debug("temporary sweeper stop failed", exc_info=True)
        if app.state.hub_sync is not None:
            app.state.hub_sync.stop()
        if hub_sync_task is not None:
            hub_sync_task.cancel()
            await asyncio.gather(hub_sync_task, return_exceptions=True)
        if org_team_check_task is not None:
            org_team_check_task.cancel()
            await asyncio.gather(org_team_check_task, return_exceptions=True)
        app.state.hub_sync = None
        # Remote onboarding keeps SSH workers/target leases across UI close.
        # Resolved off the loop like the other lazy route-module calls (a
        # resident module returns at once; a cold one imports on a worker).
        desktop_approvals_routes = await desktop_approvals.resolved_off_loop(app)
        await desktop_approvals_routes.drain(app)
        # Setup owns blocking service work; join it before closing auth or
        # allowing event-loop teardown to cancel the worker under its lease.
        try:
            desktop_tunnel_setup_routes = await desktop_tunnel_setup.resolved_off_loop(app)
            await desktop_tunnel_setup_routes.drain(app)
        except (ValueError, OSError, KeyError, TypeError):
            logger.warning(
                "Desktop tunnel setup finished with an unavailable response during shutdown"
            )
        # Clean up on shutdown
        desktop_auth = getattr(app.state, "desktop_auth", None)
        if desktop_auth is not None:
            await desktop_auth.close()
            app.state.desktop_auth = None
        desktop_feed_host = getattr(app.state, "desktop_feed", None)
        if desktop_feed_host is not None:
            await desktop_feed_host.close()
            app.state.desktop_feed = None
        desktop_sessions_host = getattr(app.state, "desktop_sessions", None)
        if desktop_sessions_host is not None:
            await desktop_sessions_host.close()
            app.state.desktop_sessions = None
        # A sessionless MCP test / sign-in owns a spawned server child until
        # its operation tears the manager down; cancelling and JOINING it here
        # runs that teardown, so a shutdown mid-operation leaves no orphan.
        mcp_host_state = getattr(app.state, "desktop_mcp_host", None)
        if mcp_host_state is not None:
            await mcp_host_state.close()
            app.state.desktop_mcp_host = None
        # Off-record panels belong to this HTTP lifetime, not the durable session.
        app.state.desktop_asides = None
        desktop_receipts = getattr(app.state, "desktop_receipts", None)
        if desktop_receipts is not None:
            desktop_receipts.close()
            app.state.desktop_receipts = None
        # Settle the post-ready tasks before reading what they installed: the
        # pairing-attest listener is bound there (``_start_mesh_pairing_attest``),
        # so a shutdown that beat it still closes the socket it bound, and the
        # rolling-contract write finishes rather than writing after teardown.
        # ``finally`` repeats it so a raise above cannot skip the settle.
        await _settle_post_ready()
        await app.state.scheduler_service.shutdown()

        app.state.config_manager = None
        app.state.agent_registry = None
        app.state.job_manager = None
        app.state.event_broker.close()
        app.state.event_broker = None
        app.state.env_config = None
        app.state.scheduler_service = None
    finally:
        # Ensure warmup coordinator is cancelled even if an earlier step raised.
        warmup_cancelled.set()
        if post_handoff_activation_task is not None and not post_handoff_activation_task.done():
            post_handoff_activation_task.cancel()
            await asyncio.gather(post_handoff_activation_task, return_exceptions=True)
        # The post-ready tasks and the pairing-attest listener they bind are
        # settled here too: a teardown step that raised above must not leave a
        # task running or its socket open (idempotent after the ``try`` did it).
        await _settle_post_ready()
        if boot_warmup_task is not None and not boot_warmup_task.done():
            boot_warmup_task.cancel()
            await asyncio.gather(boot_warmup_task, return_exceptions=True)
        app.state.boot_warmup_task = None
        if boot_ssl_prewarm_task is not None and not boot_ssl_prewarm_task.done():
            boot_ssl_prewarm_task.cancel()
            await asyncio.gather(boot_ssl_prewarm_task, return_exceptions=True)
        app.state.boot_ssl_prewarm_task = None
        if boot_listed_prewarm_task is not None and not boot_listed_prewarm_task.done():
            boot_listed_prewarm_task.cancel()
            await asyncio.gather(boot_listed_prewarm_task, return_exceptions=True)
        app.state.boot_listed_prewarm_task = None
        if boot_hydration_task is not None and not boot_hydration_task.done():
            boot_hydration_task.cancel()
            await asyncio.gather(boot_hydration_task, return_exceptions=True)
        boot_hydration_task = None
        # Always close desktop feed and session pool (including its shared
        # AttentionCoordinator) before shutting down server executors.
        desktop_feed_host = getattr(app.state, "desktop_feed", None)
        if desktop_feed_host is not None:
            try:
                await desktop_feed_host.close()
            except Exception:  # noqa: BLE001 — teardown of feed never raises
                logger.debug("desktop feed close failed at shutdown", exc_info=True)
            app.state.desktop_feed = None
        desktop_sessions_host = getattr(app.state, "desktop_sessions", None)
        if desktop_sessions_host is not None:
            try:
                await desktop_sessions_host.close()
            except Exception:  # noqa: BLE001 — teardown of session pool never raises
                logger.debug("desktop sessions close failed at shutdown", exc_info=True)
            app.state.desktop_sessions = None
        # Always close any persistent WAL handle on desktop_receipts so no
        # open mmap outlives a test tmp_path (prevents SIGBUS on cleanup).
        desktop_receipts = getattr(app.state, "desktop_receipts", None)
        if desktop_receipts is not None:
            try:
                desktop_receipts.close()
            except Exception:  # noqa: BLE001 — teardown of receipt handle never raises
                logger.debug("desktop receipts close failed at shutdown", exc_info=True)
            app.state.desktop_receipts = None
        computer_host_client = getattr(app.state, "computer_host_client", None)
        if computer_host_client is not None:
            try:
                await computer_host_client.aclose()
            except Exception:  # noqa: BLE001 — teardown never raises
                logger.debug("computer host client close failed at shutdown", exc_info=True)
            app.state.computer_host_client = None
        # Close the hub pool even when the teardown above raised: a socket left
        # open past the loop's exit can never be closed. Never raises.
        try:
            await unbind_hub_pool()
        except Exception:  # noqa: BLE001 — teardown of a socket pool must never be the failure
            logger.debug("hub http pool close failed at shutdown", exc_info=True)
        # Close the shared Radient STT keep-alive transport alongside the hub
        # pool so no pooled TCP/TLS socket outlives daemon shutdown. Never raises.
        try:
            from local_operator.stt.cascade import close_radient_stt_transport

            close_radient_stt_transport()
        except Exception:  # noqa: BLE001 — teardown of a socket pool must never be the failure
            logger.debug("radient stt http pool close failed at shutdown", exc_info=True)
        # The org-hub gate refresh writes under the config root too (see where
        # it starts); wait for it before the indexer and before the lifespan
        # returns. Bounded, because its memberships read is a network call:
        # shutdown is not held hostage, but a thread that outlives the bound is
        # logged rather than silently assumed done. Off the loop, like the join
        # below.
        if org_hub_thread is not None and org_hub_thread.is_alive():
            try:
                await asyncio.to_thread(org_hub_thread.join, 5.0)
                if org_hub_thread.is_alive():
                    logger.warning(
                        "org hub boundary thread still running at shutdown; "
                        "it may write under the config root"
                    )
            except Exception:  # noqa: BLE001 — teardown of a background refresh never raises
                logger.debug("org hub boundary join failed at shutdown", exc_info=True)
        # Stop the retirement poll BEFORE shutting down ``ServerExecutors`` so
        # its ``OffLoopBuildRead`` watcher (which uses ``executors.buildwatch``)
        # cannot race a shutdown executor or rewrite the serve record on the way
        # out.
        if retire_stop is not None:
            retire_stop.set()
        if retire_task is not None:
            retire_task.cancel()
            await asyncio.gather(retire_task, return_exceptions=True)
        # Shut down priority-isolated server executors BEFORE stopping the
        # library indexer so any in-flight Wave 2 ``_start_library_indexer``
        # worker has finished recording ownership and zero executor threads
        # outlive lifespan teardown.
        # The idle-GC scheduler is a long-running task ON that background lane:
        # stop it first so it exits and re-enables cyclic GC before the
        # executor waits on its threads.
        await asyncio.to_thread(_stop_serve_idle_gc)
        try:
            await asyncio.to_thread(executors.shutdown, True, True)
        except Exception:  # noqa: BLE001 — teardown of executors never raises
            logger.debug("server executors shutdown failed", exc_info=True)
        if getattr(app.state, "executors", None) is executors:
            app.state.executors = None
        # The library indexer this boot started (see the startup block for the
        # SIGBUS this prevents). Never raises: a derived index that will not stop
        # is logged, not allowed to abort the rest of the teardown; it sits in
        # ``finally`` so a raise earlier in the teardown cannot leak the threads. ``stop``
        # joins with its own 5 s bound and the loops honour the stop flag
        # between units of work, so this does not hold shutdown on a long scan.
        library_indexer = owned_library_indexer[0]
        if library_indexer is not None:
            try:
                from local_operator.library.indexer import stop_started

                # Off the loop: the joins block, and the loop still serves the
                # rest of the teardown (and the watchdog) while they run.
                await asyncio.to_thread(stop_started, library_indexer)
            except Exception:  # noqa: BLE001 — teardown of a derived index never raises
                logger.debug("library indexer stop failed at shutdown", exc_info=True)
        app.state.library_indexer = None
        app.state.harness_import_service = None
        # The record outlives nothing: it is removed here, LAST, and under
        # `finally:` so that no exit path can leave a file behind claiming a
        # live daemon at a port nothing listens on. The heartbeat keeps running
        # through the teardown above on purpose — the process is still alive
        # and still answering, so `live` is the truthful classification until
        # the listener actually closes; a wedged record is what a reader would
        # see if the teardown hung, which is also true.
        #
        # The removal itself is best-effort by contract (the shared
        # `unpublish` swallows a missing file): a SIGKILLed daemon leaves its
        # record for the next `scan` to reap, and an exit path must never raise
        # over a file that a reader already reaped for us.
        # Both only exist when a record was published; a boot that was not
        # announced has neither a task to cancel nor a file to remove.
        #
        # The retirement poll goes FIRST: a teardown is already an exit, and a
        # poll that announced a retirement mid-teardown would rewrite the record
        # on the way out with a handover that the shutdown then makes. `stop`
        # ends a poll parked in its notice wait; the cancel covers one parked in
        # its check sleep, where the event is not what it awaits.
        # The loop watchdog stops FIRST: a teardown can legitimately hold the
        # loop for longer than the stall bound, and a re-exec mid-teardown would
        # resurrect a daemon its operator just stopped.
        if loop_guard is not None:
            loop_guard.stop()
        if loop_beat is not None:
            loop_beat.cancel()
        if reload_stop is not None:
            reload_stop.set()
        if reload_task is not None:
            reload_task.cancel()
            await asyncio.gather(reload_task, return_exceptions=True)
        # Clear the one-way latch, unconditionally: `app` is a module-level
        # singleton, and a lifecycle that left it set would make the NEXT boot in
        # this process refuse every desktop session (the tests' lifespan reuse is
        # the case that matters, and production's single boot is unaffected).
        app.state.serve_retiring = False
        app.state.serve_retire = None
        app.state.serve_retire_stop = None
        app.state.serve_reload = None
        app.state.serve_reload_pending = False
        if listener_owner is not None and hasattr(listener_owner, "detach_from_loop"):
            listener_owner.detach_from_loop()
        if successor_handoff_commit is not None:
            successor_handoff_commit.close()
        if serve_heartbeat is not None and serve_publisher is not None:
            serve_heartbeat.cancel()
            await asyncio.gather(serve_heartbeat, return_exceptions=True)
            if getattr(app.state, "serve_publisher", None) is serve_publisher:
                serve_publisher.close()
        app.state.serve_record = None
        app.state.serve_publisher = None
        app.state.serve_heartbeat = None
        # Restore the loop's prior default executor and shut down our bounded
        # fallback pool LAST, after every ``asyncio.to_thread`` teardown call
        # above has finished.
        if getattr(running_loop, "_default_executor", None) is default_fallback:
            if isinstance(prior_default_executor, ThreadPoolExecutor):
                running_loop.set_default_executor(prior_default_executor)
            else:
                # ``BaseEventLoop.set_default_executor`` rejects ``None``;
                # clearing ``_default_executor`` restores CPython's lazy default
                # so later code sharing the same loop never hits a shut-down pool.
                running_loop._default_executor = None  # type: ignore[attr-defined]
        try:
            default_fallback.shutdown(wait=True, cancel_futures=True)
        except Exception:  # noqa: BLE001 — teardown of executors never raises
            logger.debug("default fallback executor shutdown failed", exc_info=True)
        if getattr(app.state, "default_executor", None) is default_fallback:
            app.state.default_executor = None
        app.state._prior_default_executor = None


def _default_fastapi_telemetry_kwargs(
    fastapi_cls: type[FastAPI] = FastAPI,
) -> dict[str, Any]:
    """Disable FastAPI's native OpenTelemetry auto-instrumentation by default.

    FastAPI >= 0.153 enables native OpenTelemetry middleware unless disabled;
    when paired with ``opentelemetry-api 1.46.0`` (which moved
    ``ProxyLoggerProvider`` and made ``opentelemetry._logs.get_logger()``
    keyword-only after ``name``), unconfigured apps crash with HTTP 500
    ``TypeError`` on every route including ``/health``.

    Checking the ``__init__`` signature keeps full compatibility with older
    FastAPI releases (e.g. 0.143) that predate the ``telemetry`` parameter.
    Operators who explicitly want FastAPI's OpenTelemetry auto-configuration
    can opt in by setting ``FASTAPI_OTEL_AUTO_CONFIGURE=true`` (or ``1`` /
    ``yes``).
    """
    if "telemetry" not in inspect.signature(fastapi_cls.__init__).parameters:
        return {}
    if os.environ.get("FASTAPI_OTEL_AUTO_CONFIGURE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        return {}
    return {
        "telemetry": {
            "tracing": False,
            "metrics": False,
            "logs": False,
            "auto_configure": False,
        }
    }


app = FastAPI(
    title="Local Operator API",
    description="REST API interface for Local Operator agent",
    version=version("local-operator"),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    openapi_tags=[
        {"name": "Health", "description": "Health check endpoints"},
        {"name": "Chat", "description": "Chat generation endpoints"},
        {"name": "Agents", "description": "Agent management endpoints"},
        {"name": "Jobs", "description": "Job management endpoints"},
        {"name": "Configuration", "description": "Configuration management endpoints"},
        {"name": "Credentials", "description": "Credential management endpoints"},
        {"name": "Models", "description": "Model management endpoints"},
        {"name": "Schedules", "description": "Schedule management endpoints"},  # Added
        {"name": "Transcription", "description": "Audio transcription endpoints"},  # Added
        {"name": "Static", "description": "Static file hosting endpoints"},
    ],
    **_default_fastapi_telemetry_kwargs(),
)


#: Legacy CONTROL routes outside the agent/job families, gated on every method.
#:
#: The agent and job families are deliberately absent: they are enumerated from
#: the router by :func:`_legacy_gate_matchers` so a newly added route under them
#: is gated BY DEFAULT. This set is only the flat singleton paths, which have no
#: id segment and no family to walk.
#:
#: ``/v1/agent-name-availability`` is here because a route can be flat, read-only
#: and carry no credential of its own and still be the wrong thing to leave open:
#: it is EGRESS this machine performs on an unauthenticated caller's behalf (the
#: hub is asked whether a name is free), on an app whose ``CORSMiddleware``
#: allows every origin, so a page the operator merely visited could drive it. The
#: prefix families cannot see it — ``"/v1/agent-name-availability".startswith(
#: "/v1/agents")`` is False, the hyphen is not a segment boundary — which is why
#: ``test_managed_gate_covers_every_control_surface_route`` walks the ROUTERS
#: rather than the prefixes and fails when a route like this appears without an
#: entry here.
#:
#: ``/v1/memberships`` joined for the same class of reason as
#: ``/v1/agent-name-availability``: it is EGRESS this machine performs on the
#: caller's behalf — the hub is asked, with the operator's stored OAuth access
#: token, which organizations the signed-in account belongs to — and the path
#: spells no prefix family. The team surfaces are gated wholesale by their own
#: prefix below, because both of them spend that same token.
_LEGACY_CONTROL_PATHS = frozenset(
    {
        "/v1/agent-name-availability",
        "/v1/config",
        "/v1/config/system-prompt",
        "/v1/credentials",
        "/v1/memberships",
        "/v1/models",
        "/v1/stt/paths",
        "/v1/stt/transcriptions",
        "/v1/tools/speech",
        "/v1/transcriptions",
        "/v1/tts/paths",
    }
)

#: Route families gated wholesale in managed mode. Everything the router
#: publishes under these prefixes reads or mutates the same tenant's data:
#: agent inventory and names, working-directory paths (the filesystem layout of
#: the user's machine), conversation content, system prompts, execution
#: variables, exported agent ZIPs, and job history.
#:
#: ``/v1/schedules`` is here because a schedule is not a record, it is DELAYED
#: EXECUTION. Both writes on the surface -- the agent-scoped ``POST`` and
#: ``PATCH /v1/schedules/{id}`` -- hand their ``prompt`` to
#: ``SchedulerService.add_or_update_job``, which registers ``_trigger_agent_task``
#: on APScheduler. Whatever text reaches them is later run BY THE USER'S OWN
#: AGENT, with that agent's tools and credentials and nobody watching. An
#: unauthenticated cross-origin caller reaching either one is arbitrary code
#: execution on a delay, not a defaced field, so this family cannot sit at a
#: weaker posture than the agent inventory it schedules work against.
#:
#: ``/v1/teams`` is the organization-sharing family's (team publish and pull):
#: both routes are EGRESS this machine makes with the operator's stored Radient
#: OAuth access token — they read and publish organization content through the
#: hub as the signed-in PERSON — so they cannot sit at a weaker posture than the
#: agent routes that spend the same credential.
#:
#: ``/v1/chat`` is the family that STARTS AN AGENT TURN. ``POST /v1/chat`` and
#: its agent-scoped and ``/async`` siblings call ``create_operator`` and then
#: ``handle_user_input``, and a server-built session runs its tools unattended
#: — that is the contract the desktop app's authenticated chat relies on, so
#: the approval default is NOT the thing to change. What must hold instead is
#: that only the bearer holder reaches those routes: a turn is immediate
#: execution, the same reason ``/v1/schedules`` (delayed execution) is here.
#: Gated by prefix so every current and future ``/v1/chat*`` route is covered
#: the day it exists, on every method (HEAD included, see the matchers).
#:
#: ``/v1/sse/jobs`` and ``/v1/sse/messages`` stream those turns' output —
#: conversation content, tool output — keyed by an id the caller got from a
#: gated route. Gating them keeps the stream at the posture of the turn that
#: produced it. ``/v1/sse/capabilities`` (transport negotiation, no content)
#: deliberately stays open and is not covered by either prefix.
_LEGACY_GATED_PREFIXES = (
    "/v1/agents",
    "/v1/chat",
    "/v1/jobs",
    "/v1/schedules",
    "/v1/sse/jobs",
    "/v1/sse/messages",
    "/v1/stt/sessions",
    "/v1/stt/voice-profiles",
    "/v1/teams",
)

#: The ONLY routes under :data:`_LEGACY_GATED_PREFIXES` left open in managed
#: mode, each with the reason it is safe. Keyed ``"METHOD /path/template"`` using
#: the router's own template, so a stale or misspelled key cannot silently widen
#: the boundary: ``test_managed_gate_covers_every_legacy_route`` fails on any
#: entry matching no live route.
#:
#: Deny-by-default is the whole point. Hand-maintained string matching missed
#: three routes in review round 1 and five more in round 2 -- including an
#: unauthenticated cross-origin ``PATCH`` that renamed an agent and persisted it
#: -- because every new route had to be REMEMBERED into the gate. A route is now
#: gated the moment it exists, and an omission fails a test instead of shipping
#: a bypass.
#:
#: ONE entry today, and it is a recorded compatibility hold rather than a claim
#: of safety: ``POST /v1/chat/agents/{agent_id}/edit``. The desktop canvas's
#: inline edit calls it straight from the renderer (``file://``, Origin
#: ``"null"``) with a plain ``fetch`` that carries no bearer, so gating it would
#: break that feature for every managed install.
#:
#: What the route really does: ONE model completion (``executor.invoke_model``,
#: ``tools=[]``, ``tool_choice="none"``; no session, no tool executes) over the
#: agent's stored conversation history plus the edit prompt and file text, and
#: it returns the model's text. With the bearer it may read the target from the
#: agent's workspace (confined by ``_read_edit_workspace_file``) and persists
#: ``data:`` attachments under ``<config>/uploads``. WITHOUT the bearer
#: (``_edit_caller_is_unauthenticated_managed`` in ``routes/chat.py``) it is
#: narrowed to the renderer's own request shape: Origin ``"null"`` or a
#: non-browser caller with no Origin (anything else is 403 and gets no CORS
#: grant -- ``desktop_origin_cors``), the caller's ``file_content`` is required
#: (no workspace read), and attachments are never written to disk.
#:
#: The RESIDUAL this entry still carries: a ``null``-origin page (a sandboxed
#: iframe, a local file) or a local process that knows an agent's UUID can
#: have that agent's stored history fed to the model and, with a prompt asking
#: for it, echoed back -- and spend model quota. Agent ids are disclosed only by
#: gated routes. Remove this entry in the change that moves the UI's edit call
#: onto the main-process, bearer-carrying desktop transport — the coverage
#: tests then hold the route gated.
#:
#: It previously held the two agent-scoped schedules routes, excused as "paired
#: with the ungated /v1/schedules/{schedule_id}; gate the surface as one
#: change". That reasoning does not survive contact with the routing table.
#: `routes/schedules.py` has exactly ONE `@router.post`, and it is the
#: agent-scoped one -- so `POST` was never half of a symmetric pair, it was the
#: only create on the entire surface, and the symmetry argument was excusing
#: the write it should have been protecting. Review round 3 duly reproduced an
#: unauthenticated cross-origin POST persisting an active, auto-executing
#: schedule. The "one change" the note deferred to is the change that removed
#: this list: the whole family is gated by prefix above.
#:
#: Before adding a key here, check the route against the router rather than
#: against the shape of the URL: a path that LOOKS like the counterpart of
#: something ungated may be the only way in.
_LEGACY_GATE_EXCEPTIONS: dict[str, str] = {
    "POST /v1/chat/agents/{agent_id}/edit": (
        "one model completion, no tools, over the agent's stored history and the "
        "caller's buffer; without the bearer it requires file_content (no "
        "workspace read), writes no attachments and admits only Origin null or "
        "a non-browser caller. Open because the desktop renderer calls it "
        "without the bearer; residual: a null-origin caller knowing an agent id "
        "can have that agent's history echoed via the model, until the UI routes "
        "the call through the main-process bearer transport"
    ),
}


def _iter_routes(routes: Iterable[Any]) -> Iterator[tuple[str, frozenset[str]]]:
    """Every ``(path template, methods)`` the app publishes, nested routers included.

    FastAPI wraps each ``include_router`` in an ``_IncludedRouter`` whose own
    ``path`` is ``None``, with the real routes hanging off ``original_router``.
    A flat scan of ``app.routes`` therefore sees the four docs endpoints and
    nothing else -- which would make the gate coverage test vacuously green.

    Reading ``original_router.routes`` also resolves a lazily included router
    (``utils.lazy_routes``): the walk imports route modules that have not been
    touched yet, so it always sees the complete table.
    """
    for route in routes:
        nested = getattr(route, "routes", None)
        if nested is None:
            original = getattr(route, "original_router", None)
            nested = getattr(original, "routes", None) if original is not None else None
        if nested:
            yield from _iter_routes(nested)
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", None)
        if path and methods:
            yield path, frozenset(methods)


def legacy_gate_routes() -> list[tuple[str, frozenset[str]]]:
    """The router's own view of the gated families, shared by the gate and its test.

    The walk resolves every lazily included route module (``utils.lazy_routes``)
    it passes, so the gate is built from the COMPLETE routing table no matter
    which modules happened to be imported first.
    """
    return sorted(
        (path, methods)
        for path, methods in set(_iter_routes(app.routes))
        if path.startswith(_LEGACY_GATED_PREFIXES)
    )


@lru_cache(maxsize=1)
def _legacy_gate_matchers() -> tuple[tuple[Pattern[str], frozenset[str]], ...]:
    """Compiled ``(path regex, gated methods)`` pairs, built FROM THE ROUTER.

    Starlette's own :func:`compile_path` produces the same regex the router
    matches with, so the gate cannot drift from the routing table the way a
    hand-written ``len(parts) == 4`` check did.

    Cached because it would otherwise recompile on every request; the routing
    table is fixed once the app is constructed. The walk reads every route
    table, so it RESOLVES every lazily included route module
    (``utils.lazy_routes``) — ``_legacy_desktop_gated`` only calls this once
    ``iter_lazy_routers`` reports the table complete, so building the matchers
    never imports on the request path.
    """
    matchers: list[tuple[Pattern[str], frozenset[str]]] = []
    for path, methods in legacy_gate_routes():
        gated = {method for method in methods if f"{method} {path}" not in _LEGACY_GATE_EXCEPTIONS}
        if not gated:
            continue
        # Starlette answers HEAD from a GET route, so the gate must cover it or
        # a HEAD reads a gated response's headers without a bearer.
        if "GET" in gated:
            gated.add("HEAD")
        regex, _format, _converters = compile_path(path)
        matchers.append((regex, frozenset(gated)))
    return tuple(matchers)


@lru_cache(maxsize=1)
def _legacy_gate_exception_matchers() -> tuple[Pattern[str], ...]:
    """Compiled path regexes of :data:`_LEGACY_GATE_EXCEPTIONS`, any method.

    Method-agnostic on purpose: the CORS preflight for an exception route is an
    ``OPTIONS`` request, and it is the preflight's grant that decides whether a
    page may send the real request at all.
    """
    return tuple(compile_path(key.split(" ", 1)[1])[0] for key in _LEGACY_GATE_EXCEPTIONS)


def _legacy_gate_exception_path(path: str) -> bool:
    """Whether ``path`` is one of the managed gate's bearer-less exceptions."""
    return any(regex.match(path) for regex in _legacy_gate_exception_matchers())


def _legacy_desktop_gated(path: str, method: str) -> bool:
    """Whether this request sits behind the managed-mode desktop boundary.

    Enforced only while the desktop plane is governed — by the app's env
    capability or by an accepted claim (``desktop_posture``) — so a standalone
    legacy server and every CLI/script client stay wire-compatible until
    something actually attaches, and a claim TIGHTENS the surface it finds
    rather than inheriting the standalone posture. See
    :func:`managed_desktop_boundary`.

    Fails CLOSED while the lazily included route modules are not all resolved
    (``utils.lazy_routes``): a gated-prefix path is treated as gated without
    walking — or importing — the routing table on the caller's thread.
    """
    if path in _LEGACY_CONTROL_PATHS:
        return True
    if not path.startswith(_LEGACY_GATED_PREFIXES):
        return False
    if any(not router.hydrated for router in iter_lazy_routers(app.routes)):
        # The matchers are built FROM THE ROUTER, and the route modules resolve
        # lazily (``utils.lazy_routes``): while any of them is unresolved the
        # table cannot prove this path is NOT a route of one of the gated
        # families — and walking it here would import the modules on the
        # caller's thread (measured 3-4 s of event-loop stall on an early
        # request). Fail CLOSED instead: treat it as gated, import nothing, and
        # answer exactly once the table is complete (the boot hydration
        # resolves it within the first moments after readiness).
        return True
    try:
        matchers = _legacy_gate_matchers()
    except Exception:  # noqa: BLE001 — a gate that cannot see its table must still refuse
        # A route module that could not be imported leaves the table
        # incomplete, so the gate cannot prove this path is NOT a route of one
        # of the gated families. Fail CLOSED — refuse it as gated (a lazy route
        # must never answer ungated because its module was unreadable).
        logger.warning(
            "legacy gate matchers unavailable; refusing %s %s as gated",
            method,
            path,
            exc_info=True,
        )
        return True
    return any(method in methods and regex.match(path) for regex, methods in matchers)


def _scope_header(scope: Scope, name: bytes) -> str | None:
    """Return the first matching ASGI request header decoded as latin-1."""
    for raw_name, raw_value in scope.get("headers", ()):
        if raw_name.lower() == name:
            return raw_value.decode("latin-1")
    return None


#: Prefixes whose replies reflect credentials, settings, or desktop session
#: state and must never be cached by an intermediary or browser.
_SENSITIVE_DESKTOP_PREFIXES = (
    "/v1/auth/",
    "/v1/settings",
    "/v1/mcp",
    "/v1/desktop/",
    "/v1/notification-sounds",
)


def _is_sensitive_desktop_path(path: str) -> bool:
    # `/v1/notification-sounds` beside `/v1/settings` (design §3.4): its list
    # reflects the selection, which a cache must not hold past a settings edit.
    return path.startswith(_SENSITIVE_DESKTOP_PREFIXES)


async def _managed_boundary_refusal(request: Request) -> JSONResponse | None:
    try:
        await require_desktop(request)
    except HTTPException as error:
        return JSONResponse(status_code=error.status_code, content={"detail": error.detail})
    return None


class ManagedDesktopBoundaryMiddleware:
    """Pure-ASGI managed desktop boundary & ``Cache-Control: no-store`` layer.

    Replaces the ``BaseHTTPMiddleware`` wrapper on :func:`managed_desktop_boundary`
    so every request avoids anyio memory-stream / task-group overhead and SSE
    streams pass through unbuffered while preserving exact refusal and header
    semantics.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        method = scope.get("method", "")
        sensitive = _is_sensitive_desktop_path(path)
        legacy_control = _legacy_desktop_gated(path, method)
        # Managed posture — the desktop app's env capability OR an accepted
        # claim (`server/desktop.py`). A claim that turned the routers on but
        # left this boundary standing on the environment would leave the legacy
        # mutation bypass open on exactly the daemon the app had just attached
        # to, which is the half of the bug the design's option A exists to close.
        if legacy_control and desktop_posture().enabled:
            refusal = await _managed_boundary_refusal(Request(scope))
            if refusal is not None:
                await refusal(scope, receive, send)
                return
        if not (sensitive or legacy_control):
            await self.app(scope, receive, send)
            return

        async def send_with_no_store(message: Message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                MutableHeaders(scope=message)["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, send_with_no_store)


async def managed_desktop_boundary(request: Request, call_next):
    """Compatibility ``BaseHTTPMiddleware`` shim delegating to the shared boundary policy."""
    path = request.url.path
    sensitive = _is_sensitive_desktop_path(path)
    legacy_control = _legacy_desktop_gated(path, request.method)
    if legacy_control and desktop_posture().enabled:
        refusal = await _managed_boundary_refusal(request)
        if refusal is not None:
            return refusal
    response = await call_next(request)
    if sensitive or legacy_control:
        response.headers["Cache-Control"] = "no-store"
    return response


app.add_middleware(ManagedDesktopBoundaryMiddleware)


#: Methods that change state. Keyed on the METHOD, not a route list, so a write
#: route added later is covered the day it lands. GET/HEAD/OPTIONS are not keyed
#: here (static file serving, ``/health``, CORS preflights), which is why the
#: GETs that DO act are named separately below.
_STANDALONE_WRITE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

#: GET routes that act rather than read, on a standalone daemon.
#:
#: WHY METHOD-KEYING ALONE IS NOT ENOUGH. A cross-site ``<img src>`` or a
#: ``no-cors`` fetch sends a GET with no ``Origin`` and no preflight, so a GET
#: that imports or spends a credential is reachable from any page -- and CORS
#: only ever stops the page READING the reply, never the handler running. These
#: routes predate the gate and are GET for client convenience, so they are named
#: here instead of keyed on method.
#:
#: WHY NOT EVERY GET. The packaged renderer runs at ``file://`` and loads
#: ``/v1/static/*`` media and agent avatars as cross-site ``<img>``/``<video>``
#: requests; gating all GETs would break them. Reads stay ungated; their
#: replies are already unreadable cross-site (``desktop_origin_cors``).
#:
#: Templates are the router's own paths (``starlette.routing.compile_path``
#: matches them exactly as routing does), and
#: ``tests/unit/server/test_standalone_browser_writes.py`` fails if one of them
#: stops existing as a GET route, so a rename cannot silently ungate it. The
#: enumeration that produced this list (every GET/HEAD reachable without
#: ``require_desktop``, each handler read) is recorded on the fix's PR; a new
#: acting GET must be added here.
_STANDALONE_ACTING_GETS: dict[str, str] = {
    "/v1/agents/{agent_id}/download": "imports a hub agent into the registry",
    "/v1/teams/pull/{team_id}": "imports a hub team into the registry",
    "/v1/memberships": "calls the hub with the stored account token",
    "/v1/models": "calls model providers with stored API keys",
    "/v1/agent-name-availability": "calls the hub on the caller's behalf",
}


@lru_cache(maxsize=1)
def _standalone_acting_get_matchers() -> tuple[Pattern[str], ...]:
    return tuple(compile_path(path)[0] for path in _STANDALONE_ACTING_GETS)


def _is_standalone_acting_get_path(method: str, path: str) -> bool:
    # HEAD too: Starlette answers HEAD from the GET route, so it runs the handler.
    if method not in {"GET", "HEAD"}:
        return False
    return any(matcher.match(path) for matcher in _standalone_acting_get_matchers())


def _is_standalone_acting_get(request: Request) -> bool:
    return _is_standalone_acting_get_path(request.method, request.url.path)


#: Refuses browser callers itself (``routes/desktop_claim.py``), and is the one
#: route a standalone daemon must keep answering for the app to attach.
_STANDALONE_WRITE_EXEMPT = frozenset({"/v1/desktop/claim"})


def _is_standalone_write_gated(method: str, path: str) -> bool:
    return (
        method in _STANDALONE_WRITE_METHODS and path not in _STANDALONE_WRITE_EXEMPT
    ) or _is_standalone_acting_get_path(method, path)


def _standalone_write_refusal() -> JSONResponse:
    return JSONResponse(
        status_code=403,
        content={
            # i18n: ignore transport refusal; clients classify by status
            "detail": (
                "Cross-origin browser requests cannot change this server. "
                "Use the same origin, a native client, or list the origin in "
                "LOCAL_OPERATOR_DESKTOP_ORIGINS."
            )
        },
    )


class StandaloneBrowserWriteGateMiddleware:
    """Pure-ASGI standalone cross-origin browser write gate.

    Replaces the ``BaseHTTPMiddleware`` wrapper on
    :func:`standalone_browser_write_gate` while preserving placement right after
    :class:`ManagedDesktopBoundaryMiddleware` (inside ``CORSMiddleware`` and
    :class:`DesktopOriginCorsMiddleware`).
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "")
        path = scope.get("path", "")
        if _is_standalone_write_gated(method, path):
            # One snapshot: ``enabled`` and ``origins`` must describe the same
            # moment, or a claim landing between two reads could pair one
            # posture's flag with the other's allowlist.
            posture = desktop_posture()
            if not posture.enabled and not standalone_write_admitted(
                Request(scope), posture.origins
            ):
                await _standalone_write_refusal()(scope, receive, send)
                return
        await self.app(scope, receive, send)


async def standalone_browser_write_gate(request: Request, call_next):
    """Refuse browser-originated writes from foreign origins on a STANDALONE daemon.

    A managed daemon (desktop bearer or accepted claim) is already behind
    :func:`managed_desktop_boundary` and ``require_desktop``, so this applies
    only when ``desktop_posture()`` is NOT enabled -- the posture where any web
    page could otherwise rewrite configuration through a simple cross-origin
    request that CORS never gets to refuse. The admission rule and its threat
    model live in :func:`~local_operator.server.desktop.standalone_write_admitted`;
    native clients (curl, scripts, the CLI) send neither ``Origin`` nor
    ``Sec-Fetch-Site`` and pass unchanged. The same rule covers the GETs named
    in :data:`_STANDALONE_ACTING_GETS`, which a cross-site ``<img>`` reaches.

    PLACEMENT. Registered right after :func:`managed_desktop_boundary`, i.e.
    INSIDE ``CORSMiddleware`` and :func:`desktop_origin_cors`, so a refusal is
    answered before the router (no handler runs, no file is touched) and its
    CORS headers still pass through the same echo suppression as every other
    reply. No websocket route exists on the serve app, so the HTTP gate is the
    whole surface.
    """
    if not _is_standalone_write_gated(request.method, request.url.path):
        return await call_next(request)
    posture = desktop_posture()
    if not posture.enabled and not standalone_write_admitted(request, posture.origins):
        return _standalone_write_refusal()
    return await call_next(request)


app.add_middleware(StandaloneBrowserWriteGateMiddleware)


@app.exception_handler(RequestValidationError)
async def desktop_validation_error(request: Request, error: RequestValidationError):
    # Pydantic includes the rejected INPUT in its default 422 response. SecretStr
    # protects model dumps, not failures before a model was constructed.
    if request.url.path == "/v1/desktop/attention/seen" and request.method == "POST":
        # A client needs to know which item blocked the whole receipt batch.
        # Only include known schema locations: an extra key in `loc`, `input`,
        # and JSON-decoder context can contain caller data.
        issues = []
        for issue in error.errors():
            location: list[str | int] = []
            for part in issue["loc"]:
                if not isinstance(part, int) and part not in (
                    "body",
                    "items",
                    "session_id",
                    "completion_token",
                ):
                    break
                location.append(part)
            if issue["type"] == "json_invalid":
                continue
            issues.append({"loc": location, "msg": issue["msg"]})
            break  # One diagnostic suffices; don't amplify a 500-item failure.
        if issues:
            return JSONResponse(status_code=422, content={"detail": issues})
    if request.url.path.startswith(
        ("/v1/auth/", "/v1/settings", "/v1/mcp", "/v1/desktop/", "/v1/notification-sounds")
    ) or (desktop_posture().enabled and _legacy_desktop_gated(request.url.path, request.method)):
        return JSONResponse(status_code=422, content={"detail": "The request has invalid fields."})
    return await request_validation_exception_handler(request, error)


# FastAPI materializes included routers lazily in match order. Probing a
# fresh daemon must not compile every unrelated desktop route on the loop.
# Keep the original routers (including all auth dependencies) and middleware.
include_lazy_router(app, "health")
include_lazy_router(app, "desktop_preferences")
include_lazy_router(app, "capabilities")
# The i18n catalogue surface, beside the capability that advertises it. Public
# like the capability route it is negotiated through; nothing calls it until a
# client sees `features.i18n`, so it ships dark without a switch.
include_lazy_router(app, "i18n")
# Aida's two routes, beside the capabilities that advertise them. Registered
# unconditionally (the handlers answer `enabled: false` themselves): hiding
# the routes on the env switch would make the desktop's discovery loop read a
# 404 as a broken backend rather than a switched-off feature.
include_lazy_router(app, "desktop_aida")
# The Librarian's control plane, beside Aida's and for the same reason: the
# handlers answer `enabled: false` themselves, so a switched-off install is a
# typed refusal rather than a 404 the desktop would read as a broken backend.
include_lazy_router(app, "desktop_librarian")
# The way IN to a daemon the desktop app did not start. It carries no
# `require_desktop` dependency on purpose (that is the deadlock the design
# names): the gate is the record's 0600 key, checked inside the route.
include_lazy_router(app, "desktop_claim")
include_lazy_router(app, "auth")
include_lazy_router(app, "settings")
include_lazy_router(app, "location")
include_lazy_router(app, "desktop_sessions")
include_lazy_router(app, "desktop_settings_intents")
include_lazy_router(app, "desktop_answer_intents")
include_lazy_router(app, "desktop_catalogues")
include_lazy_router(app, "desktop_profiles")
include_lazy_router(app, "desktop_profile_proposals")
include_lazy_router(app, "desktop_imports")
# Agent Hub update availability/apply. Beside the profile routes it extends; no
# sibling declares a `/v1/desktop/hub...` template, so nothing can swallow it.
include_lazy_router(app, "desktop_hub")
# The projects surface: `/v1/desktop/projects` and its `.../{key}` templates.
# Registered after the profile routes for the reason every block in this file
# gives — FastAPI matches in declaration order, and no sibling above declares a
# `/v1/desktop/projects...` template, so nothing can swallow these.
include_lazy_router(app, "desktop_projects")
include_lazy_router(app, "desktop_lifecycle")
# `/v1/desktop/mcp` and its two POSTs: literal paths, no collision with the
# session-scoped `/v1/desktop/sessions/{id}/mcp` above.
include_lazy_router(app, "desktop_mcp")
include_lazy_router(app, "desktop_search")
include_lazy_router(app, "desktop_radient")
include_lazy_router(app, "desktop_account_profile")
# `/v1/desktop/tunnel` is a literal path, so it collides with nothing above it
# whatever the order: no sibling declares a single-segment `/v1/desktop/{...}`
# template that could swallow it.
include_lazy_router(app, "desktop_tunnel")
include_lazy_router(app, "desktop_tunnel_setup")
# `/v1/desktop/mobile/password` (capability `features.mobile_password_read`):
# a literal path, beside the tunnel block it serves ("Using your own tunnel?").
include_lazy_router(app, "desktop_mobile_password")
include_lazy_router(app, "desktop_mobile_doctor")
# Turn on phone approvals (design v2 §6, capability `features.operator_setup`):
# `/v1/desktop/operator/setup`, a fixed two-segment path no sibling template shadows.
include_lazy_router(app, "desktop_operator_setup")
# Agent messages (Team Bridge, capability `features.team_bridge`):
# `/v1/desktop/team-bridge/{status,settings,allowlist}`. Registered after the
# tunnel block for the reason every block here gives -- FastAPI matches in
# declaration order -- and its two-segment literal templates collide with
# nothing registered above: no sibling declares a `/v1/desktop/team-bridge...`
# path or a single-segment `/v1/desktop/{...}` template that could swallow it.
include_lazy_router(app, "desktop_team_bridge")
# The Team Bridge link-preview surface: `/v1/desktop/team-bridge/link-preview/
# {resolve,artifact/{id}}`. Registered after the bridge module for the reason
# every block here gives -- FastAPI matches in declaration order -- and its two
# templates collide with nothing registered above: every sibling under
# `/v1/desktop/team-bridge/` names a LITERAL first segment, so nothing there can
# swallow `link-preview`.
include_lazy_router(app, "desktop_link_preview")
# `/v1/desktop/quota-notice`, the pre-emptive no-quota notice (design:
# "pre-emptive no-quota notice"). A single-segment literal path with nothing
# registered above it that could swallow it, and its own module rather than a
# `desktop_catalogues` child for two reasons: the model-access work edits that
# module, and the catalogue usage route returns credential identities that
# this advisory must never echo. See `routes/desktop_quota.py`.
include_lazy_router(app, "desktop_quota")
# The Local Operator Community member door (RFC v2.4 §7.2):
# `/v1/desktop/community/communities...`. Every template starts with the
# literal `community/communities` segment pair, which no sibling above
# declares, so nothing registered earlier can swallow it. Registered
# unconditionally: the handlers answer `community_disabled` themselves while
# `LOCAL_OPERATOR_COMMUNITY` is off, so a dark install is a typed refusal
# rather than a 404 the renderer would read as a broken backend.
include_lazy_router(app, "desktop_community")
# The machine-wide wake surface. Registered AFTER `desktop_sessions` and after
# the lifecycle routes for the reason the sessions module documents about its
# own ordering: FastAPI matches in declaration order, so a `/v1/desktop/...`
# path a sibling swallows would answer here with that sibling's handler. These
# templates (`/v1/desktop/wakes`, `/v1/desktop/wakes/{a}/{b}`) collide with
# nothing registered above.
include_lazy_router(app, "desktop_wakes")
# The machine-wide MONITOR surface, the wake surface's standing-watch sibling:
# list, arm and cancel over the monitor index. Registered after the wake surface
# for the reason each block above gives — FastAPI matches in declaration order —
# and its templates (`/v1/desktop/monitors`, `/v1/desktop/monitors/{a}/{b}`)
# collide with nothing registered earlier: no block above declares
# `/monitors`, and the sessions router has no single-segment `/v1/desktop/{...}`
# path.
include_lazy_router(app, "desktop_monitors")
# The machine-wide RUNTIME roster: which runtime PROCESSES are live, where each is
# listening and whether it answered. Registered after the wake surface for the same
# reason the wake surface is after the lifecycle routes — `/v1/desktop/runtimes`
# collides with no template above it, and declaration order is what decides a
# collision if one is ever introduced.
include_lazy_router(app, "desktop_runtimes")
# The MESH surface (`features.peers`/`features.session_transfer`): the peer catalogue,
# the networks tab's read, invite/remove, the transfer route and `include_peers`
# listings. Registered after every module above it for the reason each block above
# gives — FastAPI matches in declaration order — and its templates
# (`/v1/desktop/peers`, `/v1/desktop/networks`, `/v1/desktop/networks/{net}/…`,
# `/v1/desktop/sessions/{id}/transfer`) collide with no template declared earlier:
# the sessions router has no single-segment `/v1/desktop/{...}` path and no `/transfer`
# child, and no block above declares `/peers` or `/networks`.
include_lazy_router(app, "desktop_mesh")
# The APPROVALS surface (`features.approvals`): the onboarding card's read and its
# two answers. DEVICE-LOCAL — these routes open no socket, so there is nothing to
# collide with and nothing to dial — but registered here anyway, with the mesh block
# above it, so the mesh family's routes read as one neighbourhood; its templates
# (`/v1/desktop/approvals`, `/v1/desktop/approvals/{id}/approve|deny`) match no
# template declared earlier (`{id}/approve`/`{id}/deny` are two-segment children of a
# path nothing else declares).
include_lazy_router(app, "desktop_approvals")
# The GUARD surface (`features.guard`): the TUI's `/guard` screen over HTTP (status, stop
# sharing, share again, the non-Team card, receipts). Device-local and additive; every
# template sits under `/v1/desktop/guard`, which no router above declares.
include_lazy_router(app, "desktop_guard")
# The op-generic TYPED approval routes (`{id}/approve-operation`, `{id}/apply-operation`):
# their own router because `desktop_approvals.router`'s route set is a pinned contract.
# Two-segment children of the same template family, so they collide with nothing above.
include_lazy_router(app, "desktop_credentials")
# Mesh pairing cards for the Mesh approvals (`features.mesh_pairing`): `GET
# /v1/desktop/mesh/pairings` and `.../{side}/{invite_id}/answer`. Their own router for
# the same pinned-contract reason; the `/v1/desktop/mesh/` prefix collides with nothing.
include_lazy_router(app, "desktop_mesh_pairings")
# The CODE-REQUEST surface (`features.code_requests`): the per-session read of which PRs
# and MRs this conversation touched, and the refresh affordance. Registered after the
# approvals block for the reason each block above gives — FastAPI matches in declaration
# order — and its templates (`/v1/desktop/sessions/{id}/code-requests` and its
# `/refresh` child) collide with nothing declared earlier: the sessions router has no
# `/code-requests` child of a session, and the two-segment `/refresh` path is declared
# after its own parent here, so the literal suffix cannot be swallowed.
include_lazy_router(app, "desktop_code_requests")
# The SESSION-FILE index (`features.session_files`): the per-session list of files the
# conversation and its subagents produced, and the materialise child that copies a digest-only
# artifact out to a real file. Registered after the code-request block for the same
# declaration-order reason; its templates (`/v1/desktop/sessions/{id}/files` and
# `/files/{file_id}/materialise`) match no sessions-router route (no `/files` child of a
# session is declared there) and the POST's literal suffix cannot be swallowed by a parent.
include_lazy_router(app, "desktop_session_files")
# The global Library's own plane. `/v1/desktop/library/*` shares no prefix with
# the sessions router, so declaration order cannot shadow a session child; the
# service's own content route is id-addressed and never accepts a path.
include_lazy_router(app, "desktop_library")
# The operator's inbox (`features.notifications`). `/v1/desktop/notifications`
# shares no prefix with the sessions router, and its literal children (`/count`,
# `/seen`) are declared BEFORE the `/{item_id}` template inside the module, so
# a literal can never be read as an item id.
include_lazy_router(app, "desktop_notifications")
# The RADIENT REMOTE COMPUTE surface (``features.remote_compute``): the device
# dropdown's Radient group, the runs panel and the three writes. Registered last in
# the desktop family for the reason every block above gives — FastAPI matches in
# declaration order — and its templates collide with nothing declared earlier:
# ``/v1/desktop/remote-compute`` is a literal path, its ``/runs`` child and
# ``/runs/{id}[/cancel]`` children sit under that literal, and no block above
# declares that prefix. The prefix is what keeps it off the sessions router's
# ``/v1/desktop/{...}`` family, of which there is none.
include_lazy_router(app, "desktop_remote_compute")
include_lazy_router(app, "desktop_cloud_sessions")
# Notification sounds (`features.notification_sounds`): the built-in and custom
# sound list, rendered audio, and add/rename/remove of the user's own sounds.
# Its own `/v1/notification-sounds` prefix shares nothing with the desktop
# family above, and it carries `require_desktop` on the router itself.
include_lazy_router(app, "notification_sounds")
# Per-session VOICE MODE (`features.voice`): `/v1/desktop/voice` and its
# `/utterance` and `/text` children. Literal paths that no template above
# declares, so declaration order cannot make one swallow them.
include_lazy_router(app, "desktop_voice")
# Voice Lock Stage B's `WS /v1/desktop/voice/live`: its own router because the
# voice router's `require_desktop` dependency cannot bind a WebSocket; the route
# applies the same Host/Origin/bearer rules itself before accepting.
include_lazy_router(app, "desktop_voice", "live_router")
# Native Computer Use companion status, app block list, and live worker peering.
include_lazy_router(app, "desktop_computer")

# Install the loop-local work fence before lifespan publishes its reload
# capability. It drains real request bodies, not just endpoint construction;
# established replayable desktop feeds retain their independent runtime owners.
app.add_middleware(serve_reload.ReloadAdmissionMiddleware, owner=app)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)


def _should_strip_desktop_cors(origin: str | None, path: str, request: Request) -> bool:
    """Whether ``desktop_origin_cors`` must drop CORS grant headers for this reply."""
    if origin is None:
        return False
    # The allowlist in force: the environment's, UNIONED with the origins the
    # accepted claim installed (see ``desktop_posture``). Read at response-start
    # time (AFTER the handler) so a ``POST /v1/desktop/claim`` that just
    # installed an allowlist takes effect on its own reply.
    posture = desktop_posture()
    allowed = posture.origins
    # The managed gate's open exceptions (today only the inline-edit route) are
    # reachable without the bearer, so even an allowlist-less managed daemon
    # must not hand them a grant for a foreign origin: the renderer that the
    # exception exists for sends ``Origin: null``, and an echoed grant for any
    # other origin -- on the preflight too, which ``CORSMiddleware`` answers
    # without reaching the route -- would let that page read the model's reply.
    # ``"null"`` and admitted origins keep their grant, so inline edit and a
    # bearer'd desktop caller are unchanged.
    if (
        posture.enabled
        and origin != "null"
        and origin not in allowed
        and _legacy_gate_exception_path(path)
    ):
        return True
    if not allowed:
        if posture.enabled:
            return False
        # STANDALONE with nothing admitted: no foreign page may READ this
        # daemon either (the write half is ``standalone_browser_write_gate``).
        # Two echoes survive: ``"null"`` on ``/health`` only, which the
        # packaged renderer (``file://``) reads before it has claimed anything,
        # and the daemon's own origin, which needs no grant but is harmless.
        # ``"null"`` anywhere else would hand config, agents and conversations
        # to any site's sandboxed iframe. The managed allowlist-less posture
        # keeps its historical echo above.
        if origin == "null" and path == "/health":
            return False
        if origin.strip().lower() in request_own_origins(request):
            return False
        return True
    return origin not in allowed


def _strip_cors_grant_headers(headers: MutableHeaders) -> None:
    # Removed rather than set to a placeholder: absent means "no CORS grant",
    # which is what a browser must conclude. Credentials must go with it, or
    # the pair reads as a grant to the wildcard.
    #
    # `del`, not `.pop()`: Starlette's MutableHeaders implements neither
    # `pop` nor dict's default-argument protocol, and deleting an absent
    # key is already a no-op there.
    del headers["access-control-allow-origin"]
    del headers["access-control-allow-credentials"]


class DesktopOriginCorsMiddleware:
    """Pure-ASGI replacement for :func:`desktop_origin_cors`.

    Registered AFTER ``CORSMiddleware`` so it runs OUTSIDE it and observes
    the ``Access-Control-Allow-Origin`` header ``CORSMiddleware`` just wrote.
    Requests without an ``Origin`` header bypass response wrapping entirely.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        origin = _scope_header(scope, b"origin")
        if origin is None:
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")

        async def send_with_cors_policy(message: Message) -> None:
            if message["type"] == "http.response.start":
                if _should_strip_desktop_cors(origin, path, Request(scope)):
                    message.setdefault("headers", [])
                    _strip_cors_grant_headers(MutableHeaders(scope=message))
            await send(message)

        await self.app(scope, receive, send_with_cors_policy)


async def desktop_origin_cors(request: Request, call_next):
    """Stop echoing arbitrary origins once the admitted allowlist is non-empty.

    ``CORSMiddleware`` is registered with ``allow_origins=["*"]`` and
    ``allow_credentials=True``, which makes Starlette ECHO the requesting
    origin into ``Access-Control-Allow-Origin``. That turns every legacy route
    into something a drive-by page can read with ``fetch()`` while the desktop
    app holds the backend open on a predictable loopback port -- the browser
    vector behind QA's Q2, distinct from the missing bearer.

    Registered AFTER the CORS middleware ON PURPOSE: Starlette runs the most
    recently added middleware OUTERMOST, so this is the only position from
    which the header CORS just wrote is observable. A middleware declared
    above it sees no ``Access-Control-Allow-Origin`` at all (verified, not
    assumed) and would silently strip nothing.

    Scoped to a NON-EMPTY admitted set -- ``desktop_posture().origins``, the
    environment's list UNIONED with whatever an accepted claim installed. With
    nothing admitted the response is returned untouched and the historical
    wildcard echo stands, which the SHIPPED app depends on: its renderer is
    loaded with ``mainWindow.loadFile(...)``, so it runs at ``file://`` and
    every request it makes carries the opaque origin ``"null"`` (a value this
    plane never admits to an allowlist). The app sets the token but never an
    origins list, so scoping the suppression to ``posture.enabled`` instead --
    what the first version of this middleware did -- stripped the grant from
    ``/health`` itself, which that renderer reads DIRECTLY as its "server
    offline" signal, and the app reported a healthy daemon as down. That false
    negative is the failure this whole program exists to remove.

    The residual is deliberate: an allowlist-less daemon -- the app-managed
    default, and a native claim that declared nothing -- still echoes, exactly
    as every daemon in this shape did before the claim work. It is not the
    tightening that protects a plane in that state; the CONTROL half is
    (``require_desktop`` on the credential/configuration families, and the
    legacy boundary), and it is untouched here. Closing the echo for an
    allowlist-less daemon needs the app to stop reading ``/health`` from the
    renderer, which the UI PR does by probing health/version from main.

    A STANDALONE daemon (no bearer, no claim) with nothing admitted is the
    exception: it strips the grant for every Origin except its own, and keeps
    the ``"null"`` echo on ``/health`` ONLY (that same renderer's pre-attach
    read). Every other path loses it, because ``"null"`` is also what a
    sandboxed iframe or a ``data:`` document on any site presents; so a foreign
    page, opaque or not, can neither read its replies nor clear a preflight for
    a write.
    """
    response = await call_next(request)
    if _should_strip_desktop_cors(request.headers.get("origin"), request.url.path, request):
        _strip_cors_grant_headers(response.headers)
    return response


app.add_middleware(DesktopOriginCorsMiddleware)


def _host_admitted(app_obj: Any, host_header: str | None) -> bool:
    # Absent in a `--reload` child (the address arrives by environment and is
    # consumed): the predicate then admits only IP literals and `localhost`,
    # which is what a dev server is reached by.
    state = getattr(app_obj, "state", None)
    announced = (
        getattr(state, serve_registry.ANNOUNCED_STATE_ATTR, None) if state is not None else None
    )
    return host_is_acceptable(host_header, announced[0] if announced else None)


def _host_refusal() -> JSONResponse:
    return JSONResponse(
        status_code=403, content={"detail": "This Host is not allowed to reach this server."}
    )


class HostAdmissionMiddleware:
    """Pure-ASGI DNS-rebinding ``Host`` admission guard for every route."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if _host_admitted(scope.get("app"), _scope_header(scope, b"host")):
            await self.app(scope, receive, send)
            return
        await _host_refusal()(scope, receive, send)


async def host_admission(request: Request, call_next):
    """Answer the DNS-rebinding ``Host`` rule for EVERY route, before the router.

    WHY GLOBAL (P1.5, RFC §3.6 follow-up d). The rule arrived with
    ``/v1/static/*`` -- the first routes a rebinding page could read bytes
    through -- but the page it defends against is same-origin with the daemon on
    ANY path, and a rule that changes with the route family is a rule the
    attacker picks. The pre-extension audit found no supported client that dials
    this app by DNS name: the desktop app, its discovery/health probes and this
    CLI dial ``127.0.0.1`` literals, the TUI is in-process, and the tunnel
    gateway forwards to the relay harness port (4098), not this app (gateway.py
    ``harness``/``headers``; ``tunnels/cli.py``). No exemption is granted, and a
    caller reaching this loopback-only listener through a port-forward sends the
    literal it dialed -- which passes.

    PLACEMENT. Registered INSIDE :func:`static_response_policy` so a refused
    static request still leaves with the static response policy's headers (the
    R8 test asserts ``nosniff`` on exactly that 403) and OUTSIDE the CORS
    machinery, so no preflight is answered for a name that may not be here. It
    runs before the router, so the refusal cannot become a file-existence
    signal on any route that reads files.

    The predicate and its admitted forms live in
    :func:`~local_operator.server.utils.static_roots.host_is_acceptable`; one
    sentence covers every route, so a refused caller learns nothing about which
    family it aimed at.
    """
    if _host_admitted(request.app, request.headers.get("host")):
        return await call_next(request)
    return _host_refusal()


app.add_middleware(HostAdmissionMiddleware)


def _apply_static_response_policy(
    headers: MutableHeaders, *, path: str, origin: str | None
) -> None:
    allowed = desktop_posture().origins
    for name, value in response_policy(path, allowed).items():
        headers[name] = value
    if origin is not None and origin not in allowed:
        # `del` on an absent key is a no-op in Starlette's MutableHeaders.
        _strip_cors_grant_headers(headers)


class StaticResponsePolicyMiddleware:
    """Pure-ASGI response hardening for ``/v1/static/*`` (CSP, ``nosniff``, CORS)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        if not is_static_path(path):
            await self.app(scope, receive, send)
            return
        origin = _scope_header(scope, b"origin")

        async def send_with_static_policy(message: Message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                _apply_static_response_policy(
                    MutableHeaders(scope=message), path=path, origin=origin
                )
            await send(message)

        await self.app(scope, receive, send_with_static_policy)


async def static_response_policy(request: Request, call_next):
    """Harden every ``/v1/static/*`` response: CSP, ``nosniff``, no foreign CORS grant.

    WHY A MIDDLEWARE AND NOT PER-HANDLER HEADERS. The policy has to ride the
    error responses too (a JSON 403 wants ``nosniff``), and the CORS half can only
    be done from here: ``CORSMiddleware`` writes its grant AFTER the handler, so a
    handler cannot remove it. Registered after :func:`desktop_origin_cors`, i.e.
    OUTERMOST, for the reason that function states: it is the only position that
    observes the headers the CORS layer wrote. The preflight (``OPTIONS``) is
    answered by ``CORSMiddleware`` itself without reaching a route, and this
    wraps it too.

    THE CORS DECISION. Unlike the rest of the legacy surface, which keeps its
    historical wildcard echo because the shipped renderer reads ``/health``
    cross-origin, nothing reads a static route with ``fetch``: the UI loads them
    through ``<img>``, ``<video>``, ``<audio>`` and ``<iframe src>``, which are
    not CORS-gated. So the grant is dropped for every origin that is not on the
    admitted allowlist -- and with NO allowlist installed (the app-managed
    default) for every origin, which is the case the echo was exploitable in. A
    page can still *cause* a request (an ``<img>`` needs no grant); it can no
    longer *read* the answer, and what bounds what it could have caused is now
    the connection's posture (``static_roots.connection_mode`` -- unclamped
    serving only on loopback-accepted sockets), the Host check
    (:func:`host_admission` above it), and this middleware's response policy,
    not a served-root allowlist (which survives only as the rooted fallback;
    RFC §3).

    THE HOST CHECK is not here: a DNS-rebinding page is same-origin with the
    daemon, so no CORS decision reaches it (review R8), and since P1.5
    (RFC §3.6) the check covers EVERY route via :func:`host_admission`,
    registered one layer INSIDE this one -- so a refused static request still
    leaves with this middleware's headers while the rule itself belongs to the
    app, not to this family. The predicate and its admitted forms live in
    :func:`~local_operator.server.utils.static_roots.host_is_acceptable`.

    The policy is in ``utils/static_roots.py`` so it is testable without an app.
    """
    if not is_static_path(request.url.path):
        return await call_next(request)
    response = await call_next(request)
    _apply_static_response_policy(
        response.headers, path=request.url.path, origin=request.headers.get("origin")
    )
    return response


app.add_middleware(StaticResponsePolicyMiddleware)


def is_desktop_supplement_path(path: str) -> bool:
    """Whether ``path`` is in the desktop supplement family.

    The family is the session's whole ``/supplements/`` namespace: the document
    read route and the control-op write routes beside it
    (``/v1/desktop/sessions/{session_id}/supplements/{digest}/document`` and
    ``.../supplements/{job}/{cancel,steer,restart}``,
    ``routes/desktop_sessions.py``). The match is on the namespace rather than
    on the routes, so a route added beside them is covered without a second
    policy site. A named predicate rather than an inline condition in the
    middleware below, so the family's scope is stated once.
    """
    prefix = "/v1/desktop/sessions/"
    if not path.startswith(prefix):
        return False
    session, sep, _rest = path[len(prefix) :].partition("/supplements/")
    return bool(sep) and bool(session) and "/" not in session


class DesktopSupplementResponsePolicyMiddleware:
    """Pure-ASGI response hardening for desktop supplement routes (``nosniff`` + ``no-store``)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if not is_desktop_supplement_path(scope.get("path", "")):
            await self.app(scope, receive, send)
            return

        async def send_with_supplement_policy(message: Message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                headers = MutableHeaders(scope=message)
                headers["X-Content-Type-Options"] = "nosniff"
                headers["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, send_with_supplement_policy)


async def desktop_supplement_response_policy(request: Request, call_next):
    """The executing-document family's response policy: ``nosniff`` + ``no-store``.

    WHY A MIDDLEWARE AND NOT PER-HANDLER HEADERS. The pair has to ride the error
    responses too -- the ladder's 404, the digest gate's 422 and the bearer
    dependency's 401 never pass through the handler that sets the pair on its
    200 -- and #2134 R4 is the lesson that a policy attached only to the success
    path is silently absent where it matters. Registered LAST, so it is
    OUTERMOST and observes every response this family can produce. D5
    (``docs/design/file-serving-and-surface-convergence.md``) names the pair for
    this family: ``nosniff`` on a JSON reply, ``no-store`` for bearer-gated
    session documents (``managed_desktop_boundary`` already applies that half to
    everything under ``/v1/desktop/``; this adds the other).
    """
    if not is_desktop_supplement_path(request.url.path):
        return await call_next(request)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    return response


app.add_middleware(DesktopSupplementResponsePolicyMiddleware)


# REGISTERED LAST, SO OUTERMOST: a desktop first-paint ``/events`` open takes its
# paint hold before any layer above runs, so other conversations' background
# index scans yield during the stack's GIL hand-offs too (R1; the measurement
# and the handoff contract are in ``server/early_paint_hold.py``). Anything
# added after this line would run before the hold exists -- the test
# ``test_the_real_app_takes_the_early_hold_outermost`` pins the position.
app.add_middleware(interaction_timing.InteractionTiming)
app.add_middleware(early_paint_hold.EarlyPaintHoldMiddleware)


# Include routers from the routes modules

# /v1/chat
include_lazy_router(app, "chat")

# /v1/agents
include_lazy_router(app, "agents")

# /v1/jobs
include_lazy_router(app, "jobs")

# /v1/config
include_lazy_router(app, "config")

# /v1/credentials
include_lazy_router(app, "credentials")

# /v1/models
include_lazy_router(app, "models")

# /v1/static
include_lazy_router(app, "static")

# /v1/sse - the only streaming transport the HTTP plane serves. The deprecated
# /v1/ws socket mount that used to sit above this was removed rather than kept
# as a fallback: it carried the same frames on a second, unversioned contract,
# and every maintained client negotiates SSE from /v1/sse/capabilities.
include_lazy_router(app, "sse")

# /v1/schedules
include_lazy_router(app, "schedules")

# /v1/transcriptions
include_lazy_router(app, "transcription")

# /v1/stt — the cascade surface beside the legacy Radient-only route it
# extends; both paths are gated in managed mode above.
include_lazy_router(app, "stt")

# /v1/speech
include_lazy_router(app, "speech")

# /v1/tts — the synthesis availability report beside /v1/speech; the path is
# gated in managed mode above.
include_lazy_router(app, "tts")
