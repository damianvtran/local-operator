"""Regression tests for Phase 11: GIL priority inversion, MainThread SSL/secret I/O,
1 Hz clone_json GC storm, and stray peer_rows.read_listing lane isolation.

Covers every fix from the live ``v0.136.18`` load-average 114.2 freeze incident:
1. All 8 ``ServerExecutors`` pools, ``lop-io-default``, ``PeerGate``, and long-lived
   serve daemon threads (``library-indexer``, ``library-thumbs``, ``library-watch``
   in both watcher implementations, ``lop-inbox-projects-refresh``,
   ``peer-uid-check-resolve``, ``lop-standby-supervisor``, ``cloud-listing-loop``)
   invoke ``prioritize_worker_thread()`` when ``_SERVE_QOS_ACTIVE=True`` and stay
   strict no-ops when ``False``.
2. ``CloudComputeClient()`` uses ``tls_options()`` (``bundled_ssl_context()``)
   without re-invoking ``ssl.create_default_context()`` per call, lifespan prewarms
   ``bundled_ssl_context()`` off ``MainThread`` on ``lop-io-bg``, and
   ``desktop_cloud_sessions`` never parses CA roots on ``MainThread`` while keeping
   ``_client_factory`` monkeypatchable.
3. ``GET /v1/credentials`` and ``PATCH /v1/credentials`` run secret-store I/O off
   ``MainThread`` (on ``lop-io-fast`` when ``executors`` is present, falling back
   to ``asyncio.to_thread`` for direct positional calls).
4. ``DesktopFeed._probe_status_bundle()`` / ``_prime_status()`` perform zero
   ``clone_json`` calls on cache hits while default ``read_index()`` callers still
   receive isolated defensive clones; ``remote_attention.run_forever`` and
   ``asks.orphans.run_forever`` route ``peer_rows`` calls onto ``lop-io-mesh``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import ssl
import sys
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator import async_http, bytecode, gc_policy, serve_logging
from local_operator.asks import orphans as asks_orphans
from local_operator.config import ConfigManager
from local_operator.library import indexer as library_indexer_mod
from local_operator.library import session_watch
from local_operator.monitors import store as monitor_store
from local_operator.notifications import items as notif_items
from local_operator.notifications import remote_attention
from local_operator.providers import auth_store
from local_operator.remote_compute.cloud_client import CloudComputeClient
from local_operator.server import app as app_module
from local_operator.server import desktop as desktop_mod
from local_operator.server import loop_watchdog, peer_check, serve_qos
from local_operator.server.dependencies import get_config_manager
from local_operator.server.routes import credentials as credentials_route
from local_operator.server.routes import desktop_cloud_sessions as cloud_bff
from local_operator.server.utils import cloud_facade
from local_operator.server.utils.desktop_feed import DesktopFeed
from local_operator.server.utils.executors import ServerExecutors
from local_operator.session import cleanup as session_cleanup
from local_operator.session import index_prewarm, open_io, peer_rows
from local_operator.session.runtime import registry as runtime_registry
from local_operator.session.runtime import standby
from local_operator.wakes import store as wake_store
from tests.unit.server.app_state import restored_app_state

# ---------------------------------------------------------------------------
# 1. GIL priority inversion: ALL pools + lop-io-default + serve daemon threads
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lifespan_default_fallback_and_executors_promote_iff_serve_qos_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``lop-io-default`` and all 8 ``ServerExecutors`` pools promote iff ``_SERVE_QOS_ACTIVE``."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / ".local-operator"))
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    monkeypatch.setattr(gc_policy, "freeze_startup_heap", lambda *, force=False: False)

    qos_calls: list[tuple[str, int, int]] = []

    def fake_set_qos(qos: int, rel: int) -> int:
        qos_calls.append((threading.current_thread().name, qos, rel))
        return 0

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(serve_qos, "_WORKER_SET_QOS", fake_set_qos)
    monkeypatch.setattr(serve_qos, "_WORKER_SET_QOS_CHECKED", True)

    for active in (False, True):
        qos_calls.clear()
        monkeypatch.setattr(serve_qos, "_SERVE_QOS_ACTIVE", active)
        with restored_app_state(app_module.app):
            async with app_module.lifespan(app_module.app):
                # Trigger a worker in ``lop-io-default`` via asyncio.to_thread.
                default_thread = await asyncio.to_thread(lambda: threading.current_thread().name)
                assert default_thread.startswith("lop-io-default")
                executors: ServerExecutors = app_module.app.state.executors
                for pool in (
                    executors.interactive,
                    executors.background,
                    executors.snapshot,
                    executors.meta,
                    executors.health,
                    executors.buildwatch,
                    executors.search,
                    executors.mesh,
                ):
                    pool.submit(lambda: None).result(timeout=5.0)
        if not active:
            assert qos_calls == []
        else:
            prefixes = {name.rsplit("_", 1)[0] for name, _, _ in qos_calls}
            expected_pools = {
                "lop-io-default",
                "lop-io-fast",
                "lop-io-bg",
                "lop-io-snap",
                "lop-io-meta",
                "lop-io-health",
                "lop-io-buildwatch",
                "lop-io-search",
                "lop-io-mesh",
            }
            assert expected_pools <= prefixes, f"missing pools: {expected_pools - prefixes}"
            assert all(qos == serve_qos._USER_INITIATED and rel == 0 for _, qos, rel in qos_calls)


@pytest.mark.parametrize("active", [False, True])
def test_serve_daemon_threads_promote_iff_serve_qos_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, active: bool
) -> None:
    """Every long-lived serve daemon thread calls ``prioritize_worker_thread()`` at startup."""
    qos_calls: list[tuple[str, int, int]] = []

    def fake_set_qos(qos: int, rel: int) -> int:
        qos_calls.append((threading.current_thread().name, qos, rel))
        return 0

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(serve_qos, "_SERVE_QOS_ACTIVE", active)
    monkeypatch.setattr(serve_qos, "_WORKER_SET_QOS", fake_set_qos)
    monkeypatch.setattr(serve_qos, "_WORKER_SET_QOS_CHECKED", True)

    # 1. library-indexer (_run) + library-thumbs (_run_thumbnails)
    idx = library_indexer_mod.LibraryIndexer(tmp_path)
    idx._stop.set()
    t_idx = threading.Thread(target=idx._run, name="library-indexer", daemon=True)
    t_idx.start()
    t_idx.join(timeout=5.0)
    assert not t_idx.is_alive()

    t_thumb = threading.Thread(target=idx._run_thumbnails, name="library-thumbs", daemon=True)
    t_thumb.start()
    t_thumb.join(timeout=5.0)
    assert not t_thumb.is_alive()

    # 2. library-watch: SessionDirWatch._run (Linux inotify watcher)
    linux_watch = object.__new__(session_watch.SessionDirWatch)
    linux_watch._fd = None
    linux_watch._kill_r = None
    linux_watch._stop = threading.Event()
    linux_watch._stop.set()
    t_lw = threading.Thread(target=linux_watch._run, name="library-watch-linux", daemon=True)
    t_lw.start()
    t_lw.join(timeout=5.0)
    assert not t_lw.is_alive()

    # 3. library-watch: MacSessionWatch._run (macOS kqueue watcher)
    mac_watch = session_watch.MacSessionWatch(tmp_path, lambda _sid: None)
    mac_watch._stop.set()
    t_mw = threading.Thread(target=mac_watch._run, name="library-watch-mac", daemon=True)
    t_mw.start()
    t_mw.join(timeout=5.0)
    assert not t_mw.is_alive()

    # 4. lop-inbox-projects-refresh (_run)
    proj_cache = object.__new__(notif_items.SharedProjectRegistry)
    proj_cache._stop = threading.Event()
    proj_cache._stop.set()
    proj_cache._wake = threading.Event()
    t_proj = threading.Thread(
        target=proj_cache._run, name="lop-inbox-projects-refresh", daemon=True
    )
    t_proj.start()
    t_proj.join(timeout=5.0)
    assert not t_proj.is_alive()

    # 5. peer-uid-check-resolve (ensure_resolving _run)
    monkeypatch.setattr(peer_check, "_resolution", None)
    monkeypatch.setattr(
        peer_check,
        "resolve_gate",
        lambda: peer_check.PeerGate(peer_check.GateStatus("skipped", reason="test")),
    )
    fut = peer_check.ensure_resolving()
    assert fut.result(timeout=5.0).status.mode == "skipped"

    # 6. lop-standby-supervisor (_supervisor_main)
    class _StopLoop(BaseException):
        pass

    monkeypatch.setattr(standby, "_supervisor_wait", lambda: (_ for _ in ()).throw(_StopLoop()))

    def _run_supervisor_once() -> None:
        try:
            standby._supervisor_main()
        except _StopLoop:
            pass

    t_sup = threading.Thread(
        target=_run_supervisor_once, name="lop-standby-supervisor", daemon=True
    )
    t_sup.start()
    t_sup.join(timeout=5.0)
    assert not t_sup.is_alive()

    # 7. cloud-listing-loop (_sync_loop_main)
    cache = cloud_facade.CloudListingCache()
    try:

        async def _noop() -> str:
            return threading.current_thread().name

        with cache._sync_loop_lock:
            sync_loop = cache._sync_loop_locked()
            fut_loop = asyncio.run_coroutine_threadsafe(_noop(), sync_loop)
        assert fut_loop.result(timeout=5.0) == "cloud-listing-loop"
    finally:
        cache.close()

    if not active:
        assert qos_calls == []
    else:
        seen = {name for name, _, _ in qos_calls}
        expected = {
            "library-indexer",
            "library-thumbs",
            "library-watch-linux",
            "library-watch-mac",
            "lop-inbox-projects-refresh",
            "peer-uid-check-resolve",
            "lop-standby-supervisor",
            "cloud-listing-loop",
        }
        assert expected <= seen, f"missing daemon threads: {expected - seen}"
        assert all(qos == serve_qos._USER_INITIATED and rel == 0 for _, qos, rel in qos_calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("active", [False, True])
async def test_remaining_serve_pools_and_daemons_promote_iff_serve_qos_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, active: bool
) -> None:
    """Verify Wave 1 MAJOR-1 pools/daemons promote iff ``_SERVE_QOS_ACTIVE``."""
    import io

    qos_calls: list[tuple[str, int, int]] = []

    def fake_set_qos(qos: int, rel: int) -> int:
        qos_calls.append((threading.current_thread().name, qos, rel))
        return 0

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(serve_qos, "_SERVE_QOS_ACTIVE", active)
    monkeypatch.setattr(serve_qos, "_WORKER_SET_QOS", fake_set_qos)
    monkeypatch.setattr(serve_qos, "_WORKER_SET_QOS_CHECKED", True)

    # Reset singleton pools so fresh worker threads spawn under our spy.
    auth_store.shutdown_selection_lane(wait=True)
    open_io.shutdown_fallback_pool(wait=True)
    open_io.shutdown_blocking_pool(wait=True)
    try:
        # 1. lop-auth-read (providers/auth_store.py)
        auth_name = auth_store._selection_lane().submit(lambda: threading.current_thread().name)
        assert auth_name.result(timeout=5.0).startswith("lop-auth-read")

        # 2. lop-io-open + lop-io-block (session/open_io.py)
        open_name = open_io._fallback_pool().submit(lambda: threading.current_thread().name)
        block_name = open_io._blocking_lane().submit(lambda: threading.current_thread().name)
        assert open_name.result(timeout=5.0).startswith("lop-io-open")
        assert block_name.result(timeout=5.0).startswith("lop-io-block")

        # 3. serve-loop-watchdog (server/loop_watchdog.py)
        wd = loop_watchdog.LoopWatchdog(dump_path=tmp_path / "stall.log", restart=None)
        wd._stop.set()
        wd.start()
        assert wd._thread is not None
        wd._thread.join(timeout=5.0)
        assert not wd._thread.is_alive()

        # 4. serve-log-sink (serve_logging.py)
        log_handler = serve_logging.ServeLogHandler(io.StringIO(), capacity=4)
        log_handler.close()
        log_handler._worker.join(timeout=5.0)
        assert not log_handler._worker.is_alive()

        # 5. lop-temporary-sweeper (session/cleanup.py)
        session_cleanup.stop_temporary_sweeper()
        cfg = ConfigManager(config_dir=tmp_path)
        assert session_cleanup.start_temporary_sweeper(cfg, tmp_path) is True
        # Give thread a moment to enter loop() before stopping cleanly.
        sweeper_thread = session_cleanup._TEMPORARY_SWEEPER.get("thread")
        assert sweeper_thread is not None
        await asyncio.sleep(0.05)
        session_cleanup.stop_temporary_sweeper()
        assert not sweeper_thread.is_alive()

        # 6. lop-record-writer (session/runtime/registry.py)
        pub = object.__new__(runtime_registry.RecordPublisher)
        pub._state = threading.Condition()
        pub._written = 0
        pub._requested = 0
        pub._closed = True
        pub._writer = None
        assert pub._ensure_writer() is True
        assert pub._writer is not None
        pub._writer.join(timeout=5.0)
        assert not pub._writer.is_alive()

        # 7. lop-inbox-projects-warm (notifications/items.py)
        warm_t = notif_items.warm_shared_project_registry(tmp_path)
        warm_t.join(timeout=5.0)
        assert not warm_t.is_alive()

        # 8. lop-model-prewarm (session/index_prewarm.py)
        prewarm_name = await index_prewarm._in_daemon_thread(
            lambda: threading.current_thread().name
        )
        assert prewarm_name == "lop-model-prewarm"

        # 9. lop-bytecode-warm (bytecode.py)
        monkeypatch.setattr(sys, "pycache_prefix", None)
        t_bc = threading.Thread(target=bytecode._run_child, name="lop-bytecode-warm", daemon=True)
        t_bc.start()
        t_bc.join(timeout=5.0)
        assert not t_bc.is_alive()
    finally:
        auth_store.shutdown_selection_lane(wait=True)
        open_io.shutdown_fallback_pool(wait=True)
        open_io.shutdown_blocking_pool(wait=True)
        session_cleanup.stop_temporary_sweeper()

    if not active:
        assert qos_calls == []
    else:
        seen_prefixes = {name.rsplit("_", 1)[0] for name, _, _ in qos_calls}
        expected = {
            "lop-auth-read",
            "lop-io-open",
            "lop-io-block",
            "serve-loop-watchdog",
            "serve-log-sink",
            "lop-temporary-sweeper",
            "lop-record-writer",
            "lop-inbox-projects-warm",
            "lop-model-prewarm",
            "lop-bytecode-warm",
        }
        assert expected <= seen_prefixes, f"missing promoted threads: {expected - seen_prefixes}"
        assert all(qos == serve_qos._USER_INITIATED and rel == 0 for _, qos, rel in qos_calls)


@pytest.mark.asyncio
async def test_every_lop_or_serve_thread_spawned_during_lifespan_invokes_prioritize_worker_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every newly spawned ``lop-*`` / ``serve-*`` thread in ``lifespan()`` promotes QoS."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / ".local-operator"))
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    monkeypatch.setattr(gc_policy, "freeze_startup_heap", lambda *, force=False: False)

    # Ensure singleton lanes spawn freshly inside this lifespan.
    auth_store.shutdown_selection_lane(wait=True)
    open_io.shutdown_fallback_pool(wait=True)
    open_io.shutdown_blocking_pool(wait=True)
    session_cleanup.stop_temporary_sweeper()

    qos_lock = threading.Lock()
    promoted_threads: set[str] = set()
    spawned_threads: list[threading.Thread] = []

    def fake_set_qos(qos: int, rel: int) -> int:
        assert qos == serve_qos._USER_INITIATED and rel == 0
        with qos_lock:
            promoted_threads.add(threading.current_thread().name)
        return 0

    real_start = threading.Thread.start

    def spy_start(self: threading.Thread) -> None:
        spawned_threads.append(self)
        real_start(self)

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(serve_qos, "_SERVE_QOS_ACTIVE", True)
    monkeypatch.setattr(serve_qos, "_WORKER_SET_QOS", fake_set_qos)
    monkeypatch.setattr(serve_qos, "_WORKER_SET_QOS_CHECKED", True)
    monkeypatch.setattr(threading.Thread, "start", spy_start)

    try:
        with restored_app_state(app_module.app):
            async with app_module.lifespan(app_module.app):
                # Allow early background boot threads to enter their entrypoints.
                await asyncio.sleep(0.15)
        # Wait briefly for any just-started daemon thread to execute its first line.
        lop_serve_names = {t.name for t in spawned_threads if t.name.startswith(("lop-", "serve-"))}
        assert lop_serve_names, "expected lifespan to spawn lop-*/serve-* threads"
        deadline = asyncio.get_running_loop().time() + 2.0
        while asyncio.get_running_loop().time() < deadline:
            with qos_lock:
                missing = lop_serve_names - promoted_threads
            if not missing:
                break
            await asyncio.sleep(0.02)
        with qos_lock:
            missing = lop_serve_names - promoted_threads
        assert not missing, f"unpromoted lop-*/serve-* threads from lifespan: {sorted(missing)}"
    finally:
        auth_store.shutdown_selection_lane(wait=True)
        open_io.shutdown_fallback_pool(wait=True)
        open_io.shutdown_blocking_pool(wait=True)
        session_cleanup.stop_temporary_sweeper()


def test_open_io_worker_initializer_does_not_cold_import_serve_qos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calling ``_prioritize_open_io_worker`` without ``serve_qos`` loaded must not import it."""
    monkeypatch.delitem(sys.modules, "local_operator.server.serve_qos", raising=False)
    open_io._prioritize_open_io_worker()
    assert "local_operator.server.serve_qos" not in sys.modules


# ---------------------------------------------------------------------------
# 2. MainThread SSL context elimination (CloudComputeClient, app.py, BFF)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cloud_compute_client_reuses_bundled_ssl_context_without_reparsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``CloudComputeClient()`` uses ``tls_options()`` and never re-parses CA roots per call."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    async_http.bundled_ssl_context.cache_clear()

    ssl_create_calls = 0
    real_create_ssl = httpx.create_ssl_context

    def spy_create_ssl(*args: Any, **kwargs: Any) -> ssl.SSLContext:
        nonlocal ssl_create_calls
        ssl_create_calls += 1
        return real_create_ssl(*args, **kwargs)

    monkeypatch.setattr(httpx, "create_ssl_context", spy_create_ssl)
    try:
        c1 = CloudComputeClient()
        c2 = CloudComputeClient()
        c3 = CloudComputeClient()
        try:
            # Exactly one cached SSLContext parse across all 3 clients.
            assert ssl_create_calls == 1
        finally:
            await c1.aclose()
            await c2.aclose()
            await c3.aclose()
    finally:
        async_http.bundled_ssl_context.cache_clear()


@pytest.mark.asyncio
async def test_lifespan_prewarms_bundled_ssl_context_off_mainthread_on_background(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lifespan startup prewarms ``bundled_ssl_context()`` on ``lop-io-bg``, never MainThread."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / ".local-operator"))
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setattr(gc_policy, "freeze_startup_heap", lambda *, force=False: False)
    async_http.bundled_ssl_context.cache_clear()

    prewarm_threads: list[str] = []
    real_create_ssl = httpx.create_ssl_context

    def spy_create_ssl(*args: Any, **kwargs: Any) -> ssl.SSLContext:
        prewarm_threads.append(threading.current_thread().name)
        return real_create_ssl(*args, **kwargs)

    monkeypatch.setattr(httpx, "create_ssl_context", spy_create_ssl)
    try:
        with restored_app_state(app_module.app):
            async with app_module.lifespan(app_module.app):
                task = app_module.app.state.boot_ssl_prewarm_task
                assert task is not None
                await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
                assert async_http.bundled_ssl_context.cache_info().currsize == 1
        assert prewarm_threads
        assert all(name.startswith("lop-io-bg") for name in prewarm_threads), prewarm_threads
        assert threading.main_thread().name not in prewarm_threads
    finally:
        async_http.bundled_ssl_context.cache_clear()


@pytest.mark.asyncio
async def test_desktop_cloud_sessions_never_parses_ssl_on_mainthread_and_stays_monkeypatchable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_with_client`` runs ``cloud_login`` & ``login.client`` on ``lop-io-default``."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    async_http.bundled_ssl_context.cache_clear()

    login = cloud_facade.CloudLogin(1, "owner-phase11", "gen-1", "https://api.radienthq.com")
    login_threads: list[str] = []
    ssl_threads: list[str] = []
    real_create_ssl = httpx.create_ssl_context

    def spy_cloud_login() -> cloud_facade.CloudLogin:
        login_threads.append(threading.current_thread().name)
        return login

    def spy_create_ssl(*args: Any, **kwargs: Any) -> ssl.SSLContext:
        ssl_threads.append(threading.current_thread().name)
        return real_create_ssl(*args, **kwargs)

    monkeypatch.setattr(cloud_bff, "cloud_login", spy_cloud_login)
    monkeypatch.setattr(httpx, "create_ssl_context", spy_create_ssl)

    loop = asyncio.get_running_loop()
    default_pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=2, thread_name_prefix="lop-io-default"
    )
    monkeypatch.setattr(loop, "_default_executor", default_pool)
    try:
        # 1. Cold cache: _with_client offloads login & login.client via asyncio.to_thread
        #    onto QoS-promoted ``lop-io-default`` (never MainThread or unpromoted AnyIO).
        async def _inspect(client: CloudComputeClient) -> CloudComputeClient:
            return client

        client1 = await cloud_bff._with_client(_inspect)
        assert isinstance(client1, CloudComputeClient)
        assert len(ssl_threads) == 1
        assert ssl_threads[0] != threading.main_thread().name
        assert ssl_threads[0].startswith("lop-io-default"), ssl_threads
        assert "AnyIO" not in ssl_threads[0]
        assert login_threads
        assert all(t.startswith("lop-io-default") for t in login_threads), login_threads

        # 2. Warm cache: subsequent _with_client calls perform zero SSL context builds.
        client2 = await cloud_bff._with_client(_inspect)
        assert isinstance(client2, CloudComputeClient)
        assert len(ssl_threads) == 1

        # 3. Real GET /v1/desktop/cloud-capacity route runs login.client off MainThread
        #    on ``lop-io-default`` and returns 200 without re-parsing SSL roots.
        probe_app = FastAPI()
        probe_app.dependency_overrides[desktop_mod.require_desktop] = lambda: None
        probe_app.include_router(cloud_bff.router)
        client_factory_threads: list[str] = []

        class _FakeCapClient:
            async def capacity(self) -> Any:
                from local_operator.remote_compute.cloud_client import CloudCapacity

                return CloudCapacity.from_dict(
                    {"enabled": True, "eligible": True, "funded": True, "compute_modes": []}
                )

            async def aclose(self) -> None:
                pass

        def fake_login_client(_self: cloud_facade.CloudLogin) -> Any:
            client_factory_threads.append(threading.current_thread().name)
            return _FakeCapClient()

        monkeypatch.setattr(cloud_facade.CloudLogin, "client", fake_login_client)
        async with AsyncClient(
            transport=ASGITransport(app=probe_app), base_url="http://127.0.0.1"
        ) as http_client:
            cap_resp = await http_client.get("/v1/desktop/cloud-capacity")
            assert cap_resp.status_code == 200, cap_resp.text
            assert cap_resp.json()["enabled"] is True
        assert client_factory_threads
        assert all(t.startswith("lop-io-default") for t in client_factory_threads)
        assert len(ssl_threads) == 1
    finally:
        loop._default_executor = None  # type: ignore[attr-defined]
        default_pool.shutdown(wait=True, cancel_futures=True)
        async_http.bundled_ssl_context.cache_clear()


@pytest.mark.asyncio
async def test_lifespan_finally_cancels_boot_ssl_prewarm_task_when_teardown_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``finally:`` cancels & clears ``boot_ssl_prewarm_task`` even if earlier teardown raises."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / ".local-operator"))
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    monkeypatch.setattr(gc_policy, "freeze_startup_heap", lambda *, force=False: False)

    gate = threading.Event()

    def slow_ssl_context() -> Any:
        gate.wait(timeout=5.0)
        return None

    monkeypatch.setattr(async_http, "bundled_ssl_context", slow_ssl_context)

    captured_ssl_task: asyncio.Task[None] | None = None
    captured_warmup_task: asyncio.Task[None] | None = None
    real_gather = asyncio.gather
    raised_once = False

    def spy_gather(*aws: Any, **kwargs: Any) -> Any:
        nonlocal raised_once
        if (
            not raised_once
            and captured_warmup_task is not None
            and len(aws) == 1
            and aws[0] is captured_warmup_task
        ):
            raised_once = True
            # Release worker so ``finally:`` can cleanly finish cancelling/gathering ssl task.
            gate.set()
            raise RuntimeError("forced-teardown-boom")
        return real_gather(*aws, **kwargs)

    try:
        with restored_app_state(app_module.app):
            with pytest.raises(RuntimeError, match="forced-teardown-boom"):
                async with app_module.lifespan(app_module.app):
                    captured_warmup_task = app_module.app.state.boot_warmup_task
                    captured_ssl_task = app_module.app.state.boot_ssl_prewarm_task
                    assert captured_warmup_task is not None
                    assert captured_ssl_task is not None
                    monkeypatch.setattr(asyncio, "gather", spy_gather)
            assert raised_once is True
            assert captured_ssl_task is not None
            assert captured_ssl_task.done()
            assert getattr(app_module.app.state, "boot_ssl_prewarm_task", None) is None
    finally:
        gate.set()


# ---------------------------------------------------------------------------
# 3. MainThread secret-store I/O elimination (server/routes/credentials.py)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_credentials_routes_run_secret_store_io_off_mainthread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``GET /v1/credentials`` and ``PATCH /v1/credentials`` execute on ``lop-io-fast``."""
    from local_operator.providers import registry as provider_registry
    from local_operator.secrets import access as secrets_access

    executors = ServerExecutors(interactive_workers=2)
    cfg = ConfigManager(config_dir=tmp_path)
    probe_app = FastAPI()
    probe_app.state.executors = executors
    probe_app.dependency_overrides[get_config_manager] = lambda: cfg
    probe_app.include_router(credentials_route.router)

    seen_threads: dict[str, list[str]] = {
        "stored_provider_env_keys": [],
        "open_store": [],
        "store_provider_key": [],
    }
    real_stored = provider_registry.stored_provider_env_keys
    real_open = secrets_access.open_store
    real_store_key = provider_registry.store_provider_key

    def spy_stored(base: Path | None = None) -> set[str]:
        seen_threads["stored_provider_env_keys"].append(threading.current_thread().name)
        return real_stored(base)

    def spy_open(*args: Any, **kwargs: Any) -> Any:
        seen_threads["open_store"].append(threading.current_thread().name)
        return real_open(*args, **kwargs)

    def spy_store_key(env_key: str, value: str, *, base: Path | None = None) -> Any:
        seen_threads["store_provider_key"].append(threading.current_thread().name)
        return real_store_key(env_key, value, base=base)

    monkeypatch.setattr(provider_registry, "stored_provider_env_keys", spy_stored)
    monkeypatch.setattr(secrets_access, "open_store", spy_open)
    monkeypatch.setattr(provider_registry, "store_provider_key", spy_store_key)

    main_name = threading.main_thread().name
    try:
        async with AsyncClient(
            transport=ASGITransport(app=probe_app), base_url="http://127.0.0.1"
        ) as client:
            patch_resp = await client.patch(
                "/v1/credentials", json={"key": "OPENAI_API_KEY", "value": "sk-test-phase11"}
            )
            assert patch_resp.status_code == 200, patch_resp.text

            get_resp = await client.get("/v1/credentials")
            assert get_resp.status_code == 200, get_resp.text
            assert "OPENAI_API_KEY" in get_resp.json()["result"]["keys"]

        for fn_name, threads in seen_threads.items():
            assert threads, f"{fn_name} was not called"
            assert all(t != main_name for t in threads), (fn_name, threads)
            assert all(t.startswith("lop-io-fast") for t in threads), (fn_name, threads)

        # Direct positional call without FastAPI Request still runs off MainThread.
        seen_threads["stored_provider_env_keys"].clear()
        direct = await credentials_route.list_credentials(cfg)
        assert direct.result is not None
        assert "OPENAI_API_KEY" in direct.result["keys"]
        assert all(t != main_name for t in seen_threads["stored_provider_env_keys"])
    finally:
        executors.shutdown(wait=True, cancel_futures=True)


# ---------------------------------------------------------------------------
# 4A. Zero clone_json allocations in DesktopFeed._probe_status_bundle()
# ---------------------------------------------------------------------------


def test_desktop_feed_probe_status_bundle_performs_zero_clone_json_on_cache_hits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1 Hz ``_probe_status_bundle`` skips ``clone_json`` while defaults stay isolated."""
    from local_operator import stat_cache

    wake_store._dir_cache().clear()
    monitor_store._dir_cache().clear()

    sid = "sess11223344"
    wake_store.write_entry(
        tmp_path,
        sid,
        cwd=str(tmp_path),
        schedules=[{"id": "w1", "kind": "cron", "next_due_at": 1_900_000_000_000}],
    )
    monitor_store.write_entry(
        tmp_path,
        sid,
        cwd=str(tmp_path),
        monitors=[{"id": "m1", "interval_s": 60, "next_due_at": 1_900_000_000_000}],
    )

    feed = DesktopFeed(tmp_path)
    # Prime stat caches on first read.
    first_bundle = feed._probe_status_bundle()
    assert sid in first_bundle[4]
    assert sid in first_bundle[5]
    assert first_bundle[4][sid]["session_id"] == sid
    assert first_bundle[5][sid]["session_id"] == sid

    clone_calls = 0
    real_clone_json = stat_cache.clone_json

    def spy_clone_json(value: Any) -> Any:
        nonlocal clone_calls
        clone_calls += 1
        return real_clone_json(value)

    monkeypatch.setattr(stat_cache, "clone_json", spy_clone_json)
    # Patch the default copy_fn bound on StatDirCache.scan_entries to observe any clone_json use.
    real_scan = stat_cache.StatDirCache.scan_entries

    def spy_scan(self: Any, *args: Any, **kwargs: Any) -> Any:
        if "copy_fn" not in kwargs:
            kwargs["copy_fn"] = spy_clone_json
        return real_scan(self, *args, **kwargs)

    monkeypatch.setattr(stat_cache.StatDirCache, "scan_entries", spy_scan)

    # Repeated 1 Hz status probe ticks on unchanged files: ZERO clone_json calls.
    for _ in range(5):
        bundle = feed._probe_status_bundle()
        assert bundle[4][sid]["schedules"][0]["id"] == "w1"
        assert bundle[5][sid]["monitors"][0]["id"] == "m1"
    assert clone_calls == 0

    # Default read_index() callers still receive isolated clones: mutating them
    # never corrupts the cache or read-only DesktopFeed views.
    wake_copy = wake_store.read_index(tmp_path)
    monitor_copy = monitor_store.read_index(tmp_path)
    assert clone_calls >= 2
    wake_copy[sid]["schedules"].append({"id": "mutated"})
    wake_copy[sid]["session_id"] = "corrupted"
    monitor_copy[sid]["monitors"].append({"id": "mutated"})
    monitor_copy[sid]["session_id"] = "corrupted"

    fresh_bundle = feed._probe_status_bundle()
    assert len(fresh_bundle[4][sid]["schedules"]) == 1
    assert fresh_bundle[4][sid]["session_id"] == sid
    assert len(fresh_bundle[5][sid]["monitors"]) == 1
    assert fresh_bundle[5][sid]["session_id"] == sid


# ---------------------------------------------------------------------------
# 4B. Stray peer_rows.read_listing callers isolated onto lop-io-mesh
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_remote_attention_and_orphan_sweep_route_peer_listing_onto_mesh_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``remote_attention.run_forever`` and ``asks.orphans.run_forever`` use ``lop-io-mesh``."""
    loop = asyncio.get_running_loop()
    executors = ServerExecutors(background_workers=2, mesh_workers=2)

    # Saturate a custom lop-io-default pool to prove neither loop ever touches default workers.
    entered = threading.Barrier(3)
    release = threading.Event()
    default_pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=2, thread_name_prefix="lop-io-default"
    )

    def _pin() -> None:
        entered.wait(timeout=5.0)
        release.wait(timeout=10.0)

    monkeypatch.setattr(loop, "_default_executor", default_pool)
    pinned = [default_pool.submit(_pin) for _ in range(2)]
    entered.wait(timeout=5.0)

    ra_listing_threads: list[str] = []
    ra_observe_threads: list[str] = []
    ra_done = asyncio.Event()

    def fake_read_listing(root: Path, **_kw: Any) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        ra_listing_threads.append(threading.current_thread().name)
        return (), ()

    real_observe = remote_attention.RemoteAttentionWatcher.observe

    def spy_observe(self: Any, rows: Any, unanswered: Any = ()) -> Any:
        ra_observe_threads.append(threading.current_thread().name)
        res = real_observe(self, rows, unanswered)
        loop.call_soon_threadsafe(ra_done.set)
        return res

    orphan_prime_threads: list[str] = []
    orphan_sweep_threads: list[str] = []
    orphan_done = asyncio.Event()

    def spy_prime_peer_rows(_root: Path | str) -> None:
        orphan_prime_threads.append(threading.current_thread().name)

    def spy_sweep(_root: Path | str, **_kw: Any) -> Any:
        orphan_sweep_threads.append(threading.current_thread().name)
        loop.call_soon_threadsafe(orphan_done.set)
        return asks_orphans.SweepReport(dry_run=False)

    monkeypatch.setattr(peer_rows, "read_listing", fake_read_listing)
    monkeypatch.setattr(remote_attention.RemoteAttentionWatcher, "observe", spy_observe)
    monkeypatch.setattr(asks_orphans, "prime_peer_rows", spy_prime_peer_rows)
    monkeypatch.setattr(asks_orphans, "sweep", spy_sweep)

    ra_task = asyncio.create_task(
        remote_attention.run_forever(tmp_path, interval_s=60.0, executors=executors)
    )
    orphan_task = asyncio.create_task(
        asks_orphans.run_forever(tmp_path, interval_s=60.0, first_delay_s=0.0, executors=executors)
    )
    try:
        await asyncio.wait_for(asyncio.gather(ra_done.wait(), orphan_done.wait()), timeout=3.0)
        assert ra_listing_threads
        assert all(t.startswith("lop-io-mesh") for t in ra_listing_threads), ra_listing_threads
        assert ra_observe_threads
        assert all(t.startswith("lop-io-bg") for t in ra_observe_threads), ra_observe_threads
        assert orphan_prime_threads
        assert all(t.startswith("lop-io-mesh") for t in orphan_prime_threads), orphan_prime_threads
        assert orphan_sweep_threads
        assert all(t.startswith("lop-io-bg") for t in orphan_sweep_threads), orphan_sweep_threads
    finally:
        ra_task.cancel()
        orphan_task.cancel()
        await asyncio.gather(ra_task, orphan_task, return_exceptions=True)
        release.set()
        for fut in pinned:
            fut.result(timeout=5.0)
        loop._default_executor = None  # type: ignore[attr-defined]
        default_pool.shutdown(wait=True, cancel_futures=True)
        executors.shutdown(wait=True, cancel_futures=True)
