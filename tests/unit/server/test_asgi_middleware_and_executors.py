"""Tests for Workstream 1 & 5a: pure-ASGI middleware stack, ServerExecutors, and boot warmup.

Asserts structural invariants (middleware class ordering, zero BaseHTTPMiddleware
overhead, unbuffered SSE streaming, thread-pool lane isolation under saturated
background workers, paint-hold gating of Wave 1/Wave 2 boot warmups, and clean
lifespan thread teardown) rather than brittle wall-clock timings.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import Message

from local_operator.server import app as app_module
from local_operator.server import desktop as desktop_mod
from local_operator.server import early_paint_hold, interaction_timing
from local_operator.server import registry as serve_registry
from local_operator.server import reload as serve_reload
from local_operator.server.utils.executors import (
    ServerExecutors,
    get_executors,
    run_background,
    run_health,
    run_interactive,
    run_open_meta,
    run_snapshot,
)
from local_operator.session import transcript_index
from tests.unit.server.app_state import restored_app_state

TOKEN = "synthetic-asgi-executors-test-token"
_CTX_VAR: contextvars.ContextVar[str] = contextvars.ContextVar("test_executors_ctx", default="none")


def _executor_threads() -> list[threading.Thread]:
    prefixes = (
        "lop-io-fast",
        "lop-io-bg",
        "lop-io-snap",
        "lop-io-meta",
        "lop-io-health",
        "lop-io-search",
        "lop-io-default",
    )
    return [t for t in threading.enumerate() if t.name.startswith(prefixes) and t.is_alive()]


def test_middleware_stack_is_pure_asgi_and_preserves_exact_order() -> None:
    """Zero BaseHTTPMiddleware layers on the real app, exact onion order preserved."""
    classes = [entry.cls for entry in app_module.app.user_middleware]
    assert BaseHTTPMiddleware not in classes, f"BaseHTTPMiddleware still mounted: {classes}"
    assert classes == [
        early_paint_hold.EarlyPaintHoldMiddleware,
        interaction_timing.InteractionTiming,
        app_module.DesktopSupplementResponsePolicyMiddleware,
        app_module.StaticResponsePolicyMiddleware,
        app_module.HostAdmissionMiddleware,
        app_module.DesktopOriginCorsMiddleware,
        CORSMiddleware,
        serve_reload.ReloadAdmissionMiddleware,
        app_module.StandaloneBrowserWriteGateMiddleware,
        app_module.ManagedDesktopBoundaryMiddleware,
    ]


@pytest.mark.asyncio
async def test_non_http_scopes_pass_straight_through_all_six_pure_asgi_middlewares() -> None:
    middleware_classes = (
        app_module.ManagedDesktopBoundaryMiddleware,
        app_module.StandaloneBrowserWriteGateMiddleware,
        app_module.DesktopOriginCorsMiddleware,
        app_module.HostAdmissionMiddleware,
        app_module.StaticResponsePolicyMiddleware,
        app_module.DesktopSupplementResponsePolicyMiddleware,
    )
    for mw_cls in middleware_classes:
        seen_types: list[str] = []

        async def inner(scope: Any, receive: Any, send: Any) -> None:
            seen_types.append(scope["type"])

        wrapped = mw_cls(inner)

        async def noop_receive() -> dict[str, Any]:
            return {"type": "lifespan.startup"}

        async def noop_send(message: Any) -> None:
            return None

        await wrapped({"type": "lifespan"}, noop_receive, noop_send)
        await wrapped({"type": "websocket", "path": "/v1/static/ws"}, noop_receive, noop_send)
        assert seen_types == ["lifespan", "websocket"], mw_cls.__name__


@pytest.mark.asyncio
async def test_pure_asgi_stack_preserves_security_policies_and_streams_sse_unbuffered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Host, static, supplement, standalone write, CORS, boundary, and unbuffered SSE."""
    monkeypatch.setattr(desktop_mod, "_SPAWN_BEARER", None)
    monkeypatch.setattr(desktop_mod, "_CLAIMED", None)
    monkeypatch.delenv(desktop_mod.TOKEN_ENV, raising=False)
    monkeypatch.delenv(desktop_mod.ORIGINS_ENV, raising=False)

    probe = FastAPI()
    gate = asyncio.Event()
    disconnect_gate = asyncio.Event()
    second_chunk_sent = asyncio.Event()

    @probe.get("/health")
    async def _health() -> dict[str, str]:
        return {"status": "ok"}

    @probe.get("/v1/static/image")
    async def _static_image() -> dict[str, str]:
        return {"kind": "image"}

    @probe.get("/v1/config")
    async def _config() -> dict[str, str]:
        return {"config": "ok"}

    @probe.post("/v1/config")
    async def _post_config() -> dict[str, str]:
        return {"updated": "yes"}

    @probe.get("/v1/desktop/sessions/abc123def456/supplements/deadbeef/document")
    async def _supplement() -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": "missing"})

    @probe.get("/v1/desktop/events")
    async def _sse() -> StreamingResponse:
        async def gen() -> AsyncIterator[bytes]:
            yield b"data: first\n\n"
            await gate.wait()
            yield b"data: second\n\n"
            second_chunk_sent.set()
            await disconnect_gate.wait()

        return StreamingResponse(gen(), media_type="text/event-stream")

    # Mount the exact production stack order.
    probe.add_middleware(app_module.ManagedDesktopBoundaryMiddleware)
    probe.add_middleware(app_module.StandaloneBrowserWriteGateMiddleware)
    probe.add_middleware(serve_reload.ReloadAdmissionMiddleware, owner=probe)
    probe.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    probe.add_middleware(app_module.DesktopOriginCorsMiddleware)
    probe.add_middleware(app_module.HostAdmissionMiddleware)
    probe.add_middleware(app_module.StaticResponsePolicyMiddleware)
    probe.add_middleware(app_module.DesktopSupplementResponsePolicyMiddleware)
    probe.add_middleware(interaction_timing.InteractionTiming)
    probe.add_middleware(early_paint_hold.EarlyPaintHoldMiddleware)

    async with AsyncClient(
        transport=ASGITransport(app=probe),
        base_url="http://127.0.0.1:1111",
    ) as client:
        # 1. Host admission blocks DNS rebinding; static 403 still gets nosniff + CSP.
        bad_health = await client.get("/health", headers={"Host": "rebind.attacker.test"})
        assert bad_health.status_code == 403
        bad_static = await client.get("/v1/static/image", headers={"Host": "rebind.attacker.test"})
        assert bad_static.status_code == 403
        assert bad_static.headers.get("x-content-type-options") == "nosniff"
        assert "content-security-policy" in bad_static.headers

        # 2. Standalone cross-origin POST refused AND foreign CORS grant stripped.
        bad_post = await client.post(
            "/v1/config",
            headers={"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},
        )
        assert bad_post.status_code == 403
        assert "access-control-allow-origin" not in bad_post.headers
        assert "access-control-allow-credentials" not in bad_post.headers

        # 3. Supplement route error still receives nosniff + no-store.
        supp = await client.get("/v1/desktop/sessions/abc123def456/supplements/deadbeef/document")
        assert supp.status_code == 404
        assert supp.headers.get("x-content-type-options") == "nosniff"
        assert supp.headers.get("cache-control") == "no-store"

        # 4. Managed mode boundary + CORS allowlist enforcement.
        monkeypatch.setenv(desktop_mod.TOKEN_ENV, TOKEN)
        monkeypatch.setenv(desktop_mod.ORIGINS_ENV, "http://localhost:5187")

        unauth = await client.get("/v1/config")
        assert unauth.status_code == 401
        auth_ok = await client.get(
            "/v1/config",
            headers={"Authorization": f"Bearer {TOKEN}", "Origin": "http://localhost:5187"},
        )
        assert auth_ok.status_code == 200
        assert auth_ok.headers.get("cache-control") == "no-store"
        assert auth_ok.headers.get("access-control-allow-origin") == "http://localhost:5187"

        preflight_evil = await client.options(
            "/v1/config",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert "access-control-allow-origin" not in preflight_evil.headers
        assert "access-control-allow-credentials" not in preflight_evil.headers

    # 5. Unbuffered SSE streaming + clean client disconnect through the REAL
    # ASGI stack (httpx.ASGITransport buffers full responses, so we drive the
    # ASGI app directly with an async queue).
    sent: asyncio.Queue[Message] = asyncio.Queue()
    client_disconnected = asyncio.Event()

    async def asgi_receive() -> Message:
        await client_disconnected.wait()
        return {"type": "http.disconnect"}

    async def asgi_send(message: Message) -> None:
        await sent.put(message)

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/v1/desktop/events",
        "raw_path": b"/v1/desktop/events",
        "query_string": b"",
        "headers": [
            (b"host", b"127.0.0.1:1111"),
            (b"authorization", f"Bearer {TOKEN}".encode("latin-1")),
            (b"origin", b"http://localhost:5187"),
        ],
        "client": ("127.0.0.1", 55555),
        "server": ("127.0.0.1", 1111),
        "app": probe,
    }
    server_task = asyncio.create_task(probe(scope, asgi_receive, asgi_send))
    try:
        start_msg = await asyncio.wait_for(sent.get(), timeout=5.0)
        assert start_msg["type"] == "http.response.start"
        assert start_msg["status"] == 200
        resp_headers = {k.lower(): v for k, v in start_msg["headers"]}
        assert resp_headers.get(b"cache-control") == b"no-store"
        assert resp_headers.get(b"access-control-allow-origin") == b"http://localhost:5187"

        first_chunk = await asyncio.wait_for(sent.get(), timeout=5.0)
        assert first_chunk["type"] == "http.response.body"
        assert first_chunk["body"] == b"data: first\n\n"
        assert first_chunk.get("more_body") is True
        # Proves unbuffered streaming: chunk 1 arrived while gate is still closed.
        assert not gate.is_set()
        assert not second_chunk_sent.is_set()

        gate.set()
        second_chunk = await asyncio.wait_for(sent.get(), timeout=5.0)
        assert second_chunk["type"] == "http.response.body"
        assert second_chunk["body"] == b"data: second\n\n"

        # Client disconnects while stream is waiting on disconnect_gate -> clean exit!
        client_disconnected.set()
        await asyncio.wait_for(server_task, timeout=5.0)
    finally:
        gate.set()
        disconnect_gate.set()
        client_disconnected.set()
        if not server_task.done():
            server_task.cancel()
            await asyncio.gather(server_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_compatibility_middleware_function_exports_work_with_http_decorator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 6 legacy function symbols remain importable and runnable as http middlewares."""
    monkeypatch.setattr(desktop_mod, "_SPAWN_BEARER", None)
    monkeypatch.setattr(desktop_mod, "_CLAIMED", None)
    monkeypatch.setenv(desktop_mod.TOKEN_ENV, TOKEN)
    monkeypatch.setenv(desktop_mod.ORIGINS_ENV, "http://localhost:5187")

    probe = FastAPI()

    @probe.get("/v1/config")
    async def _config() -> dict[str, str]:
        return {"ok": "1"}

    @probe.get("/v1/static/doc")
    async def _static_doc() -> dict[str, str]:
        return {"ok": "1"}

    @probe.get("/v1/desktop/sessions/s123/supplements/d1/document")
    async def _supp() -> dict[str, str]:
        return {"ok": "1"}

    probe.middleware("http")(app_module.managed_desktop_boundary)
    probe.middleware("http")(app_module.standalone_browser_write_gate)
    probe.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    probe.middleware("http")(app_module.desktop_origin_cors)
    probe.middleware("http")(app_module.host_admission)
    probe.middleware("http")(app_module.static_response_policy)
    probe.middleware("http")(app_module.desktop_supplement_response_policy)

    async with AsyncClient(
        transport=ASGITransport(app=probe),
        base_url="http://127.0.0.1:1111",
    ) as client:
        assert (await client.get("/v1/config")).status_code == 401
        ok = await client.get(
            "/v1/config",
            headers={"Authorization": f"Bearer {TOKEN}", "Origin": "http://localhost:5187"},
        )
        assert ok.status_code == 200
        assert ok.headers.get("cache-control") == "no-store"
        assert ok.headers.get("access-control-allow-origin") == "http://localhost:5187"

        evil_origin = await client.get(
            "/v1/config",
            headers={"Authorization": f"Bearer {TOKEN}", "Origin": "https://evil.example"},
        )
        assert evil_origin.status_code == 403
        assert "access-control-allow-origin" not in evil_origin.headers

        static_resp = await client.get("/v1/static/doc", headers={"Origin": "https://evil.example"})
        assert static_resp.status_code == 200
        assert static_resp.headers.get("x-content-type-options") == "nosniff"
        assert "access-control-allow-origin" not in static_resp.headers

        supp_resp = await client.get(
            "/v1/desktop/sessions/s123/supplements/d1/document",
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        assert supp_resp.status_code == 200
        assert supp_resp.headers.get("x-content-type-options") == "nosniff"
        assert supp_resp.headers.get("cache-control") == "no-store"

        bad_host = await client.get("/v1/static/doc", headers={"Host": "evil.example"})
        assert bad_host.status_code == 403
        assert bad_host.headers.get("x-content-type-options") == "nosniff"


@pytest.mark.asyncio
async def test_server_executors_lane_isolation_contextvars_and_fallback() -> None:
    """Negative control: saturating ALL 4 background workers never stalls interactive lane."""
    executors = ServerExecutors()
    try:
        # Lookup helpers across direct, state, app, Request, and absent targets.
        fake_app = FastAPI()
        fake_app.state.executors = executors
        fake_request = Request({"type": "http", "app": fake_app, "headers": []})
        assert get_executors(executors) is executors
        assert get_executors(fake_app) is executors
        assert get_executors(fake_app.state) is executors
        assert get_executors(fake_request) is executors
        assert get_executors(None) is None
        assert get_executors(SimpleNamespace()) is None

        # ContextVar + kwargs propagation on every lane and on fallback.
        token = _CTX_VAR.set("propagated")
        try:

            def probe_thread(*, label: str) -> tuple[str, str, str]:
                return (label, _CTX_VAR.get(), threading.current_thread().name)

            lbl_i, ctx_i, name_i = await run_interactive(fake_request, probe_thread, label="fast")
            lbl_b, ctx_b, name_b = await run_background(fake_app, probe_thread, label="bg")
            lbl_s, ctx_s, name_s = await run_snapshot(executors, probe_thread, label="snap")
            lbl_m, ctx_m, name_m = await run_open_meta(executors, probe_thread, label="meta")
            lbl_fb, ctx_fb, _ = await run_interactive(None, probe_thread, label="fallback")
            assert (lbl_i, ctx_i) == ("fast", "propagated") and name_i.startswith("lop-io-fast")
            assert (lbl_b, ctx_b) == ("bg", "propagated") and name_b.startswith("lop-io-bg")
            assert (lbl_s, ctx_s) == ("snap", "propagated") and name_s.startswith("lop-io-snap")
            assert (lbl_m, ctx_m) == ("meta", "propagated") and name_m.startswith("lop-io-meta")
            assert (lbl_fb, ctx_fb) == ("fallback", "propagated")
        finally:
            _CTX_VAR.reset(token)

        # Saturate ALL background workers and verify interactive completes immediately.
        bg_workers = executors.background._max_workers
        assert bg_workers == 4
        assert executors.snapshot._max_workers == 3
        assert executors.meta._max_workers == 3
        all_blocked = threading.Barrier(bg_workers + 1)
        release = threading.Event()

        def block_bg() -> str:
            all_blocked.wait(timeout=5.0)
            assert release.wait(timeout=10.0)
            return threading.current_thread().name

        bg_tasks = [
            asyncio.create_task(run_background(executors, block_bg)) for _ in range(bg_workers)
        ]
        try:
            await asyncio.to_thread(all_blocked.wait, 5.0)
            # Every background slot is now provably occupied. Interactive work
            # must complete without waiting for `release`.
            fast_thread = await asyncio.wait_for(
                run_interactive(fake_app, lambda: threading.current_thread().name),
                timeout=2.0,
            )
            assert fast_thread.startswith("lop-io-fast")
            assert not any(t.done() for t in bg_tasks)
        finally:
            release.set()
            bg_names = await asyncio.wait_for(asyncio.gather(*bg_tasks), timeout=5.0)
            assert all(name.startswith("lop-io-bg") for name in bg_names)
    finally:
        executors.shutdown(wait=True, cancel_futures=True)
        assert executors.closed is True
        # Idempotent second shutdown must not raise.
        executors.shutdown(wait=True, cancel_futures=True)


def test_open_meta_lane_never_queues_behind_a_saturated_snapshot_pool() -> None:
    """F4 regression: a busy ``lop-io-snap`` must not delay open-metadata reads.

    Saturate every snapshot worker the way a burst of history parses does, then
    require the small cold-open metadata lane to answer promptly -- the queue
    wait that produced ``locate_ms`` 16,267.8 ms live at host load ~600.
    """

    async def scenario() -> None:
        executors = ServerExecutors(snapshot_workers=2, meta_workers=2)
        snap_workers = executors.snapshot._max_workers
        all_busy = threading.Barrier(snap_workers + 1)
        release = threading.Event()

        def block_snapshot() -> str:
            all_busy.wait(timeout=5.0)
            assert release.wait(timeout=10.0)
            return threading.current_thread().name

        blockers = [
            asyncio.create_task(run_snapshot(executors, block_snapshot))
            for _ in range(snap_workers)
        ]
        try:
            await asyncio.to_thread(all_busy.wait, 5.0)
            # Every snapshot slot is occupied. The metadata lane must stay free.
            meta_thread = await asyncio.wait_for(
                run_open_meta(executors, lambda: threading.current_thread().name),
                timeout=2.0,
            )
            assert meta_thread.startswith("lop-io-meta")
            assert not any(task.done() for task in blockers)
            # And the fallback path (no executors) still works.
            assert await run_open_meta(None, lambda: "fallback") == "fallback"
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(*blockers), timeout=5.0)
            executors.shutdown(wait=True, cancel_futures=True)

    asyncio.run(scenario())


def test_lifespan_owns_executors_and_reaps_all_pool_threads_on_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / ".local-operator"))
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    with restored_app_state(app_module.app):
        with TestClient(app_module.app, headers={"Host": "127.0.0.1:1111"}) as client:
            executors = app_module.app.state.executors
            assert isinstance(executors, ServerExecutors)
            portal = client.portal
            assert portal is not None
            # Exercise all lanes so threads actually spawn before teardown.
            assert portal.call(
                run_health, executors, lambda: threading.current_thread().name
            ).startswith("lop-io-health")
            assert portal.call(
                run_interactive, app_module.app, lambda: threading.current_thread().name
            ).startswith("lop-io-fast")
            assert portal.call(
                run_background, app_module.app, lambda: threading.current_thread().name
            ).startswith("lop-io-bg")
            assert portal.call(
                run_snapshot, app_module.app, lambda: threading.current_thread().name
            ).startswith("lop-io-snap")
            assert portal.call(
                run_open_meta, app_module.app, lambda: threading.current_thread().name
            ).startswith("lop-io-meta")
            # Saturate background pool and confirm a live foreground route answers immediately.
            bg_workers = executors.background._max_workers
            all_blocked = threading.Barrier(bg_workers + 1)
            release = threading.Event()
            bg_futs = [
                executors.background.submit(lambda: (all_blocked.wait(5.0), release.wait(10.0)))
                for _ in range(bg_workers)
            ]
            try:
                all_blocked.wait(timeout=5.0)
                resp = client.get("/v1/capabilities")
                assert resp.status_code == 200
            finally:
                release.set()
                for fut in bg_futs:
                    fut.result(timeout=5.0)

        assert executors.closed is True
        assert _executor_threads() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("desktop", [False, True])
async def test_boot_warmup_coordinator_respects_paint_holds_and_serializes_waves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, desktop: bool
) -> None:
    """Wave 1 and Wave 2 wait for active paint holds and serialize on executors.background."""
    from local_operator import bytecode
    from local_operator.compaction import tokens
    from local_operator.library import indexer as library_indexer_mod
    from local_operator.notifications import items as inbox_items
    from local_operator.session import index_prewarm

    events: list[tuple[str, str]] = []
    wave1_project_entered = threading.Event()
    wave1_project_release = threading.Event()
    wave1_done = asyncio.Event()
    wave2_bytecode_entered = threading.Event()
    wave2_done = asyncio.Event()
    fake_indexer = SimpleNamespace(name="fake-indexer")

    def fake_warm_projects(root: Path) -> None:
        events.append(("wave1:projects:start", threading.current_thread().name))
        wave1_project_entered.set()
        assert wave1_project_release.wait(timeout=5.0)
        events.append(("wave1:projects:end", threading.current_thread().name))

    def fake_warm_tokenizer() -> None:
        events.append(("wave1:tokenizer", threading.current_thread().name))
        loop.call_soon_threadsafe(wave1_done.set)

    def fake_warm_bytecode() -> None:
        events.append(("wave2:bytecode", threading.current_thread().name))
        wave2_bytecode_entered.set()

    def fake_start_prewarm(root: Path, *, executors: Any = None) -> None:
        assert executors is executors_instance
        events.append(("wave2:index_prewarm", threading.current_thread().name))

    def fake_is_running(root: Path) -> bool:
        return False

    def fake_ensure_started(root: Path) -> Any:
        events.append(("wave2:library_indexer", threading.current_thread().name))
        loop.call_soon_threadsafe(wave2_done.set)
        return fake_indexer

    loop = asyncio.get_running_loop()

    def warm_imports(self: Any, stop: threading.Event) -> None:
        assert stop is cancelled
        events.append(("wave2:import_picker", threading.current_thread().name))

    def fake_warm_tunnel_setup() -> None:
        events.append(("wave2:tunnel_setup", threading.current_thread().name))

    from local_operator.harness_import.service import HarnessImportService
    from local_operator.server.routes import desktop_tunnel_setup

    monkeypatch.setattr(app_module, "desktop_posture", lambda: SimpleNamespace(enabled=desktop))
    monkeypatch.setattr(HarnessImportService, "warm_browse", warm_imports)
    monkeypatch.setattr(desktop_tunnel_setup, "warm_import", fake_warm_tunnel_setup)
    monkeypatch.setattr(inbox_items, "warm_shared_project_registry", fake_warm_projects)
    monkeypatch.setattr(tokens, "_ENCODING", None)
    monkeypatch.setattr(tokens, "_ENCODING_FAILED", False)
    monkeypatch.setattr(tokens, "warm_tokenizer", fake_warm_tokenizer)
    monkeypatch.setattr(bytecode, "warm_bytecode_cache_in_background", fake_warm_bytecode)
    monkeypatch.setattr(index_prewarm, "start_index_prewarm", fake_start_prewarm)
    monkeypatch.setattr(library_indexer_mod, "is_running", fake_is_running)
    monkeypatch.setattr(library_indexer_mod, "ensure_started", fake_ensure_started)

    probe_app = FastAPI()
    executors = ServerExecutors()
    executors_instance = executors
    cancelled = threading.Event()
    owned: list[Any] = [None]
    release_hold_1 = transcript_index.hold_paint(tmp_path, "sess-paint-1")
    release_hold_2 = None
    task: asyncio.Task[None] | None = None
    try:
        task = asyncio.create_task(
            app_module._boot_warmup_coordinator(
                probe_app,
                tmp_path,
                executors,
                stagger_all=True,
                cancelled=cancelled,
                owned_library_indexer=owned,
                wave1_delay_s=0.0,
                wave2_delay_s=0.0,
                paint_wait_cap_s=5.0,
            )
        )
        # While first paint hold is active, Wave 1 must NOT start.
        await asyncio.sleep(0.05)
        assert events == [], f"Wave 1 started while paint hold was active: {events}"

        # Release paint hold 1 -> Wave 1 projects starts on lop-io-bg, tokenizer waits for it.
        release_hold_1()
        assert await asyncio.to_thread(wave1_project_entered.wait, 5.0)
        assert [name for name, _ in events] == ["wave1:projects:start"]

        # Take a second paint hold BEFORE letting Wave 1 finish so Wave 2 pauses on it.
        release_hold_2 = transcript_index.hold_paint(tmp_path, "sess-paint-2")
        wave1_project_release.set()
        await asyncio.wait_for(wave1_done.wait(), timeout=5.0)

        # Wave 1 finished in strict serialized order on lop-io-bg; Wave 2 must be held.
        await asyncio.sleep(0.05)
        assert [name for name, _ in events] == [
            "wave1:projects:start",
            "wave1:projects:end",
            "wave1:tokenizer",
        ]
        assert not wave2_bytecode_entered.is_set()

        # Release paint hold 2 -> Wave 2 runs to completion and records ownership.
        release_hold_2()
        release_hold_2 = None
        await asyncio.wait_for(wave2_done.wait(), timeout=5.0)
        await asyncio.wait_for(task, timeout=5.0)

        names = [name for name, _ in events]
        assert names == [
            "wave1:projects:start",
            "wave1:projects:end",
            "wave1:tokenizer",
            "wave2:bytecode",
            "wave2:index_prewarm",
            "wave2:library_indexer",
        ] + (["wave2:import_picker", "wave2:tunnel_setup"] if desktop else [])
        for label, thread_name in events:
            if label != "wave2:index_prewarm":
                assert thread_name.startswith("lop-io-bg"), (label, thread_name)
        assert owned[0] is fake_indexer
        assert probe_app.state.library_indexer is fake_indexer
    finally:
        release_hold_1()
        if release_hold_2 is not None:
            release_hold_2()
        cancelled.set()
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_the_armed_daemon_standby_warm_waits_for_the_first_paint_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The daemon's standby is forked after the first paint, never at dispatch.

    Measured 0.136.11 serve move: the standby spawned 4.72 s in, its ~1.1 s
    interpreter import alongside the app import, the lifespan and the first
    click's open. ``lop serve`` only arms the warm now; the coordinator starts
    it behind the same paint gate every other speculative boot warm waits for.
    """
    from local_operator import bytecode
    from local_operator.compaction import tokens
    from local_operator.session.runtime import standby

    monkeypatch.setattr(standby, "_ARMED_DAEMON", [False])
    warmed: list[dict[str, Any]] = []
    monkeypatch.setattr(standby, "enable_warming", lambda **kw: warmed.append(kw))
    monkeypatch.setattr(tokens, "warm_tokenizer", lambda: None)
    monkeypatch.setattr(bytecode, "warm_bytecode_cache_in_background", lambda: None)
    standby.arm_daemon_warming()

    probe_app = FastAPI()
    executors = ServerExecutors()
    cancelled = threading.Event()
    release = transcript_index.hold_paint(tmp_path, "sess-first-paint")
    task = asyncio.create_task(
        app_module._boot_warmup_coordinator(
            probe_app,
            tmp_path,
            executors,
            stagger_all=False,
            cancelled=cancelled,
            owned_library_indexer=[None],
            wave1_delay_s=0.0,
            wave2_delay_s=0.0,
        )
    )
    try:
        await asyncio.sleep(0.05)
        assert warmed == [], "the standby warm started while the first paint hold was live"
        release()
        await asyncio.wait_for(task, timeout=5.0)
        assert warmed == [{"daemon": True}]
    finally:
        release()
        cancelled.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_a_coordinator_failure_before_the_gate_still_releases_the_armed_warm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exception before the first-paint gate must not lose the daemon's spare.

    The coordinator swallows its own failure as best-effort; without the
    release in that handler an armed ``lop serve`` would run with no standby
    for its whole lifetime.
    """
    from local_operator.session.runtime import standby

    monkeypatch.setattr(standby, "_ARMED_DAEMON", [False])
    warmed: list[dict[str, Any]] = []
    monkeypatch.setattr(standby, "enable_warming", lambda **kw: warmed.append(kw))
    standby.arm_daemon_warming()

    async def exploding_paint_wait(max_wait_s: float) -> None:
        raise RuntimeError("paint gate exploded")

    monkeypatch.setattr(app_module, "_wait_for_paint_clear", exploding_paint_wait)
    executors = ServerExecutors()
    try:
        await app_module._boot_warmup_coordinator(
            FastAPI(),
            tmp_path,
            executors,
            stagger_all=False,
            cancelled=threading.Event(),
            owned_library_indexer=[None],
            wave1_delay_s=0.0,
            wave2_delay_s=0.0,
        )
    finally:
        executors.shutdown(wait=True, cancel_futures=True)
    assert warmed == [{"daemon": True}], "the failure path still releases the armed warm"


@pytest.mark.asyncio
async def test_announced_desktop_yields_warmup_to_authenticated_sidebar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.compaction import tokens
    from local_operator.notifications import items as inbox_items

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / ".local-operator"))
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    monkeypatch.setattr(desktop_mod, "_SPAWN_BEARER", None)
    monkeypatch.setattr(desktop_mod, "_CLAIMED", None)
    monkeypatch.setenv(desktop_mod.TOKEN_ENV, TOKEN)
    monkeypatch.setattr(app_module, "_BOOT_WAVE1_DELAY_S", 0.0)
    monkeypatch.setattr(app_module, "_BOOT_PAINT_WAIT_CAP_S", 30.0)
    warmed = threading.Event()
    monkeypatch.setattr(inbox_items, "warm_shared_project_registry", lambda root: warmed.set())
    monkeypatch.setattr(tokens, "warm_tokenizer", lambda: None)
    app = app_module.app
    with restored_app_state(app):
        serve_registry.announce_address(app, "127.0.0.1", 59991)
        async with (
            app_module.lifespan(app),
            AsyncClient(
                transport=ASGITransport(app=app), base_url="http://127.0.0.1:59991"
            ) as client,
        ):
            head = "/v1/desktop/sessions?sort=activity&limit=50&with_counts=true"
            layout = "/v1/desktop/sidebar-layout"
            assert (await client.get("/health")).status_code == 200
            assert (await client.get(layout)).status_code == 401
            assert (await client.get(head)).status_code == 401
            client.headers["Authorization"] = f"Bearer {TOKEN}"
            assert (await client.get(layout)).status_code == 200
            assert (await client.get(head + "&scope_kind=team&scope_name=team")).status_code == 200
            assert not warmed.is_set() and not app.state.boot_sidebar_ready.is_set()
            assert (await client.get(head)).status_code == 200
            assert await asyncio.to_thread(warmed.wait, 5)
        assert app.state.boot_sidebar_ready is None


@pytest.mark.asyncio
async def test_announced_lifespan_staggers_all_warmers_and_cancels_cleanly_on_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Announced daemon boots with zero t=0 warmers before yield and cleans up on exit."""
    from local_operator.library import indexer as library_indexer_mod
    from local_operator.notifications import items as inbox_items

    config_dir = tmp_path / ".local-operator"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    monkeypatch.setattr(app_module, "_BOOT_WAVE1_DELAY_S", 10.0)
    monkeypatch.setattr(app_module, "_BOOT_WAVE2_DELAY_S", 10.0)

    started: list[str] = []
    monkeypatch.setattr(
        inbox_items, "warm_shared_project_registry", lambda root: started.append("projects")
    )
    monkeypatch.setattr(
        library_indexer_mod,
        "ensure_started",
        lambda root: started.append("library") or SimpleNamespace(running=False),
    )

    with restored_app_state(app_module.app):
        serve_registry.announce_address(app_module.app, "127.0.0.1", 59991)
        async with app_module.lifespan(app_module.app):
            assert started == [], f"announced daemon ran warmers eagerly at t=0: {started}"
            assert isinstance(app_module.app.state.executors, ServerExecutors)
            assert app_module.app.state.boot_warmup_task is not None
            assert not app_module.app.state.boot_warmup_task.done()

        assert app_module.app.state.boot_warmup_task is None
        assert app_module.app.state.executors is None
        assert started == [], "cancelled boot warmup coordinator must not run after shutdown"
        assert _executor_threads() == []
