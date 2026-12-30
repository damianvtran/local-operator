"""Regression tests for Phase 4 WS2: ``lop-io-default`` isolation & ``buildwatch`` pool.

Verifies that when all 8 ``lop-io-default`` fallback workers are saturated on a
barrier, priority-isolated server paths complete immediately without queueing:

* ``buildwatch.OffLoopBuildRead(..., executor=executors.buildwatch)`` and
  ``server/retire.py::retirement_poll``;
* ``/health`` (isolated from both ``lop-io-default`` and ``executors.buildwatch``);
* ``DesktopSessions.checkpoints`` / ``transcript_index.checkpoints_view``;
* ``desktop_computer`` probe / create / lock / resident ensure paths;
* ``desktop_library`` (interactive metadata + ``background`` content/thumb/waveform)
  and ``desktop_notifications``;
* ``ServerExecutors.shutdown()`` cleanly tears down ``executors.buildwatch``;
* ``OffLoopBuildRead(..., executor=None)`` keeps using ``asyncio.to_thread``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator import buildwatch, gc_policy
from local_operator.config import ConfigManager
from local_operator.server import app as app_module
from local_operator.server import desktop as desktop_mod
from local_operator.server import retire as serve_retire
from local_operator.server.routes import (
    desktop_computer,
    desktop_library,
    desktop_notifications,
    desktop_sessions,
)
from local_operator.server.routes import health as health_route
from local_operator.server.utils.desktop_receipts import DesktopReceipts
from local_operator.server.utils.desktop_sessions import (
    DesktopSessions,
    write_desktop_marker,
)
from local_operator.server.utils.executors import (
    ServerExecutors,
    get_executors,
    run_background,
    run_interactive,
)
from local_operator.session import index_read_model, transcript_index
from local_operator.update import BuildStamp
from tests.unit.server.app_state import restored_app_state

SID = "a1b2c3d4e5f6"


@contextlib.contextmanager
def _saturated_default_executor(
    loop: asyncio.AbstractEventLoop,
    monkeypatch: pytest.MonkeyPatch,
    *,
    workers: int = 8,
) -> Iterator[concurrent.futures.ThreadPoolExecutor]:
    """Install an 8-worker ``lop-io-default`` pool and block ALL workers on a barrier."""
    entered = threading.Barrier(workers + 1)
    release = threading.Event()

    def _pin_worker() -> None:
        entered.wait(timeout=5.0)
        release.wait(timeout=15.0)

    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="lop-io-default"
    )
    monkeypatch.setattr(loop, "_default_executor", pool)
    futures = [pool.submit(_pin_worker) for _ in range(workers)]
    try:
        # Wait until every single fallback worker thread is actively occupied.
        entered.wait(timeout=5.0)
        yield pool
    finally:
        release.set()
        for fut in futures:
            fut.result(timeout=5.0)
        pool.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_buildwatch_isolated_from_default_and_health_pools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``OffLoopBuildRead`` on ``executors.buildwatch`` never queues on default or health."""
    loop = asyncio.get_running_loop()
    executors = ServerExecutors()
    try:
        assert executors.buildwatch._max_workers == 1
        assert executors.buildwatch is not executors.health

        # 1. Saturate all 8 ``lop-io-default`` workers AND the ``health`` worker:
        # buildwatch still runs immediately on ``lop-io-buildwatch``.
        health_entered = threading.Event()
        health_release = threading.Event()
        health_fut = executors.health.submit(
            lambda: (health_entered.set(), health_release.wait(10.0))
        )
        assert health_entered.wait(timeout=5.0)
        try:
            with _saturated_default_executor(loop, monkeypatch, workers=8):
                reader = buildwatch.OffLoopBuildRead(
                    "serve-test", timeout_s=2.0, executor=executors.buildwatch
                )
                thread_name = await asyncio.wait_for(
                    reader(lambda: threading.current_thread().name), timeout=2.0
                )
                assert isinstance(thread_name, str)
                assert thread_name.startswith("lop-io-buildwatch")
        finally:
            health_release.set()
            health_fut.result(timeout=5.0)

        # 2. Reverse isolation: a stalled ``buildwatch`` disk probe NEVER blocks ``/health``.
        probe_app = FastAPI()
        probe_app.state.executors = executors
        probe_app.include_router(health_route.router)

        monkeypatch.setattr(health_route, "_install_identity", None)
        monkeypatch.setattr(health_route, "_identity_read", None)
        monkeypatch.setattr(health_route, "_identity_read_failing", False)
        monkeypatch.setattr(
            health_route,
            "_read_install_identity_from_disk",
            lambda: ("9.9.9-iso", "pipx"),
        )

        bw_entered = threading.Event()
        bw_release = threading.Event()
        bw_fut = executors.buildwatch.submit(lambda: (bw_entered.set(), bw_release.wait(10.0)))
        assert bw_entered.wait(timeout=5.0)
        try:
            with _saturated_default_executor(loop, monkeypatch, workers=8):
                async with AsyncClient(
                    transport=ASGITransport(app=probe_app), base_url="http://127.0.0.1"
                ) as client:
                    resp = await asyncio.wait_for(client.get("/health"), timeout=2.0)
                assert resp.status_code == 200
                assert resp.json()["result"]["version"] == "9.9.9-iso"
        finally:
            bw_release.set()
            bw_fut.result(timeout=5.0)
    finally:
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_off_loop_build_read_with_none_executor_uses_to_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Callers with ``executor=None`` still execute via ``asyncio.to_thread``."""
    loop = asyncio.get_running_loop()
    custom_default = concurrent.futures.ThreadPoolExecutor(
        max_workers=2, thread_name_prefix="caller-default-pool"
    )
    monkeypatch.setattr(loop, "_default_executor", custom_default)
    try:
        reader = buildwatch.OffLoopBuildRead("runtime-caller", timeout_s=2.0)
        seen = await asyncio.wait_for(reader(lambda: threading.current_thread().name), timeout=2.0)
        assert isinstance(seen, str)
        assert seen.startswith("caller-default-pool")
    finally:
        loop._default_executor = None  # type: ignore[attr-defined]
        custom_default.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_server_executors_shutdown_closes_buildwatch_pool() -> None:
    """``ServerExecutors.shutdown()`` shuts down ``executors.buildwatch`` cleanly."""
    executors = ServerExecutors()
    reader = buildwatch.OffLoopBuildRead(
        "shutdown-test", timeout_s=2.0, executor=executors.buildwatch
    )
    name = await reader(lambda: threading.current_thread().name)
    assert isinstance(name, str) and name.startswith("lop-io-buildwatch")

    executors.shutdown(wait=True, cancel_futures=True)
    assert executors.closed is True
    with pytest.raises(RuntimeError):
        executors.buildwatch.submit(lambda: None)
    # A reader holding a shut-down executor degrades to READ_UNKNOWN instead of crashing.
    assert await reader(lambda: "late") is buildwatch.READ_UNKNOWN
    alive = [
        t for t in threading.enumerate() if t.name.startswith("lop-io-buildwatch") and t.is_alive()
    ]
    assert alive == []


@pytest.mark.asyncio
async def test_retirement_poll_uses_executors_buildwatch_under_default_saturation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``retire.retirement_poll`` uses ``executors.buildwatch``, never ``lop-io-default``."""
    loop = asyncio.get_running_loop()
    executors = ServerExecutors()
    probe_app = FastAPI()
    probe_app.state.executors = executors

    seen_threads: list[str] = []
    announced: list[tuple[str, str]] = []
    old_stamp = BuildStamp(version="0.135.16", source_ref="aaaaaaa")
    new_stamp = BuildStamp(version="0.135.17", source_ref="bbbbbbb")

    def fake_build_changed(_boot: Any) -> BuildStamp:
        seen_threads.append(threading.current_thread().name)
        return new_stamp

    def fake_announce(_app: Any, _publisher: Any, *, retiring_from: str, retiring_to: str) -> None:
        seen_threads.append(threading.current_thread().name)
        announced.append((retiring_from, retiring_to))

    monkeypatch.setattr(buildwatch, "BUILD_CHECK_S", 0.01)
    monkeypatch.setattr(buildwatch, "build_changed", fake_build_changed)
    monkeypatch.setattr(buildwatch, "handover_build", lambda _boot: new_stamp)
    monkeypatch.setattr(serve_retire, "announce", fake_announce)

    stop = asyncio.Event()
    publisher: Any = SimpleNamespace(record=SimpleNamespace(desktop=True), path="synthetic-record")
    try:
        with _saturated_default_executor(loop, monkeypatch, workers=8):
            task = asyncio.create_task(
                serve_retire.retirement_poll(probe_app, publisher, stop=stop, boot=old_stamp)
            )
            deadline = time.monotonic() + 3.0
            while not announced and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            stop.set()
            await asyncio.wait_for(task, timeout=2.0)

        assert announced == [(old_stamp.label(), new_stamp.label())]
        assert any(name.startswith("lop-io-buildwatch") for name in seen_threads), seen_threads
        assert not any(name.startswith("lop-io-default") for name in seen_threads), seen_threads
    finally:
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_checkpoints_and_checkpoints_view_bypass_saturated_default_executor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``DesktopSessions.checkpoints`` and ``checkpoints_view`` bypass ``lop-io-default``."""
    transcript_index._reset_for_tests()
    session_dir = tmp_path / "sessions" / SID
    session_dir.mkdir(parents=True)
    write_desktop_marker(session_dir, tmp_path)
    journal_rows = [
        {
            "id": "u1",
            "ts": 1.1,
            "type": "message",
            "payload": {
                "kind": "message",
                "role": "user",
                "content": [{"text": "hello checkpoints"}],
            },
        },
        {
            "id": "a1",
            "ts": 1.2,
            "type": "message",
            "payload": {"kind": "message", "role": "assistant", "content": [{"text": "done"}]},
        },
    ]
    (session_dir / "transcript.jsonl").write_text(
        "\n".join(json.dumps(r) for r in journal_rows) + "\n", encoding="utf-8"
    )
    # Pre-materialize index & companion read model so both warm & companion paths run.
    built = transcript_index.refresh_index(tmp_path, SID)
    assert built is not None
    assert index_read_model.publish(tmp_path, SID, built) is not None

    loop = asyncio.get_running_loop()
    executors = ServerExecutors()
    pool = DesktopSessions(tmp_path, executors=executors)
    try:
        with _saturated_default_executor(loop, monkeypatch, workers=8):
            # 1. Cold companion fast path (no resident index in memory yet).
            transcript_index._reset_for_tests()
            manifest_cold = await asyncio.wait_for(pool.checkpoints(SID), timeout=3.0)
            assert manifest_cold["session_id"] == SID
            assert manifest_cold["index"]["state"] == "ready"
            assert len(manifest_cold["checkpoints"]) >= 1

            # 2. Direct ``checkpoints_view`` cold refresh path (delete companion + index cache).
            transcript_index._reset_for_tests()
            for cache_file in (tmp_path / "cache").rglob("*"):
                if cache_file.is_file():
                    cache_file.unlink()
            manifest_refresh = await asyncio.wait_for(
                transcript_index.checkpoints_view(tmp_path, SID, wait_s=2.0, executors=executors),
                timeout=3.0,
            )
            assert manifest_refresh["session_id"] == SID
            assert manifest_refresh["index"]["state"] == "ready"
            assert len(manifest_refresh["checkpoints"]) >= 1

            # 3. Resident warm path.
            manifest_warm = await asyncio.wait_for(pool.checkpoints(SID), timeout=3.0)
            assert manifest_warm["index"]["state"] == "ready"
    finally:
        await pool.close()
        executors.shutdown(wait=True, cancel_futures=True)
        transcript_index._reset_for_tests()


@pytest.mark.asyncio
async def test_desktop_computer_library_and_notifications_bypass_saturated_default_executor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Computer, library, notifications & session routes bypass blocked ``lop-io-default``."""
    loop = asyncio.get_running_loop()
    executors = ServerExecutors()
    probe_app = FastAPI()
    probe_app.state.executors = executors
    probe_app.state.config_manager = ConfigManager(config_dir=tmp_path)
    probe_app.state.desktop_sessions = DesktopSessions(tmp_path, executors=executors)
    probe_app.state.desktop_receipts = DesktopReceipts(tmp_path, executors=executors)
    probe_app.dependency_overrides[desktop_mod.require_desktop] = lambda: None
    probe_app.include_router(desktop_computer.router)
    probe_app.include_router(desktop_library.router)
    probe_app.include_router(desktop_notifications.router)
    probe_app.include_router(desktop_sessions.router)

    # Record which thread pools library endpoints execute on.
    lib_threads: dict[str, str] = {}
    asset_file = tmp_path / "sample.png"
    asset_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    fake_content = SimpleNamespace(
        remote=False,
        data=b"\x89PNG\r\n\x1a\n",
        path=asset_file,
        size_bytes=8,
        digest="a" * 64,
        content_type="image/png",
        name="sample.png",
        etag="etag-1",
    )

    def fake_list_assets(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        lib_threads["list_assets"] = threading.current_thread().name
        return {
            "state": "ready",
            "revision": 1,
            "rows": [],
            "total": 0,
            "counts": {"category": {}, "origin_group": {}, "kind": {}},
            "tags": [],
            "next_cursor": None,
            "cursor_reset": False,
        }

    def fake_resolve_content(*_args: Any, **_kwargs: Any) -> Any:
        lib_threads["resolve_content"] = threading.current_thread().name
        return fake_content

    def fake_thumbnail(*_args: Any, **_kwargs: Any) -> Any:
        lib_threads["thumbnail"] = threading.current_thread().name
        return fake_content

    def fake_waveform(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        lib_threads["waveform"] = threading.current_thread().name
        return {"version": 1, "bars": 4, "peaks": [0.1, 0.2, 0.3, 0.4]}

    monkeypatch.setattr(desktop_library.service, "list_assets", fake_list_assets)
    monkeypatch.setattr(desktop_library.service, "resolve_content", fake_resolve_content)
    monkeypatch.setattr(desktop_library.service, "thumbnail", fake_thumbnail)
    monkeypatch.setattr(desktop_library.service, "waveform", fake_waveform)

    # Stub resident pin warm-up so the test exercises the real lock + _ensure_locked
    # path without spawning a real runtime subprocess.
    async def fake_pin_resident(
        _binding: str, _session_id: str, *, ttl_s: float = 120.0
    ) -> dict[str, Any]:
        return {
            "warm_state": "warming",
            "lease_ttl_s": ttl_s,
            "lease_expires_at": 1893456000.0,
            "lease_expires_at_ms": 1893456000000,
        }

    monkeypatch.setattr(probe_app.state.desktop_sessions, "pin_resident", fake_pin_resident)

    try:
        with _saturated_default_executor(loop, monkeypatch, workers=8):
            async with AsyncClient(
                transport=ASGITransport(app=probe_app), base_url="http://127.0.0.1"
            ) as client:
                # 1. Computer probe (create=false) + create + resident lock/ensure.
                probe = await asyncio.wait_for(
                    client.post(
                        "/v1/desktop/computer/session",
                        json={"binding": "default", "create": False},
                    ),
                    timeout=3.0,
                )
                assert probe.status_code == 200, probe.text
                assert probe.json()["result"]["session_id"] is None

                resident = await asyncio.wait_for(
                    client.post(
                        "/v1/desktop/computer/session/resident",
                        json={"binding": "default", "cwd": str(tmp_path)},
                    ),
                    timeout=3.0,
                )
                assert resident.status_code == 200, resident.text
                created_sid = resident.json()["result"]["session_id"]
                assert created_sid

                # 2. Library: list on ``lop-io-fast``, content/thumb/waveform on ``lop-io-bg``.
                aid = "la_0123456789abcdef"
                r_list = await asyncio.wait_for(
                    client.get("/v1/desktop/library/assets"), timeout=3.0
                )
                assert r_list.status_code == 200, r_list.text
                r_content = await asyncio.wait_for(
                    client.get(f"/v1/desktop/library/assets/{aid}/content"), timeout=3.0
                )
                assert r_content.status_code == 200
                r_thumb = await asyncio.wait_for(
                    client.get(f"/v1/desktop/library/assets/{aid}/thumbnail"), timeout=3.0
                )
                assert r_thumb.status_code == 200
                r_wave = await asyncio.wait_for(
                    client.get(f"/v1/desktop/library/assets/{aid}/waveform"), timeout=3.0
                )
                assert r_wave.status_code == 200

                assert lib_threads["list_assets"].startswith("lop-io-fast")
                assert lib_threads["resolve_content"].startswith("lop-io-bg")
                assert lib_threads["thumbnail"].startswith("lop-io-bg")
                assert lib_threads["waveform"].startswith("lop-io-bg")

                # 3. Notifications count route on ``lop-io-fast``.
                r_notif = await asyncio.wait_for(
                    client.get("/v1/desktop/notifications/count"), timeout=3.0
                )
                assert r_notif.status_code == 200, r_notif.text
                assert "unread_count" in r_notif.json()["result"]

                # 4. Desktop session asks + checkpoints route while default pool is blocked.
                r_asks = await asyncio.wait_for(client.get("/v1/desktop/asks"), timeout=3.0)
                assert r_asks.status_code == 200, r_asks.text
                r_ck = await asyncio.wait_for(
                    client.get(f"/v1/desktop/sessions/{created_sid}/checkpoints"), timeout=3.0
                )
                assert r_ck.status_code == 200, r_ck.text

                # 5. Desktop session cold-queue POST /messages never hits ``lop-io-default``.
                session_dir = tmp_path / "sessions" / SID
                session_dir.mkdir(parents=True, exist_ok=True)
                write_desktop_marker(session_dir, tmp_path)
                # Prevent background warm task from spawning a real runtime subprocess.
                monkeypatch.setattr(desktop_sessions, "_start_held_warm", lambda *_a, **_kw: None)
                r_send = await asyncio.wait_for(
                    client.post(
                        f"/v1/desktop/sessions/{SID}/messages",
                        json={
                            "text": "hello under saturation",
                            "request_id": "01234567-89ab-4cde-8f01-23456789abcd",
                        },
                    ),
                    timeout=3.0,
                )
                assert r_send.status_code == 200, r_send.text
                assert r_send.json()["result"]["status"] == "queued"
    finally:
        await probe_app.state.desktop_sessions.close()
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_lifespan_raises_default_fallback_to_8_and_cleans_up_buildwatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lifespan sets ``lop-io-default`` to 8 workers, creates ``buildwatch``, and reaps all."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / ".local-operator"))
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    # Never freeze or retune the pytest worker's GC heap during a lifespan test.
    monkeypatch.setattr(gc_policy, "freeze_startup_heap", lambda *, force=False: False)

    loop = asyncio.get_running_loop()
    prior_pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=2, thread_name_prefix="prior-phase4-pool"
    )
    loop.set_default_executor(prior_pool)
    try:
        with restored_app_state(app_module.app):
            async with app_module.lifespan(app_module.app):
                installed = getattr(loop, "_default_executor", None)
                assert isinstance(installed, concurrent.futures.ThreadPoolExecutor)
                assert installed is app_module.app.state.default_executor
                assert installed._max_workers == 8
                executors = app_module.app.state.executors
                assert isinstance(executors, ServerExecutors)
                assert executors.buildwatch._max_workers == 1
                bw_name = await buildwatch.OffLoopBuildRead(
                    "lifespan-probe", executor=executors.buildwatch
                )(lambda: threading.current_thread().name)
                assert isinstance(bw_name, str) and bw_name.startswith("lop-io-buildwatch")

            assert getattr(loop, "_default_executor", None) is prior_pool
            assert app_module.app.state.default_executor is None
            stray = [
                t
                for t in threading.enumerate()
                if t.name.startswith(("lop-io-default", "lop-io-buildwatch")) and t.is_alive()
            ]
            assert stray == []
    finally:
        loop._default_executor = None  # type: ignore[attr-defined]
        prior_pool.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_get_executors_supports_private_attr_and_lightweight_doubles() -> None:
    """``get_executors`` reads ``._executors`` on bridges and returns ``None`` for bare doubles."""
    executors = ServerExecutors()
    try:
        bridge_with_pool = SimpleNamespace(_executors=executors)
        bare_bridge_double = SimpleNamespace()
        assert get_executors(bridge_with_pool) is executors
        assert get_executors(bare_bridge_double) is None

        fast_name = await run_interactive(bridge_with_pool, lambda: threading.current_thread().name)
        assert fast_name.startswith("lop-io-fast")
        # Lightweight test double without ``_executors`` degrades to ``to_thread`` cleanly.
        assert await run_background(bare_bridge_double, lambda: "ok") == "ok"
    finally:
        executors.shutdown(wait=True, cancel_futures=True)
