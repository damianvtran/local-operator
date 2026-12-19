#!/usr/bin/env python3
"""Memory-efficient Core Computer benchmark suite (isolated scratch HOME/config).

Measures Core computer-use hot paths with ``time.perf_counter_ns()``:
1. Hotkey ensure probe (``POST /v1/desktop/computer/session``, ``create=false``, warm)
2. Warm voice admission (``_admit`` -> SSE ``admission`` ack)
3. Active-worker mid-turn voice steer (generation fence + stream preemption + SSE)
4. Parent-streaming mid-turn voice steer (``interrupt_stream_for_steer``)
5. Sticky failover + 5 consecutive ``worker_start`` + cooldown recovery (0 dead-primary retries)
6. System 1 dead-Leg-1 sticky bench + single-hop image prep overhead
7. Every hardware action's Core RPC + frame pipeline overhead over real loopback HTTP/1.1:
   click, double_click, drag (straight/box/waypoints), scroll, key (single/chord/down/up),
   type, paste_text, ax_action, batch, observe (ax/ax_diff/window_screenshot/display/crop/
   JPEG/stream_frames), and wait_until (visual_change).
8. Dual-process resident ComputerSession hot paths:
   8a. resident_pin_zero_spinup_prompt (resident pin attach/renew vs cold)
   8b. dual_process_reflex_hud_ack (<250 ms Lane 1 HUD emission + System-2 parallel launch)
   8c. dual_process_steer_preempt_both_lanes (<300 ms simultaneous Lane 1 + Lane 2 + worker steer)

Saves JSON + Markdown summary table with ``n, p50_ms, p95_ms, max_ms, rss_delta_mb, fd_delta``.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import resource
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _rss_mb() -> float:
    # macOS ru_maxrss is bytes; Linux is KiB.
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def _open_fd_count() -> int:
    for fd_dir in ("/dev/fd", "/proc/self/fd"):
        if os.path.isdir(fd_dir):
            try:
                return len(os.listdir(fd_dir))
            except OSError:
                pass
    return 0


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def _summarize(
    name: str, samples_ms: list[float], rss0: float, fd0: int, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    ordered = sorted(samples_ms)
    row: dict[str, Any] = {
        "benchmark": name,
        "n": len(ordered),
        "p50_ms": round(_percentile(ordered, 50), 3),
        "p95_ms": round(_percentile(ordered, 95), 3),
        "max_ms": round(ordered[-1] if ordered else 0.0, 3),
        "rss_delta_mb": round(max(0.0, _rss_mb() - rss0), 2),
        "fd_delta": _open_fd_count() - fd0,
    }
    if extra:
        row.update(extra)
    return row


def _make_jpeg_b64(width: int = 800, height: int = 600) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(32, 96, 160)).save(buf, format="JPEG", quality=78)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _SyntheticCompanion:
    """Real loopback HTTP/1.1 synthetic companion implementing proto: 1 + HFR extensions."""

    def __init__(self, root: Path) -> None:
        from local_operator.computer_use import state as state_store

        self.root = root
        self.instance_id = "bench-companion-1"
        self.session_key = "b" * 64
        self.jpeg_b64 = _make_jpeg_b64(800, 600)
        self.frame_seq = 1
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._state_store = state_store

    def start(self) -> int:
        companion = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(
                        200,
                        {
                            "proto": 1,
                            "ok": True,
                            "host": "computer",
                            "instance_id": companion.instance_id,
                            "ready": True,
                        },
                    )
                    return
                self._send_json(404, {"ok": False})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
                req_id = req.get("request_id", "req")
                params = req.get("params") or {}
                result: dict[str, Any] = {}

                if self.path == "/observe":
                    mode = params.get("mode", "ax")
                    target = params.get("target") or {"app_id": "com.apple.TextEdit"}
                    geo = {
                        "native": {"width": 1600, "height": 1200},
                        "model_visible": {"width": 800, "height": 600},
                    }
                    if mode == "ax":
                        result = {
                            "observation_id": "obs_bench",
                            "target": target,
                            "mode": "ax",
                            "tree": {
                                "kind": "full",
                                "nodes": [
                                    {
                                        "ref": "e1",
                                        "role": "AXButton",
                                        "name": "OK",
                                        "actions": ["press"],
                                    }
                                ],
                            },
                        }
                    elif mode == "ax_diff":
                        result = {
                            "observation_id": "obs_bench_diff",
                            "target": target,
                            "mode": "ax_diff",
                            "tree": {
                                "kind": "diff",
                                "base_observation_id": params.get("base_observation_id")
                                or "obs_bench",
                                "nodes": [{"ref": "e1", "role": "AXButton", "name": "OK"}],
                                "removed": [],
                            },
                        }
                    elif mode == "stream_frames":
                        count = int(params.get("count") or 4)
                        frames = []
                        for _ in range(count):
                            companion.frame_seq += 1
                            frames.append(
                                {
                                    "frame_id": f"fr_{companion.frame_seq}",
                                    "mime_type": "image/jpeg",
                                    "data_b64": companion.jpeg_b64,
                                    "geometry": geo,
                                    "seq": companion.frame_seq,
                                    "pts_ns": time.monotonic_ns(),
                                }
                            )
                        result = {
                            "observation_id": "obs_stream",
                            "target": target,
                            "mode": "stream_frames",
                            "frames": frames,
                            "stream_telemetry": {
                                "target_fps": 15,
                                "actual_fps": 15.0,
                                "dropped_frames": 0,
                                "ring_capacity": 24,
                            },
                        }
                    else:
                        result = {
                            "observation_id": "obs_bench",
                            "target": target,
                            "mode": mode,
                            "frame": {
                                "frame_id": "fr_bench",
                                "mime_type": "image/jpeg",
                                "data_b64": companion.jpeg_b64,
                                "geometry": geo,
                            },
                        }
                elif self.path == "/act":
                    action = params.get("action") or {}
                    kind = action.get("kind", "click")
                    result = {
                        "action_kind": kind,
                        "observation_id": action.get("observation_id", "obs_bench"),
                        "ok": True,
                        "elapsed_ms": 0.2,
                        "settled": True,
                    }
                    if kind == "drag":
                        wps = action.get("waypoints") or []
                        result["drag_path_receipt"] = {
                            "start": {"x": action["start_x"], "y": action["start_y"]},
                            "end": {"x": action["end_x"], "y": action["end_y"]},
                            "waypoint_count": len(wps),
                            "steps_executed": max(2, len(wps) + 2),
                            "released": True,
                        }
                elif self.path == "/batch":
                    actions = params.get("actions") or []
                    result = {
                        "receipts": [
                            {
                                "action_kind": a.get("kind", "click"),
                                "observation_id": a.get("observation_id", "obs_bench"),
                                "ok": True,
                                "elapsed_ms": 0.1,
                            }
                            for a in actions
                        ],
                        "completed": len(actions),
                        "remaining": 0,
                    }
                elif self.path == "/lease":
                    op = params.get("operation", "acquire")
                    result = {"lease_id": "lease_bench", "operation": op, "ok": True}
                else:
                    result = {"ok": True}

                self._send_json(
                    200,
                    {
                        "proto": 1,
                        "instance_id": companion.instance_id,
                        "request_id": req_id,
                        "ok": True,
                        "result": result,
                    },
                )

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        rec = self._state_store.ComputerHostState(
            instance_id=self.instance_id,
            pid=os.getpid(),
            port=port,
            session_key=self.session_key,
            platform="darwin",
            arch="arm64",
            capabilities=sorted(self._state_store.KNOWN_CAPABILITIES),
        )
        self._state_store.publish(rec, self.root)
        return port

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._state_store.remove(self.root)


async def _bench_hotkey_ensure(root: Path, warmup: int, n: int) -> dict[str, Any]:
    from fastapi import FastAPI

    from local_operator.computer_use import session_registry
    from local_operator.server.desktop import require_desktop
    from local_operator.server.routes import desktop_computer
    from local_operator.server.utils.desktop_sessions import (
        DesktopSessions,
        write_desktop_marker,
    )

    app = FastAPI()
    app.dependency_overrides[require_desktop] = lambda: None
    app.include_router(desktop_computer.router)

    class _CfgMgr:
        config_dir = root

    app.state.config_manager = _CfgMgr()
    sess_id = "deadbeef1234"
    sess_dir = root / "sessions" / sess_id
    sess_dir.mkdir(parents=True, exist_ok=True)
    (sess_dir / "meta.json").write_text(
        json.dumps({"id": sess_id, "name": "Computer", "cwd": str(root)}), encoding="utf-8"
    )
    write_desktop_marker(sess_dir, root, shape="computer")
    desktop_computer._ensure_computer_shape(root, sess_id, repair=True)
    from dataclasses import replace as _dc_replace

    rec = _dc_replace(
        session_registry.new_record("default", str(root), None),
        session_id=sess_id,
    )
    session_registry.write_record(root, rec)
    pool = DesktopSessions(root)
    app.state.desktop_sessions = pool

    rss0, fd0 = _rss_mb(), _open_fd_count()
    samples: list[float] = []
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for i in range(warmup + n):
                t0 = time.perf_counter_ns()
                r = await client.post(
                    "/v1/desktop/computer/session",
                    json={"binding": "default", "create": False},
                )
                dt_ms = (time.perf_counter_ns() - t0) / 1e6
                assert r.status_code == 200 and r.json()["result"]["session_id"] == sess_id
                if i >= warmup:
                    samples.append(dt_ms)
    finally:
        await pool.close()
    return _summarize("1. hotkey_ensure_probe_warm", samples, rss0, fd0)


async def _bench_voice_admission_and_steering(
    root: Path, warmup: int, n: int
) -> list[dict[str, Any]]:
    from local_operator.computer_use.trajectory import TrajectoryStore
    from local_operator.computer_use.worker import (
        ComputerUseWorkerController,
        ComputerUseWorkerRecord,
        register_live_controller,
        unregister_live_controller,
    )
    from local_operator.harness.loop import AgentLoop, LoopContext
    from local_operator.harness.types import (
        AbortSignal,
        AgentMessage,
        ChatRequest,
        LoopConfig,
        Message,
        ModelSpec,
        StreamEndEvent,
        StreamTextDelta,
    )
    from local_operator.server.utils.desktop_sessions import (
        DesktopSessionBridge,
        DesktopSessions,
    )
    from local_operator.voice import slot as voice_slot

    results: list[dict[str, Any]] = []
    sess_id = "beefcafe1234"
    (root / "sessions" / sess_id).mkdir(parents=True, exist_ok=True)
    voice_slot.enable(root, sess_id)

    pool = DesktopSessions(root)
    bridge = DesktopSessionBridge(root, sess_id, cwd=str(root))
    pool.bridges[sess_id] = bridge
    sub = bridge.subscribe()

    # 2. Warm voice admission ack latency (slot check + announce_admission SSE)
    rss0, fd0 = _rss_mb(), _open_fd_count()
    samples: list[float] = []
    for i in range(warmup + n):
        t0 = time.perf_counter_ns()
        slot = voice_slot.read_slot(root)
        assert slot is not None and slot.session_id == sess_id
        ok = await pool.announce_admission(sess_id, request_id=f"vreq-{i}", mode="steer")
        assert ok is True
        queued = sub.queue.get_nowait()
        assert queued is not None
        frame, _ = queued
        assert frame["payload"]["request_id"] == f"vreq-{i}"
        dt_ms = (time.perf_counter_ns() - t0) / 1e6
        if i >= warmup:
            samples.append(dt_ms)
    results.append(_summarize("2. warm_voice_admission_ack", samples, rss0, fd0))

    # 3. Active-worker mid-turn voice steer (generation fence + SSE)
    ctrl = ComputerUseWorkerController(config_dir=root, session_id=sess_id)
    traj = TrajectoryStore(root / "sessions" / sess_id, "w-bench", sess_id)
    wrec = ComputerUseWorkerRecord(
        worker_id="w-bench",
        session_id=sess_id,
        goal="bench",
        trajectory=traj,
        state="running",
        generation=1,
    )
    ctrl._workers["w-bench"] = wrec
    register_live_controller(ctrl)
    rss0, fd0 = _rss_mb(), _open_fd_count()
    samples = []
    try:
        for i in range(warmup + n):
            t0 = time.perf_counter_ns()
            await ctrl.steer("w-bench", command="instruct", instruction=f"pivot {i}")
            await pool.announce_computer_worker_steered(
                sess_id, worker_id="w-bench", generation=wrec.generation, request_id=f"ws-{i}"
            )
            queued = sub.queue.get_nowait()
            assert queued is not None
            frame, _ = queued
            assert frame["type"] == "computer_worker_steered"
            dt_ms = (time.perf_counter_ns() - t0) / 1e6
            if i >= warmup:
                samples.append(dt_ms)
    finally:
        unregister_live_controller(ctrl)
        await pool.close()
    results.append(_summarize("3. active_worker_mid_turn_voice_steer", samples, rss0, fd0))
    results.extend(await _bench_asgi_messages_routes(root, warmup, n))

    # 4. Parent-streaming mid-turn voice steer (stream preemption -> steer dispatch)
    rss0, fd0 = _rss_mb(), _open_fd_count()
    samples = []
    for i in range(warmup + 20):
        preempt_holder: list[AbortSignal | None] = []
        steered: list[AgentMessage] = []
        started = asyncio.Event()
        calls = 0

        async def _stream(_req: ChatRequest, _sig: AbortSignal | None):
            nonlocal calls
            calls += 1
            if calls == 1:
                yield StreamTextDelta(delta="old ")
                started.set()
                await asyncio.sleep(10.0)
                yield StreamEndEvent(stop_reason="stop")
            else:
                yield StreamTextDelta(delta="new")
                yield StreamEndEvent(stop_reason="stop")

        async def _drain() -> list[AgentMessage]:
            out = list(steered)
            steered.clear()
            return out

        cfg = LoopConfig(
            model=ModelSpec(provider="openai", model_id="gpt-5.4"),
            convert_to_llm=lambda ms: [m for m in ms if isinstance(m, Message)],
            stream_fn=_stream,
            get_steering_messages=_drain,
            register_stream_preempt=lambda s: preempt_holder.append(s),
        )
        loop = AgentLoop()
        task = asyncio.create_task(
            loop.run_to_end([Message.user("start")], LoopContext(messages=[]), cfg)
        )
        await started.wait()
        steered.append(Message.user(f"steer {i}"))
        t0 = time.perf_counter_ns()
        sig = preempt_holder[-1]
        assert sig is not None
        sig.abort("voice_steer_superseded")
        await task
        dt_ms = (time.perf_counter_ns() - t0) / 1e6
        if i >= warmup:
            samples.append(dt_ms)
    results.append(_summarize("4. parent_streaming_mid_turn_steer_preempt", samples, rss0, fd0))
    return results


async def _bench_asgi_messages_routes(root: Path, warmup: int, n: int) -> list[dict[str, Any]]:
    """Measure real FastAPI/ASGI ``POST /v1/desktop/sessions/{id}/messages`` latency.

    Exercises real Pydantic validation, ``is_session_sealed``, SSE
    ``announce_admission``, ``DesktopSessions.session(join_warm=True)``,
    ``DesktopReceipts.run_prompt`` SQLite claim, synchronous in-process
    ``ComputerUseWorkerController.steer`` (for ``mode='steer'``), SSE
    ``computer_worker_steered``, and HTTP 200 JSON serialization.
    """
    from fastapi import FastAPI

    from local_operator.computer_use.trajectory import TrajectoryStore
    from local_operator.computer_use.worker import (
        ComputerUseWorkerController,
        ComputerUseWorkerRecord,
        register_live_controller,
        unregister_live_controller,
    )
    from local_operator.server.desktop import require_desktop
    from local_operator.server.routes import desktop_sessions as ds_routes
    from local_operator.server.utils.desktop_receipts import DesktopReceipts
    from local_operator.server.utils.desktop_sessions import (
        ADMISSION_ACCEPTED_FRAME,
        DesktopSessionBridge,
        DesktopSessions,
        write_desktop_marker,
    )

    sess_id = "c0ffee123456"
    sess_dir = root / "sessions" / sess_id
    sess_dir.mkdir(parents=True, exist_ok=True)
    (sess_dir / "meta.json").write_text(
        json.dumps({"id": sess_id, "name": "Computer", "cwd": str(root)}), encoding="utf-8"
    )
    write_desktop_marker(sess_dir, root, shape="computer")

    class _FastWarmRemote:
        is_cold = False

        def __init__(self) -> None:
            self.admitted: list[tuple[str, bool]] = []

        async def attach_existing(self, **_kwargs: Any) -> bool:
            return True

        async def admit_prompt(self, text: str, **kwargs: Any) -> tuple[str, bool]:
            self.admitted.append((text, bool(kwargs.get("steer", False))))
            return ("admitted", False)

        async def dispose(self) -> None:
            return None

    class _CfgMgr:
        config_dir = root

    app = FastAPI()
    app.dependency_overrides[require_desktop] = lambda: None
    app.include_router(ds_routes.router)
    app.state.config_manager = _CfgMgr()

    pool = DesktopSessions(root)
    receipts = DesktopReceipts(root / "desktop-receipts.db")
    receipts.initialize()
    app.state.desktop_sessions = pool
    app.state.desktop_receipts = receipts

    bridge = DesktopSessionBridge(root, sess_id, cwd=str(root))
    fast_remote = _FastWarmRemote()
    bridge.remote = fast_remote  # type: ignore[assignment]
    bridge.users = 1  # Keep warm bridge pinned across benchmark requests
    pool.bridges[sess_id] = bridge
    sub = bridge.subscribe()

    results: list[dict[str, Any]] = []
    transport = httpx.ASGITransport(app=app)
    ctrl = ComputerUseWorkerController(config_dir=root, session_id=sess_id)
    traj = TrajectoryStore(sess_dir, "w-asgi", sess_id)
    wrec = ComputerUseWorkerRecord(
        worker_id="w-asgi",
        session_id=sess_id,
        goal="asgi-bench",
        trajectory=traj,
        state="running",
        generation=1,
    )
    ctrl._workers["w-asgi"] = wrec
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 2b. Real ASGI POST /v1/desktop/sessions/{id}/messages (mode='prompt')
            import uuid as _uuid

            rss0, fd0 = _rss_mb(), _open_fd_count()
            samples: list[float] = []
            for i in range(warmup + n):
                req_id = str(_uuid.uuid4())
                t0 = time.perf_counter_ns()
                r = await client.post(
                    f"/v1/desktop/sessions/{sess_id}/messages",
                    json={"request_id": req_id, "text": f"hello {i}", "mode": "prompt"},
                )
                dt_ms = (time.perf_counter_ns() - t0) / 1e6
                assert r.status_code == 200, f"prompt status={r.status_code} body={r.text}"
                body = r.json()["result"]
                assert body["status"] == "admitted" and body["command_id"] == req_id
                queued = sub.queue.get_nowait()
                assert queued is not None
                frame, _ = queued
                assert (
                    frame["type"] == ADMISSION_ACCEPTED_FRAME
                    and frame["payload"]["request_id"] == req_id
                )
                if i >= warmup:
                    samples.append(dt_ms)
            results.append(_summarize("2b. asgi_warm_messages_prompt_ack", samples, rss0, fd0))

            # 3b. Real ASGI POST /v1/desktop/sessions/{id}/messages (mode='steer' + active worker)
            register_live_controller(ctrl)
            rss0, fd0 = _rss_mb(), _open_fd_count()
            samples = []
            for i in range(warmup + n):
                req_id = str(_uuid.uuid4())
                prev_gen = wrec.generation
                t0 = time.perf_counter_ns()
                r = await client.post(
                    f"/v1/desktop/sessions/{sess_id}/messages",
                    json={"request_id": req_id, "text": f"steer {i}", "mode": "steer"},
                )
                dt_ms = (time.perf_counter_ns() - t0) / 1e6
                assert r.status_code == 200, f"steer status={r.status_code} body={r.text}"
                assert wrec.generation == prev_gen + 1
                frames = []
                while not sub.queue.empty():
                    queued = sub.queue.get_nowait()
                    if queued is not None:
                        f, _ = queued
                        frames.append(f)
                assert any(
                    f["type"] == ADMISSION_ACCEPTED_FRAME and f["payload"]["request_id"] == req_id
                    for f in frames
                )
                assert any(
                    f["type"] == "computer_worker_steered"
                    and f.get("payload", {}).get("worker_id") == "w-asgi"
                    and f.get("payload", {}).get("generation") == prev_gen + 1
                    and f.get("payload", {}).get("request_id") == req_id
                    for f in frames
                )
                if i >= warmup:
                    samples.append(dt_ms)
            results.append(_summarize("3b. asgi_warm_messages_steer_worker", samples, rss0, fd0))
    finally:
        unregister_live_controller(ctrl)
        bridge.remote = None
        bridge.users = 0
        await pool.close()
        receipts.close()
    return results


async def _bench_failover_and_system1(root: Path, n: int) -> list[dict[str, Any]]:
    from local_operator.computer_use.system1 import (
        System1RouteBench,
        _prepare_grounding_image,
    )
    from local_operator.model.configure import create_stream_fn
    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.failover import FallbackTarget

    results: list[dict[str, Any]] = []

    # 5. Sticky failover + 5 consecutive worker forks + cooldown recovery (0 dead primary retries)
    store = AuthStore(root / "bench-auth.db")
    store.upsert_credential("anthropic", {"key": "bench-key-a", "type": "api_key"})
    store.upsert_credential("openai", {"key": "bench-key-o", "type": "api_key"})
    parent = create_stream_fn(
        store,
        {"retry": {"fallbackChains": {"default": ["openai/gpt-5.4"]}}},
        session_id="bench-parent",
    )
    rss0, fd0 = _rss_mb(), _open_fd_count()
    samples: list[float] = []
    dead_primary_hits = 0
    try:
        parent._primary_selector = "anthropic/claude-opus-5"
        await parent._route_state.activate(
            FallbackTarget("openai/gpt-5.4", None),
            "primary depleted",
            cooldown_ms=120_000,
            quota=True,
        )
        for i in range(n):
            t0 = time.perf_counter_ns()
            children = [parent.fork(f"w-{i}-{k}", inherit_route_state=True) for k in range(5)]
            for child in children:
                if child._route_state.active != FallbackTarget("openai/gpt-5.4", None):
                    dead_primary_hits += 1
            for child in children:
                await child.close()
            dt_ms = (time.perf_counter_ns() - t0) / 1e6
            samples.append(dt_ms)
        # Verify recovery mirror back to parent
        rec_child = parent.fork("w-recover", inherit_route_state=True)
        await rec_child._route_state.clear_settled("primary recovered")
        assert parent._route_state.active is None
        await rec_child.close()
    finally:
        await parent.close()
        store.close()
    results.append(
        _summarize(
            "5. sticky_failover_5x_worker_fork_zero_dead_retries",
            samples,
            rss0,
            fd0,
            extra={"dead_primary_retries": dead_primary_hits},
        )
    )

    # 6. System 1 dead-Leg-1 sticky bench + merged single-hop image prep
    buf = io.BytesIO()
    Image.new("RGB", (1280, 720), color=(40, 100, 180)).save(buf, format="JPEG", quality=78)
    jpg_bytes = buf.getvalue()
    bench = System1RouteBench()
    bench.record_failure("native:radient", status=402)
    bench.record_success("native:typesafe")
    rss0, fd0 = _rss_mb(), _open_fd_count()
    samples = []
    for i in range(5 + n):
        t0 = time.perf_counter_ns()
        ordered = bench.order_legs(
            ["native:radient", "native:typesafe", "native:openrouter"], key=lambda x: x
        )
        assert ordered[0] == "native:typesafe" and "native:radient" not in ordered
        _prepare_grounding_image(jpg_bytes, "image/jpeg")
        dt_ms = (time.perf_counter_ns() - t0) / 1e6
        if i >= 5:
            samples.append(dt_ms)
    results.append(_summarize("6. system1_bench_select_plus_image_prep", samples, rss0, fd0))
    return results


async def _bench_hardware_actions(root: Path, warmup: int, n: int) -> list[dict[str, Any]]:
    from local_operator.computer_use.backend import ComputerHostClient
    from local_operator.computer_use.tool import build_computer_tool
    from local_operator.computer_use.worker import ComputerUseWorkerController
    from local_operator.harness.types import ToolContext

    sess_dir = root / "sessions" / "112233445566"
    sess_dir.mkdir(parents=True, exist_ok=True)
    client = ComputerHostClient(root, health_cache_ttl_s=30.0)
    controller = ComputerUseWorkerController(
        config_dir=root, session_dir=sess_dir, session_id="112233445566", client=client
    )
    ctx = ToolContext(
        cwd=str(root),
        session_id="112233445566",
        session_dir=str(sess_dir),
        memory_config_dir=str(root),
    )
    tool = build_computer_tool(ctx, worker_mode=True, controller_override=controller)
    assert tool is not None

    # Prime initial observation cache & health TTL
    r0 = await tool.execute(
        "init",
        {
            "op": "observe",
            "app_id": "com.apple.TextEdit",
            "mode": "window_screenshot",
            "format": "jpeg",
        },
        None,
        None,
        ctx,
    )
    assert r0.is_error is False

    cases: list[tuple[str, dict[str, Any], int]] = [
        ("7a. observe_ax", {"op": "observe", "app_id": "com.apple.TextEdit", "mode": "ax"}, n),
        (
            "7b. observe_ax_diff",
            {
                "op": "observe",
                "app_id": "com.apple.TextEdit",
                "mode": "ax_diff",
                "base_observation_id": "obs_bench",
            },
            n,
        ),
        (
            "7c. observe_window_screenshot_jpeg",
            {
                "op": "observe",
                "app_id": "com.apple.TextEdit",
                "mode": "window_screenshot",
                "format": "jpeg",
                "max_edge": 1024,
            },
            20,
        ),
        (
            "7d. observe_display_crop_jpeg",
            {
                "op": "observe",
                "app_id": "com.apple.TextEdit",
                "mode": "screenshot",
                "display_id": "disp-1",
                "crop": {"x": 0, "y": 0, "width": 800, "height": 600},
                "format": "jpeg",
                "jpeg_quality": 0.78,
            },
            20,
        ),
        (
            "7e. observe_stream_frames_4x",
            {
                "op": "observe",
                "app_id": "com.apple.TextEdit",
                "mode": "stream_frames",
                "count": 4,
                "after_seq": 0,
            },
            20,
        ),
        (
            "7f. act_click",
            {
                "op": "act",
                "app_id": "com.apple.TextEdit",
                "action": {
                    "kind": "click",
                    "observation_id": "obs_bench",
                    "frame_id": "fr_bench",
                    "x": 100,
                    "y": 100,
                },
            },
            n,
        ),
        (
            "7g. act_double_click",
            {
                "op": "act",
                "app_id": "com.apple.TextEdit",
                "action": {
                    "kind": "double_click",
                    "observation_id": "obs_bench",
                    "frame_id": "fr_bench",
                    "x": 100,
                    "y": 100,
                },
            },
            n,
        ),
        (
            "7h. act_drag_straight",
            {
                "op": "act",
                "app_id": "com.apple.TextEdit",
                "action": {
                    "kind": "drag",
                    "observation_id": "obs_bench",
                    "frame_id": "fr_bench",
                    "start_x": 10,
                    "start_y": 10,
                    "end_x": 300,
                    "end_y": 200,
                },
            },
            n,
        ),
        (
            "7i. act_drag_waypoints",
            {
                "op": "act",
                "app_id": "com.apple.TextEdit",
                "action": {
                    "kind": "drag",
                    "observation_id": "obs_bench",
                    "frame_id": "fr_bench",
                    "start_x": 10,
                    "start_y": 10,
                    "end_x": 400,
                    "end_y": 300,
                    "waypoints": [{"x": 100, "y": 50}, {"x": 200, "y": 150}, {"x": 300, "y": 220}],
                },
            },
            n,
        ),
        (
            "7j. act_scroll",
            {
                "op": "act",
                "app_id": "com.apple.TextEdit",
                "action": {
                    "kind": "scroll",
                    "observation_id": "obs_bench",
                    "frame_id": "fr_bench",
                    "x": 100,
                    "y": 100,
                    "delta_x": 0,
                    "delta_y": -120,
                },
            },
            n,
        ),
        (
            "7k. act_key_single",
            {
                "op": "act",
                "app_id": "com.apple.TextEdit",
                "action": {"kind": "key", "observation_id": "obs_bench", "keys": ["enter"]},
            },
            n,
        ),
        (
            "7l. act_key_chord_down_up",
            {
                "op": "act",
                "app_id": "com.apple.TextEdit",
                "action": {
                    "kind": "key",
                    "observation_id": "obs_bench",
                    "keys": ["meta", "c"],
                    "phase": "down",
                },
            },
            n,
        ),
        (
            "7m. act_type",
            {
                "op": "act",
                "app_id": "com.apple.TextEdit",
                "action": {"kind": "type", "observation_id": "obs_bench", "text": "hello world"},
            },
            n,
        ),
        (
            "7n. act_paste_text",
            {
                "op": "act",
                "app_id": "com.apple.TextEdit",
                "action": {
                    "kind": "paste_text",
                    "observation_id": "obs_bench",
                    "text": "pasted payload",
                    "keys": ["meta", "v"],
                    "clipboard_policy": "overwrite",
                },
            },
            n,
        ),
        (
            "7o. act_ax_action",
            {
                "op": "act",
                "app_id": "com.apple.TextEdit",
                "action": {
                    "kind": "ax_action",
                    "observation_id": "obs_bench",
                    "ref": "e1",
                    "ax_op": "press",
                },
            },
            n,
        ),
        (
            "7p. batch_3_actions",
            {
                "op": "batch",
                "app_id": "com.apple.TextEdit",
                "actions": [
                    {
                        "kind": "click",
                        "observation_id": "obs_bench",
                        "frame_id": "fr_bench",
                        "x": 50,
                        "y": 50,
                    },
                    {"kind": "type", "observation_id": "obs_bench", "text": "abc"},
                    {"kind": "key", "observation_id": "obs_bench", "keys": ["enter"]},
                ],
            },
            n,
        ),
        (
            "7q. act_wait_until_visual_change",
            {
                "op": "act",
                "app_id": "com.apple.TextEdit",
                "action": {
                    "kind": "wait_until",
                    "observation_id": "obs_bench",
                    "until": "visual_change",
                    "region": {"x": 0, "y": 0, "width": 200, "height": 200},
                    "threshold": 0.05,
                    "timeout_ms": 1000,
                },
            },
            n,
        ),
    ]

    results: list[dict[str, Any]] = []
    try:
        # Ensure screenshot observation stays cached for pointer actions!
        for name, args, count in cases:
            if name.startswith("7f."):
                await tool.execute(
                    "reprime",
                    {
                        "op": "observe",
                        "app_id": "com.apple.TextEdit",
                        "mode": "window_screenshot",
                        "format": "jpeg",
                    },
                    None,
                    None,
                    ctx,
                )
            rss0, fd0 = _rss_mb(), _open_fd_count()
            samples: list[float] = []
            for i in range(warmup + count):
                t0 = time.perf_counter_ns()
                res = await tool.execute(f"{name}-{i}", args, None, None, ctx)
                dt_ms = (time.perf_counter_ns() - t0) / 1e6
                assert res.is_error is False, f"{name} failed: {res.details}"
                if i >= warmup:
                    samples.append(dt_ms)
            results.append(_summarize(name, samples, rss0, fd0))
    finally:
        await client.aclose()
    return results


async def _bench_dual_process_and_resident(root: Path, warmup: int, n: int) -> list[dict[str, Any]]:
    """Measure 8a (resident pin renew/warm), 8b (Lane 1 HUD ack), and 8c (dual-lane steer)."""
    from fastapi import FastAPI

    from local_operator.computer_use.session import ComputerSession
    from local_operator.computer_use.trajectory import TrajectoryStore
    from local_operator.computer_use.worker import (
        ComputerUseWorkerController,
        ComputerUseWorkerRecord,
    )
    from local_operator.harness.types import (
        AbortSignal,
        ComputerHudDisplayEvent,
        ModelSpec,
        StreamEndEvent,
        StreamStartEvent,
        StreamTextDelta,
    )
    from local_operator.providers.model_tiers import ResolvedModelTiers, TierTarget
    from local_operator.server.desktop import require_desktop
    from local_operator.server.routes import desktop_computer
    from local_operator.session.transcript import Transcript

    results: list[dict[str, Any]] = []

    # --- 8a. resident_pin_zero_spinup_prompt --------------------------------
    from local_operator.config import ConfigManager

    res_root = root / "bench_resident_root"
    res_root.mkdir(parents=True, exist_ok=True)
    app = FastAPI()
    app.dependency_overrides[require_desktop] = lambda: None
    app.include_router(desktop_computer.router)
    app.state.config_dir = res_root
    app.state.config_manager = ConfigManager(res_root)
    transport = httpx.ASGITransport(app=app)
    rss0, fd0 = _rss_mb(), _open_fd_count()
    samples_8a: list[float] = []
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # First ensure + pin resident (sets up warm resident bridge).
            seed = await client.post(
                "/v1/desktop/computer/session/resident",
                json={"binding": "bench-res", "cwd": str(res_root), "lease_ttl_s": 90},
            )
            assert seed.status_code == 200, seed.text
            for i in range(warmup + n):
                t0 = time.perf_counter_ns()
                resp = await client.post(
                    "/v1/desktop/computer/session/resident",
                    json={"binding": "bench-res", "cwd": str(res_root), "lease_ttl_s": 90},
                )
                dt_ms = (time.perf_counter_ns() - t0) / 1e6
                assert resp.status_code == 200 and resp.json()["result"]["resident"] is True
                if i >= warmup:
                    samples_8a.append(dt_ms)
            await client.delete("/v1/desktop/computer/session/resident?binding=bench-res")
    finally:
        pool = getattr(app.state, "desktop_sessions", None)
        if pool is not None:
            await pool.close()
        receipts = getattr(app.state, "desktop_receipts", None)
        if receipts is not None:
            receipts.close()
    results.append(_summarize("8a. resident_pin_zero_spinup_prompt", samples_8a, rss0, fd0))

    # --- 8b. dual_process_reflex_hud_ack ------------------------------------
    sess_dir = root / "sessions" / "benchdual001"
    sess_dir.mkdir(parents=True, exist_ok=True)
    transcript = Transcript(sess_dir)

    async def _dual_stream(request: Any, signal: Any = None):
        del signal
        if getattr(request, "purpose", "") == "computer_reflex":
            payload = json.dumps(
                {
                    "intent_class": "delegate_or_plan",
                    "action_kind": "hud_answer",
                    "confidence": 0.95,
                    "needs_system2": True,
                    "hud_step": "Checking calendar",
                    "hud_text": "Looking at your calendar…",
                }
            )
            yield StreamStartEvent()
            yield StreamTextDelta(delta=payload)
            yield StreamEndEvent(stop_reason="stop")
            return
        yield StreamStartEvent()
        yield StreamTextDelta(delta="Done checking your calendar.")
        yield StreamEndEvent(stop_reason="stop")

    model = ModelSpec(provider="anthropic", model_id="claude-opus-5-5")
    session = ComputerSession(
        transcript=transcript,
        model=model,
        stream_fn=_dual_stream,
        tools=[],
        system_blocks_provider=lambda _m=None: ["System"],
        cwd=str(root),
    )
    fixed_tiers = ResolvedModelTiers(
        large=TierTarget("anthropic", "claude-opus-5-5", source="session_default"),
        mid=TierTarget("anthropic", "claude-sonnet-5-5", source="same_provider"),
        mini=TierTarget("anthropic", "claude-haiku-5-5", source="same_provider"),
    )
    session._tier_resolver.resolve = lambda *a, **kw: fixed_tiers  # type: ignore[method-assign]

    hud_hit: asyncio.Event = asyncio.Event()
    hud_ts_ns: list[int] = []

    def _on_evt(ev: Any) -> None:
        if isinstance(ev, ComputerHudDisplayEvent) and ev.source == "system1":
            hud_ts_ns.append(time.perf_counter_ns())
            hud_hit.set()

    unsub = session.subscribe(_on_evt)
    rss0, fd0 = _rss_mb(), _open_fd_count()
    samples_8b: list[float] = []
    try:
        for i in range(warmup + n):
            hud_hit.clear()
            hud_ts_ns.clear()
            t0 = time.perf_counter_ns()
            await session.prompt("Compare my meetings today and summarize any conflicts with Aida")
            await asyncio.wait_for(hud_hit.wait(), timeout=1.0)
            dt_ms = (hud_ts_ns[0] - t0) / 1e6
            if i >= warmup:
                samples_8b.append(dt_ms)
    finally:
        unsub()
        await session.dispose()
    results.append(_summarize("8b. dual_process_reflex_hud_ack", samples_8b, rss0, fd0))

    # --- 8c. dual_process_steer_preempt_both_lanes --------------------------
    sess_dir2 = root / "sessions" / "benchdual002"
    sess_dir2.mkdir(parents=True, exist_ok=True)
    transcript2 = Transcript(sess_dir2)

    async def _noop_stream(request: Any, signal: Any = None):
        del request, signal
        yield StreamStartEvent()
        yield StreamTextDelta(delta="ok")
        yield StreamEndEvent(stop_reason="stop")

    session2 = ComputerSession(
        transcript=transcript2,
        model=model,
        stream_fn=_noop_stream,
        tools=[],
        system_blocks_provider=lambda _m=None: ["System"],
        cwd=str(root),
    )
    ctrl = ComputerUseWorkerController(
        session_id="benchdual002",
        config_dir=root,
        session_dir=sess_dir2,
        parent_session=session2,
    )
    session2._computer_worker = ctrl
    rec = ComputerUseWorkerRecord(
        worker_id="cw-bench-steer",
        session_id="benchdual002",
        goal="Open Slack",
        trajectory=TrajectoryStore(sess_dir2, "cw-bench-steer", "benchdual002"),
        state="running",
    )
    ctrl._workers[rec.worker_id] = rec

    rss0, fd0 = _rss_mb(), _open_fd_count()
    samples_8c: list[float] = []
    try:
        for i in range(warmup + n):
            lane1_abort = AbortSignal()
            lane2_preempt = AbortSignal()
            session2._reflex_abort = lane1_abort
            session2._reflex_task = asyncio.create_task(asyncio.sleep(10.0))
            session2._set_active_stream_preempt(lane2_preempt)
            gen_before = rec.generation
            t0 = time.perf_counter_ns()
            session2.steer("actually send that to Maya instead")
            # Let scheduled worker steer coroutine settle.
            for _ in range(20):
                if rec.generation > gen_before:
                    break
                await asyncio.sleep(0)
            dt_ms = (time.perf_counter_ns() - t0) / 1e6
            assert lane1_abort.aborted and lane2_preempt.aborted and rec.generation > gen_before
            # Drain steering queue cleanly between iterations.
            while not session2._steering_queue.empty():
                session2._steering_queue.get_nowait()
            if i >= warmup:
                samples_8c.append(dt_ms)
    finally:
        await session2.dispose()
    results.append(_summarize("8c. dual_process_steer_preempt_both_lanes", samples_8c, rss0, fd0))
    return results


def _render_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Local Operator Computer Core Benchmark Results",
        "",
        "| Benchmark | n | p50 (ms) | p95 (ms) | max (ms) | RSS Δ (MB) | FD Δ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['benchmark']}` | {r['n']} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | "
            f"{r['max_ms']:.3f} | {r['rss_delta_mb']:.2f} | {r['fd_delta']} |"
        )
    lines.append("")
    return "\n".join(lines)


async def _run(args: argparse.Namespace) -> None:
    with tempfile.TemporaryDirectory(prefix="lop-core-bench-") as tmp:
        root = Path(tmp).resolve() / ".local-operator"
        root.mkdir(parents=True, exist_ok=True)
        os.environ["HOME"] = str(Path(tmp).resolve())
        os.environ["LOCAL_OPERATOR_CONFIG_DIR"] = str(root)

        companion: _SyntheticCompanion | None = None
        if not args.live_native:
            companion = _SyntheticCompanion(root)
            companion.start()
        try:
            rows: list[dict[str, Any]] = []
            rows.append(await _bench_hotkey_ensure(root, args.warmup, args.n))
            rows.extend(await _bench_voice_admission_and_steering(root, args.warmup, args.n))
            rows.extend(await _bench_failover_and_system1(root, min(20, args.n)))
            rows.extend(await _bench_hardware_actions(root, args.warmup, args.n))
            rows.extend(await _bench_dual_process_and_resident(root, args.warmup, min(20, args.n)))
        finally:
            if companion is not None:
                companion.stop()

    md = _render_markdown(rows)
    print(md)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps({"results": rows}, indent=2), encoding="utf-8")
    if args.md_out:
        Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md_out).write_text(md, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Operator Computer Core Benchmark Suite")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("-n", type=int, default=50)
    parser.add_argument(
        "--live-native",
        action="store_true",
        help="Target a live native companion instead of loopback stub",
    )
    parser.add_argument("--json-out", type=str, default="")
    parser.add_argument("--md-out", type=str, default="")
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
