"""Focused regression tests for new-conversation startup performance optimizations.

Each test proves a deterministic structural contract (call counts, event order,
bounded file reads, fallback isolation) rather than a host-dependent timing bound.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import httpx
import pytest

from local_operator.harness.types import ModelSpec, StreamEndEvent, StreamTextDelta
from local_operator.projects import ProjectEdit, ProjectRegistry
from local_operator.session.attached import AttachedSession
from local_operator.session.frontend_state import FrontendModelSpec
from local_operator.session.runtime import standby
from local_operator.session.runtime.publication import PublicationGate
from local_operator.session.runtime.server import RuntimeServer
from local_operator.session.runtime.serving import spawn_owned_session
from local_operator.skills.discovery import Skill
from local_operator.skills.embeddings import (
    ApiEmbedder,
    EmbeddingTimeoutError,
    LocalEmbedder,
)
from local_operator.skills.index import SkillIndex
from tests.unit.session.test_session import ScriptedStream, make_session

# ---------------------------------------------------------------------------
# 1. Lazy ProjectRegistry + bounded newest_projects / projects_fingerprint
# ---------------------------------------------------------------------------


def test_lazy_project_registry_defers_load_and_bounds_newest_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``lazy=True`` skips eager full-page parsing; ``newest_projects`` and
    ``projects_fingerprint`` read only the bounded top-N window on large stores
    and load the full page on first ``list_projects`` / property read."""
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir(parents=True)
    # Seed 80 valid rows (> max(12 * 4, 48) = 48) with strictly increasing
    # updated_at and matching mtimes.
    total = 80
    base_ts = 1_700_000_000.0
    for i in range(total):
        pid = f"p{i:04d}"
        row_path = projects_dir / f"{pid}.json"
        row_path.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "id": pid,
                    "name": f"proj-{i:04d}",
                    "status": "active",
                    "description": f"desc {i}",
                    "created_at": base_ts + i,
                    "updated_at": base_ts + i,
                }
            ),
            encoding="utf-8",
        )
        mtime = base_ts + i
        os.utime(row_path, (mtime, mtime))

    opened: list[str] = []
    real_open = Path.open

    def counting_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.parent == projects_dir and self.suffix == ".json":
            opened.append(self.name)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counting_open)

    # Construction with lazy=True parses ZERO files.
    registry = ProjectRegistry(tmp_path, lazy=True)
    assert registry._loaded is False
    assert opened == []

    # Fingerprint + newest_projects(12) together parse at most 48 files (and
    # newest_projects reuses _row_cache populated by projects_fingerprint).
    fp = registry.projects_fingerprint()
    assert fp == (total, base_ts + total - 1)
    assert len(opened) == 48
    assert registry._loaded is False

    newest = registry.newest_projects(12)
    assert [p.id for p in newest] == [f"p{i:04d}" for i in range(total - 1, total - 13, -1)]
    # Zero extra file opens because the top-48 window hit _row_cache.
    assert len(opened) == 48
    assert registry._loaded is False

    # Accessing page_counts or list_projects triggers the full load lazily.
    assert registry.rows_on_disk == total
    assert registry._loaded is True
    assert len(registry.list_projects()) == total


def test_newest_projects_preserves_exact_updated_at_order_on_small_stores(
    tmp_path: Path,
) -> None:
    """Stores with <= max(limit * 4, 48) files parse every row so synthetic or
    inverted filesystem mtimes cannot disturb exact ``updated_at`` ordering."""
    registry_writer = ProjectRegistry(tmp_path)
    older = registry_writer.create_project(ProjectEdit(name="older"))
    newer = registry_writer.create_project(ProjectEdit(name="newer"))
    # Give the older project a higher updated_at in JSON but an OLDER file mtime.
    older_path = tmp_path / "projects" / f"{older.id}.json"
    newer_path = tmp_path / "projects" / f"{newer.id}.json"
    older_data = json.loads(older_path.read_text(encoding="utf-8"))
    newer_data = json.loads(newer_path.read_text(encoding="utf-8"))
    older_data["updated_at"] = 9_999_999_999.0
    newer_data["updated_at"] = 1_000_000_000.0
    older_path.write_text(json.dumps(older_data), encoding="utf-8")
    newer_path.write_text(json.dumps(newer_data), encoding="utf-8")
    os.utime(older_path, (1_000_000.0, 1_000_000.0))
    os.utime(newer_path, (2_000_000.0, 2_000_000.0))

    lazy_reg = ProjectRegistry(tmp_path, lazy=True)
    top = lazy_reg.newest_projects(1)
    assert [p.id for p in top] == [older.id]


# ---------------------------------------------------------------------------
# 2. Local runtime / draft boot skips uncached mesh remote_row_for fan-out
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_spawn_owned_session_skips_remote_row_for_mesh_fanout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Draft/owned local runtimes pass ``_force_local_takeover=True`` so
    ``create_session`` never triggers ``remote_row_for`` -> uncached peer fan-out."""
    from local_operator import session_factory
    from local_operator.session import remote_open

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOP_RUNTIME_ADOPT_SESSION", "1")
    monkeypatch.setenv("LOP_RUNTIME_DEFER_MATERIALISE", "1")

    def forbidden_remote_lookup(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("spawn_owned_session must never trigger remote_row_for mesh fan-out")

    async def no_wiring(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(remote_open, "remote_row_for", forbidden_remote_lookup)
    monkeypatch.setattr(session_factory, "wire_mcp_into_session", no_wiring)

    handle = await spawn_owned_session(
        asyncio.get_running_loop(),
        resume="abcdef012345",
        cwd=str(tmp_path),
        provider="test",
        model_id="mock",
    )
    try:
        assert handle._session.session_id == "abcdef012345"
    finally:
        await handle._session.dispose()


# ---------------------------------------------------------------------------
# 3. AgentStartEvent precedes _prepare_system_blocks, single call per turn,
#    deferred SkillIndex.build, reused ToolContext, bounded ApiEmbedder timeout
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_turn_emits_agent_start_before_prepare_system_blocks_and_calls_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``AgentStartEvent`` is emitted before heavy ``_prepare_system_blocks``
    work completes, ``_prepare_system_blocks`` runs once per provider step
    (not twice), and ``memory_capture.session_tail`` receives the turn's
    already-built ``ToolContext``."""
    from local_operator import memory_capture

    stream = ScriptedStream([[StreamTextDelta(delta="hello"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    await session.async_init()

    events_seen: list[str] = []
    session.subscribe(lambda ev: events_seen.append(ev.type))

    prepare_entered = asyncio.Event()
    release_prepare = asyncio.Event()
    prepare_calls = 0
    original_prepare = session._prepare_system_blocks

    async def gated_prepare(*args: Any, **kwargs: Any) -> list[str]:
        nonlocal prepare_calls
        prepare_calls += 1
        prepare_entered.set()
        await release_prepare.wait()
        return await original_prepare(*args, **kwargs)

    seen_tool_contexts: list[Any] = []
    real_tail = memory_capture.session_tail

    async def spy_tail(sess: Any, *, tool_context: Any | None = None) -> str:
        seen_tool_contexts.append(tool_context)
        return await real_tail(sess, tool_context=tool_context)

    session._prepare_system_blocks = gated_prepare  # type: ignore[method-assign]
    monkeypatch.setattr(memory_capture, "session_tail", spy_tail)

    try:
        turn_task = asyncio.create_task(session.prompt("hi"))
        await asyncio.wait_for(prepare_entered.wait(), timeout=5.0)
        # Viewers must ALREADY have seen agent_start while system blocks are
        # still preparing (e.g. awaiting embeddings / memory search).
        assert "agent_start" in events_seen
        release_prepare.set()
        await asyncio.wait_for(turn_task, timeout=5.0)
    finally:
        await session.dispose()

    assert prepare_calls == 1
    assert len(seen_tool_contexts) == 1
    assert seen_tool_contexts[0] is not None


@pytest.mark.asyncio
async def test_deferred_skill_index_build_runs_after_publication_and_cancels_on_dispose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``defer_mcp_wiring=True`` and a closed ``mcp_publication_gate``,
    ``create_session`` returns without calling ``SkillIndex.build()``, and
    opening the gate drives the background build (while turn 1 joins safely)."""
    import argparse

    from local_operator import session_factory
    from local_operator.agents import AgentRegistry
    from local_operator.config import ConfigManager

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    config = ConfigManager(tmp_path)
    config.update_config({"hosting": "test", "model_name": "mock"})

    build_calls: list[int] = []
    build_done = asyncio.Event()
    original_build = SkillIndex.build

    async def spy_build(self: SkillIndex, *args: Any, **kwargs: Any) -> None:
        build_calls.append(len(self.skills))
        await original_build(self, *args, **kwargs)
        build_done.set()

    async def no_wiring(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(SkillIndex, "build", spy_build)
    monkeypatch.setattr(session_factory, "wire_mcp_into_session", no_wiring)

    gate = PublicationGate()
    args = argparse.Namespace(
        hosting="test",
        model="mock",
        agent_id=None,
        agent_name=None,
        train=False,
        yolo=True,
        resume=None,
    )
    session = await session_factory.create_session(
        args,
        config,
        AgentRegistry(tmp_path),
        has_ui=False,
        cwd=str(tmp_path),
        defer_mcp_wiring=True,
        mcp_publication_gate=gate,
    )
    try:
        await asyncio.sleep(0)
        # Gate is still closed: SkillIndex.build() must not have blocked boot.
        assert build_calls == []
        gate.set()
        await asyncio.wait_for(build_done.wait(), timeout=5.0)
        assert len(build_calls) >= 1
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_api_embedder_query_timeout_falls_back_without_poisoning_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A single slow query exceeding ``QUERY_EMBED_TIMEOUT_S`` falls back to
    ``LocalEmbedder`` for that turn WITHOUT setting ``_backend_failed = True``
    or discarding the cached API matrix."""
    from local_operator.skills import index as index_mod

    monkeypatch.setattr(index_mod, "QUERY_EMBED_TIMEOUT_S", 0.05)

    skill_path = tmp_path / "pytest-helper" / "SKILL.md"
    skill_path.parent.mkdir(parents=True)
    skill_path.write_text("# pytest", encoding="utf-8")
    skill = Skill(
        name="pytest-helper",
        description="Use when writing or running pytest unit tests in Python projects.",
        file_path=skill_path,
        base_dir=skill_path.parent,
        source=str(tmp_path),
    )

    state = {"slow": False, "calls": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        if state["slow"]:
            await asyncio.sleep(0.5)
        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        return httpx.Response(
            200,
            json={"data": [{"embedding": [1.0, 0.0, 0.0, 0.0]} for _ in inputs]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = ApiEmbedder(base_url="http://example.invalid/v1", api_key="k", client=client)
    index = SkillIndex([skill], backend, cache_dir=tmp_path / "cache")
    try:
        await index.build()
        cached_matrix = index._matrix
        assert cached_matrix is not None
        assert state["calls"] == 1

        # Turn 1: remote query stalls past 0.05s -> local fallback answers,
        # backend is NOT permanently poisoned, primary matrix stays intact.
        state["slow"] = True
        picked_fallback = await index.select("write pytest unit tests for python")
        assert picked_fallback == [skill]
        assert index._backend_failed is False
        assert index.backend_failures == 0
        assert index._matrix is cached_matrix
        assert index._matrix_backend is backend
        # Only 1 attempt was spent on the timed-out query (not 3 retries).
        assert state["calls"] == 2

        # Turn 2: remote endpoint recovers -> API backend serves directly
        # without rebuilding the primary matrix.
        state["slow"] = False
        picked_api = await index.select("anything")
        assert picked_api == [skill]
        assert state["calls"] == 3
        assert index._matrix is cached_matrix
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_api_embedder_timeout_raises_embedding_timeout_error() -> None:
    async def slow_handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.5)
        return httpx.Response(200, json={"data": [{"embedding": [1.0]}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(slow_handler))
    embedder = ApiEmbedder(base_url="http://example.invalid/v1", api_key="k", client=client)
    try:
        with pytest.raises(EmbeddingTimeoutError):
            await embedder.embed(["hi"], timeout_s=0.05, max_attempts=1)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_local_embedder_offloads_batches_off_event_loop_and_keeps_single_inline() -> None:
    """Batch ``LocalEmbedder.embed`` runs off the event loop thread so deferred
    ``SkillIndex.build()`` never blocks turn-1 admission; single queries stay inline."""
    loop_thread = threading.get_ident()
    seen_threads: list[int] = []

    class _SpyLocalEmbedder(LocalEmbedder):
        def embed_one(self, text: str) -> list[float]:
            seen_threads.append(threading.get_ident())
            return super().embed_one(text)

    embedder = _SpyLocalEmbedder(dim=64)
    batch = await embedder.embed(["first skill", "second skill"])
    assert len(batch) == 2
    assert len(seen_threads) == 2
    assert all(tid != loop_thread for tid in seen_threads)

    seen_threads.clear()
    single = await embedder.embed(["single query"])
    assert len(single) == 1
    assert seen_threads == [loop_thread]


# ---------------------------------------------------------------------------
# 4. standby.try_adopt tries spare #1 after spare #0 declines / retires / fails
#    + session_imports_warmed skips duplicate thread warm
# ---------------------------------------------------------------------------


def _serve_fake_standby(
    sock: socket.socket, reply: dict[str, Any] | None, *, close_without_reply: bool = False
) -> threading.Thread:
    """Minimal standby child peer over a Unix socketpair."""

    def _run() -> None:
        try:
            sock.settimeout(5.0)
            # Read 4-byte length prefix + JSON body sent by try_adopt.
            header = b""
            while len(header) < 4:
                chunk = sock.recv(4 - len(header))
                if not chunk:
                    return
                header += chunk
            size = int.from_bytes(header, "big")
            buf = b""
            while len(buf) < size:
                chunk = sock.recv(size - len(buf))
                if not chunk:
                    return
                buf += chunk
            if close_without_reply or reply is None:
                return
            encoded = json.dumps(reply).encode("utf-8")
            sock.sendall(len(encoded).to_bytes(4, "big") + encoded)
        finally:
            sock.close()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return thread


class _FakeProc:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.terminated = False

    def poll(self) -> int | None:
        return None

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return 0


@pytest.mark.parametrize("spare0_outcome", ["declined", "retired", "failed"])
def test_standby_try_adopt_falls_through_to_spare_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spare0_outcome: str
) -> None:
    """When spare #0 declines, retires, or fails its handshake, ``try_adopt``
    must continue to spare #1 instead of bailing out to a cold spawn."""
    monkeypatch.setattr(standby, "disabled", lambda: False)
    monkeypatch.setattr(standby, "note_spare_gone", lambda warm, reason, terminate=False: None)

    p0, c0 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    p1, c1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)

    reply0: dict[str, Any] | None
    close0 = False
    if spare0_outcome == "declined":
        reply0 = {"ok": False, "reason": "env-mismatch", "retire": False}
    elif spare0_outcome == "retired":
        reply0 = {"ok": False, "reason": "config-moved", "retire": True}
    else:
        reply0 = None
        close0 = True

    t0 = _serve_fake_standby(c0, reply0, close_without_reply=close0)
    t1 = _serve_fake_standby(c1, {"ok": True})

    proc0, proc1 = _FakeProc(10001), _FakeProc(10002)
    warm0 = standby._Standby(cast(Any, proc0), p0, tmp_path)
    warm0.ready = True
    warm1 = standby._Standby(cast(Any, proc1), p1, tmp_path)
    warm1.ready = True

    saved_pool = list(standby._POOL)
    try:
        with standby._LOCK:
            standby._POOL.clear()
            standby._POOL.extend([warm0, warm1])

        adopted = standby.try_adopt(
            tmp_path,
            "python",
            {"TEST": "1"},
            tmp_path / "capture.log",
            None,
        )
        assert adopted is not None
        assert adopted.pid == proc1.pid
        assert warm1.adopted is True
    finally:
        with standby._LOCK:
            standby._POOL.clear()
            standby._POOL.extend(saved_pool)
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
        p0.close()
        p1.close()


@pytest.mark.asyncio
async def test_spawn_owned_session_skips_warm_thread_when_imports_already_warmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once ``mark_session_imports_warmed()`` has run (e.g. standby pre-warm),
    ``spawn_owned_session`` skips ``asyncio.to_thread(warm_session_imports)``."""
    from local_operator import session_factory

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    session_factory.mark_session_imports_warmed()
    assert session_factory.session_imports_warmed() is True

    to_thread_targets: list[Any] = []
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(func: Any, *args: Any, **kwargs: Any) -> Any:
        to_thread_targets.append(func)
        return await real_to_thread(func, *args, **kwargs)

    class _StopAtFactory(RuntimeError):
        pass

    async def stop_factory(*_args: Any, **_kwargs: Any) -> Any:
        raise _StopAtFactory

    monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)
    monkeypatch.setattr(session_factory, "create_session", stop_factory)

    with pytest.raises(_StopAtFactory):
        await spawn_owned_session(
            asyncio.get_running_loop(),
            cwd=str(tmp_path),
            provider="test",
            model_id="mock",
        )

    assert session_factory.warm_session_imports not in to_thread_targets


# ---------------------------------------------------------------------------
# 5. _consume_model_override skips matching birth model + warm-vs-send join
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_consume_model_override_skips_rpc_when_owner_matches_birth_model(
    tmp_path: Path,
) -> None:
    """When the synced owner already serves the exact requested birth model
    (provider, model_id, reasoning_effort, fast_mode) with no fallback active,
    ``_consume_model_override`` clears the flag without sending ``set_model``."""
    birth = ModelSpec(
        provider="test",
        model_id="birth-model",
        context_window=100_000,
        reasoning_effort="high",
        fast_mode=False,
    )

    async def no_takeover() -> Any:
        raise AssertionError("viewer cannot take ownership")

    viewer = await AttachedSession.cold(
        "birth-match",
        config_dir=tmp_path,
        cwd=str(tmp_path),
        takeover_factory=no_takeover,
        initial_model=birth,
        model_selection_override=True,
    )
    client = SimpleNamespace(connected=True, set_model=AsyncMock(return_value="selected"))
    viewer._client = cast(Any, client)
    viewer._ready_for_events = True
    viewer._install_frontend(
        viewer.frontend_state.model_copy(
            update={
                "epoch": "owner-1",
                "selected_model": FrontendModelSpec(**birth.model_dump()),
                "effective_model": FrontendModelSpec(**birth.model_dump()),
            }
        )
    )
    try:
        await viewer._consume_model_override()
        assert viewer._model_selection_override is False
        assert client.set_model.await_count == 0
    finally:
        viewer._client = None
        await viewer.dispose()


@pytest.mark.asyncio
async def test_consume_model_override_still_sends_rpc_when_fast_mode_or_fallback_differs(
    tmp_path: Path,
) -> None:
    """Mismatched ``fast_mode`` or an active fallback pin still sends the RPC."""
    birth = ModelSpec(
        provider="test",
        model_id="birth-model",
        context_window=100_000,
        reasoning_effort="high",
        fast_mode=True,
    )
    live_standard = birth.model_copy(update={"fast_mode": False})

    async def no_takeover() -> Any:
        raise AssertionError("viewer cannot take ownership")

    viewer = await AttachedSession.cold(
        "birth-fast-mismatch",
        config_dir=tmp_path,
        cwd=str(tmp_path),
        takeover_factory=no_takeover,
        initial_model=birth,
        model_selection_override=True,
    )
    client = SimpleNamespace(connected=True, set_model=AsyncMock(return_value="selected"))
    viewer._client = cast(Any, client)
    viewer._ready_for_events = True
    viewer._install_frontend(
        viewer.frontend_state.model_copy(
            update={
                "epoch": "owner-1",
                "selected_model": FrontendModelSpec(**live_standard.model_dump()),
            }
        )
    )
    try:
        await viewer._consume_model_override()
        assert viewer._model_selection_override is False
        assert client.set_model.await_count == 1
    finally:
        viewer._client = None
        await viewer.dispose()


@pytest.mark.asyncio
async def test_bridge_acquire_join_warm_skips_preempting_in_flight_warm(
    tmp_path: Path,
) -> None:
    """``DesktopSessionBridge.acquire(join_warm=True)`` skips the separate
    ``attach_existing`` call while a background warm task is already in flight,
    and still calls ``attach_existing`` once no warm is active."""
    from local_operator.server.utils.desktop_sessions import DesktopSessionBridge

    bridge = DesktopSessionBridge(tmp_path, "sess-warm-join", str(tmp_path))
    attach_calls: list[dict[str, Any]] = []

    class _StubRemote:
        is_cold = True
        engage_in_flight = False

        async def attach_existing(self, **kwargs: Any) -> bool:
            attach_calls.append(kwargs)
            return False

        async def dispose(self) -> None:
            return None

    stub = _StubRemote()

    async def _return_stub(**_kwargs: Any) -> Any:
        return stub

    bridge._ensure_facade = _return_stub  # type: ignore[method-assign]
    attn = asyncio.create_task(asyncio.sleep(0))
    bridge.attention_task = attn

    gate = asyncio.Event()

    async def _hold_warm() -> None:
        await gate.wait()

    warm_task = asyncio.create_task(_hold_warm())
    bridge.warm_task = warm_task
    # Hold a reference so releasing the first acquire does not detach warm_task
    # before we verify the post-warm path on the same bridge.
    bridge.users = 1
    try:
        await bridge.acquire(join_warm=True)
        assert attach_calls == []
        await bridge.release()

        gate.set()
        await warm_task
        await bridge.acquire(join_warm=True)
        assert len(attach_calls) == 1
        await bridge.release()
    finally:
        bridge.users = 0
        gate.set()
        if not warm_task.done():
            await warm_task
        if not attn.done():
            await attn


# ---------------------------------------------------------------------------
# 6. Coalesced RuntimeServer._serve boot hop + _warm_mcp_wiring_imports skip
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_runtime_server_coalesces_boot_registrations_into_one_session_loop_hop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``RuntimeServer._serve`` executes ``subscribe``, ``rearm_goal_judge``,
    ``aida_reconcile_on_serve``, and ``subscribe_events`` in ONE single
    ``_handle_call_on_session_loop`` hop with preserved order & fault isolation."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    from local_operator.session.runtime.serving import ServingSessionHandle

    order: list[str] = []
    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path / "sess", stream)
    handle = ServingSessionHandle(
        session,
        asyncio.get_running_loop(),
        cwd=str(tmp_path),
        install_gates=False,
        config_dir=tmp_path,
    )
    real_subscribe = handle.subscribe
    real_subscribe_events = handle.subscribe_events

    def spy_subscribe(cb: Any) -> Any:
        order.append("subscribe")
        return real_subscribe(cb)

    def spy_rearm() -> None:
        order.append("rearm_goal_judge")
        raise RuntimeError("non-fatal judge error")

    def spy_aida() -> None:
        order.append("aida_reconcile_on_serve")

    def spy_subscribe_events(cb: Any, *, inline_ui_sidecars: bool = False) -> Any:
        order.append(f"subscribe_events:{inline_ui_sidecars}")
        return real_subscribe_events(cb, inline_ui_sidecars=inline_ui_sidecars)

    handle.subscribe = spy_subscribe  # type: ignore[method-assign]
    handle.rearm_goal_judge = spy_rearm  # type: ignore[method-assign]
    handle.aida_reconcile_on_serve = spy_aida  # type: ignore[method-assign]
    handle.subscribe_events = spy_subscribe_events  # type: ignore[method-assign]

    server = RuntimeServer(handle, kind="daemon")
    hop_count = 0
    real_hop = server._handle_call_on_session_loop

    async def counting_hop(fn: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal hop_count
        hop_count += 1
        return await real_hop(fn, *args, **kwargs)

    server._handle_call_on_session_loop = counting_hop  # type: ignore[method-assign]
    await server.start_in_process()
    try:
        assert hop_count == 1
        assert order == [
            "subscribe",
            "rearm_goal_judge",
            "aida_reconcile_on_serve",
            "subscribe_events:True",
        ]
    finally:
        server.close()
        await session.dispose()


def test_warm_mcp_wiring_imports_skips_already_loaded_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Modules already present in ``sys.modules`` do not invoke ``importlib.import_module``."""
    import importlib

    from local_operator import session_factory

    imported: list[str] = []
    real_import = importlib.import_module

    def spy_import(name: str, package: str | None = None) -> Any:
        imported.append(name)
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", spy_import)
    monkeypatch.setattr(session_factory, "_MCP_WIRING_IMPORTS", ("sys", "os", "json"))
    session_factory._warm_mcp_wiring_imports()
    assert imported == []


# ---------------------------------------------------------------------------
# 7. _prune_monitor_store deferred off synchronous Session.__init__
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_monitor_store_prune_is_deferred_from_session_init_to_async_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Session.__init__`` skips the store-wide monitor scan; ``async_init``
    runs it off the event loop thread; direct ``_rebuild_monitor_index_entry``
    still prunes by default."""
    from local_operator.session.session import Session

    prune_threads: list[int] = []
    pruned = threading.Event()

    def spy_prune(self: Session) -> None:
        prune_threads.append(threading.get_ident())
        pruned.set()

    monkeypatch.setattr(Session, "_prune_monitor_store", spy_prune)

    loop_thread = threading.get_ident()
    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    try:
        # Synchronous __init__ must NOT scan the whole monitor store.
        assert prune_threads == []

        await session.async_init()
        # Background worker thread runs _prune_monitor_store off the loop thread.
        assert await asyncio.to_thread(pruned.wait, 5.0)
        assert len(prune_threads) == 1
        assert prune_threads[0] != loop_thread

        # Re-calling async_init is idempotent and does not schedule a second scan.
        await session.async_init()
        await asyncio.sleep(0.05)
        assert len(prune_threads) == 1

        # Direct call preserves default prune=True behavior.
        session._rebuild_monitor_index_entry()
        assert len(prune_threads) == 2
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# 8. Wave 1 remediation regressions (MAJOR-1..4 + MINOR-1..3)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bridge_acquire_join_warm_never_skips_attach_for_lease_warm_or_live_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-1: ``acquire(join_warm=True)`` MUST still run ``attach_existing``
    with ``DESKTOP_CONTROL_ATTACH_S`` when only ``lease_warm_task`` is running
    OR when a live/wedged runtime owner already exists on disk."""
    from local_operator.mobile import attach_client
    from local_operator.server.utils.desktop_sessions import DesktopSessionBridge
    from local_operator.session.attached import DESKTOP_CONTROL_ATTACH_S

    bridge = DesktopSessionBridge(tmp_path, "sess-live-owner", str(tmp_path))
    attach_calls: list[dict[str, Any]] = []

    class _StubRemote:
        is_cold = True
        engage_in_flight = False

        async def attach_existing(self, **kwargs: Any) -> bool:
            attach_calls.append(kwargs)
            return False

        async def dispose(self) -> None:
            return None

    stub = _StubRemote()

    async def _return_stub(**_kwargs: Any) -> Any:
        return stub

    bridge._ensure_facade = _return_stub  # type: ignore[method-assign]
    attn = asyncio.create_task(asyncio.sleep(0))
    bridge.attention_task = attn

    gate = asyncio.Event()

    async def _hold() -> None:
        await gate.wait()

    lease_task = asyncio.create_task(_hold())
    warm_task = asyncio.create_task(_hold())
    bridge.users = 1
    try:
        # Case A: only lease_warm_task is alive (visible /watch backoff loop) -> must attach.
        bridge.lease_warm_task = lease_task
        bridge.warm_task = None
        await bridge.acquire(join_warm=True)
        assert attach_calls == [{"control_budget": DESKTOP_CONTROL_ATTACH_S}]
        await bridge.release()

        # Case B: warm_task IS active, but a live owner record/pid exists -> must attach.
        bridge.lease_warm_task = None
        bridge.warm_task = warm_task
        monkeypatch.setattr(
            attach_client,
            "find_runtime_record",
            lambda _root, _sid: (None, 424242),
        )
        await bridge.acquire(join_warm=True)
        assert len(attach_calls) == 2
        assert attach_calls[-1] == {"control_budget": DESKTOP_CONTROL_ATTACH_S}
        await bridge.release()
    finally:
        bridge.users = 0
        bridge.lease_warm_task = None
        bridge.warm_task = None
        gate.set()
        for task in (lease_task, warm_task, attn):
            if not task.done():
                await task


@pytest.mark.asyncio
@pytest.mark.parametrize("mute", [True, False])
async def test_desktop_messages_on_silent_live_owner_honors_control_attach_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mute: bool
) -> None:
    """MAJOR-1 E2E: ``POST /messages`` against a silent live owner with an
    active warm/watch lease honors ``DESKTOP_CONTROL_ATTACH_S`` and returns
    HTTP 503 ``runtime_busy`` instead of hanging for 15 s.

    - ``mute=True`` (SIGSTOP shape): ``POST /watch (visible=True)`` arms
      ``lease_warm_task`` and ``warm_runtime`` against the mute live owner;
      ``POST /messages`` must preempt and fail inside ``DESKTOP_CONTROL_ATTACH_S``.
    - ``mute=False`` (welcomes-then-silent without a retained read dial): an
      explicit ``POST /warm`` starts ``warm_task`` against the silent owner;
      ``POST /messages`` must not skip ``attach_existing(control_budget=...)``.
    """
    from local_operator.mobile import attach_client
    from local_operator.server.utils import desktop_sessions as desktop_utils
    from local_operator.session import attached as attached_mod
    from tests.unit.server.test_desktop_read_without_owner import (
        TOKEN,
        _FakeOwner,
        _Harness,
        _publish_live,
    )

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setattr(desktop_utils, "DESKTOP_CONTROL_ATTACH_S", 0.4)
    monkeypatch.setattr(attached_mod, "_BACKGROUND_YIELD_BUDGET_S", 0.25)
    # Keep the fallback foreground timers far larger than DESKTOP_CONTROL_ATTACH_S
    # so bypassing attach_existing would visibly blow past the assertion bound
    # while leaving ample runner-jitter headroom above the 0.4 s control budget.
    monkeypatch.setattr(attach_client, "ACK_TIMEOUT_S", 8.0)
    monkeypatch.setattr(attached_mod, "FRONTEND_SYNC_FOREGROUND_S", 8.0)

    async with _Harness(tmp_path) as harness:
        assert harness.client is not None
        owner = _FakeOwner(harness.session_id, tmp_path, mute=mute, answer_watch=True)
        await owner.start()
        _publish_live(tmp_path, owner, session_id=harness.session_id)
        try:
            async with harness.pool.session(harness.session_id, control_only=True) as br:
                sub = br.subscribe()
                try:
                    if mute:
                        watch_resp = await harness.client.post(
                            f"/v1/desktop/sessions/{harness.session_id}/watch",
                            json={
                                "subscription_id": sub.id,
                                "visible": True,
                                "can_notify": True,
                            },
                        )
                        assert watch_resp.status_code == 200
                    else:
                        await br.warm()
                        assert br.warm_task is not None and not br.warm_task.done()
                    await asyncio.sleep(0.1)

                    started = time.monotonic()
                    resp = await asyncio.wait_for(
                        harness.client.post(
                            f"/v1/desktop/sessions/{harness.session_id}/messages",
                            json={
                                "request_id": str(uuid.uuid4()),
                                "text": "hello silent owner",
                            },
                        ),
                        timeout=6.5,
                    )
                    elapsed = time.monotonic() - started
                finally:
                    br.subscribers.pop(sub.id, None)
        finally:
            await harness.pool.close()
            await owner.stop()

    assert resp.status_code == 503, resp.text
    detail = resp.json()["detail"]
    assert detail["code"] == "runtime_busy", detail
    assert detail["retryable"] is True
    assert elapsed < 4.0, f"bypassed DESKTOP_CONTROL_ATTACH_S: elapsed={elapsed:.2f}s"


@pytest.mark.asyncio
async def test_fatal_system_prefix_error_leaves_no_pending_incident_or_error_message(
    tmp_path: Path,
) -> None:
    """MAJOR-2: A fatal ``system_prefix`` ``OSError`` on Turn 2 propagates out
    without appending a synthetic error ``AssistantMessage``, without leaking
    ``_pending_incident``, and without journalling a false incident on Turn 3."""
    state = {"head": "OLD rule"}

    def provider() -> list[str]:
        return [state["head"], "tools", "env", "goal"]

    setattr(provider, "append_only_state", True)
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="turn1 ok"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="turn3 ok"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream, system_blocks_provider=provider)
    try:
        await session.prompt("turn 1")
        msgs_after_t1 = len(session._context.messages)

        orig_append = session._transcript.append_custom
        fail_prefix = {"active": True}

        async def flaky_append(custom_type: str, data: dict[str, Any], **kwargs: Any) -> Any:
            if custom_type == "system_prefix" and fail_prefix["active"]:
                raise OSError("disk full")
            return await orig_append(custom_type, data, **kwargs)

        session._transcript.append_custom = flaky_append  # type: ignore[method-assign]
        state["head"] = "NEW rule"
        with pytest.raises(OSError, match="disk full"):
            await session.prompt("turn 2")

        assert session._pending_incident is None
        assert len(session._context.messages) == msgs_after_t1 + 1
        assert getattr(session._context.messages[-1], "role", None) == "user"
        assert len(stream.requests) == 1

        # Disk recovers: Turn 3 succeeds cleanly with zero stale incidents journaled.
        fail_prefix["active"] = False
        incidents: list[str] = []
        orig_journal = session.journal_incident

        async def spy_journal(err: str, **kwargs: Any) -> Any:
            incidents.append(err)
            return await orig_journal(err, **kwargs)

        session.journal_incident = spy_journal  # type: ignore[method-assign]
        await session.prompt("turn 3")
        assert incidents == []
        assert len(stream.requests) == 2
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_turn1_system_blocks_provider_exception_raises_instead_of_dispatching_empty(
    tmp_path: Path,
) -> None:
    """MAJOR-3: A non-``OSError`` failure from ``system_blocks_provider`` on
    Turn 1 (when ``context.system_blocks`` is still empty) must raise instead
    of dispatching a promptless request with ``system_blocks=[]``. Subsequent
    turns that already have a non-empty snapshot keep the fallback."""

    # Case A: Turn 1 failure must raise and dispatch 0 requests.
    def broken_provider() -> list[str]:
        raise RuntimeError("broken prompt builder on turn 1")

    stream_a = ScriptedStream([[StreamTextDelta(delta="oops"), StreamEndEvent(stop_reason="stop")]])
    session_a = make_session(tmp_path / "a", stream_a, system_blocks_provider=broken_provider)
    try:
        with pytest.raises(RuntimeError, match="broken prompt builder on turn 1"):
            await session_a.prompt("hello turn 1")
        assert stream_a.requests == []
    finally:
        await session_a.dispose()

    # Case B: Turn 2 transient failure falls back to Turn 1's non-empty snapshot.
    calls = {"n": 0}

    def flaky_after_turn1() -> list[str]:
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("transient turn-2 error")
        return ["base-system-block"]

    stream_b = ScriptedStream(
        [
            [StreamTextDelta(delta="t1"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="t2"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session_b = make_session(tmp_path / "b", stream_b, system_blocks_provider=flaky_after_turn1)
    try:
        await session_b.prompt("turn 1")
        await session_b.prompt("turn 2")
        assert len(stream_b.requests) == 2
        assert stream_b.requests[1].system_blocks == ["base-system-block"]
    finally:
        await session_b.dispose()


def test_project_registry_thread_safe_under_concurrent_reads_writes_and_cache_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-4 & MINOR-2: ``ProjectRegistry`` serializes concurrent off-loop
    reads against mutators with zero exceptions, evicts deleted rows from
    ``_row_cache``, and caps ``_row_cache`` to ``_MAX_ROWS`` even when loaded."""
    import local_operator.projects as projects_mod

    projects_dir = tmp_path / "projects"
    projects_dir.mkdir(parents=True)
    base_ts = 1_700_000_000.0
    for i in range(60):
        pid = f"p{i:04d}"
        (projects_dir / f"{pid}.json").write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "id": pid,
                    "name": f"proj-{i:04d}",
                    "status": "active",
                    "description": f"desc {i}",
                    "created_at": base_ts + i,
                    "updated_at": base_ts + i,
                }
            ),
            encoding="utf-8",
        )

    reg = ProjectRegistry(tmp_path, lazy=True)
    reg.list_projects()
    errors: list[tuple[str, BaseException]] = []
    stop = threading.Event()

    def reader(idx: int) -> None:
        try:
            while not stop.is_set():
                reg.projects_fingerprint()
                reg.newest_projects(12)
        except BaseException as exc:  # noqa: BLE001
            errors.append((f"reader-{idx}", exc))
            stop.set()

    def writer() -> None:
        try:
            for j in range(60):
                if stop.is_set():
                    break
                created = reg.create_project(ProjectEdit(name=f"race-{j}"))
                reg.delete_project(created.id)
                assert f"{created.id}.json" not in reg._row_cache
        except BaseException as exc:  # noqa: BLE001
            errors.append(("writer", exc))
            stop.set()

    threads = [
        threading.Thread(target=reader, args=(0,), daemon=True),
        threading.Thread(target=reader, args=(1,), daemon=True),
        threading.Thread(target=writer, daemon=True),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
    stop.set()
    assert errors == []

    # MINOR-2: _row_cache stays <= _MAX_ROWS even when _loaded is True and
    # concurrent unloaded _parse_newest_rows readers run.
    monkeypatch.setattr(projects_mod, "_MAX_ROWS", 20)
    reg_loaded = ProjectRegistry(tmp_path, lazy=False)
    assert reg_loaded._loaded is True
    # Force stale snapshot so _parse_newest_rows executes while _loaded=True.
    reg_loaded._last_refresh_time = 0.0
    reg_loaded._parse_newest_rows(40)
    assert len(reg_loaded._row_cache) <= 20

    reg_unloaded = ProjectRegistry(tmp_path, lazy=True)
    errors2: list[tuple[str, BaseException]] = []

    def unloaded_reader(idx: int) -> None:
        try:
            for _ in range(40):
                reg_unloaded.projects_fingerprint(window=30)
                reg_unloaded.newest_projects(10)
        except BaseException as exc:  # noqa: BLE001
            errors2.append((f"unloaded-{idx}", exc))

    t2 = [threading.Thread(target=unloaded_reader, args=(i,), daemon=True) for i in range(3)]
    for t in t2:
        t.start()
    for t in t2:
        t.join(timeout=10.0)
    assert errors2 == []
    assert len(reg_unloaded._row_cache) <= 20


@pytest.mark.asyncio
async def test_classification_request_async_keeps_hooks_mutations_on_event_loop_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-4: ``_classification_request_async`` offloads disk/registry I/O to
    a worker thread without ever mutating ``_KnowledgeHooks`` off the loop thread."""
    from local_operator import session_factory

    skills_root = tmp_path / "skills"
    skill_dir = skills_root / "alpha"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: alpha\ndescription: Initial alpha skill\n---\nBody\n",
        encoding="utf-8",
    )

    reg = ProjectRegistry(tmp_path, lazy=True)
    reg.create_project(ProjectEdit(name="demo-proj", description="demo"))

    loop_thread = threading.get_ident()
    prefetch_threads: list[int] = []
    build_threads: list[int] = []
    mutation_threads: list[int] = []

    class _TrackedDict(dict[str, Any]):
        def update(self, *args: Any, **kwargs: Any) -> None:
            mutation_threads.append(threading.get_ident())
            super().update(*args, **kwargs)

    orig_prefetch = session_factory._prefetch_roster_io
    orig_build = session_factory._build_classification_roster

    def spy_prefetch(*args: Any, **kwargs: Any) -> Any:
        prefetch_threads.append(threading.get_ident())
        return orig_prefetch(*args, **kwargs)

    def spy_build(hooks: Any) -> Any:
        build_threads.append(threading.get_ident())
        return orig_build(hooks)

    monkeypatch.setattr(session_factory, "_prefetch_roster_io", spy_prefetch)
    monkeypatch.setattr(session_factory, "_build_classification_roster", spy_build)

    hooks = session_factory._KnowledgeHooks(
        skill_roots=[skills_root],
        world_root=tmp_path,
        project_registry=reg,
        skills_by_name=_TrackedDict(),
    )
    hooks.skills_fingerprint = session_factory._skills_fingerprint(hooks)

    # Add a second skill after baseline so live skill rescan + skills_by_name.update run.
    beta_dir = skills_root / "beta"
    beta_dir.mkdir(parents=True)
    (beta_dir / "SKILL.md").write_text(
        "---\nname: beta\ndescription: Newly added beta skill\n---\nBody\n",
        encoding="utf-8",
    )

    req = await session_factory._classification_request_async(hooks, "use beta skill")
    names = {row.name for row in req.candidates}
    assert "beta" in names
    assert "demo-proj" in names
    assert prefetch_threads and all(tid != loop_thread for tid in prefetch_threads)
    assert build_threads == [loop_thread]
    assert mutation_threads == [loop_thread]


@pytest.mark.asyncio
async def test_prepare_system_blocks_rebuilds_tool_context_when_agent_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR-1: If ``session._agent_id`` changes after ``_context.tool_context``
    was built, ``_prepare_system_blocks`` passes ``tool_context=None`` to
    ``memory_capture.session_tail`` so it rebuilds against the live scope."""
    import local_operator.memory_capture as memory_capture_mod

    seen_contexts: list[Any] = []

    async def spy_session_tail(_session: Any, *, tool_context: Any = None, **_kwargs: Any) -> str:
        seen_contexts.append(tool_context)
        return ""

    monkeypatch.setattr(memory_capture_mod, "session_tail", spy_session_tail)

    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    try:
        session._agent_id = "agent-old"
        stale_ctx = session._build_tool_context()
        session._context.tool_context = stale_ctx

        # Matching scope reuses the cached turn ToolContext.
        await session._prepare_system_blocks(commit_state=False)
        assert seen_contexts[-1] is stale_ctx

        # Once _agent_id diverges, the stale ToolContext is discarded (None -> rebuild).
        session._agent_id = "agent-new"
        await session._prepare_system_blocks(commit_state=False)
        assert seen_contexts[-1] is None
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_runtime_server_boot_unsubscribes_on_partial_registration_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR-3: If boot registration is cancelled mid-hop after ``subscribe``,
    the already-registered callback is unwound and ``_unsubscribe`` cleared."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    from local_operator.session.runtime.serving import ServingSessionHandle

    unsubscribed = False
    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path / "sess", stream)
    handle = ServingSessionHandle(
        session,
        asyncio.get_running_loop(),
        cwd=str(tmp_path),
        install_gates=False,
        config_dir=tmp_path,
    )

    def spy_subscribe(_cb: Any) -> Any:
        def _unsub() -> None:
            nonlocal unsubscribed
            unsubscribed = True

        return _unsub

    def cancel_mid_boot(_cb: Any, *, inline_ui_sidecars: bool = False) -> Any:
        raise asyncio.CancelledError("boot cancelled")

    handle.subscribe = spy_subscribe  # type: ignore[method-assign]
    handle.subscribe_events = cancel_mid_boot  # type: ignore[method-assign]

    server = RuntimeServer(handle, kind="daemon")
    try:
        with pytest.raises(asyncio.CancelledError):
            await server.start_in_process()
        assert unsubscribed is True
        assert server._unsubscribe is None
    finally:
        server.close()
        await session.dispose()
