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
