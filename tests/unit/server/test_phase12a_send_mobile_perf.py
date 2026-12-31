"""Regression tests for Phase 12A: send(200) critical-path and mobile daemon heap fixes."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from starlette.testclient import TestClient

from local_operator.config import ConfigManager
from local_operator.harness.types import (
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
)
from local_operator.mobile import daemon as mobile_daemon_module
from local_operator.mobile.daemon import MobileDaemon, SessionEntry, build_app
from local_operator.mobile.durable import DurableFoldCache
from local_operator.mobile.types import SessionProjection, SessionRecord, SubagentRow
from local_operator.server import interaction_timing
from local_operator.server.routes import desktop_sessions
from local_operator.server.utils.desktop_sessions import DesktopSessions
from local_operator.session.runtime import build_skew, registry
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.wakes import spooled as spooled_module

TOKEN = "phase12a-test-token"


class _ScriptedStream:
    def __init__(self, turns: list[list[Any]]) -> None:
        self._turns = list(turns)
        self.requests: list[Any] = []

    async def __call__(self, request: Any, signal: Any = None):  # noqa: ANN001, ANN202
        self.requests.append(request)
        events = self._turns.pop(0) if self._turns else [StreamEndEvent(stop_reason="stop")]
        for event in events:
            yield event


def _make_session(tmp_path: Path, stream: Any, monkeypatch: pytest.MonkeyPatch) -> Session:
    cfg = tmp_path / "cfg"
    session_dir = cfg / "sessions" / "phase12a0001"
    session_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    return Session(
        model=ModelSpec(provider="anthropic", model_id="claude-sonnet-4-5"),
        stream_fn=stream,
        transcript=Transcript(session_dir),
        system_blocks_provider=lambda: ["stable"],
        cwd=str(tmp_path),
        tools=[],
        owner_prompt_consent=True,
    )


# ---------------------------------------------------------------------------
# Part 1.1: build_skew stat-keyed cache & post-admission off-loop execution
# ---------------------------------------------------------------------------


def test_build_skew_stat_cache_skips_invalidate_and_detects_install_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_skew._reset_for_tests()
    try:
        # Missing lib/ returns empty cleanly and does not poison later creation.
        assert build_skew.installed_versions(str(tmp_path)) == []

        site = tmp_path / "lib" / "python3.14" / "site-packages"
        (site / "local_operator-0.130.0.dist-info").mkdir(parents=True)

        invalidate_calls = 0
        real_invalidate = importlib.invalidate_caches

        def spy_invalidate() -> None:
            nonlocal invalidate_calls
            invalidate_calls += 1
            real_invalidate()

        scandir_calls = 0
        real_scandir = os.scandir

        def spy_scandir(path: Any = ".") -> Any:
            nonlocal scandir_calls
            scandir_calls += 1
            return real_scandir(path)

        monkeypatch.setattr(importlib, "invalidate_caches", spy_invalidate)
        monkeypatch.setattr(os, "scandir", spy_scandir)

        first = build_skew.installed_versions(str(tmp_path))
        assert first == ["0.130.0"]
        assert invalidate_calls == 1
        assert scandir_calls >= 2

        # Second call with unchanged directory stamps hits cache with 0 rescans.
        scandir_before = scandir_calls
        second = build_skew.installed_versions(str(tmp_path))
        assert second == ["0.130.0"]
        assert invalidate_calls == 1
        assert scandir_calls == scandir_before

        # Installing a newer dist-info updates site-packages stat and busts cache.
        (site / "local_operator-0.130.1.dist-info").mkdir()
        st = os.stat(site)
        os.utime(site, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        third = build_skew.installed_versions(str(tmp_path))
        assert third == ["0.130.0", "0.130.1"]
        assert invalidate_calls == 2
        assert scandir_calls > scandir_before
    finally:
        build_skew._reset_for_tests()


# ---------------------------------------------------------------------------
# Part 1.1 & 1.2: build_skew, voice summary_always, metadata refresh, wake/
# monitor re-arm all run AFTER admitted.set_result(None) before _loop.run()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_send_admission_resolves_before_non_admission_turn_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.voice import summary_note

    stream = _ScriptedStream(
        [[StreamTextDelta(delta="hello back"), StreamEndEvent(stop_reason="stop")]]
    )
    session = _make_session(tmp_path, stream, monkeypatch)
    loop_thread = threading.get_ident()
    admitted: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    events: dict[str, dict[str, Any]] = {}

    def spy_skew(prefix: str | None = None) -> str | None:
        events["build_skew"] = {
            "admitted_done": admitted.done(),
            "off_loop": threading.get_ident() != loop_thread,
        }
        return "[session incident] test skew notice"

    def spy_summary_always(_config_dir: Any) -> bool:
        events["summary_always"] = {
            "admitted_done": admitted.done(),
            "off_loop": threading.get_ident() != loop_thread,
        }
        return True

    real_refresh = session._refresh_context_metadata

    async def spy_refresh() -> None:
        events["refresh_metadata"] = {"admitted_done": admitted.done()}
        await real_refresh()

    real_wake_pump = session._wake.pump

    async def spy_wake_pump() -> None:
        events["wake_pump"] = {"admitted_done": admitted.done()}
        await real_wake_pump()

    real_monitors_pump = session._monitors.pump

    async def spy_monitors_pump() -> None:
        events["monitors_pump"] = {"admitted_done": admitted.done()}
        await real_monitors_pump()

    monkeypatch.setattr(build_skew, "check_install_skew", spy_skew)
    monkeypatch.setattr(summary_note, "summary_always_enabled", spy_summary_always)
    monkeypatch.setattr(session, "_refresh_context_metadata", spy_refresh)
    monkeypatch.setattr(session._wake, "pump", spy_wake_pump)
    monkeypatch.setattr(session._monitors, "pump", spy_monitors_pump)
    session._wake.needs_rearm = True
    session._monitors.needs_rearm = True

    try:
        await session.prompt("hi there", admitted=admitted)
        assert admitted.done()
        assert events["build_skew"] == {"admitted_done": True, "off_loop": True}
        assert events["summary_always"] == {"admitted_done": True, "off_loop": True}
        assert events["refresh_metadata"] == {"admitted_done": True}
        assert events["wake_pump"] == {"admitted_done": True}
        assert events["monitors_pump"] == {"admitted_done": True}

        # Provider request still received SUMMARY_ALWAYS_NOTE from deferred evaluation.
        assert stream.requests, "provider request never ran"
        sent_texts = [
            getattr(msg, "text", "") for msg in stream.requests[0].messages if hasattr(msg, "text")
        ]
        assert any(summary_note.SUMMARY_ALWAYS_NOTE in txt for txt in sent_texts)

        # Build skew incident was still journaled before provider completion.
        incident_texts = [
            str(entry.payload.get("details", {}).get("text", ""))
            for entry in session._transcript.iter_entries()
            if entry.type == "message"
        ]
        assert any("test skew notice" in txt for txt in incident_texts)

        # Voice note state disarms cleanly after the turn.
        assert session._voice_note_for is None
        assert session._voice_note_kind is None
        assert session._pending_voice_note_check is None
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# Part 1.3: Non-blocking coalesced _raise_reader on HTTP cold/busy spool
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cold_spool_does_not_block_on_slow_raise_reader_and_coalesces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    entered = threading.Event()
    release = threading.Event()
    exited = threading.Event()
    calls: list[tuple[Path, str, int]] = []
    loop_thread = threading.get_ident()

    def slow_raise(cfg: Path, sid: str) -> None:
        calls.append((Path(cfg), sid, threading.get_ident()))
        entered.set()
        release.wait(timeout=30.0)
        exited.set()

    monkeypatch.setattr(spooled_module, "_raise_reader", slow_raise)

    # 1. Cold first-prompt HTTP POST returns immediately while _raise_reader is blocked.
    app = FastAPI()
    app.include_router(desktop_sessions.router)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.state.config_manager = ConfigManager(config_dir=tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    session_id = await pool.create(str(workspace))

    async def noop_warm(self: Any) -> str:
        return "warming"

    from local_operator.server.utils.desktop_sessions import DesktopSessionBridge

    monkeypatch.setattr(DesktopSessionBridge, "warm", noop_warm)

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {TOKEN}"},
        ) as client:
            resp = await client.post(
                f"/v1/desktop/sessions/{session_id}/messages",
                json={"request_id": str(uuid.uuid4()), "text": "hello cold"},
            )
            assert resp.status_code == 200, resp.text
            assert resp.json()["result"]["status"] == "queued"
            # Deterministic proof: HTTP 200 returned while _raise_reader is still blocked.
            assert not release.is_set()
            assert not exited.is_set()
            assert await asyncio.to_thread(entered.wait, 5.0)
            assert not exited.is_set()
            assert calls[0][2] != loop_thread

            # 2. Multiple triggers while in flight coalesce to ONE trailing rerun.
            desktop_sessions._schedule_raise_spool_reader(tmp_path, "coalesced-1")
            desktop_sessions._schedule_raise_spool_reader(tmp_path, "coalesced-2")
            release.set()
            task = desktop_sessions._RAISE_READER_TASKS.get(str(tmp_path))
            if task is not None:
                await asyncio.wait_for(task, timeout=5.0)
            assert [sid for _, sid, _ in calls] == [session_id, "coalesced-2"]
            assert str(tmp_path) not in desktop_sessions._RAISE_READER_TASKS

            # 3. Exceptions in _raise_reader are swallowed cleanly without leaking task state.
            def failing_raise(_cfg: Path, _sid: str) -> None:
                raise RuntimeError("launchctl unavailable")

            monkeypatch.setattr(spooled_module, "_raise_reader", failing_raise)
            err_task = desktop_sessions._schedule_raise_spool_reader(tmp_path, "err-sid")
            assert err_task is not None
            await asyncio.wait_for(err_task, timeout=5.0)
            assert str(tmp_path) not in desktop_sessions._RAISE_READER_TASKS
    finally:
        release.set()
        for task in list(desktop_sessions._COLD_QUEUE_WARM_TASKS):
            task.cancel()
        if desktop_sessions._COLD_QUEUE_WARM_TASKS:
            await asyncio.gather(*desktop_sessions._COLD_QUEUE_WARM_TASKS, return_exceptions=True)
        for task in list(desktop_sessions._RAISE_READER_TASKS.values()):
            task.cancel()
        if desktop_sessions._RAISE_READER_TASKS:
            await asyncio.gather(
                *desktop_sessions._RAISE_READER_TASKS.values(), return_exceptions=True
            )
        await pool.close()


# ---------------------------------------------------------------------------
# Part 1.4: send stage telemetry in desktop-interactions.log
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prompt_annotates_send_stage_telemetry_for_cold_and_warm_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(interaction_timing, "log_dir", lambda: tmp_path)
    monkeypatch.setattr(spooled_module, "_raise_reader", lambda *_a: None)

    app = FastAPI()
    app.add_middleware(interaction_timing.InteractionTiming)
    app.include_router(desktop_sessions.router)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.state.config_manager = ConfigManager(config_dir=tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()

    from local_operator.server.utils.desktop_sessions import DesktopSessionBridge
    from local_operator.session.attached import AttachedSession

    async def noop_warm(self: Any) -> str:
        return "warming"

    monkeypatch.setattr(DesktopSessionBridge, "warm", noop_warm)

    cold_sid = await pool.create(str(workspace))
    warm_sid = await pool.create(str(workspace))
    # Give warm_sid an existing transcript row so it takes direct admission.
    await Transcript(tmp_path / "sessions" / warm_sid).append_message(
        Message.user("prior", id="prior-1")
    )

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {TOKEN}"},
        ) as client:
            r_cold = await client.post(
                f"/v1/desktop/sessions/{cold_sid}/messages",
                json={"request_id": str(uuid.uuid4()), "text": "first cold"},
            )
            assert r_cold.status_code == 200, r_cold.text

            async def fake_admit(self: Any, text: str, **kw: Any) -> tuple[str, bool]:
                return ("admitted", False)

            monkeypatch.setattr(AttachedSession, "is_cold", property(lambda self: False))
            monkeypatch.setattr(AttachedSession, "owner_reachable", property(lambda self: True))
            monkeypatch.setattr(AttachedSession, "admit_prompt", fake_admit)
            r_warm = await client.post(
                f"/v1/desktop/sessions/{warm_sid}/messages",
                json={"request_id": str(uuid.uuid4()), "text": "follow up warm"},
            )
            assert r_warm.status_code == 200, r_warm.text

        await interaction_timing.flush()
        rows = [
            json.loads(line)
            for line in (tmp_path / interaction_timing.LOG_NAME).read_text().splitlines()
        ]
        send_rows = [row for row in rows if row.get("op") == "send"]
        assert len(send_rows) == 2
        cold_row, warm_row = send_rows
        assert cold_row["status"] == 200
        assert cold_row["session"] == cold_sid
        assert cold_row["cold_queued"] == 1
        for key in ("receipt_ms", "acquire_ms", "admit_ms"):
            assert isinstance(cold_row[key], (int, float)) and cold_row[key] >= 0.0

        assert warm_row["status"] == 200
        assert warm_row["session"] == warm_sid
        assert warm_row["cold_queued"] == 0
        for key in ("receipt_ms", "acquire_ms", "admit_ms"):
            assert isinstance(warm_row[key], (int, float)) and warm_row[key] >= 0.0
    finally:
        for task in list(desktop_sessions._COLD_QUEUE_WARM_TASKS):
            task.cancel()
        if desktop_sessions._COLD_QUEUE_WARM_TASKS:
            await asyncio.gather(*desktop_sessions._COLD_QUEUE_WARM_TASKS, return_exceptions=True)
        for task in list(desktop_sessions._RAISE_READER_TASKS.values()):
            task.cancel()
        if desktop_sessions._RAISE_READER_TASKS:
            await asyncio.gather(
                *desktop_sessions._RAISE_READER_TASKS.values(), return_exceptions=True
            )
        await pool.close()


# ---------------------------------------------------------------------------
# Part 2.1 & 2.2: Mobile daemon reaps dead entries/dial tasks and skips
# durable folds when 0 phones are watching
# ---------------------------------------------------------------------------


def _record(session_id: str, pid: int, *, started_at: float = 100.0) -> SessionRecord:
    return SessionRecord(
        pid=pid,
        kind="tui",
        session_id=session_id,
        conversation_name=session_id,
        cwd="/tmp",
        model_label="model",
        control_port=4100 + (pid % 1000),
        control_key=f"key-{pid}-{started_at}",
        started_at=started_at,
    )


class _DummyWriter:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_mobile_scan_reaps_dead_entries_and_gates_durable_fold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "cfg"
    for sid in ("stale-unwatched", "vanished-unwatched", "stale-watched", "replaced-sid"):
        d = cfg / "sessions" / sid
        d.mkdir(parents=True)
        await Transcript(d).append_message(Message.user(f"hello {sid}", id=f"u-{sid}"))
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    fold_calls: list[str] = []
    real_durable_proj = mobile_daemon_module._durable_projection

    def spy_durable_proj(session_id: str, **kwargs: Any) -> Any:
        fold_calls.append(session_id)
        return real_durable_proj(session_id, **kwargs)

    monkeypatch.setattr(mobile_daemon_module, "_durable_projection", spy_durable_proj)

    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    daemon._attention_bootstrapped = True

    # Seed an unwatched stale session that also had cached live projection/dial task/writer.
    r_stale = _record("stale-unwatched", 2001)
    e_stale = SessionEntry(r_stale)
    stale_writer = _DummyWriter()
    e_stale.writer = cast(Any, stale_writer)
    e_stale.projection = SessionProjection(session_id="stale-unwatched", pid=2001, version=5)
    daemon.capture_subagent_details(e_stale.projection, record=r_stale)
    daemon.table.entries[2001] = e_stale
    done_task: asyncio.Task[None] = asyncio.create_task(asyncio.sleep(0))
    await done_task
    daemon._dial_tasks[2001] = done_task
    daemon._location_courier_nonces[2001] = (cast(Any, stale_writer), "nonce-2001")

    # Seed an unwatched vanished session.
    r_vanished = _record("vanished-unwatched", 2002)
    e_vanished = SessionEntry(r_vanished)
    e_vanished.writer = _DummyWriter()  # type: ignore[assignment]
    e_vanished.projection = SessionProjection(session_id="vanished-unwatched", pid=2002, version=3)
    daemon.capture_subagent_details(e_vanished.projection, record=r_vanished)
    daemon.table.entries[2002] = e_vanished
    pending_dial: asyncio.Task[None] = asyncio.create_task(asyncio.sleep(60))
    daemon._dial_tasks[2002] = pending_dial

    # Seed a watched stale session (active phone subscriber!).
    r_watched = _record("stale-watched", 2003)
    e_watched = SessionEntry(r_watched)
    daemon.table.entries[2003] = e_watched
    watched_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=4)
    daemon.table.session_subscribers["stale-watched"] = {watched_q}

    # Seed a replaced session: old PID 2004 dies while new PID 2005 is live.
    r_old = _record("replaced-sid", 2004, started_at=100.0)
    r_new = _record("replaced-sid", 2005, started_at=200.0)
    daemon.table.entries[2004] = SessionEntry(r_old)
    live_proj = SessionProjection(session_id="replaced-sid", pid=2005, version=2)
    daemon.capture_subagent_details(live_proj, record=r_new)

    monkeypatch.setattr(
        registry,
        "scan",
        lambda: [
            (r_stale, "stale"),
            (r_watched, "stale"),
            (r_old, "stale"),
            (r_new, "live"),
        ],
    )
    await daemon._scan_once()
    await asyncio.gather(pending_dial, return_exceptions=True)

    # Only the watched session folded its durable transcript on death!
    assert fold_calls == ["stale-watched"]
    frame = watched_q.get_nowait()
    assert frame["session_id"] == "stale-watched" and frame["ended"] is True

    # All dead PIDs are reaped from entries, dial_tasks, and nonces; only live 2005 remains.
    assert set(daemon.table.entries) == {2005}
    assert set(daemon._dial_tasks) == set()
    assert 2001 not in daemon._location_courier_nonces
    assert e_stale.projection is None and e_stale.writer is None and stale_writer.closed is True
    assert e_vanished.projection is None and e_vanished.writer is None
    assert pending_dial.cancelled()

    # Unwatched dead sessions released their cached projections and ledgers.
    assert "stale-unwatched" not in daemon.session_projections
    assert "vanished-unwatched" not in daemon.session_projections
    assert "stale-unwatched" not in daemon._projection_generations
    assert "vanished-unwatched" not in daemon._projection_generations

    # Ended receipts remain intact for list summaries and later reconnects.
    assert daemon.table.session_ended("stale-unwatched") is True
    assert daemon.table.session_ended("vanished-unwatched") is True
    assert daemon.table.session_ended("stale-watched") is True
    # Replaced session stayed live under PID 2005 and kept its live projection.
    assert daemon.table.session_ended("replaced-sid") is False
    assert "replaced-sid" in daemon.session_projections

    # A repeat scan seeing the same stale records does not recreate entries or re-fold.
    fold_calls.clear()
    await daemon._scan_once()
    assert fold_calls == []
    assert set(daemon.table.entries) == {2005}


# ---------------------------------------------------------------------------
# Part 2.3: _durable_projection skips eager todo_snapshot; detail loads lazily
# ---------------------------------------------------------------------------


def test_durable_projection_removes_eager_todo_snapshot_and_detail_stays_lazy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.tools import builtin as builtin_tools

    cfg = tmp_path / "cfg"
    root_sid = "112233445566"
    child_sid = "aabbccddeeff"
    root_dir = cfg / "sessions" / root_sid
    child_dir = cfg / "sessions" / child_sid
    root_dir.mkdir(parents=True)
    child_dir.mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    asyncio.run(Transcript(root_dir).append_message(Message.user("root", id="r1")))
    asyncio.run(Transcript(child_dir).append_message(Message.user("child", id="c1")))
    asyncio.run(
        Transcript(child_dir).append_custom(
            "todo_snapshot", {"items": [{"text": "Verify lazy detail", "status": "in_progress"}]}
        )
    )
    asyncio.run(
        Transcript(root_dir).append_custom(
            "subagent_roster",
            {
                "jobs": [{"id": "job-lazy", "status": "completed"}],
                "records": [
                    {
                        "job_id": "job-lazy",
                        "label": "Worker",
                        "outcome": "completed",
                        "session_dir": str(child_dir),
                    }
                ],
            },
        )
    )

    def forbidden_todo_snapshot(_sid: Any = None) -> list[Any]:
        raise AssertionError("todo_snapshot must not be called eagerly in _durable_projection")

    monkeypatch.setattr(builtin_tools, "todo_snapshot", forbidden_todo_snapshot)
    mobile_daemon_module._durable_fold_cache().invalidate_all()

    proj = mobile_daemon_module._durable_projection(root_sid)
    assert proj is not None
    assert len(proj.subagents) == 1
    assert isinstance(proj.subagents[0], SubagentRow)
    assert proj.subagents[0].todos == []

    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": "pw"})
        resp = client.get(f"/api/sessions/{root_sid}/agents/job-lazy")
        assert resp.status_code == 200
        todos = resp.json()["todos"]
        assert len(todos) == 1
        assert todos[0]["items"][0]["text"] == "Verify lazy detail"


# ---------------------------------------------------------------------------
# Part 2.4: Idle TTL eviction on DurableFoldCache + _scan_once sweep
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_durable_fold_cache_idle_ttl_eviction_and_scan_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d1 = tmp_path / "sessions" / "idle-1"
    d2 = tmp_path / "sessions" / "fresh-2"
    d1.mkdir(parents=True)
    d2.mkdir(parents=True)
    await Transcript(d1).append_message(Message.user("one", id="m1"))
    await Transcript(d2).append_message(Message.user("two", id="m2"))

    cache = DurableFoldCache(max_entries=8, idle_ttl_s=30.0)
    s1 = cache.load(d1)
    s2 = cache.load(d2)
    assert len(cache._states) == 2

    # Expire s1 only; s2 stays within TTL.
    s1.last_accessed = time.monotonic() - 60.0
    evicted = cache.sweep_idle()
    assert evicted == 1
    assert str(d1) not in cache._states
    assert str(d2) in cache._states

    # Reloading d1 rebuilds cleanly; opportunistic eviction on load() also works.
    s1_rebuilt = cache.load(d1)
    assert s1_rebuilt is not s1 and len(s1_rebuilt.history) == 1
    s2.last_accessed = time.monotonic() - 60.0
    _ = cache.load(d1)
    assert str(d2) not in cache._states

    # _scan_once sweeps idle entries from the module-level _DURABLE_FOLD_CACHE.
    s1_rebuilt.last_accessed = time.monotonic() - 60.0
    monkeypatch.setattr(mobile_daemon_module, "_DURABLE_FOLD_CACHE", cache)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: tmp_path)
    monkeypatch.setattr(registry, "scan", lambda: [])
    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    daemon._attention_bootstrapped = True
    await daemon._scan_once()
    assert len(cache._states) == 0


# ---------------------------------------------------------------------------
# Part 2.5: Mobile service pre-imports steady-state modules before freeze
# ---------------------------------------------------------------------------


def test_mobile_service_preimport_increases_freeze_count_in_fresh_subprocess() -> None:
    repo = Path(__file__).resolve().parents[3]
    baseline_out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import gc; "
                "from local_operator.mobile import service; "
                "from local_operator.gc_policy import freeze_startup_heap; "
                "freeze_startup_heap(); "
                "print(gc.get_freeze_count())"
            ),
        ],
        cwd=str(repo),
        text=True,
    ).strip()
    preimport_out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import gc, json, sys; "
                "from local_operator.mobile import service; "
                "from local_operator.gc_policy import freeze_startup_heap; "
                "service._preimport_steady_state_modules(); "
                "freeze_startup_heap(); "
                "required = ("
                "'httpx', 'pydantic', 'uvicorn', 'local_operator.session.attention', "
                "'local_operator.resume', 'local_operator.mobile.durable', "
                "'local_operator.mobile.projection', 'local_operator.mobile.push_worker'"
                "); "
                "print(json.dumps({'frozen': gc.get_freeze_count(), "
                "'loaded': [m for m in required if m in sys.modules]}))"
            ),
        ],
        cwd=str(repo),
        text=True,
    ).strip()
    baseline_frozen = int(baseline_out.splitlines()[-1])
    payload = json.loads(preimport_out.splitlines()[-1])
    assert len(payload["loaded"]) == 8
    assert payload["frozen"] - baseline_frozen >= 10_000


@pytest.mark.asyncio
async def test_mobile_service_amain_freezes_after_preimport_and_before_mutable_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import logging

    from local_operator import gc_policy, gil_tuning
    from local_operator.mobile import fdlimit, log_collapse, service

    order: list[str] = []

    monkeypatch.setattr(gil_tuning, "tune_interactive_switch_interval", lambda: None)
    monkeypatch.setattr(service, "configure_console_logging", lambda: None)
    monkeypatch.setattr(service, "quiet_wire_clients", lambda: None)
    monkeypatch.setattr(log_collapse, "install", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        fdlimit,
        "raise_soft_limit",
        lambda: {"before": 256, "soft": 256, "hard": 256},
    )
    monkeypatch.setattr(fdlimit, "record", lambda *_a, **_kw: None)
    monkeypatch.setattr(service, "load_password", lambda: "test-pw")
    monkeypatch.setattr(
        service,
        "_preimport_steady_state_modules",
        lambda: order.append("preimport"),
    )
    monkeypatch.setattr(
        gc_policy,
        "freeze_startup_heap",
        lambda **_kw: (order.append("freeze") or True),
    )

    class _StopAfterTable(RuntimeError):
        pass

    def spy_table() -> Any:
        order.append("table")
        raise _StopAfterTable

    monkeypatch.setattr(service, "SessionTable", spy_table)
    monkeypatch.setenv("LO_MOBILE_NO_DIAL", "1")
    push_logger = logging.getLogger("local_operator.mobile.push_worker")
    prev_push_level = push_logger.level
    try:
        with pytest.raises(_StopAfterTable):
            await service.amain(port=0)
    finally:
        push_logger.setLevel(prev_push_level)

    assert order == ["preimport", "freeze", "table"]


# ---------------------------------------------------------------------------
# Wave 1 Remediation Regressions (MAJOR-1, MINOR-1, MINOR-2, MINOR-4, NIT-2)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unwatched_death_preserves_ended_across_attention_bump_and_subagent_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-1: unwatched death -> later phone open -> unrelated AttentionStore bump
    or subagent detail/history re-capture must never flip U7 ``ended=True`` to ``False``."""
    from local_operator.session.attention import AttentionStore

    cfg = tmp_path / "cfg"
    root_sid = "aa1122334455"
    child_sid = "bb1122334455"
    other_sid = "cc1122334455"
    root_dir = cfg / "sessions" / root_sid
    child_dir = cfg / "sessions" / child_sid
    other_dir = cfg / "sessions" / other_sid
    root_dir.mkdir(parents=True)
    child_dir.mkdir(parents=True)
    other_dir.mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))

    await Transcript(root_dir).append_message(Message.user("root prompt", id="r-1"))
    await Transcript(child_dir).append_message(Message.user("child prompt", id="c-1"))
    await Transcript(root_dir).append_custom(
        "subagent_roster",
        {
            "jobs": [{"id": "job-u7", "status": "completed"}],
            "records": [
                {
                    "job_id": "job-u7",
                    "label": "Helper",
                    "outcome": "completed",
                    "session_dir": str(child_dir),
                }
            ],
        },
    )
    await Transcript(other_dir).append_message(Message.user("other", id="o-1"))
    mobile_daemon_module._durable_fold_cache().invalidate_all()

    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    daemon._attention_bootstrapped = True

    # 1. Unwatched session dies and is reaped without folding.
    dead_rec = _record(root_sid, 3101)
    dead_entry = SessionEntry(dead_rec)
    dead_entry.projection = SessionProjection(session_id=root_sid, pid=3101, version=7)
    daemon.capture_subagent_details(dead_entry.projection, record=dead_rec)
    daemon.table.entries[3101] = dead_entry
    monkeypatch.setattr(registry, "scan", lambda: [(dead_rec, "stale")])
    await daemon._scan_once()
    assert 3101 not in daemon.table.entries
    assert daemon.table.session_ended(root_sid) is True
    assert root_sid not in daemon.session_projections

    # 2. Phone opens/subscribes later (api_session_events seeds ended=True, terminal=False).
    phone_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=8)
    daemon.table.session_subscribers[root_sid] = {phone_q}
    seed = await daemon._capture_durable_projection(
        root_sid, ended=daemon.table.session_ended(root_sid)
    )
    assert seed is not None and seed.ended is True

    # 3. Unrelated conversation bumps global AttentionStore revision -> _scan_once repaints.
    monkeypatch.setattr(registry, "scan", lambda: [])
    AttentionStore().publish(f"session/{other_sid}", str(uuid.uuid4()), "result", "complete")
    await daemon._scan_once()
    pushed = phone_q.get_nowait()
    assert pushed["session_id"] == root_sid
    assert pushed["ended"] is True
    assert daemon.session_projections[root_sid].ended is True

    # 4. Evict subagent_details and hit both subagent detail and history routes ->
    #    default ended=None re-capture preserves session_projections[root_sid].ended=True.
    daemon.subagent_details.clear()
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": "pw"})
        r_detail = client.get(f"/api/sessions/{root_sid}/agents/job-u7")
        assert r_detail.status_code == 200
        assert daemon.session_projections[root_sid].ended is True

        daemon.subagent_details.clear()
        r_hist = client.get(f"/api/sessions/{root_sid}/agents/job-u7/history")
        assert r_hist.status_code == 200
        assert daemon.session_projections[root_sid].ended is True


@pytest.mark.asyncio
async def test_session_ended_false_when_live_entry_owns_session_and_phone_attach_clears(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MINOR-1: live non-ended entry overrides ended_sessions and phone attach clears it
    while reaping any reused-PID predecessor cleanly."""
    from local_operator.mobile import attach_client as attach_client_module

    daemon = MobileDaemon(port=0, password="pw", dial_registrants=True)
    sid = "dd1122334455"
    daemon.table.mark_session_ended(sid)
    assert daemon.table.session_ended(sid) is True

    # Live non-ended entry immediately reports session_ended=False even before clear().
    live_rec = _record(sid, 4101, started_at=200.0)
    daemon.table.entries[4101] = SessionEntry(live_rec)
    assert daemon.table.session_ended(sid) is False

    # Now simulate PID reuse on a phone-attached restart: stale predecessor at PID 4101
    # with an older control_key, nonce, writer, and ended receipt on sid.
    daemon.table.entries.clear()
    old_rec = _record(sid, 4101, started_at=100.0)
    old_entry = SessionEntry(old_rec)
    old_writer = _DummyWriter()
    old_entry.writer = cast(Any, old_writer)
    old_entry.ended = True
    daemon.table.entries[4101] = old_entry
    daemon._location_courier_nonces[4101] = (cast(Any, old_writer), "old-nonce")
    daemon.table.mark_session_ended(sid)
    daemon.table.session_subscribers[sid] = {asyncio.Queue(maxsize=4)}

    class _FakeAttachClient:
        def __init__(self, on_projection: Any, *_args: Any, **_kwargs: Any) -> None:
            self._on_projection = on_projection
            self.connected = False

        async def connect(self, _record: Any, _session_id: str) -> None:
            self.connected = True
            self._on_projection(SessionProjection(session_id=sid, pid=0, version=1))

        def close(self) -> None:
            self.connected = False

    monkeypatch.setattr(attach_client_module, "AttachClient", _FakeAttachClient)
    await daemon._connect_phone(live_rec)

    assert sid not in daemon.table.ended_sessions
    assert daemon.table.session_ended(sid) is False
    assert daemon.table.entries[4101].record.control_key == live_rec.control_key
    assert old_writer.closed is True
    assert 4101 not in daemon._location_courier_nonces


def test_durable_fold_cache_skips_evicting_locked_inflight_rebuild_and_refreshes_ttl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR-2: sweep_idle/get never evict an entry whose rebuild lock is held, and
    load() refreshes last_accessed before releasing the lock."""
    d = tmp_path / "sessions" / "inflight-1"
    d.mkdir(parents=True)
    asyncio.run(Transcript(d).append_message(Message.user("hello", id="m1")))

    cache = DurableFoldCache(max_entries=8, idle_ttl_s=1.0)
    state = cache.get(d)
    state.last_accessed = time.monotonic() - 120.0

    # While state.lock is held (simulating an in-flight rebuild), neither sweep_idle()
    # nor a concurrent get() may evict or replace the locked DurableFoldState.
    with state.lock:
        assert cache.sweep_idle() == 0
        assert str(d) in cache._states
        same_state = cache.get(d)
        assert same_state is state

    # Slow rebuild that exceeds idle_ttl_s refreshes last_accessed before returning.
    cache2 = DurableFoldCache(max_entries=8, idle_ttl_s=1.0)
    real_rebuild = cache2._rebuild

    def slow_rebuild(st: Any, path: Path, fp: Any) -> None:
        st.last_accessed = time.monotonic() - 120.0
        real_rebuild(st, path, fp)

    monkeypatch.setattr(cache2, "_rebuild", slow_rebuild)
    loaded = cache2.load(d)
    assert cache2.sweep_idle() == 0
    assert cache2._states.get(str(d)) is loaded


@pytest.mark.asyncio
async def test_raise_spool_reader_failure_still_drains_coalesced_trailing_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR-4: a failure on the in-flight _raise_reader attempt logs and still drains
    a coalesced trailing rerun queued while it was running."""
    entered = threading.Event()
    release = threading.Event()
    seen: list[str] = []

    def flaky_raise(_cfg: Path, sid: str) -> None:
        seen.append(sid)
        if len(seen) == 1:
            entered.set()
            release.wait(timeout=10.0)
            raise RuntimeError("transient launchctl error")

    monkeypatch.setattr(spooled_module, "_raise_reader", flaky_raise)
    try:
        task = desktop_sessions._schedule_raise_spool_reader(tmp_path, "first-fails")
        assert task is not None
        assert await asyncio.to_thread(entered.wait, 5.0)
        desktop_sessions._schedule_raise_spool_reader(tmp_path, "trailing-succeeds")
        release.set()
        await asyncio.wait_for(task, timeout=5.0)
        assert seen == ["first-fails", "trailing-succeeds"]
        assert str(tmp_path) not in desktop_sessions._RAISE_READER_TASKS
    finally:
        release.set()
        for t in list(desktop_sessions._RAISE_READER_TASKS.values()):
            t.cancel()
        if desktop_sessions._RAISE_READER_TASKS:
            await asyncio.gather(
                *desktop_sessions._RAISE_READER_TASKS.values(), return_exceptions=True
            )


def test_build_skew_transient_scandir_error_does_not_poison_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NIT-2: transient OSError while scanning site-packages must not cache an empty list."""
    build_skew._reset_for_tests()
    try:
        site = tmp_path / "lib" / "python3.14" / "site-packages"
        (site / "local_operator-0.131.0.dist-info").mkdir(parents=True)

        real_scandir = os.scandir
        failed_once = False

        def flaky_scandir(path: Any = ".") -> Any:
            nonlocal failed_once
            if str(path) == str(site) and not failed_once:
                failed_once = True
                raise OSError("transient busy dir")
            return real_scandir(path)

        monkeypatch.setattr(os, "scandir", flaky_scandir)
        assert build_skew.installed_versions(str(tmp_path)) == []
        assert str(tmp_path) not in build_skew._INSTALLED_CACHE
        assert build_skew.installed_versions(str(tmp_path)) == ["0.131.0"]
        assert str(tmp_path) in build_skew._INSTALLED_CACHE
    finally:
        build_skew._reset_for_tests()
