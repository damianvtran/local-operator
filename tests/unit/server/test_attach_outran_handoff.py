"""The read-attach out-run hint crosses a serve move in the prewarm handoff.

First switch after a 0.136.27 serve move (01:15:41 EST, session 1eac3a2a4202)
logged ``gate_wait_ms 81.0`` = 50 ms ``READ_FIRST_FRAME_GRACE_S`` + 31 ms loop
wake with ``attach_landed 0``: the adaptive ledger
(``DesktopSessionBridge._read_attach_outran_until``) starts empty in the new
image, so the first open re-pays the grace the leaving image had already
learned to skip (65/68 slow opens never land). The leaving image now writes its
remaining quiet window (bounded by ``ADAPTIVE_ATTACH_GRACE_QUIET_S``) into the
existing pid-scoped prewarm handoff record, and ``seed_prewarm_handoff`` arms
the arriving pool at consume so new local bridges inherit the deadline. A
missing, malformed or legacy hint reads as ``0.0`` — no arm, full grace, the
behaviour before this carry existed.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from local_operator.server import reload as serve_reload
from local_operator.server.routes import desktop_sessions as routes
from local_operator.server.utils import desktop_sessions as module

SID = "c977b809dbfe"


def _remote(attach: Any = None) -> Any:
    async def default_attach(*args: Any, **kwargs: Any) -> bool:
        return False

    async def dispose() -> None:
        return None

    return SimpleNamespace(
        is_cold=True,
        cold_reason="no-runtime",
        attaching=False,
        verified_at=None,
        dispose=dispose,
        attach_existing=attach or default_attach,
        set_refresh_callback=lambda callback: None,
        set_local_cwd_callback=lambda callback: None,
        subscribe=lambda callback: lambda: None,
        subscribe_frontend=lambda callback: SimpleNamespace(unsubscribe=lambda: None),
    )


async def _idle_attention(self: Any) -> None:
    await asyncio.Event().wait()


def _first_open_paints(pool: Any) -> None:
    pool.hold_interactive_open()()


class _AsyncioProxy:
    """Intercepts only ``module.asyncio.wait`` (the first-frame grace wait)."""

    def __init__(self, real_wait: Any, record: list[float]) -> None:
        self._real_wait = real_wait
        self.record = record

    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)

    async def wait(self, tasks: Any, *, timeout: float) -> Any:
        self.record.append(timeout)
        return await self._real_wait(tasks, timeout=0)


def test_the_handoff_writer_records_the_outran_window(tmp_path: Path) -> None:
    """The leaving image's hint lands in the marker and the durable record."""
    assert module.write_prewarm_handoff(tmp_path, [SID], read_attach_outran_s=12.5) == 1
    marker = json.loads(module.prewarm_handoff_path(tmp_path).read_text(encoding="utf-8"))
    assert marker["read_attach_outran_s"] == 12.5
    record = module._read_prewarm_handoff_record(tmp_path)
    assert record["written"]["read_attach_outran_s"] == 12.5

    # Clamped to the quiet window the adaptive ledger itself enforces.
    assert module.write_prewarm_handoff(tmp_path, [SID], read_attach_outran_s=900.0) == 1
    record = module._read_prewarm_handoff_record(tmp_path)
    assert record["written"]["read_attach_outran_s"] == module.ADAPTIVE_ATTACH_GRACE_QUIET_S

    # Unreadable values mean "no carry": the pre-existing behaviour.
    bad_values: tuple[Any, ...] = (float("nan"), float("inf"), -3.0, True, "12", None)
    for bad in bad_values:
        assert module.write_prewarm_handoff(tmp_path, [SID], read_attach_outran_s=bad) == 1
        record = module._read_prewarm_handoff_record(tmp_path)
        assert record["written"]["read_attach_outran_s"] == 0.0, bad


def test_a_consumed_handoff_exposes_the_carried_hint(tmp_path: Path) -> None:
    """Round-trip through the real marker/record write and consume."""
    assert module.write_prewarm_handoff(tmp_path, [SID], read_attach_outran_s=12.5) == 1
    assert module.consume_prewarm_handoff(tmp_path) == (SID,)
    assert module.handoff_read_attach_outran_s(tmp_path) == 12.5

    # A legacy marker (an older image, no hint field) reads as no carry.
    legacy = tmp_path / "legacy"
    path = module.prewarm_handoff_path(legacy)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"pid": os.getpid(), "written_at": time.time(), "ids": [SID]}),
        encoding="utf-8",
    )
    assert module.consume_prewarm_handoff(legacy) == (SID,)
    assert module.handoff_read_attach_outran_s(legacy) == 0.0

    # No record at all (ordinary boot, no move): no carry.
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    assert module.handoff_read_attach_outran_s(fresh) == 0.0


@pytest.mark.asyncio
async def test_the_leaving_pool_reports_its_longest_armed_quiet_window(tmp_path: Path) -> None:
    """Only local bridges' armed deadlines count; the peer envelope is ignored."""
    pool = module.DesktopSessions(tmp_path)
    try:
        now = time.monotonic()
        assert pool.prewarm_handoff_read_attach_outran_s() == 0.0
        pool.bridges["aaaa00000001"] = cast(
            "module.DesktopSessionBridge",
            SimpleNamespace(remote_row=None, _read_attach_outran_until=now + 10.0),
        )
        pool.bridges["aaaa00000002"] = cast(
            "module.DesktopSessionBridge",
            SimpleNamespace(remote_row=None, _read_attach_outran_until=now + 30.0),
        )
        pool.bridges["aaaa00000003"] = cast(
            "module.DesktopSessionBridge",
            SimpleNamespace(remote_row=SimpleNamespace(), _read_attach_outran_until=now + 40.0),
        )
        remaining = pool.prewarm_handoff_read_attach_outran_s()
        assert 25.0 < remaining <= 30.0, remaining
    finally:
        pool.bridges.clear()
        await pool.close()


def test_capture_move_handoff_writes_the_pools_outran_hint(tmp_path: Path) -> None:
    """The move handoff carries the leaving pool's hint; a legacy pool adds none."""

    class HintedPool:
        def prewarm_handoff_ids(self) -> tuple[str, ...]:
            return (SID,)

        def prewarm_handoff_read_attach_outran_s(self) -> float:
            return 14.0

    app = SimpleNamespace(
        state=SimpleNamespace(
            desktop_sessions=HintedPool(),
            config_manager=SimpleNamespace(config_dir=tmp_path),
        )
    )
    assert serve_reload.capture_move_handoff(app) is not None
    marker = json.loads(module.prewarm_handoff_path(tmp_path).read_text(encoding="utf-8"))
    assert marker["read_attach_outran_s"] == 14.0

    class LegacyPool:
        def prewarm_handoff_ids(self) -> tuple[str, ...]:
            return (SID,)

    legacy_dir = tmp_path / "legacy"
    app = SimpleNamespace(
        state=SimpleNamespace(
            desktop_sessions=LegacyPool(),
            config_manager=SimpleNamespace(config_dir=legacy_dir),
        )
    )
    assert serve_reload.capture_move_handoff(app) is not None
    marker = json.loads(module.prewarm_handoff_path(legacy_dir).read_text(encoding="utf-8"))
    assert marker["read_attach_outran_s"] == 0.0


async def _seedable_store(tmp_path: Path) -> str:
    seeder = module.DesktopSessions(tmp_path)
    try:
        return await seeder.create(str(tmp_path))
    finally:
        await seeder.close()


@pytest.mark.asyncio
async def test_seed_prewarm_handoff_arms_new_local_bridges_from_the_carried_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An outran hint at consume gives the moved image's first open grace 0."""

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    sid = await _seedable_store(tmp_path)

    pool = module.DesktopSessions(tmp_path)
    try:
        before = time.monotonic()
        assert pool.seed_prewarm_handoff([sid], read_attach_outran_s=20.0) == 1
        assert pool._carried_read_attach_outran_until > before
        async with pool.session(sid, control_only=True) as bridge:
            assert bridge._read_attach_outran_until > time.monotonic()
            assert bridge._read_attach_outran_until <= before + 20.0 + 0.5
        # A hint longer than the quiet window is clamped to it.
        pool.seed_prewarm_handoff([sid], read_attach_outran_s=900.0)
        assert (
            pool._carried_read_attach_outran_until
            <= time.monotonic() + module.ADAPTIVE_ATTACH_GRACE_QUIET_S
        )
        _first_open_paints(pool)
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_seed_without_an_outran_hint_leaves_the_ledger_disarmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing/false hint: first-open behaviour is unchanged (full grace)."""

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    sid = await _seedable_store(tmp_path)

    pool = module.DesktopSessions(tmp_path)
    try:
        assert pool.seed_prewarm_handoff([sid]) == 1
        assert pool._carried_read_attach_outran_until == 0.0
        async with pool.session(sid, control_only=True) as bridge:
            assert bridge._read_attach_outran_until == 0.0
        pool.seed_prewarm_handoff([sid], read_attach_outran_s=0.0)
        assert pool._carried_read_attach_outran_until == 0.0
        _first_open_paints(pool)
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_arm_boot_handoff_prewarm_arms_the_pool_from_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real boot consume path carries the record's hint into the pool."""
    builds: list[str] = []

    async def cold(session_id: str, *args: Any, **kwargs: Any) -> Any:
        builds.append(session_id)
        return _remote()

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    sid = await _seedable_store(tmp_path)
    assert module.write_prewarm_handoff(tmp_path, [sid], read_attach_outran_s=20.0) == 1

    app = SimpleNamespace(
        state=SimpleNamespace(config_manager=SimpleNamespace(config_dir=tmp_path), executors=None)
    )
    assert routes.arm_boot_handoff_prewarm(app) == (sid,)
    pool = app.state.desktop_sessions
    assert isinstance(pool, module.DesktopSessions)
    try:
        assert pool._carried_read_attach_outran_until > time.monotonic()
        _first_open_paints(pool)
        for _ in range(300):
            if builds and pool._prewarm_task is None and not pool._prewarm_candidates:
                break
            await asyncio.sleep(0.01)
        assert builds[:1] == [sid]
        assert pool.bridges[sid]._read_attach_outran_until > time.monotonic()
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_a_bridge_born_from_a_carried_hint_starts_its_read_attach_with_grace_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The inherited deadline selects grace 0 on the first local read open."""
    mirror = tmp_path / "sessions" / SID / ".session.pid"
    mirror.parent.mkdir(parents=True, exist_ok=True)
    mirror.write_text(str(os.getpid()), encoding="utf-8")
    gate = asyncio.Event()

    async def attach(**_: Any) -> bool:
        await gate.wait()
        return True

    remote = _remote(attach=attach)

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return remote

    async def birth(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(module, "run_open_meta", birth)
    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    bridge = module.DesktopSessionBridge(
        tmp_path, SID, str(tmp_path), read_attach_outran_until=time.monotonic() + 20.0
    )
    bridge.attention_task = asyncio.current_task()
    monkeypatch.setattr(type(bridge), "dwelling", property(lambda self: True))
    waits: list[float] = []
    monkeypatch.setattr(module, "asyncio", _AsyncioProxy(asyncio.wait, waits))
    try:
        acquired = await asyncio.wait_for(bridge.acquire(read=True), timeout=5.0)
        assert acquired is remote
        assert waits == [0.0], "a bridge born from a carried hint awaited the grace"
        task = bridge.read_attach_task
        assert task is not None and not task.done()
    finally:
        gate.set()
        task = bridge.read_attach_task
        if task is not None:
            await asyncio.wait_for(task, timeout=5.0)
        await bridge.release()
