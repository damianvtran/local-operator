"""Cold first-open fast paths: synchronous locate, overlapped history prefetch.

Live post-move first opens showed ``locate_ms`` 226-506 and ``history_read_ms``
331-461 on an idle host, both cold-only (warm opens were ~0.1 ms). These cases
pin the two root-cause fixes:

* a marker-present local lookup is answered synchronously (``_locate_fast``)
  with a stat-witness memo, so the cold path starts no off-loop flight and pays
  no loop-scheduling hop; markerless/checkpoint sessions still use the shared
  off-loop flight;
* the open-frame history read is started before the bridge acquire (route
  prefetch) and joined by ``_condensed_history`` instead of running after it,
  and a facade prewarm warms the same page cache for its session.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.harness.types import Message, TextContent
from local_operator.server.utils import desktop_sessions as module
from local_operator.session.condensed_page_cache import condensed_page_cache
from local_operator.session.frontend_state import FrontendSessionState
from local_operator.session.transcript import Transcript

pytestmark = pytest.mark.asyncio

SID = "a1b2c3d4e5f6"

_SHAPE: dict[str, Any] = {
    "open_frame": True,
    "condensed": True,
    "display_mode": "by-turn",
    "journal_order": True,
    "supplements": True,
    "diff_bindings": True,
    "inline_ui": True,
}


def _remote(sid: str = SID, root: Path | None = None) -> Any:
    async def dispose() -> None:
        return None

    async def attach_existing(*args: Any, **kwargs: Any) -> bool:
        return False

    async def supplements_for(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {}

    return SimpleNamespace(
        is_cold=True,
        cold_reason="no-runtime",
        attaching=False,
        verified_at=None,
        dispose=dispose,
        attach_existing=attach_existing,
        set_refresh_callback=lambda callback: None,
        set_local_cwd_callback=lambda callback: None,
        subscribe=lambda callback: lambda: None,
        subscribe_frontend=lambda callback: SimpleNamespace(unsubscribe=lambda: None),
        supplements_for=supplements_for,
        _runtime_record=None,
        frontend_state=FrontendSessionState(
            session_id=sid, epoch="e-test", cwd=str(root or ".")
        ),
    )


async def _idle_attention(self: Any) -> None:
    await asyncio.Event().wait()


def _install_cold_facade(monkeypatch: pytest.MonkeyPatch, root: Path, sid: str) -> None:
    async def cold(*args: Any, **kwargs: Any) -> Any:
        return _remote(sid, root)

    async def birth(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    monkeypatch.setattr(module, "run_open_meta", _direct_open_meta)
    monkeypatch.setattr(module.DesktopSessionBridge, "_poll_attention", _idle_attention)
    # ``_cwd_is_unconfirmed`` runs through run_open_meta in acquire; in tests
    # with no run/mobile namespace it answers False, which the direct runner
    # preserves without the executor.
    assert root is not None and sid


async def _direct_open_meta(executors: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:
    return fn(*args, **kwargs)


async def _seed(root: Path, sid: str = SID, *, cwd: Path | None = None) -> Path:
    directory = root / "sessions" / sid
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "desktop.json").write_text(
        json.dumps({"version": 1, "cwd": str(cwd or root)})
    )
    await Transcript(directory).append_message(
        Message(role="user", content=[TextContent(text="hello cold open")])
    )
    return directory


async def test_marker_present_open_skips_the_locate_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _seed(tmp_path)
    _install_cold_facade(monkeypatch, tmp_path, SID)

    def boom(self: Any, sid: str, locate: Any) -> Any:
        raise AssertionError("marker-present locate must not start a flight")

    monkeypatch.setattr(module.DesktopSessions, "_locate_flight", boom)
    pool = module.DesktopSessions(tmp_path)
    timing = module.OpenFrameTiming(time.monotonic())
    try:
        async with pool.session(
            SID, read=True, allow_draft=True, interactive_open=True, timing=timing
        ) as bridge:
            assert bridge.cwd == str(tmp_path)
            assert timing.locate_s is not None
            assert timing.locate_s * 1000.0 < 50.0, timing.locate_s * 1000.0
            assert bridge._pending_unconfirmed_task is None, "probe settled in acquire"
    finally:
        await pool.close()


async def test_fast_locate_memo_invalidates_on_marker_change(tmp_path: Path) -> None:
    pool = module.DesktopSessions(tmp_path)
    directory = tmp_path / "sessions" / SID
    directory.mkdir(parents=True)
    marker = directory / "desktop.json"
    marker.write_text(json.dumps({"version": 1, "cwd": str(tmp_path / "first")}))
    located = pool._locate_fast(SID)
    assert isinstance(located, module._LocatedSession)
    assert located.cwd == str(tmp_path / "first")
    marker.write_text(json.dumps({"version": 1, "cwd": str(tmp_path / "second-longer")}))
    moved = pool._locate_fast(SID)
    assert isinstance(moved, module._LocatedSession)
    assert moved.cwd == str(tmp_path / "second-longer")
    marker.unlink()
    assert pool._locate_fast(SID) is module._LOCATE_SLOW


async def test_prefetched_open_history_is_joined_by_the_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _seed(tmp_path)
    _install_cold_facade(monkeypatch, tmp_path, SID)
    reads: list[float] = []
    real_read = module._read_condensed_sized

    def counting(directory: Any, **kwargs: Any) -> Any:
        reads.append(time.monotonic())
        return real_read(directory, **kwargs)

    monkeypatch.setattr(module, "_read_condensed_sized", counting)
    pool = module.DesktopSessions(tmp_path)
    timing = module.OpenFrameTiming(time.monotonic())
    try:
        pool.prefetch_cold_open_history(SID, timing, **_SHAPE)
        assert timing.history_prefetch is not None
        async with pool.session(
            SID, read=True, allow_draft=True, interactive_open=True, timing=timing
        ) as bridge:
            frame = await bridge.snapshot(open_timing=timing, **_SHAPE)
            entries = frame["payload"]["history"]["entries"]
            assert entries, "the warm of the first-paint page served the snapshot"
            assert len(reads) == 1, "snapshot joined the prefetch instead of re-reading"
            assert timing.history_read_s == 0.0
            assert timing.history_prefetch is None
    finally:
        await pool.close()


async def test_warm_open_history_fills_the_page_cache_for_a_prewarmed_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _seed(tmp_path)
    _install_cold_facade(monkeypatch, tmp_path, SID)
    reads: list[float] = []
    real_read = module._read_condensed_sized

    def counting(directory: Any, **kwargs: Any) -> Any:
        reads.append(time.monotonic())
        return real_read(directory, **kwargs)

    monkeypatch.setattr(module, "_read_condensed_sized", counting)
    pool = module.DesktopSessions(tmp_path)
    try:
        pool.warm_open_history(SID)
        warm = list(pool._history_warm_tasks)
        assert warm
        await asyncio.gather(*warm)
        assert len(reads) == 1
        timing = module.OpenFrameTiming(time.monotonic())
        async with pool.session(
            SID, read=True, allow_draft=True, interactive_open=True, timing=timing
        ) as bridge:
            frame = await bridge.snapshot(open_timing=timing, **_SHAPE)
            assert frame["payload"]["history"]["entries"]
            assert len(reads) == 1, "the prewarmed page was reused"
            assert timing.history_read_s == 0.0
            assert condensed_page_cache().hits >= 1
    finally:
        await pool.close()
