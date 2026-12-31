"""Cold first-open fast paths: synchronous locate and prewarmed first paint.

Live post-move first opens showed ``locate_ms`` 226-506 and ``history_read_ms``
331-461 on an idle host, both cold-only (warm opens were ~0.1 ms). These cases
pin the two retained fixes:

* a marker-present local lookup is answered synchronously (``_locate_fast``)
  with a stat-witness memo, so the cold path starts no off-loop flight and pays
  no loop-scheduling hop; markerless/checkpoint sessions still use the shared
  off-loop flight;
* a facade prewarm (the serve-move handoff) also warms its first-paint page in
  ``condensed_page_cache`` so the click's history stage is a cache hit instead
  of a journal read, and the warm probe arms no untracked background work;
* the overlapped cwd-unconfirmed probe is joined by every concurrent acquirer
  and retried after a failed probe.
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
    # The desktop's real inline-UI open shape (main relay + dev proxy): the two
    # capability flags ride with inline_ui, and the route resolves each against
    # the bridge capability before the history read.
    "inline_ui_provider_login": True,
    "inline_ui_image_grid": True,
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
        frontend_state=FrontendSessionState(session_id=sid, epoch="e-test", cwd=str(root or ".")),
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
    (directory / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(cwd or root)}))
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
    assert pool._locate_fast(SID) is None
    await pool.close()


async def test_fast_locate_memo_invalidates_on_origin_backfill(tmp_path: Path) -> None:
    from local_operator.resume import ORIGIN_NAME, ORIGIN_SUBAGENT

    pool = module.DesktopSessions(tmp_path)
    directory = tmp_path / "sessions" / SID
    directory.mkdir(parents=True)
    (directory / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(tmp_path)}))
    assert pool._locate_fast(SID) is not None
    assert pool._locate_fast(SID) is not None
    # ``mark_session_origin`` preserves the directory mtime by design, so the
    # witness must include the origin sidecar's own stat and the door must be
    # asked before the memo: a cached admissible locate must not outlive the
    # backfill that makes the session a subagent one (refused by the door).
    (directory / ORIGIN_NAME).write_text(json.dumps({"origin": ORIGIN_SUBAGENT}))
    assert pool._locate_fast(SID) is None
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
    readers: list[Any] = []
    real_history = module.DesktopSessionBridge.history

    async def observe_history(self: Any, *args: Any, **kwargs: Any) -> Any:
        readers.append(self)
        return await real_history(self, *args, **kwargs)

    monkeypatch.setattr(module.DesktopSessionBridge, "history", observe_history)
    pool = module.DesktopSessions(tmp_path)
    try:
        assert await pool.prewarm_facade(SID) is True
        warm = pool.warm_open_history(SID)
        assert warm is not None
        await asyncio.gather(warm)
        assert len(reads) == 1
        assert readers and all(
            reader is pool.bridges[SID] for reader in readers
        ), "the warm read must run on the door-handed warm bridge, not a probe"
        timing = module.OpenFrameTiming(time.monotonic())
        async with pool.session(
            SID, read=True, allow_draft=True, interactive_open=True, timing=timing
        ) as bridge:
            frame = await bridge.snapshot(open_timing=timing, **_SHAPE)
            assert frame["payload"]["history"]["entries"]
            assert len(reads) == 1, "the prewarmed page was reused"
            assert timing.history_s is not None and timing.history_s >= 0
            assert timing.history_worker_s is None, "the worker did not run on the cache hit"
            assert timing.history_read_s is None
            assert timing.history_size_s is None
            assert condensed_page_cache().hits >= 1
    finally:
        await pool.close()


async def test_warm_open_history_warms_the_desktop_open_shape_so_the_click_is_a_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix C (0.136.7 live receipt): the warm's request key equals the click's.

    The desktop opens with ``inline_ui_provider_login=1`` and
    ``inline_ui_image_grid=1``; the route resolves each through the bridge
    capability before the history read. The warm must resolve the same two
    through the same property -- a warm that omitted them filled the cache under
    a key the click never asks for (live: history_worker_ms 415.6 vs a hit).
    """
    await _seed(tmp_path)
    _install_cold_facade(monkeypatch, tmp_path, SID)
    warm_kwargs: list[dict[str, Any]] = []
    real_history = module.DesktopSessionBridge.history

    async def spy_history(self: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("inline_ui"):
            warm_kwargs.append(dict(kwargs))
        return await real_history(self, *args, **kwargs)

    monkeypatch.setattr(module.DesktopSessionBridge, "history", spy_history)
    reads: list[float] = []
    real_read = module._read_condensed_sized

    def counting(directory: Any, **kwargs: Any) -> Any:
        reads.append(time.monotonic())
        return real_read(directory, **kwargs)

    monkeypatch.setattr(module, "_read_condensed_sized", counting)
    pool = module.DesktopSessions(tmp_path)
    try:
        assert await pool.prewarm_facade(SID) is True
        warm = pool.warm_open_history(SID)
        assert warm is not None
        await asyncio.gather(warm)
        assert len(warm_kwargs) == 1
        assert warm_kwargs[0]["inline_ui_provider_login"] is True
        assert warm_kwargs[0]["inline_ui_image_grid"] is True
        assert len(reads) == 1, "the warm itself ran the worker once"
        timing = module.OpenFrameTiming(time.monotonic())
        async with pool.session(
            SID, read=True, allow_draft=True, interactive_open=True, timing=timing
        ) as bridge:
            # Negative control: the OLD warm shape (no capability flags) does
            # NOT match the warmed key and pays a worker read.
            old_shape = {
                k: v
                for k, v in _SHAPE.items()
                if k not in ("inline_ui_provider_login", "inline_ui_image_grid")
            }
            await bridge.history(limit=None, snapshot_budget=True, **old_shape)
            assert len(reads) == 2, "the flag-less shape is a different request key"
            # The click's real shape: the route resolves both capabilities from
            # this bridge -> the same key the warm filled -> a cache hit.
            click_shape = {
                **_SHAPE,
                "inline_ui_provider_login": bool(
                    1 and 1 and bridge.inline_ui_provider_login_capable
                ),
                "inline_ui_image_grid": bool(1 and 1 and bridge.inline_ui_image_grid_capable),
            }
            await bridge.history(limit=None, snapshot_budget=True, **click_shape)
            assert len(reads) == 2, "the desktop-shaped click reused the warm page"
    finally:
        await pool.close()


async def test_unconfirmed_probe_failure_keeps_the_doubt_for_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _seed(tmp_path)
    _install_cold_facade(monkeypatch, tmp_path, SID)
    pool = module.DesktopSessions(tmp_path)
    attempts: list[int] = []

    def flaky(*args: Any, **kwargs: Any) -> bool:
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("owner scan unavailable")
        return True

    monkeypatch.setattr(module, "_cwd_is_unconfirmed", flaky)
    try:
        with pytest.raises(RuntimeError, match="owner scan unavailable"):
            async with pool.session(SID, read=True, allow_draft=True, interactive_open=True):
                pass
        bridge = pool.bridges[SID]
        assert bridge._pending_unconfirmed_task is None
        assert bridge._unconfirmed_probe is not None, "the retry factory survived"
        assert bridge.cwd_unconfirmed is False
        async with pool.session(SID, read=True, allow_draft=True, interactive_open=True) as retried:
            assert retried is bridge
            assert retried.cwd_unconfirmed is True
            assert retried._pending_unconfirmed_task is None
            assert retried._unconfirmed_probe is None
        assert len(attempts) == 2
    finally:
        await pool.close()


async def test_every_acquirer_joins_one_unconfirmed_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _seed(tmp_path)
    _install_cold_facade(monkeypatch, tmp_path, SID)
    started = asyncio.Event()
    release = asyncio.Event()
    calls: list[int] = []

    def probe_value(*args: Any, **kwargs: Any) -> bool:
        calls.append(1)
        return True

    monkeypatch.setattr(module, "_cwd_is_unconfirmed", probe_value)

    async def parked_open_meta(executors: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:
        if fn is probe_value:
            calls.append(1)
            started.set()
            await release.wait()
            return True
        return fn(*args, **kwargs)

    monkeypatch.setattr(module, "run_open_meta", parked_open_meta)
    pool = module.DesktopSessions(tmp_path)

    async def use() -> Any:
        async with pool.session(SID, read=True, allow_draft=True, interactive_open=True) as b:
            return b

    try:
        first = asyncio.create_task(use())
        await asyncio.wait_for(started.wait(), 5)
        # Let the first acquirer park on the probe before the second starts:
        # without the doubt held on the bridge, the second returns immediately
        # with "confirmed" while the first is still waiting.
        await asyncio.sleep(0.2)
        second = asyncio.create_task(use())
        await asyncio.sleep(0.05)
        assert not second.done(), "the second acquirer must join the pending probe"
        release.set()
        b1, b2 = await asyncio.wait_for(asyncio.gather(first, second), 5)
        assert b1 is b2
        assert b1.cwd_unconfirmed is True
        assert len(calls) == 1, "one shared probe, not one per acquirer"
    finally:
        release.set()
        await pool.close()


async def test_close_cancels_an_inflight_history_warm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _seed(tmp_path)
    _install_cold_facade(monkeypatch, tmp_path, SID)
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def parked(self: Any, session_id: str, read_options: Any) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    original = module.DesktopSessions._warm_open_history_task
    module.DesktopSessions._warm_open_history_task = parked  # type: ignore[method-assign]
    pool = module.DesktopSessions(tmp_path)
    try:
        assert await pool.prewarm_facade(SID) is True
        task = pool.warm_open_history(SID)
        assert task is not None
        await asyncio.wait_for(started.wait(), 5)
        await pool.close()
        assert task.cancelled()
        assert cancelled.is_set()
    finally:
        module.DesktopSessions._warm_open_history_task = original  # type: ignore[method-assign]
