"""The remote-files budget read and the precache pass must not stall the loop.

Regression for the serve loop stall in ``logs/serve-stall-89379.log``: the desktop
catalogue poll (``list_sessions`` -> ``precache.observe``) re-read and re-parsed
``config.yml`` on the event loop for EVERY poll, and every Files-panel request
(``opened_session``) did the same. The read + YAML parse measured 1.4-15 ms on a
loaded host. The fix keeps the key LIVE (a config edit is seen by the next pass)
by stamping the parsed value with the config file's ``(mtime_ns, ctime_ns, size,
inode)``, reads it once per pass, and does that read off the event loop; a
precache pass also scans the cache directory ONCE, then advances by what it
lands, instead of re-scanning per candidate.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

import local_operator.yaml_io as yaml_io
from local_operator.remote_files import cache as remote_cache
from local_operator.remote_files import fetch as remote_fetch
from local_operator.remote_files import precache


@pytest.fixture(autouse=True)
def _fresh_budget_cache() -> Iterator[None]:
    remote_cache._BUDGET_CACHE.clear()  # noqa: SLF001
    yield
    remote_cache._BUDGET_CACHE.clear()  # noqa: SLF001


def _count_parses(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    parses: list[str] = []
    real = yaml_io.yaml_safe_load

    def counting(stream: Any) -> Any:
        parses.append("parse")
        return real(stream)

    monkeypatch.setattr(yaml_io, "yaml_safe_load", counting)
    return parses


def _write_config(root: Path, budget: int) -> Path:
    path = root / "config.yml"
    path.write_text(f"desktop:\n  remote_files_cache_bytes: {budget}\n")
    return path


def _row(sid: str = "1" * 12, **overrides: Any) -> dict[str, Any]:
    return {
        "id": sid,
        "mtime": time.time(),
        "locality": "remote",
        "reachable": True,
        "archived": False,
        "owner_device": "d_owner",
        **overrides,
    }


def test_a_config_state_is_parsed_once_and_an_edit_is_live_by_the_next_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parses = _count_parses(monkeypatch)
    _write_config(tmp_path, 1234)
    assert remote_cache.fresh_budget(tmp_path) is None, "nothing parsed yet"
    for _ in range(5):
        assert remote_cache.configured_budget(tmp_path) == 1234
    assert len(parses) == 1, "the same config state was re-parsed on every call"
    assert remote_cache.fresh_budget(tmp_path) == 1234, "a stat answers a parsed state"
    path = _write_config(tmp_path, 4321)
    info = path.stat()
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 2_000_000_000))
    assert remote_cache.fresh_budget(tmp_path) is None, "an edit moves the stamp"
    assert remote_cache.configured_budget(tmp_path) == 4321, "an edit is live by the next pass"
    assert len(parses) == 2


def test_a_missing_or_broken_config_reads_as_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parses = _count_parses(monkeypatch)
    assert remote_cache.fresh_budget(tmp_path) == remote_cache.REMOTE_FILES_CACHE_BYTES
    assert remote_cache.configured_budget(tmp_path) == remote_cache.REMOTE_FILES_CACHE_BYTES
    assert parses == [], "a missing config needs no parse"
    (tmp_path / "config.yml").write_text("desktop: [not, a, mapping\n")
    assert remote_cache.configured_budget(tmp_path) == remote_cache.REMOTE_FILES_CACHE_BYTES
    assert remote_cache.configured_budget(tmp_path) == remote_cache.REMOTE_FILES_CACHE_BYTES
    assert len(parses) == 1, "a broken config is parsed once per config state"


@pytest.mark.asyncio
async def test_observe_reads_the_budget_once_per_pass_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_config(tmp_path, 1 << 30)
    worker = precache.Precacher(tmp_path)
    queued: list[str] = []
    worker._enqueue = lambda row: queued.append(row["id"])  # type: ignore[method-assign]
    loop_thread = threading.get_ident()
    reads: list[int] = []
    real_budget = remote_cache.configured_budget

    def counting_budget(root: Path) -> int:
        reads.append(threading.get_ident())
        return real_budget(root)

    monkeypatch.setattr(remote_cache, "configured_budget", counting_budget)
    rows = [_row(f"{i:012x}", mtime=time.time() - i) for i in range(20)]
    await worker.observe(rows)
    assert len(reads) == 1, "one budget read per catalogue pass, not per row"
    assert reads[0] != loop_thread, "the budget read ran on the event loop"
    assert len(queued) == precache.MAX_SESSIONS
    queued.clear()
    await worker.observe(rows)  # same config state: a stat, no re-read
    assert len(reads) == 1


@pytest.mark.asyncio
async def test_a_slow_budget_read_does_not_block_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A config read that takes 50+ ms leaves the loop turning (route awaits it)."""
    _write_config(tmp_path, 1 << 30)
    worker = precache.Precacher(tmp_path)
    worker._enqueue = lambda row: None  # type: ignore[method-assign]
    release = threading.Event()
    real_budget = remote_cache.configured_budget

    def slow_budget(root: Path) -> int:
        release.wait(1.0)
        return real_budget(root)

    monkeypatch.setattr(remote_cache, "configured_budget", slow_budget)
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while not release.is_set():
            ticks += 1
            await asyncio.sleep(0.005)

    task = asyncio.create_task(ticker())
    try:
        observed = asyncio.create_task(worker.observe([_row("a" * 12)]))
        await asyncio.sleep(0.05)
        kept_turning = ticks
        release.set()
        await asyncio.wait_for(observed, 2.0)
    finally:
        release.set()
        task.cancel()
    assert kept_turning >= 3, "the event loop stalled while the budget was being read"


@pytest.mark.asyncio
async def test_a_gated_files_request_does_no_budget_read_and_a_new_pass_reads_it_off_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_config(tmp_path, 1 << 30)
    worker = precache.Precacher(tmp_path)
    worker._enqueue = lambda row: None  # type: ignore[method-assign]
    loop_thread = threading.get_ident()
    reads: list[int] = []
    real_budget = remote_cache.configured_budget

    def counting_budget(root: Path) -> int:
        reads.append(threading.get_ident())
        return real_budget(root)

    monkeypatch.setattr(remote_cache, "configured_budget", counting_budget)
    row = _row()
    await worker.opened_session(row["id"], row)
    assert len(reads) == 1
    assert reads[0] != loop_thread, "every Files-panel request used to parse YAML on the loop"
    worker.passes[row["id"]] = (time.monotonic(), row["mtime"])
    for _ in range(12):
        await worker.opened_session(row["id"], row)
    assert len(reads) == 1, "a request the rescan gate turns away does no config read"


def _wire_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, budget: int, count: int, size: int
) -> tuple[precache.Precacher, list[int]]:
    """A ``prepare`` pass with ``count`` readable attachment candidates, no mesh."""
    _write_config(tmp_path, budget)
    worker = precache.Precacher(tmp_path)
    cache_dir = remote_cache.cache_root(tmp_path)
    cache_dir.mkdir(parents=True)
    candidates = [("c" * 12, {"attachment": f"{i:032x}"}, f"{i:032x}", size) for i in range(count)]

    async def candidates_for(_row: dict[str, Any]) -> list[tuple[str, dict[str, str], str, int]]:
        return candidates

    class _Blob:
        def __init__(self, path: Path) -> None:
            self.path = path

    async def fake_fetch(root: Path, **kwargs: Any) -> Any:
        path = cache_dir / f"{kwargs['key']}.bin"
        path.write_bytes(b"x" * size)
        return _Blob(path)

    scans: list[int] = []
    real_total = remote_cache.total_bytes

    def counting_total(root: Path) -> int:
        scans.append(1)
        return real_total(root)

    monkeypatch.setattr(remote_cache, "lookup", lambda *_a, **_k: None)
    monkeypatch.setattr(remote_cache, "total_bytes", counting_total)
    monkeypatch.setattr(remote_fetch, "fetch", fake_fetch)
    worker.candidates = candidates_for  # type: ignore[method-assign]
    return worker, scans


@pytest.mark.asyncio
async def test_a_prepare_pass_reads_the_budget_once_and_scans_the_cache_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parses = _count_parses(monkeypatch)
    worker, scans = _wire_pass(tmp_path, monkeypatch, budget=10_000_000, count=5, size=1000)
    landed = await worker.prepare(_row("b" * 12))
    assert landed == 5000
    assert len(parses) == 1, "the budget was re-parsed inside the pass"
    assert len(scans) == 1, "the cache directory was re-scanned per candidate"


@pytest.mark.asyncio
async def test_a_pass_stops_once_what_it_landed_fills_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The running total replaces the per-candidate rescan without loosening the cap."""
    worker, scans = _wire_pass(tmp_path, monkeypatch, budget=2500, count=5, size=1000)
    landed = await worker.prepare(_row("c" * 12))
    assert landed == 2000
    assert len(scans) == 1


@pytest.mark.asyncio
async def test_the_desktop_list_and_files_paths_await_their_budget_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real ``DesktopSessions`` helpers: one budget read per pass, never on the loop."""
    from local_operator.server.utils import desktop_mesh
    from local_operator.server.utils.desktop_sessions import DesktopSessions
    from local_operator.session import remote_open

    _write_config(tmp_path, 0)  # budget 0: the pass reads it and stops (no mesh)
    pool = DesktopSessions(tmp_path)
    loop_thread = threading.get_ident()
    reads: list[int] = []
    real_budget = remote_cache.configured_budget

    def counting_budget(root: Path) -> int:
        reads.append(threading.get_ident())
        return real_budget(root)

    monkeypatch.setattr(remote_cache, "configured_budget", counting_budget)
    row = _row("a" * 12, mtime=time.time())
    monkeypatch.setattr(desktop_mesh, "has_any_network", lambda _root: True)
    monkeypatch.setattr(desktop_mesh, "remote_session_rows", lambda _root, **_kw: [row])

    async def warm() -> None:
        return None

    monkeypatch.setattr(pool._peer_refresher, "ensure_warm", warm)  # noqa: SLF001
    try:
        await pool.list(limit=50, include_peers=True)
        assert len(reads) == 1, "the catalogue poll reads the budget once"
        assert reads[0] != loop_thread, "the catalogue poll read the budget on the loop"

        remote = SimpleNamespace(
            mtime=row["mtime"],
            archived=False,
            owner_device=row["owner_device"],
            owner_device_name="B",
        )
        monkeypatch.setattr(remote_open, "remote_row_and_silence", lambda _sid, _root: (remote, ()))
        kind, directory = await pool.files_target("a" * 12)
        assert kind == "peer" and directory is None
        assert len(reads) == 1, "a stat-stamped config is not re-read by the next pass"
        path = _write_config(tmp_path, 5)  # an edit: the next pass reads it, off the loop
        info = path.stat()
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 2_000_000_000))
        kind, directory = await pool.files_target("a" * 12)
        assert kind == "peer" and directory is None
        assert len(reads) == 2, "an edited config is read once, by the next pass"
        assert reads[1] != loop_thread, "the refreshed budget read ran on the loop"
    finally:
        await pool.close()
