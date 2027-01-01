"""Tests for Workstream 3b: persistent WAL DesktopReceipts.

Pins structural invariants:
1. One SQLite connect + one chmod across 20 sequential claim+finish cycles and reads.
2. Read-only probes (`recorded`, `recorded_fingerprint`) create zero files on absent stores.
3. Mid-process DB deletion or inode replacement cleanly drops the stale handle and reopens.
4. Idle persistent WAL connection never blocks `PRAGMA wal_checkpoint(TRUNCATE)` or sibling
   `DesktopReceipts` instances.
5. `close()` is idempotent and `app.py` lifespan teardown closes `app.state.desktop_receipts`
   unconditionally (even when another teardown step raises).
6. When wired to `ServerExecutors`, receipt writes run on the `interactive` (`lop-io-fast`) lane
   without blocking behind saturated background workers.
"""

from __future__ import annotations

import asyncio
import gc
import os
import sqlite3
import threading
import warnings
import weakref
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from local_operator.server.app import app, lifespan
from local_operator.server.utils import desktop_receipts as receipts_mod
from local_operator.server.utils.desktop_receipts import (
    DesktopReceipts,
    ReceiptConflict,
)
from local_operator.server.utils.executors import ServerExecutors, run_interactive
from tests.fd_probe import open_fds_on
from tests.unit.server.app_state import restored_app_state


@pytest.mark.asyncio
async def test_persistent_connection_opens_and_chmods_once_across_20_cycles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    connect_calls = 0
    chmod_calls = 0
    real_connect = sqlite3.connect
    real_chmod = os.chmod
    real_fchmod = getattr(os, "fchmod", None)

    def counted_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        nonlocal connect_calls
        connect_calls += 1
        return real_connect(*args, **kwargs)

    def counted_chmod(path: Any, mode: int, *args: Any, **kwargs: Any) -> None:
        nonlocal chmod_calls
        if Path(path) == receipts.path:
            chmod_calls += 1
        real_chmod(path, mode, *args, **kwargs)

    def counted_fchmod(fd: int, mode: int) -> None:
        nonlocal chmod_calls
        assert callable(real_fchmod)
        if receipts.path.exists():
            st_fd = os.fstat(fd)
            st_path = receipts.path.lstat()
            if (st_fd.st_dev, st_fd.st_ino) == (st_path.st_dev, st_path.st_ino):
                chmod_calls += 1
        real_fchmod(fd, mode)

    receipts = DesktopReceipts(tmp_path)
    monkeypatch.setattr(receipts_mod.sqlite3, "connect", counted_connect)
    monkeypatch.setattr(receipts_mod.os, "chmod", counted_chmod)
    if callable(real_fchmod):
        monkeypatch.setattr(receipts_mod.os, "fchmod", counted_fchmod)
    try:
        for i in range(20):

            async def op(idx: int = i) -> dict[str, Any]:
                return {"index": idx}

            result = await receipts.run(f"sess:req-{i}", {"n": i}, op)
            assert result == {"index": i}
            assert receipts.recorded(f"sess:req-{i}") is True
            assert receipts.recorded_fingerprint(f"sess:req-{i}") == DesktopReceipts.fingerprint(
                {"n": i}
            )
            replay = await receipts.run(f"sess:req-{i}", {"n": i}, op)
            assert replay == {"index": i, "replayed": True}

        assert (
            connect_calls == 1
        ), f"expected 1 sqlite3.connect across 20 cycles, got {connect_calls}"
        assert chmod_calls == 1, f"expected 1 chmod/fchmod across 20 cycles, got {chmod_calls}"
        assert receipts.path.stat().st_mode & 0o777 == 0o600
    finally:
        receipts.close()


def test_reads_on_absent_store_create_nothing_and_do_not_open_connection(tmp_path: Path) -> None:
    receipts = DesktopReceipts(tmp_path)
    try:
        assert receipts.recorded("missing:id") is False
        assert receipts.recorded_fingerprint("missing:id") is None
        assert receipts._conn is None
        assert list(tmp_path.iterdir()) == []
    finally:
        receipts.close()


@pytest.mark.asyncio
async def test_deletion_and_inode_replacement_reopen_cleanly(tmp_path: Path) -> None:
    receipts = DesktopReceipts(tmp_path)
    try:

        async def op_one() -> dict[str, Any]:
            return {"step": 1}

        assert await receipts.run("k:1", {"v": 1}, op_one) == {"step": 1}
        assert receipts._conn is not None
        first_key = receipts._conn_key
        assert first_key is not None

        # Delete DB (and any WAL/SHM sidecars) under the open handle.
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{receipts.path}{suffix}")
            if p.exists():
                p.unlink()

        # Read detects deletion, drops stale handle, and creates ZERO files.
        assert receipts.recorded("k:1") is False
        assert receipts._conn is None
        assert not receipts.path.exists()

        # Subsequent write transparently opens a fresh DB file and schema.
        async def op_two() -> dict[str, Any]:
            return {"step": 2}

        assert await receipts.run("k:2", {"v": 2}, op_two) == {"step": 2}
        assert receipts.recorded("k:2") is True
        assert receipts.recorded("k:1") is False

        # Atomically replace DB with a brand-new inode containing a different row.
        replacement_path = tmp_path / "replacement.db"
        with closing(sqlite3.connect(replacement_path)) as seed, seed:
            seed.execute(
                "CREATE TABLE receipts (id TEXT PRIMARY KEY, "
                "fingerprint TEXT NOT NULL, result TEXT)"
            )
            seed.execute(
                "INSERT INTO receipts VALUES (?, ?, ?)",
                ("k:3", DesktopReceipts.fingerprint({"v": 3}), '{"step": 3}'),
            )
        replacement_key = (os.stat(replacement_path).st_dev, os.stat(replacement_path).st_ino)
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{receipts.path}{suffix}")
            if sidecar.exists():
                sidecar.unlink()
        os.replace(replacement_path, receipts.path)

        # Read observes replacement inode without holding onto the stale handle.
        assert receipts.recorded("k:3") is True
        assert receipts.recorded("k:2") is False

        # Next write reopens onto the replacement inode cleanly.
        async def op_four() -> dict[str, Any]:
            return {"step": 4}

        assert await receipts.run("k:4", {"v": 4}, op_four) == {"step": 4}
        assert receipts._conn_key == replacement_key
        assert receipts.recorded("k:3") is True
        assert receipts.recorded("k:4") is True
    finally:
        receipts.close()


@pytest.mark.asyncio
async def test_idle_persistent_handle_does_not_block_wal_checkpoint_or_sibling_instance(
    tmp_path: Path,
) -> None:
    first = DesktopReceipts(tmp_path)
    second = DesktopReceipts(tmp_path)
    try:

        async def op_a() -> dict[str, Any]:
            return {"from": "first"}

        async def op_b() -> dict[str, Any]:
            return {"from": "second"}

        assert await first.run("a:1", {"x": 1}, op_a) == {"from": "first"}
        assert first.recorded("a:1") is True

        # While `first` holds its idle persistent WAL handle, a second handle
        # must be able to checkpoint WAL without busy contention AND commit writes.
        with closing(sqlite3.connect(first.path, timeout=5)) as probe:
            row = probe.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            assert row is not None and row[0] == 0, f"WAL checkpoint blocked: {row}"

        assert await second.run("b:1", {"x": 2}, op_b) == {"from": "second"}
        assert first.recorded("b:1") is True
        assert second.recorded("a:1") is True
        with pytest.raises(ReceiptConflict, match="different input"):
            await first.run("b:1", {"x": 999}, op_b)
    finally:
        first.close()
        second.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("sigil", ["?", "#"])
async def test_fresh_instance_read_only_probe_with_uri_delimiters(
    tmp_path: Path, sigil: str
) -> None:
    root = tmp_path / f"dir{sigil}suffix"
    writer = DesktopReceipts(root)
    reader = DesktopReceipts(root)
    try:
        assert reader.recorded("s:1") is False
        assert not writer.path.exists()

        async def op() -> dict[str, Any]:
            return {"ok": True}

        await writer.run("s:1", {"body": 1}, op)
        # Both the open-handle instance and a fresh read-only instance read the intended file.
        assert writer.recorded("s:1") is True
        assert reader.recorded("s:1") is True
        assert not (tmp_path / "dir").exists()
    finally:
        writer.close()
        reader.close()


@pytest.mark.asyncio
async def test_close_is_idempotent_and_lifespan_closes_receipts_even_on_teardown_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipts = DesktopReceipts(tmp_path / "idempotent")

    async def op() -> dict[str, Any]:
        return {"ok": True}

    await receipts.run("k:1", {"a": 1}, op)
    assert receipts._conn is not None
    receipts.close()
    assert receipts._conn is None
    receipts.close()  # idempotent second call
    # Re-usable cleanly if a caller writes again after close.
    assert (await receipts.run("k:1", {"a": 1}, op))["replayed"] is True
    receipts.close()

    # Normal lifespan teardown closes app.state.desktop_receipts.
    cfg = tmp_path / ".local-operator"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    with restored_app_state(app):
        with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
            planted = DesktopReceipts(cfg)
            portal = client.portal
            assert portal is not None
            portal.call(planted.run, "life:1", {"n": 1}, op)
            assert planted._conn is not None
            app.state.desktop_receipts = planted
        assert planted._conn is None
        assert getattr(app.state, "desktop_receipts", None) is None

    # Teardown error path: finally: STILL closes app.state.desktop_receipts.
    async def boom() -> None:
        raise RuntimeError("teardown boom")

    with restored_app_state(app):
        planted_err = DesktopReceipts(cfg / "err")
        with pytest.raises(RuntimeError, match="teardown boom"):
            async with lifespan(app):
                await planted_err.run("life:2", {"n": 2}, op)
                assert planted_err._conn is not None
                app.state.desktop_receipts = planted_err
                app.state.desktop_auth = type("Boom", (), {"close": staticmethod(boom)})()
        assert planted_err._conn is None
        assert getattr(app.state, "desktop_receipts", None) is None


@pytest.mark.asyncio
async def test_desktop_receipts_uses_interactive_executor_when_provided(tmp_path: Path) -> None:
    executors = ServerExecutors()
    receipts = DesktopReceipts(tmp_path, executors=executors)
    seen_threads: list[str] = []
    real_claim = receipts._claim

    def spy_claim(*args: Any, **kwargs: Any) -> tuple[str, dict[str, Any] | None]:
        seen_threads.append(threading.current_thread().name)
        return real_claim(*args, **kwargs)

    receipts._claim = spy_claim  # type: ignore[method-assign]
    bg_workers = executors.background._max_workers
    all_blocked = threading.Barrier(bg_workers + 1)
    release = threading.Event()
    bg_futs = [
        executors.background.submit(lambda: (all_blocked.wait(5.0), release.wait(10.0)))
        for _ in range(bg_workers)
    ]
    try:
        await asyncio.to_thread(all_blocked.wait, 5.0)

        async def op() -> dict[str, Any]:
            return {"admitted": True}

        result = await asyncio.wait_for(receipts.run("fast:1", {"x": 1}, op), timeout=2.0)
        assert result == {"admitted": True}
        assert seen_threads and seen_threads[0].startswith("lop-io-fast")
    finally:
        release.set()
        for fut in bg_futs:
            fut.result(timeout=5.0)
        receipts.close()
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_dropped_desktop_receipts_releases_wal_fds_without_gc(tmp_path: Path) -> None:
    """Dropping an unclosed DesktopReceipts releases its WAL descriptors by refcount."""
    root = tmp_path / "drop-refcount"
    # Single-worker interactive executor lets us flush the worker's frame
    # deterministically via a no-op barrier before dropping ``receipts``.
    executors = ServerExecutors(interactive_workers=1)
    receipts: DesktopReceipts | None = DesktopReceipts(root, executors=executors)
    receipts_ref = weakref.ref(receipts)
    db_paths = [
        receipts.path,
        Path(f"{receipts.path}-wal"),
        Path(f"{receipts.path}-shm"),
    ]

    async def op() -> dict[str, Any]:
        return {"ok": True}

    was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        assert await receipts.run("drop:1", {"n": 1}, op) == {"ok": True}
        # ``receipts.run`` dispatches ``self._finish`` onto ``executors.interactive``;
        # CPython's ``ThreadPoolExecutor._worker`` wakes the event loop via
        # ``future.set_result`` BEFORE executing ``del work_item``. Waiting on a
        # follow-up task on the same single worker guarantees ``del work_item``
        # has completed, so ``receipts = None`` drops the last reference and runs
        # ``weakref.finalize`` -> ``sqlite3.Connection.close()`` synchronously on
        # this thread without racing a worker-thread ``sqlite3_close_v2``.
        await run_interactive(executors, lambda: None)
        assert receipts._conn is not None
        finalizer = receipts._conn_finalizer
        assert finalizer is not None
        assert finalizer.atexit is False
        assert open_fds_on(db_paths) >= 1

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            receipts = None
            assert not gc.isenabled()
            assert receipts_ref() is None
            assert not finalizer.alive
            # No gc.collect() before this check: weakref.finalize must close
            # the underlying sqlite3.Connection on refcount drop alone.
            assert open_fds_on(db_paths) == 0
            # Collect the now-closed sqlite3.Connection inside the warning trap
            # to verify it emits no unclosed-connection ResourceWarning.
            gc.collect()
            assert not [w for w in caught if issubclass(w.category, ResourceWarning)]
    finally:
        still_alive = receipts if receipts is not None else receipts_ref()
        if still_alive is not None:
            still_alive.close()
        executors.shutdown(wait=True, cancel_futures=True)
        if was_enabled:
            gc.enable()


@pytest.mark.asyncio
async def test_hot_path_avoids_redundant_identity_and_sidecar_open_syscalls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Warm `_claim` + `_finish` check `.db` once each and never `open()` sidecars."""
    receipts = DesktopReceipts(tmp_path)
    try:

        async def op() -> dict[str, Any]:
            return {"ok": True}

        # Warm the persistent connection first.
        await receipts.run("warm:0", {"n": 0}, op)

        checked_paths: list[Path] = []
        real_checked = receipts._checked_identity

        def spy_checked(path: Path, *args: Any, **kwargs: Any) -> tuple[int, int] | None:
            checked_paths.append(path)
            return real_checked(path, *args, **kwargs)

        monkeypatch.setattr(receipts, "_checked_identity", spy_checked)

        await receipts.run("warm:1", {"n": 1}, op)

        # Exactly one _checked_identity on main DB for _claim and one for _finish,
        # and ZERO open/fstat/close _checked_identity calls on -wal / -shm sidecars.
        assert checked_paths == [receipts.path, receipts.path]
    finally:
        receipts.close()


@pytest.mark.asyncio
async def test_write_maintenance_runs_off_hot_path_on_background_executor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hitting `_MAINTENANCE_WRITE_INTERVAL` schedules async maintenance on `lop-io-bg`."""
    monkeypatch.setattr(receipts_mod, "_MAINTENANCE_WRITE_INTERVAL", 3)
    monkeypatch.setattr(receipts_mod, "_MAX_COMPLETED_RECEIPTS", 2)

    executors = ServerExecutors()
    receipts = DesktopReceipts(tmp_path, executors=executors)
    maint_threads: list[str] = []
    maint_done = threading.Event()
    real_maintain = receipts._maybe_maintain_locked

    def spy_maintain(db: sqlite3.Connection) -> None:
        maint_threads.append(threading.current_thread().name)
        real_maintain(db)
        maint_done.set()

    monkeypatch.setattr(receipts, "_maybe_maintain_locked", spy_maintain)
    try:
        for i in range(4):

            async def op(idx: int = i) -> dict[str, Any]:
                return {"n": idx}

            await receipts.run(f"bg:{i}", {"n": i}, op)

        assert await asyncio.to_thread(maint_done.wait, 5.0)
        assert maint_threads, "background maintenance should have fired"
        assert all(name.startswith("lop-io-bg") for name in maint_threads), maint_threads

        # Verify pruning actually trimmed old completed rows down to cap.
        with closing(sqlite3.connect(receipts.path)) as check_db:
            (count,) = check_db.execute(
                "SELECT COUNT(*) FROM receipts WHERE result IS NOT NULL"
            ).fetchone()
        assert count <= 3  # 2 kept at write #3 + at most 1 write (#4) after
    finally:
        receipts.close()
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_reopen_existing_db_schedules_initial_background_prune_and_close_is_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restarting `DesktopReceipts` over an oversized DB prunes asynchronously on first open.

    Also verifies that `close()` prevents queued background maintenance from
    reopening or recreating a deleted store.
    """
    monkeypatch.setattr(receipts_mod, "_MAX_COMPLETED_RECEIPTS", 50)
    db_path = tmp_path / "desktop-receipts.db"
    with closing(sqlite3.connect(db_path)) as seed, seed:
        seed.execute(
            "CREATE TABLE receipts (id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, result TEXT)"
        )
        seed.execute("INSERT INTO receipts VALUES ('pending:keep', 'fp', NULL)")
        seed.executemany(
            "INSERT INTO receipts VALUES (?, ?, ?)",
            [(f"old:{i:04d}", f"fp:{i}", '{"ok":true}') for i in range(250)],
        )

    executors = ServerExecutors(background_workers=1)
    block_release = threading.Event()
    receipts = DesktopReceipts(tmp_path, executors=executors)
    receipts2: DesktopReceipts | None = None
    maint_done = threading.Event()
    maint_threads: list[str] = []
    real_maintain = receipts._maybe_maintain_locked

    def spy_maintain(db: sqlite3.Connection) -> None:
        maint_threads.append(threading.current_thread().name)
        real_maintain(db)
        maint_done.set()

    monkeypatch.setattr(receipts, "_maybe_maintain_locked", spy_maintain)
    try:

        async def op() -> dict[str, Any]:
            return {"ok": True}

        await receipts.run("fresh:after-restart", {"n": 1}, op)
        assert await asyncio.to_thread(maint_done.wait, 5.0)
        assert maint_threads == [maint_threads[0]]
        assert maint_threads[0].startswith("lop-io-bg")

        # Pending row preserved; completed rows pruned to cap (+ at most 1 fresh row).
        assert receipts.claim_state("pending:keep") == "pending"
        with closing(sqlite3.connect(db_path)) as check_db:
            (completed,) = check_db.execute(
                "SELECT COUNT(*) FROM receipts WHERE result IS NOT NULL"
            ).fetchone()
        assert completed <= 51
        receipts.close()

        # Now test close-before-maintenance: pin the 1 background worker, open an
        # existing DB so maintenance is queued, close & unlink DB, then release worker.
        block_entered = threading.Event()
        blocker = executors.background.submit(
            lambda: (block_entered.set(), block_release.wait(10.0))
        )
        assert await asyncio.to_thread(block_entered.wait, 5.0)
        receipts2 = DesktopReceipts(tmp_path, executors=executors)

        async def op2() -> dict[str, Any]:
            return {"ok": True}

        await receipts2.run("close:race", {"n": 2}, op2)
        assert receipts2._maintenance_scheduled is True
        receipts2.close()
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{receipts2.path}{suffix}")
            if p.exists():
                p.unlink()
        block_release.set()
        blocker.result(timeout=5.0)
        # Flush the queued maintenance task on the single background worker.
        done_barrier = executors.background.submit(lambda: True)
        assert done_barrier.result(timeout=5.0) is True
        assert receipts2._conn is None
        assert not receipts2.path.exists(), "closed store must never be reopened by maintenance"
    finally:
        block_release.set()
        receipts.close()
        if receipts2 is not None:
            receipts2.close()
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_background_maintenance_closes_handle_on_receipt_store_safety_error(
    tmp_path: Path,
) -> None:
    """``_run_background_maintenance`` drops ``_conn`` fail-closed on ``ReceiptStoreError``."""
    receipts = DesktopReceipts(tmp_path)
    try:

        async def op() -> dict[str, Any]:
            return {"ok": True}

        await receipts.run("safe:1", {"n": 1}, op)
        assert receipts._conn is not None
        gen = receipts._conn_generation

        # Plant a symlink at -wal while the handle is open.
        wal_path = Path(f"{receipts.path}-wal")
        if wal_path.exists():
            wal_path.unlink()
        decoy = tmp_path / "decoy-wal"
        decoy.write_text("decoy", encoding="utf-8")
        wal_path.symlink_to(decoy)

        receipts._run_background_maintenance(gen)
        assert receipts._conn is None
    finally:
        receipts.close()
