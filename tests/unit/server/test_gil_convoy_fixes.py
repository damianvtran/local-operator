"""Regression tests for Phase 4 WS3 GIL convoy & delegated_retention git-storm fixes.

Covers:
1. ``host_service._reap``: blocking ``process.wait()`` with no timeout polling,
   daemon timer expiry releasing & closing subscribers, late subscribers after
   ``window_expired`` closed cleanly without leaking, and timer cancellation on exit.
2. ``SharedProjectRegistry``: 0 ``os.scandir`` calls on warm ``registry_for_read()``
   when ``dir_mtime`` is unchanged, immediate detection of atomic renames, fallback
   TTL / ``force_scan=True`` recovery for in-place writes, and calm background tick.
3. ``standby._supervisor_wait``: 0.25 s while short/warming, ``STEADY_TICK_S`` (5.0 s)
   when full & ready or parked/disabled, and immediate ``_NUDGE`` wakeup on adoption.
4. ``delegated_retention``: stat-validated git-hazard caching (0 repeat ``git``
   spawns on unchanged scratchpads), immediate invalidation on ``.git/index`` or
   working-tree edits, cross-process dirty cache + warning deduplication preserving
   the first warning, and zero disk writes during ``dry_run=True``.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.notifications import items as inbox
from local_operator.projects import ProjectEdit, ProjectRegistry
from local_operator.session import delegated_retention as dr
from local_operator.session.cleanup import CleanupPolicy
from local_operator.session.runtime import host_service, session_host, standby

# ---------------------------------------------------------------------------
# 1. host_service._reap: blocking wait() + Timer window expiry
# ---------------------------------------------------------------------------


class _BlockingWaitProcess:
    """Fake Popen recording exact ``wait()`` call signatures."""

    def __init__(self, pid: int, *, code: int = 0) -> None:
        self.pid = pid
        self._code = code
        self.release = threading.Event()
        self.entered = threading.Event()
        self.wait_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def wait(self, *args: Any, **kwargs: Any) -> int:
        self.wait_calls.append((args, kwargs))
        self.entered.set()
        assert self.release.wait(timeout=5.0), "test never released blocking wait()"
        return self._code


def test_host_service_reap_uses_blocking_wait_and_cancels_timer_on_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(session_host, "DEATH_REPORT_WINDOW_S", 30.0)
    proc = _BlockingWaitProcess(pid=4242, code=7)
    host = host_service.SessionHost(tmp_path, spawner=lambda req, fd: proc)

    created_timers: list[threading.Timer] = []
    real_timer = threading.Timer

    def spy_timer(interval: float, fn: Any, *args: Any, **kwargs: Any) -> threading.Timer:
        t = real_timer(interval, fn, *args, **kwargs)
        created_timers.append(t)
        return t

    monkeypatch.setattr(host_service.threading, "Timer", spy_timer)

    capture = tmp_path / "cap.log"
    capture.write_text("", encoding="utf-8")

    # Spawn over a real socketpair so we verify both the reply and the exit event.
    client_sock, server_sock = socket.socketpair()
    try:
        req = {
            "v": session_host.PROTOCOL_VERSION,
            "op": "spawn",
            "root": str(tmp_path),
            "session_id": "sess-reap-1",
            "interpreter": sys.executable,
            "env": {},
            "cwd": str(tmp_path),
            "capture": str(capture),
            "has_cap_fd": False,
        }
        keep_open = host._handle_spawn(server_sock, req, [])
        assert keep_open is True
        assert proc.entered.wait(timeout=5.0)
        # Crucial invariant: wait() was called with NO timeout (no 50ms polling!).
        assert proc.wait_calls == [((), {})]
        assert len(created_timers) == 1
        assert created_timers[0].daemon is True

        # Release child -> timer cancelled, subscriber receives exit event, child forgotten.
        proc.release.set()
        client_sock.settimeout(5.0)
        reply = standby._recv(client_sock)
        event = standby._recv(client_sock)
        assert reply["ok"] is True and reply["pid"] == 4242
        assert event == {"event": "exit", "returncode": 7}
        assert created_timers[0].finished.is_set()

        deadline = time.monotonic() + 2.0
        while "sess-reap-1" in host._children and time.monotonic() < deadline:
            time.sleep(0.01)
        assert "sess-reap-1" not in host._children
    finally:
        client_sock.close()
        server_sock.close()


def test_host_service_reap_window_expiry_closes_subscribers_and_rejects_late_joiners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(session_host, "DEATH_REPORT_WINDOW_S", 0.05)
    proc = _BlockingWaitProcess(pid=4343, code=0)
    host = host_service.SessionHost(tmp_path, spawner=lambda req, fd: proc)

    capture = tmp_path / "cap.log"
    capture.write_text("", encoding="utf-8")
    req = {
        "v": session_host.PROTOCOL_VERSION,
        "op": "spawn",
        "root": str(tmp_path),
        "session_id": "sess-expire-1",
        "interpreter": sys.executable,
        "env": {},
        "cwd": str(tmp_path),
        "capture": str(capture),
        "has_cap_fd": False,
    }

    c1, s1 = socket.socketpair()
    c2, s2 = socket.socketpair()
    try:
        assert host._handle_spawn(s1, req, []) is True
        assert proc.entered.wait(timeout=5.0)
        assert proc.wait_calls == [((), {})]

        # Wait for the short 50 ms death-report window timer to expire.
        c1.settimeout(5.0)
        reply1 = standby._recv(c1)
        assert reply1["ok"] is True
        # After window expiry, server closed s1 -> c1 reads EOF cleanly.
        assert c1.recv(16) == b""

        child = host._children["sess-expire-1"]
        assert child.window_expired is True
        assert child.subscribers == []

        # A coalesced late subscriber arriving AFTER window_expired must NOT be
        # appended to child.subscribers; _handle_spawn returns False so caller closes s2.
        keep_open_late = host._handle_spawn(s2, req, [])
        assert keep_open_late is False
        assert child.subscribers == []
        c2.settimeout(5.0)
        reply2 = standby._recv(c2)
        assert reply2["ok"] is True and reply2["coalesced"] is True
    finally:
        proc.release.set()
        for sock in (c1, s1, c2, s2):
            try:
                sock.close()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# 2. SharedProjectRegistry: dir_mtime fast path & calm background refresh
# ---------------------------------------------------------------------------


def test_shared_project_registry_trusts_unchanged_dir_mtime_and_calms_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Default background tick must be calm (>= 5.0 s, not 1.0 s).
    assert inbox._REFRESH_TICK_S >= 5.0
    assert inbox._INPLACE_FALLBACK_TTL_S >= 30.0

    reg_writer = ProjectRegistry(tmp_path)
    p1 = reg_writer.create_project(ProjectEdit(name="alpha", description="v1"))
    p2 = reg_writer.create_project(ProjectEdit(name="beta", description="v1"))

    shared = inbox.SharedProjectRegistry(tmp_path)
    try:
        shared.close()
        shared._thread.join(timeout=5.0)

        scandirs = 0
        real_scandir = os.scandir

        def spy_scandir(*args: Any, **kwargs: Any):
            nonlocal scandirs
            scandirs += 1
            return real_scandir(*args, **kwargs)

        monkeypatch.setattr(os, "scandir", spy_scandir)

        # Warm reads when dir_mtime is unchanged do 0 os.scandir calls.
        for _ in range(5):
            r = shared.registry_for_read()
            assert len(r.list_projects()) == 2
        assert scandirs == 0
        assert shared._due(time.monotonic()) is False

        # Atomic rename bumps dir_mtime -> detected immediately with 1 scan.
        target = tmp_path / "projects" / f"{p1.id}.json"
        payload = json.loads(target.read_text(encoding="utf-8"))
        payload["description"] = "v2-atomic"
        tmp_file = target.with_name(f".{target.name}.tmp")
        tmp_file.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp_file, target)

        r_after = shared.registry_for_read()
        assert scandirs == 1
        assert r_after.get_project(p1.id).description == "v2-atomic"

        # Subsequent unchanged read returns to 0 scandirs.
        scandirs = 0
        shared.registry_for_read()
        assert scandirs == 0

        # Synthetic in-place rewrite without bumping dir_mtime is invisible until
        # fallback TTL expires (or force_scan=True), then picked up in 1 scan.
        target2 = tmp_path / "projects" / f"{p2.id}.json"
        payload2 = json.loads(target2.read_text(encoding="utf-8"))
        payload2["description"] = "v2-inplace"
        target2.write_text(json.dumps(payload2), encoding="utf-8")

        shared._last_full_scan = time.monotonic() - inbox._INPLACE_FALLBACK_TTL_S - 1.0
        r_fallback = shared.registry_for_read()
        assert scandirs == 1
        assert r_fallback.get_project(p2.id).description == "v2-inplace"
    finally:
        shared.close()


# ---------------------------------------------------------------------------
# 3. standby._supervisor_wait: 0.25 s while warming, 5.0 s when steady
# ---------------------------------------------------------------------------


def test_standby_supervisor_wait_relaxes_to_steady_tick_when_full_and_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(standby, "_WARMING", [True])
    monkeypatch.setattr(standby, "_ROLE", [standby.SLOT_DAEMON])
    monkeypatch.setattr(standby, "_NEXT_AT", [standby._now() + 10.0])
    monkeypatch.setattr(standby, "disabled", lambda: False)
    pool: list[Any] = []
    monkeypatch.setattr(standby, "_POOL", pool)

    # Empty pool (short): stays at <= SUPERVISOR_TICK_S (0.25 s).
    assert standby._supervisor_wait() == pytest.approx(standby.SUPERVISOR_TICK_S)

    # Full pool (depth=2 for daemon), but 1 spare is still warming -> 0.25 s.
    pool[:] = [SimpleNamespace(ready=True), SimpleNamespace(ready=False)]
    assert standby._supervisor_wait() == pytest.approx(standby.SUPERVISOR_TICK_S)

    # Full pool and ALL spares ready -> relaxes to STEADY_TICK_S (5.0 s).
    pool[:] = [SimpleNamespace(ready=True), SimpleNamespace(ready=True)]
    assert standby.STEADY_TICK_S == pytest.approx(5.0)
    assert standby._supervisor_wait() == pytest.approx(standby.STEADY_TICK_S)

    # Lowered SUPERVISOR_TICK_S in tests is respected so fast test rigs never stall.
    monkeypatch.setattr(standby, "SUPERVISOR_TICK_S", 0.05)
    assert standby._supervisor_wait() == pytest.approx(0.05)
    monkeypatch.setattr(standby, "SUPERVISOR_TICK_S", standby._DEFAULT_SUPERVISOR_TICK_S)

    # Parked/disabled warming relaxes to STEADY_TICK_S.
    monkeypatch.setattr(standby, "_WARMING", [False])
    assert standby._supervisor_wait() == pytest.approx(standby.STEADY_TICK_S)

    # note_spare_gone("adopted") immediately nudges the supervisor when warming is active.
    monkeypatch.setattr(standby, "_WARMING", [True])
    nudge = threading.Event()
    monkeypatch.setattr(standby, "_NUDGE", nudge)
    fake_spare = SimpleNamespace(
        adopted=True,
        spawned_at=standby._now() - 10.0,
        close=lambda: None,
    )
    pool[:] = [fake_spare]
    standby.note_spare_gone(fake_spare, "adopted")  # type: ignore[arg-type]
    assert nudge.is_set()
    assert pool == []


# ---------------------------------------------------------------------------
# 4. delegated_retention: git-hazard stat cache & cross-process warning dedupe
# ---------------------------------------------------------------------------


def _init_git_repo(path: Path, *, dirty: bool = False, pushed: bool = False) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], env=env, check=True)
    (path / "file.txt").write_text("initial\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "file.txt"], env=env, check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-qm", "init"], env=env, check=True)
    if pushed:
        bare = path.parent / f"{path.name}-origin.git"
        subprocess.run(["git", "init", "-q", "--bare", str(bare)], env=env, check=True)
        subprocess.run(
            ["git", "-C", str(path), "remote", "add", "origin", str(bare)], env=env, check=True
        )
        subprocess.run(
            ["git", "-C", str(path), "push", "-q", "origin", "main"], env=env, check=True
        )
    if dirty:
        (path / "dirty.txt").write_text("uncommitted work\n", encoding="utf-8")
    return path


def _make_old_subagent(root: Path, name: str) -> Path:
    sdir = root / "sessions" / name
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "origin.json").write_text(json.dumps({"origin": "subagent"}), encoding="utf-8")
    transcript = sdir / "transcript.jsonl"
    transcript.write_text('{"type":"session","payload":{"id":"' + name + '"}}\n', encoding="utf-8")
    old = time.time() - 72 * 3600
    os.utime(transcript, (old, old))
    os.utime(sdir, (old, old))
    return sdir


def test_delegated_retention_caches_git_hazard_and_invalidates_on_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdir = _make_old_subagent(tmp_path, "sessdirty")
    repo = _init_git_repo(sdir / "scratchpad" / "repo", dirty=True, pushed=False)

    git_calls = 0
    real_git = dr._git

    def spy_git(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal git_calls
        git_calls += 1
        return real_git(*args, **kwargs)

    monkeypatch.setattr(dr, "_git", spy_git)

    # First call invokes git and reports hazard.
    h1 = dr.scratchpad_git_hazard(sdir)
    assert h1 is not None and "uncommitted/unpushed work" in h1
    assert git_calls > 0

    # Second call with unchanged scratchpad & .git stats spawns 0 git subprocesses!
    calls_after_first = git_calls
    h2 = dr.scratchpad_git_hazard(sdir)
    assert h2 == h1
    assert git_calls == calls_after_first

    # Mutating .git/index invalidates immediately and re-runs git.
    index_path = repo / ".git" / "index"
    st = index_path.stat()
    os.utime(index_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    h3 = dr.scratchpad_git_hazard(sdir)
    assert h3 == h1
    assert git_calls > calls_after_first

    # Clean pushed repo is NEVER cached as clean/deletable:
    # (a) nested branch refs under refs/heads/feat/sub/unpushed are always detected,
    # (b) untracked files under SCRATCH_SKIP_DIRS (node_modules/) are always detected,
    # (c) pushing/cleaning a nested ref invalidates a cached KEEP verdict immediately!
    clean_sdir = _make_old_subagent(tmp_path, "sessclean")
    clean_repo = _init_git_repo(clean_sdir / "scratchpad" / "repo", dirty=False, pushed=True)
    bare_in_pad = clean_sdir / "scratchpad" / "repo-origin.git"
    bare_outside = tmp_path / "repo-origin.git"
    os.replace(bare_in_pad, bare_outside)
    git_env = {
        **os.environ,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(
        ["git", "-C", str(clean_repo), "remote", "set-url", "origin", str(bare_outside)],
        env=git_env,
        check=True,
    )

    calls_before_clean = git_calls
    assert dr.scratchpad_git_hazard(clean_sdir) is None
    assert git_calls > calls_before_clean

    # Second call on a clean repo STILL runs git (never caches False / clean!).
    calls_after_clean = git_calls
    assert dr.scratchpad_git_hazard(clean_sdir) is None
    assert git_calls > calls_after_clean

    # (a) Creating an untracked dirty file inside node_modules/ is detected immediately.
    nm_file = clean_repo / "node_modules" / "uncommitted.js"
    nm_file.parent.mkdir(parents=True, exist_ok=True)
    nm_file.write_text("console.log('dirty');\n", encoding="utf-8")
    hazard_nm = dr.scratchpad_git_hazard(clean_sdir)
    assert hazard_nm is not None and "uncommitted/unpushed work" in hazard_nm
    nm_file.unlink()
    nm_file.parent.rmdir()
    assert dr.scratchpad_git_hazard(clean_sdir) is None

    # (b) Creating an unpushed nested branch ref/heads/feat/sub/unpushed is detected
    # immediately, cached as KEEP while unchanged, and invalidated once pushed!
    subprocess.run(
        ["git", "-C", str(clean_repo), "checkout", "-qb", "feat/sub/unpushed"],
        env=git_env,
        check=True,
    )
    (clean_repo / "nested.txt").write_text("nested commit\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(clean_repo), "add", "nested.txt"], env=git_env, check=True)
    subprocess.run(
        ["git", "-C", str(clean_repo), "commit", "-qm", "nested"], env=git_env, check=True
    )
    hazard_nested = dr.scratchpad_git_hazard(clean_sdir)
    assert hazard_nested is not None and "uncommitted/unpushed work" in hazard_nested

    # Unchanged dirty nested branch hits KEEP cache (0 repeat git calls).
    calls_nested_keep = git_calls
    assert dr.scratchpad_git_hazard(clean_sdir) == hazard_nested
    assert git_calls == calls_nested_keep

    # Pushing the nested branch updates refs/remotes/origin/feat/sub/unpushed,
    # invalidating the cached KEEP entry immediately so the repo now reads clean!
    subprocess.run(
        ["git", "-C", str(clean_repo), "push", "-q", "origin", "feat/sub/unpushed"],
        env=git_env,
        check=True,
    )
    assert dr.scratchpad_git_hazard(clean_sdir) is None
    assert git_calls > calls_nested_keep


def test_shared_project_registry_detail_list_coherence_and_chmod_recovery(
    tmp_path: Path,
) -> None:
    """Wave 1 MAJOR-1: detail reads invalidate stale list snapshots & chmod 000->700 recovers."""
    reg_writer = ProjectRegistry(tmp_path)
    p1 = reg_writer.create_project(ProjectEdit(name="coherent", description="initial"))

    shared = inbox.SharedProjectRegistry(tmp_path)
    try:
        shared.close()
        shared._thread.join(timeout=5.0)
        assert shared.registry_for_read().get_project(p1.id).description == "initial"

        # 1. In-place edit (does not bump projects/ dir mtime): reading detail via
        # project_for_read() observes the new file stat and invalidates the shared
        # listing snapshot so registry_for_read() stays immediately coherent!
        target = tmp_path / "projects" / f"{p1.id}.json"
        raw = json.loads(target.read_text(encoding="utf-8"))
        raw["description"] = "updated-in-place"
        target.write_text(json.dumps(raw), encoding="utf-8")

        _reg, detail = shared.project_for_read(p1.id)
        assert detail is not None and detail.description == "updated-in-place"

        listed = {row.id: row for row in shared.registry_for_read().list_projects()}
        assert listed[p1.id].description == "updated-in-place"
    finally:
        shared.close()

    # 2. chmod 0o000 -> 0o700 recovery (bumps st_ctime_ns, NOT st_mtime_ns):
    if os.name == "posix" and os.geteuid() != 0:
        unreadable_root = tmp_path / "chmod-recovery"
        ProjectRegistry(unreadable_root).create_project(ProjectEdit(name="recovered"))
        projects_dir = unreadable_root / "projects"
        os.chmod(projects_dir, 0o000)
        shared_bad: inbox.SharedProjectRegistry | None = None
        try:
            shared_bad = inbox.SharedProjectRegistry(unreadable_root)
            shared_bad.close()
            shared_bad._thread.join(timeout=5.0)
            assert shared_bad.registry_for_read().list_projects() == []

            os.chmod(projects_dir, 0o700)
            recovered = shared_bad.registry_for_read().list_projects()
            assert [row.name for row in recovered] == ["recovered"]
        finally:
            try:
                os.chmod(projects_dir, 0o700)
            except OSError:
                pass
            if shared_bad is not None:
                shared_bad.close()


def test_shared_project_registry_concurrent_read_waits_for_inflight_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mid-reload invalidation race: concurrent reads wait for an in-flight reload."""
    reg_writer = ProjectRegistry(tmp_path)
    p1 = reg_writer.create_project(ProjectEdit(name="alpha", description="v1"))

    shared = inbox.SharedProjectRegistry(tmp_path)
    try:
        shared.close()
        shared._thread.join(timeout=5.0)
        assert shared.registry_for_read().get_project(p1.id).description == "v1"

        # Rewrite in place so projects/ dir_sig does NOT move; invalidate() is
        # the sole signal telling readers that a reload is in progress.
        target = tmp_path / "projects" / f"{p1.id}.json"
        raw = json.loads(target.read_text(encoding="utf-8"))
        raw["description"] = "v2-reloaded"
        target.write_text(json.dumps(raw), encoding="utf-8")

        entered_refresh = threading.Event()
        release_refresh = threading.Event()
        refresh_calls = 0
        real_refresh = shared._registry.refresh

        def paused_refresh() -> None:
            nonlocal refresh_calls
            refresh_calls += 1
            entered_refresh.set()
            assert release_refresh.wait(timeout=5.0)
            real_refresh()

        monkeypatch.setattr(shared._registry, "refresh", paused_refresh)

        shared.invalidate()
        reloader = threading.Thread(target=shared._reload, daemon=True)
        reloader.start()
        assert entered_refresh.wait(timeout=5.0)

        reader_done = threading.Event()
        observed: list[str] = []

        def read_worker() -> None:
            reg = shared.registry_for_read()
            observed.extend(row.description for row in reg.list_projects())
            reader_done.set()

        reader = threading.Thread(target=read_worker, daemon=True)
        reader.start()

        # Reader must block waiting for the in-flight reload rather than
        # slipping past a prematurely cleared _invalidated flag and seeing v1.
        assert not reader_done.wait(timeout=0.05)

        release_refresh.set()
        reloader.join(timeout=5.0)
        reader.join(timeout=5.0)
        assert reader_done.is_set()
        assert observed == ["v2-reloaded"]
        assert refresh_calls == 1, "waiting reader must reuse completed reload without rescanning"
    finally:
        shared.close()


def test_shared_project_registry_heals_transient_torn_read_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transient torn reads (refused > 0) self-heal on next read without 30 s stall."""
    reg_writer = ProjectRegistry(tmp_path)
    p1 = reg_writer.create_project(ProjectEdit(name="legacy", description="ok"))
    target = tmp_path / "projects" / f"{p1.id}.json"
    valid_json = target.read_text(encoding="utf-8")

    # Simulate an in-place write_text() caught mid-O_TRUNC (0 bytes) during load.
    target.write_text("", encoding="utf-8")

    shared = inbox.SharedProjectRegistry(tmp_path)
    try:
        shared.close()
        shared._thread.join(timeout=5.0)
        assert shared._registry._counts.refused == 1
        assert shared._registry.list_projects() == []

        # Complete the in-place write (dir_sig unchanged, no invalidate()).
        target.write_text(valid_json, encoding="utf-8")

        healed = shared.registry_for_read()
        assert [row.name for row in healed.list_projects()] == ["legacy"]
        assert healed._counts.refused == 0

        # A persistently corrupt row confirms once, then avoids full scandir
        # thrash while unchanged, and still heals immediately once repaired.
        target.write_text("{corrupt", encoding="utf-8")
        shared.invalidate()
        r_corrupt_1 = shared.registry_for_read()
        assert r_corrupt_1._counts.refused == 1
        # One confirmation recheck transitions _refused_rechecked to True.
        r_corrupt_2 = shared.registry_for_read()
        assert r_corrupt_2._counts.refused == 1

        scandirs = 0
        real_scandir = os.scandir

        def spy_scandir(*args: Any, **kwargs: Any):
            nonlocal scandirs
            scandirs += 1
            return real_scandir(*args, **kwargs)

        monkeypatch.setattr(os, "scandir", spy_scandir)
        assert shared.registry_for_read().list_projects() == []
        assert scandirs == 0, "confirmed corrupt file must check per-file stat, not scandir"

        # Repairing the corrupt file in place changes its stat -> heals immediately.
        target.write_text(valid_json, encoding="utf-8")
        repaired = shared.registry_for_read()
        assert [row.name for row in repaired.list_projects()] == ["legacy"]
        assert repaired._counts.refused == 0
        assert scandirs == 1
    finally:
        shared.close()


def test_delegated_retention_cross_process_dirty_cache_and_warning_dedupe(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdir = _make_old_subagent(tmp_path, "dirtyproc")
    _init_git_repo(sdir / "scratchpad" / "repo", dirty=True, pushed=False)
    policy = CleanupPolicy(delegated_enabled=True, delegated_max_age_hours=24)

    # Dry run must NOT write the cross-process hazard cache file.
    dry = dr.run_delegated_pass(tmp_path, lambda: policy, dry_run=True)
    assert dry.removed == []
    assert not dr._hazard_disk_path(tmp_path).exists()

    # Clear in-process caches to simulate Process 1 running a real sweep.
    with dr._GIT_HAZARD_CACHE_LOCK:
        dr._GIT_HAZARD_CACHE.clear()
    with dr._WARNED_KEEP_LOCK:
        dr._WARNED_KEEP.clear()
    caplog.clear()

    with caplog.at_level(logging.WARNING, logger=dr.logger.name):
        res1 = dr.run_delegated_pass(tmp_path, lambda: policy, dry_run=False)
    assert res1.removed == []
    assert dict(res1.protected)["dirtyproc"] == "scratchpad git repo has uncommitted/unpushed work"
    warnings_p1 = [r for r in caplog.records if "keeping dirtyproc:" in r.message]
    assert len(warnings_p1) == 1
    assert dr._hazard_disk_path(tmp_path).exists()

    # Simulate Process 2: clear ALL in-process caches and spy on git_launcher.run!
    with dr._GIT_HAZARD_CACHE_LOCK:
        dr._GIT_HAZARD_CACHE.clear()
    with dr._WARNED_KEEP_LOCK:
        dr._WARNED_KEEP.clear()
    with dr._GIT_HAZARD_DISK_MEMO_LOCK:
        dr._GIT_HAZARD_DISK_MEMO.clear()

    from local_operator.guardrails import git_launcher

    git_spawns = 0
    real_run = git_launcher.run

    def spy_run(*args: Any, **kwargs: Any) -> Any:
        nonlocal git_spawns
        git_spawns += 1
        return real_run(*args, **kwargs)

    monkeypatch.setattr(git_launcher, "run", spy_run)
    caplog.clear()

    with caplog.at_level(logging.WARNING, logger=dr.logger.name):
        res2 = dr.run_delegated_pass(tmp_path, lambda: policy, dry_run=False)
    assert res2.removed == []
    assert dict(res2.protected)["dirtyproc"] == "scratchpad git repo has uncommitted/unpushed work"
    assert git_spawns == 0, "unchanged dirty scratchpad must hit cross-process hazard cache"
    warnings_p2 = [r for r in caplog.records if "keeping dirtyproc:" in r.message]
    assert warnings_p2 == [], "cross-process warning dedupe must suppress duplicate WARNING spam"
