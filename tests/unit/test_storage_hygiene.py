"""Tests for auxiliary storage hygiene: copytruncate, open-trace, exec logs, backups, caches."""

from __future__ import annotations

import fcntl
import gzip
import json
import os
import stat
from pathlib import Path

from local_operator import storage_hygiene as sh
from local_operator.session import cold_metadata, open_trace, prefix_cache
from local_operator.session.cleanup import CLEANUP_LOG_NAME
from local_operator.session.compression import COMPRESSION_LOG_NAME
from local_operator.session.delegated_retention import SWEEP_LOCK_NAME


def _decompress_archive(path: Path) -> bytes:
    raw = path.read_bytes()
    if path.suffix == ".zst":
        from compression import zstd  # pyright: ignore[reportMissingImports]

        return zstd.decompress(raw)
    return gzip.decompress(raw)


def test_copytruncate_launchd_logs_preserves_open_append_fd(tmp_path: Path) -> None:
    """Copytruncate archives the tail to .1.{zst,gz} and truncates in place so
    an open launchd O_APPEND descriptor keeps writing at offset 0."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True)
    log_path = logs_dir / "wake-supervisor.log"

    # Simulate launchd opening StandardOutPath with O_APPEND and holding the FD open.
    fd = os.open(log_path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
    try:
        orig_ino = os.fstat(fd).st_ino
        os.write(fd, b"A" * 1500 + b"TAIL_MARKER_LINE\n")
        assert log_path.stat().st_size > 1000

        rotated = sh.copytruncate_launchd_logs(tmp_path, max_bytes=1000, tail_bytes=200)
        assert rotated == 1
        # Inode is preserved and active log is truncated to 0 bytes.
        assert log_path.stat().st_ino == orig_ino
        assert log_path.stat().st_size == 0

        archives = list(logs_dir.glob("wake-supervisor.log.1.*"))
        assert len(archives) == 1
        assert stat.S_IMODE(os.lstat(archives[0]).st_mode) == 0o600
        archived_tail = _decompress_archive(archives[0])
        assert len(archived_tail) == 200
        assert archived_tail.endswith(b"TAIL_MARKER_LINE\n")

        # Subsequent write on the SAME open FD lands at offset 0 of wake-supervisor.log!
        os.write(fd, b"AFTER_TRUNCATE_OK\n")
    finally:
        os.close(fd)

    assert log_path.read_bytes() == b"AFTER_TRUNCATE_OK\n"


def test_open_trace_sweep_rotates_oversized_legacy_jsonl_and_prunes_old_backups(
    tmp_path: Path,
) -> None:
    """sweep_open_traces rotates desktop.jsonl > 16 MiB and drops .1 backups > 7d."""
    now = 1_800_000_000.0
    trace_dir = tmp_path / open_trace.OPEN_TRACE_DIRNAME
    trace_dir.mkdir(parents=True)

    big = trace_dir / "desktop.jsonl"
    small = trace_dir / "relay.jsonl"
    old_bak = trace_dir / "old.jsonl.1"
    fresh_bak = trace_dir / "fresh.jsonl.1"

    big.write_bytes(b"x" * 2048)
    small.write_bytes(b"y" * 256)
    old_bak.write_bytes(b"old")
    fresh_bak.write_bytes(b"fresh")
    os.utime(old_bak, (now - 10 * 86400.0, now - 10 * 86400.0))
    os.utime(fresh_bak, (now - 2 * 86400.0, now - 2 * 86400.0))

    res = open_trace.sweep_open_traces(tmp_path, now=now, max_bytes=1024, backup_max_age_days=7)
    assert res == {"rotated": 1, "removed": 1}
    assert not big.exists()
    assert (trace_dir / "desktop.jsonl.1").read_bytes() == b"x" * 2048
    assert small.exists()
    assert not old_bak.exists()
    assert fresh_bak.exists()


def test_sweep_exec_logs_respects_14d_ttl_24h_grace_and_live_pids(tmp_path: Path) -> None:
    """exec-*.log sweep removes >14d dead logs and protects live PIDs and recent logs."""
    now = 1_800_000_000.0
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True)

    live_pid = os.getpid()
    dead_pid = 999_999_999

    old_dead = logs_dir / "exec-dead-job.log"
    old_live_job = logs_dir / "exec-live-job.log"
    old_live_pid_name = logs_dir / f"exec-{live_pid}.log"
    recent_log = logs_dir / "exec-recent.log"
    within_14d = logs_dir / "exec-week-old.log"
    non_exec = logs_dir / "local-operator.log"

    for p, age_s in (
        (old_dead, 20 * 86400.0),
        (old_live_job, 20 * 86400.0),
        (old_live_pid_name, 20 * 86400.0),
        (recent_log, 3600.0),
        (within_14d, 7 * 86400.0),
        (non_exec, 60 * 86400.0),
    ):
        p.write_text("log\n", encoding="utf-8")
        os.utime(p, (now - age_s, now - age_s))

    jobs_ledger = logs_dir / "exec-jobs.jsonl"
    jobs_ledger.write_text(
        json.dumps({"pid": live_pid, "log_path": str(old_live_job)})
        + "\n"
        + json.dumps({"pid": dead_pid, "log_path": str(old_dead)})
        + "\n",
        encoding="utf-8",
    )

    removed = sh.sweep_exec_logs(tmp_path, now=now, max_age_days=14)
    assert removed == 1
    assert not old_dead.exists()
    assert old_live_job.exists()
    assert old_live_pid_name.exists()
    assert recent_log.exists()
    assert within_14d.exists()
    assert non_exec.exists()


def test_sweep_backups_keeps_newest_one_per_prefix_and_removes_over_30d(
    tmp_path: Path,
) -> None:
    """backups/ sweep deletes >30d older backups while ALWAYS keeping newest 1 per prefix."""
    now = 1_800_000_000.0
    backups = tmp_path / sh.BACKUPS_DIRNAME
    backups.mkdir(parents=True)

    # Prefix 1: memory.db.bak-* — 3 backups, all >30d -> newest survives, 2 older deleted.
    m1 = backups / "memory.db.bak-20260101T000000"
    m2 = backups / "memory.db.bak-20260201T000000"
    m3 = backups / "memory.db.bak-20260301T000000"
    # Prefix 2: store.db.* — 1 ancient + 1 recent -> ancient deleted, recent survives.
    s1 = backups / "store.db.20260101"
    s2 = backups / "store.db.20261210"
    # Prefix 3: lone ancient config backup -> newest 1 of its prefix -> MUST survive!
    c1 = backups / "config.yml.20250101"

    for p, age_d in (
        (m1, 90),
        (m2, 60),
        (m3, 40),
        (s1, 50),
        (s2, 5),
        (c1, 120),
    ):
        p.write_bytes(b"backup")
        os.utime(p, (now - age_d * 86400.0, now - age_d * 86400.0))

    removed = sh.sweep_backups(tmp_path, now=now, max_age_days=30)
    assert removed == 3
    assert not m1.exists() and not m2.exists() and m3.exists()
    assert not s1.exists() and s2.exists()
    assert c1.exists()


def test_rotate_session_jsonl_logs_archives_older_lines_and_respects_sweep_lock(
    tmp_path: Path,
) -> None:
    """Rotating .cleanup-log.jsonl / .compression-log.jsonl archives older lines
    into .1.{zst,gz}, keeps newest N lines active, and skips when sweep lock is held."""
    sessions = tmp_path / "sessions"
    sessions.mkdir(parents=True)
    cleanup_log = sessions / CLEANUP_LOG_NAME
    comp_log = sessions / COMPRESSION_LOG_NAME

    lines = [json.dumps({"i": i, "pad": "x" * 40}) + "\n" for i in range(60)]
    cleanup_log.write_text("".join(lines), encoding="utf-8")
    comp_log.write_text("".join(lines), encoding="utf-8")

    # Hold .delegated-sweep.lock -> .cleanup-log.jsonl is skipped while
    # .compression-log.jsonl rotates normally.
    sweep_lock = sessions / SWEEP_LOCK_NAME
    with sweep_lock.open("wb") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            rotated = sh.rotate_session_jsonl_logs(tmp_path, max_bytes=500, keep_lines=10)
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    assert rotated == 1
    assert len(cleanup_log.read_text(encoding="utf-8").splitlines()) == 60
    assert len(comp_log.read_text(encoding="utf-8").splitlines()) == 10

    # Release lock -> .cleanup-log.jsonl now rotates cleanly!
    rotated2 = sh.rotate_session_jsonl_logs(tmp_path, max_bytes=500, keep_lines=10)
    assert rotated2 == 1
    active_lines = cleanup_log.read_text(encoding="utf-8").splitlines()
    assert len(active_lines) == 10
    assert json.loads(active_lines[0])["i"] == 50
    assert json.loads(active_lines[-1])["i"] == 59

    archives = list(sessions.glob(f"{CLEANUP_LOG_NAME}.1.*"))
    assert len(archives) == 1
    archived_lines = _decompress_archive(archives[0]).decode("utf-8").splitlines()
    assert len(archived_lines) == 50
    assert json.loads(archived_lines[0])["i"] == 0
    assert json.loads(archived_lines[-1])["i"] == 49


def test_prefix_cache_and_cold_replay_lru_eviction(tmp_path: Path) -> None:
    """evict_prefix_cache (128 MiB) and evict_cold_metadata_cache (64 MiB) evict oldest first."""
    now = 1_800_000_000.0
    pfx_dir = tmp_path / "cache" / "transcript_prefix"
    cold_dir = tmp_path / "cache" / "cold_replay"
    pfx_dir.mkdir(parents=True)
    cold_dir.mkdir(parents=True)

    p_old = pfx_dir / "s1.prefix.v1.bin"
    p_mid = pfx_dir / "s2.prefix.v1.bin"
    p_new = pfx_dir / "s3.prefix.v1.bin"
    for p, age in ((p_old, 300), (p_mid, 200), (p_new, 10)):
        p.write_bytes(b"p" * 500)
        os.utime(p, (now - age, now - age))
    assert prefix_cache.evict_prefix_cache(tmp_path, max_bytes=600) == 2
    assert not p_old.exists() and not p_mid.exists() and p_new.exists()

    c_old = cold_dir / "s1.json"
    c_mid = cold_dir / "s2.json"
    c_new = cold_dir / "s3.json"
    for p, age in ((c_old, 300), (c_mid, 200), (c_new, 10)):
        p.write_bytes(b"c" * 500)
        os.utime(p, (now - age, now - age))
    assert cold_metadata.evict_cold_metadata_cache(tmp_path, max_bytes=600) == 2
    assert not c_old.exists() and not c_mid.exists() and c_new.exists()


def test_run_storage_hygiene_runs_end_to_end_and_deduplicates_within_interval(
    tmp_path: Path,
) -> None:
    """run_storage_hygiene coordinates all sweeps and respects the hourly freshness stamp."""
    now = 1_800_000_000.0
    backups = tmp_path / "backups"
    backups.mkdir()
    b_old = backups / "memory.db.bak-20250101"
    b_new = backups / "memory.db.bak-20261215"
    b_old.write_bytes(b"old")
    b_new.write_bytes(b"new")
    os.utime(b_old, (now - 60 * 86400.0, now - 60 * 86400.0))
    os.utime(b_new, (now - 2 * 86400.0, now - 2 * 86400.0))

    first = sh.run_storage_hygiene(tmp_path, now=now, min_interval_s=3600.0)
    assert first.ran is True
    assert first.backups_removed == 1
    assert not b_old.exists() and b_new.exists()

    # Immediate re-run inside 1h window is suppressed by the freshness stamp.
    second = sh.run_storage_hygiene(tmp_path, now=now + 60.0, min_interval_s=3600.0)
    assert second.ran is False
