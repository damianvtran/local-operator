"""Transcript compression: the safety protocol, the codecs, the guards, the reads.

The ordering this file is really testing is the module's promise: a compressed
archive is published only after it has been decoded back and hashed to the
original's sha256, the source is removed only after a second re-stat proves it
did not move, and any doubt leaves the original byte-identical with no ``.tmp``
behind. Every failure path below is a NEGATIVE control for that promise, because
the asymmetry is total: a skipped session costs disk, a lost one costs somebody
their history.

The suite runs on the repository's 3.12 venv, so the gzip path is the one that
always executes; the zstd tests are ``importorskip``-ed and run in CI's 3.14 job
(and can be run locally against the production runtime — see the PR).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from local_operator.session import cleanup, compression, retention, search_index

DAY = 86400.0


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _transcript(turns: int = 40, *, word: str = "retention") -> bytes:
    """A small but realistic transcript: JSONL messages plus bookkeeping rows."""
    rows = [{"type": "meta", "payload": {"note": "not a message"}}]
    for index in range(turns):
        role = "user" if index % 2 == 0 else "assistant"
        rows.append(
            {
                "type": "message",
                "payload": {"role": role, "content": f"{word} turn {index} " + "x" * 40},
            }
        )
    return b"".join(json.dumps(row).encode() + b"\n" for row in rows)


def _store(tmp_path: Path, name: str = "store") -> Path:
    """A marked session store: ``<config>/sessions`` plus the marker file."""
    config = tmp_path / name
    sessions = config / "sessions"
    sessions.mkdir(parents=True)
    (sessions / cleanup.STORE_MARKER_NAME).write_text("{}", encoding="utf-8")
    return config


def _session(
    config: Path,
    sid: str,
    *,
    body: bytes | None = None,
    age_days: float = 40.0,
    now: float | None = None,
) -> Path:
    directory = config / "sessions" / sid
    directory.mkdir(parents=True)
    payload = _transcript() if body is None else body
    transcript = directory / compression.PLAIN_FILENAME
    transcript.write_bytes(payload)
    stamp = (now if now is not None else time.time()) - age_days * DAY
    os.utime(transcript, (stamp, stamp))
    os.utime(directory, (stamp, stamp))
    return directory


def _policy(**overrides) -> compression.CompressionPolicy:
    return compression.CompressionPolicy(**{"enabled": True, "after_days": 30, **overrides})


class _StubConfig:
    """The duck-typed config reader ``policy_from_config`` documents."""

    def __init__(self, values: dict[tuple[str, ...], object] | None = None) -> None:
        self.values = values or {}

    def get_nested_value(self, path: tuple[str, ...], default: object = None) -> object:
        return self.values.get(tuple(path), default)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Round trip
# ---------------------------------------------------------------------------


def test_round_trip_readers_cache_and_restore(tmp_path: Path) -> None:
    config = _store(tmp_path)
    directory = _session(config, "abc123")
    original = (directory / compression.PLAIN_FILENAME).read_bytes()
    digest = hashlib.sha256(original).hexdigest()

    outcome = compression.compress_session(directory)

    assert outcome.status == "compressed", outcome
    assert outcome.bytes_before == len(original)
    assert outcome.bytes_after < outcome.bytes_before
    assert not (directory / compression.PLAIN_FILENAME).exists()
    archive = compression.archive_path(directory)
    assert archive is not None
    assert archive.name.endswith(compression.ARCHIVE_SUFFIXES[outcome.codec])
    assert compression.has_transcript(directory)
    assert compression.transcript_source(directory) == (archive, outcome.codec)

    # The readers, against the archived form.
    assert compression.read_head(directory, 40) == original[:40]
    assert compression.read_tail(directory, 40) == original[-40:]
    # `iter_lines` drops the terminator (it yields TEXT lines); rebuilding the
    # file is the round-trip assertion.
    assert "".join(f"{line}\n" for line in compression.iter_lines(directory)).encode() == original

    # The materialised read path is a real file with the original bytes.
    read_path = compression.transcript_for_read(directory)
    assert read_path is not None
    assert _sha(read_path) == digest
    cache_entry = config / "cache" / "decompressed" / "abc123"
    assert read_path == cache_entry / compression.PLAIN_FILENAME
    meta = json.loads((cache_entry / ".meta.json").read_text())
    assert meta["sha256"] == digest
    assert meta["codec"] == outcome.codec

    # And a verified in-place restore, which is what a writer needs.
    assert compression.restore_for_write(directory) is True
    assert (directory / compression.PLAIN_FILENAME).read_bytes() == original
    assert compression.archive_path(directory) is None
    assert not cache_entry.exists() or not (cache_entry / compression.PLAIN_FILENAME).exists()


def test_restore_preserves_the_original_clock(tmp_path: Path) -> None:
    config = _store(tmp_path)
    directory = _session(config, "clock01", age_days=45)
    before = (directory / compression.PLAIN_FILENAME).stat().st_mtime_ns

    compression.compress_session(directory)
    archive = compression.archive_path(directory)
    assert archive is not None
    assert archive.stat().st_mtime_ns == before

    compression.restore_for_write(directory)
    assert (directory / compression.PLAIN_FILENAME).stat().st_mtime_ns == before


# ---------------------------------------------------------------------------
# Failure paths: the original survives, and nothing is left behind
# ---------------------------------------------------------------------------


def test_a_preexisting_tmp_looking_file_is_never_adopted(tmp_path: Path) -> None:
    config = _store(tmp_path)
    directory = _session(config, "tmpsquat")
    decoy = directory / ".transcript.jsonl.999.aaaaaaaa.tmp"
    decoy.write_bytes(b"do not touch me")

    outcome = compression.compress_session(directory)

    assert outcome.status == "compressed", outcome
    assert decoy.read_bytes() == b"do not touch me"
    assert compression.transcript_for_read(directory) is not None


def test_verification_mismatch_keeps_the_original_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _store(tmp_path)
    directory = _session(config, "verify01")
    original = (directory / compression.PLAIN_FILENAME).read_bytes()

    monkeypatch.setattr(compression, "_decoded_digest", lambda _archive, _codec: ("0" * 64, 1))

    outcome = compression.compress_session(directory)

    assert outcome.status == "failed"
    assert outcome.reason == "verification mismatch"
    assert (directory / compression.PLAIN_FILENAME).read_bytes() == original
    assert compression.archive_path(directory) is None
    assert [p.name for p in directory.iterdir() if p.name.endswith(".tmp")] == []


def test_a_decode_failure_during_verification_keeps_the_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _store(tmp_path)
    directory = _session(config, "verify02")
    original = (directory / compression.PLAIN_FILENAME).read_bytes()

    def explode(_archive: Path, _codec: str) -> tuple[str, int]:
        raise compression.ArchiveCorrupt("cannot decode")

    monkeypatch.setattr(compression, "_decoded_digest", explode)

    outcome = compression.compress_session(directory)

    assert outcome.status == "failed"
    assert outcome.reason == "verification failed"
    assert (directory / compression.PLAIN_FILENAME).read_bytes() == original
    assert compression.archive_path(directory) is None
    assert not list(directory.glob("*.tmp"))


def test_a_source_that_grows_after_publish_is_kept_and_the_archive_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer appended between the publish and the confirming re-stat.

    The archive is not the current content any more, so it must not stay as a
    stale second form: the pass removes it and keeps the source. This is the one
    rollback in the protocol that touches a VERIFIED archive on purpose.
    """
    config = _store(tmp_path)
    directory = _session(config, "grown01")
    source = directory / compression.PLAIN_FILENAME
    real_publish = compression._publish

    def publish_then_append(tmp: Path, destination: Path) -> None:
        real_publish(tmp, destination)
        with source.open("ab") as handle:
            handle.write(b'{"type": "message", "payload": {"role": "user", "content": "late"}}\n')
            handle.flush()
            os.fsync(handle.fileno())

    monkeypatch.setattr(compression, "_publish", publish_then_append)

    outcome = compression.compress_session(directory)

    assert outcome.status == "skipped"
    assert "changed" in outcome.reason
    assert source.exists()
    assert source.read_bytes().endswith(b'"late"}}\n')
    assert compression.archive_path(directory) is None
    assert not list(directory.glob("*.gz")) and not list(directory.glob("*.zst"))


def test_a_source_that_changes_before_publish_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _store(tmp_path)
    directory = _session(config, "growth2")
    source = directory / compression.PLAIN_FILENAME
    real_fsync = compression._fsync_file

    def fsync_then_touch(path: Path) -> None:
        real_fsync(path)
        os.utime(source, (time.time(), time.time()))

    monkeypatch.setattr(compression, "_fsync_file", fsync_then_touch)

    outcome = compression.compress_session(directory)

    assert outcome.status == "skipped"
    assert "changed" in outcome.reason
    assert source.exists()
    assert compression.archive_path(directory) is None
    assert not list(directory.glob("*.tmp"))


# ---------------------------------------------------------------------------
# Guards: each one skips with its own reason and touches nothing
# ---------------------------------------------------------------------------


def _arm_wake(config: Path, sid: str, directory: Path) -> None:
    from local_operator.wakes.store import entry_path

    path = entry_path(config, sid)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"id": sid, "kind": "once"}), encoding="utf-8")


def _arm_monitor(config: Path, sid: str, directory: Path) -> None:
    from local_operator.monitors.store import entry_path

    path = entry_path(config, sid)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"monitors": [{"pattern": "boom"}]}), encoding="utf-8")


def _claim(config: Path, sid: str, directory: Path) -> None:
    retention.claim_session(directory, os.getpid())


def _hold(config: Path, sid: str, directory: Path) -> None:
    assert cleanup.set_hold(config / "sessions", sid, reason="evidence", by="tests")


def _open_project(config: Path, sid: str, directory: Path) -> None:
    projects = config / "projects"
    projects.mkdir(parents=True, exist_ok=True)
    (projects / "proj1.json").write_text(
        json.dumps({"id": "proj1", "status": "active", "sessions": [sid]}), encoding="utf-8"
    )


def _active_parent(config: Path, sid: str, directory: Path) -> None:
    parent = config / "sessions" / "parent1"
    parent.mkdir(parents=True, exist_ok=True)
    (parent / compression.PLAIN_FILENAME).write_bytes(_transcript(turns=2))
    (parent / "subagent-roster.v1.json").write_text(
        json.dumps({"records": [{"session_dir": str(config / "sessions" / sid)}]}),
        encoding="utf-8",
    )


def _scratchpad_hazard(config: Path, sid: str, directory: Path) -> None:
    repo = directory / "scratchpad" / "repo"
    repo.mkdir(parents=True)
    env = {
        **os.environ,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
    }
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=env)
    (repo / "uncommitted.txt").write_text("work in progress", encoding="utf-8")


def _lock(config: Path, sid: str, directory: Path) -> None:
    assert compression.acquire_writer(directory)


def _live_lease(config: Path, sid: str, directory: Path) -> None:
    from local_operator import session_lease

    lease = session_lease.acquire_session_lease(directory, pid=os.getpid())
    assert lease is not None
    # Remove the legacy .session.pid mirror so this case exercises the
    # .execution-lease guard specifically (otherwise _claimed matches first).
    mirror = directory / retention.LIVE_MARKER_NAME
    if mirror.exists():
        mirror.unlink()


def _live_runtime(config: Path, sid: str, directory: Path) -> None:
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord

    run_dir = registry.run_dir(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    record = SessionRecord(
        pid=os.getpid(),
        kind="tui",
        session_id=sid,
        conversation_name="live",
        cwd=str(directory),
        model_label="test/m",
        control_port=0,
        control_key="k" * 32,
    )
    (run_dir / f"{os.getpid()}.json").write_text(json.dumps(record.to_json()), encoding="utf-8")


def _active_mesh_move(config: Path, sid: str, directory: Path) -> None:
    from local_operator.network import move_queue

    path = move_queue.record_path(config, sid)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"session_id": sid, "phase": "copying"}), encoding="utf-8")


def _restore_cooldown(config: Path, sid: str, directory: Path) -> None:
    (directory / compression.COOLDOWN_SIDECAR_NAME).write_text(
        json.dumps({"restored_at": time.time() - 60.0}), encoding="utf-8"
    )


CASES = {
    "live_dir": (_active_parent, "the current session"),
    "live_claim": (_claim, "claimed by a live process"),
    "live_lease": (_live_lease, "leased by a live process"),
    "live_runtime": (_live_runtime, "active runtime registered"),
    "active_mesh_move": (_active_mesh_move, "active mesh move"),
    "lock_busy": (_lock, "session in use"),
    "restore_cooldown": (_restore_cooldown, "recently restored"),
}


@pytest.mark.parametrize("case", sorted(CASES), ids=sorted(CASES))
def test_every_guard_skips_with_its_own_reason(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup, expected = CASES[case]
    config = _store(tmp_path, name=case)
    directory = _session(config, "guarded1")
    original = (directory / compression.PLAIN_FILENAME).read_bytes()
    kwargs: dict[str, object] = {}
    setup(config, "guarded1", directory)
    if case == "live_dir":
        # The session currently being BUILT is kept by identity, not by a probe
        # on disk, so this case only supplies the path.
        kwargs["live_dir"] = directory
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    try:
        result = compression.run_compression(config, _policy(), **kwargs)  # type: ignore[arg-type]
    finally:
        if case == "lock_busy":
            compression.release_writer(directory)

    assert [row.status for row in result.compressed] == []
    reasons = {row.reason for row in result.skipped_rows}
    assert any(expected in reason for reason in reasons), (case, reasons)
    assert (directory / compression.PLAIN_FILENAME).read_bytes() == original
    assert compression.archive_path(directory) is None


NON_BLOCKING_SIGNALS = {
    "armed_wake": _arm_wake,
    "armed_monitor": _arm_monitor,
    "operator_hold": _hold,
    "open_project": _open_project,
    "active_parent": _active_parent,
    "scratchpad_git": _scratchpad_hazard,
}


@pytest.mark.parametrize("case", sorted(NON_BLOCKING_SIGNALS), ids=sorted(NON_BLOCKING_SIGNALS))
def test_non_writer_retention_signals_do_not_block_compression(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wakes, monitors, open projects, active parent rosters, scratchpad git
    hazards, and operator holds protect DELETION, not reversible compression."""
    setup = NON_BLOCKING_SIGNALS[case]
    config = _store(tmp_path, name=case)
    directory = _session(config, "elig0001")
    original = (directory / compression.PLAIN_FILENAME).read_bytes()
    setup(config, "elig0001", directory)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")

    result = compression.run_compression(config, _policy())

    assert [row.session for row in result.compressed] == ["elig0001"], (case, result.skipped_rows)
    assert compression.archive_path(directory) is not None
    assert not (directory / compression.PLAIN_FILENAME).exists()
    # Scratchpad work is never touched by transcript compression.
    if case == "scratchpad_git":
        assert (directory / "scratchpad" / "repo" / "uncommitted.txt").read_text() == (
            "work in progress"
        )
    assert compression.restore_for_write(directory) is True
    assert (directory / compression.PLAIN_FILENAME).read_bytes() == original


def test_mail_and_open_asks_do_not_stop_a_reversible_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unread mail and an answerable ask hold a DELETION, not a rewrite.

    ``_keep_reason`` calls ``cleanup._transcript_write_guard``, not
    ``cleanup._guard``, because compression restores the transcript on open and
    never opens ``inbox.jsonl``/``asks.jsonl``. Pinned here as behaviour rather
    than as a call: on the real store this pass ran over 15 sessions older than
    the threshold and compressed NONE of them, all skipped on
    "has unread spooled mail" — a guard for an irreversible removal applied to a
    reversible one.
    """
    from local_operator.asks import store as ask_store
    from local_operator.session.runtime.inbox import INBOX_NAME

    config = _store(tmp_path)
    directory = _session(config, "mailed01")
    transcript = directory / compression.PLAIN_FILENAME
    stamp = transcript.stat().st_mtime
    # The inbox is part of the activity clock, so it is dated like the
    # transcript it arrived with: this session is old, merely mailed.
    inbox = directory / INBOX_NAME
    inbox.write_text('{"from": "peer"}\n', encoding="utf-8")
    os.utime(inbox, (stamp, stamp))
    assert ask_store.append_event(
        directory,
        {
            "ask_id": "ask-1",
            "kind": ask_store.EVENT_QUEUED,
            "at": ask_store.now_ms(),
            "expires_at": ask_store.now_ms() + 600_000,
            "timeout_s": 600,
        },
    )
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")

    result = compression.run_compression(config, _policy())

    assert [row.session for row in result.compressed] == ["mailed01"], result.skipped_rows
    assert compression.archive_path(directory) is not None
    assert not transcript.exists()
    # And the deletion guard still refuses the very same directory, which is
    # the point of the split: two questions, two answers.
    assert cleanup._guard(directory, config, time.time()) == "has unread spooled mail"


def test_the_pass_fails_closed_when_a_store_wide_guard_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _store(tmp_path)
    directory = _session(config, "unknow01")
    original = (directory / compression.PLAIN_FILENAME).read_bytes()

    def unreadable(*_args: object, **_kwargs: object) -> object:
        raise PermissionError("run/mobile: permission denied")

    monkeypatch.setattr("local_operator.session.runtime.registry.scan", unreadable)

    result = compression.run_compression(config, _policy())

    assert result.compressed == []
    assert result.skipped is not None and "cannot read" in result.skipped
    assert result.errors == 1
    assert (directory / compression.PLAIN_FILENAME).read_bytes() == original
    assert compression.archive_path(directory) is None


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------


def test_dry_run_lists_candidates_and_skip_reasons_and_changes_nothing(tmp_path: Path) -> None:
    config = _store(tmp_path)
    eligible = _session(config, "eligible")
    guarded = _session(config, "guarded2")
    _claim(config, "guarded2", guarded)
    (eligible / compression.PLAIN_FILENAME).read_bytes()

    before = {
        path.name: (
            path.stat().st_size,
            path.stat().st_mtime_ns,
            path.read_bytes() if path.is_file() else b"",
        )
        for path in sorted(eligible.iterdir())
    }
    before_guarded = {
        path.name: (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(guarded.iterdir())
    }

    result = compression.run_compression(config, _policy(), dry_run=True)

    assert result.dry_run
    assert [row.session for row in result.candidates] == ["eligible"]
    assert result.compressed == []
    assert any("claimed by a live process" in reason for reason in result.skipped_by_reason)
    after = {
        path.name: (
            path.stat().st_size,
            path.stat().st_mtime_ns,
            path.read_bytes() if path.is_file() else b"",
        )
        for path in sorted(eligible.iterdir())
    }
    assert after == before
    assert {
        path.name: (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(guarded.iterdir())
    } == before_guarded
    # A rehearsal creates no lock file, no cache and no log.
    assert (eligible / compression.LOCK_NAME).exists() is False
    assert (config / "cache").exists() is False
    assert not (config / "sessions" / compression.COMPRESSION_LOG_NAME).exists()


# ---------------------------------------------------------------------------
# Codecs
# ---------------------------------------------------------------------------


def test_the_suffix_drives_the_reader(tmp_path: Path) -> None:
    config = _store(tmp_path)
    directory = _session(config, "suffix01")
    body = _transcript(turns=5)

    outcome = compression.compress_session(directory, codec="gzip")
    assert outcome.codec == "gzip"
    gzip_archive = compression.archive_path(directory)
    assert gzip_archive is not None and gzip_archive.name == "transcript.jsonl.gz"
    assert compression.read_head(directory, 10) == body[:10]

    # The plain file wins whenever both exist (an interrupted restore), and an
    # unknown suffix is not an archive this build claims to read.
    (directory / compression.PLAIN_FILENAME).write_bytes(b"plain wins")
    assert compression.transcript_source(directory)[1] is None
    assert compression.archive_path(directory) is not None
    (directory / compression.PLAIN_FILENAME).unlink()
    assert compression.transcript_source(directory)[1] == "gzip"

    # An archive suffix this build does not know is NOT an archive it reads: the
    # session reads as having no transcript rather than as garbage.
    lonely = _session(config, "suffix02")
    (lonely / compression.PLAIN_FILENAME).unlink()
    (lonely / "transcript.jsonl.xz").write_bytes(b"whatever")
    assert compression.archive_path(lonely) is None
    assert compression.has_transcript(lonely) is False


def test_an_unknown_or_unavailable_codec_is_reported_never_absent(tmp_path: Path) -> None:
    config = _store(tmp_path)
    directory = _session(config, "nothere")
    source = directory / compression.PLAIN_FILENAME
    source.unlink()
    # A .zst archive and a build that cannot decode it is the cross-version case
    # the module documents; on 3.14 the same bytes are simply a corrupt archive.
    (directory / "transcript.jsonl.zst").write_bytes(b"\x28\xb5\x2f\xfd not really zstd")
    # Keyed on the DECODER, not the write codec: a 3.12/3.13 build with the
    # ``backports.zstd`` fallback writes gzip yet decodes zstd.
    if compression.zstd_decoder() is None:
        with pytest.raises(compression.ArchiveUnavailable):
            compression.read_head(directory, 64)
    else:
        with pytest.raises(compression.ArchiveCorrupt):
            compression.read_head(directory, 64)
    # Either way the session is NOT absent: listing and search still find it.
    assert compression.has_transcript(directory) is True
    assert compression.transcript_source(directory)[1] == "zstd"


def test_a_corrupt_archive_never_reads_as_an_empty_transcript(tmp_path: Path) -> None:
    config = _store(tmp_path)
    directory = _session(config, "corrupt1")
    compression.compress_session(directory, codec="gzip")
    archive = compression.archive_path(directory)
    assert archive is not None
    archive.write_bytes(archive.read_bytes()[:20])

    with pytest.raises(compression.ArchiveCorrupt):
        compression.read_head(directory, 64)
    with pytest.raises(compression.ArchiveCorrupt):
        compression.read_tail(directory, 64)
    with pytest.raises(compression.ArchiveCorrupt):
        list(compression.iter_lines(directory))
    assert compression.has_transcript(directory) is True
    # A corrupt archive is not restored over the truth: nothing is written.
    assert compression.restore_for_write(directory) is False
    assert compression.archive_path(directory) is not None
    assert not (directory / compression.PLAIN_FILENAME).exists()


def test_zstd_round_trip_when_this_interpreter_has_it(tmp_path: Path) -> None:
    pytest.importorskip("compression.zstd")
    config = _store(tmp_path)
    directory = _session(config, "zstd0001")
    body = (directory / compression.PLAIN_FILENAME).read_bytes()

    outcome = compression.compress_session(directory, codec="zstd")

    assert outcome.codec == "zstd"
    zstd_archive = compression.archive_path(directory)
    assert zstd_archive is not None and zstd_archive.name == "transcript.jsonl.zst"
    assert compression.read_head(directory, 100) == body[:100]
    assert compression.read_tail(directory, 100) == body[-100:]
    materialised = compression.transcript_for_read(directory)
    assert materialised is not None and materialised.read_bytes() == body


def test_gzip_and_zstd_archives_coexist_and_each_reads_by_suffix(tmp_path: Path) -> None:
    zstd = pytest.importorskip("compression.zstd")
    config = _store(tmp_path)
    first = _session(config, "mixed001")
    body = (first / compression.PLAIN_FILENAME).read_bytes()
    compression.compress_session(first, codec="gzip")
    assert compression.read_head(first, 32) == body[:32]

    # A .zst written alongside (simulating another runtime's archive) is read by
    # its suffix, not by whatever this build would write today.
    second = _session(config, "mixed002")
    second_body = (second / compression.PLAIN_FILENAME).read_bytes()
    (second / "transcript.jsonl.zst").write_bytes(zstd.compress(second_body))
    (second / compression.PLAIN_FILENAME).unlink()
    assert compression.read_head(second, 32) == second_body[:32]
    assert compression.transcript_source(second)[1] == "zstd"


# ---------------------------------------------------------------------------
# Cross-version READ: a 3.14-written .zst on a 3.12/3.13 runtime
# ---------------------------------------------------------------------------

#: A real archive written by CPython 3.14's ``compression.zstd`` (checksum flag
#: on, as :func:`compression._archive_writer` writes), committed as bytes so the
#: cross-version read is tested against the actual on-disk format rather than
#: against whatever this interpreter would produce. Field report: a 3.13 CLI's
#: mobile daemon could not decode the 3.14 desktop app's archives.
_PY314_BODY = b'{"kind":"fixture","written_by":"cpython-3.14"}\n'
_PY314_ZST = bytes.fromhex(
    "28b52ffd242f7901007b226b696e64223a2266697874757265222c227772697474656e5f6279"
    "223a2263707974686f6e2d332e3134227d0a0fad9275"
)


def _load_compression_isolated(
    monkeypatch: pytest.MonkeyPatch, *, stdlib: bool, backport: object | None
):
    """Execute compression.py's import block under a chosen set of zstd modules.

    Runs the module source as a FRESH module object (never a reload of the
    shared one: other modules hold its exception classes, and a reload would
    split their identity for every later test). ``sys.modules[name] = None``
    makes an import raise ImportError, which is how a 3.12/3.13 interpreter
    without the stdlib module behaves.
    """
    import importlib.util
    import sys
    import types

    if not stdlib:
        # Mirror the backports stand-in below: on Python 3.14 ``compression`` is
        # already imported with a ``zstd`` attribute, so ``from compression
        # import zstd`` reads that attribute before consulting sys.modules.
        empty_comp = types.ModuleType("compression")
        empty_comp.__path__ = []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "compression", empty_comp)
        monkeypatch.setitem(sys.modules, "compression.zstd", None)
    if backport is None:
        # Blocking ``backports.zstd`` alone is not enough: where the real
        # backport is installed (CI's 3.13 leg) the ``backports`` package is
        # already imported with a ``zstd`` attribute, and ``from backports
        # import zstd`` takes that attribute before consulting sys.modules.
        # An empty stand-in package (no ``zstd`` attribute, nothing on
        # ``__path__``) makes the import raise ImportError on any interpreter.
        empty = types.ModuleType("backports")
        empty.__path__ = []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "backports", empty)
        monkeypatch.setitem(sys.modules, "backports.zstd", None)
    else:
        package = types.ModuleType("backports")
        package.__path__ = []  # type: ignore[attr-defined]
        package.zstd = backport  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "backports", package)
        monkeypatch.setitem(sys.modules, "backports.zstd", backport)
    spec = importlib.util.spec_from_file_location("_compression_isolated", compression.__file__)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # ``@dataclass`` resolves its module through sys.modules while executing.
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_without_stdlib_zstd_the_backport_decodes_but_gzip_is_still_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    backport = types.ModuleType("backports.zstd")
    isolated = _load_compression_isolated(monkeypatch, stdlib=False, backport=backport)

    assert isolated._zstd is None
    assert isolated.zstd_decoder() is backport
    # The manager's decision, pinned: a decoder being importable must not
    # promote the write codec, or older builds sharing the store would be
    # handed .zst archives they cannot open.
    assert isolated.available_codec() == "gzip"


def test_without_any_zstd_the_decoder_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    isolated = _load_compression_isolated(monkeypatch, stdlib=False, backport=None)

    assert isolated.zstd_decoder() is None
    assert isolated.available_codec() == "gzip"


def test_the_read_path_decodes_through_the_fallback_not_the_write_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Routing, on ANY interpreter: reads go through ``_zstd_decoder``.

    A stand-in decoder module proves the read path asks the decoder slot even
    when ``_zstd`` (the write module) is absent — the exact 3.13 state that
    aborted the mobile daemon's bootstrap in the field.
    """
    import io
    import types

    opened: list[str] = []

    def _zstd_file(path: str, mode: str) -> io.BytesIO:
        opened.append(mode)
        return io.BytesIO(_PY314_BODY)

    fake = types.SimpleNamespace(ZstdFile=_zstd_file)
    monkeypatch.setattr(compression, "_zstd", None)
    monkeypatch.setattr(compression, "_zstd_decoder", fake)
    directory = _session(_store(tmp_path), "route001")
    (directory / compression.PLAIN_FILENAME).unlink()
    (directory / "transcript.jsonl.zst").write_bytes(_PY314_ZST)

    assert compression.read_head(directory, 1024) == _PY314_BODY
    assert opened == ["rb"]
    assert compression.available_codec() == "gzip"


def test_a_py314_archive_reads_through_the_backport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real backport decodes the real 3.14 bytes (skips where not installed)."""
    backport = pytest.importorskip("backports.zstd")
    monkeypatch.setattr(compression, "_zstd", None)
    monkeypatch.setattr(compression, "_zstd_decoder", backport)
    directory = _session(_store(tmp_path), "bport001")
    (directory / compression.PLAIN_FILENAME).unlink()
    (directory / "transcript.jsonl.zst").write_bytes(_PY314_ZST)

    assert compression.read_head(directory, 1024) == _PY314_BODY
    materialised = compression.transcript_for_read(directory)
    assert materialised is not None and materialised.read_bytes() == _PY314_BODY


def test_a_py314_archive_reads_on_whatever_decoder_this_build_has(tmp_path: Path) -> None:
    """Unpatched: stdlib on 3.14, backport on 3.12/3.13 installs of this package."""
    if compression.zstd_decoder() is None:
        pytest.skip("neither compression.zstd nor backports.zstd is importable here")
    directory = _session(_store(tmp_path), "native01")
    (directory / compression.PLAIN_FILENAME).unlink()
    (directory / "transcript.jsonl.zst").write_bytes(_PY314_ZST)

    assert compression.read_head(directory, 1024) == _PY314_BODY


# ---------------------------------------------------------------------------
# Listing: the clock must not move
# ---------------------------------------------------------------------------


def test_compression_does_not_move_the_activity_clock(tmp_path: Path) -> None:
    config = _store(tmp_path)
    fresh = _session(config, "recent01", age_days=1)
    _session(config, "old00001", age_days=60)
    ids = ("recent01", "old00001")
    before = {sid: retention.session_activity(config / "sessions" / sid) for sid in ids}
    assert before["old00001"] is not None

    result = compression.run_compression(config, _policy())

    assert [row.session for row in result.compressed] == ["old00001"]
    after = {sid: retention.session_activity(config / "sessions" / sid) for sid in ids}
    assert after == before
    assert (fresh / compression.PLAIN_FILENAME).exists()


def test_the_activity_file_set_names_the_archives() -> None:
    """``retention`` spells the archive names as literals; this pins them equal.

    The two must never drift: a missing name reads as "no clock" for every
    compressed session and silently reorders the picker and the cleanup policy's
    recent-N guard.
    """
    assert set(compression.ARCHIVE_FILENAMES) == {
        compression.PLAIN_FILENAME + suffix for suffix in compression.ARCHIVE_SUFFIXES.values()
    }
    assert retention.TRANSCRIPT_FILENAME == compression.PLAIN_FILENAME
    assert set(compression.ARCHIVE_FILENAMES) <= set(retention._ACTIVITY_FILES)


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def test_the_cache_is_reused_and_revalidated_against_the_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _store(tmp_path)
    directory = _session(config, "cache001")
    compression.compress_session(directory)
    entry = config / "cache" / "decompressed" / "cache001"

    first = compression.transcript_for_read(directory)
    assert first is not None and first.exists()
    writes = (entry / compression.PLAIN_FILENAME).stat().st_mtime_ns
    second = compression.transcript_for_read(directory)
    assert second == first
    assert (entry / compression.PLAIN_FILENAME).stat().st_mtime_ns == writes

    # A different archive invalidates the cache: the meta records the archive's
    # stat, and a mismatch must decode again rather than serve stale bytes.
    archive = compression.archive_path(directory)
    assert archive is not None
    archive.write_bytes(archive.read_bytes() + b"")  # same bytes, new mtime below
    os.utime(archive, (time.time() + 5, time.time() + 5))
    third = compression.transcript_for_read(directory)
    assert third is not None and third.exists()


@pytest.mark.parametrize("phase", ["before-decode", "after-decode", "before-metadata"])
def test_verified_cache_refuses_a_mismatching_archive_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    from types import SimpleNamespace

    config = _store(tmp_path)
    directory = _session(config, "cache001")
    assert compression.compress_session(directory, codec="gzip").status == "compressed"
    archive = compression.archive_path(directory)
    assert archive is not None
    expected = archive.stat()
    packed = archive.read_bytes()
    original = os.fstat
    gzip_open = compression.gzip.open
    write_metadata = compression._write_json_atomic
    checked_fds = []
    decoder_sources = []
    publishing_metadata = False

    def write_while_checking(path, payload, **kwargs):
        nonlocal publishing_metadata
        publishing_metadata = True
        return write_metadata(path, payload, **kwargs)

    def open_decoder(fileobj, mode):
        decoder_sources.append(fileobj.fileno() if hasattr(fileobj, "fileno") else None)
        return gzip_open(fileobj, mode)

    def fstat(fd: int):
        info = original(fd)
        if (info.st_dev, info.st_ino) == (expected.st_dev, expected.st_ino):
            checked_fds.append(fd)
            mismatch = (
                (phase == "before-decode" and not decoder_sources)
                or (phase == "after-decode" and len(checked_fds) == 2)
                or (phase == "before-metadata" and publishing_metadata)
            )
            if mismatch:
                return SimpleNamespace(
                    st_mode=info.st_mode,
                    st_dev=info.st_dev,
                    st_ino=info.st_ino + 1,
                    st_size=info.st_size,
                    st_mtime_ns=info.st_mtime_ns,
                    st_ctime_ns=info.st_ctime_ns,
                )
        return info

    with monkeypatch.context() as context:
        context.setattr(compression.os, "fstat", fstat)
        context.setattr(compression.gzip, "open", open_decoder)
        context.setattr(compression, "_write_json_atomic", write_while_checking)
        with pytest.raises(compression.ArchiveCorrupt, match="archive changed"):
            compression.transcript_for_read(directory, read_only=True, verify_source=True)
    assert len(set(checked_fds)) == 1
    assert decoder_sources == ([] if phase == "before-decode" else checked_fds[:1])
    entry = config / "cache" / "decompressed" / directory.name
    assert not (entry / ".meta.json").exists() and not list(entry.glob("*.tmp"))
    if phase != "before-metadata":
        assert not list(entry.iterdir())
    else:
        # The plain copy was already staged; without a witness it cannot be
        # reused. A new clean read must replace it rather than promote it.
        unverified = (entry / compression.PLAIN_FILENAME).stat()
        cached = compression.transcript_for_read(directory, read_only=True, verify_source=True)
        assert cached is not None and cached.stat().st_ino != unverified.st_ino
    assert archive.read_bytes() == packed and not compression.plain_path(directory).exists()


@pytest.mark.parametrize("codec", ["gzip", "zstd"])
def test_verified_cache_redecodes_without_a_held_descriptor_witness(
    tmp_path: Path, codec: str
) -> None:
    config = _store(tmp_path)
    body = _transcript()
    directory = _session(config, "cache001", body=body)
    if codec == "zstd":
        decoder = compression.zstd_decoder()
        if decoder is None:
            pytest.skip("no zstd decoder in this environment")
        compression.plain_path(directory).unlink()
        (directory / "transcript.jsonl.zst").write_bytes(decoder.compress(body))
    else:
        assert compression.compress_session(directory, codec="gzip").status == "compressed"
    archive = compression.archive_path(directory)
    assert archive is not None
    packed = archive.read_bytes()
    stamp = tuple(compression._cache_source_stamp(archive.stat()))

    cached = compression.transcript_for_read(directory, read_only=True)
    assert cached is not None
    previous = cached.stat()
    meta_path = cached.parent / ".meta.json"
    meta = json.loads(meta_path.read_text())
    # The previous metadata attested the same stats, but not the decoder FD.
    meta.pop("source_proof", None)
    meta_path.write_text(json.dumps(meta))
    assert not compression.verify_archive_cache_source(directory, archive, stamp, previous)
    assert compression.transcript_for_read(directory, read_only=True) == cached
    assert cached.stat().st_ino == previous.st_ino

    cold_receipts: list[compression.ArchiveReadProof] = []
    assert (
        compression.transcript_for_read(
            directory, read_only=True, verify_source=True, archive_proof=cold_receipts
        )
        == cached
    )
    verified = cached.stat()
    assert verified.st_ino != previous.st_ino and cached.read_bytes() == body
    assert compression.verify_archive_cache_source(directory, archive, stamp, verified)
    # The stricter publication remains usable by desktop's generation check.
    warm_receipts: list[compression.ArchiveReadProof] = []
    assert (
        compression.transcript_for_read(directory, read_only=True, archive_proof=warm_receipts)
        == cached
    )
    assert cold_receipts == warm_receipts and len(warm_receipts) == 1
    assert warm_receipts[0].for_descriptor(verified) == (
        archive.name,
        compression.journal_file_stamp(archive.stat()),
    )
    assert compression.transcript_for_read(directory, read_only=True, verify_source=True) == cached
    assert cached.stat().st_ino == verified.st_ino
    assert archive.read_bytes() == packed and not compression.plain_path(directory).exists()


@pytest.mark.parametrize("replace_archive", [True, False], ids=["archive", "decoded"])
def test_cache_identity_survives_same_size_mtime_replacement(
    tmp_path: Path, replace_archive: bool
) -> None:
    """The selected archive and the actual decoded file must both match the sidecar."""
    directory = _session(_store(tmp_path), "cache-alias")
    plain = directory / compression.PLAIN_FILENAME
    archive = plain.with_suffix(plain.suffix + ".gz")
    first, second = b"first archive body\n", b"other archive body\n"
    # Stored DEFLATE blocks remove compressor-specific size differences.
    archive.write_bytes(gzip.compress(first, compresslevel=0, mtime=0))
    plain.unlink()
    decoded = compression.transcript_for_read(directory, read_only=True)
    assert decoded is not None and decoded.read_bytes() == first
    cached_ino = decoded.stat().st_ino
    assert compression.transcript_for_read(directory, read_only=True) == decoded
    assert decoded.stat().st_ino == cached_ino

    target = archive if replace_archive else decoded
    replacement = target.with_name(target.name + ".replacement")
    replacement.write_bytes(
        gzip.compress(second, compresslevel=0, mtime=0) if replace_archive else second
    )
    prior = target.stat()
    os.utime(replacement, ns=(prior.st_atime_ns, prior.st_mtime_ns))
    os.replace(replacement, target)
    current = target.stat()
    assert (current.st_size, current.st_mtime_ns) == (prior.st_size, prior.st_mtime_ns)
    assert current.st_ino != prior.st_ino

    resolved = compression.transcript_for_read(directory, read_only=True)
    assert resolved is not None and resolved == decoded
    assert resolved.read_bytes() == (second if replace_archive else first)
    proof: list[compression.ArchiveReadProof] = []
    assert (
        compression.transcript_for_read(directory, read_only=True, archive_proof=proof) == resolved
    )
    (receipt,) = proof
    with resolved.open("rb") as handle:
        assert receipt.for_descriptor(os.fstat(handle.fileno())) == (
            archive.name,
            compression.journal_file_stamp(archive.stat()),
        )
    assert not plain.exists()


def test_cache_miss_does_not_remove_an_inflight_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """File and receipt publish separately; a third reader must not unlink the file."""
    body = _transcript(2)
    directory = _session(_store(tmp_path), "cache-publication", body=body)
    assert compression.compress_session(directory, codec="gzip").status == "compressed"
    archive = compression.archive_path(directory)
    assert archive is not None
    decoded = compression.transcript_for_read(directory, read_only=True)
    assert decoded is not None and decoded.read_bytes() == body
    new_file, allow_receipt, saw_miss, allow_replacement = (Event() for _ in range(4))
    original_write = compression._write_json_atomic
    original_decode = compression._materialise

    def gate_receipt(path, value, **kwargs):
        if path.name == ".meta.json" and not new_file.is_set():
            # The second writer has replaced the file, but the sidecar still
            # describes the first writer's inode. Keep that window open.
            new_file.set()
            assert allow_receipt.wait(5)
        return original_write(path, value, **kwargs)

    def gate_replacement(*args, **kwargs):
        saw_miss.set()
        assert allow_replacement.wait(5)
        return original_decode(*args, **kwargs)

    monkeypatch.setattr(compression, "_write_json_atomic", gate_receipt)
    monkeypatch.setattr(compression, "_materialise", gate_replacement)
    with ThreadPoolExecutor(max_workers=2) as pool:
        writer = pool.submit(original_decode, directory, archive, "gzip")
        try:
            assert new_file.wait(5)
            competing_reader = pool.submit(
                compression.transcript_for_read, directory, read_only=True
            )
            assert saw_miss.wait(5)
            allow_receipt.set()
            assert writer.result(5).read_bytes() == body
            allow_replacement.set()
            later = competing_reader.result(5)
            assert later is not None and later.read_bytes() == body
        finally:
            allow_receipt.set()
            allow_replacement.set()


@pytest.mark.parametrize("verify_source", [False, True], ids=["desktop", "verified"])
@pytest.mark.parametrize("held_receipt", [True, False], ids=["held-receipt", "missing-proof"])
def test_displaced_cache_publication_reuses_only_a_verified_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verify_source: bool, held_receipt: bool
) -> None:
    body = _transcript(4)
    directory = _session(_store(tmp_path), "competing-cache-readers", body=body)
    assert compression.compress_session(directory, codec="gzip").status == "compressed"
    archive = compression.archive_path(directory)
    assert archive is not None
    packed, digest = archive.read_bytes(), _sha(archive)
    preview = directory / compression.PREVIEW_SIDECAR_NAME
    preview_bytes = preview.read_bytes()
    first_file, winner_ready = Event(), Event()
    original_write = compression._write_json_atomic

    def gate_receipt(path, value, **kwargs):
        if path.name == ".meta.json" and not first_file.is_set():
            # The first reader has published its file but not its receipt. Hold
            # it until the second reader has published and validated both names.
            first_file.set()
            assert winner_ready.wait(5)
        return original_write(path, value, **kwargs)

    monkeypatch.setattr(compression, "_write_json_atomic", gate_receipt)
    loser_proof: list[compression.ArchiveReadProof] = []
    winner_proof: list[compression.ArchiveReadProof] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        loser = pool.submit(
            compression.transcript_for_read,
            directory,
            verify_source=verify_source,
            archive_proof=loser_proof,
        )
        try:
            assert first_file.wait(5)
            winner = pool.submit(
                compression.transcript_for_read,
                directory,
                read_only=True,
                verify_source=True,
                archive_proof=winner_proof,
            )
            cached = winner.result(5)
            assert cached is not None and cached.read_bytes() == body
            if not held_receipt:
                # Keep the generation pair but remove the held-decoder proof.
                meta_path = cached.parent / ".meta.json"
                meta = json.loads(meta_path.read_text())
                del meta["source_proof"]
                meta_path.write_text(json.dumps(meta))
        finally:
            winner_ready.set()
        if held_receipt:
            resolved = loser.result(5)
            assert resolved is not None
            assert resolved == cached and resolved.read_bytes() == body
            assert loser_proof == winner_proof and len(loser_proof) == 1
            with resolved.open("rb") as handle:
                assert loser_proof[0].for_descriptor(os.fstat(handle.fileno())) == (
                    archive.name,
                    compression.journal_file_stamp(archive.stat()),
                )
        else:
            with pytest.raises(compression.ArchiveCacheUnavailable, match="publication changed"):
                loser.result(5)
            assert not loser_proof
    assert archive.read_bytes() == packed and _sha(archive) == digest
    assert preview.read_bytes() == preview_bytes
    assert not compression.plain_path(directory).exists()


def test_a_damaged_archive_is_reported_as_damage_not_as_a_full_disk(tmp_path: Path) -> None:
    """m-1: a truncated archive must not read as "not enough space".

    The read-only resolver opened the archive's HEADER, then said "not enough space
    to make a temporary plain copy" whenever the cache copy failed — including when
    the failure was a MID-STREAM decode error. A support triage that follows that
    sentence frees a disk that was never full and never touches the damaged file.
    The two causes are typed now: ``ArchiveCorrupt`` names the decode, and
    ``ArchiveCacheUnavailable`` is reserved for the host.
    """
    config = _store(tmp_path)
    directory = _session(config, "corrupt1", body=_transcript(turns=20))
    assert compression.compress_session(directory).status == "compressed"
    archive = compression.archive_path(directory)
    assert archive is not None
    payload = archive.read_bytes()
    # Cut the LAST DECILE rather than half: the header and the first block still
    # read, so the failure lands mid-stream — exactly the shape the reviewer
    # reproduced, where the header-open succeeded and the old code then blamed the
    # disk.
    archive.write_bytes(payload[: len(payload) - max(1, len(payload) // 10)])

    with pytest.raises(compression.ArchiveCorrupt) as caught:
        compression.transcript_for_read(directory, read_only=True)
    message = str(caught.value)
    assert not isinstance(caught.value, compression.ArchiveCacheUnavailable)
    assert "not enough space" not in message, message
    assert archive.name in message, message
    assert "ended" in message or "decoded" in message, message
    # Unlike contention, a real decode failure still takes the compatibility
    # fallback, which also refuses to restore this genuinely truncated data.
    with pytest.raises(
        compression.ArchiveCorrupt, match="could not be decoded into a readable copy"
    ):
        compression.transcript_for_read(directory)
    # The archive is untouched and no plain file was published over it.
    assert archive.is_file()
    assert not (directory / compression.PLAIN_FILENAME).exists()


def test_a_full_cache_volume_is_reported_as_cache_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m-1, the other direction: a host with no room says so, and says exactly that.

    Read-only callers may not restore in place (that is the point of the flag), so the
    cache is their only route to a path. When it cannot be written the answer is the
    HOST fact, typed, and the archive is left exactly as it was.
    """
    config = _store(tmp_path)
    directory = _session(config, "fullcache1")
    assert compression.compress_session(directory).status == "compressed"
    archive = compression.archive_path(directory)
    assert archive is not None
    monkeypatch.setattr(compression, "_free_bytes", lambda path: 0)

    with pytest.raises(compression.ArchiveCacheUnavailable) as caught:
        compression.transcript_for_read(directory, read_only=True)
    message = str(caught.value)
    assert "not enough space" in message and archive.name in message, message
    # Typed apart from damage, so a caller can retry after freeing room.
    assert not isinstance(caught.value, compression.ArchiveCorrupt)
    assert archive.is_file()
    assert not (directory / compression.PLAIN_FILENAME).exists()


def test_the_cache_evicts_down_to_its_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _store(tmp_path)
    monkeypatch.setattr(compression, "CACHE_MAX_ENTRIES", 1)
    first = _session(config, "cacheA01")
    second = _session(config, "cacheB01")
    for directory in (first, second):
        compression.compress_session(directory)
        assert compression.transcript_for_read(directory) is not None

    root = config / "cache" / "decompressed"
    present = sorted(
        child.name for child in root.iterdir() if (child / compression.PLAIN_FILENAME).exists()
    )
    assert present == ["cacheB01"]
    # Eviction removes FILES only: this module may not remove a directory (the
    # deletion guard reserves rmdir for the cleanup remover), so the empty entry
    # directory is expected to stay.
    assert (root / "cacheA01").is_dir()


def test_a_session_outside_a_sessions_directory_uses_the_temp_cache_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compression.tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
    loose = tmp_path / "loose" / "sess-1"
    loose.mkdir(parents=True)
    (loose / compression.PLAIN_FILENAME).write_bytes(b"x")
    root = compression._cache_root(loose)
    assert root == tmp_path / "tmp" / "local-operator-decompressed" / "cache" / "decompressed"


# ---------------------------------------------------------------------------
# Policy, settings and the pass entry point
# ---------------------------------------------------------------------------


def test_policy_defaults_and_nested_reads() -> None:
    assert compression.DEFAULT_ENABLED is True
    assert compression.DEFAULT_AFTER_DAYS == 1
    assert compression.policy_from_config(_StubConfig()) == _policy(after_days=1)

    manager = compression.policy_from_config(
        _StubConfig(
            {
                ("session", "compression", "enabled"): False,
                ("session", "compression", "after_days"): 7,
            }
        )
    )
    assert manager == compression.CompressionPolicy(enabled=False, after_days=7)

    # A manager that cannot be read at all does not guess: the documented default
    # is ON, so nothing may run from a stub that cannot answer the switch.
    class Broken:
        def get_nested_value(self, path, default=None):  # noqa: ANN001, ANN201
            raise RuntimeError("no config")

    assert compression.policy_from_config(Broken()) == compression.CompressionPolicy()


def test_the_registry_defaults_match_the_consumers() -> None:
    from local_operator import settings_io

    enabled = settings_io.BY_KEY["session.compression.enabled"]
    after = settings_io.BY_KEY["session.compression.after_days"]
    assert enabled.kind is settings_io.Kind.BOOL
    assert enabled.default is compression.DEFAULT_ENABLED
    assert after.default == compression.DEFAULT_AFTER_DAYS
    assert after.minimum == compression.MIN_AFTER_DAYS
    assert after.maximum == compression.MAX_AFTER_DAYS
    assert after.unit == "days"
    assert after.gated_by == "session.compression.enabled"
    section = next(s for s in settings_io.SECTIONS if s.name == "session_compression")
    assert section.scope is settings_io.Scope.NEW_LAUNCH
    assert compression.COMPRESSION_PATH == ("session", "compression")
    assert enabled.path == compression.COMPRESSION_PATH + ("enabled",)
    assert after.path == compression.COMPRESSION_PATH + ("after_days",)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        pytest.param({}, {"past1day", "past30days"}, id="unset"),
        pytest.param({"after_days": 30}, {"past30days"}, id="explicit-30"),
        pytest.param({"enabled": False}, set(), id="disabled"),
    ],
)
def test_startup_compression_respects_the_inactivity_threshold(
    tmp_path: Path, overrides: dict[str, int | bool], expected: set[str]
) -> None:
    from local_operator.config import ConfigManager

    config = _store(tmp_path)
    if overrides:
        ConfigManager(config).set_config_value("session", {"compression": overrides})
    manager = ConfigManager(config)
    assert manager.get_nested_value(compression.COMPRESSION_PATH) == (overrides or None)

    # Use the transcript clock and a fixed pass time: exactly at the cutoff
    # stays plain, but one second beyond it is eligible.
    now = 1_800_000_000.0
    ages = {"at1day": 1, "past1day": 1 + 1 / DAY, "past30days": 30 + 1 / DAY}
    sessions = {
        sid: _session(config, sid, body=_transcript(word=sid), age_days=age, now=now)
        for sid, age in ages.items()
    }
    # A recent scratchpad write is not recorded transcript activity, and it is
    # not part of the payload that gets archived.
    pad = sessions["past1day"] / "scratchpad" / "notes.txt"
    pad.parent.mkdir()
    pad.write_bytes(b"Keep this work\n")
    os.utime(pad, (now, now))
    pad_mtime = pad.stat().st_mtime_ns

    result = compression.compress_from_config(manager, config, now=now)

    assert result.errors == 0
    assert result.skipped == ("disabled" if overrides.get("enabled") is False else None)
    assert {row.session for row in result.compressed} == expected
    for sid, directory in sessions.items():
        plain = compression.plain_path(directory)
        if sid in expected:
            assert compression.archive_path(directory) is not None
            assert not plain.exists()
            assert compression.restore_for_write(directory)
        assert compression.archive_path(directory) is None
        assert plain.read_bytes() == _transcript(word=sid)
    assert pad.read_bytes() == b"Keep this work\n"
    assert pad.stat().st_mtime_ns == pad_mtime


def test_switching_off_stops_new_compressions_but_never_hides_old_ones(tmp_path: Path) -> None:
    config = _store(tmp_path)
    first = _session(config, "before01")
    body = (first / compression.PLAIN_FILENAME).read_bytes()
    assert compression.compress_from_config(_StubConfig(), config).compressed

    second = _session(config, "after001")
    off = _StubConfig({("session", "compression", "enabled"): False})
    result = compression.compress_from_config(off, config)

    assert result.skipped == "disabled"
    assert result.compressed == []
    assert (second / compression.PLAIN_FILENAME).exists()
    # The switch is a writer policy only: reads never consult it.
    assert compression.has_transcript(first)
    assert compression.read_head(first, 16) == body[:16]
    assert compression.transcript_for_read(first) is not None


def test_the_pass_never_raises_into_the_maintenance_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _store(tmp_path)
    _session(config, "boom0001")

    def explode(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("unexpected")

    monkeypatch.setattr(compression, "run_compression", explode)

    result = compression.compress_from_config(_StubConfig(), config)

    assert result.errors == 1
    assert result.skipped is not None and "pass failed" in result.skipped


def test_the_log_and_summary_record_only_real_work(tmp_path: Path) -> None:
    config = _store(tmp_path)
    sessions = config / "sessions"
    recent = _session(config, "recent02", age_days=0.5)

    quiet = compression.compress_from_config(_StubConfig(), config)
    assert quiet.compressed == []
    assert not (sessions / compression.COMPRESSION_LOG_NAME).exists()
    assert not (sessions / compression.LAST_COMPRESSION_NAME).exists()

    _session(config, "old00002", age_days=90)
    worked = compression.compress_from_config(_StubConfig(), config)
    assert [row.session for row in worked.compressed] == ["old00002"]
    assert worked.bytes_after < worked.bytes_before

    rows = [
        json.loads(line)
        for line in (sessions / compression.COMPRESSION_LOG_NAME).read_text().splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    assert rows[0]["session"] == "old00002"
    assert rows[0]["actor"] == "startup"
    assert rows[0]["codec"] == worked.compressed[0].codec

    summary = json.loads((sessions / compression.LAST_COMPRESSION_NAME).read_text())
    assert summary["compressed"] == 1
    assert summary["bytes_before"] == worked.bytes_before
    assert (recent / compression.PLAIN_FILENAME).exists()


def test_the_budget_stops_cleanly_between_sessions(tmp_path: Path) -> None:
    config = _store(tmp_path)
    for index in range(3):
        _session(config, f"budget{index:02d}", age_days=90)

    calls = {"n": 0}

    def stop_after_first() -> bool:
        calls["n"] += 1
        return calls["n"] > 1

    result = compression.run_compression(config, _policy(), should_stop=stop_after_first)

    assert result.stopped is True
    assert len(result.compressed) == 1
    assert result.scanned == 3


# ---------------------------------------------------------------------------
# The search index must survive compression WITHOUT a re-digest
# ---------------------------------------------------------------------------


def test_the_index_entry_is_rewritten_in_place_and_never_redigested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _store(tmp_path)
    directory = _session(config, "search01", body=_transcript(turns=6, word="kangaroo"))
    index_file = search_index.index_path(config)
    digests = search_index.build_index(config, ["search01"])
    original_digest = digests["search01"]
    assert "kangaroo" in original_digest

    calls = {"n": 0}
    real = search_index.digest_transcript_read

    def counting(path: Path) -> tuple[str, bool]:
        calls["n"] += 1
        return real(path)

    monkeypatch.setattr(search_index, "digest_transcript_read", counting)

    outcome = compression.compress_session(directory)
    assert outcome.status == "compressed"
    assert calls["n"] == 0, "compression itself must not re-digest"

    archive = compression.archive_path(directory)
    assert archive is not None
    entry = json.loads(index_file.read_text())["entries"]["search01"]
    assert entry["codec"] == outcome.codec
    assert entry["signature"][0] == archive.stat().st_size
    assert entry["signature"][1] == archive.stat().st_mtime
    assert entry["digest"] == original_digest

    # A picker open over the compressed store reuses the entry: no decompression,
    # no re-digest, same digest string.
    again = search_index.build_index(config, ["search01"])
    assert calls["n"] == 0
    assert again["search01"] == original_digest
    assert search_index.search_digests(again, "kangaroo") == {"search01"}


def test_an_index_without_an_entry_for_the_session_is_left_alone(tmp_path: Path) -> None:
    config = _store(tmp_path)
    directory = _session(config, "search02")
    assert (
        search_index.record_archive(
            config, "search02", source=directory / compression.PLAIN_FILENAME, codec="gzip"
        )
        is False
    )
    assert search_index.index_path(config).exists() is False


# ---------------------------------------------------------------------------
# Stage B: every reader survives the archive
# ---------------------------------------------------------------------------
#
# The invariant these tests pin is the one the integration exists for: after a
# compression pass NOTHING in the product may treat the session as empty,
# unreadable or gone. Each test builds a plain twin with byte-identical rows and
# compares the two surfaces, so a reader that silently answers "no rows" for an
# archive fails against a real expectation rather than against a shape it made
# up.


def _journal(turns: int = 6) -> bytes:
    """A transcript of REAL rows (ids, timestamps, custom records).

    ``_transcript`` above is shape-enough for the codec tests; the readers below
    go through ``TranscriptEntry.from_json``, which drops a row without an
    ``id``/``type``, so the matrix needs the genuine envelope.
    """
    rows: list[dict[str, object]] = []
    for index in range(turns):
        role = "user" if index % 2 == 0 else "assistant"
        rows.append(
            {
                "id": f"row{index:03d}",
                "ts": 1700000000.0 + index,
                "type": "message",
                "payload": {
                    "kind": "message",
                    "role": role,
                    "content": [{"text": f"retention turn {index}"}],
                },
            }
        )
    rows.append(
        {
            "id": "todo001",
            "ts": 1700000100.0,
            "type": "custom",
            "payload": {
                "custom_type": "todo_snapshot",
                "details": {"items": [{"content": "ship"}]},
            },
        }
    )
    rows.append(
        {
            "id": "name001",
            "ts": 1700000101.0,
            "type": "custom",
            "payload": {
                "custom_type": "conversation_name",
                "details": {"text": "Retention work", "user_set": True},
            },
        }
    )
    # Compact separators, exactly as ``TranscriptEntry.to_json`` writes them: the
    # byte-needle readers (``find_row_for_custom_type`` and friends) search for
    # ``"custom_type":"x"`` with no space, so a spaced fixture would exercise the
    # parse-walk fallback instead of the fast path this matrix is comparing.
    return b"".join(json.dumps(row, separators=(",", ":")).encode() + b"\n" for row in rows)


def _twin_store(tmp_path: Path, name: str = "twin") -> tuple[Path, Path, Path]:
    """``(config, plain_dir, archived_dir)``: identical journals, one compressed.

    The plain twin is kept FRESH (``age_days=0``) so the pass leaves it alone —
    a reader comparison against a second archive would prove nothing.
    """
    config = _store(tmp_path, name=name)
    plain = _session(config, "plain001", body=_journal(), age_days=0)
    archived = _session(config, "arch0001", body=_journal())
    result = compression.run_compression(config, _policy())
    assert [row.session for row in result.compressed] == ["arch0001"], result
    assert compression.archive_path(archived) is not None
    return config, plain, archived


def _rows(page: object) -> list[tuple[str, float, str, dict[str, object]]]:
    entries = getattr(page, "entries")
    return [(entry.id, entry.ts, entry.type, dict(entry.payload)) for entry in entries]


def test_every_transcript_reader_returns_the_same_rows_from_an_archive(
    tmp_path: Path,
) -> None:
    from local_operator.session import transcript

    _config, plain, archived = _twin_store(tmp_path)

    assert _rows(transcript.read_transcript_page(plain, limit=4)) == _rows(
        transcript.read_transcript_page(archived, limit=4)
    )
    assert _rows(transcript.read_transcript_page(archived, before_id="row004", limit=3)) == _rows(
        transcript.read_transcript_page(plain, before_id="row004", limit=3)
    )
    assert _rows(transcript.read_transcript_page(archived, around_id="row002", limit=3)) == _rows(
        transcript.read_transcript_page(plain, around_id="row002", limit=3)
    )

    for custom_type in ("todo_snapshot", "conversation_name"):
        plain_hit = transcript.find_row_for_custom_type(plain, custom_type)
        archived_hit = transcript.find_row_for_custom_type(archived, custom_type)
        assert plain_hit is not None and archived_hit is not None
        assert plain_hit[1] == archived_hit[1]
        assert transcript.read_latest_custom_entry(
            archived, custom_type
        ) == transcript.read_latest_custom_entry(plain, custom_type)
        assert transcript.read_custom_entries(
            archived, custom_type
        ) == transcript.read_custom_entries(plain, custom_type)

    assert transcript.read_entry_by_id(archived, "row003") == transcript.read_entry_by_id(
        plain, "row003"
    )
    assert transcript.read_latest_custom(archived, "todo_snapshot") == (
        transcript.read_latest_custom(plain, "todo_snapshot")
    )

    plain_suffix = transcript.read_replay_suffix(plain, checkpoint_types="todo_snapshot")
    archived_suffix = transcript.read_replay_suffix(archived, checkpoint_types="todo_snapshot")
    assert archived_suffix.entries == plain_suffix.entries
    assert archived_suffix.through_present is plain_suffix.through_present
    assert archived_suffix.bytes_read > 0

    # The whole-file probe resolves too: an archive whose every row is
    # bookkeeping must answer for the file it actually holds.
    resolved = compression.transcript_for_read(archived)
    assert resolved is not None
    assert transcript.transcript_is_bookkeeping_only(resolved) is False


@pytest.mark.asyncio
async def test_a_transcript_on_an_archive_restores_appends_and_keeps_every_row(
    tmp_path: Path,
) -> None:
    from local_operator.session.transcript import Transcript

    _config, plain, archived = _twin_store(tmp_path)
    original = _journal()
    assert compression.archive_path(archived) is not None

    live = Transcript(archived)
    try:
        assert compression.archive_path(archived) is None
        assert (archived / compression.PLAIN_FILENAME).read_bytes() == original
        await live.append_custom("note", {"text": "after restore"})
        reread = Transcript(archived)
        try:
            assert [entry.id for entry in reread.entries()][:1] == ["row000"]
            assert reread.latest_custom("note") == {"text": "after restore"}
            assert (archived / compression.PLAIN_FILENAME).read_bytes().startswith(original)
        finally:
            reread.close()
    finally:
        live.close()

    # The lock is released: a fresh instance (and the compressor) may take it.
    assert compression.acquire_writer(archived) is True
    compression.release_writer(archived)


def test_listing_order_and_previews_are_identical_before_and_after_a_pass(
    tmp_path: Path,
) -> None:
    from local_operator.resume import (
        recent_session_rows,
        recent_sessions,
        session_preview,
    )

    config = _store(tmp_path, name="listing")
    one = _session(config, "list0001", body=_journal(), age_days=40)
    two = _session(config, "list0002", body=_journal(turns=9), age_days=20)
    (one / "title.json").write_text(json.dumps({"text": "One"}), encoding="utf-8")
    (two / "title.json").write_text(json.dumps({"text": "Two"}), encoding="utf-8")

    order_before = recent_sessions(config)
    names_before = [(row.id, row.name) for row in recent_session_rows(config)]
    previews_before = {sid: session_preview(config / "sessions" / sid) for sid, _ in order_before}

    result = compression.run_compression(config, _policy())
    assert [row.session for row in result.compressed] == ["list0001"]

    assert recent_sessions(config) == order_before
    assert [(row.id, row.name) for row in recent_session_rows(config)] == names_before
    for sid, _mtime in order_before:
        assert session_preview(config / "sessions" / sid) == previews_before[sid]


def test_search_finds_a_compressed_session_and_its_page_reads(tmp_path: Path) -> None:
    from local_operator.session import transcript
    from local_operator.session.session_search import search_store

    config = _store(tmp_path, name="search")
    archived = _session(config, "search01", body=_journal())
    result = compression.run_compression(config, _policy())
    assert [row.session for row in result.compressed] == ["search01"]

    matches = search_store(config, "retention turn 3")
    assert "search01" in [match.row.id for match in matches]
    page = transcript.read_transcript_page(archived, limit=10)
    assert "row003" in [entry.id for entry in page.entries]


def test_a_source_that_vanishes_after_publish_keeps_the_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1: only a source that is PRESENT AND DIFFERENT may retire its archive."""
    config = _store(tmp_path, name="vanished")
    directory = _session(config, "gone0001")
    original = (directory / compression.PLAIN_FILENAME).read_bytes()

    real = compression._stat_sig
    calls = {"n": 0}

    def stat_sig(path: Path) -> object:
        calls["n"] += 1
        if calls["n"] == 3:  # sig0, pre-publish, post-publish
            return None  # the plain file VANISHED between publish and unlink
        return real(path)

    monkeypatch.setattr(compression, "_stat_sig", stat_sig)

    outcome = compression.compress_session(directory, codec=compression.available_codec())

    assert outcome.status == "compressed", outcome.reason
    archive = compression.archive_path(directory)
    assert archive is not None, "the archive is the only surviving copy and was removed"
    assert archive.read_bytes()
    assert compression.restore_for_write(directory) is True
    assert (directory / compression.PLAIN_FILENAME).read_bytes() == original


def test_a_flipped_byte_in_a_zstd_archive_is_detected(tmp_path: Path) -> None:
    """R2: zstd frames carry a checksum, so corruption fails at decode like gzip's CRC."""
    pytest.importorskip("compression.zstd")
    config = _store(tmp_path, name="corrupt")
    directory = _session(config, "zstd0001", body=_journal(turns=40))
    outcome = compression.compress_session(directory, codec="zstd")
    assert outcome.status == "compressed", outcome.reason
    archive = compression.archive_path(directory)
    assert archive is not None and archive.suffix == ".zst"

    data = bytearray(archive.read_bytes())
    data[len(data) // 2] ^= 0xFF
    archive.write_bytes(bytes(data))

    with pytest.raises(compression.ArchiveError):
        compression.read_head(directory, 4096)
    assert compression.restore_for_write(directory) is False
    assert compression.archive_path(directory) is not None


def test_post_restore_cooldown_blocks_immediate_recompression_and_expires_after_24h(
    tmp_path: Path,
) -> None:
    """Restoring a compressed session stamps a 24h cooldown sidecar so a zero-turn
    wake does not bounce compress->wake->compress within 24h, without moving the
    activity clock."""
    config = _store(tmp_path, name="cooldown")
    now = 1_800_000_000.0
    directory = _session(config, "wake0001", age_days=10, now=now)
    _arm_wake(config, "wake0001", directory)
    activity_before = retention.session_activity(directory)

    first = compression.run_compression(config, _policy(after_days=1), now=now)
    assert [row.session for row in first.compressed] == ["wake0001"]
    assert compression.has_transcript(directory)

    # Waking / restoring for write restores plain file & stamps cooldown, keeping activity clock.
    assert compression.restore_for_write(directory, now=now + 60.0) is True
    assert (directory / compression.COOLDOWN_SIDECAR_NAME).is_file()
    assert retention.session_activity(directory) == activity_before

    # Within 24h (even with zero new turns), sweep skips with "recently restored".
    within = compression.run_compression(config, _policy(after_days=1), now=now + 3600.0)
    assert within.compressed == []
    assert any("recently restored" in row.reason for row in within.skipped_rows)

    # After 24h cooldown expires, the session compresses cleanly again and drops stale cooldown.
    after = compression.run_compression(
        config, _policy(after_days=1), now=now + 60.0 + compression.POST_RESTORE_COOLDOWN_S + 1.0
    )
    assert [row.session for row in after.compressed] == ["wake0001"]
    assert not (directory / compression.COOLDOWN_SIDECAR_NAME).exists()


def test_a_fork_of_a_compressed_parent(tmp_path: Path) -> None:
    from local_operator import fork as fork_module
    from local_operator.session.transcript import Transcript

    config, _plain, archived = _twin_store(tmp_path, name="fork")
    original = _journal()
    sessions = config / "sessions"

    whole = fork_module.fork_session(config, "arch0001")
    whole_dir = sessions / whole
    # Whole-directory fork: the archive is COPIED as-is and the fork restores it
    # on first open.
    assert compression.archive_path(whole_dir) is not None
    assert not (whole_dir / compression.PLAIN_FILENAME).exists()
    opened = Transcript(whole_dir)
    try:
        assert (whole_dir / compression.PLAIN_FILENAME).read_bytes() == original
    finally:
        opened.close()

    filtered = fork_module.fork_session(config, "arch0001", exclude_entry_ids=frozenset({"row003"}))
    filtered_dir = sessions / filtered
    assert compression.archive_path(filtered_dir) is None
    body = (filtered_dir / compression.PLAIN_FILENAME).read_bytes()
    assert "row003" not in [entry.id for entry in Transcript(filtered_dir).entries()]
    assert "row002" in body.decode()
    assert b"row002" in body


def test_carry_reads_the_decompressed_payload(tmp_path: Path) -> None:
    from local_operator.network import carry

    _config, plain, archived = _twin_store(tmp_path, name="carry")
    assert carry.latest_custom_details(archived, "todo_snapshot") == {
        "items": [{"content": "ship"}]
    }
    assert carry.latest_custom_details(archived, "todo_snapshot") == carry.latest_custom_details(
        plain, "todo_snapshot"
    )


def test_prewarm_and_anchor_skip_an_archived_session(tmp_path: Path) -> None:
    from local_operator.session import index_prewarm, tail_anchor

    config, _plain, archived = _twin_store(tmp_path, name="prewarm")
    stale = archived / tail_anchor.ANCHOR_FILENAME
    stale.write_text("{}", encoding="utf-8")

    assert archived.name not in index_prewarm.sessions_needing_warm(config)
    assert archived.name not in index_prewarm.sessions_needing_replay(config)
    assert tail_anchor.build_anchor(archived) is None
    assert not stale.exists()


def test_the_cache_gate_budgets_the_decompressed_write(tmp_path: Path) -> None:
    """n2: the write is the DECOMPRESSED size, so the reserve means what it says.

    ``_materialise`` writes plain bytes, so budgeting the archive's compressed
    size left a cache volume that had just over ``archive + reserve`` free to be
    filled to roughly ``4x archive`` — below the documented reserve. 5x is the
    explicit estimate; below it the typed host error says so, which a WRITING
    caller turns into the restore-in-place fallback (review m-1 split that error
    from ``ArchiveCorrupt``).
    """
    config = _store(tmp_path)
    body = _transcript(turns=20)
    directory = _session(config, "cachemem", body=body)
    outcome = compression.compress_session(directory)
    assert outcome.status == "compressed"
    archive = compression.archive_path(directory)
    assert archive is not None
    archive_size = archive.stat().st_size

    real_free = compression._free_bytes
    try:
        # Just over the OLD budget (archive + reserve) but under the real one
        # (5x archive + reserve), independent of codec compression ratio.
        tight = archive_size + compression.CACHE_FREE_RESERVE_BYTES + max(1, archive_size // 2)
        compression._free_bytes = lambda path: tight  # type: ignore[assignment]
        with pytest.raises(compression.ArchiveCacheUnavailable):
            compression._materialise(directory, archive, outcome.codec)

        roomy = archive_size * compression.CACHE_EXPANSION_ESTIMATE + 1024
        compression._free_bytes = lambda path: roomy + compression.CACHE_FREE_RESERVE_BYTES
        cached = compression._materialise(directory, archive, outcome.codec)
        assert cached is not None and cached.exists()
        assert cached.read_bytes() == body
    finally:
        compression._free_bytes = real_free  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# PR 1: Seekable multi-frame Zstd, zero-materialization reads, folding, caches & sweeps
# ---------------------------------------------------------------------------


def _multi_frame_jsonl(num_rows: int = 120, payload_size: int = 18_000) -> bytes:
    """Multi-frame JSONL transcript (> 2 MiB across >= 4 512 KiB frames) including
    a single line larger than 512 KiB to exercise line-aligned framing."""
    rows: list[str] = []
    for idx in range(num_rows):
        role = "user" if idx % 2 == 0 else "assistant"
        body = (
            f"giant-row-{idx}-" + ("G" * (600 * 1024))
            if idx == num_rows // 2
            else f"turn-{idx:04d}-" + (chr(65 + (idx % 26)) * payload_size)
        )
        rows.append(
            json.dumps(
                {
                    "id": f"mf{idx:04d}",
                    "ts": 1_700_000_000.0 + idx,
                    "type": "message",
                    "payload": {
                        "role": role,
                        "content": [{"type": "text", "text": body}],
                    },
                },
                separators=(",", ":"),
            )
        )
    # Add a compaction near the tail so read_replay_suffix stops cleanly in tail frames.
    rows.append(
        json.dumps(
            {
                "id": "mfcomp01",
                "ts": 1_700_001_000.0,
                "type": "compaction",
                "payload": {
                    "summary": "tail summary",
                    "first_kept_entry_id": f"mf{num_rows - 4:04d}",
                    "tokens_before": 50_000,
                },
            },
            separators=(",", ":"),
        )
    )
    rows.append(
        json.dumps(
            {
                "id": "mftail01",
                "ts": 1_700_001_001.0,
                "type": "message",
                "payload": {
                    "role": "user",
                    "content": [{"type": "text", "text": "final tail message"}],
                },
            },
            separators=(",", ":"),
        )
    )
    return ("\n".join(rows) + "\n").encode("utf-8")


def test_seekable_zstd_round_trip_zero_materialization_and_lru(tmp_path: Path) -> None:
    """Seekable multi-frame zstd round-trips across SeekableTranscriptFile,
    ZstdFile, read_tail_window, read_replay_suffix, read_transcript_page, and
    condensed_reader with ZERO writes to cache/decompressed/ and bounded 4-frame LRU."""
    zstd_mod = compression.zstd_decoder()
    if zstd_mod is None:
        pytest.skip("no zstd decoder available in this Python environment")

    from local_operator.session import condensed_reader, transcript

    config = _store(tmp_path, name="seekable")
    plain_dir = _session(config, "plain001", body=_multi_frame_jsonl())
    arch_dir = config / "sessions" / "archzst1"
    arch_dir.mkdir(parents=True)
    body = (plain_dir / compression.PLAIN_FILENAME).read_bytes()
    archive = arch_dir / "transcript.jsonl.zst"

    digest, total, wrote_table = compression._write_seekable_zstd(
        iter([body]), archive, zstd_mod=zstd_mod
    )
    assert wrote_table is True
    assert total == len(body)
    assert digest == hashlib.sha256(body).hexdigest()

    # Standard concatenated zstd tools decode the full stream natively (skippable ignored).
    with zstd_mod.ZstdFile(archive, "rb") as zf:
        assert zf.read() == body
    assert zstd_mod.decompress(archive.read_bytes()) == body
    compression._verify_seekable_archive(archive, len(body))

    # SeekableTranscriptFile: >= 5 frames, bounded 4-frame LRU, full seek/tell/readline parity.
    with compression.SeekableTranscriptFile(archive) as sf:
        assert sf.num_frames >= 5
        assert sf.logical_size == len(body)
        assert sf.readable() and sf.seekable() and not sf.writable()
        # Walk every frame to prove LRU evicts cleanly and never exceeds 4 entries.
        for offset in range(0, len(body), compression.SEEKABLE_FRAME_TARGET_BYTES // 2):
            sf.seek(offset, os.SEEK_SET)
            assert sf.tell() == offset
            chunk = sf.read(128)
            assert chunk == body[offset : offset + 128]
            assert len(sf._cache) <= 4
        # SEEK_END & SEEK_CUR & readline checks.
        sf.seek(-100, os.SEEK_END)
        assert sf.tell() == len(body) - 100
        assert sf.read(50) == body[-100:-50]
        sf.seek(10, os.SEEK_CUR)
        assert sf.read(40) == body[-40:]
        sf.seek(0)
        first_line = sf.readline()
        assert first_line == body.splitlines(keepends=True)[0]
        # Negative seek raises ValueError.
        with pytest.raises(ValueError):
            sf.seek(-1, os.SEEK_SET)

    # Zero materialization into cache/decompressed/ across all 4 fast readers!
    cache_dir = config / "cache" / "decompressed"
    assert not cache_dir.exists()

    tail, trunc = compression.read_tail_window(arch_dir, 4096)
    assert trunc is True and tail == body[-4096:]

    plain_suffix = transcript.read_replay_suffix(plain_dir)
    arch_suffix = transcript.read_replay_suffix(arch_dir)
    assert arch_suffix.entries == plain_suffix.entries
    assert arch_suffix.through_present is plain_suffix.through_present

    plain_tail_page = transcript.read_transcript_page(plain_dir, limit=5)
    arch_tail_page = transcript.read_transcript_page(arch_dir, limit=5)
    assert arch_tail_page.entries == plain_tail_page.entries
    assert arch_tail_page.has_more is plain_tail_page.has_more
    assert arch_tail_page.source_is_plain is False
    assert arch_tail_page.archive_generation is not None

    plain_before = transcript.read_transcript_page(plain_dir, before_id="mf0080", limit=4)
    arch_before = transcript.read_transcript_page(arch_dir, before_id="mf0080", limit=4)
    assert arch_before.entries == plain_before.entries

    plain_around = transcript.read_transcript_page(plain_dir, around_id="mf0060", limit=5)
    arch_around = transcript.read_transcript_page(arch_dir, around_id="mf0060", limit=5)
    assert arch_around.entries == plain_around.entries
    assert arch_around.has_more is plain_around.has_more
    assert arch_around.has_newer is plain_around.has_newer

    plain_cond = condensed_reader.read_condensed_tail_streaming(plain_dir, limit_turns=4)
    arch_cond = condensed_reader.read_condensed_tail_streaming(arch_dir, limit_turns=4)
    assert [e["id"] for e in arch_cond.entries] == [e["id"] for e in plain_cond.entries]
    assert arch_cond.source_is_plain is False
    assert arch_cond.archive_generation is not None

    # Confirm ZERO writes to cache/decompressed/ happened during any of those reads!
    assert not cache_dir.exists()


def test_seekable_zstd_empty_and_corrupt_footer_fallback_and_corrupt_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty input writes a valid seekable stream; corrupt seek-table payload falls
    back cleanly to streaming/cache; corrupt data frame raises ArchiveCorrupt."""
    zstd_mod = compression.zstd_decoder()
    if zstd_mod is None:
        pytest.skip("no zstd decoder available in this Python environment")

    # 1. Empty input (0 bytes) produces valid seekable archive.
    empty_zst = tmp_path / "empty.zst"
    digest, total, wrote = compression._write_seekable_zstd(iter([]), empty_zst, zstd_mod=zstd_mod)
    assert wrote is True and total == 0 and digest == hashlib.sha256(b"").hexdigest()
    compression._verify_seekable_archive(empty_zst, 0)
    with compression.SeekableTranscriptFile(empty_zst) as sf:
        assert sf.logical_size == 0
        assert sf.read() == b""
        assert sf.readline() == b""

    # 2. Corrupt seek table entry payload (while skippable header remains valid so
    #    libzstd still skips the skippable frame): SeekableTranscriptFile refuses it
    #    and read_tail_window + open_seekable_transcript fall back cleanly!
    config = _store(tmp_path, name="corrupt_footer")
    directory = config / "sessions" / "cf000001"
    directory.mkdir(parents=True)
    body = _transcript(turns=20)
    archive = directory / "transcript.jsonl.zst"
    compression._write_seekable_zstd(
        iter([body]), archive, zstd_mod=zstd_mod, target_frame_bytes=2048
    )
    raw = bytearray(archive.read_bytes())
    # Corrupt the first frame's decompressed_size inside the seek table payload
    # (17 bytes from EOF for a multi-frame table: footer is last 9 bytes, entries before it).
    raw[-17] ^= 0xFF
    # Also corrupt comp_size so comp_pos != table_start, guaranteeing _parse_seek_table -> None.
    raw[-21] ^= 0xFF
    archive.write_bytes(bytes(raw))

    assert compression.SeekableTranscriptFile.try_open(archive) is None
    with pytest.raises(compression.ArchiveCorrupt):
        compression.SeekableTranscriptFile(archive)
    # read_tail_window falls back to streaming ZstdFile (libzstd skips the skippable frame).
    tail, trunc = compression.read_tail_window(directory, 200)
    assert trunc is True and tail == body[-200:]
    # open_seekable_transcript falls back to transcript_for_read cleanly.
    opened = compression.open_seekable_transcript(directory)
    assert opened is not None
    handle, size, is_plain = opened
    with handle:
        assert is_plain is False and size == len(body)
        assert handle.read() == body

    # 3. Corrupt compressed data frame raises ArchiveCorrupt (checksum_flag=1).
    bad_dir = config / "sessions" / "cf000002"
    bad_dir.mkdir(parents=True)
    bad_archive = bad_dir / "transcript.jsonl.zst"
    compression._write_seekable_zstd(
        iter([body]), bad_archive, zstd_mod=zstd_mod, target_frame_bytes=2048
    )
    bad_raw = bytearray(bad_archive.read_bytes())
    bad_raw[12] ^= 0xFF  # flip byte inside frame 0 payload
    bad_archive.write_bytes(bytes(bad_raw))
    with compression.SeekableTranscriptFile(bad_archive) as sf:
        with pytest.raises(compression.ArchiveCorrupt):
            sf.read(64)

    # 4. Simulate Python 3.12 reading a seekable .zst via backports.zstd (_zstd = None).
    bp_dir = config / "sessions" / "bp312001"
    bp_dir.mkdir(parents=True)
    bp_archive = bp_dir / "transcript.jsonl.zst"
    compression._write_seekable_zstd(
        iter([body]), bp_archive, zstd_mod=zstd_mod, target_frame_bytes=2048
    )
    monkeypatch.setattr(compression, "_zstd", None)
    monkeypatch.setattr(compression, "_zstd_decoder", zstd_mod)
    assert compression.available_codec() == "gzip"
    bp_opened = compression.open_seekable_transcript(bp_dir)
    assert bp_opened is not None
    bp_handle, bp_size, bp_plain = bp_opened
    with bp_handle:
        assert isinstance(bp_handle, compression.SeekableTranscriptFile)
        assert bp_plain is False and bp_size == len(body)
        assert bp_handle.read() == body


@pytest.mark.asyncio
async def test_pre_compression_folding_parity_and_held_lossless(tmp_path: Path) -> None:
    """Pre-compression folding shrinks superseded compactions (>2), pre-cut
    native_replay, oversized non-allowlisted tool details, collapsible customs,
    and pending prunes while preserving full parity across build_llm_history,
    _skeleton, condensed_projection, and fork_snapshot — and held sessions stay
    100% lossless byte-for-byte."""
    from local_operator.harness.types import Message, TextContent, ToolCall
    from local_operator.session import condensed_reader, transcript

    config = _store(tmp_path, name="fold_parity")
    sessions = config / "sessions"

    async def _build_bloated(sid: str) -> Path:
        directory = sessions / sid
        t = transcript.Transcript(directory)
        try:
            u0 = Message.user("turn 0")
            await t.append_message(u0)
            a0 = Message(
                role="assistant",
                content=[TextContent(text="reply 0")],
                tool_calls=[ToolCall(id="tc0", name="bash", arguments={"cmd": "echo hi"})],
                provider_payload={"native_replay": {"cipher": "N" * 16_000}},
            )
            await t.append_message(a0)
            tool0 = Message(
                role="tool",
                content=[TextContent(text="tool out 0")],
                tool_call_id="tc0",
                tool_name="bash",
                provider_payload={
                    "context_shrunk_here": True,
                    "details": {
                        "search_cost": 0.03,
                        "cost_usd": 0.05,
                        "receipt_id": "rcpt-0",
                        "artifacts": [{"digest": "a" * 32, "meta": "M" * 6000}],
                        "ask_gate": {"hidden": False},
                        "__fault": "ok",
                        "conversation_id": "conv-1",
                        "ask_id": "ask-1",
                        "job_id": "job-1",
                        "video_job_id": "vj-1",
                        "op": "exec",
                        "path": "/tmp/a",
                        "exit_code": 0,
                        "timed_out": False,
                        "small_ok": "kept",
                        "huge_diff": "D" * 10_000,
                        "huge_stdout": "O" * 10_000,
                    },
                },
            )
            await t.append_message(tool0)
            # Superseded collapsible customs + preserved non-collapsible customs.
            for idx in range(3):
                await t.append_custom("system_prefix", {"blocks": [f"sys-{idx}"]})
                await t.append_custom("active_model_route", {"route": f"r-{idx}"})
                await t.append_custom(
                    "mesh_credential_binding.v1", {"provider": f"p-{idx}", "acct": idx}
                )
                await t.append_custom("hub_communication", {"seq": idx})
                await t.append_custom("file_provenance_v1", {"proof": idx})
            u1 = Message.user("turn 1")
            await t.append_message(u1)
            await t.append_compaction(
                "summary-0",
                u1.id,
                1000,
                preserved_user_turns=[{"id": u0.id, "text": "turn 0"}],
                preserve_data={
                    "snapcompact": {"png": "P" * 12_000},
                    "attachments": [{"id": "att0"}],
                },
            )
            u2 = Message.user("turn 2")
            await t.append_message(u2)
            await t.append_compaction(
                "summary-1",
                u2.id,
                2000,
                preserved_user_turns=[{"id": u1.id, "text": "turn 1"}],
                preserve_data={"snapcompact": {"png": "Q" * 8000}},
            )
            u3 = Message.user("turn 3")
            await t.append_message(u3)
            a_post = Message(
                role="assistant",
                content=[TextContent(text="reply 3")],
                tool_calls=[ToolCall(id="tc-post", name="bash", arguments={"cmd": "echo ok"})],
                provider_payload={"native_replay": {"cipher": "KEEP_POST"}},
            )
            await t.append_message(a_post)
            t_post = Message(
                role="tool",
                content=[TextContent(text="tool post")],
                tool_call_id="tc-post",
                tool_name="bash",
                provider_payload={"details": {"huge_stdout": "K" * 6000}},
            )
            await t.append_message(t_post)
            await t.append_compaction(
                "summary-2",
                u3.id,
                3000,
                preserved_user_turns=[{"id": u2.id, "text": "turn 2"}],
                preserve_data={"snapcompact": {"png": "R" * 8000}},
            )
            return directory
        finally:
            t.close()

    unheld_dir = await _build_bloated("foldunheld")
    held_dir = await _build_bloated("foldheld01")
    assert cleanup.set_hold(sessions, "foldheld01", reason="evidence", by="tests")

    # Capture pre-compression baselines on unheld_dir.
    raw_before_unheld = (unheld_dir / compression.PLAIN_FILENAME).read_bytes()
    raw_before_held = (held_dir / compression.PLAIN_FILENAME).read_bytes()
    before_t = transcript.Transcript(unheld_dir, read_only=True)
    llm_before = before_t.build_llm_history()
    skeletons_before = [transcript._skeleton(e) for e in before_t.entries()]
    fork_before_id, _, _ = await before_t.fork_snapshot()
    fork_before_t = transcript.Transcript(sessions / fork_before_id, read_only=True)
    fork_before_history = fork_before_t.build_llm_history()
    fork_before_t.close()
    before_t.close()
    cond_before = condensed_reader.read_condensed_page(unheld_dir, limit_turns=10)

    # Compress both sessions.
    out_unheld = compression.compress_session(unheld_dir)
    out_held = compression.compress_session(held_dir)
    assert out_unheld.compressed and out_held.compressed

    # Verify held session is 100% lossless byte-for-byte.
    assert compression.restore_for_write(held_dir) is True
    assert (held_dir / compression.PLAIN_FILENAME).read_bytes() == raw_before_held

    # Verify unheld session folded substantially while preserving full parity!
    assert compression.restore_for_write(unheld_dir) is True
    raw_after_unheld = (unheld_dir / compression.PLAIN_FILENAME).read_bytes()
    assert len(raw_after_unheld) < len(raw_before_unheld) - 40_000

    after_t = transcript.Transcript(unheld_dir, read_only=True)
    try:
        assert after_t.build_llm_history() == llm_before
        skeletons_after = [transcript._skeleton(e) for e in after_t.entries()]
        assert [s.payload for s in skeletons_after if s is not None] == [
            s.payload for s in skeletons_before if s is not None
        ]
        fork_after_id, _, _ = await after_t.fork_snapshot()
        fork_after_t = transcript.Transcript(sessions / fork_after_id, read_only=True)
        try:
            assert fork_after_t.build_llm_history() == fork_before_history
        finally:
            fork_after_t.close()
        # Non-collapsible customs preserved in full; collapsible customs collapsed to latest.
        assert (
            sum(
                1
                for e in after_t.entries()
                if e.type == "custom" and e.payload.get("custom_type") == "system_prefix"
            )
            == 1
        )
        assert (
            sum(
                1
                for e in after_t.entries()
                if e.type == "custom" and e.payload.get("custom_type") == "active_model_route"
            )
            == 1
        )
        assert (
            sum(
                1
                for e in after_t.entries()
                if e.type == "custom"
                and e.payload.get("custom_type") == "mesh_credential_binding.v1"
            )
            == 3
        )
        assert (
            sum(
                1
                for e in after_t.entries()
                if e.type == "custom" and e.payload.get("custom_type") == "hub_communication"
            )
            == 3
        )
        assert (
            sum(
                1
                for e in after_t.entries()
                if e.type == "custom" and e.payload.get("custom_type") == "file_provenance_v1"
            )
            == 3
        )
        # Post-cut native_replay and tool details stay untouched.
        post_asst = [
            e
            for e in after_t.entries()
            if e.type == "message"
            and e.payload.get("role") == "assistant"
            and e.payload.get("provider_payload", {}).get("native_replay")
        ]
        assert len(post_asst) == 1
        assert post_asst[0].payload["provider_payload"]["native_replay"] == {"cipher": "KEEP_POST"}
    finally:
        after_t.close()
    cond_after = condensed_reader.read_condensed_page(unheld_dir, limit_turns=10)
    assert [e["id"] for e in cond_after.entries] == [e["id"] for e in cond_before.entries]


def test_after_archive_drops_plain_caches_and_folded_provenance_proofs(tmp_path: Path) -> None:
    """_after_archive drops invalidated plain-inode derived caches for both folded
    and lossless archives, and unlinks ONLY <32hex>.json provenance proof files
    when folding rewrote the journal (preserving meta.json & initialized sentinel)."""
    config = _store(tmp_path, name="after_cache")
    sessions = config / "sessions"

    def _seed_caches(sid: str, directory: Path) -> dict[str, Path]:
        cache = config / "cache"
        paths = {
            "prefix": cache / "transcript_prefix" / f"{sid}.prefix.v1.bin",
            "idx_json": cache / "transcript_index" / f"{sid}.json",
            "idx_snap": cache / "transcript_index" / f"{sid}.snapshot",
            "rm_latest": cache / "transcript_index" / "read-models" / sid / "latest.json",
            "rm_db": cache / "transcript_index" / "read-models" / sid / "read_model.sqlite3",
            "rm_build_lock": cache / "transcript_index" / "read-models" / sid / ".build.lock",
            "cold_meta": cache / "cold_replay" / f"{sid}.json",
            "cold_abs": cache / "cold_replay" / f"{sid}.absence.json",
            "anchor": directory / compression.TAIL_ANCHOR_NAME,
            "prov_proof": directory / ".file-provenance" / ("a" * 32 + ".json"),
            "prov_proof2": directory / ".file-provenance" / ("0123456789abcdef" * 2 + ".json"),
            "prov_meta": directory / ".file-provenance" / "meta.json",
            "prov_init": directory / ".file-provenance.initialized.json",
        }
        for p in paths.values():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("{}", encoding="utf-8")
        return paths

    # 1. Folded session (has 2 collapsible system_prefix rows so folding rewrites it).
    fold_body = (
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "sp1",
                        "ts": 1.0,
                        "type": "custom",
                        "payload": {"custom_type": "system_prefix", "details": {"blocks": ["old"]}},
                    },
                    separators=(",", ":"),
                ),
                json.dumps(
                    {
                        "id": "sp2",
                        "ts": 2.0,
                        "type": "custom",
                        "payload": {"custom_type": "system_prefix", "details": {"blocks": ["new"]}},
                    },
                    separators=(",", ":"),
                ),
            ]
        )
        + "\n"
    ).encode("utf-8")
    folded_dir = _session(config, "cachefold", body=fold_body)
    folded_paths = _seed_caches("cachefold", folded_dir)

    assert compression.compress_session(folded_dir).compressed is True
    for key in (
        "prefix",
        "idx_json",
        "idx_snap",
        "rm_latest",
        "rm_db",
        "cold_meta",
        "cold_abs",
        "anchor",
        "prov_proof",
        "prov_proof2",
    ):
        assert not folded_paths[key].exists(), key
    assert folded_paths["rm_build_lock"].is_file()
    assert folded_paths["prov_meta"].is_file()
    assert folded_paths["prov_init"].is_file()

    # 2. Held session (lossless): derived caches dropped, provenance proofs & .build.lock PRESERVED!
    held_dir = _session(config, "cacheheld", body=fold_body)
    assert cleanup.set_hold(sessions, "cacheheld", reason="evidence", by="tests")
    held_paths = _seed_caches("cacheheld", held_dir)

    assert compression.compress_session(held_dir).compressed is True
    for key in (
        "prefix",
        "idx_json",
        "idx_snap",
        "rm_latest",
        "rm_db",
        "cold_meta",
        "cold_abs",
        "anchor",
    ):
        assert not held_paths[key].exists(), key
    assert held_paths["rm_build_lock"].is_file()
    assert held_paths["prov_proof"].is_file()
    assert held_paths["prov_proof2"].is_file()
    assert held_paths["prov_meta"].is_file()
    assert held_paths["prov_init"].is_file()


def test_compact_subagent_record_and_bloated_roster_maintenance(tmp_path: Path) -> None:
    """_compact_subagent_record drops effective_prompt & caps prior_launch_prompts;
    compact_bloated_rosters shrinks >64 KiB rosters preserving st_mtime, skips
    live/locked sessions, and is idempotent."""
    from local_operator.session.roster_sidecar import (
        SUBAGENT_ROSTER_SIDECAR,
        SUBAGENT_ROSTER_VERSION,
        SUBAGENT_SUMMARY_CHARS,
    )
    from local_operator.session.session import _compact_subagent_record

    compacted = _compact_subagent_record(
        {
            "id": "sub1",
            "prompt": "P" * 1000,
            "effective_prompt": "GIANT PREAMBLE " * 5000,
            "error_text": "E" * 1000,
            "result_text": "R" * 1000,
            "prior_launch_prompts": {"run-1": "A" * 2000, "run-2": "B" * 2000},
            "session_dir": "/tmp/sub1",
        }
    )
    assert "effective_prompt" not in compacted
    assert len(compacted["prompt"]) == SUBAGENT_SUMMARY_CHARS
    assert len(compacted["error_text"]) == SUBAGENT_SUMMARY_CHARS
    assert len(compacted["result_text"]) == SUBAGENT_SUMMARY_CHARS
    assert all(len(v) == SUBAGENT_SUMMARY_CHARS for v in compacted["prior_launch_prompts"].values())
    assert compacted["session_dir"] == "/tmp/sub1"

    config = _store(tmp_path, name="rosters")
    bloated_dir = _session(config, "bloat001")
    live_dir = _session(config, "bloat002")
    small_dir = _session(config, "small001")
    _claim(config, "bloat002", live_dir)

    big_payload = {
        "version": SUBAGENT_ROSTER_VERSION,
        "generation": 5,
        "jobs": [],
        "records": [
            {
                "id": f"child-{i}",
                "prompt": "short",
                "effective_prompt": "PREAMBLE " * 4000,
                "prior_launch_prompts": {"1": "X" * 2000},
            }
            for i in range(4)
        ],
    }
    small_payload = {
        "version": SUBAGENT_ROSTER_VERSION,
        "generation": 1,
        "jobs": [],
        "records": [{"id": "c0", "effective_prompt": "tiny"}],
    }
    for d, payload in (
        (bloated_dir, big_payload),
        (live_dir, big_payload),
        (small_dir, small_payload),
    ):
        rp = d / SUBAGENT_ROSTER_SIDECAR
        rp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        os.utime(rp, (1_700_000_000.0, 1_700_000_000.0))

    bloat_roster = bloated_dir / SUBAGENT_ROSTER_SIDECAR
    live_roster = live_dir / SUBAGENT_ROSTER_SIDECAR
    small_roster = small_dir / SUBAGENT_ROSTER_SIDECAR
    size_before = bloat_roster.stat().st_size
    mtime_before = bloat_roster.stat().st_mtime_ns
    assert size_before > compression.ROSTER_COMPACT_MIN_BYTES

    count, reclaimed = compression.compact_bloated_rosters(config)
    assert count == 1
    assert reclaimed > 100_000
    assert bloat_roster.stat().st_size == size_before - reclaimed
    assert bloat_roster.stat().st_mtime_ns == mtime_before
    reloaded = json.loads(bloat_roster.read_text(encoding="utf-8"))
    assert all("effective_prompt" not in rec for rec in reloaded["records"])
    assert all(
        len(rec["prior_launch_prompts"]["1"]) == SUBAGENT_SUMMARY_CHARS
        for rec in reloaded["records"]
    )
    # Live-claimed and <=64 KiB rosters were untouched.
    assert live_roster.stat().st_size == size_before
    assert "effective_prompt" in small_roster.read_text(encoding="utf-8")

    # Idempotent: second pass does zero work.
    assert compression.compact_bloated_rosters(config) == (0, 0)


def test_run_compression_sweeps_drain_steady_and_freshness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_compression_sweeps resumes at 5s when budget_exhausted=True, settles to
    3600s once drained, and honours the freshness stamp."""
    config = _store(tmp_path, name="sweeps")
    _session(config, "sw000001", age_days=5)
    _session(config, "sw000002", age_days=5)

    waits: list[float] = []
    calls = {"n": 0}
    real_run = compression.run_compression

    def scripted_run(*args: object, **kwargs: object) -> compression.CompressionResult:
        calls["n"] += 1
        if calls["n"] == 1:
            return compression.CompressionResult(scanned=2, budget_exhausted=True)
        return real_run(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(compression, "run_compression", scripted_run)

    stopped = {"flag": False}

    def fake_wait(delay: float) -> bool:
        waits.append(delay)
        if delay >= compression.STEADY_SWEEP_S:
            stopped["flag"] = True
            return True
        return False

    reason = compression.run_compression_sweeps(
        config,
        lambda: _policy(after_days=1),
        live_dir=None,
        should_stop=lambda: stopped["flag"],
        wait=fake_wait,
    )
    assert reason == "stopped"
    assert waits == [compression.DRAIN_RESUME_S, compression.STEADY_SWEEP_S]
    assert (config / compression.SWEEP_LOCK_NAME).exists()
    assert (config / "sessions" / compression.SWEEP_STATE_NAME).is_file()
    assert compression.archive_path(config / "sessions" / "sw000001") is not None
    assert compression.archive_path(config / "sessions" / "sw000002") is not None

    # Freshness stamp skips immediate re-scan on another caller.
    calls["n"] = 0
    reason2 = compression.run_compression_sweeps(
        config,
        lambda: _policy(after_days=1),
        live_dir=None,
        should_stop=lambda: False,
        wait=lambda _d: True,
    )
    assert reason2 == "stopped"
    assert calls["n"] == 0


def test_seekable_zstd_rejects_stripped_checksum_and_trailing_garbage(tmp_path: Path) -> None:
    """M1 regression: SeekableTranscriptFile._load_frame rejects both a checksum-stripped
    frame (eof=False with matching expected_len) and trailing garbage bytes (unused_data)."""
    import struct

    zstd_mod = compression.zstd_decoder()
    if zstd_mod is None:
        pytest.skip("no zstd decoder available in this Python environment")

    payload = b'{"id":"m1","type":"message","payload":{"role":"user","content":"hi"}}\n' * 40
    compressor = zstd_mod.ZstdCompressor(
        options={
            zstd_mod.CompressionParameter.compression_level: compression.ZSTD_LEVEL,
            zstd_mod.CompressionParameter.checksum_flag: 1,
        }
    )
    valid_frame = compressor.compress(payload) + compressor.flush()

    def _pack_seekable(frame_bytes: bytes, decomp_size: int) -> bytes:
        table = struct.pack("<II", len(frame_bytes), decomp_size)
        footer = struct.pack(
            "<IBI", 1, compression._SEEKABLE_DESCRIPTOR, compression._SEEKABLE_FOOTER_MAGIC
        )
        skippable_payload = table + footer
        skippable = (
            struct.pack("<II", compression._SEEKABLE_SKIPPABLE_MAGIC, len(skippable_payload))
            + skippable_payload
        )
        return frame_bytes + skippable

    # Control: valid single-frame seekable archive decodes cleanly.
    ok_archive = tmp_path / "valid.zst"
    ok_archive.write_bytes(_pack_seekable(valid_frame, len(payload)))
    with compression.SeekableTranscriptFile(ok_archive) as sf:
        assert sf.read() == payload

    # 1. Stripped 4-byte XXH64 checksum: decodes full expected_len bytes, eof=False.
    stripped = valid_frame[:-4]
    stripped_archive = tmp_path / "stripped_checksum.zst"
    stripped_archive.write_bytes(_pack_seekable(stripped, len(payload)))
    with compression.SeekableTranscriptFile(stripped_archive) as sf:
        with pytest.raises(compression.ArchiveCorrupt):
            sf.read()

    # 2. Trailing garbage inside comp_len: decodes full expected_len bytes, unused_data != b"".
    trailing = valid_frame + b"JUNK"
    trailing_archive = tmp_path / "trailing_garbage.zst"
    trailing_archive.write_bytes(_pack_seekable(trailing, len(payload)))
    with compression.SeekableTranscriptFile(trailing_archive) as sf:
        with pytest.raises(compression.ArchiveCorrupt):
            sf.read()


def test_startup_compress_from_config_locks_and_stamps_freshness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M2 regression: startup compress_from_config acquires .compression-sweep.lock,
    stamps .compression-sweep-state.json so an immediate run_compression_sweeps skips
    re-scanning, and skips cleanly when the sweep lock is held by another caller."""
    config = _store(tmp_path, name="startup_sweep_coord")
    sessions = config / "sessions"
    _session(config, "st000001", age_days=5)

    assert compression._compression_sweep_is_fresh(sessions) is False
    result = compression.compress_from_config(_StubConfig(), config)
    assert result.skipped is None
    assert [row.session for row in result.compressed] == ["st000001"]
    assert (config / compression.SWEEP_LOCK_NAME).exists()
    assert compression._compression_sweep_is_fresh(sessions) is True

    # Immediately starting the periodic sweep thread sees the fresh stamp and does
    # zero duplicate run_compression / compact_bloated_rosters work.
    sweep_calls: list[str] = []
    waits: list[float] = []
    monkeypatch.setattr(
        compression,
        "run_compression",
        lambda *a, **k: (sweep_calls.append("run"), compression.CompressionResult())[1],
    )
    monkeypatch.setattr(
        compression,
        "compact_bloated_rosters",
        lambda *a, **k: (sweep_calls.append("rosters"), (0, 0))[1],
    )
    reason = compression.run_compression_sweeps(
        config,
        lambda: _policy(after_days=1),
        live_dir=None,
        should_stop=lambda: False,
        wait=lambda d: (waits.append(d), True)[1],
    )
    assert reason == "stopped"
    assert sweep_calls == []
    assert waits == [compression.STEADY_SWEEP_S]

    # When another process/sweep holds .compression-sweep.lock, startup skips cleanly.
    config2 = _store(tmp_path, name="startup_sweep_busy")
    eligible = _session(config2, "st000002", age_days=5)
    monkeypatch.undo()
    held_fd = compression._acquire_sweep_lock(config2)
    assert held_fd is not None
    try:
        busy = compression.compress_from_config(_StubConfig(), config2)
        assert busy.skipped == "sweep lock busy"
        assert busy.compressed == []
        assert (eligible / compression.PLAIN_FILENAME).is_file()
        assert compression._compression_sweep_is_fresh(config2 / "sessions") is False
    finally:
        compression._release_sweep_lock(held_fd)

    # Once released, startup compression succeeds and stamps freshness.
    after = compression.compress_from_config(_StubConfig(), config2)
    assert after.skipped is None
    assert [row.session for row in after.compressed] == ["st000002"]
    assert compression._compression_sweep_is_fresh(config2 / "sessions") is True


def test_compact_bloated_rosters_fails_closed_on_live_dir_resolve_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m3 regression: an OSError resolving live_dir fails closed instead of dropping
    live_dir protection."""
    from local_operator.session.roster_sidecar import (
        SUBAGENT_ROSTER_SIDECAR,
        SUBAGENT_ROSTER_VERSION,
    )

    config = _store(tmp_path, name="roster_resolve_err")
    live_dir = _session(config, "live0001")
    payload = {
        "version": SUBAGENT_ROSTER_VERSION,
        "generation": 1,
        "jobs": [],
        "records": [{"id": f"c{i}", "effective_prompt": "P" * 20_000} for i in range(5)],
    }
    roster_path = live_dir / SUBAGENT_ROSTER_SIDECAR
    roster_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    size_before = roster_path.stat().st_size
    assert size_before > compression.ROSTER_COMPACT_MIN_BYTES

    real_resolve = Path.resolve

    def boom_resolve(self: Path, strict: bool = False) -> Path:
        if self == live_dir:
            raise OSError("simulated ELOOP")
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", boom_resolve)
    assert compression.compact_bloated_rosters(config, live_dir=live_dir) == (0, 0)
    assert roster_path.stat().st_size == size_before


def test_open_seekable_transcript_propagates_non_enoent_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m4 regression: open_seekable_transcript only falls through to an archive when
    plain transcript.jsonl raises FileNotFoundError, never on PermissionError."""
    config = _store(tmp_path, name="open_perm_err")
    directory = _session(config, "perm0001")
    plain = directory / compression.PLAIN_FILENAME
    # Also place a gzip archive beside it to prove we don't fall through to it.
    (directory / "transcript.jsonl.gz").write_bytes(gzip.compress(b'{"id":"a"}\n'))

    real_open = Path.open

    def deny_plain(self: Path, *args: object, **kwargs: object) -> object:
        if self == plain:
            raise PermissionError("simulated EACCES")
        return real_open(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "open", deny_plain)
    with pytest.raises(PermissionError, match="simulated EACCES"):
        compression.open_seekable_transcript(directory)


def test_run_compression_uses_transcript_mtime_ignoring_fresh_inbox_and_memory_sidecars(
    tmp_path: Path,
) -> None:
    """run_compression checks transcript.jsonl mtime rather than retention.session_activity,
    so fresh inbox.jsonl / memory-session.jsonl writes do not block compressing an idle
    transcript while active-writer guards still protect live sessions."""
    from local_operator.session.runtime.inbox import INBOX_NAME

    now = 1_800_000_000.0
    config = _store(tmp_path, name="transcript_mtime_idle")
    idle_dir = _session(config, "idlemail", age_days=3, now=now)
    live_dir = _session(config, "claimed3d", age_days=3, now=now)
    _claim(config, "claimed3d", live_dir)

    plain_mtime_ns = (idle_dir / compression.PLAIN_FILENAME).stat().st_mtime_ns
    # Background mail and memory sidecar touched 5 minutes ago (inside 1d window).
    inbox = idle_dir / INBOX_NAME
    mem_sidecar = idle_dir / "memory-session.jsonl"
    inbox.write_text('{"from": "peer", "body": "ping"}\n', encoding="utf-8")
    mem_sidecar.write_text('{"fact": "note"}\n', encoding="utf-8")
    os.utime(inbox, (now - 300.0, now - 300.0))
    os.utime(mem_sidecar, (now - 300.0, now - 300.0))

    result = compression.run_compression(config, _policy(after_days=1), now=now)
    assert [row.session for row in result.compressed] == ["idlemail"]
    archive = compression.archive_path(idle_dir)
    assert archive is not None
    assert not (idle_dir / compression.PLAIN_FILENAME).exists()
    assert archive.stat().st_mtime_ns == plain_mtime_ns
    # Sidecars are never removed or modified by transcript compression.
    assert inbox.read_text(encoding="utf-8") == '{"from": "peer", "body": "ping"}\n'
    assert mem_sidecar.read_text(encoding="utf-8") == '{"fact": "note"}\n'
    # Active-writer guards still protect claimed sessions even with 3d-old transcript.
    assert (live_dir / compression.PLAIN_FILENAME).is_file()
    assert compression.archive_path(live_dir) is None


async def _seed_foldable_transcript(directory: Path, *, bloat_bytes: int = 24_000) -> Path:
    from local_operator.harness.types import Message, TextContent, ToolCall
    from local_operator.session import transcript

    t = transcript.Transcript(directory)
    try:
        u0 = Message.user("old user turn")
        await t.append_message(u0)
        a0 = Message(
            role="assistant",
            content=[TextContent(text="old assistant reply")],
            tool_calls=[ToolCall(id="tc0", name="bash", arguments={"cmd": "echo old"})],
            provider_payload={"native_replay": {"cipher": "N" * bloat_bytes}},
        )
        await t.append_message(a0)
        tool0 = Message(
            role="tool",
            content=[TextContent(text="tool out 0")],
            tool_call_id="tc0",
            tool_name="bash",
            provider_payload={"details": {"huge_stdout": "O" * bloat_bytes}},
        )
        await t.append_message(tool0)
        u1 = Message.user("kept user turn")
        await t.append_message(u1)
        await t.append_compaction("summary-0", u1.id, 1000)
        a_post = Message(
            role="assistant",
            content=[TextContent(text="post-compaction reply MUST survive verbatim")],
            provider_payload={"native_replay": {"cipher": "KEEP_POST"}},
        )
        await t.append_message(a_post)
    finally:
        t.close()
    return directory / compression.PLAIN_FILENAME


@pytest.mark.asyncio
async def test_fold_bloated_transcripts_in_place_cache_guards_and_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fold_bloated_transcripts folds unlocked unheld bloated plain transcripts in place,
    preserves mtime & post-compaction rows, drops plain caches & provenance proofs, skips
    held/locked/live/under-threshold sessions, caches checked stamps in .fold-checked.json,
    and supports read-only dry_run."""
    from local_operator.session import transcript as transcript_mod

    now = 1_800_000_000.0
    config = _store(tmp_path, name="fold_in_place")
    sessions = config / "sessions"

    ok_dir = sessions / "foldok01"
    held_dir = sessions / "foldheld"
    locked_dir = sessions / "foldlock"
    unshrink_dir = sessions / "unshrink"
    tiny_save_dir = sessions / "tinysave"

    ok_plain = await _seed_foldable_transcript(ok_dir, bloat_bytes=20_000)
    held_plain = await _seed_foldable_transcript(held_dir, bloat_bytes=20_000)
    locked_plain = await _seed_foldable_transcript(locked_dir, bloat_bytes=20_000)
    tiny_plain = await _seed_foldable_transcript(tiny_save_dir, bloat_bytes=2_000)
    # Add large post-compaction message to tinysave so ratio < 0.50 when tested.
    t_tiny = transcript_mod.Transcript(tiny_save_dir)
    try:
        from local_operator.harness.types import Message

        await t_tiny.append_message(Message.user("P" * 40_000))
    finally:
        t_tiny.close()

    # Large non-foldable transcript (no compaction, no prunes, no collapsible customs).
    unshrink_dir.mkdir(parents=True)
    unshrink_plain = unshrink_dir / compression.PLAIN_FILENAME
    unshrink_line = (
        json.dumps({"id": "m1", "type": "message", "payload": {"role": "user", "text": "U" * 500}})
        + "\n"
    ).encode("utf-8")
    unshrink_plain.write_bytes(unshrink_line * 30)

    stamp = now - 3 * 3600.0
    for p in (ok_plain, held_plain, locked_plain, unshrink_plain, tiny_plain):
        os.utime(p, (stamp, stamp))

    ok_mtime_ns = ok_plain.stat().st_mtime_ns
    ok_before_size = ok_plain.stat().st_size
    held_before = held_plain.read_bytes()
    locked_before = locked_plain.read_bytes()
    tiny_before = tiny_plain.read_bytes()

    # Seed derived caches + provenance proofs for ok_dir to verify invalidation.
    anchor = ok_dir / compression.TAIL_ANCHOR_NAME
    anchor.write_text('{"offset": 123}', encoding="utf-8")
    prefix_bin = config / "cache" / "transcript_prefix" / "foldok01.prefix.v1.bin"
    prefix_bin.parent.mkdir(parents=True, exist_ok=True)
    prefix_bin.write_bytes(b"prefix")
    cold_meta = config / "cache" / "cold_replay" / "foldok01.json"
    cold_meta.parent.mkdir(parents=True, exist_ok=True)
    cold_meta.write_text("{}", encoding="utf-8")
    prov_dir = ok_dir / ".file-provenance"
    prov_dir.mkdir()
    prov_proof = prov_dir / ("a" * 32 + ".json")
    prov_meta = prov_dir / "meta.json"
    prov_proof.write_text('{"offset": 42}', encoding="utf-8")
    prov_meta.write_text('{"v": 1}', encoding="utf-8")

    # Apply operator hold on foldheld and writer lock on foldlock.
    cleanup.set_hold(sessions, "foldheld", reason="legal hold", by="test")
    assert compression.acquire_writer(locked_dir) is True
    try:
        # 1. Dry run reports foldok01 candidate without creating lock/cache/log files.
        dry = compression.fold_bloated_transcripts(
            config,
            min_bytes=4_096,
            min_saved_bytes=1_024,
            min_saved_ratio=0.15,
            now=now,
            dry_run=True,
        )
        assert [o.session for o in dry.updated] == ["foldok01"]
        assert dry.bytes_saved > 10_000
        assert not (config / "cache" / compression.FOLD_CHECKED_NAME).exists()
        assert not (sessions / compression.COMPRESSION_LOG_NAME).exists()
        assert ok_plain.stat().st_size == ok_before_size

        # 2. Real run folds foldok01, preserves mtime & post-compaction rows, skips held/locked/etc.
        real = compression.fold_bloated_transcripts(
            config,
            min_bytes=4_096,
            min_saved_bytes=1_024,
            min_saved_ratio=0.15,
            now=now,
        )
        assert [o.session for o in real.updated] == ["foldok01"]
        assert real.errors == 0
        assert ok_plain.stat().st_size < ok_before_size
        assert ok_plain.stat().st_mtime_ns == ok_mtime_ns
        folded_text = ok_plain.read_text(encoding="utf-8")
        assert "post-compaction reply MUST survive verbatim" in folded_text
        assert "KEEP_POST" in folded_text
        assert "N" * 1000 not in folded_text

        # Stale caches & provenance proofs dropped; meta.json preserved.
        assert not anchor.exists()
        assert not prefix_bin.exists()
        assert not cold_meta.exists()
        assert not prov_proof.exists()
        assert prov_meta.is_file()

        # Held, locked, and below-ratio sessions remain byte-identical.
        assert held_plain.read_bytes() == held_before
        assert locked_plain.read_bytes() == locked_before
        assert tiny_plain.read_bytes() == tiny_before

        # Audit log records action="fold".
        log_rows = [
            json.loads(line)
            for line in (sessions / compression.COMPRESSION_LOG_NAME).read_text().splitlines()
            if line.strip()
        ]
        assert len(log_rows) == 1
        assert log_rows[0]["action"] == "fold"
        assert log_rows[0]["session"] == "foldok01"
        assert log_rows[0]["bytes_before"] == ok_before_size
        assert log_rows[0]["bytes_after"] == ok_plain.stat().st_size

        # 3. .fold-checked.json skips already-folded / unshrinkable / below-ratio in O(1) stat.
        checked_file = config / "cache" / compression.FOLD_CHECKED_NAME
        assert checked_file.is_file()
        checked_data = json.loads(checked_file.read_text(encoding="utf-8"))
        assert {"fold:foldok01", "fold:unshrink", "fold:tinysave"}.issubset(set(checked_data))

        fold_calls: list[str] = []
        real_fold_fn = transcript_mod.fold_transcript_file_lines

        def spy_fold(src: Path, *, lossless: bool = False):
            fold_calls.append(src.parent.name)
            return real_fold_fn(src, lossless=lossless)

        monkeypatch.setattr(transcript_mod, "fold_transcript_file_lines", spy_fold)
        second = compression.fold_bloated_transcripts(
            config,
            min_bytes=4_096,
            min_saved_bytes=1_024,
            min_saved_ratio=0.15,
            now=now + 60.0,
        )
        assert second.updated == []
        assert fold_calls == []

        # Appending a new line invalidates unshrink's cached (ino, size, mtime_ns) stamp.
        with unshrink_plain.open("ab") as fh:
            fh.write(b'{"id":"m2","type":"message","payload":{"role":"user","text":"new"}}\n')
        os.utime(unshrink_plain, (now + 120.0, now + 120.0))
        compression.fold_bloated_transcripts(
            config,
            min_bytes=4_096,
            min_saved_bytes=1_024,
            min_saved_ratio=0.15,
            now=now + 120.0,
        )
        assert fold_calls == ["unshrink"]
    finally:
        compression.release_writer(locked_dir)


@pytest.mark.asyncio
async def test_upgrade_legacy_archives_seekable_folding_held_lossless_and_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """upgrade_legacy_archives converts legacy single-frame .zst archives to folded
    seekable .zst (losslessly for held sessions), skips already-seekable and locked
    archives, drops stale decompressed caches, preserves mtime, leaves zero .tmp
    artifacts on error, and integrates into run_compression with budget propagation."""
    zstd_mod = compression.zstd_decoder()
    if zstd_mod is None:
        pytest.skip("no zstd decoder/backport available in this Python environment")

    now = 1_800_000_000.0
    config = _store(tmp_path, name="upgrade_legacy")
    sessions = config / "sessions"

    # Build raw foldable transcript bytes via real Transcript writer.
    seed_dir = tmp_path / "seed_session"
    seed_plain = await _seed_foldable_transcript(seed_dir, bloat_bytes=20_000)
    raw_bytes = seed_plain.read_bytes()

    def _write_legacy_zst(directory: Path, payload: bytes, *, mtime: float) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        zpath = directory / "transcript.jsonl.zst"
        with zstd_mod.ZstdFile(os.fspath(zpath), "wb") as out:
            out.write(payload)
        os.utime(zpath, (mtime, mtime))
        return zpath

    mtime = now - 5 * DAY
    fold_dir = sessions / "legfold1"
    held_dir = sessions / "legheld1"
    lock_dir = sessions / "leglock1"
    seek_dir = sessions / "already1"
    bad_dir = sessions / "corrupt1"

    fold_zst = _write_legacy_zst(fold_dir, raw_bytes, mtime=mtime)
    held_zst = _write_legacy_zst(held_dir, raw_bytes, mtime=mtime)
    lock_zst = _write_legacy_zst(lock_dir, raw_bytes, mtime=mtime)
    bad_dir.mkdir(parents=True)
    bad_zst = bad_dir / "transcript.jsonl.zst"
    bad_zst.write_bytes(b"NOT_A_VALID_ZSTD_STREAM")
    os.utime(bad_zst, (mtime, mtime))

    # Already-seekable archive.
    seek_dir.mkdir(parents=True)
    seek_zst = seek_dir / "transcript.jsonl.zst"
    compression._write_seekable_zstd(iter([raw_bytes]), seek_zst, zstd_mod=zstd_mod)
    os.utime(seek_zst, (mtime, mtime))
    seek_stat_before = (seek_zst.stat().st_ino, seek_zst.stat().st_mtime_ns)

    # Confirm legacy files are NOT seekable beforehand.
    assert compression.SeekableTranscriptFile.try_open(fold_zst) is None
    assert compression.SeekableTranscriptFile.try_open(held_zst) is None
    opened_seek = compression.SeekableTranscriptFile.try_open(seek_zst)
    assert opened_seek is not None
    opened_seek[0].close()

    # Seed stale decompressed cache + provenance proof on legfold1.
    cache_entry = config / "cache" / "decompressed" / "legfold1"
    cache_entry.mkdir(parents=True)
    cached_plain = cache_entry / compression.PLAIN_FILENAME
    cached_meta = cache_entry / ".meta.json"
    cached_plain.write_bytes(raw_bytes)
    cached_meta.write_text("{}", encoding="utf-8")
    prov_dir = fold_dir / ".file-provenance"
    prov_dir.mkdir()
    prov_proof = prov_dir / ("b" * 32 + ".json")
    prov_meta = prov_dir / "meta.json"
    prov_proof.write_text('{"offset": 7}', encoding="utf-8")
    prov_meta.write_text('{"v": 1}', encoding="utf-8")

    fold_mtime_ns = fold_zst.stat().st_mtime_ns
    held_mtime_ns = held_zst.stat().st_mtime_ns
    cleanup.set_hold(sessions, "legheld1", reason="audit hold", by="test")

    # 1. When available_codec() != "zstd" (e.g. Python 3.12), upgrade is a strict no-op.
    monkeypatch.setattr(compression, "_zstd", None)
    noop = compression.upgrade_legacy_archives(config, now=now)
    assert noop.updated == []
    assert noop.scanned == 0
    assert compression.SeekableTranscriptFile.try_open(fold_zst) is None

    # 2. Enable zstd writer (native on 3.14, backports.zstd on 3.12) and run upgrade.
    monkeypatch.setattr(compression, "_zstd", zstd_mod)
    assert compression.acquire_writer(lock_dir) is True
    try:
        res = compression.upgrade_legacy_archives(config, now=now)
        assert {o.session for o in res.updated} == {"legfold1", "legheld1"}
        assert res.errors == 1  # corrupt1

        # legfold1: now seekable, folded, mtime preserved, caches & proof dropped, meta kept.
        opened_fold = compression.SeekableTranscriptFile.try_open(fold_zst)
        assert opened_fold is not None
        with opened_fold[0] as sf:
            decoded_fold = sf.read()
        assert len(decoded_fold) < len(raw_bytes)
        assert b"post-compaction reply MUST survive verbatim" in decoded_fold
        assert b"KEEP_POST" in decoded_fold
        assert fold_zst.stat().st_mtime_ns == fold_mtime_ns
        assert not cached_plain.exists()
        assert not cached_meta.exists()
        assert not prov_proof.exists()
        assert prov_meta.is_file()

        # legheld1: now seekable AND 100% lossless byte-for-byte!
        opened_held = compression.SeekableTranscriptFile.try_open(held_zst)
        assert opened_held is not None
        with opened_held[0] as sf:
            decoded_held = sf.read()
        assert decoded_held == raw_bytes
        assert held_zst.stat().st_mtime_ns == held_mtime_ns

        # leglock1 stayed legacy; already1 stayed untouched; corrupt1 stayed intact with no .tmp.
        assert compression.SeekableTranscriptFile.try_open(lock_zst) is None
        assert (seek_zst.stat().st_ino, seek_zst.stat().st_mtime_ns) == seek_stat_before
        assert bad_zst.read_bytes() == b"NOT_A_VALID_ZSTD_STREAM"
        for d in (fold_dir, held_dir, bad_dir):
            with os.scandir(d) as scan:
                assert not any(e.name.endswith(".tmp") for e in scan)

        # Audit log recorded action="upgrade_seekable" for both upgraded archives.
        log_rows = [
            json.loads(line)
            for line in (sessions / compression.COMPRESSION_LOG_NAME).read_text().splitlines()
            if line.strip()
        ]
        upgraded_rows = {r["session"]: r for r in log_rows if r.get("action") == "upgrade_seekable"}
        assert set(upgraded_rows) == {"legfold1", "legheld1"}
        assert upgraded_rows["legfold1"]["folded"] is True
        assert upgraded_rows["legheld1"]["folded"] is False

        # Second pass skips already-seekable archives cleanly.
        res2 = compression.upgrade_legacy_archives(config, now=now)
        assert res2.updated == []
    finally:
        compression.release_writer(lock_dir)

    # 3. Verify run_compression wires in fold + upgrade and propagates budget_exhausted.
    config2 = _store(tmp_path, name="wired_run")
    _write_legacy_zst(config2 / "sessions" / "wiredzst", raw_bytes, mtime=mtime)
    wired_res = compression.run_compression(config2, _policy(after_days=1), now=now, budget_s=10.0)
    assert [o.session for o in wired_res.upgraded] == ["wiredzst"]
    opened_w = compression.SeekableTranscriptFile.try_open(
        config2 / "sessions" / "wiredzst" / "transcript.jsonl.zst"
    )
    assert opened_w is not None
    opened_w[0].close()

    # Budget exhaustion from upgrade_legacy_archives propagates to run_compression result.
    monkeypatch.setattr(
        compression,
        "upgrade_legacy_archives",
        lambda *a, **k: compression.TranscriptMaintenanceResult(budget_exhausted=True),
    )
    budget_res = compression.run_compression(config2, _policy(after_days=1), now=now, budget_s=10.0)
    assert budget_res.budget_exhausted is True


@pytest.mark.asyncio
async def test_upgrade_legacy_archives_stamps_corrupt_and_avoids_drain_livelock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR #2 & MINOR #1: deterministic corrupt/ZstdError legacy .zst archives are
    stamped in .fold-checked.json so pass 2 skips them in O(1) and reaches smaller
    valid archives behind them; zero-progress error passes do not propagate
    budget_exhausted into run_compression; quarantined dirs are skipped."""
    zstd_mod = compression.zstd_decoder()
    if zstd_mod is None:
        pytest.skip("no zstd decoder/backport available in this Python environment")
    monkeypatch.setattr(compression, "_zstd", zstd_mod)

    now = 1_800_000_000.0
    mtime = now - 5 * DAY
    config = _store(tmp_path, name="upgrade_livelock")
    sessions = config / "sessions"

    seed_plain = await _seed_foldable_transcript(tmp_path / "seed_ok", bloat_bytes=8_000)
    raw_bytes = seed_plain.read_bytes()

    # smallok: valid legacy single-frame .zst (smaller than bigcorrupt).
    small_dir = sessions / "smallok1"
    small_dir.mkdir(parents=True)
    small_zst = small_dir / "transcript.jsonl.zst"
    with zstd_mod.ZstdFile(os.fspath(small_zst), "wb") as out:
        out.write(raw_bytes)
    os.utime(small_zst, (mtime, mtime))

    # bigcorrupt: larger corrupt legacy .zst sorted FIRST ahead of smallok1.
    big_dir = sessions / "bigcorr1"
    big_dir.mkdir(parents=True)
    big_zst = big_dir / "transcript.jsonl.zst"
    big_zst.write_bytes(b"CORRUPT_ZSTD_PAYLOAD" * (small_zst.stat().st_size // 10 + 10))
    os.utime(big_zst, (mtime, mtime))

    # Pass 1 under a tight budget: clock advances past deadline right after bigcorr1 fails,
    # before smallok1 is reached. run_compression must NOT propagate budget_exhausted=True
    # because upgrade made zero progress (updated=[], errors=1), preventing 5s livelock!
    decode_calls: list[str] = []
    real_decode = compression._decode_to_file
    clock = {"t": 1000.0}

    def scripted_monotonic() -> float:
        return clock["t"]

    def spy_decode(archive: Path, codec: str, destination: Path | object, *, source=None):
        decode_calls.append(archive.parent.name)
        clock["t"] += 20.0  # exhaust the 5s budget during bigcorr1
        return real_decode(archive, codec, destination, source=source)

    monkeypatch.setattr(compression.time, "monotonic", scripted_monotonic)
    monkeypatch.setattr(compression, "_decode_to_file", spy_decode)

    pass1 = compression.run_compression(config, _policy(after_days=1), now=now, budget_s=5.0)
    assert decode_calls == ["bigcorr1"]
    assert pass1.upgraded == []
    assert pass1.errors == 1
    assert pass1.budget_exhausted is False, "zero-progress error pass must back off, not spin"
    assert compression.SeekableTranscriptFile.try_open(small_zst) is None

    # Stamp was persisted for bigcorr1 in .fold-checked.json.
    checked = json.loads(
        (config / "cache" / compression.FOLD_CHECKED_NAME).read_text(encoding="utf-8")
    )
    assert "upgrade:bigcorr1" in checked

    # Pass 2: bigcorr1 is skipped in O(1) (NOT decoded again!) and smallok1 succeeds!
    decode_calls.clear()
    clock["t"] = 2000.0
    monkeypatch.setattr(compression, "_decode_to_file", real_decode)
    pass2 = compression.run_compression(config, _policy(after_days=1), now=now, budget_s=10.0)
    assert [o.session for o in pass2.upgraded] == ["smallok1"]
    assert pass2.errors == 0
    opened_small = compression.SeekableTranscriptFile.try_open(small_zst)
    assert opened_small is not None
    opened_small[0].close()

    # Direct upgrade_legacy_archives call outside run_compression skips quarantined dirs.
    q_dir = sessions / "quaran01"
    q_dir.mkdir(parents=True)
    q_zst = q_dir / "transcript.jsonl.zst"
    with zstd_mod.ZstdFile(os.fspath(q_zst), "wb") as out:
        out.write(raw_bytes)
    (q_dir / compression.QUARANTINE_NAME).write_bytes(raw_bytes)
    os.utime(q_zst, (mtime, mtime))
    q_res = compression.upgrade_legacy_archives(config, now=now)
    assert q_res.updated == []
    assert compression.SeekableTranscriptFile.try_open(q_zst) is None
    assert (q_dir / compression.QUARANTINE_NAME).is_file()

    # Non-OSError/ArchiveError exception during _write_compressed (e.g. Python 3.14 ZstdError)
    # must be caught cleanly, clean up .tmp files, and stamp the session.
    zerr_dir = sessions / "zsterr01"
    zerr_dir.mkdir(parents=True)
    zerr_zst = zerr_dir / "transcript.jsonl.zst"
    with zstd_mod.ZstdFile(os.fspath(zerr_zst), "wb") as out:
        out.write(raw_bytes)
    os.utime(zerr_zst, (mtime, mtime))

    class _FakeZstdError(Exception):
        pass

    def boom_write(*_args: object, **_kwargs: object) -> object:
        raise _FakeZstdError("simulated zstd encoder error")

    monkeypatch.setattr(compression, "_write_compressed", boom_write)
    err_res = compression.upgrade_legacy_archives(config, now=now)
    assert err_res.errors == 1
    assert err_res.updated == []
    with os.scandir(zerr_dir) as scan:
        assert not any(e.name.endswith(".tmp") for e in scan)
    checked_after = json.loads(
        (config / "cache" / compression.FOLD_CHECKED_NAME).read_text(encoding="utf-8")
    )
    assert "upgrade:zsterr01" in checked_after


@pytest.mark.asyncio
async def test_fold_bloated_transcripts_handles_pass2_errors_low_disk_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR #3 & MINOR #2/#3: dry-run & real Pass-2 stream errors fail soft with temp
    cleanup, low disk skips cleanly, pre-publish mesh-move guard aborts publish, and
    _plain_transcript_mtime refuses symlinks."""
    from local_operator.session import transcript as transcript_mod

    now = 1_800_000_000.0
    config = _store(tmp_path, name="fold_edge_cases")
    sessions = config / "sessions"
    target_dir = sessions / "folderr1"
    plain = await _seed_foldable_transcript(target_dir, bloat_bytes=20_000)
    original_bytes = plain.read_bytes()
    os.utime(plain, (now - 3600.0, now - 3600.0))

    # MINOR #3: _plain_transcript_mtime uses lstat and refuses symlinks.
    sym_dir = sessions / "symlink1"
    sym_dir.mkdir(parents=True)
    (sym_dir / compression.PLAIN_FILENAME).symlink_to(plain)
    assert compression._plain_transcript_mtime(sym_dir) is None

    # 1. Dry-run Pass-2 OSError inside the generator is caught cleanly (never raises).
    def pass2_oserror(_src: Path, *, lossless: bool = False):
        def _gen():
            yield b'{"id":"m0"}\n'
            raise OSError("simulated pass-2 read error")

        return True, _gen()

    monkeypatch.setattr(transcript_mod, "fold_transcript_file_lines", pass2_oserror)
    dry_res = compression.fold_bloated_transcripts(
        config, min_bytes=4_096, min_saved_bytes=512, min_saved_ratio=0.15, now=now, dry_run=True
    )
    assert dry_res.errors == 1
    assert dry_res.updated == []

    # 2. Real-run Pass-2 OSError cleans up .tmp and does NOT stamp (transient I/O).
    real_io_err = compression.fold_bloated_transcripts(
        config, min_bytes=4_096, min_saved_bytes=512, min_saved_ratio=0.15, now=now
    )
    assert real_io_err.errors == 1
    assert plain.read_bytes() == original_bytes
    with os.scandir(target_dir) as scan:
        assert not any(e.name.endswith(".tmp") for e in scan)
    assert not (config / "cache" / compression.FOLD_CHECKED_NAME).exists()

    # 3. Low free disk headroom skips cleanly without reserving .tmp or touching plain.
    monkeypatch.undo()
    monkeypatch.setattr(compression, "_free_bytes", lambda _p: 1024)
    low_disk = compression.fold_bloated_transcripts(
        config, min_bytes=4_096, min_saved_bytes=512, min_saved_ratio=0.15, now=now
    )
    assert low_disk.updated == []
    assert low_disk.errors == 0
    assert low_disk.skipped >= 1
    assert plain.read_bytes() == original_bytes

    # 4. Pre-publish active mesh move guard aborts publish and removes .tmp.
    monkeypatch.undo()
    real_fold = transcript_mod.fold_transcript_file_lines
    move_file = config / "network" / "queue" / "move-folderr1.json"

    def fold_then_start_move(src: Path, *, lossless: bool = False):
        did_fold, stream = real_fold(src, lossless=lossless)
        move_file.parent.mkdir(parents=True, exist_ok=True)
        move_file.write_text(json.dumps({"phase": "copying"}), encoding="utf-8")
        return did_fold, stream

    monkeypatch.setattr(transcript_mod, "fold_transcript_file_lines", fold_then_start_move)
    raced = compression.fold_bloated_transcripts(
        config, min_bytes=4_096, min_saved_bytes=512, min_saved_ratio=0.15, now=now
    )
    assert raced.updated == []
    assert plain.read_bytes() == original_bytes
    with os.scandir(target_dir) as scan:
        assert not any(e.name.endswith(".tmp") for e in scan)
    move_file.unlink()

    # 5. Real-run Pass-2 deterministic non-OSError error cleans up .tmp and stamps fold:folderr1.
    def pass2_value_error(_src: Path, *, lossless: bool = False):
        def _gen():
            yield b'{"id":"m0"}\n'
            raise ValueError("simulated deterministic pass-2 bug")

        return True, _gen()

    monkeypatch.setattr(transcript_mod, "fold_transcript_file_lines", pass2_value_error)
    det_err = compression.fold_bloated_transcripts(
        config, min_bytes=4_096, min_saved_bytes=512, min_saved_ratio=0.15, now=now
    )
    assert det_err.errors == 1
    assert plain.read_bytes() == original_bytes
    with os.scandir(target_dir) as scan:
        assert not any(e.name.endswith(".tmp") for e in scan)
    checked = json.loads(
        (config / "cache" / compression.FOLD_CHECKED_NAME).read_text(encoding="utf-8")
    )
    assert "fold:folderr1" in checked
