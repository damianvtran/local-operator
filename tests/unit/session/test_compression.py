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


CASES = {
    "live_dir": (_active_parent, "the current session"),
    "live_claim": (_claim, "claimed by a live process"),
    "armed_wake": (_arm_wake, "has an armed wake"),
    "armed_monitor": (_arm_monitor, "has an armed monitor"),
    "operator_hold": (_hold, "held by the operator"),
    "open_project": (_open_project, "linked to an open project"),
    "active_parent": (_active_parent, "parent session still active"),
    "scratchpad_git": (_scratchpad_hazard, "uncommitted/unpushed work"),
    "lock_busy": (_lock, "session in use"),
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

    def unreadable(_config_dir: Path, _now: float, **_kwargs: object) -> set[str]:
        from local_operator.session.delegated_retention import _Unknowable

        raise _Unknowable("projects/: permission denied")

    monkeypatch.setattr(
        "local_operator.session.delegated_retention.active_parent_sessions", unreadable
    )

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
    _arm_wake(config, "guarded2", guarded)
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
    assert any("armed wake" in reason for reason in result.skipped_by_reason)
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
    directory = _session(config, "corrupt1")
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
    assert compression.DEFAULT_AFTER_DAYS == 14
    assert compression.policy_from_config(_StubConfig()) == _policy(after_days=14)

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
        pytest.param({}, {"past14days", "past30days"}, id="unset"),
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
    ages = {"at14days": 14, "past14days": 14 + 1 / DAY, "past30days": 30 + 1 / DAY}
    sessions = {
        sid: _session(config, sid, body=_transcript(word=sid), age_days=age, now=now)
        for sid, age in ages.items()
    }
    # A recent scratchpad write is not recorded transcript activity, and it is
    # not part of the payload that gets archived.
    pad = sessions["past14days"] / "scratchpad" / "notes.txt"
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
    recent = _session(config, "recent02", age_days=1)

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


def test_a_widened_delegated_window_protects_the_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3: the keep rule must use the CONFIGURED window, not the module constant."""
    config = _store(tmp_path, name="delegated")
    child = _session(config, "child001")
    parent = config / "sessions" / "parent01"
    parent.mkdir(parents=True)
    (parent / compression.PLAIN_FILENAME).write_bytes(_journal(turns=2))
    (parent / "subagent-roster.v1.json").write_text(
        json.dumps({"records": [{"session_dir": str(child)}]}), encoding="utf-8"
    )
    # The parent last moved 100 hours ago: outside the 48 h default, inside a
    # configured 200 h window.
    stamp = time.time() - 100 * 3600.0
    for name in (compression.PLAIN_FILENAME, "subagent-roster.v1.json"):
        os.utime(parent / name, (stamp, stamp))
    os.utime(parent, (stamp, stamp))

    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    default = compression.run_compression(config, _policy())
    assert [row.session for row in default.compressed] == ["child001"]

    # Restore the child and ask again with the configured window.
    assert compression.restore_for_write(child) is True
    os.utime(
        child / compression.PLAIN_FILENAME,
        (time.time() - 40 * 86400.0, time.time() - 40 * 86400.0),
    )
    widened = compression.run_compression(config, _policy(), delegated_window_hours=200.0)
    assert [row.session for row in widened.compressed] == []
    assert any("parent session still active" in row.reason for row in widened.skipped_rows)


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
    directory = _session(config, "cachemem")
    assert compression.compress_session(directory).status == "compressed"
    archive = compression.archive_path(directory)
    assert archive is not None
    archive_size = archive.stat().st_size

    real_free = compression._free_bytes
    try:
        # Just over the OLD budget (archive + reserve) but under the real one.
        tight = archive_size + compression.CACHE_FREE_RESERVE_BYTES + 1024
        compression._free_bytes = lambda path: tight  # type: ignore[assignment]
        with pytest.raises(compression.ArchiveCacheUnavailable):
            compression._materialise(directory, archive, "gzip")

        roomy = archive_size * compression.CACHE_EXPANSION_ESTIMATE + 1024
        compression._free_bytes = lambda path: roomy + compression.CACHE_FREE_RESERVE_BYTES
        cached = compression._materialise(directory, archive, "gzip")
        assert cached is not None and cached.exists()
        assert cached.read_bytes() == _transcript()
    finally:
        compression._free_bytes = real_free  # type: ignore[assignment]
