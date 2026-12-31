"""Transcript compression: shrink the one bulk file a session owns, and nothing else.

WHY THIS MODULE EXISTS
======================

A session directory is a handful of small sidecars beside one big file. On the
operator's store the 48.6 GB under ``sessions/`` held 7.65 GB of
``transcript.jsonl`` — and that total only grows: every turn appends, and
nothing ever rewrites a transcript. Retention trims *sessions* (and the
delegated content pass trims *scratchpads*), so the remaining unbounded term is
the transcript itself. This module bounds that term by storing old transcripts
compressed, and by making every read path resolve the compressed form
transparently.

WHAT IT IS NOT: it does not delete, age out or rewrite a session's sidecars.
``title.json``, ``origin.json``, ``created_at.json``, ``attachment.json``, the
subagent roster, ``inbox.jsonl``, the tail anchor, ``scratchpad/`` and
``attachments/`` are never compressed and never touched — listing, the
``/resume`` picker, titles, mail and every attachment keep reading exactly the
files they read before. Only ``transcript.jsonl`` is a candidate, and the
original is removed only after a byte-for-byte verified replacement exists.

THE CODEC DECISION, WITH THE NUMBERS
====================================

Primary: stdlib :mod:`compression.zstd` (PEP 784, Python 3.14+), level 3.
Fallback: :mod:`gzip`, level 6, when that module is absent (the pyproject floor
is 3.12). ``zstandard`` and ``pyzstd`` are not options for a stdlib-first
harness; the one third-party module this file touches is ``backports.zstd``,
the PEP 784 official backport, and only to DECODE on 3.12/3.13 (below).

Measured on real transcripts from this store (444-629 MB/s compress):

=================  =========  ======================  =======================
codec              ratio      compress throughput     decompress throughput
=================  =========  ======================  =======================
zstd level 3       2.3-4.7x   ~444-629 MB/s           ~1.4 GB/s
gzip level 6       2.1-3.3x   10-14x slower           proportionally slower
=================  =========  ======================  =======================

At 3.7x the 7.65 GB of live transcripts becomes ~2 GB once the corpus ages past
the threshold. The level is a module constant (:data:`ZSTD_LEVEL`,
:data:`GZIP_LEVEL`) rather than a setting: compression ratio is not a decision
a user should have to make, and a per-store level would fork the archive format.

Archives SELF-DESCRIBE by suffix — ``transcript.jsonl.zst`` or
``transcript.jsonl.gz`` — and the suffix is the only thing that decides how a
file is read (:func:`transcript_source`). An existing archive is NEVER rewritten
into another codec: a store can therefore hold both forms side by side, written
by 3.14 and 3.12 runtimes, and each is decoded by whatever can decode it.

THE CROSS-VERSION CONSEQUENCE, STATED PLAINLY
=============================================

There is no stdlib zstd before 3.14, yet one store is routinely shared across
interpreters (a field report: CLI on 3.13, desktop app on 3.14, both on the same
``~/.local-operator``). A 3.13 runtime that could not decode the 3.14 runtime's
``.zst`` archives broke more than a transcript view: the mobile daemon's
attention bootstrap aborted on the first one and retried every scan.

So READING ``.zst`` falls back to ``backports.zstd`` (PEP 784's official
backport, same ``ZstdFile`` API), declared in pyproject.toml for
``python_version < '3.14'``. The decoder is :data:`_zstd_decoder`; every read
path goes through :func:`_open_archive_reader`, which uses it.

WRITING is deliberately unchanged: :func:`available_codec` still answers
``"gzip"`` below 3.14 even when the backport is importable. The store is read
by whatever else the operator runs, including older lop builds on 3.12/3.13
(anything released before the backport was declared, or an install whose
resolver skipped it); a 3.13 writer producing ``.zst`` would hand those a
transcript they cannot open. gzip is readable by every build ever shipped, so a
3.12/3.13 writer keeps producing it; only 3.14 — where zstd is stdlib and
therefore unconditional — writes zstd.

If neither decoder is importable (a 3.12/3.13 install without the backport),
a ``.zst`` transcript is READ-ONLY unavailable: the readers raise
:class:`ArchiveUnavailable` naming the codec, they never report an empty
transcript, and :func:`has_transcript` still answers ``True`` so listing, the
picker and stored-session search still find the row.

THE SAFETY ORDERING (the whole point of this module)
====================================================

The original transcript is deleted only after a replacement that was decoded
back and hashed to the SAME sha256 is durably on disk under its final name.
Exactly, in this order — :func:`compress_session` is the transcript of it:

1. acquire the per-session writer lock, non-blocking; a held lock means "session
   in use" and the session is skipped untouched;
2. stat the source into ``sig0 = (st_dev, st_ino, st_size, st_mtime_ns)``;
3. stream source -> ``.transcript.jsonl.<pid>.<rand>.tmp`` in the SAME
   directory, created ``O_EXCL`` (a pre-existing tmp-looking file is never
   adopted, and a same-directory tmp is what makes the publish atomic), hashing
   the original bytes on the way through;
4. decode the tmp in-process and hash the result; a mismatch or a decode error
   unlinks the tmp, keeps the original, logs at ERROR and counts a failure;
5. fsync the tmp and set its mtime to the SOURCE's (the archive must carry the
   activity clock — see below);
6. re-stat the source; anything other than ``sig0`` abandons the attempt (the
   transcript changed under us) and keeps the original;
7. ``os.replace(tmp, archive)`` — the only publish, so a half-written archive is
   never observable under the archive name;
8. RENAME the source to ``.transcript.jsonl.quarantine`` in the same directory,
   then stat the RENAMED file. Unchanged -> unlink the quarantine. Changed ->
   rename it back over the plain name and unlink the archive just published. A
   writer holding an fd opened before the rename appends into the quarantined
   inode, which is exactly what that stat sees; the old order (re-stat, then
   unlink) deleted a row that landed in the window between the two calls;
9. fsync the directory, rewrite the search index's physical signature for this
   session (no re-digest), and drop the now-stale tail anchor;
10. release the lock.

Invariants the tests pin: never unlink before a verified archive exists; a
verification failure leaves the original byte-identical and no ``.tmp`` behind;
a source that grows is never deleted; the archive is never observable partially
written.

A crash between the quarantine rename and its unlink leaves the plain file under
the quarantine name. Nothing a reader looks at is missing (readers only ever ask
for the two known transcript names), and :func:`_recover_quarantine` puts it back
from three places: :func:`restore_for_write`, the start of a compression attempt,
and the pass's scan. The name is FIXED rather than pid-unique for exactly that
reason: recovery must find it with one stat, and the per-session writer lock
already guarantees at most one compressor.

THE LISTING SIDECAR
===================

A list row asks two questions of the transcript tail — the last assistant reply
and the newest failure — and asking them of an ARCHIVE means decompressing it
end to end, once per row per process. So compression writes ``preview.json``
(schema 1) beside the archive, holding exactly those two condensed strings, from
a bounded tail read of the plain file before it is retired. Readers stat it and
read ~400 B; only an archive from a build that predates the sidecar falls back
to the tail read, once. ``restore_for_write`` deletes it, because the plain file
is authoritative again; the next pass recreates it.

THE ACTIVITY CLOCK MUST NOT MOVE
================================

``retention.session_activity`` is the one ranking clock for ``/resume``, the
sidebar catalog and the cleanup policy, and it reads the mtime of a small fixed
set of names (``_ACTIVITY_FILES``). Compression therefore (a) preserves the
source transcript's mtime on the archive and (b) adds the archive names to that
set. ``/resume`` order is byte-identical before and after a pass; a compressed
session does not look "touched now" and does not jump to the top of the picker.

READING: STREAMING, BOUNDED, NO WRITES
======================================

:func:`read_head` / :func:`read_tail` / :func:`iter_lines` stream the source
through a decompressor with a fixed byte budget, so a listing scan never
materialises a 300 MB transcript. :func:`transcript_for_read` is the one
resolver for callers that need a real seekable path (page readers, forks): plain
file if present, else the archive decompressed into a bounded cache
(``<config>/cache/decompressed/<id>/``), and ``None`` only when there is
neither. The cache is validated against the archive's stat, LRU-evicted at
:data:`CACHE_MAX_BYTES` / :data:`CACHE_MAX_ENTRIES`, and skipped entirely when
free disk space is tight — in which case the archive is restored in place
instead. A read never fails because the cache could not be written.

THE WRITER LOCK
===============

``<session>/.transcript.lock``, ``flock(LOCK_EX|LOCK_NB)`` on POSIX and
``msvcrt.locking`` on Windows, a no-op where neither exists. The compressor
takes it non-blocking and skips when busy. A :class:`~local_operator.session.
transcript.Transcript` (stage B) takes it for the instance's whole lifetime —
the exact statement "a runtime has this session open" — so compress-then-append
cannot interleave with a live writer. Process death releases ``flock``, so the
lock is crash-safe by construction; :func:`acquire_writer` keeps an in-process
refcount registry so two ``Transcript`` objects in one process do not steal or
release each other's lock.

IMPORT DISCIPLINE
=================

Module-level imports are stdlib ONLY, so this module can be imported (and its
reader helpers exercised) standalone under a 3.14 interpreter. Everything that
belongs to the harness — ``cleanup`` for the hard guards, ``retention`` for the
clock, ``delegated_retention`` for the keep rules, ``search_index`` for the
signature rewrite — is imported lazily inside the functions that need it. That
also keeps the import graph from growing an edge cycle through ``retention``.
"""

from __future__ import annotations

import bisect
import gzip
import hashlib
import json
import logging
import os
import re
import secrets
import stat as _stat
import struct
import tempfile
import threading
import time
from collections import OrderedDict, deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable, Iterator, Mapping

try:  # PEP 784 — Python 3.14+. The only codec import that may be absent.
    # The 3.12/3.13 typeshed the repo type-checks against has no ``compression.zstd``
    # symbol; the branch is real and CI's 3.14 leg executes it.
    from compression import zstd as _zstd  # pyright: ignore[reportAttributeAccessIssue]
except ImportError:  # 3.12/3.13: gzip is the working codec.
    _zstd = None

#: The zstd module used to DECODE: stdlib on 3.14, else ``backports.zstd``
#: (same API, PEP 784 backport), else ``None``. Kept separate from ``_zstd`` on
#: purpose — ``_zstd`` alone decides the WRITE codec (:func:`available_codec`),
#: so a 3.12/3.13 build that can now read ``.zst`` still writes gzip that every
#: older build can read (module docstring, "cross-version consequence").
_zstd_decoder: Any
if _zstd is not None:
    _zstd_decoder = _zstd
else:
    try:
        from backports import zstd as _backport  # pyright: ignore[reportMissingImports]
    except ImportError:  # backport not installed: .zst is read-unavailable
        _zstd_decoder = None
    else:
        _zstd_decoder = _backport


def zstd_decoder() -> Any:
    """The importable zstd module for decoding, or ``None``.

    Public so other readers of zstd streams (harness import's Codex rollouts)
    share this module's stdlib-then-backport resolution instead of repeating
    a 3.14-only import.
    """
    return _zstd_decoder


try:  # POSIX advisory locks; absent on Windows.
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - exercised on Windows only
    _fcntl = None

try:  # Windows advisory locks; absent on POSIX.
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - exercised on POSIX only
    _msvcrt = None


logger = logging.getLogger(__name__)

__all__ = [
    "ARCHIVE_FILENAMES",
    "CACHE_MAX_BYTES",
    "CACHE_MAX_ENTRIES",
    "COMPRESSION_LOG_NAME",
    "COMPRESSION_PATH",
    "COOLDOWN_SIDECAR_NAME",
    "CompressionPolicy",
    "CompressionResult",
    "DEFAULT_AFTER_DAYS",
    "DEFAULT_BUDGET_S",
    "DEFAULT_ENABLED",
    "FOLD_CHECKED_MAX_ENTRIES",
    "FOLD_CHECKED_NAME",
    "FOLD_DEFAULT_BUDGET_S",
    "FOLD_MIN_BYTES",
    "FOLD_MIN_SAVED_BYTES",
    "FOLD_MIN_SAVED_RATIO",
    "LAST_COMPRESSION_NAME",
    "LOCK_NAME",
    "MAX_AFTER_DAYS",
    "MIN_AFTER_DAYS",
    "Outcome",
    "PLAIN_FILENAME",
    "POST_RESTORE_COOLDOWN_S",
    "PREVIEW_SIDECAR_NAME",
    "PREVIEW_TAIL_BYTES",
    "QUARANTINE_NAME",
    "SEEKABLE_FRAME_TARGET_BYTES",
    "SeekableTranscriptFile",
    "TranscriptMaintenanceResult",
    "UPGRADE_DEFAULT_BUDGET_S",
    "WRITER_LOCK_WAIT_S",
    "WRITER_WAIT_POLL_S",
    "acquire_writer",
    "archive_path",
    "available_codec",
    "compact_bloated_rosters",
    "compress_from_config",
    "compress_session",
    "fold_bloated_transcripts",
    "has_transcript",
    "iter_lines",
    "live_policy_provider",
    "open_seekable_transcript",
    "plain_path",
    "policy_from_config",
    "read_head",
    "read_listing_preview",
    "read_tail",
    "read_tail_window",
    "release_writer",
    "release_writer_from_finaliser",
    "transcript_state",
    "restore_for_write",
    "run_compression",
    "run_compression_sweeps",
    "transcript_for_read",
    "transcript_source",
    "unreadable_archive_error",
    "upgrade_legacy_archives",
    "write_last_compression",
    "write_listing_preview",
]


class ArchiveError(Exception):
    """A transcript archive could not be read.

    Deliberately NOT caught by the readers themselves: a listing that silently
    turned an undecodable archive into an empty transcript would hide the
    session's whole body while still showing its row (see
    ``tests/unit/session/test_compression.py``). Callers that enumerate a store
    catch this and render the row with a degraded preview.
    """


class ArchiveUnavailable(ArchiveError):
    """The archive exists but THIS build has no decoder for its codec.

    The cross-version case documented in the module docstring: a ``.zst``
    archive read by a 3.12/3.13 runtime. Distinct from a corrupt archive so the
    message can say which build could read it instead of implying data loss.
    """


class ArchiveCorrupt(ArchiveError):
    """The archive exists but did not decode."""


class ArchiveCacheUnavailable(ArchiveError):
    """The archive is readable; THIS HOST could not make the temporary plain copy.

    Distinct from :class:`ArchiveCorrupt` because nothing is wrong with the archive:
    the cache volume has no room, or its directory cannot be created, and the same
    call succeeds once the host has room or permission. The two used to collapse into
    one sentence ("not enough space") whenever the cache failed after a successful
    header-open, which reported a truncated archive as a full disk and sent triage
    after the wrong fact (review round 3, m-1).
    """


class _ArchiveCachePublicationChanged(ArchiveCacheUnavailable):
    """The decoded copy or its receipt was displaced, not a reason to restore."""


# ---------------------------------------------------------------------------
# Names, defaults, bounds
# ---------------------------------------------------------------------------

#: The one bulk file this module may compress. Kept in step with
#: ``retention.TRANSCRIPT_FILENAME`` by a test rather than imported at module
#: level: this module must import standalone, and ``retention`` is a lazy import
#: everywhere else here.
PLAIN_FILENAME = "transcript.jsonl"

#: Archive suffixes, keyed by codec. The suffix IS the format statement — there
#: is no sidecar and no header this module writes (zstd and gzip both carry
#: their own framing), so a reader that finds ``transcript.jsonl.zst`` knows
#: exactly what to do with it.
ARCHIVE_SUFFIXES: dict[str, str] = {"zstd": ".zst", "gzip": ".gz"}

#: The archive names, in preference order. Present so a single place can tell
#: ``retention._ACTIVITY_FILES`` (and anything else enumerating sidecar names)
#: what a compressed transcript is called.
ARCHIVE_FILENAMES: tuple[str, ...] = tuple(
    PLAIN_FILENAME + suffix for suffix in ARCHIVE_SUFFIXES.values()
)

#: The per-session writer lock (see the module docstring's lock protocol).
LOCK_NAME = ".transcript.lock"

#: Where the plain transcript is parked while compression decides whether it may
#: be retired. Dot-prefixed so a directory listing reads it as bookkeeping, and
#: FIXED rather than pid-unique because crash recovery has to find it with one
#: stat: the per-session writer lock already guarantees at most one renamer, so
#: uniqueness would buy a glob per session directory and nothing else. Readers
#: never look at this name — only :func:`_recover_quarantine` and the protocol
#: do.
QUARANTINE_NAME = f".{PLAIN_FILENAME}.quarantine"

#: The listing sidecar written beside an archive at compression time, and its
#: schema. Holding one condensed assistant line and one failure line, it is what
#: keeps a cold listing from decompressing every archive to paint its rows.
PREVIEW_SIDECAR_NAME = "preview.json"
PREVIEW_SIDECAR_SCHEMA = 1

#: Bytes of the plain tail read at compression time to build that sidecar.
#: Equal to ``resume.PREVIEW_SCAN_BYTES`` by construction — a test pins the two
#: together, because this module must import standalone (no harness import at
#: module scope) while the reader that consumes the value lives in ``resume``.
PREVIEW_TAIL_BYTES = 64_000

#: A sidecar read is bounded: the document holds two strings capped at
#: ``resume.PREVIEW_MAX_CHARS`` each. Anything larger is not ours.
PREVIEW_SIDECAR_MAX_BYTES = 4096

#: Append-only record of every compression that landed, inside the store it
#: describes: ``{"at", "session", "codec", "bytes_before", "bytes_after",
#: "actor", "pid"}``. Mirrors ``cleanup.CLEANUP_LOG_NAME``; dry runs are not
#: recorded. Unlike the cleanup log this is a RECEIPT, not a gate: nothing is
#: removed unverified, so a write failure costs an audit row and never a file.
COMPRESSION_LOG_NAME = ".compression-log.jsonl"

#: The last pass that actually compressed something, beside the log. Written
#: only when ``result.compressed`` is non-empty (a pass that did nothing is not
#: news).
LAST_COMPRESSION_NAME = "last-compression.json"

#: Where the policy lives. MUST be the same tuple ``settings_io`` writes —
#: the historical bug this pattern exists to prevent is a switch written under
#: one path and read under another (see ``cleanup.CLEANUP_PATH``).
COMPRESSION_PATH: tuple[str, ...] = ("session", "compression")

DEFAULT_ENABLED = True
DEFAULT_AFTER_DAYS = 1
MIN_AFTER_DAYS = 1
MAX_AFTER_DAYS = 3650

#: Codec levels. Zstd uses level 6 with 512 KiB line-aligned seekable frames
#: (checksum_flag=1); gzip remains the Python <3.14 fallback at level 6.
ZSTD_LEVEL = 6
GZIP_LEVEL = 6

#: Standard Zstd Seekable Format framing & reader constants.
#: Line-aligned frames targeting 512 KiB uncompressed allow O(1) tail/page reads
#: decoding 1-2 frames (< 2 ms) without materializing into ``cache/decompressed/``,
#: while remaining 100% standard concatenated zstd (libzstd skips 0x184D2A5E frames).
SEEKABLE_FRAME_TARGET_BYTES = 512 * 1024
_SEEKABLE_SKIPPABLE_MAGIC = 0x184D2A5E
_SEEKABLE_FOOTER_MAGIC = 0x8F92EAB1
_SEEKABLE_DESCRIPTOR = 0x00
_SEEKABLE_FOOTER_SIZE = 9
_SEEKABLE_MAX_U32 = 0xFFFFFFFF
_SEEKABLE_LRU_FRAMES = 4

#: Bookkeeping sidecar stamped on ``restore_for_write`` so a zero-turn wake of a
#: compressed session cannot bounce compress->wake->compress within 24h. Registered
#: in ``retention._SIDECAR_NAMES`` so it never moves the session activity clock.
COOLDOWN_SIDECAR_NAME = ".compression-cooldown"
POST_RESTORE_COOLDOWN_S = 86400.0

#: Strict pattern for regular proof files inside ``<session>/.file-provenance/``
#: that become offset-invalid once pre-compression folding rewrites the journal.
#: Preserves ``meta.json`` and ``.file-provenance.initialized.json`` strictly.
_PROVENANCE_PROOF_RE = re.compile(r"[0-9a-f]{32}\.json")

#: Periodic hourly compression sweep coordination (mirroring ``delegated_retention``).
SWEEP_LOCK_NAME = ".compression-sweep.lock"
SWEEP_STATE_NAME = ".compression-sweep-state.json"
STEADY_SWEEP_S = 3600.0
FRESH_SWEEP_S = 900.0
DRAIN_RESUME_S = 5.0
LOCK_BUSY_RETRY_S = 30.0
SWEEP_BUDGET_S = 30.0

#: Bounded maintenance pass parameters for compacting bloated ``subagent-roster.v1.json`` files.
ROSTER_COMPACT_MIN_BYTES = 64 * 1024
ROSTER_COMPACT_BUDGET_S = 5.0
ROSTER_COMPACT_MAX_FILES = 200

#: In-place folding bounds for unlocked bloated plain ``transcript.jsonl`` files
#: and legacy single-frame ``.zst`` upgrade bounds.
FOLD_MIN_BYTES = 32 * 1024 * 1024
FOLD_MIN_SAVED_BYTES = 4 * 1024 * 1024
FOLD_MIN_SAVED_RATIO = 0.15
FOLD_DEFAULT_BUDGET_S = 20.0
#: Cache of ``(st_ino, st_size, st_mtime_ns)`` stamps under ``<config_dir>/cache/``
#: so already-folded or unshrinkable large transcripts skip in O(1) stat on
#: subsequent hourly sweeps without re-reading hundreds of megabytes.
FOLD_CHECKED_NAME = ".fold-checked.json"
FOLD_CHECKED_MAX_ENTRIES = 2000
UPGRADE_DEFAULT_BUDGET_S = 15.0

#: The startup pass's wall-clock budget. The store maintenance sequence runs
#: after the first frame and must not hold a launch hostage: this pass stops
#: between sessions when the budget is spent, and the next launch (or the hourly
#: sweep in a long-lived runtime) continues. A CLI caller passes ``float("inf")``
#: or a larger budget — a person who typed a command waits for it.
DEFAULT_BUDGET_S = 20.0

#: Streaming chunk for compression, verification and tail reads. Bounded memory
#: is a property of the readers, not an accident of small test fixtures.
CHUNK = 1024 * 1024

#: The decompressed cache's bounds (bytes of decompressed transcript, entries).
#: A cache that outgrows either is trimmed least-recently-used first.
CACHE_MAX_BYTES = 128 * 1024 * 1024
CACHE_MAX_ENTRIES = 16

#: Free space that must remain on the cache's volume after materialising an
#: archive into it. Under that, the archive is restored in place instead (which
#: is also how a read succeeds on a store whose cache volume is full).
CACHE_FREE_RESERVE_BYTES = 512 * 1024 * 1024

#: How much bigger than its archive a cache copy is budgeted to be. The gate in
#: :func:`_materialise` must reserve room for the bytes it WRITES, which are the
#: DECOMPRESSED ones; the archive's size would under-book by the compression
#: ratio. The measured corpus expands ~3.7x, so 5x leaves headroom for the tail
#: of the distribution. Over-budget answers fall back to the documented in-place
#: restore; they never fail a read.
CACHE_EXPANSION_ESTIMATE = 5

#: A session's cold-read hint; invalidated when the transcript's physical form
#: changes (the anchor stores byte offsets and sizes of the PLAIN file).
TAIL_ANCHOR_NAME = "tail-anchor.v1.json"

#: How often the cache meta's ``last_used`` is rewritten on a reuse. Every
#: materialise would otherwise be a write on a read path; a stale-by-minutes
#: LRU order is not worth that.
CACHE_TOUCH_INTERVAL_S = 300.0

#: Old source stamps described the names around a decode, not its physical FD.
#: Such cache records remain usable by legacy readers, but never as proof.
_CACHE_SOURCE_PROOF = "held-decoder-fd-v1"


# ---------------------------------------------------------------------------
# Codec availability and file names
# ---------------------------------------------------------------------------


def available_codec() -> str:
    """The codec this build writes: ``"zstd"`` on 3.14+, else ``"gzip"``.

    Reading is NEVER routed through this: a reader dispatches on the archive's
    own suffix (:func:`_codec_for`), so a gzip-only build still decodes the gzip
    archives it shares with a zstd build, decodes zstd through
    :data:`_zstd_decoder` (the backport on 3.12/3.13), and reports a zstd
    archive it has no decoder for as :class:`ArchiveUnavailable` rather than
    as absent. A decoder being importable deliberately does NOT promote the
    write codec — see the module docstring.
    """
    return "zstd" if _zstd is not None else "gzip"


def plain_path(directory: Path) -> Path:
    """The plain transcript path, whether or not it exists."""
    return Path(directory) / PLAIN_FILENAME


def _codec_for(path: Path) -> str | None:
    """``"zstd"`` / ``"gzip"`` from the file's suffix, else ``None``."""
    name = Path(path).name
    for codec, suffix in ARCHIVE_SUFFIXES.items():
        if name.endswith(suffix):
            return codec
    return None


def archive_path(directory: Path) -> Path | None:
    """The existing archive for ``directory``, or ``None``.

    ``.zst`` is preferred when both forms are present. Both can legitimately
    coexist for one session (a 3.12 runtime compressed it, later a 3.14 runtime
    restored and re-compressed it; or a restore that left the old archive of the
    other codec behind after a failed unlink). Reading the newer codec is the
    right preference; and because :func:`restore_for_write` drops every archive
    name it finds, the ambiguity is transient.
    """
    directory = Path(directory)
    for name in ARCHIVE_FILENAMES:
        candidate = directory / name
        try:
            if candidate.is_file():
                return candidate
        except OSError:  # pragma: no cover - is_file already folds OSError
            continue
    return None


#: The three answers :func:`transcript_state` gives. ``unreadable`` is NOT
#: absence: a directory this process may not traverse must never be read as
#: "nothing durable here", because every remover in the product treats that
#: answer as permission.
TRANSCRIPT_PRESENT = "present"
TRANSCRIPT_ABSENT = "absent"
TRANSCRIPT_UNREADABLE = "unreadable"


def transcript_state(directory: Path) -> str:
    """``present`` / ``absent`` / ``unreadable`` for the session in ``directory``.

    THE existence question, with the unreadable case kept separate instead of
    folded into ``absent``. A caller that only needs "can I show this row" wants
    :func:`has_transcript`; a caller that DELETES on absence — the two
    failed-create removals, the audited removal primitive, a sweep that deletes
    an unreferenced attachment — must ask this, because an ``EACCES`` on the
    directory is not evidence that the transcript is gone.
    """
    directory = Path(directory)
    try:
        if plain_path(directory).exists():
            return TRANSCRIPT_PRESENT
    except OSError:
        return TRANSCRIPT_UNREADABLE
    for name in ARCHIVE_FILENAMES:
        try:
            if (directory / name).is_file():
                return TRANSCRIPT_PRESENT
        except OSError:
            return TRANSCRIPT_UNREADABLE
    return TRANSCRIPT_ABSENT


def has_transcript(directory: Path) -> bool:
    """Whether this session has a transcript in ANY physical form.

    THE existence check. Every surface that asks "is there anything here?" must
    ask this rather than statting ``transcript.jsonl``, or a compressed session
    reads as an empty one: no row in a listing, no hit in search, an "empty"
    conversation on open. A zero-byte plain file counts as present — it is a
    transcript that exists and holds nothing, which is a different fact from
    absence and is the caller's to interpret.

    An unreadable directory answers ``False`` here (this is the tolerant form,
    used by listing surfaces whose failure mode is a missing row). Anything that
    acts ON the answer must use :func:`transcript_state`.
    """
    return transcript_state(directory) == TRANSCRIPT_PRESENT


def transcript_source(directory: Path) -> tuple[Path, str | None]:
    """``(path, codec)`` for whatever is physically on disk.

    ``(plain_path, None)`` when the plain file exists; ``(archive, codec)`` when
    only an archive does. When NEITHER exists the plain path is returned with
    ``None`` so a caller can stat it and get the same ``FileNotFoundError`` it
    always handled — this function does not raise.

    This is the resolver for content reads and for the search index's PHYSICAL
    signature: the signature must describe the file on disk, not the logical
    transcript, or a compressed session re-digests on every picker open.
    """
    directory = Path(directory)
    plain = plain_path(directory)
    try:
        if plain.exists():
            return plain, None
    except OSError:
        pass
    archive = archive_path(directory)
    if archive is not None:
        return archive, _codec_for(archive)
    return plain, None


def observe_transcript_source(
    directory: Path, *, plain_only: bool = False
) -> tuple[str, os.stat_result] | None:
    """Strict, metadata-only observation for a reader's generation proof.

    Follow the resolver's plain → preferred archive order, but don't turn a
    permission or storage error into evidence of absence. A plain cut need only
    prove the preferred name still exists at its original stamp, so it can skip
    both archive probes. Nothing here opens, restores, or decompresses content.
    """
    plain = plain_path(directory)
    try:
        return plain.name, plain.stat()
    except FileNotFoundError:
        if plain_only:
            return None
    for name in ARCHIVE_FILENAMES:
        try:
            info = (directory / name).stat()
        except FileNotFoundError:
            continue
        if _stat.S_ISREG(info.st_mode):
            return name, info
    return None


# ---------------------------------------------------------------------------
# Streaming readers
# ---------------------------------------------------------------------------


#: A decoded archive reader. ``gzip.GzipFile`` and ``compression.zstd.ZstdFile``
#: are both file-like but neither is typed as ``BinaryIO`` (and the zstd type
#: does not exist at all on a 3.12 build), so the annotation is ``Any`` with this
#: note rather than a Protocol that has to restate two stdlib signatures.
_ArchiveReader = Any


def _open_archive_reader(
    archive: Path, codec: str | None, *, source: BinaryIO | None = None
) -> _ArchiveReader:
    """Stream from the caller's held file when supplied, never reopen by name.

    Raises :class:`ArchiveUnavailable` when this build has no decoder for the
    codec and :class:`ArchiveCorrupt` when opening or reading fails. Callers
    translate those into a degraded row or an honest error — never into an
    empty transcript.
    """
    compressed = os.fspath(archive) if source is None else source
    if codec == "zstd":
        if _zstd_decoder is None:
            raise ArchiveUnavailable(
                "transcript archive uses zstd, which this Python build cannot decode"
            )
        try:
            return _zstd_decoder.ZstdFile(compressed, "rb")
        except Exception as exc:  # noqa: BLE001 - any decoder failure is corruption
            raise ArchiveCorrupt(f"{archive.name}: {exc}") from exc
    if codec == "gzip":
        try:
            return gzip.open(compressed, "rb")
        except OSError as exc:
            raise ArchiveCorrupt(f"{archive.name}: {exc}") from exc
    raise ArchiveCorrupt(f"{archive.name}: not a known archive form")


def _open_reader(directory: Path) -> tuple[BinaryIO | _ArchiveReader, str | None]:
    """``(reader, codec)`` for the transcript of ``directory``."""
    path, codec = transcript_source(directory)
    if codec is None:
        return path.open("rb"), None
    return _open_archive_reader(path, codec), codec


def read_head(directory: Path, limit: int) -> bytes:
    """The first ``limit`` bytes of the transcript, decompressing only that much.

    The work is bounded by the BUDGET, not by the transcript: zstd and gzip both
    yield incrementally, so a 300 MB archive costs a few chunks to read the first
    256 kB. Raises :class:`ArchiveError` for an archive this build cannot decode
    — an honest failure, not ``b""``, because ``b""`` reads as "empty
    conversation" everywhere a caller looks.
    """
    budget = max(0, int(limit))
    if budget == 0:
        return b""
    try:
        reader, codec = _open_reader(Path(directory))
    except (OSError, ValueError):
        # Same contract as ``read_tail``: a plain journal that cannot be opened
        # reads as empty; an archive's ArchiveError propagates.
        return b""
    try:
        with reader:
            try:
                return reader.read(budget)
            except ArchiveError:
                raise
            except Exception as exc:  # noqa: BLE001 - gzip/zstd raise their own types
                if codec is None:
                    return b""
                raise ArchiveCorrupt(f"{Path(directory).name}: {exc}") from exc
    except (FileNotFoundError, IsADirectoryError):
        return b""
    except OSError as exc:
        if codec is None:
            return b""
        raise ArchiveCorrupt(f"{Path(directory).name}: {exc}") from exc


# ---------------------------------------------------------------------------
# Seekable Multi-Frame Zstd reader (zero-materialization random/tail access)
# ---------------------------------------------------------------------------


def _parse_seek_table(fh: BinaryIO) -> tuple[list[int], list[int], int] | None:
    """Parse a standard Zstd Seekable Format skippable frame at EOF.

    Returns ``(comp_offsets, decomp_offsets, total_decomp_size)`` prefix-sum
    arrays of length ``num_frames + 1``, or ``None`` if the file is not a valid
    seekable archive (legacy single-frame ``.zst`` or corrupt footer).
    """
    try:
        fh.seek(0, os.SEEK_END)
        file_size = fh.tell()
        if file_size < 8 + _SEEKABLE_FOOTER_SIZE:
            return None
        fh.seek(file_size - _SEEKABLE_FOOTER_SIZE)
        footer = fh.read(_SEEKABLE_FOOTER_SIZE)
        if len(footer) != _SEEKABLE_FOOTER_SIZE:
            return None
        num_frames, descriptor, seek_magic = struct.unpack("<IBI", footer)
        if seek_magic != _SEEKABLE_FOOTER_MAGIC:
            return None
        # Bit 7 is checksum_flag (entry size 12 vs 8); reserved bits 0..6 must be 0.
        if descriptor & 0x7F:
            return None
        has_entry_checksum = bool(descriptor & 0x80)
        entry_size = 12 if has_entry_checksum else 8
        expected_payload = num_frames * entry_size + _SEEKABLE_FOOTER_SIZE
        if expected_payload > _SEEKABLE_MAX_U32:
            return None
        skippable_total = 8 + expected_payload
        if skippable_total > file_size:
            return None
        table_start = file_size - skippable_total
        fh.seek(table_start)
        header = fh.read(8)
        if len(header) != 8:
            return None
        skip_magic, skip_payload = struct.unpack("<II", header)
        if skip_magic != _SEEKABLE_SKIPPABLE_MAGIC or skip_payload != expected_payload:
            return None
        table_bytes = fh.read(num_frames * entry_size)
        if len(table_bytes) != num_frames * entry_size:
            return None
    except OSError:
        return None

    comp_offsets: list[int] = [0]
    decomp_offsets: list[int] = [0]
    comp_pos = 0
    decomp_pos = 0
    fmt = "<III" if has_entry_checksum else "<II"
    for entry in struct.iter_unpack(fmt, table_bytes):
        comp_size = entry[0]
        decomp_size = entry[1]
        if comp_size <= 0:
            return None
        comp_pos += comp_size
        decomp_pos += decomp_size
        comp_offsets.append(comp_pos)
        decomp_offsets.append(decomp_pos)
    # Every byte before the skippable seek table must be accounted for exactly.
    if comp_pos != table_start:
        return None
    return comp_offsets, decomp_offsets, decomp_pos


class SeekableTranscriptFile:
    """Read-only binary file-like object over a standard Seekable Zstd archive.

    Decodes only the touched 512 KiB frames on demand with a bounded 4-frame LRU
    cache (~2-4 MiB max RAM) and ZERO writes to ``cache/decompressed/``.
    Supports ``read``, ``readline``, ``seek`` (``SEEK_SET``/``SEEK_CUR``/``SEEK_END``),
    ``tell``, ``fileno`` (underlying archive FD for generation proofs), ``close``,
    and the context-manager protocol.
    """

    def __init__(
        self,
        path: Path | str,
        *,
        max_cache_frames: int = _SEEKABLE_LRU_FRAMES,
        _fh: BinaryIO | None = None,
        _parsed: tuple[list[int], list[int], int] | None = None,
    ) -> None:
        if _zstd_decoder is None:
            if _fh is not None:
                _fh.close()
            raise ArchiveUnavailable(
                "transcript archive uses zstd, which this Python build cannot decode"
            )
        self._path = Path(path)
        self._max_cache_frames = max(1, int(max_cache_frames))
        self._closed = False
        self._pos = 0
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        if _fh is not None and _parsed is not None:
            self._fh: BinaryIO = _fh
            self._comp_offsets, self._decomp_offsets, self._size = _parsed
            return
        try:
            fh = self._path.open("rb")
        except OSError as exc:
            raise ArchiveCorrupt(f"{self._path.name}: {exc}") from exc
        parsed = _parse_seek_table(fh)
        if parsed is None:
            fh.close()
            raise ArchiveCorrupt(f"{self._path.name}: missing or corrupt seek table")
        self._fh = fh
        self._comp_offsets, self._decomp_offsets, self._size = parsed

    @classmethod
    def try_open(
        cls,
        path: Path | str,
        *,
        max_cache_frames: int = _SEEKABLE_LRU_FRAMES,
    ) -> tuple["SeekableTranscriptFile", os.stat_result] | None:
        """Open ``path`` as a seekable zstd archive, or return ``None`` if non-seekable.

        Raises :class:`ArchiveUnavailable` when this Python build has no zstd
        decoder at all; returns ``None`` for legacy single-frame ``.zst`` files or
        corrupt seek footers so callers fall back cleanly to streaming / cache.
        """
        if _zstd_decoder is None:
            raise ArchiveUnavailable(
                "transcript archive uses zstd, which this Python build cannot decode"
            )
        archive = Path(path)
        try:
            fh = archive.open("rb")
        except OSError:
            return None
        try:
            st = os.fstat(fh.fileno())
            parsed = _parse_seek_table(fh)
        except OSError:
            fh.close()
            return None
        if parsed is None:
            fh.close()
            return None
        return (
            cls(archive, max_cache_frames=max_cache_frames, _fh=fh, _parsed=parsed),
            st,
        )

    @property
    def logical_size(self) -> int:
        return self._size

    @property
    def num_frames(self) -> int:
        return len(self._comp_offsets) - 1

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def fileno(self) -> int:
        self._ensure_open()
        return self._fh.fileno()

    def _ensure_open(self) -> None:
        if self._closed:
            raise ValueError("I/O operation on closed file.")

    def _load_frame(self, frame_idx: int) -> bytes:
        cached = self._cache.get(frame_idx)
        if cached is not None:
            self._cache.move_to_end(frame_idx)
            return cached
        comp_start = self._comp_offsets[frame_idx]
        comp_len = self._comp_offsets[frame_idx + 1] - comp_start
        expected_len = self._decomp_offsets[frame_idx + 1] - self._decomp_offsets[frame_idx]
        try:
            self._fh.seek(comp_start)
            raw = self._fh.read(comp_len)
        except OSError as exc:
            raise ArchiveCorrupt(
                f"{self._path.name}: frame {frame_idx} read failed: {exc}"
            ) from exc
        if len(raw) != comp_len:
            raise ArchiveCorrupt(f"{self._path.name}: frame {frame_idx} truncated")
        try:
            decompressor = _zstd_decoder.ZstdDecompressor()
            decoded = decompressor.decompress(raw)
        except Exception as exc:  # noqa: BLE001 - decoder-specific error types
            raise ArchiveCorrupt(
                f"{self._path.name}: frame {frame_idx} decode failed: {exc}"
            ) from exc
        # Reject truncated frames (e.g. a stripped 4-byte XXH64 checksum where
        # all payload bytes decoded but the frame trailer never completed) and
        # trailing garbage bytes inside ``comp_len``.
        if not decompressor.eof or decompressor.unused_data:
            raise ArchiveCorrupt(
                f"{self._path.name}: frame {frame_idx} incomplete or trailing data "
                f"(eof={decompressor.eof}, unused={len(decompressor.unused_data)})"
            )
        if len(decoded) != expected_len:
            raise ArchiveCorrupt(
                f"{self._path.name}: frame {frame_idx} size mismatch "
                f"(expected {expected_len}, got {len(decoded)})"
            )
        self._cache[frame_idx] = decoded
        if len(self._cache) > self._max_cache_frames:
            self._cache.popitem(last=False)
        return decoded

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        self._ensure_open()
        if whence == os.SEEK_SET:
            target = offset
        elif whence == os.SEEK_CUR:
            target = self._pos + offset
        elif whence == os.SEEK_END:
            target = self._size + offset
        else:
            raise ValueError(f"invalid whence ({whence}, should be 0, 1 or 2)")
        if target < 0:
            raise ValueError(f"negative seek value {target}")
        self._pos = target
        return self._pos

    def tell(self) -> int:
        self._ensure_open()
        return self._pos

    def read(self, size: int = -1) -> bytes:
        self._ensure_open()
        if size == 0 or self._pos >= self._size:
            return b""
        remaining = (
            self._size - self._pos
            if (size is None or size < 0)
            else min(size, self._size - self._pos)
        )
        if remaining <= 0:
            return b""
        frame_idx = bisect.bisect_right(self._decomp_offsets, self._pos) - 1
        frame = self._load_frame(frame_idx)
        offset_in_frame = self._pos - self._decomp_offsets[frame_idx]
        if offset_in_frame + remaining <= len(frame):
            self._pos += remaining
            return frame[offset_in_frame : offset_in_frame + remaining]
        parts: list[bytes] = []
        while remaining > 0 and frame_idx < self.num_frames:
            frame = self._load_frame(frame_idx)
            offset_in_frame = self._pos - self._decomp_offsets[frame_idx]
            avail = len(frame) - offset_in_frame
            if avail > 0:
                take = min(remaining, avail)
                parts.append(frame[offset_in_frame : offset_in_frame + take])
                self._pos += take
                remaining -= take
            frame_idx += 1
        return b"".join(parts)

    def readline(self, size: int = -1) -> bytes:
        self._ensure_open()
        if size == 0 or self._pos >= self._size:
            return b""
        remaining = (
            self._size - self._pos
            if (size is None or size < 0)
            else min(size, self._size - self._pos)
        )
        if remaining <= 0:
            return b""
        frame_idx = bisect.bisect_right(self._decomp_offsets, self._pos) - 1
        parts: list[bytes] = []
        while remaining > 0 and frame_idx < self.num_frames:
            frame = self._load_frame(frame_idx)
            offset_in_frame = self._pos - self._decomp_offsets[frame_idx]
            avail = len(frame) - offset_in_frame
            if avail > 0:
                take = min(remaining, avail)
                end_in_frame = offset_in_frame + take
                nl = frame.find(b"\n", offset_in_frame, end_in_frame)
                if nl != -1:
                    chunk = frame[offset_in_frame : nl + 1]
                    self._pos += len(chunk)
                    if not parts:
                        return chunk
                    parts.append(chunk)
                    return b"".join(parts)
                chunk = frame[offset_in_frame:end_in_frame]
                self._pos += len(chunk)
                remaining -= len(chunk)
                if remaining == 0 and not parts:
                    return chunk
                parts.append(chunk)
            frame_idx += 1
        return b"".join(parts)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._cache.clear()
            self._fh.close()

    def __enter__(self) -> "SeekableTranscriptFile":
        self._ensure_open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def open_seekable_transcript(
    directory: Path | str,
    *,
    read_only: bool = False,
    archive_proof: list["ArchiveReadProof"] | None = None,
) -> tuple[Any, int, bool] | None:
    """Open ``directory``'s transcript as a seekable binary handle without materializing.

    Returns ``(handle, logical_size, is_plain)``, or ``None`` when no transcript
    exists:
    - Plain ``transcript.jsonl``: opens directly (``is_plain=True``).
    - Seekable multi-frame ``transcript.jsonl.zst``: opens
      :class:`SeekableTranscriptFile` directly over the archive FD (ZERO disk
      writes to ``cache/decompressed/``, ``is_plain=False``), recording an
      :class:`ArchiveReadProof` tied to that exact FD when requested.
    - Legacy single-frame ``.zst`` or ``.gz`` (or a corrupt seek footer whose
      data frames still stream cleanly): falls back to :func:`transcript_for_read`.
    """
    directory = Path(directory)
    plain = plain_path(directory)
    try:
        handle = plain.open("rb")
    except FileNotFoundError:
        handle = None
    if handle is not None:
        try:
            st = os.fstat(handle.fileno())
        except OSError:
            handle.close()
            raise
        return handle, st.st_size, True

    archive = archive_path(directory)
    if archive is None:
        return None
    codec = _codec_for(archive)
    if codec is None:
        raise ArchiveCorrupt(f"{archive.name}: not a known archive form")
    if codec == "zstd":
        opened_seekable = SeekableTranscriptFile.try_open(archive)
        if opened_seekable is not None:
            seekable, st = opened_seekable
            if archive_proof is not None:
                stamp = journal_file_stamp(st)
                archive_proof.append(ArchiveReadProof((archive.name, stamp), stamp))
            return seekable, seekable.logical_size, False

    path = transcript_for_read(directory, read_only=read_only, archive_proof=archive_proof)
    if path is None:
        return None
    handle = path.open("rb")
    try:
        st = os.fstat(handle.fileno())
    except OSError:
        handle.close()
        raise
    return handle, st.st_size, path == plain


def read_tail_window(directory: Path, limit: int) -> tuple[bytes, bool]:
    """The last ``limit`` bytes, plus whether the source is LONGER than them.

    The flag is the difference between a window that starts mid-row and one
    that starts on a whole row, and callers that parse the window depend on it:
    a source of exactly ``limit`` bytes is not truncated, so its first line is
    real and dropping it would lose the oldest entry of the window (review n1).

    A PLAIN journal is seeked to ``size - limit``: the read is bounded by the
    caller's budget and independent of the file's size. A SEEKABLE ``.zst``
    archive likewise seeks directly to ``max(0, total - limit)`` and decodes
    only the final 1-2 frames (< 2 ms) without touching ``cache/decompressed/``.
    Legacy single-frame ``.zst`` and ``.gz`` archives fall back seamlessly to
    linear streaming.
    """
    budget = max(0, int(limit))
    if budget == 0:
        return b"", False
    path, codec = transcript_source(Path(directory))
    if codec is None:
        try:
            size = path.stat().st_size
            with path.open("rb") as handle:
                if size > budget:
                    handle.seek(size - budget)
                return handle.read(budget), size > budget
        except OSError:
            # An unopenable plain journal reads as empty, which is what an
            # unreadable `read` always answered. Archive failures are
            # ArchiveError and deliberately propagate: they are never "empty".
            return b"", False
    if codec == "zstd":
        opened_seekable = SeekableTranscriptFile.try_open(path)
        if opened_seekable is not None:
            seekable, _st = opened_seekable
            with seekable:
                total = seekable.logical_size
                truncated = total > budget
                if truncated:
                    seekable.seek(total - budget)
                return seekable.read(budget), truncated
    reader = _open_archive_reader(path, codec)
    tail = bytearray()
    total = 0
    try:
        with reader:
            while True:
                try:
                    chunk = reader.read(CHUNK)
                except ArchiveError:
                    raise
                except Exception as exc:  # noqa: BLE001 - decoder-specific types
                    raise ArchiveCorrupt(f"{Path(directory).name}: {exc}") from exc
                if not chunk:
                    break
                total += len(chunk)
                tail.extend(chunk)
                if len(tail) > budget:
                    del tail[: len(tail) - budget]
    except (FileNotFoundError, IsADirectoryError):
        return b"", False
    except OSError as exc:
        raise ArchiveCorrupt(f"{Path(directory).name}: {exc}") from exc
    return bytes(tail), total > budget


def read_tail(directory: Path, limit: int) -> bytes:
    """The last ``limit`` bytes of the transcript.

    Thin wrapper over :func:`read_tail_window`, which is where the seek and the
    streaming live; callers that parse the window should ask that function so
    they can tell a truncated window from a whole one.
    """
    return read_tail_window(directory, limit)[0]


def read_listing_preview(directory: Path) -> dict[str, Any] | None:
    """The archived session's listing sidecar, or ``None`` when there is none.

    THE cheap answer for a compressed session's list row: one stat and a
    sub-kilobyte read, instead of decompressing the archive to reach its tail.
    ``None`` means "ask the transcript": the session is plain (the sidecar
    never exists beside a plain file), the archive predates the sidecar, its
    write failed, or the document is foreign or unreadable. Every caller falls
    back to :func:`read_tail_window`, so a missing sidecar costs speed, never a
    preview.
    """
    directory = Path(directory)
    try:
        if plain_path(directory).exists() or archive_path(directory) is None:
            return None
        info = (directory / PREVIEW_SIDECAR_NAME).stat()
        if info.st_size > PREVIEW_SIDECAR_MAX_BYTES:
            return None
        payload = json.loads((directory / PREVIEW_SIDECAR_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("schema") != PREVIEW_SIDECAR_SCHEMA:
        return None
    return payload


def write_listing_preview(directory: Path, window: bytes, *, truncated: bool) -> bool:
    """Record ``preview.json`` for a tail window a caller has ALREADY read.

    THE ONCE-PER-PROCESS HALF OF THE CONTRACT. ``preview.json`` exists so a listing
    row is one small read instead of a decompression, and the compression pass is
    the writer that keeps that true for archives IT made. An archive that predates
    the sidecar (or that was copied in by hand) had no such writer: every listing
    row, in every process, streamed the whole archive again — measured at 19.5 ms
    a row on a 4.8 MB archive against 0.1 ms with the sidecar (review round 3,
    m-2). ``resume._tail_entries`` has just paid for that window, so this is the
    place the cost can be retired for the next process too.

    REFUSES THE PLAIN STATE ON PURPOSE: a sidecar beside ``transcript.jsonl``
    describes an archive that is no longer there, and ``read_listing_preview``
    would refuse it anyway — the same answer the restore already gives, made
    before a byte is written. Advisory like every sidecar writer here: a failure
    costs a slow row, never the preview.
    """
    directory = Path(directory)
    try:
        if plain_path(directory).exists() or archive_path(directory) is None:
            return False
    except OSError:
        return False
    try:
        from local_operator.resume import listing_preview_from_tail
    except Exception:  # noqa: BLE001 - a missing helper costs a slow row, not a preview
        logger.warning("transcript compression: preview rules unavailable", exc_info=True)
        return False
    _write_preview_sidecar(directory, listing_preview_from_tail(window, truncated=truncated))
    return True


def iter_lines(directory: Path) -> Iterator[str]:
    """Yield the transcript's lines as text, decompressing on the fly.

    Decoded with ``errors="replace"``: a transcript is JSON lines and a single
    byte of damage must not stop a caller that is scanning for titles or
    bookkeeping entries. Consumers that need strictness call :func:`read_head`
    and decide for themselves.

    LINE TERMINATORS ARE DROPPED, and ``\r\n`` folds to the same line as
    ``\n``: every consumer parses one JSON document per line, and the
    terminator is the framing rather than the data. A caller rebuilding the
    file must put them back.

    Raises ``FileNotFoundError`` when the session has no transcript at all, and
    :class:`ArchiveError` for an archive this build cannot decode.
    """
    reader, codec = _open_reader(Path(directory))
    with reader:
        while True:
            try:
                line = reader.readline()
            except Exception as exc:  # noqa: BLE001 - decoder-specific types
                if codec is None:
                    return
                raise ArchiveCorrupt(f"{Path(directory).name}: {exc}") from exc
            if not line:
                return
            yield line.decode("utf-8", "replace").rstrip("\r\n")


# ---------------------------------------------------------------------------
# The decompressed cache
# ---------------------------------------------------------------------------


def _config_dir_for(directory: Path) -> Path:
    """The config dir that owns ``directory``, or a temp root when there is none.

    A store session always sits at ``<config>/sessions/<id>``. A test's
    ``tmp_path`` store, a fork's staging directory or a directory someone copied
    out of a store does not, and those still deserve a cache — so they get a
    stable temp root instead of writing into a tree that is not ours.
    """
    parent = Path(directory).parent
    from local_operator.session.retention import SESSIONS_DIRNAME

    if parent.name == SESSIONS_DIRNAME:
        return parent.parent
    return Path(tempfile.gettempdir()) / "local-operator-decompressed"


def _cache_root(directory: Path) -> Path:
    return _config_dir_for(directory) / "cache" / "decompressed"


def _cache_entry_dir(directory: Path) -> Path:
    return _cache_root(directory) / Path(directory).name


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None


JournalFileStamp = tuple[int, int, int, int]
ArchiveGeneration = tuple[str, JournalFileStamp]


def journal_file_stamp(info: os.stat_result) -> JournalFileStamp:
    # No ctime: publishing a decoded temp by rename can itself change it.
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


@dataclass(frozen=True, slots=True)
class ArchiveReadProof:
    """Selected archive and the exact decoded file it produced."""

    generation: ArchiveGeneration
    decoded: JournalFileStamp

    def for_descriptor(self, info: os.stat_result) -> ArchiveGeneration | None:
        return self.generation if self.decoded == journal_file_stamp(info) else None


def _cached_plain(
    directory: Path,
    archive: Path,
    codec: str,
    *,
    verify_source: bool = False,
    proof: list[ArchiveReadProof] | None = None,
    expected_archive_source: list[int] | None = None,
) -> Path | None:
    """The validated cache copy of ``archive``, or ``None`` on a miss."""
    entry = _cache_entry_dir(directory)
    plain = entry / PLAIN_FILENAME
    meta = _read_json(entry / ".meta.json")
    if isinstance(meta, dict):
        try:
            archive_stat = archive.stat()
            if (
                expected_archive_source is not None
                and _cache_source_stamp(archive_stat) != expected_archive_source
            ):
                return None
            cached_stat = plain.stat()
            archive_stamp = journal_file_stamp(archive_stat)
            cached_stamp = journal_file_stamp(cached_stat)
            # Names and mtimes alone cannot tell apart two archive generations,
            # nor a cache file and sidecar published by different materializations.
            # Old sidecars safely miss once; do not give their bytes today's stamp.
            if (
                meta.get("archive") == archive.name
                and meta.get("codec") == codec
                and meta.get("archive_stamp") == list(archive_stamp)
                and meta.get("decoded_stamp") == list(cached_stamp)
            ):
                # Desktop can use the generation pair; mobile journal proof
                # also requires a witness from the very FD used for decoding.
                if verify_source and not (
                    meta.get("source_proof") == _CACHE_SOURCE_PROOF
                    and meta.get("archive_source") == _cache_source_stamp(archive_stat)
                    and meta.get("plain_source") == _cache_source_stamp(cached_stat)
                ):
                    return None
                if proof is not None:
                    proof.append(ArchiveReadProof((archive.name, archive_stamp), cached_stamp))
                # A contending reader only validates the new publication. It
                # must not write the winner's snapshot back over a newer receipt.
                if expected_archive_source is None:
                    _touch_cache_meta(entry / ".meta.json", meta)
                return plain
        except OSError:
            pass
    # Mismatch can mean another reader has just published its verified file
    # and has yet to publish its metadata. A reader can't delete either shared
    # name: that would remove the new writer's file before it returns the path.
    # A miss safely reconstructs and replaces the pair; normal eviction owns
    # cleanup of leftovers.
    return None


def _touch_cache_meta(meta_path: Path, meta: dict[str, Any]) -> None:
    """Update ``last_used`` for LRU order, at most every few minutes."""
    last = meta.get("last_used")
    if isinstance(last, (int, float)) and time.time() - last < CACHE_TOUCH_INTERVAL_S:
        return
    meta = dict(meta)
    meta["last_used"] = time.time()
    _write_json_atomic(meta_path, meta)


def _free_bytes(path: Path) -> int:
    try:
        info = os.statvfs(os.fspath(path))
    except (AttributeError, OSError):
        return CACHE_FREE_RESERVE_BYTES  # cannot tell: do not claim there is room
    return info.f_bavail * info.f_frsize


def _drop_cache(directory: Path) -> None:
    """Forget the cache copy for ``directory`` (files only; see :func:`_evict_cache`)."""
    entry = _cache_entry_dir(directory)
    _unlink_file(entry / PLAIN_FILENAME)
    _unlink_file(entry / ".meta.json")


def _evict_cache(root: Path) -> None:
    """Trim the cache to :data:`CACHE_MAX_ENTRIES` / :data:`CACHE_MAX_BYTES`.

    Only the FILES are removed. Empty entry directories stay behind deliberately:
    ``tests/unit/session/test_no_session_deletion.py`` permits a directory
    remover in exactly one function in this package (the cleanup remover), so a
    cache trimming that ``rmdir``-ed would either fail that gate or need an
    exemption far weaker than leaving a few empty directories in a cache.
    """
    try:
        children = [child for child in root.iterdir() if child.is_dir()]
    except OSError:
        return
    entries: list[tuple[float, int, Path]] = []
    for child in children:
        try:
            size = (child / PLAIN_FILENAME).stat().st_size
        except OSError:
            continue  # evicted or partially written: not a cache entry
        meta = _read_json(child / ".meta.json")
        last_used = meta.get("last_used") if isinstance(meta, dict) else None
        entries.append((float(last_used or 0.0), size, child))
    total = sum(size for _last, size, _child in entries)
    entries.sort(key=lambda row: (row[0], row[2].name))
    remaining = len(entries)
    for _last, size, child in entries:
        if remaining <= CACHE_MAX_ENTRIES and total <= CACHE_MAX_BYTES:
            break
        _unlink_file(child / PLAIN_FILENAME)
        _unlink_file(child / ".meta.json")
        total -= size
        remaining -= 1


def _cache_source_stamp(st: os.stat_result) -> list[int]:
    return [*journal_file_stamp(st), st.st_ctime_ns]


def verify_archive_cache_source(
    directory: Path, archive: Path, archive_stamp: tuple[int, ...], plain: os.stat_result
) -> bool:
    """Recheck that the cache generation actually opened belongs to this archive.

    The cache path can be republished between resolving it and opening it.
    Comparing both stamps to one publication closes that gap without decoding
    again, touching the session, or deleting a concurrent reader's copy.
    """
    meta = _read_json(_cache_entry_dir(directory) / ".meta.json")
    return bool(
        isinstance(meta, dict)
        and meta.get("source_proof") == _CACHE_SOURCE_PROOF
        and meta.get("archive") == archive.name
        and meta.get("archive_source") == list(archive_stamp)
        and meta.get("plain_source") == _cache_source_stamp(plain)
    )


def _materialise(
    directory: Path,
    archive: Path,
    codec: str,
    *,
    verify_source: bool = False,
    proof: list[ArchiveReadProof] | None = None,
) -> Path:
    """Decompress one physical archive generation and publish its cache copy.

    A source mismatch is an unreadable archive, not a host cache failure.
    Only the legacy writer-compatible resolver may fall back to a restore.
    """
    entry = _cache_entry_dir(directory)
    plain = entry / PLAIN_FILENAME
    try:
        entry.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.info("transcript compression: cache unavailable for %s: %s", directory.name, exc)
        raise ArchiveCacheUnavailable(
            f"{archive.name}: the transcript cache could not be created ({exc.strerror or exc})"
        ) from exc
    try:
        archive_stat = archive.stat()
    except OSError as exc:
        raise ArchiveCorrupt(f"{archive.name}: the archive could not be read ({exc})") from exc
    needed = archive_stat.st_size * CACHE_EXPANSION_ESTIMATE
    free = _free_bytes(entry)
    if free < needed + CACHE_FREE_RESERVE_BYTES:
        logger.info(
            "transcript compression: low disk space, restoring %s in place instead of caching",
            directory.name,
        )
        raise ArchiveCacheUnavailable(
            f"{archive.name}: not enough space to make a temporary plain copy "
            f"({free} bytes free, about {needed} needed)"
        )
    archive_source = _cache_source_stamp(archive_stat)
    try:
        source = archive.open("rb")
    except OSError as exc:
        raise ArchiveCorrupt(f"{archive.name}: the archive could not be read ({exc})") from exc

    def check_source() -> None:
        try:
            descriptor = os.fstat(source.fileno())
            named = _cache_source_stamp(archive.stat())
        except OSError as exc:
            raise ArchiveCorrupt(f"{archive.name}: archive changed while materialising") from exc
        if (
            not _stat.S_ISREG(descriptor.st_mode)
            or _cache_source_stamp(descriptor) != archive_source
            or named != archive_source
        ):
            raise ArchiveCorrupt(f"{archive.name}: archive changed while materialising")

    tmp = entry / f".{PLAIN_FILENAME}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    reserved = False
    try:
        with source:
            check_source()
            fd = _reserve_fd(tmp)
            reserved = True
            with os.fdopen(fd, "wb") as materialised:
                digest, size = _decode_to_file(archive, codec, materialised, source=source)
                check_source()
                materialised.flush()
                _fsync_fd(fd)
                times = (archive_stat.st_mtime_ns, archive_stat.st_mtime_ns)
                if os.utime in os.supports_fd:
                    os.utime(fd, ns=times)
                else:  # Windows accepts only a pathname.
                    os.utime(tmp, ns=times)
                written = _cache_source_stamp(os.fstat(fd))
                if written[2] != size or _cache_source_stamp(tmp.stat()) != written:
                    raise ArchiveCacheUnavailable(f"{archive.name}: cache copy changed")
                check_source()
                _publish(tmp, plain)
                reserved = False
                # Rename may change ctime; the held output FD, not a new open,
                # supplies the published stamp. A competing publisher cannot
                # lend us its file or inherit our proof.
                published = os.fstat(fd)
                plain_source = _cache_source_stamp(published)
                if plain_source[:4] != written[:4]:
                    raise ArchiveCacheUnavailable(f"{archive.name}: cache copy changed")

                def check_publication() -> None:
                    check_source()
                    try:
                        current = _cache_source_stamp(plain.stat())
                    except FileNotFoundError:
                        current = None  # normal cache eviction can also displace the file
                    if plain_source != current:
                        raise _ArchiveCachePublicationChanged(
                            f"{archive.name}: cache publication changed"
                        )

                recorded = _write_json_atomic(
                    entry / ".meta.json",
                    {
                        "archive": archive.name,
                        "codec": codec,
                        "archive_size": archive_stat.st_size,
                        "archive_mtime_ns": archive_stat.st_mtime_ns,
                        "archive_stamp": journal_file_stamp(archive_stat),
                        "decoded_stamp": journal_file_stamp(published),
                        "source_proof": _CACHE_SOURCE_PROOF,
                        "archive_source": archive_source,
                        "plain_source": plain_source,
                        "plain_size": size,
                        "sha256": digest,
                        "last_used": time.time(),
                    },
                    before_publish=check_publication,
                )
                check_publication()
                if verify_source:
                    if not recorded:
                        raise ArchiveCacheUnavailable(f"{archive.name}: cache proof unavailable")
                    if not verify_archive_cache_source(
                        directory, archive, tuple(archive_source), published
                    ):
                        raise _ArchiveCachePublicationChanged(
                            f"{archive.name}: cache publication changed"
                        )
                if proof is not None:
                    proof.append(
                        ArchiveReadProof(
                            (archive.name, journal_file_stamp(archive_stat)),
                            journal_file_stamp(published),
                        )
                    )
    except _ArchiveCachePublicationChanged:
        # Recheck once without publishing or decoding again. Only the other
        # decoder's receipt can vouch for its file, and only for the exact
        # archive generation we decoded. An incomplete pair stays a cache error.
        winner = _cached_plain(
            directory,
            archive,
            codec,
            verify_source=True,
            proof=proof,
            expected_archive_source=archive_source,
        )
        if winner is None:
            raise
        return winner
    except (OSError, ArchiveError) as exc:
        logger.warning("transcript compression: cannot cache %s: %s", directory.name, exc)
        if reserved:
            _unlink_file(tmp)
        if isinstance(exc, ArchiveError):
            raise
        # A failed publication doesn't own any existing shared cache names.
        raise ArchiveCacheUnavailable(
            f"{archive.name}: the temporary plain copy could not be written ({exc})"
        ) from exc
    _evict_cache(_cache_root(directory))
    return plain


def transcript_for_read(
    directory: Path,
    *,
    read_only: bool = False,
    verify_source: bool = False,
    archive_proof: list[ArchiveReadProof] | None = None,
) -> Path | None:
    """A real file path holding this session's transcript, or ``None``.

    THE resolver for callers that need a seekable file — page readers, forks,
    anything that reopens by offset. Plain file when it exists; otherwise the
    archive is materialised into the bounded cache and that path is returned.
    ``None`` only when the session has neither form.

    ``read_only`` REFUSES THE IN-PLACE RESTORE. The last-resort fallback below
    (``restore_for_write``) publishes the plain file back into the session
    directory for good, and it does so WITHOUT the writer lock — which is right
    for a caller that screens "this conversation is about to be written", and
    wrong for a pure reader: a phone opening one image would re-inflate the
    transcript the pass just compressed, on exactly the low-disk device the
    cache exists for. A read-only caller gets the cache copy or the typed
    error. An unsettled concurrent publication never triggers a restore, even
    for legacy callers.

    ``verify_source`` also forbids a restore and requires an exact held-FD
    decode witness to reuse cached bytes. Older metadata is not a witness;
    only decoding the archive again can build one.

    Raises :class:`ArchiveError` when an archive exists but cannot be decoded
    (including the cross-version zstd case), and its :class:`ArchiveCacheUnavailable`
    subclass when the archive IS readable but this host could not make the temporary
    copy — a cache volume with no room, an unwritable cache directory. The two are
    separate types because the remedies differ: free space versus repair the file. A
    caller that only needs "does this session have a body" wants :func:`has_transcript`,
    which never raises. If requested, ``archive_proof`` receives the selected
    archive generation and its decoded file's identity; the caller still has
    to compare the latter with what it actually opens.
    """
    directory = Path(directory)
    plain = plain_path(directory)
    try:
        if plain.exists():
            return plain
    except OSError:
        pass
    archive = archive_path(directory)
    if archive is None:
        return None
    codec = _codec_for(archive)
    if codec is None:
        raise ArchiveCorrupt(f"{archive.name}: not a known archive form")
    # Legacy callers retain their decoder availability probe. The verified
    # cold path opens the archive once, in _materialise, for the actual decode.
    if not verify_source or (codec == "zstd" and _zstd_decoder is None):
        _open_archive_reader(archive, codec).close()
    cached = _cached_plain(
        directory, archive, codec, verify_source=verify_source, proof=archive_proof
    )
    if cached is not None:
        return cached
    try:
        return _materialise(
            directory, archive, codec, verify_source=verify_source, proof=archive_proof
        )
    except _ArchiveCachePublicationChanged:
        # Competing publication or eviction isn't archive damage or lack of disk
        # space. Never turn an unsettled cache into an in-place restore.
        raise
    except (ArchiveCorrupt, ArchiveCacheUnavailable) as failure:
        # TWO REASONS, TWO REPORTS, and the read-only caller gets the real one. The
        # cache copy failed either because the archive did not decode or because
        # this host could not write the copy; naming the second as the first (or
        # the first as "not enough space", which is what this did) is what review
        # round 3's m-1 measured on a truncated archive.
        if read_only or verify_source:
            raise
        if restore_for_write(directory):
            return plain
        if isinstance(failure, ArchiveCacheUnavailable):
            raise ArchiveCacheUnavailable(
                f"{failure}; restoring in place failed too, so no plain copy could be made"
            ) from failure
        raise ArchiveCorrupt(
            f"{archive.name}: could not be decoded into a readable copy"
        ) from failure


# ---------------------------------------------------------------------------
# Compression primitives
# ---------------------------------------------------------------------------


def _reserve_fd(path: Path) -> int:
    """Create ``path`` exclusively, or raise. Never adopt a pre-existing file."""
    return os.open(os.fspath(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)


def _reserve(path: Path) -> None:
    os.close(_reserve_fd(path))


def _unlink_file(path: Path) -> bool:
    """Remove ``path`` if it is a REGULAR FILE; ``False`` for anything else.

    THE only unlink in this module, so there is exactly one place to audit. Its
    callers pass only names this module constructs itself: a ``.tmp`` it just
    reserved, the archive it just published, the source it has just verified a
    published replacement for, or a cache copy/record. The regular-file check is
    the belt: a directory, symlink or device is refused even if a future caller
    gets its path wrong.

    Deliberately not an error when the file is already gone — every caller is
    cleaning up something that may have been concurrently removed, and a failed
    cleanup must never raise into a maintenance pass.
    """
    try:
        info = os.lstat(os.fspath(path))
    except OSError:
        return False
    if not _stat.S_ISREG(info.st_mode):
        logger.error("transcript compression: refusing to unlink non-regular file %s", path)
        return False
    try:
        os.unlink(os.fspath(path))
    except OSError:
        return False
    return True


def _publish(tmp: Path, destination: Path) -> None:
    """Atomically displace a fully-written file to ``destination``.

    THE only path displacer in this module. Destinations are always regular
    files this module named itself — a session's transcript archive, the
    QUARANTINE the plain journal is parked under while compression decides
    whether it may be retired, the plain name when that journal is put back, a
    cache ``.meta.json``, a cache transcript, or
    ``sessions/last-compression.json``. Never a session directory: compression
    replaces files, and a session directory is not this module's to rename or
    remove.
    """
    os.replace(os.fspath(tmp), os.fspath(destination))


def _fsync_file(path: Path) -> None:
    """Best-effort durability for a file this module just wrote."""
    try:
        # Windows syncs only a writable handle, and the failure is swallowed below.
        fd = os.open(os.fspath(path), os.O_RDWR if os.name == "nt" else os.O_RDONLY)
    except OSError:
        return
    try:
        _fsync_fd(fd)
    finally:
        os.close(fd)


def _fsync_fd(fd: int) -> None:
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover - some filesystems refuse
        pass


def _fsync_dir(path: Path) -> None:
    """Best-effort durability for a directory entry (the rename's durability)."""
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY)
    except OSError:  # pragma: no cover - Windows refuses to open a directory
        return
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover - some filesystems refuse
        pass
    finally:
        os.close(fd)


def _write_json_atomic(
    path: Path, payload: Any, *, before_publish: Callable[[], None] | None = None
) -> bool:
    """tmp + publish, so no reader ever sees a half-written record."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        _reserve(tmp)
        tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        _fsync_file(tmp)
        if before_publish is not None:
            before_publish()
        _publish(tmp, path)
    except (OSError, ArchiveError) as exc:
        _unlink_file(tmp)
        if isinstance(exc, ArchiveError):
            raise
        logger.warning("transcript compression: cannot write %s: %s", path.name, exc)
        return False
    return True


@contextmanager
def _archive_writer(path: Path, codec: str) -> Iterator[Any]:
    """Streaming compressed writer for ``codec``."""
    if codec == "zstd":
        if _zstd is None:  # pragma: no cover - available_codec prevents this
            raise ArchiveUnavailable("zstd is not available in this Python build")
        # A FRAME CHECKSUM, not just the level: gzip has always carried a CRC32
        # over the payload, so a flipped byte in a ``.gz`` archive fails at decode
        # time. A zstd frame without ``checksum_flag`` is happy to hand back
        # corrupted bytes, which would make the gzip half of this codec pair the
        # only half that detects damage. ``level`` and ``options`` are mutually
        # exclusive on ``ZstdFile``, so the level rides inside the options dict.
        options = {
            _zstd.CompressionParameter.compression_level: ZSTD_LEVEL,
            _zstd.CompressionParameter.checksum_flag: 1,
        }
        with _zstd.ZstdFile(os.fspath(path), "wb", options=options) as handle:
            yield handle
        return
    with gzip.GzipFile(os.fspath(path), "wb", compresslevel=GZIP_LEVEL) as handle:
        yield handle


def _write_seekable_zstd(
    chunks: Iterator[bytes],
    tmp: Path,
    *,
    zstd_mod: Any | None = None,
    target_frame_bytes: int = SEEKABLE_FRAME_TARGET_BYTES,
) -> tuple[str, int, bool]:
    """Write line-aligned multi-frame Seekable Zstd (L6, checksum_flag=1).

    Returns ``(logical_sha256, logical_size, wrote_seek_table)``.
    Every frame flushes on the first ``\\n`` once buffered >= ``target_frame_bytes``
    (single lines > ``target_frame_bytes`` get their own frame), followed by a
    standard ``0x184D2A5E`` skippable seek table frame with footer magic
    ``0x8F92EAB1``. If a single gigantic line ever exceeds ``0xFFFFFFFF`` bytes,
    falls back cleanly to a non-seekable valid zstd stream without failing.
    """
    codec_mod: Any = _zstd if zstd_mod is None else zstd_mod
    if codec_mod is None:  # pragma: no cover - available_codec prevents this
        raise ArchiveUnavailable("zstd is not available in this Python build")
    options: dict[int, int] = {
        int(codec_mod.CompressionParameter.compression_level): ZSTD_LEVEL,
        int(codec_mod.CompressionParameter.checksum_flag): 1,
    }
    compressor: Any = codec_mod.ZstdCompressor(options=options)
    flush_frame: Any = codec_mod.ZstdCompressor.FLUSH_FRAME
    flush_continue: Any = getattr(codec_mod.ZstdCompressor, "CONTINUE", 0)
    digest = hashlib.sha256()
    total = 0
    frames: list[tuple[int, int]] = []
    fallback_non_seekable = False
    streaming_giant = False
    buf = bytearray()

    def _emit_frame(sink: BinaryIO, data: bytes | bytearray) -> None:
        nonlocal fallback_non_seekable
        decomp_size = len(data)
        compressed = compressor.compress(data, flush_frame)
        sink.write(compressed)
        comp_size = len(compressed)
        if comp_size > _SEEKABLE_MAX_U32 or decomp_size > _SEEKABLE_MAX_U32:
            fallback_non_seekable = True
        elif not fallback_non_seekable:
            frames.append((comp_size, decomp_size))

    with tmp.open("wb") as sink:
        for chunk in chunks:
            if not chunk:
                continue
            digest.update(chunk)
            total += len(chunk)
            pos = 0
            chunk_len = len(chunk)
            while pos < chunk_len:
                if streaming_giant:
                    nl = chunk.find(b"\n", pos)
                    if nl != -1:
                        piece = chunk[pos : nl + 1]
                        sink.write(compressor.compress(piece, flush_frame))
                        pos = nl + 1
                        streaming_giant = False
                    else:
                        sink.write(compressor.compress(chunk[pos:], flush_continue))
                        pos = chunk_len
                    continue
                if len(buf) < target_frame_bytes:
                    need = target_frame_bytes - len(buf)
                    take = min(need, chunk_len - pos)
                    buf.extend(chunk[pos : pos + take])
                    pos += take
                    if len(buf) < target_frame_bytes:
                        break
                # Buffered >= target_frame_bytes: flush on newline boundary.
                if buf and buf[-1] == 0x0A:
                    _emit_frame(sink, buf)
                    buf.clear()
                    continue
                nl = chunk.find(b"\n", pos)
                if nl != -1:
                    buf.extend(chunk[pos : nl + 1])
                    pos = nl + 1
                    _emit_frame(sink, buf)
                    buf.clear()
                else:
                    buf.extend(chunk[pos:])
                    pos = chunk_len
                    if len(buf) > _SEEKABLE_MAX_U32:  # pragma: no cover - >4 GiB single line
                        fallback_non_seekable = True
                        streaming_giant = True
                        sink.write(compressor.compress(buf, flush_continue))
                        buf.clear()
        if streaming_giant:  # pragma: no cover - >4 GiB unterminated line
            sink.write(compressor.compress(b"", flush_frame))
        elif buf:
            _emit_frame(sink, buf)
            buf.clear()
        elif total == 0:
            # Empty input still produces a valid zstd frame + 1-entry seek table.
            _emit_frame(sink, b"")

        wrote_seek_table = False
        if not fallback_non_seekable and len(frames) <= _SEEKABLE_MAX_U32:
            payload_size = len(frames) * 8 + _SEEKABLE_FOOTER_SIZE
            if payload_size <= _SEEKABLE_MAX_U32:
                entries = b"".join(struct.pack("<II", cs, ds) for cs, ds in frames)
                footer = struct.pack(
                    "<IBI", len(frames), _SEEKABLE_DESCRIPTOR, _SEEKABLE_FOOTER_MAGIC
                )
                sink.write(struct.pack("<II", _SEEKABLE_SKIPPABLE_MAGIC, payload_size))
                sink.write(entries)
                sink.write(footer)
                wrote_seek_table = True

    return digest.hexdigest(), total, wrote_seek_table


def _verify_seekable_archive(archive: Path, expected_size: int) -> None:
    """Verify seek-table structure, total logical size, and last-frame random read."""
    opened = SeekableTranscriptFile.try_open(archive)
    if opened is None:
        raise ArchiveCorrupt(f"{archive.name}: seek table missing or invalid after write")
    seekable, _st = opened
    with seekable:
        if seekable.logical_size != expected_size:
            raise ArchiveCorrupt(
                f"{archive.name}: seek table size {seekable.logical_size} "
                f"!= expected {expected_size}"
            )
        if expected_size == 0:
            if seekable.read() != b"":
                raise ArchiveCorrupt(f"{archive.name}: non-empty read on 0-byte archive")
        else:
            probe = min(4096, expected_size)
            seekable.seek(expected_size - probe)
            tail = seekable.read(probe)
            if len(tail) != probe:
                raise ArchiveCorrupt(
                    f"{archive.name}: random tail read returned {len(tail)} of {probe} bytes"
                )


def _write_compressed(
    source: Path,
    tmp: Path,
    codec: str,
    *,
    line_stream: Iterator[bytes] | None = None,
) -> tuple[str, int, bool]:
    """Stream ``source`` (or ``line_stream``) into ``tmp`` compressed.

    Returns ``(logical_sha256, logical_bytes, wrote_seek_table)``.
    """

    def _raw_chunks() -> Iterator[bytes]:
        with source.open("rb") as reader:
            while True:
                chunk = reader.read(CHUNK)
                if not chunk:
                    break
                yield chunk

    chunks = _raw_chunks() if line_stream is None else line_stream
    if codec == "zstd":
        return _write_seekable_zstd(chunks, tmp)
    digest = hashlib.sha256()
    total = 0
    with gzip.GzipFile(os.fspath(tmp), "wb", compresslevel=GZIP_LEVEL) as writer:
        for chunk in chunks:
            if not chunk:
                continue
            digest.update(chunk)
            writer.write(chunk)
            total += len(chunk)
    return digest.hexdigest(), total, False


def _decoded_digest(archive: Path, codec: str) -> tuple[str, int]:
    """Decode ``archive`` fully; return (sha256 of the decoded bytes, byte count).

    THE verification step. It reads the compressed file back through the real
    decoder, so it fails on a truncated stream, a bad gzip CRC, a zstd frame
    error and a mismatch between what was written and what can be read — not
    merely on a difference between two in-memory buffers.
    """
    digest = hashlib.sha256()
    total = 0
    reader = _open_archive_reader(archive, codec)
    try:
        with reader:
            while True:
                try:
                    chunk = reader.read(CHUNK)
                except Exception as exc:  # noqa: BLE001 - decoder-specific types
                    raise ArchiveCorrupt(f"{archive.name}: {exc}") from exc
                if not chunk:
                    break
                digest.update(chunk)
                total += len(chunk)
    except OSError as exc:
        raise ArchiveCorrupt(f"{archive.name}: {exc}") from exc
    return digest.hexdigest(), total


def _decode_to_file(
    archive: Path,
    codec: str,
    destination: Path | BinaryIO,
    *,
    source: BinaryIO | None = None,
) -> tuple[str, int]:
    """Decode ``archive`` into ``destination``; return (sha256, byte count).

    Used by the restore path, where there is no original left to compare
    against: the verification is that the stream decodes completely (both
    formats carry their own integrity check over the payload) and that the
    bytes written are the bytes counted.
    """
    digest = hashlib.sha256()
    total = 0
    reader = _open_archive_reader(archive, codec, source=source)
    try:
        with (
            reader,
            (
                destination.open("wb")
                if isinstance(destination, Path)
                else nullcontext(destination)
            ) as writer,
        ):
            while True:
                try:
                    chunk = reader.read(CHUNK)
                except Exception as exc:  # noqa: BLE001 - decoder-specific types
                    raise ArchiveCorrupt(f"{archive.name}: {exc}") from exc
                if not chunk:
                    break
                writer.write(chunk)
                digest.update(chunk)
                total += len(chunk)
    except OSError as exc:
        raise ArchiveCorrupt(f"{archive.name}: {exc}") from exc
    return digest.hexdigest(), total


def _stat_sig(path: Path) -> tuple[int, int, int, int] | None:
    try:
        info = os.stat(os.fspath(path))
    except OSError:
        return None
    return journal_file_stamp(info)


# ---------------------------------------------------------------------------
# The writer lock
# ---------------------------------------------------------------------------

#: ``realpath -> [fd, refcount]`` for writers held by THIS process. The refcount
#: is what lets two ``Transcript`` objects in one process share the lock: the
#: first acquires the kernel lock, the second only bumps the count, and neither
#: can release the other's hold. Without it the second object's close would
#: unlock a session the first is still writing.
_WRITERS: dict[str, list[Any]] = {}
_WRITERS_GUARD = threading.Lock()

#: Writer-lock releases a FINALISER asked for, keyed like :data:`_WRITERS`, that
#: are applied by the next holder of :data:`_WRITERS_GUARD` instead of by the
#: finaliser itself.
#:
#: WHY THIS EXISTS: a finaliser that takes the guard can deadlock its own
#: thread. The guard is a plain ``threading.Lock``, and the code under it
#: allocates (``_try_acquire_lock`` builds a ``Path``); any allocation can run
#: the cyclic GC, the GC can finalise an unreferenced ``Transcript``, and its
#: ``__del__`` then waited for the guard its own thread already held — forever.
#: Measured in CI (run 40414178365, a 240 s shard stall in
#: ``test_fork_snapshot``) and reachable by any process holding two sessions.
#:
#: Why not an ``RLock``: reentry would let the finaliser mutate a ``_WRITERS``
#: row the interrupted holder is half-way through. ``acquire_writer`` reads
#: ``held[1]`` and stores ``held[1] + 1``; a reentrant release of the SAME
#: session landing between the two pops the row and closes its fd, and the
#: acquire then bumps a detached list and reports a lock nobody holds.
#:
#: A ``deque`` because ``append``/``popleft`` are atomic and take no Python
#: lock, so enqueueing is safe from any finaliser on any thread. Refcount
#: arithmetic commutes, so applying a release late gives the same end state as
#: applying it in place. Drained by :func:`_drain_deferred_releases`.
_DEFERRED_RELEASES: deque[str] = deque()


@contextmanager
def _writers_guarded() -> Iterator[None]:
    """Hold :data:`_WRITERS_GUARD`, then apply any release deferred meanwhile.

    The drain runs AFTER the release, never under it: a finaliser that fired
    while this holder had the guard enqueued its key and failed its own
    non-blocking drain because the guard was held, so the release is this
    holder's to apply. Checking only after letting go is what closes the gap: a
    key enqueued before the finaliser's failed attempt is visible to a check
    that happens after the release that attempt lost to. Every taker of the
    guard must go through here, or a deferred release could wait for an
    unrelated later acquire.
    """
    try:
        with _WRITERS_GUARD:
            yield
    finally:
        _drain_deferred_releases()


def _drain_deferred_releases() -> None:
    """Apply every deferred release now, unless someone else holds the guard.

    NEVER BLOCKS, because a finaliser calls it: it only ever TRIES the guard.
    When the try fails the current holder drains on its way out (see
    :func:`_writers_guarded`), so giving up here cannot strand a key. The outer
    loop re-checks after releasing because a finaliser that fired DURING this
    drain lost its own try to us.
    """
    while _DEFERRED_RELEASES:
        if not _WRITERS_GUARD.acquire(blocking=False):
            return
        try:
            _apply_deferred_locked()
        finally:
            _WRITERS_GUARD.release()


def _apply_deferred_locked() -> None:
    """Apply every queued release; the caller holds :data:`_WRITERS_GUARD`."""
    while True:
        try:
            key = _DEFERRED_RELEASES.popleft()
        except IndexError:
            return
        _release_held_locked(key)


def _settle_deferred_releases() -> None:
    """Wait out any in-process guard holder, then apply its deferred releases.

    For the readers of the KERNEL lock that bypass the registry
    (:func:`compress_session`, :func:`lock_is_busy`). A finaliser that ran while
    another thread held the guard queued its release and returned; before
    deferral existed, that ``del`` blocked until the holder let go and released
    in place, so "drop the writer, then compress" on one thread always found the
    session idle. Passing through the guard here restores that: the holder's
    post-release drain (or this one) has applied the queued key by the time the
    probe opens the lock file.

    The queue is applied UNDER the guard, not left to the post-release drain:
    that drain only tries the guard, so a third thread taking it in between
    would leave the key queued while this caller goes on to probe. Anything
    queued before this call is therefore applied when it returns.

    BLOCKS on the guard, so it must never run under it or from a finaliser. That
    is cheap: no holder sleeps or does I/O-bound waiting under the guard (see
    the poll loop in :func:`acquire_writer`).
    """
    with _writers_guarded():
        _apply_deferred_locked()


def _release_held_locked(key: str) -> None:
    """Drop one hold on ``key``; the caller holds :data:`_WRITERS_GUARD`."""
    held = _WRITERS.get(key)
    if held is None:
        return
    held[1] = int(held[1]) - 1
    if held[1] > 0:
        return
    _WRITERS.pop(key, None)
    _release_lock_fd(held[0])


def _lock_path(directory: Path) -> Path:
    return Path(directory) / LOCK_NAME


def _flock(fd: int) -> bool:
    """Take an exclusive non-blocking lock on ``fd``; ``False`` when busy."""
    if _fcntl is not None:
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        except OSError:
            return False
        return True
    if _msvcrt is not None:  # pragma: no cover - exercised on Windows only
        # `getattr` rather than attributes: pyright's typeshed for `msvcrt` on a
        # POSIX analysis host does not carry the locking members, and this branch
        # never runs there anyway.
        locker = getattr(_msvcrt, "locking", None)
        if locker is None:
            return True
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            locker(fd, getattr(_msvcrt, "LK_NBLCK", 2), 1)
        except OSError:
            return False
        return True
    return True  # neither primitive: a no-op lock, documented in the docstring


def _funlock(fd: int) -> None:
    if _fcntl is not None:
        try:
            _fcntl.flock(fd, _fcntl.LOCK_UN)
        except OSError:
            pass
    elif _msvcrt is not None:  # pragma: no cover - exercised on Windows only
        unlocker = getattr(_msvcrt, "locking", None)
        if unlocker is None:
            return
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            unlocker(fd, getattr(_msvcrt, "LK_UNLCK", 0), 1)
        except OSError:
            pass


def _try_acquire_lock(directory: Path) -> int | None:
    """Open and lock the session's writer lock; ``None`` when it is busy.

    Fail CLOSED: a lock file that cannot be opened or locked counts as "someone
    else has this session", because the one thing this lock exists to prevent is
    rewriting a transcript under a live writer.
    """
    try:
        fd = os.open(os.fspath(_lock_path(directory)), os.O_CREAT | os.O_RDWR, 0o600)
    except OSError:
        return None
    if _flock(fd):
        return fd
    try:
        os.close(fd)
    except OSError:
        pass
    return None


def _release_lock_fd(fd: int) -> None:
    _funlock(fd)
    try:
        os.close(fd)
    except OSError:  # pragma: no cover
        pass


def lock_is_busy(directory: Path) -> bool:
    """Whether a live writer holds this session, WITHOUT creating the lock file.

    A dry run must be able to report "session in use" without changing anything,
    so this opens an EXISTING lock file and tries the lock. A missing lock file
    means no holder (the only way to hold the lock is to have created it), and
    an unreadable one reads as busy — fail closed, like every guard here.
    """
    _settle_deferred_releases()
    path = _lock_path(directory)
    try:
        fd = os.open(os.fspath(path), os.O_RDWR)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    try:
        if _flock(fd):
            _funlock(fd)
            return False
        return True
    finally:
        try:
            os.close(fd)
        except OSError:  # pragma: no cover
            pass


#: How often :func:`acquire_writer` re-attempts a held lock while it waits.
#: Short enough that a single-session compress (well under a second) is invisible
#: to the opener, long enough that a second real runtime costs a handful of
#: syscalls rather than a spin.
WRITER_WAIT_POLL_S = 0.025

#: How long ``Transcript.__init__`` waits for the compressor before it opens
#: WITHOUT the writer lock. Long enough that one session's compress (measured in
#: well under a second) never loses a runtime its history, short enough that a
#: genuinely contended open is not a stalled launch.
WRITER_LOCK_WAIT_S = 5.0


def acquire_writer(directory: Path, *, wait_s: float = 0.0) -> bool:
    """Take the session's writer lock for this process; ``False`` when busy.

    Held for the lifetime of a ``Transcript`` (stage B), which is exactly the
    statement "a runtime has this session open": the compressor's non-blocking
    attempt then fails and the session is skipped rather than rewritten under a
    live writer. Refcounted per path so two holders in ONE process share the
    kernel lock instead of fighting over it.

    ``wait_s`` BOUNDS THE COMPRESSOR RACE, and it exists because the loser of
    that race is the conversation. ``Transcript.__init__`` restores a compressed
    journal and then reads it; a compressor that held the lock while it did so
    would publish its archive and unlink the plain file AFTER the restore's
    no-op check and BEFORE the runtime's first append — which then recreates an
    empty plain file that the reader prefers, hiding the archive's real history.
    Waiting for the lock makes "the compressor is mid-pass" a short pause rather
    than a silent wipe. It is deliberately BOUNDED (the caller passes a few
    seconds): the other holder may be a second real runtime, and the documented
    two-writer hazard is not something a longer wait fixes.
    """
    key = os.path.realpath(os.fspath(directory))
    deadline = time.monotonic() + max(0.0, float(wait_s))
    while True:
        with _writers_guarded():
            held = _WRITERS.get(key)
            if held is not None:
                held[1] = int(held[1]) + 1
                return True
            fd = _try_acquire_lock(Path(directory))
            if fd is not None:
                _WRITERS[key] = [fd, 1]
                return True
        if time.monotonic() >= deadline:
            return False
        # OUTSIDE the guard: sleeping under it would serialize every other
        # session's acquisition in this process behind one held lock.
        time.sleep(WRITER_WAIT_POLL_S)


def writer_holders(directory: Path) -> int:
    """How many holds THIS process has on the session's writer lock (0 if none).

    WHY (PR #4513 Q1): :func:`acquire_writer` is refcounted per process, so a
    ``True`` from it means "this process may write", not "this object is the
    only writer". A second in-process ``Transcript`` on a directory — the
    parent's peek of a running in-process subagent — shares the child's hold
    while the child appends. A caller about to REPLACE the journal (the fold on
    open) needs the stronger fact: a count of exactly 1 is its own hold and
    nobody else's. The count is a snapshot; such a caller re-checks right
    before its rename.
    """
    key = os.path.realpath(os.fspath(directory))
    with _writers_guarded():
        held = _WRITERS.get(key)
        return 0 if held is None else int(held[1])


def release_writer(directory: Path) -> None:
    """Release one hold on the session's writer lock (no-op if none is held).

    Synchronous: the lock is free when this returns, which an explicit close
    relies on (a compress right after it must find the session idle). A
    FINALISER must call :func:`release_writer_from_finaliser` instead — this
    one waits for the guard, and a finaliser can be running on the thread that
    holds it.
    """
    key = os.path.realpath(os.fspath(directory))
    with _writers_guarded():
        _release_held_locked(key)


def release_writer_from_finaliser(directory: Path) -> None:
    """:func:`release_writer` for ``__del__`` and other GC-driven callers.

    Never waits for :data:`_WRITERS_GUARD`, so it cannot deadlock against a
    holder on its own thread (see :data:`_DEFERRED_RELEASES`). When the guard is
    free — the ordinary case, a collection outside any acquire — the release
    applies before this returns, exactly as :func:`release_writer` would. When
    it is held, the release applies the moment that holder lets go, so another
    process waiting on the flock sees it free promptly rather than at exit.
    """
    _DEFERRED_RELEASES.append(os.path.realpath(os.fspath(directory)))
    _drain_deferred_releases()


# ---------------------------------------------------------------------------
# The outcomes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    """One session's result. Statuses: ``compressed`` / ``skipped`` / ``failed``."""

    session: str
    status: str
    reason: str = ""
    bytes_before: int = 0
    bytes_after: int = 0
    codec: str = ""
    elapsed_s: float = 0.0

    @property
    def compressed(self) -> bool:
        return self.status == "compressed"


@dataclass
class TranscriptMaintenanceResult:
    """Summary of one in-place fold or legacy-archive upgrade maintenance pass."""

    scanned: int = 0
    updated: list[Outcome] = field(default_factory=list)
    skipped: int = 0
    errors: int = 0
    bytes_before: int = 0
    bytes_after: int = 0
    elapsed_s: float = 0.0
    dry_run: bool = False
    budget_exhausted: bool = False
    stopped: bool = False

    @property
    def count(self) -> int:
        return len(self.updated)

    @property
    def bytes_saved(self) -> int:
        return max(0, self.bytes_before - self.bytes_after)


@dataclass
class CompressionResult:
    """One pass, with enough detail for a dry run and for an audit row."""

    scanned: int = 0
    #: Directories that are candidates and NOT guarded (dry run rows).
    candidates: list[Outcome] = field(default_factory=list)
    compressed: list[Outcome] = field(default_factory=list)
    #: Unlocked bloated plain transcripts folded in place during this pass.
    folded: list[Outcome] = field(default_factory=list)
    #: Legacy single-frame ``.zst`` archives upgraded to folded seekable ``.zst``.
    upgraded: list[Outcome] = field(default_factory=list)
    #: Every per-session skip this pass decided, in scan order.
    skipped_rows: list[Outcome] = field(default_factory=list)
    skipped_by_reason: dict[str, int] = field(default_factory=dict)
    errors: int = 0
    bytes_before: int = 0
    bytes_after: int = 0
    elapsed_s: float = 0.0
    dry_run: bool = False
    #: The pass stopped because its wall-clock budget ran out (between sessions).
    budget_exhausted: bool = False
    stopped: bool = False
    #: Why the pass did not run at all ("disabled", "no store", ...).
    skipped: str | None = None


@dataclass(frozen=True)
class CompressionPolicy:
    """``session.compression.*`` — the switch and the age threshold."""

    enabled: bool = DEFAULT_ENABLED
    after_days: int = DEFAULT_AFTER_DAYS


def _coerce_bool(value: Any, default: bool) -> bool:
    """The settings registry's strict parser, so the page and the pass agree."""
    from local_operator.settings_io import strict_bool

    return strict_bool(value, default)


def _coerce_int(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return number


def policy_from_config(config_manager: Any) -> CompressionPolicy:
    """Read ``session.compression.*`` through ``ConfigManager.get_nested_value``.

    Duck-typed, like ``cleanup.policy_from_config``: a manager that cannot be
    read yields the DISABLED policy rather than the module default. Compression
    is ON by default, so guessing "enabled" from an unreadable config would let
    a stub arm a pass that rewrites transcripts.
    """
    getter: Callable[..., Any] | None = getattr(config_manager, "get_nested_value", None)
    if getter is None:
        return CompressionPolicy(enabled=False)

    def leaf(name: str, default: Any) -> Any:
        try:
            return getter(COMPRESSION_PATH + (name,), default)
        except Exception:  # noqa: BLE001 — a broken config is not a reason to run
            return default

    enabled = _coerce_bool(leaf("enabled", DEFAULT_ENABLED), DEFAULT_ENABLED)
    days = _coerce_int(leaf("after_days", DEFAULT_AFTER_DAYS), DEFAULT_AFTER_DAYS)
    if days < MIN_AFTER_DAYS or days > MAX_AFTER_DAYS:
        # A value the page would refuse cannot arm the pass at an unexpected
        # threshold; the shipped default is the one a broken file gets.
        days = DEFAULT_AFTER_DAYS
    return CompressionPolicy(enabled=enabled, after_days=days)


# ---------------------------------------------------------------------------
# The pass's helpers
# ---------------------------------------------------------------------------


def _drop_plain_caches(directory: Path, *, folded: bool = False) -> None:
    """Drop derived plain-inode caches invalidated by archiving ``directory``.

    Files only via :func:`_unlink_file` (``S_ISREG``-checked); empty directories
    stay behind intentionally to honor ``test_no_session_deletion.py``. When
    ``folded=True``, also unlinks offset-invalidated ``<32hex>.json`` proof files
    inside ``.file-provenance/`` while strictly preserving ``meta.json`` and
    ``.file-provenance.initialized.json``.
    """
    directory = Path(directory)
    sid = directory.name
    cache_root = _config_dir_for(directory) / "cache"

    # 1. Transcript prefix binary cache: cache/transcript_prefix/<sid>.prefix.v1.bin
    _unlink_file(cache_root / "transcript_prefix" / f"{sid}.prefix.v1.bin")

    # 2. Transcript index snapshots/logs: cache/transcript_index/<sid>.*
    index_dir = cache_root / "transcript_index"
    prefix = f"{sid}."
    try:
        if index_dir.is_dir():
            with os.scandir(index_dir) as scan:
                for entry in scan:
                    if entry.name.startswith(prefix) and entry.is_file(follow_symlinks=False):
                        _unlink_file(Path(entry.path))
    except OSError:
        pass

    # 3. Read-model files inside cache/transcript_index/read-models/<sid>/
    #    Keep ``.build.lock`` intact so concurrent read-model builders never hit
    #    an unlink-under-flock inode race (``index_read_model._try_build_flock``).
    from local_operator.atomic_files import is_link

    rm_dir = index_dir / "read-models" / sid
    try:
        if rm_dir.is_dir() and not is_link(rm_dir):
            with os.scandir(rm_dir) as scan:
                for entry in scan:
                    if entry.name == ".build.lock":
                        continue
                    if entry.is_file(follow_symlinks=False):
                        _unlink_file(Path(entry.path))
    except OSError:
        pass

    # 4. Cold replay metadata cache: cache/cold_replay/<sid>.json (+ absence sidecar)
    cold_dir = cache_root / "cold_replay"
    _unlink_file(cold_dir / f"{sid}.json")
    _unlink_file(cold_dir / f"{sid}.absence.json")

    # 5. Any expired post-restore cooldown stamp
    _unlink_file(directory / COOLDOWN_SIDECAR_NAME)

    # 6. Offset-invalidated provenance proof files ONLY when folding rewrote
    #    the transcript (never for held lossless sessions).
    if folded:
        prov_dir = directory / ".file-provenance"
        try:
            if prov_dir.is_dir() and not is_link(prov_dir):
                with os.scandir(prov_dir) as scan:
                    for entry in scan:
                        if _PROVENANCE_PROOF_RE.fullmatch(entry.name) and entry.is_file(
                            follow_symlinks=False
                        ):
                            _unlink_file(Path(entry.path))
        except OSError:
            pass


def _after_archive(directory: Path, archive: Path, codec: str, *, folded: bool = False) -> None:
    """Post-publish bookkeeping for a session whose transcript is now archived.

    All steps are ADVISORY. The archive is already verified and published, and
    the source is about to be removed, so a failure here costs a search entry's
    freshness or a stale cache — never data. Hence no exception escapes:
    raising would leave a session with a verified archive AND a live source, and
    the pass would count an error that did not lose anything.
    """
    try:
        from local_operator.session.search_index import record_archive

        record_archive(_config_dir_for(directory), directory.name, source=archive, codec=codec)
    except Exception as exc:  # noqa: BLE001 — a cache rewrite is advisory
        logger.warning(
            "transcript compression: search index not updated for %s: %s", directory.name, exc
        )
    anchor = Path(directory) / TAIL_ANCHOR_NAME
    try:
        if anchor.is_file():
            # The anchor names byte offsets and a size in the PLAIN file; the
            # file it describes no longer exists.
            _unlink_file(anchor)
    except OSError:  # pragma: no cover - is_file already folds OSError
        pass
    try:
        _drop_plain_caches(directory, folded=folded)
    except Exception as exc:  # noqa: BLE001 — cache cleanup is advisory
        logger.warning(
            "transcript compression: cache cleanup failed for %s: %s", directory.name, exc
        )


def _listing_payload(directory: Path) -> dict[str, Any]:
    """The listing fields the sidecar carries, from the PLAIN tail.

    Called while the session is still plain (a seek of at most
    :data:`PREVIEW_TAIL_BYTES`), so the cost is the same bounded read a listing
    pays today, once per compression instead of once per row per process.

    ``resume`` owns the preview rules — the condensed assistant line and the
    failure record — so they are imported HERE rather than reimplemented: this
    module stays stdlib-only at module scope (see the module docstring), and a
    second copy of the rules is how the sidecar and a live preview drift apart.
    """
    try:
        window, truncated = read_tail_window(directory, PREVIEW_TAIL_BYTES)
    except ArchiveError:  # pragma: no cover - the session is plain by contract here
        return {"preview": "", "failure": ""}
    try:
        from local_operator.resume import listing_preview_from_tail
    except Exception:  # noqa: BLE001 - a missing helper costs a preview, not a compression
        logger.warning("transcript compression: preview rules unavailable", exc_info=True)
        return {"preview": "", "failure": ""}
    return listing_preview_from_tail(window, truncated=truncated)


def _write_preview_sidecar(directory: Path, listing: dict[str, Any]) -> None:
    """Write ``preview.json`` atomically. Advisory: a failure costs a slow row.

    ``max_chars`` is stored beside the text because it is the CEILING the text
    was cut at: a reader asking for more has to know it cannot be served from
    here and read the tail instead (``resume._from_listing_sidecar``). A
    ``0`` — the field missing from a degraded payload — reads as "cap unknown",
    which also falls back. Neither case is current; both are cheap insurance
    against a future caller whose ``max_chars`` is larger than today's 200.
    """
    payload = {
        "schema": PREVIEW_SIDECAR_SCHEMA,
        "preview": listing.get("preview", ""),
        "failure": listing.get("failure", ""),
        "max_chars": listing.get("max_chars", 0),
        "at": time.time(),
    }
    if _write_json_atomic(directory / PREVIEW_SIDECAR_NAME, payload):
        _fsync_dir(directory)


def _ensure_title_sidecar(directory: Path) -> None:
    """Guarantee ``title.json`` exists before the plain file stops being read.

    An archived session's stored title is read from its HEAD window only (see
    ``resume.stored_session_title``); reaching for the tail would decompress the
    whole archive once per listing row. That is lossless only when the newest
    title sits in the sidecar, so compression resolves it HERE — the transcript
    is still plain, so the existing head+tail window scan is cheap — and writes
    it through the same API a rename uses (which preserves the directory's
    mtime). No title resolvable ⇒ nothing written, and the opener still names
    the row from the head window.
    """
    try:
        from local_operator.resume import TITLE_SIDECAR_NAME as title_name
        from local_operator.resume import title_seed_for_sidecar, write_session_title
    except Exception:  # noqa: BLE001 - a missing helper costs a title, not a compression
        logger.warning("transcript compression: title rules unavailable", exc_info=True)
        return
    try:
        if (directory / title_name).is_file():
            return
    except OSError:  # pragma: no cover - is_file already folds OSError
        return
    seed = title_seed_for_sidecar(directory)
    if seed is None:
        return
    text, user_set, past_names = seed
    write_session_title(directory, text, user_set=user_set, past_names=past_names)


def _recover_quarantine(directory: Path) -> bool:
    """Undo a compression interrupted between the quarantine rename and its unlink.

    Returns whether it restored anything. Readers only ever ask for the two
    known transcript names, so a leftover quarantine makes a session look
    EMPTY; putting it back is the difference between "the conversation is
    gone" and "the pass will retry tomorrow".

    Both files present is the one case this does NOT repair: a writer recreated
    the plain journal after the crash, and merging two journals is not a
    recovery. Both are left where they are and reported, which keeps every row
    on disk.
    """
    directory = Path(directory)
    quarantine = directory / QUARANTINE_NAME
    try:
        if not quarantine.is_file():
            return False
    except OSError:
        return False
    plain = plain_path(directory)
    try:
        if plain.exists():
            logger.error(
                "transcript compression: %s holds both a plain transcript and a "
                "quarantine (%s); leaving both in place",
                directory.name,
                QUARANTINE_NAME,
            )
            return False
        _publish(quarantine, plain)
    except OSError as exc:
        logger.error("transcript compression: cannot recover %s: %s", directory.name, exc)
        return False
    # The archive published just before the crash is a copy of these bytes and
    # the plain file is authoritative again: drop it (and the cache copy built
    # from it) so the next pass starts from a clean slate.
    for name in ARCHIVE_FILENAMES:
        _unlink_file(directory / name)
    _unlink_file(directory / PREVIEW_SIDECAR_NAME)
    _drop_cache(directory)
    _fsync_dir(directory)
    logger.warning(
        "transcript compression: recovered %s from an interrupted compression", directory.name
    )
    return True


def unreadable_archive_error(directory: Path) -> ArchiveError | None:
    """The typed reason this build cannot read ``directory``'s archive, or ``None``.

    :func:`restore_for_write` answers a bool, which is enough for a caller that
    has a fallback and useless for one that must not open an EMPTY conversation
    over a full one. ``Transcript.__init__`` asks this after a failed restore: an
    archive that exists and cannot be decoded is the same class of fact as a
    byte-corrupt plain journal, which already raises, so it names the archive
    and the codec instead of loading zero rows (review m4).
    """
    directory = Path(directory)
    archive = archive_path(directory)
    if archive is None:
        return None
    codec = _codec_for(archive)
    if codec is None:  # pragma: no cover - archive_path only names known suffixes
        return ArchiveCorrupt(f"{archive}: not a known transcript archive form")
    try:
        _open_archive_reader(archive, codec).close()
    except ArchiveError as exc:
        # Re-typed with the same class so a caller can branch on decoder-missing
        # vs corrupt, and prefixed with the file and codec so the message names
        # both facts a reader needs.
        return type(exc)(f"{archive}: {codec}: {exc}")
    return ArchiveCorrupt(
        f"{archive}: {codec}: the archive could not be decoded into a readable copy"
    )


def compress_session(
    directory: Path, *, codec: str | None = None, now: float | None = None
) -> Outcome:
    """Compress ONE session's transcript, following the documented protocol.

    The mechanical half of the pass: it does not decide whether the session is
    ELIGIBLE (age, guards, policy) — :func:`run_compression` does. It does take
    the writer lock itself, so a direct caller cannot compress a session a live
    runtime has open.

    Returns an :class:`Outcome`; it does not raise for an ordinary failure, so a
    pass can keep going and count it.
    """
    directory = Path(directory)
    started = time.monotonic()
    chosen = codec or available_codec()
    # Not ``_try_acquire_lock`` alone: it reads the kernel lock directly, so a
    # writer this process already dropped would still read as "in use" while
    # its finaliser's release waits in the deferred queue.
    _settle_deferred_releases()
    lock = _try_acquire_lock(directory)
    if lock is None:
        return Outcome(directory.name, "skipped", "session in use", codec=chosen)
    try:
        return _compress_session_locked(directory, chosen, started)
    finally:
        _release_lock_fd(lock)


def _is_session_held(directory: Path) -> bool:
    """Whether ``directory`` carries an operator hold (fail-closed -> True).

    Held sessions skip pre-compression structural folding and compress 100%
    losslessly so restore recovers byte-for-byte identical history.
    """
    directory = Path(directory)
    try:
        from local_operator.session import cleanup
        from local_operator.session.retention import SESSIONS_DIRNAME

        if directory.parent.name != SESSIONS_DIRNAME:
            return False
        return cleanup.hold_for(directory.parent, directory.name) is not None
    except Exception:  # noqa: BLE001 - fail closed: unreadable holds compress losslessly
        return True


def _compress_session_locked(directory: Path, codec: str, started: float) -> Outcome:
    def done(status: str, reason: str, *, before: int = 0, after: int = 0) -> Outcome:
        return Outcome(
            directory.name,
            status,
            reason,
            bytes_before=before,
            bytes_after=after,
            codec=codec,
            elapsed_s=time.monotonic() - started,
        )

    source = plain_path(directory)
    # A crash between the quarantine rename and its unlink leaves the plain file
    # parked under the quarantine name. Put it back before anything reads it as
    # "no plain transcript" — the archive published just before the crash is a
    # copy of the same bytes, so recovering is a rename and a drop.
    _recover_quarantine(directory)
    if archive_path(directory) is not None:
        # Never rewrite an existing archive, and never keep two forms of the same
        # transcript: the plain file wins for readers, and a second pass is a
        # no-op until something restores it.
        return done("skipped", "archive already present")
    sig0 = _stat_sig(source)
    if sig0 is None:
        return done("skipped", "no plain transcript")
    if sig0[2] == 0:
        return done("skipped", "empty transcript")
    # The listing sidecar and the title sidecar are computed while the plain file
    # is still here: after this point the only readable copy is the archive, and
    # both values exist to spare a reader a decompression.
    listing = _listing_payload(directory)
    _ensure_title_sidecar(directory)
    lossless = _is_session_held(directory)
    did_fold = False
    line_stream: Iterator[bytes] | None = None
    if not lossless:
        try:
            from local_operator.session.transcript import fold_transcript_file_lines

            did_fold, line_stream = fold_transcript_file_lines(source, lossless=False)
        except Exception as exc:  # noqa: BLE001 - folding failure falls back to lossless
            logger.warning(
                "transcript compression: pre-compression fold failed for %s, "
                "falling back to lossless: %s",
                directory.name,
                exc,
            )
            did_fold = False
            line_stream = None
    tmp = directory / f".{PLAIN_FILENAME}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        _reserve(tmp)
    except OSError as exc:
        # A tmp name that already exists means we must NOT adopt it; a new random
        # name would be needed, which is the caller's next pass.
        logger.error(
            "transcript compression: cannot create a tmp beside %s: %s", directory.name, exc
        )
        return done("failed", "cannot create a tmp file")
    try:
        original_digest, original_size, is_seekable = _write_compressed(
            source, tmp, codec, line_stream=line_stream
        )
    except (OSError, ArchiveError) as exc:
        logger.error("transcript compression: write failed for %s: %s", directory.name, exc)
        _unlink_file(tmp)
        return done("failed", f"write failed: {exc}")
    try:
        # The tmp carries a ".tmp" suffix, so the codec is passed explicitly
        # rather than sniffed from the name: this is the one verification that
        # must decode with the codec the writer actually used.
        decoded_digest, decoded_size = _decoded_digest(tmp, codec)
    except ArchiveError as exc:
        logger.error("transcript compression: verification failed for %s: %s", directory.name, exc)
        _unlink_file(tmp)
        return done("failed", "verification failed")
    if decoded_digest != original_digest or decoded_size != original_size:
        logger.error(
            "transcript compression: verification mismatch for %s (wrote %d, read back %d)",
            directory.name,
            original_size,
            decoded_size,
        )
        _unlink_file(tmp)
        return done("failed", "verification mismatch")
    if is_seekable:
        try:
            _verify_seekable_archive(tmp, original_size)
        except ArchiveError as exc:
            logger.error(
                "transcript compression: seek-table verification failed for %s: %s",
                directory.name,
                exc,
            )
            _unlink_file(tmp)
            return done("failed", "verification failed")
    _fsync_file(tmp)
    # The archive carries the SOURCE's clock: the activity ranking must not move.
    try:
        os.utime(tmp, ns=(sig0[3], sig0[3]))
    except OSError as exc:
        # NOT advisory. The archive's mtime IS the session's activity clock
        # (``retention._ACTIVITY_FILES``), so an archive stamped "now" would jump
        # to the top of ``/resume`` and displace a recent conversation from the
        # cleanup policy's recent-N guard. Keeping the source untouched is the
        # only outcome that leaves the listing byte-identical.
        logger.error("transcript compression: cannot stamp %s: %s", directory.name, exc)
        _unlink_file(tmp)
        return done("failed", "cannot preserve the transcript clock")
    if _stat_sig(source) != sig0:
        _unlink_file(tmp)
        return done("skipped", "the transcript changed while it was being compressed")
    archive = directory / (PLAIN_FILENAME + ARCHIVE_SUFFIXES[codec])
    try:
        _publish(tmp, archive)
    except OSError as exc:
        logger.error("transcript compression: cannot publish %s: %s", archive.name, exc)
        _unlink_file(tmp)
        return done("failed", "cannot publish the archive")
    # THE REMOVAL IS ATOMIC WITH THE DECISION (review M2). Any re-stat followed by
    # an unlink is check-then-act: an append that lands between the two calls is
    # deleted with the file, and the archive — a copy of the PRE-append bytes —
    # becomes the only copy, silently dropping the new row. So the plain file is
    # RENAMED first and the renamed inode is what gets stat'ed. A writer holding
    # an fd opened before the rename appends into the quarantined inode, which is
    # exactly what the stat below sees, and the file is put back.
    #
    # ``Transcript._append`` opens the journal by path per append (no long-lived
    # fd), so a writer that opens AFTER the rename creates a new plain file
    # rather than writing into the quarantine; the check after the unlink reports
    # that case. Nothing here merges it — merging two journals is not this
    # pass's job, and refusing to lose the archive is.
    quarantine = directory / QUARANTINE_NAME
    try:
        _publish(source, quarantine)
    except FileNotFoundError:
        # The source vanished between the publish and the rename: the archive is
        # the ONLY surviving copy of the conversation, so retire nothing. Only a
        # source that is present AND different may withdraw its archive.
        _fsync_dir(directory)
        _write_preview_sidecar(directory, listing)
        _after_archive(directory, archive, codec, folded=did_fold)
        try:
            after = archive.stat().st_size
        except OSError:  # pragma: no cover - just published
            after = 0
        return done(
            "compressed",
            "source vanished; the archive is the surviving copy",
            before=sig0[2],
            after=after,
        )
    except OSError as exc:
        # Cannot park the source, so cannot prove it is safe to retire: withdraw
        # the archive and leave the plain file exactly as it was.
        logger.error("transcript compression: cannot quarantine %s: %s", source.name, exc)
        _unlink_file(archive)
        return done("failed", "cannot quarantine the source")
    quarantined = _stat_sig(quarantine)
    if quarantined is None:
        # THE QUARANTINE VANISHED UNDER US. A reader on a low-disk device can do
        # it: ``restore_for_write`` renames the parked file straight back to the
        # plain name and never takes this pass's lock. Nothing here can prove
        # the parked inode is the one that was verified, so which way to go is
        # decided by what SURVIVED:
        if _stat_sig(source) is not None:
            # The restore published the plain file, which is authoritative and
            # supersedes the archive this pass made from the same bytes (it
            # normally removed it already). Report a skip rather than success
            # with no archive on disk, and leave the search index alone: there
            # is no archived copy to key.
            _unlink_file(archive)
            _fsync_dir(directory)
            return done("skipped", "the transcript was restored while it was being compressed")
        # No plain file either: something else removed the quarantine, and the
        # archive published above is the ONLY copy of the conversation. It is a
        # verified decode of the bytes stat'ed before the rename, so keep it and
        # finish the pass — withdrawing it here would lose the transcript, which
        # is the failure this whole protocol exists to prevent.
        logger.error(
            "transcript compression: %s lost its quarantine with no plain "
            "transcript; keeping the archive as the surviving copy",
            directory.name,
        )
    if quarantined is not None and quarantined != sig0:
        # An append landed after the publish — the documented writer that timed
        # out on the lock. Put the plain file back (the appended rows are in
        # this inode) and withdraw the archive: it is a copy of the pre-append
        # bytes and must not shadow the grown source.
        try:
            _publish(quarantine, source)
        except OSError as exc:  # pragma: no cover - the recovery pass reports this
            logger.error(
                "transcript compression: cannot restore the quarantined transcript for %s: %s",
                directory.name,
                exc,
            )
            _unlink_file(archive)
            return done("failed", "cannot restore the quarantined transcript")
        _unlink_file(archive)
        _fsync_dir(directory)
        return done("skipped", "the transcript changed while it was being compressed")
    _unlink_file(quarantine)
    if _stat_sig(source) is not None:  # pragma: no cover - microsecond window
        # A writer reopened the plain path after the rename and wrote a row into
        # a NEW file. Both copies hold rows the other does not, so neither is
        # removed; the archive stays the only copy of the history before the
        # append. Reported, never merged.
        logger.error(
            "transcript compression: %s reappeared during the quarantine window; "
            "the archive and the new plain file both stand",
            source.name,
        )
    _fsync_dir(directory)
    _write_preview_sidecar(directory, listing)
    _after_archive(directory, archive, codec, folded=did_fold)
    try:
        after = archive.stat().st_size
    except OSError:  # pragma: no cover - just published
        after = 0
    return done("compressed", "", before=sig0[2], after=after)


def _append_log(sessions_dir: Path, record: dict[str, Any]) -> bool:
    """Append one row to the store's compression log; True only if DURABLE.

    Same shape as ``cleanup._append_cleanup_log`` (fsync before returning)
    because it is the same promise: a row left in the page cache and lost with
    the host is a row that never existed. It is a RECEIPT here, not a gate —
    the archive is verified before anything is removed, so a failure to record
    costs an audit line, not data.
    """
    from local_operator.storage_hygiene import session_log_lock

    sessions_path = Path(sessions_dir)
    path = sessions_path / COMPRESSION_LOG_NAME
    # Serialize with storage_hygiene.rotate_session_jsonl_logs on
    # <config_dir>/.session-logs.lock so a durable receipt can never land on an
    # inode immediately replaced by log rotation.
    with session_log_lock(sessions_path.parent, blocking=True) as locked:
        if not locked:
            logger.error("transcript compression: cannot acquire session-log lock for %s", path)
            return False
        try:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            logger.error("transcript compression: cannot append to %s: %s", path, exc)
            return False
    return True


def write_last_compression(sessions_dir: Path, result: CompressionResult, *, actor: str) -> None:
    """Record a PASS THAT DID WORK in :data:`LAST_COMPRESSION_NAME`."""
    payload = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "actor": actor,
        "pid": os.getpid(),
        "scanned": result.scanned,
        "compressed": len(result.compressed),
        "bytes_before": result.bytes_before,
        "bytes_after": result.bytes_after,
        "elapsed_s": round(result.elapsed_s, 3),
        "codec": available_codec(),
        "record": str(Path(sessions_dir) / COMPRESSION_LOG_NAME),
    }
    _write_json_atomic(Path(sessions_dir) / LAST_COMPRESSION_NAME, payload)


def _active_runtime_sessions(config_dir: Path) -> set[str]:
    """Session IDs with a live or wedged runtime registry entry (fail-closed)."""
    from local_operator.session.runtime import registry

    live: set[str] = set()
    for record, state in registry.scan(config_dir, reap=False):
        if state != "stale":
            sid = getattr(record, "session_id", None)
            if isinstance(sid, str) and sid:
                live.add(sid)
    return live


def _has_active_mesh_move(config_dir: Path, session_id: str) -> bool:
    """Whether ``network/queue/move-<sid>.json`` holds a non-terminal mesh move.

    Fail-closed: an unreadable or corrupt move record protects the session.
    """
    move_path = Path(config_dir) / "network" / "queue" / f"move-{session_id}.json"
    try:
        raw = move_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return False
    except OSError:
        return True
    try:
        data = json.loads(raw)
    except ValueError:
        return True
    if not isinstance(data, dict):
        return True
    from local_operator.network.move_queue import QUEUE_TERMINAL_PHASES

    return data.get("phase") not in QUEUE_TERMINAL_PHASES


def _in_restore_cooldown(directory: Path, now: float) -> bool:
    """Whether ``directory`` was restored from archive within 24h.

    Prevents a zero-turn wake of a compressed session from thrashing
    compress -> wake -> compress inside :data:`POST_RESTORE_COOLDOWN_S`.
    """
    stamp_path = Path(directory) / COOLDOWN_SIDECAR_NAME
    try:
        info = stamp_path.stat()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    payload = _read_json(stamp_path)
    restored_at: float | None = None
    if isinstance(payload, dict):
        raw = payload.get("restored_at")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            restored_at = float(raw)
    if restored_at is None:
        restored_at = float(info.st_mtime)
    return 0.0 <= (now - restored_at) < POST_RESTORE_COOLDOWN_S


def _keep_reason(
    directory: Path,
    config_dir: Path,
    now: float,
    *,
    live_dir: Path | None,
    live_runtimes: set[str],
) -> str | None:
    """Why this session must NOT be compressed (a short phrase), else ``None``.

    Narrowed strictly to active-writer, live-runtime, active-move, and
    post-restore cooldown guards:
    - ``live_dir`` (the current session being constructed/run);
    - live runtime registry entry (``live`` / ``wedged``);
    - live process claim (``.session.pid``);
    - live execution lease (``.execution-lease``);
    - active non-terminal mesh move (``network/queue/move-<sid>.json``);
    - held writer lock (``.transcript.lock``);
    - 24h post-restore cooldown (``.compression-cooldown``).

    Armed wakes, armed monitors, open projects, scratchpad git hazards, active
    parent rosters, and operator holds do NOT block compression: compression
    never touches ``scratchpad/``, wakes/monitors restore cleanly on fire, and
    held sessions compress 100% losslessly (skipping pre-compression folding).
    Every probe fails closed: an exception becomes ``"guard failed: <type>"``.
    """
    name = directory.name
    if live_dir is not None:
        try:
            if directory.resolve() == Path(live_dir).resolve():
                return "the current session"
        except OSError:
            return "cannot resolve path"
    if name in live_runtimes:
        return "active runtime registered"

    from local_operator.session import cleanup

    try:
        if cleanup._claimed(directory, now):
            return "claimed by a live process"
    except Exception as exc:  # noqa: BLE001 — fail closed
        return f"guard failed: {type(exc).__name__}"
    try:
        if cleanup._lease_runtime_alive(directory):
            return "leased by a live process"
    except Exception as exc:  # noqa: BLE001 — fail closed
        return f"guard failed: {type(exc).__name__}"
    try:
        if _has_active_mesh_move(config_dir, name):
            return "active mesh move"
    except Exception as exc:  # noqa: BLE001 — fail closed
        return f"guard failed: {type(exc).__name__}"
    # The writer lock is the statement "a runtime has this session open", and
    # the pass must answer it the same way in a rehearsal and for real. The real
    # path re-attempts it inside `compress_session` (the authoritative check,
    # and the one that cannot be raced by a session opening mid-pass).
    try:
        if lock_is_busy(directory):
            return "session in use"
    except OSError as exc:
        return f"guard failed: {type(exc).__name__}"
    try:
        if _in_restore_cooldown(directory, now):
            return "recently restored"
    except Exception as exc:  # noqa: BLE001 — fail closed
        return f"guard failed: {type(exc).__name__}"
    return None


def _plain_transcript_mtime(directory: Path) -> float | None:
    """Return ``transcript.jsonl``'s ``st_mtime`` (regular non-symlink file only), or ``None``.

    Compression's idle clock reads ONLY ``transcript.jsonl`` rather than
    ``retention.session_activity`` (which also folds in ``inbox.jsonl``):
    archiving ``transcript.jsonl`` never touches ``inbox.jsonl`` or
    ``memory-session.jsonl``, so background mail arriving for an otherwise idle
    session must not indefinitely prevent compressing its transcript. Uses
    ``os.lstat`` (matching :func:`fold_bloated_transcripts` and
    :func:`upgrade_legacy_archives`) so symlinks are refused. Every
    active-writer guard in :func:`_keep_reason` still protects live sessions.
    """
    try:
        st = os.lstat(os.fspath(plain_path(directory)))
    except OSError:
        return None
    if not _stat.S_ISREG(st.st_mode):
        return None
    return float(st.st_mtime)


def _fold_checked_path(config_dir: Path) -> Path:
    return Path(config_dir) / "cache" / FOLD_CHECKED_NAME


def _load_fold_checked(config_dir: Path) -> dict[str, list[int]]:
    raw = _read_json(_fold_checked_path(config_dir))
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, list[int]] = {}
    for key, val in raw.items():
        if (
            isinstance(key, str)
            and isinstance(val, list)
            and len(val) >= 3
            and all(isinstance(item, int) and not isinstance(item, bool) for item in val[:3])
        ):
            checked_at = (
                int(val[3])
                if len(val) >= 4 and isinstance(val[3], int) and not isinstance(val[3], bool)
                else 0
            )
            cleaned[key] = [int(val[0]), int(val[1]), int(val[2]), checked_at]
    return cleaned


def _save_fold_checked(config_dir: Path, entries: dict[str, list[int]]) -> None:
    path = _fold_checked_path(config_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    if len(entries) > FOLD_CHECKED_MAX_ENTRIES:
        ordered = sorted(
            entries.items(),
            key=lambda item: (item[1][3] if len(item[1]) >= 4 else 0, item[0]),
            reverse=True,
        )
        entries = dict(ordered[:FOLD_CHECKED_MAX_ENTRIES])
    _write_json_atomic(path, entries)


def _fold_stamp_matches(entries: dict[str, list[int]], name: str, st: os.stat_result) -> bool:
    recorded = entries.get(name)
    if not recorded or len(recorded) < 3:
        return False
    return recorded[0] == st.st_ino and recorded[1] == st.st_size and recorded[2] == st.st_mtime_ns


def fold_bloated_transcripts(
    config_dir: Path,
    *,
    min_bytes: int = FOLD_MIN_BYTES,
    min_saved_bytes: int = FOLD_MIN_SAVED_BYTES,
    min_saved_ratio: float = FOLD_MIN_SAVED_RATIO,
    live_dir: Path | None = None,
    now: float | None = None,
    budget_s: float = FOLD_DEFAULT_BUDGET_S,
    should_stop: Callable[[], bool] | None = None,
    dry_run: bool = False,
    actor: str = "maintenance",
    _live_runtimes: set[str] | None = None,
) -> TranscriptMaintenanceResult:
    """Safely fold unlocked bloated plain ``transcript.jsonl`` files in place.

    Scans uncompressed ``transcript.jsonl`` files ``>= min_bytes`` (default
    32 MiB), largest first, skipping any session protected by
    :func:`_keep_reason` or carrying an operator hold (held sessions stay 100%
    lossless). Uses ``<config_dir>/cache/.fold-checked.json`` to skip
    previously checked ``(st_ino, st_size, st_mtime_ns)`` stamps in O(1) stat on
    subsequent hourly sweeps.

    Folding applies :func:`local_operator.session.transcript.fold_transcript_file_lines`
    under the exclusive writer lock, replaces ``transcript.jsonl`` atomically
    only when savings meet both ``min_saved_bytes`` and ``min_saved_ratio``,
    preserves ``(st_atime_ns, st_mtime_ns)`` so session idle age never shifts,
    invalidates offset-dependent plain caches, and appends an ``action="fold"``
    receipt to ``.compression-log.jsonl``.
    """
    config_dir = Path(config_dir)
    sessions_dir = config_dir / "sessions"
    result = TranscriptMaintenanceResult(dry_run=dry_run)
    started = time.monotonic()
    if not sessions_dir.is_dir():
        result.elapsed_s = time.monotonic() - started
        return result

    moment = now if now is not None else time.time()
    deadline = float("inf") if dry_run else started + max(0.0, float(budget_s))

    if _live_runtimes is not None:
        live_runtimes = _live_runtimes
    else:
        try:
            live_runtimes = _active_runtime_sessions(config_dir)
        except Exception as exc:  # noqa: BLE001 — fail closed when live runtimes unreadable
            logger.warning("transcript fold: cannot read live runtimes: %s", exc)
            result.errors += 1
            result.elapsed_s = time.monotonic() - started
            return result

    try:
        with os.scandir(sessions_dir) as scan:
            dir_entries = [
                entry
                for entry in scan
                if not entry.name.startswith(".") and entry.is_dir(follow_symlinks=False)
            ]
    except OSError as exc:
        logger.warning("transcript fold: cannot scan %s: %s", sessions_dir, exc)
        result.errors += 1
        result.elapsed_s = time.monotonic() - started
        return result

    candidates: list[tuple[int, str, Path, os.stat_result]] = []
    for entry in dir_entries:
        directory = Path(entry.path)
        plain = plain_path(directory)
        try:
            st = os.lstat(os.fspath(plain))
        except OSError:
            continue
        if not _stat.S_ISREG(st.st_mode) or st.st_size < min_bytes:
            continue
        candidates.append((st.st_size, entry.name, directory, st))
    # Largest first, then name for deterministic budget cuts.
    candidates.sort(key=lambda item: (-item[0], item[1]))
    result.scanned = len(candidates)
    if not candidates:
        result.elapsed_s = time.monotonic() - started
        return result

    checked_cache = _load_fold_checked(config_dir)
    checked_dirty = False

    from local_operator.session import cleanup
    from local_operator.session.transcript import fold_transcript_file_lines

    try:
        for _size_hint, name, directory, scan_st in candidates:
            if should_stop is not None and should_stop():
                result.stopped = True
                break
            if not dry_run and time.monotonic() > deadline:
                result.budget_exhausted = True
                break
            fold_key = f"fold:{name}"
            if _fold_stamp_matches(checked_cache, fold_key, scan_st) or _fold_stamp_matches(
                checked_cache, name, scan_st
            ):
                result.skipped += 1
                continue
            reason = _keep_reason(
                directory,
                config_dir,
                moment,
                live_dir=live_dir,
                live_runtimes=live_runtimes,
            )
            if reason is not None:
                result.skipped += 1
                continue
            if _is_session_held(directory):
                result.skipped += 1
                continue

            plain = plain_path(directory)
            item_started = time.monotonic()

            if dry_run:
                try:
                    did_fold, line_stream = fold_transcript_file_lines(plain, lossless=False)
                    if not did_fold or line_stream is None:
                        result.skipped += 1
                        continue
                    after_size = sum(len(chunk) for chunk in line_stream if chunk)
                except Exception as exc:  # noqa: BLE001 - fail soft on malformed/unreadable
                    logger.warning("transcript fold: dry-run fold failed for %s: %s", name, exc)
                    result.errors += 1
                    continue
                saved = scan_st.st_size - after_size
                if (
                    after_size <= 0
                    or saved < min_saved_bytes
                    or scan_st.st_size <= 0
                    or (saved / scan_st.st_size) < min_saved_ratio
                ):
                    result.skipped += 1
                    continue
                result.updated.append(
                    Outcome(
                        name,
                        "candidate",
                        "",
                        bytes_before=scan_st.st_size,
                        bytes_after=after_size,
                        codec="plain",
                        elapsed_s=time.monotonic() - item_started,
                    )
                )
                result.bytes_before += scan_st.st_size
                result.bytes_after += after_size
                continue

            _settle_deferred_releases()
            if writer_holders(directory) > 0:
                result.skipped += 1
                continue
            lock_fd = _try_acquire_lock(directory)
            if lock_fd is None:
                result.skipped += 1
                continue
            try:
                # Re-verify hold + stat under the exclusive writer lock.
                if _is_session_held(directory):
                    result.skipped += 1
                    continue
                try:
                    st0 = os.lstat(os.fspath(plain))
                except OSError:
                    result.skipped += 1
                    continue
                if not _stat.S_ISREG(st0.st_mode) or st0.st_size < min_bytes:
                    result.skipped += 1
                    continue
                if _fold_stamp_matches(checked_cache, fold_key, st0) or _fold_stamp_matches(
                    checked_cache, name, st0
                ):
                    result.skipped += 1
                    continue
                # Guard free disk headroom before writing a sibling temp file up to st0.st_size.
                if _free_bytes(directory) < st0.st_size + CACHE_FREE_RESERVE_BYTES:
                    logger.info(
                        "transcript fold: low disk space, skipping %s (%d bytes)",
                        name,
                        st0.st_size,
                    )
                    result.skipped += 1
                    continue
                sig0 = journal_file_stamp(st0)
                times0 = (st0.st_atime_ns, st0.st_mtime_ns)
                try:
                    did_fold, line_stream = fold_transcript_file_lines(plain, lossless=False)
                except OSError as exc:
                    logger.warning("transcript fold: read failed for %s: %s", name, exc)
                    result.errors += 1
                    continue
                except Exception as exc:  # noqa: BLE001 — deterministic fold failure; cache stamp
                    logger.warning("transcript fold: fold failed for %s: %s", name, exc)
                    checked_cache[fold_key] = [
                        st0.st_ino,
                        st0.st_size,
                        st0.st_mtime_ns,
                        int(moment),
                    ]
                    checked_dirty = True
                    result.errors += 1
                    continue
                if not did_fold or line_stream is None:
                    checked_cache[fold_key] = [
                        st0.st_ino,
                        st0.st_size,
                        st0.st_mtime_ns,
                        int(moment),
                    ]
                    checked_dirty = True
                    result.skipped += 1
                    continue

                tmp = directory / (
                    f".{PLAIN_FILENAME}.{os.getpid()}.{secrets.token_hex(4)}.fold.tmp"
                )
                try:
                    fd = _reserve_fd(tmp)
                except OSError as exc:
                    logger.error("transcript fold: cannot create tmp for %s: %s", name, exc)
                    result.errors += 1
                    continue
                published = False
                try:
                    after_size = 0
                    with os.fdopen(fd, "wb") as sink:
                        for chunk in line_stream:
                            if chunk:
                                sink.write(chunk)
                                after_size += len(chunk)
                        sink.flush()
                        _fsync_fd(sink.fileno())
                    saved = st0.st_size - after_size
                    if (
                        after_size <= 0
                        or saved < min_saved_bytes
                        or st0.st_size <= 0
                        or (saved / st0.st_size) < min_saved_ratio
                    ):
                        checked_cache[fold_key] = [
                            st0.st_ino,
                            st0.st_size,
                            st0.st_mtime_ns,
                            int(moment),
                        ]
                        checked_dirty = True
                        result.skipped += 1
                        continue
                    os.utime(tmp, ns=times0)
                    # Re-check file identity and active move/claim guards right before publish.
                    try:
                        blocked = (
                            _stat_sig(plain) != sig0
                            or _has_active_mesh_move(config_dir, name)
                            or cleanup._claimed(directory, moment)
                        )
                    except Exception:  # noqa: BLE001 — fail closed without stamping
                        blocked = True
                    if blocked:
                        result.skipped += 1
                        continue
                    _publish(tmp, plain)
                    published = True
                except OSError as exc:
                    logger.error("transcript fold: write/publish failed for %s: %s", name, exc)
                    result.errors += 1
                    continue
                except Exception as exc:  # noqa: BLE001 — Pass-2 stream error; fail soft & stamp
                    logger.error("transcript fold: pass-2 fold failed for %s: %s", name, exc)
                    checked_cache[fold_key] = [
                        st0.st_ino,
                        st0.st_size,
                        st0.st_mtime_ns,
                        int(moment),
                    ]
                    checked_dirty = True
                    result.errors += 1
                    continue
                finally:
                    if not published:
                        _unlink_file(tmp)

                _fsync_dir(directory)
                anchor = directory / TAIL_ANCHOR_NAME
                try:
                    if anchor.is_file():
                        _unlink_file(anchor)
                except OSError:
                    pass
                try:
                    _drop_plain_caches(directory, folded=True)
                except Exception as exc:  # noqa: BLE001 — cache cleanup is advisory
                    logger.warning("transcript fold: cache cleanup failed for %s: %s", name, exc)
                try:
                    new_st = os.lstat(os.fspath(plain))
                    checked_cache[fold_key] = [
                        new_st.st_ino,
                        new_st.st_size,
                        new_st.st_mtime_ns,
                        int(moment),
                    ]
                    checked_cache.pop(name, None)
                    checked_dirty = True
                except OSError:
                    pass
                outcome = Outcome(
                    name,
                    "folded",
                    "",
                    bytes_before=st0.st_size,
                    bytes_after=after_size,
                    codec="plain",
                    elapsed_s=time.monotonic() - item_started,
                )
                result.updated.append(outcome)
                result.bytes_before += st0.st_size
                result.bytes_after += after_size
                _append_log(
                    sessions_dir,
                    {
                        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        "action": "fold",
                        "session": name,
                        "codec": "plain",
                        "bytes_before": st0.st_size,
                        "bytes_after": after_size,
                        "actor": actor,
                        "pid": os.getpid(),
                    },
                )
            finally:
                _release_lock_fd(lock_fd)
    finally:
        if checked_dirty and not dry_run:
            _save_fold_checked(config_dir, checked_cache)

    result.elapsed_s = time.monotonic() - started
    return result


def upgrade_legacy_archives(
    config_dir: Path,
    *,
    live_dir: Path | None = None,
    now: float | None = None,
    budget_s: float = UPGRADE_DEFAULT_BUDGET_S,
    should_stop: Callable[[], bool] | None = None,
    dry_run: bool = False,
    actor: str = "maintenance",
    _live_runtimes: set[str] | None = None,
) -> TranscriptMaintenanceResult:
    """Upgrade legacy single-frame ``transcript.jsonl.zst`` files to seekable folded ``.zst``.

    Only runs when :func:`available_codec` is ``"zstd"`` (Python 3.14+ stdlib
    zstd writer). Scans ``transcript.jsonl.zst`` files largest first, skipping
    already-seekable archives in O(1) via :meth:`SeekableTranscriptFile.try_open`
    and any session protected by :func:`_keep_reason`. Held sessions upgrade
    100% losslessly (skipping folding); unheld sessions fold pre-compaction
    bloat before writing multi-frame seekable zstd, verify both full-stream
    digest and seek table, preserve ``(st_atime_ns, st_mtime_ns)``, publish
    atomically, drop stale decompressed caches, and log ``action="upgrade_seekable"``.
    """
    config_dir = Path(config_dir)
    sessions_dir = config_dir / "sessions"
    result = TranscriptMaintenanceResult(dry_run=dry_run)
    started = time.monotonic()
    if available_codec() != "zstd":
        result.elapsed_s = time.monotonic() - started
        return result
    if not sessions_dir.is_dir():
        result.elapsed_s = time.monotonic() - started
        return result

    moment = now if now is not None else time.time()
    deadline = float("inf") if dry_run else started + max(0.0, float(budget_s))

    if _live_runtimes is not None:
        live_runtimes = _live_runtimes
    else:
        try:
            live_runtimes = _active_runtime_sessions(config_dir)
        except Exception as exc:  # noqa: BLE001 — fail closed when live runtimes unreadable
            logger.warning("transcript archive upgrade: cannot read live runtimes: %s", exc)
            result.errors += 1
            result.elapsed_s = time.monotonic() - started
            return result

    zst_name = PLAIN_FILENAME + ARCHIVE_SUFFIXES["zstd"]
    try:
        with os.scandir(sessions_dir) as scan:
            dir_entries = [
                entry
                for entry in scan
                if not entry.name.startswith(".") and entry.is_dir(follow_symlinks=False)
            ]
    except OSError as exc:
        logger.warning("transcript archive upgrade: cannot scan %s: %s", sessions_dir, exc)
        result.errors += 1
        result.elapsed_s = time.monotonic() - started
        return result

    candidates: list[tuple[int, str, Path, Path, os.stat_result]] = []
    for entry in dir_entries:
        directory = Path(entry.path)
        zst_path = directory / zst_name
        try:
            st = os.lstat(os.fspath(zst_path))
        except OSError:
            continue
        if not _stat.S_ISREG(st.st_mode):
            continue
        try:
            if plain_path(directory).exists() or (directory / QUARANTINE_NAME).exists():
                continue
        except OSError:
            continue
        candidates.append((st.st_size, entry.name, directory, zst_path, st))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    result.scanned = len(candidates)
    if not candidates:
        result.elapsed_s = time.monotonic() - started
        return result

    checked_cache = _load_fold_checked(config_dir)
    checked_dirty = False

    from local_operator.session.transcript import fold_transcript_file_lines

    try:
        for size_hint, name, directory, zst_path, scan_st in candidates:
            if should_stop is not None and should_stop():
                result.stopped = True
                break
            if not dry_run and time.monotonic() > deadline:
                result.budget_exhausted = True
                break
            upgrade_key = f"upgrade:{name}"
            if _fold_stamp_matches(checked_cache, upgrade_key, scan_st):
                result.skipped += 1
                continue
            # O(1) 9-byte tail check: skip already-seekable archives without locking.
            try:
                opened = SeekableTranscriptFile.try_open(zst_path)
            except ArchiveUnavailable:
                result.skipped += 1
                continue
            if opened is not None:
                seekable_fh, _st = opened
                seekable_fh.close()
                result.skipped += 1
                continue

            reason = _keep_reason(
                directory,
                config_dir,
                moment,
                live_dir=live_dir,
                live_runtimes=live_runtimes,
            )
            if reason is not None:
                result.skipped += 1
                continue

            item_started = time.monotonic()
            if dry_run:
                result.updated.append(
                    Outcome(
                        name,
                        "candidate",
                        "",
                        bytes_before=size_hint,
                        codec="zstd",
                        elapsed_s=time.monotonic() - item_started,
                    )
                )
                result.bytes_before += size_hint
                continue

            _settle_deferred_releases()
            if writer_holders(directory) > 0:
                result.skipped += 1
                continue
            lock_fd = _try_acquire_lock(directory)
            if lock_fd is None:
                result.skipped += 1
                continue
            try:
                try:
                    if plain_path(directory).exists() or (directory / QUARANTINE_NAME).exists():
                        result.skipped += 1
                        continue
                    st0 = os.lstat(os.fspath(zst_path))
                except OSError:
                    result.skipped += 1
                    continue
                if not _stat.S_ISREG(st0.st_mode):
                    result.skipped += 1
                    continue
                if _fold_stamp_matches(checked_cache, upgrade_key, st0):
                    result.skipped += 1
                    continue
                # Re-verify non-seekable under lock in case a sibling upgraded it.
                try:
                    opened = SeekableTranscriptFile.try_open(zst_path)
                except ArchiveUnavailable:
                    result.skipped += 1
                    continue
                if opened is not None:
                    seekable_fh, _st = opened
                    seekable_fh.close()
                    result.skipped += 1
                    continue

                # Guard disk space for large archives before full temp decompression.
                if st0.st_size >= 1024 * 1024:
                    needed = st0.st_size * CACHE_EXPANSION_ESTIMATE + CACHE_FREE_RESERVE_BYTES
                    if _free_bytes(directory) < needed:
                        result.skipped += 1
                        continue

                sig0 = journal_file_stamp(st0)
                times0 = (st0.st_atime_ns, st0.st_mtime_ns)
                lossless = _is_session_held(directory)

                tag = f"{os.getpid()}.{secrets.token_hex(4)}"
                raw_tmp = directory / f".{PLAIN_FILENAME}.{tag}.upgrade-raw.tmp"
                zst_tmp = directory / f".{PLAIN_FILENAME}.{tag}.upgrade.tmp"
                did_fold = False
                published = False
                try:
                    _reserve(raw_tmp)
                    _decode_to_file(zst_path, "zstd", raw_tmp)
                    line_stream: Iterator[bytes] | None = None
                    if not lossless:
                        try:
                            did_fold, line_stream = fold_transcript_file_lines(
                                raw_tmp, lossless=False
                            )
                        except Exception as exc:  # noqa: BLE001 — fall back to lossless seekable
                            logger.warning(
                                "transcript archive upgrade: fold failed for %s, "
                                "upgrading losslessly: %s",
                                name,
                                exc,
                            )
                            did_fold = False
                            line_stream = None
                    _reserve(zst_tmp)
                    expected_digest, expected_size, is_seekable = _write_compressed(
                        raw_tmp, zst_tmp, "zstd", line_stream=line_stream
                    )
                    if not is_seekable:
                        # Exceeded 4 GiB single-frame seek table limit; stamp & leave intact.
                        checked_cache[upgrade_key] = [
                            st0.st_ino,
                            st0.st_size,
                            st0.st_mtime_ns,
                            int(moment),
                        ]
                        checked_dirty = True
                        result.skipped += 1
                        continue
                    decoded_digest, decoded_size = _decoded_digest(zst_tmp, "zstd")
                    if decoded_digest != expected_digest or decoded_size != expected_size:
                        logger.error(
                            "transcript archive upgrade: digest mismatch for %s "
                            "(wrote %d, read back %d)",
                            name,
                            expected_size,
                            decoded_size,
                        )
                        checked_cache[upgrade_key] = [
                            st0.st_ino,
                            st0.st_size,
                            st0.st_mtime_ns,
                            int(moment),
                        ]
                        checked_dirty = True
                        result.errors += 1
                        continue
                    _verify_seekable_archive(zst_tmp, expected_size)
                    _fsync_file(zst_tmp)
                    os.utime(zst_tmp, ns=times0)
                    if (
                        plain_path(directory).exists()
                        or (directory / QUARANTINE_NAME).exists()
                        or _stat_sig(zst_path) != sig0
                    ):
                        result.skipped += 1
                        continue
                    _publish(zst_tmp, zst_path)
                    published = True
                except ArchiveUnavailable as exc:
                    logger.error("transcript archive upgrade: unavailable for %s: %s", name, exc)
                    result.errors += 1
                    continue
                except ArchiveError as exc:
                    # Deterministic content corruption: stamp so unchanged archive skips in O(1).
                    logger.error("transcript archive upgrade: corrupt archive %s: %s", name, exc)
                    checked_cache[upgrade_key] = [
                        st0.st_ino,
                        st0.st_size,
                        st0.st_mtime_ns,
                        int(moment),
                    ]
                    checked_dirty = True
                    result.errors += 1
                    continue
                except OSError as exc:
                    logger.error("transcript archive upgrade: I/O error for %s: %s", name, exc)
                    result.errors += 1
                    continue
                except Exception as exc:  # noqa: BLE001 — e.g. ZstdError or Pass-2 stream error
                    logger.error("transcript archive upgrade: failed for %s: %s", name, exc)
                    checked_cache[upgrade_key] = [
                        st0.st_ino,
                        st0.st_size,
                        st0.st_mtime_ns,
                        int(moment),
                    ]
                    checked_dirty = True
                    result.errors += 1
                    continue
                finally:
                    _unlink_file(raw_tmp)
                    if not published:
                        _unlink_file(zst_tmp)

                if upgrade_key in checked_cache:
                    checked_cache.pop(upgrade_key, None)
                    checked_dirty = True
                _fsync_dir(directory)
                _drop_cache(directory)
                _after_archive(directory, zst_path, "zstd", folded=did_fold)
                try:
                    after_size = zst_path.stat().st_size
                except OSError:
                    after_size = 0
                outcome = Outcome(
                    name,
                    "upgraded",
                    "",
                    bytes_before=st0.st_size,
                    bytes_after=after_size,
                    codec="zstd",
                    elapsed_s=time.monotonic() - item_started,
                )
                result.updated.append(outcome)
                result.bytes_before += st0.st_size
                result.bytes_after += after_size
                _append_log(
                    sessions_dir,
                    {
                        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        "action": "upgrade_seekable",
                        "session": name,
                        "codec": "zstd",
                        "folded": did_fold,
                        "bytes_before": st0.st_size,
                        "bytes_after": after_size,
                        "actor": actor,
                        "pid": os.getpid(),
                    },
                )
            finally:
                _release_lock_fd(lock_fd)
    finally:
        if checked_dirty and not dry_run:
            _save_fold_checked(config_dir, checked_cache)

    result.elapsed_s = time.monotonic() - started
    return result


def run_compression(
    config_dir: Path,
    policy: CompressionPolicy,
    *,
    live_dir: Path | None = None,
    now: float | None = None,
    dry_run: bool = False,
    actor: str = "startup",
    budget_s: float | None = None,
    should_stop: Callable[[], bool] | None = None,
    delegated_window_hours: float | None = None,
) -> CompressionResult:
    """Compress every eligible transcript under ``config_dir/sessions``.

    ELIGIBILITY, in the order the pass evaluates it (cheap local facts first,
    then per-candidate active-writer guards): the session is not ``live_dir``,
    has a plain ``transcript.jsonl`` whose own ``st_mtime`` is older than
    ``policy.after_days``, and carries no active-writer, live-runtime,
    active-move, or post-restore cooldown guard. Waking, monitored,
    open-project, and held sessions ARE eligible (held sessions skip folding
    and compress 100% losslessly). After compressing idle transcripts, any
    remaining ``budget_s`` runs :func:`fold_bloated_transcripts` (in-place
    folding of unlocked ``>= 32 MiB`` plain transcripts) and, on Python 3.14+,
    :func:`upgrade_legacy_archives` (legacy single-frame ``.zst`` → folded
    seekable ``.zst``).

    A DRY RUN changes nothing: it lists the candidates and every skip with its
    reason, and does not create a lock file or even a cache directory.

    ``budget_s`` bounds the pass between sessions (never mid-session, so a
    compression is atomic-or-nothing); ``should_stop`` is polled at the same
    points, so a leaving runtime finishes the session in hand and stands down.
    The pass never raises: an error is counted and the next session is tried.
    """
    del delegated_window_hours  # Kept in signature for caller backward compatibility.
    result = CompressionResult(dry_run=dry_run)
    started = time.monotonic()
    if not policy.enabled and not dry_run:
        result.skipped = "disabled"
        result.elapsed_s = time.monotonic() - started
        return result
    sessions_dir = Path(config_dir) / "sessions"
    if not sessions_dir.is_dir():
        result.skipped = "no store"
        result.elapsed_s = time.monotonic() - started
        return result
    if dry_run and not policy.enabled:
        # Listed (safe and useful), but the caller is told why nothing would run.
        result.skipped = "disabled"
    moment = now if now is not None else time.time()
    cutoff = moment - policy.after_days * 86400.0
    budget = DEFAULT_BUDGET_S if budget_s is None else float(budget_s)
    deadline = float("inf") if dry_run else started + budget

    try:
        live_runtimes = _active_runtime_sessions(config_dir)
    except Exception as exc:  # noqa: BLE001 — cannot read live runtimes: keep everything
        logger.warning("transcript compression: cannot read the store's keep rules: %s", exc)
        result.skipped = f"cannot read the store's keep rules: {exc}"
        result.errors += 1
        result.elapsed_s = time.monotonic() - started
        return result

    try:
        # A context manager so the scandir descriptor is released at the end of
        # the walk rather than whenever CPython finalises the exhausted iterator.
        with os.scandir(sessions_dir) as scan:
            entries = [entry for entry in scan if entry.is_dir(follow_symlinks=False)]
    except OSError as exc:
        logger.warning("transcript compression: cannot scan %s: %s", sessions_dir, exc)
        result.skipped = "cannot scan the store"
        result.errors += 1
        result.elapsed_s = time.monotonic() - started
        return result
    entries = [entry for entry in entries if not entry.name.startswith(".")]

    # One stat for ``transcript.jsonl``'s mtime per directory, then oldest first,
    # then name: deterministic ordering makes budget cuts and dry runs agree,
    # and ignores background ``inbox.jsonl`` / ``memory-session.jsonl`` touches.
    ranked: list[tuple[float, str, Path, float | None]] = []
    for entry in entries:
        result.scanned += 1
        directory = Path(entry.path)
        activity = _plain_transcript_mtime(directory)
        ranked.append((0.0 if activity is None else activity, entry.name, directory, activity))
    ranked.sort(key=lambda row: (row[3] is None, row[0], row[1]))

    codec = available_codec()

    def skip(name: str, reason: str) -> None:
        """Record one skipped session and its reason (the dry run's whole value)."""
        result.skipped_rows.append(Outcome(name, "skipped", reason, codec=codec))
        result.skipped_by_reason[reason] = result.skipped_by_reason.get(reason, 0) + 1

    for _activity_key, name, directory, activity in ranked:
        if should_stop is not None and should_stop():
            result.stopped = True
            break
        if not dry_run and time.monotonic() > deadline:
            result.budget_exhausted = True
            break
        # Which file this session keeps its history in, decided ONCE here: a
        # second look could disagree with the first if a pass ran concurrently.
        if not dry_run:
            # A crash between the quarantine rename and its unlink leaves the
            # plain file parked under a dot-name. Without this the session reads
            # as "already compressed" AND has no readable transcript, so it
            # would never be revisited (review M2). One stat per candidate.
            if _recover_quarantine(directory):
                # Leave the recovered plain transcript on disk for this pass so
                # the next pass starts from a clean slate (matching
                # `_recover_quarantine`'s contract and preventing tight crash loops).
                skip(name, "recovered from interrupted compression")
                continue
        plain_present = plain_path(directory).exists()
        if not plain_present:
            skip(
                name,
                "already compressed" if archive_path(directory) is not None else "no transcript",
            )
            continue
        if activity is None:
            activity = _plain_transcript_mtime(directory)
        if activity is None:
            skip(name, "no activity clock")
            continue
        if activity >= cutoff:
            skip(name, f"active within {policy.after_days}d")
            continue
        reason = _keep_reason(
            directory,
            config_dir,
            moment,
            live_dir=live_dir,
            live_runtimes=live_runtimes,
        )
        if reason is not None:
            skip(name, reason)
            continue
        if dry_run:
            # No lock FILE is created by a rehearsal (see `lock_is_busy`), so a
            # dry run leaves the session directory byte-identical.
            if lock_is_busy(directory):
                skip(name, "session in use")
                continue
            sample = _stat_sig(plain_path(directory))
            result.candidates.append(
                Outcome(
                    name,
                    "candidate",
                    "",
                    bytes_before=sample[2] if sample is not None else 0,
                    codec=codec,
                )
            )
            continue
        outcome = compress_session(directory, codec=codec, now=moment)
        if outcome.compressed:
            result.compressed.append(outcome)
            result.bytes_before += outcome.bytes_before
            result.bytes_after += outcome.bytes_after
            _append_log(
                sessions_dir,
                {
                    "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "session": outcome.session,
                    "codec": outcome.codec,
                    "bytes_before": outcome.bytes_before,
                    "bytes_after": outcome.bytes_after,
                    "actor": actor,
                    "pid": os.getpid(),
                },
            )
        elif outcome.status == "failed":
            result.errors += 1
            skip(name, outcome.reason or "failed")
        else:
            skip(name, outcome.reason or "skipped")

    if not dry_run and not result.stopped and not result.budget_exhausted:
        remaining_s = deadline - time.monotonic()
        if remaining_s > 0.0:
            try:
                fold_res = fold_bloated_transcripts(
                    config_dir,
                    live_dir=live_dir,
                    now=moment,
                    budget_s=remaining_s,
                    should_stop=should_stop,
                    dry_run=False,
                    actor=actor,
                    _live_runtimes=live_runtimes,
                )
                result.folded.extend(fold_res.updated)
                result.errors += fold_res.errors
                if fold_res.stopped:
                    result.stopped = True
                if fold_res.budget_exhausted and (fold_res.updated or fold_res.errors == 0):
                    result.budget_exhausted = True
            except Exception as exc:  # noqa: BLE001 — maintenance sub-pass is fail-soft
                logger.warning("transcript compression: bloated fold pass failed: %s", exc)
                result.errors += 1

    if not dry_run and not result.stopped and not result.budget_exhausted:
        remaining_s = deadline - time.monotonic()
        if remaining_s > 0.0 and available_codec() == "zstd":
            try:
                upgrade_res = upgrade_legacy_archives(
                    config_dir,
                    live_dir=live_dir,
                    now=moment,
                    budget_s=remaining_s,
                    should_stop=should_stop,
                    dry_run=False,
                    actor=actor,
                    _live_runtimes=live_runtimes,
                )
                result.upgraded.extend(upgrade_res.updated)
                result.errors += upgrade_res.errors
                if upgrade_res.stopped:
                    result.stopped = True
                if upgrade_res.budget_exhausted and (
                    upgrade_res.updated or upgrade_res.errors == 0
                ):
                    result.budget_exhausted = True
            except Exception as exc:  # noqa: BLE001 — maintenance sub-pass is fail-soft
                logger.warning("transcript compression: legacy archive upgrade failed: %s", exc)
                result.errors += 1

    result.elapsed_s = time.monotonic() - started
    return result


def compact_bloated_rosters(
    config_dir: Path,
    *,
    live_dir: Path | None = None,
    min_bytes: int = ROSTER_COMPACT_MIN_BYTES,
    budget_s: float = ROSTER_COMPACT_BUDGET_S,
    max_files: int = ROSTER_COMPACT_MAX_FILES,
    should_stop: Callable[[], bool] | None = None,
    now: float | None = None,
) -> tuple[int, int]:
    """Idempotent, bounded maintenance pass shrinking bloated ``subagent-roster.v1.json`` files.

    Scans ``config_dir/sessions/*/subagent-roster.v1.json`` larger than
    ``min_bytes`` (default 64 KiB), skips live/claimed/leased/locked sessions,
    strips ``effective_prompt`` and caps ``prior_launch_prompts`` via
    ``roster_sidecar.compact_subagent_record``, writes atomically while
    preserving ``st_mtime``, and logs reclaimed bytes.

    Returns ``(compacted_files, reclaimed_bytes)``.
    """
    sessions_dir = Path(config_dir) / "sessions"
    if not sessions_dir.is_dir():
        return 0, 0
    started = time.monotonic()
    deadline = started + max(0.0, float(budget_s))
    moment = now if now is not None else time.time()

    from local_operator.session import cleanup, roster_sidecar

    try:
        live_runtimes = _active_runtime_sessions(config_dir)
    except Exception:  # noqa: BLE001 — fail closed when live runtimes unreadable
        return 0, 0

    try:
        with os.scandir(sessions_dir) as scan:
            entries = [entry for entry in scan if entry.is_dir(follow_symlinks=False)]
    except OSError:
        return 0, 0

    compacted = 0
    reclaimed = 0
    resolved_live: Path | None = None
    if live_dir is not None:
        try:
            resolved_live = Path(live_dir).resolve()
        except OSError:
            # Fail closed matching ``_keep_reason``: never drop ``live_dir``
            # protection if the live session path cannot be resolved.
            return 0, 0

    for entry in entries:
        if entry.name.startswith("."):
            continue
        if should_stop is not None and should_stop():
            break
        if compacted >= max_files or time.monotonic() > deadline:
            break
        directory = Path(entry.path)
        roster_path = directory / roster_sidecar.SUBAGENT_ROSTER_SIDECAR
        try:
            st0 = os.lstat(os.fspath(roster_path))
        except OSError:
            continue
        if not _stat.S_ISREG(st0.st_mode) or st0.st_size <= min_bytes:
            continue
        if resolved_live is not None:
            try:
                if directory.resolve() == resolved_live:
                    continue
            except OSError:
                continue
        if entry.name in live_runtimes:
            continue
        try:
            if cleanup._claimed(directory, moment) or cleanup._lease_runtime_alive(directory):
                continue
            if lock_is_busy(directory):
                continue
        except Exception:  # noqa: BLE001 - fail closed on guard errors
            continue

        _settle_deferred_releases()
        lock_fd = _try_acquire_lock(directory)
        if lock_fd is None:
            continue
        try:
            sig0 = _stat_sig(roster_path)
            if sig0 is None or sig0[2] <= min_bytes:
                continue
            try:
                dir_stat = os.stat(os.fspath(directory))
            except OSError:
                dir_stat = None
            try:
                raw_text = roster_path.read_text(encoding="utf-8")
                payload = json.loads(raw_text)
            except (OSError, ValueError):
                continue
            if (
                not isinstance(payload, dict)
                or payload.get("version") != roster_sidecar.SUBAGENT_ROSTER_VERSION
                or not isinstance(payload.get("jobs"), list)
                or not isinstance(payload.get("records"), list)
            ):
                continue
            old_records = payload["records"]
            new_records = [
                roster_sidecar.compact_subagent_record(rec) if isinstance(rec, dict) else rec
                for rec in old_records
            ]
            if new_records == old_records:
                continue
            new_payload = dict(payload)
            new_payload["records"] = new_records
            encoded = json.dumps(new_payload, separators=(",", ":")).encode("utf-8")
            if len(encoded) >= sig0[2]:
                continue
            tmp = directory / (
                f".{roster_sidecar.SUBAGENT_ROSTER_SIDECAR}"
                f".{os.getpid()}.{secrets.token_hex(4)}.tmp"
            )
            try:
                fd = _reserve_fd(tmp)
                with os.fdopen(fd, "wb") as sink:
                    sink.write(encoded)
                    sink.flush()
                    _fsync_fd(fd)
                os.utime(tmp, ns=(sig0[3], sig0[3]))
                if _stat_sig(roster_path) != sig0:
                    _unlink_file(tmp)
                    continue
                _publish(tmp, roster_path)
                _fsync_dir(directory)
                if dir_stat is not None:
                    try:
                        os.utime(directory, ns=(dir_stat.st_atime_ns, dir_stat.st_mtime_ns))
                    except OSError:
                        pass
            except OSError:
                _unlink_file(tmp)
                continue
            compacted += 1
            reclaimed += sig0[2] - len(encoded)
        finally:
            _release_lock_fd(lock_fd)

    if compacted:
        logger.info(
            "transcript compression: compacted %d bloated subagent roster(s), reclaimed %d bytes",
            compacted,
            reclaimed,
        )
    return compacted, reclaimed


def compress_from_config(
    config_manager: Any,
    config_dir: Path,
    *,
    live_dir: Path | None = None,
    now: float | None = None,
    dry_run: bool = False,
    actor: str = "startup",
    budget_s: float | None = None,
    should_stop: Callable[[], bool] | None = None,
    respect_freshness: bool = False,
) -> CompressionResult:
    """The startup entry point: read the policy, run it, record what it did.

    NEVER raises into the store-maintenance sequence. A broken policy read, a
    raising guard or an error inside the pass becomes a result with the reason
    on it and ``errors`` counted — the maintenance sequence has seven other
    passes to run and a leaving runtime to respect, so one pass's defect must
    not abort the boot-time work.
    """
    config_dir = Path(config_dir)
    sessions_dir = config_dir / "sessions"
    lock_fd: int | None = None
    try:
        policy = policy_from_config(config_manager)
        if not policy.enabled and not dry_run:
            return CompressionResult(skipped="disabled")
        if not dry_run:
            # Arbitrate startup compression against concurrent periodic sweeps
            # across processes using the same non-blocking flock, then stamp
            # freshness on clean completion so ``store-compression-sweeps`` does
            # not immediately repeat the full store walk and roster scan.
            try:
                lock_fd = _acquire_sweep_lock(config_dir)
            except OSError:
                logger.debug("transcript compression: sweep lock unavailable", exc_info=True)
                return CompressionResult(skipped="sweep lock unavailable")
            if lock_fd is None:
                return CompressionResult(skipped="sweep lock busy")
            if respect_freshness and _compression_sweep_is_fresh(sessions_dir):
                return CompressionResult(skipped="sweep fresh")
        result = run_compression(
            config_dir,
            policy,
            live_dir=live_dir,
            now=now,
            dry_run=dry_run,
            actor=actor,
            budget_s=budget_s,
            should_stop=should_stop,
        )
        if result.compressed:
            logger.warning(
                "transcript compression: compressed %d of %d sessions (%d -> %d bytes; see %s)",
                len(result.compressed),
                result.scanned,
                result.bytes_before,
                result.bytes_after,
                sessions_dir / COMPRESSION_LOG_NAME,
            )
            write_last_compression(sessions_dir, result, actor=actor)
        if not dry_run and result.skipped is None and not result.stopped:
            if not (should_stop is not None and should_stop()):
                try:
                    compact_bloated_rosters(
                        config_dir, live_dir=live_dir, should_stop=should_stop, now=now
                    )
                except Exception:  # noqa: BLE001 - roster compaction is advisory
                    logger.debug("transcript compression: roster compaction failed", exc_info=True)
            if not (should_stop is not None and should_stop()):
                _stamp_compression_sweep(sessions_dir, budget_exhausted=result.budget_exhausted)
        return result
    except Exception as exc:  # noqa: BLE001 — see the docstring
        logger.warning("transcript compression: pass failed: %s", exc, exc_info=True)
        return CompressionResult(errors=1, skipped=f"pass failed: {type(exc).__name__}")
    finally:
        if lock_fd is not None:
            _release_sweep_lock(lock_fd)


# ---------------------------------------------------------------------------
# Periodic hourly compression sweeps (cross-process lock + freshness stamp)
# ---------------------------------------------------------------------------


def _acquire_sweep_lock(config_dir: Path) -> int | None:
    path = Path(config_dir) / SWEEP_LOCK_NAME
    fd = os.open(
        os.fspath(path),
        os.O_CREAT | os.O_RDWR | getattr(os, "O_BINARY", 0),
        0o600,
    )
    try:
        if _flock(fd):
            return fd
        os.close(fd)
        return None
    except BaseException:
        os.close(fd)
        raise


def _release_sweep_lock(fd: int) -> None:
    _release_lock_fd(fd)


def _stamp_compression_sweep(sessions_dir: Path, *, budget_exhausted: bool) -> None:
    _write_json_atomic(
        Path(sessions_dir) / SWEEP_STATE_NAME,
        {"last_sweep_at": time.time(), "budget_exhausted": bool(budget_exhausted)},
    )


def _compression_sweep_is_fresh(sessions_dir: Path) -> bool:
    state = _read_json(Path(sessions_dir) / SWEEP_STATE_NAME)
    if not isinstance(state, dict):
        return False
    if state.get("budget_exhausted"):
        return False
    stamp = state.get("last_sweep_at")
    if isinstance(stamp, bool) or not isinstance(stamp, (int, float)):
        return False
    return 0.0 <= time.time() - float(stamp) < FRESH_SWEEP_S


class _SnapshotConfig:
    """``get_nested_value`` over the config watcher's last good ``values``."""

    def __init__(self, values: Mapping[str, Any]) -> None:
        self._values = values

    def get_nested_value(self, path: Iterable[str], default: Any = None) -> Any:
        current: Any = self._values
        for part in path:
            if not isinstance(current, Mapping) or part not in current:
                return default
            current = current[part]
        return current


def live_policy_provider(config_manager: Any, config_dir: Path) -> Callable[[], CompressionPolicy]:
    """Re-read ``session.compression.*`` via ``config_watch`` without reloading."""

    def provider() -> CompressionPolicy:
        try:
            from local_operator.config_watch import existing_watcher

            watcher = existing_watcher(config_dir)
            if watcher is not None:
                return policy_from_config(_SnapshotConfig(watcher.values))
        except Exception:  # noqa: BLE001 — fall back to the manager
            logger.debug("transcript compression: no live config snapshot", exc_info=True)
        return policy_from_config(config_manager)

    return provider


def run_compression_sweeps(
    config_dir: Path,
    policy_provider: Callable[[], CompressionPolicy],
    *,
    live_dir: Path | None,
    should_stop: Callable[[], bool],
    wait: Callable[[float], bool],
    actor: str = "periodic",
    budget_s: float = SWEEP_BUDGET_S,
) -> str:
    """Periodic hourly compression + roster compaction loop until stopped or disabled.

    Mirrors ``delegated_retention.run_sweeps``: arbitrates across concurrent
    processes with :data:`SWEEP_LOCK_NAME` and a freshness stamp
    (:data:`SWEEP_STATE_NAME`), resumes after :data:`DRAIN_RESUME_S` (5 s) while
    ``budget_exhausted=True``, and settles to :data:`STEADY_SWEEP_S` (1 h) once
    drained. Returns the reason the loop exited.
    """
    config_dir = Path(config_dir)
    sessions_dir = config_dir / "sessions"
    while not should_stop():
        policy = policy_provider()
        if not policy.enabled:
            return "disabled"
        delay = STEADY_SWEEP_S
        try:
            fd = _acquire_sweep_lock(config_dir)
        except OSError:
            logger.debug("transcript compression: sweep lock unavailable", exc_info=True)
            return "lock unavailable"
        if fd is None:
            delay = LOCK_BUSY_RETRY_S
        else:
            try:
                if not _compression_sweep_is_fresh(sessions_dir):
                    result = run_compression(
                        config_dir,
                        policy,
                        live_dir=live_dir,
                        actor=actor,
                        budget_s=budget_s,
                        should_stop=should_stop,
                    )
                    if result.compressed:
                        logger.warning(
                            "transcript compression: compressed %d of %d sessions "
                            "(%d -> %d bytes; see %s)",
                            len(result.compressed),
                            result.scanned,
                            result.bytes_before,
                            result.bytes_after,
                            sessions_dir / COMPRESSION_LOG_NAME,
                        )
                        write_last_compression(sessions_dir, result, actor=actor)
                    if not should_stop():
                        try:
                            compact_bloated_rosters(
                                config_dir, live_dir=live_dir, should_stop=should_stop
                            )
                        except Exception:  # noqa: BLE001 - advisory
                            logger.debug(
                                "transcript compression: periodic roster compaction failed",
                                exc_info=True,
                            )
                    if result.skipped is None and not result.stopped and not should_stop():
                        _stamp_compression_sweep(
                            sessions_dir, budget_exhausted=result.budget_exhausted
                        )
                    if result.budget_exhausted:
                        delay = DRAIN_RESUME_S
            except Exception:  # noqa: BLE001 — housekeeping never fails a session
                logger.warning("transcript compression: periodic sweep failed", exc_info=True)
            finally:
                _release_sweep_lock(fd)
        if wait(delay):
            return "stopped"
    return "stopped"


def restore_for_write(directory: Path, *, now: float | None = None) -> bool:
    """Turn an archived transcript back into the plain file, in place.

    Used by ``Transcript.__init__`` (stage B) BEFORE it reads rows or creates the
    file: a runtime that is about to append needs the plain file, and must not
    discover "no transcript" and start a fresh empty one over a session whose
    history is sitting in an archive beside it.

    Verified/atomic, like the compression: decode into a same-directory tmp,
    require a clean stream end, fsync, publish with ``os.replace`` (so the plain
    name never names a partial file), stamp the ARCHIVE's mtime, then unlink the
    archive, record a 24h post-restore cooldown sidecar
    (:data:`COOLDOWN_SIDECAR_NAME`, registered in ``retention._SIDECAR_NAMES`` so
    it never moves the activity clock), and drop any cache copy. ``True`` when a
    plain transcript exists afterwards; ``False`` when there is nothing to
    restore or it could not be decoded (the archive is then left exactly as it
    was).

    A quarantine left by a crashed compression is recovered first: it IS the
    plain file, parked under a dot-name, so decoding the archive beside it would
    rewrite bytes that are already on disk.
    """
    directory = Path(directory)
    _recover_quarantine(directory)
    plain = plain_path(directory)
    try:
        if plain.exists():
            return True
    except OSError:
        return False
    archive = archive_path(directory)
    if archive is None:
        return False
    codec = _codec_for(archive)
    if codec is None:
        logger.error("transcript compression: %s has an unknown archive form", archive.name)
        return False
    try:
        archive_stat = archive.stat()
    except OSError:
        return False
    tmp = directory / f".{PLAIN_FILENAME}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        _reserve(tmp)
        _decode_to_file(archive, codec, tmp)
        _fsync_file(tmp)
        os.utime(tmp, ns=(archive_stat.st_mtime_ns, archive_stat.st_mtime_ns))
        _publish(tmp, plain)
    except (OSError, ArchiveError) as exc:
        logger.error("transcript compression: cannot restore %s: %s", directory.name, exc)
        _unlink_file(tmp)
        return False
    # Every archive form goes, not only the one read: a second form would
    # otherwise shadow the restored plain file on the next read. The listing
    # sidecar goes with it — it describes a compressed form that no longer
    # exists, and the plain file is authoritative again.
    for name in ARCHIVE_FILENAMES:
        _unlink_file(directory / name)
    _unlink_file(directory / PREVIEW_SIDECAR_NAME)
    _write_json_atomic(
        directory / COOLDOWN_SIDECAR_NAME,
        {"restored_at": time.time() if now is None else float(now)},
    )
    _fsync_dir(directory)
    _drop_cache(directory)
    return True
