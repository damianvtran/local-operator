"""Immutable, witnessed projections of the canonical transcript index.

JSON remains the commit point and the derivation authority. SQLite is only an
additive read model: no WAL, repair, lazy event-loop queries or partial indexes
masquerading as TranscriptIndex.

TWO FILES PER PUBLICATION, and the split is the point:

``<token>.sqlite``
    immutable; a pure function of one derived index. It is built OUTSIDE the
    writer's publish lock because its build is the expensive part and a scan
    must not serialize every naming patch behind it.

``<token>.naming.json``
    tiny and rewritten atomically on every publish. ``naming`` is mutable
    metadata (a ``patch_naming`` can land at any time), so keeping it out of the
    companion is what lets a naming-only write reuse the companion instead of
    rewriting its multi-megabyte body — the growth this cache previously caused.

Readers materialize bounded data in the caller's worker hop and reject any
publication whose canonical identity, journal signature or selection
completeness does not hold. Unsupported caches keep the existing fallback, and
nothing here may turn a previously-ready answer into ``building``.
"""

from __future__ import annotations

import asyncio
import ctypes
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import stat
import sys
import threading
import time
import zlib
from collections import OrderedDict
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Literal, Sequence

from local_operator import procstate
from local_operator.atomic_files import atomic_write_text, discard_temp, unique_temp
from local_operator.session import open_io
from local_operator.session import transcript_index as ti
from local_operator.session.condensed_projection import (
    CondensedRunSummary,
    condensed_run_bytes,
)

#: Bumped whenever the companion's tables/semantics change. An older companion
#: is then *unsupported* (fallback), never misread.
#: 4: adds ``byte_start, byte_end`` on ``nodes``, ``condensed_runs`` table,
#:    and ``tail_facts`` byte-range pointers in ``meta``.
#: 5: 4 KiB pages, ascending ``seq INTEGER PRIMARY KEY`` on ``nodes`` with
#:    post-load ``UNIQUE`` index on ``id``, zlib-1 packed payloads, incremental
#:    CoW clone-and-append support, and ``latest.json`` prefix pointer.
SCHEMA = 5
#: Companion schema versions this build can read without rebuilding.
#: ``SCHEMA = 4`` and ``SCHEMA = 5`` have identical tables, column names/order/
#: types, ``meta`` keys, secondary indexes, and zlib payloads (only page size,
#: ``nodes`` PK ``id -> seq``, and zlib level changed). All new writes still
#: publish ``SCHEMA = 5``; reading ``4`` avoids churning untouched companions on
#: upgrade/boot.
_DEFAULT_SCHEMA = SCHEMA
_READABLE_SCHEMAS: tuple[int, ...] = (SCHEMA, 4)
#: Condensed projection version stored in companion ``meta["projection"]``.
#: Bumped whenever ``condensed_projection`` changes which rows stay visible vs
#: fold into ``collapsed_segments`` so stale companions automatically invalidate
#: and re-project instead of serving outdated collapsed spans.
#: 2: pin queued local and relayed ``tool(name="ask")`` rows inline so long
#:    collapsed tool groups split at each ask site.
#: 3: keep typed background proposals beside the conversation on reopen.
PROJECTION = 3


def _readable_schemas() -> tuple[int, ...]:
    """Readable companion schemas; narrows to ``(SCHEMA,)`` if ``SCHEMA`` is overridden."""
    if SCHEMA != _DEFAULT_SCHEMA:
        return (SCHEMA,)
    return _READABLE_SCHEMAS


#: Chunk size for SQLite ``executemany`` so background builds yield cleanly to
#: open paints on the GIL without dropping transaction throughput.
_INSERT_CHUNK = 4096
#: Smaller chunk size for tables whose rows run ``to_payload()`` + ``json.dumps``
#: + ``zlib.compress`` in Python so multi-thousand-row builds release the GIL
#: frequently instead of holding it across 4,096 compressed JSON payloads.
_PACKED_INSERT_CHUNK = 512
#: Cooperative GIL yield between full ``_exec_chunked`` batches so background
#: ``read-model-<sid>`` builds cannot monopolize CPython's GIL and starve
#: ``MainThread`` even when no conversation paint hold is active. Single-chunk
#: (small) builds never sleep.
_CHUNK_YIELD_S = 0.002

#: Maximum companion size eligible for non-CoW ``shutil.copyfile`` incremental
#: cloning when the filesystem lacks ``clonefile(2)`` / ``FICLONE``.
_COPY_FALLBACK_MAX_BYTES = 32 * 1024 * 1024

#: Linux ``FICLONE`` ioctl request code (``_IOW(0x94, 9, int)``).
_FICLONE = 0x40049409

_LATEST_FILENAME = "latest.json"
_BUILD_LOCK_FILENAME = ".build.lock"
_LIBC_CLONEFILE: Any = None
_LIBC_CLONEFILE_READY = False

#: How long a relay link thread may wait for one bounded projection. The page
#: read's own bound is 60 s and a MISSING optimization must never spend it: the
#: original rederive path is admitted immediately after this expires.
READ_MODEL_WAIT_S = 2.0

#: Publications kept per session: the referenced one plus this many predecessors.
#: Open readers hold FDs, so reclaiming a file a request already opened is safe;
#: a reader that has only a PATH re-reads the canonical head and retries.
_RETAIN_PREVIOUS = 1

#: Orphan session directories are only reclaimed when nothing in them is newer
#: than this, so a session's first publication is never swept mid-write.
_ORPHAN_GRACE_S = 3600.0

#: A writer's temp file, in both shapes a killed writer can have left:
#: the per-write names :func:`local_operator.atomic_files.unique_temp` builds now
#: (``<token>.sqlite.<pid>.<thread>.<hex>.tmp`` for the companion build,
#: ``<token>.naming.json.<pid>.<thread>.<hex>.tmp`` for the sidecar), and the
#: pid-only names earlier builds used (``<token>.<pid>.tmp``,
#: ``<token>.naming.<pid>.naming.tmp``) -- plus SQLite's ``-journal`` sibling of
#: any. The pid is the WRITER's, which is the only identity a leaked temp carries.
_WRITER_TEMP = re.compile(
    r"^[^.]+(?:\.naming)?\.(?:(?:sqlite|json)\.)?(?P<pid>\d+)(?:\.\d+\.[0-9a-f]{8})?"
    r"(?:\.naming)?\.tmp(?:-journal)?$"
)

#: Other sessions' read-model directories visited per :func:`collect` call. The
#: start rotates (:data:`_TEMP_SWEEP_CURSOR`), so every directory is reached
#: within ``ceil(dirs / this)`` publishes while one call stays a few dozen
#: ``scandir`` entries — the leak this reclaims was ~961 files over the store,
#: and none of it is urgent enough to put on a publish's critical path at once.
_TEMP_SWEEP_DIRS = 16
_TEMP_SWEEP_CURSOR = 0
#: Rotating resume index for :func:`_sweep_orphans` so stores with >64
#: read-model session directories advance across passes instead of re-checking
#: the same leading 64 entries forever.
_ORPHAN_SWEEP_CURSOR = 0

#: Slack on the pid-reuse comparison: macOS reports a start to the whole second
#: (``lstart``), so a writer that created its temp in the second it started can
#: read as "started after the file" by up to that rounding.
_PID_REUSE_SLACK_S = 2.0

logger = logging.getLogger(__name__)
# Per-process bounded background work only; no full index retained after completion.
_MIGRATIONS: dict[tuple[str, str], asyncio.Task[None]] = {}
#: Canonical identity whose companion publication already failed. Remembering it
#: is what stops an exact HIT from re-attempting a doomed build on every open.
_FAILED: dict[tuple[str, str], tuple[int, int, float]] = {}
#: (canonical identity, token, naming identity, checkpoints, naming) per session.
#: Bounded LRU of served manifests, keyed by session. The bound must be generous
#: relative to how many sessions a client polls between two polls of the SAME
#: session: a FIFO of 8 turned a 13-session sweep into a rebuild per poll (QA Q3,
#: round 3: 325-786 ms against 11-34 ms for a hit, with no write in the window),
#: because each session's entry was evicted before it could be reused.
_MANIFEST_MEMO: dict[tuple[str, str], tuple[Any, ...]] = {}
_MANIFEST_MEMO_SIZES: dict[tuple[str, str], int] = {}
_MANIFEST_MEMO_BYTES = 0
_MANIFEST_MEMO_CAP = 64
#: Byte budget for resident checkpoint manifests to keep RSS bounded when many
#: huge sessions are polled in sequence.
_MANIFEST_MEMO_MAX_BYTES = 16 * 1024 * 1024

#: Concurrent companion builds. Each one is a SQLite write plus an fsync on the
#: GIL; a burst of opens that all start one starves the refresh threads the opens
#: are actually waiting on (QA Q4: 13 opens published 2/13 and one build took
#: 34.96 s).
_MATERIALIZE_MAX = 2

#: Companion builds run on their OWN threads. On the loop's default executor they
#: queued ahead of the small `to_thread` reads a poll needs (a 13-session sweep
#: showed 70-220 ms polls whose manifest read was 0.4-3 ms), because the default
#: executor is a queue, not a priority. A per-build daemon thread keeps the two
#: off each other AND leaves nothing running once the build ends — a standing
#: pool would outlive every test that started it.
_MATERIALIZE_SLOTS = threading.BoundedSemaphore(_MATERIALIZE_MAX)

#: How long a session must be QUIET before its companion is published. A burst
#: keeps re-arming this, so nothing is published while it runs; the last
#: derivation offered wins.
_MATERIALIZE_IDLE_S = 2.0
#: Cap queued pending derivations so bursts across many distinct large sessions
#: do not pin dozens of full ``TranscriptIndex`` objects in memory waiting for
#: their idle timers.
_PENDING_MAX = 2
_PENDING: dict[
    tuple[str, str], tuple[str | Path, ti.TranscriptIndex, asyncio.AbstractEventLoop]
] = {}
_TIMERS: dict[tuple[str, str], asyncio.TimerHandle] = {}

#: How long a materialisation may wait for the session's own refresh before
#: giving up. The derivation it needs is the refresh's output, so chaining is the
#: only way a burst ever publishes; the bound keeps a slow scan from pinning the
#: queue.
_MATERIALIZE_CHAIN_S = 20.0

#: How long a materialisation may wait for the paint hold before giving up. The
#: companion is an optimisation: an open must never queue behind it, and a build
#: that cannot start promptly is dropped rather than deferred into a future poll.
_MATERIALIZE_START_S = 0.25
_MEMO_LOCK = threading.Lock()
#: In-process per-session single-flight set preventing concurrent SQLite builds
#: for the same ``(root, sid)`` from contending on disk or the GIL.
_BUILDING: set[tuple[str, str]] = set()
_TOKEN = re.compile(r"[0-9a-f]{32}\Z")
_SID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")


@dataclass(frozen=True)
class Result:
    state: str
    value: Any = None
    reason: str = ""


@dataclass(frozen=True)
class Publication:
    root: Path
    sid: str
    header: dict[str, Any]
    identity: tuple[int, int, int]
    built_at: float
    path: Path
    token: str = ""
    schema: int = field(default_factory=lambda: SCHEMA)

    @property
    def token_id(self) -> str:
        return self.token or self.path.stem.split(".")[0]

    @property
    def naming_path(self) -> Path:
        return self.path.with_suffix(".naming.json")

    @property
    def signature(self) -> tuple[int, int, float]:
        sig = self.header["sig"]
        return sig["inode"], sig["size"], sig["mtime"]


@dataclass(frozen=True)
class FrameSummary:
    """Only tail-hunt capabilities, never a complete transcript index."""

    scan: ti.ScanState
    runs: list[ti.RunRecord]
    source: tuple[int, int, float]


@dataclass(frozen=True)
class FrameSelection:
    """Bounded source records for the existing pure frame/order derivation."""

    checkpoints: list[ti.Checkpoint]
    runs: list[ti.RunRecord]
    messages: list[ti.MessageDoc]
    journal_rows: dict[str, int]
    journal_generation: str


@dataclass(frozen=True)
class FrameFacts:
    runs: list[dict[str, Any]]
    rows: dict[str, int]
    ordinals: dict[str, int]
    openers: dict[str, tuple[str, int]]
    missing_ids: list[str]
    generation: str
    source: tuple[int, int, float]
    #: The tail summary the frame path needs for its head hunt. ``None`` for the
    #: order-only projection (:func:`order_facts`), which publishes no runs: a
    #: surface that reads ``runs`` never takes that path, and a fabricated summary
    #: would be a statement about a scan this read never performed.
    summary: FrameSummary | None = None


@dataclass(frozen=True)
class TailFacts:
    """Witnessed byte-range pointers for cold-open metadata resolution."""

    frontend_checkpoint: tuple[int, int] | None
    spend: tuple[int, int] | None
    usage: tuple[int, int] | None
    selection_ranges: tuple[tuple[int, int], ...]
    selection_complete: bool
    last_shrink_offset: int | None
    covered_end: int
    covered_last_id: str
    source: tuple[int, int, float]
    is_prefix: bool
    covered_rows: int = 0
    frontend_checkpoint_seq: int | None = None
    spend_seq: int | None = None


@dataclass(frozen=True)
class CondensedWindowSelection:
    """Bounded companion selection for one condensed history page."""

    runs: list[CondensedRunSummary]
    #: Byte ranges keyed by journal ordinal ``seq`` -> ``(id, byte_start, byte_end)``.
    node_ranges: dict[int, tuple[str, int, int]]
    #: Ordinals to force-expand when ``around_id`` lands inside a collapsed span.
    pre_expand_span_ids: tuple[str, ...]
    target_seq: int | None
    cursor_seq: int | None
    has_more: bool
    has_newer: bool
    journal_generation: str
    source: tuple[int, int, float]
    is_prefix: bool
    covered_end: int
    covered_rows: int
    covered_last_id: str
    total_runs: int
    selected_positions: tuple[int, ...]
    #: Older selected runs held UNDECODED (``defer_older_runs=True`` only). When set,
    #: ``runs`` holds just the newest selected run and ``node_ranges`` only its rows;
    #: ``selected_positions``/``has_more``/``has_newer`` still describe the WHOLE
    #: selection, so a caller that never needs the older runs pays nothing for them.
    deferred_older: DeferredOlderRuns | None = None
    #: Only the newest raw run can be partial. At and above ``loaded_from``
    #: an absent ordinal really is a hole; below it we have not looked yet.
    raw_ranges: DeferredRawRanges | None = None
    #: Updated live journal signature witnessed when a ``ready`` Attempt-1 read
    #: was promoted to an append-prefix selection after a concurrent live append
    #: (eliminating a wasted ``retry=1`` full SQLite re-scan).
    live_source: tuple[int, int, float] | None = None


@dataclass(frozen=True)
class PublicationWitness:
    """Proof that a later read opens the very publication a selection came from.

    A publication is an immutable SQLite file (opened ``mode=ro&immutable=1``),
    replaced only by renaming a NEW file into place. So the same path with the
    same ``(st_dev, st_ino, st_size, st_mtime_ns)``, carrying the same journal
    signature and generation in its metadata, holds the same bytes the first read
    saw: reading it later answers exactly what reading it then would have.
    """

    pub: Publication
    path: Path
    signature: tuple[int, int, float]
    journal_generation: str
    st_dev: int
    st_ino: int
    st_size: int
    st_mtime_ns: int
    #: True when the witness belongs to an append-prefix read (journal has grown
    #: monotonically past ``signature`` on the same inode), so reopened handles
    #: verify :func:`_prefix_current` instead of strict :func:`_current`.
    is_prefix: bool = False


@dataclass(frozen=True)
class DeferredRawRanges:
    witness: PublicationWitness
    loaded_from: int
    loaded_through: int


@dataclass(frozen=True)
class DeferredOlderRuns:
    """The older runs of one tail-direction selection, not yet decoded or fetched.

    Under PK-only deferral (the default for ``defer_older_runs=True``), only
    ``older_positions`` (ascending ``condensed_runs.position`` primary keys)
    are held so the initial SQL query never touches multi-hundred-KiB older
    BLOB overflow pages; :func:`materialize_deferred_runs` and
    :func:`deferred_run_range_reader` load the required BLOBs on demand from
    the witnessed publication handle. ``rows`` is kept for legacy/test callers
    that hold ``(position, payload)`` pairs directly. ``cursor_seq`` /
    ``target_seq`` / ``display_mode`` are the selection's own, so deferred
    materialization fetches exactly what the eager path did.
    """

    witness: PublicationWitness
    rows: tuple[tuple[int, Any], ...]
    cursor_seq: int | None
    target_seq: int | None
    display_mode: str
    covered_end: int
    older_positions: tuple[int, ...] = ()

    @property
    def count(self) -> int:
        """Number of deferred older runs held back."""
        return len(self.older_positions) if self.older_positions else len(self.rows)

    def trimmed_oldest(self, drop: int) -> DeferredOlderRuns | None:
        """Return a copy dropping the ``drop`` oldest deferred runs, or ``None`` if empty."""
        if drop <= 0:
            return self
        total = self.count
        if drop >= total:
            return None
        if self.older_positions:
            return replace(self, older_positions=self.older_positions[drop:])
        return replace(self, rows=self.rows[drop:])


class DeferredWitnessLost(Exception):
    """The publication a deferred selection came from can no longer be read as-is.

    The caller must not mix it with any other publication or source: it redoes the
    whole indexed read eagerly from a fresh source stat.
    """


def _token_for(values: dict[str, Any], schema: int | None = None) -> str:
    """The content address of one canonical publication.

    DERIVED, NOT STORED. The companion is named after the derivation it describes
    (index version + journal signature + scan + generation), so publishing it
    needs NO canonical rewrite and a journal that moves mid-build simply produces
    a token the next head no longer names. That is the whole compare-and-publish:
    the writer re-reads the head before renaming, and readers only look up the
    token their own head derives.
    """
    effective_schema = SCHEMA if schema is None else schema
    sig = values["sig"]
    material = json.dumps(
        [
            effective_schema,
            values["version"],
            sig.get("inode"),
            sig.get("size"),
            sig.get("mtime"),
            values["scan"],
            values["journal_generation"],
        ],
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]


def token_for(index: ti.TranscriptIndex) -> str:
    """The derivation token an index would publish under."""
    return _token_for(
        {
            "version": ti.TRANSCRIPT_INDEX_VERSION,
            "sig": index.sig,
            "scan": index.scan.to_payload(),
            "journal_generation": index.journal_generation,
        }
    )


def _identity(st: os.stat_result) -> tuple[int, int, int]:
    return st.st_ino, st.st_size, st.st_mtime_ns


def _file_identity(path: Path) -> tuple[int, int, int, int]:
    st = os.stat(path)
    return (st.st_dev, *_identity(st))


def _directory(root: str | Path) -> Path:
    return ti._index_dir(root) / "read-models"


def _path(root: Path, sid: str, token: str) -> Path:
    if not _SID.fullmatch(sid) or not _TOKEN.fullmatch(token):
        raise ValueError("unsafe read-model identity")
    directory = _directory(root)
    path = directory / sid / f"{token}.sqlite"
    if not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError("read-model path escapes cache directory")
    return path


def _latest_path(root: Path, sid: str) -> Path:
    if not _SID.fullmatch(sid):
        raise ValueError("unsafe read-model session identity")
    directory = _directory(root)
    path = directory / sid / _LATEST_FILENAME
    if not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError("read-model path escapes cache directory")
    return path


def _read_latest(root: Path, sid: str) -> dict[str, Any] | None:
    try:
        raw = json.loads(_latest_path(root, sid).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        return None
    token = raw.get("token")
    if not isinstance(token, str) or not _TOKEN.fullmatch(token):
        return None
    if (
        type(raw.get("inode")) is not int
        or type(raw.get("size")) is not int
        or not isinstance(raw.get("mtime"), (int, float))
        or not isinstance(raw.get("generation"), str)
        or not raw.get("generation")
    ):
        return None
    return raw


def _write_latest(root: Path, sid: str, token: str, index: ti.TranscriptIndex) -> None:
    """Atomically advance ``read-models/<sid>/latest.json`` for prefix survival."""
    sig = index.sig
    inode = sig.get("inode")
    size = sig.get("size")
    mtime = sig.get("mtime")
    if (
        type(inode) is not int
        or type(size) is not int
        or not isinstance(mtime, (int, float))
        or not index.journal_generation
    ):
        return
    try:
        existing = _read_latest(root, sid)
        if (
            existing is not None
            and existing["inode"] == inode
            and existing["generation"] == index.journal_generation
            and existing["size"] > size
        ):
            # Never regress the pointer behind a newer publication on the same lineage.
            return
        payload = {
            "schema": SCHEMA,
            "token": token,
            "inode": inode,
            "size": size,
            "mtime": mtime,
            "last_id": str(sig.get("last_id") or ""),
            "generation": index.journal_generation,
            "version": ti.TRANSCRIPT_INDEX_VERSION,
            "scan": index.scan.to_payload(),
        }
        atomic_write_text(_latest_path(root, sid), json.dumps(payload, separators=(",", ":")))
    except (OSError, ValueError):
        logger.debug("read-model latest.json write failed for %s", sid, exc_info=True)


def _latest_publication(
    root: Path,
    sid: str,
    head_values: dict[str, Any],
    identity: tuple[int, int, int],
    built_at: float,
) -> Publication | None:
    """Resolve the newest surviving prefix companion via ``latest.json``."""
    latest = _read_latest(root, sid)
    if latest is None:
        return None
    if latest["generation"] != head_values.get("journal_generation"):
        return None
    head_sig = head_values.get("sig")
    if not isinstance(head_sig, dict) or head_sig.get("inode") != latest["inode"]:
        return None
    try:
        path = _path(root, sid, latest["token"])
    except ValueError:
        return None
    if not path.is_file():
        return None
    scan_payload = latest.get("scan")
    version = latest.get("version", ti.TRANSCRIPT_INDEX_VERSION)
    if not isinstance(scan_payload, dict) or version != ti.TRANSCRIPT_INDEX_VERSION:
        # Support minimal 7-key latest.json fixtures by reading scan from meta once.
        try:
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                row = db.execute("SELECT payload FROM meta LIMIT 1").fetchone()
            if row is None:
                return None
            meta = json.loads(row[0])
            if (
                meta.get("schema") != SCHEMA
                or meta.get("publication_id") != latest["token"]
                or meta.get("version") != ti.TRANSCRIPT_INDEX_VERSION
                or not isinstance(meta.get("scan"), dict)
            ):
                return None
            scan_payload = meta["scan"]
        except (OSError, sqlite3.Error, ValueError, TypeError):
            return None
    pub_header = {
        "version": ti.TRANSCRIPT_INDEX_VERSION,
        "sig": {
            "inode": latest["inode"],
            "size": latest["size"],
            "mtime": latest["mtime"],
            "last_id": str(latest.get("last_id") or ""),
        },
        "scan": scan_payload,
        "journal_generation": latest["generation"],
    }
    pub = Publication(
        root, sid, pub_header, identity, built_at, path, latest["token"], schema=SCHEMA
    )
    live = _journal_signature(root, sid)
    if _extends(pub, live):
        return pub
    return None


def header(
    root: str | Path,
    sid: str,
    *,
    stale_ok: bool = False,
    prefix_ok: bool = False,
) -> Result:
    """Read only the ordered head, binding built_at and token to the same FD.

    ``stale_ok`` accepts a document whose journal has moved. Default callers get
    ``stale`` because serving a previous derivation is exactly what the manifest
    must not do; the ONE caller that passes it wants the publication's own naming
    sidecar, which is still the newest naming for those turns (see
    ``naming_for_root``).

    ``prefix_ok`` falls back to ``read-models/<sid>/latest.json`` when the head's
    exact ``<token>.sqlite`` is absent and the live journal extends the latest
    published companion on the same ``(inode, journal_generation)``.
    """
    if not _SID.fullmatch(sid):
        return Result("unsupported")
    try:
        with ti.index_path(root, sid).open("rb") as handle:
            st = os.fstat(handle.fileno())
            text = handle.read(ti._RESUME_HEAD_BYTES).decode("utf-8", errors="ignore")
        decoder = json.JSONDecoder()
        cursor = 1
        values = {}
        if not text.startswith("{"):
            return Result("unsupported")
        for expected in ti._HEAD_KEYS:
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            key, cursor = decoder.raw_decode(text, cursor)
            if key != expected:
                return Result("unsupported")
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            if text[cursor] != ":":
                return Result("corrupt")
            cursor += 1
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            values[key], cursor = decoder.raw_decode(text, cursor)
            if expected != ti._HEAD_KEYS[-1]:
                while cursor < len(text) and text[cursor].isspace():
                    cursor += 1
                if text[cursor] != ",":
                    return Result("corrupt")
                cursor += 1
        if values["version"] != ti.TRANSCRIPT_INDEX_VERSION:
            return Result("unsupported")
        token = ""
        path: Path | None = None
        pub_schema = SCHEMA
        try:
            for candidate_schema in _readable_schemas():
                candidate_token = _token_for(values, schema=candidate_schema)
                candidate_path = _path(Path(root), sid, candidate_token)
                if candidate_path.is_file():
                    token = candidate_token
                    path = candidate_path
                    pub_schema = candidate_schema
                    break
        except (TypeError, ValueError, KeyError):
            return Result("corrupt")
        if path is None:
            if prefix_ok:
                fallback = _latest_publication(Path(root), sid, values, _identity(st), st.st_mtime)
                if fallback is not None:
                    return Result("stale", fallback)
            # No companion for THIS derivation: the caller takes base's path.
            return Result("missing")
        publication = Publication(
            Path(root), sid, values, _identity(st), st.st_mtime, path, token, schema=pub_schema
        )
        # THE JOURNAL ITSELF IS WITNESSED HERE (round-3 N1). The cached document
        # and its companion describe the scan they were built from; an append
        # moves neither of those two files, so a manifest served on their word
        # alone answered `ready N` forever while the journal had grown. One stat
        # of the journal is the difference between "this projection is the
        # current derivation" and "this projection is old but internally
        # consistent", and it is the same signature the derivation token uses.
        sig = publication.signature
        if (
            type(sig[0]) is not int
            or type(sig[1]) is not int
            or not isinstance(sig[2], (int, float))
        ):
            return Result("corrupt")
        live = _journal_signature(Path(root), sid)
        if live is not None and live != sig:
            # A moved journal makes this a PREVIOUS derivation: the caller takes
            # base's refresh path (which is what makes the append visible at all).
            return Result("stale", publication)
        return Result("ready", publication)
    except FileNotFoundError:
        return Result("missing")
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return Result("unsupported")


def _journal_signature(root: Path, sid: str) -> tuple[int, int, float] | None:
    """The live journal's signature, or ``None`` when there is no journal."""
    st = ti._stat_or_none(ti._journal_path(root, sid))
    if st is None:
        return None
    return (st.st_ino, st.st_size, st.st_mtime)


def _current(pub: Publication) -> bool:
    try:
        return _identity(
            ti.index_path(pub.root, pub.sid).stat()
        ) == pub.identity and ti._sig_matches(
            pub.header["sig"], ti._journal_path(pub.root, pub.sid).stat()
        )
    except OSError:
        return False


def failed(root: str | Path, sid: str, source: tuple[int, int, float] | None) -> bool:
    """Whether THIS source already failed to publish a companion.

    Keyed on the JOURNAL's signature, not on the cached document's identity: the
    failure path rewrites the document, so a document identity is stale by the
    next open and the old key retried forever (round-2 R3). The negative entry is
    honoured until the source itself moves.
    """
    if source is None:
        return False
    return _FAILED.get((str(root), sid)) == source


def _extends(pub: Publication, live: tuple[int, int, float] | None) -> bool:
    """Whether the live journal is THIS publication's journal plus appended rows.

    THE APPEND-PREFIX RULE (ADR ``docs/design/transcript-index-off-process.md``,
    step 2). A journal is append-only between compactions, and a compaction
    swaps the file in with ``os.replace`` -- a NEW inode. So a journal on the
    same inode that has only grown still holds, byte for byte, the rows this
    publication was derived from, and every fact the companion states about
    THOSE rows (their ordinal, their containing run's first row, its opening
    user) is still true: an append can add rows and runs after them, never
    renumber or regroup them.

    "Only grown" is checked with the same proof the refresh ladder uses before
    it increments (``refresh_index``'s ``_verify_tail``): the LAST row the scan
    covered must still end exactly at the recorded offset and still carry the
    recorded id. That is all it proves. An in-place rewrite that moves or
    replaces that last covered row fails it and the caller takes base's refresh
    path; a same-length rewrite of an EARLIER covered row is not detected here
    (QA round 1, Q2) -- nor by base's incremental refresh, which trusts the
    same check. No writer rewrites journal bytes in place (compaction swaps
    the inode via ``os.replace``), so the rule assumes append-only.
    Cost: one bounded backward read of a single row (``_TAIL_VERIFY_LIMIT``), on
    the caller's worker hop.
    """
    sig = pub.signature
    if live is None or live[0] != sig[0] or live[1] <= sig[1]:
        return False
    scan = pub.header.get("scan")
    end = scan.get("offset") if isinstance(scan, dict) else None
    if type(end) is not int or end != sig[1]:
        return False
    last_id = pub.header["sig"].get("last_id")
    return ti._verify_tail(ti._journal_path(pub.root, pub.sid), end, str(last_id or ""))


def _prefix_current(pub: Publication) -> bool:
    """``_current`` for a publication served under the append-prefix rule.

    The head document must still be the one resolved (no publish landed
    mid-read), and the journal must still be the same inode, longer than the
    publication's coverage. Its exact size/mtime are expected to move: that is
    a live session writing, which this rule exists to tolerate.
    """
    try:
        if _identity(ti.index_path(pub.root, pub.sid).stat()) != pub.identity:
            return False
        st = ti._journal_path(pub.root, pub.sid).stat()
    except OSError:
        return False
    sig = pub.signature
    return st.st_ino == sig[0] and st.st_size > sig[1]


def remember_failure(root: str | Path, sid: str, source: tuple[int, int, float] | None) -> None:
    """Remember ONE failed source per session, bounded across sessions."""
    if source is None:
        return
    key = (str(root), sid)
    if key not in _FAILED and len(_FAILED) >= 32:
        _FAILED.pop(next(iter(_FAILED)))
    _FAILED[key] = source


def source_of(index: ti.TranscriptIndex) -> tuple[int, int, float]:
    """The journal witness an index was derived from."""
    return (
        int(index.sig.get("inode", 0)),
        int(index.sig.get("size", 0)),
        float(index.sig.get("mtime", 0.0)),
    )


@contextmanager
def _try_build_flock(session_dir: Path) -> Iterator[bool]:
    """Non-blocking cross-process advisory lock on ``read-models/<sid>/.build.lock``.

    Prevents ``lop serve``, ``mobile.service``, and a runtime from building the
    same 191k-row SQLite companion concurrently. Leaves the tiny lock file in
    place (files only; never ``rmdir``/``rmtree``) to avoid unlink inode races.
    """
    lock_path = session_dir / _BUILD_LOCK_FILENAME
    handle = None
    try:
        try:
            import fcntl as _fcntl
        except ImportError:  # pragma: no cover - Windows only
            _fcntl = None  # type: ignore[assignment]
        if _fcntl is not None:
            try:
                handle = lock_path.open("a")
            except OSError:
                yield True
                return
            try:
                _fcntl.flock(handle.fileno(), _fcntl.LOCK_EX | _fcntl.LOCK_NB)
            except OSError:
                yield False
                return
            yield True
            return
        try:
            import msvcrt as _msvcrt
        except ImportError:  # pragma: no cover - exotic platforms
            _msvcrt = None  # type: ignore[assignment]
        locking = getattr(_msvcrt, "locking", None) if _msvcrt is not None else None
        if _msvcrt is not None and locking is not None:  # pragma: no cover - Windows only
            try:
                handle = lock_path.open("a")
                handle.seek(0)
                locking(handle.fileno(), getattr(_msvcrt, "LK_NBLCK", 2), 1)
            except OSError:
                yield False
                return
        yield True
    finally:
        if handle is not None:
            handle.close()


def _darwin_clonefile() -> Any:
    global _LIBC_CLONEFILE, _LIBC_CLONEFILE_READY
    if not _LIBC_CLONEFILE_READY:
        _LIBC_CLONEFILE_READY = True
        if sys.platform == "darwin":
            try:
                libc = ctypes.CDLL(None, use_errno=True)
                fn = libc.clonefile
                fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
                fn.restype = ctypes.c_int
                _LIBC_CLONEFILE = fn
            except (OSError, AttributeError):
                _LIBC_CLONEFILE = None
    return _LIBC_CLONEFILE


def _clone_file(src: Path, dst: Path, *, allow_copy: bool) -> bool:
    """Clone ``src`` into non-existent ``dst`` via CoW if available, else bounded copy."""
    if sys.platform == "darwin":
        fn = _darwin_clonefile()
        if fn is not None:
            try:
                if fn(os.fsencode(src), os.fsencode(dst), 0) == 0:
                    return True
            except OSError:
                pass
    elif sys.platform.startswith("linux"):  # pragma: no cover - Linux only
        try:
            import fcntl as _fcntl

            with src.open("rb") as src_f, dst.open("wb") as dst_f:
                _fcntl.ioctl(dst_f.fileno(), _FICLONE, src_f.fileno())
            return True
        except OSError:
            # Remove the 0-byte placeholder created by ``dst.open("wb")`` so
            # ``allow_copy=False`` callers never see a stray empty file.
            discard_temp(dst)
    if allow_copy:
        try:
            shutil.copyfile(src, dst)
            return True
        except OSError:
            return False
    return False


def _exec_chunked(
    db: sqlite3.Connection,
    sql: str,
    rows: Iterable[tuple[Any, ...]],
    yield_to: Callable[[], None],
    *,
    chunk_size: int = _INSERT_CHUNK,
) -> None:
    """Execute ``executemany`` in bounded chunks, yielding the GIL between chunks."""
    batch: list[tuple[Any, ...]] = []
    chunks = 0
    for row in rows:
        batch.append(row)
        if len(batch) >= chunk_size:
            db.executemany(sql, batch)
            batch.clear()
            chunks += 1
            yield_to()
            if _CHUNK_YIELD_S > 0:
                time.sleep(_CHUNK_YIELD_S)
    if batch:
        db.executemany(sql, batch)
        if chunks > 0:
            yield_to()


def _apply_temp_build_pragmas(db: sqlite3.Connection, *, fresh: bool) -> None:
    # Private temp file fsynced before atomic temp.replace(path), so temp
    # rollback journaling is unnecessary overhead during build.
    if fresh:
        db.execute("PRAGMA page_size=4096")
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("PRAGMA locking_mode=EXCLUSIVE")
    db.execute("PRAGMA temp_store=MEMORY")
    db.execute("PRAGMA cache_size=-32768")


def _ordered_journal_rows(index: ti.TranscriptIndex) -> Iterable[tuple[str, int]]:
    """Yield ``(row_id, seq)`` in strictly ascending ``seq`` order for sequential PK inserts."""
    items = index.journal_rows.items()
    prev = -1
    ordered = True
    for _row_id, seq in items:
        if seq <= prev:
            ordered = False
            break
        prev = seq
    if ordered:
        return items
    return sorted(items, key=lambda kv: kv[1])


def _fresh_build(
    temp: Path,
    index: ti.TranscriptIndex,
    meta: dict[str, Any],
    yield_to: Callable[[], None],
) -> None:
    """Build a brand-new ``SCHEMA = 5`` companion into ``temp``."""
    with closing(sqlite3.connect(temp)) as db:
        _apply_temp_build_pragmas(db, fresh=True)
        db.executescript("""
            CREATE TABLE meta(payload TEXT NOT NULL);
            -- Ascending INTEGER PRIMARY KEY on seq makes 191k node inserts
            -- strictly sequential B-tree appends; nodes_id UNIQUE is built once
            -- after bulk load.
            CREATE TABLE nodes(id TEXT NOT NULL, seq INTEGER PRIMARY KEY,
                               role TEXT, injected INTEGER,
                               byte_start INTEGER NOT NULL,
                               byte_end INTEGER NOT NULL);
            CREATE TABLE runs(position INTEGER PRIMARY KEY, first_seq INTEGER, last_seq INTEGER,
                              payload BLOB NOT NULL);
            CREATE TABLE condensed_runs(position INTEGER PRIMARY KEY,
                                        first_seq INTEGER NOT NULL,
                                        last_seq INTEGER NOT NULL,
                                        payload BLOB NOT NULL);
            CREATE TABLE checkpoints(position INTEGER PRIMARY KEY, id TEXT, seq INTEGER,
                                     payload BLOB NOT NULL);
        """)
        db.execute("INSERT INTO meta VALUES (?)", (json.dumps(meta, separators=(",", ":")),))
        # Only the rows the opener proof can consult carry a role: a genuine
        # user or assistant doc, never a tool body or an injected doc.
        roles = {
            m.id: (m.role, int(m.injected))
            for m in index.messages
            if m.role in ("user", "assistant")
        }
        ranges = index.journal_ranges
        _exec_chunked(
            db,
            "INSERT INTO nodes VALUES (?,?,?,?,?,?)",
            (
                (
                    row_id,
                    seq,
                    *(roles.get(row_id) or (None, None)),
                    ranges[row_id][0],
                    ranges[row_id][1],
                )
                for row_id, seq in _ordered_journal_rows(index)
                if row_id in ranges
            ),
            yield_to,
        )
        _exec_chunked(
            db,
            "INSERT INTO runs VALUES (?,?,?,?)",
            (
                (n, r.first_seq, r.last_seq, _packed(r.to_payload()))
                for n, r in enumerate(index.runs)
            ),
            yield_to,
            chunk_size=_PACKED_INSERT_CHUNK,
        )
        _exec_chunked(
            db,
            "INSERT INTO condensed_runs VALUES (?,?,?,?)",
            (
                (n, cr.first_seq, cr.last_seq, _packed(cr.to_payload()))
                for n, cr in enumerate(index.condensed_runs)
            ),
            yield_to,
            chunk_size=_PACKED_INSERT_CHUNK,
        )
        _exec_chunked(
            db,
            "INSERT INTO checkpoints VALUES (?,?,?,?)",
            ((n, c.id, c.seq, _packed(c.to_payload())) for n, c in enumerate(index.checkpoints)),
            yield_to,
            chunk_size=_PACKED_INSERT_CHUNK,
        )
        yield_to()
        # Create all secondary indexes AFTER bulk load for sequential B-tree builds.
        db.execute("CREATE UNIQUE INDEX nodes_id ON nodes(id)")
        yield_to()
        db.execute("CREATE INDEX runs_first ON runs(first_seq)")
        db.execute("CREATE INDEX condensed_runs_first ON condensed_runs(first_seq)")
        db.execute("CREATE INDEX condensed_runs_last ON condensed_runs(last_seq)")
        db.execute("CREATE INDEX checkpoints_id ON checkpoints(id, position)")
        db.commit()


def _find_incremental_base(
    root: Path, sid: str, target_token: str, index: ti.TranscriptIndex
) -> tuple[Path, int | None] | None:
    """Return ``(prev_sqlite_path, known_prev_rows)`` for the newest compatible companion."""
    sig_inode = index.sig.get("inode")
    sig_size = index.sig.get("size")
    if type(sig_inode) is not int or type(sig_size) is not int or not index.journal_generation:
        return None
    latest = _read_latest(root, sid)
    if (
        latest is not None
        and latest["token"] != target_token
        and latest["inode"] == sig_inode
        and latest["generation"] == index.journal_generation
        and 0 < latest["size"] <= sig_size
    ):
        try:
            cand = _path(root, sid, latest["token"])
            if cand.is_file():
                scan = latest.get("scan")
                prev_rows = int(scan["rows"]) if isinstance(scan, dict) and "rows" in scan else None
                return cand, prev_rows
        except (ValueError, TypeError, OSError):
            pass
    session_dir = _directory(root) / sid
    try:
        candidates = sorted(
            (
                p
                for p in session_dir.iterdir()
                if p.suffix == ".sqlite" and p.stem != target_token and _TOKEN.fullmatch(p.stem)
            ),
            key=lambda p: p.stat().st_mtime_ns,
            reverse=True,
        )[:4]
    except OSError:
        return None
    for cand in candidates:
        try:
            with closing(sqlite3.connect(cand.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                row = db.execute("SELECT payload FROM meta LIMIT 1").fetchone()
            if row is None:
                continue
            pmeta = json.loads(row[0])
            psig = pmeta.get("sig")
            pscan = pmeta.get("scan")
            if (
                pmeta.get("schema") == SCHEMA
                and pmeta.get("projection") == PROJECTION
                and pmeta.get("coverage_complete") is True
                and pmeta.get("journal_generation") == index.journal_generation
                and isinstance(psig, dict)
                and psig.get("inode") == sig_inode
                and type(psig.get("size")) is int
                and 0 < psig["size"] <= sig_size
                and isinstance(pscan, dict)
                and type(pscan.get("rows")) is int
            ):
                return cand, int(pscan["rows"])
        except (OSError, sqlite3.Error, ValueError, TypeError):
            continue
    return None


def _update_suffix_table(
    db: sqlite3.Connection,
    table: str,
    seq_col: str,
    items: list[Any],
    floor_seq: int,
    insert_sql: str,
    encode: Callable[[int, Any], tuple[Any, ...]],
    yield_to: Callable[[], None],
) -> None:
    """Replace only the divergent tail of a position-indexed companion table."""
    total = len(items)
    cut = total
    existing_rows = 0
    for pos, row_seq, blob in db.execute(
        f"SELECT position, {seq_col}, payload FROM {table} ORDER BY position DESC"
    ):
        existing_rows += 1
        pos_i = int(pos)
        if pos_i >= total:
            cut = min(cut, pos_i)
            continue
        if _unpacked(blob) != items[pos_i].to_payload():
            cut = min(cut, pos_i)
            continue
        if row_seq is not None and int(row_seq) >= floor_seq:
            continue
        break
    if existing_rows == 0:
        cut = 0
    else:
        # Handle growth where every prior row matched identically.
        max_row = db.execute(f"SELECT MAX(position) FROM {table}").fetchone()
        prev_len = (int(max_row[0]) + 1) if (max_row is not None and max_row[0] is not None) else 0
        cut = min(cut, prev_len)
    db.execute(f"DELETE FROM {table} WHERE position >= ?", (cut,))
    if cut < total:
        _exec_chunked(
            db,
            insert_sql,
            (encode(n, items[n]) for n in range(cut, total)),
            yield_to,
            chunk_size=_PACKED_INSERT_CHUNK,
        )


def _try_incremental_build(
    root: Path,
    sid: str,
    target_token: str,
    temp: Path,
    index: ti.TranscriptIndex,
    meta: dict[str, Any],
    yield_to: Callable[[], None],
) -> bool:
    """Clone the prior companion via CoW and apply only O(suffix) changes."""
    facts = index.source_projection_facts
    if len(facts) != index.scan.rows:
        return False
    found = _find_incremental_base(root, sid, target_token, index)
    if found is None:
        return False
    base_path, known_prev_rows = found
    try:
        base_size = base_path.stat().st_size
    except OSError:
        return False
    new_rows = index.scan.rows
    allow_copy = False
    if base_size < _COPY_FALLBACK_MAX_BYTES:
        if known_prev_rows is None:
            allow_copy = True
        else:
            delta_rows = max(0, new_rows - known_prev_rows)
            allow_copy = delta_rows <= max(4096, known_prev_rows // 20)
    if not _clone_file(base_path, temp, allow_copy=allow_copy):
        return False
    try:
        with closing(sqlite3.connect(temp)) as db:
            _apply_temp_build_pragmas(db, fresh=False)
            rows = db.execute("SELECT payload FROM meta LIMIT 2").fetchall()
            if len(rows) != 1:
                return False
            prev_meta = json.loads(rows[0][0])
            prev_sig = prev_meta.get("sig")
            prev_scan = prev_meta.get("scan")
            if (
                prev_meta.get("schema") != SCHEMA
                or prev_meta.get("projection") != PROJECTION
                or prev_meta.get("coverage_complete") is not True
                or prev_meta.get("journal_generation") != index.journal_generation
                or not isinstance(prev_sig, dict)
                or prev_sig.get("inode") != index.sig.get("inode")
                or type(prev_sig.get("size")) is not int
                or not (0 < prev_sig["size"] <= int(index.sig.get("size", 0)))
                or not isinstance(prev_scan, dict)
                or type(prev_scan.get("rows")) is not int
            ):
                return False
            prev_rows = int(prev_scan["rows"])
            if prev_rows <= 0 or prev_rows > new_rows:
                return False
            # Verify the boundary row at prev_rows - 1 matches the cloned DB so
            # we never extend an incompatible or mutated prefix.
            prev_last_id = str(prev_sig.get("last_id") or "")
            if prev_last_id:
                last_fact = facts[prev_rows - 1]
                if last_fact.get("id") != prev_last_id:
                    return False
                db_last = db.execute(
                    "SELECT id, byte_start, byte_end FROM nodes WHERE seq=?",
                    (prev_rows - 1,),
                ).fetchone()
                if (
                    db_last is None
                    or db_last[0] != prev_last_id
                    or int(db_last[2]) != prev_sig["size"]
                ):
                    return False
                if index.journal_rows.get(prev_last_id) == prev_rows - 1:
                    span = index.journal_ranges.get(prev_last_id)
                    if span is None or (int(db_last[1]), int(db_last[2])) != (span[0], span[1]):
                        return False
            else:
                return False

            prev_window = prev_scan.get("window")
            prev_window_rows = (
                int(prev_window["rows"])
                if isinstance(prev_window, dict) and type(prev_window.get("rows")) is int
                else 0
            )
            cut_seq = prev_rows
            db.execute("DELETE FROM nodes WHERE seq >= ?", (cut_seq,))
            if cut_seq < new_rows:
                # Collect roles for suffix rows only (walk messages backwards: O(suffix)).
                suffix_roles: dict[str, tuple[str, int]] = {}
                for msg in reversed(index.messages):
                    if msg.seq < cut_seq:
                        break
                    if msg.role in ("user", "assistant"):
                        suffix_roles[msg.id] = (msg.role, int(msg.injected))
                j_rows = index.journal_rows
                j_ranges = index.journal_ranges
                new_node_rows: list[tuple[Any, ...]] = []
                dup_ids: list[str] = []
                for fact in facts[cut_seq:]:
                    row_id = fact.get("id")
                    seq = fact.get("seq")
                    if (
                        isinstance(row_id, str)
                        and row_id
                        and type(seq) is int
                        and j_rows.get(row_id) == seq
                        and row_id in j_ranges
                    ):
                        span = j_ranges[row_id]
                        role, injected = suffix_roles.get(row_id) or (None, None)
                        new_node_rows.append((row_id, seq, role, injected, span[0], span[1]))
                        dup_ids.append(row_id)
                # Remove any earlier occurrence of duplicate IDs superseded by the suffix.
                for start in range(0, len(dup_ids), 128):
                    chunk = dup_ids[start : start + 128]
                    slots = ",".join("?" for _ in chunk)
                    db.execute(f"DELETE FROM nodes WHERE id IN ({slots})", chunk)
                _exec_chunked(
                    db,
                    "INSERT INTO nodes VALUES (?,?,?,?,?,?)",
                    new_node_rows,
                    yield_to,
                )

            floor_seq = min(cut_seq, prev_window_rows)
            _update_suffix_table(
                db,
                "runs",
                "last_seq",
                index.runs,
                floor_seq,
                "INSERT INTO runs VALUES (?,?,?,?)",
                lambda n, r: (n, r.first_seq, r.last_seq, _packed(r.to_payload())),
                yield_to,
            )
            _update_suffix_table(
                db,
                "condensed_runs",
                "last_seq",
                index.condensed_runs,
                floor_seq,
                "INSERT INTO condensed_runs VALUES (?,?,?,?)",
                lambda n, cr: (n, cr.first_seq, cr.last_seq, _packed(cr.to_payload())),
                yield_to,
            )
            _update_suffix_table(
                db,
                "checkpoints",
                "seq",
                index.checkpoints,
                floor_seq,
                "INSERT INTO checkpoints VALUES (?,?,?,?)",
                lambda n, c: (n, c.id, c.seq, _packed(c.to_payload())),
                yield_to,
            )
            db.execute("DELETE FROM meta")
            db.execute("INSERT INTO meta VALUES (?)", (json.dumps(meta, separators=(",", ":")),))
            db.commit()
        return True
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, IndexError):
        return False


def publish(root: str | Path, sid: str, index: ti.TranscriptIndex) -> str | None:
    """Build one immutable companion for this derivation, if it is still current.

    CALLED FROM A BACKGROUND PASS, never from the canonical write. Uses:
    - per-session single-flight ``_BUILDING`` plus non-blocking cross-process
      advisory ``flock`` on ``read-models/<sid>/.build.lock``;
    - incremental APFS ``clonefile(2)`` / Linux ``FICLONE`` clone-and-append
      when a prior companion on the same ``(inode, journal_generation)`` exists;
    - fast bulk build with ascending ``seq INTEGER PRIMARY KEY``, post-load
      secondary indexes, zlib-1 payloads, and chunked yields to open paints;
    - prefix survival: if the head moved to a newer append on the same
      ``(inode, journal_generation)`` mid-build, still publish ``<token>.sqlite``
      and advance ``latest.json`` instead of throwing away a completed build.

    Returns the token published, or ``None`` when another build owns this
    session or the journal changed lineage mid-build.
    """
    values = {
        "version": ti.TRANSCRIPT_INDEX_VERSION,
        "sig": index.sig,
        "scan": index.scan.to_payload(),
        "journal_generation": index.journal_generation,
    }
    if index.coverage.get("complete") is not True or not index.journal_generation:
        raise ValueError("incomplete index projection")
    root_path = Path(root)
    token = _token_for(values)
    path = _path(root_path, sid, token)
    if path.is_file():
        _write_latest(root_path, sid, token, index)
        return token  # already published for this exact derivation
    build_key = ti._key(root, sid)
    with _MEMO_LOCK:
        if build_key in _BUILDING:
            return None
        _BUILDING.add(build_key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _try_build_flock(path.parent) as locked:
            if not locked:
                return None
            if path.is_file():
                _write_latest(root_path, sid, token, index)
                return token
            temp = unique_temp(path)
            meta = {
                "schema": SCHEMA,
                "projection": PROJECTION,
                "publication_id": token,
                **values,
                "checkpoint_count": len(index.checkpoints),
                "run_count": len(index.runs),
                "last_run": len(index.runs) - 1,
                "condensed_run_count": len(index.condensed_runs),
                "tail_facts": index.tail_facts,
                "coverage_complete": True,
            }
            yield_to = ti.yield_to_any_open()
            try:
                if not _try_incremental_build(root_path, sid, token, temp, index, meta, yield_to):
                    discard_temp(temp)
                    _fresh_build(temp, index, meta, yield_to)
                # fsync THE FILE WE WROTE, through a descriptor opened for writing: a
                # read-only handle's fsync is EINVAL/EBADF on Windows, and this ran there
                # inside a bare ``except OSError`` once already.
                fd = os.open(temp, os.O_RDWR)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
                if _head_token(root, sid) != token:
                    # Keep the finished build as a valid prefix when the live
                    # journal only appended on the same (inode, generation).
                    live = _journal_signature(root_path, sid)
                    head_info = ti._read_resume_head(root, sid)
                    head_gen = head_info[2] if head_info is not None else None
                    sig_inode = index.sig.get("inode")
                    sig_size = index.sig.get("size")
                    same_lineage = (
                        live is not None
                        and type(sig_inode) is int
                        and type(sig_size) is int
                        and live[0] == sig_inode
                        and live[1] >= sig_size
                        and (head_gen is None or head_gen == index.journal_generation)
                    )
                    if not same_lineage:
                        return None
                temp.replace(path)
                _fsync_directory(path.parent)
                _write_latest(root_path, sid, token, index)
            finally:
                temp.unlink(missing_ok=True)
                # SQLite's rollback journal is a SIBLING (``<temp>-journal``) that the
                # connection deletes only on a clean commit/close; a build that raised
                # mid-transaction on some platforms, or whose temp was replaced away,
                # left it behind with nothing else ever naming it.
                Path(f"{temp}-journal").unlink(missing_ok=True)
        return token
    finally:
        with _MEMO_LOCK:
            _BUILDING.discard(build_key)


def _rearm(root: str | Path, sid: str, index: ti.TranscriptIndex) -> None:
    """Compatibility shim: a re-offer goes through the coalescing hook."""
    schedule_materialize(root, sid, index)


def _arm(key: tuple[str, str], sid: str, loop: asyncio.AbstractEventLoop) -> None:
    """Arm the single idle timer this session owns, replacing any previous one."""
    previous = _TIMERS.pop(key, None)
    if previous is not None:
        previous.cancel()
    try:
        _TIMERS[key] = loop.call_later(_MATERIALIZE_IDLE_S, lambda: _publish_when_idle(key, sid))
    except RuntimeError:  # the loop closed between the read and the arm
        _PENDING.pop(key, None)


def _queue_pending(
    key: tuple[str, str],
    entry: tuple[str | Path, ti.TranscriptIndex, asyncio.AbstractEventLoop],
) -> None:
    """Insert/refresh ``key`` in ``_PENDING`` and drop oldest entries past ``_PENDING_MAX``."""
    _PENDING.pop(key, None)
    _PENDING[key] = entry
    while len(_PENDING) > _PENDING_MAX:
        evicted_key = next(iter(_PENDING))
        _PENDING.pop(evicted_key, None)
        handle = _TIMERS.pop(evicted_key, None)
        if handle is not None:
            handle.cancel()


def _publish_when_idle(key: tuple[str, str], sid: str) -> None:
    """Publish the session's pending derivation once it is quiet — never in a burst.

    THE BURST RULE. While the session has a refresh in flight, or every build slot
    is taken, the pending derivation goes back for ONE more quiet period (one
    timer, coalesced). Only a quiet session with a free slot builds, and the build
    runs on its own short-lived daemon thread so it never queues ahead of the small
    reads a poll needs.
    """
    _TIMERS.pop(key, None)
    entry = _PENDING.pop(key, None)
    if entry is None:
        return
    root, index, loop = entry
    # A companion may have landed while this timer waited (the cold half of the
    # same open publishes one, and the warm half then uses it). This guard is
    # DEFENCE IN DEPTH, not a saving: ``publish`` already returns at its own
    # "already published for this exact derivation" check, so the call it skips
    # costs a token key over the derivation plus one ``stat`` — measured by review
    # round 6 at 6-7 ms and scale-invariant — never a rewrite of the document. The
    # state is still re-read here rather than trusted from the arm, because the
    # arming decision was made when the state was different, and a future publish
    # path that builds before checking would inherit that stale decision.
    if _companion_exists(root, sid, index):
        return
    with _MEMO_LOCK:
        already_building = key in _BUILDING
    # Defer background ``read-model-<sid>`` builds while any conversation open
    # or startup paint hold is young -- or an interactive open happened within
    # ``transcript_index._INTERACTIVE_WINDOW_S`` -- so ``json.dumps``/``zlib``/
    # SQLite writes never contend for the GIL with first-frame painting.
    # ``_arm`` re-fires once the hold clears (or passes ``_YIELD_HOLD_STALE_S``;
    # the interactive window is much shorter and bounded on its own).
    if (
        already_building
        or key in ti._IN_FLIGHT
        or ti._young_hold_besides(None)
        or ti.interactive_open_recent()
        or not _MATERIALIZE_SLOTS.acquire(blocking=False)
    ):
        _queue_pending(key, entry)
        _arm(key, sid, loop)
        return
    future: asyncio.Future[None] = loop.create_future()

    def run_build() -> None:
        try:
            publish(root, sid, index)
        except (OSError, ValueError, sqlite3.Error):
            remember_failure(root, sid, source_of(index))
            logger.debug("read-model publication unavailable for %s", sid, exc_info=True)
        finally:
            _MATERIALIZE_SLOTS.release()
            try:
                loop.call_soon_threadsafe(
                    lambda: None if future.done() else future.set_result(None)
                )
            except RuntimeError:
                pass

    threading.Thread(target=run_build, name=f"read-model-{sid}", daemon=True).start()


async def _await_future(future: asyncio.Future[None]) -> None:
    """Await a build's completion future (shielded so cancellation leaves it be)."""
    await asyncio.shield(future)


def _fsync_directory(directory: Path) -> None:
    """Durability hint for the rename itself; unsupported on Windows."""
    if os.name != "posix":
        return
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover - filesystems that refuse directory sync
        pass
    finally:
        os.close(fd)


def _head_token(root: str | Path, sid: str) -> str | None:
    """The token the canonical head currently derives, without opening the DB."""
    head = ti._read_resume_head(root, sid)
    if head is None:
        return None
    sig, scan, generation, _size = head
    return _token_for(
        {
            "version": ti.TRANSCRIPT_INDEX_VERSION,
            "sig": sig,
            "scan": scan.to_payload(),
            "journal_generation": generation,
        }
    )


def _packed(payload: dict[str, Any]) -> bytes:
    """One record payload, zlib-1 compressed.

    The companion held 69% of the index's bytes before this: records were stored
    as plain JSON text, and these payloads are highly repetitive
    (``"settled":true,"complete":true,...``). Level 1 keeps the companion well
    under half of the index while cutting build CPU 4-6x vs level 6.
    """
    return zlib.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), 1)


_RUST_FROM_JSON: Callable[[bytes | str], Any] | Literal[False] | None = None


def _get_rust_from_json() -> Callable[[bytes | str], Any] | None:
    """Lazily import ``pydantic_core.from_json`` without touching the CLI import graph."""
    global _RUST_FROM_JSON
    if _RUST_FROM_JSON is None:
        try:
            from pydantic_core import from_json as _pc_from_json

            _RUST_FROM_JSON = _pc_from_json
        except ImportError:
            _RUST_FROM_JSON = False
    return _RUST_FROM_JSON if _RUST_FROM_JSON is not False else None


def _unpacked(blob: Any) -> dict[str, Any]:
    from_json = _get_rust_from_json()
    if isinstance(blob, bytes):
        raw_bytes = zlib.decompress(blob)
        if from_json is not None:
            try:
                loaded = from_json(raw_bytes)
            except ValueError:
                loaded = json.loads(raw_bytes.decode("utf-8"))
        else:
            loaded = json.loads(raw_bytes.decode("utf-8"))
    else:
        raw_str = str(blob)
        if from_json is not None:
            try:
                loaded = from_json(raw_str)
            except ValueError:
                loaded = json.loads(raw_str)
        else:
            loaded = json.loads(raw_str)
    if type(loaded) is not dict and not isinstance(loaded, dict):
        raise ValueError("invalid packed record")
    return loaded


def write_naming(root: str | Path, sid: str, token: str | None, naming: dict[str, Any]) -> bool:
    """Publish the tiny naming sidecar for an existing (or imminent) companion.

    Naming is the one mutable section: a patch must reach readers without
    rewriting the companion, and a naming-only write keeps the same token because
    the token describes the DERIVATION, not the names.
    """
    if not isinstance(token, str) or not isinstance(naming, dict):
        return False
    path = _path(Path(root), sid, token).with_suffix(".naming.json")
    payload = {
        "schema": SCHEMA,
        "publication_id": token,
        "prompt_version": naming.get("prompt_version"),
        "items": naming.get("items") if isinstance(naming.get("items"), dict) else {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(payload, separators=(",", ":")))
    return True


def _canonical_naming_pub(current: Publication) -> Publication | None:
    """Publication handle for the current ``SCHEMA`` naming sidecar of a legacy companion.

    ``write_naming`` always writes under the ``SCHEMA = 5`` token even when the
    session currently has only a read-compatible ``SCHEMA = 4`` SQLite file.
    Checking the canonical sidecar first keeps naming patches immediately
    visible without rewriting the legacy companion.
    """
    if current.schema == SCHEMA:
        return None
    try:
        canonical_tok = _token_for(current.header, schema=SCHEMA)
        if canonical_tok == current.token_id:
            return None
        canonical_path = _path(current.root, current.sid, canonical_tok)
    except (TypeError, ValueError, KeyError):
        return None
    return Publication(
        current.root,
        current.sid,
        current.header,
        current.identity,
        current.built_at,
        canonical_path,
        canonical_tok,
        schema=SCHEMA,
    )


def _read_naming(pub: Publication) -> dict[str, Any]:
    """Read ``pub``'s naming sidecar, preferring a newer ``SCHEMA`` sidecar on legacy pubs."""
    canonical = _canonical_naming_pub(pub)
    if canonical is not None:
        try:
            return _naming(canonical)
        except FileNotFoundError:
            pass
    return _naming(pub)


def naming_for_root(root: str | Path, sid: str) -> dict[str, Any] | None:
    """The naming sidecar published for the CURRENT head, or ``None``.

    WHY THIS EXISTS. ``write_index`` merges the naming a concurrent
    ``patch_naming`` landed, and reading that from the canonical document means
    decoding the whole index — tens of MB, ~100 ms on an 11 MB fixture — on every
    refresh write. The sidecar carries the SAME section for the same publication
    (it is written under the same lock, before the document replace), so it is the
    cheap source. Absent or mismatched, the caller falls back to the document.
    """
    # STALE IS THE CASE THIS EXISTS FOR (review round 4, MAJOR-1). The naming a
    # concurrent patch landed lives in the sidecar of the publication the
    # canonical document names — and that document is `stale` precisely when the
    # journal has moved, which is exactly the append refresh. Gating on `ready`
    # meant the sidecar was never readable there and the full document decode came
    # straight back onto the path this helper was written to remove. The sidecar
    # is bound to the publication identity, not to the journal's currentness: an
    # old naming section is still the newest naming that exists for those turns.
    probe = header(root, sid, stale_ok=True)
    if probe.state not in ("ready", "stale") or probe.value is None:
        return None
    try:
        return _read_naming(probe.value)
    except (OSError, ValueError):
        return None


def _naming(pub: Publication) -> dict[str, Any]:
    """The sidecar as a naming section; a missing/torn one is not usable."""
    raw = json.loads(pub.naming_path.read_text(encoding="utf-8"))
    if (
        not isinstance(raw, dict)
        or raw.get("schema") != pub.schema
        or raw.get("publication_id") != pub.token_id
        or not isinstance(raw.get("items"), dict)
    ):
        raise ValueError("unusable naming sidecar")
    return {"prompt_version": raw.get("prompt_version"), "items": raw["items"]}


def _meta(db: sqlite3.Connection, pub: Publication) -> dict[str, Any]:
    rows = db.execute("SELECT payload FROM meta LIMIT 2").fetchall()
    if len(rows) != 1:
        raise ValueError("missing/duplicate metadata")
    meta = json.loads(rows[0][0])
    for key in (*ti._HEAD_KEYS,):
        if meta[key] != pub.header[key]:
            raise ValueError("canonical metadata mismatch")
    if (
        meta["schema"] != pub.schema
        or meta["projection"] != PROJECTION
        or meta["publication_id"] != pub.token_id
        or meta["coverage_complete"] is not True
    ):
        raise ValueError("unsupported projection")
    return meta


def _same_content_address(pub: Publication, prior: Publication) -> bool:
    """Whether two resolved publications name the same immutable companion.

    The token is the derivation's content address (schema, version, journal
    signature, scan, generation) and the companion is opened immutable, so an
    equal ``(schema, token, header)`` triple describes the same bytes whichever
    head-document instance resolved it.
    """
    return (
        pub.schema == prior.schema and pub.token_id == prior.token_id and pub.header == prior.header
    )


#: Bounded memory-mapped read window for immutable SQLite companions (8 MiB).
#: Avoids per-page ``pread`` syscalls during B-tree traversal while keeping
#: virtual address space bounded; ``closing(conn)`` unmaps cleanly on close.
_READ_MMAP_BYTES = 8 * 1024 * 1024

#: Maximum unindexed append delta accepted when promoting a ``ready`` Attempt-1
#: selection to an append-prefix result on concurrent live append (matching
#: ``condensed_reader.CONDENSED_PREFIX_MAX_BYTES``).
_APPEND_PREFIX_ACCEPT_MAX_BYTES = 8 * 1024 * 1024


def _configure_read_db(db: sqlite3.Connection) -> None:
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA query_only=ON")
    try:
        db.execute(f"PRAGMA mmap_size={_READ_MMAP_BYTES}")
    except sqlite3.Error:
        pass


def _read(
    root: str | Path,
    sid: str,
    select: Callable[[sqlite3.Connection, Publication, dict[str, Any]], Any],
    *,
    with_publication: bool = False,
    prefix_ok: bool = False,
    witness_file: bool = False,
    retries_out: list[int] | None = None,
    accept_grown_prefix: Callable[[Publication, Any, tuple[int, int, float]], Any] | None = None,
    cancel_event: threading.Event | None = None,
) -> Result:
    """One read-only handle per attempt; bounded retry on publication motion.

    ``with_publication`` returns ``(publication, payload)`` for the publication the
    read ACTUALLY resolved. A caller must never pair facts from one publication
    with a ``built_at`` read from another: a flip between two header reads is
    exactly the incoherence the retry exists to prevent.

    ``prefix_ok`` also accepts a ``stale`` publication whose journal has only
    GROWN (:func:`_extends`). The selector then receives a publication whose
    signature is OLDER than the caller's page source, and it alone decides
    whether what it was asked for is answerable from the covered prefix; every
    selector that does not opt in keeps the exact-signature contract.

    A RETRY REUSES THE PREVIOUS SELECTION when the re-derived publication is the
    same content address (:func:`_same_content_address`): the companion is named
    by its derivation and immutable, so selecting from it again can only decode
    the same rows once more. A companion whose file identity moved (an
    identical-token replacement) is never reused for a witnessed selection; it
    is selected from scratch so its witness names the bytes actually read.

    SELECTORS ARE NOT ALL PURE FUNCTIONS OF THE COMPANION: the append-prefix
    selectors read the LIVE journal inside ``select()`` (the manifest's
    ``ready`` vs ``building`` state, ``cold_tail_facts``/``condensed_window``
    ``is_prefix``, a selector's own ``_journal_signature``) and the retry loop
    exists partly to close that window. Reuse therefore ALSO requires the live
    journal signature now to equal the one captured immediately BEFORE the
    select that produced the selection: an append that landed during or after
    that select forces a fresh select, exactly as if no reuse existed.

    ``retries_out`` (when given) receives one entry: how many re-attempts the
    read took (0 or 1), so a slow caller can tell a retry from a slow select.
    """
    attempts = 0
    root_path = Path(root)
    cancel = cancel_event if cancel_event is not None else open_io.current_cancel_event()
    # ``(publication, selection, companion file identity, live journal signature
    # before the select)`` of a select whose publication moved underneath it,
    # kept only for the same-content retry.
    previous: (
        tuple[
            Publication,
            Any,
            tuple[int, int, int, int] | None,
            tuple[int, int, float] | None,
        ]
        | None
    ) = None
    try:
        for _ in range(2):
            if cancel is not None and cancel.is_set():
                raise open_io.FlightCancelled()
            attempts += 1
            probe = header(root, sid, prefix_ok=prefix_ok)
            current = _current
            if (
                prefix_ok
                and probe.state == "stale"
                and isinstance(probe.value, Publication)
                and _extends(probe.value, _journal_signature(root_path, sid))
            ):
                current = _prefix_current
            elif probe.state != "ready":
                return probe
            pub = probe.value
            if previous is not None and _same_content_address(pub, previous[0]):
                prior_value, prior_identity, prior_live = previous[1], previous[2], previous[3]
                try:
                    same_companion = not witness_file or _file_identity(pub.path) == prior_identity
                except OSError:
                    same_companion = False
                if (
                    same_companion
                    and current(pub)
                    and _journal_signature(root_path, sid) == prior_live
                ):
                    return Result(
                        "ready",
                        (pub, prior_value) if with_publication else prior_value,
                    )
            if not current(pub):
                continue
            try:
                # Bracket the original handle too: if a same-token replacement lands
                # after open, a witness first statted inside select would name the NEW
                # file even though SQLite read the OLD one. Retry that selection.
                initial = _file_identity(pub.path) if witness_file else None
                # The live journal witness BEFORE select runs: a selector that reads
                # the live journal folds what it saw at some instant at or after
                # this capture, so reuse requires the live signature to still match
                # it (see the docstring).
                live_before = _journal_signature(root_path, sid)
                if cancel is not None and cancel.is_set():
                    raise open_io.FlightCancelled()
                with closing(
                    sqlite3.connect(pub.path.as_uri() + "?mode=ro&immutable=1", uri=True)
                ) as db:
                    _configure_read_db(db)
                    value = select(db, pub, _meta(db, pub))
                if cancel is not None and cancel.is_set():
                    raise open_io.FlightCancelled()
                if initial is not None and _file_identity(pub.path) != initial:
                    continue
                if current(pub):
                    return Result("ready", (pub, value) if with_publication else value)
                # When a ``ready`` read under ``prefix_ok=True`` fails strict
                # ``_current(pub)`` ONLY because the live runtime appended rows
                # monotonically on the same inode within the prefix budget,
                # promote Attempt 1 directly instead of discarding it for a full
                # ``retry=1`` SQLite re-scan. Callers opt in via
                # ``accept_grown_prefix`` so selectors that branch on live-tail
                # state (e.g. ``checkpoint_manifest``) keep retrying cleanly.
                if (
                    prefix_ok
                    and current is _current
                    and accept_grown_prefix is not None
                    and _prefix_current(pub)
                ):
                    live_after = _journal_signature(root_path, sid)
                    if (
                        live_after is not None
                        and live_after[1] >= pub.signature[1]
                        and (live_after[1] - pub.signature[1]) <= _APPEND_PREFIX_ACCEPT_MAX_BYTES
                        and _extends(pub, live_after)
                    ):
                        promoted = accept_grown_prefix(pub, value, live_after)
                        return Result("ready", (pub, promoted) if with_publication else promoted)
                previous = (pub, value, initial, live_before)
            except open_io.FlightCancelled:
                # Abandoned coalesced flight: never retry or report as corrupt.
                raise
            except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, IndexError) as exc:
                if not current(pub):
                    continue
                return Result("corrupt", reason=str(exc))
        return Result("stale")
    finally:
        if retries_out is not None:
            retries_out.append(max(0, attempts - 1))


def _run(payload: Any) -> ti.RunRecord:
    run = ti.RunRecord.from_payload(_unpacked(payload))
    if run is None:
        raise ValueError("invalid run projection")
    return run


def _summary(db: sqlite3.Connection, pub: Publication, meta: dict[str, Any]) -> FrameSummary:
    scan = ti.ScanState.from_payload(meta["scan"])
    if scan is None:
        raise ValueError("invalid scan metadata")
    last = db.execute("SELECT position,payload FROM runs ORDER BY position DESC LIMIT 1").fetchone()
    if (last is None) != (meta["run_count"] == 0):
        raise ValueError("missing tail summary")
    if last is not None and last[0] != meta["last_run"]:
        raise ValueError("incomplete tail summary")
    return FrameSummary(scan, [_run(last[1])] if last else [], pub.signature)


def summary(
    root: str | Path,
    sid: str,
    source: tuple[int, int, float] | None,
    *,
    prefix_ok: bool = False,
) -> Result:
    """The tail summary, only for a page read from THIS publication's source.

    ``prefix_ok`` also answers for a journal grown by run-neutral rows only
    (:func:`_prefix_tail`), with the row count advanced to the grown journal's.
    """

    def select(db: sqlite3.Connection, pub: Publication, meta: dict[str, Any]) -> FrameSummary:
        found = _summary(db, pub, meta)
        tail = _tail_ordinals(db, pub, meta, source, prefix_ok)
        if tail is not None:
            assert source is not None
            return FrameSummary(_grown_scan(found.scan, list(tail), source), found.runs, source)
        return found

    return _read(root, sid, select, prefix_ok=prefix_ok)


#: The most appended bytes a prefix read will classify itself (see
#: :func:`_prefix_tail`). WHY 2 MiB: it is ``ti._MAX_KEPT_LINE_BYTES``, the
#: largest row the scan itself keeps parsed, and it holds ~10 of the anchor
#: journal's largest bookkeeping rows (``frontend_state_checkpoint_v1``, ~195 KB
#: each, ADR "The anchor journal, measured"). The one published-vs-live gap the
#: ADR measured on the anchor was a 2 KB delta. Past the cap the read falls to
#: base's path -- correct, only slower -- so the cap bounds cost, never truth.
_PREFIX_TAIL_MAX_BYTES = 2 << 20

#: The resident classifier's row kinds that ``_Derivation`` provably ignores for
#: every companion-served answer (tail summary, run facts, journal order):
#: ``_track_run`` returns before touching a run and ``consume`` records nothing
#: for them. ``start`` is deliberately ABSENT -- it is ignored by the run
#: partition but read by ``emit`` to unsettle the tail run (M1 / Q1).
_ANSWER_NEUTRAL_KINDS = frozenset({"other"})


def _prefix_tail(pub: Publication, source: tuple[int, int, float]) -> list[str]:
    """The ids of the rows appended after ``pub``'s coverage, in journal order.

    THE TAIL IS READ DIRECTLY, AND ONLY ANSWERED WHEN IT CANNOT MOVE A FACT. The
    page was read from ``source`` (the grown journal), so its rows may include
    some the companion never derived. Those rows are classified here, from the
    same bytes the page came from (``[coverage end, source size)``), BY THE
    RESIDENT CLASSIFIER ITSELF (``ti._classify``), and the read is answered only
    when every one of them is a ``custom`` row that classifier calls a kind in
    :data:`_ANSWER_NEUTRAL_KINDS`. Such a row changes exactly one derived fact:
    it takes the next journal ordinal, ``scan.rows + i``. That is the common
    live-session append (spend, frontend state checkpoints, naming).

    WHY THE CLASSIFIER AND NOT A LIST OF ROW TYPES (review round 1, M1 / QA
    Q1): the first version accepted every ``custom`` row but
    ``completion_attention``, and so accepted ``attention_started`` -- a
    ``start`` row, which ``_Derivation.emit`` reads (``last_start_ordinal``) to
    UNSETTLE a resolved tail run. A settled last run plus one appended start was
    served ``settled: true`` where the resident scan says ``open``. Asking the
    resident classifier closes the rule by construction: whatever kind it would
    give a row is the kind judged here, so a custom type it later learns to
    treat as a start, marker or message is refused without touching this file.
    The one remaining assumption -- ``_Derivation`` ignores ``other`` -- is
    pinned by ``test_an_other_row_is_answer_neutral_to_the_derivation``.

    Anything else -- a start, a message, a tool row, a completion marker, a
    compaction, a non-``custom`` row of any type, a torn or blank line, an id
    the prefix already holds, more than :data:`_PREFIX_TAIL_MAX_BYTES` -- raises
    ``ValueError``, which every caller already maps to base's fallback
    (``building`` plus the existing correction, or the refresh wait). Nothing
    here may turn into ``ready`` what the resident derivation would answer
    differently.
    """
    start, end = pub.signature[1], source[1]
    if end <= start or end - start > _PREFIX_TAIL_MAX_BYTES:
        raise ValueError("appended tail beyond the prefix read bound")
    with ti._journal_path(pub.root, pub.sid).open("rb") as handle:
        if os.fstat(handle.fileno()).st_ino != pub.signature[0]:
            raise ValueError("journal replaced under the prefix read")
        handle.seek(start)
        data = handle.read(end - start)
    if len(data) != end - start or not data.endswith(b"\n"):
        raise ValueError("torn appended tail")
    ids: list[str] = []
    offset = start
    for line in data[:-1].split(b"\n"):
        # Parsed here only to refuse what the classifier would quietly call
        # ``other`` (a line that is not JSON, not an object, or has no id): such
        # a row is no proof of an append-only bookkeeping write.
        entry = json.loads(line)
        if (
            not isinstance(entry, dict)
            or entry.get("type") != "custom"
            or not isinstance(entry.get("id"), str)
            or not entry["id"]
        ):
            raise ValueError("appended row may move a derived fact")
        # The full line is always handed over: the whole tail is capped at
        # ``_MAX_KEPT_LINE_BYTES``, so the scan never drops this row's body
        # either and classifies it from the same bytes.
        row = ti._classify(0, offset, offset + len(line) + 1, line[: ti._ROW_HEAD_BYTES], line)
        offset = row.end
        if row.kind not in _ANSWER_NEUTRAL_KINDS or row.id != entry["id"]:
            raise ValueError("appended row may move a derived fact")
        ids.append(entry["id"])
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate identity in the appended tail")
    return ids


def _grown_scan(scan: ti.ScanState, tail: list[str], source: Any) -> ti.ScanState:
    """The summary's scan advanced over ``tail``: its row count and byte offset.

    ``rows`` is the one scan field the frame reads from a summary
    (``open_frame.tail_head_reachable``: the tail run head's distance from the
    journal's end), and each appended row is one more ordinal. The resume
    window belongs to the incremental refresh, never to the frame, and is
    carried unchanged.

    NOT A RESUME POINT (review round 1, n1): ``window_offset``/``window_rows``
    here are the PUBLICATION's, not the grown journal's. They happen to stay
    right today because :func:`_prefix_tail` admits no ``start`` row (the only
    neutral-looking kind that moves ``_Derivation.window``), but nothing may
    seed an incremental refresh from a ``FrameSummary`` scan.
    """
    return ti.ScanState(
        rows=scan.rows + len(tail),
        offset=source[1],
        window_offset=scan.window_offset,
        window_rows=scan.window_rows,
    )


def _prefix_source(
    pub: Publication, source: tuple[int, int, float] | None, prefix_ok: bool
) -> bool:
    """Validate a page source against ``pub``; ``True`` when it is a PREFIX read.

    Exact match is base's contract. Otherwise the page must come from the same
    inode grown past the coverage, and the caller must have opted in -- ``_read``
    only hands a selector an older publication when the LIVE journal extends it.
    """
    if source is None:
        raise ValueError("page/source mismatch")
    if source == pub.signature:
        return False
    if prefix_ok and source[0] == pub.signature[0] and source[1] > pub.signature[1]:
        return True
    raise ValueError("page/source mismatch")


def _projected_rows(
    db: sqlite3.Connection,
    ids: list[str],
    collected_ids: list[str],
    *,
    tail: dict[str, int] | None = None,
) -> dict[str, int]:
    """The ordinals this publication proves for ``ids``, bounded by input size.

    THE ONE SPELLING of the identity half of a companion read, shared by
    :func:`frame_facts` and :func:`order_facts`: chunked by the identities the
    CALLER asked about, never by history. A collected identity the projection does
    not hold rejects the whole read, because a page this derivation never
    witnessed is a page joined to the wrong journal.
    """
    rows: dict[str, int] = {}
    for start in range(0, len(ids), 128):
        chunk = ids[start : start + 128]
        slots = ",".join("?" for _ in chunk)
        rows.update(db.execute(f"SELECT id,seq FROM nodes WHERE id IN ({slots})", chunk))
    if tail:
        # A prefix read's appended rows (:func:`_tail_ordinals`, already checked
        # never to repeat a covered id).
        wanted = set(ids)
        rows.update({id_: seq for id_, seq in tail.items() if id_ in wanted})
    if any(id_ not in rows for id_ in collected_ids):
        raise ValueError("page identity missing from projection")
    return rows


def _order_selection(
    db: sqlite3.Connection, meta: dict[str, Any], rows: dict[str, int]
) -> FrameSelection:
    """The bounded records the journal-order rules read for ``rows``' identities.

    Shared by :func:`order_facts` (one page's facts) and :func:`order_selection`
    (the after-paint correction), so the two can never disagree about which
    run contains a row or who opened it. ``rows`` gains the openers' ordinals.
    """
    records: dict[int, ti.RunRecord] = {}
    # The CONTAINING run of every identity, which is what the opener rule
    # reads: real run membership at an exact ordinal, never a last-user guess.
    for seq in list(rows.values()):
        row = db.execute(
            "SELECT position,payload FROM runs WHERE first_seq<=? "
            "ORDER BY first_seq DESC,position DESC LIMIT 1",
            (seq,),
        ).fetchone()
        if row is not None:
            records[row[0]] = _run(row[1])
    # An opener's own coordinate has to be IN this projection before the pair
    # can be proved, so it is added and its containing run resolved in the
    # same pass — the order the frame path uses, for the same reason.
    for run in list(records.values()):
        if run.opening_user_id:
            row = db.execute("SELECT seq FROM nodes WHERE id=?", (run.opening_user_id,)).fetchone()
            if row:
                rows[run.opening_user_id] = row[0]
    messages: dict[int, ti.MessageDoc] = {}
    for seq in set(rows.values()):
        row = db.execute("SELECT id,role,injected FROM nodes WHERE seq=?", (seq,)).fetchone()
        if row and row[1] is not None:
            messages[seq] = ti.MessageDoc(row[0], 0.0, row[1], "", bool(row[2]), seq)
    selection = FrameSelection(
        [],
        [records[n] for n in sorted(records)],
        [messages[n] for n in sorted(messages)],
        rows,
        meta["journal_generation"],
    )
    return selection


def order_facts(
    root: str | Path,
    sid: str,
    *,
    collected_ids: list[str],
    order_ids: list[str],
    source: tuple[int, int, float] | None,
    prefix_ok: bool = False,
) -> Result:
    """The journal-order half of the projection, for a read that serves no runs.

    WHY THIS EXISTS BESIDE :func:`frame_facts`. ``journal_order=1`` is its own
    capability (``features.journal_order``) and history, snapshot and events all
    accept it WITHOUT ``open_frame=1`` — a renderer older than the open frame
    declares only this one. Those reads have no page bounds and no ``runs``
    payload, but they need the same two facts: the caller's own identities'
    ordinals, and the opener closure of the rows it serves. Both are rows the
    companion already holds.

    WITHOUT THIS DOOR the warm open answers ``building`` and reconciles later,
    because the only other source is a resident index and a process that has just
    started holds none. Measured on a 36.5 MB journal with a warm companion on
    disk and a fresh process: ``GET /v1/desktop/sessions/{id}?journal_order=1``
    (the renderer's first paint) answered ``journal_order_state: "building"``
    with 0 ordinals in 8.7 ms, while this projection's sibling read of the SAME
    store answered ``ready`` with 9 ordinals in 5.3 ms.

    ``prefix_ok`` (large journals only, decided by the caller) also answers for
    a journal that has grown by run-neutral rows since this publication
    (:func:`_extends`, :func:`_prefix_tail`); any other append is refused whole.

    THE RULES ARE NOT RESTATED HERE. ``ti.journal_order_opener`` decides which
    opening user a coordinate may carry and ``apply_order`` narrows the answer to
    what the caller actually serves — the same two helpers the resident join and
    the frame path use. This function only supplies their inputs.
    """

    def select(db: sqlite3.Connection, pub: Publication, meta: dict[str, Any]) -> FrameFacts:
        tail = _tail_ordinals(db, pub, meta, source, prefix_ok)
        ids = list(dict.fromkeys(collected_ids + order_ids))
        rows = _projected_rows(db, ids, collected_ids, tail=tail)
        selection = _order_selection(db, meta, rows)
        openers: dict[str, tuple[str, int]] = {}
        for id_ in ids:
            if id_ in rows:
                opener = ti.journal_order_opener(selection, id_, rows[id_])
                if opener:
                    openers[id_] = opener
        return FrameFacts(
            [],
            {id_: rows[id_] for id_ in ids if id_ in rows},
            {id_: rows[id_] for id_ in order_ids if id_ in rows},
            openers,
            [id_ for id_ in order_ids if id_ not in rows],
            meta["journal_generation"],
            pub.signature,
        )

    return _read(root, sid, select, prefix_ok=prefix_ok)


def order_selection(
    root: str | Path,
    sid: str,
    *,
    order_ids: list[str],
    source: tuple[int, int, float] | None,
    prefix_ok: bool = False,
) -> Result:
    """The journal-order records for an after-paint correction, from the companion.

    WHY (ADR ``docs/design/transcript-index-off-process.md`` step 2). A first
    frame whose companion read missed the paint deadline answers ``building``,
    and the bridge's ``_order_correction`` then publishes the coordinates. Base
    did that from a RESIDENT index -- a whole-index hydration on serve's GIL,
    ~1.1 s for the 808 MB anchor, measured on every such open of a large journal
    under load because the 120 ms frame budget is spent before the companion
    read can start. This answers the same question from the same projection the
    page reads use: a :class:`FrameSelection` duck-types the ``journal_rows`` /
    ``runs`` / ``messages`` / ``journal_generation`` surface
    ``ti.journal_order_correction_batches`` reads, so the published events are
    built by the one existing helper. Ids absent from the selection are simply
    not in ``journal_rows``, which the caller treats as unknown, exactly as it
    treats an id the resident index lacks.
    """

    def select(db: sqlite3.Connection, pub: Publication, meta: dict[str, Any]) -> FrameSelection:
        tail = _tail_ordinals(db, pub, meta, source, prefix_ok)
        ids = list(dict.fromkeys(order_ids))
        return _order_selection(db, meta, _projected_rows(db, ids, [], tail=tail))

    return _read(root, sid, select, prefix_ok=prefix_ok)


def _tail_ordinals(
    db: sqlite3.Connection,
    pub: Publication,
    meta: dict[str, Any],
    source: tuple[int, int, float] | None,
    prefix_ok: bool,
) -> dict[str, int] | None:
    """``None`` for an exact read; the appended rows' ordinals for a prefix read.

    An appended row must not repeat an id the prefix holds: which occurrence the
    derivation keeps is not a question this read may answer, so the whole read
    is refused (one bounded ``IN`` query per 128 appended ids).
    """
    if not _prefix_source(pub, source, prefix_ok):
        return None
    assert source is not None
    scan = ti.ScanState.from_payload(meta["scan"])
    if scan is None:
        raise ValueError("invalid scan metadata")
    appended = _prefix_tail(pub, source)
    for start in range(0, len(appended), 128):
        chunk = appended[start : start + 128]
        slots = ",".join("?" for _ in chunk)
        if db.execute(f"SELECT 1 FROM nodes WHERE id IN ({slots}) LIMIT 1", chunk).fetchone():
            raise ValueError("appended identity repeats a covered row")
    return {id_: scan.rows + i for i, id_ in enumerate(appended)}


def frame_facts(
    root: str | Path,
    sid: str,
    *,
    collected_ids: list[str],
    reaches_eof: bool,
    order_ids: list[str],
    source: tuple[int, int, float] | None,
    prefix_ok: bool = False,
) -> Result:
    """Materialize bounded records in this worker; reuse authoritative helpers.

    SQL selects the containing run, its predecessor and the next boundary, not
    new run semantics. No connection/accessor escapes to the rendering loop.
    Missing page identities reject the join; absent requested IDs remain explicit.

    ``prefix_ok``: as :func:`order_facts`. The appended rows are run-neutral by
    :func:`_prefix_tail`'s rule, so the run selection below is the one the
    resident derivation of the grown journal would make; only their ordinals
    and the tail summary's row count are added.
    """
    from local_operator.session import open_frame as frame

    def select(db: sqlite3.Connection, pub: Publication, meta: dict[str, Any]) -> FrameFacts:
        tail_rows = _tail_ordinals(db, pub, meta, source, prefix_ok)
        ids = list(dict.fromkeys(collected_ids + order_ids))
        rows = _projected_rows(db, ids, collected_ids, tail=tail_rows)
        checkpoints: list[ti.Checkpoint] = []
        # Chunk by input identities, not history. Checkpoint duplicate IDs follow
        # the canonical dict's LAST-position policy without truncating manifests.
        for start in range(0, len(ids), 128):
            chunk = ids[start : start + 128]
            slots = ",".join("?" for _ in chunk)
            for (payload,) in db.execute(
                # LAST position wins for a duplicate id, matching the canonical
                # dict's own construction (``{c.id: c.seq}`` over the list).
                f"SELECT payload FROM checkpoints c WHERE id IN ({slots}) AND position="
                "(SELECT MAX(position) FROM checkpoints WHERE id=c.id)",
                chunk,
            ):
                checkpoint = ti.Checkpoint.from_payload(_unpacked(payload))
                if checkpoint is None:
                    raise ValueError("invalid checkpoint projection")
                checkpoints.append(checkpoint)
        tail = _summary(db, pub, meta)
        if tail_rows is not None:
            assert source is not None
            tail = FrameSummary(_grown_scan(tail.scan, list(tail_rows), source), tail.runs, source)
        records: dict[int, ti.RunRecord] = {}

        def take(query: str, args: tuple[Any, ...]) -> list[int]:
            positions = []
            for position, payload in db.execute(query, args):
                records[position] = _run(payload)
                positions.append(position)
            return positions

        known = {c.id: c.seq for c in checkpoints}
        seqs = [known[id_] for id_ in collected_ids if id_ in known]
        if seqs:
            before = db.execute(
                "SELECT position FROM runs WHERE first_seq<=? "
                "ORDER BY first_seq DESC,position DESC LIMIT 1",
                (min(seqs),),
            ).fetchone()
            beginning = max(0, before[0] - 1) if before else 0
            positions = take(
                "SELECT position,payload FROM runs WHERE position>=? ORDER BY position LIMIT ?",
                (beginning, frame.OPEN_FRAME_MAX_ROWS),
            )
            expected = min(frame.OPEN_FRAME_MAX_ROWS, meta["run_count"] - beginning)
            if positions != list(range(beginning, beginning + expected)):
                raise ValueError("incomplete run selection")
            if len(positions) == frame.OPEN_FRAME_MAX_ROWS:
                # A pathological one-row-run page can reach the helper's cap.
                # Materialize the one boundary row needed to distinguish a real
                # cap from missing rows; never truncate the tail just to match.
                take(
                    "SELECT position,payload FROM runs WHERE position>=? ORDER BY position LIMIT 1",
                    (beginning + len(positions),),
                )
            # The bounds rule also needs the run AFTER the newest checkpoint,
            # even if a display cap stopped the selected publication earlier.
            take(
                "SELECT position,payload FROM runs WHERE first_seq>? "
                "ORDER BY first_seq,position LIMIT 1",
                (max(seqs),),
            )
        messages: dict[int, ti.MessageDoc] = {}
        for id_, seq in list(rows.items()):
            take(
                "SELECT position,payload FROM runs WHERE first_seq<=? "
                "ORDER BY first_seq DESC,position DESC LIMIT 1",
                (seq,),
            )
        # Real opener proof uses role/non-injection, exact raw ordinal and run
        # membership through journal_order_opener, not a last-user heuristic.
        for run in list(records.values()):
            if run.opening_user_id:
                row = db.execute(
                    "SELECT seq FROM nodes WHERE id=?", (run.opening_user_id,)
                ).fetchone()
                if row:
                    rows[run.opening_user_id] = row[0]
        for seq in set(rows.values()):
            row = db.execute("SELECT id,role,injected FROM nodes WHERE seq=?", (seq,)).fetchone()
            if row and row[1] is not None:
                messages[seq] = ti.MessageDoc(row[0], 0.0, row[1], "", bool(row[2]), seq)
        selection = FrameSelection(
            checkpoints,
            [records[n] for n in sorted(records)],
            [messages[n] for n in sorted(messages)],
            rows,
            meta["journal_generation"],
        )
        bounds = frame.page_seq_bounds(
            selection, [{"id": id_} for id_ in collected_ids], reaches_eof=reaches_eof
        )
        runs = (
            frame.publish_runs(selection, first_seq=bounds[0], last_seq=bounds[1]) if bounds else []
        )
        ordinals = {id_: rows[id_] for id_ in order_ids if id_ in rows}
        # Served-vs-collected is decided by the CALLER's cap, so materialize the
        # opener of every candidate and let ``apply_order`` narrow to what it
        # actually serves. Emitting them all here is what put coordinates for
        # rows the page dropped into the wire payload.
        openers: dict[str, tuple[str, int]] = {}
        for id_ in ids:
            if id_ in rows:
                opener = ti.journal_order_opener(selection, id_, rows[id_])
                if opener:
                    openers[id_] = opener
        return FrameFacts(
            runs,
            # EVERY identity this request proved, not just the page's: an id the
            # caller asked about but the cap dropped still has to reach the wire
            # in ``journal_ordinals``, which is what the resident join does.
            {id_: rows[id_] for id_ in ids if id_ in rows},
            ordinals,
            openers,
            [id_ for id_ in order_ids if id_ not in rows],
            meta["journal_generation"],
            pub.signature,
            tail,
        )

    return _read(root, sid, select, prefix_ok=prefix_ok)


#: Bounded LRU cache of immutable :class:`CondensedRunSummary` instances keyed
#: by the exact packed SQLite ``condensed_runs.payload`` blob. Keying directly
#: on the packed blob makes hits a pure function of payload bytes (safe across
#: companion rebuilds and corrupt-payload tests) while skipping zlib
#: decompression, JSON parsing, and ``CondensedRunSummary.from_dict`` on warm
#: opens. The per-item payload cap covers a large settled run's payload
#: (hundreds of KiB, 3k+ collapsed segments, ~0.10-0.13 s to decode every time
#: it was refused); the publication blobs are immutable so the memo cannot go
#: stale.
#:
#: THE BYTE BUDGET WEIGHS THE PARSED OBJECT GRAPH, NOT THE PACKED BLOB. A
#: packed run payload is compressed JSON: a ~300 KiB blob of 3k+ collapsed
#: segments parses into ~6.5 MB of ``CondensedSegmentSummary``/``ActionBucket``
#: objects (measured on a real 80 MB session: 16 runs = 0.76 MB of payload /
#: 6.47 MB retained, ~8.5x). Charging the blob let a 16 MB "budget" retain
#: 100+ MB of tracked objects. Each entry is now accounted at
#: :func:`condensed_run_bytes` plus its key blob, and the newest entry is kept
#: even when it alone exceeds the budget (a single active open must still hit
#: its parsed run; the next insertion evicts it).
_CONDENSED_RUN_CACHE_MAX = 4096
_CONDENSED_RUN_CACHE_MAX_BYTES = 16 * 1024 * 1024
_CONDENSED_RUN_CACHE_MAX_ITEM_BYTES = 1024 * 1024
_CONDENSED_RUN_CACHE_LOCK = threading.Lock()
_CONDENSED_RUN_CACHE: OrderedDict[bytes | str, tuple[CondensedRunSummary, int]] = OrderedDict()
_CONDENSED_RUN_CACHE_BYTES = 0


def _condensed_run(payload: Any) -> CondensedRunSummary:
    global _CONDENSED_RUN_CACHE_BYTES
    cacheable = (
        type(payload) in (bytes, str) and len(payload) <= _CONDENSED_RUN_CACHE_MAX_ITEM_BYTES
    )
    if cacheable:
        with _CONDENSED_RUN_CACHE_LOCK:
            hit = _CONDENSED_RUN_CACHE.get(payload)
            if hit is not None:
                _CONDENSED_RUN_CACHE.move_to_end(payload)
                return hit[0]

    parsed = CondensedRunSummary.from_payload(_unpacked(payload))
    if parsed is None:
        raise ValueError("invalid condensed run projection")

    if cacheable:
        # The key blob is retained in the map too, and the value is the parsed
        # object graph — both belong in the weight.
        item_bytes = condensed_run_bytes(parsed) + sys.getsizeof(payload)
        with _CONDENSED_RUN_CACHE_LOCK:
            existing = _CONDENSED_RUN_CACHE.get(payload)
            if existing is not None:
                _CONDENSED_RUN_CACHE.move_to_end(payload)
            else:
                _CONDENSED_RUN_CACHE[payload] = (parsed, item_bytes)
                _CONDENSED_RUN_CACHE_BYTES += item_bytes
                while len(_CONDENSED_RUN_CACHE) > _CONDENSED_RUN_CACHE_MAX or (
                    len(_CONDENSED_RUN_CACHE) > 1
                    and _CONDENSED_RUN_CACHE_BYTES > _CONDENSED_RUN_CACHE_MAX_BYTES
                ):
                    _old_key, (_old_val, old_bytes) = _CONDENSED_RUN_CACHE.popitem(last=False)
                    _CONDENSED_RUN_CACHE_BYTES -= old_bytes
    return parsed


def byte_range(
    root: str | Path,
    sid: str,
    entry_id: str,
    source: tuple[int, int, float] | None = None,
    *,
    prefix_ok: bool = False,
) -> Result:
    """O(1) witnessed ``(byte_start, byte_end)`` lookup for one journal row id.

    Used by ``page_cache.py`` to supply verified ``cursor_offset_hint`` for
    ``before_id`` / ``around_id`` cursor seeks across Desktop, Mobile, Mesh,
    Subagent Viewer and TUI, and by ``condensed_reader.py`` for ``/history/span``.
    """
    if not entry_id:
        return Result("missing")

    def select(
        db: sqlite3.Connection, pub: Publication, _meta: dict[str, Any]
    ) -> tuple[int, int] | None:
        if source is not None:
            _prefix_source(pub, source, prefix_ok)
        row = db.execute(
            "SELECT byte_start, byte_end FROM nodes WHERE id=?", (entry_id,)
        ).fetchone()
        if row is None:
            return None
        start, end = int(row[0]), int(row[1])
        if not (0 <= start < end <= pub.signature[1]):
            raise ValueError("node byte range outside covered journal")
        return (start, end)

    result = _read(root, sid, select, prefix_ok=prefix_ok)
    if result.state == "ready" and result.value is None:
        return Result("missing")
    return result


def cold_tail_facts(
    root: str | Path,
    sid: str,
    source: tuple[int, int, float] | None = None,
    *,
    prefix_ok: bool = False,
) -> Result:
    """O(1) witnessed byte-range pointers for cold-open metadata resolution.

    Returns exact byte ranges (or proven ``None`` absence across ``[0, covered_end)``)
    for ``frontend_state_checkpoint_v1``, ``session_spend.v1``, newest post-shrink
    ``usage``, and ``selected_model`` rows. When ``is_prefix`` is True, the caller
    must also inspect only the appended suffix ``[covered_end, live_size)``.
    """

    def select(db: sqlite3.Connection, pub: Publication, meta: dict[str, Any]) -> TailFacts:
        is_prefix = False
        if source is not None:
            is_prefix = _prefix_source(pub, source, prefix_ok)
        else:
            live = _journal_signature(pub.root, pub.sid)
            if live is not None and live != pub.signature:
                is_prefix = True
        validated = ti._valid_tail_facts(meta.get("tail_facts"), pub.signature[1])
        if validated is None:
            raise ValueError("invalid tail_facts metadata")

        def _pair(val: Any) -> tuple[int, int] | None:
            if val is None:
                return None
            return (int(val[0]), int(val[1]))

        scan = ti.ScanState.from_payload(meta.get("scan"))
        covered_rows = scan.rows if scan is not None else 0
        return TailFacts(
            frontend_checkpoint=_pair(validated["frontend_checkpoint"]),
            spend=_pair(validated["spend"]),
            usage=_pair(validated["usage"]),
            selection_ranges=tuple((int(r[0]), int(r[1])) for r in validated["selection_ranges"]),
            selection_complete=bool(validated["selection_complete"]),
            last_shrink_offset=validated["last_shrink_offset"],
            covered_end=pub.signature[1],
            covered_last_id=str(pub.header["sig"].get("last_id") or ""),
            source=pub.signature,
            is_prefix=is_prefix,
            covered_rows=covered_rows,
            frontend_checkpoint_seq=validated.get("frontend_checkpoint_seq"),
            spend_seq=validated.get("spend_seq"),
        )

    def _promote_tail_facts(
        _pub: Publication, facts: TailFacts, _live_after: tuple[int, int, float]
    ) -> TailFacts:
        return replace(facts, is_prefix=True)

    return _read(
        root,
        sid,
        select,
        prefix_ok=prefix_ok,
        accept_grown_prefix=_promote_tail_facts if prefix_ok else None,
    )


def _fetch_seq_range(
    db: sqlite3.Connection,
    seq_lo: int,
    seq_hi: int,
    covered_end: int,
    node_ranges: dict[int, tuple[str, int, int]],
    *,
    cancel: threading.Event | None = None,
) -> None:
    """Use the same coordinate checks for eager and batch-wise raw reads."""
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    for row_idx, (nid, nseq, bstart, bend) in enumerate(
        db.execute(
            "SELECT id, seq, byte_start, byte_end FROM nodes "
            "WHERE seq BETWEEN ? AND ? ORDER BY seq ASC",
            (seq_lo, seq_hi),
        )
    ):
        if cancel is not None and (row_idx & 63) == 0 and cancel.is_set():
            raise open_io.FlightCancelled()
        s_i, e_i = int(bstart), int(bend)
        if not (0 <= s_i < e_i <= covered_end):
            raise ValueError("node byte range outside covered journal")
        node_ranges[int(nseq)] = (str(nid), s_i, e_i)


def _fetch_run_ranges(
    db: sqlite3.Connection,
    runs: Iterable[CondensedRunSummary],
    *,
    cursor_seq: int | None,
    target_seq: int | None,
    display_mode: str,
    covered_end: int,
    cancel: threading.Event | None = None,
) -> tuple[dict[int, tuple[str, int, int]], list[str]]:
    """Byte ranges (and around-id pre-expanded span ids) for the rows ``runs`` paint.

    The ONE per-run fetch used both by :func:`condensed_window`'s eager path and by
    :func:`materialize_deferred_runs`, so a deferred selection can never fetch a
    different row set than the eager one would have. Unsettled and mid-cursor runs
    fetch their whole ``[first..hi]`` range; settled runs fetch only their visible,
    narration (by-response) and media seqs, in bounded ``IN`` chunks.
    """
    node_ranges: dict[int, tuple[str, int, int]] = {}
    needed_seqs: set[int] = set()
    pre_expand_span_ids: list[str] = []

    for run in runs:
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        hi_seq = (
            cursor_seq - 1
            if (cursor_seq is not None and run.first_seq < cursor_seq <= run.last_seq)
            else run.last_seq
        )
        if not run.settled:
            # Honor ``cursor_seq`` even on an unsettled run: ``before_id`` is
            # strictly exclusive, so rows ``>= cursor_seq`` must never be
            # loaded or emitted when paging backward inside an unsettled run.
            _fetch_seq_range(db, run.first_seq, hi_seq, covered_end, node_ranges, cancel=cancel)
            continue
        if cursor_seq is not None and run.first_seq < cursor_seq <= run.last_seq:
            # Mid-run cursor: fetch the prefix `< cursor_seq` so caller can re-project cleanly.
            _fetch_seq_range(db, run.first_seq, hi_seq, covered_end, node_ranges, cancel=cancel)
            continue
        needed_seqs.update(run.visible_seqs_by_turn)
        if display_mode == "by-response":
            needed_seqs.update(run.narration_seqs)
        segs = (
            run.segments_by_response
            if (display_mode == "by-response" and run.segments_by_response is not None)
            else run.segments_by_turn
        )
        for seg in segs:
            needed_seqs.update(seg.media_seqs)
            if (
                target_seq is not None
                and seg.first_seq is not None
                and seg.last_seq is not None
                and seg.first_seq <= target_seq <= seg.last_seq
            ):
                pre_expand_span_ids.append(seg.id)
                _fetch_seq_range(
                    db, seg.first_seq, seg.last_seq, covered_end, node_ranges, cancel=cancel
                )

    # Fetch remaining discrete visible/media seqs in bounded chunks
    missing_seqs = sorted(s for s in needed_seqs if s not in node_ranges)
    for idx in range(0, len(missing_seqs), 128):
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        chunk = missing_seqs[idx : idx + 128]
        slots = ",".join("?" for _ in chunk)
        for nid, nseq, bstart, bend in db.execute(
            f"SELECT id, seq, byte_start, byte_end FROM nodes WHERE seq IN ({slots})",
            chunk,
        ):
            s_i, e_i = int(bstart), int(bend)
            if not (0 <= s_i < e_i <= covered_end):
                raise ValueError("node byte range outside covered journal")
            node_ranges[int(nseq)] = (str(nid), s_i, e_i)
    return node_ranges, pre_expand_span_ids


def condensed_window(
    root: str | Path,
    sid: str,
    *,
    before_id: str | None = None,
    around_id: str | None = None,
    limit_turns: int = 12,
    display_mode: str = "by-turn",
    source: tuple[int, int, float] | None = None,
    prefix_ok: bool = False,
    defer_older_runs: bool = False,
    raw_batch_rows: int | None = None,
    retries_out: list[int] | None = None,
    cancel_event: threading.Event | None = None,
) -> Result:
    """Select ``limit_turns`` condensed runs and their visible/media row byte ranges in O(limit).

    Never reads the journal itself; returns the exact ``(id, byte_start, byte_end)``
    coordinates for every row the caller must ``pread`` so the caller touches only
    the visible rows and media-bearing attachment refs.

    ``defer_older_runs`` (tail/``before_id`` reads only; ``around_id`` stays
    eager): on plain-tail reads (both unsettled and settled newest runs,
    including active ``is_prefix=True`` append-prefix reads) and unsettled
    ``before_id`` reads, run a PK-only ``SELECT position`` query, fetch and
    decode ONLY the newest run's ``payload`` BLOB, and store the older ascending
    positions in :attr:`DeferredOlderRuns.older_positions` (witnessed to this
    publication). A reader whose newest run fills the wire budget never reads or
    decodes the older BLOBs; a reader that needs older runs either loads them in
    bulk via :func:`materialize_deferred_runs` or steps backward one position at
    a time via :func:`deferred_run_range_reader`. The selected positions and
    witness semantics are identical to the eager path.

    ``raw_batch_rows`` opts the backward reader into fetching only its first
    batch of a large exact unsettled tail here. The unconsumed prefix still
    gets the eager coordinate check in SQLite, without exporting its rows.
    Direct callers get all ranges unless they opt in.
    """
    limit_clamped = max(1, min(int(limit_turns), 50))
    cancel = cancel_event if cancel_event is not None else open_io.current_cancel_event()
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()

    def select(
        db: sqlite3.Connection, pub: Publication, meta: dict[str, Any]
    ) -> CondensedWindowSelection | None:
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        is_prefix = False
        if source is not None:
            is_prefix = _prefix_source(pub, source, prefix_ok)
        else:
            live = _journal_signature(pub.root, pub.sid)
            if live is not None and live != pub.signature:
                is_prefix = True
        scan = ti.ScanState.from_payload(meta["scan"])
        if scan is None:
            raise ValueError("invalid scan metadata")
        total_runs = int(meta.get("condensed_run_count", 0))
        covered_end = pub.signature[1]
        covered_last_id = str(pub.header["sig"].get("last_id") or "")
        generation = str(meta["journal_generation"])

        if total_runs == 0:
            if before_id is not None or around_id is not None:
                return None
            return CondensedWindowSelection(
                runs=[],
                node_ranges={},
                pre_expand_span_ids=(),
                target_seq=None,
                cursor_seq=None,
                has_more=False,
                has_newer=False,
                journal_generation=generation,
                source=pub.signature,
                is_prefix=is_prefix,
                covered_end=covered_end,
                covered_rows=scan.rows,
                covered_last_id=covered_last_id,
                total_runs=0,
                selected_positions=(),
            )

        target_seq: int | None = None
        cursor_seq: int | None = None
        rows_fetched: list[tuple[int, Any]] = []
        positions: list[int] = []
        newest_blob: Any = None
        pk_only_deferred = False

        if around_id is not None:
            hit = db.execute("SELECT seq FROM nodes WHERE id=?", (around_id,)).fetchone()
            if hit is None:
                return None
            target_seq = int(hit[0])
            center_row = db.execute(
                "SELECT position FROM condensed_runs WHERE first_seq<=? "
                "ORDER BY first_seq DESC, position DESC LIMIT 1",
                (target_seq,),
            ).fetchone()
            center_pos = int(center_row[0]) if center_row is not None else 0
            half = max(0, (limit_clamped - 1) // 2)
            start_pos = max(0, center_pos - half)
            end_pos = min(total_runs - 1, start_pos + limit_clamped - 1)
            start_pos = max(0, end_pos - limit_clamped + 1)
            rows_fetched = list(
                db.execute(
                    "SELECT position, payload FROM condensed_runs "
                    "WHERE position BETWEEN ? AND ? ORDER BY position ASC",
                    (start_pos, end_pos),
                ).fetchall()
            )
            positions = [int(pos) for pos, _blob in rows_fetched]
        elif before_id is not None:
            hit = db.execute("SELECT seq FROM nodes WHERE id=?", (before_id,)).fetchone()
            if hit is None:
                return None
            cursor_seq = int(hit[0])
            if defer_older_runs:
                pos_desc = [
                    int(row[0])
                    for row in db.execute(
                        "SELECT position FROM condensed_runs "
                        "WHERE first_seq<? ORDER BY position DESC LIMIT ?",
                        (cursor_seq, limit_clamped),
                    ).fetchall()
                ]
                pos_desc.reverse()
                positions = pos_desc
                if positions:
                    row_newest = db.execute(
                        "SELECT payload FROM condensed_runs WHERE position = ?",
                        (positions[-1],),
                    ).fetchone()
                    if row_newest is None:
                        raise ValueError("missing newest condensed_run row")
                    newest_blob = row_newest[0]
                    pk_only_deferred = True
            else:
                desc = list(
                    db.execute(
                        "SELECT position, payload FROM condensed_runs "
                        "WHERE first_seq<? ORDER BY position DESC LIMIT ?",
                        (cursor_seq, limit_clamped),
                    ).fetchall()
                )
                desc.reverse()
                rows_fetched = desc
                positions = [int(pos) for pos, _blob in rows_fetched]
        else:
            if defer_older_runs:
                # PK-only scan avoids reading multi-hundred-KiB older ``payload``
                # BLOB overflow pages when the newest run alone fills the page
                # budget (both settled and unsettled tails, including active
                # ``is_prefix=True`` sessions).
                pos_desc = [
                    int(row[0])
                    for row in db.execute(
                        "SELECT position FROM condensed_runs ORDER BY position DESC LIMIT ?",
                        (limit_clamped,),
                    ).fetchall()
                ]
                pos_desc.reverse()
                positions = pos_desc
                if positions:
                    row_newest = db.execute(
                        "SELECT payload FROM condensed_runs WHERE position = ?",
                        (positions[-1],),
                    ).fetchone()
                    if row_newest is None:
                        raise ValueError("missing newest condensed_run row")
                    newest_blob = row_newest[0]
                    pk_only_deferred = True
            else:
                desc = list(
                    db.execute(
                        "SELECT position, payload FROM condensed_runs "
                        "ORDER BY position DESC LIMIT ?",
                        (limit_clamped,),
                    ).fetchall()
                )
                desc.reverse()
                rows_fetched = desc
                positions = [int(pos) for pos, _blob in rows_fetched]

        has_more = bool(positions and positions[0] > 0)
        has_newer = bool(positions and positions[-1] < total_runs - 1)

        def witness() -> PublicationWitness:
            return PublicationWitness(
                pub,
                pub.path,
                pub.signature,
                generation,
                *_file_identity(pub.path),
                is_prefix=is_prefix,
            )

        runs: list[CondensedRunSummary] = []
        deferred: DeferredOlderRuns | None = None
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        if pk_only_deferred:
            # Decode the newest run once and reuse it below so eager-shaped
            # reads (e.g. ``before_id`` on a settled run) never pay N+1 decodes.
            newest = _condensed_run(newest_blob)
            if len(positions) > 1 and (before_id is None or not newest.settled):
                # Capture the witness HERE, while this publication's handle is open:
                # it is what proves a later materialization reads these same bytes.
                deferred = DeferredOlderRuns(
                    witness=witness(),
                    rows=(),
                    cursor_seq=cursor_seq,
                    target_seq=target_seq,
                    display_mode=display_mode,
                    covered_end=covered_end,
                    older_positions=tuple(positions[:-1]),
                )
                runs = [newest]
            elif len(positions) > 1:
                older_pos = tuple(positions[:-1])
                placeholders = ",".join("?" for _ in older_pos)
                older_rows = list(
                    db.execute(
                        f"SELECT position, payload FROM condensed_runs "
                        f"WHERE position IN ({placeholders}) ORDER BY position ASC",
                        older_pos,
                    ).fetchall()
                )
                if len(older_rows) != len(older_pos):
                    raise ValueError("missing condensed_runs rows")
                runs = []
                for _pos, blob in older_rows:
                    if cancel is not None and cancel.is_set():
                        raise open_io.FlightCancelled()
                    runs.append(_condensed_run(blob))
                runs.append(newest)
            else:
                runs = [newest]
        else:
            runs = []
            for _pos, blob in rows_fetched:
                if cancel is not None and cancel.is_set():
                    raise open_io.FlightCancelled()
                runs.append(_condensed_run(blob))

        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        raw_ranges = None
        if (
            raw_batch_rows is not None
            and raw_batch_rows > 0
            and runs
            and not runs[-1].settled
            and not has_newer
            and around_id is None
            and (cursor_seq is None or runs[-1].first_seq < cursor_seq <= runs[-1].last_seq)
        ):
            tail = runs[-1]
            hi = tail.last_seq if cursor_seq is None else cursor_seq - 1
            lo = hi - raw_batch_rows + 1
            if lo > tail.first_seq:
                # Even a bad coordinate that the wire budget would never reach
                # invalidated the eager selection. Keep that fail-closed rule:
                # this is a linear SQLite check, NOT a prefix fetch into Python.
                # Eager SQLite also decodes every TEXT id. Only skip printable
                # ASCII; GLOB stops at NUL, so check that separately. Unusual
                # but valid ids and non-integer coordinates take the eager path.
                suspect = db.execute(
                    "SELECT 1 FROM nodes WHERE seq BETWEEN ? AND ? AND ("
                    "typeof(byte_start) != 'integer' OR typeof(byte_end) != 'integer' "
                    "OR byte_start < 0 OR byte_end <= byte_start OR byte_end > ? "
                    "OR typeof(id) != 'text' OR id GLOB '*[^ -~]*' OR instr(id, char(0)) > 0) "
                    "LIMIT 1",
                    (tail.first_seq, lo - 1, covered_end),
                ).fetchone()
                if suspect is None:
                    raw_ranges = DeferredRawRanges(
                        deferred.witness if deferred else witness(), lo, hi
                    )

        node_ranges, pre_expand_span_ids = _fetch_run_ranges(
            db,
            runs if raw_ranges is None else runs[:-1],
            cursor_seq=cursor_seq,
            target_seq=target_seq,
            display_mode=display_mode,
            covered_end=covered_end,
            cancel=cancel,
        )
        if raw_ranges is not None:
            _fetch_seq_range(
                db,
                raw_ranges.loaded_from,
                raw_ranges.loaded_through,
                covered_end,
                node_ranges,
                cancel=cancel,
            )
            # On an append-prefix tail read, extending the unsettled tail into
            # the appended suffix can cross silent trailing rows in
            # ``(tail.last_seq, covered_rows)``. Fetch that small trailing gap
            # on this handle so Step 1 avoids a second SQLite open, while
            # ignoring corrupt trailing rows here so non-extended reads keep
            # exact eager parity.
            if (
                is_prefix
                and cursor_seq is None
                and raw_batch_rows is not None
                and raw_ranges.loaded_through < scan.rows - 1
                and (scan.rows - 1 - raw_ranges.loaded_through) <= raw_batch_rows
            ):
                trailing: dict[int, tuple[str, int, int]] = {}
                try:
                    _fetch_seq_range(
                        db,
                        raw_ranges.loaded_through + 1,
                        scan.rows - 1,
                        covered_end,
                        trailing,
                        cancel=cancel,
                    )
                except ValueError:
                    trailing = {}
                else:
                    node_ranges.update(trailing)
                    raw_ranges = replace(raw_ranges, loaded_through=scan.rows - 1)
        return CondensedWindowSelection(
            runs=runs,
            node_ranges=node_ranges,
            pre_expand_span_ids=tuple(pre_expand_span_ids),
            target_seq=target_seq,
            cursor_seq=cursor_seq,
            has_more=has_more,
            has_newer=has_newer,
            journal_generation=generation,
            source=pub.signature,
            is_prefix=is_prefix,
            covered_end=covered_end,
            covered_rows=scan.rows,
            covered_last_id=covered_last_id,
            total_runs=total_runs,
            selected_positions=tuple(positions),
            deferred_older=deferred,
            raw_ranges=raw_ranges,
        )

    def _promote_condensed_window(
        _pub: Publication,
        selection: CondensedWindowSelection | None,
        live_after: tuple[int, int, float],
    ) -> CondensedWindowSelection | None:
        if selection is None:
            return None
        promoted_deferred = selection.deferred_older
        if promoted_deferred is not None and not promoted_deferred.witness.is_prefix:
            promoted_deferred = replace(
                promoted_deferred,
                witness=replace(promoted_deferred.witness, is_prefix=True),
            )
        promoted_raw = selection.raw_ranges
        if promoted_raw is not None and not promoted_raw.witness.is_prefix:
            promoted_raw = replace(
                promoted_raw,
                witness=replace(promoted_raw.witness, is_prefix=True),
            )
        return replace(
            selection,
            is_prefix=True,
            live_source=live_after,
            deferred_older=promoted_deferred,
            raw_ranges=promoted_raw,
        )

    result = _read(
        root,
        sid,
        select,
        prefix_ok=prefix_ok,
        witness_file=around_id is None and (defer_older_runs or raw_batch_rows is not None),
        retries_out=retries_out,
        accept_grown_prefix=_promote_condensed_window if prefix_ok else None,
        cancel_event=cancel,
    )
    if result.state == "ready" and result.value is None:
        return Result("missing")
    return result


def _witnessed_meta(db: sqlite3.Connection) -> tuple[tuple[Any, Any, Any], str]:
    """``(journal signature, generation)`` as this file's metadata states them.

    A read/parse error here propagates like any other materialization error.
    """
    row = db.execute("SELECT payload FROM meta LIMIT 1").fetchone()
    meta = json.loads(row[0])
    sig = meta["sig"]
    return (sig["inode"], sig["size"], sig["mtime"]), str(meta["journal_generation"])


def materialize_deferred_runs(
    deferred: DeferredOlderRuns,
    *,
    cancel_event: threading.Event | None = None,
) -> tuple[list[CondensedRunSummary], dict[int, tuple[str, int, int]]]:
    """Decode and fetch the older runs a deferred selection held back.

    Re-opens the SAME publication file and proves it is unchanged (stat identity,
    journal signature, generation) before loading any PK-deferred blobs, decoding
    them, and running the shared :func:`_fetch_run_ranges` with the selection's
    own cursor/target/mode, so the result is exactly what the eager
    ``condensed_window`` would have returned for those runs. Returns
    ``(older_runs, their node_ranges)``.

    Raises :class:`DeferredWitnessLost` when that proof fails, or when a read error
    happens on a publication that is no longer current (``_read`` would have
    retried that from the top). Any other error propagates: the caller maps it to
    the route an eager select error takes (``_read`` -> ``Result("corrupt")``).
    """
    cancel = cancel_event if cancel_event is not None else open_io.current_cancel_event()
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    with _witnessed_reader(deferred.witness) as db:
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        if deferred.older_positions:
            positions = deferred.older_positions
            placeholders = ",".join("?" for _ in positions)
            fetched = list(
                db.execute(
                    f"SELECT position, payload FROM condensed_runs "
                    f"WHERE position IN ({placeholders}) ORDER BY position ASC",
                    positions,
                ).fetchall()
            )
            if len(fetched) != len(positions):
                raise ValueError("missing deferred condensed_runs rows")
            runs: list[CondensedRunSummary] = []
            for _pos, blob in fetched:
                if cancel is not None and cancel.is_set():
                    raise open_io.FlightCancelled()
                runs.append(_condensed_run(blob))
        else:
            runs = []
            for _pos, blob in deferred.rows:
                if cancel is not None and cancel.is_set():
                    raise open_io.FlightCancelled()
                runs.append(_condensed_run(blob))
        node_ranges, _pre_expand = _fetch_run_ranges(
            db,
            runs,
            cursor_seq=deferred.cursor_seq,
            target_seq=deferred.target_seq,
            display_mode=deferred.display_mode,
            covered_end=deferred.covered_end,
            cancel=cancel,
        )
    return runs, node_ranges


class DeferredRunReader:
    """Witnessed reader for stepping backward through :class:`DeferredOlderRuns`.

    Fetches one PK-deferred ``payload`` BLOB at a time on demand via
    :meth:`load_run` so stepping back into a single older run never reads the
    remaining older runs' BLOBs from SQLite, and fetches byte ranges via
    :meth:`fetch_ranges` (or direct call) on the same witnessed connection.
    """

    __slots__ = ("_db", "_deferred", "_cancel")

    def __init__(
        self,
        db: sqlite3.Connection,
        deferred: DeferredOlderRuns,
        cancel: threading.Event | None = None,
    ) -> None:
        self._db = db
        self._deferred = deferred
        self._cancel = cancel

    def load_run(self, index: int) -> CondensedRunSummary:
        """Load and decode the deferred run at ascending slot ``index``."""
        if self._cancel is not None and self._cancel.is_set():
            raise open_io.FlightCancelled()
        if self._deferred.older_positions:
            pos = self._deferred.older_positions[index]
            row = self._db.execute(
                "SELECT payload FROM condensed_runs WHERE position = ?", (pos,)
            ).fetchone()
            if row is None:
                raise ValueError(f"missing deferred condensed_run at position {pos}")
            return _condensed_run(row[0])
        return _condensed_run(self._deferred.rows[index][1])

    def fetch_ranges(self, runs: Sequence[CondensedRunSummary]) -> dict[int, tuple[str, int, int]]:
        node_ranges, _pre_expand = _fetch_run_ranges(
            self._db,
            runs,
            cursor_seq=self._deferred.cursor_seq,
            target_seq=self._deferred.target_seq,
            display_mode=self._deferred.display_mode,
            covered_end=self._deferred.covered_end,
            cancel=self._cancel,
        )
        return node_ranges

    def __call__(self, runs: Sequence[CondensedRunSummary]) -> dict[int, tuple[str, int, int]]:
        return self.fetch_ranges(runs)


@contextmanager
def deferred_run_range_reader(
    deferred: DeferredOlderRuns,
    *,
    cancel_event: threading.Event | None = None,
) -> Iterator[DeferredRunReader]:
    """One witnessed handle for loading deferred run BLOBs and byte ranges.

    Same proof and per-run range query as :func:`materialize_deferred_runs`, so a
    budget-aware reader can load, decode, and cost runs newest-first one position
    at a time and fetch ranges only for the suffix it keeps instead of reading
    every held-back run.
    """
    cancel = cancel_event if cancel_event is not None else open_io.current_cancel_event()
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    with _witnessed_reader(deferred.witness) as db:
        yield DeferredRunReader(db, deferred, cancel=cancel)


def decode_deferred_run(payload: Any) -> CondensedRunSummary:
    """Decode one held-back run blob from :attr:`DeferredOlderRuns.rows`."""
    return _condensed_run(payload)


RawRangeFetch = Callable[[int, int], dict[int, tuple[str, int, int]]]


def _witness_current(wit: PublicationWitness) -> bool:
    """Whether ``wit``'s canonical head and journal still satisfy its read contract."""
    if wit.is_prefix:
        return _prefix_current(wit.pub)
    return _current(wit.pub)


@contextmanager
def raw_range_reader(
    witness: PublicationWitness,
    *,
    cancel_event: threading.Event | None = None,
) -> Iterator[RawRangeFetch]:
    """Share one immutable handle for the rest of a single backward span.

    Open only if the first batch doesn't suffice or needs a replay proof.
    ExitStack closes on budget exit, retry, or cancellation during journal I/O.
    """
    cancel = cancel_event if cancel_event is not None else open_io.current_cancel_event()
    with ExitStack() as stack:
        db: sqlite3.Connection | None = None

        def fetch(lo: int, hi: int) -> dict[int, tuple[str, int, int]]:
            nonlocal db
            if cancel is not None and cancel.is_set():
                raise open_io.FlightCancelled()
            if db is None:
                if not _witness_current(witness):
                    raise DeferredWitnessLost("publication moved before batch read")
                db = stack.enter_context(_witnessed_reader(witness))
            ranges: dict[int, tuple[str, int, int]] = {}
            _fetch_seq_range(db, lo, hi, witness.signature[1], ranges, cancel=cancel)
            return ranges

        yield fetch
        if db is not None:
            # The handle pins the same immutable bytes between batches. Recheck
            # generation before accepting the span; _witnessed_reader brackets
            # the file identity and checks the canonical head on exit.
            try:
                meta = _witnessed_meta(db)
            except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, IndexError) as exc:
                raise DeferredWitnessLost("publication metadata lost during span") from exc
            if meta != (witness.signature, witness.journal_generation):
                raise DeferredWitnessLost("publication signature/generation moved")


@contextmanager
def _witnessed_reader(wit: PublicationWitness) -> Iterator[sqlite3.Connection]:
    """Bracket each reopen: even an identical-token replacement changes inode."""
    pub = wit.pub

    def check_file() -> None:
        try:
            identity = _file_identity(wit.path)
        except OSError as exc:
            raise DeferredWitnessLost(f"publication gone: {exc}") from exc
        if identity != (wit.st_dev, wit.st_ino, wit.st_size, wit.st_mtime_ns):
            raise DeferredWitnessLost("publication file replaced")

    check_file()
    try:
        with closing(sqlite3.connect(pub.path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            _configure_read_db(db)
            # Signature and generation first, so a different publication is reported
            # as a lost witness (redo) and never as corruption of this one.
            if _witnessed_meta(db) != (wit.signature, wit.journal_generation):
                raise DeferredWitnessLost("publication signature/generation moved")
            _meta(db, pub)
            yield db
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, IndexError) as exc:
        # Mirror ``_read``: an error on a publication that moved is a retry from the
        # top (here: the caller's eager redo), on a current one it is corruption.
        check_file()
        if not (_current(pub) or _prefix_current(pub)):
            raise DeferredWitnessLost(f"publication moved during read: {exc}") from exc
        raise
    check_file()
    if not _witness_current(wit):
        raise DeferredWitnessLost("publication moved during read")


def schedule_materialize(root: str | Path, sid: str, index: ti.TranscriptIndex) -> None:
    """Offer a completed derivation for publication, coalesced onto an idle timer.

    NEVER PUBLISHES FROM HERE (QA round 4, cell 2, measured on a real daemon).
    This is called from the read paths an open is already waiting on
    (``checkpoints_view``, the frame's probe), and a build started there competes
    with the answer that open needs: a 13-way burst published **0/13** while the
    opens ran, and the publications that did land took **23.2-106.3 s** each. So
    this only records the LATEST derivation for the session and (re)arms that
    session's single idle timer; ``_publish_when_idle`` does the work once the
    session has been quiet for ``_MATERIALIZE_IDLE_S``. A newer derivation replaces
    the pending one instead of queueing behind it, and a session busy with its own
    refresh keeps deferring — never churning, because one timer per session is all
    that is ever armed.

    ``_MATERIALIZE_MAX`` bounds how many builds run concurrently after idle.
    """
    if not index.journal_generation:
        return
    if failed(root, sid, source_of(index)):
        return
    # ONE head read, not two (round-3 N2): the token this pass would publish is
    # derived from the index it was handed, and the head only has to say whether
    # that exact derivation is already on disk.
    if _companion_exists(root, sid, index):
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # A worker thread cannot own a timer; the loop-side callers arm it.
        return
    key = ti._key(root, sid)
    _queue_pending(key, (root, index, loop))
    _arm(key, sid, loop)


def _companion_exists(root: str | Path, sid: str, index: ti.TranscriptIndex) -> bool:
    """Whether a readable companion already exists for THIS index's derivation.

    Deliberately does not consult the canonical head: the caller holds the
    completed derivation, so the only question left is whether its token is
    published — and the head would be a second read of the same document the
    caller just wrote.
    """
    values = {
        "version": ti.TRANSCRIPT_INDEX_VERSION,
        "sig": index.sig,
        "scan": index.scan.to_payload(),
        "journal_generation": index.journal_generation,
    }
    root_path = Path(root)
    try:
        return any(
            _path(root_path, sid, _token_for(values, schema=candidate_schema)).is_file()
            for candidate_schema in _readable_schemas()
        )
    except ValueError:
        return False


def collect(root: str | Path, sid: str, token: str | None) -> None:
    """Bounded retention for this publisher: the referenced token plus a window.

    The companion files are a cache this writer made, never session evidence, and
    a failure to remove is treated as RETAINED rather than as an error: the only
    cost is disk, and the canonical head never references a token it does not
    name. Open readers hold descriptors, so reclaiming a path a request already
    opened cannot pull data out from under it; a reader that only kept a PATH
    re-reads the head and retries (see :func:`_read`).

    Session directories whose canonical index is gone (a deleted session) are
    swept by :func:`_sweep_orphans` from the same call, and temp files a KILLED
    writer left behind by :func:`_sweep_dead_writer_temps`.
    """
    directory = _directory(Path(root))
    current = token if isinstance(token, str) else None
    session = directory / sid
    try:
        files = sorted(
            (
                path
                for path in session.iterdir()
                if path.suffix in {".sqlite", ".json"} and path.name != _LATEST_FILENAME
            ),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )
    except OSError:
        return
    keep = {current} if isinstance(current, str) else set()
    for path in files:
        if len(keep) >= _RETAIN_PREVIOUS + 1:
            break
        keep.add(path.stem.split(".")[0])
    for path in files:
        if path.stem.split(".")[0] in keep:
            continue
        try:
            path.unlink()
        except OSError:
            pass
    _sweep_orphans(root, directory, sid)
    _sweep_dead_writer_temps(directory, sid)


def _sweep_orphans(root: str | Path, directory: Path, sid: str, limit: int = 64) -> None:
    """Reclaim read models of deleted sessions, bounded and never mid-write."""
    global _ORPHAN_SWEEP_CURSOR
    cutoff = time.time() - _ORPHAN_GRACE_S
    try:
        others = sorted(
            entry.name
            for entry in os.scandir(directory)
            if entry.name != sid and entry.is_dir(follow_symlinks=False)
        )
    except OSError:
        return
    if not others:
        return
    step = max(1, int(limit))
    start = _ORPHAN_SWEEP_CURSOR % len(others)
    picked = (others[start:] + others[:start])[:step]
    _ORPHAN_SWEEP_CURSOR = (start + len(picked)) % len(others)
    for name in picked:
        session_dir = directory / name
        try:
            if ti.index_path(root, name).exists():
                continue
            children = list(session_dir.iterdir())
            if any(child.stat().st_mtime > cutoff for child in children):
                continue
            for child in children:
                try:
                    st = os.lstat(child)
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode):
                    child.unlink(missing_ok=True)
            # The directory itself is LEFT IN PLACE. Removing it would make this
            # cache module a directory remover, and the store's guard
            # (tests/unit/session/test_no_session_deletion.py) treats that shape as
            # a session-deletion surface wherever it appears — an empty directory of
            # a few hundred bytes is not worth an allow-list exception on that
            # guard, and the next publication for that session reuses the path.
        except OSError:
            continue


def _sweep_dead_writer_temps(directory: Path, sid: str, limit: int = _TEMP_SWEEP_DIRS) -> None:
    """Unlink temp FILES whose writer is provably gone, bounded per call.

    WHY. :func:`publish` and :func:`write_naming` build into a pid-led temp and
    remove it in a ``finally`` — which never runs when the process is KILLED
    (an update restart, a resource guard, SIGKILL). Nothing else ever names those
    files: :func:`collect` only ranks ``.sqlite``/``.json`` and :func:`_sweep_orphans`
    only visits deleted sessions, so on the operator's store ~961 of them
    (~1.46 GiB, many SQLite ``-journal`` siblings) accumulated. They are harness
    state under the config dir, which the operator's guardrail refuses to let an
    agent hand-delete, so the runtime must reclaim them itself.

    INVARIANT — a temp is removed only when ALL hold:

    - its name matches :data:`_WRITER_TEMP` (never a ``.sqlite``/``.json``
      companion or sidecar, never anything else in the directory);
    - its pid is not THIS process's (our own build may be mid-write);
    - its mtime is older than :data:`_ORPHAN_GRACE_S` (a slow build by a live
      peer is still writing it);
    - the pid is DEAD (:func:`procstate.pid_liveness` is ``False``), or it is held
      by a process that started after the file was last written — the writer
      had to start before writing, so that holder is a stranger on a reused pid.

    Any doubt (liveness ``None``, an unreadable start) KEEPS the file: the cost of
    a wrong keep is disk until the next sweep; the cost of a wrong delete is a
    live peer's build failing at its ``replace``. FILES ONLY: like
    :func:`_sweep_orphans` this never removes a directory (see the guard in
    tests/unit/session/test_no_session_deletion.py).
    """
    global _TEMP_SWEEP_CURSOR
    cutoff = time.time() - _ORPHAN_GRACE_S
    me = os.getpid()
    try:
        others = sorted(
            entry.name
            for entry in os.scandir(directory)
            if entry.name != sid and entry.is_dir(follow_symlinks=False)
        )
    except OSError:
        return
    picked: list[str] = [sid]
    if others:
        start = _TEMP_SWEEP_CURSOR % len(others)
        picked += (others[start:] + others[:start])[:limit]
        _TEMP_SWEEP_CURSOR = start + min(limit, len(others))
    candidates: list[tuple[Path, int, float]] = []
    for name in picked:
        try:
            with os.scandir(directory / name) as entries:
                for entry in entries:
                    match = _WRITER_TEMP.match(entry.name)
                    if match is None or not entry.is_file(follow_symlinks=False):
                        continue
                    pid = int(match.group("pid"))
                    mtime = entry.stat(follow_symlinks=False).st_mtime
                    if pid != me and mtime < cutoff:
                        candidates.append((Path(entry.path), pid, mtime))
        except OSError:
            continue
    if not candidates:
        return
    liveness = {pid: procstate.pid_liveness(pid) for pid in {pid for _, pid, _ in candidates}}
    started = procstate.start_epochs(pid for pid, alive in liveness.items() if alive)
    for path, pid, mtime in candidates:
        alive = liveness.get(pid)
        if alive is None:
            continue  # unprovable: keep
        if alive:
            began = started.get(pid)
            if began is None or began <= mtime + _PID_REUSE_SLACK_S:
                continue  # the writer itself (or unknowable): keep
        try:
            path.unlink(missing_ok=True)
        except OSError:
            continue


def page_source(pages: list[Any]) -> tuple[int, int, float] | None:
    """Require every page's original read witness, not a current-path guess."""
    sources = [page.source_signature for page in pages]
    return sources[0] if sources and all(s == sources[0] for s in sources) else None


def apply_order(answer: dict[str, Any], facts: FrameFacts) -> bool:
    """Attach only the already-materialized source facts (no loop-side I/O).

    ``journal_ordinals`` describes what THIS answer serves plus the ids the
    caller asked about — never a row a cap dropped — which is the same rule
    ``apply_journal_order`` applies against a resident index.
    """
    if any(row["id"] not in facts.rows for row in answer["entries"]):
        return False
    answer["entries"] = [{**row, "journal_seq": facts.rows[row["id"]]} for row in answer["entries"]]
    answer["journal_order_state"] = "ready"
    answer["journal_generation"] = facts.generation
    # ``journal_seq`` rides each row above; ``journal_ordinals`` carries the ids
    # the caller ASKED about plus the genuine OPENERS of what this answer serves —
    # exactly what ``apply_journal_order`` emits against a resident index. A row
    # the cap dropped contributes neither, which is the pre-fix defect (a
    # ``limit=5`` page answered an opener belonging to a row it never served).
    served = list(dict.fromkeys([row["id"] for row in answer["entries"]] + list(facts.ordinals)))
    ordinals = {id_: facts.rows[id_] for id_ in facts.ordinals if id_ in facts.rows}
    for id_ in served:
        opener = facts.openers.get(id_)
        if opener is not None:
            ordinals[opener[0]] = opener[1]
    answer["journal_ordinals"] = ordinals
    answer["journal_missing_ids"] = facts.missing_ids
    return True


def _estimate_manifest_bytes(checkpoints: list[dict[str, Any]], naming: dict[str, Any]) -> int:
    """Cheap approximate resident byte weight for one ``_MANIFEST_MEMO`` entry."""
    total = 256
    for item in checkpoints:
        text = item.get("text")
        cid = item.get("id")
        total += (
            256
            + (len(text) if isinstance(text, str) else 0)
            + (len(cid) if isinstance(cid, str) else 0)
        )
    items = naming.get("items") if isinstance(naming, dict) else None
    if isinstance(items, dict):
        for k, v in items.items():
            total += 128 + (len(k) if isinstance(k, str) else 0)
            if isinstance(v, dict):
                name = v.get("name")
                summary = v.get("summary")
                total += (len(name) if isinstance(name, str) else 0) + (
                    len(summary) if isinstance(summary, str) else 0
                )
    return total


def _memo_touch_locked(key: tuple[str, str], memo: tuple[Any, ...]) -> None:
    if _MANIFEST_MEMO.get(key) is memo:
        _MANIFEST_MEMO[key] = _MANIFEST_MEMO.pop(key)


def _memo_store_locked(key: tuple[str, str], memo: tuple[Any, ...], size: int) -> None:
    global _MANIFEST_MEMO_BYTES
    prev_size = _MANIFEST_MEMO_SIZES.pop(key, None)
    if prev_size is not None:
        _MANIFEST_MEMO.pop(key, None)
        _MANIFEST_MEMO_BYTES = max(0, _MANIFEST_MEMO_BYTES - prev_size)
    if size > _MANIFEST_MEMO_MAX_BYTES:
        return
    while _MANIFEST_MEMO and (
        len(_MANIFEST_MEMO) >= _MANIFEST_MEMO_CAP
        or _MANIFEST_MEMO_BYTES + size > _MANIFEST_MEMO_MAX_BYTES
    ):
        evicted_key = next(iter(_MANIFEST_MEMO))
        _MANIFEST_MEMO.pop(evicted_key, None)
        evicted_size = _MANIFEST_MEMO_SIZES.pop(evicted_key, 0)
        _MANIFEST_MEMO_BYTES = max(0, _MANIFEST_MEMO_BYTES - evicted_size)
    _MANIFEST_MEMO[key] = memo
    _MANIFEST_MEMO_SIZES[key] = size
    _MANIFEST_MEMO_BYTES += size


def checkpoint_manifest(root: str | Path, sid: str, *, prefix_ok: bool = False) -> Result:
    """Complete O(output) rail, never a capped frame slice labelled complete.

    The manifest is re-derived from cached checkpoint/naming objects when the
    canonical document and its naming sidecar are byte-for-byte the same pair,
    because two stats are what separates a resident-fast-path poll (6-38 ms) from
    re-opening SQLite and rebuilding the projection on every poll (79-104 ms).
    Naming STATE is still evaluated per call, so a cooldown expiry is visible
    without a new publication.

    When ``prefix_ok=True`` and the live journal extends the companion on the
    same ``(inode, journal_generation)`` (including via ``latest.json``), neutral
    appended rows return ``Result("ready", manifest)`` while non-neutral rows
    return ``Result("building", manifest)`` carrying the covered prefix
    checkpoints — avoiding any synchronous ``.snapshot`` JSON decode.
    """
    key = (str(root), sid)
    probe = header(root, sid, prefix_ok=prefix_ok)
    live_sig: tuple[int, int, float] | None = None
    if probe.state == "ready":
        live_sig = _journal_signature(probe.value.root, sid)
    elif prefix_ok and probe.state == "stale" and isinstance(probe.value, Publication):
        live_sig = _journal_signature(probe.value.root, sid)
        if not _extends(probe.value, live_sig):
            return probe
    else:
        return probe

    def _naming_id_for_manifest(current: Publication) -> tuple[int, int, int] | None:
        canonical = _canonical_naming_pub(current)
        if canonical is not None:
            cid = _naming_identity(canonical)
            if cid is not None:
                return cid
        nid = _naming_identity(current)
        if nid is not None or not prefix_ok:
            return nid
        head_tok = _head_token(current.root, sid)
        if head_tok is None or head_tok == current.token_id:
            return None
        head_pub = Publication(
            current.root,
            sid,
            current.header,
            current.identity,
            current.built_at,
            _path(current.root, sid, head_tok),
            head_tok,
            schema=SCHEMA,
        )
        return _naming_identity(head_pub)

    with _MEMO_LOCK:
        memo = _MANIFEST_MEMO.get(key)
    if memo is not None:
        m_token, identity, naming_identity, built_at, m_sig, checkpoints, naming = memo
        if (
            m_token == probe.value.token_id
            and identity == probe.value.identity
            and _naming_id_for_manifest(probe.value) == naming_identity
        ):
            if probe.state == "ready" and m_sig == live_sig:
                with _MEMO_LOCK:
                    _memo_touch_locked(key, memo)
                pub = Publication(
                    probe.value.root,
                    sid,
                    probe.value.header,
                    identity,
                    built_at,
                    probe.value.path,
                    probe.value.token,
                    schema=probe.value.schema,
                )
                return Result("ready", _manifest(sid, pub, checkpoints, naming))
            if prefix_ok and probe.state == "stale" and live_sig is not None:
                # Reuse cached prefix checkpoints ONLY when the resolved publication
                # still matches ``m_token`` and against a fresh journal signature
                # (prevents returning T1's checkpoints stamped ``ready`` under T2).
                def _check_tail(
                    db: sqlite3.Connection, current: Publication, meta: dict[str, Any]
                ) -> str | None:
                    if current.token_id != m_token:
                        return None
                    fresh_sig = _journal_signature(current.root, sid)
                    if fresh_sig is None:
                        return None
                    try:
                        _tail_ordinals(db, current, meta, fresh_sig, True)
                        return "ready"
                    except ValueError:
                        return "building"

                tail_res = _read(root, sid, _check_tail, with_publication=True, prefix_ok=True)
                if tail_res.state == "ready":
                    resolved, mstate = tail_res.value
                    if mstate is not None and resolved.token_id == m_token:
                        with _MEMO_LOCK:
                            _memo_touch_locked(key, memo)
                        return Result(
                            mstate, _manifest(sid, resolved, checkpoints, naming, state=mstate)
                        )

    def _load_naming_for_manifest(current: Publication) -> dict[str, Any]:
        try:
            return _read_naming(current)
        except FileNotFoundError:
            if not prefix_ok:
                raise
            # A prefix resolved through latest.json may pair with a newer head's
            # naming sidecar after collection; read it only when exact sidecar is absent.
            head_tok = _head_token(current.root, sid)
            if head_tok is None or head_tok == current.token_id:
                raise
            head_pub = Publication(
                current.root,
                sid,
                current.header,
                current.identity,
                current.built_at,
                _path(current.root, sid, head_tok),
                head_tok,
                schema=SCHEMA,
            )
            return _naming(head_pub)

    def select(db: sqlite3.Connection, current: Publication, meta: dict[str, Any]) -> Any:
        naming = _load_naming_for_manifest(current)
        rows = db.execute("SELECT position,payload FROM checkpoints ORDER BY position").fetchall()
        expected_count = meta["checkpoint_count"]
        if len(rows) != expected_count:
            raise ValueError("incomplete manifest")
        parts: list[str] = []
        decompress = zlib.decompress
        for expected, (position, payload) in enumerate(rows):
            if position != expected:
                raise ValueError("incomplete checkpoint projection")
            if isinstance(payload, str):
                parts.append(payload)
            elif isinstance(payload, (bytes, bytearray, memoryview)):
                parts.append(decompress(bytes(payload)).decode("utf-8"))
            else:
                parts.append(str(payload))
        decoded = json.loads("[" + ",".join(parts) + "]") if parts else []
        # Validate exact Checkpoint payload contract without constructing and
        # immediately discarding 18k+ dataclass instances + to_payload() dicts.
        checkpoints: list[dict[str, Any]] = []
        for item in decoded:
            if not isinstance(item, dict):
                raise ValueError("invalid packed record")
            try:
                cid = item["id"]
                ckind = item["kind"]
                cturn = item["turn"]
                cts = item["ts"]
                cseq = item["seq"]
                ctext = item["text"]
                outcome = item.get("outcome")
                entry: dict[str, Any] = {
                    "id": cid if isinstance(cid, str) else str(cid),
                    "kind": ckind if isinstance(ckind, str) else str(ckind),
                    "turn": cturn if type(cturn) is int else int(cturn),
                    "ts": cts if type(cts) is float else float(cts),
                    "seq": cseq if type(cseq) is int else int(cseq),
                    "text": ctext if isinstance(ctext, str) else str(ctext),
                }
                if outcome is not None:
                    entry["outcome"] = outcome if isinstance(outcome, str) else str(outcome)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("incomplete checkpoint projection") from exc
            checkpoints.append(entry)
        live = _journal_signature(current.root, sid)
        is_exact = live is None or live == current.signature
        if is_exact:
            return "ready", naming, checkpoints
        # Check whether appended rows are strictly run/checkpoint-neutral.
        try:
            _tail_ordinals(db, current, meta, live, True)
            return "ready", naming, checkpoints
        except ValueError:
            return "building", naming, checkpoints

    result = _read(root, sid, select, with_publication=True, prefix_ok=prefix_ok)
    if result.state != "ready":
        return result
    resolved, (manifest_state, naming, checkpoints) = result.value
    memo_entry = (
        resolved.token_id,
        resolved.identity,
        _naming_id_for_manifest(resolved),
        resolved.built_at,
        resolved.signature,
        checkpoints,
        naming,
    )
    memo_size = _estimate_manifest_bytes(checkpoints, naming)
    with _MEMO_LOCK:
        _memo_store_locked(key, memo_entry, memo_size)
    return Result(
        manifest_state, _manifest(sid, resolved, checkpoints, naming, state=manifest_state)
    )


def reset_for_tests() -> None:
    """Drop in-process memo/failure/migration state (tests only, never production)."""
    global _MANIFEST_MEMO_BYTES
    with _MEMO_LOCK:
        _MANIFEST_MEMO.clear()
        _MANIFEST_MEMO_SIZES.clear()
        _MANIFEST_MEMO_BYTES = 0
        _BUILDING.clear()
    _FAILED.clear()
    _PENDING.clear()
    for handle in list(_TIMERS.values()):
        handle.cancel()
    _TIMERS.clear()
    # A build that was still running when the suite moved on leaves its slot
    # taken; a fresh semaphore is what makes the next test start from a known
    # pool state.
    globals()["_MATERIALIZE_SLOTS"] = threading.BoundedSemaphore(_MATERIALIZE_MAX)
    for task in list(_MIGRATIONS.values()):
        task.cancel()
    _MIGRATIONS.clear()


def _naming_identity(pub: Publication) -> tuple[int, int, int] | None:
    try:
        return _identity(pub.naming_path.stat())
    except OSError:
        return None


def _manifest(
    sid: str,
    pub: Publication,
    checkpoints: list[dict[str, Any]],
    naming: dict[str, Any],
    *,
    state: str = "ready",
) -> dict[str, Any]:
    from local_operator.session import checkpoint_naming

    naming_state_fn = checkpoint_naming.naming_state
    section = naming if isinstance(naming, dict) else {}
    raw_items = (
        section.get("items") if section.get("prompt_version") == ti.NAMING_PROMPT_VERSION else {}
    )
    items = raw_items if isinstance(raw_items, dict) else {}
    kind_user = ti.KIND_USER
    kind_comp = ti.KIND_COMPLETION
    users = {c["turn"]: c["id"] for c in checkpoints if c["kind"] == kind_user} if items else {}
    default_naming: dict[str, Any] | None = None
    if not items:
        default_state = naming_state_fn(None)
        default_naming = {"state": default_state, "name": None, "summary": None}
    out_entries: list[dict[str, Any]] = []
    for c in checkpoints:
        entry = dict(c)
        if c["kind"] == kind_comp:
            if default_naming is not None:
                entry["naming"] = dict(default_naming)
            else:
                item = items.get(users.get(c["turn"]))
                nstate = naming_state_fn(item)
                if nstate == "ready" and isinstance(item, dict):
                    entry["naming"] = {
                        "state": nstate,
                        "name": item.get("name"),
                        "summary": item.get("summary") or "",
                    }
                else:
                    entry["naming"] = {"state": nstate, "name": None, "summary": None}
        out_entries.append(entry)
    answer = ti._manifest_state(sid, state, None, pub.built_at)
    answer["checkpoints"] = out_entries
    return answer
