"""A process-wide cache of COLD REPLAY results, keyed by journal identity.

WHY THIS MODULE EXISTS. A conversation with no frontend checkpoint makes the
replay read the whole journal (``read_replay_suffix`` scans to BOF when there is
no compaction boundary to stop at), and that cost is paid PER REQUEST rather than
per session: the desktop's cold facade is built, used and detached, so the
snapshot, ``/history`` and the SSE frame each rebuild it. Measured on a 35.5 MB
journal with no checkpoint: snapshot 212 ms, snapshot again 261 ms, ``/history``
207 ms, first SSE frame 201 ms — about 200 ms per request, repeatedly, on a
session that carries 15 of the 40 largest real journals. With a checkpoint the
same file costs 3 ms.

The fix has two halves and they are independent. One is the checkpoint the
runtime writes at every turn end (``FrontendStateStore.checkpoint``), which
bounds journals written from now on — but only when a frontend was attached, so
it does nothing for the sessions already on disk. This module is the other half,
and it is what those existing sessions need: the same file, opened three times,
is parsed once.

WHAT THE KEY IS, and why ``size`` is in it. ``(directory, st_ino, st_size,
st_mtime_ns)`` PLUS the request's own cut and wanted custom types, because the
result is a function of all of them. Size is not redundant with mtime here:
:meth:`Transcript._write_entries` RESTORES the file's mtime after a bookkeeping
batch (``preserve_mtime``, the activity clock), so a spend record or a
system/todo snapshot can be appended inside the same mtime instant — and even at
the same nanosecond after a restore — while the bytes on disk moved. Without
size in the key a request served right after such an append would answer from
the older parse. The reverse (a file whose bytes change while size AND inode stay
put) is the residual ``page_cache`` documents for its own key and it is the same
one here: it is unreachable from this codebase's writers, which either append or
replace atomically.

WHY IT IS NOT A ``Transcript``-LEVEL CACHE, and why it is not keyed by session
id: three processes can touch one journal (the desktop server, the TUI, the
mobile daemon), so the identity has to come from the filesystem rather than from
anything this process remembers — exactly the argument ``page_cache`` makes for
its own key. The dependency direction is one-way: this module imports
``transcript`` and ``page_cache``, never the reverse.

MEMORY. Bounded by BOTH entries and accounted bytes, with the same
:func:`~local_operator.session.page_cache.retained_bytes` instrument the page
cache and the display window use, so a cache that admits nothing on the big
sessions is not mistaken for one that is bounded. The accounted size of a
replayed history is ~1.7-4.7x its wire size (measured: 6.1 MB for the 1291
messages of a 35 MB journal), so the budget is stated in those terms. An
oversized entry is refused outright rather than admitted and then evicted: a
cache that thrashes on one session is worse than a cache that never holds it,
because the thrash still pays the parse.

ONE NAMED LIMITATION, because it is a real divergence from a fresh parse rather
than a theoretical one. The replay hydrates externalized attachments, and the key
above covers the JOURNAL, not the attachment store. A reference that did not
resolve at build time — the "transcript references missing attachment" warning
``_internalize_attachments`` logs — stays unresolved in the cached answer until
the journal changes, where a fresh parse would try again. That is tolerable
because the store is content-addressed and write-once (the file name IS the
digest, and the store re-hashes to prove it), so the only way the same digest
resolves later is a store restored behind the reader's back, and the same
restore moves the directory's own mtime. Keying on that mtime instead would churn
the cache on every new screenshot in ANY session — a miss and a full parse after
each, which is the cost this module exists to remove. Named here so the next
reader can price the trade rather than rediscover it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import threading
from collections import OrderedDict
from collections.abc import Coroutine
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from local_operator.session import compression
from local_operator.session.attachments import store_for_transcript_dir
from local_operator.session.cold_metadata import (
    ColdMetadata,
    witness_for,
    write_cold_metadata,
)
from local_operator.session.frontend_state import FRONTEND_CHECKPOINT_CUSTOM_TYPE
from local_operator.session.model_selection import (
    SELECTED_MODEL_CUSTOM_TYPE,
    SELECTION_VERSION,
    SelectionReading,
    _selection,
    read_selection_reading,
    selection_from_payloads,
    selection_rules_fingerprint,
)
from local_operator.session.page_cache import retained_bytes
from local_operator.session.spend import SESSION_SPEND_CUSTOM_TYPE
from local_operator.session.transcript import (
    ENTRY_COMPACTION,
    ENTRY_CUSTOM,
    ENTRY_MESSAGE,
    ENTRY_PRUNE,
    SHRUNK_KEY,
    TranscriptEntry,
    read_cold_tail,
    read_replay_suffix,
    replay_entries,
)
from local_operator.session.usage_seed import journal_seed, parse_usage

logger = logging.getLogger(__name__)

#: LRU bounds. Both, for the reason ``page_cache`` states for its own pair: an
#: entry count alone is unbounded in bytes on a long conversation (6.1 MB
#: accounted for one 35 MB journal's 1291 replayed messages, and a 121 MB
#: journal's window is larger), and a byte budget alone would evict to a single
#: entry on exactly those sessions.
#:
#: 8 entries is "the sessions this process has open right now" for the desktop
#: server and the phone's daemon — a user moves between a handful — and 48 MiB
#: accounted holds several ordinary conversations while REFUSING the worst real
#: one, which is the right answer for it: re-parsing that session is cheaper
#: than pinning its history in a server that also holds a renderer's pages.
REPLAY_CACHE_ENTRIES = 8
REPLAY_CACHE_BYTES = 48 * 1024 * 1024
#: The same fixed allowance the page cache uses: LRU nodes, key objects and the
#: small side values, so the effective ceiling stays UNDER the nominal one.
_REPLAY_CACHE_ALLOWANCE = 4096


@dataclass(frozen=True)
class ReplayKey:
    """One cold replay request: which file, at which version, for which cut.

    ``directory`` is a string (hashable, and comparable across the processes
    that spell the same directory differently). The four stat fields are the
    invalidation; ``through_id`` and the two type tuples are the request, because
    the answer differs per cut and per wanted custom row — a reconnect's
    ``through_id`` and a cold open's ``None`` are different reads even though
    they read the same bytes.
    """

    directory: str
    inode: int
    size: int
    mtime_ns: int
    #: The inode CHANGE time. ``mtime`` is not enough on its own: the journal
    #: writer restores mtime after a bookkeeping batch (``preserve_mtime``), so
    #: a same-size interior rewrite with a restored mtime would leave the other
    #: three fields equal. ``st_ctime_ns`` moves on every data or metadata write
    #: and no unprivileged process can set it back, which is why the selection
    #: ledger (``tail_anchor``) already validates on it. Part of equality, so the
    #: post-read re-stat below also refuses a read the file changed under.
    ctime_ns: int
    through_id: str | None
    #: Whether an absent ``through_id`` is an error (the negotiated cut) or a
    #: legacy fallback. Part of the REQUEST rather than the file: the same bytes
    #: answer differently under the two, so a cache entry made for one must not
    #: serve the other.
    strict_cut: bool
    checkpoint_types: tuple[str, ...]
    opportunistic_types: tuple[str, ...]


@dataclass(frozen=True)
class ColdReplay:
    """What one cold replay produced, in the shape ``_read_transcript`` needs.

    ``messages`` is the replayed history in append order. It is handed to
    callers as a fresh LIST over the same message objects, because the facade
    PREPENDS to it in place when older pages arrive (``self._history[:0] = ...``)
    and a shared list would leak one facade's scrollback into the next facade's
    state. The message objects themselves are shared, which is safe for the same
    reason the transcription does not mutate them after construction: every
    replay path builds new messages and prunes by assignment during the build.
    """

    messages: tuple[Any, ...]
    checkpoint: dict[str, Any] | None
    checkpoints: dict[str, dict[str, Any]]
    order: dict[str, int]
    #: The cold accounting seed (``journal_seed`` over the rows this same
    #: parse read), or ``None`` when the request does not seed one. Computed
    #: INSIDE the build so the entries it reads — the largest thing a cold read
    #: holds, 25,513 rows and 6.1 MB on the reference 35 MB journal — are never
    #: retained by the cache.
    seed_usage: Any = None
    seed_ts: float | None = None
    seed_writer: str | None = None
    #: Bytes of journal this result read (``ReplaySuffix.bytes_read``), for the
    #: caller's own evidence; not a contract.
    bytes_read: int = 0
    retained: int = 0


@dataclass
class _ReplayCache:
    max_entries: int = REPLAY_CACHE_ENTRIES
    max_bytes: int = REPLAY_CACHE_BYTES
    _entries: "OrderedDict[ReplayKey, ColdReplay]" = field(default_factory=OrderedDict)
    _bytes: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def get(self, key: ReplayKey) -> ColdReplay | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            return entry

    def put(self, key: ReplayKey, value: ColdReplay) -> None:
        with self._lock:
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._bytes -= previous.retained
            self._entries[key] = value
            self._bytes += value.retained
            while self._entries and (
                len(self._entries) > self.max_entries or self._bytes > self.max_bytes
            ):
                _, evicted = self._entries.popitem(last=False)
                self._bytes -= evicted.retained

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._bytes = 0

    @property
    def entry_count(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def accounted_bytes(self) -> int:
        with self._lock:
            return self._bytes


_REPLAY_CACHE = _ReplayCache()
#: ``key -> (loop, task)`` for an in-flight cold read. The task is the read
#: itself, so a second caller for the same key shares it instead of starting a
#: second parse — the shape ``page_cache`` uses for its pages, and here it is the
#: NORMAL case rather than a race: an open issues its snapshot and its SSE
#: stream back to back, and both build a cold facade.
_FLIGHTS: dict[ReplayKey, tuple[asyncio.AbstractEventLoop, asyncio.Task[ColdReplay]]] = {}


def replay_cache() -> _ReplayCache:
    """The process-wide cache, for tests and for a caller that must clear it."""
    return _REPLAY_CACHE


def replay_key(
    directory: str | Path,
    *,
    through_id: str | None,
    strict_cut: bool,
    checkpoint_types: tuple[str, ...] | str | None = None,
    opportunistic_types: tuple[str, ...] | str | None = None,
) -> ReplayKey | None:
    """``directory``'s current replay key, or ``None`` when the journal is absent.

    A missing journal is not an error here: the caller's own read produces the
    authoritatively-worded failure, and this module never invents a second one.
    The two type arguments are normalised exactly as ``read_replay_suffix``
    normalises them, so a bare string and a one-element tuple name the same
    read.
    """

    def _normalised(value: tuple[str, ...] | str | None) -> tuple[str, ...]:
        if isinstance(value, str):
            return (value,)
        return tuple(value or ())

    # The PHYSICAL source (see ``page_cache.page_key``): an archive's own
    # inode/size/mtime is a sound cache identity, and it is the only one a
    # compressed session has.
    path, _codec = compression.transcript_source(Path(directory))
    try:
        stat = path.stat()
    except OSError:
        return None
    return ReplayKey(
        directory=str(Path(directory)),
        inode=stat.st_ino,
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        ctime_ns=stat.st_ctime_ns,
        through_id=through_id,
        strict_cut=strict_cut,
        checkpoint_types=_normalised(checkpoint_types),
        opportunistic_types=_normalised(opportunistic_types),
    )


def cached_replay(key: ReplayKey) -> ColdReplay | None:
    """A previously produced replay for ``key``, or ``None``."""
    return _REPLAY_CACHE.get(key)


def publish_replay(key: ReplayKey, **values: Any) -> ColdReplay:
    """Build and store a :class:`ColdReplay`, refusing one too large to hold.

    The refusal is silent by design — a large conversation is served from a
    fresh parse exactly as it is today, and logging every miss would be noise on
    the one session that always misses. The measurement is available through
    :func:`replay_cache`.
    """
    messages = tuple(values.pop("messages"))
    retained = 0
    # THE WHOLE VALUE IS SIZED, not just its messages (review round 1, F4): the
    # checkpoint dict is durable state and is not small — measured 0.3-1.4 MB per
    # entry on four real journals, 10-34% of the entry — so accounting only the
    # messages left the ceiling at 48 MiB PLUS up to eight unaccounted checkpoint
    # dicts. The instrument walks dataclasses, dicts and containers, so one call
    # over the parts that will be retained is the whole job.
    sized = retained_bytes(
        (messages, values.get("checkpoint"), values.get("checkpoints"), values.get("order")),
        REPLAY_CACHE_BYTES,
    )
    if sized is None:
        # Over budget on its own: hand the caller the value WITHOUT caching it,
        # so the answer is never affected by the bound.
        logger.debug("cold replay for %s is too large to cache", key.directory)
    else:
        retained = sized + _REPLAY_CACHE_ALLOWANCE
        value = ColdReplay(messages=messages, retained=retained, **values)
        _REPLAY_CACHE.put(key, value)
        return value
    return ColdReplay(messages=messages, retained=retained, **values)


def build_cold_replay(
    directory: str | Path,
    *,
    key: "ReplayKey | None",
    want_checkpoint: bool,
    through_id: str | None,
    strict_cut: bool,
    metadata_path: Path | None = None,
) -> ColdReplay:
    """One cold parse of the journal, published under its file version.

    WORKER-THREAD ONLY (the caller wraps it in ``asyncio.to_thread``), and THE
    SINGLE PLACE a cold read is built, so the cached and uncached paths cannot
    drift and no second implementation can grow beside it. Two callers reach it
    today and both read the identical key/publish terms directly beneath:

    * the attach-time reader on every cold open
      (``AttachedSession._read_transcript``), which passes its own ``key``, and
    * the startup preheat's materialization of the newest journals
      (:func:`~local_operator.session.index_prewarm.warm_replay_cache`), which
      builds a key from its OWN directory argument and passes no runtime — this
      read needs no runtime, which is the whole reason a preheat can run at
      core start without spawning one.

    The key is taken by the CALLER before this read is scheduled, so there is no
    second stat at the START — re-statting there would only measure a different
    moment. The read IS re-checked against a fresh key before publishing (the
    re-stat below), which is the other end of the read and the one that matters;
    on a moved file the answer is still returned, uncached. ``key is None`` (an
    absent journal) leaves the read uncached, which is what the empty-history
    contract needs.
    """
    directory = Path(directory)
    checkpoint_types = (FRONTEND_CHECKPOINT_CUSTOM_TYPE,) if want_checkpoint else ()
    opportunistic = (SESSION_SPEND_CUSTOM_TYPE,) if want_checkpoint else ()
    # NO SECOND STAT: the key was taken by the caller before this read was
    # scheduled, and taking it again here would only measure a different moment.
    # What matters is the OTHER end of the read — see the re-check below.
    suffix = read_replay_suffix(
        directory,
        through_id=through_id,
        # TWO types out of ONE pass, and the distinction between the two is
        # load-bearing (review R1-2): the checkpoint is REQUIRED (the stop
        # condition may wait for it), the spend record is OPPORTUNISTIC — a
        # pre-ledger journal legitimately has none, and requiring it made this
        # read the whole file on every cold open of exactly the sessions that
        # have a checkpoint.
        checkpoint_types=checkpoint_types,
        opportunistic_types=opportunistic,
    )
    cut = through_id
    if cut is not None and not suffix.through_present and not strict_cut:
        # Older owners used best-effort cursors; preserve that fallback only for
        # legacy full replay, never the negotiated window cut. ``through_present``
        # is false only after the reader reached the file START without meeting
        # the cursor, so this is the same "id is not in the journal" the
        # whole-file parse saw.
        cut = None
    # The accounting fallback rides the SAME read, from the rows already in hand:
    # the suffix reader stops only once the newest shrink and its kept window are
    # buffered, so every post-shrink message row — and therefore every still-valid
    # usage receipt — is in ``suffix.entries``. One parse, one pass, no extra I/O
    # on a file that reaches 103 MB.
    #
    # NOT seeded when a cursor CUTS this read: the cut discards rows above the
    # cursor from the replay below, so a receipt from those rows describes a
    # window this viewer is not showing — and a second implementation of the cut
    # rule here is exactly the second-boundary defect the shared scan exists to
    # prevent.
    seed_usage, seed_ts, seed_writer = (
        journal_seed(suffix.entries) if want_checkpoint and cut is None else (None, None, None)
    )
    # Resolve externalized media against the store that OWNED this journal
    # (``<config>/attachments``), derived from the session directory rather than
    # from this reader's environment — the sidebar's saved-preview reader and
    # this cold replay both know the config dir that owns the transcript, and
    # only the co-located root is the writer's root by construction (#694).
    messages = replay_entries(
        suffix.entries,
        store_for_transcript_dir(directory),
        through_id=cut,
    )
    values = {
        "checkpoint": suffix.checkpoint,
        "checkpoints": suffix.checkpoints,
        "order": suffix.checkpoint_order,
        "seed_usage": seed_usage,
        "seed_ts": seed_ts,
        "seed_writer": seed_writer,
        "bytes_read": suffix.bytes_read,
    }
    if key is None:
        return ColdReplay(messages=tuple(messages), retained=0, **values)
    # RE-STAT AFTER THE READ, and publish only for the version still on disk. An
    # append that lands mid-read leaves this answer describing the journal as it
    # was when the read STARTED, which is the version ``key`` names — but
    # ``_write_entries``' rollback (``os.truncate`` + a restored mtime for a
    # bookkeeping batch) can bring that exact ``(ino, size, mtime_ns)`` back with
    # different bytes, so an entry stored for it could be served over a journal it
    # does not describe. One stat closes that: if the file moved on, the caller
    # still gets this answer and nothing is cached under a key that no longer
    # names it.
    fresh = replay_key(
        directory,
        through_id=through_id,
        strict_cut=strict_cut,
        checkpoint_types=checkpoint_types,
        opportunistic_types=opportunistic,
    )
    if fresh != key:
        return ColdReplay(messages=tuple(messages), retained=0, **values)
    _record_cold_metadata(metadata_path, key, values)
    return publish_replay(key, messages=messages, **values)


#: Version of the absence-proof sidecar (:func:`_prior_absence`). A different or
#: missing version is ignored, so a later shape can never be misread as this one.
_ABSENCE_PROOF_VERSION = 1


def absence_proof_path(metadata_path: Path) -> Path:
    """The absence-proof sidecar beside a cold metadata record.

    A SEPARATE FILE, not a field of the record, because the record is single-slot
    and keyed on the exact journal version: after an append it is a MISS, and
    reading its 0.3-1.4 MB body only to salvage one small proof would cost the
    open more than the proof saves. The sidecar is a few hundred bytes.
    """
    return metadata_path.with_name(f"{metadata_path.stem}.absence.json")


def _row_digest(journal: Path, boundary: int) -> str | None:
    """sha256 of the row ending at ``boundary`` (newline included), or ``None``.

    The same witness ``tail_anchor`` validates its sidecar with: the complete row
    ending exactly at the recorded offset. ``None`` when ``boundary`` is not a row
    end (the byte before it is not a newline) or cannot be read.
    """
    from local_operator.session.tail_anchor import _last_complete_row

    row = _last_complete_row(journal, boundary)
    if not row or not row.endswith(b"\n"):
        return None
    return hashlib.sha256(row).hexdigest()


def _prior_absence(key: ReplayKey, path: Path) -> tuple[int, frozenset[bytes]] | None:
    """A validated earlier absence proof for ``key``'s journal, or ``None``.

    THE INVALIDATION CONTRACT. The sidecar says "these spellings are absent from
    ``[0, boundary)`` of the journal on inode N". It is honoured only while that
    region is provably the same bytes, by the append-prefix rule
    ``index_read_model._extends`` and ``tail_anchor.validate_anchor`` already rely
    on: a journal is append-only between compactions, and a compaction (or any
    rewrite through ``os.replace``) swaps in a NEW inode. So it requires

    * the same inode as the journal version being opened (a rewrite: full proof);
    * that version to be at least ``boundary`` long (a truncation: full proof);
    * the row ending at ``boundary`` to hash to the recorded digest (a rollback
      that cut below the boundary and appended different rows: full proof).

    What it does NOT detect, exactly like ``_extends``: a same-inode, in-place
    rewrite of an EARLIER row that leaves the boundary row intact. No writer
    does that (``_write_entries`` only appends or truncates its own batch).
    Anything unreadable, malformed or of another version is ``None``, which costs
    the caller today's whole-journal scan and nothing else.
    """
    try:
        raw = json.loads(absence_proof_path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict) or raw.get("version") != _ABSENCE_PROOF_VERSION:
        return None
    inode, boundary, digest, needles = (
        raw.get("inode"),
        raw.get("boundary"),
        raw.get("digest"),
        raw.get("needles"),
    )
    if type(inode) is not int or type(boundary) is not int or not isinstance(digest, str):
        return None
    if not isinstance(needles, list) or not all(isinstance(n, str) for n in needles):
        return None
    if inode != key.inode or boundary <= 0 or boundary > key.size:
        return None
    journal, codec = compression.transcript_source(Path(key.directory))
    if codec is not None or _row_digest(journal, boundary) != digest:
        return None
    return boundary, frozenset(n.encode("latin-1") for n in needles)


def _record_absence(key: ReplayKey, path: Path, boundary: int, needles: tuple[bytes, ...]) -> None:
    """File the proof a tail read just established, for the next grown open.

    Write-behind and never load-bearing, like the record beside it: a failure
    only means the next grown open pays the whole scan once more.
    """
    if boundary <= 0 or not needles:
        return
    journal, codec = compression.transcript_source(Path(key.directory))
    digest = None if codec is not None else _row_digest(journal, boundary)
    if digest is None:
        return
    target = absence_proof_path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        # Per pid AND thread: two ``to_thread`` builds for one session in one
        # process would otherwise interleave into one temp file (fail-safe, but
        # a wasted proof).
        tmp = target.with_suffix(f".{os.getpid()}-{threading.get_ident()}.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "version": _ABSENCE_PROOF_VERSION,
                    "inode": key.inode,
                    "boundary": boundary,
                    "digest": digest,
                    # latin-1 round-trips any byte; the spellings are ASCII today.
                    "needles": sorted(n.decode("latin-1") for n in needles),
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        tmp.replace(target)
    except (OSError, ValueError):
        logger.debug("cold metadata: absence proof not recorded at %s", target, exc_info=True)


#: Cap on an index-prefix tail read when proving cold metadata from ``tail_facts``.
_INDEX_META_PREFIX_MAX_BYTES = 4 * 1024 * 1024
#: Maximum single pointed row size we ``pread`` directly from ``tail_facts``.
_INDEX_META_MAX_ROW_BYTES = 16 * 1024 * 1024


def _cold_metadata_from_index(
    key: ReplayKey,
    path: Path,
    source: tuple[int, int, int, int],
    stats: dict[str, Any] | None,
) -> ColdMetadata | None:
    """Resolve cold-open metadata in O(1) via witnessed ``tail_facts`` byte ranges.

    WHY THIS EXISTS (Failure Mode A): when the SQLite companion is warm (e.g.
    after a process restart, compaction, or cold_replay cache eviction) but the
    single-slot ``cold_metadata`` record misses, ``read_cold_tail`` had to scan
    up to 4 MiB + absence-proof below the tail (or fall back to eager replay on
    long dense tool turns). ``tail_facts`` in the companion stores the exact
    byte ranges of the 0-4 rows that decide cold metadata (frontend checkpoint,
    spend, newest post-shrink usage, selected_model). We ``pread`` ONLY those
    exact rows, verify each parsed row's type/custom_type and the journal
    witness, and fall back silently to ``read_cold_tail`` on any mismatch.
    """
    session_dir = Path(key.directory)
    if session_dir.parent.name != "sessions":
        return None
    journal, codec = compression.transcript_source(session_dir)
    if codec is not None:
        return None
    root = session_dir.parent.parent
    sid = session_dir.name
    try:
        from local_operator.session import index_read_model

        res = index_read_model.cold_tail_facts(root, sid, prefix_ok=True)
    except Exception:  # noqa: BLE001 — fall back to read_cold_tail
        return None
    if res.state != "ready" or res.value is None:
        return None
    facts = res.value
    if facts.source[0] != key.inode or facts.covered_end > key.size:
        return None
    delta = key.size - facts.covered_end
    if delta > _INDEX_META_PREFIX_MAX_BYTES:
        return None

    bytes_read = 0
    try:
        with journal.open("rb") as handle:
            if os.fstat(handle.fileno()).st_ino != key.inode:
                return None

            def _pread_entry(start: int, end: int) -> TranscriptEntry | None:
                nonlocal bytes_read
                if not (0 <= start < end <= key.size) or (end - start) > _INDEX_META_MAX_ROW_BYTES:
                    return None
                handle.seek(start)
                raw = handle.read(end - start)
                if len(raw) != end - start:
                    return None
                if not raw.endswith(b"\n") and end != key.size:
                    return None
                bytes_read += len(raw)
                return TranscriptEntry.from_json(raw.decode("utf-8"))

            fc_details: dict[str, Any] | None = None
            fc_offset: int | None = None
            fc_seq: int | None = facts.frontend_checkpoint_seq
            fc_payload: dict[str, Any] | None = None
            if facts.frontend_checkpoint is not None:
                fc_entry = _pread_entry(*facts.frontend_checkpoint)
                if (
                    fc_entry is None
                    or fc_entry.type != ENTRY_CUSTOM
                    or fc_entry.payload.get("custom_type") != FRONTEND_CHECKPOINT_CUSTOM_TYPE
                ):
                    return None
                fc_details = dict(fc_entry.payload.get("details", {}))
                fc_offset = facts.frontend_checkpoint[0]
                fc_payload = fc_entry.payload

            spend_details: dict[str, Any] | None = None
            spend_offset: int | None = None
            spend_seq: int | None = facts.spend_seq
            if facts.spend is not None:
                sp_entry = _pread_entry(*facts.spend)
                if (
                    sp_entry is None
                    or sp_entry.type != ENTRY_CUSTOM
                    or sp_entry.payload.get("custom_type") != SESSION_SPEND_CUSTOM_TYPE
                ):
                    return None
                spend_details = dict(sp_entry.payload.get("details", {}))
                spend_offset = facts.spend[0]

            usage_entry: TranscriptEntry | None = None
            if facts.usage is not None:
                u_entry = _pread_entry(*facts.usage)
                if (
                    u_entry is None
                    or u_entry.type != ENTRY_MESSAGE
                    or not isinstance(u_entry.payload.get("usage"), dict)
                    or parse_usage(u_entry.payload["usage"]) is None
                ):
                    return None
                usage_entry = u_entry

            sel_payloads: list[dict[str, Any]] = []
            if facts.selection_complete:
                for rs, re in facts.selection_ranges:
                    s_entry = _pread_entry(rs, re)
                    if (
                        s_entry is None
                        or s_entry.type != ENTRY_CUSTOM
                        or s_entry.payload.get("custom_type") != SELECTED_MODEL_CUSTOM_TYPE
                    ):
                        return None
                    sel_payloads.append(s_entry.payload)

            total_rows = facts.covered_rows
            if delta > 0:
                handle.seek(facts.covered_end)
                tail_bytes = handle.read(delta)
                if len(tail_bytes) != delta or not tail_bytes.endswith(b"\n"):
                    return None
                bytes_read += delta
                offset = facts.covered_end
                for raw in tail_bytes[:-1].split(b"\n"):
                    width = len(raw) + 1
                    if not raw.strip():
                        offset += width
                        continue
                    entry = TranscriptEntry.from_json(raw.decode("utf-8"))
                    if entry is None:
                        return None
                    row_seq = total_rows
                    total_rows += 1
                    provider = entry.payload.get("provider_payload") or {}
                    if not isinstance(provider, dict):
                        return None
                    if (
                        entry.type in (ENTRY_COMPACTION, ENTRY_PRUNE)
                        or provider.get(SHRUNK_KEY)
                        or (entry.type == ENTRY_MESSAGE and provider.get("pruned"))
                    ):
                        usage_entry = None
                    elif entry.type == ENTRY_CUSTOM:
                        ctype = entry.payload.get("custom_type")
                        if ctype == FRONTEND_CHECKPOINT_CUSTOM_TYPE:
                            fc_details = dict(entry.payload.get("details", {}))
                            fc_offset = offset
                            fc_seq = row_seq
                            fc_payload = entry.payload
                        elif ctype == SESSION_SPEND_CUSTOM_TYPE:
                            spend_details = dict(entry.payload.get("details", {}))
                            spend_offset = offset
                            spend_seq = row_seq
                        elif ctype == SELECTED_MODEL_CUSTOM_TYPE:
                            sel_payloads.append(entry.payload)
                    elif entry.type == ENTRY_MESSAGE and isinstance(
                        entry.payload.get("usage"), dict
                    ):
                        if parse_usage(entry.payload["usage"]) is not None:
                            usage_entry = entry
                    offset += width
    except (OSError, UnicodeError, TypeError, ValueError):
        return None

    checkpoints: dict[str, dict[str, Any]] = {}
    met_offsets: list[tuple[int, str, int | None]] = []
    if fc_details is not None and fc_offset is not None:
        checkpoints[FRONTEND_CHECKPOINT_CUSTOM_TYPE] = fc_details
        met_offsets.append((fc_offset, FRONTEND_CHECKPOINT_CUSTOM_TYPE, fc_seq))
    if spend_details is not None and spend_offset is not None:
        checkpoints[SESSION_SPEND_CUSTOM_TYPE] = spend_details
        met_offsets.append((spend_offset, SESSION_SPEND_CUSTOM_TYPE, spend_seq))
    # Exact 1-based ordinal from EOF (``total_rows - seq``, lower is newer) to
    # match ``read_replay_suffix`` / ``read_cold_tail`` bit-for-bit.
    if total_rows > 0 and all(
        seq is not None and 0 <= seq < total_rows for _, _, seq in met_offsets
    ):
        order = {name: total_rows - int(seq) for _, name, seq in met_offsets if seq is not None}
    else:
        met_offsets.sort(key=lambda pair: pair[0], reverse=True)
        order = {name: rank for rank, (_, name, _) in enumerate(met_offsets, start=1)}
    seed, seed_ts, seed_writer = journal_seed([usage_entry] if usage_entry is not None else [])

    # Resolve model selection without rescanning ONLY when ``tail_facts`` proves
    # complete coverage of ``selected_model`` rows (so >32-switch journals or
    # older companions with incomplete ranges fall back to ``read_selection_reading``):
    # (a) ``selection_complete`` and any valid v2 ``selected_model`` settles selection;
    # (b) ``selection_complete`` and zero ``selected_model`` rows exist: either zero
    #     checkpoints (proven None) or a valid newest checkpoint settles it.
    has_valid_v2 = False
    if facts.selection_complete:
        for payload in reversed(sel_payloads):
            details = payload.get("details")
            if (
                isinstance(details, dict)
                and details.get("version") == SELECTION_VERSION
                and _selection(
                    details.get("selector"),
                    details.get("effort"),
                    authoritative=True,
                    boot=details.get("boot"),
                    fast=details.get("fast"),
                    auth_route_default=details.get("auth_route_default"),
                )
                is not None
            ):
                has_valid_v2 = True
                break
    if facts.selection_complete and has_valid_v2:
        selection = SelectionReading(
            selection_from_payloads(sel_payloads),
            selection_rules_fingerprint(),
            source,
        )
    elif facts.selection_complete and not sel_payloads:
        if fc_payload is None:
            selection = SelectionReading(None, selection_rules_fingerprint(), source)
        else:
            fc_sel = selection_from_payloads([fc_payload])
            if fc_sel is not None:
                selection = SelectionReading(fc_sel, selection_rules_fingerprint(), source)
            else:
                selection = read_selection_reading(session_dir)
    else:
        selection = read_selection_reading(session_dir)

    fresh = replay_key(
        key.directory,
        through_id=key.through_id,
        strict_cut=key.strict_cut,
        checkpoint_types=key.checkpoint_types,
        opportunistic_types=key.opportunistic_types,
    )
    if fresh != key or selection.source != source:
        return None
    if stats is not None:
        stats["proof_mode"] = "index"
        stats["absence_scan_bytes"] = 0
    record = ColdMetadata(
        witness=witness_for(key),
        checkpoint=checkpoints.get(FRONTEND_CHECKPOINT_CUSTOM_TYPE),
        checkpoints=checkpoints,
        order=order,
        seed_usage=seed,
        seed_ts=seed_ts,
        seed_writer=seed_writer,
        bytes_read=bytes_read,
        selection=selection,
    )
    write_cold_metadata(path, record)
    return record


def build_cold_tail_metadata(
    key: ReplayKey, path: Path, stats: dict[str, Any] | None = None
) -> ColdMetadata | None:
    """Defer a desktop record MISS only when bounded tail facts prove its state.

    This never publishes a replay-cache entry: the tail's rows are evidence,
    not the whole message list. Hydration still uses the exact eager replay.
    Selection keeps its existing authority/rules; it is not guessed from the
    checkpoint and the final journal witness covers both reads before filing.

    INCREMENTAL ON A GROWN JOURNAL. The record is keyed on the exact journal
    version, so an ACTIVE session's every append makes the next open a miss.
    When the tail has to prove a fact absent (a journal with no spend row, no
    checkpoint or no usage receipt), that proof scans every byte below the tail
    -- O(journal) per open. A validated earlier proof (:func:`_prior_absence`)
    lets the scan start at its boundary instead, so a grown open reads only the
    appended span; the answer is byte-for-byte the full scan's. ``stats``, when
    given, receives only counters, times and fixed proof outcomes for the trace.
    """

    def decline(reason: str | None = None) -> None:
        if stats is not None:
            stats["proof_mode"] = "declined"
            if reason is not None:
                stats["decline_reason"] = reason

    if key.through_id is not None or key.strict_cut or not key.checkpoint_types:
        return decline("request_shape")
    # Eager extends its replay window for the required frontend checkpoint,
    # NOT for opportunistic spend. Do not enable this for a different cut or
    # set of requested facts, even if that caller also wants the frontend row.
    source = key.inode, key.size, key.mtime_ns, key.ctime_ns
    desktop = key.checkpoint_types == (FRONTEND_CHECKPOINT_CUSTOM_TYPE,) and (
        key.opportunistic_types == (SESSION_SPEND_CUSTOM_TYPE,)
    )
    if desktop:
        indexed = _cold_metadata_from_index(key, path, source, stats)
        if indexed is not None:
            return indexed
    prior = _prior_absence(key, path)
    suffix = read_cold_tail(
        key.directory,
        checkpoint_types=key.checkpoint_types + key.opportunistic_types,
        known_absent=prior,
        desktop_source=source if desktop else None,
        stats=stats,
    )
    if stats is not None:
        stats["absence_scan_bytes"] = suffix.absence_scan_bytes if suffix is not None else None
    if suffix is None:
        return decline()
    seed, seed_ts, seed_writer = journal_seed(suffix.entries)
    # ``None`` has two meanings. With usage PROVEN ABSENT from the whole journal
    # it is eager's own answer (no receipt anywhere to seed from). Otherwise it
    # means the tail met no parseable receipt, so eager might seed from an older
    # one, and the tail must decline.
    if seed is None and not suffix.usage_proven_absent:
        return decline("no_usable_seed")
    if suffix.selection_payloads is not None:
        selection = SelectionReading(
            selection_from_payloads(suffix.selection_payloads),
            selection_rules_fingerprint(),
            source,
        )
    else:
        selection = read_selection_reading(Path(key.directory))
    fresh = replay_key(
        key.directory,
        through_id=key.through_id,
        strict_cut=key.strict_cut,
        checkpoint_types=key.checkpoint_types,
        opportunistic_types=key.opportunistic_types,
    )
    if fresh != key or selection.source != source:
        return decline("source_changed")
    if stats is not None:
        if suffix.recovered_checkpoint:
            stats["proof_mode"] = "recovered"
        elif not suffix.absence_needles:
            stats["proof_mode"] = "met"
        elif prior is not None and set(suffix.absence_needles) <= prior[1]:
            stats["proof_mode"] = "incremental"
        else:
            stats["proof_mode"] = "full"
    record = ColdMetadata(
        witness=witness_for(key),
        checkpoint=suffix.checkpoint,
        checkpoints=suffix.checkpoints,
        order=suffix.checkpoint_order,
        seed_usage=seed,
        seed_ts=seed_ts,
        seed_writer=seed_writer,
        bytes_read=suffix.bytes_read,
        selection=selection,
    )
    write_cold_metadata(path, record)
    # Filed only after the witness re-check above, so the proof describes the
    # journal version this record does.
    _record_absence(key, path, suffix.absence_covered_end, suffix.absence_needles)
    return record


def _record_cold_metadata(path: Path | None, key: "ReplayKey", values: dict[str, Any]) -> None:
    """Write this replay's metadata behind it, for the NEXT process's cold open.

    WRITE-BEHIND AND NEVER LOAD-BEARING. This runs only after the answer above
    is already final and its after-read recheck has passed, so the record
    describes exactly the answer the caller is about to receive. Storage is the
    one thing a reader may ignore, so the write swallows every failure: a cache
    that cannot be written costs the next open the parse it was already paying,
    and must never fail the open, the append or the turn.

    ONLY FOR THE COLD-OPEN REQUEST (``through_id is None``, non-strict, wants the
    durable checkpoint). Every other shape -- a reconnect's negotiated cut, a
    preheat that wanted no custom rows -- is a request no cold open makes, so a
    record written for it could only sit on disk unread and push the record a
    cold open does use out of its single slot.

    THE MODEL SELECTION RIDES ALONG (``ColdMetadata.selection``), read HERE
    rather than handed in by a caller, for two reasons. Every writer gets it —
    the eager cold open AND the startup prewarm, whose records would otherwise
    never carry one and so never spare their first open the selection scan. And
    it costs the eager open nothing: ``read_model_selection`` is stat-memoised,
    and the cold model resolution read this same journal version moments ago, so
    this is a memo hit there; on the prewarm it is a background scan.

    FILED ONLY WHEN THE READING'S SOURCE IS THIS KEY'S JOURNAL VERSION. The
    reading is a separate read from this replay; an append between the two leaves
    them describing different versions, and storing it under this key would let a
    later HIT serve a selection the journal no longer has. Anything else is stored
    as "not recorded", which costs the next open one selection read and no more.
    """
    if path is None:
        return
    if key.through_id is not None or key.strict_cut or not key.checkpoint_types:
        return
    selection: SelectionReading | None
    try:
        selection = read_selection_reading(Path(key.directory))
    except Exception:  # noqa: BLE001 — write-behind: a failed read is "not recorded"
        logger.debug("cold metadata: selection not recorded", exc_info=True)
        selection = None
    if selection is not None and selection.source != (
        key.inode,
        key.size,
        key.mtime_ns,
        key.ctime_ns,
    ):
        selection = None
    write_cold_metadata(
        path,
        ColdMetadata(
            witness=witness_for(key),
            checkpoint=values.get("checkpoint"),
            checkpoints=values.get("checkpoints") or {},
            order=values.get("order") or {},
            seed_usage=values.get("seed_usage"),
            seed_ts=values.get("seed_ts"),
            seed_writer=values.get("seed_writer"),
            bytes_read=int(values.get("bytes_read") or 0),
            selection=selection,
        ),
    )


async def load_cold_replay(
    key: ReplayKey | None,
    build: Callable[[], Coroutine[Any, Any, ColdReplay]],
) -> ColdReplay:
    """``build()``, once per key, shared by every concurrent caller and cached.

    Single-flight on the event loop, with the same three properties the page
    cache's reader documents: a follower's cancellation cannot cancel the read
    the others depend on (``shield``), the flight entry is removed by a
    done-callback so a failed leader cannot orphan it, and the loop is carried
    with the entry so a flight left behind by a torn-down test loop reads as
    ABSENT rather than as a future bound to a dead loop.
    """
    if key is None:
        return await build()
    cached = _REPLAY_CACHE.get(key)
    if cached is not None:
        return cached
    loop = asyncio.get_running_loop()
    flight = _FLIGHTS.get(key)
    if flight is not None and flight[0] is loop:
        return await asyncio.shield(flight[1])
    task = asyncio.create_task(build())
    _FLIGHTS[key] = (loop, task)
    task.add_done_callback(lambda _settled: _FLIGHTS.pop(key, None))
    return await asyncio.shield(task)


#: Re-exported so a caller cannot mistake this module's identity rule for a
#: second one: the page cache's ``retained_bytes`` is the instrument both use.
__all__ = [
    "ColdReplay",
    "REPLAY_CACHE_BYTES",
    "REPLAY_CACHE_ENTRIES",
    "ReplayKey",
    "build_cold_replay",
    "cached_replay",
    "load_cold_replay",
    "publish_replay",
    "replay_cache",
    "replay_key",
]
