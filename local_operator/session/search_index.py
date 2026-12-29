"""Make a past conversation findable by what was SAID in it, not just its opener.

Why this exists. The ``/resume`` picker filters on two fields: the session's
name and its 12-hex id. Neither is what a user remembers a week later. The id
is unmemorable by construction, and the name — before this module — was the
conversation's *opening message*, so finding a session required recalling the
first thing typed into it. The reported failure was exactly that: a session
about session naming and retention could not be found by searching for
"retention", because that word appears in the sixty turns of the conversation
and not in the sentence that opened it. A session you cannot find is lost as
surely as one that was deleted.

So the filter needs to see the conversation's BODY. That is what this module
supplies: a small, bounded, per-session digest of the text of the turns, built
once and cached, which the picker searches alongside the name and the id.

**Why a digest and not the transcripts themselves.** The store here is 204
sessions and 125 MB; a real store grows without bound. Grepping all of it costs
~190 ms even reading only the first 256 KB of each file — far too slow to run
on every keystroke of a filter, and the filter reruns per keystroke. A digest
of the first :data:`DIGEST_CHARS` characters of each conversation's prose
compresses that to ~0.7 MB, which loads in ~1 ms. Exact-substring search
(:func:`search_digests`) is then ~5 ms over the whole store; bounded soft
search (:class:`SoftSearchIndex`) is ~6-20 ms per query change once its per-
digest token cache is warm (prefix queries at the low end, a full typo-tolerant
word at the high), after a one-time ~70 ms cost on the first keystroke to build
that cache. All measured at ~640 sessions / ~180k digest tokens — see
:class:`SoftSearchIndex` for why the naive per-call form was ~75-185 ms EVERY
keystroke. The bound is per session and applied at BUILD time, so a single
pathological
transcript (a pasted 80 MB file) costs its cap and not its size.

**Why the cache lives outside the session directories.** A sidecar inside
each session directory would be simpler to invalidate, but writing one
would move the directory's mtime and make a listing that ranks by
directory recency treat an index rebuild as user activity. One file
under the cache directory touches nothing a session listing measures.

**Freshness without a full rebuild.** Each entry records the transcript's size
and mtime. A session whose transcript still matches its entry is reused as-is;
anything else — new, grown, or missing from the cache — is re-digested. A
normal picker open therefore re-reads only the handful of sessions that have
actually changed since the last one, which is why the index can be built
synchronously without the picker stalling.

**Digest search is lexical — substring plus bounded soft matching.** No
embedding model, no vector store: a provider call to open a picker would be
slower than the thing it is searching, would fail offline, and would spend
money per keystroke, and a local embedding model is the heaviest dependency
this offline-capable, ``pip install``-light project could add. Two lexical
tiers instead:

* **Substring** (:func:`search_digests`) — exact, case-insensitive, the
  precise-query path that never returns a confident wrong answer.
* **Bounded soft matching** (:func:`soft_search_digests`) — prefix,
  order-independent token-AND, and edit-distance-<=2 for tokens of 4+ chars, so
  ``classifer`` finds ``classifier`` and ``throughput classifier`` finds
  "Improve ADM Classifier Throughput". The earlier design warned that fuzzy
  matching produces confident nonsense; that was right about UNBOUNDED fuzzy,
  and the bound here — a small distance cap gated on token length — is exactly
  what keeps a soft match from dragging in everything. A similarity score over
  200 short digests would rank a best match for every query including nonsense;
  the AND-of-bounded-tokens rule excludes rather than ranks, so a query that
  matches nothing still matches nothing.

The digest also PREPENDS the session's title and every past name it has borne
(from the ``title.json`` sidecar), so a topic-pivot session — one whose subject
changed partway through and was re-titled — is findable by the subject it ended
on, which is the human's own summary of what it became. This is how "find by
meaning" is served honestly without a vector model.

**This digest is not the full-text index.** :data:`SCAN_BYTES` bounds how
much of each conversation's body it represents. Store search can also consult
:mod:`local_operator.session.deep_search`, which indexes content beyond this
window asynchronously. Its inputs come from the same visible, readable sources
as the digests; the picker need not wait for it or scan whole transcripts.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from local_operator.atomic_files import atomic_write_text
from local_operator.resume import (
    TITLE_SIDECAR_NAME,
    SearchScan,
    load_json_tolerant,
    read_title_names,
)
from local_operator.stat_cache import StatFileCache

if TYPE_CHECKING:
    from local_operator.session.deep_search import SearchSources

#: Characters of prose kept per session. Enough to hold the subject matter of a
#: long conversation's opening stretch — the part that says what the session was
#: FOR — without letting one session dominate the index. At ~3.5 KB per entry a
#: thousand-session store is a ~3.5 MB index, which still loads in a frame.
DIGEST_CHARS = 4_000

#: Bytes of each transcript the digest is extracted from. Deliberately larger
#: than :data:`DIGEST_CHARS`: transcripts carry tool calls, results and base64
#: payloads between the turns, so the prose is sparse within the file and a
#: window this size typically yields the first few dozen turns.
#:
#: **This bounds RECALL, and the bound is real.** On a 204-session store, 35 of
#: 58 transcripts exceed it, and measured against a full parse the index finds
#: 3 of 5 sessions containing "retention" and 4 of 16 containing "screenshot" —
#: a word that recurs late in long sessions is the case it misses. The digest
#: is therefore "what this conversation was ABOUT", taken from its opening
#: stretch, not a full-text index of everything said.
#:
#: Deliberate rather than conceded: the picker builds this synchronously when
#: it opens, and the whole store has to be digestible inside a frame. Raising
#: the window trades that budget for recall of words that appear only deep in a
#: long conversation, which is the weaker half of the reported problem — the
#: reported failure was not being able to find a session by its SUBJECT.
#: Deep search does that extra work off the hot path instead.
SCAN_BYTES = 256_000

#: Where the index is written, under the cache directory rather than in any
#: session directory (see the module docstring: retention measures those).
INDEX_FILENAME = "session_search_index.json"

#: Bumped when the digest's SHAPE changes. An index written by an older build
#: is discarded wholesale rather than migrated — it is a derived artifact whose
#: rebuild costs about a second, and a migration path for a cache is code that
#: exists to be wrong.
#:
#: 1 -> 2: the digest now PREPENDS the session's title and every past name it
#: has borne (from the ``title.json`` sidecar), and the cache signature gains
#: the sidecar's mtime so a rename re-folds the digest even when the transcript
#: is byte-identical. Bumping discards every v1 entry once so the whole store
#: rebuilds with the new shape; ``_load`` already drops on version mismatch, so
#: this needs no migration code.
#: 1 -> 2: the digest now PREPENDS the session's title and every past name it
#: has borne (from the ``title.json`` sidecar), and the cache signature gains
#: the sidecar's mtime so a rename re-folds the digest even when the transcript
#: is byte-identical. Bumping discards every v1 entry once so the whole store
#: rebuilds with the new shape; ``_load`` already drops on version mismatch, so
#: this needs no migration code.
#:
#: 2 -> 3: transcript compression. A compressed session's body lives in
#: ``transcript.jsonl.zst``/``.gz``, so the entry now records the CODEC it was
#: digested from and its signature is the PHYSICAL stat of whichever file is on
#: disk (see :func:`_physical_source`). This is what makes a compressed session
#: stay searchable with NO decompression and no re-digest: the compression pass
#: rewrites the entry's signature in place (:func:`record_archive`), so the
#: cached digest is still valid for the bytes it was taken from. Bumping drops
#: every v2 entry once, deliberately — a v2 signature describes a plain file
#: that may no longer exist.
INDEX_VERSION = 3

#: Extra characters the title-fold may add on top of :data:`DIGEST_CHARS`. The
#: title and past names are the human's own summary of what the session became,
#: so they must survive the cap that a long opening stretch would otherwise
#: consume — folding them in and THEN slicing at ``DIGEST_CHARS`` could clip the
#: very title the fold exists to make searchable. A session accrues few names
#: (a rename is rare), so a small fixed headroom holds all of them without
#: letting the digest grow unbounded.
TITLE_HEADROOM = 512

#: Roles whose text enters the digest. Tool results are excluded on purpose:
#: they are machine output — directory listings, file dumps, HTTP bodies — and
#: indexing them makes every session match every path-like query, which is
#: indistinguishable from the search being broken.
_INDEXED_ROLES = frozenset({"user", "assistant"})


def index_path(config_dir: Path) -> Path:
    """Where this store's search index lives."""
    return config_dir / "cache" / INDEX_FILENAME


def digest_transcript(transcript: Path) -> str:
    """The searchable prose of one conversation, bounded and flattened.

    Returns ``""`` for anything unreadable. A session that cannot be digested
    is still listed and still searchable by name and id — losing its body from
    the index must never cost it its row.

    Callers that CACHE the result want :func:`digest_transcript_read` instead,
    which distinguishes "this transcript has no indexable prose" from "this
    transcript could not be read". Both are ``""`` here, and memoising the
    second against a signature that has not changed drops a session's body from
    search permanently.
    """
    digest, _readable = digest_transcript_read(transcript)
    return digest


def digest_transcript_read(transcript: Path) -> tuple[str, bool]:
    """:func:`digest_transcript`'s digest, plus whether the file was READ.

    Exists for the same reason ``resume._session_origin_read`` does, and guards
    the same class of bug in the other cache. ``build_index`` keys an entry on
    the transcript's ``(size, mtime)``; a read that fails for a transient reason
    — EMFILE under the descriptor pressure a full-store scan creates, a network
    volume blip, a permissions change — yields ``""`` while leaving that
    signature untouched. Cached, it is served for as long as the file is
    unmodified, so the session stays body-unsearchable long after the failure
    is over. Reproduced: readable -> unreadable -> readable-again still returned
    ``""``.

    ``readable=False`` is how :func:`build_index` tells the two apart and
    declines to cache the second. An empty digest from a transcript that WAS
    read is a fact about its contents and is cached normally.
    """
    try:
        with transcript.open("r", encoding="utf-8", errors="replace") as handle:
            # A bounded read for the same reason ``resume.session_name`` uses
            # one: iterating lines materialises each in full before any cap can
            # apply, so a transcript whose first line is a base64 image is
            # allocated whole by the very loop meant to bound it.
            head = handle.read(SCAN_BYTES)
    except OSError:
        return "", False
    return _digest_text(head), True


def _digest_text(head: str) -> str:
    """The searchable prose of a bounded transcript head (the digest's body).

    Split out so the plain and compressed readers share ONE parse: an archive
    is decompressed up to the same :data:`SCAN_BYTES` window and handed to this
    function as text, so a compressed session's digest is byte-for-byte the
    digest it had before compression (the test that spies on
    ``digest_transcript_read`` asserts both halves of that).
    """
    parts: list[str] = []
    size = 0
    for line in head.splitlines():
        line = line.strip()
        if not line:
            continue
        # Normal, not exceptional: the last line of a running session's
        # transcript is often half-written, and the window above can cut a
        # line in the middle regardless. A deeply nested line raises
        # ``RecursionError``, not ``ValueError``, and used to crash every
        # ``list query=`` over the store; the shared tolerant parse skips it.
        entry = load_json_tolerant(line)
        if not isinstance(entry, dict) or entry.get("type") != "message":
            continue
        payload = entry.get("payload")
        if not isinstance(payload, dict) or payload.get("role") not in _INDEXED_ROLES:
            continue
        for text in _texts(payload.get("content")):
            parts.append(text)
            size += len(text)
            if size >= DIGEST_CHARS:
                # Stop reading as soon as the cap is reached rather than
                # collecting everything and slicing at the end: the slice would
                # still have paid to build the discarded remainder.
                return " ".join(" ".join(parts).split())[:DIGEST_CHARS]
    return " ".join(" ".join(parts).split())[:DIGEST_CHARS]


def _texts(content: object) -> list[str]:
    """Every text part of a persisted message's content, in order.

    Image and other non-text parts are skipped rather than described: a digest
    entry reading ``[image]`` for every screenshot would make "image" match
    most of the store.
    """
    if isinstance(content, str):
        return [content] if content.strip() else []
    if not isinstance(content, list):
        return []
    out: list[str] = []
    for part in content:
        if isinstance(part, dict):
            text = part.get("text")
            if isinstance(text, str) and text.strip():
                out.append(text)
    return out


def _physical_source(
    session_dir: Path, scan: SearchScan | None
) -> tuple[Path, str | None, os.stat_result, os.stat_result | None] | None:
    """Resolve in reader order, keeping the stat that already proved the file exists."""
    from local_operator.session import compression

    # Only the listing from THIS search may lend its observations. Callers
    # supplying their own rows (or missing a probe) take the independent path.
    files = scan.pop(session_dir, None) if scan is not None else None
    if files is not None:
        name, info, title = files
    else:
        try:
            observed = compression.observe_transcript_source(session_dir)
        except OSError:
            return None
        if observed is None:
            return None
        name, info = observed
        try:
            title = (session_dir / TITLE_SIDECAR_NAME).stat()
        except OSError:
            title = None
    path = session_dir / name
    codec = None if name == compression.PLAIN_FILENAME else compression._codec_for(path)
    return path, codec, info, title


def _digest_archive_head(session_dir: Path) -> tuple[str, bool]:
    """The digest of a compressed transcript, decompressing only the scan window.

    ``readable=False`` (never cached) when the archive cannot be decoded — a
    ``.zst`` on a build without ``compression.zstd`` is exactly this case, and
    it must not be cached as "no prose" any more than an unreadable plain file
    may be. The fold of the title into the digest is unchanged, so the digest is
    the same string the session had before compression.
    """
    from local_operator.session import compression

    try:
        head = compression.read_head(session_dir, SCAN_BYTES)
    except compression.ArchiveError:
        return "", False
    return _digest_text(head.decode("utf-8", errors="replace")), True


# A picker uses one store at a time. Keep only its last parsed, multi-MB
# document; other stores may evict it, never borrow it. The file's identity is
# checked on every lookup, including after another process replaces the index.
# Idle-expired after ``_INDEX_CACHE_IDLE_S`` so parsed digest dicts do not stay
# resident indefinitely between searches.
_INDEX_CACHE: StatFileCache[dict[str, Any]] = StatFileCache(maxsize=1)
_INDEX_CACHE_IDLE_S = 120.0
_INDEX_CACHE_TIMER_MIN_ENTRIES = 64
_INDEX_CACHE_LOCK = threading.Lock()
_INDEX_CACHE_LAST_USED = 0.0
_INDEX_CACHE_TIMER: threading.Timer | None = None


def _schedule_index_cache_trim_locked(delay: float | None = None) -> None:
    global _INDEX_CACHE_TIMER
    if _INDEX_CACHE_TIMER is not None:
        return
    wait = _INDEX_CACHE_IDLE_S if delay is None else max(0.05, delay)
    timer = threading.Timer(wait, _trim_index_cache_if_idle)
    timer.daemon = True
    timer.name = "lop-search-index-cache-trim"
    _INDEX_CACHE_TIMER = timer
    timer.start()


def _trim_index_cache_if_idle() -> None:
    global _INDEX_CACHE_TIMER
    with _INDEX_CACHE_LOCK:
        _INDEX_CACHE_TIMER = None
        if not len(_INDEX_CACHE):
            return
        remaining = _INDEX_CACHE_IDLE_S - (time.monotonic() - _INDEX_CACHE_LAST_USED)
        if remaining > 0.05:
            _schedule_index_cache_trim_locked(remaining)
            return
        _INDEX_CACHE.clear()


def clear_index_cache_if_idle(*, now: float | None = None) -> bool:
    """Clear ``_INDEX_CACHE`` if untouched for at least ``_INDEX_CACHE_IDLE_S``."""
    with _INDEX_CACHE_LOCK:
        if not len(_INDEX_CACHE):
            return False
        current = time.monotonic() if now is None else now
        if current - _INDEX_CACHE_LAST_USED < _INDEX_CACHE_IDLE_S:
            return False
        _INDEX_CACHE.clear()
        return True


def _read_index(path: Path) -> dict[str, Any] | None:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    # Deep nesting included: a crafted index file costs a rebuild, never the
    # search (``load_json_tolerant``).
    loaded = load_json_tolerant(raw)
    if not isinstance(loaded, dict) or loaded.get("version") != INDEX_VERSION:
        return None
    entries = loaded.get("entries")
    return entries if isinstance(entries, dict) else None


def _load(path: Path) -> dict[str, Any]:
    """Read-only snapshot, empty on failure. Both writers replace entries, never mutate them."""
    global _INDEX_CACHE_LAST_USED
    with _INDEX_CACHE_LOCK:
        now = time.monotonic()
        if len(_INDEX_CACHE) and (now - _INDEX_CACHE_LAST_USED) >= _INDEX_CACHE_IDLE_S:
            _INDEX_CACHE.clear()
        _INDEX_CACHE_LAST_USED = now
    loaded = _INDEX_CACHE.get_or_load(path, _read_index)
    if loaded is not None:
        with _INDEX_CACHE_LOCK:
            _INDEX_CACHE_LAST_USED = time.monotonic()
            if len(loaded) >= _INDEX_CACHE_TIMER_MIN_ENTRIES:
                _schedule_index_cache_trim_locked()
        return loaded
    return {}


def _save(path: Path, entries: dict[str, Any]) -> None:
    """Persist the index, best-effort and atomically.

    Atomic because the picker reads this file while another session may be
    writing it: a half-written JSON document would be discarded by ``_load``
    (costing a needless rebuild) on every open until someone rewrote it.
    Best-effort because an unwritable cache directory must cost the SPEED of
    the next search and never the search itself.

    The temp file carries the WRITER'S PID. A fixed name is shared by every
    process, so two sessions opening a picker at once wrote the same path and
    one ``replace``d a document the other was still filling — measured at 15
    torn reads in 1668 across three real processes. The consequence was bounded
    (a torn document is discarded and rebuilt, never read as data), but it is a
    needless cost for one interpolation.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps({"version": INDEX_VERSION, "entries": entries}))
    except OSError:
        return


def build_index(
    config_dir: Path,
    session_ids: list[str],
    *,
    sources: SearchSources | None = None,
    scan: SearchScan | None = None,
) -> dict[str, str]:
    """``{session_id: digest}`` for ``session_ids``, reusing what is still valid.

    Only sessions whose transcript has changed since the cached entry was
    written are re-digested. An unchanged store needs only metadata probes
    after the parsed index is warm. If requested, ``sources`` receives this
    call's readable sources (path, codec, device/inode/size/mtime_ns) for deep
    search, never the other sessions retained in the on-disk digest cache.
    ``scan`` consumes the file stats collected by this query's row listing;
    never retain those observations or pass them across queries.

    Entries for sessions this call was NOT asked about are PRESERVED. The
    previous behaviour rebuilt the file from the requested ids alone, which
    made every narrow caller evict the wide caller's work: the mobile daemon
    asks for 200 ids (``mobile.daemon._search_sessions``) or 100
    (``SessionRegistry.summaries``), pruning the cache to those, and the next
    picker open then re-digested the whole store from disk — measured at
    936-2430 ms, the one production path that reached a full second.

    The pruning's original justification ("so the file cannot grow forever
    behind a store that retention keeps trimming") is OBSOLETE and its removal
    is the point of this shape. Commit 4173ec73 retired eviction; ``retention``
    never deletes a transcript, so the cache can only grow as fast as the store
    and the store is permanent by policy. The bound that replaces it is the
    honest one for that world: an entry is dropped when its session DIRECTORY
    is gone, which is now the only way a session leaves the store (explicit
    user disposal). Keep both facts together — a future reader who restores the
    prune-to-requested behaviour because the docstring sounds prudent
    reintroduces the daemon thrash.
    """
    from local_operator.session.compression import journal_file_stamp

    if sources is not None:
        sources.clear()
    cached = _load(index_path(config_dir))
    sessions_root = config_dir / "sessions"
    # The transcript probe below already proves its directory exists. Only
    # unrequested entries need a separate disposal check (e.g. a narrow page
    # after a full-store query). They never feed digests or sources here.
    requested = set(session_ids)
    entries: dict[str, Any] = {
        sid: entry
        for sid, entry in cached.items()
        if sid not in requested
        and isinstance(entry, dict)
        and os.path.isdir(os.path.join(sessions_root, sid))
    }
    digests: dict[str, str] = {}
    for session_id in session_ids:
        session_dir = sessions_root / session_id
        source = _physical_source(session_dir, scan)
        if source is None:
            # Vanished or unreadable mid-scan. No stale entry survives even
            # when the session directory itself is still present.
            continue
        transcript, codec, stat, title = source
        # The title sidecar's mtime joins the signature so a RENAME re-folds the
        # digest even when the transcript is byte-identical (a rename appends to
        # the transcript too, but the sidecar is the authoritative source of the
        # names folded below, and keying on it makes the invalidation explicit).
        # ``0`` when there is no sidecar yet, so a pre-sidecar session keys the
        # same way it did under v1 until its backfill or next rename writes one.
        signature = [stat.st_size, stat.st_mtime, title.st_mtime if title else 0]
        # Detect atomic replacement at the same mtime and changes in read
        # permissions too. Keep the v3 signature so existing digest and
        # record_archive entries can acquire this proof without a full decode.
        identity = [stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_mode]
        if title is not None:
            identity.extend(
                [title.st_dev, title.st_ino, title.st_size, title.st_mtime_ns, title.st_mode]
            )
        previous = cached.get(session_id)
        if (
            isinstance(previous, dict)
            and previous.get("signature") == signature
            and previous.get("identity", identity) == identity
            # The codec joins the reuse test: a session that has just been
            # compressed has a NEW physical signature, but an entry the pass
            # already rewrote in place (``record_archive``) matches on both and
            # is reused without touching the archive at all. An entry whose
            # codec disagrees is re-digested, never served across a codec change.
            and previous.get("codec") == codec
            and isinstance(previous.get("digest"), str)
        ):
            digest = previous["digest"]
            entries[session_id] = (
                previous if "identity" in previous else {**previous, "identity": identity}
            )
        else:
            # Prepend the human's own summary of what the session became — its
            # title and every past name — to the body digest. This is what makes
            # a topic-pivot session findable by the subject it ended on rather
            # than only the one it opened with, WITHOUT enlarging the 256 KB scan
            # window (deep search runs separately). Sliced with headroom so the folded
            # names always survive the DIGEST_CHARS cap the opening stretch would
            # otherwise fill.
            # A cold store can have no sidecars at all. Don't try to open
            # every absent file again after the scan already established that.
            names = read_title_names(session_dir) if title is not None else []
            if codec is None:
                body, readable = digest_transcript_read(transcript)
            else:
                body, readable = _digest_archive_head(session_dir)
            digest = " ".join([*names, body]).strip()[: DIGEST_CHARS + TITLE_HEADROOM]
            if not readable:
                # The transcript could not be READ, which says nothing about its
                # contents and everything about this moment. The signature is
                # unchanged, so caching the empty body would serve it until the
                # file is next modified — dropping the session from body search
                # permanently after one transient EMFILE or volume blip. Serve
                # the degraded digest for this call (the folded titles still
                # make the row findable) and leave the cache alone so the next
                # open re-reads. Same rule as ``resume._session_origin_read``.
                digests[session_id] = digest
                continue
            entries[session_id] = {
                "signature": signature,
                "identity": identity,
                "codec": codec,
                "digest": digest,
            }
        if sources is not None:
            sources[session_id] = (transcript, codec, journal_file_stamp(stat))
        digests[session_id] = digest
    if entries != cached:
        _save(index_path(config_dir), entries)
    return digests


def record_archive(config_dir: Path, session_id: str, *, source: Path, codec: str) -> bool:
    """Re-key one cached entry onto the archive that now holds its bytes.

    Called by the compression pass AFTER the archive has landed and the source
    has been removed, and it is deliberately a REWRITE, not a re-digest: the
    bytes did not change, only the file that holds them, and re-digesting every
    compressed session would decompress the whole compressed corpus on the next
    picker open — the exact cost the cache exists to avoid.

    ``source`` is the file now on disk (the archive). The stored signature is
    its physical stat, so the next ``build_index`` reuses this digest. Returns
    ``False`` when there is no entry to rewrite (nothing was cached for this
    session, so the next build digests the archive's head directly) or when the
    index cannot be read or written — always harmless: a cache that misses
    costs one bounded digest, never a search result.
    """
    path = index_path(Path(config_dir))
    cached = _load(path)
    entry = cached.get(session_id)
    if not isinstance(entry, dict):
        return False
    try:
        stat = Path(source).stat()
    except OSError:
        return False
    try:
        title_mtime = (
            (Path(config_dir) / "sessions" / session_id / TITLE_SIDECAR_NAME).stat().st_mtime
        )
    except OSError:
        title_mtime = 0
    updated = dict(cached)
    updated[session_id] = {
        "signature": [stat.st_size, stat.st_mtime, title_mtime],
        "codec": codec,
        "digest": entry.get("digest", ""),
    }
    _save(path, updated)
    return True


def search_digests(digests: dict[str, str], query: str) -> set[str]:
    """Ids whose conversation body contains ``query``, case-insensitively.

    Returned as a set because the caller owns the ORDER of its rows: the picker
    must never reorder under a growing query (a row moving out from under the
    cursor is how a user resumes the wrong session), so this answers only
    "which ones match".
    """
    needle = query.strip().lower()
    if not needle:
        return set()
    # Lower the corpus ONCE per distinct digest set rather than per query. The
    # old form re-lowered every digest on every keystroke, which is 10 MB of
    # string allocation per character typed: 24 ms per keystroke at 2700
    # digests, against a 21 ms one-time cost and 5 ms per keystroke here. The
    # cache is keyed on the digests mapping's identity AND length so a
    # re-digested or resized store re-lowers rather than answering stale.
    return {sid for sid, digest in _lowered(digests).items() if needle in digest}


#: One-entry memo for the lowered corpus, keyed on the identity and size of the
#: digests mapping it was derived from. One entry because the picker holds a
#: single digest set for its whole life, and the phone daemon's calls are
#: one-shot: a larger cache would retain corpora nobody will ask for again.
_LOWERED_KEY: tuple[int, int] | None = None
_LOWERED: dict[str, str] = {}
#: The mapping ``_LOWERED`` was derived from, retained ONLY so its ``id()``
#: cannot be handed to a different object. Without it the memo was unsound: an
#: ``id`` is unique among LIVE objects, not over time, so once a caller dropped
#: its digests CPython could recycle the address for the next dict of similar
#: shape, and a successor with the same ``len`` matched the key and was answered
#: from its predecessor's lowered bodies. ``mobile.daemon``'s search is exactly
#: that shape (a fresh ``build_index`` result per request, dropped at return,
#: with ``limit`` pinning the length); it measured 2 wrong session sets in 60
#: real searches, and a search returning the wrong rows is the failure this
#: module exists to prevent. Retaining the source makes the address
#: un-recyclable for as long as the memo can answer for it, which is what the
#: identity key silently assumed all along.
_LOWERED_SRC: dict[str, str] | None = None


def _lowered(digests: dict[str, str]) -> dict[str, str]:
    """``digests`` with every body lowercased, memoised across queries.

    Identity-keyed rather than content-keyed on purpose: hashing 10 MB of
    digests to decide whether to lower 10 MB of digests would cost what it
    saves. Soundness rests on :data:`_LOWERED_SRC` pinning the source mapping
    alive, so its ``id`` cannot be reused by a later dict while this memo would
    still answer for it — an ``id`` identifies an object only among the living.

    A caller that MUTATES a mapping in place between queries would still see a
    stale corpus, which is why ``build_index`` returns a fresh dict on every
    call rather than updating one.

    One entry, so alternating between two equally sized LIVE mappings re-lowers
    every call (2700 digests: 20 queries against one mapping is 4.3 ms,
    alternating between two is 102 ms). Still far cheaper than the per-query
    lowering this replaced, and the picker never alternates — it holds one
    corpus for its whole life. Recorded so a future mixed caller does not
    assume the memo is free.
    """
    global _LOWERED_KEY, _LOWERED, _LOWERED_SRC
    key = (id(digests), len(digests))
    if _LOWERED_KEY != key:
        _LOWERED = {sid: digest.lower() for sid, digest in digests.items()}
        _LOWERED_KEY = key
        # Assigned in the SAME branch that sets the key: the retained source and
        # the id it protects are one fact, and letting them drift apart reopens
        # the recycled-address bug.
        _LOWERED_SRC = digests
    return _LOWERED


#: Minimum token length for edit-distance matching. Short tokens (``adm``,
#: ``svc``) are within distance 2 of far too many words, so allowing a fuzzy
#: match on them is exactly the "confident nonsense" the substring-only design
#: warned about; a prefix or exact match still handles them. Four is where the
#: false-match rate drops to something a search can trust.
_SOFT_MIN_TOKEN = 4

#: Maximum edit distance a token may be from a haystack token and still match.
#: Two covers the ordinary typo (a swap, a doubled or dropped letter,
#: ``classifer`` -> ``classifier``) without letting unrelated words of similar
#: length collide. Kept small on purpose: the bound is what makes soft matching
#: safe here, per the module docstring.
_SOFT_MAX_DISTANCE = 2

#: Splits a string into lowercase alphanumeric tokens for soft matching. Word
#: boundaries only — punctuation and whitespace separate tokens — so a query
#: matches on whole words the way a reader thinks of them.
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens of ``text``, in order."""
    return _TOKEN_RE.findall(text.lower())


def _within_edit_distance(a: str, b: str, max_distance: int) -> bool:
    """True when ``a`` and ``b`` are at most ``max_distance`` edits apart.

    A bounded Levenshtein: the length gap alone can exceed the cap (a cheap
    reject before any work), and the row-by-row DP short-circuits as soon as
    every cell in a row exceeds the cap, so the cost is O(len * max_distance)
    rather than O(len^2). Pure Python and dependency-free on purpose —
    ``rapidfuzz`` is a compiled wheel this project deliberately does not add
    (see the module docstring). One DP is sub-millisecond; the cost that
    mattered was running it per digest token per keystroke, which
    :class:`SoftSearchIndex` removes by resolving each query token against the
    deduplicated vocabulary once (~6-20 ms per warm query change at ~640
    sessions, vs ~75-185 ms for the naive per-digest form on every keystroke).
    """
    if abs(len(a) - len(b)) > max_distance:
        return False
    if a == b:
        return True
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        row_min = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            value = min(
                previous[j] + 1,  # deletion
                current[j - 1] + 1,  # insertion
                previous[j - 1] + cost,  # substitution
            )
            current.append(value)
            row_min = min(row_min, value)
        # Every cell in this row already exceeds the cap, so no later row can
        # bring the final cell back under it — the distance only grows.
        if row_min > max_distance:
            return False
        previous = current
    return previous[-1] <= max_distance


#: Maximum cached query-token resolutions per :class:`SoftSearchIndex`.
#: Cleared whenever the vocabulary rebuilds or the index clears.
_RESOLVE_CACHE_MAX = 256


def _char_mask(word: str) -> int:
    """63-bit character presence bitmask for exact edit-distance <= 2 pruning.

    Each Levenshtein edit (insert, delete, substitute) removes at most 1
    distinct character from ``a`` and introduces at most 1 distinct character
    into ``b``. Therefore ``edit_distance(a, b) <= 2`` implies both
    ``(mask_a & ~mask_b).bit_count() <= 2`` and
    ``(mask_b & ~mask_a).bit_count() <= 2`` (and thus
    ``(mask_a ^ mask_b).bit_count() <= 4``). Mapping non-ASCII characters via
    ``ord(c) % 27`` can only reduce differing bits, never cause a false negative.
    """
    mask = 0
    for ch in word:
        code = ord(ch)
        if 97 <= code <= 122:
            mask |= 1 << (code - 97)
        elif 48 <= code <= 57:
            mask |= 1 << (code - 22)
        else:
            mask |= 1 << (36 + (code % 27))
    return mask


def _token_soft_matches(needle_token: str, haystack_tokens: set[str]) -> bool:
    """True when ``needle_token`` softly matches any token in the haystack.

    Two tiers beyond exact equality, both bounded:

    * **Prefix** — ``class`` matches ``classifier``. Handles a partial word a
      user types before they finish it, which substring already caught inside a
      token but this states explicitly against the tokenized haystack.
    * **Edit distance <= 2, tokens >= 4 chars** — ``classifer`` (a typo)
      matches ``classifier``. The length floor is what keeps short tokens from
      matching everything; below it, only the exact/prefix tiers apply.
    """
    for token in haystack_tokens:
        if token == needle_token or token.startswith(needle_token):
            return True
        if (
            len(needle_token) >= _SOFT_MIN_TOKEN
            and len(token) >= _SOFT_MIN_TOKEN
            and _within_edit_distance(needle_token, token, _SOFT_MAX_DISTANCE)
        ):
            return True
    return False


class SoftSearchIndex:
    """A reusable soft-search accelerator that caches per-digest tokenisation.

    Why this exists as an object rather than the old stateless function. The
    picker recomputes soft matches on every KEYSTROKE (see
    ``SessionPickerScreen.visible_rows``), and the naive implementation
    re-tokenised every digest and ran the edit-distance DP against every
    digest token on each of those calls. At the real store scale (~640
    sessions, ~180k digest tokens) that cost ~75-185 ms per keystroke, measured
    (~75 ms for a short/prefix query, ~185 ms for a full typo-tolerant word) \u2014
    the "microseconds" the earlier docstrings claimed held only at the ~200
    sessions the design was first measured on. Two costs dominated and both are
    eliminated here:

    * **Re-tokenising every digest per keystroke (~55 ms).** Fixed by caching
      the token set of each digest keyed on the digest STRING, so a digest is
      tokenised once and reused until it actually changes.
    * **Running the edit-distance DP per DIGEST token (up to ~130 ms).** The 180k
      digest tokens are only ~8.5k DISTINCT words. Fixed by resolving each
      query token against that deduplicated VOCABULARY once \u2014 the DP runs
      ~8.5k times, not ~180k \u2014 then answering each digest by a cheap set
      intersection against the resolved word set. Length- and first-letter
      buckets over the vocabulary cut the DP candidate list further (edit
      distance <=2 can only reach words within two of the query token's
      length; a prefix match shares its first letter).

    Freshness and bound. ``search`` re-syncs the cache against the ``digests``
    it is handed on every call: an entry whose digest STRING changed is
    re-tokenised (a re-digested session invalidates itself), and an entry whose
    session is gone is dropped \u2014 so the cache tracks the live digest set and
    cannot grow past it across the picker's life. The derived vocabulary and
    its buckets are rebuilt only when that token cache actually changed, so a
    run of keystrokes over a fixed store rebuilds them once. Net warm cost is
    ~6-20 ms per query change (prefix cheap, full typo dearer), after a one-time
    ~70 ms first keystroke that builds the token cache and vocabulary.

    Behaviour is identical to the previous stateless implementation: same
    prefix / order-independent token-AND / edit-distance-<=2-for-tokens->=4
    bounds, same matches. Only the cost changed. See :func:`soft_search_digests`
    for the stateless one-shot wrapper tests and non-repeating callers use.
    """

    def __init__(self) -> None:
        # sid -> (digest_string, untracked_tuple_of_unique_tokens). Keyed on
        # the digest string so a re-digested session (new string) is
        # re-tokenised, and pruned to the live sids on each sync so it cannot
        # grow unbounded. Stored as tuples of strings (not frozensets) so
        # CPython untracks every value from cyclic GC.
        self._tokens: dict[str, tuple[str, tuple[str, ...]]] = {}
        # Buckets and compact integer-doc-id postings derived from ``_tokens``
        # without retaining a separate ``_vocab`` set. All values are tuples of
        # strings or ints (GC-untracked after collection).
        self._vocab_ready: bool = False
        self._by_len: dict[int, tuple[str, ...]] = {}
        #: Parallel untracked ``int`` bitmasks aligned with ``_by_len[length]``
        #: so ``_resolve`` prunes impossible edit-distance candidates before DP
        #: without allocating per-word 2-tuples.
        self._by_len_masks: dict[int, tuple[int, ...]] = {}
        self._by_first: dict[str, tuple[str, ...]] = {}
        self._doc_ids: tuple[str, ...] = ()
        self._postings: dict[str, tuple[int, ...]] = {}
        #: Bounded query-token resolution cache (``needle_token -> tuple[str, ...]``,
        #: GC-untracked) cleared whenever the vocabulary changes.
        self._resolve_cache: dict[str, tuple[str, ...]] = {}
        self._approx_bytes: int = 0
        self._last_used: float = 0.0

    @staticmethod
    def _entry_bytes(sid: str, digest: str, tokens: tuple[str, ...]) -> int:
        # Approximate heap weight for byte-budgeted LRU caches (e.g.
        # transcript_find._SOFT_LRU): digest text + unique token refs + postings.
        return 128 + len(sid) + len(digest) + len(tokens) * 64

    def touch(self, *, now: float | None = None) -> None:
        """Record recent access time for idle-TTL expiration."""
        self._last_used = time.monotonic() if now is None else now

    def estimated_bytes(self) -> int:
        """Approximate retained memory in bytes (O(1))."""
        return self._approx_bytes

    def clear(self) -> None:
        """Drop all cached document tokens, vocabulary buckets, and postings."""
        self._tokens.clear()
        self._vocab_ready = False
        self._by_len.clear()
        self._by_len_masks.clear()
        self._by_first.clear()
        self._doc_ids = ()
        self._postings.clear()
        self._resolve_cache.clear()
        self._approx_bytes = 0

    def clear_if_idle(self, idle_s: float, *, now: float | None = None) -> bool:
        """Clear cached state when untouched for at least ``idle_s`` seconds."""
        if not self._tokens:
            return False
        current = time.monotonic() if now is None else now
        if current - self._last_used < idle_s:
            return False
        self.clear()
        return True

    def _sync(self, digests: dict[str, str]) -> None:
        """Reconcile the token cache with ``digests``; rebuild vocab if it moved."""
        self._last_used = time.monotonic()
        changed = False
        # Drop entries for sessions that are no longer listed. This is what
        # keeps the cache bounded by the live store rather than by the number
        # of distinct digests seen over the picker's life.
        for sid in [sid for sid in self._tokens if sid not in digests]:
            old_digest, old_tokens = self._tokens.pop(sid)
            self._approx_bytes = max(
                0, self._approx_bytes - self._entry_bytes(sid, old_digest, old_tokens)
            )
            changed = True
        for sid, digest in digests.items():
            cached = self._tokens.get(sid)
            # Re-tokenise only when the digest STRING differs (new session or a
            # re-digest after a rename/append), so freshness is honoured without
            # re-tokenising unchanged digests every keystroke.
            if cached is None or cached[0] != digest:
                if cached is not None:
                    self._approx_bytes = max(
                        0, self._approx_bytes - self._entry_bytes(sid, cached[0], cached[1])
                    )
                tokens = tuple(dict.fromkeys(_tokenize(digest)))
                self._tokens[sid] = (digest, tokens)
                self._approx_bytes += self._entry_bytes(sid, digest, tokens)
                changed = True
        if changed or not self._vocab_ready:
            self._rebuild_vocab()

    def _rebuild_vocab(self) -> None:
        """Recompute compact integer-doc-id postings and DP-narrowing buckets."""
        doc_ids: list[str] = []
        postings_mut: dict[str, list[int]] = {}
        for doc_id, (sid, (_digest, tokens)) in enumerate(self._tokens.items()):
            doc_ids.append(sid)
            for word in tokens:
                postings_mut.setdefault(word, []).append(doc_id)
        by_len_mut: dict[int, list[str]] = {}
        by_len_masks_mut: dict[int, list[int]] = {}
        by_first_mut: dict[str, list[str]] = {}
        for word in postings_mut:
            length = len(word)
            by_len_mut.setdefault(length, []).append(word)
            if length >= _SOFT_MIN_TOKEN:
                by_len_masks_mut.setdefault(length, []).append(_char_mask(word))
            by_first_mut.setdefault(word[0], []).append(word)
        self._doc_ids = tuple(doc_ids)
        self._postings = {word: tuple(ids) for word, ids in postings_mut.items()}
        self._by_len = {length: tuple(words) for length, words in by_len_mut.items()}
        self._by_len_masks = {length: tuple(masks) for length, masks in by_len_masks_mut.items()}
        self._by_first = {first: tuple(words) for first, words in by_first_mut.items()}
        self._resolve_cache.clear()
        self._vocab_ready = True

    def _resolve_tuple(self, needle_token: str) -> tuple[str, ...]:
        """Cached, GC-untracked tuple of vocabulary words matching ``needle_token``."""
        cached = self._resolve_cache.get(needle_token)
        if cached is not None:
            return cached
        matches: set[str] = set()
        # Prefix (which subsumes exact): a vocabulary word beginning with the
        # query token shares its first letter, so only that bucket can contain a
        # prefix hit. Mirrors ``token.startswith(needle_token)``.
        for word in self._by_first.get(needle_token[0], ()):
            if word.startswith(needle_token):
                matches.add(word)
        # Edit distance <=2, both tokens >=4 chars. Narrowed by length +/-2 and
        # exact character-bitmask lower bounds before running the DP.
        if len(needle_token) >= _SOFT_MIN_TOKEN:
            needle_mask = _char_mask(needle_token)
            min_len = max(_SOFT_MIN_TOKEN, len(needle_token) - _SOFT_MAX_DISTANCE)
            max_len = len(needle_token) + _SOFT_MAX_DISTANCE
            max_diff_bits = _SOFT_MAX_DISTANCE * 2
            for length in range(min_len, max_len + 1):
                words = self._by_len.get(length)
                if not words:
                    continue
                masks = self._by_len_masks[length]
                for word, word_mask in zip(words, masks):
                    diff = needle_mask ^ word_mask
                    if (
                        diff.bit_count() > max_diff_bits
                        or (diff & needle_mask).bit_count() > _SOFT_MAX_DISTANCE
                        or (diff & word_mask).bit_count() > _SOFT_MAX_DISTANCE
                        or word in matches
                    ):
                        continue
                    if _within_edit_distance(needle_token, word, _SOFT_MAX_DISTANCE):
                        matches.add(word)
        result = tuple(matches)
        if len(self._resolve_cache) >= _RESOLVE_CACHE_MAX:
            del self._resolve_cache[next(iter(self._resolve_cache))]
        self._resolve_cache[needle_token] = result
        return result

    def _resolve(self, needle_token: str) -> set[str]:
        """Vocabulary words this query token softly matches (see :func:`_token_soft_matches`).

        The per-vocabulary equivalent of :func:`_token_soft_matches`: instead of
        asking "does this token match any word in one digest", it computes, once,
        the set of ALL vocabulary words the token matches, so every digest is then
        answered via compact inverted postings. Same three tiers, same bounds.
        """
        return set(self._resolve_tuple(needle_token))

    def matching_doc_ids(self, resolved_words: set[str] | tuple[str, ...]) -> set[str]:
        """Document ids containing at least one word in ``resolved_words``."""
        if not resolved_words:
            return set()
        postings = self._postings
        hits: set[int] = set()
        for word in resolved_words:
            hits.update(postings.get(word, ()))
        doc_ids = self._doc_ids
        return {doc_ids[doc_id] for doc_id in hits}

    def search(self, digests: dict[str, str], query: str) -> set[str]:
        """Ids whose body SOFTLY matches ``query`` — prefix, typo, or word-order.

        Identical result to :func:`soft_search_digests`; see this class's
        docstring for why it is dramatically cheaper across repeated calls over
        the same store. Re-syncs its cache against ``digests`` first, so passing
        a changed store is safe.
        """
        self._sync(digests)
        needle_tokens = _tokenize(query)
        if not needle_tokens:
            return set()
        # Resolve each query token to the vocabulary words it matches, once, and
        # intersect their integer-doc-id postings. A query token that matches
        # nothing in the whole store returns immediately — the same "excludes
        # rather than ranks" bound the stateless version relied on.
        postings = self._postings
        matched_ids: set[int] | None = None
        for token in needle_tokens:
            words = self._resolve_tuple(token)
            if not words:
                return set()
            hits: set[int] = set()
            for word in words:
                hits.update(postings.get(word, ()))
            if not hits:
                return set()
            if matched_ids is None:
                matched_ids = hits
            else:
                matched_ids &= hits
                if not matched_ids:
                    return set()
        if not matched_ids:
            return set()
        doc_ids = self._doc_ids
        return {doc_ids[doc_id] for doc_id in matched_ids}


def soft_search_digests(digests: dict[str, str], query: str) -> set[str]:
    """Ids whose body SOFTLY matches ``query`` \u2014 prefix, typo, or word-order.

    The bounded soft tier that sits beside :func:`search_digests`. A query
    matches a digest when EVERY query token softly matches some token in the
    digest (order-independent AND), where "softly" is exact, prefix, or a
    bounded edit-distance typo (see :func:`_token_soft_matches`). Order-
    independent AND is what makes ``throughput classifier`` find a session
    titled "Improve ADM Classifier Throughput" \u2014 word order and exact substring
    contiguity both stop mattering.

    Returned as a SET, like :func:`search_digests`: the caller
    (:class:`SessionPickerScreen.visible_rows`) owns row order, and ranking is
    applied there only when a query is active. This function answers only
    "which ones match".

    Bounded and dependency-free by design. The old substring-only filter warned
    that fuzzy matching over free text produces confident nonsense; that was
    right about UNBOUNDED fuzzy. This is bounded \u2014 a distance cap of 2 for
    tokens of 4+ chars, plus prefix and token-AND \u2014 and the bound is precisely
    what keeps a soft match from being confident nonsense: a nonsense token
    close to nothing in the digest excludes the row rather than dragging in
    everything.

    **This is the STATELESS one-shot form.** It builds a fresh
    :class:`SoftSearchIndex` per call, so it re-tokenises the whole store every
    time \u2014 at ~640 sessions that is ~75-185 ms, fine for a single call (a test, a
    mobile-daemon query) but NOT for a per-keystroke loop. A caller that
    searches the same store repeatedly (the picker) holds a
    :class:`SoftSearchIndex` instead and pays that cost once; see that class.
    """
    return SoftSearchIndex().search(digests, query)
